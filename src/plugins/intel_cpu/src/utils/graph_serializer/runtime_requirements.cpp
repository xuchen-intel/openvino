// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "runtime_requirements.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <ios>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu/platform.hpp"
#include "cpu_types.h"
#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/version.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/opsets/opset.hpp"
#include "snippets/op/subgraph.hpp"
#include "utils/precision_support.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "openvino/op/matmul.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "ov_ops/fully_connected_compressed.hpp"
#    include "ov_ops/gather_matmul_compressed.hpp"
#    include "snippets/op/brgemm.hpp"
#    include "transformations/snippets/x64/op/brgemm_utils.hpp"
#elif defined(OPENVINO_ARCH_ARM64)
#    include "cpu/aarch64/cpu_isa_traits.hpp"
#elif defined(OPENVINO_ARCH_RISCV64)
#    include "nodes/kernels/riscv64/cpu_isa_traits.hpp"
#endif

namespace ov::intel_cpu {

namespace {

constexpr std::string_view meta_version = "2.0";

constexpr std::string_view cpu_architecture() {
#if defined(OPENVINO_ARCH_X86_64)
    return "x86_64";
#elif defined(OPENVINO_ARCH_X86)
    return "x86";
#elif defined(OPENVINO_ARCH_ARM)
    return "arm";
#elif defined(OPENVINO_ARCH_ARM64)
    return "arm64";
#elif defined(OPENVINO_ARCH_RISCV64)
    return "riscv64";
#else
#    error "Undefined system processor"
#endif
}

std::string runtime_version() {
    return std::to_string(OPENVINO_VERSION_MAJOR) + "." + std::to_string(OPENVINO_VERSION_MINOR) + "." +
           std::to_string(OPENVINO_VERSION_PATCH);
}

// Host capabilities a transformed graph may depend on.
using Predicate = bool (*)();
const std::map<std::string, Predicate, std::less<>>& capabilities() {
    static const std::map<std::string, Predicate, std::less<>> caps = {
        {"bf16",
         [] {
             return hasHardwareSupport(ov::element::bf16);
         }},
        {"f16",
         [] {
             return hasHardwareSupport(ov::element::f16);
         }},
#if defined(OPENVINO_ARCH_X86_64)
        {"ov.avx2", ov::with_cpu_x86_avx2},
        {"ov.avx512_core", ov::with_cpu_x86_avx512_core},
        {"ov.amx_bf16", ov::with_cpu_x86_avx512_core_amx},
        {"ov.amx_fp16", ov::with_cpu_x86_avx512_core_amx_fp16},
        {"dnnl.avx2",
         [] {
             return dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2);
         }},
        {"brgemm_bf16", brgemm_utils::is_bf16_supported},
        {"brgemm_f16", brgemm_utils::is_fp16_supported},
        {"brgemm_i8", brgemm_utils::is_i8_supported},
        {"fp8_bf16",
         [] {
             return hasFp8WeightsDecompressionSupport(ov::element::bf16);
         }},
        {"fp8_f16",
         [] {
             return hasFp8WeightsDecompressionSupport(ov::element::f16);
         }},
#elif defined(OPENVINO_ARCH_ARM64)
        {"dnnl.asimd",
         [] {
             return dnnl::impl::cpu::aarch64::mayiuse(dnnl::impl::cpu::aarch64::asimd);
         }},
#elif defined(OPENVINO_ARCH_RISCV64)
        {"ov.rvv",
         [] {
             return ov::intel_cpu::riscv64::mayiuse(ov::intel_cpu::riscv64::gv);
         }},
#endif
    };
    return caps;
}

std::string subgraph_capability() {
#if defined(OPENVINO_ARCH_X86_64)
    return "dnnl.avx2";
#elif defined(OPENVINO_ARCH_ARM64)
    return "dnnl.asimd";
#elif defined(OPENVINO_ARCH_RISCV64)
    return "ov.rvv";
#else
    return {};
#endif
}

// Conservative capability of ops the CPU plugin does not know (custom extension ops): their implementation may depend
// on any ISA feature, so the blob is accepted only on hosts with exactly the producer's oneDNN ISA.
constexpr std::string_view exact_isa_prefix = "dnnl.exact_isa.";

std::string exact_isa_capability() {
    // FNV-1a, stable across builds and platforms
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char c : std::string_view(dnnl::impl::cpu::platform::get_isa_info())) {
        hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
    }
    std::ostringstream ss;
    ss << exact_isa_prefix << std::hex << std::setw(16) << std::setfill('0') << hash;
    return ss.str();
}

std::optional<bool> has_capability(std::string_view name) {
    if (name.substr(0, exact_isa_prefix.size()) == exact_isa_prefix) {
        return name == exact_isa_capability();
    }
    const auto& caps = capabilities();
    const auto it = caps.find(name);
    if (it == caps.end()) {
        return std::nullopt;
    }
    return it->second();
}

// Ops of the OpenVINO opsets and of the CPU plugin extension (the ones the blob deserializer knows).
bool is_known_op(const ov::Node& node) {
    static const std::set<ov::DiscreteTypeInfo> plugin_ops = [] {
        std::set<ov::DiscreteTypeInfo> types;
        std::vector<ov::Extension::Ptr> extensions;
        OV_CREATE_EXTENSION(extensions);
        for (const auto& extension : extensions) {
            if (const auto op_extension = std::dynamic_pointer_cast<ov::BaseOpExtension>(extension)) {
                types.insert(op_extension->get_type_info());
            }
        }
        return types;
    }();
    static const std::vector<ov::OpSet> opsets = [] {
        std::vector<ov::OpSet> result;
        for (const auto& [name, make_opset] : ov::get_available_opsets()) {
            result.push_back(make_opset());
        }
        return result;
    }();
    const auto& type_info = node.get_type_info();
    return plugin_ops.count(type_info) != 0 || std::any_of(opsets.begin(), opsets.end(), [&](const ov::OpSet& opset) {
               return opset.contains_type(type_info);
           });
}

class RequirementsCollector {
public:
    explicit RequirementsCollector(const Config& config) : m_config(config) {}

    void collect(const std::shared_ptr<const ov::Model>& model) {
        collect_model(model, false);
        // The transformation pipeline keeps bf16 / f16 tensors only on hosts with the hardware support
        // (transformation_pipeline.cpp, get_convert_precisions()), the nodes are not guaranteed to handle them
        // otherwise.
        if (m_has_bf16_tensors && has_capability("bf16").value_or(false)) {
            m_caps.insert("bf16");
        }
        if (m_has_f16_tensors || m_config.inferencePrecision == ov::element::f16) {
            m_caps.insert("f16");
        }
    }

    [[nodiscard]] std::string caps() const {
        std::ostringstream ss;
        for (auto cap = m_caps.begin(); cap != m_caps.end(); ++cap) {
            ss << (cap == m_caps.begin() ? "" : ",") << *cap;
        }
        return ss.str();
    }

private:
    void collect_model(const std::shared_ptr<const ov::Model>& model, bool in_snippets) {
        for (const auto& node : model->get_ordered_ops()) {
            collect_tensor_precisions(*node);
            if (in_snippets) {
                collect_snippets_body_caps(*node);
            } else {
                collect_node_caps(*node);
            }
            if (const auto multi_subgraph = ov::as_type_ptr<const ov::op::util::MultiSubGraphOp>(node)) {
                const bool is_snippets = in_snippets || ov::is_type<const ov::snippets::op::Subgraph>(node);
                for (const auto& body : multi_subgraph->get_functions()) {
                    collect_model(body, is_snippets);
                }
            }
        }
    }

    void collect_tensor_precisions(const ov::Node& node) {
        if (ov::is_type<ov::op::v0::Parameter>(&node) || ov::is_type<ov::op::v0::Result>(&node)) {
            return;
        }
        for (const auto& output : node.outputs()) {
            m_has_bf16_tensors |= output.get_element_type() == ov::element::bf16;
            m_has_f16_tensors |= output.get_element_type() == ov::element::f16;
        }
    }

    // Requirements of the CPU node the op becomes on import. A node type needs a capability only if, without it, the
    // node rejects the op and the op has no evaluate() for the Reference fallback (import would fail), or the node
    // emits code for the ISA without checking it (execution would crash). The other node types need nothing: they
    // select their implementation on the importing host with a reference fallback, or the op falls back to its
    // evaluate() (Type::Unknown: OpenVINO ops without a dedicated node). The switch has no default label on purpose: a
    // new node type does not compile (-Wswitch) until it is classified here.
    void collect_node_caps(const ov::Node& node) {
        if (!is_known_op(node)) {
            m_caps.insert(exact_isa_capability());
            return;
        }
        switch (TypeFromName(node.get_type_name())) {
        case Type::Subgraph:
            if (auto cap = subgraph_capability(); !cap.empty()) {
                m_caps.insert(std::move(cap));
            }
            break;
#if defined(OPENVINO_ARCH_X86_64)
        // RMSNorm::isSupportedOperation() and GatedResidual::isSupportedOperation() check avx2 with the OpenVINO view
        case Type::RMS:
        case Type::GatedResidual:
            m_caps.insert("ov.avx2");
            break;
        // The node code uses the OpenVINO view
        case Type::LLMMLP:
        case Type::QKVProjection:
            m_caps.insert(node.get_input_element_type(0) == ov::element::f16 ? "ov.amx_fp16" : "ov.amx_bf16");
            break;
        case Type::FullyConnected:
        case Type::GatherMatmul:
            if (ov::is_type<ov::op::internal::FullyConnectedCompressed>(&node) ||
                ov::is_type<ov::op::internal::GatherMatmulCompressed>(&node)) {
                collect_compressed_matmul_caps(node);
            }
            break;
#endif
#if !defined(OPENVINO_ARCH_X86_64)
        case Type::RMS:
        case Type::GatedResidual:
        case Type::LLMMLP:
        case Type::QKVProjection:
        case Type::FullyConnected:
        case Type::GatherMatmul:
#endif
        case Type::Unknown:
        case Type::If:
        case Type::Reorder:
        case Type::Input:
        case Type::Output:
        case Type::Eye:
        case Type::Convolution:
        case Type::Deconvolution:
        case Type::Lrn:
        case Type::Pooling:
        case Type::AdaptivePooling:
        case Type::Softmax:
        case Type::Split:
        case Type::Concatenation:
        case Type::Eltwise:
        case Type::MatMul:
        case Type::Reshape:
        case Type::ShapeOf:
        case Type::NonZero:
        case Type::Tile:
        case Type::ROIAlign:
        case Type::ROIAlignRotated:
        case Type::ROIPooling:
        case Type::PSROIPooling:
        case Type::BatchToSpace:
        case Type::DepthToSpace:
        case Type::Pad:
        case Type::Transpose:
        case Type::SpaceToBatch:
        case Type::SpaceToDepth:
        case Type::SparseFillEmptyRows:
        case Type::StridedSlice:
        case Type::MemoryOutput:
        case Type::MemoryInput:
        case Type::RNNCell:
        case Type::RNNSeq:
        case Type::FakeQuantize:
        case Type::BinaryConvolution:
        case Type::DeformableConvolution:
        case Type::TensorIterator:
        case Type::Convert:
        case Type::ColorConvert:
        case Type::Col2Im:
        case Type::MVN:
        case Type::NormalizeL2:
        case Type::ScatterUpdate:
        case Type::ScatterElementsUpdate:
        case Type::ScatterNDUpdate:
        case Type::StringTensorPack:
        case Type::StringTensorUnpack:
        case Type::Interpolate:
        case Type::Reduce:
        case Type::Broadcast:
        case Type::EmbeddingBagPacked:
        case Type::EmbeddingBagOffsets:
        case Type::EmbeddingSegmentsSum:
        case Type::EmbeddingBagPackedSum:
        case Type::EmbeddingBagOffsetsSum:
        case Type::Gather:
        case Type::GatherElements:
        case Type::GatherND:
        case Type::GridSample:
        case Type::OneHot:
        case Type::RegionYolo:
        case Type::Roll:
        case Type::Reference:
        case Type::ShuffleChannels:
        case Type::DFT:
        case Type::RDFT:
        case Type::STFT:
        case Type::ISTFT:
        case Type::Math:
        case Type::CTCLoss:
        case Type::Bucketize:
        case Type::CTCGreedyDecoder:
        case Type::CTCGreedyDecoderSeqLen:
        case Type::CumSum:
        case Type::DetectionOutput:
        case Type::ExperimentalDetectronDetectionOutput:
        case Type::LogSoftmax:
        case Type::TopK:
        case Type::GatherTree:
        case Type::GRN:
        case Type::Range:
        case Type::Proposal:
        case Type::ReorgYolo:
        case Type::ReverseSequence:
        case Type::ExperimentalDetectronTopKROIs:
        case Type::ExperimentalDetectronROIFeatureExtractor:
        case Type::ExperimentalDetectronPriorGridGenerator:
        case Type::ExperimentalDetectronGenerateProposalsSingleImage:
        case Type::ExtractImagePatches:
        case Type::GenerateProposals:
        case Type::Identity:
        case Type::Inverse:
        case Type::NonMaxSuppression:
        case Type::MatrixNms:
        case Type::MulticlassNms:
        case Type::Multinomial:
        case Type::SubModel:
        case Type::PriorBox:
        case Type::PriorBoxClustered:
        case Type::Interaction:
        case Type::RandomUniform:
        case Type::Unique:
        case Type::Ngram:
        case Type::NgramHash:
        case Type::ScaledDotProductAttention:
        case Type::PagedAttention:
        case Type::PaKVReorder:
        case Type::RoPE:
        case Type::CausalMaskPreprocess:
        case Type::SearchSorted:
        case Type::SegmentMax:
        case Type::Histc:
        case Type::LoRA:
        case Type::GatedDeltaNet:
        case Type::PagedGatedDeltaNet:
        case Type::SelectiveSSM:
        case Type::PagedSelectiveSSM:
        case Type::PagedCausalConv1D:
        case Type::QSAIndexer:
        case Type::SparseSDPA:
        case Type::PagedQSAIndexer:
        case Type::SparsePA:
            break;
        }
    }

    void collect_snippets_body_caps([[maybe_unused]] const ov::Node& node) {
#if defined(OPENVINO_ARCH_X86_64)
        if (ov::is_type<ov::op::v0::MatMul>(&node) || ov::is_type<ov::snippets::op::Brgemm>(&node)) {
            for (const auto& input : node.inputs()) {
                const auto precision = input.get_element_type();
                if (precision == ov::element::bf16) {
                    m_caps.insert("brgemm_bf16");
                } else if (precision == ov::element::f16) {
                    m_caps.insert("brgemm_f16");
                } else if (precision == ov::element::i8 || precision == ov::element::u8) {
                    m_caps.insert("brgemm_i8");
                }
            }
        }
#endif
    }

#if defined(OPENVINO_ARCH_X86_64)
    // The compressed matmuls are executed with oneDNN, hence dnnl.avx2.
    // FullyConnected::isSupportedCompressedOperation() additionally checks avx2 with the OpenVINO feature detection,
    // hence ov.avx2 for FullyConnectedCompressed. fp8 weights need an fp8 configuration for the activation precision,
    // which is bf16 also for f32 activations when the inference precision is bf16.
    void collect_compressed_matmul_caps(const ov::Node& node) {
        m_caps.insert("dnnl.avx2");
        if (ov::is_type<ov::op::internal::FullyConnectedCompressed>(&node)) {
            m_caps.insert("ov.avx2");
        }
        const auto weights_precision = node.get_input_element_type(1);
        if (weights_precision == ov::element::f8e4m3 || weights_precision == ov::element::f8e5m2) {
            const auto activation_precision = node.get_input_element_type(0);
            if (activation_precision == ov::element::f16 ||
                (activation_precision == ov::element::f32 && m_config.inferencePrecision == ov::element::f16)) {
                m_caps.insert("fp8_f16");
            } else {
                m_caps.insert("fp8_bf16");
            }
        }
    }
#endif

    const Config& m_config;
    std::set<std::string> m_caps;
    bool m_has_bf16_tensors = false;
    bool m_has_f16_tensors = false;
};

std::vector<std::string> split(const std::string& str, char delim) {
    std::vector<std::string> result;
    if (str.empty()) {
        return result;
    }
    std::string item;
    std::istringstream ss(str);
    while (std::getline(ss, item, delim)) {
        result.push_back(item);
    }
    if (str.back() == delim) {
        result.emplace_back();
    }
    return result;
}

std::string check_caps(const std::string& caps) {
    for (const auto& cap : split(caps, ',')) {
        const auto present = has_capability(cap);
        if (!present.has_value()) {
            return "unknown capability '" + cap + "'";
        }
        if (!present.value()) {
            return "host lacks required capability '" + cap + "'";
        }
    }
    return {};
}

}  // namespace

bool is_openvino_version_compatible(std::string_view version) {
    const auto numbers = version.substr(0, version.find('-'));
    const auto first_dot = numbers.find('.');
    const auto second_dot = numbers.find('.', first_dot == std::string_view::npos ? first_dot : first_dot + 1);
    if (second_dot == std::string_view::npos || numbers.find('.', second_dot + 1) != std::string_view::npos) {
        return false;
    }
    const auto is_number = [](std::string_view str) {
        return !str.empty() && std::all_of(str.begin(), str.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
    };
    if (!is_number(numbers.substr(0, first_dot)) ||
        !is_number(numbers.substr(first_dot + 1, second_dot - first_dot - 1)) ||
        !is_number(numbers.substr(second_dot + 1))) {
        return false;
    }
    // Internal operations stay compatible across minor and patch versions of the same major version. Developers must
    // not break the compatibility of internal operations within a major version: any incompatible change, including
    // adding new internal operations, may only be introduced together with a major version change.
    return numbers.substr(0, first_dot) == std::to_string(OPENVINO_VERSION_MAJOR);
}

std::string build_runtime_requirements(const std::shared_ptr<const ov::Model>& model, const Config& config) {
    RequirementsCollector collector(config);
    collector.collect(model);

    std::ostringstream ss;
    ss << "meta=" << meta_version << ";ov=" << runtime_version() << ";arch=" << cpu_architecture()
       << ";caps=" << collector.caps();
    return ss.str();
}

namespace {

constexpr const char* producer_info_key = "intel_cpu_producer_info";
constexpr const char* producer_precision_key = "INFERENCE_PRECISION_HINT";
constexpr const char* producer_capabilities_key = "HOST_CAPABILITIES";

std::set<std::string> host_capabilities() {
    std::set<std::string> result;
    for (const auto& [name, predicate] : capabilities()) {
        if (predicate()) {
            result.insert(name);
        }
    }
    return result;
}

std::optional<std::string> producer_info(const ov::Model& model, const char* key) {
    if (!model.has_rt_info(producer_info_key)) {
        return std::nullopt;
    }
    const auto& info = model.get_rt_info<ov::AnyMap>(producer_info_key);
    const auto it = info.find(key);
    if (it == info.end()) {
        return std::nullopt;
    }
    return it->second.as<std::string>();
}

}  // namespace

void store_producer_info(ov::Model& model, const Config& config) {
    std::ostringstream caps;
    for (const auto& cap : host_capabilities()) {
        caps << (caps.tellp() == 0 ? "" : ",") << cap;
    }
    model.set_rt_info(ov::AnyMap{{producer_precision_key, config.inferencePrecision.to_string()},
                                 {producer_capabilities_key, caps.str()}},
                      producer_info_key);
}

std::optional<ov::element::Type> apply_producer_precision(const ov::Model& model, Config& config) {
    const auto stored = producer_info(model, producer_precision_key);
    if (!stored.has_value()) {
        return std::nullopt;  // blob of an older producer: the host default applies
    }
    const ov::element::Type precision(stored.value());
    ov::element::Type effective;
    if (precision == ov::element::bf16 || precision == ov::element::f16) {
        // same fallback as for an explicitly requested precision (Config::readProperties)
        effective = hasHardwareSupport(precision) ? precision : ov::element::f32;
    } else if (precision == ov::element::f32 || precision == ov::element::dynamic) {
        effective = precision;
    } else {
        OPENVINO_THROW("[CPU] Cannot import compiled blob: invalid stored inference precision ", stored.value());
    }
    // config.inferencePrecision is the request as resolved on this host (e.g. bf16 -> f32 without bf16 support), so
    // a request that this host would have resolved to the stored precision anyway is not a conflict
    const auto requested = config.inferencePrecision;
    config.inferencePrecision = effective;
    if (config.inferencePrecisionSetExplicitly && requested != effective) {
        return requested;
    }
    return std::nullopt;
}

std::vector<std::string> capabilities_missing_on_producer(const ov::Model& model) {
    const auto stored = producer_info(model, producer_capabilities_key);
    if (!stored.has_value()) {
        return {};
    }
    const auto producer_caps = split(stored.value(), ',');
    std::vector<std::string> missing;
    for (const auto& cap : host_capabilities()) {
        if (std::find(producer_caps.begin(), producer_caps.end(), cap) == producer_caps.end()) {
            missing.push_back(cap);
        }
    }
    return missing;
}

std::string check_runtime_requirements(const std::string& requirements) {
    std::map<std::string, std::string> fields;
    for (const auto& field : split(requirements, ';')) {
        const auto pos = field.find('=');
        if (pos == std::string::npos || !fields.emplace(field.substr(0, pos), field.substr(pos + 1)).second) {
            return "malformed requirements field '" + field + "'";
        }
    }

    const auto meta = fields.find("meta");
    if (meta == fields.end() || meta->second != meta_version) {
        return "unsupported requirements format (expected meta=" + std::string(meta_version) + ")";
    }
    for (const auto& [key, value] : fields) {
        if (key != "meta" && key != "ov" && key != "arch" && key != "caps") {
            return "unknown requirements field '" + key + "'";
        }
    }
    for (const auto* key : {"ov", "arch", "caps"}) {
        if (fields.count(key) == 0) {
            return std::string("missing requirements field '") + key + "'";
        }
    }

    if (!is_openvino_version_compatible(fields["ov"])) {
        return "blob was produced by OpenVINO " + fields["ov"] + ", which is not compatible with the current version " +
               runtime_version();
    }

    if (fields["arch"] != cpu_architecture()) {
        return "blob was produced for " + fields["arch"] + " architecture";
    }

    return check_caps(fields["caps"]);
}

bool is_runtime_requirements_compatible(const std::string& requirements) {
    return check_runtime_requirements(requirements).empty();
}

}  // namespace ov::intel_cpu
