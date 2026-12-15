// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/gather_weights_decompression.hpp"

#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace ov::test;

namespace {

TEST_P(GatherWeightsDecompression, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

const std::vector<ov::element::Type> output_precisions = {ov::element::f32, ov::element::f16};
const std::vector<ov::element::Type> weights_precisions = {ov::element::u8,
                                                           ov::element::i8,
                                                           ov::element::u4,
                                                           ov::element::i4};
const std::vector<GatherDecompressionShapeParams> input_shapes_basic = {
    {{2, 5}, {{-1, -1}, {{2, 3}}}, 0, 0},
    {{15, 32}, {{-1, -1}, {{2, 3}}}, 1, 0, 16},
    {{15, 32}, {{-1, -1}, {{2, 3}}}, 0, 0, 16},
    {{2, 5}, {{}, {{2, 3}}}, 1, -1},
    {{15, 16, 2}, {{-1, -1}, {{2, 3}}}, 0, 0},
};
const std::vector<ov::test::utils::DecompressionType> decompression_multiply_types = {
    ov::test::utils::DecompressionType::scalar,
    ov::test::utils::DecompressionType::full,
};
const std::vector<ov::test::utils::DecompressionType> decompression_subtract_types = {
    ov::test::utils::DecompressionType::empty,
    ov::test::utils::DecompressionType::scalar,
    ov::test::utils::DecompressionType::full,
};
const std::vector<bool> reshape_on_decompression = {true, false};

INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeights_basic,
                         GatherWeightsDecompression,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn(input_shapes_basic),
                                            ::testing::ValuesIn(weights_precisions),
                                            ::testing::ValuesIn(output_precisions),
                                            ::testing::ValuesIn(decompression_multiply_types),
                                            ::testing::ValuesIn(decompression_subtract_types),
                                            ::testing::ValuesIn(reshape_on_decompression)),
                         GatherWeightsDecompression::get_test_case_name);

// u3 (8 values in 3 bytes, an element may straddle two bytes): rows whose bit offset is not byte aligned (row length
// 5), per-row scales, group sizes 16 and multiples of 32, 3D tables and gathering along a non-zero axis.
const std::vector<GatherDecompressionShapeParams> input_shapes_u3 = {
    {{2, 5}, {{-1, -1}, {{2, 3}}}, 0, 0},
    {{15, 32}, {{-1, -1}, {{2, 3}}}, 1, 0, 16},
    {{15, 32}, {{-1, -1}, {{2, 3}}}, 0, 0, 16},
    {{2, 5}, {{}, {{2, 3}}}, 1, -1},
    {{15, 16, 2}, {{-1, -1}, {{2, 3}}}, 0, 0},
    {{17, 48}, {{-1, -1}, {{1, 7}}}, 0, 0},
    {{17, 48}, {{-1, -1}, {{1, 7}}}, 0, 0, 16},
    {{16, 96}, {{-1, -1}, {{2, 5}}}, 0, 0, 32},
    {{16, 128}, {{-1, -1}, {{2, 5}}}, 0, 0, 64},
};
const std::vector<ov::element::Type> output_precisions_u3 = {ov::element::f32, ov::element::f16, ov::element::bf16};

// Checks that the runtime Gather reads the u3 table itself. The executable node count of the shared check does not
// apply here: f16/bf16 scales and zero points get a Reorder to f32, and an f16 inference precision adds an output
// Convert, as for the other compressed types.
class GatherWeightsDecompressionU3 : public GatherWeightsDecompression {
public:
    void check_results() {
        size_t gather_count = 0;
        for (const auto& n : compiledModel.get_runtime_model()->get_ordered_ops()) {
            if (n->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>() == "Gather") {
                ASSERT_EQ(n->get_input_element_type(0), ov::element::u3) << n->get_friendly_name();
                gather_count++;
            }
        }
        EXPECT_EQ(gather_count, 1U);
    }
};

TEST_P(GatherWeightsDecompressionU3, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeights_u3,
                         GatherWeightsDecompressionU3,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn(input_shapes_u3),
                                            ::testing::Values(ov::element::u3),
                                            ::testing::ValuesIn(output_precisions_u3),
                                            ::testing::ValuesIn(decompression_multiply_types),
                                            ::testing::ValuesIn(decompression_subtract_types),
                                            ::testing::ValuesIn(reshape_on_decompression)),
                         GatherWeightsDecompression::get_test_case_name);

// The same u3 subgraphs with an explicit inference precision hint. The hint is ignored on hardware without native
// support of the type, then the case runs in f32.
template <ov::element::Type_t InferencePrecision>
class GatherWeightsDecompressionInferencePrecision : public GatherWeightsDecompressionU3 {
protected:
    void SetUp() override {
        GatherWeightsDecompressionU3::SetUp();
        configuration.insert({ov::hint::inference_precision.name(), ov::element::Type(InferencePrecision)});
    }
};
using GatherWeightsDecompressionInferenceF32 = GatherWeightsDecompressionInferencePrecision<ov::element::Type_t::f32>;
using GatherWeightsDecompressionInferenceBF16 = GatherWeightsDecompressionInferencePrecision<ov::element::Type_t::bf16>;
using GatherWeightsDecompressionInferenceF16 = GatherWeightsDecompressionInferencePrecision<ov::element::Type_t::f16>;

TEST_P(GatherWeightsDecompressionInferenceF32, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}
TEST_P(GatherWeightsDecompressionInferenceBF16, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}
TEST_P(GatherWeightsDecompressionInferenceF16, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}

const auto gather_u3_inference_precision_params =
    ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_CPU),
                       ::testing::ValuesIn(input_shapes_u3),
                       ::testing::Values(ov::element::u3),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(ov::test::utils::DecompressionType::full),
                       ::testing::ValuesIn(decompression_subtract_types),
                       ::testing::Values(true));

INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeights_u3_infer_f32,
                         GatherWeightsDecompressionInferenceF32,
                         gather_u3_inference_precision_params,
                         GatherWeightsDecompression::get_test_case_name);
INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeights_u3_infer_bf16,
                         GatherWeightsDecompressionInferenceBF16,
                         gather_u3_inference_precision_params,
                         GatherWeightsDecompression::get_test_case_name);
INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeights_u3_infer_f16,
                         GatherWeightsDecompressionInferenceF16,
                         gather_u3_inference_precision_params,
                         GatherWeightsDecompression::get_test_case_name);

// fp16/bf16 constant + convert(16bit to f32) + gather to gather(f16/bf16 input and f32 output)
TEST_P(GatherWeightsDecompressionWithoutScale, CompareWithRefs) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    run();
    check_results();
}
const std::vector<ov::element::Type> weights_precisions_wo_scale = {ov::element::f16, ov::element::bf16};
const std::vector<ov::element::Type> output_precisions_wo_scale = {ov::element::f32, ov::element::f16, ov::element::bf16};

INSTANTIATE_TEST_SUITE_P(smoke_GatherCompressedWeightsWithoutScale_basic,
                         GatherWeightsDecompressionWithoutScale,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn(input_shapes_basic),
                                            ::testing::ValuesIn(weights_precisions_wo_scale),
                                            ::testing::ValuesIn(output_precisions_wo_scale)),
                         GatherWeightsDecompressionWithoutScale::get_test_case_name);

}  // namespace
