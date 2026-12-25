// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <numbers>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ttwt/common/signal_extension.hpp"
#include "ttwt/generated/wavelet_schemes/scheme_dispatch.hpp"
#include "ttwt/planner/plan_2d.hpp"
#include "ttwt/planner/inverse_plan.hpp"
#include "ttwt/planner/static_scheme.hpp"

namespace {

namespace wavelet = ttwt::operations::wavelet;

struct PlannerTestScheme {
  static constexpr uint32_t tap_size = 2;
  static constexpr int32_t delay_even = 0;
  static constexpr int32_t delay_odd = 1;
  static constexpr uint32_t num_steps = 5;

  template <std::size_t I> struct step;
};

template <wavelet::BoundaryMode Mode, size_t Size>
float extended_value(const int32_t index, const std::array<float, Size> &source) {
  const auto extended = wavelet::make_extended_index_i32<Mode>(index, source.size());
  return wavelet::evaluate_extended_index_i32<Mode>(
      extended, source.size(), [&](const uint32_t source_index) { return source[source_index]; });
}

template <> struct PlannerTestScheme::step<0> {
  using type = wavelet::StaticStep<wavelet::StepType::kPredict, 0, 0x3f800000U>;
};

template <> struct PlannerTestScheme::step<1> {
  using type = wavelet::StaticStep<wavelet::StepType::kSwap, 0>;
};

template <> struct PlannerTestScheme::step<2> {
  using type = wavelet::StaticStep<wavelet::StepType::kPredict, 0, 0xbf000000U>;
};

template <> struct PlannerTestScheme::step<3> {
  using type = wavelet::StaticStep<wavelet::StepType::kScaleEven, 0, 0x3f3504f3U>;
};

template <> struct PlannerTestScheme::step<4> {
  using type = wavelet::StaticStep<wavelet::StepType::kScaleOdd, 0, 0xbfb504f3U>;
};

using CpuStreams = std::array<std::vector<float>, 3>;

struct CpuCoefficients {
  std::vector<float> approximation;
  std::vector<float> detail;
};

[[nodiscard]] size_t stream_index(const wavelet::StorageSlot slot) {
  return static_cast<size_t>(slot);
}

template <typename Scheme, size_t Index = 0>
void execute_forward_routes(const wavelet::LiftingForwardPlan &plan, CpuStreams &streams,
                            CpuCoefficients &coefficients) {
  if constexpr (Index < Scheme::num_steps) {
    using Step = wavelet::SchemeStep<Scheme, Index>;
    const auto &route = plan.routes[Index];
    if constexpr (Step::type != wavelet::StepType::kSwap) {
      const auto &source = streams[stream_index(route.source.slot)];
      const auto &base = streams[stream_index(route.base.slot)];
      std::vector<float> output(route.output_length);
      for (size_t index = 0; index < route.output_length; ++index) {
        if constexpr (wavelet::is_predict_update_step(Step::type)) {
          float value = base[route.base_offset + index];
          for (size_t coefficient = 0; coefficient < Step::k; ++coefficient) {
            value += std::bit_cast<float>(Step::coeff_bits[coefficient]) *
                     source[route.source_offset + index + coefficient];
          }
          output[index] = value;
        } else {
          output[index] =
              source[route.source_offset + index] * std::bit_cast<float>(Step::coeff_bits[0]);
        }
      }
      streams[stream_index(route.output.slot)] = std::move(output);
      if (route.output.storage == wavelet::RouteOutputStorage::kFinalEvenDram) {
        coefficients.approximation = streams[stream_index(route.output.slot)];
      } else if (route.output.storage == wavelet::RouteOutputStorage::kFinalOddDram) {
        coefficients.detail = streams[stream_index(route.output.slot)];
      }
    }
    execute_forward_routes<Scheme, Index + 1>(plan, streams, coefficients);
  }
}

template <typename Scheme, size_t Index = 0>
void append_predict_update_coefficients(std::vector<std::vector<float>> &coefficients) {
  if constexpr (Index < Scheme::num_steps) {
    using Step = wavelet::SchemeStep<Scheme, Index>;
    if constexpr (wavelet::is_predict_update_step(Step::type)) {
      std::vector<float> step_coefficients;
      step_coefficients.reserve(Step::k);
      for (const uint32_t bits : Step::coeff_bits) {
        step_coefficients.push_back(std::bit_cast<float>(bits));
      }
      coefficients.push_back(std::move(step_coefficients));
    }
    append_predict_update_coefficients<Scheme, Index + 1>(coefficients);
  }
}

template <typename Scheme, size_t Index = 0>
[[nodiscard]] float scale_coefficient(const wavelet::StepType scale_type) {
  if constexpr (Index < Scheme::num_steps) {
    using Step = wavelet::SchemeStep<Scheme, Index>;
    if constexpr (wavelet::is_scale_step(Step::type)) {
      if (Step::type == scale_type) {
        return std::bit_cast<float>(Step::coeff_bits[0]);
      }
    }
    return scale_coefficient<Scheme, Index + 1>(scale_type);
  }
  return 1.0F;
}

template <typename Scheme>
[[nodiscard]] CpuCoefficients cpu_forward(const std::vector<float> &input) {
  const auto plan = wavelet::make_forward_lifting_plan<Scheme>(
      wavelet::SignalBuffer{.length = input.size()}, wavelet::BoundaryMode::kSymmetric);
  CpuStreams streams;
  const size_t padded_length = plan.preprocess_layout.padded_length();
  streams[stream_index(wavelet::StorageSlot::kA)].reserve(
      plan.preprocess_layout.output.even.length);
  streams[stream_index(wavelet::StorageSlot::kB)].reserve(plan.preprocess_layout.output.odd.length);
  for (size_t index = 0; index < padded_length; ++index) {
    const int32_t source_index =
        static_cast<int32_t>(index) - static_cast<int32_t>(plan.preprocess_layout.pad_config.left);
    const auto extended = wavelet::make_extended_index_i32<wavelet::BoundaryMode::kSymmetric>(
        source_index, input.size());
    const float value = wavelet::evaluate_extended_index_i32<wavelet::BoundaryMode::kSymmetric>(
        extended, input.size(), [&](const uint32_t source) { return input[source]; });
    streams[stream_index(index % 2 == 0 ? wavelet::StorageSlot::kA : wavelet::StorageSlot::kB)]
        .push_back(value);
  }
  CpuCoefficients coefficients;
  execute_forward_routes<Scheme>(plan, streams, coefficients);
  return coefficients;
}

template <typename Scheme>
[[nodiscard]] std::vector<float> cpu_inverse(const CpuCoefficients &coefficients,
                                             const size_t output_length) {
  const auto inverse = wavelet::make_inverse_lifting_plan<Scheme>(
      output_length, coefficients.approximation.size(), wavelet::BoundaryMode::kSymmetric);
  const auto chunk = wavelet::inverse_detail::build_chunk(
      inverse, wavelet::IndexInterval{.begin = 0, .end = output_length});
  CpuStreams streams;
  streams[stream_index(wavelet::StorageSlot::kA)] =
      std::vector<float>(coefficients.approximation.begin() + chunk.canonical_approximation.begin,
                         coefficients.approximation.begin() + chunk.canonical_approximation.end);
  streams[stream_index(wavelet::StorageSlot::kB)] =
      std::vector<float>(coefficients.detail.begin() + chunk.canonical_detail.begin,
                         coefficients.detail.begin() + chunk.canonical_detail.end);

  const float even_scale = scale_coefficient<Scheme>(wavelet::StepType::kScaleEven);
  const float odd_scale = scale_coefficient<Scheme>(wavelet::StepType::kScaleOdd);
  for (float &value : streams[stream_index(wavelet::StorageSlot::kA)]) {
    value /= even_scale;
  }
  for (float &value : streams[stream_index(wavelet::StorageSlot::kB)]) {
    value /= odd_scale;
  }

  std::vector<std::vector<float>> step_coefficients;
  append_predict_update_coefficients<Scheme>(step_coefficients);
  size_t coefficient_index = step_coefficients.size();
  for (const auto &route : chunk.routes) {
    const auto &source = streams[stream_index(route.source.slot)];
    const auto &base = streams[stream_index(route.base.slot)];
    const auto &route_coefficients = step_coefficients[--coefficient_index];
    std::vector<float> output(route.output_length);
    for (size_t index = 0; index < route.output_length; ++index) {
      float value = base[route.base_offset_elements + index];
      for (size_t coefficient = 0; coefficient < route_coefficients.size(); ++coefficient) {
        value -= route_coefficients[coefficient] *
                 source[route.source_offset_elements + index + coefficient];
      }
      output[index] = value;
    }
    streams[stream_index(route.output.slot)] = std::move(output);
  }

  std::vector<float> output(output_length);
  const size_t left_pad = inverse.forward_trace.preprocess_layout.pad_config.left;
  for (size_t index = 0; index < output.size(); ++index) {
    const size_t padded_index = index + left_pad;
    const bool even = padded_index % 2 == 0;
    const auto interval = even ? chunk.reconstructed_even : chunk.reconstructed_odd;
    const size_t offset = even ? chunk.final_even_offset_elements : chunk.final_odd_offset_elements;
    const auto stream = even ? chunk.final_even : chunk.final_odd;
    output[index] = streams[stream_index(stream.slot)][offset + padded_index / 2 - interval.begin];
  }
  return output;
}

void expect_values_near(const std::vector<float> &actual, const std::vector<float> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t index = 0; index < expected.size(); ++index) {
    EXPECT_NEAR(actual[index], expected[index], 1.0e-5F);
  }
}

TEST(WaveletPlanner, BoundaryExtensionCoversAllSupportedModes) {
  constexpr std::array<float, 4> source = {1.0F, 2.0F, 3.0F, 4.0F};
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kZero>(-1, source), 0.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kZero>(4, source), 0.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kConstant>(-9, source), 1.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kConstant>(12, source), 4.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kSymmetric>(-9, source), 1.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kSymmetric>(12, source), 4.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kReflect>(-7, source), 2.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kReflect>(10, source), 3.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kPeriodic>(-9, source), 4.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kPeriodic>(12, source), 1.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kSmooth>(-3, source), -2.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kSmooth>(6, source), 7.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntisymmetric>(-9, source), -1.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntisymmetric>(12, source), -4.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntireflect>(-7, source), -6.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntireflect>(10, source), 11.0F);

  constexpr std::array<float, 1> singleton = {7.0F};
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kReflect>(-17, singleton), 7.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kSmooth>(17, singleton), 7.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntireflect>(-17, singleton), 7.0F);

  constexpr std::array<float, 2> pair = {1.0F, 2.0F};
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kReflect>(-3, pair), 2.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kReflect>(4, pair), 1.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntireflect>(-3, pair), -2.0F);
  EXPECT_EQ(extended_value<wavelet::BoundaryMode::kAntireflect>(4, pair), 5.0F);

  const auto empty = wavelet::make_extended_index_i32<wavelet::BoundaryMode::kAntireflect>(5, 0);
  EXPECT_EQ(empty.source_index, 0U);
  EXPECT_EQ(empty.operation, wavelet::ExtensionOperation::kZero);

  constexpr int32_t minimum = std::numeric_limits<int32_t>::min();
  EXPECT_EQ(wavelet::extension_positive_mod_i32(minimum, 6), 4U);
  const auto minimum_antireflect = wavelet::make_antireflect_index_i32(minimum, source.size());
  EXPECT_EQ(minimum_antireflect.source_index, 2U);
  EXPECT_EQ(minimum_antireflect.period_quotient, -357913942);
  EXPECT_TRUE(minimum_antireflect.reflected);

  const auto wrapped =
      wavelet::make_extended_index_i32<wavelet::BoundaryMode::kAntireflect>(10, source.size());
  std::vector<uint32_t> visited;
  wavelet::visit_extended_source_indices_i32<wavelet::BoundaryMode::kAntireflect>(
      wrapped, source.size(), [&](const uint32_t index) { visited.push_back(index); });
  EXPECT_EQ(visited, (std::vector<uint32_t>{2, 0, 3}));
}

TEST(WaveletPlanner, HaarSymmetricMatchesPyWaveletsAndRoundTripsEvenAndOddLengths) {
  constexpr float sqrt2 = std::numbers::sqrt2_v<float>;
  const std::array inputs = {
      std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F},
      std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F},
  };
  const std::array expected_approximation = {
      std::vector<float>{3.0F / sqrt2, 7.0F / sqrt2, 11.0F / sqrt2},
      std::vector<float>{3.0F / sqrt2, 7.0F / sqrt2, 10.0F / sqrt2},
  };
  const std::array expected_detail = {
      std::vector<float>{-1.0F / sqrt2, -1.0F / sqrt2, -1.0F / sqrt2},
      std::vector<float>{-1.0F / sqrt2, -1.0F / sqrt2, 0.0F},
  };

  for (size_t index = 0; index < inputs.size(); ++index) {
    const CpuCoefficients coefficients = cpu_forward<PlannerTestScheme>(inputs[index]);
    expect_values_near(coefficients.approximation, expected_approximation[index]);
    expect_values_near(coefficients.detail, expected_detail[index]);
    expect_values_near(cpu_inverse<PlannerTestScheme>(coefficients, inputs[index].size()),
                       inputs[index]);
  }
}

TEST(WaveletPlanner, HaarSymmetricTwoDimensionalApproximationMatchesPyWavelets) {
  constexpr size_t side = 4;
  const std::array<float, side * side> input = {
      1.0F, 2.0F,  3.0F,  4.0F,  5.0F,  6.0F,  7.0F,  8.0F,
      9.0F, 10.0F, 11.0F, 12.0F, 13.0F, 14.0F, 15.0F, 16.0F,
  };
  std::array<std::vector<float>, side> low_rows;
  for (size_t row = 0; row < side; ++row) {
    low_rows[row] =
        cpu_forward<PlannerTestScheme>(
            std::vector<float>(input.begin() + row * side, input.begin() + (row + 1) * side))
            .approximation;
  }

  std::array<std::vector<float>, 2> low_columns;
  for (size_t column = 0; column < low_rows.front().size(); ++column) {
    std::vector<float> values(side);
    for (size_t row = 0; row < side; ++row) {
      values[row] = low_rows[row][column];
    }
    low_columns[column] = cpu_forward<PlannerTestScheme>(values).approximation;
  }
  std::vector<float> approximation;
  for (size_t row = 0; row < low_columns.front().size(); ++row) {
    for (const auto &column : low_columns) {
      approximation.push_back(column[row]);
    }
  }
  expect_values_near(approximation, {7.0F, 11.0F, 23.0F, 27.0F});
}

void check_chunks(const auto &plan, size_t stride, size_t expected, size_t width = 1) {
  using namespace wavelet::frame_protocol;
  ASSERT_EQ(plan.chunk_words.size(), plan.chunk_count * stride);
  size_t end = 0;
  for (size_t i = 0; i < plan.chunk_words.size(); i += stride) {
    const auto *words = plan.chunk_words.data() + i;
    EXPECT_EQ(words[kOutBegin], end);
    EXPECT_GT(words[kOutLength], 0U);
    end += words[kOutLength];
    EXPECT_LE(uint64_t{words[kInitDatum0]} + width * words[kInitLength0], plan.total_datums);
    EXPECT_LE(uint64_t{words[kInitDatum1]} + width * words[kInitLength1], plan.total_datums);
  }
  EXPECT_EQ(end, expected);
}

TEST(WaveletPlanner, CatalogChunksCoverEveryOutputOnce) {
  using namespace wavelet;
  for (const auto &scheme : kSchemeInfos) {
    SCOPED_TRACE(scheme.name);
    dispatch_scheme(scheme.name, [&]<typename Scheme>() {
      constexpr int even = Scheme::delay_even;
      constexpr int odd = Scheme::delay_odd;
      for (size_t n : {33, 512, 65537}) {
        SCOPED_TRACE(n);
        const size_t c = (n + scheme.tap_size - 1) / 2;
        const auto inverse = make_inverse_lifting_plan<Scheme>(n, tt::round_up(c, size_t{256}),
                                                               BoundaryMode::kSmooth, 256);
        const auto &forward = inverse.forward_trace;
        constexpr uint64_t budget = 320 * 1024;
        check_chunks(make_forward_frame_plan(forward, even, odd, 8, 8, budget),
                     frame_protocol::kChunkWordCount, c);
        check_chunks(make_inverse_frame_plan(inverse, even, odd, 8, 8, budget),
                     frame_protocol::kChunkWordCount, n);
        constexpr auto strip = plan_2d_protocol::kStripWidth;
        check_chunks(make_forward_axis_plan(forward, even, odd, 512, strip, 1),
                     plan_2d_protocol::kChunkWords, c, strip);
        check_chunks(make_inverse_axis_plan(inverse, even, odd, 512, strip, 1),
                     plan_2d_protocol::kChunkWords, n, strip);
        check_chunks(make_forward_axis_plan(forward, even, odd, c, 1, 2),
                     plan_2d_protocol::kChunkWords, c);
        check_chunks(make_inverse_axis_plan(inverse, even, odd, n, 1, 2),
                     plan_2d_protocol::kChunkWords, n);
      }
    });
  }
}

TEST(WaveletPlanner, ForwardPlanEnforcesStickAndSignedIndexContracts) {
  EXPECT_ANY_THROW({
    [[maybe_unused]] const auto plan =
        wavelet::make_forward_lifting_plan<PlannerTestScheme>(wavelet::SignalBuffer{
            .length = 64,
            .stick_width = 16,
            .element_size_bytes = sizeof(float),
        });
  });

  constexpr size_t maximum_length = static_cast<size_t>(wavelet::kMaxSignedDeviceIndex) - 2;
  EXPECT_NO_THROW({
    [[maybe_unused]] const auto plan =
        wavelet::make_forward_lifting_plan<PlannerTestScheme>(wavelet::SignalBuffer{
            .length = maximum_length,
            .stick_width = wavelet::kStickWidth,
            .element_size_bytes = sizeof(float),
        });
  });
  EXPECT_ANY_THROW({
    [[maybe_unused]] const auto plan =
        wavelet::make_forward_lifting_plan<PlannerTestScheme>(wavelet::SignalBuffer{
            .length = maximum_length + 1,
            .stick_width = wavelet::kStickWidth,
            .element_size_bytes = sizeof(float),
        });
  });
}

} // namespace
