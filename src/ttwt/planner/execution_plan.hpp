// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tt_stl/assert.hpp>
#include <tuple>
#include <utility>
#include <vector>

#include "tt-metalium/math.hpp"
#include "ttwt/common/signal.hpp"
#include "ttwt/common/storage_contract.hpp"
#include "ttwt/device/protocol/lwt_config.hpp"
#include "ttwt/planner/plan.hpp"

namespace ttwt::operations::wavelet {

struct IndexInterval {
  size_t begin{0};
  size_t end{0};

  [[nodiscard]] constexpr bool empty() const noexcept { return begin == end; }
  [[nodiscard]] constexpr size_t length() const noexcept { return end - begin; }
};

struct AxisRequiredStreams {
  IndexInterval even{};
  IndexInterval odd{};
};

struct LwtStepRoute {
  StepType type{StepType::kPredict};
  StreamRef source{};
  StreamRef base{};
  RouteOutputRef output{};
  size_t source_storage_length{0};
  size_t base_storage_length{0};
  size_t source_offset_elements{0};
  size_t base_offset_elements{0};
  uint32_t source_left_pad_elements{0};
  size_t output_length{0};
  size_t output_offset_elements{0};
};

namespace execution_detail {

using RequiredStreams = AxisRequiredStreams;

struct StoredStream {
  StorageSlot slot{StorageSlot::kA};
  IndexInterval storage{};
};

struct TerminalScaleInline {
  size_t predict_update_route_index{0};
  StepType scale_type{StepType::kScaleEven};
  RouteOutputStorage final_storage{RouteOutputStorage::kFinalEvenDram};
};

[[nodiscard]] constexpr bool contains(const IndexInterval outer,
                                      const IndexInterval inner) noexcept {
  return inner.empty() || (outer.begin <= inner.begin && inner.end <= outer.end);
}

[[nodiscard]] constexpr IndexInterval hull(const IndexInterval lhs,
                                           const IndexInterval rhs) noexcept {
  if (lhs.empty()) {
    return rhs;
  }
  if (rhs.empty()) {
    return lhs;
  }
  return IndexInterval{.begin = std::min(lhs.begin, rhs.begin), .end = std::max(lhs.end, rhs.end)};
}

[[nodiscard]] inline IndexInterval translated(const IndexInterval interval,
                                              const size_t left_offset,
                                              const size_t right_expansion = 0) {
  if (interval.empty()) {
    return interval;
  }
  TT_FATAL(interval.begin <= std::numeric_limits<size_t>::max() - left_offset &&
               interval.end <= std::numeric_limits<size_t>::max() - left_offset - right_expansion,
           "LWT dependency interval translation overflows size_t");
  return IndexInterval{
      .begin = interval.begin + left_offset,
      .end = interval.end + left_offset + right_expansion,
  };
}

inline void validate_interval(const IndexInterval interval, const size_t stream_length,
                              const char *label) {
  TT_FATAL(interval.begin <= interval.end, "{} LWT interval is inverted", label);
  TT_FATAL(interval.end <= stream_length, "{} LWT interval [{}, {}) exceeds stream length {}",
           label, interval.begin, interval.end, stream_length);
}

[[nodiscard]] inline uint32_t coefficient_count(const LiftingStepRoute &route) {
  TT_FATAL(route.source_left_pad <= device_protocol::kStepCoeffCapacity,
           "Lifting route left pad {} exceeds coefficient capacity {}", route.source_left_pad,
           device_protocol::kStepCoeffCapacity);
  const uint32_t count = device_protocol::kStepCoeffCapacity - route.source_left_pad;
  TT_FATAL(count > 0, "Predict/update LWT route has no coefficients");
  return count;
}

[[nodiscard]] inline TerminalScaleInline terminal_scale_inline(const LiftingForwardPlan &plan) {
  TT_FATAL(plan.routes.size() >= 3,
           "LWT terminal-scale inline path requires a predict/update and two scales");

  size_t predict_update_route_index = plan.routes.size();
  for (size_t reverse_index = plan.routes.size() - 2; reverse_index > 0; --reverse_index) {
    const size_t route_index = reverse_index - 1;
    if (is_predict_update_step(plan.routes[route_index].type)) {
      predict_update_route_index = route_index;
      break;
    }
  }
  TT_FATAL(predict_update_route_index < plan.routes.size(),
           "LWT terminal-scale inline path could not find a predict/update route");

  bool final_even = plan.routes[predict_update_route_index].type == StepType::kUpdate;
  for (size_t route_index = predict_update_route_index + 1; route_index + 2 < plan.routes.size();
       ++route_index) {
    TT_FATAL(plan.routes[route_index].type == StepType::kSwap,
             "Only metadata swaps may follow the final predict/update before terminal scales");
    final_even = !final_even;
  }

  const StepType scale_type = final_even ? StepType::kScaleEven : StepType::kScaleOdd;
  const auto final_storage =
      final_even ? RouteOutputStorage::kFinalEvenDram : RouteOutputStorage::kFinalOddDram;
  const bool scale_exists =
      std::any_of(plan.routes.end() - 2, plan.routes.end(),
                  [scale_type](const LiftingStepRoute &route) { return route.type == scale_type; });
  TT_FATAL(scale_exists, "LWT inline terminal scale is missing from the forward plan");
  return TerminalScaleInline{
      .predict_update_route_index = predict_update_route_index,
      .scale_type = scale_type,
      .final_storage = final_storage,
  };
}

[[nodiscard]] inline std::vector<RequiredStreams>
backpropagate_requirements(const LiftingForwardPlan &plan, const IndexInterval final_even,
                           const IndexInterval final_odd, const size_t closure_extent = 0) {
  const auto close_interval = [closure_extent](const IndexInterval interval,
                                               const size_t stream_length) {
    if (closure_extent == 0 || interval.empty()) {
      return interval;
    }
    const size_t begin = tt::round_down(interval.begin, closure_extent);
    const size_t rounded_end =
        interval.end > std::numeric_limits<size_t>::max() - (closure_extent - 1)
            ? stream_length
            : tt::round_up(interval.end, closure_extent);
    return IndexInterval{.begin = begin, .end = std::min(rounded_end, stream_length)};
  };
  std::vector<RequiredStreams> required(plan.routes.size() + 1);

  size_t even_length = plan.final_even_length;
  size_t odd_length = plan.final_odd_length;
  validate_interval(final_even, even_length, "final even");
  validate_interval(final_odd, odd_length, "final odd");
  required.back() = RequiredStreams{
      .even = close_interval(final_even, even_length),
      .odd = close_interval(final_odd, odd_length),
  };

  for (size_t reverse_index = plan.routes.size(); reverse_index > 0; --reverse_index) {
    const size_t route_index = reverse_index - 1;
    const auto &route = plan.routes[route_index];
    const RequiredStreams after = required[route_index + 1];
    validate_interval(after.even, even_length, "required even after route");
    validate_interval(after.odd, odd_length, "required odd after route");

    RequiredStreams before{};
    switch (route.type) {
    case StepType::kPredict: {
      TT_FATAL(even_length == route.source_length && odd_length == route.output_length,
               "Predict route length state is inconsistent with the forward plan");
      const uint32_t k = coefficient_count(route);
      before.even =
          hull(after.even, translated(after.odd, route.source_offset, static_cast<size_t>(k - 1)));
      before.odd = translated(after.odd, route.base_offset);
      even_length = route.source_length;
      odd_length = route.base_length;
      break;
    }
    case StepType::kUpdate: {
      TT_FATAL(odd_length == route.source_length && even_length == route.output_length,
               "Update route length state is inconsistent with the forward plan");
      const uint32_t k = coefficient_count(route);
      before.even = translated(after.even, route.base_offset);
      before.odd =
          hull(after.odd, translated(after.even, route.source_offset, static_cast<size_t>(k - 1)));
      even_length = route.base_length;
      odd_length = route.source_length;
      break;
    }
    case StepType::kScaleEven: {
      TT_FATAL(even_length == route.output_length, "Scale-even output length is inconsistent");
      before.even = translated(after.even, route.source_offset);
      before.odd = after.odd;
      even_length = route.source_length;
      break;
    }
    case StepType::kScaleOdd: {
      TT_FATAL(odd_length == route.output_length, "Scale-odd output length is inconsistent");
      before.even = after.even;
      before.odd = translated(after.odd, route.source_offset);
      odd_length = route.source_length;
      break;
    }
    case StepType::kSwap: {
      TT_FATAL(even_length == route.base_length && odd_length == route.source_length,
               "Swap route length state is inconsistent with the forward plan");
      before.even = after.odd;
      before.odd = after.even;
      even_length = route.source_length;
      odd_length = route.base_length;
      break;
    }
    }

    before.even = close_interval(before.even, even_length);
    before.odd = close_interval(before.odd, odd_length);
    validate_interval(before.even, even_length, "required even before route");
    validate_interval(before.odd, odd_length, "required odd before route");
    required[route_index] = before;
  }

  TT_FATAL(even_length == plan.preprocess_layout.output.even.length &&
               odd_length == plan.preprocess_layout.output.odd.length,
           "Backward dependency propagation did not reach the initial split-stream lengths");
  return required;
}

[[nodiscard]] inline size_t local_offset(const IndexInterval storage,
                                         const IndexInterval required) {
  TT_FATAL(contains(storage, required), "LWT route requires data outside its local workspace");
  return required.empty() ? 0 : required.begin - storage.begin;
}

} // namespace execution_detail

} // namespace ttwt::operations::wavelet
