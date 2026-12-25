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
#include "ttwt/planner/execution_plan.hpp"
#include "ttwt/planner/plan.hpp"

namespace ttwt::operations::wavelet {

struct LiftingInversePlan {
  LiftingForwardPlan forward_trace{};
  size_t original_length{0};
  size_t coefficient_length{0};
};

struct IlwtChunkPlan {
  IndexInterval output_signal{};
  IndexInterval reconstructed_even{};
  IndexInterval reconstructed_odd{};
  IndexInterval canonical_approximation{};
  IndexInterval canonical_detail{};
  std::vector<LwtStepRoute> routes;
  StreamRef final_even{};
  StreamRef final_odd{};
  size_t final_even_storage_length{0};
  size_t final_odd_storage_length{0};
  size_t final_even_offset_elements{0};
  size_t final_odd_offset_elements{0};
  size_t max_workspace_elements{0};
  double dependency_overhead{0.0};
};

namespace inverse_detail {

using RequiredStreams = execution_detail::RequiredStreams;

struct StoredStream {
  StorageSlot slot{StorageSlot::kA};
  IndexInterval storage{};
};

inline void validate_inverse_scale_inline(const LiftingForwardPlan &plan) {
  TT_FATAL(plan.routes.size() >= 3,
           "Inline inverse scaling requires predict/update routes and two terminal scales");
  bool found_even = false;
  bool found_odd = false;
  for (size_t route_index = plan.routes.size() - 2; route_index < plan.routes.size();
       ++route_index) {
    const StepType type = plan.routes[route_index].type;
    TT_FATAL(is_scale_step(type),
             "Inline inverse scaling requires the final two forward routes to be scales");
    found_even = found_even || type == StepType::kScaleEven;
    found_odd = found_odd || type == StepType::kScaleOdd;
  }
  TT_FATAL(found_even && found_odd,
           "Inline inverse scaling requires one terminal scale for each split stream");
}

[[nodiscard]] inline IndexInterval subtract_offset(const IndexInterval interval,
                                                   const size_t offset, const char *label) {
  if (interval.empty()) {
    return interval;
  }
  TT_FATAL(interval.begin >= offset, "{} interval begins before route base offset", label);
  return IndexInterval{.begin = interval.begin - offset, .end = interval.end - offset};
}

[[nodiscard]] inline IndexInterval
canonical_interval(const IndexInterval internal, const int stream_shift, const int canonical_start,
                   const size_t coefficient_length, const char *label) {
  if (internal.empty()) {
    return internal;
  }
  const int64_t begin =
      static_cast<int64_t>(internal.begin) + static_cast<int64_t>(stream_shift) - canonical_start;
  const int64_t end =
      static_cast<int64_t>(internal.end) + static_cast<int64_t>(stream_shift) - canonical_start;
  TT_FATAL(begin >= 0 && end >= begin && static_cast<uint64_t>(end) <= coefficient_length,
           "Required {} internal interval [{}, {}) maps outside canonical coefficient range [0, "
           "{}): [{}, {})",
           label, internal.begin, internal.end, coefficient_length, begin, end);
  return IndexInterval{.begin = static_cast<size_t>(begin), .end = static_cast<size_t>(end)};
}

[[nodiscard]] inline std::vector<RequiredStreams>
propagate_requirements(const LiftingForwardPlan &plan, const IndexInterval target_even,
                       const IndexInterval target_odd) {
  std::vector<RequiredStreams> required(plan.routes.size() + 1);
  required.front() = RequiredStreams{.even = target_even, .odd = target_odd};

  size_t even_length = plan.preprocess_layout.output.even.length;
  size_t odd_length = plan.preprocess_layout.output.odd.length;
  execution_detail::validate_interval(target_even, even_length, "inverse target even");
  execution_detail::validate_interval(target_odd, odd_length, "inverse target odd");

  for (size_t route_index = 0; route_index < plan.routes.size(); ++route_index) {
    const auto &route = plan.routes[route_index];
    const RequiredStreams before = required[route_index];
    execution_detail::validate_interval(before.even, even_length,
                                        "inverse required even before route");
    execution_detail::validate_interval(before.odd, odd_length,
                                        "inverse required odd before route");

    RequiredStreams after{};
    switch (route.type) {
    case StepType::kPredict: {
      TT_FATAL(even_length == route.source_length && odd_length == route.base_length,
               "Inverse predict length state is inconsistent with the forward trace");
      const IndexInterval reconstructable{.begin = route.base_offset,
                                          .end = route.base_offset + route.output_length};
      TT_FATAL(execution_detail::contains(reconstructable, before.odd),
               "Inverse predict requires discarded odd values [{}, {}) outside [{}, {})",
               before.odd.begin, before.odd.end, reconstructable.begin, reconstructable.end);
      const IndexInterval target =
          subtract_offset(before.odd, route.base_offset, "inverse predict");
      const uint32_t k = execution_detail::coefficient_count(route);
      after.even = execution_detail::hull(
          before.even,
          execution_detail::translated(target, route.source_offset, static_cast<size_t>(k - 1)));
      after.odd = target;
      even_length = route.source_length;
      odd_length = route.output_length;
      break;
    }
    case StepType::kUpdate: {
      TT_FATAL(odd_length == route.source_length && even_length == route.base_length,
               "Inverse update length state is inconsistent with the forward trace");
      const IndexInterval reconstructable{.begin = route.base_offset,
                                          .end = route.base_offset + route.output_length};
      TT_FATAL(execution_detail::contains(reconstructable, before.even),
               "Inverse update requires discarded even values [{}, {}) outside [{}, {})",
               before.even.begin, before.even.end, reconstructable.begin, reconstructable.end);
      const IndexInterval target =
          subtract_offset(before.even, route.base_offset, "inverse update");
      const uint32_t k = execution_detail::coefficient_count(route);
      after.even = target;
      after.odd = execution_detail::hull(
          before.odd,
          execution_detail::translated(target, route.source_offset, static_cast<size_t>(k - 1)));
      even_length = route.output_length;
      odd_length = route.source_length;
      break;
    }
    case StepType::kScaleEven:
      TT_FATAL(even_length == route.source_length,
               "Inverse scale-even input length is inconsistent");
      after = before;
      even_length = route.output_length;
      break;
    case StepType::kScaleOdd:
      TT_FATAL(odd_length == route.source_length, "Inverse scale-odd input length is inconsistent");
      after = before;
      odd_length = route.output_length;
      break;
    case StepType::kSwap:
      TT_FATAL(even_length == route.source_length && odd_length == route.base_length,
               "Inverse swap length state is inconsistent with the forward trace");
      after = RequiredStreams{.even = before.odd, .odd = before.even};
      std::swap(even_length, odd_length);
      break;
    }

    execution_detail::validate_interval(after.even, even_length,
                                        "inverse required even after route");
    execution_detail::validate_interval(after.odd, odd_length, "inverse required odd after route");
    required[route_index + 1] = after;
  }

  TT_FATAL(even_length == plan.final_even_length && odd_length == plan.final_odd_length,
           "Inverse requirement propagation did not reach the final stream lengths");
  return required;
}

[[nodiscard]] inline IlwtChunkPlan build_chunk(const LiftingInversePlan &inverse_plan,
                                               const IndexInterval output_signal) {
  const auto &plan = inverse_plan.forward_trace;
  const size_t pad = plan.preprocess_layout.pad_config.left;
  TT_FATAL(output_signal.begin <= output_signal.end &&
               output_signal.end <= inverse_plan.original_length,
           "Inverse output chunk [{}, {}) exceeds original signal length {}", output_signal.begin,
           output_signal.end, inverse_plan.original_length);

  const size_t padded_begin = output_signal.begin + pad;
  const size_t padded_end = output_signal.end + pad;
  const IndexInterval target_even{.begin = tt::div_up(padded_begin, size_t{2}),
                                  .end = tt::div_up(padded_end, size_t{2})};
  const IndexInterval target_odd{.begin = padded_begin / 2, .end = padded_end / 2};
  const std::vector<RequiredStreams> required =
      propagate_requirements(plan, target_even, target_odd);

  const int canonical_start = static_cast<int>(plan.preprocess_layout.pad_config.left + 1) / 2;
  const IndexInterval canonical_approximation =
      canonical_interval(required.back().even, plan.final_even_shift, canonical_start,
                         inverse_plan.coefficient_length, "approximation");
  const IndexInterval canonical_detail =
      canonical_interval(required.back().odd, plan.final_odd_shift, canonical_start,
                         inverse_plan.coefficient_length, "detail");
  TT_FATAL(canonical_approximation.length() == required.back().even.length() &&
               canonical_detail.length() == required.back().odd.length(),
           "Canonical inverse intervals changed required stream lengths");

  StoredStream active_even{.slot = StorageSlot::kA, .storage = required.back().even};
  StoredStream active_odd{.slot = StorageSlot::kB, .storage = required.back().odd};
  StorageSlot free_slot = StorageSlot::kScratch;
  size_t max_workspace_elements =
      std::max(active_even.storage.length(), active_odd.storage.length());
  std::vector<LwtStepRoute> routes;
  routes.reserve(plan.routes.size());

  validate_inverse_scale_inline(plan);

  for (size_t reverse_index = plan.routes.size(); reverse_index > 0; --reverse_index) {
    const size_t route_index = reverse_index - 1;
    const auto &forward_route = plan.routes[route_index];
    const RequiredStreams &before = required[route_index];

    if (forward_route.type == StepType::kSwap) {
      std::swap(active_even, active_odd);
      continue;
    }

    if (route_index + 2 >= plan.routes.size()) {
      TT_FATAL(is_scale_step(forward_route.type),
               "Only terminal inverse scales may be applied inline");
      continue;
    }

    if (is_predict_update_step(forward_route.type)) {
      const bool predict = forward_route.type == StepType::kPredict;
      const IndexInterval output = predict ? before.odd : before.even;
      const IndexInterval target =
          subtract_offset(output, forward_route.base_offset, "inverse predict/update route");
      const uint32_t k = execution_detail::coefficient_count(forward_route);
      const IndexInterval source_required = execution_detail::translated(
          target, forward_route.source_offset, static_cast<size_t>(k - 1));
      const IndexInterval base_required = target;
      const StoredStream &source = predict ? active_even : active_odd;
      const StoredStream &base = predict ? active_odd : active_even;

      routes.push_back(LwtStepRoute{
          .type = forward_route.type,
          .source = StreamRef{.slot = source.slot},
          .base = StreamRef{.slot = base.slot},
          .output = detail::workspace_output(free_slot),
          .source_storage_length = source.storage.length(),
          .base_storage_length = base.storage.length(),
          .source_offset_elements = execution_detail::local_offset(source.storage, source_required),
          .base_offset_elements = execution_detail::local_offset(base.storage, base_required),
          .source_left_pad_elements = forward_route.source_left_pad,
          .output_length = output.length(),
          .output_offset_elements = 0,
      });

      const StoredStream replacement{.slot = free_slot, .storage = output};
      max_workspace_elements = std::max(max_workspace_elements, output.length());
      if (predict) {
        free_slot = active_odd.slot;
        active_odd = replacement;
      } else {
        free_slot = active_even.slot;
        active_even = replacement;
      }
      continue;
    }

    const bool scale_even = forward_route.type == StepType::kScaleEven;
    TT_FATAL(scale_even || forward_route.type == StepType::kScaleOdd,
             "Unsupported inverse route type");
    const IndexInterval output = scale_even ? before.even : before.odd;
    const StoredStream &source = scale_even ? active_even : active_odd;
    routes.push_back(LwtStepRoute{
        .type = forward_route.type,
        .source = StreamRef{.slot = source.slot},
        .base = StreamRef{.slot = source.slot},
        .output = detail::workspace_output(free_slot),
        .source_storage_length = source.storage.length(),
        .base_storage_length = source.storage.length(),
        .source_offset_elements = execution_detail::local_offset(source.storage, output),
        .base_offset_elements = execution_detail::local_offset(source.storage, output),
        .source_left_pad_elements = 0,
        .output_length = output.length(),
        .output_offset_elements = 0,
    });

    const StoredStream replacement{.slot = free_slot, .storage = output};
    max_workspace_elements = std::max(max_workspace_elements, output.length());
    if (scale_even) {
      free_slot = active_even.slot;
      active_even = replacement;
    } else {
      free_slot = active_odd.slot;
      active_odd = replacement;
    }
  }

  TT_FATAL(execution_detail::contains(active_even.storage, target_even) &&
               execution_detail::contains(active_odd.storage, target_odd),
           "Inverse routes did not reconstruct the requested initial split intervals");
  const size_t output_elements = output_signal.length();
  const size_t dependency_elements = canonical_approximation.length() + canonical_detail.length();
  const double dependency_overhead =
      output_elements == 0 ? 0.0
                           : static_cast<double>(dependency_elements -
                                                 std::min(dependency_elements, output_elements)) /
                                 static_cast<double>(output_elements);

  return IlwtChunkPlan{
      .output_signal = output_signal,
      .reconstructed_even = target_even,
      .reconstructed_odd = target_odd,
      .canonical_approximation = canonical_approximation,
      .canonical_detail = canonical_detail,
      .routes = std::move(routes),
      .final_even = StreamRef{.slot = active_even.slot},
      .final_odd = StreamRef{.slot = active_odd.slot},
      .final_even_storage_length = active_even.storage.length(),
      .final_odd_storage_length = active_odd.storage.length(),
      .final_even_offset_elements =
          execution_detail::local_offset(active_even.storage, target_even),
      .final_odd_offset_elements = execution_detail::local_offset(active_odd.storage, target_odd),
      .max_workspace_elements = max_workspace_elements,
      .dependency_overhead = dependency_overhead,
  };
}

} // namespace inverse_detail

template <typename Scheme>
[[nodiscard]] LiftingInversePlan
make_inverse_lifting_plan(const size_t original_length, const size_t coefficient_length,
                          const BoundaryMode boundary_mode = BoundaryMode::kSymmetric,
                          const size_t coefficient_page_width = kStickWidth) {
  static_assert(Scheme::tap_size > 0, "Static lifting schemes must have a positive tap size");
  TT_FATAL(original_length > 0, "Inverse lifting requires a non-empty output signal");
  const SignalBuffer original{
      .length = original_length,
      .stick_width = kStickWidth,
      .element_size_bytes = sizeof(float),
  };
  LiftingForwardPlan trace = make_forward_lifting_plan<Scheme>(original, boundary_mode);
  const bool length_valid = coefficient_length == trace.output_length ||
                            (coefficient_length >= trace.output_length &&
                             coefficient_length % coefficient_page_width == 0 &&
                             (coefficient_length - trace.output_length) < coefficient_page_width);
  TT_FATAL(length_valid,
           "ILWT coefficient length {} does not match expected length {} for original length {}",
           coefficient_length, trace.output_length, original_length);
  return LiftingInversePlan{
      .forward_trace = std::move(trace),
      .original_length = original_length,
      .coefficient_length = coefficient_length,
  };
}

} // namespace ttwt::operations::wavelet
