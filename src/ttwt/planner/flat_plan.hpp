// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 1D execution plan (Blackhole).
//
// Every lifting route is an in-place update in absolute stream coordinates: the output element at
// absolute index a overwrites the base element at a, and reads source taps at a + window + j for a
// per-route constant window. Each chunk therefore keeps exactly two flat frames (physical X holds
// the initial even stream, Y the initial odd stream) whose origins are chunk-relative constants.
// All routes process the whole frame, so the compute arguments are identical for every chunk and
// travel as common runtime args. Elements outside a route's dependency cone are computed from
// stale data and never read by a valid output (the cones are nested in absolute coordinates).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tt_stl/assert.hpp>
#include <vector>

#include "tt-metalium/math.hpp"
#include "ttwt/common/storage_contract.hpp"
#include "ttwt/device/protocol/lwt_config.hpp"
#include "ttwt/planner/execution_plan.hpp"
#include "ttwt/planner/inverse_plan.hpp"
#include "ttwt/planner/plan.hpp"

namespace ttwt::operations::wavelet {

namespace flat_protocol {
constexpr uint32_t kBlockElements = 1024;  // one 32x32 FP32 tile
constexpr uint32_t kPageElements = 4;      // 16 B raw CB pages
constexpr uint32_t kChunkWordCount = device_protocol::kLwtChunkConfigWordCount;
// Reader words.
constexpr uint32_t kInitBegin0 = 0;
constexpr uint32_t kInitLength0 = 1;
constexpr uint32_t kInitDatum0 = 2;
constexpr uint32_t kInitBegin1 = 3;
constexpr uint32_t kInitLength1 = 4;
constexpr uint32_t kInitDatum1 = 5;
// Writer words.
constexpr uint32_t kOutBegin = 8;
constexpr uint32_t kOutLength = 9;
// Forward writer: datum of output index kOutBegin in the final even/odd frames.
constexpr uint32_t kFinalEvenDatum = 10;
constexpr uint32_t kFinalOddDatum = 11;
// Inverse writer: frame datum bases and reconstructed-stream offsets.
constexpr uint32_t kEvenFrameDatum = 10;
constexpr uint32_t kEvenOffset = 11;
constexpr uint32_t kEvenBegin = 12;
constexpr uint32_t kOddFrameDatum = 13;
constexpr uint32_t kOddOffset = 14;
constexpr uint32_t kOddBegin = 15;
} // namespace flat_protocol

struct FlatRouteArgs {
  uint32_t base_page0{0};
  uint32_t source_datum0{0};
};

struct FlatPlan {
  uint32_t lo_datums{0};
  uint32_t frame_elements{0};
  uint32_t block_count{0};
  uint32_t total_datums{0};
  uint32_t chunk_count{0};
  std::vector<FlatRouteArgs> routes;
  std::vector<uint32_t> chunk_words;

  [[nodiscard]] uint64_t frames_bytes() const noexcept {
    return uint64_t{total_datums} * sizeof(float);
  }
};

namespace flat_detail {

struct ReplayRoute {
  StepType type{StepType::kPredict};
  uint32_t base_phys{0};
  uint32_t source_phys{0};
  int64_t window{0};  // source window start (abs) minus output position (abs)
};

struct Replay {
  std::vector<ReplayRoute> routes;  // indexed like LiftingForwardPlan::routes
  uint32_t final_even_phys{0};
  uint32_t final_odd_phys{1};
  int64_t final_even_shift{0};
  int64_t final_odd_shift{0};
};

[[nodiscard]] inline Replay replay(const LiftingForwardPlan &plan, const int delay_even,
                                   const int delay_odd) {
  int64_t shift[2] = {delay_even, delay_odd};  // logical even / odd
  uint32_t phys[2] = {0, 1};
  Replay result;
  result.routes.reserve(plan.routes.size());
  for (const auto &route : plan.routes) {
    ReplayRoute entry{.type = route.type};
    if (route.type == StepType::kPredict || route.type == StepType::kUpdate) {
      const uint32_t base = route.type == StepType::kPredict ? 1U : 0U;
      const uint32_t source = 1U - base;
      const uint32_t k = execution_detail::coefficient_count(route);
      TT_FATAL(route.source_length >= k, "Flat 1D plan requires streams at least K long");
      const int64_t out_shift = shift[base] + static_cast<int64_t>(route.base_offset);
      entry.base_phys = phys[base];
      entry.source_phys = phys[source];
      entry.window = static_cast<int64_t>(route.source_offset) + shift[source] - out_shift -
                     static_cast<int64_t>(device_protocol::kStepCoeffCapacity - k);
      shift[base] = out_shift;
    } else if (route.type == StepType::kScaleEven || route.type == StepType::kScaleOdd) {
      const uint32_t stream = route.type == StepType::kScaleEven ? 0U : 1U;
      entry.base_phys = phys[stream];
      entry.source_phys = phys[stream];
    } else {
      std::swap(shift[0], shift[1]);
      std::swap(phys[0], phys[1]);
    }
    result.routes.push_back(entry);
  }
  result.final_even_phys = phys[0];
  result.final_odd_phys = phys[1];
  result.final_even_shift = shift[0];
  result.final_odd_shift = shift[1];
  TT_FATAL(result.final_even_shift == plan.final_even_shift &&
               result.final_odd_shift == plan.final_odd_shift,
           "Flat replay disagrees with the forward plan's final stream shifts");
  return result;
}

[[nodiscard]] inline int64_t floor_mod(const int64_t value, const int64_t modulus) {
  const int64_t r = value % modulus;
  return r < 0 ? r + modulus : r;
}

// Largest c <= candidate with c == residue (mod modulus).
[[nodiscard]] inline int64_t round_down_to_residue(const int64_t candidate, const int64_t residue,
                                                   const int64_t modulus) {
  return candidate - floor_mod(candidate - residue, modulus);
}

struct FrameLayout {
  int64_t c[2]{0, 0};
  uint32_t lo{0};
  uint32_t frame{0};
  uint32_t total{0};
};

// Builds the CB layout [lo guard][frame X][frame Y][hi guard] and the per-route compute args.
// windows: per executed route (base phys, source phys, window); scale routes use base only.
[[nodiscard]] inline FrameLayout finish_layout(const int64_t c0, const int64_t c1,
                                               const int64_t frame_extent,
                                               const std::vector<ReplayRoute> &executed,
                                               std::vector<FlatRouteArgs> &args) {
  FrameLayout layout;
  layout.c[0] = c0;
  layout.c[1] = c1;
  TT_FATAL(frame_extent > 0, "Flat 1D frame is empty");
  const int64_t frame =
      tt::round_up(frame_extent, static_cast<int64_t>(flat_protocol::kBlockElements));
  int64_t min_off = 0;
  int64_t max_end = 0;
  for (const auto &route : executed) {
    if (route.type == StepType::kPredict || route.type == StepType::kUpdate) {
      const int64_t off = layout.c[route.base_phys] - layout.c[route.source_phys] + route.window;
      min_off = std::min(min_off, off);
      max_end = std::max(max_end, off + 16);
    }
  }
  // Keep every frame on a 32-element (128 B) boundary so final stick writes stay aligned.
  const int64_t lo = tt::round_up(-min_off, int64_t{32});
  const int64_t hi = tt::round_up(max_end, int64_t{32});
  const int64_t total = lo + 2 * frame + hi;
  TT_FATAL(total <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / sizeof(float)),
           "Flat 1D frame layout is too large");
  layout.lo = static_cast<uint32_t>(lo);
  layout.frame = static_cast<uint32_t>(frame);
  layout.total = static_cast<uint32_t>(total);

  args.clear();
  args.reserve(executed.size());
  for (const auto &route : executed) {
    const int64_t base_datum = lo + static_cast<int64_t>(route.base_phys) * frame;
    FlatRouteArgs entry{.base_page0 = static_cast<uint32_t>(base_datum / 4)};
    TT_FATAL(base_datum % 4 == 0, "Flat 1D base frame is not 16 B aligned");
    if (route.type == StepType::kPredict || route.type == StepType::kUpdate) {
      const int64_t source_datum = lo + static_cast<int64_t>(route.source_phys) * frame +
                                   layout.c[route.base_phys] - layout.c[route.source_phys] +
                                   route.window;
      TT_FATAL(source_datum >= 0 && source_datum + frame + 16 <= total,
               "Flat 1D source window leaves the frame buffer");
      entry.source_datum0 = static_cast<uint32_t>(source_datum);
    }
    args.push_back(entry);
  }
  return layout;
}

[[nodiscard]] inline uint32_t u32(const int64_t value, const char *label) {
  TT_FATAL(value >= 0 && value <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
           "Flat 1D {} {} is out of range", label, value);
  return static_cast<uint32_t>(value);
}

} // namespace flat_detail

// The flat path needs every predict/update source stream to be at least K long (the planner's
// short-stream convolution clamp is not modelled) and both split streams to be non-trivial.
[[nodiscard]] inline bool flat_plan_supported(const LiftingForwardPlan &plan) {
  for (const auto &route : plan.routes) {
    if (is_predict_update_step(route.type) &&
        route.source_length < execution_detail::coefficient_count(route)) {
      return false;
    }
  }
  return plan.output_length > 0;
}

// Forward (LWT) flat plan. chunk_count is the requested number of chunks per sample; it grows in
// multiples of the request (keeping cores evenly loaded) until the frames fit in l1_budget_bytes.
[[nodiscard]] inline FlatPlan make_flat_forward_plan(const LiftingForwardPlan &plan,
                                                     const int delay_even, const int delay_odd,
                                                     uint32_t chunk_count,
                                                     const uint32_t chunk_step_request,
                                                     const uint64_t l1_budget_bytes) {
  using namespace flat_detail;
  const Replay rep = replay(plan, delay_even, delay_odd);
  const StepType inline_scale = execution_detail::terminal_scale_inline(plan).scale_type;
  std::vector<ReplayRoute> executed;
  for (const auto &route : rep.routes) {
    if (route.type == StepType::kSwap || route.type == inline_scale) {
      continue;
    }
    executed.push_back(route);
  }

  const int64_t canonical_start = static_cast<int64_t>(plan.preprocess_layout.pad_config.left + 1) / 2;
  const int64_t even_origin = canonical_start - plan.final_even_shift;
  const int64_t odd_origin = canonical_start - plan.final_odd_shift;
  TT_FATAL(even_origin >= 0 && odd_origin >= 0, "LWT canonical output requires a negative origin");
  const size_t out_len = plan.output_length;
  const size_t max_chunks = std::max<size_t>(1, tt::div_up(out_len, size_t{32}));
  chunk_count = static_cast<uint32_t>(std::clamp<size_t>(chunk_count, 1, max_chunks));
  const uint32_t chunk_step = std::max<uint32_t>(1, chunk_step_request);

  for (;;) {
    const size_t chunk_len = tt::round_up(tt::div_up(out_len, size_t{chunk_count}), size_t{32});
    const size_t chunks = std::max<size_t>(1, tt::div_up(out_len, chunk_len));
    struct ChunkInit {
      size_t begin, end;
      IndexInterval even, odd;
    };
    std::vector<ChunkInit> inits;
    inits.reserve(chunks);
    int64_t c_min[2] = {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()};
    for (size_t index = 0; index < chunks; ++index) {
      const size_t begin = index * chunk_len;
      const size_t end = std::min(begin + chunk_len, out_len);
      const auto required = execution_detail::backpropagate_requirements(
          plan,
          IndexInterval{.begin = begin + static_cast<size_t>(even_origin),
                        .end = end + static_cast<size_t>(even_origin)},
          IndexInterval{.begin = begin + static_cast<size_t>(odd_origin),
                        .end = end + static_cast<size_t>(odd_origin)});
      const IndexInterval even = required.front().even;
      const IndexInterval odd = required.front().odd;
      c_min[0] = std::min(c_min[0], static_cast<int64_t>(even.begin) + delay_even -
                                        static_cast<int64_t>(begin));
      c_min[1] = std::min(c_min[1], static_cast<int64_t>(odd.begin) + delay_odd -
                                        static_cast<int64_t>(begin));
      inits.push_back(ChunkInit{.begin = begin, .end = end, .even = even, .odd = odd});
    }
    // Final output index k lives at frame position canonical_start - c + (k - begin); align it
    // to a 32-element stick so the writer issues whole-stick DMAs.
    const int64_t c0 = round_down_to_residue(c_min[0], canonical_start, 32);
    const int64_t c1 = round_down_to_residue(c_min[1], canonical_start, 32);
    int64_t extent = 0;
    for (const auto &init : inits) {
      const int64_t b = static_cast<int64_t>(init.begin);
      extent = std::max(extent, static_cast<int64_t>(init.even.end) + delay_even - (b + c0));
      extent = std::max(extent, static_cast<int64_t>(init.odd.end) + delay_odd - (b + c1));
      const int64_t out_extent = canonical_start + static_cast<int64_t>(init.end - init.begin);
      extent = std::max(extent, out_extent - std::min(c0, c1));
    }
    FlatPlan result;
    const FrameLayout layout = finish_layout(c0, c1, extent, executed, result.routes);
    const bool fits = uint64_t{layout.total} * sizeof(float) <= l1_budget_bytes;
    if (!fits && chunk_count < max_chunks) {
      chunk_count = static_cast<uint32_t>(
          std::min<size_t>(max_chunks, size_t{chunk_count} + chunk_step));
      continue;
    }
    TT_FATAL(fits, "Flat LWT frames need {} bytes/core, exceeding the {}-byte L1 budget",
             uint64_t{layout.total} * sizeof(float), l1_budget_bytes);

    result.lo_datums = layout.lo;
    result.frame_elements = layout.frame;
    result.block_count = layout.frame / flat_protocol::kBlockElements;
    result.total_datums = layout.total;
    result.chunk_count = static_cast<uint32_t>(chunks);
    result.chunk_words.assign(chunks * flat_protocol::kChunkWordCount, 0);
    const int64_t frame_base[2] = {layout.lo, static_cast<int64_t>(layout.lo) + layout.frame};
    const uint32_t even_phys = rep.final_even_phys;
    const uint32_t odd_phys = rep.final_odd_phys;
    for (size_t index = 0; index < chunks; ++index) {
      const auto &init = inits[index];
      const int64_t b = static_cast<int64_t>(init.begin);
      uint32_t *words = result.chunk_words.data() + index * flat_protocol::kChunkWordCount;
      const int64_t even_pos = static_cast<int64_t>(init.even.begin) + delay_even - (b + c0);
      const int64_t odd_pos = static_cast<int64_t>(init.odd.begin) + delay_odd - (b + c1);
      TT_FATAL(even_pos >= 0 && odd_pos >= 0 &&
                   even_pos + static_cast<int64_t>(init.even.length()) <= layout.frame &&
                   odd_pos + static_cast<int64_t>(init.odd.length()) <= layout.frame,
               "Flat LWT initial streams fall outside their frames");
      words[flat_protocol::kInitBegin0] = u32(static_cast<int64_t>(init.even.begin), "even begin");
      words[flat_protocol::kInitLength0] = u32(static_cast<int64_t>(init.even.length()), "even len");
      words[flat_protocol::kInitDatum0] = u32(frame_base[0] + even_pos, "even datum");
      words[flat_protocol::kInitBegin1] = u32(static_cast<int64_t>(init.odd.begin), "odd begin");
      words[flat_protocol::kInitLength1] = u32(static_cast<int64_t>(init.odd.length()), "odd len");
      words[flat_protocol::kInitDatum1] = u32(frame_base[1] + odd_pos, "odd datum");
      words[flat_protocol::kOutBegin] = u32(b, "output begin");
      words[flat_protocol::kOutLength] = u32(static_cast<int64_t>(init.end - init.begin), "out len");
      const int64_t c_even = layout.c[even_phys];
      const int64_t c_odd = layout.c[odd_phys];
      TT_FATAL(canonical_start - c_even >= 0 &&
                   canonical_start - c_even + static_cast<int64_t>(init.end - init.begin) <=
                       layout.frame &&
                   canonical_start - c_odd >= 0 &&
                   canonical_start - c_odd + static_cast<int64_t>(init.end - init.begin) <=
                       layout.frame,
               "Flat LWT final streams fall outside their frames");
      words[flat_protocol::kFinalEvenDatum] =
          u32(frame_base[even_phys] + canonical_start - c_even, "final even datum");
      words[flat_protocol::kFinalOddDatum] =
          u32(frame_base[odd_phys] + canonical_start - c_odd, "final odd datum");
    }
    return result;
  }
}

// Inverse (ILWT) flat plan over the original-signal output intervals.
[[nodiscard]] inline FlatPlan make_flat_inverse_plan(const LiftingInversePlan &inverse_plan,
                                                     const int delay_even, const int delay_odd,
                                                     uint32_t chunk_count,
                                                     const uint32_t chunk_step_request,
                                                     const uint64_t l1_budget_bytes) {
  using namespace flat_detail;
  const LiftingForwardPlan &plan = inverse_plan.forward_trace;
  const Replay rep = replay(plan, delay_even, delay_odd);
  std::vector<ReplayRoute> executed;
  for (size_t reverse_index = plan.routes.size(); reverse_index > 0; --reverse_index) {
    const size_t route_index = reverse_index - 1;
    const auto &route = rep.routes[route_index];
    if (route.type == StepType::kSwap || route_index + 2 >= plan.routes.size()) {
      continue;
    }
    TT_FATAL(is_predict_update_step(route.type), "Flat ILWT supports only predict/update routes");
    executed.push_back(route);
  }

  const int64_t canonical_start = static_cast<int64_t>(plan.preprocess_layout.pad_config.left + 1) / 2;
  const size_t out_len = inverse_plan.original_length;
  const size_t max_chunks = std::max<size_t>(1, tt::div_up(out_len, size_t{64}));
  chunk_count = static_cast<uint32_t>(std::clamp<size_t>(chunk_count, 1, max_chunks));
  const uint32_t chunk_step = std::max<uint32_t>(1, chunk_step_request);
  // Physical frame of each interval: approximation/detail start in the final even/odd frames;
  // the reconstructed (initial forward) even/odd streams end in X (0) / Y (1).
  const uint32_t approx_phys = rep.final_even_phys;
  const uint32_t detail_phys = rep.final_odd_phys;

  for (;;) {
    const size_t chunk_len = tt::round_up(tt::div_up(out_len, size_t{chunk_count}), size_t{64});
    const size_t chunks = std::max<size_t>(1, tt::div_up(out_len, chunk_len));
    std::vector<IlwtChunkPlan> chunk_plans;
    chunk_plans.reserve(chunks);
    int64_t c_min[2] = {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()};
    const auto note = [&](const uint32_t phys, const int64_t abs_begin, const int64_t b) {
      c_min[phys] = std::min(c_min[phys], abs_begin - b);
    };
    for (size_t index = 0; index < chunks; ++index) {
      const size_t begin = index * chunk_len;
      const size_t end = std::min(begin + chunk_len, out_len);
      chunk_plans.push_back(inverse_detail::build_chunk(
          inverse_plan, IndexInterval{.begin = begin, .end = end}));
      const auto &chunk = chunk_plans.back();
      // Split streams advance at half the signal rate; chunk begins are even (64-multiples).
      const int64_t b = static_cast<int64_t>(begin / 2);
      note(approx_phys, static_cast<int64_t>(chunk.canonical_approximation.begin) + canonical_start, b);
      note(detail_phys, static_cast<int64_t>(chunk.canonical_detail.begin) + canonical_start, b);
      note(0, static_cast<int64_t>(chunk.reconstructed_even.begin) + delay_even, b);
      note(1, static_cast<int64_t>(chunk.reconstructed_odd.begin) + delay_odd, b);
    }
    const int64_t c0 = round_down_to_residue(c_min[0], 0, 4);
    const int64_t c1 = round_down_to_residue(c_min[1], 0, 4);
    const int64_t cs[2] = {c0, c1};
    int64_t extent = 0;
    for (const auto &chunk : chunk_plans) {
      const int64_t b = static_cast<int64_t>(chunk.output_signal.begin / 2);
      extent = std::max(extent, static_cast<int64_t>(chunk.canonical_approximation.end) +
                                    canonical_start - (b + cs[approx_phys]));
      extent = std::max(extent, static_cast<int64_t>(chunk.canonical_detail.end) +
                                    canonical_start - (b + cs[detail_phys]));
      extent = std::max(extent, static_cast<int64_t>(chunk.reconstructed_even.end) + delay_even -
                                    (b + c0));
      extent = std::max(extent, static_cast<int64_t>(chunk.reconstructed_odd.end) + delay_odd -
                                    (b + c1));
    }
    FlatPlan result;
    const FrameLayout layout = finish_layout(c0, c1, extent, executed, result.routes);
    const bool fits = uint64_t{layout.total} * sizeof(float) <= l1_budget_bytes;
    if (!fits && chunk_count < max_chunks) {
      chunk_count = static_cast<uint32_t>(
          std::min<size_t>(max_chunks, size_t{chunk_count} + chunk_step));
      continue;
    }
    TT_FATAL(fits, "Flat ILWT frames need {} bytes/core, exceeding the {}-byte L1 budget",
             uint64_t{layout.total} * sizeof(float), l1_budget_bytes);

    result.lo_datums = layout.lo;
    result.frame_elements = layout.frame;
    result.block_count = layout.frame / flat_protocol::kBlockElements;
    result.total_datums = layout.total;
    result.chunk_count = static_cast<uint32_t>(chunks);
    result.chunk_words.assign(chunks * flat_protocol::kChunkWordCount, 0);
    const int64_t frame_base[2] = {layout.lo, static_cast<int64_t>(layout.lo) + layout.frame};
    for (size_t index = 0; index < chunks; ++index) {
      const auto &chunk = chunk_plans[index];
      const int64_t b = static_cast<int64_t>(chunk.output_signal.begin / 2);
      uint32_t *words = result.chunk_words.data() + index * flat_protocol::kChunkWordCount;
      const int64_t approx_pos = static_cast<int64_t>(chunk.canonical_approximation.begin) +
                                 canonical_start - (b + cs[approx_phys]);
      const int64_t detail_pos = static_cast<int64_t>(chunk.canonical_detail.begin) +
                                 canonical_start - (b + cs[detail_phys]);
      words[flat_protocol::kInitBegin0] =
          u32(static_cast<int64_t>(chunk.canonical_approximation.begin), "approx begin");
      words[flat_protocol::kInitLength0] =
          u32(static_cast<int64_t>(chunk.canonical_approximation.length()), "approx len");
      words[flat_protocol::kInitDatum0] = u32(frame_base[approx_phys] + approx_pos, "approx datum");
      words[flat_protocol::kInitBegin1] =
          u32(static_cast<int64_t>(chunk.canonical_detail.begin), "detail begin");
      words[flat_protocol::kInitLength1] =
          u32(static_cast<int64_t>(chunk.canonical_detail.length()), "detail len");
      words[flat_protocol::kInitDatum1] = u32(frame_base[detail_phys] + detail_pos, "detail datum");
      words[flat_protocol::kOutBegin] =
          u32(static_cast<int64_t>(chunk.output_signal.begin), "output begin");
      words[flat_protocol::kOutLength] =
          u32(static_cast<int64_t>(chunk.output_signal.length()), "output length");
      words[flat_protocol::kEvenFrameDatum] = u32(frame_base[0], "even frame datum");
      words[flat_protocol::kEvenOffset] = u32(
          static_cast<int64_t>(chunk.reconstructed_even.begin) + delay_even - (b + c0), "even off");
      words[flat_protocol::kEvenBegin] =
          u32(static_cast<int64_t>(chunk.reconstructed_even.begin), "even begin");
      words[flat_protocol::kOddFrameDatum] = u32(frame_base[1], "odd frame datum");
      words[flat_protocol::kOddOffset] = u32(
          static_cast<int64_t>(chunk.reconstructed_odd.begin) + delay_odd - (b + c1), "odd off");
      words[flat_protocol::kOddBegin] =
          u32(static_cast<int64_t>(chunk.reconstructed_odd.begin), "odd begin");
    }
    return result;
  }
}

} // namespace ttwt::operations::wavelet
