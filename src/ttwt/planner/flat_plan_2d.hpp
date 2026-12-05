// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 2D execution plan (Blackhole).
//
// The separable 2D transform runs as two flat lifting passes inside one program, separated by a
// device-wide barrier and a DRAM intermediate:
//   forward: horizontal pass over row chunks (stacked rows, sample = 1 datum), then a vertical pass
//            over 16-column strips (sample = one 16-datum strip row);
//   inverse: vertical pass over 16-column coefficient strips, then horizontal pass over rows.
// Each pass reuses the 1D flat frame model (planner/flat_plan.hpp): in-place routes with constant
// source windows, so a whole frame is processed block by block. A pass with sample width SW keeps
// every 1D sample position p at datum p * SW; the vertical pass therefore reads tap j of a route at
// a whole-strip-row offset and needs no lane movement. The horizontal pass stacks R rows per frame
// at a fixed pitch: rows only exchange data outside their own dependency cones (stale values that
// no valid output reads), exactly like the guard regions of a single 1D frame.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tt_stl/assert.hpp>
#include <vector>

#include "tt-metalium/math.hpp"
#include "ttwt/planner/flat_plan.hpp"

namespace ttwt::operations::wavelet {

namespace flat2d_protocol {
constexpr uint32_t kStripWidth = 16;  // datums per vertical-pass sample (one FP32 face row)
constexpr uint32_t kStripBytes = kStripWidth * sizeof(float);
constexpr uint32_t kChunkWords = 16;
} // namespace flat2d_protocol

struct FlatAxisPlan {
  uint32_t sample_width{1};
  uint32_t rows{1};          // signals stacked per chunk (horizontal pass)
  uint32_t pitch_datums{0};  // datum distance between stacked signals
  uint32_t lo_datums{0};
  uint32_t frame_datums{0};
  uint32_t total_datums{0};
  uint32_t block_count{0};
  uint32_t chunk_len{0};     // output samples per axis chunk
  uint32_t chunk_count{0};
  std::vector<FlatRouteArgs> routes;
  // flat2d_protocol::kChunkWords per axis chunk, flat_protocol word indices. Begins and lengths
  // are in samples; *Datum words are datums relative to the frame set.
  std::vector<uint32_t> chunk_words;
};

namespace flat2d_detail {

using flat_detail::ReplayRoute;

struct AxisLayout {
  int64_t lo{0};
  int64_t frame{0};
  int64_t total{0};
};

// [lo guard][frame X][frame Y][hi guard] in datums for sample width sw; per-route compute args.
[[nodiscard]] inline AxisLayout axis_layout(const int64_t (&c)[2], const int64_t frame_datums,
                                            const std::vector<ReplayRoute> &executed,
                                            const uint32_t sw, std::vector<FlatRouteArgs> &args) {
  TT_FATAL(frame_datums > 0 && frame_datums % flat_protocol::kBlockElements == 0,
           "Flat 2D frame must be a whole number of blocks");
  int64_t min_off = 0;
  int64_t max_end = 0;
  for (const auto &route : executed) {
    if (is_predict_update_step(route.type)) {
      const int64_t off = c[route.base_phys] - c[route.source_phys] + route.window;
      min_off = std::min(min_off, off);
      max_end = std::max(max_end, off + 16);
    }
  }
  AxisLayout layout;
  layout.lo = tt::round_up(-min_off * static_cast<int64_t>(sw), int64_t{32});
  const int64_t hi = tt::round_up(max_end * static_cast<int64_t>(sw), int64_t{32});
  layout.frame = frame_datums;
  layout.total = layout.lo + 2 * frame_datums + hi;
  TT_FATAL(layout.total <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max() / 4),
           "Flat 2D frame layout is too large");
  args.clear();
  args.reserve(executed.size());
  for (const auto &route : executed) {
    const int64_t base_datum = layout.lo + static_cast<int64_t>(route.base_phys) * frame_datums;
    TT_FATAL(base_datum % 4 == 0, "Flat 2D base frame is not 16 B aligned");
    FlatRouteArgs entry{.base_page0 = static_cast<uint32_t>(base_datum / 4)};
    if (is_predict_update_step(route.type)) {
      const int64_t off = c[route.base_phys] - c[route.source_phys] + route.window;
      const int64_t source_datum = layout.lo +
                                   static_cast<int64_t>(route.source_phys) * frame_datums +
                                   off * static_cast<int64_t>(sw);
      TT_FATAL(source_datum >= 0 &&
                   source_datum + frame_datums + 16 * static_cast<int64_t>(sw) <= layout.total,
               "Flat 2D source window leaves the frame buffer");
      entry.source_datum0 = static_cast<uint32_t>(source_datum);
    }
    args.push_back(entry);
  }
  return layout;
}

// Frame datums for `rows` stacked signals of `extent` samples (sw = 1), or one signal (rows = 1).
// Stacked signals get 16 spare samples so whole-stick tails never reach the next signal.
[[nodiscard]] inline int64_t frame_datums_for(const int64_t extent, const uint32_t sw,
                                              const uint32_t rows, int64_t &pitch_datums) {
  if (rows > 1 || sw == 1) {
    pitch_datums = tt::round_up(extent + 16, int64_t{32}) * static_cast<int64_t>(sw);
    return tt::round_up(pitch_datums * static_cast<int64_t>(rows),
                        static_cast<int64_t>(flat_protocol::kBlockElements));
  }
  pitch_datums = 0;
  return tt::round_up(extent * static_cast<int64_t>(sw),
                      static_cast<int64_t>(flat_protocol::kBlockElements));
}

} // namespace flat2d_detail

// Forward axis plan: chunk_len output samples per axis chunk (multiple of 32), sample width sw and
// `rows` stacked signals per frame (rows > 1 only with sw == 1).
[[nodiscard]] inline FlatAxisPlan make_flat_forward_axis_plan(const LiftingForwardPlan &plan,
                                                              const int delay_even,
                                                              const int delay_odd,
                                                              size_t chunk_len, const uint32_t sw,
                                                              const uint32_t rows) {
  using namespace flat_detail;
  using namespace flat2d_detail;
  TT_FATAL(rows == 1 || sw == 1, "Only horizontal flat 2D passes stack rows");
  const Replay rep = replay(plan, delay_even, delay_odd);
  const StepType inline_scale = execution_detail::terminal_scale_inline(plan).scale_type;
  std::vector<ReplayRoute> executed;
  for (const auto &route : rep.routes) {
    if (route.type == StepType::kSwap || route.type == inline_scale) {
      continue;
    }
    executed.push_back(route);
  }
  const int64_t canonical_start =
      static_cast<int64_t>(plan.preprocess_layout.pad_config.left + 1) / 2;
  const int64_t even_origin = canonical_start - plan.final_even_shift;
  const int64_t odd_origin = canonical_start - plan.final_odd_shift;
  TT_FATAL(even_origin >= 0 && odd_origin >= 0, "LWT canonical output requires a negative origin");
  const size_t out_len = plan.output_length;
  chunk_len = tt::round_up(std::clamp<size_t>(chunk_len, 1, out_len), size_t{32});
  const size_t chunks = tt::div_up(out_len, chunk_len);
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
  const int64_t c[2] = {round_down_to_residue(c_min[0], canonical_start, 32),
                        round_down_to_residue(c_min[1], canonical_start, 32)};
  int64_t extent = 0;
  for (const auto &init : inits) {
    const int64_t b = static_cast<int64_t>(init.begin);
    extent = std::max(extent, static_cast<int64_t>(init.even.end) + delay_even - (b + c[0]));
    extent = std::max(extent, static_cast<int64_t>(init.odd.end) + delay_odd - (b + c[1]));
    const int64_t out_extent = canonical_start + static_cast<int64_t>(init.end - init.begin);
    extent = std::max(extent, out_extent - std::min(c[0], c[1]));
  }
  FlatAxisPlan result;
  int64_t pitch = 0;
  const int64_t frame = frame_datums_for(extent, sw, rows, pitch);
  const AxisLayout layout = axis_layout(c, frame, executed, sw, result.routes);
  result.sample_width = sw;
  result.rows = rows;
  result.pitch_datums = u32(pitch, "pitch");
  result.lo_datums = u32(layout.lo, "lo");
  result.frame_datums = u32(layout.frame, "frame");
  result.total_datums = u32(layout.total, "total");
  result.block_count = result.frame_datums / flat_protocol::kBlockElements;
  result.chunk_len = static_cast<uint32_t>(chunk_len);
  result.chunk_count = static_cast<uint32_t>(chunks);
  result.chunk_words.assign(chunks * flat2d_protocol::kChunkWords, 0);
  const int64_t frame_base[2] = {layout.lo, layout.lo + layout.frame};
  const int64_t s = sw;
  for (size_t index = 0; index < chunks; ++index) {
    const auto &init = inits[index];
    const int64_t b = static_cast<int64_t>(init.begin);
    uint32_t *words = result.chunk_words.data() + index * flat2d_protocol::kChunkWords;
    const int64_t even_pos = static_cast<int64_t>(init.even.begin) + delay_even - (b + c[0]);
    const int64_t odd_pos = static_cast<int64_t>(init.odd.begin) + delay_odd - (b + c[1]);
    TT_FATAL(even_pos >= 0 && odd_pos >= 0 &&
                 even_pos + static_cast<int64_t>(init.even.length()) <= extent &&
                 odd_pos + static_cast<int64_t>(init.odd.length()) <= extent,
             "Flat 2D LWT initial streams fall outside their frames");
    words[flat_protocol::kInitBegin0] = u32(static_cast<int64_t>(init.even.begin), "even begin");
    words[flat_protocol::kInitLength0] = u32(static_cast<int64_t>(init.even.length()), "even len");
    words[flat_protocol::kInitDatum0] = u32(frame_base[0] + even_pos * s, "even datum");
    words[flat_protocol::kInitBegin1] = u32(static_cast<int64_t>(init.odd.begin), "odd begin");
    words[flat_protocol::kInitLength1] = u32(static_cast<int64_t>(init.odd.length()), "odd len");
    words[flat_protocol::kInitDatum1] = u32(frame_base[1] + odd_pos * s, "odd datum");
    words[flat_protocol::kOutBegin] = u32(b, "output begin");
    words[flat_protocol::kOutLength] = u32(static_cast<int64_t>(init.end - init.begin), "out len");
    const int64_t c_even = c[rep.final_even_phys];
    const int64_t c_odd = c[rep.final_odd_phys];
    TT_FATAL(canonical_start - c_even >= 0 && canonical_start - c_odd >= 0 &&
                 canonical_start - std::min(c_even, c_odd) +
                         static_cast<int64_t>(init.end - init.begin) <=
                     extent,
             "Flat 2D LWT final streams fall outside their frames");
    words[flat_protocol::kFinalEvenDatum] =
        u32(frame_base[rep.final_even_phys] + (canonical_start - c_even) * s, "final even");
    words[flat_protocol::kFinalOddDatum] =
        u32(frame_base[rep.final_odd_phys] + (canonical_start - c_odd) * s, "final odd");
  }
  return result;
}

// Inverse axis plan over original-signal chunks of chunk_len samples (multiple of 64).
[[nodiscard]] inline FlatAxisPlan make_flat_inverse_axis_plan(const LiftingInversePlan &inverse_plan,
                                                              const int delay_even,
                                                              const int delay_odd,
                                                              size_t chunk_len, const uint32_t sw,
                                                              const uint32_t rows) {
  using namespace flat_detail;
  using namespace flat2d_detail;
  TT_FATAL(rows == 1 || sw == 1, "Only horizontal flat 2D passes stack rows");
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
  const int64_t canonical_start =
      static_cast<int64_t>(plan.preprocess_layout.pad_config.left + 1) / 2;
  const size_t out_len = inverse_plan.original_length;
  chunk_len = tt::round_up(std::clamp<size_t>(chunk_len, 1, out_len), size_t{64});
  const size_t chunks = tt::div_up(out_len, chunk_len);
  const uint32_t approx_phys = rep.final_even_phys;
  const uint32_t detail_phys = rep.final_odd_phys;
  std::vector<IlwtChunkPlan> chunk_plans;
  chunk_plans.reserve(chunks);
  int64_t c_min[2] = {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max()};
  const auto note = [&](const uint32_t phys, const int64_t abs_begin, const int64_t b) {
    c_min[phys] = std::min(c_min[phys], abs_begin - b);
  };
  for (size_t index = 0; index < chunks; ++index) {
    const size_t begin = index * chunk_len;
    const size_t end = std::min(begin + chunk_len, out_len);
    chunk_plans.push_back(
        inverse_detail::build_chunk(inverse_plan, IndexInterval{.begin = begin, .end = end}));
    const auto &chunk = chunk_plans.back();
    const int64_t b = static_cast<int64_t>(begin / 2);
    note(approx_phys,
         static_cast<int64_t>(chunk.canonical_approximation.begin) + canonical_start, b);
    note(detail_phys, static_cast<int64_t>(chunk.canonical_detail.begin) + canonical_start, b);
    note(0, static_cast<int64_t>(chunk.reconstructed_even.begin) + delay_even, b);
    note(1, static_cast<int64_t>(chunk.reconstructed_odd.begin) + delay_odd, b);
  }
  // Coefficient index a lands at a frame position congruent to a (mod 32), so whole rows of
  // coefficients can be DMAed straight into the frames.
  const int64_t c[2] = {round_down_to_residue(c_min[0], canonical_start, 32),
                        round_down_to_residue(c_min[1], canonical_start, 32)};
  int64_t extent = 0;
  for (const auto &chunk : chunk_plans) {
    const int64_t b = static_cast<int64_t>(chunk.output_signal.begin / 2);
    extent = std::max(extent, static_cast<int64_t>(chunk.canonical_approximation.end) +
                                  canonical_start - (b + c[approx_phys]));
    extent = std::max(extent, static_cast<int64_t>(chunk.canonical_detail.end) + canonical_start -
                                  (b + c[detail_phys]));
    extent = std::max(extent, static_cast<int64_t>(chunk.reconstructed_even.end) + delay_even -
                                  (b + c[0]));
    extent = std::max(extent, static_cast<int64_t>(chunk.reconstructed_odd.end) + delay_odd -
                                  (b + c[1]));
  }
  FlatAxisPlan result;
  int64_t pitch = 0;
  const int64_t frame = frame_datums_for(extent, sw, rows, pitch);
  const AxisLayout layout = axis_layout(c, frame, executed, sw, result.routes);
  result.sample_width = sw;
  result.rows = rows;
  result.pitch_datums = u32(pitch, "pitch");
  result.lo_datums = u32(layout.lo, "lo");
  result.frame_datums = u32(layout.frame, "frame");
  result.total_datums = u32(layout.total, "total");
  result.block_count = result.frame_datums / flat_protocol::kBlockElements;
  result.chunk_len = static_cast<uint32_t>(chunk_len);
  result.chunk_count = static_cast<uint32_t>(chunks);
  result.chunk_words.assign(chunks * flat2d_protocol::kChunkWords, 0);
  const int64_t frame_base[2] = {layout.lo, layout.lo + layout.frame};
  const int64_t s = sw;
  for (size_t index = 0; index < chunks; ++index) {
    const auto &chunk = chunk_plans[index];
    const int64_t b = static_cast<int64_t>(chunk.output_signal.begin / 2);
    uint32_t *words = result.chunk_words.data() + index * flat2d_protocol::kChunkWords;
    const int64_t approx_pos = static_cast<int64_t>(chunk.canonical_approximation.begin) +
                               canonical_start - (b + c[approx_phys]);
    const int64_t detail_pos = static_cast<int64_t>(chunk.canonical_detail.begin) +
                               canonical_start - (b + c[detail_phys]);
    TT_FATAL(approx_pos >= 0 && detail_pos >= 0, "Flat 2D ILWT coefficients precede the frame");
    words[flat_protocol::kInitBegin0] =
        u32(static_cast<int64_t>(chunk.canonical_approximation.begin), "approx begin");
    words[flat_protocol::kInitLength0] =
        u32(static_cast<int64_t>(chunk.canonical_approximation.length()), "approx len");
    words[flat_protocol::kInitDatum0] = u32(frame_base[approx_phys] + approx_pos * s, "approx");
    words[flat_protocol::kInitBegin1] =
        u32(static_cast<int64_t>(chunk.canonical_detail.begin), "detail begin");
    words[flat_protocol::kInitLength1] =
        u32(static_cast<int64_t>(chunk.canonical_detail.length()), "detail len");
    words[flat_protocol::kInitDatum1] = u32(frame_base[detail_phys] + detail_pos * s, "detail");
    words[flat_protocol::kOutBegin] =
        u32(static_cast<int64_t>(chunk.output_signal.begin), "output begin");
    words[flat_protocol::kOutLength] =
        u32(static_cast<int64_t>(chunk.output_signal.length()), "output length");
    // Reconstructed split index i of stream e lives at datum FrameDatum + (Offset - Begin + i)*sw.
    words[flat_protocol::kEvenFrameDatum] = u32(frame_base[0], "even frame");
    words[flat_protocol::kEvenOffset] = u32(
        static_cast<int64_t>(chunk.reconstructed_even.begin) + delay_even - (b + c[0]), "even off");
    words[flat_protocol::kEvenBegin] =
        u32(static_cast<int64_t>(chunk.reconstructed_even.begin), "even begin");
    words[flat_protocol::kOddFrameDatum] = u32(frame_base[1], "odd frame");
    words[flat_protocol::kOddOffset] = u32(
        static_cast<int64_t>(chunk.reconstructed_odd.begin) + delay_odd - (b + c[1]), "odd off");
    words[flat_protocol::kOddBegin] =
        u32(static_cast<int64_t>(chunk.reconstructed_odd.begin), "odd begin");
  }
  return result;
}

} // namespace ttwt::operations::wavelet
