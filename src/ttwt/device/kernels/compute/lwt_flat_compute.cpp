// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 1D lifting compute (Blackhole). Both split streams live in one raw circular buffer
// with 16 B pages ("frames"), stored flat in absolute stream coordinates. Every predict/update
// route updates its base frame in place: for each 1024-element block the unpacker reads the base
// tile and two source tiles straight from L1 at arbitrary datum offsets (16 B page index plus the
// unpacker ADC X start), the SFPU applies the unchanged horizontal stencil, and the packer writes
// the block back out of order. Reader and writer kernels take no part in the per-route work.
//
// Synchronization (all token CBs carry no data):
//   reader  --ready-->  compute UNPACK   (frames initialized for the next chunk)
//   compute PACK --route--> compute UNPACK (previous route fully packed to L1)
//   compute PACK --done-->  writer        (chunk complete; frames hold the final streams)

#if defined(LWT_SCHEME_HEADER) && defined(LWT_SCHEME_TYPE)
#define WAVELET_1D_ACTIVE_SCHEME_HEADER LWT_SCHEME_HEADER
#define WAVELET_1D_ACTIVE_SCHEME_TYPE LWT_SCHEME_TYPE
#elif defined(ILWT_SCHEME_HEADER) && defined(ILWT_SCHEME_TYPE)
#define WAVELET_1D_ACTIVE_SCHEME_HEADER ILWT_SCHEME_HEADER
#define WAVELET_1D_ACTIVE_SCHEME_TYPE ILWT_SCHEME_TYPE
#else
#error                                                                                             \
    "LWT_SCHEME_HEADER/TYPE or ILWT_SCHEME_HEADER/TYPE must identify the generated lifting scheme"
#endif

#include <array>
#include <cstdint>

// clang-format off
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "../../protocol/lwt_config.hpp"
#include "../../../planner/static_scheme.hpp"
#include "../sfpi/horizontal_stencil_sfpi.h"
#include WAVELET_1D_ACTIVE_SCHEME_HEADER
// clang-format on

#ifndef LWT_INLINE_TERMINAL_SCALE
#define LWT_INLINE_TERMINAL_SCALE 0
#endif

#ifndef ILWT_INLINE_INVERSE_SCALE
#define ILWT_INLINE_INVERSE_SCALE 0
#endif

namespace ttwt::operations::wavelet::kernels {

constexpr uint32_t kDstBase = 0;
constexpr uint32_t kDstSourceA = 1;
constexpr uint32_t kDstSourceB = 2;
// One flat block is a 32x32 FP32 tile: 1024 elements = 256 pages of 16 B.
constexpr uint32_t kBlockPages = 256;
// Source B starts 16 elements (4 pages) after source A.
constexpr uint32_t kSourceBPageOffset = 4;
constexpr bool kInlineTerminalScale = LWT_INLINE_TERMINAL_SCALE != 0;
constexpr bool kInlineInverseScale = ILWT_INLINE_INVERSE_SCALE != 0;
#if defined(FLAT_ABLATE) && (FLAT_ABLATE & 64)
constexpr bool kFlatAlignedTaps = false;  // diagnostic: force the rotate-based stencil
#else
constexpr bool kFlatAlignedTaps = true;
#endif

static_assert(kDstSourceB <
                  get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>(),
              "Flat 1D stencil exceeds the available FP32 destination capacity");

#if defined(TRISC_MATH)
#define WAVELET_1D_STEP_ATTRIBUTES inline
constexpr bool kSpecializePredictUpdateStep = true;
#else
#define WAVELET_1D_STEP_ATTRIBUTES __attribute__((noinline, noclone))
constexpr bool kSpecializePredictUpdateStep = false;
#endif

struct FlatTokens {
  uint32_t cb_ready;
  uint32_t cb_route;
  uint32_t cb_done;
};

template <typename Scheme, uint32_t Index = 0>
constexpr uint32_t last_predict_update_step_index() noexcept {
  if constexpr (Index >= Scheme::num_steps) {
    return Scheme::num_steps;
  } else {
    constexpr uint32_t later = last_predict_update_step_index<Scheme, Index + 1>();
    using Step = SchemeStep<Scheme, Index>;
    if constexpr (later < Scheme::num_steps) {
      return later;
    } else if constexpr (Step::type == StepType::kPredict || Step::type == StepType::kUpdate) {
      return Index;
    } else {
      return Scheme::num_steps;
    }
  }
}

template <typename Scheme, uint32_t Index = 0>
constexpr uint32_t first_predict_update_step_index() noexcept {
  if constexpr (Index >= Scheme::num_steps) {
    return Scheme::num_steps;
  } else {
    using Step = SchemeStep<Scheme, Index>;
    if constexpr (Step::type == StepType::kPredict || Step::type == StepType::kUpdate) {
      return Index;
    } else {
      return first_predict_update_step_index<Scheme, Index + 1>();
    }
  }
}

template <typename Scheme, uint32_t End, uint32_t Index = 0>
constexpr uint32_t scale_count_before() noexcept {
  if constexpr (Index >= End) {
    return 0;
  } else {
    using Step = SchemeStep<Scheme, Index>;
    return (Step::type == StepType::kScaleEven || Step::type == StepType::kScaleOdd ? 1U : 0U) +
           scale_count_before<Scheme, End, Index + 1>();
  }
}

template <typename Scheme, uint32_t Index> constexpr uint32_t swap_count_from() noexcept {
  if constexpr (Index >= Scheme::num_steps) {
    return 0;
  } else {
    using Step = SchemeStep<Scheme, Index>;
    return (Step::type == StepType::kSwap ? 1U : 0U) + swap_count_from<Scheme, Index + 1>();
  }
}

template <typename Scheme> constexpr StepType inline_terminal_scale_type() noexcept {
  constexpr uint32_t last_step = last_predict_update_step_index<Scheme>();
  static_assert(last_step < Scheme::num_steps,
                "Inline terminal scaling requires a predict/update step");
  using LastStep = SchemeStep<Scheme, last_step>;
  constexpr bool target_even = LastStep::type == StepType::kUpdate;
  constexpr bool swapped = (swap_count_from<Scheme, last_step + 1>() & 1U) != 0;
  constexpr bool final_even = target_even != swapped;
  return final_even ? StepType::kScaleEven : StepType::kScaleOdd;
}

template <typename Scheme, StepType ScaleType, uint32_t Index = 0>
constexpr uint32_t terminal_scale_bits() noexcept {
  if constexpr (Index >= Scheme::num_steps) {
    return 0;
  } else {
    using Step = SchemeStep<Scheme, Index>;
    if constexpr (Step::type == ScaleType) {
      static_assert(Step::k == 1, "Terminal scale must contain exactly one coefficient");
      return Step::coeff_bits[0];
    } else {
      return terminal_scale_bits<Scheme, ScaleType, Index + 1>();
    }
  }
}

template <typename Scheme, bool InlineInverseScale, StepType ScaleType>
constexpr uint32_t maybe_inverse_scale_bits() noexcept {
  if constexpr (!InlineInverseScale) {
    return 0U;
  } else {
    constexpr uint32_t first_step = first_predict_update_step_index<Scheme>();
    static_assert(first_step < Scheme::num_steps,
                  "Inline inverse scaling requires a predict/update step");
    static_assert(scale_count_before<Scheme, first_step>() == 2,
                  "Inline inverse scaling requires two leading scales");
    static_assert(scale_count_before<Scheme, Scheme::num_steps>() == 2,
                  "Inverse scaling requires exactly two scales");
    constexpr uint32_t bits = terminal_scale_bits<Scheme, ScaleType>();
    static_assert(bits != 0, "Inline inverse scaling could not find the required reciprocal scale");
    return bits;
  }
}

// Number of routes the compute kernel executes per chunk (must match the host planner).
template <typename Scheme, bool InlineTerminalScale, bool InlineInverseScale>
constexpr uint32_t flat_route_count() noexcept {
  return executable_step_count<Scheme>() - (InlineTerminalScale ? 1U : 0U) -
         (InlineInverseScale ? 2U : 0U);
}

ALWI void flat_route_begin(const FlatTokens &tokens, const bool first_route) {
  if (first_route) {
    cb_wait_front(tokens.cb_ready, 1);
    cb_pop_front(tokens.cb_ready, 1);
  } else {
    cb_wait_front(tokens.cb_route, 1);
    cb_pop_front(tokens.cb_route, 1);
  }
}

ALWI void flat_route_end(const FlatTokens &tokens, const bool last_route) {
  const uint32_t cb = last_route ? tokens.cb_done : tokens.cb_route;
  cb_reserve_back(cb, 1);
  cb_push_back(cb, 1);
}

// Aligned: the step uses the aligned-tap path (K <= 3, no fused source/base scale). Every thread
// must agree on it and on K there, because the unpack thread issues one unpack per tap.
template <bool Aligned, uint32_t K, bool InlineTerminalScale, uint32_t TerminalScalePacked,
          bool ScaleSource, bool ScaleBase, uint32_t SourceScalePacked, uint32_t BaseScalePacked>
WAVELET_1D_STEP_ATTRIBUTES void
run_flat_predict_update_step(const uint32_t cb_frames, const std::array<uint32_t, K> h_coeffs,
                             const uint32_t base_page0, const uint32_t source_datum0,
                             const uint32_t block_count) {
  static_assert(K > 0 || !kSpecializePredictUpdateStep,
                "Predict/update steps must have at least one coefficient");
  static_assert(K <= device_protocol::kStepCoeffCapacity,
                "Step coefficient count exceeds device capacity");
#if defined(FLAT_ABLATE) && (FLAT_ABLATE & 4)
  return;
#endif
  if constexpr (Aligned) {
    static_assert(K >= 1 && K <= 3 && !ScaleSource && !ScaleBase, "aligned-tap path contract");
    // Tap j multiplies x[s + 16 + n - j] into output n: unpack it pre-shifted into DEST 1 + j.
    uint32_t tap_page[3] = {0, 0, 0};
    uint32_t tap_x[3] = {0, 0, 0};
#pragma GCC unroll 3
    for (uint32_t j = 0; j < K; ++j) {
      const uint32_t datum = source_datum0 + 16U - j;
      tap_page[j] = datum >> 2;
      tap_x[j] = datum & 3U;
    }
    uint32_t base_page = base_page0;
    // Nothing inside the block loop reconfigures the unpacker, the datacopy (ADDR_MOD 0/2/3) or
    // the tap kernel's ADDR_MOD 6/7, so both inits run once per route.
    copy_init(cb_frames);
#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 8))
    flat_taps_init();
#endif
    for (uint32_t block = 0; block < block_count; ++block) {
      tile_regs_acquire();
#pragma GCC unroll 3
      for (uint32_t j = 0; j < K; ++j) {
        UNPACK(TT_SETADCXX(p_setadc::UNP_A, tap_x[j] + 255U, tap_x[j]));
        copy_tile(cb_frames, tap_page[j], 1 + j);
        tap_page[j] += kBlockPages;
      }
      UNPACK(TTI_SETADCXX(p_setadc::UNP_A, 255, 0));
      copy_tile(cb_frames, base_page, kDstBase);
#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 8))
      flat_taps_tile<K>(h_coeffs);
#endif
      if constexpr (InlineTerminalScale) {
        scale_tile(kDstBase, TerminalScalePacked);
      }
      tile_regs_commit();
      tile_regs_wait();
      pack_tile<true>(kDstBase, cb_frames, base_page);
      tile_regs_release();
      base_page += kBlockPages;
    }
    return;
  }
  const uint32_t source_x = source_datum0 & 3U;
  uint32_t source_page = source_datum0 >> 2;
  uint32_t base_page = base_page0;
  copy_init(cb_frames);
#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 8))
  hstencil_init();
#endif
  for (uint32_t block = 0; block < block_count; ++block) {
    tile_regs_acquire();
    UNPACK(TT_SETADCXX(p_setadc::UNP_A, source_x + 255U, source_x));
    copy_tile(cb_frames, source_page, kDstSourceA);
    copy_tile(cb_frames, source_page + kSourceBPageOffset, kDstSourceB);
    UNPACK(TTI_SETADCXX(p_setadc::UNP_A, 255, 0));
    copy_tile(cb_frames, base_page, kDstBase);

#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 8))
    hstencil_plus_base_flat_tile<K, ScaleSource, ScaleBase, SourceScalePacked, BaseScalePacked>(
        h_coeffs, kDstSourceA, kDstSourceB, kDstBase);
#endif
    if constexpr (InlineTerminalScale) {
      scale_tile(kDstBase, TerminalScalePacked);
    }

    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(kDstBase, cb_frames, base_page);
    tile_regs_release();
    source_page += kBlockPages;
    base_page += kBlockPages;
  }
}

inline void run_flat_scale_step(const uint32_t cb_frames, const uint32_t scalar_packed,
                                const uint32_t base_page0, const uint32_t block_count) {
  uint32_t base_page = base_page0;
  copy_init(cb_frames);
  for (uint32_t block = 0; block < block_count; ++block) {
    tile_regs_acquire();
    copy_tile(cb_frames, base_page, kDstBase);
    scale_tile(kDstBase, scalar_packed);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(kDstBase, cb_frames, base_page);
    tile_regs_release();
    base_page += kBlockPages;
  }
}

// Common runtime args: [0] block count, then per executed route (base page, source datum).
// Page offset of the frame set the current chunk uses (chunk i -> set i % sets).
inline uint32_t g_flat_set_pages = 0;

ALWI uint32_t route_base_page(const uint32_t route) {
  return get_common_arg_val<uint32_t>(1U + 2U * route) + g_flat_set_pages;
}
ALWI uint32_t route_source_datum(const uint32_t route) {
  return get_common_arg_val<uint32_t>(2U + 2U * route) + 4U * g_flat_set_pages;
}

template <typename Scheme, bool InlineTerminalScale, bool InlineInverseScale, bool EvenNeedsScale,
          bool OddNeedsScale, uint32_t EvenScalePacked, uint32_t OddScalePacked, uint32_t StepIndex,
          uint32_t ExecutableIndex>
inline void run_flat_static_steps(const uint32_t cb_frames, const FlatTokens &tokens,
                                  const uint32_t block_count) {
  constexpr uint32_t route_count =
      flat_route_count<Scheme, InlineTerminalScale, InlineInverseScale>();
  if constexpr (StepIndex < Scheme::num_steps) {
    using Step = SchemeStep<Scheme, StepIndex>;
    if constexpr (Step::type == StepType::kSwap) {
      run_flat_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, OddNeedsScale,
                            EvenNeedsScale, OddScalePacked, EvenScalePacked, StepIndex + 1,
                            ExecutableIndex>(cb_frames, tokens, block_count);
    } else if constexpr (Step::type == StepType::kPredict || Step::type == StepType::kUpdate) {
      constexpr uint32_t last_predict_update = last_predict_update_step_index<Scheme>();
      constexpr bool inline_terminal_scale =
          InlineTerminalScale && StepIndex == last_predict_update;
      constexpr bool predict = Step::type == StepType::kPredict;
      constexpr bool scale_source =
          InlineInverseScale && (predict ? EvenNeedsScale : OddNeedsScale);
      constexpr bool scale_base = InlineInverseScale && (predict ? OddNeedsScale : EvenNeedsScale);
      constexpr uint32_t source_scale_bits = predict ? EvenScalePacked : OddScalePacked;
      constexpr uint32_t base_scale_bits = predict ? OddScalePacked : EvenScalePacked;
      constexpr StepType scale_type = inline_terminal_scale_type<Scheme>();
      constexpr uint32_t scale_bits = terminal_scale_bits<Scheme, scale_type>();
      flat_route_begin(tokens, ExecutableIndex == 0);
      const uint32_t base_page0 = route_base_page(ExecutableIndex);
      const uint32_t source_datum0 = route_source_datum(ExecutableIndex);
      constexpr bool aligned = kFlatAlignedTaps && Step::k >= 1 && Step::k <= 3 &&
                               !scale_source && !scale_base;
      if constexpr (kSpecializePredictUpdateStep) {
        run_flat_predict_update_step<aligned, Step::k, inline_terminal_scale, scale_bits, scale_source,
                                     scale_base, source_scale_bits, base_scale_bits>(
            cb_frames, Step::coeff_bits, base_page0, source_datum0, block_count);
      } else {
        constexpr uint32_t k = aligned ? Step::k : 0;
        run_flat_predict_update_step<aligned, k, false, 0, false, false, 0, 0>(
            cb_frames, std::array<uint32_t, k>{}, base_page0, source_datum0, block_count);
      }
      flat_route_end(tokens, ExecutableIndex + 1 == route_count);
      run_flat_static_steps<Scheme, InlineTerminalScale, InlineInverseScale,
                            predict ? EvenNeedsScale : false, predict ? false : OddNeedsScale,
                            EvenScalePacked, OddScalePacked, StepIndex + 1, ExecutableIndex + 1>(
          cb_frames, tokens, block_count);
    } else if constexpr (Step::type == StepType::kScaleEven || Step::type == StepType::kScaleOdd) {
      constexpr uint32_t first_predict_update = first_predict_update_step_index<Scheme>();
      if constexpr (InlineInverseScale && StepIndex < first_predict_update) {
        run_flat_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                              OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                              ExecutableIndex>(cb_frames, tokens, block_count);
      } else if constexpr (InlineTerminalScale) {
        if constexpr (Step::type == inline_terminal_scale_type<Scheme>()) {
          run_flat_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                                OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                                ExecutableIndex>(cb_frames, tokens, block_count);
        } else {
          static_assert(Step::k == 1, "Scale steps must have exactly one coefficient");
          flat_route_begin(tokens, ExecutableIndex == 0);
          run_flat_scale_step(cb_frames, Step::coeff_bits[0], route_base_page(ExecutableIndex),
                              block_count);
          flat_route_end(tokens, ExecutableIndex + 1 == route_count);
          run_flat_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                                OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                                ExecutableIndex + 1>(cb_frames, tokens, block_count);
        }
      } else {
        static_assert(InlineInverseScale,
                      "Every production scale route must use an inline scale policy");
      }
    }
  } else {
    static_assert(ExecutableIndex == route_count, "Flat route enumeration mismatch");
    static_assert(!InlineInverseScale || ((!EvenNeedsScale || EvenScalePacked == 0x3f800000U) &&
                                          (!OddNeedsScale || OddScalePacked == 0x3f800000U)),
                  "Inline inverse scaling left a final stream unscaled");
  }
}

template <typename Scheme> void lwt_flat_compute() {
  constexpr uint32_t cb_frames = get_compile_time_arg_val(0);
  const FlatTokens tokens{
      .cb_ready = get_compile_time_arg_val(1),
      .cb_route = get_compile_time_arg_val(2),
      .cb_done = get_compile_time_arg_val(3),
  };
  static_assert(kInlineTerminalScale != kInlineInverseScale,
                "Exactly one scale policy must be selected for LWT or ILWT");
  constexpr uint32_t inverse_even_scale =
      maybe_inverse_scale_bits<Scheme, kInlineInverseScale, StepType::kScaleEven>();
  constexpr uint32_t inverse_odd_scale =
      maybe_inverse_scale_bits<Scheme, kInlineInverseScale, StepType::kScaleOdd>();
  const uint32_t chunk_count = get_arg_val<uint32_t>(0);
  const uint32_t sets = get_arg_val<uint32_t>(1);
  const uint32_t set_pages = get_arg_val<uint32_t>(2);
  const uint32_t block_count = get_common_arg_val<uint32_t>(0);
  for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
    g_flat_set_pages = sets > 1 ? (chunk & 1U) * set_pages : 0U;
    run_flat_static_steps<Scheme, kInlineTerminalScale, kInlineInverseScale, kInlineInverseScale,
                          kInlineInverseScale, inverse_even_scale, inverse_odd_scale, 0, 0>(
        cb_frames, tokens, block_count);
  }
}

} // namespace ttwt::operations::wavelet::kernels

#undef WAVELET_1D_STEP_ATTRIBUTES

void kernel_main() {
  constexpr uint32_t cb_frames = get_compile_time_arg_val(0);
  compute_kernel_hw_startup(cb_frames, cb_frames);
  copy_init(cb_frames);
  ttwt::operations::wavelet::kernels::lwt_flat_compute<WAVELET_1D_ACTIVE_SCHEME_TYPE>();
}
