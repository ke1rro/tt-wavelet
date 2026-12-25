// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Lifting compute (Wormhole and Blackhole). Both split streams live in one raw CB of 16 B pages
// ("frames") in absolute stream coordinates. Each route updates its base frame in place per
// 1024-element block: the unpacker reads tiles from L1 at any datum offset (page index + ADC X
// start), the SFPU applies the stencil, the packer writes the block back. Token CBs (no data):
// reader -ready-> UNPACK (chunk loaded), PACK -route-> UNPACK (route packed), PACK -done-> writer
// (chunk complete).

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
#include "../primitives/interleave.hpp"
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
// A block is one 32x32 FP32 tile: 1024 elements = 256 pages of 16 B.
constexpr uint32_t kBlockPages = 256;
// Source B starts 16 elements (4 pages) after source A.
constexpr uint32_t kSourceBPageOffset = 4;
constexpr bool kInlineTerminalScale = LWT_INLINE_TERMINAL_SCALE != 0;
constexpr bool kInlineInverseScale = ILWT_INLINE_INVERSE_SCALE != 0;
constexpr bool kAlignedTaps = true;

static_assert(kDstSourceB <
                  get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>(),
              "1D stencil exceeds the available FP32 destination capacity");

#if defined(TRISC_MATH)
#define WAVELET_1D_STEP_ATTRIBUTES inline
constexpr bool kSpecializePredictUpdateStep = true;
#else
#define WAVELET_1D_STEP_ATTRIBUTES __attribute__((noinline, noclone))
constexpr bool kSpecializePredictUpdateStep = false;
#endif

// How the step functions take a route's coefficients. By value, every inlined route of a long 2D
// kernel gets its own stack slot, which overflows the 1 KB UNPACK/PACK stack on Wormhole, so
// Wormhole passes references to static storage.
#if defined(ARCH_WORMHOLE)
template <uint32_t K> using CoeffsArg = const std::array<uint32_t, K> &;
#else
template <uint32_t K> using CoeffsArg = const std::array<uint32_t, K>;
#endif

// Coefficients that UNPACK and PACK pass to the step functions but never read.
template <uint32_t K> inline constexpr std::array<uint32_t, K> kUnreadCoeffs{};

struct FrameTokens {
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

// Routes executed per chunk; must match the host planner.
template <typename Scheme, bool InlineTerminalScale, bool InlineInverseScale>
constexpr uint32_t executed_route_count() noexcept {
  return executable_step_count<Scheme>() - (InlineTerminalScale ? 1U : 0U) -
         (InlineInverseScale ? 2U : 0U);
}

// Route token helpers stay noinline: inlined into each of the ~100 routes of a coif17 2D kernel
// they would overflow the kernel config buffer.
__attribute__((noinline)) void route_begin(const FrameTokens &tokens, const bool first_route) {
  if (first_route) {
    cb_wait_front(tokens.cb_ready, 1);
    cb_pop_front(tokens.cb_ready, 1);
  } else {
    cb_wait_front(tokens.cb_route, 1);
    cb_pop_front(tokens.cb_route, 1);
  }
}

__attribute__((noinline)) void route_end(const FrameTokens &tokens, const bool last_route) {
  const uint32_t cb = last_route ? tokens.cb_done : tokens.cb_route;
  cb_reserve_back(cb, 1);
  cb_push_back(cb, 1);
}

// Pipelined unpack-to-DEST for aligned-tap blocks: UNPACK fills one DEST half per block while the
// SFPU works on the other. A block's K + 1 <= 4 tiles never cross a half.
//   PACK   --kSemHalfFree-->  UNPACK  (half packed and released; starts at 2)
//   UNPACK --kSemUnpacked-->  MATH    (every tile of the block is in DEST)
// On Blackhole a ZEROACC racing an unpack write drops its DstRowValid update, so PACK releases
// halves without ZEROACC and MATH revalidates a route's first block with ZEROACC Revert (undefined
// on Wormhole, which skips it). The LLK uses these two semaphores only in experimental ops.
constexpr uint32_t kSemHalfFree = ckernel::semaphore::FPU_SFPU;
constexpr uint32_t kSemUnpacked = ckernel::semaphore::UNPACK_MATH_DONE;

// Once per kernel: UNPACK seeds both semaphores and MATH waits for it. PACK needs no wait: it posts
// kSemHalfFree only after packing a block, which follows UNPACK's init.
inline void pipeline_startup() {
#if defined(TRISC_UNPACK)
  ckernel::tensix_sync();
  TTI_SEMINIT(2, 2, ckernel::semaphore::t6_sem(kSemHalfFree));
  TTI_SEMINIT(2, 0, ckernel::semaphore::t6_sem(kSemUnpacked));
  ckernel::tensix_sync();
  ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 1);
#elif defined(TRISC_MATH)
  (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
#endif
}

#if defined(TRISC_UNPACK)
// One FP32 tile from L1 (16 B units, CB base included) to absolute DEST address 16 * (4 + row),
// with the same config-context double-buffering as _llk_unpack_A_.
ALWI void unpack_dest_tile(const uint32_t l1_address, const uint32_t dest_address,
                           const bool claim_half) {
  TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
  volatile uint32_t tt_reg_ptr *cfg = ckernel::get_cfg_pointer();
  ckernel::unpacker::wait_for_next_context(2);
  if (unp_cfg_context == 0) {
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = l1_address;
  } else {
    cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = l1_address;
  }
  ckernel::semaphore_post(ckernel::semaphore::UNPACK_SYNC);
  if (unp_cfg_context == 0) {
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dest_address);
  } else {
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dest_address);
  }
  TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
  if (claim_half) {
    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC,
                ckernel::semaphore::t6_sem(kSemHalfFree), p_stall::STALL_ON_ZERO);
    TTI_SEMGET(ckernel::semaphore::t6_sem(kSemHalfFree));
  }
  ckernel::ckernel_template::run();
  ckernel::t6_semaphore_get(ckernel::semaphore::UNPACK_SYNC);
  ckernel::unpacker::switch_config_context(unp_cfg_context);
}
#endif

// Per block: base += sum_j h_j * tap_j, tap j read from page tap_page[j] at datum tap_x[j]; the
// result (DEST tile K, scaled if PostScalePacked != 0) is packed back over the base.
// noinline: inlined into each of the ~100 coif17 2D routes it overflows the kernel config buffer.
template <uint32_t K, uint32_t PostScalePacked>
__attribute__((noinline)) void
run_tap_blocks(const uint32_t cb_frames, const std::array<uint32_t, K> &h_coeffs,
               uint32_t (&tap_page)[3], const uint32_t (&tap_x)[3], const uint32_t base_page0,
               const uint32_t block_count) {
  // Inits once per route: the block loop never reconfigures the unpacker, the datacopy's
  // ADDR_MOD 0/2/3 or the tap kernel's ADDR_MOD 6/7.
  copy_init(cb_frames);
  lm_taps_init<K>();
  constexpr uint32_t kOut = K; // the macro taps store the result over the last tap
#if defined(TRISC_UNPACK)
  const uint32_t operand_id = get_operand_id(cb_frames);
  const uint32_t l1_base = get_local_cb_interface(operand_id).fifo_rd_ptr - 1;
  const uint32_t page_units = get_local_cb_interface(operand_id).fifo_page_size;
  uint32_t half = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
  TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0); // no address bit swizzle for unpack-to-DEST
  cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
  cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
  uint32_t base_page = base_page0;
  for (uint32_t block = 0; block < block_count; ++block) {
    const uint32_t dest_rows = half != 0 ? DEST_REGISTER_HALF_SIZE : 0U;
#pragma GCC unroll 3
    for (uint32_t j = 0; j < K; ++j) {
      TT_SETADCXX(p_setadc::UNP_A, tap_x[j] + 255U, tap_x[j]);
      unpack_dest_tile(l1_base + page_units * tap_page[j], 16U * (4U + ((1U + j) << 6) + dest_rows),
                       j == 0);
      tap_page[j] += kBlockPages;
    }
    TTI_SETADCXX(p_setadc::UNP_A, 255, 0);
    unpack_dest_tile(l1_base + page_units * base_page, 16U * (4U + dest_rows), false);
    ckernel::t6_semaphore_post<p_stall::UNPACK0>(kSemUnpacked);
    base_page += kBlockPages;
    half ^= 1U;
  }
  // Restore the LLK unpacker state (the post above already waited for the last unpack).
  cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
  cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
  cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
  cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
  TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
#if defined(ARCH_WORMHOLE)
  // As the Wormhole LLK's unpack_to_dest_tile_done (TEN-3868): one UNPACR to SrcA after the last
  // UNPACR to DEST keeps later SrcA hand-offs defined.
  TTI_SETADCXX(p_setadc::UNP_A, FACE_C_DIM - 1, 0x0);
  TT_UNPACR(SrcA, 0, 0, unp_cfg_context, 0, 1 /* OvrdThreadId */, 0 /* Dvalid */,
            p_unpacr::RAREFYB_DISABLE, 1, 0, 0, 0, 1);
  TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0x0);
#endif
#elif defined(TRISC_MATH)
  ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, ckernel::dest_offset_id);
  for (uint32_t block = 0; block < block_count; ++block) {
    tile_regs_acquire();
    TTI_SEMWAIT(p_stall::STALL_SYNC, ckernel::semaphore::t6_sem(kSemUnpacked),
                p_stall::STALL_ON_ZERO);
    TTI_SEMGET(ckernel::semaphore::t6_sem(kSemUnpacked));
#if defined(ARCH_BLACKHOLE)
    if (block == 0) {
      // ZEROACC Revert: a preceding standard route's release ZEROACC can race the first unpack.
#pragma GCC unroll 0
      for (uint32_t face = 0; face < 4U * (K + 1U); ++face) {
        TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, face);
      }
    }
#endif
    lm_taps_tile<K>(h_coeffs);
    if constexpr (PostScalePacked != 0) {
      scale_tile(kOut, PostScalePacked);
    }
    tile_regs_commit();
  }
#elif defined(TRISC_PACK)
  uint32_t base_page = base_page0;
  for (uint32_t block = 0; block < block_count; ++block) {
    tile_regs_wait();
    pack_tile<true>(kOut, cb_frames, base_page);
    // tile_regs_release() without ZEROACC: every block rewrites all its DEST tiles, and no
    // ZEROACC in flight means no unpack write loses its DstRowValid update.
    TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
    TTI_SEMGET(ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK));
    TTI_SEMPOST(ckernel::semaphore::t6_sem(kSemHalfFree));
    ckernel::packer::flip_packer_dest_offset_id();
    ckernel::packer::select_packer_dest_registers<DST_SYNC_MODE>();
    base_page += kBlockPages;
  }
#endif
}

// Aligned selects the aligned-tap path (K <= 3, no fused scale). All threads must agree on Aligned
// and K, because UNPACK issues one unpack per tap.
template <bool Aligned, uint32_t K, bool InlineTerminalScale, uint32_t TerminalScalePacked,
          bool ScaleSource, bool ScaleBase, uint32_t SourceScalePacked, uint32_t BaseScalePacked>
WAVELET_1D_STEP_ATTRIBUTES void
run_predict_update_step(const uint32_t cb_frames, CoeffsArg<K> h_coeffs, const uint32_t base_page0,
                        const uint32_t source_datum0, const uint32_t block_count) {
  static_assert(K > 0 || !kSpecializePredictUpdateStep,
                "Predict/update steps must have at least one coefficient");
  static_assert(K <= device_protocol::kStepCoeffCapacity,
                "Step coefficient count exceeds device capacity");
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
    run_tap_blocks<K, InlineTerminalScale ? TerminalScalePacked : 0U>(
        cb_frames, h_coeffs, tap_page, tap_x, base_page0, block_count);
    return;
  }
  const uint32_t source_x = source_datum0 & 3U;
  uint32_t source_page = source_datum0 >> 2;
  uint32_t base_page = base_page0;
  copy_init(cb_frames);
  hstencil_init();
  for (uint32_t block = 0; block < block_count; ++block) {
    tile_regs_acquire();
    UNPACK(TT_SETADCXX(p_setadc::UNP_A, source_x + 255U, source_x));
    copy_tile(cb_frames, source_page, kDstSourceA);
#if defined(ARCH_WORMHOLE)
    // Wormhole's copy_tile resets the X range (TEN-3868 dummy unpack): restore source B's window.
    UNPACK(TT_SETADCXX(p_setadc::UNP_A, source_x + 255U, source_x));
#endif
    copy_tile(cb_frames, source_page + kSourceBPageOffset, kDstSourceB);
    UNPACK(TTI_SETADCXX(p_setadc::UNP_A, 255, 0));
    copy_tile(cb_frames, base_page, kDstBase);

    hstencil_plus_base_aligned_tile<K, ScaleSource, ScaleBase, SourceScalePacked, BaseScalePacked>(
        h_coeffs, kDstSourceA, kDstSourceB, kDstBase);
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

// Strided aligned taps (2D vertical pass, Stride datums per sample): tap j starts at datum
// source_datum0 + (16 - j) * Stride, a whole 16 B page when Stride == 16.
template <uint32_t K, uint32_t Stride, uint32_t PostScalePacked>
WAVELET_1D_STEP_ATTRIBUTES void
run_aligned_group(const uint32_t cb_frames, CoeffsArg<K> h_coeffs, const uint32_t base_page0,
                  const uint32_t source_datum0, const uint32_t block_count) {
  static_assert(K >= 1 && K <= 3, "aligned-tap group holds 1..3 taps");
  uint32_t tap_page[3] = {0, 0, 0};
  uint32_t tap_x[3] = {0, 0, 0};
#pragma GCC unroll 3
  for (uint32_t j = 0; j < K; ++j) {
    const uint32_t datum = source_datum0 + (16U - j) * Stride;
    tap_page[j] = datum >> 2;
    tap_x[j] = datum & 3U;
  }
  run_tap_blocks<K, PostScalePacked>(cb_frames, h_coeffs, tap_page, tap_x, base_page0, block_count);
}

// Coefficients h[Offset, Offset + N) with a fused source scale (multiplies every tap) and a fused
// base scale (applied after the sum, so the taps are divided by it).
template <uint32_t K, uint32_t Offset, uint32_t N>
constexpr std::array<uint32_t, N> folded_coeff_group(const std::array<uint32_t, K> &h,
                                                     const uint32_t source_scale_bits,
                                                     const uint32_t base_scale_bits) {
  std::array<uint32_t, N> out{};
  for (uint32_t i = 0; i < N; ++i) {
    float value = __builtin_bit_cast(float, h[Offset + i]);
    if (source_scale_bits != 0) {
      value = value * __builtin_bit_cast(float, source_scale_bits);
    }
    if (base_scale_bits != 0) {
      value = value / __builtin_bit_cast(float, base_scale_bits);
    }
    out[i] = __builtin_bit_cast(uint32_t, value);
  }
  return out;
}

// A strided predict/update step as ceil(K / 3) aligned-tap groups. Each later group re-reads the
// base the previous one packed, so groups hand over through the route token like routes do.
template <typename Step, uint32_t Stride, uint32_t Group, bool ScaleSource, bool ScaleBase,
          uint32_t SourceScalePacked, uint32_t BaseScalePacked, uint32_t TerminalScalePacked>
inline void run_strided_groups(const uint32_t cb_frames, const FrameTokens &tokens,
                               const uint32_t base_page0, const uint32_t source_datum0,
                               const uint32_t block_count) {
  constexpr uint32_t K = Step::k;
  constexpr uint32_t group_count = (K + 2U) / 3U;
  if constexpr (Group < group_count) {
    constexpr uint32_t offset = 3U * Group;
    constexpr uint32_t n = K - offset < 3U ? K - offset : 3U;
    constexpr bool last = Group + 1U == group_count;
    constexpr uint32_t post = !last ? 0U : (ScaleBase ? BaseScalePacked : TerminalScalePacked);
    if constexpr (Group > 0) {
      route_end(tokens, false);
      route_begin(tokens, false);
    }
    if constexpr (kSpecializePredictUpdateStep) {
      static constexpr std::array<uint32_t, n> h = folded_coeff_group<K, offset, n>(
          Step::coeff_bits, ScaleSource ? SourceScalePacked : 0U, ScaleBase ? BaseScalePacked : 0U);
      run_aligned_group<n, Stride, post>(cb_frames, h, base_page0, source_datum0 - offset * Stride,
                                         block_count);
    } else {
      run_aligned_group<n, Stride, 0>(cb_frames, kUnreadCoeffs<n>, base_page0,
                                      source_datum0 - offset * Stride, block_count);
    }
    run_strided_groups<Step, Stride, Group + 1, ScaleSource, ScaleBase, SourceScalePacked,
                       BaseScalePacked, TerminalScalePacked>(cb_frames, tokens, base_page0,
                                                             source_datum0, block_count);
  }
}

inline void run_scale_step(const uint32_t cb_frames, const uint32_t scalar_packed,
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

// Common runtime args per phase: [block count, then per route (base page, source datum)]; a 2D
// program appends phase 1's table after phase 0's. g_set_pages: the chunk's frame-set offset.
inline uint32_t g_set_pages = 0;
inline uint32_t g_args_offset = 0;

ALWI uint32_t route_base_page(const uint32_t route) {
  return get_common_arg_val<uint32_t>(g_args_offset + 1U + 2U * route) + g_set_pages;
}
ALWI uint32_t route_source_datum(const uint32_t route) {
  return get_common_arg_val<uint32_t>(g_args_offset + 2U + 2U * route) + 4U * g_set_pages;
}

// Stride: datums per sample of the pass (1: 1D / 2D horizontal, 16: 2D vertical strips).
template <typename Scheme, bool InlineTerminalScale, bool InlineInverseScale, bool EvenNeedsScale,
          bool OddNeedsScale, uint32_t EvenScalePacked, uint32_t OddScalePacked, uint32_t StepIndex,
          uint32_t ExecutableIndex, uint32_t Stride>
inline void run_static_steps(const uint32_t cb_frames, const FrameTokens &tokens,
                             const uint32_t block_count) {
  constexpr uint32_t route_count =
      executed_route_count<Scheme, InlineTerminalScale, InlineInverseScale>();
  if constexpr (StepIndex < Scheme::num_steps) {
    using Step = SchemeStep<Scheme, StepIndex>;
    if constexpr (Step::type == StepType::kSwap) {
      run_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, OddNeedsScale,
                       EvenNeedsScale, OddScalePacked, EvenScalePacked, StepIndex + 1,
                       ExecutableIndex, Stride>(cb_frames, tokens, block_count);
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
      route_begin(tokens, ExecutableIndex == 0);
      const uint32_t base_page0 = route_base_page(ExecutableIndex);
      const uint32_t source_datum0 = route_source_datum(ExecutableIndex);
      if constexpr (Stride != 1) {
        run_strided_groups<Step, Stride, 0, scale_source, scale_base, source_scale_bits,
                           base_scale_bits, inline_terminal_scale ? scale_bits : 0U>(
            cb_frames, tokens, base_page0, source_datum0, block_count);
      } else {
        constexpr bool aligned =
            kAlignedTaps && Step::k >= 1 && Step::k <= 3 && !scale_source && !scale_base;
        if constexpr (kSpecializePredictUpdateStep) {
          run_predict_update_step<aligned, Step::k, inline_terminal_scale, scale_bits, scale_source,
                                  scale_base, source_scale_bits, base_scale_bits>(
              cb_frames, Step::coeff_bits, base_page0, source_datum0, block_count);
        } else {
          constexpr uint32_t k = aligned ? Step::k : 0;
          run_predict_update_step<aligned, k, false, 0, false, false, 0, 0>(
              cb_frames, kUnreadCoeffs<k>, base_page0, source_datum0, block_count);
        }
      }
      route_end(tokens, ExecutableIndex + 1 == route_count);
      run_static_steps<Scheme, InlineTerminalScale, InlineInverseScale,
                       predict ? EvenNeedsScale : false, predict ? false : OddNeedsScale,
                       EvenScalePacked, OddScalePacked, StepIndex + 1, ExecutableIndex + 1, Stride>(
          cb_frames, tokens, block_count);
    } else if constexpr (Step::type == StepType::kScaleEven || Step::type == StepType::kScaleOdd) {
      constexpr uint32_t first_predict_update = first_predict_update_step_index<Scheme>();
      if constexpr (InlineInverseScale && StepIndex < first_predict_update) {
        run_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                         OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                         ExecutableIndex, Stride>(cb_frames, tokens, block_count);
      } else if constexpr (InlineTerminalScale) {
        if constexpr (Step::type == inline_terminal_scale_type<Scheme>()) {
          run_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                           OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                           ExecutableIndex, Stride>(cb_frames, tokens, block_count);
        } else {
          static_assert(Step::k == 1, "Scale steps must have exactly one coefficient");
          route_begin(tokens, ExecutableIndex == 0);
          run_scale_step(cb_frames, Step::coeff_bits[0], route_base_page(ExecutableIndex),
                         block_count);
          route_end(tokens, ExecutableIndex + 1 == route_count);
          run_static_steps<Scheme, InlineTerminalScale, InlineInverseScale, EvenNeedsScale,
                           OddNeedsScale, EvenScalePacked, OddScalePacked, StepIndex + 1,
                           ExecutableIndex + 1, Stride>(cb_frames, tokens, block_count);
        }
      } else {
        static_assert(InlineInverseScale,
                      "Every production scale route must use an inline scale policy");
      }
    }
  } else {
    static_assert(ExecutableIndex == route_count, "Route enumeration mismatch");
    static_assert(!InlineInverseScale || ((!EvenNeedsScale || EvenScalePacked == 0x3f800000U) &&
                                          (!OddNeedsScale || OddScalePacked == 0x3f800000U)),
                  "Inline inverse scaling left a final stream unscaled");
  }
}

#ifndef LWT_PHASES
#define LWT_PHASES 1
#endif
#ifndef LWT_PHASE0_STRIDE
#define LWT_PHASE0_STRIDE 1
#endif
#ifndef LWT_PHASE1_STRIDE
#define LWT_PHASE1_STRIDE 1
#endif

#if defined(LWT_T2_INTERLEAVE) && defined(TRISC_PACK)
// 1D inverse: TRISC2, which drives the packer and mostly waits on it, interleaves the first part of
// each chunk's output sticks from the reconstructed even/odd frames (the writer does the rest). It
// reaches L1 through another port than the reader and writer. Per chunk, the writer posts a job on
// the job CB, and TRISC2 fills the slots of the slot CB, which the writer drains to DRAM. TRISC2
// drives both CBs by hand: only its write-side CB state is initialized, and the compute CB API
// keeps waits on UNPACK.
constexpr uint32_t kT2JobCb = get_compile_time_arg_val(4);
constexpr uint32_t kT2SlotCb = get_compile_time_arg_val(5);
constexpr uint32_t kT2SlotSticks = get_compile_time_arg_val(6);

inline uint32_t g_t2_jobs_taken = 0;
inline uint32_t g_t2_slots_pushed = 0;

ALWI uint32_t cb_base_bytes(const uint32_t cb) {
  const auto &cb_interface = get_local_cb_interface(cb);
  return (cb_interface.fifo_limit - cb_interface.fifo_size) << cb_addr_shift;
}

ALWI uint32_t cb_page_bytes(const uint32_t cb) {
  return get_local_cb_interface(cb).fifo_page_size << cb_addr_shift;
}

ALWI uint16_t stream_count(volatile uint32_t *reg) {
  return static_cast<uint16_t>(reg_read(reinterpret_cast<uint32_t>(reg)));
}

ALWI void t2_fence() { asm volatile("fence" ::: "memory"); }

inline void t2_interleave_chunk(const FrameTokens &tokens) {
  namespace il = interleave;
  // The done token's counter is written by a Tensix STOREREG behind a PACK stall, so once it
  // matches this thread's count, the chunk's frames are in L1.
  const uint16_t done =
      static_cast<uint16_t>(get_local_cb_interface(tokens.cb_done).tiles_received);
  while (stream_count(get_cb_tiles_received_ptr(tokens.cb_done)) != done) {
  }
  while (stream_count(get_cb_tiles_received_ptr(kT2JobCb)) ==
         static_cast<uint16_t>(g_t2_jobs_taken)) {
  }
  // Drop stale L0 lines: the job and the frames were written by other clients.
  t2_fence();
  const uint32_t job_pages = get_local_cb_interface(kT2JobCb).fifo_num_pages;
  const auto *job = reinterpret_cast<const volatile uint32_t *>(
      cb_base_bytes(kT2JobCb) + (g_t2_jobs_taken % job_pages) * cb_page_bytes(kT2JobCb));
  const auto *even = reinterpret_cast<const uint32_t *>(job[il::kJobEvenAddr]);
  const auto *odd = reinterpret_cast<const uint32_t *>(job[il::kJobOddAddr]);
  const uint32_t left_pad = job[il::kJobLeftPad];
  const uint32_t output_begin = job[il::kJobOutputBegin];
  const uint32_t output_end = output_begin + job[il::kJobOutputLength];
  const uint32_t stick_count = job[il::kJobTrisc2Sticks];
  t2_fence(); // the job loads complete before the writer may reuse the page
  ++g_t2_jobs_taken;
  get_cb_tiles_acked_ptr(kT2JobCb)[0] += 1;

  const uint32_t slot_base = cb_base_bytes(kT2SlotCb);
  const uint32_t slot_bytes = cb_page_bytes(kT2SlotCb);
  const uint32_t slots = get_local_cb_interface(kT2SlotCb).fifo_num_pages;
  const uint32_t first_stick = output_begin / il::kStickWidth;
  for (uint32_t batch_begin = 0; batch_begin < stick_count; batch_begin += kT2SlotSticks) {
    const uint32_t batch_count =
        stick_count - batch_begin < kT2SlotSticks ? stick_count - batch_begin : kT2SlotSticks;
    while (static_cast<uint16_t>(static_cast<uint16_t>(g_t2_slots_pushed) -
                                 stream_count(get_cb_tiles_acked_ptr(kT2SlotCb))) >= slots) {
    }
    const uint32_t staging = slot_base + (g_t2_slots_pushed % slots) * slot_bytes;
    il::fill_sticks(staging, even, odd, left_pad, first_stick + batch_begin, batch_count,
                    output_end);
    // Publish the slot only once its stores were processed: drain the store queue, read the last
    // word back through the same L1 port, and wait for it before the counter store.
    t2_fence();
    (void)*reinterpret_cast<volatile uint32_t *>(staging + batch_count * il::kStickBytes - 4U);
    t2_fence();
    ++g_t2_slots_pushed;
    get_cb_tiles_received_ptr(kT2SlotCb)[0] += 1;
  }
}
#endif

// Runtime args: [0] phase-0 chunks, [1] frame sets, [2] pages per set, [3] phase-1 chunks (2D).
// Both phases form one chunk sequence: frame-set rotation and reader/writer tokens continue.
template <typename Scheme> void lwt_compute() {
  constexpr uint32_t cb_frames = get_compile_time_arg_val(0);
  const FrameTokens tokens{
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
  constexpr uint32_t route_count =
      executed_route_count<Scheme, kInlineTerminalScale, kInlineInverseScale>();
  const uint32_t phase0_chunks = get_arg_val<uint32_t>(0);
  const uint32_t sets = get_arg_val<uint32_t>(1);
  const uint32_t set_pages = get_arg_val<uint32_t>(2);
  const uint32_t phase1_chunks = LWT_PHASES > 1 ? get_arg_val<uint32_t>(3) : 0U;
  const uint32_t phase1_offset = 1U + 2U * route_count;
  const uint32_t block_count0 = get_common_arg_val<uint32_t>(0);
  const uint32_t block_count1 = LWT_PHASES > 1 ? get_common_arg_val<uint32_t>(phase1_offset) : 0U;
  const uint32_t chunk_count = phase0_chunks + phase1_chunks;
  // Chunk i uses frame set i % sets.
  uint32_t set = 0;
  for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
    g_set_pages = set * set_pages;
    set = set + 1U == sets ? 0U : set + 1U;
    if (chunk < phase0_chunks) {
      g_args_offset = 0;
      run_static_steps<Scheme, kInlineTerminalScale, kInlineInverseScale, kInlineInverseScale,
                       kInlineInverseScale, inverse_even_scale, inverse_odd_scale, 0, 0,
                       LWT_PHASE0_STRIDE>(cb_frames, tokens, block_count0);
#if defined(LWT_T2_INTERLEAVE) && defined(TRISC_PACK)
      t2_interleave_chunk(tokens);
#endif
    } else {
#if LWT_PHASES > 1
      g_args_offset = phase1_offset;
      run_static_steps<Scheme, kInlineTerminalScale, kInlineInverseScale, kInlineInverseScale,
                       kInlineInverseScale, inverse_even_scale, inverse_odd_scale, 0, 0,
                       LWT_PHASE1_STRIDE>(cb_frames, tokens, block_count1);
#endif
    }
  }
}

} // namespace ttwt::operations::wavelet::kernels

#undef WAVELET_1D_STEP_ATTRIBUTES

void kernel_main() {
  constexpr uint32_t cb_frames = get_compile_time_arg_val(0);
  compute_kernel_hw_startup(cb_frames, cb_frames);
  copy_init(cb_frames);
  ttwt::operations::wavelet::kernels::pipeline_startup();
  ttwt::operations::wavelet::kernels::lwt_compute<WAVELET_1D_ACTIVE_SCHEME_TYPE>();
}
