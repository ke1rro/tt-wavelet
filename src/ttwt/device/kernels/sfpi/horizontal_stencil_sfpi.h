// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Register allocation:
//   LREG0: f_e_0 (input1 even)
//   LREG1: f_o_0 (input1 odd)
//   LREG2: f_e_1 (input2 even)
//   LREG3: f_o_1 (input2 odd)
//   LREG4: g_e (accumulator for even output)
//   LREG5: g_o (accumulator for odd output)
//   LREG6: tmp (broadcast coefficient)
//   LREG7: temporary MAD result / lane-position scratch
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "lwt_sfpi_common.h"
#include "scale_sfpi.h"
#include "../../protocol/lwt_config.hpp"

namespace ckernel {
namespace sfpu {

inline void _horizontal_stencil_init() {
  _init_sfpu_config_reg();

  addr_mod_t addr_mod{.dest = {.incr = 0}};
  addr_mod.set(ADDR_MOD_3);
  math::reset_counters(p_setrwc::SET_ABD_F);

  // Enable all lanes
  TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
}

inline void _horizontal_stencil_rotate_(std::uint32_t a_reg, std::uint32_t b_reg) {
#if defined(ARCH_WORMHOLE)
  // Wormhole SHFLSHR1 lane zero is unpredictable; select the ROR halo explicitly.
  TTI_SFPSHFT2(0, a_reg, a_reg, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
  TTI_SFPNOP;
  TTI_SFPSHFT2(0, b_reg, b_reg, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
  TTI_SFPNOP;
  TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG7, 0);
  TTI_SFPSHFT(28, 0, p_sfpu::LREG7, 1);
  TTI_SFPSETCC(0, p_sfpu::LREG7, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
  TTI_SFPMOV(0, a_reg, b_reg, 0);
  TTI_SFPENCC(0, 0, 0, sfpi::SFPENCC_MOD1_EU_R1);
#elif defined(ARCH_BLACKHOLE)
  // Blackhole SFPSHFT2 defines SHFLSHR1 lane zero as zero; use ROR for both registers and select
  // the halo explicitly. SFPAND MOD1_USE_VB is specified in
  // tt-isa-documentation/BlackholeA0/TensixTile/TensixCoprocessor/SFPAND.md, Functional model.
  // LTILEID is LREG15 with lane i equal to 2*i in
  // tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_rand.h.
  TTI_SFPSHFT2(0, a_reg, a_reg, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
  TTI_SFPNOP;
  TTI_SFPSHFT2(0, b_reg, b_reg, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
  TTI_SFPNOP;
  TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0x000f);
  TTI_SFPAND(p_sfpu::LTILEID, p_sfpu::LREG7, p_sfpu::LREG7, 1);
  TTI_SFPSETCC(0, p_sfpu::LREG7, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
  TTI_SFPMOV(0, a_reg, b_reg, 0);
  TTI_SFPENCC(0, 0, 0, sfpi::SFPENCC_MOD1_EU_R1);
#else
#error "Unsupported Tensix architecture for horizontal SFPI stencil"
#endif
}

inline void _horizontal_stencil_mad_accumulate_(const std::uint32_t source_reg,
                                                const std::uint32_t coeff_reg,
                                                const std::uint32_t accumulator_reg) {
  TTI_SFPMAD(source_reg, coeff_reg, accumulator_reg, accumulator_reg, 0);
  TTI_SFPNOP;
}

template <uint8_t K, bool ScaleSource = false, bool ScaleBase = false,
          uint32_t SourceScalePacked = 0, uint32_t BaseScalePacked = 0>
inline void _horizontal_stencil_plus_base_block(const uint32_t h_packed[K], const uint32_t dst_f0,
                                                const uint32_t dst_f1, const uint32_t dst_base,
                                                const uint32_t dst_g) {
  const auto &f_e_0 = p_sfpu::LREG0;
  const auto &f_o_0 = p_sfpu::LREG1;
  const auto &f_e_1 = p_sfpu::LREG2;
  const auto &f_o_1 = p_sfpu::LREG3;
  const auto &g_e = p_sfpu::LREG4;
  const auto &g_o = p_sfpu::LREG5;
  const auto &tmp = p_sfpu::LREG6;

  TT_SFPLOAD(f_e_0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_f0);
  TT_SFPLOAD(f_o_0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_f0 + 2);
  TT_SFPLOAD(f_e_1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_f1);
  TT_SFPLOAD(f_o_1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_f1 + 2);

  if constexpr (ScaleSource) {
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_UPPER, SourceScalePacked >> 16);
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_LOWER, SourceScalePacked & 0xFFFF);
    _lwt_scale_register_(f_e_0, tmp);
    _lwt_scale_register_(f_o_0, tmp);
    _lwt_scale_register_(f_e_1, tmp);
    _lwt_scale_register_(f_o_1, tmp);
  }

  TT_SFPLOAD(g_e, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_base);
  TT_SFPLOAD(g_o, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_3, dst_base + 2);
  TTI_SFPNOP;
  TTI_SFPNOP;

  if constexpr (ScaleBase) {
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_UPPER, BaseScalePacked >> 16);
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_LOWER, BaseScalePacked & 0xFFFF);
    _lwt_scale_register_(g_e, tmp);
    _lwt_scale_register_(g_o, tmp);
  }

  for (uint8_t j = 0; j < K; j++) {
    if ((j & 1) != 0) {
      _horizontal_stencil_rotate_(f_o_0, f_o_1);
    }
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_UPPER, (h_packed[j]) >> 16);
    TT_SFPLOADI(tmp, sfpi::SFPLOADI_MOD0_LOWER, (h_packed[j]) & 0xFFFF);

    if ((j & 1) == 0) {
      _horizontal_stencil_mad_accumulate_(f_e_1, tmp, g_e);
      _horizontal_stencil_mad_accumulate_(f_o_1, tmp, g_o);
    } else {
      _horizontal_stencil_mad_accumulate_(f_e_1, tmp, g_o);
      _horizontal_stencil_mad_accumulate_(f_o_1, tmp, g_e);
      if (j != K - 1) {
        _horizontal_stencil_rotate_(f_e_0, f_e_1);
      }
    }
  }
  // Preserve SFPU pipeline spacing before stores.
  TTI_SFPNOP;
  TTI_SFPNOP;
  TT_SFPSTORE(g_e, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_3, dst_g);
  TT_SFPSTORE(g_o, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_3, dst_g + 2);
}

template <uint8_t K, uint32_t Rows, bool ScaleSource = false, bool ScaleBase = false,
          uint32_t SourceScalePacked = 0, uint32_t BaseScalePacked = 0>
inline void _horizontal_stencil_plus_base_face(const uint32_t h_packed[K], const uint32_t input1,
                                               const uint32_t input2, const uint32_t base,
                                               const uint32_t output) {
  constexpr uint32_t ROWS = std::min(Rows, static_cast<uint32_t>(16));
  constexpr uint32_t ROW_STRIDE = 4;

#pragma GCC unroll 4
  for (uint32_t row = 0; row < ROWS; row += ROW_STRIDE) {
    _horizontal_stencil_plus_base_block<K, ScaleSource, ScaleBase, SourceScalePacked,
                                        BaseScalePacked>(h_packed, input1 + row, input2 + row,
                                                         base + row, output + row);
  }
}

template <uint8_t K>
inline void _horizontal_stencil_dense_tile(const uint32_t h_packed[K], const uint32_t input0,
                                           const uint32_t input1, const uint32_t base,
                                           const uint32_t output) {
  static_assert(K > 0 && K <= ttwt::operations::wavelet::device_protocol::kStepCoeffCapacity,
                "Dense horizontal stencil coefficient count exceeds device capacity");
  math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
  _lwt_clear_addr_mod_base_();
  TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);

  // The reader places kStepCoeffCapacity-K alignment positions before the source interval,
  // making column 16 the newest sample for output column zero. The two
  // source tiles then contain the invariant 48-position packed window:
  //
  //   alignment + 32 outputs + (K-1) halo = 48.
  //
  // Each output face consumes its preceding and current source faces.
  _horizontal_stencil_plus_base_face<K, 16>(h_packed, _lwt_dst_base(input0, 0),
                                            _lwt_dst_base(input0, 1), _lwt_dst_base(base, 0),
                                            _lwt_dst_base(output, 0));
  _horizontal_stencil_plus_base_face<K, 16>(h_packed, _lwt_dst_base(input0, 1),
                                            _lwt_dst_base(input1, 0), _lwt_dst_base(base, 1),
                                            _lwt_dst_base(output, 1));
  _horizontal_stencil_plus_base_face<K, 16>(h_packed, _lwt_dst_base(input0, 2),
                                            _lwt_dst_base(input0, 3), _lwt_dst_base(base, 2),
                                            _lwt_dst_base(output, 2));
  _horizontal_stencil_plus_base_face<K, 16>(h_packed, _lwt_dst_base(input0, 3),
                                            _lwt_dst_base(input1, 2), _lwt_dst_base(base, 3),
                                            _lwt_dst_base(output, 3));

  TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

template <uint8_t K, bool ScaleSource = false, bool ScaleBase = false,
          uint32_t SourceScalePacked = 0, uint32_t BaseScalePacked = 0>
inline void _horizontal_stencil_plus_base_narrow(const uint32_t h_packed[K], const uint32_t source0,
                                                 const uint32_t source1, const uint32_t source2,
                                                 const uint32_t source3, const uint32_t base0,
                                                 const uint32_t base1, const uint32_t base2) {
  math::set_dst_write_addr<DstTileShape::Tile32x16, UnpackDestination::SrcRegs>(0);
  _lwt_clear_addr_mod_base_();
  TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);

  const uint32_t sources[4] = {source0, source1, source2, source3};
  const uint32_t bases[3] = {base0, base1, base2};
#pragma GCC unroll 3
  for (uint32_t block = 0; block < 3; ++block) {
#pragma GCC unroll 2
    for (uint32_t face = 0; face < 2; ++face) {
      _horizontal_stencil_plus_base_face<K, 16, ScaleSource, ScaleBase, SourceScalePacked,
                                         BaseScalePacked>(
          h_packed, _lwt_narrow_dst_base(sources[block], face),
          _lwt_narrow_dst_base(sources[block + 1], face), _lwt_narrow_dst_base(bases[block], face),
          _lwt_narrow_dst_base(bases[block], face));
    }
  }

  TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

// Flat-frame variant: each operand is a full 32x32 FP32 DEST tile unpacked from a flat stream,
// so face row q holds 16 consecutive stream elements and source B is source A advanced by 16
// elements (B row q == A row q + 1). Each output face reuses the per-face kernel unchanged, with
// A/B playing the preceding/current source blocks of the narrow-tile layout.
template <uint8_t K, bool ScaleSource = false, bool ScaleBase = false,
          uint32_t SourceScalePacked = 0, uint32_t BaseScalePacked = 0>
inline void _horizontal_stencil_plus_base_flat(const uint32_t h_packed[K], const uint32_t source_a,
                                               const uint32_t source_b, const uint32_t base) {
  math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
  _lwt_clear_addr_mod_base_();
  TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 4
  for (uint32_t face = 0; face < 4; ++face) {
    _horizontal_stencil_plus_base_face<K, 16, ScaleSource, ScaleBase, SourceScalePacked,
                                       BaseScalePacked>(
        h_packed, _lwt_dst_base(source_a, face), _lwt_dst_base(source_b, face),
        _lwt_dst_base(base, face), _lwt_dst_base(base, face));
  }
  TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

// Aligned-tap flat variant (Blackhole, K <= 3): tap j's source is unpacked into DEST tile 1 + j
// already shifted so that its element n is the sample tap j multiplies for output n. Every tap is
// then lane-aligned with the base tile 0, so a tile is 32 groups of 32 lanes of
// "base += sum_j h_j * tap_j" with no cross-lane movement. Coefficients live in LREGs for the
// whole tile; the 2-group body is recorded once into the REPLAY buffer and replayed 16 times
// (ADDR_MOD_6 advances the DEST counter by one group pair). SFPMAD results are interlocked by
// hardware on Blackhole (SFPMAD.md), so no NOPs are needed.
inline void _flat_aligned_taps_init() {
  _init_sfpu_config_reg();
  addr_mod_t{.dest = {.incr = 0}}.set(ADDR_MOD_7);
  addr_mod_t{.dest = {.incr = 4}}.set(ADDR_MOD_6);
  math::reset_counters(p_setrwc::SET_ABD_F);
  TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
}

template <uint8_t K, uint32_t J>
inline void _flat_tap_load_pair() {
  constexpr uint32_t kTap = 64 * (1 + J);  // DEST rows per FP32 32x32 tile
  TTI_SFPLOAD(2 * J, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, kTap);
  TTI_SFPLOAD(2 * J + 1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, kTap + 2);
}

template <uint8_t K, uint32_t J>
inline void _flat_tap_mad_pair() {
  TTI_SFPMAD(2 * J, 8 - K + J, p_sfpu::LREG4, p_sfpu::LREG4, 0);
  TTI_SFPMAD(2 * J + 1, 8 - K + J, p_sfpu::LREG5, p_sfpu::LREG5, 0);
}

template <uint32_t J>
inline void _flat_tap3_step() {
  constexpr uint32_t kTap = 64 * (1 + J);
  TTI_SFPLOAD(p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, kTap);
  TTI_SFPLOAD(p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, kTap + 2);
  TTI_SFPMAD(p_sfpu::LREG0, 5 + J, p_sfpu::LREG3, p_sfpu::LREG3, 0);
  TTI_SFPMAD(p_sfpu::LREG1, 5 + J, p_sfpu::LREG4, p_sfpu::LREG4, 0);
}

template <uint8_t K>
inline void _flat_aligned_taps_body() {
  if constexpr (K <= 2) {
    // Y: LREG4/5, tap j groups a/b: LREG(2j)/LREG(2j+1), coefficient j: LREG(8-K+j).
    TTI_SFPLOAD(p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 2);
    _flat_tap_load_pair<K, 0>();
    if constexpr (K == 2) {
      _flat_tap_load_pair<K, 1>();
    }
    _flat_tap_mad_pair<K, 0>();
    if constexpr (K == 2) {
      _flat_tap_mad_pair<K, 1>();
    }
    TTI_SFPSTORE(p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_6, 2);
  } else {
    // K == 3: Y: LREG3/4, coefficients LREG5..7, taps stream through LREG0/1.
    TTI_SFPLOAD(p_sfpu::LREG3, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, 2);
    _flat_tap3_step<0>();
    _flat_tap3_step<1>();
    _flat_tap3_step<2>();
    TTI_SFPSTORE(p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_FP32, ADDR_MOD_6, 2);
  }
}

template <uint8_t K>
inline void _flat_aligned_taps(const uint32_t h_packed[K]) {
  static_assert(K >= 1 && K <= 3, "aligned-tap flat stencil supports 1..3 taps");
  constexpr uint32_t kBodyLength = K <= 2 ? 4 + 4 * K : 16;
  math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
  TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 3
  for (uint32_t j = 0; j < K; ++j) {
    TT_SFPLOADI(8 - K + j, sfpi::SFPLOADI_MOD0_UPPER, h_packed[j] >> 16);
    TT_SFPLOADI(8 - K + j, sfpi::SFPLOADI_MOD0_LOWER, h_packed[j] & 0xFFFF);
  }
#if defined(FLAT_ABLATE) && (FLAT_ABLATE & 32)
#pragma GCC unroll 1
  for (uint32_t pair = 0; pair < 16; ++pair) {
    _flat_aligned_taps_body<K>();
  }
#else
  // Record (and execute) the first group pair, then replay the remaining 15.
  TTI_REPLAY(0, kBodyLength, 1, 1);
  _flat_aligned_taps_body<K>();
#pragma GCC unroll 1
  for (uint32_t pair = 1; pair < 16; ++pair) {
    TTI_REPLAY(0, kBodyLength, 0, 0);
  }
#endif
  math::clear_dst_reg_addr();
  TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

// SFPLOADMACRO form of the aligned taps: every tap load also schedules its SFPMAD (and the last
// one the store), so a group of 32 lanes costs K + 1 issued instructions instead of 4 + 2K (K=3:
// one extra NOP). The chain is base -> + h0*t0 -> + h1*t1 [-> + h2*t2], each MAD writing the tap
// register it just loaded; the result is stored over the last tap, so DEST tile K holds the output.
// A scheduled MAD's VA and VC come from its instruction template, so K <= 2 runs the pair's two
// groups as two register sets (an odd load address selects LREG4..7) with four templates; K = 3
// has three templates and runs one group at a time. Delays count cycles; the comments give the
// issue slot each scheduled instruction executes in (MAD results need one cycle gap).
template <uint32_t Macro, uint32_t MadBits, uint32_t StoreBits>
inline void _flat_lm_sequence() {
  constexpr uint32_t sequence = (MadBits << 8) | (StoreBits << 24);
  if constexpr (StoreBits == 0) {
    TTI_SFPCONFIG(sequence & 0xFFFF, 4 + Macro, 1);
  } else {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, sequence & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, sequence >> 16);
    TTI_SFPCONFIG(0, 4 + Macro, 0);
  }
}

constexpr uint32_t flat_lm_mad(const uint32_t delay, const uint32_t templ) {
  return 0x80U | (delay << 3) | (4U + templ);  // VB := loaded LREG, VD := loaded LREG
}
constexpr uint32_t flat_lm_store(const uint32_t delay) { return (delay << 3) | 3U; }

template <uint8_t K>
inline void _flat_lm_taps_init() {
  _flat_aligned_taps_init();
  // Instruction templates: VD = 12 + i captures the instruction into template i.
  if constexpr (K <= 2) {
    // Group a: t0 -> L0, t1 -> L1, base L2. Group b: t0 -> L4, t1 -> L5, base L6. h0 L3, h1 L7.
    TTI_SFPMAD(p_sfpu::LREG3, 0, p_sfpu::LREG2, 12, 0);  // L0 = h0 * L0 + L2
    TTI_SFPMAD(p_sfpu::LREG3, 0, p_sfpu::LREG6, 13, 0);  // L4 = h0 * L4 + L6
    TTI_SFPMAD(p_sfpu::LREG7, 0, p_sfpu::LREG0, 14, 0);  // L1 = h1 * L1 + L0
    TTI_SFPMAD(p_sfpu::LREG7, 0, p_sfpu::LREG4, 15, 0);  // L5 = h1 * L5 + L4
    TTI_SFPNOP;
    if constexpr (K == 1) {
      _flat_lm_sequence<0, flat_lm_mad(0, 0), flat_lm_store(2)>();
      _flat_lm_sequence<1, flat_lm_mad(0, 1), flat_lm_store(2)>();
    } else {
      _flat_lm_sequence<0, flat_lm_mad(0, 0), 0>();
      _flat_lm_sequence<1, flat_lm_mad(0, 1), 0>();
      _flat_lm_sequence<2, flat_lm_mad(0, 2), flat_lm_store(2)>();
      _flat_lm_sequence<3, flat_lm_mad(0, 3), flat_lm_store(2)>();
    }
  } else {
    // t0 -> L0, t1 -> L1, t2 -> L2, base L3, h0..h2 in L4..L6.
    TTI_SFPMAD(p_sfpu::LREG4, 0, p_sfpu::LREG3, 12, 0);  // L0 = h0 * L0 + L3
    TTI_SFPMAD(p_sfpu::LREG5, 0, p_sfpu::LREG0, 13, 0);  // L1 = h1 * L1 + L0
    TTI_SFPMAD(p_sfpu::LREG6, 0, p_sfpu::LREG1, 14, 0);  // L2 = h2 * L2 + L1
    TTI_SFPNOP;
    _flat_lm_sequence<0, flat_lm_mad(0, 0), 0>();
    _flat_lm_sequence<1, flat_lm_mad(1, 1), 0>();
    _flat_lm_sequence<2, flat_lm_mad(1, 2), flat_lm_store(3)>();
  }
  // Misc: StoreMod0 unused, every macro stores with its load's Mod0 (FP32), delays count cycles.
  TTI_SFPCONFIG(0x0F0, 8, 1);
  TTI_SFPNOP;
}

template <uint8_t K>
inline void _flat_lm_taps_body() {
  constexpr uint32_t fp32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
  if constexpr (K <= 2) {
    // slot: 0 LD L2 | 1 LD L6 | 2 LM t0a (MAD 3) | 3 LM t0b (MAD 4)
    // K=1: stores at 5 and 6. K=2: 4 LM t1a (MAD 5, store 7) | 5 LM t1b (MAD 6, store 8).
    TTI_SFPLOAD(p_sfpu::LREG2, fp32, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG6, fp32, ADDR_MOD_7, 2);
    if constexpr (K == 1) {
      TTI_SFPLOADMACRO((0 << 2) | 0, fp32, ADDR_MOD_7, 64);
      TTI_SFPLOADMACRO((1 << 2) | 0, fp32, ADDR_MOD_6, 66 | 1);
    } else {
      TTI_SFPLOADMACRO((0 << 2) | 0, fp32, ADDR_MOD_7, 64);
      TTI_SFPLOADMACRO((1 << 2) | 0, fp32, ADDR_MOD_7, 66 | 1);
      TTI_SFPLOADMACRO((2 << 2) | 1, fp32, ADDR_MOD_7, 128);
      TTI_SFPLOADMACRO((3 << 2) | 1, fp32, ADDR_MOD_6, 130 | 1);
    }
  } else {
    // Per group: 0 LD L3 | 1 LM t0 (MAD 2) | 2 LM t1 (MAD 4) | 3 NOP | 4 LM t2 (MAD 6, store 8).
    TTI_SFPLOAD(p_sfpu::LREG3, fp32, ADDR_MOD_7, 0);
    TTI_SFPLOADMACRO((0 << 2) | 0, fp32, ADDR_MOD_7, 64);
    TTI_SFPLOADMACRO((1 << 2) | 1, fp32, ADDR_MOD_7, 128);
    TTI_SFPNOP;
    TTI_SFPLOADMACRO((2 << 2) | 2, fp32, ADDR_MOD_7, 192);
    TTI_SFPLOAD(p_sfpu::LREG3, fp32, ADDR_MOD_7, 2);
    TTI_SFPLOADMACRO((0 << 2) | 0, fp32, ADDR_MOD_7, 66);
    TTI_SFPLOADMACRO((1 << 2) | 1, fp32, ADDR_MOD_7, 130);
    TTI_SFPNOP;
    TTI_SFPLOADMACRO((2 << 2) | 2, fp32, ADDR_MOD_6, 194);
  }
}

template <uint8_t K>
inline void _flat_lm_taps(const uint32_t h_packed[K]) {
  static_assert(K >= 1 && K <= 3, "aligned-tap flat stencil supports 1..3 taps");
  constexpr uint32_t kBodyLength = K == 1 ? 4 : (K == 2 ? 6 : 10);
  math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
  TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
  if constexpr (K <= 2) {
    TT_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, h_packed[0] >> 16);
    TT_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, h_packed[0] & 0xFFFF);
    if constexpr (K == 2) {
      TT_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, h_packed[1] >> 16);
      TT_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, h_packed[1] & 0xFFFF);
    }
  } else {
#pragma GCC unroll 3
    for (uint32_t j = 0; j < 3; ++j) {
      TT_SFPLOADI(p_sfpu::LREG4 + j, sfpi::SFPLOADI_MOD0_UPPER, h_packed[j] >> 16);
      TT_SFPLOADI(p_sfpu::LREG4 + j, sfpi::SFPLOADI_MOD0_LOWER, h_packed[j] & 0xFFFF);
    }
  }
  TTI_REPLAY(0, kBodyLength, 1, 1);
  _flat_lm_taps_body<K>();
#pragma GCC unroll 1
  for (uint32_t pair = 1; pair < 16; ++pair) {
    TTI_REPLAY(0, kBodyLength, 0, 0);
  }
  // Let the last scheduled MADs / stores drain before anything else issues to the SFPU.
  TTI_SFPNOP;
  TTI_SFPNOP;
  TTI_SFPNOP;
  TTI_SFPNOP;
  math::clear_dst_reg_addr();
  TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
}

} // namespace sfpu
} // namespace ckernel

inline void hstencil_init() { MATH((ckernel::sfpu::_horizontal_stencil_init())); }

template <uint8_t K>
inline void hstencil_dense_tile(std::array<uint32_t, K> h_packed, const uint32_t input0,
                                const uint32_t input1, const uint32_t base, const uint32_t output) {
  MATH((ckernel::sfpu::_horizontal_stencil_dense_tile<K>(h_packed.data(), input0, input1, base,
                                                         output)));
}

template <uint8_t K>
inline void hstencil_plus_base_narrow_tiles(std::array<uint32_t, K> h_packed,
                                            const uint32_t source0, const uint32_t source1,
                                            const uint32_t source2, const uint32_t source3,
                                            const uint32_t base0, const uint32_t base1,
                                            const uint32_t base2) {
  MATH((ckernel::sfpu::_horizontal_stencil_plus_base_narrow<K>(
      h_packed.data(), source0, source1, source2, source3, base0, base1, base2)));
}

template <uint8_t K, bool ScaleSource, bool ScaleBase, uint32_t SourceScalePacked,
          uint32_t BaseScalePacked>
inline void hstencil_scaled_inputs_plus_base_narrow_tiles(
    std::array<uint32_t, K> h_packed, const uint32_t source0, const uint32_t source1,
    const uint32_t source2, const uint32_t source3, const uint32_t base0, const uint32_t base1,
    const uint32_t base2) {
  MATH((ckernel::sfpu::_horizontal_stencil_plus_base_narrow<K, ScaleSource, ScaleBase,
                                                            SourceScalePacked, BaseScalePacked>(
      h_packed.data(), source0, source1, source2, source3, base0, base1, base2)));
}

template <uint8_t K, bool ScaleSource = false, bool ScaleBase = false,
          uint32_t SourceScalePacked = 0, uint32_t BaseScalePacked = 0>
inline void hstencil_plus_base_flat_tile(std::array<uint32_t, K> h_packed, const uint32_t source_a,
                                         const uint32_t source_b, const uint32_t base) {
  MATH((ckernel::sfpu::_horizontal_stencil_plus_base_flat<K, ScaleSource, ScaleBase,
                                                          SourceScalePacked, BaseScalePacked>(
      h_packed.data(), source_a, source_b, base)));
}

inline void flat_taps_init() { MATH((ckernel::sfpu::_flat_aligned_taps_init())); }

template <uint8_t K>
inline void flat_taps_tile(std::array<uint32_t, K> h_packed) {
  MATH((ckernel::sfpu::_flat_aligned_taps<K>(h_packed.data())));
}

// SFPLOADMACRO taps: the result lands in DEST tile K (over the last tap), not in the base tile.
template <uint8_t K>
inline void flat_lm_taps_init() { MATH((ckernel::sfpu::_flat_lm_taps_init<K>())); }

template <uint8_t K>
inline void flat_lm_taps_tile(std::array<uint32_t, K> h_packed) {
  MATH((ckernel::sfpu::_flat_lm_taps<K>(h_packed.data())));
}
