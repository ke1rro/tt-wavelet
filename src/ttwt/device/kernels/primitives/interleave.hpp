// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Inverse 1D output interleave, shared by TRISC2 (lwt_compute.cpp) and the writer: scalar L1
// copies from the reconstructed even/odd frames into output sticks.

#include <cstdint>

namespace ttwt::operations::wavelet::kernels::interleave {

constexpr uint32_t kStickWidth = 32;
constexpr uint32_t kStickBytes = kStickWidth * sizeof(uint32_t);

// Job words the writer posts to TRISC2 for each chunk.
constexpr uint32_t kJobEvenAddr = 0;
constexpr uint32_t kJobOddAddr = 1;
constexpr uint32_t kJobLeftPad = 2;
constexpr uint32_t kJobOutputBegin = 3;
constexpr uint32_t kJobOutputLength = 4;
constexpr uint32_t kJobTrisc2Sticks = 5;
constexpr uint32_t kJobWords = 6;

// TRISC2 interleaves the first Trisc2Share / 256 of each chunk's sticks, the writer the rest.
[[nodiscard]] inline uint32_t trisc2_sticks(const uint32_t stick_count,
                                            const uint32_t trisc2_share) {
  return static_cast<uint32_t>((uint64_t{stick_count} * trisc2_share) / 256U);
}

// out[2j] = first[j], out[2j + 1] = second[j] for j < pairs (a multiple of 4), software pipelined:
// the next four values of each stream load before the current eight store, so the in-order core
// does not stall each store on its load. The last step loads four values past each stream and
// discards them. The volatile output keeps the stores in address order: the store queue only merges
// a store into the previous one's 16 B block, and the compiler would otherwise emit o[0], o[2], ...
// first, costing ~5 cycles a store.
inline __attribute__((always_inline)) void run(uint32_t *out_ptr, const uint32_t *__restrict first,
                                               const uint32_t *__restrict second,
                                               const uint32_t pairs) {
  volatile uint32_t *const out = out_ptr;
  uint32_t a0 = first[0], a1 = first[1], a2 = first[2], a3 = first[3];
  uint32_t b0 = second[0], b1 = second[1], b2 = second[2], b3 = second[3];
#pragma GCC unroll 1
  for (uint32_t j = 0; j < pairs; j += 4U) {
    const uint32_t n0 = first[j + 4], n1 = first[j + 5], n2 = first[j + 6], n3 = first[j + 7];
    const uint32_t m0 = second[j + 4], m1 = second[j + 5], m2 = second[j + 6];
    const uint32_t m3 = second[j + 7];
    volatile uint32_t *o = out + 2U * j;
    o[0] = a0;
    o[1] = b0;
    o[2] = a1;
    o[3] = b1;
    o[4] = a2;
    o[5] = b2;
    o[6] = a3;
    o[7] = b3;
    a0 = n0;
    a1 = n1;
    a2 = n2;
    a3 = n3;
    b0 = m0;
    b1 = m1;
    b2 = m2;
    b3 = m3;
  }
}

// Fills sticks [first_stick, first_stick + stick_count) of the output into staging. out[n] comes
// from split index (left_pad + n) / 2 of the even or odd frame by the parity of left_pad + n; lanes
// at or past output_end are zero.
inline __attribute__((always_inline)) void fill_sticks(const uint32_t staging, const uint32_t *even,
                                                       const uint32_t *odd, const uint32_t left_pad,
                                                       const uint32_t first_stick,
                                                       const uint32_t stick_count,
                                                       const uint32_t output_end) {
  // Full sticks share the parity of left_pad (stick bases are even), so they form one run.
  const uint32_t signal_begin = first_stick * kStickWidth;
  const uint32_t full_sticks =
      output_end >= signal_begin + stick_count * kStickWidth
          ? stick_count
          : (output_end > signal_begin ? (output_end - signal_begin) / kStickWidth : 0U);
  if (full_sticks != 0) {
    const uint32_t padded_base = left_pad + signal_begin;
    const uint32_t split_base = padded_base / 2U;
    auto *out = reinterpret_cast<uint32_t *>(staging);
    if ((padded_base & 1U) == 0) {
      run(out, even + split_base, odd + split_base, full_sticks * kStickWidth / 2U);
    } else {
      run(out, odd + split_base, even + split_base + 1U, full_sticks * kStickWidth / 2U);
    }
  }
  for (uint32_t stick = full_sticks; stick < stick_count; ++stick) {
    auto *out = reinterpret_cast<volatile uint32_t *>(staging + stick * kStickBytes);
    const uint32_t signal_base = (first_stick + stick) * kStickWidth;
    for (uint32_t lane = 0; lane < kStickWidth; ++lane) {
      const uint32_t signal_index = signal_base + lane;
      uint32_t value = 0;
      if (signal_index < output_end) {
        const uint32_t padded_index = left_pad + signal_index;
        const uint32_t split_index = padded_index / 2U;
        value = (padded_index & 1U) == 0 ? even[split_index] : odd[split_index];
      }
      out[lane] = value;
    }
  }
}

} // namespace ttwt::operations::wavelet::kernels::interleave
