// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Forward 1D input split, shared by the reader and the writer: the interior ("bulk") split indices
// of a chunk are read from DRAM in pieces and deinterleaved into the even/odd frames with scalar
// copies. The reader takes the first part of the bulk range and the writer the rest, so the copies
// run on two cores.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

#ifndef LWT_PIECE_BYTES
#define LWT_PIECE_BYTES (4U * 1024U)
#endif

namespace ttwt::operations::wavelet::kernels::deinterleave {

// Staging per DMA piece: LWT_PIECE_BYTES plus 256 B of alignment slack; two pieces in flight.
constexpr uint32_t kStagingBytes = LWT_PIECE_BYTES + 256U;

// Chunk config words of the forward input split.
constexpr uint32_t kInitBegin0 = 0;
constexpr uint32_t kInitLength0 = 1;
constexpr uint32_t kInitDatum0 = 2;
constexpr uint32_t kInitBegin1 = 3;
constexpr uint32_t kInitLength1 = 4;
constexpr uint32_t kInitDatum1 = 5;

// Double-buffered DMA: piece p + 1 reads into one staging half (transaction id 1 or 2) while piece
// p is processed from the other. Leaves the read transaction id at 0.
template <typename Issue, typename Process>
inline __attribute__((always_inline)) void
pipelined_pieces(const uint32_t piece_count, const uint32_t staging_addr,
                 const uint32_t staging_stride, Issue &&issue, Process &&process) {
  if (piece_count == 0) {
    return;
  }
  noc_async_read_set_trid(1);
  issue(0, staging_addr);
  for (uint32_t piece = 0; piece < piece_count; ++piece) {
    const uint32_t buffer = piece & 1U;
    if (piece + 1U < piece_count) {
      noc_async_read_set_trid(2U - buffer);
      issue(piece + 1U, staging_addr + (buffer ^ 1U) * staging_stride);
    }
    noc_async_read_barrier_with_trid(1U + buffer);
    process(piece, staging_addr + buffer * staging_stride);
  }
  noc_async_read_set_trid(0);
}

// Reads source elements [begin, begin + words) of one batch item into contiguous L1 at dst.
// PageElements values per page: a flat [W] source is one page, a paged [S,P] source has P values
// per page spread across the DRAM banks, so the run is split at page boundaries. begin and words
// are multiples of 16 (64 B) and paged boundaries are multiples of 32, so the part past a paged
// boundary is at least 16 words. Less than that is the round-up slack past the end of a flat page,
// which stays one read from that page as the allocation is 64 B aligned.
template <uint32_t PageElements, typename InputAccessor>
inline __attribute__((always_inline)) void read_run(const InputAccessor &input,
                                                    const uint32_t first_page, const uint32_t dst,
                                                    const uint32_t begin, uint32_t words) {
  Noc noc;
  uint32_t page = first_page + begin / PageElements;
  uint32_t offset = begin % PageElements;
  uint32_t l1 = dst;
  while (words != 0) {
    const uint32_t room = PageElements - offset;
    const uint32_t n = room + 16U <= words ? room : words;
    noc.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
        input, CoreLocalMem<uint32_t>(l1), n * (uint32_t)sizeof(float),
        {.page_id = page, .offset_bytes = offset * (uint32_t)sizeof(float)}, {});
    l1 += n * (uint32_t)sizeof(float);
    words -= n;
    offset = 0;
    ++page;
  }
}

// The bulk split indices [begin, end) of a chunk, with both streams in the frames and every sample
// inside the signal; empty (begin == end) when too short to be worth the bulk path. The reader
// covers [begin, middle) and the writer [middle, end), middle rounded to 16 pairs.
struct BulkRange {
  uint32_t begin{0};
  uint32_t middle{0};
  uint32_t end{0};
};

[[nodiscard]] inline BulkRange bulk_range(const uint32_t even_begin, const uint32_t even_length,
                                          const uint32_t odd_begin, const uint32_t odd_length,
                                          const uint32_t left_pad, const uint32_t input_length,
                                          const uint32_t writer_share) {
  const uint32_t s_lo = (left_pad + 1U) / 2U;
  const uint32_t s_hi = (left_pad + input_length) / 2U;
  uint32_t f0 = even_begin > odd_begin ? even_begin : odd_begin;
  f0 = f0 > s_lo ? f0 : s_lo;
  uint32_t f1 = even_begin + even_length < odd_begin + odd_length ? even_begin + even_length
                                                                  : odd_begin + odd_length;
  f1 = f1 < s_hi ? f1 : s_hi;
  if (f1 <= f0 + 64U) {
    return {};
  }
  const uint32_t writer_pairs =
      static_cast<uint32_t>((uint64_t{f1 - f0} * writer_share) / 256U) & ~15U;
  return {f0, f1 - writer_pairs, f1};
}

// Deinterleaves split indices [begin, end) of the input (sample 2s - left_pad) into even_out and
// odd_out (already offset to split index begin), through two staging halves of
// staging_stride bytes. Waits for its reads; the stores may still be in the store queue.
template <uint32_t PageElements, typename InputAccessor>
inline __attribute__((always_inline)) void
deinterleave_range(const InputAccessor &input, const uint32_t input_page, const uint32_t left_pad,
                   const uint32_t begin, const uint32_t end, uint32_t *even_out, uint32_t *odd_out,
                   const uint32_t staging_addr, const uint32_t staging_stride) {
  if (end <= begin) {
    return;
  }
  constexpr uint32_t kMaxPiecePairs = 8192U;
  const uint32_t half_bytes =
      (staging_stride < LWT_PIECE_BYTES + 256U ? staging_stride - 256U : LWT_PIECE_BYTES) & ~63U;
  const uint32_t capacity_pairs = (half_bytes / sizeof(float) - 32U) / 2U;
  const uint32_t piece_pairs =
      (capacity_pairs < kMaxPiecePairs ? capacity_pairs : kMaxPiecePairs) & ~15U;
  const uint32_t total_pairs = end - begin;
  const uint32_t piece_count = (total_pairs + piece_pairs - 1U) / piece_pairs;
  pipelined_pieces(
      piece_count, staging_addr, staging_stride,
      [&](const uint32_t piece, const uint32_t dst) {
        const uint32_t split = begin + piece * piece_pairs;
        const uint32_t pairs = end - split < piece_pairs ? end - split : piece_pairs;
        const uint32_t sample = 2U * split - left_pad;
        const uint32_t aligned = sample & ~15U;
        const uint32_t words = (sample - aligned + 2U * pairs + 15U) & ~15U;
        read_run<PageElements>(input, input_page, dst, aligned, words);
      },
      [&](const uint32_t piece, const uint32_t src) {
        const uint32_t split = begin + piece * piece_pairs;
        const uint32_t pairs = end - split < piece_pairs ? end - split : piece_pairs;
        const uint32_t sample = 2U * split - left_pad;
        const uint32_t *__restrict in = reinterpret_cast<const uint32_t *>(src) + (sample & 15U);
        uint32_t *__restrict e = even_out + piece * piece_pairs;
        uint32_t *__restrict o = odd_out + piece * piece_pairs;
        uint32_t k = 0;
        for (; k + 8U <= pairs; k += 8U) {
          const uint32_t *q = in + 2U * k;
          const uint32_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
          const uint32_t v4 = q[4], v5 = q[5], v6 = q[6], v7 = q[7];
          const uint32_t v8 = q[8], v9 = q[9], v10 = q[10], v11 = q[11];
          const uint32_t v12 = q[12], v13 = q[13], v14 = q[14], v15 = q[15];
          // One stream at a time: the store queue only merges consecutive stores into the same
          // 16 B block, and an unmerged store costs about five cycles.
          e[k] = v0;
          e[k + 1] = v2;
          e[k + 2] = v4;
          e[k + 3] = v6;
          e[k + 4] = v8;
          e[k + 5] = v10;
          e[k + 6] = v12;
          e[k + 7] = v14;
          o[k] = v1;
          o[k + 1] = v3;
          o[k + 2] = v5;
          o[k + 3] = v7;
          o[k + 4] = v9;
          o[k + 5] = v11;
          o[k + 6] = v13;
          o[k + 7] = v15;
        }
        for (; k < pairs; ++k) {
          e[k] = in[2U * k];
          o[k] = in[2U * k + 1U];
        }
      });
}

} // namespace ttwt::operations::wavelet::kernels::deinterleave
