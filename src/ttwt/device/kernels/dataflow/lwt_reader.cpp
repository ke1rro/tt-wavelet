// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// 1D lifting reader: per chunk, wait until the writer frees the frame set, fill the two frames
// with the initial streams (forward: padded even/odd split of the input; inverse:
// approximation/detail coefficients), then signal compute.

#include <cstdint>

#include "../primitives/stick_cache.hpp"
#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "../../../common/boundary.hpp"
#include "../../../common/storage_contract.hpp"
#include "../../protocol/lwt_config.hpp"

namespace {

namespace primitives = ttwt::operations::wavelet::kernels::primitives;
using ttwt::operations::wavelet::device_protocol::kLwtChunkConfigPageBytes;

constexpr uint32_t kInitBegin0 = 0;
constexpr uint32_t kInitLength0 = 1;
constexpr uint32_t kInitDatum0 = 2;
constexpr uint32_t kInitBegin1 = 3;
constexpr uint32_t kInitLength1 = 4;
constexpr uint32_t kInitDatum1 = 5;

template <typename ConfigAccessor>
ALWI const uint32_t *load_chunk_config(const ConfigAccessor &config, const uint32_t config_addr,
                                       const uint32_t cb_config, const uint32_t page_index) {
  const auto page_accessor = TensorAccessor(config, config_addr, kLwtChunkConfigPageBytes);
  CircularBuffer config_buffer(cb_config);
  Noc noc;
  config_buffer.reserve_back(1);
  noc.async_read(page_accessor, config_buffer, kLwtChunkConfigPageBytes, {.page_id = page_index},
                 {});
  noc.async_read_barrier();
  config_buffer.push_back(1);
  config_buffer.wait_front(1);
  return reinterpret_cast<const uint32_t *>(config_buffer.get_read_ptr());
}

// Bulk reads go through two staging buffers: piece k + 1 is read (transaction id 1 + (k + 1) % 2)
// while piece k is copied out, so the copy overlaps the DRAM latency.
#ifndef LWT_PIECE_BYTES
#define LWT_PIECE_BYTES (4U * 1024U)
#endif
template <typename Issue, typename Process>
ALWI void pipelined_pieces(const uint32_t piece_count, const uint32_t staging_addr,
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
ALWI void read_run(const InputAccessor &input, const uint32_t first_page, const uint32_t dst,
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

ALWI primitives::StickReadCache make_cache(const uint32_t cb_input_cache, const uint32_t input_page,
                                           const uint32_t input_page_size) {
  return primitives::StickReadCache{cb_input_cache,
                                    ttwt::operations::wavelet::device_protocol::kStickBytes,
                                    ttwt::operations::wavelet::kStickWidth,
                                    ttwt::operations::wavelet::device_protocol::kLwtCacheStickCount,
                                    primitives::kInvalidStick,
                                    0,
                                    0,
                                    input_page,
                                    false,
                                    input_page_size};
}

// Forward: writes even[even_begin, even_end) and odd[odd_begin, odd_end) of the padded split
// input to even_addr / odd_addr. Interior indices use bulk reads; edge indices read per sample.
template <ttwt::operations::wavelet::BoundaryMode Boundary, uint32_t PageElements,
          typename InputAccessor>
ALWI void initialize_forward(const InputAccessor &input, const uint32_t even_addr,
                             const uint32_t odd_addr, const uint32_t cb_input_cache,
                             const uint32_t input_length, const uint32_t left_pad,
                             const uint32_t even_begin, const uint32_t even_length,
                             const uint32_t odd_begin, const uint32_t odd_length,
                             const uint32_t input_page, const uint32_t input_page_size,
                             const uint32_t staging_addr, const uint32_t staging_capacity_bytes) {
  auto input_cache = make_cache(cb_input_cache, input_page, input_page_size);
  auto *even_dst = reinterpret_cast<volatile tt_l1_ptr float *>(even_addr);
  auto *odd_dst = reinterpret_cast<volatile tt_l1_ptr float *>(odd_addr);
  const uint32_t even_end = even_begin + even_length;
  const uint32_t odd_end = odd_begin + odd_length;
  const uint32_t split_begin = even_begin < odd_begin ? even_begin : odd_begin;
  const uint32_t split_end = even_end > odd_end ? even_end : odd_end;

  uint32_t fast_begin = split_end;
  uint32_t fast_end = split_end;
  {
    const uint32_t s_lo = (left_pad + 1U) / 2U;
    const uint32_t s_hi = (left_pad + input_length) / 2U;
    uint32_t f0 = even_begin > odd_begin ? even_begin : odd_begin;
    f0 = f0 > s_lo ? f0 : s_lo;
    uint32_t f1 = even_end < odd_end ? even_end : odd_end;
    f1 = f1 < s_hi ? f1 : s_hi;
    if (f1 > f0 + 64U && staging_capacity_bytes >= 64U * sizeof(float)) {
      fast_begin = f0;
      fast_end = f1;
    }
  }

  for (uint32_t split_index = split_begin; split_index < split_end; ++split_index) {
    if (split_index == fast_begin) {
      auto *even_out = reinterpret_cast<uint32_t *>(even_addr) + (fast_begin - even_begin);
      auto *odd_out = reinterpret_cast<uint32_t *>(odd_addr) + (fast_begin - odd_begin);
      constexpr uint32_t kMaxPiecePairs = 8192U;
      const uint32_t half_bytes =
          (staging_capacity_bytes < LWT_PIECE_BYTES + 256U ? staging_capacity_bytes - 256U
                                                           : LWT_PIECE_BYTES) &
          ~63U;
      const uint32_t capacity_pairs = (half_bytes / sizeof(float) - 32U) / 2U;
      const uint32_t piece_pairs =
          (capacity_pairs < kMaxPiecePairs ? capacity_pairs : kMaxPiecePairs) & ~15U;
      const uint32_t total_pairs = fast_end - fast_begin;
      const uint32_t piece_count = (total_pairs + piece_pairs - 1U) / piece_pairs;
      pipelined_pieces(
          piece_count, staging_addr, staging_capacity_bytes,
          [&](const uint32_t piece, const uint32_t dst) {
            const uint32_t split = fast_begin + piece * piece_pairs;
            const uint32_t pairs = fast_end - split < piece_pairs ? fast_end - split : piece_pairs;
            const uint32_t sample = 2U * split - left_pad;
            const uint32_t aligned = sample & ~15U;
            const uint32_t words = (sample - aligned + 2U * pairs + 15U) & ~15U;
            read_run<PageElements>(input, input_page, dst, aligned, words);
          },
          [&](const uint32_t piece, const uint32_t src) {
            const uint32_t split = fast_begin + piece * piece_pairs;
            const uint32_t pairs = fast_end - split < piece_pairs ? fast_end - split : piece_pairs;
            const uint32_t sample = 2U * split - left_pad;
            const uint32_t *__restrict in =
                reinterpret_cast<const uint32_t *>(src) + (sample & 15U);
            uint32_t *__restrict e = even_out + piece * piece_pairs;
            uint32_t *__restrict o = odd_out + piece * piece_pairs;
            uint32_t k = 0;
            for (; k + 8U <= pairs; k += 8U) {
              const uint32_t *q = in + 2U * k;
              const uint32_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
              const uint32_t v4 = q[4], v5 = q[5], v6 = q[6], v7 = q[7];
              const uint32_t v8 = q[8], v9 = q[9], v10 = q[10], v11 = q[11];
              const uint32_t v12 = q[12], v13 = q[13], v14 = q[14], v15 = q[15];
              // One stream at a time: the store queue only merges consecutive stores into the
              // same 16 B block, and an unmerged store costs about five cycles.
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
      split_index = fast_end - 1U; // the loop increment resumes at fast_end
      continue;
    }
    if (split_index >= even_begin && split_index < even_end) {
      even_dst[split_index - even_begin] = primitives::read_padded_value<Boundary>(
          input, input_cache, input_length, left_pad, 2U * split_index);
    }
    if (split_index >= odd_begin && split_index < odd_end) {
      odd_dst[split_index - odd_begin] = primitives::read_padded_value<Boundary>(
          input, input_cache, input_length, left_pad, 2U * split_index + 1U);
    }
  }
  primitives::release_cache(input_cache);
}

// Inverse: copy coefficients [input_begin, input_begin + output_length) into output_addr. DRAM
// pages start 64 B aligned, so element e sits at 4e (mod 64); when the frame address is congruent
// (the planner arranges it) the NoC reads straight into the frame and the caller waits once.
// Otherwise the values pass through staging and a scalar copy.
template <uint32_t PageElements, typename InputAccessor>
ALWI void initialize_inverse(const uint32_t staging_addr, const InputAccessor &input,
                             const uint32_t input_length, const uint32_t input_begin,
                             const uint32_t output_addr, const uint32_t output_length,
                             const uint32_t cb_input_cache, const uint32_t input_page,
                             const uint32_t input_page_size,
                             const uint32_t staging_capacity_bytes) {
  if (((output_addr - input_begin * (uint32_t)sizeof(float)) & 63U) == 0) {
    Noc noc;
    uint32_t page = input_page + input_begin / PageElements;
    uint32_t offset = input_begin % PageElements;
    uint32_t l1 = output_addr;
    uint32_t remaining = output_length;
    while (remaining != 0) {
      const uint32_t n = PageElements - offset < remaining ? PageElements - offset : remaining;
      noc.async_read(input, CoreLocalMem<uint32_t>(l1), n * (uint32_t)sizeof(float),
                     {.page_id = page, .offset_bytes = offset * (uint32_t)sizeof(float)}, {});
      l1 += n * (uint32_t)sizeof(float);
      remaining -= n;
      offset = 0;
      ++page;
    }
    return;
  }
  if (staging_capacity_bytes >= 256U * sizeof(float)) {
    constexpr uint32_t kMaxPiece = 8192U;
    const uint32_t half_bytes =
        (staging_capacity_bytes < LWT_PIECE_BYTES + 256U ? staging_capacity_bytes - 256U
                                                         : LWT_PIECE_BYTES) &
        ~63U;
    const uint32_t capacity_piece = (half_bytes / sizeof(float) - 64U) & ~15U;
    const uint32_t piece = capacity_piece < kMaxPiece ? capacity_piece : kMaxPiece;
    const uint32_t piece_count = (output_length + piece - 1U) / piece;
    pipelined_pieces(
        piece_count, staging_addr, staging_capacity_bytes,
        [&](const uint32_t k, const uint32_t dst) {
          const uint32_t index = k * piece;
          const uint32_t n = output_length - index < piece ? output_length - index : piece;
          const uint32_t first = input_begin + index;
          const uint32_t aligned = first & ~15U;
          read_run<PageElements>(input, input_page, dst, aligned,
                                 (first - aligned + n + 15U) & ~15U);
        },
        [&](const uint32_t k, const uint32_t src) {
          const uint32_t index = k * piece;
          const uint32_t n = output_length - index < piece ? output_length - index : piece;
          const uint32_t first = input_begin + index;
          const uint32_t *__restrict in = reinterpret_cast<const uint32_t *>(src) + (first & 15U);
          uint32_t *__restrict dst = reinterpret_cast<uint32_t *>(output_addr) + index;
          uint32_t j = 0;
          for (; j + 8U <= n; j += 8U) {
            const uint32_t v0 = in[j], v1 = in[j + 1], v2 = in[j + 2], v3 = in[j + 3];
            const uint32_t v4 = in[j + 4], v5 = in[j + 5], v6 = in[j + 6], v7 = in[j + 7];
            dst[j] = v0;
            dst[j + 1] = v1;
            dst[j + 2] = v2;
            dst[j + 3] = v3;
            dst[j + 4] = v4;
            dst[j + 5] = v5;
            dst[j + 6] = v6;
            dst[j + 7] = v7;
          }
          for (; j < n; ++j) {
            dst[j] = in[j];
          }
        });
    return;
  }
  auto *out = reinterpret_cast<float *>(output_addr);
  auto input_cache = make_cache(cb_input_cache, input_page, input_page_size);
  for (uint32_t index = 0; index < output_length; ++index) {
    out[index] =
        primitives::read_source_value(input, input_cache, input_begin + index, input_length);
  }
  primitives::release_cache(input_cache);
}

} // namespace

void kernel_main() {
  const uint32_t input0_addr = get_arg_val<uint32_t>(0);
  const uint32_t input1_or_length = get_arg_val<uint32_t>(1);
  const uint32_t input_length_or_left_pad = get_arg_val<uint32_t>(2);
  const uint32_t chunk_config_addr = get_arg_val<uint32_t>(3);
  const uint32_t chunk_begin = get_arg_val<uint32_t>(4);
  const uint32_t chunk_count = get_arg_val<uint32_t>(5);
  const uint32_t chunks_per_sample = get_arg_val<uint32_t>(6);
  const uint32_t input_pages_per_sample = get_arg_val<uint32_t>(7);
  // Chunk i uses frame set i % sets, so up to sets chunks are in flight across reader, compute and
  // writer.
  const uint32_t sets = get_arg_val<uint32_t>(8);
  const uint32_t set_bytes = get_arg_val<uint32_t>(9);

  constexpr uint32_t cb_config = get_compile_time_arg_val(0);
  constexpr uint32_t cb_input_cache = get_compile_time_arg_val(1);
  constexpr uint32_t cb_ready = get_compile_time_arg_val(2);
  constexpr uint32_t cb_free = get_compile_time_arg_val(3);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(4);
  constexpr uint32_t cb_staging = get_compile_time_arg_val(5);
  constexpr uint32_t staging_bytes = get_compile_time_arg_val(6);
  constexpr bool inverse = get_compile_time_arg_val(7) != 0;
  constexpr auto boundary_mode =
      static_cast<ttwt::operations::wavelet::BoundaryMode>(get_compile_time_arg_val(8));
  constexpr uint32_t input_page_size = get_compile_time_arg_val(9);
  static_assert(ttwt::operations::wavelet::is_supported_lwt_boundary_mode(boundary_mode),
                "Unsupported LWT boundary mode");
  // Flat [W] inputs have one page per batch item; paged [S,P] inputs have P values per page.
  constexpr uint32_t page_elements = input_page_size / sizeof(float);
  constexpr auto config_args = TensorAccessorArgs<10>();
  constexpr auto input0_args = TensorAccessorArgs<config_args.next_compile_time_args_offset()>();
  constexpr auto input1_args = TensorAccessorArgs<input0_args.next_compile_time_args_offset()>();

  const auto input0 = TensorAccessor(input0_args, input0_addr, input_page_size);
  CircularBuffer config_buffer(cb_config);
  CircularBuffer ready_buffer(cb_ready);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_write_ptr();
  const uint32_t staging_addr = CircularBuffer(cb_staging).get_write_ptr();

  uint32_t set = 0;
  for (uint32_t local_chunk = 0; local_chunk < chunk_count; ++local_chunk) {
    if (local_chunk >= sets) {
      free_buffer.wait_front(1);
      free_buffer.pop_front(1);
    }
    const uint32_t frames_addr = frames_base + set * set_bytes;
    set = set + 1U == sets ? 0U : set + 1U;
    const uint32_t global_work_item = chunk_begin + local_chunk;
    const uint32_t batch_index = global_work_item / chunks_per_sample;
    const uint32_t global_chunk = global_work_item - batch_index * chunks_per_sample;
    const uint32_t input_page = batch_index * input_pages_per_sample;
    const uint32_t *chunk =
        load_chunk_config(config_args, chunk_config_addr, cb_config, global_chunk);
    const uint32_t begin0 = chunk[kInitBegin0];
    const uint32_t length0 = chunk[kInitLength0];
    const uint32_t addr0 = frames_addr + chunk[kInitDatum0] * sizeof(float);
    const uint32_t begin1 = chunk[kInitBegin1];
    const uint32_t length1 = chunk[kInitLength1];
    const uint32_t addr1 = frames_addr + chunk[kInitDatum1] * sizeof(float);
    config_buffer.pop_front(1);

    if constexpr (inverse) {
      const auto input1 = TensorAccessor(input1_args, input1_or_length, input_page_size);
      const uint32_t coefficient_length = input_length_or_left_pad;
      initialize_inverse<page_elements>(staging_addr, input0, coefficient_length, begin0, addr0,
                                        length0, cb_input_cache, input_page, input_page_size,
                                        staging_bytes);
      initialize_inverse<page_elements>(staging_addr, input1, coefficient_length, begin1, addr1,
                                        length1, cb_input_cache, input_page, input_page_size,
                                        staging_bytes);
      noc_async_read_barrier();
    } else {
      const uint32_t input_length = input1_or_length;
      const uint32_t left_pad = input_length_or_left_pad;
      initialize_forward<boundary_mode, page_elements>(
          input0, addr0, addr1, cb_input_cache, input_length, left_pad, begin0, length0, begin1,
          length1, input_page, input_page_size, staging_addr, staging_bytes);
    }
    ready_buffer.reserve_back(1);
    ready_buffer.push_back(1);
  }
}
