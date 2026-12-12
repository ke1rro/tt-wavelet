// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// 1D lifting reader: per chunk, wait until the writer frees the frame set, fill the two frames
// with the initial streams (forward: padded even/odd split of the input; inverse:
// approximation/detail coefficients), then signal compute.

#include <cstdint>

#include "../primitives/deinterleave.hpp"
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
namespace deinterleave = ttwt::operations::wavelet::kernels::deinterleave;
using ttwt::operations::wavelet::device_protocol::kLwtChunkConfigPageBytes;

using deinterleave::kInitBegin0;
using deinterleave::kInitBegin1;
using deinterleave::kInitDatum0;
using deinterleave::kInitDatum1;
using deinterleave::kInitLength0;
using deinterleave::kInitLength1;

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
using deinterleave::pipelined_pieces;
using deinterleave::read_run;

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
// input to even_addr / odd_addr. The first part of the bulk range is read and deinterleaved here
// and the rest by the writer (see deinterleave.hpp); edge indices read per sample.
template <ttwt::operations::wavelet::BoundaryMode Boundary, uint32_t PageElements,
          typename InputAccessor>
ALWI void
initialize_forward(const InputAccessor &input, const uint32_t even_addr, const uint32_t odd_addr,
                   const uint32_t cb_input_cache, const uint32_t input_length,
                   const uint32_t left_pad, const uint32_t even_begin, const uint32_t even_length,
                   const uint32_t odd_begin, const uint32_t odd_length, const uint32_t input_page,
                   const uint32_t input_page_size, const uint32_t staging_addr,
                   const uint32_t staging_stride, const uint32_t writer_share) {
  auto input_cache = make_cache(cb_input_cache, input_page, input_page_size);
  auto *even_dst = reinterpret_cast<volatile tt_l1_ptr float *>(even_addr);
  auto *odd_dst = reinterpret_cast<volatile tt_l1_ptr float *>(odd_addr);
  const uint32_t even_end = even_begin + even_length;
  const uint32_t odd_end = odd_begin + odd_length;
  const uint32_t split_begin = even_begin < odd_begin ? even_begin : odd_begin;
  const uint32_t split_end = even_end > odd_end ? even_end : odd_end;
  const deinterleave::BulkRange bulk = deinterleave::bulk_range(
      even_begin, even_length, odd_begin, odd_length, left_pad, input_length, writer_share);

  for (uint32_t split_index = split_begin; split_index < split_end; ++split_index) {
    if (split_index == bulk.begin && bulk.end > bulk.begin) {
      deinterleave::deinterleave_range<PageElements>(
          input, input_page, left_pad, bulk.begin, bulk.middle,
          reinterpret_cast<uint32_t *>(even_addr) + (bulk.begin - even_begin),
          reinterpret_cast<uint32_t *>(odd_addr) + (bulk.begin - odd_begin), staging_addr,
          staging_stride);
      split_index = bulk.end - 1U; // the loop increment resumes at bulk.end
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
  // Forward: the writer deinterleaves writer_share / 256 of each chunk's bulk range and posts a
  // token on cb_part when done.
  constexpr uint32_t cb_part = get_compile_time_arg_val(10);
  constexpr uint32_t writer_share = get_compile_time_arg_val(11);
  static_assert(ttwt::operations::wavelet::is_supported_lwt_boundary_mode(boundary_mode),
                "Unsupported LWT boundary mode");
  // Flat [W] inputs have one page per batch item; paged [S,P] inputs have P values per page.
  constexpr uint32_t page_elements = input_page_size / sizeof(float);
  constexpr auto config_args = TensorAccessorArgs<12>();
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
          length1, input_page, input_page_size, staging_addr, staging_bytes, writer_share);
      // The writer's part of this chunk is in the frames once its token arrives.
      CircularBuffer part_buffer(cb_part);
      part_buffer.wait_front(1);
      part_buffer.pop_front(1);
    }
    ready_buffer.reserve_back(1);
    ready_buffer.push_back(1);
  }
}
