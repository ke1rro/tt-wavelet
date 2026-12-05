// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 1D reader (Blackhole): per chunk, wait until the writer released the frames, fill
// the two flat frames with the initial streams (forward: padded even/odd split of the input;
// inverse: approximation/detail coefficients), then hand the frames to compute. The reader does
// no per-route work.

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

// Bulk reads in pieces through the staging buffer: read a piece, then copy it out. Measured on
// Blackhole, issuing the next piece before copying (double buffering with transaction ids) is
// slower here: every core reads the same single-page input bank, and more bytes in flight only
// add NoC/DRAM queueing.
#ifndef FLAT_PIECE_BYTES
#define FLAT_PIECE_BYTES (4U * 1024U)
#endif
template <typename Issue, typename Process>
ALWI void serial_pieces(const uint32_t piece_count, const uint32_t staging_addr, Issue &&issue,
                        Process &&process) {
  for (uint32_t piece = 0; piece < piece_count; ++piece) {
    issue(piece, staging_addr);
    noc_async_read_barrier();
    process(piece, staging_addr);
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

// Forward: write even[even_begin, even_end) and odd[odd_begin, odd_end) of the padded split input
// contiguously starting at even_addr / odd_addr. Interior split indices (no boundary extension)
// use bulk DRAM reads into the staging buffer followed by a 16-way unrolled de-interleave.
template <ttwt::operations::wavelet::BoundaryMode Boundary, typename InputAccessor>
ALWI void initialize_flat_forward(const InputAccessor &input, const uint32_t even_addr,
                                  const uint32_t odd_addr, const uint32_t cb_input_cache,
                                  const uint32_t input_length, const uint32_t left_pad,
                                  const uint32_t even_begin, const uint32_t even_length,
                                  const uint32_t odd_begin, const uint32_t odd_length,
                                  const uint32_t input_page, const uint32_t input_page_size,
                                  const uint32_t staging_addr,
                                  const uint32_t staging_capacity_bytes) {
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
    // Bulk reads need one contiguous input page ([W] or [B,1,1,W]).
    const bool single_page_input = input_page_size / sizeof(float) >= input_length;
    if (single_page_input && f1 > f0 + 64U && staging_capacity_bytes >= 64U * sizeof(float)) {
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
          (staging_capacity_bytes < FLAT_PIECE_BYTES + 256U ? staging_capacity_bytes - 256U : FLAT_PIECE_BYTES) & ~63U;
      const uint32_t capacity_pairs = (half_bytes / sizeof(float) - 32U) / 2U;
      const uint32_t piece_pairs =
          (capacity_pairs < kMaxPiecePairs ? capacity_pairs : kMaxPiecePairs) & ~15U;
      const uint32_t total_pairs = fast_end - fast_begin;
      const uint32_t piece_count = (total_pairs + piece_pairs - 1U) / piece_pairs;
      Noc noc;
      serial_pieces(
          piece_count, staging_addr,
          [&](const uint32_t piece, const uint32_t dst) {
            const uint32_t split = fast_begin + piece * piece_pairs;
            const uint32_t pairs = fast_end - split < piece_pairs ? fast_end - split : piece_pairs;
            const uint32_t sample = 2U * split - left_pad;
            const uint32_t aligned = sample & ~15U;
            const uint32_t words = (sample - aligned + 2U * pairs + 15U) & ~15U;
            noc.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                input, CoreLocalMem<uint32_t>(dst), words * sizeof(float),
                {.page_id = input_page, .offset_bytes = aligned * (uint32_t)sizeof(float)}, {});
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
#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 16))
            for (; k + 8U <= pairs; k += 8U) {
              const uint32_t *q = in + 2U * k;
              const uint32_t v0 = q[0], v1 = q[1], v2 = q[2], v3 = q[3];
              const uint32_t v4 = q[4], v5 = q[5], v6 = q[6], v7 = q[7];
              const uint32_t v8 = q[8], v9 = q[9], v10 = q[10], v11 = q[11];
              const uint32_t v12 = q[12], v13 = q[13], v14 = q[14], v15 = q[15];
              e[k] = v0; o[k] = v1; e[k + 1] = v2; o[k + 1] = v3;
              e[k + 2] = v4; o[k + 2] = v5; e[k + 3] = v6; o[k + 3] = v7;
              e[k + 4] = v8; o[k + 4] = v9; e[k + 5] = v10; o[k + 5] = v11;
              e[k + 6] = v12; o[k + 6] = v13; e[k + 7] = v14; o[k + 7] = v15;
            }
            for (; k < pairs; ++k) {
              e[k] = in[2U * k];
              o[k] = in[2U * k + 1U];
            }
#endif
          });
      split_index = fast_end - 1U;  // the loop increment resumes at fast_end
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

// Inverse: copy coefficients [input_begin, input_begin + output_length) into output_addr.
template <typename InputAccessor>
ALWI void initialize_flat_inverse(const uint32_t staging_addr, const InputAccessor &input,
                                  const uint32_t input_length, const uint32_t input_begin,
                                  const uint32_t output_addr, const uint32_t output_length,
                                  const uint32_t cb_input_cache, const uint32_t input_page,
                                  const uint32_t input_page_size,
                                  const uint32_t staging_capacity_bytes) {
  if (staging_capacity_bytes >= 256U * sizeof(float)) {
    constexpr uint32_t kStick = ttwt::operations::wavelet::device_protocol::kStickBytes;
    constexpr uint32_t kMaxPiece = 8192U;
    const uint32_t half_bytes =
        (staging_capacity_bytes < FLAT_PIECE_BYTES + 256U ? staging_capacity_bytes - 256U : FLAT_PIECE_BYTES) & ~63U;
    const uint32_t capacity_piece = (half_bytes / sizeof(float) - 64U) & ~15U;
    const uint32_t piece = capacity_piece < kMaxPiece ? capacity_piece : kMaxPiece;
    const uint32_t piece_count = (output_length + piece - 1U) / piece;
    Noc noc;
    serial_pieces(
        piece_count, staging_addr,
        [&](const uint32_t k, const uint32_t dst) {
          const uint32_t index = k * piece;
          const uint32_t n = output_length - index < piece ? output_length - index : piece;
          const uint32_t first = input_begin + index;
          if (input_page_size == kStick) {
            const uint32_t first_stick = first / 32U;
            const uint32_t last_stick = (first + n + 31U) / 32U;
            for (uint32_t st = first_stick; st < last_stick; ++st) {
              noc.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                  input, CoreLocalMem<uint32_t>(dst + (st - first_stick) * kStick), kStick,
                  {.page_id = input_page + st, .offset_bytes = 0}, {});
            }
          } else {
            const uint32_t aligned = first & ~15U;
            const uint32_t words = (first - aligned + n + 15U) & ~15U;
            noc.async_read<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                input, CoreLocalMem<uint32_t>(dst), words * sizeof(float),
                {.page_id = input_page, .offset_bytes = aligned * (uint32_t)sizeof(float)}, {});
          }
        },
        [&](const uint32_t k, const uint32_t src) {
          const uint32_t index = k * piece;
          const uint32_t n = output_length - index < piece ? output_length - index : piece;
          const uint32_t first = input_begin + index;
          const uint32_t skip = input_page_size == kStick ? first % 32U : first & 15U;
          const uint32_t *__restrict in = reinterpret_cast<const uint32_t *>(src) + skip;
          uint32_t *__restrict dst = reinterpret_cast<uint32_t *>(output_addr) + index;
          uint32_t j = 0;
#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 16))
          for (; j + 8U <= n; j += 8U) {
            const uint32_t v0 = in[j], v1 = in[j + 1], v2 = in[j + 2], v3 = in[j + 3];
            const uint32_t v4 = in[j + 4], v5 = in[j + 5], v6 = in[j + 6], v7 = in[j + 7];
            dst[j] = v0; dst[j + 1] = v1; dst[j + 2] = v2; dst[j + 3] = v3;
            dst[j + 4] = v4; dst[j + 5] = v5; dst[j + 6] = v6; dst[j + 7] = v7;
          }
          for (; j < n; ++j) {
            dst[j] = in[j];
          }
#endif
        });
    return;
  }
  auto *out = reinterpret_cast<float *>(output_addr);
  auto input_cache = make_cache(cb_input_cache, input_page, input_page_size);
  for (uint32_t index = 0; index < output_length; ++index) {
    out[index] = primitives::read_source_value(input, input_cache, input_begin + index, input_length);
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
  // Frame sets: chunk i uses set i % sets, so with two sets the reader fills chunk i + 1 while
  // compute and the writer still work on chunk i.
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
  constexpr auto config_args = TensorAccessorArgs<10>();
  constexpr auto input0_args = TensorAccessorArgs<config_args.next_compile_time_args_offset()>();
  constexpr auto input1_args = TensorAccessorArgs<input0_args.next_compile_time_args_offset()>();

  const auto input0 = TensorAccessor(input0_args, input0_addr, input_page_size);
  CircularBuffer config_buffer(cb_config);
  CircularBuffer ready_buffer(cb_ready);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_write_ptr();
  const uint32_t staging_addr = CircularBuffer(cb_staging).get_write_ptr();

  for (uint32_t local_chunk = 0; local_chunk < chunk_count; ++local_chunk) {
    if (local_chunk >= sets) {
      free_buffer.wait_front(1);
      free_buffer.pop_front(1);
    }
    const uint32_t frames_addr = frames_base + (sets > 1 ? (local_chunk & 1U) * set_bytes : 0U);
    const uint32_t global_work_item = chunk_begin + local_chunk;
    const uint32_t batch_index = global_work_item / chunks_per_sample;
    const uint32_t global_chunk = global_work_item - batch_index * chunks_per_sample;
    const uint32_t input_page = batch_index * input_pages_per_sample;
    const uint32_t *chunk = load_chunk_config(config_args, chunk_config_addr, cb_config, global_chunk);
    const uint32_t begin0 = chunk[kInitBegin0];
    const uint32_t length0 = chunk[kInitLength0];
    const uint32_t addr0 = frames_addr + chunk[kInitDatum0] * sizeof(float);
    const uint32_t begin1 = chunk[kInitBegin1];
    const uint32_t length1 = chunk[kInitLength1];
    const uint32_t addr1 = frames_addr + chunk[kInitDatum1] * sizeof(float);
    config_buffer.pop_front(1);

#if !(defined(FLAT_ABLATE) && (FLAT_ABLATE & 1))
    if constexpr (inverse) {
      const auto input1 = TensorAccessor(input1_args, input1_or_length, input_page_size);
      const uint32_t coefficient_length = input_length_or_left_pad;
      initialize_flat_inverse(staging_addr, input0, coefficient_length, begin0, addr0, length0,
                              cb_input_cache, input_page, input_page_size, staging_bytes);
      initialize_flat_inverse(staging_addr, input1, coefficient_length, begin1, addr1, length1,
                              cb_input_cache, input_page, input_page_size, staging_bytes);
    } else {
      const uint32_t input_length = input1_or_length;
      const uint32_t left_pad = input_length_or_left_pad;
      initialize_flat_forward<boundary_mode>(input0, addr0, addr1, cb_input_cache, input_length,
                                             left_pad, begin0, length0, begin1, length1, input_page,
                                             input_page_size, staging_addr, staging_bytes);
    }
#endif
    ready_buffer.reserve_back(1);
    ready_buffer.push_back(1);
  }
}
