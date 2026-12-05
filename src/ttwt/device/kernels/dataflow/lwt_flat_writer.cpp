// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 1D writer (Blackhole): per chunk, wait until compute finished every route, write
// the final streams from the frames to DRAM, then release the frames to the reader.
//   forward: both bands are stick-aligned runs of a flat frame -> one NoC write per 128 B stick.
//   inverse: interleave the reconstructed even/odd frames into output sticks.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "../../../common/storage_contract.hpp"
#include "../../protocol/lwt_config.hpp"

#ifndef ALWI
#define ALWI inline __attribute__((always_inline))
#endif

namespace {

using ttwt::operations::wavelet::kStickWidth;
using ttwt::operations::wavelet::device_protocol::kLwtChunkConfigPageBytes;
using ttwt::operations::wavelet::device_protocol::kStickBytes;

constexpr uint32_t kOutBegin = 8;
constexpr uint32_t kOutLength = 9;
constexpr uint32_t kFinalEvenDatum = 10;
constexpr uint32_t kFinalOddDatum = 11;
constexpr uint32_t kEvenFrameDatum = 10;
constexpr uint32_t kEvenOffset = 11;
constexpr uint32_t kEvenBegin = 12;
constexpr uint32_t kOddFrameDatum = 13;
constexpr uint32_t kOddOffset = 14;
constexpr uint32_t kOddBegin = 15;

template <typename ConfigAccessor>
ALWI void load_chunk_words(const ConfigAccessor &config, const uint32_t config_addr,
                           const uint32_t cb_config, const uint32_t page_index,
                           uint32_t (&words)[16]) {
  const auto page_accessor = TensorAccessor(config, config_addr, kLwtChunkConfigPageBytes);
  CircularBuffer config_buffer(cb_config);
  Noc noc;
  config_buffer.reserve_back(1);
  noc.async_read(page_accessor, config_buffer, kLwtChunkConfigPageBytes, {.page_id = page_index},
                 {});
  noc.async_read_barrier();
  config_buffer.push_back(1);
  config_buffer.wait_front(1);
  const auto *loaded = reinterpret_cast<const uint32_t *>(config_buffer.get_read_ptr());
#pragma GCC unroll 16
  for (uint32_t word = 0; word < 16; ++word) {
    words[word] = loaded[word];
  }
  config_buffer.pop_front(1);
}

// Writes band elements [out_begin, out_begin + length) from a flat L1 run (stick aligned).
template <typename DstAccessor>
ALWI void write_band(const DstAccessor &dst, const uint32_t output_page, const uint32_t l1_addr,
                     const uint32_t out_begin, const uint32_t length) {
  Noc noc;
  const uint32_t first_stick = out_begin / kStickWidth;
  const uint32_t full_sticks = length / kStickWidth;
  for (uint32_t stick = 0; stick < full_sticks; ++stick) {
    noc.async_write(CoreLocalMem<uint32_t>(l1_addr + stick * kStickBytes), dst, kStickBytes, {},
                    {.page_id = output_page + first_stick + stick});
  }
  const uint32_t tail = length - full_sticks * kStickWidth;
  if (tail != 0) {
    noc.async_write(CoreLocalMem<uint32_t>(l1_addr + full_sticks * kStickBytes), dst,
                    tail * sizeof(float), {},
                    {.page_id = output_page + first_stick + full_sticks});
  }
}

// out[n] for n in [output_begin, output_end): padded = left_pad + n, split = padded / 2;
// even padded index -> even frame, odd -> odd frame. output_begin is a multiple of the stick.
template <uint32_t BatchSticks, typename DstAccessor>
ALWI void write_interleaved(const DstAccessor &dst, const uint32_t output_page,
                            const uint32_t cb_interleave, const uint32_t left_pad,
                            const float *even, const float *odd, const uint32_t output_begin,
                            const uint32_t output_length) {
  CircularBuffer interleave_buffer(cb_interleave);
  Noc noc;
  const uint32_t output_end = output_begin + output_length;
  const uint32_t first_stick = output_begin / kStickWidth;
  const uint32_t stick_count = (output_length + kStickWidth - 1U) / kStickWidth;
  for (uint32_t batch_begin = 0; batch_begin < stick_count; batch_begin += BatchSticks) {
    const uint32_t batch_count =
        stick_count - batch_begin < BatchSticks ? stick_count - batch_begin : BatchSticks;
    interleave_buffer.reserve_back(batch_count);
    const uint32_t staging_base = interleave_buffer.get_write_ptr();
    for (uint32_t batch_stick = 0; batch_stick < batch_count; ++batch_stick) {
      auto *staging = reinterpret_cast<float *>(staging_base + batch_stick * kStickBytes);
      const uint32_t signal_base = (first_stick + batch_begin + batch_stick) * kStickWidth;
      const uint32_t padded_base = left_pad + signal_base;
      const uint32_t split_base = padded_base / 2U;
      if (signal_base + kStickWidth <= output_end) {
        if ((padded_base & 1U) == 0) {
          const float *e = even + split_base;
          const float *o = odd + split_base;
#pragma GCC unroll 16
          for (uint32_t j = 0; j < kStickWidth / 2U; ++j) {
            staging[2U * j] = e[j];
            staging[2U * j + 1U] = o[j];
          }
        } else {
          const float *o = odd + split_base;
          const float *e = even + split_base + 1U;
#pragma GCC unroll 16
          for (uint32_t j = 0; j < kStickWidth / 2U; ++j) {
            staging[2U * j] = o[j];
            staging[2U * j + 1U] = e[j];
          }
        }
      } else {
        for (uint32_t lane = 0; lane < kStickWidth; ++lane) {
          const uint32_t signal_index = signal_base + lane;
          float value = 0.0F;
          if (signal_index < output_end) {
            const uint32_t padded_index = left_pad + signal_index;
            const uint32_t split_index = padded_index / 2U;
            value = (padded_index & 1U) == 0 ? even[split_index] : odd[split_index];
          }
          staging[lane] = value;
        }
      }
      noc.async_write(CoreLocalMem<uint32_t>(staging_base + batch_stick * kStickBytes), dst,
                      kStickBytes, {}, {.page_id = output_page + first_stick + batch_begin + batch_stick});
    }
    noc.async_write_barrier();
    interleave_buffer.push_back(batch_count);
    interleave_buffer.wait_front(batch_count);
    interleave_buffer.pop_front(batch_count);
  }
}

} // namespace

void kernel_main() {
  const uint32_t chunk_config_addr = get_arg_val<uint32_t>(0);
  const uint32_t chunk_begin = get_arg_val<uint32_t>(1);
  const uint32_t chunk_count = get_arg_val<uint32_t>(2);
  const uint32_t output0_addr = get_arg_val<uint32_t>(3);
  const uint32_t output1_addr = get_arg_val<uint32_t>(4);
  const uint32_t chunks_per_sample = get_arg_val<uint32_t>(5);
  const uint32_t output_pages_per_sample = get_arg_val<uint32_t>(6);
  const uint32_t left_pad = get_arg_val<uint32_t>(7);

  constexpr uint32_t cb_config = get_compile_time_arg_val(0);
  constexpr uint32_t cb_done = get_compile_time_arg_val(1);
  constexpr uint32_t cb_free = get_compile_time_arg_val(2);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(3);
  constexpr uint32_t cb_interleave = get_compile_time_arg_val(4);
  constexpr uint32_t output_page_size = get_compile_time_arg_val(5);
  constexpr uint32_t interleave_batch_sticks = get_compile_time_arg_val(6);
  constexpr bool inverse = get_compile_time_arg_val(7) != 0;
  constexpr auto config_args = TensorAccessorArgs<8>();
  constexpr auto output_args = TensorAccessorArgs<config_args.next_compile_time_args_offset()>();

  CircularBuffer done_buffer(cb_done);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_addr = CircularBuffer(cb_frames).get_read_ptr();
  const auto output0 = TensorAccessor(output_args, output0_addr, output_page_size);
  const auto output1 = TensorAccessor(output_args, output1_addr, output_page_size);
  Noc noc;

  for (uint32_t local_chunk = 0; local_chunk < chunk_count; ++local_chunk) {
    const uint32_t global_work_item = chunk_begin + local_chunk;
    const uint32_t batch_index = global_work_item / chunks_per_sample;
    const uint32_t global_chunk = global_work_item - batch_index * chunks_per_sample;
    const uint32_t output_page = batch_index * output_pages_per_sample;
    uint32_t words[16];
    load_chunk_words(config_args, chunk_config_addr, cb_config, global_chunk, words);

    done_buffer.wait_front(1);
    if constexpr (inverse) {
      // Indexed by split index: element s lives at frame offset (offset + s - begin).
      const uint32_t even_addr =
          frames_addr +
          (words[kEvenFrameDatum] + words[kEvenOffset] - words[kEvenBegin]) * sizeof(float);
      const uint32_t odd_addr =
          frames_addr +
          (words[kOddFrameDatum] + words[kOddOffset] - words[kOddBegin]) * sizeof(float);
      const auto *even = reinterpret_cast<const float *>(even_addr);
      const auto *odd = reinterpret_cast<const float *>(odd_addr);
      write_interleaved<interleave_batch_sticks>(output0, output_page, cb_interleave, left_pad,
                                                 even, odd, words[kOutBegin], words[kOutLength]);
    } else {
      write_band(output0, output_page, frames_addr + words[kFinalEvenDatum] * sizeof(float),
                 words[kOutBegin], words[kOutLength]);
      write_band(output1, output_page, frames_addr + words[kFinalOddDatum] * sizeof(float),
                 words[kOutBegin], words[kOutLength]);
      noc.async_write_barrier();
    }
    done_buffer.pop_front(1);
    if (local_chunk + 1 < chunk_count) {
      free_buffer.reserve_back(1);
      free_buffer.push_back(1);
    }
  }
}
