// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// 1D lifting writer: per chunk, wait for compute, write the final streams from the frames to
// DRAM, then release the frame set to the reader.
//   forward: both bands are stick-aligned frame runs written to the output pages.
//   inverse: the reconstructed even/odd frames are interleaved into output sticks.
// Outputs are paged [S,P] tensors, P a multiple of 32: one NoC write per 128 B stick for P == 32,
// otherwise one write per page segment of a run.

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

// Writes `count` sticks from l1_src to pages first_page + i. Pages p and p + kBanks share a DRAM
// bank, so each bank residue gets one stateful NoC setup. The stride is checked at runtime; any
// other layout takes the per-page path.
template <typename DstAccessor>
ALWI void write_sticks(const DstAccessor &dst, const uint32_t first_page, const uint32_t l1_src,
                       const uint32_t count) {
  constexpr uint32_t kBanks = 8;
  bool fast = count >= 2U * kBanks;
  uint64_t base[kBanks];
  uint32_t stride = 0;
  if (fast) {
#pragma GCC unroll 8
    for (uint32_t r = 0; r < kBanks; ++r) {
      base[r] = dst.get_noc_addr(first_page + r);
    }
    stride = static_cast<uint32_t>(dst.get_noc_addr(first_page + kBanks)) -
             static_cast<uint32_t>(base[0]);
    for (uint32_t r = 0; r < kBanks && fast; ++r) {
      fast = dst.get_noc_addr(first_page + kBanks + r) == base[r] + stride;
    }
  }
  if (!fast) {
    Noc noc;
    for (uint32_t i = 0; i < count; ++i) {
      noc.async_write(CoreLocalMem<uint32_t>(l1_src + i * kStickBytes), dst, kStickBytes, {},
                      {.page_id = first_page + i});
    }
    return;
  }
#pragma GCC unroll 1
  for (uint32_t r = 0; r < kBanks; ++r) {
    noc_async_write_one_packet_set_state(base[r], kStickBytes);
    uint32_t src = l1_src + r * kStickBytes;
    uint32_t dst_lo = static_cast<uint32_t>(base[r]);
#pragma GCC unroll 1
    for (uint32_t i = r; i < count; i += kBanks) {
      noc_async_write_one_packet_with_state(src, dst_lo);
      src += kBanks * kStickBytes;
      dst_lo += stride;
    }
  }
}

// Writes elements [begin, begin + length) of one batch item from contiguous L1 at l1_addr. begin
// is stick aligned; only the final write of a run may be shorter than a stick.
template <uint32_t PageElements, typename DstAccessor>
ALWI void write_run(const DstAccessor &dst, const uint32_t output_page, const uint32_t l1_addr,
                    const uint32_t begin, const uint32_t length) {
  static_assert(PageElements % kStickWidth == 0, "output pages hold whole sticks");
  Noc noc;
  if constexpr (PageElements == kStickWidth) {
    const uint32_t first_stick = begin / kStickWidth;
    const uint32_t full_sticks = length / kStickWidth;
    write_sticks(dst, output_page + first_stick, l1_addr, full_sticks);
    const uint32_t tail = length - full_sticks * kStickWidth;
    if (tail != 0) {
      noc.async_write(CoreLocalMem<uint32_t>(l1_addr + full_sticks * kStickBytes), dst,
                      tail * sizeof(float), {},
                      {.page_id = output_page + first_stick + full_sticks});
    }
  } else {
    uint32_t page = output_page + begin / PageElements;
    uint32_t offset = begin % PageElements;
    uint32_t l1 = l1_addr;
    uint32_t remaining = length;
    while (remaining != 0) {
      const uint32_t n = PageElements - offset < remaining ? PageElements - offset : remaining;
      noc.async_write(CoreLocalMem<uint32_t>(l1), dst, n * (uint32_t)sizeof(float), {},
                      {.page_id = page, .offset_bytes = offset * (uint32_t)sizeof(float)});
      l1 += n * (uint32_t)sizeof(float);
      remaining -= n;
      offset = 0;
      ++page;
    }
  }
}

// out[2j] = first[j], out[2j + 1] = second[j] for j < pairs (a multiple of 4). Software pipelined:
// the next four values of each stream are loaded before the current eight are stored, so the
// in-order core does not stall each store on its load. The last step loads (and discards) four
// values past each stream (plain L1 reads). The stores go through a volatile pointer so they stay
// in address order: the store queue only merges stores within 4 bytes of the previous one into a
// 16 B block, and the compiler otherwise emits o[0], o[2], ... first, costing ~5 cycles a store.
ALWI void interleave_run(uint32_t *out_ptr, const uint32_t *__restrict first,
                         const uint32_t *__restrict second, const uint32_t pairs) {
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

// out[n] comes from split index (left_pad + n) / 2 of the even or odd frame by the parity of
// left_pad + n; output_begin is stick aligned. One staging half fills while the other drains.
template <uint32_t BatchSticks, uint32_t PageElements, typename DstAccessor>
ALWI void write_interleaved(const DstAccessor &dst, const uint32_t output_page,
                            const uint32_t cb_interleave, const uint32_t left_pad,
                            const uint32_t *even, const uint32_t *odd, const uint32_t output_begin,
                            const uint32_t output_length) {
  constexpr uint32_t kHalfSticks = BatchSticks / 2U;
  static_assert(kHalfSticks > 0, "interleave staging needs at least two sticks");
  const uint32_t staging_base = CircularBuffer(cb_interleave).get_write_ptr();
  const uint32_t output_end = output_begin + output_length;
  const uint32_t first_stick = output_begin / kStickWidth;
  const uint32_t stick_count = (output_length + kStickWidth - 1U) / kStickWidth;
  uint32_t half = 0;
  for (uint32_t batch_begin = 0; batch_begin < stick_count; batch_begin += kHalfSticks) {
    const uint32_t batch_count =
        stick_count - batch_begin < kHalfSticks ? stick_count - batch_begin : kHalfSticks;
    const uint32_t staging = staging_base + half * kHalfSticks * kStickBytes;
    // The writes issued from this half two batches ago must have left L1.
    noc_async_writes_flushed();
    // Full sticks share the parity of left_pad (stick bases are even), so they form one run.
    const uint32_t batch_signal = (first_stick + batch_begin) * kStickWidth;
    const uint32_t full_sticks =
        output_end >= batch_signal + batch_count * kStickWidth
            ? batch_count
            : (output_end > batch_signal ? (output_end - batch_signal) / kStickWidth : 0U);
    if (full_sticks != 0) {
      const uint32_t padded_base = left_pad + batch_signal;
      const uint32_t split_base = padded_base / 2U;
      auto *out = reinterpret_cast<uint32_t *>(staging);
      if ((padded_base & 1U) == 0) {
        interleave_run(out, even + split_base, odd + split_base, full_sticks * kStickWidth / 2U);
      } else {
        interleave_run(out, odd + split_base, even + split_base + 1U,
                       full_sticks * kStickWidth / 2U);
      }
    }
    for (uint32_t batch_stick = full_sticks; batch_stick < batch_count; ++batch_stick) {
      auto *out = reinterpret_cast<uint32_t *>(staging + batch_stick * kStickBytes);
      const uint32_t signal_base = (first_stick + batch_begin + batch_stick) * kStickWidth;
      {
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
    write_run<PageElements>(dst, output_page, staging, (first_stick + batch_begin) * kStickWidth,
                            batch_count * kStickWidth);
    half ^= 1U;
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
  const uint32_t sets = get_arg_val<uint32_t>(8);
  const uint32_t set_bytes = get_arg_val<uint32_t>(9);

  constexpr uint32_t cb_config = get_compile_time_arg_val(0);
  constexpr uint32_t cb_done = get_compile_time_arg_val(1);
  constexpr uint32_t cb_free = get_compile_time_arg_val(2);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(3);
  constexpr uint32_t cb_interleave = get_compile_time_arg_val(4);
  constexpr uint32_t output_page_size = get_compile_time_arg_val(5);
  constexpr uint32_t interleave_batch_sticks = get_compile_time_arg_val(6);
  constexpr bool inverse = get_compile_time_arg_val(7) != 0;
  constexpr uint32_t page_elements = output_page_size / sizeof(float);
  constexpr auto config_args = TensorAccessorArgs<8>();
  constexpr auto output_args = TensorAccessorArgs<config_args.next_compile_time_args_offset()>();

  CircularBuffer done_buffer(cb_done);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_read_ptr();
  const auto output0 = TensorAccessor(output_args, output0_addr, output_page_size);
  const auto output1 = TensorAccessor(output_args, output1_addr, output_page_size);
  Noc noc;

  uint32_t set = 0;
  for (uint32_t local_chunk = 0; local_chunk < chunk_count; ++local_chunk) {
    const uint32_t global_work_item = chunk_begin + local_chunk;
    const uint32_t batch_index = global_work_item / chunks_per_sample;
    const uint32_t global_chunk = global_work_item - batch_index * chunks_per_sample;
    const uint32_t output_page = batch_index * output_pages_per_sample;
    uint32_t words[16];
    load_chunk_words(config_args, chunk_config_addr, cb_config, global_chunk, words);

    done_buffer.wait_front(1);
    const uint32_t frames_addr = frames_base + set * set_bytes;
    set = set + 1U == sets ? 0U : set + 1U;
    if constexpr (inverse) {
      // Indexed by split index: element s lives at frame offset (offset + s - begin).
      const uint32_t even_addr =
          frames_addr +
          (words[kEvenFrameDatum] + words[kEvenOffset] - words[kEvenBegin]) * sizeof(float);
      const uint32_t odd_addr =
          frames_addr +
          (words[kOddFrameDatum] + words[kOddOffset] - words[kOddBegin]) * sizeof(float);
      const auto *even = reinterpret_cast<const uint32_t *>(even_addr);
      const auto *odd = reinterpret_cast<const uint32_t *>(odd_addr);
      write_interleaved<interleave_batch_sticks, page_elements>(
          output0, output_page, cb_interleave, left_pad, even, odd, words[kOutBegin],
          words[kOutLength]);
    } else {
      write_run<page_elements>(output0, output_page,
                               frames_addr + words[kFinalEvenDatum] * sizeof(float),
                               words[kOutBegin], words[kOutLength]);
      write_run<page_elements>(output1, output_page,
                               frames_addr + words[kFinalOddDatum] * sizeof(float),
                               words[kOutBegin], words[kOutLength]);
      // Frames may be refilled once the writes have left L1; acks are awaited at the end.
      noc_async_writes_flushed();
    }
    done_buffer.pop_front(1);
    if (local_chunk + sets < chunk_count) {
      free_buffer.reserve_back(1);
      free_buffer.push_back(1);
    }
  }
  noc.async_write_barrier();
}
