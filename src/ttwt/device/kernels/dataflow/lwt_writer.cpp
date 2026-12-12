// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// 1D lifting writer: per chunk, wait for compute, write the final streams from the frames to
// DRAM, then release the frame set to the reader.
//   forward: both bands are stick-aligned frame runs written to the output pages. The writer also
//            deinterleaves the last part of each chunk's input bulk range into the frames (the
//            reader does the rest), a frame set ahead of compute.
//   inverse: TRISC2 interleaves the reconstructed even/odd frames into output sticks in slots
//            that this kernel writes out.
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
#include "../primitives/deinterleave.hpp"
#include "../primitives/interleave.hpp"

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

// Inverse: posts the chunk's job for TRISC2, which interleaves the first share of the output sticks
// into the slots of the slot CB (t2_interleave_chunk in lwt_compute.cpp), and interleaves the rest
// here into two staging halves. Filled TRISC2 slots are written out between the writer's own
// batches, so neither side waits on the other for long.
template <uint32_t SlotSticks, uint32_t Trisc2Share, uint32_t PageElements, typename DstAccessor>
ALWI void write_interleaved(const DstAccessor &dst, const uint32_t output_page,
                            const uint32_t cb_job, const uint32_t cb_slots, const uint32_t cb_own,
                            const uint32_t cb_done, const uint32_t even_addr,
                            const uint32_t odd_addr, const uint32_t left_pad,
                            const uint32_t output_begin, const uint32_t output_length) {
  namespace il = ttwt::operations::wavelet::kernels::interleave;
  const uint32_t first_stick = output_begin / kStickWidth;
  const uint32_t stick_count = (output_length + kStickWidth - 1U) / kStickWidth;
  const uint32_t trisc2_sticks = il::trisc2_sticks(stick_count, Trisc2Share);
  CircularBuffer job_buffer(cb_job);
  CircularBuffer slot_buffer(cb_slots);
  job_buffer.reserve_back(1);
  auto *job = reinterpret_cast<volatile uint32_t *>(job_buffer.get_write_ptr());
  job[il::kJobEvenAddr] = even_addr;
  job[il::kJobOddAddr] = odd_addr;
  job[il::kJobLeftPad] = left_pad;
  job[il::kJobOutputBegin] = output_begin;
  job[il::kJobOutputLength] = output_length;
  job[il::kJobTrisc2Sticks] = trisc2_sticks;
  // The job stores must be processed before the counter store: read the last one back and wait.
  asm volatile("fence" ::: "memory");
  (void)job[il::kJobTrisc2Sticks];
  asm volatile("fence" ::: "memory");
  job_buffer.push_back(1);

  uint32_t slots_left = (trisc2_sticks + SlotSticks - 1U) / SlotSticks;
  uint32_t slot_stick = 0;
  auto drain_slot = [&]() {
    const uint32_t count =
        trisc2_sticks - slot_stick < SlotSticks ? trisc2_sticks - slot_stick : SlotSticks;
    write_run<PageElements>(dst, output_page, slot_buffer.get_read_ptr(),
                            (first_stick + slot_stick) * kStickWidth, count * kStickWidth);
    // TRISC2 may refill the slot once its writes have left L1.
    noc_async_writes_flushed();
    slot_buffer.pop_front(1);
    slot_stick += count;
    --slots_left;
  };

  CircularBuffer(cb_done).wait_front(1);
  // The frames were written by the packer: drop any stale L0 lines before reading them.
  asm volatile("fence" ::: "memory");
  const auto *even = reinterpret_cast<const uint32_t *>(even_addr);
  const auto *odd = reinterpret_cast<const uint32_t *>(odd_addr);
  const uint32_t own_base = CircularBuffer(cb_own).get_write_ptr();
  const uint32_t output_end = output_begin + output_length;
  uint32_t half = 0;
  for (uint32_t batch_begin = trisc2_sticks; batch_begin < stick_count; batch_begin += SlotSticks) {
    const uint32_t batch_count =
        stick_count - batch_begin < SlotSticks ? stick_count - batch_begin : SlotSticks;
    const uint32_t staging = own_base + half * SlotSticks * il::kStickBytes;
    // The writes issued from this half two batches ago must have left L1.
    noc_async_writes_flushed();
    il::fill_sticks(staging, even, odd, left_pad, first_stick + batch_begin, batch_count,
                    output_end);
    write_run<PageElements>(dst, output_page, staging, (first_stick + batch_begin) * kStickWidth,
                            batch_count * kStickWidth);
    half ^= 1U;
    while (slots_left != 0 && slot_buffer.pages_available_at_front(1)) {
      drain_slot();
    }
  }
  while (slots_left != 0) {
    slot_buffer.wait_front(1);
    drain_slot();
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
  const uint32_t input_addr = get_arg_val<uint32_t>(10);
  const uint32_t input_length = get_arg_val<uint32_t>(11);
  const uint32_t input_pages_per_sample = get_arg_val<uint32_t>(12);

  constexpr uint32_t cb_config = get_compile_time_arg_val(0);
  constexpr uint32_t cb_done = get_compile_time_arg_val(1);
  constexpr uint32_t cb_free = get_compile_time_arg_val(2);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(3);
  constexpr uint32_t cb_slots = get_compile_time_arg_val(4);
  constexpr uint32_t output_page_size = get_compile_time_arg_val(5);
  constexpr uint32_t slot_sticks = get_compile_time_arg_val(6);
  constexpr bool inverse = get_compile_time_arg_val(7) != 0;
  constexpr uint32_t cb_job = get_compile_time_arg_val(8);
  constexpr uint32_t cb_own = get_compile_time_arg_val(9);
  constexpr uint32_t trisc2_share = get_compile_time_arg_val(10);
  constexpr uint32_t cb_part = get_compile_time_arg_val(11);
  constexpr uint32_t writer_share = get_compile_time_arg_val(12);
  constexpr uint32_t staging_stride = get_compile_time_arg_val(13);
  constexpr uint32_t input_page_size = get_compile_time_arg_val(14);
  constexpr uint32_t page_elements = output_page_size / sizeof(float);
  constexpr uint32_t input_page_elements = input_page_size / sizeof(float);
  constexpr auto config_args = TensorAccessorArgs<15>();
  constexpr auto output_args = TensorAccessorArgs<config_args.next_compile_time_args_offset()>();
  constexpr auto input_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();

  CircularBuffer done_buffer(cb_done);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_read_ptr();
  const auto output0 = TensorAccessor(output_args, output0_addr, output_page_size);
  const auto output1 = TensorAccessor(output_args, output1_addr, output_page_size);
  Noc noc;

  // Forward: deinterleave the writer's part of local chunk `part_chunk` into its frame set, then
  // tell the reader.
  auto deinterleave_part = [&](const uint32_t part_chunk) {
    namespace di = ttwt::operations::wavelet::kernels::deinterleave;
    const uint32_t work_item = chunk_begin + part_chunk;
    const uint32_t batch = work_item / chunks_per_sample;
    uint32_t init[16];
    load_chunk_words(config_args, chunk_config_addr, cb_config,
                     work_item - batch * chunks_per_sample, init);
    const di::BulkRange bulk =
        di::bulk_range(init[di::kInitBegin0], init[di::kInitLength0], init[di::kInitBegin1],
                       init[di::kInitLength1], left_pad, input_length, writer_share);
    if (bulk.end > bulk.middle) {
      const uint32_t part_frames = frames_base + (part_chunk % sets) * set_bytes;
      auto *even_out =
          reinterpret_cast<uint32_t *>(part_frames + init[di::kInitDatum0] * sizeof(float)) +
          (bulk.middle - init[di::kInitBegin0]);
      auto *odd_out =
          reinterpret_cast<uint32_t *>(part_frames + init[di::kInitDatum1] * sizeof(float)) +
          (bulk.middle - init[di::kInitBegin1]);
      const auto input = TensorAccessor(input_args, input_addr, input_page_size);
      di::deinterleave_range<input_page_elements>(
          input, batch * input_pages_per_sample, left_pad, bulk.middle, bulk.end, even_out, odd_out,
          CircularBuffer(cb_own).get_write_ptr(), staging_stride);
      // The stores must be processed before the token: drain them, read the last one back and
      // wait for it.
      asm volatile("fence" ::: "memory");
      (void)*reinterpret_cast<volatile uint32_t *>(odd_out + (bulk.end - bulk.middle - 1U));
      asm volatile("fence" ::: "memory");
    }
    CircularBuffer part_buffer(cb_part);
    part_buffer.reserve_back(1);
    part_buffer.push_back(1);
  };
  if constexpr (!inverse) {
    for (uint32_t part_chunk = 0; part_chunk < sets && part_chunk < chunk_count; ++part_chunk) {
      deinterleave_part(part_chunk);
    }
  }

  uint32_t set = 0;
  for (uint32_t local_chunk = 0; local_chunk < chunk_count; ++local_chunk) {
    const uint32_t global_work_item = chunk_begin + local_chunk;
    const uint32_t batch_index = global_work_item / chunks_per_sample;
    const uint32_t global_chunk = global_work_item - batch_index * chunks_per_sample;
    const uint32_t output_page = batch_index * output_pages_per_sample;
    uint32_t words[16];
    load_chunk_words(config_args, chunk_config_addr, cb_config, global_chunk, words);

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
      write_interleaved<slot_sticks, trisc2_share, page_elements>(
          output0, output_page, cb_job, cb_slots, cb_own, cb_done, even_addr, odd_addr, left_pad,
          words[kOutBegin], words[kOutLength]);
    } else {
      done_buffer.wait_front(1);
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
      if constexpr (!inverse) {
        deinterleave_part(local_chunk + sets);
      }
    }
  }
  noc.async_write_barrier();
}
