// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Flat-frame 2D writer (Blackhole). Writes each finished chunk out of the frames, then releases
// them to the reader. After the first pass it waits for its DRAM writes to be acked and signals
// the coordinator of the device-wide barrier.
//   forward pass 0 (rows):   approximation/detail x rows -> 16-column strip intermediate (64 B);
//   forward pass 1 (strips): final y streams -> band tile faces (1 KB per 16 strip rows);
//   inverse pass 0 (strips): reconstructed y streams -> row intermediate (64 B per strip row);
//   inverse pass 1 (rows):   reconstructed x streams interleaved into image tile faces.

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "../../protocol/flat2d_config.hpp"

#ifndef ALWI
#define ALWI inline __attribute__((always_inline))
#endif

namespace {

namespace cfg = ttwt::operations::wavelet::flat2d_config;

ALWI uint32_t geom(const uint32_t index) { return get_common_arg_val<uint32_t>(index); }
ALWI uint32_t hword(const uint32_t index) {
  return get_common_arg_val<uint32_t>(cfg::kHorizontalWords + index);
}
ALWI uint32_t vword(const uint32_t chunk, const uint32_t index) {
  return get_common_arg_val<uint32_t>(cfg::kVerticalWords + chunk * cfg::kChunkWords + index);
}
ALWI uint32_t min_u32(const uint32_t a, const uint32_t b) { return a < b ? a : b; }

// Splits a pass item into its image (returned) and the item within that image.
ALWI uint32_t take_image(uint32_t &item, const uint32_t items_per_image) {
  const uint32_t image = item / items_per_image;
  item -= image * items_per_image;
  return image;
}

// Forward pass 0: row y of the x approximation (plane 0) and detail (plane 1) goes to strip s of
// its plane at column page (p * S + s) * 2 + (y & 1), strip row y >> 1. The chunk's rows of one
// parity are consecutive strip rows, so each (plane, parity, strip) is written as a run of
// consecutive 64 B pieces (DRAM row locality). Columns advance by 2 per strip, so strips s, s + P,
// s + 2P, ... (P = banks / gcd(banks, 2)) share a bank and one stateful NoC setup.
template <typename ImAccessor>
ALWI void forward_rows(const ImAccessor &im, const uint32_t frames, const uint32_t chunk,
                       const uint32_t im_base) {
  constexpr uint32_t kPeriod = (NUM_DRAM_BANKS % 2U == 0U) ? NUM_DRAM_BANKS / 2U : NUM_DRAM_BANKS;
  constexpr uint32_t kPagesPerStep = 2U * kPeriod / NUM_DRAM_BANKS;
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t R = geom(cfg::kRowsPerChunk);
  const uint32_t pitch = geom(cfg::kRowPitch);
  const uint32_t S = geom(cfg::kStrips);
  const uint32_t y0 = chunk * R;
  const uint32_t nr = min_u32(R, H - y0);
  const uint32_t final_datum[2] = {hword(cfg::kFinalEvenDatum), hword(cfg::kFinalOddDatum)};
  const uint32_t groups = min_u32(kPeriod, S);
  const uint32_t row_bytes = 4U * pitch;
  const uint32_t dst_step = kPagesPerStep * im.get_aligned_page_size();
#pragma GCC unroll 1
  for (uint32_t plane = 0; plane < 2U; ++plane) {
#pragma GCC unroll 1
    for (uint32_t parity = 0; parity < 2U; ++parity) {
      // Rows r = r0, r0 + 2, ... of the chunk have y & 1 == parity.
      const uint32_t r0 = (y0 & 1U) == parity ? 0U : 1U;
      if (r0 >= nr) {
        continue;
      }
      const uint32_t rows = (nr - r0 + 1U) / 2U;
      const uint32_t src0 = frames + 4U * (final_datum[plane] + r0 * pitch);
      const uint32_t column = im_base + plane * S * 2U + parity;
      const uint32_t row_offset = ((y0 + r0) >> 1) * cfg::kStripBytes;
#pragma GCC unroll 1
      for (uint32_t g = 0; g < groups; ++g) {
        const uint64_t first = im.get_noc_addr(column + 2U * g, row_offset);
        noc_async_write_one_packet_set_state(first, cfg::kStripBytes);
        uint32_t dst_strip = static_cast<uint32_t>(first);
        uint32_t src_strip = src0 + g * cfg::kStripBytes;
#pragma GCC unroll 1
        for (uint32_t s = g; s < S; s += kPeriod) {
          uint32_t src = src_strip;
          uint32_t dst = dst_strip;
#pragma GCC unroll 1
          for (uint32_t k = 0; k < rows; ++k) {
            noc_async_write_one_packet_with_state(src, dst);
            src += 2U * row_bytes;
            dst += cfg::kStripBytes;
          }
          src_strip += kPeriod * cfg::kStripBytes;
          dst_strip += dst_step;
        }
      }
    }
  }
}

// Forward pass 1: strip s of x plane p, y-final streams -> band tiles (16 strip rows per face).
template <typename BandAccessor>
ALWI void write_band_strip(const BandAccessor &band, const uint32_t src0, const uint32_t s,
                           const uint32_t begin, const uint32_t length, const uint32_t page_base) {
  const uint32_t ctx = geom(cfg::kBandTilesPerRow);
  const uint32_t end = begin + length;
  uint32_t k = begin;
  while (k < end) {
    const uint32_t q = k % 16U;
    const uint32_t n = min_u32(16U - q, end - k);
    const uint32_t page = page_base + (k / 32U) * ctx + (s >> 1);
    const uint32_t offset = (2U * ((k % 32U) / 16U) + (s & 1U)) * cfg::kFaceBytes + q * cfg::kStripBytes;
    noc_async_write(src0 + (k - begin) * cfg::kStripBytes, band.get_noc_addr(page, offset),
                    n * cfg::kStripBytes);
    k += n;
  }
}

// Inverse pass 0: reconstructed rows n of strip s -> intermediate page p * H + n, column 16 s.
// (A strip-major intermediate would make these writes contiguous, but then inverse pass 1 needs
// 64 B DRAM reads, which cost far more than 64 B writes.) Rows n, n + B, n + 2B, ... (B banks)
// share a bank and one stateful NoC setup.
template <typename ImAccessor>
ALWI void inverse_strip(const ImAccessor &im, const uint32_t frames, const uint32_t unit,
                        const uint32_t im_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t lpy = geom(cfg::kLeftPadY);
  const uint32_t S = geom(cfg::kStrips);
  const uint32_t nyc = geom(cfg::kVerticalChunks);
  const uint32_t p = unit / (S * nyc);
  const uint32_t rem = unit - p * S * nyc;
  const uint32_t s = rem / nyc;
  const uint32_t yc = rem - s * nyc;
  const uint32_t out_begin = vword(yc, cfg::kOutBegin);
  const uint32_t out_end = out_begin + vword(yc, cfg::kOutLength);
  // Split index i of the reconstructed even/odd stream lives at datum base + 16 i.
  const uint32_t even_base = frames + 4U * (vword(yc, cfg::kEvenFrameDatum) +
                                            cfg::kStrip * (vword(yc, cfg::kEvenOffset) -
                                                           vword(yc, cfg::kEvenBegin)));
  const uint32_t odd_base = frames + 4U * (vword(yc, cfg::kOddFrameDatum) +
                                           cfg::kStrip * (vword(yc, cfg::kOddOffset) -
                                                          vword(yc, cfg::kOddBegin)));
  const uint32_t cbw = geom(cfg::kImColBlock);
  const uint32_t rb = geom(cfg::kImRowBlock);
  if (rb > 1U) {
    // Column-blocked pages (see the host): rows of this strip are row_bytes apart in a page.
    const uint32_t row_bytes = cbw * cfg::kStripBytes;
    const uint32_t cb = s / cbw;
    const uint32_t col = (s - cb * cbw) * cfg::kStripBytes;
    const uint32_t page0 = im_base + (p * ((S + cbw - 1U) / cbw) + cb) * cfg::im_row_block_stride(H, rb);
    uint32_t n = out_begin;
#pragma GCC unroll 1
    while (n < out_end) {
      const uint32_t r0 = n % rb;
      const uint32_t last = min_u32(out_end, n - r0 + rb);
      const uint64_t first = im.get_noc_addr(page0 + n / rb, r0 * row_bytes + col);
      noc_async_write_one_packet_set_state(first, cfg::kStripBytes);
      uint32_t dst = static_cast<uint32_t>(first);
#pragma GCC unroll 1
      for (; n < last; ++n) {
        const uint32_t padded = lpy + n;
        const uint32_t src =
            ((padded & 1U) != 0 ? odd_base : even_base) + (padded >> 1) * cfg::kStripBytes;
        noc_async_write_one_packet_with_state(src, dst);
        dst += row_bytes;
      }
    }
    return;
  }
  const uint32_t column = s * cfg::kStripBytes;
  const uint32_t stride = im.get_aligned_page_size();  // page + B = next page in the bank
  const uint32_t groups = min_u32(NUM_DRAM_BANKS, out_end - out_begin);
#pragma GCC unroll 1
  for (uint32_t g = 0; g < groups; ++g) {
    uint32_t n = out_begin + g;
    const uint64_t first = im.get_noc_addr(im_base + p * H + n, column);
    noc_async_write_one_packet_set_state(first, cfg::kStripBytes);
    uint32_t dst = static_cast<uint32_t>(first);
#pragma GCC unroll 1
    for (; n < out_end; n += NUM_DRAM_BANKS) {
      const uint32_t padded = lpy + n;
      const uint32_t src =
          ((padded & 1U) != 0 ? odd_base : even_base) + (padded >> 1) * cfg::kStripBytes;
      noc_async_write_one_packet_with_state(src, dst);
      dst += stride;
    }
  }
}

// Interleaves 8 + 8 datums into one 16-datum face row. With the L0 data cache on: one load per
// 16 B line first (misses), then the rest (hits); the stores are consecutive (merged 16 B writes).
ALWI void interleave8(const uint32_t out_addr, const uint32_t first_addr, const uint32_t second_addr) {
  const volatile uint32_t *first = reinterpret_cast<const volatile uint32_t *>(first_addr);
  const volatile uint32_t *second = reinterpret_cast<const volatile uint32_t *>(second_addr);
  volatile uint32_t *out = reinterpret_cast<volatile uint32_t *>(out_addr);
  const uint32_t a0 = first[0], a4 = first[4], b0 = second[0], b4 = second[4];
  const uint32_t a1 = first[1], a5 = first[5], b1 = second[1], b5 = second[5];
  const uint32_t a2 = first[2], a6 = first[6], b2 = second[2], b6 = second[6];
  const uint32_t a3 = first[3], a7 = first[7], b3 = second[3], b7 = second[7];
  out[0] = a0; out[1] = b0; out[2] = a1; out[3] = b1;
  out[4] = a2; out[5] = b2; out[6] = a3; out[7] = b3;
  out[8] = a4; out[9] = b4; out[10] = a5; out[11] = b5;
  out[12] = a6; out[13] = b6; out[14] = a7; out[15] = b7;
}

// Inverse pass 1: rows [y0, y0 + nr) (one face-row band) of the image. Output column x has padded
// index t = lpx + x and comes from stream t & 1 at split index t >> 1. The staging buffer has two
// halves; each holds whole tiles as [face column 0 rows][face column 1 rows].
template <typename ImageAccessor>
ALWI void inverse_rows(const ImageAccessor &image, const uint32_t frames, const uint32_t staging,
                       const uint32_t staging_bytes, const uint32_t chunk, const uint32_t page_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t Wt = geom(cfg::kImageTilesPerRow);
  const uint32_t R = geom(cfg::kRowsPerChunk);
  const uint32_t pitch = geom(cfg::kRowPitch);
  const uint32_t lpx = geom(cfg::kLeftPadX);
  const uint32_t y0 = chunk * R;
  const uint32_t nr = min_u32(R, H - y0);
  const uint32_t ty = y0 / 32U;
  const uint32_t h = (y0 % 32U) / 16U;
  const uint32_t q = y0 % 16U;
  const uint32_t piece = nr * cfg::kStripBytes;
  const uint32_t tile_bytes = 2U * piece;
  const uint32_t half_bytes = staging_bytes / 2U;
  const uint32_t group = half_bytes / tile_bytes;
  const uint32_t even_base = frames + 4U * (hword(cfg::kEvenFrameDatum) + hword(cfg::kEvenOffset) -
                                            hword(cfg::kEvenBegin));
  const uint32_t odd_base = frames + 4U * (hword(cfg::kOddFrameDatum) + hword(cfg::kOddOffset) -
                                           hword(cfg::kOddBegin));
  const uint32_t row_bytes = 4U * pitch;
  uint32_t half = 0;
  for (uint32_t tx0 = 0; tx0 < Wt; tx0 += group) {
    const uint32_t count = min_u32(group, Wt - tx0);
    const uint32_t buffer = staging + half * half_bytes;
    // The writes issued from this half two groups ago must have left L1.
    noc_async_writes_flushed();
    // The L0 data cache is not coherent with the packer's writes: invalidate, and switch it off
    // again before anything polls L1.
    set_l1_data_cache<true>();
    invalidate_l1_cache();
    for (uint32_t t = 0; t < count; ++t) {
#pragma GCC unroll 1
      for (uint32_t f = 0; f < 2U; ++f) {
        const uint32_t t0 = lpx + 32U * (tx0 + t) + 16U * f;
        const bool even_first = (t0 & 1U) == 0;
        const uint32_t first = (even_first ? even_base : odd_base) + 4U * (t0 >> 1);
        const uint32_t second = (even_first ? odd_base : even_base) + 4U * ((t0 + 1U) >> 1);
        const uint32_t out0 = buffer + t * tile_bytes + f * piece;
#pragma GCC unroll 1
        for (uint32_t r = 0; r < nr; ++r) {
          interleave8(out0 + r * cfg::kStripBytes, first + r * row_bytes, second + r * row_bytes);
        }
      }
    }
    set_l1_data_cache<false>();
    for (uint32_t t = 0; t < count; ++t) {
      const uint32_t page = page_base + ty * Wt + tx0 + t;
      const uint32_t src = buffer + t * tile_bytes;
      if (nr == 16U) {
        noc_async_write(src, image.get_noc_addr(page, 2U * h * cfg::kFaceBytes), tile_bytes);
      } else {
        noc_async_write(src, image.get_noc_addr(page, 2U * h * cfg::kFaceBytes + q * cfg::kStripBytes),
                        piece);
        noc_async_write(src + piece,
                        image.get_noc_addr(page, (2U * h + 1U) * cfg::kFaceBytes + q * cfg::kStripBytes),
                        piece);
      }
    }
    half ^= 1U;
  }
}

} // namespace

void kernel_main() {
  constexpr uint32_t cb_done = get_compile_time_arg_val(0);
  constexpr uint32_t cb_free = get_compile_time_arg_val(1);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(2);
  constexpr uint32_t cb_staging = get_compile_time_arg_val(3);
  constexpr uint32_t staging_bytes = get_compile_time_arg_val(4);
  constexpr bool inverse = get_compile_time_arg_val(5) != 0;
  constexpr uint32_t sem_arrive_id = get_compile_time_arg_val(6);
  constexpr auto output_args = TensorAccessorArgs<7>();
  constexpr auto im_args = TensorAccessorArgs<output_args.next_compile_time_args_offset()>();
  constexpr uint32_t im_page_bytes = get_compile_time_arg_val(im_args.next_compile_time_args_offset());

  const uint32_t phase0_begin = get_arg_val<uint32_t>(cfg::kArgPhase0Begin);
  const uint32_t phase0_count = get_arg_val<uint32_t>(cfg::kArgPhase0Count);
  const uint32_t phase1_begin = get_arg_val<uint32_t>(cfg::kArgPhase1Begin);
  const uint32_t phase1_count = get_arg_val<uint32_t>(cfg::kArgPhase1Count);
  const uint32_t sets = get_arg_val<uint32_t>(cfg::kArgSets);
  const uint32_t set_bytes = get_arg_val<uint32_t>(cfg::kArgSetBytes);

  const auto out0 = TensorAccessor(output_args, get_arg_val<uint32_t>(cfg::kArgInput0), cfg::kTileBytes);
  const auto out1 = TensorAccessor(output_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 1), cfg::kTileBytes);
  const auto out2 = TensorAccessor(output_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 2), cfg::kTileBytes);
  const auto out3 = TensorAccessor(output_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 3), cfg::kTileBytes);
  const auto im = TensorAccessor(im_args, get_arg_val<uint32_t>(cfg::kArgIntermediate), im_page_bytes);

  CircularBuffer done(cb_done);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_read_ptr();
  const uint32_t staging = CircularBuffer(cb_staging).get_write_ptr();
  const uint32_t total = phase0_count + phase1_count;

  for (uint32_t local = 0; local < total; ++local) {
    if (local == phase0_count) {
      noc_async_write_barrier();
      noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(cfg::kArgCoordinatorX),
                                     get_arg_val<uint32_t>(cfg::kArgCoordinatorY),
                                     static_cast<uint32_t>(get_semaphore(sem_arrive_id))),
                        1);
    }
    done.wait_front(1);
    const uint32_t frames = frames_base + (sets > 1 ? (local & 1U) * set_bytes : 0U);
    if (local < phase0_count) {
      uint32_t item = phase0_begin + local * geom(cfg::kItemStride0);
      const uint32_t im_base = take_image(item, geom(cfg::kItemsPerImage0)) * geom(cfg::kImPagesPerImage);
      if constexpr (inverse) {
        inverse_strip(im, frames, item, im_base);
      } else {
        forward_rows(im, frames, item, im_base);
      }
    } else {
      uint32_t item = phase1_begin + (local - phase0_count) * geom(cfg::kItemStride1);
      const uint32_t image = take_image(item, geom(cfg::kItemsPerImage1));
      if constexpr (inverse) {
        inverse_rows(out0, frames, staging, staging_bytes, item, image * geom(cfg::kImagePages));
      } else {
        const uint32_t S = geom(cfg::kStrips);
        const uint32_t nyc = geom(cfg::kVerticalChunks);
        const uint32_t p = item / (S * nyc);
        const uint32_t rem = item - p * S * nyc;
        const uint32_t s = rem / nyc;
        const uint32_t yc = rem - s * nyc;
        const uint32_t begin = vword(yc, cfg::kOutBegin);
        const uint32_t length = vword(yc, cfg::kOutLength);
        // x plane 0 (approximation): y approximation -> LL, y detail -> HL; plane 1: LH, HH.
        const uint32_t band_base = image * geom(cfg::kBandPages);
        write_band_strip(p == 0 ? out0 : out1, frames + 4U * vword(yc, cfg::kFinalEvenDatum), s,
                         begin, length, band_base);
        write_band_strip(p == 0 ? out2 : out3, frames + 4U * vword(yc, cfg::kFinalOddDatum), s,
                         begin, length, band_base);
      }
    }
    // The frames may be refilled once the writes have read them; acks are awaited later.
    noc_async_writes_flushed();
    done.pop_front(1);
    if (local + sets < total) {
      free_buffer.reserve_back(1);
      free_buffer.push_back(1);
    }
  }
  if (phase1_count == 0) {
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(cfg::kArgCoordinatorX),
                                   get_arg_val<uint32_t>(cfg::kArgCoordinatorY),
                                   static_cast<uint32_t>(get_semaphore(sem_arrive_id))),
                      1);
  }
  noc_async_write_barrier();
  noc_async_atomic_barrier();
}
