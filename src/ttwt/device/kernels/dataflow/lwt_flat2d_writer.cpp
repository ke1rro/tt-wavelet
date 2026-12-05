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

// Forward pass 0: row y of the x approximation (plane 0) and detail (plane 1) goes to strip s of
// its plane at column page (p * S + s) * 2 + (y & 1), strip row y >> 1.
template <typename ImAccessor>
ALWI void forward_rows(const ImAccessor &im, const uint32_t frames, const uint32_t chunk) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t R = geom(cfg::kRowsPerChunk);
  const uint32_t pitch = geom(cfg::kRowPitch);
  const uint32_t S = geom(cfg::kStrips);
  const uint32_t y0 = chunk * R;
  const uint32_t nr = min_u32(R, H - y0);
  const uint32_t final_datum[2] = {hword(cfg::kFinalEvenDatum), hword(cfg::kFinalOddDatum)};
  for (uint32_t r = 0; r < nr; ++r) {
    const uint32_t y = y0 + r;
    const uint32_t row_offset = (y >> 1) * cfg::kStripBytes;
#pragma GCC unroll 1
    for (uint32_t plane = 0; plane < 2U; ++plane) {
      uint32_t src = frames + 4U * (final_datum[plane] + r * pitch);
      uint32_t column = plane * S * 2U + (y & 1U);
#pragma GCC unroll 1
      for (uint32_t s = 0; s < S; ++s) {
        noc_async_write(src, im.get_noc_addr(column, row_offset), cfg::kStripBytes);
        src += cfg::kStripBytes;
        column += 2U;
      }
    }
  }
}

// Forward pass 1: strip s of x plane p, y-final streams -> band tiles (16 strip rows per face).
template <typename BandAccessor>
ALWI void write_band_strip(const BandAccessor &band, const uint32_t src0, const uint32_t s,
                           const uint32_t begin, const uint32_t length) {
  const uint32_t ctx = geom(cfg::kBandTilesPerRow);
  const uint32_t end = begin + length;
  uint32_t k = begin;
  while (k < end) {
    const uint32_t q = k % 16U;
    const uint32_t n = min_u32(16U - q, end - k);
    const uint32_t page = (k / 32U) * ctx + (s >> 1);
    const uint32_t offset = (2U * ((k % 32U) / 16U) + (s & 1U)) * cfg::kFaceBytes + q * cfg::kStripBytes;
    noc_async_write(src0 + (k - begin) * cfg::kStripBytes, band.get_noc_addr(page, offset),
                    n * cfg::kStripBytes);
    k += n;
  }
}

// Inverse pass 0: reconstructed rows n of strip s -> intermediate page p * H + n, column 16 s.
template <typename ImAccessor>
ALWI void inverse_strip(const ImAccessor &im, const uint32_t frames, const uint32_t unit) {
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
  const uint32_t column = s * cfg::kStripBytes;
  for (uint32_t n = out_begin; n < out_end; ++n) {
    const uint32_t padded = lpy + n;
    const uint32_t src = ((padded & 1U) != 0 ? odd_base : even_base) + (padded >> 1) * cfg::kStripBytes;
    noc_async_write(src, im.get_noc_addr(p * H + n, column), cfg::kStripBytes);
  }
}

ALWI void interleave8(uint32_t *__restrict out, const uint32_t *__restrict first,
                      const uint32_t *__restrict second) {
  const uint32_t a0 = first[0], a1 = first[1], a2 = first[2], a3 = first[3];
  const uint32_t a4 = first[4], a5 = first[5], a6 = first[6], a7 = first[7];
  const uint32_t b0 = second[0], b1 = second[1], b2 = second[2], b3 = second[3];
  const uint32_t b4 = second[4], b5 = second[5], b6 = second[6], b7 = second[7];
  out[0] = a0; out[1] = b0; out[2] = a1; out[3] = b1; out[4] = a2; out[5] = b2; out[6] = a3;
  out[7] = b3; out[8] = a4; out[9] = b4; out[10] = a5; out[11] = b5; out[12] = a6; out[13] = b6;
  out[14] = a7; out[15] = b7;
}

// Inverse pass 1: rows [y0, y0 + nr) (one face-row band) of the image. Output column x has padded
// index t = lpx + x and comes from stream t & 1 at split index t >> 1. The staging buffer has two
// halves; each holds whole tiles as [face column 0 rows][face column 1 rows].
template <typename ImageAccessor>
ALWI void inverse_rows(const ImageAccessor &image, const uint32_t frames, const uint32_t staging,
                       const uint32_t staging_bytes, const uint32_t chunk) {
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
          interleave8(reinterpret_cast<uint32_t *>(out0 + r * cfg::kStripBytes),
                      reinterpret_cast<const uint32_t *>(first + r * row_bytes),
                      reinterpret_cast<const uint32_t *>(second + r * row_bytes));
        }
      }
    }
    for (uint32_t t = 0; t < count; ++t) {
      const uint32_t page = ty * Wt + tx0 + t;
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
      const uint32_t item = phase0_begin + local;
      if constexpr (inverse) {
        inverse_strip(im, frames, item);
      } else {
        forward_rows(im, frames, item);
      }
    } else {
      const uint32_t item = phase1_begin + (local - phase0_count);
      if constexpr (inverse) {
        inverse_rows(out0, frames, staging, staging_bytes, item);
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
        write_band_strip(p == 0 ? out0 : out1, frames + 4U * vword(yc, cfg::kFinalEvenDatum), s,
                         begin, length);
        write_band_strip(p == 0 ? out2 : out3, frames + 4U * vword(yc, cfg::kFinalOddDatum), s,
                         begin, length);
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
