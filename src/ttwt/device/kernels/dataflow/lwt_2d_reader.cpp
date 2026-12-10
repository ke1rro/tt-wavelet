// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// 2D lifting reader: fills the two frames of each chunk, then signals compute. Both passes run as
// one chunk sequence split by a device-wide barrier (all pass-0 DRAM writes acked).
//   forward: tiled image -> split rows (pass 0); 16-column strips -> split strip rows (pass 1).
//   inverse: band tile faces -> strip rows (pass 0); intermediate rows -> x-plane rows (pass 1).

#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "../../../common/signal_extension.hpp"
#include "../../protocol/lwt_2d_config.hpp"

#ifndef ALWI
#define ALWI inline __attribute__((always_inline))
#endif

namespace {

namespace cfg = ttwt::operations::wavelet::lwt_2d_config;

ALWI uint32_t geom(const uint32_t index) { return get_common_arg_val<uint32_t>(index); }
ALWI uint32_t hword(const uint32_t index) {
  return get_common_arg_val<uint32_t>(cfg::kHorizontalWords + index);
}
ALWI uint32_t vword(const uint32_t chunk, const uint32_t index) {
  return get_common_arg_val<uint32_t>(cfg::kVerticalWords + chunk * cfg::kChunkWords + index);
}
ALWI uint32_t min_u32(const uint32_t a, const uint32_t b) { return a < b ? a : b; }
ALWI uint32_t max_u32(const uint32_t a, const uint32_t b) { return a > b ? a : b; }

ALWI uint32_t reflect(const int32_t index, const uint32_t length) {
  return ttwt::operations::wavelet::make_symmetric_index_i32(index, length);
}

namespace ext = ttwt::operations::wavelet;
using ext::BoundaryMode;

// Splits a pass item into its image (returned) and the item within that image.
ALWI uint32_t take_image(uint32_t &item, const uint32_t items_per_image) {
  const uint32_t image = item / items_per_image;
  item -= image * items_per_image;
  return image;
}

ALWI float as_float(const uint32_t bits) {
  float value;
  __builtin_memcpy(&value, &bits, sizeof(value));
  return value;
}
ALWI uint32_t as_bits(const float value) {
  uint32_t bits;
  __builtin_memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// x - y for FP32 bit patterns. The RISC-V has no FPU: normal operands with equal sign and exponent
// subtract exactly in integer arithmetic, everything else goes through soft-float.
ALWI uint32_t subtract_f32(const uint32_t x, const uint32_t y) {
  const uint32_t exponent = (x >> 23) & 0xFFU;
  if (((x ^ y) >> 23) == 0 && exponent != 0 && exponent != 0xFFU) {
    const uint32_t mx = x & 0x7FFFFFU;
    const uint32_t my = y & 0x7FFFFFU;
    if (mx == my) {
      return 0;
    }
    const uint32_t d = mx > my ? mx - my : my - mx;
    const uint32_t shift = static_cast<uint32_t>(__builtin_clz(d)) - 8U;
    if (exponent > shift) {
      const uint32_t sign = (x & 0x80000000U) ^ (mx > my ? 0U : 0x80000000U);
      return sign | ((exponent - shift) << 23) | ((d << shift) & 0x7FFFFFU);
    }
  }
  return as_bits(as_float(x) - as_float(y));
}

// Deinterleaves one 16-datum face row (even -> a, odd -> b). Needs the L0 data cache on: loads
// touch each 16 B line once before the hits, and stores come in runs of four (merged 16 B writes).
ALWI void split16(const uint32_t src_addr, const uint32_t a_addr, const uint32_t b_addr) {
  const volatile uint32_t *src = reinterpret_cast<const volatile uint32_t *>(src_addr);
  volatile uint32_t *a = reinterpret_cast<volatile uint32_t *>(a_addr);
  volatile uint32_t *b = reinterpret_cast<volatile uint32_t *>(b_addr);
  const uint32_t v0 = src[0], v4 = src[4], v8 = src[8], v12 = src[12];
  const uint32_t v1 = src[1], v5 = src[5], v9 = src[9], v13 = src[13];
  const uint32_t v2 = src[2], v6 = src[6], v10 = src[10], v14 = src[14];
  const uint32_t v3 = src[3], v7 = src[7], v11 = src[11], v15 = src[15];
  a[0] = v0;
  a[1] = v2;
  a[2] = v4;
  a[3] = v6;
  b[0] = v1;
  b[1] = v3;
  b[2] = v5;
  b[3] = v7;
  a[4] = v8;
  a[5] = v10;
  a[6] = v12;
  a[7] = v14;
  b[4] = v9;
  b[5] = v11;
  b[6] = v13;
  b[7] = v15;
}

// x extension of frame rows [0, nr) from the interior samples already stored in them.
template <BoundaryMode Boundary>
ALWI void extend_rows_x(const uint32_t even_base, const uint32_t odd_base, const uint32_t row_bytes,
                        const uint32_t nr) {
  const uint32_t W = geom(cfg::kWidth);
  const uint32_t lpx = geom(cfg::kLeftPadX);
  const uint32_t eb = hword(cfg::kInitBegin0);
  const uint32_t el = hword(cfg::kInitLength0);
  const uint32_t ob = hword(cfg::kInitBegin1);
  const uint32_t ol = hword(cfg::kInitLength1);
  const uint32_t even_lo = (lpx + 1U) / 2U;
  const uint32_t even_hi = (lpx + W + 1U) / 2U;
  const uint32_t odd_lo = lpx / 2U;
  const uint32_t odd_hi = (lpx + W) / 2U;
  for (uint32_t r = 0; r < nr; ++r) {
    auto *even = reinterpret_cast<uint32_t *>(even_base + r * row_bytes);
    auto *odd = reinterpret_cast<uint32_t *>(odd_base + r * row_bytes);
    const auto fill = [&](uint32_t *stream, const uint32_t i, const uint32_t parity) {
      const int32_t x = static_cast<int32_t>(2U * i + parity) - static_cast<int32_t>(lpx);
      if constexpr (Boundary == BoundaryMode::kSymmetric) {
        const uint32_t tt = reflect(x, W) + lpx;
        stream[i] = ((tt & 1U) != 0 ? odd : even)[tt >> 1];
      } else {
        const auto read = [&](const uint32_t m) {
          const uint32_t tt = m + lpx;
          return as_float(((tt & 1U) != 0 ? odd : even)[tt >> 1]);
        };
        stream[i] = as_bits(ext::evaluate_extended_index_i32<Boundary>(
            ext::make_extended_index_i32<Boundary>(x, W), W, read));
      }
    };
    for (uint32_t i = eb; i < min_u32(eb + el, even_lo); ++i) {
      fill(even, i, 0);
    }
    for (uint32_t i = max_u32(eb, even_hi); i < eb + el; ++i) {
      fill(even, i, 0);
    }
    for (uint32_t i = ob; i < min_u32(ob + ol, odd_lo); ++i) {
      fill(odd, i, 1);
    }
    for (uint32_t i = max_u32(ob, odd_hi); i < ob + ol; ++i) {
      fill(odd, i, 1);
    }
  }
}

// Smooth mode: rows x[0] - x[1] and x[H - 1] - x[H - 2], from which pass 1 extrapolates y.
template <BoundaryMode Boundary, typename InputAccessor>
void forward_difference_rows(const InputAccessor &input, const uint32_t staging,
                             const uint32_t staging_bytes, const uint32_t even_base,
                             const uint32_t odd_base, const uint32_t row_bytes,
                             const uint32_t first, const uint32_t nr, const uint32_t page_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t W = geom(cfg::kWidth);
  const uint32_t Wt = geom(cfg::kImageTilesPerRow);
  const uint32_t lpx = geom(cfg::kLeftPadX);
  const uint32_t group = staging_bytes / (4U * cfg::kStripBytes);
  const auto *src = reinterpret_cast<const volatile uint32_t *>(staging);
  for (uint32_t r = 0; r < nr; ++r) {
    const bool top = first + r == 0;
    const uint32_t rows[2] = {top ? 0U : H - 1U, top ? 1U : H - 2U};
    auto *even = reinterpret_cast<volatile uint32_t *>(even_base + r * row_bytes);
    auto *odd = reinterpret_cast<volatile uint32_t *>(odd_base + r * row_bytes);
    for (uint32_t tx0 = 0; tx0 < Wt; tx0 += group) {
      const uint32_t count = min_u32(group, Wt - tx0);
      for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t k = 0; k < 2U; ++k) {
          const uint32_t y = rows[k];
          const uint32_t page = page_base + (y / 32U) * Wt + tx0 + t;
          const uint32_t offset =
              2U * ((y % 32U) / 16U) * cfg::kFaceBytes + (y % 16U) * cfg::kStripBytes;
          const uint32_t dst = staging + (4U * t + 2U * k) * cfg::kStripBytes;
          noc_async_read(input.get_noc_addr(page, offset), dst, cfg::kStripBytes);
          noc_async_read(input.get_noc_addr(page, offset + cfg::kFaceBytes), dst + cfg::kStripBytes,
                         cfg::kStripBytes);
        }
      }
      noc_async_read_barrier();
      for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t c = 0; c < 32U && 32U * (tx0 + t) + c < W; ++c) {
          const uint32_t tt = 32U * (tx0 + t) + c + lpx;
          ((tt & 1U) != 0 ? odd : even)[tt >> 1] =
              subtract_f32(src[64U * t + c], src[64U * t + 32U + c]);
        }
      }
    }
  }
  extend_rows_x<Boundary>(even_base, odd_base, row_bytes, nr);
}

// Forward pass 0: rows [y0, y0 + nr) of one face-row band; padded index t = x + lpx goes to stream
// t & 1 at split index t >> 1. The staging halves are double buffered, one read trid per half.
template <BoundaryMode Boundary, typename InputAccessor>
ALWI void forward_rows(const InputAccessor &input, const uint32_t frames, const uint32_t staging,
                       const uint32_t staging_bytes, const uint32_t chunk,
                       const uint32_t page_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t W = geom(cfg::kWidth);
  const uint32_t Wt = geom(cfg::kImageTilesPerRow);
  const uint32_t R = geom(cfg::kRowsPerChunk);
  const uint32_t pitch = geom(cfg::kRowPitch);
  const uint32_t lpx = geom(cfg::kLeftPadX);
  const uint32_t eb = hword(cfg::kInitBegin0);
  const uint32_t ed = hword(cfg::kInitDatum0);
  const uint32_t ob = hword(cfg::kInitBegin1);
  const uint32_t od = hword(cfg::kInitDatum1);
  // Element i of stream e in row r lives at frames + 4 * (base_e + r * pitch + i).
  const uint32_t even_base = frames + 4U * (ed - eb);
  const uint32_t odd_base = frames + 4U * (od - ob);
  const uint32_t row_bytes = 4U * pitch;
  if constexpr (Boundary == BoundaryMode::kSmooth) {
    const uint32_t image_chunks = (H + R - 1U) / R;
    if (chunk >= image_chunks) {
      const uint32_t first = (chunk - image_chunks) * R;
      forward_difference_rows<Boundary>(input, staging, staging_bytes, even_base, odd_base,
                                        row_bytes, first, min_u32(R, 2U - first), page_base);
      return;
    }
  }
  const uint32_t y0 = chunk * R;
  const uint32_t nr = min_u32(R, H - y0);
  const uint32_t ty = y0 / 32U;
  const uint32_t h = (y0 % 32U) / 16U;
  const uint32_t q = y0 % 16U;
  const uint32_t piece = nr * cfg::kStripBytes;
  const uint32_t tile_bytes = 2U * piece;
  const uint32_t half_bytes = staging_bytes / 2U;
  const uint32_t group = half_bytes / tile_bytes;

  const auto issue = [&](const uint32_t tx0, const uint32_t half) {
    const uint32_t count = min_u32(group, Wt - tx0);
    noc_async_read_set_trid(1U + half);
    for (uint32_t t = 0; t < count; ++t) {
      const uint32_t page = page_base + ty * Wt + tx0 + t;
      const uint32_t dst = staging + half * half_bytes + t * tile_bytes;
      if (nr == 16U) {
        noc_async_read(input.get_noc_addr(page, 2U * h * cfg::kFaceBytes), dst, 2U * piece);
      } else {
        noc_async_read(input.get_noc_addr(page, 2U * h * cfg::kFaceBytes + q * cfg::kStripBytes),
                       dst, piece);
        noc_async_read(
            input.get_noc_addr(page, (2U * h + 1U) * cfg::kFaceBytes + q * cfg::kStripBytes),
            dst + piece, piece);
      }
    }
  };

  issue(0, 0);
  uint32_t half = 0;
  for (uint32_t tx0 = 0; tx0 < Wt; tx0 += group) {
    const uint32_t count = min_u32(group, Wt - tx0);
    if (tx0 + group < Wt) {
      issue(tx0 + group, half ^ 1U);
    }
    noc_async_read_barrier_with_trid(1U + half);
    // L0 data cache is not NoC-coherent: invalidate after the barrier, disable before polling L1.
    set_l1_data_cache<true>();
    invalidate_l1_cache();
    for (uint32_t t = 0; t < count; ++t) {
      const uint32_t tx = tx0 + t;
#pragma GCC unroll 1
      for (uint32_t f = 0; f < 2U; ++f) {
        const uint32_t x0 = 32U * tx + 16U * f;
        if (x0 >= W) {
          break;
        }
        const uint32_t valid = min_u32(16U, W - x0);
        const uint32_t t0 = x0 + lpx;
        // first = x[x0 + 2k] -> stream t0 & 1 at (t0 >> 1) + k; second = x[x0 + 2k + 1].
        const bool even_first = (t0 & 1U) == 0;
        const uint32_t first_base =
            even_first ? even_base + 4U * (t0 >> 1) : odd_base + 4U * (t0 >> 1);
        const uint32_t second_base =
            even_first ? odd_base + 4U * (t0 >> 1) : even_base + 4U * ((t0 + 1U) >> 1);
        const uint32_t src_base = staging + half * half_bytes + t * tile_bytes + f * piece;
        if (valid == 16U) {
#pragma GCC unroll 1
          for (uint32_t r = 0; r < nr; ++r) {
            split16(src_base + r * cfg::kStripBytes, first_base + r * row_bytes,
                    second_base + r * row_bytes);
          }
        } else {
          for (uint32_t r = 0; r < nr; ++r) {
            const auto *src = reinterpret_cast<const uint32_t *>(src_base + r * cfg::kStripBytes);
            auto *even = reinterpret_cast<uint32_t *>(even_base + r * row_bytes);
            auto *odd = reinterpret_cast<uint32_t *>(odd_base + r * row_bytes);
            for (uint32_t c = 0; c < valid; ++c) {
              const uint32_t tt = t0 + c;
              ((tt & 1U) != 0 ? odd : even)[tt >> 1] = src[c];
            }
          }
        }
      }
    }
    set_l1_data_cache<false>();
    half ^= 1U;
  }
  noc_async_read_set_trid(0);
  extend_rows_x<Boundary>(even_base, odd_base, row_bytes, nr);
}

// y extension row for a non-sample operation; its source strip rows are read into `scratch`
// (unused during pass 1).
template <BoundaryMode Boundary, typename ImAccessor>
void extend_strip_row(const ImAccessor &im, const uint32_t column0, const uint32_t H,
                      const ext::ExtendedIndexI32 &e, const uint32_t dst, const uint32_t scratch) {
  volatile uint32_t *out = reinterpret_cast<volatile uint32_t *>(dst);
  if constexpr (Boundary == BoundaryMode::kSmooth) {
    // edge + distance * (edge - neighbour), the difference row coming from pass 0 (rows H, H + 1).
    const uint32_t y = e.source_index;
    const uint32_t d = e.source_index < e.auxiliary_index ? H : H + 1U;
    noc_async_read(im.get_noc_addr(column0 + (y & 1U), (y >> 1) * cfg::kStripBytes), scratch,
                   cfg::kStripBytes);
    noc_async_read(im.get_noc_addr(column0 + (d & 1U), (d >> 1) * cfg::kStripBytes),
                   scratch + cfg::kStripBytes, cfg::kStripBytes);
    noc_async_read_barrier();
    const volatile uint32_t *src = reinterpret_cast<const volatile uint32_t *>(scratch);
    const float distance = static_cast<float>(e.distance);
    for (uint32_t j = 0; j < cfg::kStrip; ++j) {
      out[j] = as_bits(as_float(src[j]) + distance * as_float(src[cfg::kStrip + j]));
    }
    return;
  }
  if (e.operation == ext::ExtensionOperation::kZero) {
    for (uint32_t j = 0; j < cfg::kStrip; ++j) {
      out[j] = 0;
    }
    return;
  }
  uint32_t rows[4];
  uint32_t n = 0;
  ext::visit_extended_source_indices_i32<Boundary>(e, H, [&](const uint32_t y) {
    for (uint32_t k = 0; k < n; ++k) {
      if (rows[k] == y) {
        return;
      }
    }
    rows[n] = y;
    noc_async_read(im.get_noc_addr(column0 + (y & 1U), (y >> 1) * cfg::kStripBytes),
                   scratch + n * cfg::kStripBytes, cfg::kStripBytes);
    ++n;
  });
  noc_async_read_barrier();
  const volatile uint32_t *src = reinterpret_cast<const volatile uint32_t *>(scratch);
  for (uint32_t j = 0; j < cfg::kStrip; ++j) {
    const auto read = [&](const uint32_t y) {
      uint32_t k = 0;
      while (k + 1U < n && rows[k] != y) {
        ++k;
      }
      return as_float(src[k * cfg::kStrip + j]);
    };
    out[j] = as_bits(ext::evaluate_extended_index_i32<Boundary>(e, H, read));
  }
}

// Forward pass 1: split rows of one 16-column strip of an x plane. Strip s of plane p is stored as
// two column pages (row parity), each a run of 64 B strip rows.
template <BoundaryMode Boundary, typename ImAccessor>
ALWI void forward_strip(const ImAccessor &im, const uint32_t frames, const uint32_t unit,
                        const uint32_t scratch, const uint32_t im_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t lpy = geom(cfg::kLeftPadY);
  const uint32_t S = geom(cfg::kStrips);
  const uint32_t nyc = geom(cfg::kVerticalChunks);
  const uint32_t p = unit / (S * nyc);
  const uint32_t rem = unit - p * S * nyc;
  const uint32_t s = rem / nyc;
  const uint32_t yc = rem - s * nyc;
  const uint32_t column0 = im_base + (p * S + s) * 2U;
#pragma GCC unroll 1
  for (uint32_t parity = 0; parity < 2U; ++parity) {
    const uint32_t begin = vword(yc, parity == 0 ? cfg::kInitBegin0 : cfg::kInitBegin1);
    const uint32_t length = vword(yc, parity == 0 ? cfg::kInitLength0 : cfg::kInitLength1);
    const uint32_t datum = vword(yc, parity == 0 ? cfg::kInitDatum0 : cfg::kInitDatum1);
    const uint32_t end = begin + length;
    // Row y = 2i + parity - lpy is interior for i in [lo, hi).
    const uint32_t lo = max_u32(begin, (lpy + 1U - parity) / 2U);
    const uint32_t hi = min_u32(end, (lpy + H + 1U - parity) / 2U);
    const uint32_t dst0 = frames + 4U * datum - begin * cfg::kStripBytes;
    if (lo < hi) {
      const uint32_t y = 2U * lo + parity - lpy;
      noc_async_read(im.get_noc_addr(column0 + (y & 1U), (y >> 1) * cfg::kStripBytes),
                     dst0 + lo * cfg::kStripBytes, (hi - lo) * cfg::kStripBytes);
    }
    for (uint32_t i = begin; i < end; ++i) {
      if (i >= lo && i < hi) {
        i = hi - 1U;
        continue;
      }
      const int32_t yl = static_cast<int32_t>(2U * i + parity) - static_cast<int32_t>(lpy);
      uint32_t y = 0;
      if constexpr (Boundary == BoundaryMode::kSymmetric) {
        y = reflect(yl, H);
      } else {
        const ext::ExtendedIndexI32 e = ext::make_extended_index_i32<Boundary>(yl, H);
        if (e.operation != ext::ExtensionOperation::kSample) {
          extend_strip_row<Boundary>(im, column0, H, e, dst0 + i * cfg::kStripBytes, scratch);
          continue;
        }
        y = e.source_index;
      }
      noc_async_read(im.get_noc_addr(column0 + (y & 1U), (y >> 1) * cfg::kStripBytes),
                     dst0 + i * cfg::kStripBytes, cfg::kStripBytes);
    }
  }
  noc_async_read_barrier();
}

// Inverse pass 0: strip s of the approximation/detail bands as 16-row face pieces.
template <typename BandAccessor>
ALWI void read_band_strip(const BandAccessor &band, const uint32_t dst0, const uint32_t s,
                          const uint32_t begin, const uint32_t length, const uint32_t page_base) {
  const uint32_t ctx = geom(cfg::kBandTilesPerRow);
  const uint32_t end = begin + length;
  uint32_t i = begin;
  while (i < end) {
    const uint32_t q = i % 16U;
    const uint32_t n = min_u32(16U - q, end - i);
    const uint32_t page = page_base + (i / 32U) * ctx + (s >> 1);
    const uint32_t offset =
        (2U * ((i % 32U) / 16U) + (s & 1U)) * cfg::kFaceBytes + q * cfg::kStripBytes;
    noc_async_read(band.get_noc_addr(page, offset), dst0 + (i - begin) * cfg::kStripBytes,
                   n * cfg::kStripBytes);
    i += n;
  }
}

// Inverse pass 1: rows of the approximation/detail x planes from the column-blocked intermediate.
template <typename ImAccessor>
ALWI void inverse_rows(const ImAccessor &im, const uint32_t frames, const uint32_t chunk,
                       const uint32_t im_base) {
  const uint32_t H = geom(cfg::kHeight);
  const uint32_t R = geom(cfg::kRowsPerChunk);
  const uint32_t pitch = geom(cfg::kRowPitch);
  const uint32_t y0 = chunk * R;
  const uint32_t nr = min_u32(R, H - y0);
  const uint32_t cbw = geom(cfg::kImColBlock);
  const uint32_t rb = geom(cfg::kImRowBlock);
  const uint32_t ncb = (geom(cfg::kStrips) + cbw - 1U) / cbw;
  const uint32_t nrb = cfg::im_row_block_stride(H, rb);
#pragma GCC unroll 1
  for (uint32_t plane = 0; plane < 2U; ++plane) {
    const uint32_t begin = hword(plane == 0 ? cfg::kInitBegin0 : cfg::kInitBegin1);
    const uint32_t length = hword(plane == 0 ? cfg::kInitLength0 : cfg::kInitLength1);
    const uint32_t datum = hword(plane == 0 ? cfg::kInitDatum0 : cfg::kInitDatum1);
    // Whole 64 B runs: the planner keeps datum and begin congruent mod 16, and the extra edge
    // coefficients land in guard or stale positions outside every cone.
    const uint32_t begin16 = begin & ~15U;
    const uint32_t dst0 = frames + 4U * (datum - (begin - begin16));
    // Column-blocked pages: one run per column block and row.
    const uint32_t s0 = begin16 / cfg::kStrip;
    const uint32_t s1 = (begin + length + 15U) / cfg::kStrip;
    const uint32_t row_bytes = cbw * cfg::kStripBytes;
#pragma GCC unroll 1
    for (uint32_t cb = s0 / cbw; cb * cbw < s1; ++cb) {
      const uint32_t sa = max_u32(s0, cb * cbw);
      const uint32_t bytes = (min_u32(s1, (cb + 1U) * cbw) - sa) * cfg::kStripBytes;
      const uint32_t col = (sa - cb * cbw) * cfg::kStripBytes;
      const uint32_t dst = dst0 + (sa - s0) * cfg::kStripBytes;
      const uint32_t page0 = im_base + (plane * ncb + cb) * nrb;
#pragma GCC unroll 1
      for (uint32_t r = 0; r < nr; ++r) {
        const uint32_t y = y0 + r;
        noc_async_read(im.get_noc_addr(page0 + y / rb, (y % rb) * row_bytes + col),
                       dst + 4U * r * pitch, bytes);
      }
    }
  }
  noc_async_read_barrier();
}

// Device-wide barrier between passes: each writer bumps the coordinator's arrive semaphore once
// its pass-0 writes are acked, then the coordinator raises every core's go semaphore. Both
// semaphores are left at zero for the next launch.
ALWI void phase_barrier(const uint32_t sem_arrive_id, const uint32_t sem_go_id,
                        const uint32_t scratch) {
  auto *go = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(sem_go_id));
  if (get_arg_val<uint32_t>(cfg::kArgIsCoordinator) != 0) {
    const uint32_t cores = get_arg_val<uint32_t>(cfg::kArgCoreCount);
    auto *arrive = reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(sem_arrive_id));
    noc_semaphore_wait(arrive, cores);
    noc_semaphore_set(arrive, 0);
    // One atomic increment per core; each core consumes and clears its own.
    for (uint32_t k = 0; k < cores; ++k) {
      const uint32_t packed = get_arg_val<uint32_t>(cfg::kArgCoreList + k);
      noc_semaphore_inc(get_noc_addr(packed & 0xFFFFU, packed >> 16,
                                     static_cast<uint32_t>(get_semaphore(sem_go_id))),
                        1);
    }
    noc_async_atomic_barrier();
  }
  noc_semaphore_wait(go, 1);
  noc_semaphore_set(go, 0);
}

} // namespace

void kernel_main() {
  constexpr uint32_t cb_ready = get_compile_time_arg_val(0);
  constexpr uint32_t cb_free = get_compile_time_arg_val(1);
  constexpr uint32_t cb_frames = get_compile_time_arg_val(2);
  constexpr uint32_t cb_staging = get_compile_time_arg_val(3);
  constexpr uint32_t staging_bytes = get_compile_time_arg_val(4);
  constexpr bool inverse = get_compile_time_arg_val(5) != 0;
  constexpr uint32_t sem_arrive_id = get_compile_time_arg_val(6);
  constexpr uint32_t sem_go_id = get_compile_time_arg_val(7);
  constexpr auto in0_args = TensorAccessorArgs<8>();
  constexpr auto in1_args = TensorAccessorArgs<in0_args.next_compile_time_args_offset()>();
  constexpr auto in2_args = TensorAccessorArgs<in1_args.next_compile_time_args_offset()>();
  constexpr auto in3_args = TensorAccessorArgs<in2_args.next_compile_time_args_offset()>();
  constexpr auto im_args = TensorAccessorArgs<in3_args.next_compile_time_args_offset()>();
  constexpr uint32_t im_page_bytes =
      get_compile_time_arg_val(im_args.next_compile_time_args_offset());
  constexpr auto boundary = static_cast<BoundaryMode>(
      get_compile_time_arg_val(im_args.next_compile_time_args_offset() + 1));

  const uint32_t phase0_begin = get_arg_val<uint32_t>(cfg::kArgPhase0Begin);
  const uint32_t phase0_count = get_arg_val<uint32_t>(cfg::kArgPhase0Count);
  const uint32_t phase1_begin = get_arg_val<uint32_t>(cfg::kArgPhase1Begin);
  const uint32_t phase1_count = get_arg_val<uint32_t>(cfg::kArgPhase1Count);
  const uint32_t sets = get_arg_val<uint32_t>(cfg::kArgSets);
  const uint32_t set_bytes = get_arg_val<uint32_t>(cfg::kArgSetBytes);

  const auto in0 =
      TensorAccessor(in0_args, get_arg_val<uint32_t>(cfg::kArgInput0), cfg::kTileBytes);
  const auto in1 =
      TensorAccessor(in1_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 1), cfg::kTileBytes);
  const auto in2 =
      TensorAccessor(in2_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 2), cfg::kTileBytes);
  const auto in3 =
      TensorAccessor(in3_args, get_arg_val<uint32_t>(cfg::kArgInput0 + 3), cfg::kTileBytes);
  const auto im =
      TensorAccessor(im_args, get_arg_val<uint32_t>(cfg::kArgIntermediate), im_page_bytes);

  CircularBuffer ready(cb_ready);
  CircularBuffer free_buffer(cb_free);
  const uint32_t frames_base = CircularBuffer(cb_frames).get_write_ptr();
  const uint32_t staging = CircularBuffer(cb_staging).get_write_ptr();
  const uint32_t total = phase0_count + phase1_count;

  for (uint32_t local = 0; local < total; ++local) {
    if (local == phase0_count) {
      phase_barrier(sem_arrive_id, sem_go_id, staging);
    }
    if (local >= sets) {
      free_buffer.wait_front(1);
      free_buffer.pop_front(1);
    }
    const uint32_t frames = frames_base + (sets > 1 ? (local & 1U) * set_bytes : 0U);
    if (local < phase0_count) {
      uint32_t item = phase0_begin + local * geom(cfg::kItemStride0);
      const uint32_t image = take_image(item, geom(cfg::kItemsPerImage0));
      if constexpr (inverse) {
        const uint32_t S = geom(cfg::kStrips);
        const uint32_t nyc = geom(cfg::kVerticalChunks);
        const uint32_t p = item / (S * nyc);
        const uint32_t rem = item - p * S * nyc;
        const uint32_t s = rem / nyc;
        const uint32_t yc = rem - s * nyc;
        const uint32_t ab = vword(yc, cfg::kInitBegin0);
        const uint32_t db = vword(yc, cfg::kInitBegin1);
        const uint32_t band_base = image * geom(cfg::kBandPages);
        const uint32_t a_dst = frames + 4U * vword(yc, cfg::kInitDatum0);
        const uint32_t d_dst = frames + 4U * vword(yc, cfg::kInitDatum1);
        const uint32_t al = vword(yc, cfg::kInitLength0);
        const uint32_t dl = vword(yc, cfg::kInitLength1);
        // Each band has its own accessor (L1 or DRAM), so the plane selects the call.
        if (p == 0) {
          read_band_strip(in0, a_dst, s, ab, al, band_base);
          read_band_strip(in2, d_dst, s, db, dl, band_base);
        } else {
          read_band_strip(in1, a_dst, s, ab, al, band_base);
          read_band_strip(in3, d_dst, s, db, dl, band_base);
        }
        noc_async_read_barrier();
      } else {
        forward_rows<boundary>(in0, frames, staging, staging_bytes, item,
                               image * geom(cfg::kImagePages));
      }
    } else {
      uint32_t item = phase1_begin + (local - phase0_count) * geom(cfg::kItemStride1);
      const uint32_t image = take_image(item, geom(cfg::kItemsPerImage1));
      const uint32_t im_base = image * geom(cfg::kImPagesPerImage);
      if constexpr (inverse) {
        inverse_rows(im, frames, item, im_base);
      } else {
        forward_strip<boundary>(im, frames, item, staging, im_base);
      }
    }
    ready.reserve_back(1);
    ready.push_back(1);
  }
  // Every core must join the barrier, which also clears its go semaphore for the next launch.
  if (phase1_count == 0) {
    phase_barrier(sem_arrive_id, sem_go_id, staging);
  }
}
