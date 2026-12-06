// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host/kernel protocol of the flat-frame 2D path (Blackhole). See planner/flat_plan_2d.hpp.

#pragma once

#include <cstdint>

namespace ttwt::operations::wavelet::flat2d_config {

// Datums per vertical-pass sample: one FP32 tile face row, so a face is 16 consecutive samples.
constexpr uint32_t kStrip = 16;
constexpr uint32_t kStripBytes = kStrip * sizeof(float);
constexpr uint32_t kFaceBytes = 16 * kStripBytes;
constexpr uint32_t kTileBytes = 4 * kFaceBytes;

// Common runtime args shared by the 2D reader and writer.
constexpr uint32_t kHeight = 0;            // original rows H
constexpr uint32_t kWidth = 1;             // original columns W
constexpr uint32_t kImageTilesPerRow = 2;  // tiles per row of the [H, W] tensor
constexpr uint32_t kBandTilesPerRow = 3;   // tiles per row of each [cy, cx] band tensor
constexpr uint32_t kRowsPerChunk = 4;      // R: rows per horizontal-pass chunk (divides 16)
constexpr uint32_t kRowPitch = 5;          // datums between stacked rows (horizontal pass)
constexpr uint32_t kLeftPadX = 6;
constexpr uint32_t kLeftPadY = 7;
constexpr uint32_t kStrips = 8;            // S: 16-column strips of the x coefficient planes
constexpr uint32_t kVerticalChunks = 9;    // y chunks per strip
constexpr uint32_t kRowCount = 10;         // rows of the horizontal pass (H)
constexpr uint32_t kParityRows = 11;       // forward intermediate rows per parity = ceil(H / 2)
constexpr uint32_t kItemStride0 = 12;      // pass-0 item stride: core k runs items k, k + stride, ...
constexpr uint32_t kItemStride1 = 13;      // pass-1 item stride
constexpr uint32_t kImColBlock = 14;       // inverse intermediate: strips per column block
constexpr uint32_t kImRowBlock = 15;       // inverse intermediate: rows per page
// Batched images ([B, 1, H, W] and [B, 1, cy, cx] tile tensors): pass items of image b follow
// those of image b - 1, and every tensor page index is offset by b times the per-image count.
constexpr uint32_t kItemsPerImage0 = 16;   // pass-0 items of one image
constexpr uint32_t kItemsPerImage1 = 17;   // pass-1 items of one image
constexpr uint32_t kImagePages = 18;       // tiles of one image
constexpr uint32_t kBandPages = 19;        // tiles of one image in each band tensor
constexpr uint32_t kImPagesPerImage = 20;  // intermediate pages of one image
constexpr uint32_t kGeometryWords = 21;
constexpr uint32_t kChunkWords = 16;
constexpr uint32_t kHorizontalWords = kGeometryWords;                  // one axis chunk
constexpr uint32_t kVerticalWords = kHorizontalWords + kChunkWords;    // kVerticalChunks chunks

// Axis chunk words (same indices as the 1D flat protocol).
constexpr uint32_t kInitBegin0 = 0;
constexpr uint32_t kInitLength0 = 1;
constexpr uint32_t kInitDatum0 = 2;
constexpr uint32_t kInitBegin1 = 3;
constexpr uint32_t kInitLength1 = 4;
constexpr uint32_t kInitDatum1 = 5;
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

// Inverse intermediate: page stride between column blocks, in row-block pages. Kept odd so that
// one image row's pages (one per column block) cycle through all DRAM banks; an even stride such
// as H / 32 = 256 at H = 8192 puts every column block of a row in the same bank, 1 MiB apart.
constexpr uint32_t im_row_block_stride(const uint32_t height, const uint32_t row_block) {
  return ((height + row_block - 1U) / row_block) | 1U;
}

// Per-core runtime args of the reader and writer.
constexpr uint32_t kArgInput0 = 0;  // forward: image; inverse: LL, LH, HL, HH at 0..3
constexpr uint32_t kArgIntermediate = 4;
constexpr uint32_t kArgPhase0Begin = 5;
constexpr uint32_t kArgPhase0Count = 6;
constexpr uint32_t kArgPhase1Begin = 7;
constexpr uint32_t kArgPhase1Count = 8;
constexpr uint32_t kArgSets = 9;
constexpr uint32_t kArgSetBytes = 10;
constexpr uint32_t kArgCoordinatorX = 11;
constexpr uint32_t kArgCoordinatorY = 12;
constexpr uint32_t kArgCoreCount = 13;
constexpr uint32_t kArgIsCoordinator = 14;
constexpr uint32_t kArgCoreList = 15;  // coordinator reader only: packed x | y << 16 per core
// The writer's output args reuse kArgInput0..3 for its four outputs (forward bands / inverse image).

} // namespace ttwt::operations::wavelet::flat2d_config
