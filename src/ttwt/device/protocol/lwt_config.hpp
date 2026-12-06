// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../../common/storage_contract.hpp"

namespace ttwt::operations::wavelet::device_protocol {

constexpr uint32_t kStepCoeffCapacity = 17;
constexpr uint32_t kStickBytes = kStickPageBytes;
constexpr uint32_t kLwtCacheStickCount = 4;

constexpr uint32_t kLwtChunkConfigWordCount = 16;
constexpr uint32_t kLwtChunkConfigPageBytes = kLwtChunkConfigWordCount * sizeof(uint32_t);

} // namespace ttwt::operations::wavelet::device_protocol
