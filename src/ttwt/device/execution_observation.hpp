// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace ttwt::detail {
// Core and program counts of the last workload built on this thread; read by benchmarks.
struct ExecutionObservation {
  uint32_t cores = 0;
  uint32_t programs = 0;
};
inline thread_local ExecutionObservation execution_observation;
} // namespace ttwt::detail
