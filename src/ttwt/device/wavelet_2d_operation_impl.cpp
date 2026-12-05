// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttwt/device/wavelet_2d_operation_impl.hpp"
#include "ttwt/device/execution_observation.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tt-logger/tt-logger.hpp"
#include "tt-metalium/buffer.hpp"
#include "tt-metalium/circular_buffer_constants.h"
#include "tt-metalium/core_coord.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/math.hpp"
#include "tt-metalium/program_descriptors.hpp"
#include "tt-metalium/shape.hpp"
#include "tt-metalium/tensor_accessor_args.hpp"
#include "tt-metalium/tile.hpp"
#include "tt-metalium/workload_descriptor.hpp"
#include "ttwt/common/wavelet_host.hpp"
#include "ttwt/device/wavelet_program_utils.hpp"
#include "ttwt/device/wavelet_tensor_validation.hpp"
#include "ttwt/generated/wavelet_schemes/scheme_dispatch.hpp"
#include "ttwt/device/protocol/flat2d_config.hpp"
#include "ttwt/planner/flat_plan_2d.hpp"
#include "ttwt/planner/inverse_plan_2d.hpp"
#include "ttwt/planner/plan_2d.hpp"
#include "ttwt/planner/policy.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttwt/runtime_resources.hpp"

namespace ttwt::prim {

using namespace operations::wavelet;
using wavelet_program_utils::add_runtime_resource_include_path;
using wavelet_program_utils::checked_u32;
using wavelet_program_utils::core_range_set;
using wavelet_program_utils::CoreChunkWork;
using wavelet_tensor_validation::validate_input_memory_config;
using wavelet_tensor_validation::validate_output_memory_config;

namespace {

constexpr tt::DataFormat kDataFormat = tt::DataFormat::Float32;
constexpr uint32_t kTileBytes = device_protocol::kLwt2DFullTileBytes;
constexpr uint32_t kSource0Cb = tt::CBIndex::c_0;
constexpr uint32_t kSource1Cb = tt::CBIndex::c_1;
constexpr uint32_t kBaseCb = tt::CBIndex::c_2;
constexpr uint32_t kSyncCb = tt::CBIndex::c_3;
constexpr uint32_t kReaderChunkConfigCb = tt::CBIndex::c_4;
constexpr uint32_t kWriterBandConfigCb = tt::CBIndex::c_7;
constexpr uint32_t kNocScratchCb = tt::CBIndex::c_8;
constexpr uint32_t kRouteZeroCb = tt::CBIndex::c_9;
constexpr uint32_t kOutputCb = tt::CBIndex::c_16;
constexpr uint32_t kTileBuffering = 2;
constexpr uint32_t kConfigNocAlignmentBytes = 64;

constexpr const char *kReaderKernel = "dataflow/lwt_2d_reader.cpp";
constexpr const char *kComputeKernel = "compute/lwt_2d_compute.cpp";
constexpr const char *kWriterKernel = "dataflow/lwt_2d_writer.cpp";

[[nodiscard]] constexpr uint32_t split_scratch_tile_count(const BoundaryMode boundary_mode,
                                                          const bool inverse) {
  return !inverse && boundary_mode == BoundaryMode::kSymmetric
             ? device_protocol::kLwt2DSymmetricSplitScratchTileCount
             : device_protocol::kLwt2DSplitScratchTileCount;
}

struct WorkingBuffers2D {
  std::array<uint32_t, device_protocol::kLwt2DPlaneCount> plane_tile_counts{};
  std::array<tt::tt_metal::Buffer *, device_protocol::kLwt2DBandCount> outputs{};
  std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> chunk_config;
  std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> route_config;
  std::shared_ptr<tt::tt_metal::distributed::MeshBuffer> band_config;
  std::vector<tt::tt_metal::CoreCoord> cores;
};

struct Logical2DShape {
  uint32_t batch_count{1};
  uint32_t height{0};
  uint32_t width{0};
  bool rank_four{false};
};

[[nodiscard]] Logical2DShape logical_2d_shape(const ttnn::Tensor &tensor, const char *tensor_name) {
  const auto &shape = tensor.logical_shape();
  if (shape.rank() == 2) {
    return Logical2DShape{
        .batch_count = 1,
        .height = checked_u32(shape[0], tensor_name),
        .width = checked_u32(shape[1], tensor_name),
        .rank_four = false,
    };
  }
  TT_FATAL(shape.rank() == 4, "{} must have shape [H,W] or [B,1,H,W], got rank {}", tensor_name,
           shape.rank());
  TT_FATAL(shape[0] > 0, "{} batch dimension must be positive", tensor_name);
  TT_FATAL(shape[1] == 1, "{} requires C == 1, got {}", tensor_name, shape[1]);
  return Logical2DShape{
      .batch_count = checked_u32(shape[0], "2D wavelet batch count"),
      .height = checked_u32(shape[2], tensor_name),
      .width = checked_u32(shape[3], tensor_name),
      .rank_four = true,
  };
}

[[nodiscard]] uint32_t tile_pages_per_batch_item(const ttnn::Tensor &tensor,
                                                 const uint32_t batch_count,
                                                 const char *tensor_name) {
  TT_FATAL(batch_count > 0, "{} batch count must be positive", tensor_name);
  const uint64_t physical_elements = tensor.physical_volume();
  TT_FATAL(physical_elements % batch_count == 0,
           "{} physical volume is not divisible by its batch count", tensor_name);
  const uint64_t elements_per_batch = physical_elements / batch_count;
  TT_FATAL(elements_per_batch % (kTileHeight2D * kTileWidth2D) == 0,
           "{} physical batch stride is not tile aligned", tensor_name);
  return checked_u32(elements_per_batch / (kTileHeight2D * kTileWidth2D),
                     "2D wavelet tiles per batch item");
}

[[nodiscard]] uint32_t noc_scratch_tile_count(const BoundaryMode boundary_mode, const bool inverse,
                                              const size_t route_count) {
  TT_FATAL(route_count <= std::numeric_limits<size_t>::max() /
                              (2 * device_protocol::kLwt2DRouteConfigPageBytes),
           "2D route-config scratch size overflows size_t");
  const size_t route_config_bytes = route_count * device_protocol::kLwt2DRouteConfigPageBytes;
  const size_t route_config_tile_count =
      tt::div_up(2 * route_config_bytes, static_cast<size_t>(kTileBytes));
  const size_t tile_count =
      std::max(static_cast<size_t>(split_scratch_tile_count(boundary_mode, inverse)),
               route_config_tile_count);
  TT_FATAL(tile_count <= device_protocol::kLwt2DSplitScratchTileCount,
           "2D route descriptors require {} scratch tiles, exceeding the {}-tile accounted "
           "split-scratch budget",
           tile_count, device_protocol::kLwt2DSplitScratchTileCount);
  return checked_u32(tile_count, "2D NoC scratch tile count");
}

void add_cb(tt::tt_metal::ProgramDescriptor &descriptor, const tt::tt_metal::CoreRangeSet &cores,
            const uint32_t cb, const uint32_t pages, const uint32_t page_bytes, const bool tile) {
  descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
      .total_size = pages * page_bytes,
      .core_ranges = cores,
      .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
          .buffer_index = static_cast<uint8_t>(cb),
          .data_format = kDataFormat,
          .page_size = page_bytes,
          .tile = tile ? std::optional{tt::tt_metal::TileDescriptor{32, 32, false}} : std::nullopt,
      }}},
  });
}

[[nodiscard]] uint32_t route_tile_count(const Lwt2DRoutePlan &route) {
  if (route.output.empty()) {
    return 0;
  }
  const size_t height =
      plan_2d_detail::aligned_interval_span(route.output.y, kTileHeight2D, "2D route tile height");
  const size_t width =
      plan_2d_detail::aligned_interval_span(route.output.x, kTileWidth2D, "2D route tile width");
  return checked_u32((height / kTileHeight2D) * (width / kTileWidth2D), "2D route tile count");
}

template <typename Plan>
[[nodiscard]] std::vector<uint32_t> build_plane_args(const WorkingBuffers2D &buffers,
                                                     const Plan &plan) {
  std::vector<uint32_t> args(2 * device_protocol::kLwt2DPlaneCount, 0);
  uint32_t plane_offset = 0;
  for (size_t slot = 0; slot < buffers.plane_tile_counts.size(); ++slot) {
    args[slot] = plane_offset;
    args[device_protocol::kLwt2DPlaneCount + slot] =
        plan.allocated_plane_widths_elements[slot] / kTileWidth2D;
    TT_FATAL(buffers.plane_tile_counts[slot] <=
                 (std::numeric_limits<uint32_t>::max() - plane_offset) / kTileBytes,
             "2D workspace plane offsets overflow uint32_t");
    plane_offset += buffers.plane_tile_counts[slot] * kTileBytes;
  }
  return args;
}

[[nodiscard]] tt::tt_metal::KernelDescriptor::RTArgList
reader_args(const tt::tt_metal::Buffer &input, const Lwt2DExecutionPlan &plan,
            const WorkingBuffers2D &buffers, const CoreChunkWork &work,
            const uint32_t chunks_per_sample, const uint32_t input_tiles_per_sample) {
  tt::tt_metal::KernelDescriptor::RTArgList args;
  args.push_back(const_cast<tt::tt_metal::Buffer *>(&input));
  args.append({
      checked_u32(plan.input_height, "2D input height"),
      checked_u32(plan.input_width, "2D input width"),
      checked_u32(plan.tiling.input.storage.width / kTileWidth2D, "2D input tile columns"),
      plan.y_plan.preprocess_layout.pad_config.left,
      plan.x_plan.preprocess_layout.pad_config.left,
  });
  args.append(build_plane_args(buffers, plan));
  args.push_back(static_cast<uint32_t>(buffers.chunk_config->get_backing_buffer()->address()));
  args.push_back(static_cast<uint32_t>(buffers.route_config->get_backing_buffer()->address()));
  args.push_back(work.chunk_begin);
  args.push_back(work.chunk_count);
  args.push_back(checked_u32(plan.chunks.front().routes.size(), "2D route count"));
  args.push_back(chunks_per_sample);
  args.push_back(input_tiles_per_sample);
  return args;
}

[[nodiscard]] tt::tt_metal::KernelDescriptor::RTArgList
writer_args(const Lwt2DExecutionPlan &plan, const WorkingBuffers2D &buffers,
            const CoreChunkWork &work, const uint32_t chunks_per_sample,
            const uint32_t output_tiles_per_sample) {
  tt::tt_metal::KernelDescriptor::RTArgList args;
  args.append(build_plane_args(buffers, plan));
  args.push_back(static_cast<uint32_t>(buffers.route_config->get_backing_buffer()->address()));
  args.push_back(static_cast<uint32_t>(buffers.band_config->get_backing_buffer()->address()));
  for (auto *output : buffers.outputs) {
    args.push_back(output);
  }
  args.push_back(
      checked_u32(plan.tiling.band.storage.width / kTileWidth2D, "2D band tile columns"));
  args.push_back(work.chunk_begin);
  args.push_back(work.chunk_count);
  args.push_back(checked_u32(plan.chunks.front().routes.size(), "2D route count"));
  args.push_back(chunks_per_sample);
  args.push_back(output_tiles_per_sample);
  return args;
}

[[nodiscard]] uint32_t encoded_i32(const int64_t value, const char *label) {
  TT_FATAL(value >= std::numeric_limits<int32_t>::min() &&
               value <= std::numeric_limits<int32_t>::max(),
           "{} exceeds int32_t", label);
  return static_cast<uint32_t>(static_cast<int32_t>(value));
}

[[nodiscard]] tt::tt_metal::KernelDescriptor::RTArgList inverse_reader_args(
    const std::array<const tt::tt_metal::Buffer *, device_protocol::kLwt2DBandCount> &bands,
    const Ilwt2DExecutionPlan &plan, const WorkingBuffers2D &buffers, const CoreChunkWork &work,
    const uint32_t chunks_per_sample, const uint32_t input_tiles_per_sample) {
  const auto &y_forward = plan.y_plan.forward_trace;
  const auto &x_forward = plan.x_plan.forward_trace;
  const int64_t y_canonical_start =
      static_cast<int64_t>(y_forward.preprocess_layout.pad_config.left + 1) / 2;
  const int64_t x_canonical_start =
      static_cast<int64_t>(x_forward.preprocess_layout.pad_config.left + 1) / 2;
  tt::tt_metal::KernelDescriptor::RTArgList args;
  for (const auto *band : bands) {
    args.push_back(const_cast<tt::tt_metal::Buffer *>(band));
  }
  args.push_back(checked_u32(plan.band_height, "2D ILWT band height"));
  args.push_back(checked_u32(plan.band_width, "2D ILWT band width"));
  args.push_back(
      checked_u32(plan.tiling.band.storage.width / kTileWidth2D, "2D ILWT band tile columns"));
  args.push_back(
      encoded_i32(y_canonical_start - y_forward.final_even_shift, "2D ILWT y-even offset"));
  args.push_back(
      encoded_i32(y_canonical_start - y_forward.final_odd_shift, "2D ILWT y-odd offset"));
  args.push_back(
      encoded_i32(x_canonical_start - x_forward.final_even_shift, "2D ILWT x-even offset"));
  args.push_back(
      encoded_i32(x_canonical_start - x_forward.final_odd_shift, "2D ILWT x-odd offset"));
  args.append(build_plane_args(buffers, plan));
  args.push_back(static_cast<uint32_t>(buffers.chunk_config->get_backing_buffer()->address()));
  args.push_back(static_cast<uint32_t>(buffers.route_config->get_backing_buffer()->address()));
  args.push_back(work.chunk_begin);
  args.push_back(work.chunk_count);
  args.push_back(checked_u32(plan.chunks.front().routes.size(), "2D ILWT route count"));
  args.push_back(chunks_per_sample);
  args.push_back(input_tiles_per_sample);
  return args;
}

[[nodiscard]] tt::tt_metal::KernelDescriptor::RTArgList
inverse_writer_args(const Ilwt2DExecutionPlan &plan, const WorkingBuffers2D &buffers,
                    const CoreChunkWork &work, const uint32_t chunks_per_sample,
                    const uint32_t output_tiles_per_sample) {
  tt::tt_metal::KernelDescriptor::RTArgList args;
  args.append(build_plane_args(buffers, plan));
  args.push_back(static_cast<uint32_t>(buffers.route_config->get_backing_buffer()->address()));
  args.push_back(static_cast<uint32_t>(buffers.band_config->get_backing_buffer()->address()));
  args.push_back(buffers.outputs[0]);
  args.push_back(
      checked_u32(plan.tiling.input.storage.width / kTileWidth2D, "2D ILWT output tile columns"));
  args.push_back(work.chunk_begin);
  args.push_back(work.chunk_count);
  args.push_back(checked_u32(plan.chunks.front().routes.size(), "2D ILWT route count"));
  args.push_back(plan.y_plan.forward_trace.preprocess_layout.pad_config.left);
  args.push_back(plan.x_plan.forward_trace.preprocess_layout.pad_config.left);
  args.push_back(chunks_per_sample);
  args.push_back(output_tiles_per_sample);
  return args;
}

template <typename Plan>
[[nodiscard]] std::vector<uint32_t> compute_args(const Plan &plan, const CoreChunkWork &work) {
  const size_t route_count = plan.chunks.front().routes.size();
  const size_t packed_words_per_chunk = tt::div_up(route_count, static_cast<size_t>(4));
  std::vector<uint32_t> args;
  args.reserve(1 + static_cast<size_t>(work.chunk_count) * packed_words_per_chunk);
  args.push_back(work.chunk_count);
  for (uint32_t local_chunk = 0; local_chunk < work.chunk_count; ++local_chunk) {
    const Lwt2DChunkPlan &chunk =
        plan.chunks[(work.chunk_begin + local_chunk) % plan.chunks.size()];
    for (size_t route_begin = 0; route_begin < route_count; route_begin += 4) {
      uint32_t packed_counts = 0;
      const size_t route_end = std::min(route_begin + 4, route_count);
      for (size_t route_index = route_begin; route_index < route_end; ++route_index) {
        const uint32_t count = route_tile_count(chunk.routes[route_index]);
        TT_FATAL(count <= std::numeric_limits<uint8_t>::max(),
                 "2D route tile count {} exceeds packed uint8", count);
        packed_counts |= count << (8 * (route_index - route_begin));
      }
      args.push_back(packed_counts);
    }
  }
  return args;
}

[[nodiscard]] tt::tt_metal::ProgramDescriptor create_program_descriptor(
    const tt::tt_metal::CoreRangeSet &cores,
    const std::array<const tt::tt_metal::Buffer *, device_protocol::kLwt2DBandCount> &inputs,
    const WorkingBuffers2D &buffers, const char *compute_scheme_header,
    const char *compute_scheme_type, const BoundaryMode boundary_mode, const bool inverse,
    const uint32_t scratch_tile_count) {
  tt::tt_metal::ProgramDescriptor descriptor;
  const uint32_t scratch_bytes = scratch_tile_count * kTileBytes;
  uint32_t workspace_tiles = 0;
  for (const uint32_t plane_tiles : buffers.plane_tile_counts) {
    TT_FATAL(plane_tiles <= std::numeric_limits<uint32_t>::max() - workspace_tiles,
             "2D workspace tile count overflows uint32_t");
    workspace_tiles += plane_tiles;
  }
  add_cb(descriptor, cores, kSource0Cb, kTileBuffering, kTileBytes, true);
  add_cb(descriptor, cores, kSource1Cb, kTileBuffering, kTileBytes, true);
  add_cb(descriptor, cores, kBaseCb, kTileBuffering, kTileBytes, true);
  add_cb(descriptor, cores, kOutputCb, kTileBuffering, kTileBytes, true);
  add_cb(descriptor, cores, kSyncCb, 1, kConfigNocAlignmentBytes, false);
  add_cb(descriptor, cores, kReaderChunkConfigCb, 1, device_protocol::kLwt2DChunkConfigPageBytes,
         false);
  add_cb(descriptor, cores, kWriterBandConfigCb, 1, device_protocol::kLwt2DBandConfigPageBytes,
         false);
  add_cb(descriptor, cores, kNocScratchCb, scratch_tile_count, kTileBytes, true);
  add_cb(descriptor, cores, kRouteZeroCb, 1, kTileBytes, true);
  add_cb(descriptor, cores, device_protocol::kLwt2DWorkspaceCb, workspace_tiles, kTileBytes, true);
  std::vector<uint32_t> reader_compile_args = {
      kSource0Cb, kSource1Cb, kBaseCb, kSyncCb, kReaderChunkConfigCb, kNocScratchCb, kRouteZeroCb,
  };
  if (inverse) {
    for (const auto *input : inputs) {
      TT_FATAL(input != nullptr, "2D ILWT input buffer must be allocated");
      tt::tt_metal::TensorAccessorArgs(*input).append_to(reader_compile_args);
    }
  } else {
    TT_FATAL(inputs.front() != nullptr, "2D LWT input buffer must be allocated");
    tt::tt_metal::TensorAccessorArgs(*inputs.front()).append_to(reader_compile_args);
  }
  tt::tt_metal::TensorAccessorArgs(*buffers.chunk_config->get_backing_buffer())
      .append_to(reader_compile_args);
  tt::tt_metal::TensorAccessorArgs(*buffers.route_config->get_backing_buffer())
      .append_to(reader_compile_args);
  if (!inverse) {
    reader_compile_args.push_back(static_cast<uint32_t>(boundary_mode));
  }
  tt::tt_metal::KernelDescriptor::Defines reader_defines;
  if (inverse) {
    reader_defines.emplace_back("ILWT_2D", "1");
  }
  tt::tt_metal::KernelDescriptor reader_descriptor;
  reader_descriptor.kernel_source = ttwt::detail::runtime_resources::kernel_path(kReaderKernel);
  reader_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(reader_descriptor);
  reader_descriptor.core_ranges = cores;
  reader_descriptor.compile_time_args = std::move(reader_compile_args);
  reader_descriptor.defines = std::move(reader_defines);
  reader_descriptor.config = tt::tt_metal::ReaderConfigDescriptor{};

  std::vector<uint32_t> writer_compile_args = {
      kOutputCb,
      kSyncCb,
      kWriterBandConfigCb,
      kNocScratchCb,
  };
  tt::tt_metal::TensorAccessorArgs(*buffers.route_config->get_backing_buffer())
      .append_to(writer_compile_args);
  tt::tt_metal::TensorAccessorArgs(*buffers.band_config->get_backing_buffer())
      .append_to(writer_compile_args);
  tt::tt_metal::TensorAccessorArgs(*buffers.outputs.front()).append_to(writer_compile_args);
  writer_compile_args.push_back(scratch_bytes);
  tt::tt_metal::KernelDescriptor::Defines writer_defines;
  if (inverse) {
    writer_defines.emplace_back("ILWT_2D", "1");
  }
  tt::tt_metal::KernelDescriptor writer_descriptor;
  writer_descriptor.kernel_source = ttwt::detail::runtime_resources::kernel_path(kWriterKernel);
  writer_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(writer_descriptor);
  writer_descriptor.core_ranges = cores;
  writer_descriptor.compile_time_args = std::move(writer_compile_args);
  writer_descriptor.defines = std::move(writer_defines);
  writer_descriptor.config = tt::tt_metal::WriterConfigDescriptor{};

  std::vector<tt::tt_metal::UnpackToDestMode> unpack_modes(NUM_CIRCULAR_BUFFERS,
                                                           tt::tt_metal::UnpackToDestMode::Default);
  unpack_modes[kSource0Cb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  unpack_modes[kSource1Cb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  unpack_modes[kBaseCb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  tt::tt_metal::KernelDescriptor::Defines compute_defines;
  if (inverse) {
    compute_defines.emplace_back(
        "ILWT_2D_SCHEME_HEADER",
        ttwt::detail::runtime_resources::scheme_header(compute_scheme_header));
    compute_defines.emplace_back("ILWT_2D_SCHEME_TYPE", compute_scheme_type);
    compute_defines.emplace_back("ILWT_2D", "1");
  } else {
    compute_defines.emplace_back(
        "LWT_2D_SCHEME_HEADER",
        ttwt::detail::runtime_resources::scheme_header(compute_scheme_header));
    compute_defines.emplace_back("LWT_2D_SCHEME_TYPE", compute_scheme_type);
  }
  tt::tt_metal::KernelDescriptor compute_descriptor;
  compute_descriptor.kernel_source = ttwt::detail::runtime_resources::kernel_path(kComputeKernel);
  compute_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  compute_descriptor.core_ranges = cores;
  compute_descriptor.compile_time_args = {kSource0Cb, kSource1Cb, kBaseCb, kOutputCb};
  compute_descriptor.defines = std::move(compute_defines);
  add_runtime_resource_include_path(compute_descriptor);
  compute_descriptor.config = tt::tt_metal::ComputeConfigDescriptor{
      .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
      .fp32_dest_acc_en = true,
      .unpack_to_dest_mode = unpack_modes,
  };

  descriptor.kernels.push_back(std::move(reader_descriptor));
  descriptor.kernels.push_back(std::move(compute_descriptor));
  descriptor.kernels.push_back(std::move(writer_descriptor));
  return descriptor;
}

} // namespace

namespace {

constexpr uint32_t kL1SignalBudgetBytes2D = 768 * 1024;

void validate_2d_tensor(const ttnn::Tensor &tensor, const char *tensor_name) {
  wavelet_tensor_validation::validate_device_tensor(tensor, tensor_name);
  TT_FATAL(tensor.layout() == ttnn::Layout::TILE, "{} must use TILE layout", tensor_name);
  const Logical2DShape shape = logical_2d_shape(tensor, tensor_name);
  TT_FATAL(shape.height > 0 && shape.width > 0, "{} height and width must be positive",
           tensor_name);
  const auto tile = tensor.tensor_spec().tile();
  TT_FATAL(tile.get_height() == kTileHeight2D && tile.get_width() == kTileWidth2D,
           "{} must use standard 32x32 TTNN tiles", tensor_name);
  validate_input_memory_config(tensor.memory_config(), tensor_name);

  const size_t padded_height = tt::round_up(static_cast<size_t>(shape.height), kTileHeight2D);
  const size_t padded_width = tt::round_up(static_cast<size_t>(shape.width), kTileWidth2D);
  TT_FATAL(padded_height <= std::numeric_limits<size_t>::max() / padded_width / sizeof(float),
           "{} per-batch physical size calculation overflows size_t", tensor_name);
  const size_t bytes_per_batch = padded_height * padded_width * sizeof(float);
  TT_FATAL(bytes_per_batch == 0 || static_cast<size_t>(shape.batch_count) <=
                                       std::numeric_limits<size_t>::max() / bytes_per_batch,
           "{} batched physical size calculation overflows size_t", tensor_name);
  const size_t required_bytes = static_cast<size_t>(shape.batch_count) * bytes_per_batch;
  TT_FATAL(tensor.buffer()->size() >= required_bytes,
           "{} physical buffer has {} bytes but its padded tile shape requires {}", tensor_name,
           tensor.buffer()->size(), required_bytes);
  static_cast<void>(make_architecture_policy(tensor.device()->arch()));
}

[[nodiscard]] tt::tt_metal::TensorSpec output_spec_2d(const Logical2DShape &input_shape,
                                                      const uint32_t height, const uint32_t width,
                                                      const ttnn::MemoryConfig &memory_config) {
  const ttnn::Shape output_shape = input_shape.rank_four
                                       ? ttnn::Shape({input_shape.batch_count, 1, height, width})
                                       : ttnn::Shape({height, width});
  return tt::tt_metal::TensorSpec(
      output_shape,
      tt::tt_metal::TensorLayout(ttnn::DataType::FLOAT32,
                                 tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory_config));
}

void validate_preallocated_output_2d(const ttnn::Tensor &output,
                                     const tt::tt_metal::TensorSpec &expected_spec,
                                     const tt::tt_metal::distributed::MeshDevice *expected_device,
                                     const char *output_name) {
  validate_2d_tensor(output, output_name);
  wavelet_tensor_validation::validate_preallocated_output_placement(output, expected_device,
                                                                    output_name);
  TT_FATAL(output.tensor_spec() == expected_spec,
           "{} tensor spec does not match the wavelet output specification", output_name);
}

template <typename Scheme>
[[nodiscard]] Lwt2DExecutionPlan
make_forward_plan_2d(tt::tt_metal::distributed::MeshDevice &mesh_device, const uint32_t height,
                     const uint32_t width, const BoundaryMode boundary_mode,
                     const uint32_t available_l1_bytes) {
  const uint64_t l1_budget_bytes = std::min<uint64_t>(kL1SignalBudgetBytes2D, available_l1_bytes);
  Lwt2DExecutionPlan plan = make_lwt_2d_execution_plan<Scheme>(
      height, width,
      wavelet_program_utils::worker_core_count(
          mesh_device, "2D wavelet transforms require at least one worker core"),
      l1_budget_bytes, boundary_mode, true, Lwt2DRouteDomainPolicy::kExact);
  return plan;
}

template <typename Scheme>
[[nodiscard]] Ilwt2DExecutionPlan
make_inverse_plan_2d(tt::tt_metal::distributed::MeshDevice &mesh_device, const uint32_t height,
                     const uint32_t width, const BoundaryMode boundary_mode,
                     const uint32_t available_l1_bytes) {
  const uint64_t l1_budget_bytes = std::min<uint64_t>(kL1SignalBudgetBytes2D, available_l1_bytes);
  const ArchitecturePolicy architecture_policy = make_architecture_policy(mesh_device.arch());
  Ilwt2DExecutionPlan plan = make_ilwt_2d_execution_plan<Scheme>(
      height, width,
      wavelet_program_utils::worker_core_count(
          mesh_device, "2D wavelet transforms require at least one worker core"),
      l1_budget_bytes, boundary_mode, architecture_policy.inverse_penalty_per_core);
  return plan;
}

template <typename Plan>
void bind_compute_args_2d(tt::tt_metal::KernelDescriptor &descriptor, const Plan &plan,
                          const CoreChunkWork &core_work) {
  tt::tt_metal::KernelDescriptor::RTArgList args;
  args.append(compute_args(plan, core_work));
  descriptor.emplace_runtime_args(core_work.core, args);
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor build_forward_workload_2d(
    const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> &tensor_return_value,
    const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.input.device();
  const auto &input_buffer = *tensor_args.input.buffer();
  const Logical2DShape input_shape = logical_2d_shape(tensor_args.input, "2D DWT input");
  const std::array<const tt::tt_metal::Buffer *, device_protocol::kLwt2DBandCount> input_buffers = {
      &input_buffer, &input_buffer, &input_buffer, &input_buffer};
  Lwt2DExecutionPlan plan = make_forward_plan_2d<Scheme>(
      mesh_device, input_shape.height, input_shape.width, operation_attributes.boundary_mode,
      operation_attributes.available_l1_bytes);

  const uint32_t chunks_per_sample = checked_u32(plan.chunks.size(), "2D LWT chunks per sample");
  const uint32_t total_work_items =
      checked_u32(static_cast<size_t>(chunks_per_sample) * input_shape.batch_count,
                  "2D LWT total batch work items");
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device,
      std::min(wavelet_program_utils::worker_core_count(
                   mesh_device, "2D wavelet transforms require at least one worker core"),
               total_work_items),
      "2D LWT active core count exceeds the worker grid");
  tt::tt_metal::WorkloadDescriptor workload;
  constexpr size_t expected_route_count = 4U * Scheme::num_steps;
  for (const auto &chunk : plan.chunks) {
    TT_FATAL(chunk.routes.size() == expected_route_count,
             "2D DWT planner produced {} routes, but the kernel ABI requires {}",
             chunk.routes.size(), expected_route_count);
  }
  const size_t route_count = plan.chunks.front().routes.size();
  const uint32_t scratch_tile_count =
      noc_scratch_tile_count(operation_attributes.boundary_mode, false, route_count);
  const size_t config_capacity = static_cast<size_t>(scratch_tile_count) * kTileBytes / 2;
  TT_FATAL(
      route_count * device_protocol::kLwt2DRouteConfigPageBytes <= config_capacity,
      "2D LWT {} route descriptors require {} bytes, exceeding the {}-byte per-RISC preload region",
      route_count, route_count * device_protocol::kLwt2DRouteConfigPageBytes, config_capacity);

  auto chunk_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size(), device_protocol::kLwt2DChunkConfigPageBytes,
      build_lwt_2d_chunk_config_words(plan), workload, "2D wavelet metadata");
  auto route_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size() * route_count, device_protocol::kLwt2DRouteConfigPageBytes,
      build_lwt_2d_route_config_words(plan), workload, "2D wavelet metadata");
  auto band_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size(), device_protocol::kLwt2DBandConfigPageBytes,
      build_lwt_2d_band_config_words(plan), workload, "2D wavelet metadata");

  WorkingBuffers2D buffers{
      .plane_tile_counts = {},
      .outputs =
          {
              std::get<0>(tensor_return_value).buffer(),
              std::get<1>(tensor_return_value).buffer(),
              std::get<2>(tensor_return_value).buffer(),
              std::get<3>(tensor_return_value).buffer(),
          },
      .chunk_config = std::move(chunk_config),
      .route_config = std::move(route_config),
      .band_config = std::move(band_config),
      .cores = std::move(cores),
  };
  for (size_t slot = 0; slot < buffers.plane_tile_counts.size(); ++slot) {
    buffers.plane_tile_counts[slot] = checked_u32(
        plan.allocated_plane_slot_bytes[slot] / kTileBytes, "2D LWT workspace plane tiles");
  }
  auto descriptor = create_program_descriptor(
      core_range_set(buffers.cores), input_buffers, buffers, Scheme::compute_scheme_header,
      Scheme::compute_scheme_type, operation_attributes.boundary_mode, false, scratch_tile_count);
  const std::vector<CoreChunkWork> work =
      wavelet_program_utils::partition_chunk_work(buffers.cores, total_work_items, "2D LWT");
  const auto [min_work, max_work] =
      std::minmax_element(work.begin(), work.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.chunk_count < rhs.chunk_count;
      });
  log_debug(tt::LogOp,
            "ttwt::dwt_2d batch scheduler: B={}, chunks_per_sample={}, total_work_items={}, "
            "active_cores={}, "
            "work_items_per_core={}..{}, max_per_core_workspace_bytes={}",
            input_shape.batch_count, chunks_per_sample, total_work_items, buffers.cores.size(),
            min_work->chunk_count, max_work->chunk_count, plan.allocated_l1_bytes);
  const uint32_t input_tiles_per_sample =
      tile_pages_per_batch_item(tensor_args.input, input_shape.batch_count, "2D LWT input");
  const uint32_t output_tiles_per_sample = tile_pages_per_batch_item(
      std::get<0>(tensor_return_value), input_shape.batch_count, "2D LWT output");
  for (const auto &core_work : work) {
    descriptor.kernels[0].emplace_runtime_args(
        core_work.core, reader_args(input_buffer, plan, buffers, core_work, chunks_per_sample,
                                    input_tiles_per_sample));
    bind_compute_args_2d(descriptor.kernels[1], plan, core_work);
    descriptor.kernels[2].emplace_runtime_args(
        core_work.core,
        writer_args(plan, buffers, core_work, chunks_per_sample, output_tiles_per_sample));
  }
  ttwt::detail::execution_observation = {static_cast<uint32_t>(buffers.cores.size()),
                                         static_cast<uint32_t>(tensor_coords.ranges().size())};
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "2D wavelet workload has no mesh coordinate range");
  return workload;
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor
build_inverse_workload_2d(const Ilwt2DParams &operation_attributes, const Ilwt2DInputs &tensor_args,
                          ttnn::Tensor &tensor_return_value,
                          const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.ll.device();
  const Logical2DShape band_shape = logical_2d_shape(tensor_args.ll, "2D ILWT LL input");
  const std::array<const tt::tt_metal::Buffer *, device_protocol::kLwt2DBandCount> band_buffers = {
      tensor_args.ll.buffer(), tensor_args.lh.buffer(), tensor_args.hl.buffer(),
      tensor_args.hh.buffer()};
  Ilwt2DExecutionPlan plan = make_inverse_plan_2d<Scheme>(
      mesh_device, operation_attributes.output_height, operation_attributes.output_width,
      operation_attributes.boundary_mode, operation_attributes.available_l1_bytes);

  const uint32_t chunks_per_sample = checked_u32(plan.chunks.size(), "2D ILWT chunks per sample");
  const uint32_t total_work_items =
      checked_u32(static_cast<size_t>(chunks_per_sample) * band_shape.batch_count,
                  "2D ILWT total batch work items");
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device,
      std::min(wavelet_program_utils::worker_core_count(
                   mesh_device, "2D wavelet transforms require at least one worker core"),
               total_work_items),
      "2D ILWT active core count exceeds the worker grid");
  tt::tt_metal::WorkloadDescriptor workload;
  using InverseScheme = typename Scheme::inverse;
  constexpr size_t expected_route_count = 4U * InverseScheme::num_steps;
  for (const auto &chunk : plan.chunks) {
    TT_FATAL(chunk.routes.size() == expected_route_count,
             "2D IDWT planner produced {} routes, but the kernel ABI requires {}",
             chunk.routes.size(), expected_route_count);
  }
  const size_t route_count = plan.chunks.front().routes.size();
  const uint32_t scratch_tile_count =
      noc_scratch_tile_count(operation_attributes.boundary_mode, true, route_count);
  const size_t config_capacity = static_cast<size_t>(scratch_tile_count) * kTileBytes / 2;
  TT_FATAL(route_count * device_protocol::kLwt2DRouteConfigPageBytes <= config_capacity,
           "2D ILWT route descriptors exceed the per-RISC preload region");

  auto chunk_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size(), device_protocol::kLwt2DChunkConfigPageBytes,
      build_ilwt_2d_chunk_config_words(plan), workload, "2D wavelet metadata");
  auto route_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size() * route_count, device_protocol::kLwt2DRouteConfigPageBytes,
      build_ilwt_2d_route_config_words(plan), workload, "2D wavelet metadata");
  auto band_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunks.size(), device_protocol::kLwt2DBandConfigPageBytes,
      build_ilwt_2d_band_config_words(plan), workload, "2D wavelet metadata");

  WorkingBuffers2D buffers{
      .plane_tile_counts = {},
      .outputs =
          {
              tensor_return_value.buffer(),
              tensor_return_value.buffer(),
              tensor_return_value.buffer(),
              tensor_return_value.buffer(),
          },
      .chunk_config = std::move(chunk_config),
      .route_config = std::move(route_config),
      .band_config = std::move(band_config),
      .cores = std::move(cores),
  };
  for (size_t slot = 0; slot < buffers.plane_tile_counts.size(); ++slot) {
    buffers.plane_tile_counts[slot] = checked_u32(
        plan.allocated_plane_slot_bytes[slot] / kTileBytes, "2D ILWT workspace plane tiles");
  }
  auto descriptor = create_program_descriptor(
      core_range_set(buffers.cores), band_buffers, buffers, InverseScheme::compute_scheme_header,
      InverseScheme::compute_scheme_type, operation_attributes.boundary_mode, true,
      scratch_tile_count);
  const std::vector<CoreChunkWork> work =
      wavelet_program_utils::partition_chunk_work(buffers.cores, total_work_items, "2D ILWT");
  const auto [min_work, max_work] =
      std::minmax_element(work.begin(), work.end(), [](const auto &lhs, const auto &rhs) {
        return lhs.chunk_count < rhs.chunk_count;
      });
  log_debug(tt::LogOp,
            "ttwt::idwt_2d batch scheduler: B={}, chunks_per_sample={}, total_work_items={}, "
            "active_cores={}, "
            "work_items_per_core={}..{}, max_per_core_workspace_bytes={}",
            band_shape.batch_count, chunks_per_sample, total_work_items, buffers.cores.size(),
            min_work->chunk_count, max_work->chunk_count, plan.allocated_l1_bytes);
  const uint32_t input_tiles_per_sample =
      tile_pages_per_batch_item(tensor_args.ll, band_shape.batch_count, "2D ILWT input band");
  const uint32_t output_tiles_per_sample =
      tile_pages_per_batch_item(tensor_return_value, band_shape.batch_count, "2D ILWT output");
  for (const auto &core_work : work) {
    descriptor.kernels[0].emplace_runtime_args(
        core_work.core, inverse_reader_args(band_buffers, plan, buffers, core_work,
                                            chunks_per_sample, input_tiles_per_sample));
    bind_compute_args_2d(descriptor.kernels[1], plan, core_work);
    descriptor.kernels[2].emplace_runtime_args(
        core_work.core,
        inverse_writer_args(plan, buffers, core_work, chunks_per_sample, output_tiles_per_sample));
  }
  ttwt::detail::execution_observation = {static_cast<uint32_t>(buffers.cores.size()),
                                         static_cast<uint32_t>(tensor_coords.ranges().size())};
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "2D wavelet workload has no mesh coordinate range");
  return workload;
}

void validate_forward_inputs_2d(const Lwt2DParams &operation_attributes,
                                const Lwt2DInputs &tensor_args) {
  validate_2d_tensor(tensor_args.input, "2D DWT input");
  const Logical2DShape input_shape = logical_2d_shape(tensor_args.input, "2D DWT input");
  validate_output_memory_config(operation_attributes.output_memory_config, "2D DWT");
  TT_FATAL(operation_attributes.scheme_id != SchemeId::kUnknown,
           "2D DWT received an invalid wavelet scheme identifier");
  TT_FATAL(is_supported_lwt_boundary_mode(operation_attributes.boundary_mode),
           "2D DWT received an unsupported boundary mode");
  TT_FATAL(!boundary_mode_requires_multiple_samples(operation_attributes.boundary_mode) ||
               (input_shape.height > 1 && input_shape.width > 1),
           "2D DWT reflect and antireflect modes require both dimensions greater than one");

  if (tensor_args.preallocated_outputs.has_value()) {
    const auto specs = detail::compute_lwt_2d_output_specs(operation_attributes, tensor_args);
    const std::array<tt::tt_metal::TensorSpec, 4> expected = {
        std::get<0>(specs), std::get<1>(specs), std::get<2>(specs), std::get<3>(specs)};
    for (size_t index = 0; index < expected.size(); ++index) {
      validate_preallocated_output_2d((*tensor_args.preallocated_outputs)[index], expected[index],
                                      tensor_args.input.device(), "2D DWT preallocated output");
      wavelet_tensor_validation::validate_distinct_buffers(
          (*tensor_args.preallocated_outputs)[index], tensor_args.input,
          "2D DWT outputs must not alias the input");
      for (size_t previous = 0; previous < index; ++previous) {
        wavelet_tensor_validation::validate_distinct_buffers(
            (*tensor_args.preallocated_outputs)[index],
            (*tensor_args.preallocated_outputs)[previous],
            "2D DWT output bands must not alias each other");
      }
    }
  }
}

void validate_inverse_inputs_2d(const Ilwt2DParams &operation_attributes,
                                const Ilwt2DInputs &tensor_args) {
  const std::array<const ttnn::Tensor *, 4> inputs = {&tensor_args.ll, &tensor_args.lh,
                                                      &tensor_args.hl, &tensor_args.hh};
  for (const auto *input : inputs) {
    validate_2d_tensor(*input, "2D IDWT input band");
    wavelet_tensor_validation::validate_same_device(*input, tensor_args.ll.device(),
                                                    "All 2D IDWT bands must be on the same device");
    TT_FATAL(input->logical_shape() == tensor_args.ll.logical_shape(),
             "All 2D IDWT bands must have identical shapes");
  }
  for (size_t index = 0; index < inputs.size(); ++index) {
    for (size_t previous = 0; previous < index; ++previous) {
      wavelet_tensor_validation::validate_distinct_buffers(*inputs[index], *inputs[previous],
                                                           "2D IDWT input bands must not alias");
    }
  }
  validate_output_memory_config(operation_attributes.output_memory_config, "2D IDWT");
  TT_FATAL(operation_attributes.output_height > 0 && operation_attributes.output_width > 0,
           "2D IDWT output_shape dimensions must be positive");
  TT_FATAL(operation_attributes.scheme_id != SchemeId::kUnknown,
           "2D IDWT received an invalid wavelet scheme identifier");
  TT_FATAL(is_supported_lwt_boundary_mode(operation_attributes.boundary_mode),
           "2D IDWT received an unsupported boundary mode");
  TT_FATAL(!boundary_mode_requires_multiple_samples(operation_attributes.boundary_mode) ||
               (operation_attributes.output_height > 1 && operation_attributes.output_width > 1),
           "2D IDWT reflect and antireflect modes require both output dimensions greater than one");

  const auto &info = scheme_info(operation_attributes.scheme_id);
  const uint64_t expected_height =
      (static_cast<uint64_t>(operation_attributes.output_height) + info.tap_size - 1) / 2;
  const uint64_t expected_width =
      (static_cast<uint64_t>(operation_attributes.output_width) + info.tap_size - 1) / 2;
  const Logical2DShape band_shape = logical_2d_shape(tensor_args.ll, "2D IDWT LL input");
  TT_FATAL(band_shape.height == expected_height && band_shape.width == expected_width,
           "2D IDWT band shape {}x{} does not match expected shape {}x{} for output {}x{}",
           band_shape.height, band_shape.width, expected_height, expected_width,
           operation_attributes.output_height, operation_attributes.output_width);

  if (tensor_args.preallocated_output.has_value()) {
    validate_preallocated_output_2d(
        *tensor_args.preallocated_output,
        detail::compute_ilwt_2d_output_spec(operation_attributes, tensor_args),
        tensor_args.ll.device(), "2D IDWT output");
    for (const auto *input : inputs) {
      wavelet_tensor_validation::validate_distinct_buffers(
          *tensor_args.preallocated_output, *input, "2D IDWT output must not alias an input band");
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Flat-frame 2D path (Blackhole). See planner/flat_plan_2d.hpp and the lwt_flat2d_* kernels.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kFlat2DFramesCb = tt::CBIndex::c_0;
constexpr uint32_t kFlat2DReadyCb = tt::CBIndex::c_1;
constexpr uint32_t kFlat2DRouteCb = tt::CBIndex::c_2;
constexpr uint32_t kFlat2DDoneCb = tt::CBIndex::c_3;
constexpr uint32_t kFlat2DFreeCb = tt::CBIndex::c_4;
constexpr uint32_t kFlat2DReaderStagingCb = tt::CBIndex::c_5;
constexpr uint32_t kFlat2DWriterStagingCb = tt::CBIndex::c_6;
constexpr uint32_t kFlat2DReaderStagingBytes = 32U * 1024U;
constexpr uint32_t kFlat2DWriterStagingBytes = 16U * 1024U;
constexpr uint32_t kFlat2DReservedL1Bytes = 64U * 1024U;
constexpr uint32_t kFlat2DSemArrive = 0;
constexpr uint32_t kFlat2DSemGo = 1;
constexpr uint32_t kFlat2DFrameSets = 2;
constexpr const char *kFlat2DReaderKernel = "dataflow/lwt_flat2d_reader.cpp";
constexpr const char *kFlat2DWriterKernel = "dataflow/lwt_flat2d_writer.cpp";
constexpr const char *kFlat2DComputeKernel = "compute/lwt_flat_compute.cpp";

[[nodiscard]] uint32_t flat2d_env(const char *name, const uint32_t fallback) {
  const char *value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') {
    return fallback;
  }
  return static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
}

[[nodiscard]] bool flat_2d_enabled(const tt::ARCH architecture) {
  if (architecture != tt::ARCH::BLACKHOLE) {
    return false;
  }
  const char *disable = std::getenv("TTWT_DISABLE_FLAT_2D");
  return disable == nullptr || disable[0] == '\0' || disable[0] == '0';
}

// Bytes of one frame set: two sets share a CB of 16 B pages (at most 65535 pages).
[[nodiscard]] uint64_t flat2d_set_budget(const uint32_t available_l1_bytes) {
  const uint64_t fixed =
      kFlat2DReservedL1Bytes + kFlat2DReaderStagingBytes + kFlat2DWriterStagingBytes;
  if (available_l1_bytes <= fixed + 64U * 1024U) {
    return 0;
  }
  constexpr uint64_t kMaxFramesBytes = uint64_t{65535} * flat_protocol::kPageElements * sizeof(float);
  return std::min<uint64_t>(available_l1_bytes - fixed, kMaxFramesBytes) / kFlat2DFrameSets;
}

[[nodiscard]] bool dram_interleaved(const ttnn::Tensor &tensor) {
  const auto *buffer = tensor.buffer();
  return buffer != nullptr && buffer->buffer_type() == tt::tt_metal::BufferType::DRAM &&
         tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
         tensor.layout() == ttnn::Layout::TILE && buffer->page_size() == kTileBytes;
}

// Horizontal pass: rows per chunk R (divides 16 so a chunk stays in one face-row band). Prefer the
// largest R that fits the set budget and still gives every core `min_chunks` chunks.
template <typename MakeRows>
[[nodiscard]] std::optional<FlatAxisPlan> pick_rows_plan(MakeRows &&make_rows,
                                                         const uint32_t height,
                                                         const uint32_t cores,
                                                         const uint64_t budget) {
  const uint32_t forced = flat2d_env("TTWT_FLAT2D_ROWS", 0);
  const uint32_t min_chunks = std::max<uint32_t>(1, flat2d_env("TTWT_FLAT2D_ROW_CHUNKS", 2));
  const uint32_t target = std::max<uint32_t>(1, height / std::max<uint32_t>(1, cores * min_chunks));
  // At most 8 rows unless forced: more, smaller chunks pipeline better (measured at 3200..10240).
  for (const uint32_t rows : {16U, 8U, 4U, 2U, 1U}) {
    if (forced != 0 ? rows != forced : ((rows > target || rows > 8U) && rows != 1U)) {
      continue;
    }
    FlatAxisPlan plan = make_rows(rows);
    if (uint64_t{plan.total_datums} * sizeof(float) <= budget) {
      return plan;
    }
  }
  return std::nullopt;
}

// Vertical pass: y chunks per strip; at least enough units for `min_units` per core.
template <typename MakeStrips>
[[nodiscard]] std::optional<FlatAxisPlan> pick_strip_plan(MakeStrips &&make_strips,
                                                          const size_t out_len,
                                                          const uint32_t strip_planes,
                                                          const uint32_t cores,
                                                          const uint64_t budget,
                                                          const size_t granule) {
  const uint32_t min_units = std::max<uint32_t>(1, flat2d_env("TTWT_FLAT2D_STRIP_UNITS", 2));
  const size_t max_chunks = std::max<size_t>(1, tt::div_up(out_len, granule));
  // At least two y chunks: whole-height units pipeline poorly (measured at 5792).
  size_t chunks = std::max<size_t>(
      2, tt::div_up(size_t{cores} * min_units, size_t{std::max<uint32_t>(1, strip_planes)}));
  if (const uint32_t forced = flat2d_env("TTWT_FLAT2D_YCHUNKS", 0); forced != 0) {
    chunks = forced;
  }
  for (chunks = std::min(chunks, max_chunks);; ++chunks) {
    FlatAxisPlan plan = make_strips(tt::div_up(out_len, chunks));
    if (uint64_t{plan.total_datums} * sizeof(float) <= budget) {
      return plan;
    }
    if (chunks >= max_chunks) {
      return std::nullopt;
    }
  }
}

struct Flat2DProgram {
  FlatAxisPlan phase0;
  FlatAxisPlan phase1;
  uint32_t phase0_items{0};
  uint32_t phase1_items{0};
  std::array<uint32_t, flat2d_config::kGeometryWords> geometry{};
  bool inverse{false};
  const char *scheme_header{};
  const char *scheme_type{};
  std::array<const tt::tt_metal::Buffer *, 4> inputs{};
  std::array<tt::tt_metal::Buffer *, 4> outputs{};
  uint32_t im_pages{0};
  uint32_t im_page_bytes{0};
};

[[nodiscard]] std::vector<uint32_t> flat2d_route_table(const FlatAxisPlan &plan) {
  std::vector<uint32_t> table;
  table.reserve(1 + 2 * plan.routes.size());
  table.push_back(plan.block_count);
  for (const auto &route : plan.routes) {
    table.push_back(route.base_page0);
    table.push_back(route.source_datum0);
  }
  return table;
}

[[nodiscard]] tt::tt_metal::WorkloadDescriptor
build_flat2d_workload(tt::tt_metal::distributed::MeshDevice &mesh_device, const Flat2DProgram &io,
                      const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  tt::tt_metal::WorkloadDescriptor workload;
  const auto &horizontal = io.inverse ? io.phase1 : io.phase0;
  const auto &vertical = io.inverse ? io.phase0 : io.phase1;
  const uint32_t worker_cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t active = std::min(worker_cores, std::max(io.phase0_items, io.phase1_items));
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device, active, "2D flat active core count exceeds the worker grid");
  const auto core_set = core_range_set(cores);
  // Balanced item sets; a pass may have fewer items than cores. Interleaved (core k runs items
  // k, k + cores, ...): at any time the cores work on neighbouring rows / strips, so their 64 B
  // intermediate writes land in the same DRAM rows instead of ~items/cores rows apart.
  const uint32_t interleave_mask = flat2d_env("TTWT_FLAT2D_INTERLEAVE", 2);  // DIAG: bit = pass
  const auto partition = [&](const uint32_t items, const uint32_t interleave) {
    std::vector<CoreChunkWork> work;
    const uint32_t count = static_cast<uint32_t>(cores.size());
    uint32_t begin = 0;
    for (uint32_t index = 0; index < count; ++index) {
      const uint32_t n = items / count + (index < items % count ? 1U : 0U);
      work.push_back(CoreChunkWork{
          .core = cores[index], .chunk_begin = interleave != 0 ? index : begin, .chunk_count = n});
      begin += n;
    }
    return work;
  };
  const auto item_stride = [&](const uint32_t pass) {
    return (interleave_mask >> pass & 1U) != 0 ? static_cast<uint32_t>(cores.size()) : 1U;
  };
  // DIAG: TTWT_FLAT2D_SKIP=1/2 drops pass 0/1 work (invalid results; timing only).
  const uint32_t skip_pass = flat2d_env("TTWT_FLAT2D_SKIP", 0);
  const auto work0 = partition(skip_pass == 1 ? 0U : io.phase0_items, interleave_mask & 1U);
  const auto work1 = partition(skip_pass == 2 ? 0U : io.phase1_items, interleave_mask & 2U);

  auto intermediate =
      wavelet_program_utils::create_replicated_dram_pages(mesh_device, io.im_pages, io.im_page_bytes);
  tt::tt_metal::Buffer *im_buffer = intermediate->get_backing_buffer();
  workload.buffers.push_back({intermediate, im_buffer});

  const uint32_t set_datums = std::max(io.phase0.total_datums, io.phase1.total_datums);
  const uint32_t set_pages = set_datums / flat_protocol::kPageElements;
  const uint32_t set_bytes = set_datums * static_cast<uint32_t>(sizeof(float));
  const uint32_t l1_alignment =
      mesh_device.allocator()->get_alignment(tt::tt_metal::BufferType::L1);

  tt::tt_metal::ProgramDescriptor descriptor;
  add_cb(descriptor, core_set, kFlat2DFramesCb, kFlat2DFrameSets * set_pages,
         flat_protocol::kPageElements * sizeof(float), false);
  for (const uint32_t cb : {kFlat2DReadyCb, kFlat2DDoneCb, kFlat2DFreeCb}) {
    add_cb(descriptor, core_set, cb, kFlat2DFrameSets, l1_alignment, false);
  }
  add_cb(descriptor, core_set, kFlat2DRouteCb, 1, l1_alignment, false);
  add_cb(descriptor, core_set, kFlat2DReaderStagingCb, 1, kFlat2DReaderStagingBytes, false);
  add_cb(descriptor, core_set, kFlat2DWriterStagingCb, 1, kFlat2DWriterStagingBytes, false);
  for (const uint32_t id : {kFlat2DSemArrive, kFlat2DSemGo}) {
    descriptor.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0});
  }

  std::vector<uint32_t> reader_compile = {
      kFlat2DReadyCb, kFlat2DFreeCb, kFlat2DFramesCb, kFlat2DReaderStagingCb,
      kFlat2DReaderStagingBytes, static_cast<uint32_t>(io.inverse), kFlat2DSemArrive, kFlat2DSemGo};
  tt::tt_metal::TensorAccessorArgs(*io.inputs[0]).append_to(reader_compile);
  tt::tt_metal::TensorAccessorArgs(*im_buffer).append_to(reader_compile);
  reader_compile.push_back(io.im_page_bytes);
  std::vector<uint32_t> writer_compile = {
      kFlat2DDoneCb, kFlat2DFreeCb, kFlat2DFramesCb, kFlat2DWriterStagingCb,
      kFlat2DWriterStagingBytes, static_cast<uint32_t>(io.inverse), kFlat2DSemArrive};
  tt::tt_metal::TensorAccessorArgs(*io.outputs[0]).append_to(writer_compile);
  tt::tt_metal::TensorAccessorArgs(*im_buffer).append_to(writer_compile);
  writer_compile.push_back(io.im_page_bytes);

  std::vector<uint32_t> io_common(io.geometry.begin(), io.geometry.end());
  io_common[flat2d_config::kItemStride0] = item_stride(0);
  io_common[flat2d_config::kItemStride1] = item_stride(1);
  io_common.insert(io_common.end(), horizontal.chunk_words.begin(),
                   horizontal.chunk_words.begin() + flat2d_config::kChunkWords);
  io_common.insert(io_common.end(), vertical.chunk_words.begin(), vertical.chunk_words.end());

  tt::tt_metal::KernelDescriptor reader;
  reader.kernel_source = ttwt::detail::runtime_resources::kernel_path(kFlat2DReaderKernel);
  reader.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(reader);
  reader.core_ranges = core_set;
  reader.compile_time_args = std::move(reader_compile);
  reader.common_runtime_args = io_common;
  reader.config = tt::tt_metal::ReaderConfigDescriptor{};

  tt::tt_metal::KernelDescriptor writer;
  writer.kernel_source = ttwt::detail::runtime_resources::kernel_path(kFlat2DWriterKernel);
  writer.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(writer);
  writer.core_ranges = core_set;
  writer.compile_time_args = std::move(writer_compile);
  writer.common_runtime_args = io_common;
  writer.config = tt::tt_metal::WriterConfigDescriptor{};

  tt::tt_metal::KernelDescriptor compute;
  compute.kernel_source = ttwt::detail::runtime_resources::kernel_path(kFlat2DComputeKernel);
  compute.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(compute);
  compute.core_ranges = core_set;
  compute.compile_time_args = {kFlat2DFramesCb, kFlat2DReadyCb, kFlat2DRouteCb, kFlat2DDoneCb};
  const std::string header = ttwt::detail::runtime_resources::scheme_header(io.scheme_header);
  if (io.inverse) {
    compute.defines = {{"ILWT_SCHEME_HEADER", header},
                       {"ILWT_SCHEME_TYPE", io.scheme_type},
                       {"ILWT_INLINE_INVERSE_SCALE", "1"}};
  } else {
    compute.defines = {{"LWT_SCHEME_HEADER", header},
                       {"LWT_SCHEME_TYPE", io.scheme_type},
                       {"LWT_INLINE_TERMINAL_SCALE", "1"}};
  }
  compute.defines.emplace_back("FLAT_PHASES", "2");
  // Diagnostic only: TTWT_FLAT_ABLATE skips stages (4 compute routes, 256/512 reader pass 0/1,
  // 1024/2048 writer pass 0/1). Results are invalid; never a benchmark configuration.
  if (const char *ablate = std::getenv("TTWT_FLAT_ABLATE"); ablate != nullptr && ablate[0] != '\0') {
    for (auto *kernel : {&reader, &writer, &compute}) {
      kernel->defines.emplace_back("FLAT_ABLATE", ablate);
    }
  }
  // DIAG: TTWT_FLAT_DEFINES="NAME=VALUE;NAME2" adds kernel defines.
  if (const char *extra = std::getenv("TTWT_FLAT_DEFINES"); extra != nullptr) {
    std::string list(extra);
    size_t pos = 0;
    while (pos < list.size()) {
      const size_t end = std::min(list.find(';', pos), list.size());
      const std::string item = list.substr(pos, end - pos);
      const size_t eq = item.find('=');
      if (!item.empty()) {
        for (auto *kernel : {&reader, &writer, &compute}) {
          kernel->defines.emplace_back(item.substr(0, eq),
                                       eq == std::string::npos ? "1" : item.substr(eq + 1));
        }
      }
      pos = end + 1;
    }
  }
  compute.defines.emplace_back("FLAT_PHASE0_STRIDE", std::to_string(io.phase0.sample_width));
  compute.defines.emplace_back("FLAT_PHASE1_STRIDE", std::to_string(io.phase1.sample_width));
  std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
      NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
  unpack_to_dest_mode[kFlat2DFramesCb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  compute.config = tt::tt_metal::ComputeConfigDescriptor{
      .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
      .fp32_dest_acc_en = true,
      .unpack_to_dest_mode = unpack_to_dest_mode,
  };
  std::vector<uint32_t> compute_common = flat2d_route_table(io.phase0);
  const auto table1 = flat2d_route_table(io.phase1);
  TT_FATAL(table1.size() == compute_common.size(), "2D flat passes disagree on the route count");
  compute_common.insert(compute_common.end(), table1.begin(), table1.end());
  compute.common_runtime_args = std::move(compute_common);

  const auto coordinator = mesh_device.worker_core_from_logical_core(cores.front());
  for (size_t index = 0; index < cores.size(); ++index) {
    const auto &core = cores[index];
    const bool is_coordinator = index == 0;
    tt::tt_metal::KernelDescriptor::RTArgList reader_args;
    for (const auto *input : io.inputs) {
      reader_args.push_back(const_cast<tt::tt_metal::Buffer *>(input));
    }
    reader_args.push_back(im_buffer);
    reader_args.push_back(work0[index].chunk_begin);
    reader_args.push_back(work0[index].chunk_count);
    reader_args.push_back(work1[index].chunk_begin);
    reader_args.push_back(work1[index].chunk_count);
    reader_args.push_back(kFlat2DFrameSets);
    reader_args.push_back(set_bytes);
    reader_args.push_back(static_cast<uint32_t>(coordinator.x));
    reader_args.push_back(static_cast<uint32_t>(coordinator.y));
    reader_args.push_back(static_cast<uint32_t>(cores.size()));
    reader_args.push_back(is_coordinator ? 1U : 0U);
    if (is_coordinator) {
      for (const auto &other : cores) {
        const auto noc = mesh_device.worker_core_from_logical_core(other);
        reader_args.push_back(static_cast<uint32_t>(noc.x) | (static_cast<uint32_t>(noc.y) << 16));
      }
    }
    reader.emplace_runtime_args(core, reader_args);

    tt::tt_metal::KernelDescriptor::RTArgList writer_args;
    for (auto *output : io.outputs) {
      writer_args.push_back(output);
    }
    writer_args.push_back(im_buffer);
    writer_args.push_back(work0[index].chunk_begin);
    writer_args.push_back(work0[index].chunk_count);
    writer_args.push_back(work1[index].chunk_begin);
    writer_args.push_back(work1[index].chunk_count);
    writer_args.push_back(kFlat2DFrameSets);
    writer_args.push_back(set_bytes);
    writer_args.push_back(static_cast<uint32_t>(coordinator.x));
    writer_args.push_back(static_cast<uint32_t>(coordinator.y));
    writer.emplace_runtime_args(core, writer_args);

    tt::tt_metal::KernelDescriptor::RTArgList compute_args;
    compute_args.push_back(work0[index].chunk_count);
    compute_args.push_back(kFlat2DFrameSets);
    compute_args.push_back(set_pages);
    compute_args.push_back(work1[index].chunk_count);
    compute.emplace_runtime_args(core, compute_args);
  }
  if (std::getenv("TTWT_FLAT_DEBUG") != nullptr) {
    std::fprintf(stderr,
                 "ttwt flat2d: inverse=%d cores=%zu items=%u/%u rows=%u pitch=%u strips=%u "
                 "ychunks=%u set_datums=%u (h %u v %u) blocks=%u/%u im=%ux%u\n",
                 static_cast<int>(io.inverse), cores.size(), io.phase0_items, io.phase1_items,
                 io.geometry[flat2d_config::kRowsPerChunk], io.geometry[flat2d_config::kRowPitch],
                 io.geometry[flat2d_config::kStrips], io.geometry[flat2d_config::kVerticalChunks],
                 set_datums, horizontal.total_datums, vertical.total_datums,
                 io.phase0.block_count, io.phase1.block_count, io.im_pages, io.im_page_bytes);
  }
  descriptor.kernels.push_back(std::move(reader));
  descriptor.kernels.push_back(std::move(compute));
  descriptor.kernels.push_back(std::move(writer));
  ttwt::detail::execution_observation = {static_cast<uint32_t>(cores.size()),
                                         static_cast<uint32_t>(tensor_coords.ranges().size())};
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "2D wavelet workload has no mesh coordinate range");
  return workload;
}

[[nodiscard]] uint32_t flat2d_left_pad(const LiftingForwardPlan &plan) {
  return plan.preprocess_layout.pad_config.left;
}

template <typename Scheme>
[[nodiscard]] std::optional<tt::tt_metal::WorkloadDescriptor> try_build_forward_flat2d_workload(
    const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> &outputs,
    const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.input.device();
  if (!flat_2d_enabled(mesh_device.arch()) ||
      operation_attributes.boundary_mode != BoundaryMode::kSymmetric) {
    return std::nullopt;
  }
  const Logical2DShape shape = logical_2d_shape(tensor_args.input, "2D DWT input");
  if (shape.batch_count != 1 || !dram_interleaved(tensor_args.input) ||
      !dram_interleaved(std::get<0>(outputs)) || !dram_interleaved(std::get<1>(outputs)) ||
      !dram_interleaved(std::get<2>(outputs)) || !dram_interleaved(std::get<3>(outputs))) {
    return std::nullopt;
  }
  const uint32_t H = shape.height;
  const uint32_t W = shape.width;
  const auto signal = [](const uint32_t length) {
    return SignalBuffer{.length = length, .stick_width = kStickWidth, .element_size_bytes = sizeof(float)};
  };
  const LiftingForwardPlan y_plan =
      make_forward_lifting_plan<Scheme>(signal(H), operation_attributes.boundary_mode);
  const LiftingForwardPlan x_plan =
      make_forward_lifting_plan<Scheme>(signal(W), operation_attributes.boundary_mode);
  if (!flat_plan_supported(y_plan) || !flat_plan_supported(x_plan)) {
    return std::nullopt;
  }
  const Logical2DShape band = logical_2d_shape(std::get<0>(outputs), "2D DWT LL output");
  const uint32_t cx = checked_u32(x_plan.output_length, "2D flat cx");
  const uint32_t cy = checked_u32(y_plan.output_length, "2D flat cy");
  if (band.height != cy || band.width != cx) {
    return std::nullopt;
  }
  const uint64_t budget = flat2d_set_budget(operation_attributes.available_l1_bytes);
  const uint32_t cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t strips = tt::div_up(cx, flat2d_config::kStrip);
  auto rows = pick_rows_plan(
      [&](const uint32_t r) {
        return make_flat_forward_axis_plan(x_plan, Scheme::delay_even, Scheme::delay_odd,
                                           x_plan.output_length, 1, r);
      },
      H, cores, budget);
  auto cols = pick_strip_plan(
      [&](const size_t len) {
        return make_flat_forward_axis_plan(y_plan, Scheme::delay_even, Scheme::delay_odd, len,
                                           flat2d_config::kStrip, 1);
      },
      y_plan.output_length, 2U * strips, cores, budget, 32);
  if (!rows || !cols || rows->chunk_count != 1) {
    return std::nullopt;
  }
  constexpr size_t expected_routes = executable_step_count<Scheme>() - 1U;
  TT_FATAL(rows->routes.size() == expected_routes && cols->routes.size() == expected_routes,
           "Flat 2D DWT planner produced {}/{} routes, but the kernel ABI requires {}",
           rows->routes.size(), cols->routes.size(), expected_routes);
  // The reader builds the x extension from interior samples, so every interior split index must
  // lie inside the stored initial intervals.
  const uint32_t lpx = flat2d_left_pad(x_plan);
  const uint32_t *words = rows->chunk_words.data();
  const auto covers = [](const uint32_t begin, const uint32_t length, const uint32_t lo,
                         const uint32_t hi) { return lo >= hi || (begin <= lo && hi <= begin + length); };
  if (!covers(words[flat_protocol::kInitBegin0], words[flat_protocol::kInitLength0], (lpx + 1) / 2,
              (lpx + W + 1) / 2) ||
      !covers(words[flat_protocol::kInitBegin1], words[flat_protocol::kInitLength1], lpx / 2,
              (lpx + W) / 2)) {
    return std::nullopt;
  }
  Flat2DProgram io;
  io.phase0 = std::move(*rows);
  io.phase1 = std::move(*cols);
  io.inverse = false;
  io.phase0_items = tt::div_up(H, io.phase0.rows);
  io.phase1_items = 2U * strips * io.phase1.chunk_count;
  io.geometry[flat2d_config::kHeight] = H;
  io.geometry[flat2d_config::kWidth] = W;
  io.geometry[flat2d_config::kImageTilesPerRow] = tt::div_up(W, 32U);
  io.geometry[flat2d_config::kBandTilesPerRow] = tt::div_up(cx, 32U);
  io.geometry[flat2d_config::kRowsPerChunk] = io.phase0.rows;
  io.geometry[flat2d_config::kRowPitch] = io.phase0.pitch_datums;
  io.geometry[flat2d_config::kLeftPadX] = lpx;
  io.geometry[flat2d_config::kLeftPadY] = flat2d_left_pad(y_plan);
  io.geometry[flat2d_config::kStrips] = strips;
  io.geometry[flat2d_config::kVerticalChunks] = io.phase1.chunk_count;
  io.geometry[flat2d_config::kRowCount] = H;
  io.geometry[flat2d_config::kParityRows] = tt::div_up(H, 2U);
  io.scheme_header = Scheme::compute_scheme_header;
  io.scheme_type = Scheme::compute_scheme_type;
  io.inputs = {tensor_args.input.buffer(), tensor_args.input.buffer(), tensor_args.input.buffer(),
               tensor_args.input.buffer()};
  io.outputs = {std::get<0>(outputs).buffer(), std::get<1>(outputs).buffer(),
                std::get<2>(outputs).buffer(), std::get<3>(outputs).buffer()};
  io.im_pages = 2U * strips * 2U;
  io.im_page_bytes = tt::div_up(H, 2U) * flat2d_config::kStripBytes;
  return build_flat2d_workload(mesh_device, io, tensor_coords);
}

template <typename Scheme>
[[nodiscard]] std::optional<tt::tt_metal::WorkloadDescriptor> try_build_inverse_flat2d_workload(
    const Ilwt2DParams &operation_attributes, const Ilwt2DInputs &tensor_args,
    ttnn::Tensor &output, const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.ll.device();
  if (!flat_2d_enabled(mesh_device.arch()) ||
      operation_attributes.boundary_mode != BoundaryMode::kSymmetric) {
    return std::nullopt;
  }
  const Logical2DShape band = logical_2d_shape(tensor_args.ll, "2D ILWT LL input");
  if (band.batch_count != 1 || !dram_interleaved(tensor_args.ll) ||
      !dram_interleaved(tensor_args.lh) || !dram_interleaved(tensor_args.hl) ||
      !dram_interleaved(tensor_args.hh) || !dram_interleaved(output)) {
    return std::nullopt;
  }
  using InverseScheme = typename Scheme::inverse;
  const uint32_t H = operation_attributes.output_height;
  const uint32_t W = operation_attributes.output_width;
  const LiftingInversePlan y_inv = make_inverse_lifting_plan<Scheme>(
      H, band.height, operation_attributes.boundary_mode);
  const LiftingInversePlan x_inv = make_inverse_lifting_plan<Scheme>(
      W, band.width, operation_attributes.boundary_mode);
  if (!flat_plan_supported(y_inv.forward_trace) || !flat_plan_supported(x_inv.forward_trace)) {
    return std::nullopt;
  }
  const uint32_t cx = band.width;
  const uint64_t budget = flat2d_set_budget(operation_attributes.available_l1_bytes);
  const uint32_t cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t strips = tt::div_up(cx, flat2d_config::kStrip);
  auto cols = pick_strip_plan(
      [&](const size_t len) {
        return make_flat_inverse_axis_plan(y_inv, Scheme::delay_even, Scheme::delay_odd, len,
                                           flat2d_config::kStrip, 1);
      },
      H, 2U * strips, cores, budget, 64);
  auto rows = pick_rows_plan(
      [&](const uint32_t r) {
        return make_flat_inverse_axis_plan(x_inv, Scheme::delay_even, Scheme::delay_odd, W, 1, r);
      },
      H, cores, budget);
  if (!rows || !cols || rows->chunk_count != 1) {
    if (std::getenv("TTWT_FLAT_DEBUG") != nullptr) {
      std::fprintf(stderr, "ttwt flat2d: inverse plan unavailable rows=%d cols=%d\n",
                   static_cast<int>(rows.has_value()), static_cast<int>(cols.has_value()));
    }
    return std::nullopt;
  }
  constexpr size_t expected_routes = executable_step_count<InverseScheme>() - 2U;
  TT_FATAL(rows->routes.size() == expected_routes && cols->routes.size() == expected_routes,
           "Flat 2D IDWT planner produced {}/{} routes, but the kernel ABI requires {}",
           rows->routes.size(), cols->routes.size(), expected_routes);
  // Rows of coefficients are DMAed straight into the frames in whole 64 B runs: frame datum and
  // coefficient index must agree mod 16, and the runs must stay inside the intermediate row.
  const uint32_t *words = rows->chunk_words.data();
  for (const uint32_t stream : {0U, 1U}) {
    const uint32_t begin = words[stream == 0 ? flat_protocol::kInitBegin0 : flat_protocol::kInitBegin1];
    const uint32_t length = words[stream == 0 ? flat_protocol::kInitLength0 : flat_protocol::kInitLength1];
    const uint32_t datum = words[stream == 0 ? flat_protocol::kInitDatum0 : flat_protocol::kInitDatum1];
    if ((datum - begin) % 16 != 0 || datum < begin % 16 ||
        tt::round_up(begin + length, 16U) > strips * flat2d_config::kStrip) {
      if (std::getenv("TTWT_FLAT_DEBUG") != nullptr) {
        std::fprintf(stderr, "ttwt flat2d: inverse rows unsupported stream=%u begin=%u len=%u datum=%u strips=%u\n",
                     stream, begin, length, datum, strips);
      }
      return std::nullopt;
    }
  }
  Flat2DProgram io;
  io.phase0 = std::move(*cols);
  io.phase1 = std::move(*rows);
  io.inverse = true;
  io.phase0_items = 2U * strips * io.phase0.chunk_count;
  io.phase1_items = tt::div_up(H, io.phase1.rows);
  io.geometry[flat2d_config::kHeight] = H;
  io.geometry[flat2d_config::kWidth] = W;
  io.geometry[flat2d_config::kImageTilesPerRow] = tt::div_up(W, 32U);
  io.geometry[flat2d_config::kBandTilesPerRow] = tt::div_up(cx, 32U);
  io.geometry[flat2d_config::kRowsPerChunk] = io.phase1.rows;
  io.geometry[flat2d_config::kRowPitch] = io.phase1.pitch_datums;
  io.geometry[flat2d_config::kLeftPadX] = flat2d_left_pad(x_inv.forward_trace);
  io.geometry[flat2d_config::kLeftPadY] = flat2d_left_pad(y_inv.forward_trace);
  io.geometry[flat2d_config::kStrips] = strips;
  io.geometry[flat2d_config::kVerticalChunks] = io.phase0.chunk_count;
  io.geometry[flat2d_config::kRowCount] = H;
  io.geometry[flat2d_config::kParityRows] = tt::div_up(H, 2U);
  io.scheme_header = InverseScheme::compute_scheme_header;
  io.scheme_type = InverseScheme::compute_scheme_type;
  io.inputs = {tensor_args.ll.buffer(), tensor_args.lh.buffer(), tensor_args.hl.buffer(),
               tensor_args.hh.buffer()};
  io.outputs = {output.buffer(), output.buffer(), output.buffer(), output.buffer()};
  // Column-blocked intermediate: plane p, column block cb (im_col_block strips) and row block
  // (im_row_block rows) form one page of rows of cb's strips. Pass 0 writes one 64 B strip row
  // per output row; in a narrow block consecutive rows sit cbw * 64 B apart instead of a whole
  // image row, so their writes share DRAM rows. Pass 1 still reads every row run straight into
  // its frame. cbw = strips with one row per page is the plain row-major layout.
  const uint32_t im_row_block = std::max<uint32_t>(1U, flat2d_env("TTWT_FLAT2D_IM_RB", 32));
  const uint32_t im_col_block =  // one row per page: the writer's bank-grouped row-major path
      im_row_block == 1U ? strips
                         : std::clamp<uint32_t>(flat2d_env("TTWT_FLAT2D_IM_CBW", 16), 1U, strips);
  io.geometry[flat2d_config::kImColBlock] = im_col_block;
  io.geometry[flat2d_config::kImRowBlock] = im_row_block;
  io.im_pages = 2U * tt::div_up(strips, im_col_block) * tt::div_up(H, im_row_block);
  io.im_page_bytes = im_row_block * im_col_block * flat2d_config::kStripBytes;
  return build_flat2d_workload(mesh_device, io, tensor_coords);
}

} // namespace

namespace detail {

tt::tt_metal::WorkloadDescriptor
create_lwt_2d_workload(const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args,
                       Lwt2DOutputs &tensor_return_value,
                       const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  return dispatch_scheme(operation_attributes.scheme_id, [&]<typename Scheme>() {
    if (auto flat = try_build_forward_flat2d_workload<Scheme>(operation_attributes, tensor_args,
                                                              tensor_return_value, tensor_coords)) {
      return std::move(*flat);
    }
    return build_forward_workload_2d<Scheme>(operation_attributes, tensor_args, tensor_return_value,
                                             tensor_coords);
  });
}

void validate_lwt_2d(const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args) {
  validate_forward_inputs_2d(operation_attributes, tensor_args);
}

Lwt2DOutputSpecs compute_lwt_2d_output_specs(const Lwt2DParams &operation_attributes,
                                             const Lwt2DInputs &tensor_args) {
  const auto &info = scheme_info(operation_attributes.scheme_id);
  const Logical2DShape input_shape = logical_2d_shape(tensor_args.input, "2D DWT input");
  const uint64_t height = (static_cast<uint64_t>(input_shape.height) + info.tap_size - 1) / 2;
  const uint64_t width = (static_cast<uint64_t>(input_shape.width) + info.tap_size - 1) / 2;
  TT_FATAL(height <= std::numeric_limits<uint32_t>::max() &&
               width <= std::numeric_limits<uint32_t>::max(),
           "2D DWT output dimensions exceed the device uint32 range");
  auto spec =
      output_spec_2d(input_shape, static_cast<uint32_t>(height), static_cast<uint32_t>(width),
                     operation_attributes.output_memory_config);
  return {spec, spec, spec, spec};
}

Lwt2DOutputs create_lwt_2d_output_tensors(const Lwt2DParams &operation_attributes,
                                          const Lwt2DInputs &tensor_args) {
  if (tensor_args.preallocated_outputs.has_value()) {
    const auto &outputs = *tensor_args.preallocated_outputs;
    return {outputs[0], outputs[1], outputs[2], outputs[3]};
  }
  auto specs = compute_lwt_2d_output_specs(operation_attributes, tensor_args);
  return {
      ttnn::create_device_tensor(std::get<0>(specs), tensor_args.input.device()),
      ttnn::create_device_tensor(std::get<1>(specs), tensor_args.input.device()),
      ttnn::create_device_tensor(std::get<2>(specs), tensor_args.input.device()),
      ttnn::create_device_tensor(std::get<3>(specs), tensor_args.input.device()),
  };
}

tt::tt_metal::WorkloadDescriptor
create_ilwt_2d_workload(const Ilwt2DParams &operation_attributes, const Ilwt2DInputs &tensor_args,
                        ttnn::Tensor &tensor_return_value,
                        const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  return dispatch_scheme(operation_attributes.scheme_id, [&]<typename Scheme>() {
    if (auto flat = try_build_inverse_flat2d_workload<Scheme>(operation_attributes, tensor_args,
                                                              tensor_return_value, tensor_coords)) {
      return std::move(*flat);
    }
    return build_inverse_workload_2d<Scheme>(operation_attributes, tensor_args, tensor_return_value,
                                             tensor_coords);
  });
}

void validate_ilwt_2d(const Ilwt2DParams &operation_attributes, const Ilwt2DInputs &tensor_args) {
  validate_inverse_inputs_2d(operation_attributes, tensor_args);
}

tt::tt_metal::TensorSpec compute_ilwt_2d_output_spec(const Ilwt2DParams &operation_attributes,
                                                     const Ilwt2DInputs &tensor_args) {
  return output_spec_2d(logical_2d_shape(tensor_args.ll, "2D ILWT LL input"),
                        operation_attributes.output_height, operation_attributes.output_width,
                        operation_attributes.output_memory_config);
}

ttnn::Tensor create_ilwt_2d_output_tensor(const Ilwt2DParams &operation_attributes,
                                          const Ilwt2DInputs &tensor_args) {
  if (tensor_args.preallocated_output.has_value()) {
    return *tensor_args.preallocated_output;
  }
  return ttnn::create_device_tensor(compute_ilwt_2d_output_spec(operation_attributes, tensor_args),
                                    tensor_args.ll.device());
}

} // namespace detail

} // namespace ttwt::prim
