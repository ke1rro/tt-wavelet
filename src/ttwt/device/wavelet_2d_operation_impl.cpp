// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttwt/device/wavelet_2d_operation_impl.hpp"

#include <algorithm>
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
#include "ttwt/common/tiling_2d.hpp"
#include "ttwt/common/wavelet_host.hpp"
#include "ttwt/device/wavelet_program_utils.hpp"
#include "ttwt/device/wavelet_tensor_validation.hpp"
#include "ttwt/generated/wavelet_schemes/scheme_dispatch.hpp"
#include "ttwt/device/protocol/lwt_2d_config.hpp"
#include "ttwt/planner/plan_2d.hpp"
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
constexpr uint32_t kTileBytes = kTileHeight2D * kTileWidth2D * sizeof(float);
constexpr size_t kTensixRuntimeArgWordLimit = 4096;
constexpr size_t kTensixReservedRuntimeArgWords = 2;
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

constexpr uint32_t kFramesCb = tt::CBIndex::c_0;
constexpr uint32_t kReadyCb = tt::CBIndex::c_1;
constexpr uint32_t kRouteCb = tt::CBIndex::c_2;
constexpr uint32_t kDoneCb = tt::CBIndex::c_3;
constexpr uint32_t kFreeCb = tt::CBIndex::c_4;
constexpr uint32_t kReaderStagingCb = tt::CBIndex::c_5;
constexpr uint32_t kWriterStagingCb = tt::CBIndex::c_6;
constexpr uint32_t kReaderStagingBytes = 32U * 1024U;
constexpr uint32_t kWriterStagingBytes = 16U * 1024U;
constexpr uint32_t kReservedL1Bytes = 64U * 1024U;
constexpr uint32_t kSemArrive = 0;
constexpr uint32_t kSemGo = 1;
constexpr const char *kReaderKernel = "dataflow/lwt_2d_reader.cpp";
constexpr const char *kWriterKernel = "dataflow/lwt_2d_writer.cpp";
constexpr const char *kComputeKernel = "compute/lwt_compute.cpp";

// Bytes of one frame set: the sets share a CB of 16 B pages (at most 65535 pages).
[[nodiscard]] uint64_t set_budget_2d(const uint32_t available_l1_bytes, const uint32_t sets) {
  const uint64_t fixed = kReservedL1Bytes + kReaderStagingBytes + kWriterStagingBytes;
  if (available_l1_bytes <= fixed + 64U * 1024U) {
    return 0;
  }
  constexpr uint64_t kMaxFramesBytes =
      uint64_t{65535} * frame_protocol::kPageElements * sizeof(float);
  return std::min<uint64_t>(available_l1_bytes - fixed, kMaxFramesBytes) / sets;
}

// Two frame sets overlap a chunk's I/O with the previous chunk's compute. Rows too wide for two
// sets run with one.
template <typename PlanPasses>
[[nodiscard]] uint32_t plan_frame_sets(const uint32_t available_l1_bytes, PlanPasses &&plan) {
  for (const uint32_t sets : {2U, 1U}) {
    if (plan(set_budget_2d(available_l1_bytes, sets))) {
      return sets;
    }
  }
  return 0;
}

// Inputs may live in DRAM or L1 (the reader keeps one accessor per input); the writer and the
// intermediate are DRAM-only.
[[nodiscard]] bool tile_interleaved(const ttnn::Tensor &tensor) {
  const auto *buffer = tensor.buffer();
  return buffer != nullptr &&
         tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED &&
         tensor.layout() == ttnn::Layout::TILE && buffer->page_size() == kTileBytes;
}

[[nodiscard]] bool dram_interleaved(const ttnn::Tensor &tensor) {
  return tile_interleaved(tensor) &&
         tensor.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM;
}

// Horizontal pass: rows per chunk divide 16 so a chunk stays in one face-row band. Prefer the
// largest count that fits the set budget and still gives every core kMinChunks chunks.
//
// Each chunk pays a fixed per-route cost, so small images then stack more rows while that adds no
// frame blocks. The forward stacks only until one chunk per core covers the image, since its
// reader builds every row's x extension; the inverse stacks up to 8 rows, which also leaves fewer
// cores to synchronize.
template <typename MakeRows>
[[nodiscard]] std::optional<AxisFramePlan>
pick_rows_plan(MakeRows &&make_rows, const uint32_t height, const uint32_t cores,
               const uint64_t budget, const bool inverse) {
  constexpr uint32_t kMinChunks = 2;
  constexpr uint32_t kMaxRows = 8; // more, smaller chunks pipeline better than 16-row ones
  const uint32_t target = std::max<uint32_t>(1, height / std::max<uint32_t>(1, cores * kMinChunks));
  std::optional<AxisFramePlan> picked;
  for (const uint32_t rows : {8U, 4U, 2U, 1U}) {
    if (rows > target && rows != 1U) {
      continue;
    }
    AxisFramePlan plan = make_rows(rows);
    if (uint64_t{plan.total_datums} * sizeof(float) <= budget) {
      picked = std::move(plan);
      break;
    }
  }
  if (!picked) {
    return std::nullopt;
  }
  uint32_t limit = kMaxRows;
  if (!inverse) {
    limit = 1;
    while (limit < kMaxRows && tt::div_up(height, limit) > cores) {
      limit *= 2;
    }
  }
  for (uint32_t rows = picked->rows * 2; rows <= limit; rows *= 2) {
    AxisFramePlan plan = make_rows(rows);
    if (plan.block_count != picked->block_count ||
        uint64_t{plan.total_datums} * sizeof(float) > budget) {
      break;
    }
    picked = std::move(plan);
  }
  return picked;
}

// Vertical pass: y chunks per strip, enough for kMinUnits units per core. The forward, where this
// pass comes last, measured faster with a single wave of units once per-unit fixed costs dominate.
template <typename MakeStrips>
[[nodiscard]] std::optional<AxisFramePlan>
pick_strip_plan(MakeStrips &&make_strips, const size_t out_len, const uint32_t strip_planes,
                const uint32_t cores, const uint64_t budget, const size_t granule,
                const bool single_wave) {
  constexpr uint32_t kMinUnits = 2;
  const size_t max_chunks = std::max<size_t>(1, tt::div_up(out_len, granule));
  const size_t planes = std::max<uint32_t>(1, strip_planes);
  // At least two y chunks: whole-height units pipeline poorly.
  size_t chunks = std::max<size_t>(2, tt::div_up(size_t{cores} * kMinUnits, planes));
  if (single_wave) {
    chunks = std::min(chunks, std::max<size_t>(2, cores / planes));
  }
  for (chunks = std::min(chunks, max_chunks);; ++chunks) {
    AxisFramePlan plan = make_strips(tt::div_up(out_len, chunks));
    if (uint64_t{plan.total_datums} * sizeof(float) <= budget) {
      return plan;
    }
    if (chunks >= max_chunks) {
      return std::nullopt;
    }
  }
}

struct Program2D {
  AxisFramePlan phase0;
  AxisFramePlan phase1;
  uint32_t phase0_items{0};
  uint32_t phase1_items{0};
  std::array<uint32_t, lwt_2d_config::kGeometryWords> geometry{};
  bool inverse{false};
  const char *scheme_header{};
  const char *scheme_type{};
  std::array<const tt::tt_metal::Buffer *, 4> inputs{};
  std::array<tt::tt_metal::Buffer *, 4> outputs{};
  uint32_t im_pages{0};
  uint32_t im_page_bytes{0};
  uint32_t frame_sets{2};
  // Forward x/y extension mode (the inverse reads coefficients and extends nothing).
  BoundaryMode boundary_mode{BoundaryMode::kSymmetric};
};

[[nodiscard]] std::vector<uint32_t> route_table_2d(const AxisFramePlan &plan) {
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
build_workload_2d(tt::tt_metal::distributed::MeshDevice &mesh_device, const Program2D &io,
                  const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  tt::tt_metal::WorkloadDescriptor workload;
  const auto &horizontal = io.inverse ? io.phase1 : io.phase0;
  const auto &vertical = io.inverse ? io.phase0 : io.phase1;
  const uint32_t worker_cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t active = std::min(worker_cores, std::max(io.phase0_items, io.phase1_items));
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device, active, "2D active core count exceeds the worker grid");
  const auto core_set = core_range_set(cores);
  // Pass 1 is interleaved (core k runs items k, k + cores, ...) so the cores' concurrent 64 B
  // intermediate accesses share DRAM rows. Pass 0 stays contiguous: interleaving slows the inverse.
  constexpr uint32_t interleave_mask = 0b10; // bit = pass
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
  const auto work0 = partition(io.phase0_items, interleave_mask & 1U);
  const auto work1 = partition(io.phase1_items, interleave_mask & 2U);

  auto intermediate = wavelet_program_utils::create_replicated_dram_pages(mesh_device, io.im_pages,
                                                                          io.im_page_bytes);
  tt::tt_metal::Buffer *im_buffer = intermediate->get_backing_buffer();
  workload.buffers.push_back({intermediate, im_buffer});

  const uint32_t set_datums = std::max(io.phase0.total_datums, io.phase1.total_datums);
  const uint32_t set_pages = set_datums / frame_protocol::kPageElements;
  const uint32_t set_bytes = set_datums * static_cast<uint32_t>(sizeof(float));
  const uint32_t l1_alignment =
      mesh_device.allocator()->get_alignment(tt::tt_metal::BufferType::L1);

  tt::tt_metal::ProgramDescriptor descriptor;
  add_cb(descriptor, core_set, kFramesCb, io.frame_sets * set_pages,
         frame_protocol::kPageElements * sizeof(float), false);
  for (const uint32_t cb : {kReadyCb, kDoneCb, kFreeCb}) {
    add_cb(descriptor, core_set, cb, io.frame_sets, l1_alignment, false);
  }
  add_cb(descriptor, core_set, kRouteCb, 1, l1_alignment, false);
  add_cb(descriptor, core_set, kReaderStagingCb, 1, kReaderStagingBytes, false);
  add_cb(descriptor, core_set, kWriterStagingCb, 1, kWriterStagingBytes, false);
  for (const uint32_t id : {kSemArrive, kSemGo}) {
    descriptor.semaphores.push_back(tt::tt_metal::SemaphoreDescriptor{
        .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = core_set, .initial_value = 0});
  }

  std::vector<uint32_t> reader_compile = {kReadyCb,
                                          kFreeCb,
                                          kFramesCb,
                                          kReaderStagingCb,
                                          kReaderStagingBytes,
                                          static_cast<uint32_t>(io.inverse),
                                          kSemArrive,
                                          kSemGo};
  // One accessor per input: the inverse bands may mix L1 and DRAM storage.
  for (const auto *input : io.inputs) {
    tt::tt_metal::TensorAccessorArgs(*input).append_to(reader_compile);
  }
  tt::tt_metal::TensorAccessorArgs(*im_buffer).append_to(reader_compile);
  reader_compile.push_back(io.im_page_bytes);
  reader_compile.push_back(static_cast<uint32_t>(io.boundary_mode));
  std::vector<uint32_t> writer_compile = {kDoneCb,
                                          kFreeCb,
                                          kFramesCb,
                                          kWriterStagingCb,
                                          kWriterStagingBytes,
                                          static_cast<uint32_t>(io.inverse),
                                          kSemArrive};
  tt::tt_metal::TensorAccessorArgs(*io.outputs[0]).append_to(writer_compile);
  tt::tt_metal::TensorAccessorArgs(*im_buffer).append_to(writer_compile);
  writer_compile.push_back(io.im_page_bytes);

  std::vector<uint32_t> io_common(io.geometry.begin(), io.geometry.end());
  io_common[lwt_2d_config::kItemStride0] = item_stride(0);
  io_common[lwt_2d_config::kItemStride1] = item_stride(1);
  io_common.insert(io_common.end(), horizontal.chunk_words.begin(),
                   horizontal.chunk_words.begin() + lwt_2d_config::kChunkWords);
  io_common.insert(io_common.end(), vertical.chunk_words.begin(), vertical.chunk_words.end());

  tt::tt_metal::KernelDescriptor reader;
  reader.kernel_source = ttwt::detail::runtime_resources::kernel_path(kReaderKernel);
  reader.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(reader);
  reader.core_ranges = core_set;
  reader.compile_time_args = std::move(reader_compile);
  reader.common_runtime_args = io_common;
  reader.config = tt::tt_metal::ReaderConfigDescriptor{};

  tt::tt_metal::KernelDescriptor writer;
  writer.kernel_source = ttwt::detail::runtime_resources::kernel_path(kWriterKernel);
  writer.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(writer);
  writer.core_ranges = core_set;
  writer.compile_time_args = std::move(writer_compile);
  writer.common_runtime_args = io_common;
  writer.config = tt::tt_metal::WriterConfigDescriptor{};

  tt::tt_metal::KernelDescriptor compute;
  compute.kernel_source = ttwt::detail::runtime_resources::kernel_path(kComputeKernel);
  compute.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(compute);
  compute.core_ranges = core_set;
  compute.compile_time_args = {kFramesCb, kReadyCb, kRouteCb, kDoneCb};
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
  compute.defines.emplace_back("LWT_PHASES", "2");
  compute.defines.emplace_back("LWT_PHASE0_STRIDE", std::to_string(io.phase0.sample_width));
  compute.defines.emplace_back("LWT_PHASE1_STRIDE", std::to_string(io.phase1.sample_width));
  std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
      NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
  unpack_to_dest_mode[kFramesCb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;
  compute.config = tt::tt_metal::ComputeConfigDescriptor{
      .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
      .fp32_dest_acc_en = true,
      .unpack_to_dest_mode = unpack_to_dest_mode,
  };
  std::vector<uint32_t> compute_common = route_table_2d(io.phase0);
  const auto table1 = route_table_2d(io.phase1);
  TT_FATAL(table1.size() == compute_common.size(), "2D passes disagree on the route count");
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
    reader_args.push_back(io.frame_sets);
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
    const size_t reader_words = io_common.size() + reader.runtime_args.back().second.size();
    TT_FATAL(reader_words + kTensixReservedRuntimeArgWords <= kTensixRuntimeArgWordLimit,
             "2D DWT needs {} vertical chunks per strip, over the Tensix runtime-argument limit",
             vertical.chunk_count);

    tt::tt_metal::KernelDescriptor::RTArgList writer_args;
    for (auto *output : io.outputs) {
      writer_args.push_back(output);
    }
    writer_args.push_back(im_buffer);
    writer_args.push_back(work0[index].chunk_begin);
    writer_args.push_back(work0[index].chunk_count);
    writer_args.push_back(work1[index].chunk_begin);
    writer_args.push_back(work1[index].chunk_count);
    writer_args.push_back(io.frame_sets);
    writer_args.push_back(set_bytes);
    writer_args.push_back(static_cast<uint32_t>(coordinator.x));
    writer_args.push_back(static_cast<uint32_t>(coordinator.y));
    writer.emplace_runtime_args(core, writer_args);

    tt::tt_metal::KernelDescriptor::RTArgList compute_args;
    compute_args.push_back(work0[index].chunk_count);
    compute_args.push_back(io.frame_sets);
    compute_args.push_back(set_pages);
    compute_args.push_back(work1[index].chunk_count);
    compute.emplace_runtime_args(core, compute_args);
  }
  descriptor.kernels.push_back(std::move(reader));
  descriptor.kernels.push_back(std::move(compute));
  descriptor.kernels.push_back(std::move(writer));
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "2D wavelet workload has no mesh coordinate range");
  return workload;
}

[[nodiscard]] uint32_t left_pad_2d(const LiftingForwardPlan &plan) {
  return plan.preprocess_layout.pad_config.left;
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor build_forward_workload_2d(
    const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args,
    std::tuple<ttnn::Tensor, ttnn::Tensor, ttnn::Tensor, ttnn::Tensor> &outputs,
    const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.input.device();
  const Logical2DShape shape = logical_2d_shape(tensor_args.input, "2D DWT input");
  TT_FATAL(tile_interleaved(tensor_args.input) && dram_interleaved(std::get<0>(outputs)) &&
               dram_interleaved(std::get<1>(outputs)) && dram_interleaved(std::get<2>(outputs)) &&
               dram_interleaved(std::get<3>(outputs)),
           "2D DWT requires an FP32 TILE interleaved input and DRAM-interleaved outputs");
  const uint32_t H = shape.height;
  const uint32_t W = shape.width;
  const auto signal = [](const uint32_t length) {
    return SignalBuffer{
        .length = length, .stick_width = kStickWidth, .element_size_bytes = sizeof(float)};
  };
  const LiftingForwardPlan y_plan =
      make_forward_lifting_plan<Scheme>(signal(H), operation_attributes.boundary_mode);
  const LiftingForwardPlan x_plan =
      make_forward_lifting_plan<Scheme>(signal(W), operation_attributes.boundary_mode);
  TT_FATAL(frame_plan_supported(y_plan) && frame_plan_supported(x_plan),
           "2D DWT input {}x{} is too small for {}: a lifting step needs more samples than one "
           "split stream holds",
           H, W, Scheme::name);
  const Logical2DShape band = logical_2d_shape(std::get<0>(outputs), "2D DWT LL output");
  const uint32_t cx = checked_u32(x_plan.output_length, "2D cx");
  const uint32_t cy = checked_u32(y_plan.output_length, "2D cy");
  TT_FATAL(band.height == cy && band.width == cx && band.batch_count == shape.batch_count,
           "2D DWT output bands {}x{} (batch {}) do not match the planned {}x{} (batch {})",
           band.height, band.width, band.batch_count, cy, cx, shape.batch_count);
  const uint32_t images = checked_u32(shape.batch_count, "2D batch");
  const uint32_t cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t strips = tt::div_up(cx, lwt_2d_config::kStrip);
  std::optional<AxisFramePlan> rows;
  std::optional<AxisFramePlan> cols;
  const uint32_t frame_sets =
      plan_frame_sets(operation_attributes.available_l1_bytes, [&](const uint64_t budget) {
        rows = pick_rows_plan(
            [&](const uint32_t r) {
              return make_forward_axis_plan(x_plan, Scheme::delay_even, Scheme::delay_odd,
                                            x_plan.output_length, 1, r);
            },
            H, cores, budget, /*inverse=*/false);
        cols = pick_strip_plan(
            [&](const size_t len) {
              return make_forward_axis_plan(y_plan, Scheme::delay_even, Scheme::delay_odd, len,
                                            lwt_2d_config::kStrip, 1);
            },
            y_plan.output_length, 2U * strips, cores, budget, 32, /*single_wave=*/true);
        return rows && cols && rows->chunk_count == 1;
      });
  TT_FATAL(frame_sets != 0, "2D DWT input {}x{} does not fit the per-core L1 frame budget", H, W);
  constexpr size_t expected_routes = executable_step_count<Scheme>() - 1U;
  TT_FATAL(rows->routes.size() == expected_routes && cols->routes.size() == expected_routes,
           "2D DWT planner produced {}/{} routes, but the kernel ABI requires {}",
           rows->routes.size(), cols->routes.size(), expected_routes);
  // The reader builds the x extension from interior samples, so every interior split index must
  // lie inside the stored initial intervals.
  const uint32_t lpx = left_pad_2d(x_plan);
  const uint32_t *words = rows->chunk_words.data();
  const auto covers = [](const uint32_t begin, const uint32_t length, const uint32_t lo,
                         const uint32_t hi) {
    return lo >= hi || (begin <= lo && hi <= begin + length);
  };
  if (!covers(words[frame_protocol::kInitBegin0], words[frame_protocol::kInitLength0],
              (lpx + 1) / 2, (lpx + W + 1) / 2) ||
      !covers(words[frame_protocol::kInitBegin1], words[frame_protocol::kInitLength1], lpx / 2,
              (lpx + W) / 2)) {
    TT_THROW("2D DWT width {} is too small for {}: the x extension reaches past the stored samples",
             W, Scheme::name);
  }
  Program2D io;
  io.phase0 = std::move(*rows);
  io.phase1 = std::move(*cols);
  io.inverse = false;
  io.frame_sets = frame_sets;
  io.boundary_mode = operation_attributes.boundary_mode;
  // Smooth mode extends y from the row-transformed x[0] - x[1] and x[H - 1] - x[H - 2], two extra
  // pass-0 rows: extrapolating the transformed rows themselves amplifies their rounding error.
  const uint32_t difference_rows = io.boundary_mode == BoundaryMode::kSmooth && H > 1 ? 2U : 0U;
  const uint32_t items0 =
      tt::div_up(H, io.phase0.rows) + tt::div_up(difference_rows, io.phase0.rows);
  const uint32_t items1 = 2U * strips * io.phase1.chunk_count;
  io.phase0_items = images * items0;
  io.phase1_items = images * items1;
  io.geometry[lwt_2d_config::kHeight] = H;
  io.geometry[lwt_2d_config::kWidth] = W;
  io.geometry[lwt_2d_config::kImageTilesPerRow] = tt::div_up(W, 32U);
  io.geometry[lwt_2d_config::kBandTilesPerRow] = tt::div_up(cx, 32U);
  io.geometry[lwt_2d_config::kRowsPerChunk] = io.phase0.rows;
  io.geometry[lwt_2d_config::kRowPitch] = io.phase0.pitch_datums;
  io.geometry[lwt_2d_config::kLeftPadX] = lpx;
  io.geometry[lwt_2d_config::kLeftPadY] = left_pad_2d(y_plan);
  io.geometry[lwt_2d_config::kStrips] = strips;
  io.geometry[lwt_2d_config::kVerticalChunks] = io.phase1.chunk_count;
  io.geometry[lwt_2d_config::kRowCount] = H;
  io.geometry[lwt_2d_config::kParityRows] = tt::div_up(H, 2U);
  io.scheme_header = Scheme::compute_scheme_header;
  io.scheme_type = Scheme::compute_scheme_type;
  io.inputs = {tensor_args.input.buffer(), tensor_args.input.buffer(), tensor_args.input.buffer(),
               tensor_args.input.buffer()};
  io.outputs = {std::get<0>(outputs).buffer(), std::get<1>(outputs).buffer(),
                std::get<2>(outputs).buffer(), std::get<3>(outputs).buffer()};
  const uint32_t im_pages_per_image = 2U * strips * 2U;
  io.im_pages = images * im_pages_per_image;
  io.geometry[lwt_2d_config::kItemsPerImage0] = items0;
  io.geometry[lwt_2d_config::kItemsPerImage1] = items1;
  io.geometry[lwt_2d_config::kImagePages] = tt::div_up(H, 32U) * tt::div_up(W, 32U);
  io.geometry[lwt_2d_config::kBandPages] = tt::div_up(cy, 32U) * tt::div_up(cx, 32U);
  io.geometry[lwt_2d_config::kImPagesPerImage] = im_pages_per_image;
  // Column pages hold one parity's strip rows, padded to an odd multiple of 8 KiB: pitches like
  // 128 / 256 / 320 KiB keep neighbouring pages on the same DRAM bank bits, so strips conflict.
  constexpr uint32_t kColumnPageGranule = 8192;
  const uint32_t column_page_granules = tt::div_up(
      tt::div_up(H + difference_rows, 2U) * lwt_2d_config::kStripBytes, kColumnPageGranule);
  io.im_page_bytes = (column_page_granules | 1U) * kColumnPageGranule;
  return build_workload_2d(mesh_device, io, tensor_coords);
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor
build_inverse_workload_2d(const Ilwt2DParams &operation_attributes, const Ilwt2DInputs &tensor_args,
                          ttnn::Tensor &output, const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.ll.device();
  // The inverse only undoes the lifting steps on the coefficients (no signal extension), so every
  // boundary mode runs the same program; the mode only shapes the plan through the forward trace.
  const Logical2DShape band = logical_2d_shape(tensor_args.ll, "2D ILWT LL input");
  TT_FATAL(tile_interleaved(tensor_args.ll) && tile_interleaved(tensor_args.lh) &&
               tile_interleaved(tensor_args.hl) && tile_interleaved(tensor_args.hh) &&
               dram_interleaved(output),
           "2D IDWT requires FP32 TILE interleaved bands and a DRAM-interleaved output");
  TT_FATAL(logical_2d_shape(output, "2D ILWT output").batch_count == band.batch_count,
           "2D IDWT output batch does not match the band batch {}", band.batch_count);
  const uint32_t images = checked_u32(band.batch_count, "2D batch");
  using InverseScheme = typename Scheme::inverse;
  const uint32_t H = operation_attributes.output_height;
  const uint32_t W = operation_attributes.output_width;
  const LiftingInversePlan y_inv =
      make_inverse_lifting_plan<Scheme>(H, band.height, operation_attributes.boundary_mode);
  const LiftingInversePlan x_inv =
      make_inverse_lifting_plan<Scheme>(W, band.width, operation_attributes.boundary_mode);
  TT_FATAL(frame_plan_supported(y_inv.forward_trace) && frame_plan_supported(x_inv.forward_trace),
           "2D IDWT output {}x{} is too small for {}: a lifting step needs more samples than one "
           "split stream holds",
           H, W, InverseScheme::name);
  const uint32_t cx = band.width;
  const uint32_t cores = wavelet_program_utils::worker_core_count(
      mesh_device, "2D wavelet transforms require at least one worker core");
  const uint32_t strips = tt::div_up(cx, lwt_2d_config::kStrip);
  std::optional<AxisFramePlan> cols;
  std::optional<AxisFramePlan> rows;
  const uint32_t frame_sets =
      plan_frame_sets(operation_attributes.available_l1_bytes, [&](const uint64_t budget) {
        cols = pick_strip_plan(
            [&](const size_t len) {
              return make_inverse_axis_plan(y_inv, Scheme::delay_even, Scheme::delay_odd, len,
                                            lwt_2d_config::kStrip, 1);
            },
            H, 2U * strips, cores, budget, 64, /*single_wave=*/false);
        rows = pick_rows_plan(
            [&](const uint32_t r) {
              return make_inverse_axis_plan(x_inv, Scheme::delay_even, Scheme::delay_odd, W, 1, r);
            },
            H, cores, budget, /*inverse=*/true);
        return rows && cols && rows->chunk_count == 1;
      });
  TT_FATAL(frame_sets != 0, "2D IDWT output {}x{} does not fit the per-core L1 frame budget", H, W);
  constexpr size_t expected_routes = executable_step_count<InverseScheme>() - 2U;
  TT_FATAL(rows->routes.size() == expected_routes && cols->routes.size() == expected_routes,
           "2D IDWT planner produced {}/{} routes, but the kernel ABI requires {}",
           rows->routes.size(), cols->routes.size(), expected_routes);
  // Rows of coefficients are DMAed straight into the frames in whole 64 B runs: frame datum and
  // coefficient index must agree mod 16, and the runs must stay inside the intermediate row.
  const uint32_t *words = rows->chunk_words.data();
  for (const uint32_t stream : {0U, 1U}) {
    const uint32_t begin =
        words[stream == 0 ? frame_protocol::kInitBegin0 : frame_protocol::kInitBegin1];
    const uint32_t length =
        words[stream == 0 ? frame_protocol::kInitLength0 : frame_protocol::kInitLength1];
    const uint32_t datum =
        words[stream == 0 ? frame_protocol::kInitDatum0 : frame_protocol::kInitDatum1];
    if ((datum - begin) % 16 != 0 || datum < begin % 16 ||
        tt::round_up(begin + length, 16U) > strips * lwt_2d_config::kStrip) {
      TT_THROW("2D IDWT output width {} is not supported for {}: coefficient rows do not align "
               "with the frame layout",
               W, InverseScheme::name);
    }
  }
  Program2D io;
  io.phase0 = std::move(*cols);
  io.phase1 = std::move(*rows);
  io.inverse = true;
  io.frame_sets = frame_sets;
  const uint32_t items0 = 2U * strips * io.phase0.chunk_count;
  const uint32_t items1 = tt::div_up(H, io.phase1.rows);
  io.phase0_items = images * items0;
  io.phase1_items = images * items1;
  io.geometry[lwt_2d_config::kHeight] = H;
  io.geometry[lwt_2d_config::kWidth] = W;
  io.geometry[lwt_2d_config::kImageTilesPerRow] = tt::div_up(W, 32U);
  io.geometry[lwt_2d_config::kBandTilesPerRow] = tt::div_up(cx, 32U);
  io.geometry[lwt_2d_config::kRowsPerChunk] = io.phase1.rows;
  io.geometry[lwt_2d_config::kRowPitch] = io.phase1.pitch_datums;
  io.geometry[lwt_2d_config::kLeftPadX] = left_pad_2d(x_inv.forward_trace);
  io.geometry[lwt_2d_config::kLeftPadY] = left_pad_2d(y_inv.forward_trace);
  io.geometry[lwt_2d_config::kStrips] = strips;
  io.geometry[lwt_2d_config::kVerticalChunks] = io.phase0.chunk_count;
  io.geometry[lwt_2d_config::kRowCount] = H;
  io.geometry[lwt_2d_config::kParityRows] = tt::div_up(H, 2U);
  io.scheme_header = InverseScheme::compute_scheme_header;
  io.scheme_type = InverseScheme::compute_scheme_type;
  io.inputs = {tensor_args.ll.buffer(), tensor_args.lh.buffer(), tensor_args.hl.buffer(),
               tensor_args.hh.buffer()};
  io.outputs = {output.buffer(), output.buffer(), output.buffer(), output.buffer()};
  // Column-blocked intermediate: a page holds im_row_block rows of one plane's im_col_block strips,
  // so pass 0's consecutive 64 B row writes sit im_col_block * 64 B apart and share DRAM rows.
  constexpr uint32_t im_row_block = 32;
  const uint32_t im_col_block = std::min<uint32_t>(16U, strips);
  io.geometry[lwt_2d_config::kImColBlock] = im_col_block;
  io.geometry[lwt_2d_config::kImRowBlock] = im_row_block;
  const uint32_t im_pages_per_image =
      2U * tt::div_up(strips, im_col_block) * lwt_2d_config::im_row_block_stride(H, im_row_block);
  io.im_pages = images * im_pages_per_image;
  io.geometry[lwt_2d_config::kItemsPerImage0] = items0;
  io.geometry[lwt_2d_config::kItemsPerImage1] = items1;
  io.geometry[lwt_2d_config::kImagePages] = tt::div_up(H, 32U) * tt::div_up(W, 32U);
  io.geometry[lwt_2d_config::kBandPages] = tt::div_up(band.height, 32U) * tt::div_up(cx, 32U);
  io.geometry[lwt_2d_config::kImPagesPerImage] = im_pages_per_image;
  io.im_page_bytes = im_row_block * im_col_block * lwt_2d_config::kStripBytes;
  return build_workload_2d(mesh_device, io, tensor_coords);
}

} // namespace

namespace detail {

tt::tt_metal::WorkloadDescriptor
create_lwt_2d_workload(const Lwt2DParams &operation_attributes, const Lwt2DInputs &tensor_args,
                       Lwt2DOutputs &tensor_return_value,
                       const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  return dispatch_scheme(operation_attributes.scheme_id, [&]<typename Scheme>() {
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
