// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttwt/device/wavelet_1d_operation_impl.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tt_stl/assert.hpp>
#include <utility>
#include <vector>

#include "tt-logger/tt-logger.hpp"
#include "tt-metalium/allocator.hpp"
#include "tt-metalium/buffer.hpp"
#include "tt-metalium/circular_buffer_constants.h"
#include "tt-metalium/core_coord.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/math.hpp"
#include "tt-metalium/program_descriptors.hpp"
#include "tt-metalium/tensor_accessor_args.hpp"
#include "tt-metalium/tile.hpp"
#include "tt-metalium/workload_descriptor.hpp"
#include "ttwt/common/storage_contract.hpp"
#include "ttwt/common/wavelet_host.hpp"
#include "ttwt/device/protocol/lwt_config.hpp"
#include "ttwt/device/wavelet_program_utils.hpp"
#include "ttwt/device/wavelet_tensor_validation.hpp"
#include "ttwt/generated/wavelet_schemes/scheme_dispatch.hpp"
#include "ttwt/planner/frame_plan.hpp"
#include "ttwt/planner/inverse_plan.hpp"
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

constexpr const char *kLwtReaderKernelPath = "dataflow/lwt_reader.cpp";
constexpr const char *kLwtWriterKernelPath = "dataflow/lwt_writer.cpp";
constexpr const char *kLwtComputeKernelPath = "compute/lwt_compute.cpp";

constexpr size_t kTensixRuntimeArgWordLimit = 4096;
constexpr size_t kTensixReservedRuntimeArgWords = 2;
// Inverse interleave staging: TRISC2 fills slots of this many sticks, the writer drains them.
constexpr uint32_t kIlwtSlotSticks = 24;
constexpr uint32_t kIlwtSlots = 4;
constexpr uint32_t kIlwtJobBytes = 32;
// Share of each chunk's output sticks that TRISC2 interleaves, in 1/256 (the writer does the rest).
#ifndef TTWT_ILWT_TRISC2_SHARE
#define TTWT_ILWT_TRISC2_SHARE 160
#endif
constexpr uint32_t kIlwtTrisc2Share = TTWT_ILWT_TRISC2_SHARE;
// Share of each forward chunk's bulk input range that the writer deinterleaves, in 1/256.
#ifndef TTWT_LWT_WRITER_SHARE
#define TTWT_LWT_WRITER_SHARE 128
#endif
constexpr uint32_t kLwtWriterShare = TTWT_LWT_WRITER_SHARE;

// A 1D device tensor is flat ([W] or [B,1,1,W]: one page per batch item, held by a single DRAM
// bank) or paged ([S,P] or [B,1,S,P]: P values per page, P a multiple of 32, pages interleaved
// across the DRAM banks). page_width is 0 for flat tensors.
struct Logical1DShape {
  uint32_t batch_count{1};
  uint32_t length{0};
  bool rank_four{false};
  uint32_t page_width{0};
};

[[nodiscard]] uint32_t paged_width(const uint32_t width, const char *tensor_name) {
  TT_FATAL(width >= kStickWidth && width % kStickWidth == 0,
           "{} paged shape requires a page width that is a positive multiple of {}, got {}",
           tensor_name, kStickWidth, width);
  TT_FATAL(width <= kMaxPageWidth, "{} page width {} exceeds the supported maximum {}", tensor_name,
           width, kMaxPageWidth);
  return width;
}

[[nodiscard]] Logical1DShape logical_1d_shape(const ttnn::Tensor &tensor, const char *tensor_name) {
  const auto &shape = tensor.logical_shape();
  if (shape.rank() == 2) {
    const uint32_t width = paged_width(shape[1], tensor_name);
    return Logical1DShape{
        .batch_count = 1,
        .length = checked_u32(static_cast<uint64_t>(shape[0]) * width, tensor_name),
        .rank_four = false,
        .page_width = width,
    };
  }
  if (shape.rank() == 1) {
    return Logical1DShape{
        .batch_count = 1,
        .length = checked_u32(shape[0], tensor_name),
        .rank_four = false,
    };
  }
  TT_FATAL(shape.rank() == 4, "{} must have shape [S,P], [W], [B,1,S,P], or [B,1,1,W], got rank {}",
           tensor_name, shape.rank());
  TT_FATAL(shape[0] > 0, "{} batch dimension must be positive", tensor_name);
  TT_FATAL(shape[1] == 1, "{} requires C == 1, got {}", tensor_name, shape[1]);
  if (shape[2] != 1) {
    const uint32_t width = paged_width(shape[3], tensor_name);
    return Logical1DShape{
        .batch_count = checked_u32(shape[0], "1D wavelet batch count"),
        .length = checked_u32(static_cast<uint64_t>(shape[2]) * width, tensor_name),
        .rank_four = true,
        .page_width = width,
    };
  }
  return Logical1DShape{
      .batch_count = checked_u32(shape[0], "1D wavelet batch count"),
      .length = checked_u32(shape[3], tensor_name),
      .rank_four = true,
  };
}

// The forward input's signal length: the whole flat tensor, or for a paged tensor the
// input_length leading values (default all S * P), which must reach into the last page.
[[nodiscard]] Logical1DShape forward_input_shape(const ttnn::Tensor &tensor,
                                                 const std::optional<uint32_t> &input_length,
                                                 const char *tensor_name) {
  Logical1DShape shape = logical_1d_shape(tensor, tensor_name);
  if (!input_length.has_value()) {
    return shape;
  }
  // [B,1,1,W] is flat unless a shorter valid length identifies a padded page.
  if (shape.rank_four && shape.page_width == 0 && *input_length < shape.length) {
    shape.page_width = paged_width(shape.length, tensor_name);
  }
  if (shape.page_width == 0) {
    TT_FATAL(*input_length == shape.length,
             "{} input_length {} must equal the flat tensor length {}", tensor_name, *input_length,
             shape.length);
    return shape;
  }
  TT_FATAL(*input_length <= shape.length && shape.length - *input_length < shape.page_width,
           "{} input_length {} must lie in the last page of the paged tensor ({} values, {} per "
           "page)",
           tensor_name, *input_length, shape.length, shape.page_width);
  shape.length = *input_length;
  return shape;
}

[[nodiscard]] Logical1DShape inverse_input_shape(const ttnn::Tensor &tensor,
                                                 const Ilwt1DParams &params) {
  Logical1DShape shape = logical_1d_shape(tensor, "IDWT approximation");
  // Preserve the flat interpretation for canonical and stick-padded coefficients.
  // A larger tail in [B,1,1,P] can only come from a single wider page.
  if (shape.rank_four && shape.page_width == 0) {
    const uint32_t valid = dwt_coefficient_length(params.original_length, params.scheme_id);
    if (shape.length >= valid && shape.length - valid >= kStickWidth) {
      shape.page_width = paged_width(shape.length, "IDWT approximation");
    }
  }
  return shape;
}

// Coefficients may carry up to one page of unused tail values (one stick for flat tensors, which
// accepts a flattened stick-native output).
[[nodiscard]] uint32_t coefficient_page_width(const Logical1DShape &shape) {
  return shape.page_width != 0 ? shape.page_width : kStickWidth;
}

[[nodiscard]] uint32_t pages_per_batch_item(const ttnn::Tensor &tensor, const uint32_t batch_count,
                                            const char *tensor_name) {
  TT_FATAL(batch_count > 0, "{} batch count must be positive", tensor_name);
  const uint64_t physical_bytes = static_cast<uint64_t>(tensor.physical_volume()) * sizeof(float);
  TT_FATAL(physical_bytes % batch_count == 0,
           "{} physical volume is not divisible by its batch count", tensor_name);
  const uint64_t bytes_per_batch = physical_bytes / batch_count;
  const uint32_t page_size = tensor.buffer()->page_size();
  TT_FATAL(page_size > 0 && bytes_per_batch % page_size == 0,
           "{} physical batch stride {} bytes is not page aligned to {} bytes", tensor_name,
           bytes_per_batch, page_size);
  return checked_u32(bytes_per_batch / page_size, "1D wavelet pages per batch item");
}

void add_circular_buffer(tt::tt_metal::ProgramDescriptor &descriptor,
                         const tt::tt_metal::CoreRangeSet &cores, const uint32_t cb_index,
                         const uint32_t entry_count, const uint32_t page_bytes) {
  descriptor.cbs.push_back(tt::tt_metal::CBDescriptor{
      .total_size = entry_count * page_bytes,
      .core_ranges = cores,
      .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
          .buffer_index = static_cast<uint8_t>(cb_index),
          .data_format = kDataFormat,
          .page_size = page_bytes,
      }}},
  });
}

void validate_1d_tensor(const ttnn::Tensor &tensor, const char *tensor_name) {
  wavelet_tensor_validation::validate_device_tensor(tensor, tensor_name);
  TT_FATAL(tensor.layout() == ttnn::Layout::ROW_MAJOR, "{} must use ROW_MAJOR layout", tensor_name);
  const Logical1DShape shape = logical_1d_shape(tensor, tensor_name);
  TT_FATAL(shape.length > 0, "{} must be non-empty", tensor_name);
  validate_input_memory_config(tensor.memory_config(), tensor_name);

  const uint64_t physical_bytes = static_cast<uint64_t>(tensor.physical_volume()) * sizeof(float);
  TT_FATAL(tensor.buffer()->size() >= physical_bytes,
           "{} physical buffer has {} bytes but the physical volume requires at least {} bytes",
           tensor_name, tensor.buffer()->size(), physical_bytes);
}

// Outputs are paged with the input's page width, or 32-value (128 B) pages for flat inputs.
[[nodiscard]] tt::tt_metal::TensorSpec output_spec_1d(const Logical1DShape &input_shape,
                                                      const uint32_t length,
                                                      const ttnn::MemoryConfig &memory_config) {
  const uint32_t width = coefficient_page_width(input_shape);
  const uint32_t page_count = checked_u32(tt::div_up(length, width), "1D wavelet output pages");
  const ttnn::Shape output_shape =
      input_shape.rank_four ? ttnn::Shape({input_shape.batch_count, 1, page_count, width})
                            : ttnn::Shape({page_count, width});
  return tt::tt_metal::TensorSpec(
      output_shape, tt::tt_metal::TensorLayout(ttnn::DataType::FLOAT32,
                                               tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                               memory_config, tt::tt_metal::Alignment{width}));
}

void validate_preallocated_output(const ttnn::Tensor &output,
                                  const tt::tt_metal::TensorSpec &expected_spec,
                                  const tt::tt_metal::distributed::MeshDevice *expected_device,
                                  const char *output_name) {
  validate_1d_tensor(output, output_name);
  wavelet_tensor_validation::validate_preallocated_output_placement(output, expected_device,
                                                                    output_name);
  TT_FATAL(output.logical_shape() == expected_spec.logical_shape(),
           "{} logical shape does not match the wavelet output specification", output_name);
  TT_FATAL(output.tensor_spec().compute_page_size_bytes() ==
               expected_spec.compute_page_size_bytes(),
           "{} page size {} does not match the required {} bytes", output_name,
           output.tensor_spec().compute_page_size_bytes(), expected_spec.compute_page_size_bytes());
  TT_FATAL(output.buffer()->size() >= expected_spec.compute_packed_buffer_size_bytes(),
           "{} buffer has {} bytes but requires at least {} bytes", output_name,
           output.buffer()->size(), expected_spec.compute_packed_buffer_size_bytes());
}

constexpr uint32_t kFramesCb = tt::CBIndex::c_0;
constexpr uint32_t kReadyCb = tt::CBIndex::c_1;
constexpr uint32_t kRouteCb = tt::CBIndex::c_2;
constexpr uint32_t kDoneCb = tt::CBIndex::c_3;
constexpr uint32_t kFreeCb = tt::CBIndex::c_4;
constexpr uint32_t kStagingCb = tt::CBIndex::c_5;
constexpr uint32_t kReaderConfigCb = tt::CBIndex::c_6;
constexpr uint32_t kWriterConfigCb = tt::CBIndex::c_7;
constexpr uint32_t kInputCacheCb = tt::CBIndex::c_8;
constexpr uint32_t kInterleaveCb = tt::CBIndex::c_9;
constexpr uint32_t kJobCb = tt::CBIndex::c_10;
constexpr uint32_t kOwnInterleaveCb = tt::CBIndex::c_11;
constexpr uint32_t kPartCb = tt::CBIndex::c_12;
constexpr uint32_t kStagingBytes = 4U * 1024U + 256U; // 4 KiB DMA piece + 256 B reader slack
constexpr uint32_t kReservedL1Bytes = 64U * 1024U;

// Frame sets in flight: with three, the reader fills one chunk while compute and the writer work on
// the two before it.
#ifndef TTWT_1D_FRAME_SETS
#define TTWT_1D_FRAME_SETS 3
#endif
[[nodiscard]] uint32_t frame_sets() { return TTWT_1D_FRAME_SETS; }

// Chunks per core: enough to overlap the pipeline stages, but each chunk must be long enough to
// amortize its fixed per-route and per-chunk costs. The inverse also caps chunk length.
[[nodiscard]] uint32_t chunks_per_core(const uint32_t sets, const bool inverse,
                                       const size_t samples_per_core, const size_t routes) {
  if (sets < 2) {
    return 1;
  }
  constexpr uint32_t kMinChunks = 8;
  constexpr size_t kInverseChunkSamples = 8192;
  const uint32_t policy = inverse
                              ? static_cast<uint32_t>(std::max<size_t>(
                                    kMinChunks, tt::div_up(samples_per_core, kInverseChunkSamples)))
                              : kMinChunks;
  const size_t min_chunk_samples = inverse ? 64U * (routes + 8U) : 12288U;
  return static_cast<uint32_t>(
      std::clamp<size_t>(tt::div_up(samples_per_core, min_chunk_samples), 1, policy));
}

[[nodiscard]] uint64_t frames_budget(const uint32_t available_l1_bytes) {
  TT_FATAL(available_l1_bytes > kReservedL1Bytes + 64U * 1024U,
           "1D DWT needs more free L1 than the {} bytes available", available_l1_bytes);
  // The frames CB uses 16 B pages and a CB holds at most 65535 pages.
  constexpr uint64_t kMaxFramesBytes =
      uint64_t{65535} * frame_protocol::kPageElements * sizeof(float);
  return std::min<uint64_t>(uint64_t{available_l1_bytes} - kReservedL1Bytes, kMaxFramesBytes);
}

struct ProgramInputs {
  const tt::tt_metal::Buffer *input0{};
  const tt::tt_metal::Buffer *input1{};
  uint32_t input1_or_length{0};
  uint32_t input_length_or_left_pad{0};
  tt::tt_metal::Buffer *output0{};
  tt::tt_metal::Buffer *output1{};
  uint32_t left_pad{0};
  uint32_t boundary_mode{0};
  bool inverse{false};
  const char *scheme_header{};
  const char *scheme_type{};
};

[[nodiscard]] tt::tt_metal::ProgramDescriptor create_program_descriptor(
    const tt::tt_metal::CoreRangeSet &cores, const ProgramInputs &io, const FramePlan &plan,
    tt::tt_metal::Buffer *chunk_config, const std::vector<CoreChunkWork> &work,
    const uint32_t chunks_per_sample, const uint32_t input_pages_per_sample,
    const uint32_t output_pages_per_sample, const uint32_t l1_alignment_bytes) {
  tt::tt_metal::ProgramDescriptor descriptor;
  const uint32_t sets = frame_sets();
  const uint32_t set_pages = plan.total_datums / frame_protocol::kPageElements;
  const uint32_t set_bytes = plan.total_datums * static_cast<uint32_t>(sizeof(float));
  add_circular_buffer(descriptor, cores, kFramesCb, sets * set_pages,
                      frame_protocol::kPageElements * sizeof(float));
  for (const uint32_t cb : {kReadyCb, kDoneCb, kFreeCb}) {
    add_circular_buffer(descriptor, cores, cb, sets, l1_alignment_bytes);
  }
  add_circular_buffer(descriptor, cores, kRouteCb, 1, l1_alignment_bytes);
  // Two staging buffers of kStagingBytes each (see pipelined_pieces in the reader).
  add_circular_buffer(descriptor, cores, kStagingCb, 1, 2U * kStagingBytes);
  add_circular_buffer(descriptor, cores, kReaderConfigCb, 1,
                      device_protocol::kLwtChunkConfigPageBytes);
  add_circular_buffer(descriptor, cores, kWriterConfigCb, 1,
                      device_protocol::kLwtChunkConfigPageBytes);
  add_circular_buffer(descriptor, cores, kInputCacheCb, device_protocol::kLwtCacheStickCount,
                      device_protocol::kStickBytes);
  if (io.inverse) {
    add_circular_buffer(descriptor, cores, kInterleaveCb, kIlwtSlots,
                        kIlwtSlotSticks * device_protocol::kStickBytes);
    add_circular_buffer(descriptor, cores, kJobCb, sets, kIlwtJobBytes);
    add_circular_buffer(descriptor, cores, kOwnInterleaveCb, 1,
                        2U * kIlwtSlotSticks * device_protocol::kStickBytes);
  } else {
    // The writer's own input staging and its per-chunk token to the reader.
    add_circular_buffer(descriptor, cores, kOwnInterleaveCb, 1, 2U * kStagingBytes);
    add_circular_buffer(descriptor, cores, kPartCb, sets, l1_alignment_bytes);
  }

  std::vector<uint32_t> reader_compile_args = {
      kReaderConfigCb,  kInputCacheCb,
      kReadyCb,         kFreeCb,
      kFramesCb,        kStagingCb,
      kStagingBytes,    static_cast<uint32_t>(io.inverse),
      io.boundary_mode, io.input0->page_size(),
      kPartCb,          kLwtWriterShare,
  };
  tt::tt_metal::TensorAccessorArgs(*chunk_config).append_to(reader_compile_args);
  tt::tt_metal::TensorAccessorArgs(*io.input0).append_to(reader_compile_args);
  tt::tt_metal::TensorAccessorArgs(*io.input1).append_to(reader_compile_args);

  std::vector<uint32_t> writer_compile_args = {
      kWriterConfigCb,
      kDoneCb,
      kFreeCb,
      kFramesCb,
      kInterleaveCb,
      io.output0->page_size(),
      kIlwtSlotSticks,
      static_cast<uint32_t>(io.inverse),
      kJobCb,
      kOwnInterleaveCb,
      kIlwtTrisc2Share,
      kPartCb,
      kLwtWriterShare,
      kStagingBytes,
      io.input0->page_size(),
  };
  tt::tt_metal::TensorAccessorArgs(*chunk_config).append_to(writer_compile_args);
  tt::tt_metal::TensorAccessorArgs(*io.output0).append_to(writer_compile_args);
  tt::tt_metal::TensorAccessorArgs(*io.input0).append_to(writer_compile_args);

  std::vector<tt::tt_metal::UnpackToDestMode> unpack_to_dest_mode(
      NUM_CIRCULAR_BUFFERS, tt::tt_metal::UnpackToDestMode::Default);
  unpack_to_dest_mode[kFramesCb] = tt::tt_metal::UnpackToDestMode::UnpackToDestFp32;

  tt::tt_metal::KernelDescriptor reader_descriptor;
  reader_descriptor.kernel_source =
      ttwt::detail::runtime_resources::kernel_path(kLwtReaderKernelPath);
  reader_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(reader_descriptor);
  reader_descriptor.core_ranges = cores;
  reader_descriptor.compile_time_args = std::move(reader_compile_args);
  reader_descriptor.config = tt::tt_metal::ReaderConfigDescriptor{};

  tt::tt_metal::KernelDescriptor writer_descriptor;
  writer_descriptor.kernel_source =
      ttwt::detail::runtime_resources::kernel_path(kLwtWriterKernelPath);
  writer_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  add_runtime_resource_include_path(writer_descriptor);
  writer_descriptor.core_ranges = cores;
  writer_descriptor.compile_time_args = std::move(writer_compile_args);
  writer_descriptor.config = tt::tt_metal::WriterConfigDescriptor{};

  tt::tt_metal::KernelDescriptor compute_descriptor;
  compute_descriptor.kernel_source =
      ttwt::detail::runtime_resources::kernel_path(kLwtComputeKernelPath);
  compute_descriptor.source_type = tt::tt_metal::KernelDescriptor::SourceType::FILE_PATH;
  compute_descriptor.core_ranges = cores;
  compute_descriptor.compile_time_args = {kFramesCb, kReadyCb,      kRouteCb,       kDoneCb,
                                          kJobCb,    kInterleaveCb, kIlwtSlotSticks};
  if (io.inverse) {
    compute_descriptor.defines = {
        {"ILWT_SCHEME_HEADER", ttwt::detail::runtime_resources::scheme_header(io.scheme_header)},
        {"ILWT_SCHEME_TYPE", io.scheme_type},
        {"ILWT_INLINE_INVERSE_SCALE", "1"},
        {"LWT_T2_INTERLEAVE", "1"},
    };
  } else {
    compute_descriptor.defines = {
        {"LWT_SCHEME_HEADER", ttwt::detail::runtime_resources::scheme_header(io.scheme_header)},
        {"LWT_SCHEME_TYPE", io.scheme_type},
        {"LWT_INLINE_TERMINAL_SCALE", "1"},
    };
  }
  add_runtime_resource_include_path(compute_descriptor);
  compute_descriptor.config = tt::tt_metal::ComputeConfigDescriptor{
      .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
      .fp32_dest_acc_en = true,
      .unpack_to_dest_mode = unpack_to_dest_mode,
  };
  std::vector<uint32_t> common_args;
  common_args.reserve(1 + 2 * plan.routes.size());
  common_args.push_back(plan.block_count);
  for (const auto &route : plan.routes) {
    common_args.push_back(route.base_page0);
    common_args.push_back(route.source_datum0);
  }
  TT_FATAL(common_args.size() + 3 + kTensixReservedRuntimeArgWords <= kTensixRuntimeArgWordLimit,
           "1D compute route table exceeds the Tensix runtime-argument limit");
  compute_descriptor.common_runtime_args = std::move(common_args);

  for (const auto &core_work : work) {
    tt::tt_metal::KernelDescriptor::RTArgList reader_args;
    reader_args.push_back(const_cast<tt::tt_metal::Buffer *>(io.input0));
    if (io.inverse) {
      reader_args.push_back(const_cast<tt::tt_metal::Buffer *>(io.input1));
    } else {
      reader_args.push_back(io.input1_or_length);
    }
    reader_args.push_back(io.input_length_or_left_pad);
    reader_args.push_back(chunk_config);
    reader_args.push_back(core_work.chunk_begin);
    reader_args.push_back(core_work.chunk_count);
    reader_args.push_back(chunks_per_sample);
    reader_args.push_back(input_pages_per_sample);
    reader_args.push_back(sets);
    reader_args.push_back(set_bytes);
    reader_descriptor.emplace_runtime_args(core_work.core, reader_args);

    tt::tt_metal::KernelDescriptor::RTArgList compute_args;
    compute_args.push_back(core_work.chunk_count);
    compute_args.push_back(sets);
    compute_args.push_back(set_pages);
    compute_descriptor.emplace_runtime_args(core_work.core, compute_args);

    tt::tt_metal::KernelDescriptor::RTArgList writer_args;
    writer_args.push_back(chunk_config);
    writer_args.push_back(core_work.chunk_begin);
    writer_args.push_back(core_work.chunk_count);
    writer_args.push_back(io.output0);
    writer_args.push_back(io.output1 != nullptr ? io.output1 : io.output0);
    writer_args.push_back(chunks_per_sample);
    writer_args.push_back(output_pages_per_sample);
    writer_args.push_back(io.left_pad);
    writer_args.push_back(sets);
    writer_args.push_back(set_bytes);
    writer_args.push_back(const_cast<tt::tt_metal::Buffer *>(io.input0));
    writer_args.push_back(io.inverse ? 0U : io.input1_or_length);
    writer_args.push_back(input_pages_per_sample);
    writer_descriptor.emplace_runtime_args(core_work.core, writer_args);
  }

  descriptor.kernels.push_back(std::move(reader_descriptor));
  descriptor.kernels.push_back(std::move(compute_descriptor));
  descriptor.kernels.push_back(std::move(writer_descriptor));
  return descriptor;
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor
build_forward_workload(const Lwt1DParams &operation_attributes, const Lwt1DInputs &tensor_args,
                       std::tuple<ttnn::Tensor, ttnn::Tensor> &tensor_return_value,
                       const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.input.device();
  const auto &input_buffer = *tensor_args.input.buffer();
  const Logical1DShape input_shape =
      forward_input_shape(tensor_args.input, operation_attributes.input_length, "DWT input");
  const SignalBuffer input{
      .length = input_shape.length,
      .stick_width = kStickWidth,
      .element_size_bytes = sizeof(float),
  };
  const LiftingForwardPlan full_plan =
      make_forward_lifting_plan<Scheme>(input, operation_attributes.boundary_mode);
  TT_FATAL(frame_plan_supported(full_plan),
           "DWT input length {} is too short for {}: a lifting step needs more samples than one "
           "split stream holds",
           input_shape.length, Scheme::name);
  const uint32_t worker_cores = wavelet_program_utils::worker_core_count(
      mesh_device, "LWT requires at least one hardware worker core");
  const uint32_t sample_cores = static_cast<uint32_t>(std::max<size_t>(
      1, tt::div_up(static_cast<size_t>(worker_cores), size_t{input_shape.batch_count})));
  constexpr size_t expected_route_count = executable_step_count<Scheme>() - 1U;
  const FramePlan plan = make_forward_frame_plan(
      full_plan, Scheme::delay_even, Scheme::delay_odd,
      sample_cores * chunks_per_core(frame_sets(), false,
                                     tt::div_up(size_t{input_shape.length}, sample_cores),
                                     expected_route_count),
      sample_cores, frames_budget(operation_attributes.available_l1_bytes) / frame_sets());
  TT_FATAL(plan.routes.size() == expected_route_count,
           "DWT planner produced {} routes, but the kernel ABI requires {}", plan.routes.size(),
           expected_route_count);

  tt::tt_metal::WorkloadDescriptor workload;
  const uint32_t chunks_per_sample = plan.chunk_count;
  const uint32_t total_work_items = checked_u32(
      static_cast<size_t>(chunks_per_sample) * input_shape.batch_count, "LWT total work items");
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device, std::min(worker_cores, total_work_items),
      "LWT active core count exceeds the worker grid");
  auto chunk_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunk_count, device_protocol::kLwtChunkConfigPageBytes, plan.chunk_words,
      workload, "Wavelet metadata payload");
  const std::vector<CoreChunkWork> work =
      wavelet_program_utils::partition_chunk_work(cores, total_work_items, "LWT");
  log_debug(tt::LogOp,
            "ttwt::dwt: B={}, chunks_per_sample={}, cores={}, frame={}, blocks={}, "
            "frames_bytes={}, routes={}, scheme={}",
            input_shape.batch_count, chunks_per_sample, cores.size(), plan.frame_elements,
            plan.block_count, plan.frames_bytes(), plan.routes.size(), Scheme::name);
  const ProgramInputs io{
      .input0 = &input_buffer,
      .input1 = &input_buffer,
      .input1_or_length = checked_u32(full_plan.preprocess_layout.input.length, "LWT input length"),
      .input_length_or_left_pad = full_plan.preprocess_layout.pad_config.left,
      .output0 = std::get<0>(tensor_return_value).buffer(),
      .output1 = std::get<1>(tensor_return_value).buffer(),
      .left_pad = full_plan.preprocess_layout.pad_config.left,
      .boundary_mode = static_cast<uint32_t>(operation_attributes.boundary_mode),
      .inverse = false,
      .scheme_header = Scheme::compute_scheme_header,
      .scheme_type = Scheme::compute_scheme_type,
  };
  const uint32_t input_pages_per_sample =
      pages_per_batch_item(tensor_args.input, input_shape.batch_count, "LWT input");
  const uint32_t output_pages_per_sample = pages_per_batch_item(
      std::get<0>(tensor_return_value), input_shape.batch_count, "LWT approximation output");
  const uint32_t l1_alignment_bytes =
      mesh_device.allocator()->get_alignment(tt::tt_metal::BufferType::L1);
  auto descriptor = create_program_descriptor(
      core_range_set(cores), io, plan, chunk_config->get_backing_buffer(), work, chunks_per_sample,
      input_pages_per_sample, output_pages_per_sample, l1_alignment_bytes);
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "Wavelet workload has no mesh coordinate range");
  return workload;
}

template <typename Scheme>
[[nodiscard]] tt::tt_metal::WorkloadDescriptor
build_inverse_workload(const Ilwt1DParams &operation_attributes, const Ilwt1DInputs &tensor_args,
                       ttnn::Tensor &tensor_return_value,
                       const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  auto &mesh_device = *tensor_args.approximation.device();
  using InverseScheme = typename Scheme::inverse;
  const auto &approximation_buffer = *tensor_args.approximation.buffer();
  const auto &detail_buffer = *tensor_args.detail.buffer();
  const Logical1DShape coefficient_shape =
      inverse_input_shape(tensor_args.approximation, operation_attributes);
  const LiftingInversePlan full_plan = make_inverse_lifting_plan<Scheme>(
      operation_attributes.original_length, coefficient_shape.length,
      operation_attributes.boundary_mode, coefficient_page_width(coefficient_shape));
  TT_FATAL(frame_plan_supported(full_plan.forward_trace),
           "IDWT original length {} is too short for {}: a lifting step needs more samples than "
           "one split stream holds",
           operation_attributes.original_length, InverseScheme::name);
  const uint32_t worker_cores = wavelet_program_utils::worker_core_count(
      mesh_device, "LWT requires at least one hardware worker core");
  const uint32_t sample_cores = static_cast<uint32_t>(std::max<size_t>(
      1, tt::div_up(static_cast<size_t>(worker_cores), size_t{coefficient_shape.batch_count})));
  constexpr size_t expected_route_count = executable_step_count<InverseScheme>() - 2U;
  const FramePlan plan = make_inverse_frame_plan(
      full_plan, Scheme::delay_even, Scheme::delay_odd,
      sample_cores *
          chunks_per_core(frame_sets(), true,
                          tt::div_up(size_t{operation_attributes.original_length}, sample_cores),
                          expected_route_count),
      sample_cores, frames_budget(operation_attributes.available_l1_bytes) / frame_sets());
  TT_FATAL(plan.routes.size() == expected_route_count,
           "IDWT planner produced {} routes, but the kernel ABI requires {}", plan.routes.size(),
           expected_route_count);

  tt::tt_metal::WorkloadDescriptor workload;
  const uint32_t chunks_per_sample = plan.chunk_count;
  const uint32_t total_work_items =
      checked_u32(static_cast<size_t>(chunks_per_sample) * coefficient_shape.batch_count,
                  "ILWT total work items");
  std::vector<tt::tt_metal::CoreCoord> cores = wavelet_program_utils::select_row_major_cores(
      mesh_device, std::min(worker_cores, total_work_items),
      "ILWT active core count exceeds the worker grid");
  auto chunk_config = wavelet_program_utils::upload_replicated_dram_metadata(
      mesh_device, plan.chunk_count, device_protocol::kLwtChunkConfigPageBytes, plan.chunk_words,
      workload, "Wavelet metadata payload");
  const std::vector<CoreChunkWork> work =
      wavelet_program_utils::partition_chunk_work(cores, total_work_items, "ILWT");
  log_debug(tt::LogOp,
            "ttwt::idwt: B={}, chunks_per_sample={}, cores={}, frame={}, blocks={}, "
            "frames_bytes={}, routes={}, scheme={}",
            coefficient_shape.batch_count, chunks_per_sample, cores.size(), plan.frame_elements,
            plan.block_count, plan.frames_bytes(), plan.routes.size(), InverseScheme::name);
  const ProgramInputs io{
      .input0 = &approximation_buffer,
      .input1 = &detail_buffer,
      .input1_or_length = 0,
      .input_length_or_left_pad =
          checked_u32(full_plan.coefficient_length, "ILWT coefficient length"),
      .output0 = tensor_return_value.buffer(),
      .output1 = nullptr,
      .left_pad = full_plan.forward_trace.preprocess_layout.pad_config.left,
      .boundary_mode = static_cast<uint32_t>(BoundaryMode::kSymmetric),
      .inverse = true,
      .scheme_header = InverseScheme::compute_scheme_header,
      .scheme_type = InverseScheme::compute_scheme_type,
  };
  const uint32_t input_pages_per_sample = pages_per_batch_item(
      tensor_args.approximation, coefficient_shape.batch_count, "ILWT approximation");
  const uint32_t output_pages_per_sample =
      pages_per_batch_item(tensor_return_value, coefficient_shape.batch_count, "ILWT output");
  const uint32_t l1_alignment_bytes =
      mesh_device.allocator()->get_alignment(tt::tt_metal::BufferType::L1);
  auto descriptor = create_program_descriptor(
      core_range_set(cores), io, plan, chunk_config->get_backing_buffer(), work, chunks_per_sample,
      input_pages_per_sample, output_pages_per_sample, l1_alignment_bytes);
  wavelet_program_utils::append_program_to_mesh_ranges(
      workload, std::move(descriptor), tensor_coords,
      "Wavelet workload has no mesh coordinate range");
  return workload;
}

void validate_forward_inputs(const Lwt1DParams &operation_attributes,
                             const Lwt1DInputs &tensor_args) {
  validate_1d_tensor(tensor_args.input, "DWT input");
  const Logical1DShape input_shape =
      forward_input_shape(tensor_args.input, operation_attributes.input_length, "DWT input");
  validate_output_memory_config(operation_attributes.output_memory_config, "DWT");
  TT_FATAL(operation_attributes.scheme_id != SchemeId::kUnknown,
           "DWT received an invalid wavelet scheme identifier");
  TT_FATAL(is_supported_lwt_boundary_mode(operation_attributes.boundary_mode),
           "DWT received an unsupported boundary mode");
  TT_FATAL(!boundary_mode_requires_multiple_samples(operation_attributes.boundary_mode) ||
               input_shape.length > 1,
           "DWT reflect and antireflect modes require an input length greater than one");

  const auto expected_specs =
      detail::compute_lwt_1d_output_specs(operation_attributes, tensor_args);
  if (tensor_args.preallocated_outputs.has_value()) {
    validate_preallocated_output(std::get<0>(*tensor_args.preallocated_outputs),
                                 std::get<0>(expected_specs), tensor_args.input.device(),
                                 "DWT approximation output");
    validate_preallocated_output(std::get<1>(*tensor_args.preallocated_outputs),
                                 std::get<1>(expected_specs), tensor_args.input.device(),
                                 "DWT detail output");
    wavelet_tensor_validation::validate_distinct_buffers(
        std::get<0>(*tensor_args.preallocated_outputs),
        std::get<1>(*tensor_args.preallocated_outputs),
        "DWT approximation and detail outputs must not alias");
    wavelet_tensor_validation::validate_distinct_buffers(
        std::get<0>(*tensor_args.preallocated_outputs), tensor_args.input,
        "DWT outputs must not alias the input");
    wavelet_tensor_validation::validate_distinct_buffers(
        std::get<1>(*tensor_args.preallocated_outputs), tensor_args.input,
        "DWT outputs must not alias the input");
  }
}

void validate_inverse_inputs(const Ilwt1DParams &operation_attributes,
                             const Ilwt1DInputs &tensor_args) {
  validate_1d_tensor(tensor_args.approximation, "IDWT approximation input");
  validate_1d_tensor(tensor_args.detail, "IDWT detail input");
  const Logical1DShape coefficient_shape =
      inverse_input_shape(tensor_args.approximation, operation_attributes);
  validate_output_memory_config(operation_attributes.output_memory_config, "IDWT");
  wavelet_tensor_validation::validate_same_device(
      tensor_args.detail, tensor_args.approximation.device(),
      "IDWT approximation and detail inputs must be on the same device");
  TT_FATAL(tensor_args.approximation.logical_shape() == tensor_args.detail.logical_shape(),
           "IDWT approximation and detail inputs must have identical shapes");
  wavelet_tensor_validation::validate_distinct_buffers(
      tensor_args.approximation, tensor_args.detail,
      "IDWT approximation and detail inputs must not alias");
  TT_FATAL(operation_attributes.original_length > 0,
           "IDWT original_length must be greater than zero");
  TT_FATAL(operation_attributes.scheme_id != SchemeId::kUnknown,
           "IDWT received an invalid wavelet scheme identifier");
  TT_FATAL(is_supported_lwt_boundary_mode(operation_attributes.boundary_mode),
           "IDWT received an unsupported boundary mode");
  TT_FATAL(!boundary_mode_requires_multiple_samples(operation_attributes.boundary_mode) ||
               operation_attributes.original_length > 1,
           "IDWT reflect and antireflect modes require original_length greater than one");

  const uint32_t expected_coefficient_length =
      dwt_coefficient_length(operation_attributes.original_length, operation_attributes.scheme_id);
  const uint32_t page_width = coefficient_page_width(coefficient_shape);
  const bool coefficient_length_valid =
      coefficient_shape.length == expected_coefficient_length ||
      (coefficient_shape.length >= expected_coefficient_length &&
       coefficient_shape.length % page_width == 0 &&
       coefficient_shape.length - expected_coefficient_length < page_width);
  TT_FATAL(coefficient_length_valid,
           "IDWT coefficient length {} does not match expected length {} for original length {}",
           coefficient_shape.length, expected_coefficient_length,
           operation_attributes.original_length);

  if (tensor_args.preallocated_output.has_value()) {
    validate_preallocated_output(
        *tensor_args.preallocated_output,
        detail::compute_ilwt_1d_output_spec(operation_attributes, tensor_args),
        tensor_args.approximation.device(), "IDWT output");
    wavelet_tensor_validation::validate_distinct_buffers(*tensor_args.preallocated_output,
                                                         tensor_args.approximation,
                                                         "IDWT output must not alias an input");
    wavelet_tensor_validation::validate_distinct_buffers(*tensor_args.preallocated_output,
                                                         tensor_args.detail,
                                                         "IDWT output must not alias an input");
  }
}

} // namespace

namespace detail {

tt::tt_metal::WorkloadDescriptor
create_lwt_1d_workload(const Lwt1DParams &operation_attributes, const Lwt1DInputs &tensor_args,
                       Lwt1DOutputs &tensor_return_value,
                       const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  return dispatch_scheme(operation_attributes.scheme_id, [&]<typename Scheme>() {
    return build_forward_workload<Scheme>(operation_attributes, tensor_args, tensor_return_value,
                                          tensor_coords);
  });
}

void validate_lwt_1d(const Lwt1DParams &operation_attributes, const Lwt1DInputs &tensor_args) {
  validate_forward_inputs(operation_attributes, tensor_args);
}

Lwt1DOutputSpecs compute_lwt_1d_output_specs(const Lwt1DParams &operation_attributes,
                                             const Lwt1DInputs &tensor_args) {
  const Logical1DShape input_shape =
      forward_input_shape(tensor_args.input, operation_attributes.input_length, "DWT input");
  const uint32_t coefficient_length =
      dwt_coefficient_length(input_shape.length, operation_attributes.scheme_id);
  auto spec =
      output_spec_1d(input_shape, coefficient_length, operation_attributes.output_memory_config);
  return {spec, spec};
}

Lwt1DOutputs create_lwt_1d_output_tensors(const Lwt1DParams &operation_attributes,
                                          const Lwt1DInputs &tensor_args) {
  if (tensor_args.preallocated_outputs.has_value()) {
    return *tensor_args.preallocated_outputs;
  }
  auto specs = compute_lwt_1d_output_specs(operation_attributes, tensor_args);
  return {
      ttnn::create_device_tensor(std::get<0>(specs), tensor_args.input.device()),
      ttnn::create_device_tensor(std::get<1>(specs), tensor_args.input.device()),
  };
}

tt::tt_metal::WorkloadDescriptor
create_ilwt_1d_workload(const Ilwt1DParams &operation_attributes, const Ilwt1DInputs &tensor_args,
                        ttnn::Tensor &tensor_return_value,
                        const ttnn::MeshCoordinateRangeSet &tensor_coords) {
  return dispatch_scheme(operation_attributes.scheme_id, [&]<typename Scheme>() {
    return build_inverse_workload<Scheme>(operation_attributes, tensor_args, tensor_return_value,
                                          tensor_coords);
  });
}

void validate_ilwt_1d(const Ilwt1DParams &operation_attributes, const Ilwt1DInputs &tensor_args) {
  validate_inverse_inputs(operation_attributes, tensor_args);
}

tt::tt_metal::TensorSpec compute_ilwt_1d_output_spec(const Ilwt1DParams &operation_attributes,
                                                     const Ilwt1DInputs &tensor_args) {
  return output_spec_1d(inverse_input_shape(tensor_args.approximation, operation_attributes),
                        operation_attributes.original_length,
                        operation_attributes.output_memory_config);
}

ttnn::Tensor create_ilwt_1d_output_tensor(const Ilwt1DParams &operation_attributes,
                                          const Ilwt1DInputs &tensor_args) {
  if (tensor_args.preallocated_output.has_value()) {
    return *tensor_args.preallocated_output;
  }
  return ttnn::create_device_tensor(compute_ilwt_1d_output_spec(operation_attributes, tensor_args),
                                    tensor_args.approximation.device());
}

} // namespace detail

} // namespace ttwt::prim
