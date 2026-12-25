get_filename_component(TT_WAVELET_METAL_SOURCE_DIR
                       "${CMAKE_CURRENT_LIST_DIR}/../third_party/tt-metal" ABSOLUTE)
if(NOT EXISTS "${TT_WAVELET_METAL_SOURCE_DIR}/tt_metal/third_party/umd/CMakeLists.txt")
  message(FATAL_ERROR "Initialize the pinned dependency: git submodule update --init --recursive")
endif()
find_package(Git REQUIRED)
execute_process(
  COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
  WORKING_DIRECTORY "${TT_WAVELET_METAL_SOURCE_DIR}"
  OUTPUT_VARIABLE _metal_revision
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT _metal_revision STREQUAL "de546d3b146758714d900f11b218c8f9c805f410")
  message(FATAL_ERROR "TT-Metal revision mismatch: ${_metal_revision}")
endif()
set(WITH_PYTHON_BINDINGS
    ${TT_WAVELET_BUILD_PYTHON}
    CACHE BOOL "Build matching TTNN Python bindings" FORCE)
set(TT_METAL_BUILD_TESTS
    OFF
    CACHE BOOL "Build Metalium tests")
set(TTNN_BUILD_TESTS
    OFF
    CACHE BOOL "Build TTNN tests")
set(BUILD_PROGRAMMING_EXAMPLES
    OFF
    CACHE BOOL "Build Metalium examples")
set(BUILD_TT_TRAIN
    OFF
    CACHE BOOL "Build tt-train")
set(ENABLE_DISTRIBUTED
    OFF
    CACHE BOOL "Build MPI support")
set(TT_UMD_BUILD_SIMULATION
    ON
    CACHE BOOL "Build required UMD simulation support")
set(ENABLE_TRACY
    OFF
    CACHE BOOL "Build profiling tools")
set(TT_INSTALL
    OFF
    CACHE BOOL "Enable dependency installation rules")
# The pinned build writes linker scripts into its source runtime tree. Some commands create their
# directory relative to the build tree instead.
foreach(_arch wormhole blackhole quasar)
  file(MAKE_DIRECTORY "${TT_WAVELET_METAL_SOURCE_DIR}/runtime/hw/toolchain/${_arch}")
endforeach()
add_subdirectory("${TT_WAVELET_METAL_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/tt-metal" EXCLUDE_FROM_ALL)
# Keep object-library production ahead of archiving with Makefile generators.
add_dependencies(hal_1xx wh_hal bh_hal)
add_dependencies(hal_2xx qa_hal)
if(TT_WAVELET_BUILD_PYTHON)
  include(${CMAKE_CURRENT_LIST_DIR}/TTNNPython.cmake)
endif()
# UMD inherits CMAKE_PROJECT_VERSION from the top-level build. Match the SONAME of the standalone
# Metalium build distributed in the pinned TTNN wheel.
get_directory_property(_metal_version DIRECTORY "${TT_WAVELET_METAL_SOURCE_DIR}" DEFINITION
                                                PROJECT_VERSION)
get_directory_property(_metal_major DIRECTORY "${TT_WAVELET_METAL_SOURCE_DIR}" DEFINITION
                                              PROJECT_VERSION_MAJOR)
set_target_properties(tt-umd PROPERTIES VERSION "${_metal_version}" SOVERSION "${_metal_major}")
