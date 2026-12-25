cmake_minimum_required(VERSION 3.24)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" TT_WAVELET_VERSION LIMIT_COUNT 1)
project(
  tt-wavelet
  VERSION ${TT_WAVELET_VERSION}
  LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE
      Release
      CACHE STRING "Build type" FORCE)
endif()
option(TT_WAVELET_RELOCATABLE_RESOURCES "Require an explicitly initialized runtime resource root"
       OFF)
option(TT_WAVELET_BUILD_PYTHON "Build the ttwt Python companion" OFF)
if(SKBUILD_STATE STREQUAL "wheel" AND (NOT TT_WAVELET_BUILD_PYTHON
                                       OR NOT TT_WAVELET_RELOCATABLE_RESOURCES))
  message(FATAL_ERROR "Wheel builds require Python bindings and relocatable resources")
endif()
include(cmake/Dependencies.cmake)
add_subdirectory(src/ttwt)

if(TT_WAVELET_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

option(TT_WAVELET_BUILD_PLANNER_TESTS "Build host-only planner tests" OFF)
if(TT_WAVELET_BUILD_PLANNER_TESTS)
  enable_testing()
  if(NOT TARGET GTest::gtest_main)
    find_package(GTest REQUIRED)
  endif()
  add_executable(ttwt_planner_tests tests/cpp/test_wavelet_planner.cpp)
  add_dependencies(ttwt_planner_tests tt_wavelet_schemes)
  target_include_directories(ttwt_planner_tests PRIVATE src "${PROJECT_BINARY_DIR}/generated")
  target_link_libraries(ttwt_planner_tests PRIVATE TT::Metalium GTest::gtest_main)
  add_test(NAME ttwt_planner COMMAND ttwt_planner_tests)
endif()
