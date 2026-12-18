cmake_minimum_required(VERSION 3.16)
project(prism LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" PRISM_COMPILER_HAS_AVX2)

option(PRISM_ENABLE_SIMD "Compile AVX2 kernel paths when supported" ON)
option(PRISM_BUILD_TESTS "Build the C++ unit tests" ON)
option(PRISM_BUILD_PYBIND11 "Build the Python _C extension" OFF)
option(PRISM_BUILD_BENCHMARKS "Build C++ micro-benchmarks" OFF)

if(PRISM_ENABLE_SIMD AND PRISM_COMPILER_HAS_AVX2)
    add_compile_options(-mavx2)
    message(STATUS "prism: SIMD backend = AVX2")
else()
    message(STATUS "prism: SIMD backend = scalar fallback")
endif()

add_subdirectory(csrc)

if(PRISM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(csrc/tests)
endif()

if(PRISM_BUILD_BENCHMARKS)
    add_executable(bench_engine benchmarks/bench_engine.cpp)
    target_link_libraries(bench_engine PRIVATE prism_core)
endif()
