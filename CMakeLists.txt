
cmake_minimum_required(VERSION 3.24)

project(work2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(benchmark CONFIG REQUIRED)

add_library(matrix INTERFACE)

target_include_directories(matrix INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/core
)

target_link_libraries(matrix INTERFACE
    CUDA::cudart
)

target_compile_options(matrix INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Unit tests
add_executable(tests tests/tests.cu)

target_link_libraries(tests PRIVATE
    matrix
    Eigen3::Eigen
    GTest::gtest
)

# Benchmarks
add_executable(bench benchmarks/bench.cu)

target_link_libraries(bench PRIVATE
    matrix
    Eigen3::Eigen
    benchmark::benchmark
)

# CTest
enable_testing()

add_test(
    NAME matrix_tests
    COMMAND tests
)
