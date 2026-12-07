cmake_minimum_required(VERSION 3.18)

project(arches-v2 LANGUAGES CXX)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(external)
add_subdirectory("src")

option(BUILD_CUDA_BENCHMARK "Build CUDA benchmark" OFF)
if(BUILD_CUDA_BENCHMARK)
    enable_language(CUDA)
    add_subdirectory(benchmarks/cache)
endif()
