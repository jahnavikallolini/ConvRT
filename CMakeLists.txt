cmake_minimum_required(VERSION 3.21)
project(ConvRT VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Phase 0 targets MSVC only. Fail early instead of silently using MinGW/Clang.
if(NOT MSVC)
    message(FATAL_ERROR
        "ConvRT requires MSVC (found '${CMAKE_CXX_COMPILER_ID}' at ${CMAKE_CXX_COMPILER}). "
        "Configure from a 'x64 Native Tools' / Developer PowerShell prompt.")
endif()
message(STATUS "ConvRT compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "ConvRT generator: ${CMAKE_GENERATOR}")

# OpenMP is optional; only detected here, not used until later phases.
find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    message(STATUS "ConvRT OpenMP: available (${OpenMP_CXX_VERSION})")
else()
    message(STATUS "ConvRT OpenMP: not available")
endif()

enable_testing()

# NOTE: no /arch:AVX2 here on purpose; added per-target when kernels arrive.
add_library(convrt_platform STATIC src/platform/env_probe.cpp)
target_include_directories(convrt_platform PUBLIC src)
target_compile_options(convrt_platform PRIVATE /W4)
target_compile_definitions(convrt_platform PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
if(OpenMP_CXX_FOUND)
    target_compile_definitions(convrt_platform PRIVATE CONVRT_OPENMP_FOUND=1)
endif()

add_executable(convrt_env_probe src/platform/env_probe_main.cpp)
target_link_libraries(convrt_env_probe PRIVATE convrt_platform)
target_compile_options(convrt_env_probe PRIVATE /W4)

add_executable(test_smoke tests/test_smoke.cpp)
target_compile_options(test_smoke PRIVATE /W4)
add_test(NAME smoke COMMAND test_smoke)
add_test(NAME env_probe COMMAND convrt_env_probe)
