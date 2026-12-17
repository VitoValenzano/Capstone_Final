cmake_minimum_required(VERSION 3.20)
project(tsa_cpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(tsa_cpu
  src/main.cpp
  src/tracks_io.cpp
  src/kinematics.cpp
  src/pet.cpp
  src/ttc.cpp
  src/heatmap.cpp)

find_package(OpenMP REQUIRED)
target_link_libraries(tsa_cpu PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
  # /O2: full optimization. /fp:precise keeps results matching the Python
  # version (the compiler isn't allowed to reorder float sums).
  # /arch:AVX2: lets the compiler use 256-bit SIMD. Every Intel/AMD CPU from
  # about 2015 on has it.
  target_compile_options(tsa_cpu PRIVATE /W4 /O2 /fp:precise /arch:AVX2 /permissive-)
  target_compile_definitions(tsa_cpu PRIVATE _CRT_SECURE_NO_WARNINGS)   # plain fopen is fine here
else()
  target_compile_options(tsa_cpu PRIVATE -Wall -Wextra -O3 -march=native)
endif()
