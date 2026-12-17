cmake_minimum_required(VERSION 3.24)
project(tsa_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Only build machine code for the GPU in this machine ("native", which CMake
# detects): compiles faster than building for every GPU, and nothing gets
# compiled at startup. build.bat lets you pick a different one with CUDA_ARCH.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(CUDAToolkit REQUIRED)

# Checks the setup works: prints the GPU info + runs a kernel and checks it against the CPU.
add_executable(cuda_smoke src/smoke.cu)
# Static runtime: the CUDA runtime gets built into the .exe, so it doesn't
# depend on whichever cudart64_*.dll happens to be first on PATH.
target_link_libraries(cuda_smoke PRIVATE CUDA::cudart_static)
# --lineinfo: keeps line numbers for NVIDIA's profiler (Nsight Compute), doesn't slow anything down.
target_compile_options(cuda_smoke PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# Kinematics: the GPU kernel checked and timed against the C++ version, which
# gets compiled into the same program so both run on the same input.
set(CPP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/../cpp/src)
add_executable(tsa_kin_bench src/kin_bench.cu ${CPP_SRC}/tracks_io.cpp ${CPP_SRC}/kinematics.cpp)
target_include_directories(tsa_kin_bench PRIVATE ${CPP_SRC})
target_link_libraries(tsa_kin_bench PRIVATE CUDA::cudart_static)
target_compile_options(tsa_kin_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>)
target_compile_definitions(tsa_kin_bench PRIVATE _CRT_SECURE_NO_WARNINGS)

# PET: kinematics -> PET on the GPU, checked and timed against the C++ version
# (one thread and many, so the C++ part needs OpenMP).
find_package(OpenMP REQUIRED)
add_executable(tsa_pet_bench src/pet_bench.cu ${CPP_SRC}/tracks_io.cpp ${CPP_SRC}/kinematics.cpp ${CPP_SRC}/pet.cpp)
target_include_directories(tsa_pet_bench PRIVATE ${CPP_SRC})
target_link_libraries(tsa_pet_bench PRIVATE CUDA::cudart_static OpenMP::OpenMP_CXX)
target_compile_options(tsa_pet_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=/openmp -Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>)
target_compile_definitions(tsa_pet_bench PRIVATE _CRT_SECURE_NO_WARNINGS)

# TTC: kinematics -> rear-end TTC (grid) on the GPU vs the C++ version.
add_executable(tsa_ttc_bench src/ttc_bench.cu ${CPP_SRC}/tracks_io.cpp ${CPP_SRC}/kinematics.cpp
               ${CPP_SRC}/pet.cpp ${CPP_SRC}/ttc.cpp)
target_include_directories(tsa_ttc_bench PRIVATE ${CPP_SRC})
target_link_libraries(tsa_ttc_bench PRIVATE CUDA::cudart_static OpenMP::OpenMP_CXX)
target_compile_options(tsa_ttc_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=/openmp -Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>)
target_compile_definitions(tsa_ttc_bench PRIVATE _CRT_SECURE_NO_WARNINGS)

# Heatmaps: kinematics -> heatmap (atomics vs tile ownership) on the GPU vs the C++ version.
add_executable(tsa_heat_bench src/heat_bench.cu ${CPP_SRC}/tracks_io.cpp ${CPP_SRC}/kinematics.cpp
               ${CPP_SRC}/heatmap.cpp)
target_include_directories(tsa_heat_bench PRIVATE ${CPP_SRC})
target_link_libraries(tsa_heat_bench PRIVATE CUDA::cudart_static OpenMP::OpenMP_CXX)
target_compile_options(tsa_heat_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=/openmp -Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>)
target_compile_definitions(tsa_heat_bench PRIVATE _CRT_SECURE_NO_WARNINGS)

# tsa_native: Python module with the C++ and CUDA engines in it (for the dashboard).
# pybind11 comes from the tsa env (pip). NO_EXTRAS stops pybind11 from adding
# link-time optimization flags that nvcc doesn't understand.
# build.bat passes the conda env's python.exe in Python_EXECUTABLE.
if(NOT DEFINED Python_EXECUTABLE AND DEFINED ENV{CONDA_PREFIX})
  set(Python_EXECUTABLE "$ENV{CONDA_PREFIX}/python.exe")
endif()
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(tsa_native NO_EXTRAS src/native.cpp src/engine_gpu.cu ${CPP_SRC}/engine.cpp
                    ${CPP_SRC}/kinematics.cpp ${CPP_SRC}/pet.cpp ${CPP_SRC}/ttc.cpp ${CPP_SRC}/heatmap.cpp)
target_include_directories(tsa_native PRIVATE ${CPP_SRC})
target_link_libraries(tsa_native PRIVATE CUDA::cudart_static OpenMP::OpenMP_CXX)
target_compile_options(tsa_native PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise /arch:AVX2>)
