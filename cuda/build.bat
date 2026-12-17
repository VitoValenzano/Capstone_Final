@echo off
rem Builds the CUDA programs and the tsa_native Python module into cuda\build\
rem (Release, MSVC + nvcc + Ninja). Run it from the tsa conda environment
rem (conda activate tsa), which has the CUDA 13.3 compiler in it.
rem
rem By default the kernels get compiled for whatever GPU is in this machine. To
rem build for a different one, set CUDA_ARCH first, like "set CUDA_ARCH=86".
rem
rem If you have a separate CUDA toolkit installed, CUDA_PATH probably points at
rem it, so this tells CMake to use the one in the conda environment instead.
setlocal
call "%~dp0..\cpp\msvc_env.bat" || exit /b 1
if not exist "%CONDA_PREFIX%\Library\bin\nvcc.exe" (
  echo nvcc isn't in "%CONDA_PREFIX%". Make the environment from environment.yml.
  exit /b 1
)
if not defined CUDA_ARCH set CUDA_ARCH=native
set "CUDA_PATH=%CONDA_PREFIX%\Library"
set "PATH=%CONDA_PREFIX%\Library\bin;%PATH%"
cd /d "%~dp0"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_COMPILER="%CONDA_PREFIX%\Library\bin\nvcc.exe" ^
  -DCUDAToolkit_ROOT="%CONDA_PREFIX%\Library" ^
  -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
  -DPython_EXECUTABLE="%CONDA_PREFIX%\python.exe" || exit /b 1
cmake --build build || exit /b 1
echo built into %~dp0build
