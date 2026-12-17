@echo off
rem Builds tsa_cpu.exe into cpp\build\ (Release, MSVC + Ninja).
rem Run it from the tsa conda environment (conda activate tsa).
setlocal
call "%~dp0msvc_env.bat" || exit /b 1
cd /d "%~dp0"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build build || exit /b 1
echo built: %~dp0build\tsa_cpu.exe
