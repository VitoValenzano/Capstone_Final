@echo off
rem Sets up the Visual Studio C++ compiler and checks the tsa conda env is active.
rem Both build.bat files call this.
rem
rem Finds the newest Visual Studio (or Build Tools) that has the C++ workload
rem installed, using vswhere, which comes with every Visual Studio install. If
rem it picks the wrong one, set VCVARS to the full path of vcvars64.bat first.

if not defined CONDA_PREFIX (
  echo The tsa conda environment isn't active. Run "conda activate tsa" first.
  exit /b 1
)
if not exist "%CONDA_PREFIX%\Scripts\cmake.exe" (
  echo cmake isn't installed in "%CONDA_PREFIX%". Is the right environment active?
  echo Make it with: conda env create -f environment.yml
  exit /b 1
)

if defined VCVARS goto have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo Couldn't find Visual Studio. Install Visual Studio or the Build Tools
  echo with the "Desktop development with C++" workload.
  exit /b 1
)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo Visual Studio is installed but without the C++ compiler. Open the Visual
  echo Studio Installer and add the "Desktop development with C++" workload.
  exit /b 1
)
set "VCVARS=%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"

:have_vcvars
call "%VCVARS%" >nul || (echo Couldn't set up the C++ compiler from "%VCVARS%" & exit /b 1)
set "PATH=%CONDA_PREFIX%\Scripts;%PATH%"
exit /b 0
