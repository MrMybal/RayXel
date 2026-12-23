@echo off
setlocal
if not defined VSCMD_VER call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo || exit /b 1
set "T=%~dp0..\..\CyngineCore\Toolchains"
set "PATH=%T%\clang\23.1.7\Win64\bin;%T%\ninja\1.13.2\Win64;%T%\cmake\4.5.1\Win64\bin;%T%\slang\2026.23.1\Win64\bin;%PATH%"
set CC=clang-cl
set CXX=clang-cl
set CYNNL_THREADS=1
set CMAKE_BUILD_PARALLEL_LEVEL=2
set OMP_NUM_THREADS=1
%*
