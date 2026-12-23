@echo off
python tools\link-inputs.py || exit /b 1
call tools\dev.cmd clang-cl /nologo /std:c++20 /EHsc /MD /O2 /DCYVEYL_ENABLE_CYNDOF=1 /Iinclude /I..\CyNNL\include /I..\Cyveyl\include /I..\CySkalyr\build\install\include /I..\CySokl\build\install\include /I..\Cyprism\build\install\include /I..\..\Rayxel\include /I..\..\Rayxel\vendor\third_party\vulkan-headers\include /Fobuild\host-tests.obj /c tests\hosts.cpp
if errorlevel 1 exit /b 1
call tools\dev.cmd lld-link /out:build\rx\host-tests.exe build\host-tests.obj @build\host-libs.rsp
if errorlevel 1 exit /b 1
set CYNNL_THREADS=1
build\rx\host-tests.exe
