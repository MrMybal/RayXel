@echo off
setlocal
set "lab=%~dp0build\ue-5.5"
set "scene="
set "option="
if /I "%~1"=="courtyard" (
    set "scene=-RayXelCourtyard"
    set "option=-Courtyard"
)
set "engine=%UE_5_5_ROOT%"
if not defined engine for /f "tokens=2,*" %%a in ('reg query "HKLM\SOFTWARE\EpicGames\Unreal Engine\5.5" /v InstalledDirectory 2^>nul') do set "engine=%%b"
if not defined engine set "engine=%ProgramFiles%\Epic Games\UE_5.5"
set "editor=%engine%\Engine\Binaries\Win64\UnrealEditor.exe"
if not exist "%editor%" (
    echo Definissez UE_5_5_ROOT avec le dossier d'installation d'Unreal Engine 5.5.
    pause
    exit /b 1
)
if not exist "%lab%\Binaries\Win64\UnrealEditor-RayXelLab.dll" goto build
if not exist "%lab%\Plugins\RayXel\Resources\Runtime\rayxel_worker.exe" goto build
if not exist "%lab%\RayXelLab.uproject" goto build
findstr /L /C:"RayXel.Studio" "%lab%\Source\RayXelLab\RayXelLab.cpp" >nul || goto build
start "" "%editor%" "%lab%\RayXelLab.uproject" /Engine/Maps/Entry -nop4 -NoLiveCoding -dx12 -sm6 "-ini:Engine:[/Script/Engine.RendererSettings]:r.RayTracing=True,[/Script/Engine.RendererSettings]:r.SkinCache.CompileShaders=True,[/Script/Engine.RendererSettings]:r.PathTracing=True" %scene% -RayXelStudioOpen "-ExecCmds=r.PathTracing.SamplesPerPixel 64,r.PathTracing.MaxBounces 6,r.PathTracing.ProgressDisplay 0,RayXel.Studio"
exit /b %errorlevel%
:build
echo Compilez le studio depuis la racine du depot avec PowerShell
echo .\scripts\build-ue.ps1 -Version 5.5 -EngineRoot "%engine%" -StudioOpen %option%
pause
exit /b 1
