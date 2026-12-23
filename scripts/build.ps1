param(
    [string]$Preset = "win64-clang-release",
    [switch]$Test,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

# Auto-discover local Cyngine toolchains as fallback if not already on PATH
$tcRoot = $env:CYNGINE_TOOLCHAINS
if (-not $tcRoot) {
    $tcRoot = Join-Path (Split-Path -Parent $Root) '_Cyngine\CyngineCore\Toolchains'
}
$extraPaths = @(
    (Join-Path $tcRoot 'clang\23.1.7\Win64\bin'),
    (Join-Path $tcRoot 'cmake\4.5.1\Win64\bin'),
    (Join-Path $tcRoot 'ninja\1.13.2\Win64'),
    (Join-Path $tcRoot 'slang\2026.23.1\Win64\bin')
)
foreach ($p in $extraPaths) {
    if (Test-Path $p) { $env:PATH = "$p;$env:PATH" }
}
if (-not $env:SLANG_DIR -and (Test-Path (Join-Path $tcRoot 'slang\2026.23.1\Win64'))) {
    $env:SLANG_DIR = Join-Path $tcRoot 'slang\2026.23.1\Win64'
}

# Import MSVC / Windows SDK environment for clang-cl / lld-link
if (-not $env:INCLUDE -or -not $env:LIB) {
    $vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
    if ($vsPath) {
        $vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $vcvars) {
            $lines = cmd /c "`"$vcvars`" >nul 2>nul && set"
            foreach ($line in $lines) {
                if ($line -match '^([^=]+)=(.*)$') {
                    $k = $Matches[1]; $v = $Matches[2]
                    if ($k -in @('INCLUDE','LIB','LIBPATH','WindowsSdkDir','WindowsSDKVersion','VCToolsInstallDir')) {
                        Set-Item -Path "Env:$k" -Value $v
                    }
                }
            }
        }
    }
}

if ($Clean) {
    $buildDir = Join-Path $Root "build\$Preset"
    if (Test-Path $buildDir) { Remove-Item -Recurse -Force $buildDir }
}

Push-Location $Root
try {
    & cmake --preset $Preset
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
    & cmake --build --preset $Preset
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }
    if ($Test) {
        & ctest --preset $Preset
        if ($LASTEXITCODE -ne 0) { throw "CTest failed" }
    }
} finally {
    Pop-Location
}
