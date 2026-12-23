# SPDX-License-Identifier: MIT
# Run ONE bounded capture. No retry loop, no fallback to another driver.
param(
    [ValidateSet('classic','quality','split','pt')] [string] $Profile='quality',
    [ValidateSet(1,4,16)] [int] $Spp=1,
    [uint32] $Seed=42,
    [ValidateRange(1,256)] [int] $Frames=256,
    [switch] $Frozen,
    [switch] $Uniform,
    [switch] $Linear,
    [switch] $NoTemporal,
    [string] $Rayxel=(Join-Path $PSScriptRoot '..\..\Rayxel\build\win64-clang-release'),
    [string] $OutDir=(Join-Path $PSScriptRoot '..\build\showcase'),
    [string] $NvidiaIcd=''
)
$ErrorActionPreference='Stop'
$exe=(Get-Item -LiteralPath (Join-Path $Rayxel 'rayxel_cli.exe')).FullName
if (!$NvidiaIcd) {
    $paths=@(Get-ChildItem "$env:SystemRoot\System32\DriverStore\FileRepository\nv*.inf*\nv-vk64.json")
    if ($paths.Count -ne 1) { throw 'Specify -NvidiaIcd with the active nv-vk64.json' }
    $NvidiaIcd=$paths[0].FullName
}
$icd=Get-Item -LiteralPath $NvidiaIcd
if ($icd.Name -ne 'nv-vk64.json') { throw 'Expected NVIDIA Vulkan ICD' }
if (Get-Process -Name 'rayxel*','cyndl*' -ErrorAction SilentlyContinue) { throw 'A renderer is already running' }
for ($i=0; $i -lt 3; ++$i) {
    $usage=@(& nvidia-smi --query-gpu=name,utilization.gpu,power.draw --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $usage.Count -ne 1) { throw 'Expected one NVIDIA adapter' }
    $fields=$usage[0].Split(',')
    if ($fields[0] -notmatch 'RTX 3090$' -or [int]$fields[1] -ge 40 -or [double]$fields[2] -ge 165) {
        throw 'RTX 3090 absent or busy, skipping capture'
    }
    Start-Sleep -Milliseconds 750
}
$run=@('--scene','showcase','--width','512','--height','512','--bounces','6','--gpu-timing',
       '--require-gpu','RTX 3090','--device','0','--no-ppm')
if ($Profile -eq 'pt') {
    $run+=@('--quality','--spp',$Frames,'--no-oidn','--clamp-indirect','0')
    $name="pt-$Frames"
} else {
    $name="$Profile-$Spp-$Seed"
    $run+=@('--preset','cyndl','--ndl-scale','2','--ndl-steps','2','--ndl-model','balanced',
            '--ndl-profile',$Profile,'--ndl-points',(8192/$Spp),'--ndl-spp',$Spp)
    if ($Profile -ne 'classic') {
        $run+=@('--ndl-seed',$Seed)
        if ($Uniform) { $run+=@('--ndl-mixed','0'); $name+='-uniform' }
        if ($Linear) { $run+=@('--ndl-log','0'); $name+='-linear' }
        if ($NoTemporal) { $run+=@('--ndl-temporal','0'); $name+='-spatial' }
    }
    if ($Frozen) { $run+=@('--warmup',$Frames,'--frames','32'); $name+='-frozen' }
    else { $run+=@('--frames',$Frames) }
    if ($Frames -ne 256) { $name+="-$Frames" }
}
$null=New-Item -ItemType Directory -Force -Path $OutDir
$dst=Join-Path (Resolve-Path -LiteralPath $OutDir).Path $name
if (Test-Path -LiteralPath "$dst.log") { throw "Choose a fresh output directory for $name" }
$oldDrivers=$env:VK_DRIVER_FILES
$oldIcd=$env:VK_ICD_FILENAMES
try {
    $env:VK_DRIVER_FILES=$icd.FullName
    $env:VK_ICD_FILENAMES=$icd.FullName
    & $exe @run --png "$dst.png" --hdr "$dst.hdr" 2>&1 | Tee-Object -FilePath "$dst.log"
    if ($LASTEXITCODE -ne 0) { throw "RayXel exited with code $LASTEXITCODE" }
} finally {
    $env:VK_DRIVER_FILES=$oldDrivers
    $env:VK_ICD_FILENAMES=$oldIcd
}
