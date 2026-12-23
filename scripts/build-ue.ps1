param(
    [ValidatePattern('^5\.[0-9]+$')][string]$Version = '5.5',
    [string]$EngineRoot = $env:UE_ENGINE_ROOT,
    [switch]$Panel,
    [switch]$Studio,
    [switch]$StudioOpen,
    [switch]$Courtyard,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
if ($Courtyard -and !$StudioOpen) { $Studio=$true }
$root = Split-Path -Parent $PSScriptRoot
if (-not $EngineRoot) {
    $EngineRoot = Get-ItemPropertyValue -Path "HKLM:\SOFTWARE\EpicGames\Unreal Engine\$Version" -Name InstalledDirectory -ErrorAction SilentlyContinue
    if (-not $EngineRoot) { $EngineRoot = Join-Path $env:ProgramFiles "Epic Games\UE_$Version" }
}
if (-not (Test-Path -LiteralPath (Join-Path $EngineRoot 'Engine\Build\BatchFiles\Build.bat'))) {
    throw 'Set -EngineRoot or UE_ENGINE_ROOT to the Unreal Engine installation directory.'
}
$project = Join-Path $root "build\ue-$Version"
$src = Join-Path $project "Source\RayXelLab"
$plugin = Join-Path $project "Plugins\RayXel"
$uproject = Join-Path $project "RayXelLab.uproject"
New-Item -ItemType Directory -Force -Path $src,$plugin,"$project\Content" | Out-Null
function Write-RayXelSource([string]$Path, [string]$Text) {
    if (!(Test-Path -LiteralPath $Path) -or [IO.File]::ReadAllText($Path) -ne $Text) {
        [IO.File]::WriteAllText($Path, $Text)
    }
}
Write-RayXelSource $uproject '{"FileVersion":3,"Modules":[{"Name":"RayXelLab","Type":"Runtime","LoadingPhase":"Default"}],"Plugins":[{"Name":"RayXel","Enabled":true,"SupportedTargetPlatforms":["Win64"]}]}'
Write-RayXelSource "$src\RayXelLab.Build.cs" @"
using UnrealBuildTool;
public class RayXelLab : ModuleRules {
    public RayXelLab(ReadOnlyTargetRules Target) : base(Target) {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
        if (Target.bBuildEditor) PrivateDependencyModuleNames.AddRange(new[] { "UnrealEd", "Slate", "SlateCore", "InputCore", "ToolMenus", "RHI", "Landscape", "RenderCore", "Niagara" });
    }
}
"@
$labSource = @"
#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RayXelLab, "RayXelLab");
"@
if ($Panel -or $Studio -or $StudioOpen) {
    $labSource = [IO.File]::ReadAllText("$root\tests\dcc_panel.cpp") + "`n" + [IO.File]::ReadAllText("$root\tests\dcc_studio.inl") + "`n" + [IO.File]::ReadAllText("$root\tests\dcc_courtyard.inl")
}
# Copy-Item preserves the old timestamp and UBT may reuse the smoke-only DLL.
Write-RayXelSource "$src\RayXelLab.cpp" $labSource
foreach ($kind in @('Game','Editor')) {
    $target = if ($kind -eq 'Editor') { 'RayXelLabEditor' } else { 'RayXelLab' }
    Write-RayXelSource "$project\Source\$target.Target.cs" @"
using UnrealBuildTool;
public class $($target)Target : TargetRules {
    public $($target)Target(TargetInfo Target) : base(Target) {
        Type = TargetType.$kind;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("RayXelLab");
    }
}
"@
}
Copy-Item -Path "$root\plugins\unreal\RayXel\*" -Destination $plugin -Recurse -Force
& "$EngineRoot\Engine\Build\BatchFiles\Build.bat" RayXelLabEditor Win64 Development "-Project=$uproject" -WaitMutex -NoHotReloadFromIDE -MaxParallelActions=4 "-Log=$project\ubt.log" -NoUBA
if ($LASTEXITCODE) { exit $LASTEXITCODE }
if ($Smoke -or $Panel -or $Studio -or $StudioOpen) {
    & python "$root\scripts\package_plugins.py" --stage-ue $Version
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    if ($Studio -or $StudioOpen) {
        # Only this lab invocation requires Unreal's DXR reference renderer.
        $rt = '-ini:Engine:[/Script/Engine.RendererSettings]:r.RayTracing=True,[/Script/Engine.RendererSettings]:r.SkinCache.CompileShaders=True,[/Script/Engine.RendererSettings]:r.PathTracing=True'
        $cmds = '-ExecCmds=r.PathTracing.SamplesPerPixel 64,r.PathTracing.MaxBounces 6,r.PathTracing.ProgressDisplay 0,RayXel.Studio'
        $locationFlags = @()
        if ($Courtyard) { $locationFlags = @('-RayXelCourtyard') }
        if ($StudioOpen) {
            & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor.exe" $uproject /Engine/Maps/Entry -nop4 -NoLiveCoding -dx12 -sm6 $rt @locationFlags -RayXelStudioOpen $cmds
            return
        }
        $log = "$project\RayXelStudio.log"
        & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" $uproject /Engine/Maps/Entry -unattended -NoSound -nosplash -nop4 -NoLiveCoding -RenderOffscreen -NoAnalytics -dx12 -sm6 $rt @locationFlags -RayXelStudioTest $cmds "-abslog=$log" -stdout
        if ($LASTEXITCODE -or !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel studio passed') -or
            !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel viewport bypass: [1-9][0-9]* draws, 0 base passes')) {
            throw "RayXel studio test failed ($log)"
        }
        if ($Courtyard -and (
            !(Select-String -Quiet -LiteralPath $log -Pattern '0 fallbacks.*110 particles.*80 ribbon segments.*3 FX materials.*3 procedural sections') -or
            !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel cloud layer 1024x512 shadow 1 max optical depth [1-9]') -or
            !(Select-String -Quiet -LiteralPath $log -Pattern 'courtyard custom Niagara renderers 3'))) {
            throw "Expected world-space surfaces, cloud shadow data and custom Niagara profiles ($log)"
        }
        if (!$Panel) { return }
    }
    if ($Panel) {
        $log = "$project\RayXelPanel.log"
        $extra = @()
        if ($Studio) { $extra = @('-dx12','-sm6',$rt,'-RayXelOutdoorPT') }
        & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" $uproject -unattended -NoSound -nosplash -nop4 -NoLiveCoding -RenderOffscreen -NoAnalytics @extra -RayXelPanelTest "-abslog=$log" "-ExecCmds=RayXel.TestPanel" -stdout
        if ($LASTEXITCODE -or !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel UI passed') -or
            !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel viewport bypass: [1-9][0-9]* draws, 0 base passes') -or
            (Select-String -Quiet -LiteralPath $log -Pattern 'draws, [1-9][0-9]* base passes')) {
            throw "RayXel preview test failed ($log)"
        }
        $updates = @(Select-String -LiteralPath $log -Pattern 'RayXel live update (\d+) bytes in (.+)$')
        $jobs = @($updates | ForEach-Object { $_.Matches[0].Groups[2].Value } | Sort-Object -Unique)
        # Slow frames may merge adjacent edits in one RXD3 batch. Each of the
        # five payloads still has to occur in order, within the same worker.
        $payloads = @($updates | ForEach-Object { [int]$_.Matches[0].Groups[1].Value - 8 })
        $fx = 3 * 20 + 110 * 52 + 70 * 72
        $sun = 4 + 92 + 12 + 1024 * 512 * 8 + 12 + 24
        $expected = @(72,588,$fx,76,$sun)
        # Replacing the painted surface with a world-projected engine material
        # can change UV channel. This sends a new section and three baked maps.
        $projected = Select-String -Quiet -LiteralPath $log -Pattern 'RayXel procedural .*UV[0-9]+ baked at .*Z=168'
        $step = 0
        foreach ($size in $payloads) {
            $remaining = $size
            while ($remaining -gt 0 -and $step -lt $expected.Count) {
                if ($step -eq 3 -and $projected) {
                    $bytes = if ($remaining -ge $sun) { $remaining - $sun } else { $remaining }
                    $geometry = $bytes - (3 * (16 + 4 * 512 * 512) + 12 + 136 + 12)
                    if ($geometry -lt 108 -or $geometry -gt 8192 -or $geometry % 4) { break }
                    $remaining -= $bytes
                } else {
                    $remaining -= $expected[$step]
                }
                $step++
            }
            if ($remaining -ne 0) { throw "Unexpected RayXel edit sizes ($payloads) in $log" }
        }
        if ($jobs.Count -ne 1 -or $step -ne $expected.Count -or
            !(Select-String -Quiet -LiteralPath $log -Pattern '110 particles.*40 ribbon segments.*2 FX materials') -or
            @(Select-String -LiteralPath $log -Pattern 'RayXel sync [0-9]+ instances').Count -ne 2) {
            throw "Expected transform, pose, Niagara, material and sunlight patches in the same worker ($log)"
        }
        if ($Studio) { & "$PSScriptRoot\compare-ue.ps1" -Version $Version -Courtyard:$Courtyard }
        return
    }
    $log = "$project\RayXelSmoke.log"
    & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" $uproject -unattended -NoSound -nosplash -nop4 -NoLiveCoding -NullRHI -NoAnalytics -RayXelSmoke "-abslog=$log" "-ExecCmds=RayXel.Smoke,Quit" -stdout
    if ($LASTEXITCODE -or !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel smoke passed')) {
        throw "RayXel smoke test failed ($log)"
    }
}
