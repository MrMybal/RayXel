param(
    [ValidatePattern('^5\.[0-9]+$')][string]$Version = '5.5',
    [string]$EngineRoot = $env:UE_ENGINE_ROOT,
    [switch]$Panel,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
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
        if (Target.bBuildEditor) PrivateDependencyModuleNames.AddRange(new[] { "UnrealEd", "Slate", "SlateCore", "InputCore" });
    }
}
"@
Write-RayXelSource "$src\RayXelLab.cpp" @"
#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"
IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, RayXelLab, "RayXelLab");
"@
if ($Panel) {
    Copy-Item -LiteralPath "$root\tests\dcc_panel.cpp" -Destination "$src\RayXelLab.cpp"
}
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
if ($Smoke -or $Panel) {
    & python "$root\scripts\package_plugins.py" --stage-ue $Version
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    if ($Panel) {
        $log = "$project\RayXelPanel.log"
        & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" $uproject -unattended -NoSound -nosplash -nop4 -NoLiveCoding -RenderOffscreen -NoAnalytics -RayXelPanelTest "-abslog=$log" "-ExecCmds=RayXel.TestPanel" -stdout
        if ($LASTEXITCODE -or !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel UI passed')) {
            throw "RayXel preview test failed ($log)"
        }
        return
    }
    $log = "$project\RayXelSmoke.log"
    & "$EngineRoot\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" $uproject -unattended -NoSound -nosplash -nop4 -NoLiveCoding -NullRHI -NoAnalytics -RayXelSmoke "-abslog=$log" "-ExecCmds=RayXel.Smoke,Quit" -stdout
    if ($LASTEXITCODE -or !(Select-String -Quiet -LiteralPath $log -Pattern 'RayXel smoke passed')) {
        throw "RayXel smoke test failed ($log)"
    }
}
