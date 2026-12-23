param([ValidatePattern('^5\.[0-9]+$')][string]$Version = '5.5',[switch]$Courtyard)
$ErrorActionPreference = 'Stop'
$lab = Join-Path (Split-Path -Parent $PSScriptRoot) "build\ue-$Version"
$page = [IO.File]::ReadAllText("$PSScriptRoot\compare-ue.html").Replace('%%VERSION%%',$Version)
$set = if ($Courtyard) { 'Courtyard' } else { 'Studio' }
$file = if ($Courtyard) { 'Comparaison-Cour-PT.html' } else { 'Comparaison-PT.html' }
$page = $page.Replace('%%SET%%',$set)
$size = $null
foreach ($capture in "${set}Unreal","${set}RayXel",'RayXelOutdoorPT','RayXelViewport') {
    $png = [IO.File]::ReadAllBytes("$lab\Saved\$capture.png")
    if ($png.Length -lt 24 -or [Text.Encoding]::ASCII.GetString($png,12,4) -ne 'IHDR') {
        throw "Expected a PNG capture from RayXelLab ($capture)"
    }
    $w = [Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32($png,16))
    $h = [Net.IPAddress]::NetworkToHostOrder([BitConverter]::ToInt32($png,20))
    if ($size -and $size -ne "$w/$h") { throw 'Comparison requires matching viewport dimensions' }
    $size = "$w/$h"
    $page = $page.Replace("%%$capture%%",[Convert]::ToBase64String($png))
}
$page = $page.Replace('%%RATIO%%',$size).Replace('%%WIDTH%%',"$w").Replace('%%HEIGHT%%',"$h")
[IO.File]::WriteAllText("$lab\Saved\$file",$page,[Text.UTF8Encoding]::new($false))
Write-Host "RayXelLab - $lab\Saved\$file"
