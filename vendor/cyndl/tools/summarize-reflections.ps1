# SPDX-License-Identifier: MIT
# Read completed captures only. No GPU work.
param([Parameter(Mandatory=$true)][string]$Directory)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $Directory).Path
$culture = [System.Globalization.CultureInfo]::InvariantCulture
function Format-Number([double]$Value) {
    $Value.ToString('G10', $culture)
}
function Read-Number([string]$Value) {
    $v = [double]::Parse($Value, $culture)
    if ([double]::IsInfinity($v) -or [double]::IsNaN($v)) {throw 'Nonfinite metric'}
    return $v
}
$rows = Import-Csv -LiteralPath (Join-Path $root 'metrics.csv')
$timings = Import-Csv -LiteralPath (Join-Path $root 'timings.csv')
if ($rows.Count -ne 4536 -or $timings.Count -ne 144) {throw 'Incomplete reflection series'}
$groups = $rows | Group-Object roughness,seed,phase,divisor,region,direction
if ($groups.Count -ne 648) {throw 'Wrong number of measurement groups'}
$totals = foreach ($group in $groups) {
    $first = $group.Group[0]
    $n = $group.Count
    $expected = @{fixed=1;motion=16;held=4}[$first.phase]
    if ($n -ne $expected -or ($group.Group.frame | Sort-Object -Unique).Count -ne $expected) {
        throw 'Missing or duplicate frames'
    }
    $values = [ordered]@{
        roughness = Format-Number ([math]::Round((Read-Number $first.roughness),2))
        seed = $first.seed
        phase = $first.phase
        divisor = $first.divisor
        region = $first.region
        direction = $first.direction
        frames = $n
    }
    foreach ($metric in 'hdr_rmse','local_rmse','luma_p95','ref_p95','peak_distance_px','delta_error_px') {
        if ($metric -eq 'delta_error_px' -and $first.phase -ne 'motion') {
            $values[$metric] = ''
            continue
        }
        $total = 0.0
        foreach ($row in $group.Group) {$total += Read-Number $row.$metric}
        $values[$metric] = Format-Number ($total / $n)
    }
    [pscustomobject]$values
}
$totals | Export-Csv -NoTypeInformation -Encoding UTF8 -LiteralPath (Join-Path $root 'summary.csv')
Write-Output "Validated $($rows.Count) region measurements and $($timings.Count) timing rows."
