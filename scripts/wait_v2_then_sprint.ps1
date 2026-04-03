# Poll latest ablation v2 run until epoch 14 validation appears, then run 20-ep sprint (single GPU).
$ErrorActionPreference = "Stop"
$repo = "E:\SE-ResUNet\SE-ResUNet"
$logBase = Join-Path $repo "logs\ablation"
$trace = Join-Path $repo "sprint_autostart.log"

function Write-Trace($msg) {
    $line = "$(Get-Date -Format o) $msg"
    Add-Content -Path $trace -Value $line
    Write-Host $line
}

while ($true) {
    $latest = Get-ChildItem $logBase -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '_ablation_v2_baseline_CA$' } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($latest) { break }
    Write-Trace "No v2 run directory yet under $logBase ; sleep 120s"
    Start-Sleep -Seconds 120
}

$logPath = Join-Path $latest.FullName "log.log"
Write-Trace "Watching v2 folder $($latest.Name)"

while ($true) {
    if (-not (Test-Path $logPath)) {
        Start-Sleep -Seconds 120
        continue
    }
    $text = Get-Content $logPath -Raw -ErrorAction SilentlyContinue
    if ($text -and $text.Contains("Beginning Epoch 14")) {
        $idx = $text.LastIndexOf("Beginning Epoch 14")
        $tail = $text.Substring($idx)
        if ($tail -match "/432\s*=") {
            Write-Trace "v2 complete (epoch 14 validation seen in log)"
            break
        }
    }
    Start-Sleep -Seconds 120
}

$pth = Join-Path $latest.FullName "best_model.pth"
if (-not (Test-Path $pth)) {
    Write-Trace "ERROR: missing best_model.pth in $($latest.FullName)"
    exit 2
}
if ((Get-Item $pth).Length -lt 1024) {
    Write-Trace "ERROR: best_model.pth too small"
    exit 2
}

Write-Trace "Launching scripts\run_hperf_sprint_20ep.ps1"
& (Join-Path $repo "scripts\run_hperf_sprint_20ep.ps1")
$code = $LASTEXITCODE
Write-Trace "Sprint finished with exit code $code"
exit $code
