param(
  [switch]$Watch,
  [int]$IntervalSeconds = 10
)

$ErrorActionPreference = "Continue"

$Root = "D:\orchard_farmer_group1"
$LogPath = "$Root\reid\outputs\logs\mars_heavy512_market96_msmt96_osnet_x025_20260426_train.log"
$ReportJson = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426_report.json"

function Read-LastEpochLine {
  if (-not (Test-Path $LogPath)) {
    return $null
  }
  $lines = Get-Content -LiteralPath $LogPath -Tail 200
  for ($i = $lines.Count - 1; $i -ge 0; $i--) {
    if ($lines[$i] -like "epoch:*") {
      return $lines[$i]
    }
  }
  return $null
}

function Show-TrainingStatus {
  Clear-Host
  Write-Host "ReID training monitor $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
  Write-Host ""

  Write-Host "[GPU]"
  $gpuQuery = & nvidia-smi --query-gpu=temperature.gpu,pstate,power.draw,memory.used,memory.total,utilization.gpu,utilization.memory --format=csv,noheader,nounits 2>$null
  if ($LASTEXITCODE -eq 0 -and $gpuQuery) {
    Write-Host "temp,pstate,power_w,mem_used_mb,mem_total_mb,gpu_util_pct,mem_util_pct"
    $gpuQuery
  } else {
    nvidia-smi
  }
  Write-Host ""

  Write-Host "[Python processes]"
  Get-Process python -ErrorAction SilentlyContinue |
    Sort-Object WorkingSet -Descending |
    Select-Object -First 12 Id,CPU,@{Name='RAM_GB';Expression={[math]::Round($_.WorkingSet/1GB,2)}},Path |
    Format-Table -AutoSize

  Write-Host "[Memory]"
  Get-Counter '\Memory\Available MBytes','\Memory\Committed Bytes','\Memory\Commit Limit' |
    Select-Object -ExpandProperty CounterSamples |
    Select-Object Path,CookedValue |
    Format-Table -AutoSize

  Write-Host "[Last training line]"
  $last = Read-LastEpochLine
  if ($last) {
    Write-Host $last
  } else {
    Write-Host "No epoch line found yet."
  }

  Write-Host ""
  if (Test-Path $ReportJson) {
    Write-Host "Final report exists: $ReportJson"
  } else {
    Write-Host "Final report not written yet."
  }
}

if ($Watch) {
  while ($true) {
    Show-TrainingStatus
    Write-Host "Press Ctrl+C to stop monitor only; it will not stop training."
    Start-Sleep -Seconds $IntervalSeconds
  }
} else {
  Show-TrainingStatus
  Write-Host "One-shot status complete. Use -Watch to refresh continuously."
}
