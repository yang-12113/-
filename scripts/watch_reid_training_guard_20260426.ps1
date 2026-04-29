param(
  [Parameter(Mandatory=$true)][string]$SaveDir,
  [Parameter(Mandatory=$true)][string]$TrainLog,
  [int]$PollSeconds = 300,
  [int]$MaxHours = 18
)

$ErrorActionPreference = "Continue"

New-Item -ItemType Directory -Force $SaveDir | Out-Null

$Started = Get-Date
$GuardLog = Join-Path $SaveDir "night_guard_monitor.log"
$StatusJsonl = Join-Path $SaveDir "night_guard_status.jsonl"
$SummaryJson = Join-Path $SaveDir "night_guard_summary.json"
$AlertsLog = Join-Path $SaveDir "night_guard_alerts.log"

function Write-GuardLine {
  param([string]$Text)
  $Text | Tee-Object -FilePath $GuardLog -Append | Out-Null
}

function Get-TrainingProcesses {
  Get-CimInstance Win32_Process |
    Where-Object {
      $_.Name -match "python" -and
      $_.CommandLine -match "reid_train_osnet.py" -and
      $_.CommandLine -match [regex]::Escape($SaveDir)
    } |
    Select-Object ProcessId,ParentProcessId,Name,ExecutablePath,CommandLine
}

function Get-GpuSnapshot {
  $raw = nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader 2>$null
  if (-not $raw) {
    return @{ raw = "nvidia-smi unavailable" }
  }
  $parts = $raw -split ","
  return @{
    raw = $raw
    timestamp = $parts[0].Trim()
    name = $parts[1].Trim()
    utilization_gpu = $parts[2].Trim()
    memory_used = $parts[3].Trim()
    memory_total = $parts[4].Trim()
    power_draw = $parts[5].Trim()
    temperature_gpu = $parts[6].Trim()
  }
}

function Read-LiveStatus {
  $path = Join-Path $SaveDir "live_status.json"
  if (-not (Test-Path $path)) {
    return $null
  }
  try {
    return Get-Content $path -Raw | ConvertFrom-Json
  } catch {
    return $null
  }
}

function Read-LatestMetrics {
  $path = Join-Path $SaveDir "metrics.jsonl"
  if (-not (Test-Path $path)) {
    return @()
  }
  return @(Get-Content $path -Tail 5)
}

function Scan-RecentErrors {
  if (-not (Test-Path $TrainLog)) {
    return @()
  }
  $patterns = @(
    "OutOfMemoryError",
    "CUDA out of memory",
    "RuntimeError:",
    "Traceback",
    "fatal",
    "failed with exit code",
    "Couldn't map view of shared file",
    "error code: <1455>",
    "NaN",
    "nan"
  )
  $tail = @(Get-Content $TrainLog -Tail 400)
  $hits = @()
  foreach ($line in $tail) {
    foreach ($pattern in $patterns) {
      if ($line -match [regex]::Escape($pattern)) {
        $hits += $line
        break
      }
    }
  }
  return @($hits | Select-Object -Unique)
}

Write-GuardLine "===== night guard started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
Write-GuardLine "SaveDir: $SaveDir"
Write-GuardLine "TrainLog: $TrainLog"
Write-GuardLine "PollSeconds: $PollSeconds"
Write-GuardLine "MaxHours: $MaxHours"
Write-GuardLine "StatusJsonl: $StatusJsonl"
Write-GuardLine "AlertsLog: $AlertsLog"

$lastAlertHash = ""

while ($true) {
  $now = Get-Date
  $elapsedHours = [math]::Round(($now - $Started).TotalHours, 4)
  $procs = @(Get-TrainingProcesses)
  $gpu = Get-GpuSnapshot
  $live = Read-LiveStatus
  $metrics = @(Read-LatestMetrics)
  $errors = @(Scan-RecentErrors)

  $train = $null
  if ($live -and $live.train) {
    $train = $live.train
  }

  $status = [ordered]@{
    wall_time = $now.ToString("yyyy-MM-dd HH:mm:ss")
    elapsed_hours = $elapsedHours
    training_process_count = $procs.Count
    training_pids = @($procs | ForEach-Object { $_.ProcessId })
    gpu = $gpu
    train = $train
    latest_metrics = $metrics
    recent_error_count = $errors.Count
    recent_errors = @($errors | Select-Object -First 20)
  }

  ($status | ConvertTo-Json -Depth 8 -Compress) | Add-Content -Path $StatusJsonl -Encoding UTF8
  ($status | ConvertTo-Json -Depth 8) | Set-Content -Path $SummaryJson -Encoding UTF8

  Write-GuardLine ""
  Write-GuardLine "===== $($now.ToString('yyyy-MM-dd HH:mm:ss')) elapsed_hours=$elapsedHours ====="
  Write-GuardLine "process_count=$($procs.Count) pids=$(@($procs | ForEach-Object { $_.ProcessId }) -join ',')"
  Write-GuardLine "gpu=$($gpu.raw)"
  if ($train) {
    Write-GuardLine "train=epoch $($train.epoch)/$($train.max_epoch) step $($train.step)/$($train.steps_per_epoch) loss_t=$($train.loss_t) loss_x=$($train.loss_x) acc=$($train.acc) lr=$($train.lr) batch_time=$($train.batch_time_avg) data_time=$($train.data_time_avg)"
  } else {
    Write-GuardLine "train=live_status_missing_or_unreadable"
  }
  if ($metrics.Count -gt 0) {
    Write-GuardLine "latest_metrics:"
    foreach ($m in $metrics) {
      Write-GuardLine $m
    }
  } else {
    Write-GuardLine "latest_metrics=none_yet"
  }

  if ($errors.Count -gt 0) {
    $alertText = ($errors | Select-Object -First 20) -join "`n"
    $alertHash = [string]$alertText.GetHashCode()
    if ($alertHash -ne $lastAlertHash) {
      $lastAlertHash = $alertHash
      "===== $($now.ToString('yyyy-MM-dd HH:mm:ss')) recent error patterns =====" | Add-Content -Path $AlertsLog -Encoding UTF8
      $alertText | Add-Content -Path $AlertsLog -Encoding UTF8
    }
    Write-GuardLine "recent_error_count=$($errors.Count) see $AlertsLog"
  } else {
    Write-GuardLine "recent_error_count=0"
  }

  if ($elapsedHours -ge $MaxHours) {
    Write-GuardLine "guard_exit=max_hours_reached"
    break
  }

  if ($procs.Count -eq 0 -and $elapsedHours -gt 0.08) {
    Write-GuardLine "guard_exit=training_process_ended"
    break
  }

  Start-Sleep -Seconds $PollSeconds
}

Write-GuardLine "===== night guard ended $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
