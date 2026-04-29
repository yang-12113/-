param(
  [Parameter(Mandatory=$true)][string]$SaveDir,
  [Parameter(Mandatory=$true)][string]$Log,
  [string]$StderrLog = "",
  [int]$PollSeconds = 1800,
  [int]$MaxHours = 18
)

$ErrorActionPreference = "Continue"

New-Item -ItemType Directory -Force $SaveDir | Out-Null
$Monitor = Join-Path $SaveDir "overnight_monitor.log"
$Started = Get-Date

function Write-MonitorLine {
  param([string]$Text)
  $Text | Tee-Object -FilePath $Monitor -Append | Out-Null
}

function Get-TrainingProcesses {
  Get-CimInstance Win32_Process |
    Where-Object {
      $_.Name -match "python" -and
      $_.CommandLine -match "reid_train_osnet.py" -and
      $_.CommandLine -match [regex]::Escape($SaveDir)
    } |
    Select-Object ProcessId,CommandLine
}

Write-MonitorLine "===== monitor started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
Write-MonitorLine "SaveDir: $SaveDir"
Write-MonitorLine "Log: $Log"
if ($StderrLog) {
  Write-MonitorLine "StderrLog: $StderrLog"
}
Write-MonitorLine "PollSeconds: $PollSeconds"
Write-MonitorLine "MaxHours: $MaxHours"

while ($true) {
  $Now = Get-Date
  $ElapsedHours = ($Now - $Started).TotalHours
  Write-MonitorLine ""
  Write-MonitorLine "===== $($Now.ToString('yyyy-MM-dd HH:mm:ss')) elapsed_hours=$([math]::Round($ElapsedHours, 2)) ====="

  $Procs = @(Get-TrainingProcesses)
  if ($Procs.Count -eq 0) {
    Write-MonitorLine "training_process: none"
  } else {
    Write-MonitorLine "training_process_count: $($Procs.Count)"
    foreach ($Proc in $Procs) {
      Write-MonitorLine "pid=$($Proc.ProcessId)"
    }
  }

  $Live = Join-Path $SaveDir "live_status.json"
  if (Test-Path $Live) {
    Write-MonitorLine "live_status:"
    Get-Content $Live -Raw | Tee-Object -FilePath $Monitor -Append | Out-Null
  } else {
    Write-MonitorLine "live_status: missing"
  }

  $Metrics = Join-Path $SaveDir "metrics.jsonl"
  if (Test-Path $Metrics) {
    Write-MonitorLine "latest_metrics:"
    Get-Content $Metrics -Tail 5 | Tee-Object -FilePath $Monitor -Append | Out-Null
  } else {
    Write-MonitorLine "latest_metrics: missing"
  }

  Write-MonitorLine "gpu:"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader |
    Tee-Object -FilePath $Monitor -Append | Out-Null

  if (Test-Path $Log) {
    Write-MonitorLine "last_log_lines:"
    Get-Content $Log -Tail 30 | Tee-Object -FilePath $Monitor -Append | Out-Null
  } else {
    Write-MonitorLine "last_log_lines: log missing"
  }

  if ($StderrLog) {
    if (Test-Path $StderrLog) {
      Write-MonitorLine "last_stderr_lines:"
      Get-Content $StderrLog -Tail 20 | Tee-Object -FilePath $Monitor -Append | Out-Null
    } else {
      Write-MonitorLine "last_stderr_lines: stderr log missing"
    }
  }

  if ($ElapsedHours -ge $MaxHours) {
    Write-MonitorLine "monitor_exit: max hours reached"
    break
  }

  if ($Procs.Count -eq 0 -and $ElapsedHours -gt 0.08) {
    Write-MonitorLine "monitor_exit: training process ended"
    break
  }

  Start-Sleep -Seconds $PollSeconds
}

Write-MonitorLine "===== monitor ended $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ====="
