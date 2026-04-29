param(
  [string]$TrainCsv = "D:\orchard_farmer_group1\reid\data\external_warmup\reid_ablation_gate_fast_20260427\A1_mars_market\train.csv",
  [string]$ValCsv = "D:\orchard_farmer_group1\reid\data\external_warmup\reid_ablation_gate_fast_20260427\A1_mars_market\val.csv",
  [string]$ExperimentName = "reid_a1_perf_gate_20260427",
  [int[]]$BatchSizes = @(192, 224),
  [int[]]$WorkerCounts = @(4, 6, 8),
  [int]$MaxSteps = 300,
  [int]$PollSeconds = 5,
  [int]$BatchSizeTest = 256,
  [switch]$Overwrite
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$OutRoot = "$Root\reid\outputs\$ExperimentName"
$LogRoot = "$Root\reid\outputs\logs\$ExperimentName"
$SummaryCsv = Join-Path $OutRoot "perf_summary.csv"
$SummaryJson = Join-Path $OutRoot "perf_summary.json"
$env:PYTHONWARNINGS = "ignore::UserWarning:torchreid.reid.metrics.rank"

function Assert-PathExists($Path, $Label) {
  if (-not (Test-Path -LiteralPath $Path)) {
    throw "$Label does not exist: $Path"
  }
}

function Assert-NoActiveReidTraining {
  $procs = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -match "python" -and $_.CommandLine -match "reid_train_osnet.py" })
  if ($procs.Count -gt 0) {
    $details = ($procs | ForEach-Object { "pid=$($_.ProcessId) cmd=$($_.CommandLine)" }) -join "`n"
    throw "Active ReID training process exists. Stop it before performance benchmark.`n$details"
  }
}

function Stop-ProcessTree([int]$ProcessId) {
  $children = @(Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $ProcessId })
  foreach ($child in $children) {
    Stop-ProcessTree -ProcessId ([int]$child.ProcessId)
  }
  $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
  if ($proc) {
    Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
  }
}

function Read-LiveStatus($Path) {
  if (-not (Test-Path -LiteralPath $Path)) {
    return $null
  }
  try {
    return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
  } catch {
    return $null
  }
}

function Get-GpuSample {
  try {
    $line = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if (-not $line) { return $null }
    $parts = @($line -split "," | ForEach-Object { $_.Trim() })
    return [PSCustomObject]@{
      util = [double]$parts[0]
      memory_used_mb = [double]$parts[1]
      memory_total_mb = [double]$parts[2]
      power_w = [double]$parts[3]
      temperature_c = [double]$parts[4]
    }
  } catch {
    return $null
  }
}

function Append-Row($Row) {
  $object = [PSCustomObject]$Row
  if (Test-Path -LiteralPath $SummaryCsv) {
    $object | Export-Csv -LiteralPath $SummaryCsv -Append -NoTypeInformation -Encoding UTF8
  } else {
    $object | Export-Csv -LiteralPath $SummaryCsv -NoTypeInformation -Encoding UTF8
  }
}

Assert-PathExists $Python "Python"
Assert-PathExists $TrainCsv "Train CSV"
Assert-PathExists $ValCsv "Val CSV"
Assert-PathExists $InitCheckpoint "Init checkpoint"
Assert-NoActiveReidTraining

if ((Test-Path -LiteralPath $OutRoot) -and $Overwrite) {
  Remove-Item -LiteralPath $OutRoot -Recurse -Force
}
if ((Test-Path -LiteralPath $OutRoot) -and -not $Overwrite) {
  throw "Output exists. Pass -Overwrite or choose a new -ExperimentName: $OutRoot"
}
New-Item -ItemType Directory -Force $OutRoot, $LogRoot | Out-Null

$rows = @()
foreach ($batch in $BatchSizes) {
  foreach ($workers in $WorkerCounts) {
    $label = "batch${batch}_workers${workers}"
    $saveDir = Join-Path $OutRoot $label
    $stdoutLog = Join-Path $LogRoot "${label}_stdout.log"
    $stderrLog = Join-Path $LogRoot "${label}_stderr.log"
    $reportJson = Join-Path $saveDir "train_ready_report.json"
    $metricsJsonl = Join-Path $saveDir "metrics.jsonl"
    $liveStatusJson = Join-Path $saveDir "live_status.json"
    New-Item -ItemType Directory -Force $saveDir | Out-Null

    $argsList = @(
      "-u", "$Root\scripts\reid_train_osnet.py",
      "--train-csv", $TrainCsv,
      "--val-csv", $ValCsv,
      "--save-dir", $saveDir,
      "--report-json", $reportJson,
      "--model-name", "osnet_x0_25",
      "--batch-size-train", "$batch",
      "--batch-size-test", "$BatchSizeTest",
      "--workers", "$workers",
      "--lr", "0.0001",
      "--weight-decay", "0.0005",
      "--max-epoch", "1",
      "--eval-freq", "99",
      "--engine", "triplet",
      "--optimizer", "adam",
      "--lr-scheduler", "multi_step",
      "--stepsize", "15,25",
      "--gamma", "0.1",
      "--train-sampler", "RandomIdentitySampler",
      "--num-instances", "4",
      "--margin", "0.3",
      "--weight-t", "1.0",
      "--weight-x", "1.0",
      "--init-checkpoint", $InitCheckpoint,
      "--metrics-jsonl", $metricsJsonl,
      "--live-status-json", $liveStatusJson,
      "--disable-pin-memory",
      "--persistent-workers",
      "--prefetch-factor", "2",
      "--verbose"
    )

    Write-Host "Benchmark $label max_steps=$MaxSteps"
    $start = Get-Date
    $gpuSamples = @()
    $status = "unknown"
    $trainProc = Start-Process -FilePath $Python `
      -ArgumentList $argsList `
      -RedirectStandardOutput $stdoutLog `
      -RedirectStandardError $stderrLog `
      -WindowStyle Hidden `
      -PassThru
    try {
      $trainProc.PriorityClass = "High"
    } catch {
      Write-Host "Warning: unable to raise process priority: $($_.Exception.Message)"
    }

    $lastLive = $null
    try {
      while (-not $trainProc.HasExited) {
        Start-Sleep -Seconds $PollSeconds
        $sample = Get-GpuSample
        if ($sample) {
          $gpuSamples += $sample
        }
        $live = Read-LiveStatus $liveStatusJson
        if ($live -and $live.train) {
          $lastLive = $live
          $step = [int]$live.train.step
          Write-Host ("{0}: step={1}/{2} batch_time={3} data_time={4} gpu={5}%" -f $label, $step, $live.train.steps_per_epoch, $live.train.batch_time_avg, $live.train.data_time_avg, ($(if($sample){$sample.util}else{-1})))
          if ($step -ge $MaxSteps) {
            $status = "stopped_at_max_steps"
            Stop-ProcessTree -ProcessId $trainProc.Id
            break
          }
        }
      }
      if ($trainProc.HasExited -and $status -eq "unknown") {
        $status = if ($trainProc.ExitCode -eq 0) { "completed_before_max_steps" } else { "failed_exit_$($trainProc.ExitCode)" }
      }
    } catch {
      $status = "benchmark_error"
      Stop-ProcessTree -ProcessId $trainProc.Id
      throw
    }

    Start-Sleep -Seconds 2
    $elapsed = [math]::Round(((Get-Date) - $start).TotalSeconds, 2)
    $liveFinal = Read-LiveStatus $liveStatusJson
    if ($liveFinal -and $liveFinal.train) {
      $lastLive = $liveFinal
    }
    $train = if ($lastLive) { $lastLive.train } else { $null }
    $row = [ordered]@{
      label = $label
      batch_size_train = $batch
      workers = $workers
      max_steps = $MaxSteps
      status = $status
      reached_step = if ($train) { $train.step } else { $null }
      steps_per_epoch = if ($train) { $train.steps_per_epoch } else { $null }
      batch_time_avg = if ($train) { $train.batch_time_avg } else { $null }
      data_time_avg = if ($train) { $train.data_time_avg } else { $null }
      acc = if ($train) { $train.acc } else { $null }
      loss_t = if ($train) { $train.loss_t } else { $null }
      loss_x = if ($train) { $train.loss_x } else { $null }
      gpu_util_avg = if ($gpuSamples.Count) { [math]::Round((($gpuSamples | Measure-Object -Property util -Average).Average), 2) } else { $null }
      gpu_mem_max_mb = if ($gpuSamples.Count) { [math]::Round((($gpuSamples | Measure-Object -Property memory_used_mb -Maximum).Maximum), 2) } else { $null }
      gpu_power_avg_w = if ($gpuSamples.Count) { [math]::Round((($gpuSamples | Measure-Object -Property power_w -Average).Average), 2) } else { $null }
      elapsed_sec = $elapsed
      save_dir = $saveDir
      stdout_log = $stdoutLog
      stderr_log = $stderrLog
    }
    $rows += [PSCustomObject]$row
    Append-Row $row
  }
}

$rows | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $SummaryJson -Encoding UTF8
$winner = $rows |
  Where-Object { $_.status -eq "stopped_at_max_steps" -and $_.batch_time_avg } |
  Sort-Object @{Expression={[double]$_.batch_time_avg}; Ascending=$true}, @{Expression={[int]$_.workers}; Ascending=$true}, @{Expression={[int]$_.batch_size_train}; Ascending=$true} |
  Select-Object -First 1

Write-Host "Performance benchmark complete: $SummaryCsv"
if ($winner) {
  Write-Host "Recommended combo: batch=$($winner.batch_size_train) workers=$($winner.workers) batch_time_avg=$($winner.batch_time_avg) data_time_avg=$($winner.data_time_avg)"
} else {
  Write-Host "No stable winner found."
}
