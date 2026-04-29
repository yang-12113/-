param(
  [int]$MarsCap = 1024,
  [int]$MarketCap = 96,
  [int]$MsmtCap = 96,
  [int]$BatchSizeTrain = 160,
  [int]$BatchSizeTest = 256,
  [int]$Workers = 6,
  [int]$MaxEpoch = 30,
  [int]$MonitorPollSeconds = 1800,
  [int]$MonitorMaxHours = 18,
  [string]$RunName = "mars_heavy1024_market96_msmt96_x025_full_20260426",
  [switch]$NoMonitor
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$DataDir = "$Root\reid\data\external_warmup\mars_heavy${MarsCap}_market${MarketCap}_msmt${MsmtCap}_clean_eval_20260426"
$TrainCsv = "$DataDir\train.csv"
$ValCsv = "$DataDir\val.csv"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$SaveDir = "$Root\reid\outputs\$RunName"
$LogDir = "$Root\reid\outputs\logs"
$TrainLog = "$LogDir\${RunName}_train.log"
$LaunchLog = "$LogDir\${RunName}_launcher.log"
$Report = "$SaveDir\train_ready_report.json"
$Metrics = "$SaveDir\metrics.jsonl"
$Live = "$SaveDir\live_status.json"
$Integrity = "$DataDir\manifest_integrity_report.json"
$Quality = "$DataDir\data_quality_deep_audit.json"
$MonitorScript = "$Root\scripts\monitor_reid_training_overnight_20260426.ps1"

New-Item -ItemType Directory -Force $DataDir, $SaveDir, $LogDir | Out-Null
Start-Transcript -Path $LaunchLog -Append | Out-Null

$env:PYTHONWARNINGS = "ignore::UserWarning:torchreid.reid.metrics.rank"

function Invoke-Step {
  param(
    [Parameter(Mandatory=$true)][scriptblock]$Command,
    [Parameter(Mandatory=$true)][string]$FailureMessage
  )
  & $Command
  $ExitCode = $LASTEXITCODE
  if ($ExitCode -ne 0) {
    throw "$FailureMessage with exit code $ExitCode"
  }
}

function Assert-NoActiveReidTraining {
  $Procs = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -match "python" -and $_.CommandLine -match "reid_train_osnet.py" })
  if ($Procs.Count -gt 0) {
    $Details = ($Procs | ForEach-Object { "pid=$($_.ProcessId) cmd=$($_.CommandLine)" }) -join "`n"
    throw "Active ReID training process exists. Stop it before launching this run.`n$Details"
  }
}

function Assert-ManifestGate {
  $IntegrityJson = Get-Content $Integrity -Raw | ConvertFrom-Json
  if (-not $IntegrityJson.ok_for_training) {
    throw "Manifest gate failed: $($IntegrityJson.blocking_errors -join '; ')"
  }
  if ($IntegrityJson.train_val_image_path_overlap -ne 0) {
    throw "Manifest gate failed: train_val_image_path_overlap=$($IntegrityJson.train_val_image_path_overlap)"
  }
  foreach ($Item in $IntegrityJson.train_val_original_identity_overlap_by_source.PSObject.Properties) {
    if ([int]$Item.Value -ne 0) {
      throw "Manifest gate failed: original identity overlap $($Item.Name)=$($Item.Value)"
    }
  }
  if ($IntegrityJson.train.market1501_junk_rows -ne 0 -or $IntegrityJson.val.market1501_junk_rows -ne 0) {
    throw "Manifest gate failed: Market1501 junk rows present"
  }
  if ($IntegrityJson.train.missing_files -ne 0 -or $IntegrityJson.val.missing_files -ne 0) {
    throw "Manifest gate failed: missing files present"
  }
  if ($IntegrityJson.train.pid_collisions -ne 0 -or $IntegrityJson.val.pid_collisions -ne 0) {
    throw "Manifest gate failed: pid collisions present"
  }
}

function Assert-QualityGate {
  $QualityJson = Get-Content $Quality -Raw | ConvertFrom-Json
  $Blocking = @($QualityJson.risk_flags | Where-Object { "$_" -like "blocking:*" })
  if ($Blocking.Count -gt 0) {
    throw "Data quality gate has blocking risks: $($Blocking -join '; ')"
  }
}

try {
  Write-Host "MARS-heavy 1024 x0.25 full training launcher"
  Write-Host "Python: $Python"
  Write-Host "DataDir: $DataDir"
  Write-Host "SaveDir: $SaveDir"
  Write-Host "TrainLog: $TrainLog"
  Write-Host "LaunchLog: $LaunchLog"
  Write-Host "BatchSizeTrain: $BatchSizeTrain"
  Write-Host "BatchSizeTest: $BatchSizeTest"
  Write-Host "Workers: $Workers"
  Write-Host "MaxEpoch: $MaxEpoch"
  Write-Host "MarsCap: $MarsCap"
  Write-Host "MarketCap: $MarketCap"
  Write-Host "MsmtCap: $MsmtCap"

  Assert-NoActiveReidTraining

  Write-Host "GPU before training:"
  nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader

  Invoke-Step -FailureMessage "Build 1024 manifest failed" -Command {
    & $Python "$Root\scripts\build_reid_mars_heavy_manifest.py" `
      --out-dir $DataDir `
      --mars-cap $MarsCap `
      --market-cap $MarketCap `
      --msmt-cap $MsmtCap `
      --max-val-gallery-per-id 16
  }

  Invoke-Step -FailureMessage "Manifest integrity gate failed" -Command {
    & $Python "$Root\scripts\check_reid_training_manifest.py" `
      --train-csv $TrainCsv `
      --val-csv $ValCsv `
      --out-json $Integrity `
      --check-files
  }
  Assert-ManifestGate

  Invoke-Step -FailureMessage "Data quality audit failed" -Command {
    & $Python "$Root\scripts\audit_reid_training_data_quality.py" `
      --train-csv $TrainCsv `
      --val-csv $ValCsv `
      --out-json $Quality
  }
  Assert-QualityGate

  Invoke-Step -FailureMessage "Dry-run gate failed. Do not start full training." -Command {
    & $Python "$Root\scripts\reid_train_osnet.py" `
      --train-csv $TrainCsv `
      --val-csv $ValCsv `
      --save-dir $SaveDir `
      --report-json $Report `
      --model-name osnet_x0_25 `
      --batch-size-train $BatchSizeTrain `
      --batch-size-test $BatchSizeTest `
      --workers $Workers `
      --lr 0.0001 `
      --weight-decay 0.0005 `
      --max-epoch 1 `
      --eval-freq 1 `
      --engine triplet `
      --optimizer adam `
      --lr-scheduler multi_step `
      --stepsize 1 `
      --gamma 0.1 `
      --train-sampler RandomIdentitySampler `
      --num-instances 4 `
      --margin 0.3 `
      --weight-t 1.0 `
      --weight-x 1.0 `
      --init-checkpoint $InitCheckpoint `
      --metrics-jsonl $Metrics `
      --live-status-json $Live `
      --disable-pin-memory `
      --dry-run
  }

  if (-not $NoMonitor) {
    $MonitorArgs = @(
      "-NoProfile",
      "-ExecutionPolicy", "Bypass",
      "-File", $MonitorScript,
      "-SaveDir", $SaveDir,
      "-Log", $TrainLog,
      "-PollSeconds", "$MonitorPollSeconds",
      "-MaxHours", "$MonitorMaxHours"
    )
    $MonitorProc = Start-Process -FilePath "powershell.exe" -ArgumentList $MonitorArgs -WindowStyle Hidden -PassThru
    Write-Host "Started monitor pid=$($MonitorProc.Id)"
  }

  $ArgsList = @(
    "-u", "$Root\scripts\reid_train_osnet.py",
    "--train-csv", $TrainCsv,
    "--val-csv", $ValCsv,
    "--save-dir", $SaveDir,
    "--report-json", $Report,
    "--model-name", "osnet_x0_25",
    "--batch-size-train", "$BatchSizeTrain",
    "--batch-size-test", "$BatchSizeTest",
    "--workers", "$Workers",
    "--lr", "0.0001",
    "--weight-decay", "0.0005",
    "--max-epoch", "$MaxEpoch",
    "--eval-freq", "5",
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
    "--metrics-jsonl", $Metrics,
    "--live-status-json", $Live,
    "--disable-pin-memory",
    "--verbose"
  )

  Write-Host "Starting full training..."
  $OldErrorActionPreference = $ErrorActionPreference
  try {
    # torchreid logs INFO/WARNING to stderr. With ErrorActionPreference=Stop,
    # Windows PowerShell can terminate the pipeline even when python is healthy.
    # During the native training process, rely on the process exit code only.
    $ErrorActionPreference = "Continue"
    & $Python @ArgsList 2>&1 | Tee-Object -FilePath $TrainLog
    $TrainExit = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $OldErrorActionPreference
  }
  if ($TrainExit -ne 0) {
    throw "MARS-heavy 1024 full training failed with exit code $TrainExit. If this is CUDA OOM or Windows 1455, rerun with -BatchSizeTrain 128."
  }

  Write-Host "Training completed. Do not promote automatically; run explicit A/B first."
} finally {
  Stop-Transcript | Out-Null
}
