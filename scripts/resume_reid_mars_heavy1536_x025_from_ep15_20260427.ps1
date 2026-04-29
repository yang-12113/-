param(
  [int]$BatchSizeTrain = 224,
  [int]$BatchSizeTest = 384,
  [int]$Workers = 2,
  [int]$MaxEpoch = 30,
  [int]$MonitorPollSeconds = 300,
  [int]$MonitorMaxHours = 14
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$TrainCsv = "$Root\reid\data\external_warmup\mars_heavy1536_market96_msmt96_clean_eval_20260426\train.csv"
$ValCsv = "$Root\reid\data\external_warmup\mars_heavy1536_market96_msmt96_clean_eval_20260426\val.csv"
$ResumeCheckpoint = "$Root\reid\outputs\mars_heavy1536_market96_msmt96_x025_batch224_20260426\model\model.pth.tar-15"
$RunName = "mars_heavy1536_market96_msmt96_x025_batch${BatchSizeTrain}_resume_ep15_workers${Workers}_20260427"
$SaveDir = "$Root\reid\outputs\$RunName"
$LogDir = "$Root\reid\outputs\logs"
$TrainLog = "$LogDir\${RunName}_train.log"
$LauncherLog = "$LogDir\${RunName}_launcher.log"
$Report = "$SaveDir\train_ready_report.json"
$Metrics = "$SaveDir\metrics.jsonl"
$Live = "$SaveDir\live_status.json"
$GuardScript = "$Root\scripts\watch_reid_training_guard_20260426.ps1"

New-Item -ItemType Directory -Force $SaveDir, $LogDir | Out-Null
Start-Transcript -Path $LauncherLog -Force | Out-Null

try {
  Write-Host "Resume MARS-heavy 1536 x0.25 training from epoch 15"
  Write-Host "Python: $Python"
  Write-Host "Train CSV: $TrainCsv"
  Write-Host "Val CSV: $ValCsv"
  Write-Host "Resume checkpoint: $ResumeCheckpoint"
  Write-Host "Save dir: $SaveDir"
  Write-Host "Train log: $TrainLog"
  Write-Host "Batch train/test: $BatchSizeTrain / $BatchSizeTest"
  Write-Host "Workers: $Workers"

  foreach ($Path in @($Python, $TrainCsv, $ValCsv, $ResumeCheckpoint, $GuardScript)) {
    if (-not (Test-Path $Path)) {
      throw "Required path not found: $Path"
    }
  }

  $GuardArgs = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", $GuardScript,
    "-SaveDir", $SaveDir,
    "-TrainLog", $TrainLog,
    "-PollSeconds", "$MonitorPollSeconds",
    "-MaxHours", "$MonitorMaxHours"
  )
  $GuardProc = Start-Process -FilePath "powershell.exe" -ArgumentList $GuardArgs -WindowStyle Hidden -PassThru
  Write-Host "Started guard pid=$($GuardProc.Id)"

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
    "--resume-checkpoint", $ResumeCheckpoint,
    "--metrics-jsonl", $Metrics,
    "--live-status-json", $Live,
    "--disable-pin-memory",
    "--verbose"
  )

  Write-Host "Starting resumed training..."
  $OldErrorActionPreference = $ErrorActionPreference
  try {
    $ErrorActionPreference = "Continue"
    & $Python @ArgsList 2>&1 | Tee-Object -FilePath $TrainLog
    $TrainExit = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $OldErrorActionPreference
  }

  if ($TrainExit -ne 0) {
    throw "Resumed ReID training failed with exit code $TrainExit. Check $TrainLog"
  }

  Write-Host "Resumed training completed. Do not promote automatically; run explicit A/B first."
} finally {
  Stop-Transcript | Out-Null
}
