param(
  [int]$BatchSizeTrain = 128,
  [int]$BatchSizeTest = 256,
  [int]$Workers = 6
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$DataDir = "$Root\reid\data\external_warmup\mars_heavy512_market96_msmt96_clean_eval_20260426"
$TrainCsv = "$DataDir\train.csv"
$ValCsv = "$DataDir\val.csv"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$SaveDir = "$Root\reid\outputs\mars_heavy_clean_x025_smoke128_20260426"
$LogDir = "$Root\reid\outputs\logs"
$Log = "$LogDir\mars_heavy_clean_x025_smoke128_20260426_train.log"
$Report = "$SaveDir\train_ready_report.json"
$Metrics = "$SaveDir\metrics.jsonl"
$Live = "$SaveDir\live_status.json"
$Integrity = "$DataDir\manifest_integrity_report.json"
$Quality = "$DataDir\data_quality_deep_audit.json"

New-Item -ItemType Directory -Force $SaveDir, $LogDir | Out-Null

# Torchreid emits a harmless Cython-rank warning from this module on import.
# Suppress only that warning so PowerShell does not render it as NativeCommandError.
$env:PYTHONWARNINGS = "ignore::UserWarning:torchreid.reid.metrics.rank"

function Invoke-PythonStrict {
  param(
    [Parameter(Mandatory=$true)][scriptblock]$Command,
    [string]$FailureMessage = "Python command failed"
  )
  $oldErrorActionPreference = $ErrorActionPreference
  try {
    # torchreid writes harmless import warnings to stderr. Do not let PowerShell
    # convert native stderr into a terminating NativeCommandError; use exit code.
    $ErrorActionPreference = "Continue"
    & $Command
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $oldErrorActionPreference
  }
  if ($exitCode -ne 0) {
    throw "$FailureMessage with exit code $exitCode"
  }
}

Write-Host "MARS-heavy clean x0.25 smoke training"
Write-Host "Python: $Python"
Write-Host "Train CSV: $TrainCsv"
Write-Host "Val CSV: $ValCsv"
Write-Host "Init checkpoint: $InitCheckpoint"
Write-Host "Save dir: $SaveDir"
Write-Host "Log: $Log"
Write-Host "Live status: $Live"
Write-Host "Metrics JSONL: $Metrics"

Invoke-PythonStrict -FailureMessage "Manifest integrity gate failed: $Integrity" -Command {
  & $Python "$Root\scripts\check_reid_training_manifest.py" `
    --train-csv $TrainCsv `
    --val-csv $ValCsv `
    --out-json $Integrity `
    --check-files
}

Invoke-PythonStrict -FailureMessage "Data quality audit failed: $Quality" -Command {
  & $Python "$Root\scripts\audit_reid_training_data_quality.py" `
    --train-csv $TrainCsv `
    --val-csv $ValCsv `
    --out-json $Quality
}

Invoke-PythonStrict -FailureMessage "MARS-heavy clean smoke training failed. If this is CUDA OOM, rerun with -BatchSizeTrain 96 or 64. See log: $Log" -Command {
  & $Python -u "$Root\scripts\reid_train_osnet.py" `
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
    --verbose 2>&1 | Tee-Object -FilePath $Log
}

Write-Host "Smoke training completed."
Write-Host "Next: inspect $Metrics and $Live before full training."
