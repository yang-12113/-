$ErrorActionPreference = "Continue"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$DataDir = "$Root\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16"
$TrainCsv = "$DataDir\train.csv"
$ValCsv = "$DataDir\val.csv"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$SaveDir = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426"
$ReportJson = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426_report.json"
$PreflightReportJson = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426_preflight_report.json"
$IntegrityReportJson = "$DataDir\manifest_integrity_report.json"
$LogDir = "$Root\reid\outputs\logs"
$LogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_20260426_train.log"
$ErrLogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_20260426_train.stderr.log"
$PreflightLogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_20260426_preflight.log"

New-Item -ItemType Directory -Force $LogDir | Out-Null

$env:PYTHONWARNINGS = "ignore::UserWarning"

Write-Host "MARS-heavy video-aware ReID x0.25 training"
Write-Host "Python: $Python"
Write-Host "Train CSV: $TrainCsv"
Write-Host "Val CSV: $ValCsv"
Write-Host "Init checkpoint: $InitCheckpoint"
Write-Host "Save dir: $SaveDir"
Write-Host "Log: $LogPath"
Write-Host "Err log: $ErrLogPath"
Write-Host "GPU monitor command in another terminal: nvidia-smi -l 2"

if (-not (Test-Path $TrainCsv)) { throw "Train CSV missing: $TrainCsv. Run scripts\build_reid_mars_heavy_manifest.py first." }
if (-not (Test-Path $ValCsv)) { throw "Val CSV missing: $ValCsv. Run scripts\build_reid_mars_heavy_manifest.py first." }
if (-not (Test-Path $InitCheckpoint)) { throw "Init checkpoint missing: $InitCheckpoint" }

Write-Host "Running manifest integrity gate..."
& $Python "$Root\scripts\check_reid_training_manifest.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --out-json $IntegrityReportJson `
  --check-files
if ($LASTEXITCODE -ne 0) {
  throw "Manifest integrity gate failed. See: $IntegrityReportJson"
}

Write-Host "Running torchreid dry-run gate..."
& $Python "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426_preflight" `
  --report-json $PreflightReportJson `
  --model-name osnet_x0_25 `
  --init-checkpoint $InitCheckpoint `
  --height 256 --width 128 `
  --batch-size-train 96 --batch-size-test 384 --workers 8 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.00015 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 25,40 --gamma 0.1 `
  --max-epoch 50 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda `
  --dry-run *> $PreflightLogPath
if ($LASTEXITCODE -ne 0) {
  throw "Torchreid dry-run gate failed. See: $PreflightLogPath and $PreflightReportJson"
}

$ArchiveStamp = Get-Date -Format "yyyyMMdd_HHmmss"
if (Test-Path $SaveDir) {
  $ArchiveDir = "$SaveDir`_interrupted_$ArchiveStamp"
  Write-Host "Existing save dir found; archiving to: $ArchiveDir"
  Move-Item -LiteralPath $SaveDir -Destination $ArchiveDir
}
if (Test-Path $ReportJson) {
  Move-Item -LiteralPath $ReportJson -Destination "$ReportJson.interrupted_$ArchiveStamp.json"
}
if (Test-Path $LogPath) {
  Move-Item -LiteralPath $LogPath -Destination "$LogPath.interrupted_$ArchiveStamp.log"
}
if (Test-Path $ErrLogPath) {
  Move-Item -LiteralPath $ErrLogPath -Destination "$ErrLogPath.interrupted_$ArchiveStamp.log"
}

& $Python -u "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir $SaveDir `
  --report-json $ReportJson `
  --model-name osnet_x0_25 `
  --init-checkpoint $InitCheckpoint `
  --height 256 --width 128 `
  --batch-size-train 96 --batch-size-test 384 --workers 8 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.00015 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 25,40 --gamma 0.1 `
  --max-epoch 50 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda 2> $ErrLogPath | Tee-Object -FilePath $LogPath

$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
  Write-Host "Last stderr lines:"
  if (Test-Path $ErrLogPath) {
    Get-Content $ErrLogPath -Tail 80
  }
  throw "MARS-heavy ReID training failed with exit code $ExitCode. If this is CUDA OOM, change batch-size-train 96 to 64 and batch-size-test 384 to 256. See log: $LogPath"
}

Write-Host "Training finished. Report: $ReportJson"
