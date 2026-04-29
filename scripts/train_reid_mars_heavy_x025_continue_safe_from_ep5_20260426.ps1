$ErrorActionPreference = "Continue"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$DataDir = "$Root\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16"
$TrainCsv = "$DataDir\train.csv"
$ValCsv = "$DataDir\val.csv"
$InitCheckpoint = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426\model\model.pth.tar-5"
$SaveDir = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426"
$ReportJson = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_report.json"
$PreflightReportJson = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_preflight_report.json"
$IntegrityReportJson = "$DataDir\manifest_integrity_report_continue_safe_from_ep5.json"
$LogDir = "$Root\reid\outputs\logs"
$LogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_train.log"
$ErrLogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_train.stderr.log"
$PreflightLogPath = "$LogDir\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_preflight.log"

New-Item -ItemType Directory -Force $LogDir | Out-Null
New-Item -ItemType File -Force $LogPath | Out-Null
New-Item -ItemType File -Force $ErrLogPath | Out-Null

$env:PYTHONWARNINGS = "ignore::UserWarning"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

Write-Host "MARS-heavy ReID x0.25 safe continuation from epoch5"
Write-Host "Python: $Python"
Write-Host "Train CSV: $TrainCsv"
Write-Host "Val CSV: $ValCsv"
Write-Host "Init checkpoint: $InitCheckpoint"
Write-Host "Save dir: $SaveDir"
Write-Host "Log: $LogPath"
Write-Host "Err log: $ErrLogPath"
Write-Host "Monitor in another terminal:"
Write-Host "  Get-Content $LogPath -Wait -Tail 80"
Write-Host "  nvidia-smi -l 2"
Write-Host ""
Write-Host "Note: this is weight continuation from epoch5, not optimizer-state resume."

if (-not (Test-Path $Python)) { throw "Python missing: $Python" }
if (-not (Test-Path $TrainCsv)) { throw "Train CSV missing: $TrainCsv. Run scripts\build_reid_mars_heavy_manifest.py first." }
if (-not (Test-Path $ValCsv)) { throw "Val CSV missing: $ValCsv. Run scripts\build_reid_mars_heavy_manifest.py first." }
if (-not (Test-Path $InitCheckpoint)) { throw "Init checkpoint missing: $InitCheckpoint. Epoch10 checkpoint was not written because the previous run crashed during eval." }

Write-Host "Running manifest integrity gate..."
& $Python "$Root\scripts\check_reid_training_manifest.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --out-json $IntegrityReportJson `
  --check-files
if ($LASTEXITCODE -ne 0) {
  throw "Manifest integrity gate failed. See: $IntegrityReportJson"
}

Write-Host "Running torchreid dry-run gate with Windows-safe DataLoader settings..."
& $Python "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_preflight" `
  --report-json $PreflightReportJson `
  --model-name osnet_x0_25 `
  --init-checkpoint $InitCheckpoint `
  --height 256 --width 128 `
  --batch-size-train 96 --batch-size-test 192 --workers 6 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.00015 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 20,35 --gamma 0.1 `
  --max-epoch 45 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda `
  --disable-pin-memory `
  --dry-run *> $PreflightLogPath
if ($LASTEXITCODE -ne 0) {
  throw "Torchreid dry-run gate failed. See: $PreflightLogPath and $PreflightReportJson"
}

$ArchiveStamp = Get-Date -Format "yyyyMMdd_HHmmss"
if (Test-Path $SaveDir) {
  $ArchiveDir = "$SaveDir`_old_$ArchiveStamp"
  Write-Host "Existing save dir found; archiving to: $ArchiveDir"
  Move-Item -LiteralPath $SaveDir -Destination $ArchiveDir
}
if (Test-Path $ReportJson) {
  Move-Item -LiteralPath $ReportJson -Destination "$ReportJson.old_$ArchiveStamp.json"
}
if ((Test-Path $LogPath) -and ((Get-Item $LogPath).Length -gt 0)) {
  Move-Item -LiteralPath $LogPath -Destination "$LogPath.old_$ArchiveStamp.log"
  New-Item -ItemType File -Force $LogPath | Out-Null
}
if ((Test-Path $ErrLogPath) -and ((Get-Item $ErrLogPath).Length -gt 0)) {
  Move-Item -LiteralPath $ErrLogPath -Destination "$ErrLogPath.old_$ArchiveStamp.log"
  New-Item -ItemType File -Force $ErrLogPath | Out-Null
}

Write-Host "Starting training..."
& $Python -u "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir $SaveDir `
  --report-json $ReportJson `
  --model-name osnet_x0_25 `
  --init-checkpoint $InitCheckpoint `
  --height 256 --width 128 `
  --batch-size-train 96 --batch-size-test 192 --workers 6 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.00015 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 20,35 --gamma 0.1 `
  --max-epoch 45 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda `
  --disable-pin-memory 2> $ErrLogPath | Tee-Object -FilePath $LogPath

$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
  Write-Host "Last stderr lines:"
  if (Test-Path $ErrLogPath) {
    Get-Content $ErrLogPath -Tail 80
  }
  throw "MARS-heavy safe continuation failed with exit code $ExitCode. If this is CUDA OOM, reduce batch-size-train 96 to 64 and batch-size-test 192 to 128. See log: $LogPath"
}

Write-Host "Training finished. Report: $ReportJson"
Write-Host "Model dir: $SaveDir\model"
