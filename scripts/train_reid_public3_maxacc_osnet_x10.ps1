$ErrorActionPreference = "Continue"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$TrainCsv = "$Root\reid\data\external_warmup\market_mars_msmt17_balanced64_val8\train.csv"
$ValCsv = "$Root\reid\data\external_warmup\market_mars_msmt17_balanced64_val8\val.csv"
$SaveDir = "$Root\reid\outputs\public3_market_mars_msmt17_osnet_x10_maxacc_20260425"
$ReportJson = "$Root\reid\outputs\public3_market_mars_msmt17_osnet_x10_maxacc_20260425_report.json"
$LogDir = "$Root\reid\outputs\logs"
$LogPath = "$LogDir\public3_market_mars_msmt17_osnet_x10_maxacc_20260425_train.log"
$ErrLogPath = "$LogDir\public3_market_mars_msmt17_osnet_x10_maxacc_20260425_train.stderr.log"

New-Item -ItemType Directory -Force $LogDir | Out-Null

$env:PYTHONWARNINGS = "ignore::UserWarning"

Write-Host "Max-accuracy ReID training candidate"
Write-Host "Note: osnet_x1_0 is heavier than the current runtime x0_25 baseline. It must pass runtime FPS/latency A/B before promotion."
Write-Host "Python: $Python"
Write-Host "Train CSV: $TrainCsv"
Write-Host "Val CSV: $ValCsv"
Write-Host "Save dir: $SaveDir"
Write-Host "Log: $LogPath"
Write-Host "Err log: $ErrLogPath"
Write-Host "GPU monitor command: nvidia-smi -l 2"

& $Python -u "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir $SaveDir `
  --report-json $ReportJson `
  --model-name osnet_x1_0 `
  --height 256 --width 128 `
  --batch-size-train 64 --batch-size-test 256 --workers 8 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.0003 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 15,25 --gamma 0.1 `
  --max-epoch 30 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda 2> $ErrLogPath | Tee-Object -FilePath $LogPath

$ExitCode = $LASTEXITCODE
if ($ExitCode -ne 0) {
  Write-Host "Last stderr lines:"
  if (Test-Path $ErrLogPath) {
    Get-Content $ErrLogPath -Tail 80
  }
  throw "ReID max-accuracy training failed with exit code $ExitCode. If this is CUDA OOM, reduce batch-size-train to 48 or 32. See log: $LogPath"
}
