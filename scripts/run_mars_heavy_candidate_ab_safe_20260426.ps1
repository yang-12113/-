$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$TrainSaveDir = "$Root\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426"
$RuntimeConfig = "$Root\reid\runtime\runtime_checkpoint_config.mars_heavy512_20260426_ab.json"
$BlackFemaleVideo = "D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4"

function Get-LatestCheckpoint {
  param([string]$ModelDir)
  if (-not (Test-Path $ModelDir)) {
    throw "Model dir missing: $ModelDir"
  }
  $items = Get-ChildItem -LiteralPath $ModelDir -File -Filter "model.pth.tar-*"
  if (-not $items) {
    throw "No checkpoint found in: $ModelDir"
  }
  return ($items | Sort-Object {
    $suffix = $_.Name -replace '^model\.pth\.tar-', ''
    try { [int]$suffix } catch { -1 }
  } -Descending | Select-Object -First 1).FullName
}

function Archive-DirIfExists {
  param([string]$Path)
  if (Test-Path $Path) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $archive = "$Path`_old_$stamp"
    Write-Host "Archiving old result dir: $archive"
    Move-Item -LiteralPath $Path -Destination $archive
  }
}

function Run-Case {
  param(
    [string]$Name,
    [string]$CaseDir,
    [string]$ResultDir,
    [string]$DetectorJson,
    [string]$VideoPath,
    [string]$TracksJsonl,
    [string]$OutVideo
  )
  Write-Host "Running A/B case: $Name"
  Archive-DirIfExists $ResultDir
  & $Python "$Root\reid\runtime\run_case_runtime_cli.py" `
    --case-dir $CaseDir `
    --result-dir $ResultDir `
    --detector-json $DetectorJson `
    --video-path $VideoPath `
    --runtime-config $RuntimeConfig `
    --tracks-jsonl $TracksJsonl `
    --allow-cross-case-calibration `
    --disable-detection-sanitizer
  if ($LASTEXITCODE -ne 0) { throw "Runtime failed for case: $Name" }

  & $Python "$Root\reid\runtime\export_case_latest_target_state_cli.py" `
    --result-dir $ResultDir `
    --runtime-config $RuntimeConfig
  if ($LASTEXITCODE -ne 0) { throw "latest target export failed for case: $Name" }

  & $Python "$Root\reid\runtime\check_case_result_artifacts.py" `
    --result-dir $ResultDir `
    --out-json "$ResultDir\artifact_check.json"
  if ($LASTEXITCODE -ne 0) { throw "artifact check failed for case: $Name" }

  & $Python "$Root\reid\runtime\audit_runtime_generalization.py" `
    --result-dir $ResultDir `
    --strict `
    --out-json "$ResultDir\runtime_generalization_audit.json"
  if ($LASTEXITCODE -ne 0) { throw "runtime generalization audit failed for case: $Name" }

  & $Python "$Root\reid\runtime\render_case_result_video.py" `
    --case-dir $CaseDir `
    --result-dir $ResultDir `
    --video-path $VideoPath `
    --out-video $OutVideo `
    --out-summary-json "$ResultDir\render_summary.json" `
    --draw-all-tracks `
    --draw-prediction-box
  if ($LASTEXITCODE -ne 0) { throw "render failed for case: $Name" }

  & $Python "$Root\reid\runtime\check_render_video_artifact.py" `
    --video $OutVideo `
    --render-summary "$ResultDir\render_summary.json" `
    --result-dir $ResultDir `
    --out-json "$ResultDir\render_artifact_check.json"
  if ($LASTEXITCODE -ne 0) { throw "render artifact check failed for case: $Name" }
}

$Checkpoint = Get-LatestCheckpoint "$TrainSaveDir\model"
Write-Host "Using candidate checkpoint: $Checkpoint"

$config = [ordered]@{
  reid_checkpoint_path = $Checkpoint
  reid_model_name = "osnet_x0_25"
  reid_train_output_dir = $TrainSaveDir
  status = "checkpoint_ready_mars_heavy512_ab_candidate"
  checkpoint_role = "runtime_ab_candidate"
  checkpoint_source = "mars_heavy512_market96_msmt96_val16_20260426"
  note = "A/B candidate only. Do not promote over MARS x0.25 until fixed orchard video regressions pass."
}
$config | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $RuntimeConfig -Encoding UTF8

Run-Case `
  -Name "mp4_detector_test_white_male" `
  -CaseDir "$Root\reid\runtime\cases\mp4_detector_test_case" `
  -ResultDir "$Root\reid\runtime\results\ab_mars_heavy512_mp4_detector_test_20260426" `
  -DetectorJson "$Root\docs\delivery\mp4_detector_test.json" `
  -VideoPath "C:\Users\ASUS\Desktop\test_video.mp4" `
  -TracksJsonl "$Root\reid\runtime\debug\bytetrack_tracks_runtime_bridge_20260424\tracks_bytetrack.jsonl" `
  -OutVideo "$Root\reid\runtime\results\ab_mars_heavy512_mp4_detector_test_20260426\mars_heavy512_mp4_detector_test_overlay.mp4"

Run-Case `
  -Name "a1dd_black_female" `
  -CaseDir "$Root\reid\runtime\results\white_clothes_dataset_20260424\cases\a1dd599e6852fca89e0102959620048d_black_female_target_case" `
  -ResultDir "$Root\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_mars_heavy512_a1dd599e6852fca89e0102959620048d_black_female_20260426" `
  -DetectorJson "$Root\docs\delivery\white_clothes_dataset_20260424\a1dd599e6852fca89e0102959620048d\video_detection.json" `
  -VideoPath $BlackFemaleVideo `
  -TracksJsonl "$Root\reid\runtime\results\white_clothes_dataset_20260424\bytetrack_tracks\a1dd599e6852fca89e0102959620048d\tracks_bytetrack.jsonl" `
  -OutVideo "$Root\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_mars_heavy512_a1dd599e6852fca89e0102959620048d_black_female_20260426\mars_heavy512_black_female_overlay.mp4"

Write-Host "A/B completed. Review videos before any promotion."
