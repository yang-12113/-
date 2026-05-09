param(
  [ValidateSet("Smoke", "Bootstrap", "Final", "All")]
  [string]$Stage = "All",
  [switch]$RebuildData,
  [switch]$AllowFinalWithoutReviewedLocal,
  [int]$Batch = 24,
  [int]$Workers = 4,
  [int]$ImgSize = 640,
  [string]$Device = "0",
  [switch]$IncludeRugd
)

$ErrorActionPreference = "Stop"
$Root = "D:\orchard_farmer_group1"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$DataRoot = Join-Path $Root "reid\data\obstacle_seg_yolo\obstacle_binary_v1"
$DataYaml = Join-Path $DataRoot "data.yaml"
$Integrity = Join-Path $DataRoot "manifest_integrity_report.json"
$OutputProject = Join-Path $Root "reid\outputs\obstacle_seg"
$LogDir = Join-Path $Root "reid\outputs\logs"
$ModelN = Join-Path $Root "yolo11n-seg.pt"
$ModelS = Join-Path $Root "yolo11s-seg.pt"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogPath = Join-Path $LogDir "obstacle_seg_yolo11n_20260429_$Stamp.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutputProject | Out-Null

function Invoke-Logged {
  param([Parameter(Mandatory=$true)][string[]]$Command)
  Write-Output ("`n>>> " + ($Command -join " ")) | Tee-Object -FilePath $LogPath -Append
  & $Command[0] @($Command[1..($Command.Length - 1)]) 2>&1 | Tee-Object -FilePath $LogPath -Append
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE. See log: $LogPath"
  }
}

function Read-JsonFile {
  param([Parameter(Mandatory=$true)][string]$Path)
  if (-not (Test-Path -LiteralPath $Path)) {
    throw "Required file missing: $Path"
  }
  return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

Write-Output "Obstacle segmentation gated training" | Tee-Object -FilePath $LogPath -Append
Write-Output "Stage: $Stage" | Tee-Object -FilePath $LogPath -Append
Write-Output "Python: $Python" | Tee-Object -FilePath $LogPath -Append
Write-Output "Data: $DataYaml" | Tee-Object -FilePath $LogPath -Append
Write-Output "Log: $LogPath" | Tee-Object -FilePath $LogPath -Append

if (-not (Test-Path -LiteralPath $Python)) {
  throw "Python not found: $Python"
}
if (-not (Test-Path -LiteralPath $ModelN)) {
  throw "Missing base model: $ModelN"
}

if ($RebuildData -or -not (Test-Path -LiteralPath $DataYaml) -or -not (Test-Path -LiteralPath $Integrity)) {
  $prepareArgs = @(
    $Python,
    (Join-Path $Root "scripts\prepare_obstacle_seg_yolo_dataset.py"),
    "--output-root", $DataRoot,
    "--clean"
  )
  if ($IncludeRugd) {
    $prepareArgs += @("--include-rugd")
  }
  Invoke-Logged -Command $prepareArgs
}

$integrityObj = Read-JsonFile -Path $Integrity
if (-not $integrityObj.ok_for_training) {
  $errors = ($integrityObj.blocking_errors | ConvertTo-Json -Compress)
  throw "Dataset gate failed: $errors"
}

$manualCount = 0
if ($integrityObj.source_counts.PSObject.Properties.Name -contains "manual_reviewed_local") {
  $manualCount = [int]$integrityObj.source_counts.manual_reviewed_local
}
Write-Output ("Dataset gate OK. manual_reviewed_local={0}" -f $manualCount) | Tee-Object -FilePath $LogPath -Append

function Train-YoloSeg {
  param(
    [Parameter(Mandatory=$true)][string]$Name,
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][int]$Epochs,
    [Parameter(Mandatory=$true)][int]$TrainBatch,
    [double]$Lr0 = 0.002,
    [int]$Patience = 35,
    [int]$CloseMosaic = 15
  )
  $cmd = @(
    $Python,
    (Join-Path $Root "scripts\train_obstacle_seg_yolo.py"),
    "--data", $DataYaml,
    "--model", $Model,
    "--project", $OutputProject,
    "--name", $Name,
    "--epochs", "$Epochs",
    "--imgsz", "$ImgSize",
    "--batch", "$TrainBatch",
    "--workers", "$Workers",
    "--device", $Device,
    "--optimizer", "AdamW",
    "--lr0", "$Lr0",
    "--lrf", "0.01",
    "--weight-decay", "0.0005",
    "--patience", "$Patience",
    "--close-mosaic", "$CloseMosaic",
    "--seed", "42",
    "--exist-ok"
  )
  Invoke-Logged -Command $cmd
}

if ($Stage -eq "Smoke" -or $Stage -eq "All") {
  Train-YoloSeg -Name "yolo11n_obstacle_binary_v1_smoke_20260429" -Model $ModelN -Epochs 1 -TrainBatch ([Math]::Min($Batch, 16)) -Patience 5 -CloseMosaic 1
}

if ($Stage -eq "Bootstrap" -or $Stage -eq "All") {
  Train-YoloSeg -Name "yolo11n_obstacle_binary_v1_bootstrap_20260429" -Model $ModelN -Epochs 40 -TrainBatch $Batch -Patience 20 -CloseMosaic 10
}

if ($Stage -eq "Final" -or $Stage -eq "All") {
  if ($manualCount -le 0 -and -not $AllowFinalWithoutReviewedLocal) {
    $message = "Final stage blocked: no manual_reviewed_local samples found. Put reviewed labels under D:\orchard_farmer_group1\reid\data\obstacle_seg_review\manual_yolo, rerun with -RebuildData, then use -Stage Final. Use -AllowFinalWithoutReviewedLocal only for a public-data research run."
    if ($Stage -eq "Final") {
      throw $message
    }
    Write-Output $message | Tee-Object -FilePath $LogPath -Append
    Write-Output "Stopping after smoke/bootstrap by design. This is not a failure." | Tee-Object -FilePath $LogPath -Append
    exit 0
  }
  Train-YoloSeg -Name "yolo11n_obstacle_binary_v1_final_20260429" -Model $ModelN -Epochs 160 -TrainBatch $Batch -Lr0 0.0015 -Patience 40 -CloseMosaic 20
}

if ($Stage -eq "All" -and (Test-Path -LiteralPath $ModelS)) {
  Write-Output "Optional yolo11s-seg probe is not run by default. Run a separate command after n-seg runtime A/B passes." | Tee-Object -FilePath $LogPath -Append
}

Write-Output "Training script completed. Log: $LogPath" | Tee-Object -FilePath $LogPath -Append
