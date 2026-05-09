param(
  [switch]$DownloadRugd,
  [switch]$Extract,
  [switch]$SkipDownload,
  [int]$Workers = 4,
  [int]$MaxRugdEmptyPerGroup = 80,
  [int]$MaxRugdItems = 0
)

$ErrorActionPreference = "Stop"
$Root = "D:\orchard_farmer_group1"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$PublicRoot = Join-Path $Root "reid\external_data\obstacle_datasets"
$OutputRoot = Join-Path $Root "reid\data\obstacle_seg_yolo\obstacle_binary_v1"
$LogDir = Join-Path $Root "reid\outputs\logs"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogPath = Join-Path $LogDir "prepare_obstacle_large_rugd_dataset_20260429_$Stamp.log"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Invoke-Logged {
  param([Parameter(Mandatory=$true)][string[]]$Command)
  Write-Output ("`n>>> " + ($Command -join " ")) | Tee-Object -FilePath $LogPath -Append
  & $Command[0] @($Command[1..($Command.Length - 1)]) 2>&1 | Tee-Object -FilePath $LogPath -Append
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE. See log: $LogPath"
  }
}

Write-Output "Prepare large RUGD obstacle dataset" | Tee-Object -FilePath $LogPath -Append
Write-Output "Python: $Python" | Tee-Object -FilePath $LogPath -Append
Write-Output "PublicRoot: $PublicRoot" | Tee-Object -FilePath $LogPath -Append
Write-Output "OutputRoot: $OutputRoot" | Tee-Object -FilePath $LogPath -Append
Write-Output "Log: $LogPath" | Tee-Object -FilePath $LogPath -Append

if (-not (Test-Path -LiteralPath $Python)) {
  throw "Python not found: $Python"
}

$dDrive = Get-PSDrive -Name D
if ($dDrive.Free -lt 25GB) {
  throw "D: free space is below 25GB. Free space: $([Math]::Round($dDrive.Free / 1GB, 2)) GB"
}

if (-not $SkipDownload) {
  $downloadArgs = @(
    $Python,
    (Join-Path $Root "scripts\download_obstacle_public_datasets.py"),
    "--out-dir", $PublicRoot,
    "--datasets", "rugd",
    "--workers", "$Workers"
  )
  if ($DownloadRugd) {
    $downloadArgs += @("--rugd")
  }
  if ($Extract) {
    $downloadArgs += @("--extract")
  }
  Invoke-Logged -Command $downloadArgs
}

$prepareArgs = @(
  $Python,
  (Join-Path $Root "scripts\prepare_obstacle_seg_yolo_dataset.py"),
  "--public-root", $PublicRoot,
  "--output-root", $OutputRoot,
  "--clean",
  "--include-rugd",
  "--max-rugd-empty-per-group", "$MaxRugdEmptyPerGroup",
  "--max-rugd-items", "$MaxRugdItems"
)
Invoke-Logged -Command $prepareArgs

$integrityPath = Join-Path $OutputRoot "manifest_integrity_report.json"
$sourcePath = Join-Path $OutputRoot "source_split_report.json"
Write-Output "`nIntegrity:" | Tee-Object -FilePath $LogPath -Append
Get-Content -LiteralPath $integrityPath -Raw -Encoding UTF8 | Tee-Object -FilePath $LogPath -Append
Write-Output "`nSource split:" | Tee-Object -FilePath $LogPath -Append
Get-Content -LiteralPath $sourcePath -Raw -Encoding UTF8 | Tee-Object -FilePath $LogPath -Append

Write-Output "RUGD dataset preparation completed. Log: $LogPath" | Tee-Object -FilePath $LogPath -Append
