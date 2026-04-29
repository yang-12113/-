param(
  [string]$Root = "D:\orchard_farmer_group1",
  [string]$Python = "",
  [int]$MaxFrames = 220,
  [int]$FrameStride = 2,
  [string]$Device = "0",
  [string]$Candidates = "",
  [switch]$IncludePerson,
  [switch]$FullMatrix
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
  $Python = Join-Path $Root ".venv\Scripts\python.exe"
}

$Script = Join-Path $Root "scripts\profile_obstacle_sidecar_candidates.py"
if (-not (Test-Path -LiteralPath $Python)) {
  throw "Python not found: $Python"
}
if (-not (Test-Path -LiteralPath $Script)) {
  throw "Profile script not found: $Script"
}

$OutRoot = Join-Path $Root "reid\runtime\results\obstacle_sidecar_feasibility"
$Report = Join-Path $Root ("docs\obstacle_segmentation_latency_feasibility_{0}.md" -f (Get-Date -Format "yyyyMMdd"))
if (-not $Candidates) {
  $Candidates = "detect_n_640:yolo11n.pt:detect:640:1:0.45;seg_n_640_e10:yolo11n-seg.pt:seg:640:10:0.45"
  if ($FullMatrix) {
    $Candidates = "detect_n_640:yolo11n.pt:detect:640:1:0.45;detect_s_640:yolo11s.pt:detect:640:1:0.45;seg_n_640_e5:yolo11n-seg.pt:seg:640:5:0.45;seg_n_736_e5:yolo11n-seg.pt:seg:736:5:0.45;seg_s_640_e10:yolo11s-seg.pt:seg:640:10:0.45"
  }
}

$argsList = @(
  $Script,
  "--auto-recent",
  "--max-videos", "2",
  "--max-frames", "$MaxFrames",
  "--frame-stride", "$FrameStride",
  "--device", "$Device",
  "--candidates", $Candidates,
  "--output-dir", $OutRoot,
  "--report-path", $Report,
  "--desktop-copy"
)
if ($IncludePerson) {
  $argsList += "--include-person"
}

Write-Output "Obstacle sidecar feasibility profiling"
Write-Output "Root: $Root"
Write-Output "Python: $Python"
Write-Output "MaxFrames: $MaxFrames"
Write-Output "FrameStride: $FrameStride"
Write-Output "FullMatrix: $FullMatrix"
Write-Output "Candidates: $Candidates"
Write-Output "Report: $Report"

Push-Location $Root
try {
  & $Python @argsList
  if ($LASTEXITCODE -ne 0) {
    throw "Obstacle sidecar feasibility profiling failed with exit code $LASTEXITCODE"
  }
}
finally {
  Pop-Location
}

Write-Output "Completed."
Write-Output "Report: $Report"
Write-Output ("Desktop copy: {0}" -f (Join-Path ([Environment]::GetFolderPath("Desktop")) (Split-Path $Report -Leaf)))
