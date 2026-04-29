param(
    [string]$ProjectRoot = "D:\orchard_farmer_group1",
    [string]$RunName = "orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896",
    [string]$CandidateRoot = "",
    [switch]$ForceResetCandidate,
    [ValidateSet("best", "last")][string]$ExpectedSource = "best",
    [double]$MetricTolerance = 0.005,
    [int]$ValImgsz = 896,
    [int]$ValBatch = 4,
    [string]$ValDevice = "0",
    [int]$ExportImgsz = 896,
    [switch]$SkipOnnxExport,
    [switch]$SkipOrtSmoke,
    [switch]$StrictMetricCheck
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path $ProjectRoot).Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$FreezeScript = Join-Path $ProjectRoot "scripts\freeze_from_official_val.py"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Project venv python not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $FreezeScript)) {
    throw "freeze_from_official_val.py not found: $FreezeScript"
}

$invokeArgs = @(
    $FreezeScript,
    "--project-root", $ProjectRoot,
    "--run-name", $RunName,
    "--expected-source", $ExpectedSource,
    "--metric-tolerance", "$MetricTolerance",
    "--val-imgsz", "$ValImgsz",
    "--val-batch", "$ValBatch",
    "--val-device", $ValDevice,
    "--export-imgsz", "$ExportImgsz"
)

if ($CandidateRoot) {
    $invokeArgs += @("--candidate-root", $CandidateRoot)
}
if ($ForceResetCandidate) {
    $invokeArgs += "--force-reset-candidate"
}
if ($SkipOnnxExport) {
    $invokeArgs += "--skip-onnx-export"
}
if ($SkipOrtSmoke) {
    $invokeArgs += "--skip-ort-smoke"
}
if ($StrictMetricCheck) {
    $invokeArgs += "--strict-metric-check"
}

& $PythonExe @invokeArgs
