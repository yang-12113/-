param(
  [string]$SaveDir = "D:\orchard_farmer_group1\reid\outputs\mars_heavy_clean_x025_full_20260426",
  [string]$ValCsv = "D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_clean_eval_20260426\val.csv",
  [int]$BatchSize = 256,
  [int]$Workers = 6
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$ModelDir = Join-Path $SaveDir "model"
$OutDir = Join-Path $SaveDir "source_eval"
$Jsonl = Join-Path $SaveDir "source_metrics.jsonl"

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

if (-not (Test-Path -LiteralPath $ModelDir)) {
  throw "Model directory not found: $ModelDir"
}
if (-not (Test-Path -LiteralPath $ValCsv)) {
  throw "Val CSV not found: $ValCsv"
}

New-Item -ItemType Directory -Force $OutDir | Out-Null

$checkpoints = Get-ChildItem -LiteralPath $ModelDir -Filter "model.pth.tar-*" |
  Sort-Object {
    if ($_.Name -match "model\.pth\.tar-(\d+)$") { [int]$Matches[1] } else { 999999 }
  }

if (-not $checkpoints) {
  throw "No checkpoints found under: $ModelDir"
}

foreach ($ckpt in $checkpoints) {
  $epoch = "unknown"
  if ($ckpt.Name -match "model\.pth\.tar-(\d+)$") {
    $epoch = $Matches[1]
  }
  $outJson = Join-Path $OutDir "source_eval_epoch$epoch.json"
  if (Test-Path -LiteralPath $outJson) {
    Write-Host "Skip existing source eval: $outJson"
    continue
  }

  Write-Host "Evaluating source metrics for checkpoint: $($ckpt.FullName)"
  Invoke-PythonStrict -FailureMessage "Source eval failed for checkpoint: $($ckpt.FullName)" -Command {
    & $Python "$Root\scripts\evaluate_reid_checkpoint_sources.py" `
      --checkpoint $ckpt.FullName `
      --val-csv $ValCsv `
      --sources aggregate,mars,market1501,msmt17_mirror `
      --batch-size $BatchSize `
      --workers $Workers `
      --out-json $outJson `
      --append-jsonl $Jsonl
  }
}

Write-Host "Source checkpoint evaluation complete."
Write-Host "JSONL: $Jsonl"
