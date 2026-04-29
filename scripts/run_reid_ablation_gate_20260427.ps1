param(
  [string[]]$Recipes = @("A0_mars_only", "A1_mars_market", "A2_mars_market_msmtlite"),
  [int]$ProbeMaxEpoch = 10,
  [int]$FinalMaxEpoch = 30,
  [int]$BatchSizeTrain = 224,
  [int]$BatchSizeTest = 256,
  [int]$Workers = 4,
  [int]$EvalWorkers = 0,
  [string]$ExperimentName = "reid_ablation_gate_20260427",
  [switch]$PersistentWorkers,
  [int]$PrefetchFactor = 0,
  [int]$MonitorPollSeconds = 1800,
  [int]$MonitorMaxHours = 30,
  [switch]$BuildOnly,
  [switch]$SkipTraining,
  [switch]$SkipAB,
  [switch]$NoFinalResume,
  [switch]$ReuseExisting
)

$ErrorActionPreference = "Stop"

$Root = "D:\orchard_farmer_group1"
$Python = "$Root\.venv_reid\Scripts\python.exe"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$DataRoot = "$Root\reid\data\external_warmup\$ExperimentName"
$OutRoot = "$Root\reid\outputs\$ExperimentName"
$LogRoot = "$Root\reid\outputs\logs"
$RuntimeOutRoot = "$Root\reid\runtime\results\ab_$ExperimentName"
$ConfigDir = "$Root\reid\runtime\debug\ab_${ExperimentName}_configs"
$DocsDir = "$Root\docs"
$SourceMetricsJsonl = Join-Path $OutRoot "source_eval_metrics.jsonl"
$GateJson = Join-Path $OutRoot "ablation_gate_summary.json"
$GateMd = Join-Path $DocsDir "${ExperimentName}.md"
$MonitorScript = "$Root\scripts\monitor_reid_training_overnight_20260426.ps1"
$ABScript = "$Root\scripts\run_reid_checkpoint_ab_matrix_explicit_20260427.ps1"

$RecipeConfig = @{
  "A0_mars_only" = @{
    MarsCap = 2048
    MarketCap = 0
    MsmtCap = 0
    Note = "MARS-only temporal-heavy probe"
  }
  "A1_mars_market" = @{
    MarsCap = 1536
    MarketCap = 96
    MsmtCap = 0
    Note = "MARS temporal-heavy plus Market1501 appearance diversity"
  }
  "A2_mars_market_msmtlite" = @{
    MarsCap = 1536
    MarketCap = 96
    MsmtCap = 32
    Note = "MARS temporal-heavy plus Market1501 and light MSMT hard variation"
  }
}

New-Item -ItemType Directory -Force $DataRoot, $OutRoot, $LogRoot, $DocsDir | Out-Null
$env:PYTHONWARNINGS = "ignore::UserWarning:torchreid.reid.metrics.rank"

function Invoke-Step {
  param(
    [Parameter(Mandatory=$true)][scriptblock]$Command,
    [Parameter(Mandatory=$true)][string]$FailureMessage,
    [int[]]$AllowedExitCodes = @(0)
  )
  $oldErrorActionPreference = $ErrorActionPreference
  try {
    $ErrorActionPreference = "Continue"
    & $Command
    $exitCode = $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $oldErrorActionPreference
  }
  if ($AllowedExitCodes -notcontains $exitCode) {
    throw "$FailureMessage with exit code $exitCode"
  }
  return $exitCode
}

function Assert-PathExists($Path, $Label) {
  if (-not (Test-Path -LiteralPath $Path)) {
    throw "$Label does not exist: $Path"
  }
}

function Assert-NoActiveReidTraining {
  $procs = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -match "python" -and $_.CommandLine -match "reid_train_osnet.py" })
  if ($procs.Count -gt 0) {
    $details = ($procs | ForEach-Object { "pid=$($_.ProcessId) cmd=$($_.CommandLine)" }) -join "`n"
    throw "Active ReID training process exists. Stop it before launching this gate.`n$details"
  }
}

function Assert-ManifestGate($IntegrityPath, $QualityPath) {
  $integrity = Get-Content -LiteralPath $IntegrityPath -Raw | ConvertFrom-Json
  if (-not $integrity.ok_for_training) {
    throw "Manifest gate failed: $($integrity.blocking_errors -join '; ')"
  }
  if ($integrity.train_val_image_path_overlap -ne 0) {
    throw "Manifest gate failed: train_val_image_path_overlap=$($integrity.train_val_image_path_overlap)"
  }
  foreach ($item in $integrity.train_val_original_identity_overlap_by_source.PSObject.Properties) {
    if ([int]$item.Value -ne 0) {
      throw "Manifest gate failed: source identity overlap $($item.Name)=$($item.Value)"
    }
  }
  if ($integrity.train.market1501_junk_rows -ne 0 -or $integrity.val.market1501_junk_rows -ne 0) {
    throw "Manifest gate failed: Market1501 junk rows present"
  }
  if ($integrity.train.missing_files -ne 0 -or $integrity.val.missing_files -ne 0) {
    throw "Manifest gate failed: missing files present"
  }
  if ($integrity.train.pid_collisions -ne 0 -or $integrity.val.pid_collisions -ne 0) {
    throw "Manifest gate failed: pid collisions present"
  }

  $quality = Get-Content -LiteralPath $QualityPath -Raw | ConvertFrom-Json
  $blocking = @($quality.risk_flags | Where-Object { "$_" -like "blocking:*" })
  if ($blocking.Count -gt 0) {
    throw "Data quality gate has blocking risks: $($blocking -join '; ')"
  }
}

function Get-RecipePaths($Recipe) {
  return @{
    DataDir = Join-Path $DataRoot $Recipe
    TrainCsv = Join-Path (Join-Path $DataRoot $Recipe) "train.csv"
    ValCsv = Join-Path (Join-Path $DataRoot $Recipe) "val.csv"
    Integrity = Join-Path (Join-Path $DataRoot $Recipe) "manifest_integrity_report.json"
    Quality = Join-Path (Join-Path $DataRoot $Recipe) "data_quality_deep_audit.json"
    SaveDir = Join-Path $OutRoot "${Recipe}_osnet_x025"
    Report = Join-Path (Join-Path $OutRoot "${Recipe}_osnet_x025") "train_ready_report.json"
    Metrics = Join-Path (Join-Path $OutRoot "${Recipe}_osnet_x025") "metrics.jsonl"
    Live = Join-Path (Join-Path $OutRoot "${Recipe}_osnet_x025") "live_status.json"
  }
}

function Build-And-GateRecipe($Recipe) {
  if (-not $RecipeConfig.ContainsKey($Recipe)) {
    throw "Unknown recipe '$Recipe'. Valid recipes: $($RecipeConfig.Keys -join ', ')"
  }
  $cfg = $RecipeConfig[$Recipe]
  $paths = Get-RecipePaths $Recipe
  New-Item -ItemType Directory -Force $paths.DataDir, $paths.SaveDir | Out-Null
  Write-Host "Building manifest for ${Recipe}: $($cfg.Note)"
  Invoke-Step -FailureMessage "Build manifest failed for $Recipe" -Command {
    & $Python "$Root\scripts\build_reid_mars_heavy_manifest.py" `
      --out-dir $paths.DataDir `
      --mars-cap $cfg.MarsCap `
      --market-cap $cfg.MarketCap `
      --msmt-cap $cfg.MsmtCap `
      --max-val-gallery-per-id 16 `
      --zero-cap-means-exclude
  } | Out-Null

  Invoke-Step -FailureMessage "Manifest integrity gate failed for $Recipe" -Command {
    & $Python "$Root\scripts\check_reid_training_manifest.py" `
      --train-csv $paths.TrainCsv `
      --val-csv $paths.ValCsv `
      --out-json $paths.Integrity `
      --check-files
  } | Out-Null

  Invoke-Step -FailureMessage "Data quality audit failed for $Recipe" -Command {
    & $Python "$Root\scripts\audit_reid_training_data_quality.py" `
      --train-csv $paths.TrainCsv `
      --val-csv $paths.ValCsv `
      --out-json $paths.Quality
  } | Out-Null
  Assert-ManifestGate $paths.Integrity $paths.Quality
}

function Invoke-Training($Recipe, $MaxEpoch, $ResumeCheckpoint = "") {
  $paths = Get-RecipePaths $Recipe
  $checkpoint = Join-Path $paths.SaveDir "model\model.pth.tar-$MaxEpoch"
  if ($ReuseExisting -and (Test-Path -LiteralPath $checkpoint)) {
    Write-Host "Reusing existing checkpoint for $Recipe epoch ${MaxEpoch}: $checkpoint"
    return
  }
  if ((Test-Path -LiteralPath $paths.SaveDir) -and -not $ReuseExisting) {
    $existingModel = Join-Path $paths.SaveDir "model"
    if (Test-Path -LiteralPath $existingModel) {
      throw "Training output already exists for $Recipe. Use -ReuseExisting or move it first: $($paths.SaveDir)"
    }
  }

  $logStem = if ($ResumeCheckpoint) {
    "${ExperimentName}_${Recipe}_osnet_x025_resume_to_ep${MaxEpoch}"
  } else {
    "${ExperimentName}_${Recipe}_osnet_x025_probe_train"
  }
  $stdoutLog = Join-Path $LogRoot "${logStem}_stdout.log"
  $stderrLog = Join-Path $LogRoot "${logStem}_stderr.log"
  $argsList = @(
    "-u", "$Root\scripts\reid_train_osnet.py",
    "--train-csv", $paths.TrainCsv,
    "--val-csv", $paths.ValCsv,
    "--save-dir", $paths.SaveDir,
    "--report-json", $paths.Report,
    "--model-name", "osnet_x0_25",
    "--batch-size-train", "$BatchSizeTrain",
    "--batch-size-test", "$BatchSizeTest",
    "--workers", "$Workers",
    "--lr", "0.0001",
    "--weight-decay", "0.0005",
    "--max-epoch", "$MaxEpoch",
    "--eval-freq", "5",
    "--engine", "triplet",
    "--optimizer", "adam",
    "--lr-scheduler", "multi_step",
    "--stepsize", "15,25",
    "--gamma", "0.1",
    "--train-sampler", "RandomIdentitySampler",
    "--num-instances", "4",
    "--margin", "0.3",
    "--weight-t", "1.0",
    "--weight-x", "1.0",
    "--metrics-jsonl", $paths.Metrics,
    "--live-status-json", $paths.Live,
    "--skip-engine-eval",
    "--disable-pin-memory",
    "--verbose"
  )
  if ($PersistentWorkers) {
    $argsList += @("--persistent-workers")
  }
  if ($PrefetchFactor -gt 0) {
    $argsList += @("--prefetch-factor", "$PrefetchFactor")
  }
  if ($ResumeCheckpoint) {
    $argsList += @("--resume-checkpoint", $ResumeCheckpoint)
  } else {
    $argsList += @("--init-checkpoint", $InitCheckpoint)
  }

  $dryRunArgs = @($argsList + @("--dry-run"))
  Write-Host "Dry-run datamanager/model gate for $Recipe epoch $MaxEpoch"
  Invoke-Step -FailureMessage "Dry-run gate failed for $Recipe epoch $MaxEpoch" -Command {
    & $Python @dryRunArgs
  } | Out-Null

  $monitorArgs = @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-File", $MonitorScript,
    "-SaveDir", $paths.SaveDir,
    "-Log", $stdoutLog,
    "-StderrLog", $stderrLog,
    "-PollSeconds", "$MonitorPollSeconds",
    "-MaxHours", "$MonitorMaxHours"
  )
  $monitorProc = Start-Process -FilePath "powershell.exe" -ArgumentList $monitorArgs -WindowStyle Hidden -PassThru
  Write-Host "Started monitor for $Recipe pid=$($monitorProc.Id)"

  Write-Host "Training $Recipe to epoch $MaxEpoch"
  foreach ($path in @($stdoutLog, $stderrLog)) {
    if (Test-Path -LiteralPath $path) {
      Remove-Item -LiteralPath $path -Force
    }
  }
  $trainProc = Start-Process -FilePath $Python `
    -ArgumentList $argsList `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -WindowStyle Hidden `
    -PassThru
  try {
    $trainProc.PriorityClass = "High"
  } catch {
    Write-Host "Warning: unable to raise priority for training pid=$($trainProc.Id): $($_.Exception.Message)"
  }
  Write-Host "Started training process pid=$($trainProc.Id)"
  $trainProc.WaitForExit()
  $exitCode = $trainProc.ExitCode
  if ($exitCode -ne 0) {
    Write-Host "Training process exited with code $exitCode"
    if (Test-Path -LiteralPath $stderrLog) {
      Write-Host "Last stderr lines:"
      Get-Content -LiteralPath $stderrLog -Tail 40
    }
    throw "Training failed for $Recipe to epoch $MaxEpoch with exit code $exitCode"
  }
  Write-Host "Training process completed with exit code 0"
  Assert-PathExists $checkpoint "Expected checkpoint"
}

function Invoke-SourceEval($Recipe, $Epoch) {
  $paths = Get-RecipePaths $Recipe
  $checkpoint = Join-Path $paths.SaveDir "model\model.pth.tar-$Epoch"
  Assert-PathExists $checkpoint "Checkpoint for source eval"
  $outJson = Join-Path $paths.SaveDir "source_eval_epoch${Epoch}.json"
  Invoke-Step -FailureMessage "Source eval failed for $Recipe epoch $Epoch" -Command {
    & $Python "$Root\scripts\evaluate_reid_checkpoint_sources.py" `
      --checkpoint $checkpoint `
      --val-csv $paths.ValCsv `
      --model-name osnet_x0_25 `
      --batch-size $BatchSizeTest `
      --workers $EvalWorkers `
      --sources aggregate,mars,market1501,msmt17_mirror `
      --ranks 1,5,10,20 `
      --label "${Recipe}_ep${Epoch}" `
      --out-json $outJson `
      --append-jsonl $SourceMetricsJsonl
  } | Out-Null
}

Assert-PathExists $Python "Python"
Assert-PathExists $InitCheckpoint "Init checkpoint"
Assert-PathExists $ABScript "Explicit A/B script"
Assert-NoActiveReidTraining

Write-Host "ReID ablation gate 20260427"
Write-Host "ExperimentName: $ExperimentName"
Write-Host "Recipes: $($Recipes -join ', ')"
Write-Host "BatchSizeTrain=$BatchSizeTrain BatchSizeTest=$BatchSizeTest Workers=$Workers EvalWorkers=$EvalWorkers PersistentWorkers=$PersistentWorkers PrefetchFactor=$PrefetchFactor"
Write-Host "Default runtime config will not be modified."
Write-Host "GPU before launch:"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader

foreach ($recipe in $Recipes) {
  Build-And-GateRecipe $recipe
}

if ($BuildOnly) {
  Write-Host "BuildOnly complete. No training launched."
  exit 0
}

if (-not $SkipTraining) {
  foreach ($recipe in $Recipes) {
    Invoke-Training $recipe $ProbeMaxEpoch
    Invoke-SourceEval $recipe $ProbeMaxEpoch
  }
}

if ($SkipAB) {
  Write-Host "SkipAB requested. Probe training/source eval complete."
  exit 0
}

$checkpointSpecs = @("mars_default=$InitCheckpoint")
foreach ($recipe in $Recipes) {
  $paths = Get-RecipePaths $recipe
  $probeCheckpoint = Join-Path $paths.SaveDir "model\model.pth.tar-$ProbeMaxEpoch"
  $checkpointSpecs += "${recipe}_ep${ProbeMaxEpoch}=$probeCheckpoint"
}

Invoke-Step -FailureMessage "Probe A/B matrix failed" -Command {
  & powershell -ExecutionPolicy Bypass -File $ABScript `
    -CheckpointSpec $checkpointSpecs `
    -OutRoot $RuntimeOutRoot `
    -ConfigDir $ConfigDir `
    -ContinueOnAuditFailure
} | Out-Null

$summaryExit = Invoke-Step -FailureMessage "Ablation gate summary failed" -AllowedExitCodes @(0,3) -Command {
  & $Python "$Root\scripts\summarize_reid_ablation_gate.py" `
    --ab-summary-csv (Join-Path $RuntimeOutRoot "ab_summary.csv") `
    --source-metrics-jsonl $SourceMetricsJsonl `
    --baseline-label mars_default `
    --out-json $GateJson `
    --out-md $GateMd
}

$gate = Get-Content -LiteralPath $GateJson -Raw | ConvertFrom-Json
if (-not $gate.promotion_allowed) {
  Write-Host "No epoch${ProbeMaxEpoch} candidate passed the orchard gate. Not continuing to epoch $FinalMaxEpoch."
  Write-Host "Report: $GateMd"
  exit 0
}

if ($NoFinalResume) {
  Write-Host "Winner selected but NoFinalResume requested: $($gate.selected_winner)"
  Write-Host "Report: $GateMd"
  exit 0
}

$winnerLabel = [string]$gate.selected_winner
$winnerRecipe = $winnerLabel -replace "_ep\d+$", ""
$winnerPaths = Get-RecipePaths $winnerRecipe
$resumeCheckpoint = Join-Path $winnerPaths.SaveDir "model\model.pth.tar-$ProbeMaxEpoch"
Invoke-Training $winnerRecipe $FinalMaxEpoch $resumeCheckpoint
Invoke-SourceEval $winnerRecipe 20
Invoke-SourceEval $winnerRecipe 25
Invoke-SourceEval $winnerRecipe 30

$finalWinnerCheckpoint = Join-Path $winnerPaths.SaveDir "model\model.pth.tar-$FinalMaxEpoch"
$finalSpecs = @(
  "mars_default=$InitCheckpoint",
  "${winnerRecipe}_ep${FinalMaxEpoch}=$finalWinnerCheckpoint"
)
$FinalRuntimeOutRoot = "${RuntimeOutRoot}_final_${winnerRecipe}_ep${FinalMaxEpoch}"
Invoke-Step -FailureMessage "Final A/B matrix failed" -Command {
  & powershell -ExecutionPolicy Bypass -File $ABScript `
    -CheckpointSpec $finalSpecs `
    -OutRoot $FinalRuntimeOutRoot `
    -ConfigDir "${ConfigDir}_final_${winnerRecipe}_ep${FinalMaxEpoch}" `
    -ContinueOnAuditFailure
} | Out-Null

Invoke-Step -FailureMessage "Final ablation gate summary failed" -AllowedExitCodes @(0,3) -Command {
  & $Python "$Root\scripts\summarize_reid_ablation_gate.py" `
    --ab-summary-csv (Join-Path $FinalRuntimeOutRoot "ab_summary.csv") `
    --source-metrics-jsonl $SourceMetricsJsonl `
    --baseline-label mars_default `
    --out-json (Join-Path $OutRoot "final_gate_summary.json") `
    --out-md (Join-Path $DocsDir "${ExperimentName}_final.md")
} | Out-Null

Write-Host "Ablation gate complete. Default runtime config was not modified."
Write-Host "Probe report: $GateMd"
$FinalGateMd = Join-Path $DocsDir "${ExperimentName}_final.md"
Write-Host "Final report: $FinalGateMd"
