param(
  [Parameter(Mandatory=$true)][string]$SaveDir,
  [int]$PollSeconds = 2
)

$ErrorActionPreference = "Continue"

$Live = Join-Path $SaveDir "live_status.json"
if (-not (Test-Path -LiteralPath $Live)) {
  throw "live_status.json not found: $Live"
}

$firstSeen = $null
$firstGlobalStep = $null
$prevEta = $null
$prevTime = $null

function Format-Eta([double]$seconds) {
  $total = [Math]::Max(0, [int][Math]::Round($seconds))
  $hours = [int]($total / 3600)
  $minutes = [int](($total % 3600) / 60)
  $secs = [int]($total % 60)
  return "{0}:{1:00}:{2:00}" -f $hours, $minutes, $secs
}

while ($true) {
  try {
    $raw = Get-Content -LiteralPath $Live -Raw | ConvertFrom-Json
    $train = $raw.train
    if ($null -eq $train) {
      Start-Sleep -Seconds $PollSeconds
      continue
    }
    $epoch = [int]$train.epoch
    $maxEpoch = [int]$train.max_epoch
    $step = [int]$train.step
    $stepsPerEpoch = [int]$train.steps_per_epoch
    $globalStep = if ($train.PSObject.Properties.Name -contains 'global_step') { [int]$train.global_step } else { [Math]::Max(0, ($epoch - 1) * $stepsPerEpoch + $step) }
    $totalSteps = if ($train.PSObject.Properties.Name -contains 'total_steps') { [int]$train.total_steps } else { [Math]::Max(1, $maxEpoch * $stepsPerEpoch) }
    $now = Get-Date
    if ($null -eq $firstSeen) {
      $firstSeen = $now
      $firstGlobalStep = $globalStep
    }
    $remainingSteps = [Math]::Max(0, $totalSteps - $globalStep)
    $stableSeconds = $null
    if ($globalStep -gt $firstGlobalStep) {
      $elapsedSeconds = [Math]::Max(1.0, ($now - $firstSeen).TotalSeconds)
      $elapsedSteps = [Math]::Max(1, $globalStep - $firstGlobalStep)
      $stableSeconds = $remainingSteps * ($elapsedSeconds / $elapsedSteps)
    } else {
      $stableSeconds = $remainingSteps * [double]$train.batch_time_avg
    }
    if ($null -ne $prevEta -and $null -ne $prevTime) {
      $upper = [Math]::Max(0.0, $prevEta - ($now - $prevTime).TotalSeconds)
      if ($stableSeconds -gt $upper) {
        $stableSeconds = $upper
      }
    }
    $prevEta = $stableSeconds
    $prevTime = $now
    $rawEta = ""
    if ($train.PSObject.Properties.Name -contains 'eta_raw' -and $train.eta_raw) {
      $rawEta = [string]$train.eta_raw
    } elseif ($train.PSObject.Properties.Name -contains 'eta' -and $train.eta) {
      $rawEta = [string]$train.eta
    }

    Clear-Host
    Write-Host "SaveDir: $SaveDir"
    Write-Host ("Updated: {0}" -f $now.ToString("yyyy-MM-dd HH:mm:ss"))
    Write-Host ("Epoch: {0}/{1}  Step: {2}/{3}  Global: {4}/{5}" -f $epoch, $maxEpoch, $step, $stepsPerEpoch, $globalStep, $totalSteps)
    Write-Host ("Stable ETA: {0}" -f (Format-Eta $stableSeconds))
    if ($rawEta) {
      Write-Host ("Raw ETA:    {0}" -f $rawEta)
    }
    Write-Host ("batch_time_avg={0:N3}s  data_time_avg={1:N3}s  acc={2:N4}  lr={3}" -f [double]$train.batch_time_avg, [double]$train.data_time_avg, [double]$train.acc, [double]$train.lr)
  } catch {
    Write-Host "watch error: $($_.Exception.Message)"
  }
  Start-Sleep -Seconds $PollSeconds
}
