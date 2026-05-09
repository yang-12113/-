param(
  [string]$Root = "D:\orchard_farmer_group1",
  [string]$CarHost = "192.168.5.100",
  [string]$PcHost = "192.168.5.15",
  [int]$VideoPort = 5602,
  [int]$UdpPort = 8890,
  [int]$Speed = 1516,
  [int]$NeutralSpeed = 1500,
  [int]$NeutralAngle = 88,
  [int]$SteerSign = -1,
  [double]$SteeringTrim = 10.0,
  [int]$ImgSize = 896,
  [int]$AllowStaleScanMotion = 1,
  [int]$TargetWaitSeconds = 120,
  [double]$ByteTrackHoldScore = 0.62,
  [int]$ByteTrackHoldFrames = 150,
  [int]$FreshTimeoutMs = 500,
  [int]$SeqStallTimeoutMs = 1000,
  [int]$ShortHoldMs = 2000,
  [double]$SteerGain = 46.0,
  [double]$Deadband = 0.07,
  [double]$TurnSlowBand = 0.18,
  [double]$TurnInPlaceBand = 0.32,
  [double]$TurnCrawlAngle = 30.0,
  [double]$HardTurnBand = 0.45,
  [double]$HardTurnAngle = 36.0,
  [double]$TurnSlowDown = 0.0,
  [double]$SteerAlpha = 0.20,
  [double]$MinAngleStep = 0.0,
  [double]$AngleQuantStep = 1.0,
  [double]$MinAngle = 48.0,
  [double]$MaxAngle = 128.0,
  [switch]$NoDriver
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$Target = "root@$CarHost"
$OutDir = Join-Path $Root "reid\runtime\results\car_follow_target_live"
$LatestState = Join-Path $OutDir "latest_target_state.json"
$ShadowJsonl = Join-Path $Root "temp\car_follow_target_shadow_udp.jsonl"
$ShadowSummary = Join-Path $Root "temp\car_follow_target_shadow_udp_summary.json"
$LiveLog = Join-Path $OutDir "pc_live_stdout.log"
$BridgeLog = Join-Path $Root "temp\car_follow_target_shadow_bridge_stdout.log"
$SteeringTrimText = $SteeringTrim.ToString("0.0", [System.Globalization.CultureInfo]::InvariantCulture)

function Invoke-Car {
  param([Parameter(Mandatory=$true)][string]$Command)
  ssh $Target $Command
}

function Start-HiddenPowerShell {
  param(
    [Parameter(Mandatory=$true)][string]$Title,
    [Parameter(Mandatory=$true)][string]$Command
  )
  $wrapped = "`$Host.UI.RawUI.WindowTitle = '$Title'; $Command"
  Start-Process powershell.exe -WindowStyle Hidden -ArgumentList @("-ExecutionPolicy", "Bypass", "-Command", $wrapped) -PassThru
}

function Start-VisiblePowerShell {
  param(
    [Parameter(Mandatory=$true)][string]$Title,
    [Parameter(Mandatory=$true)][string]$Command
  )
  $wrapped = "`$Host.UI.RawUI.WindowTitle = '$Title'; $Command"
  Start-Process powershell.exe -WindowStyle Normal -ArgumentList @("-ExecutionPolicy", "Bypass", "-Command", $wrapped) -PassThru
}

function Stop-LocalPcPipelines {
  $matches = Get-CimInstance Win32_Process |
    Where-Object {
      $_.CommandLine -like '*run_live_camera_target_state_pipeline.py*' -or
      $_.CommandLine -like '*run_live_target_state_shadow_bridge.py*'
    }
  foreach ($proc in $matches) {
    & taskkill.exe /PID $proc.ProcessId /T /F 2>$null | Out-Null
  }
}

function Assert-LatestStateUpdating {
  param([Parameter(Mandatory=$true)][string]$Path)
  if (-not (Test-Path -LiteralPath $Path)) {
    throw "latest_target_state.json does not exist: $Path"
  }
  $item1 = Get-Item -LiteralPath $Path
  $json1 = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
  Start-Sleep -Milliseconds 1500
  $item2 = Get-Item -LiteralPath $Path
  $json2 = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
  $mtimeFresh = ((Get-Date) - $item2.LastWriteTime).TotalSeconds -lt 3.0
  $frameAdvanced = ($null -ne $json1.frame_index -and $null -ne $json2.frame_index -and [int]$json2.frame_index -gt [int]$json1.frame_index)
  $mtimeAdvanced = $item2.LastWriteTime -gt $item1.LastWriteTime
  if (-not $mtimeFresh -or (-not $frameAdvanced -and -not $mtimeAdvanced)) {
    throw ("PC live state is not updating; stop before control. frame_1={0}, frame_2={1}, mtime_1={2:o}, mtime_2={3:o}" -f $json1.frame_index, $json2.frame_index, $item1.LastWriteTime, $item2.LastWriteTime)
  }
  return $json2
}

Write-Host "== 0. Stop old follow/control processes =="
$StopCarCommand = @'
ps -eo pid,args | grep -E 'ros2 topic pub -r 2 /security/motion_mode|motion_mode_heartbeat.py|/security/motion_mode|motion_arbiter.py|drive_arbiter.py|face_follow_controller.py|run_pc_led_follow_stack.sh|run_face_follow_stack.sh|run_tracking_avoidance_stack.sh|Run_car.launch|racecar_driver|car_sender|pc_status_bridge.py' | grep -v grep | awk '{print $1}' | xargs -r kill -TERM
sleep 0.5
ps -eo pid,args | grep -E 'ros2 topic pub -r 2 /security/motion_mode|motion_mode_heartbeat.py|/security/motion_mode|motion_arbiter.py|drive_arbiter.py|face_follow_controller.py|run_pc_led_follow_stack.sh|run_face_follow_stack.sh|run_tracking_avoidance_stack.sh|Run_car.launch|racecar_driver|car_sender|pc_status_bridge.py' | grep -v grep | awk '{print $1}' | xargs -r kill -KILL
sleep 0.2
source /opt/ros/humble/setup.bash
ros2 topic info /car_cmd_vel -v || true
'@ -replace "`r?`n", "; "
Invoke-Car $StopCarCommand

Write-Host "== 0b. Stop old local PC live/bridge processes =="
Stop-LocalPcPipelines
Start-Sleep -Seconds 1
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ShadowJsonl) | Out-Null
Remove-Item -LiteralPath $LatestState -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $ShadowJsonl -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $ShadowSummary -Force -ErrorAction SilentlyContinue

Write-Host "== 1. Start camera-only stream =="
& (Join-Path $Root "scripts\start_car_camera_low_latency_stream.ps1") `
  -Mode udp_h264_fast `
  -PcHost $PcHost `
  -Port $VideoPort `
  -Camera 0 `
  -Width 640 `
  -Height 480 `
  -Fps 30

Write-Host "== 2. Start PC YOLO + ByteTrack + ReID window =="
$VideoUrl = "udp://@0.0.0.0:${VideoPort}?fifo_size=100000&overrun_nonfatal=1"
$LiveCommand = "& '$Python' '$Root\reid\runtime\run_live_camera_target_state_pipeline.py' --video-path '$VideoUrl' --out-dir '$OutDir' --low-latency-stream --stream-backend opencv-ffmpeg --display --imgsz $ImgSize --conf 0.25 --iou 0.60 --track-high-thresh 0.50 --track-low-thresh 0.10 --new-track-thresh 0.60 --match-thresh 0.80 --track-buffer 30 --bytetrack-same-track-hold-score $ByteTrackHoldScore --bytetrack-same-track-hold-max-frames $ByteTrackHoldFrames 2>&1 | Tee-Object -FilePath '$LiveLog'"
$LiveProc = Start-VisiblePowerShell -Title "PC live YOLO ByteTrack ReID - click target here" -Command $LiveCommand

Write-Host ""
Write-Host "Click the target person box in the PC live display window. This script will continue automatically after target_locked=true."

if (-not (Test-Path -LiteralPath $LatestState)) {
  Write-Host "Waiting for latest_target_state.json: $LatestState"
}
$state = $null
$deadline = (Get-Date).AddSeconds([Math]::Max(1, $TargetWaitSeconds))
do {
  try {
    $state = Get-Content -LiteralPath $LatestState -Raw -Encoding UTF8 | ConvertFrom-Json
    $detections = $null
    $tracks = $null
    if ($null -ne $state.latency) {
      $detections = $state.latency.detections
      $tracks = $state.latency.tracks
    }
    Write-Host ("latest visibility_state={0}, target_locked={1}, identity_score={2}, detections={3}, tracks={4}" -f $state.visibility_state, $state.target_locked, $state.identity_score, $detections, $tracks)
    if ($state.visibility_state -eq "BOUND_VISIBLE" -and $state.target_locked -eq $true) {
      break
    }
  } catch {
    Write-Warning "Failed to read latest_target_state.json, retrying: $($_.Exception.Message)"
  }
  Start-Sleep -Seconds 2
} while ((Get-Date) -lt $deadline)

if ($state.visibility_state -ne "BOUND_VISIBLE" -or $state.target_locked -ne $true) {
  throw "Target is not locked/visible; stop before starting control chain."
}

$state = Assert-LatestStateUpdating -Path $LatestState
if ($state.visibility_state -ne "BOUND_VISIBLE" -or $state.target_locked -ne $true) {
  throw "Target became non-visible after lock; stop before starting control chain."
}
Write-Host ("live state is updating: frame_index={0}, visibility_state={1}, target_locked={2}" -f $state.frame_index, $state.visibility_state, $state.target_locked)

Write-Host "== 3. Start pc_status_bridge receiver =="
Invoke-Car "source /opt/ros/humble/setup.bash; nohup python3 /root/face_tools/pc_status_bridge.py --listen-host 0.0.0.0 --listen-port $UdpPort --state-file /tmp/pc_vision_state.json --status-file /tmp/pc_vision_bridge_status.json > /tmp/pc_status_bridge.log 2>&1 & echo pc_status_bridge_pid=`$!"
Start-Sleep -Seconds 1

Write-Host "== 4. Start PC target_state UDP bridge window =="
$BridgeCommand = "& '$Python' '$Root\reid\runtime\run_live_target_state_shadow_bridge.py' --car-compat --enable-udp --udp-host $CarHost --udp-port $UdpPort --input '$LatestState' --jsonl-out '$ShadowJsonl' --summary-json '$ShadowSummary' --send-hz 10 --frame-width 640 --frame-height 480 2>&1 | Tee-Object -FilePath '$BridgeLog'"
$BridgeProc = Start-HiddenPowerShell -Title "PC target_state shadow UDP bridge" -Command $BridgeCommand
Start-Sleep -Seconds 3
$state = Assert-LatestStateUpdating -Path $LatestState
Write-Host ("bridge pre-control live check: frame_index={0}, visibility_state={1}, target_locked={2}" -f $state.frame_index, $state.visibility_state, $state.target_locked)

Write-Host "== 5. Start follow controller =="
$scanArg = ""
if ([int]$AllowStaleScanMotion -ne 0) {
  $scanArg = "--allow-stale-scan-motion"
  Write-Warning "AllowStaleScanMotion is enabled because /scan currently has no publisher. This removes the SCAN_STALE stop gate."
}
Invoke-Car "source /opt/ros/humble/setup.bash; nohup python3 /root/face_tools/face_follow_controller.py --state-file /tmp/pc_vision_state.json --target-mode any --cmd-topic /security/follow_cmd_vel --state-topic /follow_controller/state --status-file /tmp/follow_controller_state.json --event-log /tmp/follow_controller_events.jsonl --image-width 640 --image-height 480 --fresh-timeout-ms $FreshTimeoutMs --seq-stall-timeout-ms $SeqStallTimeoutMs --short-hold-ms $ShortHoldMs --min-follow-speed $Speed --max-speed $Speed --short-hold-speed $Speed --turn-crawl-speed $Speed --neutral-speed $NeutralSpeed --neutral-angle $NeutralAngle --steer-sign $SteerSign --steer-gain $SteerGain --deadband $Deadband --turn-slow-band $TurnSlowBand --turn-in-place-band $TurnInPlaceBand --turn-crawl-angle $TurnCrawlAngle --hard-turn-band $HardTurnBand --hard-turn-angle $HardTurnAngle --turn-slow-down $TurnSlowDown --steer-alpha $SteerAlpha --min-angle-step $MinAngleStep --angle-quant-step $AngleQuantStep --min-angle $MinAngle --max-angle $MaxAngle --rate 10 $scanArg > /tmp/face_follow_controller.log 2>&1 & echo face_follow_controller_pid=`$!"

Write-Host "== 6. Start motion arbiter =="
Invoke-Car "source /opt/ros/humble/setup.bash; nohup python3 /root/face_tools/motion_arbiter.py --output-topic /car_cmd_vel --follow-topic /security/follow_cmd_vel --nav-topic /nav_cmd_vel --fallback-topic /security/fallback_cmd_vel --mode-topic /security/motion_mode --state-file /tmp/pc_vision_state.json --bridge-status-file /tmp/pc_vision_bridge_status.json --rate 20 --cmd-timeout-ms 300 --mode-timeout-ms 1000 --neutral-speed $NeutralSpeed --neutral-angle $NeutralAngle > /tmp/motion_arbiter.log 2>&1 & echo motion_arbiter_pid=`$!"

if (-not $NoDriver) {
  Write-Host "== 7. Start racecar driver =="
  Invoke-Car "source /opt/ros/humble/setup.bash; nohup /home/racecar/install/racecar_driver/lib/racecar_driver/racecar_driver_node --ros-args -r __node:=racecar_driver -p steering_pwm_trim:=$SteeringTrimText > /tmp/racecar_driver_node.log 2>&1 & echo racecar_driver_pid=`$!"
} else {
  Write-Warning "NoDriver set: /car_cmd_vel will be published but racecar_driver_node will not subscribe."
}

Write-Host "== 8. Start motion mode heartbeat on car in background =="
Invoke-Car "source /opt/ros/humble/setup.bash; nohup ros2 topic pub -r 2 /security/motion_mode std_msgs/msg/String '{data: TRACK_INTRUDER}' > /tmp/motion_mode_heartbeat.log 2>&1 & echo motion_mode_heartbeat_pid=`$!"

Start-Sleep -Seconds 2
Write-Host "== 9. Current command chain status =="
Invoke-Car "source /opt/ros/humble/setup.bash; echo '--- /car_cmd_vel'; ros2 topic info /car_cmd_vel -v || true; echo '--- follow state'; cat /tmp/follow_controller_state.json 2>/dev/null || true; echo; echo '--- latest cmd'; timeout 3 ros2 topic echo /car_cmd_vel 2>/dev/null || true"

Write-Host ""
Write-Host "Started. Emergency stop:"
Write-Host "powershell -ExecutionPolicy Bypass -File `"$Root\scripts\stop_car_target_follow_full_20260429.ps1`""
