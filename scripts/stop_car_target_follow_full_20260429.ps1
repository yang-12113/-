param(
  [string]$Root = "D:\orchard_farmer_group1",
  [string]$CarHost = "192.168.5.100",
  [string]$PcHost = "192.168.5.15",
  [int]$VideoPort = 5602,
  [switch]$KeepCamera,
  [switch]$KeepPcLive
)

$ErrorActionPreference = "Stop"
$Target = "root@$CarHost"

Write-Host "== Stop car follow/control processes =="
$StopCarCommand = @'
ps -eo pid,args | grep -E 'ros2 topic pub -r 2 /security/motion_mode|motion_mode_heartbeat.py|/security/motion_mode|motion_arbiter.py|drive_arbiter.py|face_follow_controller.py|run_pc_led_follow_stack.sh|run_face_follow_stack.sh|run_tracking_avoidance_stack.sh|Run_car.launch|racecar_driver|car_sender|pc_status_bridge.py' | grep -v grep | awk '{print $1}' | xargs -r kill -TERM
sleep 0.5
ps -eo pid,args | grep -E 'ros2 topic pub -r 2 /security/motion_mode|motion_mode_heartbeat.py|/security/motion_mode|motion_arbiter.py|drive_arbiter.py|face_follow_controller.py|run_pc_led_follow_stack.sh|run_face_follow_stack.sh|run_tracking_avoidance_stack.sh|Run_car.launch|racecar_driver|car_sender|pc_status_bridge.py' | grep -v grep | awk '{print $1}' | xargs -r kill -KILL
sleep 0.2
source /opt/ros/humble/setup.bash
ros2 topic info /car_cmd_vel -v || true
'@ -replace "`r?`n", "; "
ssh $Target $StopCarCommand

if (-not $KeepCamera) {
  Write-Host "== Stop camera stream =="
  & (Join-Path $Root "scripts\start_car_camera_low_latency_stream.ps1") `
    -Mode udp_h264_fast `
    -PcHost $PcHost `
    -Port $VideoPort `
    -Stop
}

if (-not $KeepPcLive) {
  Write-Host "== Stop local PC live/bridge processes =="
  Get-CimInstance Win32_Process |
    Where-Object {
      $_.CommandLine -like '*run_live_camera_target_state_pipeline.py*' -or
      $_.CommandLine -like '*run_live_target_state_shadow_bridge.py*'
    } |
    ForEach-Object {
      Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "Stopped."
