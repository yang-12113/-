param(
  [string]$CarHost = "root@192.168.5.100",
  [string]$PcHost = "192.168.5.15",
  [ValidateSet("udp_h264_fast", "udp_mjpeg_fast", "tcp_h264_safe")]
  [string]$Mode = "udp_h264_fast",
  [int]$Port = 5602,
  [int]$Camera = 0,
  [int]$Width = 640,
  [int]$Height = 480,
  [int]$Fps = 30,
  [switch]$Stop
)

$ErrorActionPreference = "Stop"

function Invoke-Car {
  param([string]$Command)
  $encoded = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($Command))
  ssh $CarHost "printf %s $encoded | base64 -d | bash"
}

function Assert-ShadowOnlySafe {
  $pattern = "face_follow_controller|motion_arbiter|drive_arbiter|run_pc_led_follow_stack|run_face_follow_stack|run_tracking_avoidance_stack|Run_car.launch|racecar_driver|car_sender"
  $forbidden = Invoke-Car "ps -eo pid,args | grep -E `"$pattern`" | grep -v grep || true"
  if (($forbidden | Out-String).Trim()) {
    throw "Forbidden control/chassis process is running on car:`n$forbidden"
  }

  $cmdVel = Invoke-Car "source /opt/ros/humble/setup.bash 2>/dev/null || true; ros2 topic info /car_cmd_vel -v || true"
  if ($cmdVel -match "Endpoint type:\s*PUBLISHER" -or $cmdVel -match "Publisher count:\s*[1-9]") {
    throw "/car_cmd_vel publisher exists; refusing to start camera stream:`n$cmdVel"
  }

  Write-Output "Safety check passed: no forbidden control process; /car_cmd_vel has no publisher."
  Write-Output $cmdVel
}

function Stop-CameraStream {
  Invoke-Car "pkill -f '[c]ar_camera_low_latency|[f]fmpeg.*5602|[f]fmpeg.*5603' 2>/dev/null || true; pgrep -af '[c]ar_camera_low_latency|[f]fmpeg.*5602|[f]fmpeg.*5603' || true"
}

if ($Stop) {
  Stop-CameraStream
  return
}

Assert-ShadowOnlySafe
Stop-CameraStream | Out-Null

$device = "/dev/video$Camera"
$size = "${Width}x${Height}"
$log = "/tmp/car_camera_low_latency_${Mode}_${Port}.log"
$pidFile = "/tmp/car_camera_low_latency_${Mode}_${Port}.pid"

if ($Mode -eq "udp_h264_fast") {
  $url = "udp://${PcHost}:${Port}?pkt_size=1316"
  $ffmpeg = "exec -a car_camera_low_latency ffmpeg -hide_banner -loglevel info -nostdin -f v4l2 -input_format mjpeg -video_size $size -framerate $Fps -i $device -an -c:v libx264 -preset ultrafast -tune zerolatency -bf 0 -g 10 -x264-params repeat-headers=1:keyint=10:min-keyint=10:scenecut=0 -pix_fmt yuv420p -muxdelay 0 -muxpreload 0 -f mpegts '$url'"
} elseif ($Mode -eq "udp_mjpeg_fast") {
  $url = "udp://${PcHost}:${Port}?pkt_size=1316"
  $ffmpeg = "exec -a car_camera_low_latency ffmpeg -hide_banner -loglevel info -nostdin -f v4l2 -input_format mjpeg -video_size $size -framerate $Fps -i $device -an -c:v mjpeg -q:v 5 -f mpegts '$url'"
} else {
  $url = "tcp://0.0.0.0:${Port}?listen=1"
  $ffmpeg = "exec -a car_camera_low_latency ffmpeg -hide_banner -loglevel info -nostdin -f v4l2 -input_format mjpeg -video_size $size -framerate $Fps -i $device -an -c:v libx264 -preset ultrafast -tune zerolatency -bf 0 -g 10 -x264-params repeat-headers=1:keyint=10:min-keyint=10:scenecut=0 -pix_fmt yuv420p -muxdelay 0 -muxpreload 0 -f mpegts '$url'"
}

$remoteScript = @"
set -e
rm -f '$log' '$pidFile'
nohup bash -lc "$ffmpeg" > '$log' 2>&1 &
echo `$! > '$pidFile'
echo "mode=$Mode"
echo "url=$url"
echo "pid=`$(cat '$pidFile')"
sleep 1
pgrep -af '[c]ar_camera_low_latency|[f]fmpeg.*$Port' || true
echo '=== ffmpeg log tail ==='
tail -n 30 '$log' 2>/dev/null || true
"@

Invoke-Car $remoteScript
