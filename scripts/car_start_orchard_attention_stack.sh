#!/usr/bin/env bash
set -eo pipefail

LOG_DIR=/tmp/orchard_attention_logs
mkdir -p "$LOG_DIR"

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source /home/racecar/install/setup.bash
if [ -f /root/attention_ws/install/setup.bash ]; then
  source /root/attention_ws/install/setup.bash
fi

if [ ! -e /dev/ttyACM0 ]; then
  echo "ERROR: /dev/ttyACM0 not found; cannot create /dev/laser" >&2
  ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || true
  exit 2
fi
ln -sfn /dev/ttyACM0 /dev/laser

for pat in \
  '[l]slidar_driver/lib/lslidar_driver/lslidar_driver_node' \
  '[r]os2 launch lslidar_driver' \
  '[r]os2 run racecar scan_node' \
  '[r]acecar/lib/racecar/scan_node' \
  '[c]ar_attention_udp_tracks_to_ros2.py' \
  '[c]ar_lidar_track_distance_node.py' \
  '[c]ar_lidar_avoidance_shadow_node.py' \
  '[c]ar_safety_cmd_gate_node.py'
do
  pids=$(pgrep -f "$pat" 2>/dev/null || true)
  if [ -n "$pids" ]; then
    kill -9 $pids 2>/dev/null || true
  fi
done
sleep 1

nohup ros2 launch lslidar_driver lslidar_launch.py enable_rviz:=false > "$LOG_DIR/lslidar_launch.log" 2>&1 &
echo $! > "$LOG_DIR/lslidar_launch.pid"

nohup python3 /root/attention_ws/car_attention_udp_tracks_to_ros2.py \
  --listen-host 0.0.0.0 \
  --listen-port 8892 \
  --topic /vision/tracks_json \
  --status-file /tmp/vision_tracks_json_bridge_status.json \
  > "$LOG_DIR/vision_tracks_udp_bridge.log" 2>&1 &
echo $! > "$LOG_DIR/vision_tracks_udp_bridge.pid"

nohup python3 /root/attention_ws/car_lidar_track_distance_node.py \
  --tracks-topic /vision/tracks_json \
  --scan-topic /scan \
  --out-topic /attention/tracked_objects_json \
  --camera-hfov-deg 69.0 \
  --camera-yaw-offset-deg 0.0 \
  > "$LOG_DIR/attention_distance_node.log" 2>&1 &
echo $! > "$LOG_DIR/attention_distance_node.pid"

nohup python3 /root/attention_ws/car_lidar_avoidance_shadow_node.py \
  --attention-topic /attention/tracked_objects_json \
  --state-topic /avoidance/state_json \
  --shadow-cmd-topic /avoidance/cmd_vel_shadow \
  --required-clearance-m 0.20 \
  > "$LOG_DIR/avoidance_shadow_node.log" 2>&1 &
echo $! > "$LOG_DIR/avoidance_shadow_node.pid"

sleep 4

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "/dev/laser -> $(readlink -f /dev/laser)"
echo "--- topics ---"
ros2 topic list | sort | grep -E '^/(scan|vision/tracks_json|attention/tracked_objects_json|avoidance/state_json|avoidance/cmd_vel_shadow)$' || true
echo "--- topic info ---"
for topic in /scan /vision/tracks_json /attention/tracked_objects_json /avoidance/state_json /avoidance/cmd_vel_shadow /cmd_vel /car_cmd_vel /track_cmd_vel; do
  echo "### $topic"
  ros2 topic info "$topic" || true
done
echo "--- procs ---"
ps -eo pid,cmd | grep -E 'lslidar|car_attention_udp|car_lidar_track_distance|car_lidar_avoidance_shadow|car_safety_cmd_gate|racecar/.*/scan_node' | grep -v grep || true
echo "--- logs ---"
ls -lh "$LOG_DIR"
