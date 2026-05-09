#!/usr/bin/env bash
set -eo pipefail

export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source /home/racecar/install/setup.bash
if [ -f /root/attention_ws/install/setup.bash ]; then
  source /root/attention_ws/install/setup.bash
fi

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "--- topic info ---"
for topic in /scan /vision/tracks_json /attention/tracked_objects_json /avoidance/state_json /avoidance/cmd_vel_shadow /cmd_vel /car_cmd_vel /track_cmd_vel; do
  echo "### $topic"
  ros2 topic info "$topic" || true
done

echo "--- UDP bridge status ---"
cat /tmp/vision_tracks_json_bridge_status.json 2>/dev/null || true

echo "--- attention sample ---"
(timeout 5 ros2 topic echo /attention/tracked_objects_json --once) || true

echo "--- avoidance sample ---"
(timeout 5 ros2 topic echo /avoidance/state_json --once) || true

echo "--- process list ---"
ps -eo pid,cmd | grep -E 'lslidar|car_attention_udp|car_lidar_track_distance|car_lidar_avoidance_shadow|car_safety_cmd_gate|racecar/.*/scan_node' | grep -v grep || true
