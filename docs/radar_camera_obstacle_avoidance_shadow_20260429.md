# Radar + Camera Obstacle Avoidance Shadow Plan

## Scope

This is a shadow/no-control integration for obstacle avoidance preparation. It reuses the existing attention chain:

```text
PC YOLO/ReID target + obstacle tracks
-> /vision/tracks_json-compatible JSON
-> car-side UDP-to-ROS2 bridge
-> lidar_track_distance_node + /scan
-> /attention/tracked_objects_json
-> shadow obstacle planner
-> avoidance_shadow_state.jsonl
```

No script in this stage publishes `/cmd_vel`, `/car_cmd_vel`, `/track_cmd_vel`, or any low-level vehicle command.

## What Changed

- `D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py`
  - Keeps the existing person target pipeline unchanged.
  - Adds obstacle sidecar boxes to `/vision/tracks_json` payloads when `--obstacle-sidecar detect` or `--obstacle-sidecar seg-lowfreq` is enabled.
  - Adds `safety_contract.contains_control_command=false`.
  - Adds per-frame `track_counts.person/obstacle/total`.
  - `--attention-exclude-obstacles` can disable obstacle tracks if needed.

- `D:\orchard_farmer_group1\reid\runtime\run_attention_obstacle_avoidance_shadow.py`
  - Reads recorded or live `/attention/tracked_objects_json` JSON.
  - Produces `avoidance_shadow_state.jsonl`.
  - Uses `class_name=="obstacle"` rows only.
  - Uses lidar-confirmed metric fields such as `min_distance_m`, `nearest_distance_m`, `weighted_distance_m`, and `lidar_points_count`.
  - Always outputs `control_action="NO_CONTROL_SHADOW_ONLY"` and `vehicle_command=null`.
  - Does not claim 0.2 m route clearance unless the input explicitly contains full free-space clearance evidence.

## Why 0.2 m Cannot Be Guaranteed By Vision Alone

The requested `0.20 m` is a route clearance constraint, not a stop trigger. A monocular camera bbox or segmentation mask can mark a risk region, but cannot prove metric clearance by itself. The current `/attention/tracked_objects_json` message provides per-object lidar distances, not a full local free-space map. Therefore:

- If an obstacle has visual bbox but no lidar points, the state is `visual_obstacle_without_lidar_metric`.
- If lidar points exist, the planner can produce a shadow direction hint, but still marks `clearance_proven=false` unless a scan/free-space component provides explicit clearance.
- Real closed-loop avoidance must be gated by lidar/local costmap or an equivalent low-level safety layer.

This matches ROS2/Nav2 practice: ROS2 sensor topics commonly use sensor-data QoS profiles for timely streams, and Nav2 Collision Monitor is designed as an independent safety layer below navigation/control. References:

- [ROS 2 Humble QoS settings](https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html)
- [Nav2 Collision Monitor documentation](https://docs.ros.org/en/humble/p/nav2_collision_monitor/index.html)
- [Nav2 Collision Monitor tutorial](https://docs.nav2.org/tutorials/docs/using_collision_monitor.html)

## PC Live Pipeline Command

Example using a local video. Replace `--video-path` with the car H264/RTSP input when testing on the vehicle network.

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path C:\Users\ASUS\Desktop\test_video.mp4 `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\attention_obstacle_shadow_live_20260429 `
  --imgsz 896 `
  --attention-tracks-json-out D:\orchard_farmer_group1\temp\latest_vision_tracks.json `
  --attention-tracks-jsonl-out D:\orchard_farmer_group1\temp\vision_tracks_json_live.jsonl `
  --attention-source-width 1920 `
  --attention-source-height 1080 `
  --attention-bbox-width 640 `
  --attention-bbox-height 640 `
  --attention-bbox-coord-mode letterbox `
  --obstacle-sidecar detect `
  --obstacle-model D:\orchard_farmer_group1\yolo11n.pt
```

For segmentation-low-frequency mode:

```powershell
  --obstacle-sidecar seg-lowfreq `
  --obstacle-every-n-frames 5 `
  --obstacle-model yolo11n-seg.pt
```

`seg-lowfreq` is more expensive. If FPS falls below the live threshold, keep only `detect` or disable the sidecar.

## PC UDP Sender To Car

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_attention_tracks_udp_bridge.py `
  --input D:\orchard_farmer_group1\temp\latest_vision_tracks.json `
  --udp-host 192.168.5.100 `
  --udp-port 8892 `
  --send-hz 15 `
  --out-jsonl D:\orchard_farmer_group1\temp\vision_tracks_udp_sent.jsonl
```

## Car-Side Receiver

Use the existing receiver-only bridge:

```bash
source /opt/ros/humble/setup.bash
python3 /root/attention_ws/car_attention_udp_tracks_to_ros2.py \
  --listen-host 0.0.0.0 \
  --listen-port 8892 \
  --topic /vision/tracks_json \
  --status-file /tmp/vision_tracks_json_bridge_status.json
```

Then confirm:

```bash
ros2 topic echo /vision/tracks_json --once
ros2 topic echo /attention/tracked_objects_json --once
ros2 topic info /cmd_vel
ros2 topic info /car_cmd_vel
ros2 topic info /track_cmd_vel
```

Publisher count for the velocity topics must remain `0` for this integration.

## Shadow Planner Command

Recorded JSONL:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_attention_obstacle_avoidance_shadow.py `
  --attention-jsonl D:\orchard_farmer_group1\temp\attention_tracked_objects_json_live.jsonl `
  --out-jsonl D:\orchard_farmer_group1\temp\avoidance_shadow_state.jsonl `
  --summary-json D:\orchard_farmer_group1\temp\avoidance_shadow_summary.json `
  --required-clearance-m 0.20
```

Live latest JSON polling:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_attention_obstacle_avoidance_shadow.py `
  --attention-latest-json D:\orchard_farmer_group1\temp\latest_attention_tracked_objects.json `
  --out-jsonl D:\orchard_farmer_group1\temp\avoidance_shadow_state.jsonl `
  --summary-json D:\orchard_farmer_group1\temp\avoidance_shadow_summary.json `
  --required-clearance-m 0.20
```

## Output Fields

Each shadow row contains:

- `required_clearance_m`
- `front_blocked`
- `left_clearance_m`, `center_clearance_m`, `right_clearance_m`
- `left_nearest_obstacle_m`, `center_nearest_obstacle_m`, `right_nearest_obstacle_m`
- `metric_valid`
- `clearance_proven`
- `clearance_evidence`
- `recommended_direction`
- `reason`
- `control_action`
- `vehicle_command`
- `safety_flags`

Important interpretation:

- `clearance_proven=false` means the row is not a physical proof of 0.2 m route clearance.
- `recommended_direction` is a review/shadow hint, not a command.
- `visual_obstacle_without_lidar_metric=true` means the system saw a visual obstacle but cannot use it as metric avoidance evidence.

## Validation Performed

Static checks:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe -m py_compile `
  reid\runtime\run_live_camera_target_state_pipeline.py `
  reid\runtime\run_attention_obstacle_avoidance_shadow.py `
  reid\runtime\attention_tracks_json.py `
  scripts\car_attention_udp_tracks_to_ros2.py
```

Synthetic planner smoke:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  reid\runtime\run_attention_obstacle_avoidance_shadow.py `
  --attention-jsonl D:\orchard_farmer_group1\temp\attention_obstacle_shadow_synthetic_fresh.jsonl `
  --out-jsonl D:\orchard_farmer_group1\temp\avoidance_shadow_synthetic_fresh.jsonl `
  --summary-json D:\orchard_farmer_group1\temp\avoidance_shadow_synthetic_fresh_summary.json `
  --max-frames 3
```

Live payload smoke:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path C:\Users\ASUS\Desktop\test_video.mp4 `
  --out-dir D:\orchard_farmer_group1\temp\attention_obstacle_live_smoke_20260429 `
  --max-frames 2 `
  --attention-tracks-json-out D:\orchard_farmer_group1\temp\latest_vision_tracks_obstacle_smoke.json `
  --attention-tracks-jsonl-out D:\orchard_farmer_group1\temp\vision_tracks_obstacle_smoke.jsonl `
  --obstacle-sidecar detect `
  --obstacle-model D:\orchard_farmer_group1\yolo11n.pt `
  --obstacle-show-bboxes
```

Observed payload:

- `track_counts.person=3`
- `track_counts.obstacle=1..2`
- `safety_contract.contains_control_command=false`
- `bbox_coord_mode="letterbox"`

## Remaining Gate Before Real Avoidance

This work is not yet real avoidance. Before any motion command is allowed:

1. Record real `/attention/tracked_objects_json` with lidar distances for obstacle tracks.
2. Verify camera/lidar calibration and bbox coordinate mode on the car.
3. Add or enable full local free-space/costmap clearance estimation, not only per-object distance.
4. Run ESC-off bench.
5. Run wheel-off-ground bench.
6. Add a low-level safety gate such as Nav2 Collision Monitor or an equivalent independent collision monitor.
7. Only then discuss controlled low-speed motion.

