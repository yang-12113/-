# Auto Obstacle Avoidance Pre-Control Handoff

## Current State

The car-side stack now supports a pre-control obstacle avoidance chain:

```text
PC YOLO/ReID/obstacle tracks
-> UDP /vision/tracks_json
-> car /scan lidar
-> /attention/tracked_objects_json
-> /avoidance/state_json
-> /avoidance/cmd_vel_shadow
```

This is not yet full automatic driving. The only Twist topic produced by the new avoidance node is `/avoidance/cmd_vel_shadow`. It does not publish `/cmd_vel`, `/car_cmd_vel`, or `/track_cmd_vel`.

## Start Car-Side Stack

```bash
bash /root/attention_ws/start_orchard_attention_stack.sh
```

The script starts:

- `/scan` from `lslidar_driver`
- UDP receiver `/vision/tracks_json`
- distance fusion `/attention/tracked_objects_json`
- avoidance shadow planner `/avoidance/state_json`
- shadow Twist `/avoidance/cmd_vel_shadow`

## Start PC-Side Vision Sender

Test video:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -VideoPath C:\Users\ASUS\Desktop\test_video.mp4 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

PC camera:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -CameraIndex 0 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

## Verify

On the car:

```bash
bash /root/attention_ws/car_check_orchard_attention_stack.sh
```

Required checks:

- `/scan` has a publisher.
- `/vision/tracks_json` has a publisher after PC sender starts.
- `/attention/tracked_objects_json` has a publisher.
- `/avoidance/state_json` has a publisher.
- `/avoidance/cmd_vel_shadow` has a publisher.
- `/cmd_vel`, `/car_cmd_vel`, and `/track_cmd_vel` have no publisher in this stage.

## Offline Planner

Use the planner on recorded attention JSONL:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_lidar_avoidance_shadow_planner.py `
  --attention-jsonl D:\orchard_farmer_group1\temp\attention_sample.jsonl `
  --out-jsonl D:\orchard_farmer_group1\temp\avoidance_shadow_state.jsonl `
  --summary-json D:\orchard_farmer_group1\temp\avoidance_shadow_summary.json `
  --required-clearance-m 0.20
```

The planner refuses `--required-clearance-m` below `0.20`.

## Bench Gate

`/root/attention_ws/car_safety_cmd_gate_node.py` is copied to the car for bench validation. By default it publishes only to `/avoidance/cmd_vel_gate_shadow`. It refuses real vehicle topics unless started with `--enable-output`.

Do not enable real output until:

1. Shadow run is stable for at least 10 minutes.
2. Obstacle metric distance is reliable from `/scan`.
3. Stale watchdog behavior is verified.
4. The car is in ESC-off or wheels-off bench mode.
5. A human emergency stop is available.

## Known Limits

- Current visual obstacle detection is a sidecar and is not a final obstacle model.
- If a visual obstacle has `no_lidar_points`, the system must not claim 0.2 m clearance.
- Camera-lidar extrinsic calibration is still required for production-quality metric avoidance.
- The current planner is a conservative local safety layer, not a full path planner.
