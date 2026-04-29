# Car Pre-Bridge Shadow Runbook

## Scope

This runbook prepares the PC-side pipeline for vehicle integration without sending any velocity, steering, serial, ROS2, or chassis command.

Pipeline:

`camera -> YOLO -> ByteTrack -> ReID target identity -> target_state -> live shadow bridge -> vehicle safety/follow layer precheck`

The bridge output is an observation packet only. It contains `vehicle_command: null` and `control_action: NO_CONTROL_SHADOW_ONLY`.

## Terminal A: Live Vision Pipeline

Run this first. Click the target person once in the display window. Press `r` only if you intentionally want to reselect the target.

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py --camera-index 0 --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428 --display --write-video --write-raw-video
```

Expected live outputs:

- `D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json`
- `D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_live.jsonl`
- `D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\live_overlay.mp4`
- `D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\live_raw.mp4`

## Terminal B: Live Shadow Bridge

Run this after Terminal A has created `latest_target_state.json`.

JSONL-only dry shadow:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py --latest-target-state D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json --out-jsonl D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_shadow_live.jsonl --summary-json D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\shadow_bridge_summary.json --frame-width 640 --frame-height 480 --poll-sec 0.05 --print
```

Optional UDP shadow packet stream:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py --latest-target-state D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json --out-jsonl D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_shadow_live.jsonl --summary-json D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\shadow_bridge_summary.json --frame-width 640 --frame-height 480 --poll-sec 0.05 --udp-host 127.0.0.1 --udp-port 5005 --print
```

Replace `127.0.0.1:5005` only after the vehicle-side receiver is ready and confirmed to treat packets as shadow observations, not velocity commands.

## Shadow Packet Contract

Packet schema: `orchard_target_state_bridge_shadow_v2`

Fields intended for vehicle-side safety/follow precheck:

- `frame_index`
- `target_locked`
- `target_identity_id`
- `target_track_id`
- `visibility_state`
- `target_bbox_xyxy`
- `predicted_bbox_xyxy`
- `identity_score`
- `prediction_confidence`
- `lost_age`
- `prediction_source`
- `pipeline_latency_ms`
- `fps_instant`
- `observation.bbox_center_x_norm`
- `observation.bbox_center_y_norm`
- `observation.bbox_area_ratio`
- `observation.bbox_width_ratio`
- `observation.bbox_height_ratio`
- `safety_flags`
- `control_action`
- `vehicle_command`

## Safety Flags

The vehicle-side receiver must treat any safety flag as a reason to avoid autonomous follow until its own safety arbiter clears the condition.

Current flags:

- `target_lost`
- `target_uncertain`
- `target_unbound`
- `prediction_only`
- `identity_low_confidence`
- `lost_age_nonzero`
- `stale_state`
- `latency_high`
- `bbox_edge_clipped`
- `no_bbox_for_follow`

## Pre-Bridge Acceptance

Before real vehicle-side bridge testing:

1. `latest_target_state.json` updates continuously while Terminal A runs.
2. `target_state_shadow_live.jsonl` appends packets continuously while Terminal B runs.
3. `stale_state` does not appear during live operation.
4. `pipeline_latency_ms` usually stays below `180`.
5. `target_locked=true` only when the selected target is actually visible.
6. `vehicle_command` is always `null`.
7. `control_action` is always `NO_CONTROL_SHADOW_ONLY`.
8. No serial, ROS2 cmd_vel, motor, or chassis command is emitted from this repo.

## Current Blocking Item

The real vehicle receiver code is not confirmed in this repository. Provide the car-side bridge receiver package or protocol spec before replacing localhost UDP with the vehicle IP.
