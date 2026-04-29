# Car Shadow Bridge Bench Test

Generated: 2026-04-28

This document validates only the PC-to-car **shadow state bridge**. It does not validate vehicle motion, steering, serial output, ROS2 control output, or closed-loop following.

## Scope

Allowed in this stage:

- Read `latest_target_state.json`.
- Convert PC `TargetState` to a car-compatible `schema_version=1` shadow state packet.
- Write JSONL logs.
- Optionally send UDP state packets only after explicit `--enable-udp`.

Forbidden in this stage:

- Do not start full follow stack.
- Do not start `Run_car.launch.py`.
- Do not publish `/car_cmd_vel`.
- Do not send serial or motor commands.
- Do not treat `track_id` as long-term human identity.
- Do not use old face/owner chain as primary identity.
- Do not treat `prediction_only` as visible target.
- Do not use overlay appearance as a substitute for CRC, seq, stale watchdog, and log validation.

## Dry-Run Without Camera Or Car

Create a minimal local sample state:

```powershell
$tmp = "D:\orchard_farmer_group1\temp\shadow_bridge_sample_latest_target_state.json"
New-Item -ItemType Directory -Force (Split-Path $tmp) | Out-Null
@'
{
  "frame_index": 1,
  "target_locked": true,
  "target_identity_id": 1,
  "target_track_id": 2,
  "target_bbox_xyxy": [100, 80, 300, 420],
  "identity_score": 0.82,
  "visibility_state": "BOUND_VISIBLE",
  "lost_age": 0,
  "predicted_bbox_xyxy": null,
  "prediction_source": null,
  "prediction_confidence": null
}
'@ | Set-Content -Encoding UTF8 $tmp
```

Run dry-run:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py `
  --car-compat `
  --dry-run `
  --input D:\orchard_farmer_group1\temp\shadow_bridge_sample_latest_target_state.json `
  --jsonl-out D:\orchard_farmer_group1\temp\shadow_bridge_car_compat_dry_run.jsonl `
  --summary-json D:\orchard_farmer_group1\temp\shadow_bridge_car_compat_dry_run_summary.json `
  --frame-width 640 `
  --frame-height 480 `
  --max-packets 3
```

Expected:

- JSONL contains 3 packets.
- `udp_enabled=false`.
- Every packet has `schema_version=1`.
- Every packet has `source=pc_vision_pipeline`.
- Every packet has non-empty `session_id`.
- `seq` is strictly increasing.
- `vehicle_command=null`.
- `control_action=NO_CONTROL_SHADOW_ONLY`.

## No-UDP JSONL Validation

Use this mode when live camera is running but the car must not receive packets:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py `
  --car-compat `
  --no-udp `
  --input D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json `
  --jsonl-out D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_shadow_car_compat.jsonl `
  --summary-json D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\shadow_bridge_car_compat_summary.json `
  --send-hz 12 `
  --frame-width 640 `
  --frame-height 480
```

Expected:

- `udp_enabled=false`.
- `vehicle_command=null`.
- `mode=SAFE_STOP`.
- `target_state.shadow_mode` is either `TRACK_READY_SHADOW` or `SAFE_STOP_SHADOW`.
- `BOUND_UNCERTAIN`, `BOUND_LOST`, `UNBOUND`, stale, and prediction-only packets all have `target_state.active=false`.

## Optional Car-Compatible UDP State Stream

Only run this after dry-run and no-UDP validation pass. This sends state packets only, not commands:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py `
  --car-compat `
  --enable-udp `
  --udp-host 192.168.5.100 `
  --udp-port 8890 `
  --input D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json `
  --jsonl-out D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_shadow_car_compat_udp.jsonl `
  --summary-json D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\shadow_bridge_car_compat_udp_summary.json `
  --send-hz 12 `
  --frame-width 640 `
  --frame-height 480
```

Do not run this together with full follow stack. During this stage the car-side process should be limited to the state receiver, such as `pc_status_bridge.py`, not controller or arbiter wrappers.

## CRC Check

Run unit tests:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe -m unittest D:\orchard_farmer_group1\tests\test_car_shadow_packet_builder.py
```

Optional pytest if installed:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe -m pytest D:\orchard_farmer_group1\tests\test_car_shadow_packet_builder.py -q
```

Manual CRC check:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe - <<'PY'
import json
from pathlib import Path
from reid.runtime.car_shadow_packet_builder import verify_payload_crc32

p = Path(r"D:\orchard_farmer_group1\temp\shadow_bridge_car_compat_dry_run.jsonl")
for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
    packet = json.loads(line)
    assert verify_payload_crc32(packet), f"CRC failed at line {i}"
print("CRC OK")
PY
```

## Static Safety Check

The bridge code must not import or call vehicle control, serial, ROS2 publisher, or chassis launch code:

```powershell
Select-String -Path D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py,D:\orchard_farmer_group1\reid\runtime\car_shadow_packet_builder.py `
  -Pattern "car_cmd_vel|serial|Twist|rclpy|create_publisher|Run_car.launch.py|face_follow_controller|motion_arbiter|drive_arbiter|car_sender"
```

Expected:

- No matches in runtime code.
- Documentation may mention these strings only as forbidden items.

## Pass / Fail Criteria

Pass:

- 100% packets contain `schema_version=1`, `source=pc_vision_pipeline`, `session_id`, `seq`, and `payload_crc32`.
- `seq` is monotonic and never goes backward within a session.
- CRC recomputation is 100% consistent.
- Mutating any packet payload causes CRC verification failure.
- `stale_state`, `target_lost`, `target_uncertain`, `prediction_only`, and `UNBOUND` all force `active=false`.
- `vehicle_command` is always `null`.
- `control_action` is always `NO_CONTROL_SHADOW_ONLY`.
- Default execution does not send UDP.
- UDP requires explicit `--enable-udp`.
- No control publisher, serial sender, or chassis launch code is imported or called.

Fail:

- Any packet lacks CRC or session/seq.
- Any packet with stale/lost/uncertain/prediction-only state has `active=true`.
- Any packet contains non-null `vehicle_command`.
- UDP is sent without `--enable-udp`.
- Bridge code imports ROS2 publisher, serial, full follow stack, or chassis driver logic.

## Vehicle Receiver-Only Validation

This section is for a later manual vehicle-side shadow check. Do not run these commands unless the operator explicitly decides to test the car receiver. The PC-side bridge remains state-only and does not send commands.

Only allowed car-side process:

- `/root/face_tools/pc_status_bridge.py`

Forbidden car-side processes for this validation:

- `/root/face_tools/face_follow_controller.py`
- `/root/face_tools/motion_arbiter.py`
- `/root/face_tools/drive_arbiter.py`
- `/root/face_tools/run_pc_led_follow_stack.sh`
- `/root/face_tools/run_face_follow_stack.sh`
- `/root/face_tools/run_tracking_avoidance_stack.sh`
- `/home/racecar/src/racecar/launch/Run_car.launch.py`

Receiver-only intent:

- Start only the UDP state receiver.
- Verify packet schema, CRC, seq, fresh/stale behavior, and state-file updates.
- Do not start any controller, arbiter, chassis launch, serial sender, or full follow stack.
- Do not publish `/car_cmd_vel`.

Expected car receiver files:

- `/tmp/pc_vision_state.json`
- `/tmp/pc_vision_bridge_status.json`

Manual receiver-only outline:

```bash
# On car, receiver only. Do not start follow/controller/arbiter/chassis stack.
python3 /root/face_tools/pc_status_bridge.py \
  --listen-host 0.0.0.0 \
  --listen-port 8890 \
  --state-file /tmp/pc_vision_state.json \
  --status-file /tmp/pc_vision_bridge_status.json
```

PC sender for receiver-only validation:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py `
  --car-compat `
  --enable-udp `
  --udp-host 192.168.5.100 `
  --udp-port 8890 `
  --input D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\latest_target_state.json `
  --jsonl-out D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\target_state_shadow_car_compat_udp.jsonl `
  --summary-json D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_live_20260428\shadow_bridge_car_compat_udp_summary.json `
  --send-hz 12 `
  --frame-width 640 `
  --frame-height 480
```

Receiver-only acceptance items:

- `/tmp/pc_vision_state.json` updates while PC packets are being sent.
- `/tmp/pc_vision_bridge_status.json` shows normal CRC and seq reception; no checksum failure, seq rollback, or stale reason during fresh live operation.
- `ros2 topic info /car_cmd_vel -v` shows no publishers.
- PC JSONL packets always have `"vehicle_command": null`.
- PC JSONL packets always have `"control_action": "NO_CONTROL_SHADOW_ONLY"`.
- If `latest_target_state.json` times out, is missing, or is corrupted, the car receives a SAFE_STOP shadow state: top-level `mode=SAFE_STOP`, `target_state.active=false`, and safety flags include the corresponding stale or safe-packet reason.

Receiver-only fail conditions:

- Any `/car_cmd_vel` publisher appears.
- Any controller, arbiter, chassis launch, serial sender, or full follow stack process is running.
- `/tmp/pc_vision_bridge_status.json` reports CRC failure for valid PC packets.
- Seq goes backwards or duplicate old packets are accepted as fresh.
- `vehicle_command` is anything other than `null`.
- `control_action` is anything other than `NO_CONTROL_SHADOW_ONLY`.
- Stale, missing, or corrupted `latest_target_state.json` does not produce SAFE_STOP shadow state.
