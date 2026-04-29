# Ground ESC-Off No-Motion Safety-Bench Gate Report

Date: 2026-04-28

## 1. Conclusion

**PASS: ground ESC-off no-motion safety-bench gate passed; this still does not permit entering a control loop.**

This validation only proves that a real PC live `latest_target_state.json` can be read, converted to car-compatible shadow packets, sent to the car receiver, accepted with CRC/sequence checks, and safely stale out after sending stops while `/car_cmd_vel` remains without a publisher.

This is not real vehicle following, not chassis motion validation, not steering validation, not obstacle avoidance validation, and not human-safety certification.

Important limitation: the live target was not selected during this run (`visibility_state=UNBOUND`, `target_locked=false`, `visible_active_count=0`). This validates safe live shadow transport and watchdog behavior, not target-following quality.

## 2. Physical Safety Confirmation

User-confirmed prerequisite recorded before checks:

- Vehicle placed stably.
- ESC off.
- Drive power disconnected or ESC drive power physically unavailable.
- Wheels have no drive force.
- Emergency stop or physical power cut available.
- Surroundings clear.
- User understands this stage is receiver/shadow/validator only.
- User understands PASS does not mean real vehicle following is allowed.

## 3. PC Live Target State Evidence

Live pipeline output directory:

```text
D:\orchard_farmer_group1\reid\runtime\results\ground_esc_off_live_20260428
```

Live state file:

```text
D:\orchard_farmer_group1\reid\runtime\results\ground_esc_off_live_20260428\latest_target_state.json
```

Evidence:

- `latest_exists=True`
- `mtime_updated=True`
- Example transition: `frame_index=714` to `frame_index=832`
- `visibility_state=UNBOUND`
- `target_locked=false`
- `target_bbox_xyxy=null`
- `identity_score=null`
- `prediction_source=null`
- `control_action=NO_CONTROL_SHADOW_ONLY`
- Pipeline latency sample: about `79-99 ms`, instantaneous FPS about `10-12.5`

Interpretation: real live state was present and updating, but no target was selected or locked.

## 4. PC No-UDP Precheck Evidence

Command output path:

```text
D:\orchard_farmer_group1\temp\ground_esc_off_no_udp.jsonl
D:\orchard_farmer_group1\temp\ground_esc_off_no_udp_summary.json
```

Result:

- `packet_count=100`
- `seq_first=0`
- `seq_last=99`
- `seq_monotonic=True`
- `crc_all_ok=True`
- `vehicle_command_all_null=True`
- `control_action_all_shadow=True`
- `mode_all_safe_stop=True`
- `visible_active_count=0`
- `unsafe_active_count=0`
- `crc_failure_count=0`
- `safe_reason_counts={"json_parse_error": 37}`

Interpretation: packet safety contract passed. The `json_parse_error` count shows occasional live JSON read/write race; those packets were converted to safe packets rather than commands. This should be treated as a robustness issue to monitor, but it did not violate this gate.

## 5. Car-Side Precheck Evidence

Forbidden process check:

```text
<empty output>
```

Wider process check:

```text
root 49351 ... python3 /root/face_tools/pc_status_bridge.py --listen-host 0.0.0.0 --listen-port 8890 --state-file /tmp/pc_vision_state.json --status-file /tmp/pc_vision_bridge_status.json
```

`/car_cmd_vel` precheck:

```text
Unknown topic '/car_cmd_vel'
```

Interpretation: no controller, arbiter, full stack, chassis launch, racecar driver, or car sender was running. `/car_cmd_vel` had no publisher.

## 6. Receiver-Only Evidence

Receiver process:

```text
PID 49351
python3 /root/face_tools/pc_status_bridge.py --listen-host 0.0.0.0 --listen-port 8890 --state-file /tmp/pc_vision_state.json --status-file /tmp/pc_vision_bridge_status.json
```

Only a single receiver instance was found. No duplicate `pc_status_bridge.py` instance was present.

## 7. UDP Shadow Send Evidence

Command output path:

```text
D:\orchard_farmer_group1\temp\ground_esc_off_udp.jsonl
D:\orchard_farmer_group1\temp\ground_esc_off_udp_summary.json
```

Result:

- `udp_enabled=true`
- `udp_target=192.168.5.100:8890`
- `packets=200`
- `seq_first=0`
- `seq_last=199`
- `publish_hz≈8.8`
- `crc_failure_count=0`
- `vehicle_command=null`
- `control_action=NO_CONTROL_SHADOW_ONLY`
- `mode=SAFE_STOP`
- `safe_reason_counts={"json_parse_error": 31}`

The UDP packets remained shadow-only state packets. No vehicle command was emitted.

## 8. Validator Evidence

Validator summary:

```text
D:\orchard_farmer_group1\temp\ground_esc_off_udp_safety_summary.json
```

Result:

- `result=PASS`
- `packet_count=200`
- `require_packets=100`
- `seq_monotonic=true`
- `crc_all_ok=true`
- `vehicle_command_all_null=true`
- `control_action_all_shadow=true`
- `mode_all_safe_stop=true`
- `unsafe_active_count=0`
- `disallowed_active_count=0`
- `stale_count=0`
- `stale_rate=0.0`
- `visible_active_count=0`

Interpretation: the validator PASS only means this shadow stream satisfies the no-motion safety gate input checks. It does not authorize movement.

## 9. Car Receive Evidence

During active sending:

- `/tmp/pc_vision_state.json` existed and updated.
- `/tmp/pc_vision_bridge_status.json` existed and updated.
- `fresh=true`
- `reason=fresh`
- `checksum_fail_count=0`
- `out_of_order_drop_count=0`
- `decode_error_count=0`
- Example `last_seq=36`
- Example `frame_seq=11781`
- State `active=false`
- State `mode=SAFE_STOP`
- `checksum_ok=true`

Observed receive files:

```text
/tmp/pc_vision_state.json
/tmp/pc_vision_bridge_status.json
```

## 10. Stale Watchdog Evidence

After PC shadow send stopped:

- `fresh=false`
- `reason=message_timeout`
- `message_age_ms=2460`
- `last_seq=199`
- `checksum_fail_count=0`
- `out_of_order_drop_count=0`
- `decode_error_count=0`
- State `active=false`
- State `mode=SAFE_STOP`
- `checksum_ok=true`

Interpretation: receiver-side stale watchdog forced safe inactive state after PC sends stopped.

## 11. Final Safety Recheck

Final `/car_cmd_vel` check:

```text
Unknown topic '/car_cmd_vel'
```

Final forbidden process check:

```text
<empty output>
```

Final wider process check:

```text
root 49351 ... python3 /root/face_tools/pc_status_bridge.py --listen-host 0.0.0.0 --listen-port 8890 --state-file /tmp/pc_vision_state.json --status-file /tmp/pc_vision_bridge_status.json
```

The PC live pipeline processes started for this validation were stopped after the test to release the camera.

## 12. Explicitly Not Verified

- Vehicle motion.
- Ground following.
- Chassis control.
- Steering.
- Obstacle avoidance control.
- Human safety.
- Full follow stack.
- Controller or arbiter behavior.
- Target-lock quality, because no target was selected in this run.

## 13. Next Step Restrictions

- Do not directly start the full follow stack.
- Do not directly publish `/car_cmd_vel`.
- Do not directly connect ESC/drive power for ground following.
- Do not interpret `active=true` as permission to move; it is only a perception-state flag.
- If entering the next phase, create a separate “wheels off-ground / safety stand + control-node dry-run / command limiting / emergency-stop” plan and require fresh human confirmation.
- Before any future target-follow bench, repeat this gate with an intentionally selected target so the `BOUND_VISIBLE` active path is also observed without motion.

