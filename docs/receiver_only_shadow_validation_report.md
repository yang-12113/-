# Receiver-Only Shadow Validation Report

Date: 2026-04-28

## Conclusion

Receiver-only shadow validation: **PASS**.

This proves that the PC `target_state` shadow packet path can be received by the car-side `pc_status_bridge.py` and written into `/tmp` state files with CRC and sequence checks intact. It **does not** authorize a control loop, vehicle motion, steering, chassis output, or any follow behavior.

## Verified Scope

- PC local JSONL packet checks: CRC, sequence monotonicity, command-null contract, and unsafe-active guard.
- PC UDP shadow state packets to the car receiver.
- Car-side `/root/face_tools/pc_status_bridge.py` receiver-only process.
- `/tmp/pc_vision_state.json` and `/tmp/pc_vision_bridge_status.json` updates.
- `/car_cmd_vel` topic safety check: no publisher was present.

## Not Verified

- Vehicle motion.
- Chassis control.
- Steering.
- Obstacle avoidance control.
- Closed-loop following.
- Human safety.
- Any permission to start the full follow stack.

## Key Evidence

- `packet_count=100`
- `seq_first_last=0 99`
- `seq_monotonic=True`
- `crc_all_ok=True`
- `vehicle_command_all_null=True`
- `control_action_all_shadow=True`
- `mode_all_safe_stop=True`
- `unsafe_active_count=0`
- Car receiver status during send: `checksum_fail_count=0`
- Car receiver status during send: `out_of_order_drop_count=0`
- Car receiver status during send: `decode_error_count=0`
- Car receiver accepted `last_seq=99`
- Stopping PC sends caused `message_timeout -> SAFE_STOP` stale behavior, which is expected.
- `ros2 topic info /car_cmd_vel -v` returned `Unknown topic '/car_cmd_vel'` before and after UDP shadow send, so no publisher was present.

## Important Context

The PC-side `latest_target_state.json` was missing during this receiver-only validation, so the packets intentionally mapped to safe `missing_latest_target_state` / `NO_TARGET` / `SAFE_STOP_SHADOW` state. That validates safe fallback and receiver compatibility, but does not validate live target quality.

## Next Stage

The next stage is **Safety-Bench Gate design and no-motion validation preparation**. It is not full follow stack startup and not control-chain activation.

