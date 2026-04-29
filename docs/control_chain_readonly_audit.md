# Control Chain Read-Only Audit

Date: 2026-04-28

Scope: read-only SSH inspection of the specified car-side files. None of the audited control files were executed.

## Files Audited

### `/root/face_tools/pc_status_bridge.py`

- Role: UDP receiver for PC vision state packets.
- Evidence: creates a UDP socket, listens on `--listen-port` default `8890`, writes `--state-file` default `/tmp/pc_vision_state.json`, and writes `--status-file` default `/tmp/pc_vision_bridge_status.json`.
- Safety-relevant behavior: verifies `schema_version=1`, `source=pc_vision_pipeline`, non-empty `session_id`, `payload_crc32`, and strict increasing `seq`.
- On timeout it writes inactive `SAFE_STOP` state.
- This is the only car-side file allowed in the current receiver-only stage.

### `/root/face_tools/face_follow_controller.py`

- Role: reads `/tmp/pc_vision_state.json` by default and publishes follow command messages.
- Evidence: `--state-file` default `/tmp/pc_vision_state.json`; `--cmd-topic` default `/security/follow_cmd_vel`.
- Risk: imports `Twist`, creates a publisher, and can publish command output. It must not run in the current stage.

### `/root/face_tools/motion_arbiter.py`

- Role: arbitrates command inputs and publishes the selected command.
- Evidence: `--output-topic` default `/car_cmd_vel`; reads `--state-file /tmp/pc_vision_state.json` and `--bridge-status-file /tmp/pc_vision_bridge_status.json`; subscribes to nav/follow/fallback command topics.
- Risk: directly creates a publisher to `/car_cmd_vel`. It must not run in the current stage.

### `/root/face_tools/drive_arbiter.py`

- Role: arbitrates patrol and track command inputs.
- Evidence: `--output-topic` default `/car_cmd_vel`, `--track-topic` default `/track_cmd_vel`.
- Risk: directly creates a publisher to `/car_cmd_vel`. It must not run in the current stage.

### `/root/face_tools/car_sender.py`

- Role: camera stream sender using TCP socket output.
- Evidence: creates TCP sockets and sends framed image data.
- Risk: not a command publisher in the inspected snippets, but it is part of full stack wrappers and should not be started in the current receiver-only or safety-bench gate stage.

### `/home/racecar/src/racecar/launch/Run_car.launch.py`

- Role: launches vehicle hardware stack components.
- Evidence: includes lidar and IMU launch files, starts encoder process, and launches `racecar_driver_node`.
- Risk: can activate the chassis driver stack. It must not run in the current stage.

## Wrapper Scripts Found

### `/root/face_tools/run_pc_led_follow_stack.sh`

- Starts `pc_status_bridge.py`, `motion_arbiter.py`, `face_follow_controller.py`, and `car_sender.py`.
- Contains a stop helper that publishes to `/car_cmd_vel`.
- Must not run in the current stage.

### `/root/face_tools/run_face_follow_stack.sh`

- Starts face follow stack components and may start `Run_car.launch.py`.
- Contains a stop helper that publishes to `/car_cmd_vel`.
- Must not run in the current stage.

### `/root/face_tools/run_tracking_avoidance_stack.sh`

- Starts `Run_car.launch.py`, `drive_arbiter.py`, `face_follow_controller.py`, and reactive avoidance launch.
- Publishes stop messages to `/car_cmd_vel`.
- Must not run in the current stage.

## Required Answers

1. Which file may read `/tmp/pc_vision_state.json`?

`pc_status_bridge.py` writes it. `face_follow_controller.py` reads it by default. `motion_arbiter.py` also reads it via `--state-file`.

2. Which file may publish `/track_cmd_vel`?

`drive_arbiter.py` subscribes to `/track_cmd_vel`. `run_tracking_avoidance_stack.sh` routes commands through `/track_cmd_vel_raw` and `/track_cmd_vel`. The inspected `face_follow_controller.py` can publish to whichever `--cmd-topic` is provided, and wrappers can set that to track command topics.

3. Which file may publish `/car_cmd_vel`?

`motion_arbiter.py` publishes to `/car_cmd_vel` by default. `drive_arbiter.py` publishes to `/car_cmd_vel` by default. The wrapper scripts `run_pc_led_follow_stack.sh`, `run_face_follow_stack.sh`, and `run_tracking_avoidance_stack.sh` contain stop helpers that publish to `/car_cmd_vel`.

4. Which file may access serial/motor/chassis?

`Run_car.launch.py` starts `racecar_driver_node`, which is the chassis-driver risk entry. The wrapper scripts can start `Run_car.launch.py`.

5. Which wrappers start multiple control nodes?

`run_pc_led_follow_stack.sh`, `run_face_follow_stack.sh`, and `run_tracking_avoidance_stack.sh`.

6. Which conditions must be met before any future motion-before-bench discussion?

- Receiver-only shadow state is stable over a longer run.
- Stale watchdog behavior is proven.
- CRC and sequence faults are rejected.
- `/car_cmd_vel` has no publisher before bench.
- All command publishers and wrappers are fully audited.
- An independent manual emergency-stop or power-cut procedure exists.
- The vehicle is on a stand or wheels are off-ground.
- A separate explicit approval is given for the specific bench step.

7. Which files must not start in this stage?

- `/root/face_tools/face_follow_controller.py`
- `/root/face_tools/motion_arbiter.py`
- `/root/face_tools/drive_arbiter.py`
- `/root/face_tools/car_sender.py`
- `/root/face_tools/run_pc_led_follow_stack.sh`
- `/root/face_tools/run_face_follow_stack.sh`
- `/root/face_tools/run_tracking_avoidance_stack.sh`
- `/home/racecar/src/racecar/launch/Run_car.launch.py`

