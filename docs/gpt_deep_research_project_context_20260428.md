# GPT Deep Research Project Context: YOLO + ByteTrack + ReID + target_state + Car Shadow Bridge

Generated: 2026-04-28  
Project root: `D:\orchard_farmer_group1`  
Primary goal: prepare a safety-gated PC vision pipeline for a small robot car.  
Current integration mode: **Shadow-only**. Do not send chassis velocity, steering, serial, ROS2 `/car_cmd_vel`, or motor commands.

---

## 1. One-Sentence Project Summary

This project is not generic multi-object tracking. It is a PC-side real-time follow-perception stack for a robot car:

```text
camera frame
-> YOLO person detection
-> ByteTrack short-term multi-object tracking
-> ReID target identity continuity
-> occlusion / out-of-frame prediction
-> target_state
-> real-time overlay
-> shadow bridge for vehicle safety/follow precheck
-> no direct chassis command yet
```

The research task is to help decide the safest and most robust architecture, protocols, thresholds, failure gates, and next implementation steps before allowing the car to consume the PC vision state.

---

## 2. Hard Constraints

The deep research answer must respect these constraints:

- Do not train YOLO unless explicitly requested later.
- Do not modify YOLO weights.
- Do not modify ByteTrack or BoT-SORT internal source code.
- Do not introduce large dependencies unless the need is strongly justified.
- Do not write frame-number special cases.
- Do not treat better-looking overlay video as success without logs and state evidence.
- Do not use the old face/owner chain as the primary identity chain.
- Do not send low-level speed/steering commands from the PC vision process.
- Do not run full vehicle follow stack during shadow validation.
- Shadow bridge must output state only, not command.
- ReID must preserve long-term target identity; ByteTrack track IDs must not be treated as human identity.

---

## 3. Current Mainline Architecture

### 3.1 Offline Formal Runtime

```text
detector JSON
-> reid/runtime/export_bytetrack_tracks_jsonl.py
-> tracks_bytetrack.jsonl
-> reid/runtime/run_case_runtime_cli.py --tracks-jsonl
-> IdentityRegistry
-> IdentityManager
-> TargetMotionPredictor
-> target_state.jsonl
-> render_case_result_video.py
```

This is the audited formal runtime for videos and regression.

### 3.2 Live PC Runtime

Primary live entry:

`D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py`

Live flow:

```text
cv2 camera/video frame
-> YOLO best.pt person detections
-> RealtimeByteTrackAdapter
-> OSNet ReID backend
-> live target gallery / candidate scoring / reentry logic
-> TargetState
-> latest_target_state.json
-> target_state_live.jsonl
-> live_overlay.mp4 / live_raw.mp4
```

The live pipeline writes `control_action = "NO_CONTROL_SHADOW_ONLY"` and does not emit vehicle velocity.

### 3.3 Current Shadow Bridge

Current PC shadow bridge:

`D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py`

It reads `latest_target_state.json` and emits JSONL / optional UDP state packets with:

```text
schema = orchard_target_state_bridge_shadow_v2
bridge_mode = shadow_no_control
control_action = NO_CONTROL_SHADOW_ONLY
vehicle_command = null
safety_flags = [...]
```

Important issue: this local PC v2 packet is **not yet compatible** with the car-side `pc_status_bridge.py` receiver, which expects a different schema.

---

## 4. Key Local Paths

### 4.1 Detector / YOLO

Current detector model:

`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

Important detector metadata:

- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- `D:\orchard_farmer_group1\docs\detector_handoff_entry.json`
- `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json`
- `D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json`
- `D:\orchard_farmer_group1\docs\delivery\white_clothes_dataset_20260424\*\video_detection.json`

### 4.2 ByteTrack

- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py`
- `D:\orchard_farmer_group1\reid\runtime\realtime_bytetrack_adapter.py`
- `D:\orchard_farmer_group1\reid\runtime\track_adapter.py`
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\tracking\tracker_wrapper.py`

Formal runtime currently uses the external JSONL bridge or realtime adapter, not raw `track_adapter.py` native `bytetrack`.

### 4.3 ReID

Default runtime config:

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`

Default checkpoint:

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

Default checkpoint SHA256:

`71E89171D520A540E07355C2F12C122E2EA1207CBE24CE016A52645B23563223`

Important files:

- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py`
- `D:\orchard_farmer_group1\reid\runtime\identity_registry.py`
- `D:\orchard_farmer_group1\reid\runtime\identity_manager.py`
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py`
- `D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py`
- `D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`

### 4.4 Schemas / target_state

`D:\orchard_farmer_group1\reid\runtime\schemas.py`

Important fields:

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

Visibility states used by the current PC runtime include:

- `UNBOUND`
- `BOUND_VISIBLE`
- `BOUND_UNCERTAIN`
- `BOUND_LOST`

### 4.5 Handoff Package

`D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid`

This package is useful for adapter smoke tests, but it is not the formal vehicle-ready identity pipeline.

Important files:

- `tracking_handoff_to_yolo_reid\run_tracking.py`
- `tracking_handoff_to_yolo_reid\orchard_yolo_adapter.py`
- `tracking_handoff_to_yolo_reid\orchard_reid_adapter.py`
- `tracking_handoff_to_yolo_reid\tracking\tracker_wrapper.py`
- `tracking_handoff_to_yolo_reid\tracking\target_manager.py`

Known decision: do not connect handoff `TargetManager` directly to the car.

---

## 5. Current Model / Algorithm Conclusions

### 5.1 YOLO

The current YOLO detector is the selected local winner and is good enough for the current pre-bridge stage. Remaining risks are not fully eliminated:

- missed detections
- merged person boxes
- edge-clipped person boxes
- small boxes
- overlapping people

These issues can pollute ReID crops and confuse ByteTrack. Runtime has defensive gates, but detector data governance may still be needed if more evidence shows systematic detection failure.

### 5.2 ByteTrack

ByteTrack is used as a short-term MOT baseline. It should preserve track continuity across short occlusions, but it does not solve long-term designated identity.

ByteTrack responsibilities:

- short-term track IDs
- motion / IoU association
- detection-driven track continuity

ByteTrack must not be treated as:

- a long-term person identity system
- a target-specific ReID system
- a behavior-intent predictor

### 5.3 ReID

Current default ReID is OSNet x0.25 trained/warmed on MARS-style pedestrian identity data.

Current conclusion:

- MARS x0.25 remains the safest default baseline.
- Public3 / Market / MSMT / large mixed training experiments did not consistently beat the default on live target behavior.
- Fruit-orchard true identity fine-tune is not closed because clean identity labels across frames, occlusions, reentry, and hard negatives are insufficient.
- ReID helps, but single-crop / single-anchor ReID is not robust enough for live target recovery under partial body, edge crop, posture change, or long reentry.

### 5.4 Live ReID Runtime

Live ReID was improved from a single clicked crop to a target gallery style memory:

- trusted gallery
- full-body feature
- upper-body / torso partial features
- color histogram auxiliary evidence
- reentry probation
- candidate cluster handling
- prevention of accidental reselect after initial click

Remaining reality:

- If YOLO does not output a person bbox, ReID cannot identify that person.
- If only a face/head is visible without a valid person bbox, full-body ReID should not declare target visible.
- ReID can still struggle when the target re-enters from a different side with a different crop scale or partial body.

### 5.5 Prediction

Prediction is short-term support, not human intent inference.

Current constraints:

- constant-velocity / motion-history prediction cannot guarantee correct long occlusion recovery
- predicted boxes must not contaminate identity references
- prediction-only target state should be treated as unsafe for vehicle follow

---

## 6. Known Good / Important Results

### 6.1 Live Camera Check

Recent useful live result:

`D:\orchard_farmer_group1\reid\runtime\results\live_camera_reid_far_reentry_check_20260427`

Summary:

- frames: 632
- average FPS: about 14
- final `target_locked=true`
- final `visibility_state=BOUND_VISIBLE`
- final `identity_score≈0.872`
- final latency tail: about 63 ms, about 15.8 FPS
- output includes:
  - `latest_target_state.json`
  - `target_state_live.jsonl`
  - `tracks_live.jsonl`
  - `identity_tracks_live.jsonl`
  - `reid_events_live.jsonl`
  - `latency_live.jsonl`
  - `target_gallery_live.jsonl`
  - `target_candidate_live.jsonl`
  - `crop_quality_live.jsonl`
  - `live_overlay.mp4`
  - `live_raw.mp4`

### 6.2 Shadow Bridge Smoke

Current smoke:

`D:\orchard_farmer_group1\reid\runtime\results\car_prebridge_shadow_smoke_20260428`

Important limitation:

- UDP disabled
- used stale replay `latest_target_state.json`
- only 5 packets
- safety flags included `stale_state` and `bbox_edge_clipped`
- not enough to prove car readiness

---

## 7. Car-Side Current State

Robot car SSH:

```text
ssh root@192.168.5.100
```

Known device:

- hostname: `davinci-mini`
- OS: Ubuntu 22.04 LTS
- architecture: aarch64
- kernel: `5.10.0+`
- RAM: about 3.4 GiB total
- network: `eth1` has `192.168.5.100/24` and `192.168.5.26/24`
- video devices: `/dev/video0`, `/dev/video1`
- serial devices include `/dev/ttyACM0`, `/dev/ttyUSB0`, `/dev/ttyUSB1`, `/dev/ttyUSB2`

Current ROS state when scanned:

- only `/parameter_events` and `/rosout`
- no active `/car_cmd_vel` publisher observed
- ROS2 daemon may appear because `ros2 topic list` starts it

Car-side important files:

- `/root/face_tools/pc_status_bridge.py`
- `/root/face_tools/face_follow_controller.py`
- `/root/face_tools/motion_arbiter.py`
- `/root/face_tools/drive_arbiter.py`
- `/root/face_tools/car_sender.py`
- `/root/face_tools/run_pc_led_follow_stack.sh`
- `/root/face_tools/run_face_follow_stack.sh`
- `/root/face_tools/run_tracking_avoidance_stack.sh`
- `/home/racecar/src/racecar/launch/Run_car.launch.py`

### 7.1 Car Receiver Contract

`/root/face_tools/pc_status_bridge.py` expects incoming UDP packets with:

- `schema_version == 1`
- `source == "pc_vision_pipeline"`
- nonempty `session_id`
- strictly increasing `seq` per session
- valid `payload_crc32`

It writes:

- `/tmp/pc_vision_state.json`
- `/tmp/pc_vision_bridge_status.json`

Default listen:

- `0.0.0.0:8890`
- fresh timeout: about 150 ms
- stale timeout: about 300 ms

This is a good base for shadow-only state receiving, but the PC packet schema must be adapted.

### 7.2 Car Control Nodes

`face_follow_controller.py` reads `/tmp/pc_vision_state.json` and can publish follow commands to:

`/security/follow_cmd_vel`

`motion_arbiter.py` can publish to:

`/car_cmd_vel`

The full stack wrappers can launch actual control:

- `run_pc_led_follow_stack.sh`
- `run_face_follow_stack.sh`
- `run_tracking_avoidance_stack.sh`

Shadow-only testing must **not** run these wrappers.

### 7.3 Car Sensor / Chassis Launch

`/home/racecar/src/racecar/launch/Run_car.launch.py` launches:

- lslidar
- IMU
- encoder node
- static transforms
- `racecar_driver_node`

This is actual chassis/sensor stack. It should not be started just to test PC state shadow packets.

---

## 8. Critical Integration Gap

The current PC shadow bridge sends:

```json
{
  "schema": "orchard_target_state_bridge_shadow_v2",
  "bridge_mode": "shadow_no_control",
  "control_action": "NO_CONTROL_SHADOW_ONLY",
  "vehicle_command": null
}
```

The car receiver expects:

```json
{
  "schema_version": 1,
  "source": "pc_vision_pipeline",
  "session_id": "...",
  "seq": 1,
  "frame_seq": 123,
  "mode": "...",
  "target_state": {...},
  "payload_crc32": 123456789
}
```

Therefore, the immediate engineering requirement is not "send UDP to car"; it is:

1. Add a PC-side compatibility packet builder for car `pc_status_bridge.py`.
2. Preserve existing local v2 JSONL logs.
3. Send only state packets, not control commands.
4. Start only car `pc_status_bridge.py` during shadow validation.
5. Prove state files update and stale/fresh logic works.
6. Prove no `/car_cmd_vel` publisher appears.

---

## 9. Proposed Protocol Mapping For Research Review

This is a candidate mapping. Please evaluate it against robotics communication safety literature and ROS2/DDS best practices.

### 9.1 PC `TargetState` to Car State

PC state:

- `BOUND_VISIBLE`: target is currently visible and identity confidence is acceptable
- `BOUND_UNCERTAIN`: target candidate exists but not safe enough to follow
- `BOUND_LOST`: target not visible; prediction may exist
- `UNBOUND`: no selected target

Car-compatible state:

- `VISIBLE`: only for clean `BOUND_VISIBLE` with no hard safety flags
- `OCCLUDED`: for uncertain target / occlusion
- `LOST_PREDICT`: for prediction-only
- `REENTERING`: for probation / candidate reentry
- `INACTIVE`: for unbound or lost without safe target

### 9.2 Shadow-Only Control Mode

For the initial test, use:

```text
mode = SAFE_STOP
```

This allows the car to receive and log state without allowing motion arbitration to treat the target state as permission to move.

If later bench tests need "would-follow" simulation, use a separate dummy mode or dummy output topic, not `/car_cmd_vel`.

### 9.3 Safety Flags

Any of these should prevent active follow:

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
- `duplicate_target`
- `reentry_probation`
- `low_appearance_margin`
- `no_person_bbox`

### 9.4 Timing Defaults

Current PC live performance is roughly:

- latency: about 60-70 ms in useful live checks
- FPS: about 14-16

Suggested initial sender rate:

- 10-15 Hz
- send latest state only
- no queueing old state
- stale after 300-500 ms on PC side
- let car receiver enforce its own fresh/stale timeouts

This should be reviewed against ROS2 QoS and UDP guidelines.

---

## 10. Research Questions For GPT Deep Research

Please research and answer these questions with citations:

1. For a small robot car receiving PC vision target state over Wi-Fi/Ethernet, should the first integration use UDP JSON, ROS2 topic/DDS, TCP, WebSocket, or another protocol?
2. Given the existing car receiver already supports UDP with `seq + CRC + stale timeout`, is it safer to adapt the PC to this receiver or replace it with ROS2 topic publication?
3. What packet fields are minimally necessary for shadow-only target-state transport?
4. How should stale state, packet loss, duplicate packets, reordering, and CRC failure be handled?
5. What target visibility states should be allowed to influence vehicle follow decisions?
6. How should prediction-only target states be represented so they do not accidentally become follow commands?
7. What latency/FPS thresholds are reasonable before a target-state stream is allowed to enter a control arbiter?
8. What separation should exist between perception, state bridge, command gate, and chassis driver?
9. How should fail-safe behavior be designed for target loss, identity uncertainty, stale frames, high latency, and obstacle override?
10. Should ROS2 QoS use best-effort or reliable for target_state? What queue depth, lifespan, deadline, liveliness, and durability settings are appropriate?
11. What does Autoware or similar autonomous robotics software do for command gates and fail-safe state?
12. What are best practices for bench testing before enabling `/car_cmd_vel`?
13. How should a shadow-only validation report be structured?
14. Should the vehicle consume normalized bbox center/area or raw bbox? What coordinate conventions should be used?
15. How should ReID confidence, appearance margin, target lock, and prediction confidence be mapped into safety flags?
16. How should the system avoid using ByteTrack `track_id` as identity?
17. What are the risks of old face/owner logic mixing with the new full-body ReID target state?
18. What acceptance criteria must be met before moving from shadow-only to safety-bench and then to low-speed closed-loop follow?

---

## 11. Sources GPT Should Consult

Use official documentation and peer-reviewed or widely cited robotics / perception sources where possible.

Required sources:

- ROS2 Humble QoS documentation:
  - https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html
- ROS on DDS design:
  - https://design.ros2.org/articles/ros_on_dds.html
- IETF RFC 8085 UDP Usage Guidelines:
  - https://datatracker.ietf.org/doc/html/rfc8085
- Autoware vehicle command gate:
  - https://autowarefoundation.github.io/autoware_universe/main/control/autoware_vehicle_cmd_gate/
- Autoware fail-safe:
  - https://tier4.github.io/autoware-documentation/latest/design/autoware-interfaces/ad-api/features/fail-safe/
- Autoware vehicle interface failure analysis:
  - https://autowarefoundation.gitlab.io/autoware.auto/AutowareAuto/vehicle-interface-failure-analysis.html
- Ultralytics tracking docs:
  - https://docs.ultralytics.com/modes/track/
- Ultralytics ByteTrack source:
  - https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py
- ByteTrack paper:
  - https://arxiv.org/abs/2110.06864
- BoT-SORT paper:
  - https://arxiv.org/abs/2206.14651
- OC-SORT paper:
  - https://arxiv.org/abs/2203.14360
- OSNet paper:
  - https://arxiv.org/abs/1905.00953
- torchreid / OSNet implementation:
  - https://kaiyangzhou.github.io/deep-person-reid/

Optional sources:

- robotics watchdog / heartbeat patterns
- mobile robot fail-safe design
- perception-to-control interface design
- ROS2 network tuning over Wi-Fi
- DDS discovery issues across subnets
- autonomous vehicle command arbitration

---

## 12. Required Output From GPT Deep Research

The answer should be structured as:

1. Executive conclusion: whether the current project should use UDP JSON, ROS2 topic, or hybrid for shadow-only.
2. Recommended PC-to-car packet schema with field definitions.
3. Recommended state machine from PC `TargetState` to car bridge state.
4. Recommended stale/timeout/CRC/seq/reordering policy.
5. Recommended ROS2 integration path after UDP shadow validation.
6. Safety gate design before `/car_cmd_vel`.
7. Bench-test protocol, including exact pass/fail criteria.
8. What to avoid.
9. Risks that remain because of ReID / detection uncertainty.
10. Implementation checklist mapped to this project.

The research must distinguish:

- confirmed facts from this project
- external literature recommendations
- assumptions
- speculative improvements

---

## 13. Copy-Paste Prompt For GPT Deep Research

```text
You are a senior robotics perception and controls architect. I need deep research and a safety-oriented design review for a local project.

Project root: D:\orchard_farmer_group1

Project goal:
Build a PC-side real-time target-follow perception stack for a small robot car:

camera frame
-> YOLO person detection
-> ByteTrack short-term multi-object tracking
-> ReID target identity continuity
-> occlusion / out-of-frame prediction
-> target_state
-> real-time overlay
-> shadow bridge for vehicle safety/follow precheck
-> no direct chassis command yet

Current integration mode is strictly Shadow-only. Do not recommend directly sending chassis velocity, steering, serial, ROS2 /car_cmd_vel, or motor commands from the PC vision process.

Current PC facts:
- Live entry: D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py
- Current PC shadow bridge: D:\orchard_farmer_group1\reid\runtime\run_live_target_state_shadow_bridge.py
- Target schema file: D:\orchard_farmer_group1\reid\runtime\schemas.py
- Current detector: D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt
- Default ReID checkpoint: D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6
- Default ReID checkpoint SHA256: 71E89171D520A540E07355C2F12C122E2EA1207CBE24CE016A52645B23563223
- Live pipeline outputs latest_target_state.json, target_state_live.jsonl, latency_live.jsonl, live_overlay.mp4, live_raw.mp4.
- Latest useful live run showed roughly 14-16 FPS and about 60-70 ms pipeline latency.
- PC latest_target_state uses visibility states like UNBOUND, BOUND_VISIBLE, BOUND_UNCERTAIN, BOUND_LOST.
- PC live pipeline writes control_action = NO_CONTROL_SHADOW_ONLY.

Current car facts:
- SSH target: root@192.168.5.100
- Hostname: davinci-mini
- OS: Ubuntu 22.04 LTS, aarch64
- ROS2 Humble is available.
- Current ROS scan showed only /parameter_events and /rosout; no active /car_cmd_vel publisher observed.
- Car receiver: /root/face_tools/pc_status_bridge.py
- Car controller files: /root/face_tools/face_follow_controller.py, /root/face_tools/motion_arbiter.py, /root/face_tools/drive_arbiter.py, /root/face_tools/car_sender.py
- Full-stack wrappers such as /root/face_tools/run_pc_led_follow_stack.sh and /root/face_tools/run_face_follow_stack.sh can start control nodes, so they must not be used during shadow-only validation.
- /home/racecar/src/racecar/launch/Run_car.launch.py launches actual car driver/sensor stack and should not be started just for shadow state testing.

Important compatibility gap:
The current PC shadow bridge emits local packets with schema orchard_target_state_bridge_shadow_v2, control_action NO_CONTROL_SHADOW_ONLY, vehicle_command null.
The car receiver pc_status_bridge.py expects schema_version=1, source=pc_vision_pipeline, nonempty session_id, strictly increasing seq, and payload_crc32 computed over canonical JSON without payload_crc32.
Therefore the next design must include a compatibility packet builder before sending UDP to the car.

Hard constraints:
- Do not train YOLO/ReID as part of the communication design.
- Do not modify YOLO weights.
- Do not modify ByteTrack internal source.
- Do not write frame-number special cases.
- Do not treat ByteTrack track_id as human identity.
- Do not connect handoff TargetManager directly to the car.
- Do not use old face/owner chain as the primary identity chain.
- Do not run full vehicle follow stack during shadow validation.
- Shadow bridge must output state only, not command.

Please research and cite official/literature sources including:
- ROS2 Humble QoS documentation
- ROS on DDS design
- IETF RFC 8085 UDP Usage Guidelines
- Autoware vehicle command gate
- Autoware fail-safe
- Autoware vehicle interface failure analysis
- Ultralytics tracking docs and ByteTrack source
- ByteTrack, BoT-SORT, OC-SORT papers
- OSNet / torchreid references where relevant

Answer with:
1. Executive conclusion: UDP JSON vs ROS2 topic vs hybrid for this shadow-only stage.
2. Recommended PC-to-car packet schema compatible with the existing pc_status_bridge.py.
3. Mapping from PC TargetState to car visibility, active flag, mode, confidence, and safety flags.
4. Timeout, stale, CRC, seq, duplicate, reordering, and loss policy.
5. ROS2 QoS recommendations if/when this becomes a ROS2 topic.
6. Safety gate design before anything can publish /car_cmd_vel.
7. Bench-test protocol and pass/fail criteria before enabling motion.
8. What to avoid.
9. Remaining risks from ReID, detector crop pollution, prediction-only target states, and track_id identity confusion.
10. A concrete implementation checklist mapped to this project.

Important: separate confirmed project facts, literature-backed recommendations, assumptions, and speculative ideas. Do not claim the car is safe to drive unless the design includes shadow-only validation, stale watchdog, CRC/seq checks, no /car_cmd_vel publisher, and a later explicit safety-bench gate.
```

