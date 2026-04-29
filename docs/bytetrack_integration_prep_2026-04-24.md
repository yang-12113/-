# ByteTrack integration prep - 2026-04-24

## Current fact

- YOLO and ReID are already connected in the PC runtime through detection JSON.
- The current short-term tracker is still `motion_buffered_iou` / naive-IoU, not ByteTrack.
- Vehicle bridge/control integration is not proven by `latest_target_state.json`; bridge files were not confirmed in this repository.

## Prepared boundary

ByteTrack should replace only the short-term tracking adapter:

```text
detection JSON frames -> track_adapter.build_tracks(..., tracker_mode="bytetrack") -> list[TrackRecord]
```

The ReID layers should remain unchanged:

```text
TrackRecord -> IdentityRegistry -> IdentityManager -> target_state.jsonl/latest_target_state.json
```

Required `TrackRecord` fields:

- `frame_index`
- `track_id`
- `bbox_xyxy`
- `score`
- `source_det_index`

## Code prep added

- `reid\runtime\track_adapter.py` now exposes a stable `build_tracks()` dispatcher and records supported/planned tracker modes.
- `reid\runtime\run_case_runtime_cli.py` accepts `--tracker-mode`; default remains `motion_buffered_iou`.
- `reid\runtime\run_case_runtime_cli.py` also accepts `--tracks-jsonl`, so a two-process ByteTrack exporter can produce `TrackRecord` JSONL in `.venv` and ReID can consume it in `.venv_reid`.
- `reid\runtime\check_bytetrack_readiness.py` checks local Ultralytics ByteTrack availability and detection JSON schema without running tracking.
- `reid\runtime\check_track_records_contract.py` validates a candidate TrackRecord JSONL before it is fed into ReID.

## Environment finding

ByteTrack is available in the detector environment:

```text
.venv\Scripts\python.exe
ultralytics 8.4.38
ultralytics.trackers.byte_tracker available
```

The usual ReID runtime environment currently lacks Ultralytics:

```text
.venv_reid\Scripts\python.exe
ModuleNotFoundError: No module named 'ultralytics'
```

Before implementing ByteTrack inside `run_case_runtime_cli.py`, choose one path:

- Install/enable Ultralytics in `.venv_reid`, then run ByteTrack in-process with ReID.
- Or generate ByteTrack `TrackRecord` artifacts using `.venv` first, then let `.venv_reid` consume those tracks in ReID runtime.

Do not silently mix environments without recording it in `run_summary.json`.

## TrackRecord JSONL bridge

The safest next step is a two-process bridge if `.venv_reid` remains without Ultralytics:

```text
.venv        : detection JSON + video -> ByteTrack -> tracks_bytetrack.jsonl
.venv_reid   : tracks_bytetrack.jsonl + detection JSON + video -> ReID target_state
```

Validate any exported tracks before running ReID:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\check_track_records_contract.py --tracks-jsonl D:\path\to\tracks_bytetrack.jsonl --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --out-json D:\path\to\tracks_bytetrack_contract.json
```

Then consume the tracks:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir D:\orchard_farmer_group1\reid\runtime\cases\mp4_detector_test_case --result-dir D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_tracker_bytetrack --detector-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --runtime-config D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json --allow-cross-case-calibration --disable-detection-sanitizer --tracks-jsonl D:\path\to\tracks_bytetrack.jsonl
```

`run_summary.json` will record `tracker_mode=external_jsonl`, the requested tracker mode, and the external track path.

## Next implementation step

Implement `tracker_mode="bytetrack"` behind `track_adapter.build_tracks(...)`.

Do not change:

- YOLO detector
- ReID backend/checkpoint
- Identity registry semantics
- TargetState schema
- vehicle bridge/control files

## Suggested readiness command

```powershell
.venv\Scripts\python.exe reid\runtime\check_bytetrack_readiness.py --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --out-json D:\orchard_farmer_group1\docs\bytetrack_readiness_2026-04-24.json

.venv_reid\Scripts\python.exe reid\runtime\check_bytetrack_readiness.py --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --out-json D:\orchard_farmer_group1\docs\bytetrack_readiness_runtime_env_2026-04-24.json
```

## Suggested future comparison

After ByteTrack adapter implementation, run the same case twice:

```powershell
# baseline
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir D:\orchard_farmer_group1\reid\runtime\cases\mp4_detector_test_case --result-dir D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_tracker_baseline --detector-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --runtime-config D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json --allow-cross-case-calibration --disable-detection-sanitizer --tracker-mode motion_buffered_iou

# candidate
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir D:\orchard_farmer_group1\reid\runtime\cases\mp4_detector_test_case --result-dir D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_tracker_bytetrack --detector-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --runtime-config D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json --allow-cross-case-calibration --disable-detection-sanitizer --tracker-mode bytetrack
```

Acceptance should use target-state quality and video review, not `switch_count=0`.
