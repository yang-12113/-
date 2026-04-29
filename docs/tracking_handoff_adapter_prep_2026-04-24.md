# Tracking Handoff Adapter Prep - 2026-04-24

## Scope

Local handoff package:

`C:\Users\ASUS\Desktop\tracking_handoff_to_yolo_reid\tracking_handoff_to_yolo_reid`

Orchard project root:

`D:\orchard_farmer_group1`

This prep only inspects the handoff contract and maps how to connect the existing YOLO + ReID assets. It does not modify ByteTrack, BoT-SORT, TargetManager, or target_state schema.

## Files Inspected

- `README.md`
- `docs/yolo_reid_integration.md`
- `configs/tracking.yaml`
- `tracking/detector_adapter.py`
- `tracking/reid_adapter.py`
- `tracking/tracker_wrapper.py`
- `tracking/target_manager.py`
- `tracking/target_state.py`
- `run_tracking.py`
- `mocks/mock_detector.py`
- `mocks/mock_reid.py`

## Contract Summary

### DetectorAdapter

Input: OpenCV BGR frame.

Output:

```python
[
    {
        "bbox": [x1, y1, x2, y2],
        "score": float,
        "class_id": int,
        "class_name": "person",
    }
]
```

Required:

- Pixel `xyxy`, not normalized, not `xywh`.
- `score` in `[0, 1]`.
- `class_id` must match `detector.person_class_ids`.

### ReIDAdapter

Input: OpenCV BGR frame and pixel `xyxy` bbox.

Output:

- 1-D `np.ndarray`
- dimension `512`
- L2 normalized

## Current Orchard Assets To Use

YOLO:

`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

Runtime detector pointer:

`D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`

ReID:

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`

Current checkpoint:

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

Current model:

`osnet_x0_25`

## Environment Check

`.venv`:

- `ultralytics`: yes
- `torch`: yes
- `torchreid`: yes
- `cv2`: yes
- `yaml`: yes
- `lap`: yes
- `scipy`: yes
- ReID checkpoint verify passed in this environment.

`.venv_reid`:

- `ultralytics`: no
- `lap`: no
- ReID dependencies exist, but it is not suitable for running this handoff package's ByteTrack wrapper without adding dependencies.

Recommended environment for this handoff package:

`D:\orchard_farmer_group1\.venv\Scripts\python.exe`

## Mock Demo Result

Command:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe run_tracking.py --config configs\tracking.yaml --source examples\demo.mp4 --max-frames 10
```

Working directory:

`C:\Users\ASUS\Desktop\tracking_handoff_to_yolo_reid\tracking_handoff_to_yolo_reid`

Result:

Failed before YOLO/ReID adapter integration.

Error:

```text
TypeError: '_TrackerResults' object is not subscriptable
```

Cause:

Current Ultralytics `BYTETracker.update()` expects `results` to support:

- `results.conf`
- `results.xywh`
- `results.xyxy`
- `results.cls`
- `len(results)`
- `results[mask]`

The handoff package `_TrackerResults` currently only provides `conf`, `xywh`, and `cls`, and is not subscriptable.

This is a tracker wrapper compatibility issue, not a YOLO/ReID model issue.

## Integration Risks

1. `tracking/tracker_wrapper.py` must be made compatible with the local Ultralytics ByteTrack API before Mock demo can pass.
2. The handoff `TargetManager` is simpler than our current ReID runtime identity manager. It uses direct `track_id` hold plus embedding-bank reidentification. This is acceptable for interface smoke, but not equivalent to the current orchard runtime logic.
3. The handoff `target_state` schema differs from our existing runtime schema. Do not silently mix the two in car bridge code.
4. The package wants single-process YOLO + ByteTrack + ReID. Use `.venv`, not `.venv_reid`.

## Proposed Minimal Implementation

Add two files inside the handoff package:

- `orchard_yolo_adapter.py`
- `orchard_reid_adapter.py`

Do not modify:

- ByteTrack internals
- BoT-SORT internals
- `tracking/target_manager.py`
- `tracking/target_state.py`

Allowed minimal compatibility fix:

- Update `tracking/tracker_wrapper.py` `_TrackerResults` shim only, so it satisfies local Ultralytics result API.

## Next Prompt For Plan/Execution Mode

```text
You are working in:

D:\orchard_farmer_group1

Tracking handoff package:

C:\Users\ASUS\Desktop\tracking_handoff_to_yolo_reid\tracking_handoff_to_yolo_reid

Goal:

Prepare the handoff package to run with our current YOLO + ReID assets. Do not train. Do not modify YOLO detector weights. Do not modify ByteTrack or BoT-SORT internals. Do not modify TargetManager or target_state schema.

Use environment:

D:\orchard_farmer_group1\.venv\Scripts\python.exe

First, fix only the local handoff `tracking/tracker_wrapper.py` compatibility shim so Mock demo passes with current Ultralytics BYTETracker. The current failure is:

TypeError: '_TrackerResults' object is not subscriptable

Implement `len(results)`, `results[mask]`, and `xyxy` support in `_TrackerResults`, preserving existing wrapper behavior.

Then run:

python run_tracking.py --config configs\tracking.yaml --source examples\demo.mp4 --max-frames 10

After Mock demo passes, add:

orchard_yolo_adapter.py
orchard_reid_adapter.py

DetectorAdapter must use:

D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt

and output pixel xyxy detections:

{"bbox":[x1,y1,x2,y2],"score":float,"class_id":0,"class_name":"person"}

ReIDAdapter must use:

D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json

and return 512-d L2-normalized embeddings from the existing OSNet backend.

Create a separate config:

configs\tracking_orchard_yolo_reid.yaml

Do not overwrite configs\tracking.yaml.

Run a short smoke test on:

C:\Users\ASUS\Desktop\test_video.mp4

with max frames 60.

Write outputs to a clearly named output path under the handoff package, and report:

- Mock demo pass/fail
- YOLO adapter detection count summary
- ReID embedding shape/norm check
- target_state.jsonl existence and first/last row
- any tracker wrapper compatibility changes
- whether this is only handoff smoke or ready for car bridge
```

