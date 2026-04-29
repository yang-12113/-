# Detector predict gap closure - 2026-04-24

## Summary

本轮只收口 `docs\detector_candidate_predict_index.json` 中的 predict 缺口：

- `conf025_dir: false -> true`
- `conf036_dir: false -> true`
- `all_predict_targets_ready: false -> true`

没有重训模型，没有修改训练数据，没有修改 `current_detector_runtime_entry.json` / `detector_handoff_entry.json`，没有改 ReID runtime 或车端文件。

## Model

- candidate_run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- model: `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
- imgsz: `896`
- iou: `0.60`
- device: `0`

## Sources

- orchard_video: `D:\orchard_farmer_group1\samples\orchard_video.mp4`
- car_video: `D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi`
- frames_dense: `D:\orchard_farmer_group1\raw\orchard_mining\frames_dense`

`frames_dense` source was confirmed from the existing `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_frames_dense_conf030\bucket_report.json`.

## Commands Run

`scripts\export_video_detection_json.py` only allows `--out-json` under `docs`, so video JSON was generated under `docs\predict_pack\current_candidate_conf025/conf036` and then copied into the corresponding `runs` output directory. Existing `conf030` outputs were not overwritten.

### conf=0.25

```powershell
.venv\Scripts\python.exe scripts\export_video_detection_json.py --video D:\orchard_farmer_group1\samples\orchard_video.mp4 --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --out-json D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf025\orchard_video\video_detection.json --imgsz 896 --conf 0.25 --iou 0.60 --device 0

.venv\Scripts\python.exe scripts\export_video_detection_json.py --video D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --out-json D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf025\car_video\video_detection.json --imgsz 896 --conf 0.25 --iou 0.60 --device 0

.venv\Scripts\python.exe scripts\bucket_orchard_frames_dense.py --src D:\orchard_farmer_group1\raw\orchard_mining\frames_dense --dst-root D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf025\frames_dense --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --imgsz 896 --conf 0.25 --iou 0.60 --device 0
```

### conf=0.36

```powershell
.venv\Scripts\python.exe scripts\export_video_detection_json.py --video D:\orchard_farmer_group1\samples\orchard_video.mp4 --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --out-json D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf036\orchard_video\video_detection.json --imgsz 896 --conf 0.36 --iou 0.60 --device 0

.venv\Scripts\python.exe scripts\export_video_detection_json.py --video D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --out-json D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf036\car_video\video_detection.json --imgsz 896 --conf 0.36 --iou 0.60 --device 0

.venv\Scripts\python.exe scripts\bucket_orchard_frames_dense.py --src D:\orchard_farmer_group1\raw\orchard_mining\frames_dense --dst-root D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf036\frames_dense --model D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt --imgsz 896 --conf 0.36 --iou 0.60 --device 0
```

### Index Refresh

```powershell
.venv\Scripts\python.exe scripts\finalize_detector_predict_index.py
```

## Generated Output Directories

- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf025`
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf036`
- `D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf025`
- `D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf036`

Each `runs` output directory contains:

- `metadata.json`
- `orchard_video\video_detection.json`
- `car_video\video_detection.json`
- `frames_dense\bucket_report.json`
- `frames_dense\edge|close|crowd|tiny|empty|normal` bucket folders

## Validation Results

Updated index:

```json
{
  "conf025_dir": true,
  "conf036_dir": true,
  "all_predict_targets_ready": true
}
```

Output checks:

| output | orchard frames | car frames | frames_dense bucket summary |
|---|---:|---:|---|
| `conf025` | 167 | 124 | edge=21, close=8, crowd=4, tiny=5, empty=216, normal=1 |
| `conf036` | 167 | 124 | edge=22, close=7, crowd=2, tiny=0, empty=222, normal=2 |

Metadata and JSON parsing passed for:

- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf025\metadata.json`
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf036\metadata.json`
- both `orchard_video\video_detection.json`
- both `car_video\video_detection.json`
- both `frames_dense\bucket_report.json`

## Non-Overwrite Confirmation

Existing `conf030` outputs were not overwritten. The existing manifest remained:

- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_conf030\manifest.json`
- mtime: `2026-04-22T21:24:26.3890717+08:00`

No training scripts, data files, ReID runtime files, `current_detector_runtime_entry.json`, or `detector_handoff_entry.json` were modified.

## Next Step

The detector predict index gap is closed. Next recommended action is to re-run the read-only detector asset audit if a downstream handoff package needs to include the refreshed predict index snapshot. Do not retrain for this closure task.

