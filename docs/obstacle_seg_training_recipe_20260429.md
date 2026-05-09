# Obstacle Segmentation Training Recipe

Date: 2026-04-29

## Conclusion

Train a separate binary `obstacle` instance segmentation model for the obstacle sidecar. Do not replace the current person detector, ByteTrack, ReID, target state logic, or shadow bridge. The candidate model is only used with `--obstacle-sidecar seg-lowfreq --obstacle-model <candidate.pt>`.

This is still shadow-only. It must not publish `/car_cmd_vel`, must not emit `vehicle_command`, and must not start any vehicle control stack.

## Data Sources

- FSOCO segmentation: cone masks in Supervisely bitmap format. All `seg_*_cone` classes are collapsed into class `0 obstacle`.
- RoadObstacle21 / RoadAnomaly21: pixel masks are converted into obstacle polygons. Ignore pixels remain ignored and are not trained as background.
- RUGD: optional large off-road semantic segmentation source. RGB semantic masks are pooled into binary obstacle polygons for hard obstacle classes such as rock, log, pole, container, fence, sign, vehicle, bicycle, picnic-table, building, and bridge. Person is deliberately excluded to avoid colliding with the existing person detector/ReID chain.
- Local car-camera review frames: only clear background frames are auto-added as empty-label negatives. Uncertain reflection, mask, and risk frames go into `review_queue` for manual confirmation.
- Manual reviewed local labels: expected under `D:\orchard_farmer_group1\reid\data\obstacle_seg_review\manual_yolo`.

References:

- FSOCO overview: https://fsoco.github.io/fsoco-dataset/overview/
- FSOCO download notes: https://fsoco.github.io/fsoco-dataset/download
- RoadAnomaly21/RoadObstacle21 HF mirror: https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21
- Ultralytics segmentation training: https://docs.ultralytics.com/tasks/segment/
- Ultralytics segmentation dataset format: https://docs.ultralytics.com/datasets/segment/
- RUGD dataset: https://rugd.vision/

## Dataset Build

Build or rebuild the YOLO segmentation dataset:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\scripts\prepare_obstacle_seg_yolo_dataset.py `
  --output-root D:\orchard_farmer_group1\reid\data\obstacle_seg_yolo\obstacle_binary_v1 `
  --clean
```

Required output:

- `D:\orchard_farmer_group1\reid\data\obstacle_seg_yolo\obstacle_binary_v1\data.yaml`
- `manifest_integrity_report.json`
- `source_split_report.json`
- `review_queue\review_manifest.csv`

The build must report `ok_for_training=true`. Blocking errors include missing files, invalid labels, class IDs other than `0`, train/val source leakage, image hash overlap, or missing positive labels in train/val.

## Large RUGD Build

RUGD is not downloaded by default because it is large. To download raw frames, annotations, extract them, and rebuild the combined dataset:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\prepare_obstacle_large_rugd_dataset_20260429.ps1 `
  -DownloadRugd `
  -Extract
```

If RUGD archives are already downloaded and extracted, rebuild only:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\prepare_obstacle_large_rugd_dataset_20260429.ps1 `
  -SkipDownload
```

RUGD conversion rules:

- Positive obstacle classes: `rock, log, pole, container, fence, sign, vehicle, bicycle, picnic-table, building, bridge`.
- Background/traversable classes such as dirt, sand, grass, asphalt, gravel, mulch, concrete, water, sky, bush, tree, and person are not positive obstacle masks.
- Empty labels are sampled per RUGD sequence to improve ground/background false-positive control.
- RUGD sequence groups must not cross train/val/test.

## Review Package

The review queue contains high-risk local frames where COCO segmentation was unstable. Review these before final training:

```text
D:\orchard_farmer_group1\reid\data\obstacle_seg_yolo\obstacle_binary_v1\review_queue
```

After review, place images and labels in:

```text
D:\orchard_farmer_group1\reid\data\obstacle_seg_review\manual_yolo
```

Accepted layouts:

- `images\train|val|test` and `labels\train|val|test`
- or flat `images` and `labels`

Use only class `0 obstacle`. Empty `.txt` files are valid negatives. Reflections and shadows should usually be empty labels unless there is a physical obstacle.

## Training Commands

Smoke only:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_obstacle_seg_yolo11n_20260429.ps1 `
  -Stage Smoke `
  -RebuildData
```

Bootstrap public/local-negative model:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_obstacle_seg_yolo11n_20260429.ps1 `
  -Stage Bootstrap
```

Prelabel the review queue after bootstrap:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\scripts\prelabel_obstacle_review_queue.py `
  --model D:\orchard_farmer_group1\reid\outputs\obstacle_seg\yolo11n_obstacle_binary_v1_bootstrap_20260429\weights\best.pt `
  --review-queue D:\orchard_farmer_group1\reid\data\obstacle_seg_yolo\obstacle_binary_v1\review_queue `
  --out-root D:\orchard_farmer_group1\reid\data\obstacle_seg_review\prelabel_candidates `
  --clean
```

These labels are not used automatically. Inspect/correct them first, then move reviewed images/labels into `manual_yolo`.

Final model after manual review labels are added:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_obstacle_seg_yolo11n_20260429.ps1 `
  -Stage Final `
  -RebuildData `
  -IncludeRugd
```

One-pass gated run:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_obstacle_seg_yolo11n_20260429.ps1 `
  -Stage All `
  -RebuildData
```

If no reviewed local labels exist, `-Stage All` stops after smoke/bootstrap by design. Do not bypass this for a deployment candidate. `-AllowFinalWithoutReviewedLocal` is only for research and is not recommended for the car.

## Parameters

Default training parameters:

- model: `D:\orchard_farmer_group1\yolo11n-seg.pt`
- task: segmentation
- class: binary `obstacle`
- imgsz: `640`
- batch: `24`
- workers: `4`
- device: `0`
- optimizer: `AdamW`
- lr0: `0.002` for bootstrap, `0.0015` for final
- lrf: `0.01`
- weight_decay: `0.0005`
- amp: enabled
- cache: disabled
- close_mosaic: `20` for final
- patience: `40` for final
- epochs: `40` for bootstrap, `160` for final

Reasoning: RTX 4060 Laptop 8GB should be kept stable. Larger batch can be tested later, but earlier Windows shared-memory failures in this project mean `workers=4` and no cache are safer defaults.

## Candidate Evaluation

Run after a candidate is trained:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\scripts\eval_obstacle_seg_candidate.py `
  --model D:\orchard_farmer_group1\reid\outputs\obstacle_seg\yolo11n_obstacle_binary_v1_final_20260429\weights\best.pt `
  --data D:\orchard_farmer_group1\reid\data\obstacle_seg_yolo\obstacle_binary_v1\data.yaml `
  --imgsz 640 `
  --conf 0.35 `
  --device 0
```

Then run runtime sidecar shadow-only:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_obstacle_candidate_shadow_test `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --imgsz 896 `
  --obstacle-sidecar seg-lowfreq `
  --obstacle-model D:\orchard_farmer_group1\reid\outputs\obstacle_seg\yolo11n_obstacle_binary_v1_final_20260429\weights\best.pt `
  --obstacle-imgsz 640 `
  --obstacle-every-n-frames 5
```

## Promotion Gate

A trained model is only a sidecar candidate if all of these pass:

- Dataset gate: `ok_for_training=true`.
- Mask metrics: validation mask mAP is meaningfully above COCO baseline.
- Local false positives: reflection/shadow/no-obstacle frames are not repeatedly detected as obstacles.
- Runtime: sidecar does not push main pipeline below 18 FPS and does not repeatedly auto-disable.
- Safety: no `/car_cmd_vel`, no vehicle command, no control chain.
- Main target: person target state and ReID behavior do not visibly regress.

No script in this recipe changes default runtime configs automatically.
