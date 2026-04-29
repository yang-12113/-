# Obstacle Sidecar Shadow Usage

Date: 2026-04-28

This feature keeps the existing person following perception chain unchanged by default. The obstacle sidecar is optional, shadow-only, and must not be treated as a vehicle-control safety certification.

## What It Does

- Adds offline profiling for candidate obstacle detection/segmentation models.
- Adds optional live `obstacle_state_live.jsonl` output when explicitly enabled.
- Adds overlay-only obstacle/risk visualization.
- Keeps `control_action=NO_CONTROL_SHADOW_ONLY`.
- Does not publish `/car_cmd_vel`.
- Does not send `vehicle_command`.

## One-Command Feasibility Profiling

Run this first. It uses recent `live_raw.mp4` files when available and copies the Markdown report to the desktop.

```powershell
D:\orchard_farmer_group1\scripts\run_obstacle_sidecar_feasibility.ps1
```

The report is written to:

```text
D:\orchard_farmer_group1\docs\obstacle_segmentation_latency_feasibility_YYYYMMDD.md
C:\Users\ASUS\Desktop\obstacle_segmentation_latency_feasibility_YYYYMMDD.md
```

## Live Shadow-Only Commands

Baseline unchanged:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_camera_h264_obstacle_baseline `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --imgsz 896
```

Detect sidecar, still shadow-only:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_camera_h264_obstacle_detect `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --imgsz 896 `
  --obstacle-sidecar detect `
  --obstacle-model auto `
  --obstacle-imgsz 640
```

Low-frequency segmentation sidecar, still shadow-only:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_camera_h264_obstacle_seg_lowfreq `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --imgsz 896 `
  --obstacle-sidecar seg-lowfreq `
  --obstacle-model auto `
  --obstacle-imgsz 640 `
  --obstacle-every-n-frames 5 `
  --obstacle-roi-y-start-ratio 0.32 `
  --obstacle-min-mask-confidence 0.35 `
  --obstacle-min-box-height-ratio 0.10 `
  --obstacle-max-flat-box-aspect-ratio 3.5 `
  --obstacle-keep-last-positive-frames 10
```

Mask-only recorded segmentation run for review:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\car_obstacle_seg_recorded_20260429 `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --write-video `
  --write-raw-video `
  --max-frames 900 `
  --imgsz 896 `
  --obstacle-sidecar seg-lowfreq `
  --obstacle-model D:\orchard_farmer_group1\yolo11n-seg.pt `
  --obstacle-imgsz 640 `
  --obstacle-every-n-frames 5 `
  --obstacle-roi-y-start-ratio 0.32 `
  --obstacle-min-mask-confidence 0.35 `
  --obstacle-min-box-height-ratio 0.10 `
  --obstacle-max-flat-box-aspect-ratio 3.5 `
  --obstacle-keep-last-positive-frames 10
```

The default segmentation overlay is mask-only. It does not draw obstacle detection boxes unless `--obstacle-show-bboxes` is explicitly added.

After recording, extract review frames automatically:

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\scripts\extract_obstacle_review_frames.py `
  --run-dir D:\orchard_farmer_group1\reid\runtime\results\car_obstacle_seg_recorded_20260429 `
  --max-frames 120
```

The extractor writes `summary.json`, `manifest.json`, `manifest.csv`, and review images when `live_raw.mp4` or `live_overlay.mp4` is present.

## Pass/Fail Guidance

Treat the sidecar as a failure for live use if any of these happen:

- Average FPS drops below 18.
- Target following state visibly regresses versus `--obstacle-sidecar none`.
- `obstacle_state_live.jsonl` repeatedly reports `auto_disabled_reason`.
- Obstacle overlay hides or confuses the target overlay.
- Any control process or `/car_cmd_vel` publisher appears.

## Current Limitations

- COCO-pretrained YOLO11 models are only a feasibility proxy.
- They will not reliably identify orchard-specific hazards such as thin branches, holes, irrigation pipes, or false obstacles without project-specific data.
- A production obstacle model should be trained after data audit and labeling.

