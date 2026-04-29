# Obstacle Segmentation Latency Feasibility Report

Created: 2026-04-28 21:34:57
Output dir: `D:\orchard_farmer_group1\reid\runtime\results\obstacle_sidecar_feasibility\20260428_213225`

## Conclusion

No candidate is promoted automatically. Keep the live target pipeline unchanged and use this report for manual inspection.

## Input Videos

- `D:\orchard_farmer_group1\reid\runtime\results\car_camera_recorded_20260428_195447\live_raw.mp4`: frames_used=30, size=640x480, source_fps=30.00
- `D:\orchard_farmer_group1\reid\runtime\results\car_camera_switch_guard_recorded_20260428\live_raw.mp4`: frames_used=15, size=640x480, source_fps=30.00

## Candidate Metrics

| candidate | model | task | imgsz | every_n | processed | p95 processed ms | amortized p95 ms/frame | risk frames | top classes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| detect_n_640 | yolo11n.pt | detect | 640 | 1 | 30 | 59.3 | 59.3 | 0 | -- |
| seg_n_640_e10 | yolo11n-seg.pt | seg | 640 | 10 | 3 | 360.1 | 36.0 | 0 | -- |
| detect_n_640 | yolo11n.pt | detect | 640 | 1 | 15 | 16.9 | 16.9 | 0 | -- |
| seg_n_640_e10 | yolo11n-seg.pt | seg | 640 | 10 | 2 | 62.2 | 6.2 | 0 | -- |

## Contact Sheet

`D:\orchard_farmer_group1\reid\runtime\results\obstacle_sidecar_feasibility\20260428_213225\obstacle_sidecar_contact_sheet.jpg`

## Safety Boundary

- This report does not modify YOLO/ReID/ByteTrack weights or training data.
- This report does not publish `/car_cmd_vel` and does not create vehicle commands.
- Sidecar promotion requires a separate shadow-only live test.
