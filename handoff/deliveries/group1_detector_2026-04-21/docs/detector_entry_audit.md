# detector entry audit

- scripts/detector_mainline_common.py: **old-baseline** (contains CURRENT_MAINLINE_MODEL; contains CURRENT_MAINLINE_RUN; contains CURRENT_BASE_MODEL)
- scripts/freeze_from_official_val.py: **unrelated** (contains CURRENT_MAINLINE_RUN)
- scripts/bucket_orchard_frames_dense.py: **unrelated** (contains CURRENT_MAINLINE_MODEL)
- scripts/export_video_detection_json.py: **current-candidate**
- scripts/run_official_val.py: **unrelated**
- scripts/run_val_dump.py: **unrelated**
- scripts/train_industrial_sprint.py: **old-baseline**
- scripts/train_detector_mainline.py: **old-baseline** (contains CURRENT_BASE_MODEL)

## conclusion
- 后续 detector 收口动作一律显式传 latest model 绝对路径。
- 不依赖 CURRENT_MAINLINE_MODEL。
