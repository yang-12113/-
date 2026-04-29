# Orchard Farmer Group 1

PC-side perception stack for orchard target-following experiments.

Current pipeline:

```text
camera frame
-> YOLO person detector
-> ByteTrack short-term tracking
-> ReID target identity continuity
-> occlusion / out-of-frame prediction
-> target_state
-> overlay / logs
-> shadow-only vehicle status bridge
```

The repository contains source code, runtime schemas, safety bridge logic, training scripts, test scripts, and project documentation. Large datasets, training outputs, videos, temporary logs, and generated runtime results are intentionally excluded from Git.

## Safety Boundary

Current vehicle integration is shadow-only unless a later safety plan explicitly changes it.

- Do not treat `active=true` as permission to move.
- Do not publish `/car_cmd_vel` from this repo during shadow-only validation.
- Do not start full follow stacks from this repo as part of perception tests.
- `vehicle_command` must remain `null` in shadow bridge packets.
- `control_action` must remain `NO_CONTROL_SHADOW_ONLY`.

## Included Runtime Assets

The default runtime model assets are tracked with Git LFS:

- YOLO person detector: `runs/orchard_person_v7_clean_dedup_industrial_ft35_8963/weights/best.pt`
- ReID checkpoint: `reid/outputs/mars_imageized_warmup/model/model.pth.tar-6`
- Lightweight Ultralytics base models used by sidecar/profiling: `yolo11n.pt`, `yolo11n-seg.pt`

See `docs/runtime_model_assets.md` for hashes and expected paths.

## Important Entrypoints

- PC live target pipeline: `reid/runtime/run_live_camera_target_state_pipeline.py`
- Shadow-only bridge: `reid/runtime/run_live_target_state_shadow_bridge.py`
- Car-compatible packet builder: `reid/runtime/car_shadow_packet_builder.py`
- Obstacle sidecar: `reid/runtime/obstacle_sidecar.py`
- Obstacle segmentation training recipe: `docs/obstacle_seg_training_recipe_20260429.md`

## Local Data Policy

These directories are intentionally ignored:

- `.venv/`, `.venv_reid/`
- `reid/external_data/`
- `reid/data/`
- `reid/outputs/`
- `reid/runtime/results/`
- `runs_archive/`, `_cleanup_archive_*/`
- large video/archive files

Regenerate or restore local datasets and outputs from the documented scripts instead of committing them directly.

