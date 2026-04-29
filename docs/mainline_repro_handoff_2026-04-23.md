# Mainline Repro Handoff - 2026-04-23

## What changed in this pass

- Detector defaults now point at the current winner `orchard_person_v7_clean_dedup_industrial_ft35_8963` through `scripts/detector_mainline_common.py`.
- The previous detector baseline `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896` is kept only as `PREVIOUS_TRUSTED_BASELINE_*` for comparison and historical reproduction.
- Detector training scripts no longer silently train from an old baseline. `scripts/train_detector_mainline.py` requires an explicit `--model`; `scripts/train_industrial_sprint.py` is guarded as a historical reproduction script.
- `scripts/finalize_detector_predict_index.py` now reads the current detector run/model from `docs/current_detector_runtime_entry.json` instead of hard-coding a second candidate pointer.
- `scripts/audit_current_detector_assets.py` was added as a read-only asset audit for the current detector winner.
- ReID runtime configs were rewritten as standard JSON and clearly mark MARS x0.25 warm-up as both default runtime and recommended external baseline.
- `reid/runtime/run_case_offline.py` is now a minimal parameterized wrapper instead of a hard-coded case01 launcher.
- `reid/runtime/run_case_runtime_cli.py` accepts explicit `--video-path` and `--detector-json` overrides and reports missing inputs with clear errors.
- `reid/runtime/track_adapter.py` now states that current tracking is `motion_buffered_iou` / naive-IoU transition tracking, not ByteTrack or BoT-SORT.
- Runtime calibration provenance is now written into `run_summary.json`. If a case uses manual calibration from another source case, the summary must carry a warning.
- `reid/runtime/check_case_result_artifacts.py` now parses all JSONL rows and includes `target_candidate_log.jsonl`.
- `reid/runtime/audit_runtime_generalization.py` and `reid/runtime/audit_detection_overlap.py` were added as read-only reverse-audit tools. They do not prove global generalization; they expose where runtime still depends on defensive logic or detector overlap risk.
- ReID runtime/debug/case01 wrapper scripts no longer hard-code `D:\orchard_farmer_group1`; they derive repo root from the script path unless an explicit CLI path is supplied.
- Second-audit fix: `run_case_runtime_cli.py` now separates generic per-track crop quality from target-specific candidate quality. Target-specific quality/history must not be passed into `IdentityRegistry.track_quality_map`, because that suppresses non-target feature updates using the target anchor/history.
- Runtime detection inputs now support a conservative containment-duplicate sanitizer at the detector/runtime boundary. Raw detector JSON remains immutable evidence; sanitized data is runtime-side or optional sidecar output only.
- `reid_runtime_calibration.json` is explicitly marked as `profile_name=case01_manual`, `scope=case_specific`, and `not_global_default=true`. Cross-case use requires `--allow-cross-case-calibration` and must be treated as smoke/probe evidence only.

## Current detector default chain

Use the current detector pointer in:

```powershell
docs\current_detector_runtime_entry.json
docs\detector_handoff_entry.json
```

Current default detector:

```text
runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt
```

Read-only audit:

```powershell
.venv\Scripts\python.exe scripts\audit_current_detector_assets.py --project-root D:\orchard_farmer_group1
```

This confirms the required assets exist: `best.pt`, `last.pt`, `args.yaml`, `results.csv`, official val JSON, strict compare JSON, runtime entry JSON, handoff entry JSON, predict index JSON, and freeze manifest JSON.

Working baseline snapshot:

```text
handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963
```

The current detector runtime entry also records the working baseline snapshot fields:

```text
working_baseline_dir
working_baseline_model
working_baseline_snapshot_manifest
working_baseline_hashes_csv
```

Current snapshot audit:

```text
docs\detector_working_baseline_audit_2026-04-23.json
```

Use the sync/audit pair when detector pointer files change:

```powershell
.venv\Scripts\python.exe scripts\sync_detector_working_baseline.py --project-root D:\orchard_farmer_group1
.venv\Scripts\python.exe scripts\audit_current_detector_assets.py --project-root D:\orchard_farmer_group1 --include-working-baseline --out-json docs\detector_working_baseline_audit_2026-04-23.json
```

## Current ReID default chain

Default runtime config:

```text
reid\runtime\runtime_checkpoint_config.json
```

Recommended external-best config:

```text
reid\runtime\runtime_checkpoint_config.external_best.json
```

Both intentionally point to:

```text
reid\outputs\mars_imageized_warmup\model\model.pth.tar-6
model = osnet_x0_25
```

The orchard smoke checkpoint is not promoted to default. Current runtime tracking remains a transitional motion-buffered IoU layer, with ReID identity continuity handled above it by the identity registry.

## case01 replay

Preflight only:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_case_offline.py --project-root D:\orchard_farmer_group1 --case-dir reid\runtime\cases\case01_reentry_real --result-dir reid\runtime\results\case01_reentry_real --runtime-config reid\runtime\runtime_checkpoint_config.json --check-only
```

Run the case:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_case_offline.py --project-root D:\orchard_farmer_group1 --case-dir reid\runtime\cases\case01_reentry_real --result-dir reid\runtime\results\case01_reentry_real --runtime-config reid\runtime\runtime_checkpoint_config.json
```

Current official rerun target for this handoff:

```text
reid\runtime\results\case01_reentry_real_official_20260423_mainline
```

Reverse-audit rerun with calibration provenance:

```text
reid\runtime\results\case01_reentry_real_official_20260423_reverse_audit
```

Key files in the official rerun directory:

```text
run_summary.json
target_state.jsonl
identity_tracks.jsonl
reid_events.jsonl
score_log.jsonl
tracks.jsonl
latest_target_state.json
artifact_check.json
runtime_regression.json
```

Strict artifact check:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\check_case_result_artifacts.py --result-dir reid\runtime\results\case01_reentry_real_official_20260423_mainline --out-json reid\runtime\results\case01_reentry_real_official_20260423_mainline\artifact_check.json
```

Runtime invariant audit:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\audit_runtime_generalization.py --result-dir reid\runtime\results\case01_reentry_real_official_20260423_mainline --out-json reid\runtime\results\case01_reentry_real_official_20260423_mainline\runtime_generalization_audit.json
```

Second-audit official rerun:

```text
reid\runtime\results\case01_reentry_real_official_20260423_second_audit
```

This rerun includes:

```text
track_quality_log.jsonl
detection_sanitizer_events.jsonl
```

These files are required by `check_case_result_artifacts.py`.

Detector overlap audit across available detection JSONs:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\audit_detection_overlap.py --detection-json docs\video_detection_json\case01_reentry_real_yolo.json --detection-json docs\video_detection_json\round2_orchard_video.json --detection-json docs\video_detection_json\round2_car_video.json --out-json docs\detection_overlap_audit_2026-04-23.json
```

Second-audit overlap output:

```text
docs\detection_overlap_audit_2026-04-23_second_audit.json
```

This report includes containment-like pair counts, score-gap suppression candidates, and simulated sanitized detection counts. It is detector/crop upstream evidence, not an identity correctness label.

Cross-case identity smoke probe:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_crosscase_identity_probe.py --out-root reid\runtime\results\crosscase_probe_20260423_second_audit --allow-cross-case-calibration
```

The round2 probes auto-select the highest-confidence person box and set `not_ground_truth=true`. They validate runtime stability and quality-log behavior only; they do not prove the chosen target is the intended human identity.

Threshold robustness smoke:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\audit_threshold_robustness.py --out-root reid\runtime\results\threshold_robustness_20260423_second_audit --include-round2-probes --allow-cross-case-calibration
```

This perturbs nearby hold/rebind/sanitizer thresholds to detect brittleness. It must not be used as a search loop to choose a best threshold.

Optional explicit overrides:

```powershell
--video-path C:\Users\ASUS\Desktop\test_video.mp4
--detector-json D:\orchard_farmer_group1\docs\video_detection_json\case01_reentry_real_yolo.json
```

## Deliberately not changed

- No detector retraining.
- No new detector branch.
- No ByteTrack, BoT-SORT, or StrongSORT integration.
- No ONNX Runtime, TensorRT, or deep deployment claim.
- No face/owner path promotion back into the mainline.
- No claim that vehicle-side bridge or safety-layer integration is complete.

`latest_target_state.json` is a PC-side handoff state file, not proof that vehicle-side bridge/control integration is complete.

Targeted bridge scan did not find concrete files named `pc_status_bridge.py`, `face_follow_controller.py`, `drive_arbiter.py`, `car_sender.py`, or `fallback_local_manager.py` in the current working tree outside ignored runtime/cache areas. Do not present bridge/control integration as completed.

## Remaining work

- Run the detector asset audit after any detector pointer update.
- Keep case-specific expected files separate from runtime logic.
- Batch-audit additional video detection JSON files for merged-person boxes before deciding whether the detector or tracker layer needs a larger change.
- Only promote an orchard ReID checkpoint after reviewed real identity data and case regression beat the MARS x0.25 runtime baseline.
- Current `reid_runtime_calibration.json` is a manual calibration sourced from `case01_reentry_real`; do not treat it as a proven global calibration until cross-video calibration and threshold robustness checks exist.
- `target_bbox_quality` and merged-box refinement remain defensive fallbacks for detector/crop contamination. They are not a detector-side fix.
- `target_candidate_log.jsonl` is target-specific. `track_quality_log.jsonl` is generic per-track crop quality and is the only quality scope allowed to gate `IdentityRegistry` feature updates.
- `latest_target_state.json` is a PC-side handoff state file, not proof that vehicle-side bridge/control integration is complete.
- `reid\runtime\run_case01_variant_suite.py` is now a non-destructive historical variant runner. It no longer rewrites `runtime_checkpoint_config.json` or moves the default result directory.
