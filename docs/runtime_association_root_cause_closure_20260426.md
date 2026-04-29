# Runtime Association Root Cause Closure - 2026-04-26

## 1. Conclusion

This round fixed a runtime decision-layer failure, not a YOLO or ByteTrack failure.

The root problem was a feedback loop:

1. Low-trust `motion+occlusion_hint(track=...)` predictions could update the next-frame association reference.
2. Candidate scoring could let spatial proximity compensate for only medium ReID appearance after long occlusion.
3. Target reentry immediately became feature-bank/anchor-eligible unless other suspicious gates caught it.
4. Identity appearance scoring used max over seed/EMA/recent-bank, so a polluted recent bank could dominate unless separated in logs and checks.

The fix keeps prediction boxes for rendering, but prevents untrusted prediction/candidate hints from dragging association or refreshing identity memory.

## 2. Files Changed

### `reid/runtime/run_case_runtime_cli.py`

Evidence lines after patch:

- `association_reference_bbox_xyxy` and `association_reference_bbox()` are defined around lines 270-277.
- Long-occlusion hint rejection emits `TARGET_PREDICTION_HINT_REJECTED_LOW_APPEARANCE` around line 429.
- `_occlusion_hint_prediction()` now returns structured trust fields, including `allow_reference_update`, around line 512.
- Prediction reference update is gated around lines 581-604.
- Main association now reads `motion_predictor.association_reference_bbox(...)` around line 1208.
- Reentry probation state and events are around lines 1168-1170 and 1364-1511.

Changes:

- Split render prediction from association reference.
- Allow prediction boxes to remain visible, but only trusted appearance-led hints can update association reference.
- Added event evidence:
  - `TARGET_ASSOC_REFERENCE_NOT_UPDATED_UNTRUSTED_HINT`
  - `TARGET_PREDICTION_HINT_REJECTED_LOW_APPEARANCE`
  - `TARGET_REENTRY_REJECTED_APPEARANCE_MARGIN`
  - `TARGET_REENTRY_PROBATION_STARTED`
  - `TARGET_REENTRY_PROBATION_CONFIRMED`
  - `TARGET_REENTRY_PROBATION_REJECTED`
  - `TARGET_FEATURE_UPDATE_SUPPRESSED_PROBATION`

### `reid/runtime/identity_manager.py`

Evidence lines after patch:

- `spatial_reentry_appearance_thresh` default is now `0.80` around lines 61-62.
- `appearance_reentry_appearance_thresh` default is now `0.80` around lines 83-84.
- Spatial-led, appearance-led, and strong partial reentry gates are around lines 225-271.

Changes:

- Long-occlusion reentry now requires stronger appearance support.
- Spatial continuity can no longer dominate a medium-appearance candidate.
- Partial/edge body reentry is still possible, but only when appearance is strong; probation suppresses memory updates until confirmed.

### `reid/runtime/identity_registry.py`

Evidence lines after patch:

- `score_components` are logged around lines 116-141 and 199-242.
- Recent-bank-only rejection event is around lines 199-214.
- `_appearance_score_components()` is around lines 379-381.

Changes:

- Appearance score is decomposed into `seed_score`, `ema_score`, `recent_bank_score`, and `max_score`.
- Long-lost reactivation cannot rely only on recent bank when seed/EMA support is too weak.
- Events now expose whether a candidate is supported by stable identity memory or only by recent-bank similarity.

## 3. Why This Is The Root Cause

### Frame 250+ prediction drift

Before this fix, the old bridge result used `motion+occlusion_hint(track=2)` and `motion+occlusion_hint(track=5)` as prediction source for long windows:

- Old white result: `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- Around frames 306/314/320/327/377, the old result repeatedly used wrong or ambiguous candidate hints as prediction sources.

After this fix:

- MARS v3 frame 314: `BOUND_UNCERTAIN`, `prediction_source=motion_history`.
- MARS v3 frame 320: `BOUND_UNCERTAIN`, `prediction_source=motion_history`.
- Public3 v3 frame 314: `BOUND_UNCERTAIN`, `prediction_source=motion_history`.
- Public3 v3 frame 320: `BOUND_UNCERTAIN`, `prediction_source=motion_history`.

This shows the wrong candidate no longer controls target association reference.

### Frame 320 false visible risk

Public3 v2 still falsely accepted `track=5` at frame 314:

- `appearance_score=0.760`
- `appearance_margin=0.118`
- `spatial_score=0.778`
- `effective_score=0.783`

That candidate was not strong enough for long-occlusion identity reentry. Raising both spatial-led and appearance-led reentry appearance thresholds to `0.80` blocked it in v3.

### Feature-bank pollution risk

Reentry now enters a probation window. During probation:

- target state can be output for visibility,
- target anchor / gallery / feature bank update is suppressed,
- suspicious or unstable reentry can be rejected before memory pollution.

This is intentionally not a frame-specific fix. It applies to all long-occlusion reentries.

## 4. Regression Results

### White male video: MARS x0.25 reference-guard v3

Result dir:

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_mars_reference_guard_v3`

Final video:

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_mars_reference_guard_v3\mars_reference_guard_v3_overlay.mp4`

Metrics:

| Metric | Value |
|---|---:|
| frames | 442 |
| visible | 206 |
| uncertain | 228 |
| lost | 8 |
| target_identity_id | constant `1` |
| duplicate identity/track | 0 |
| render artifact | ok |
| strict audit | ok |

Key-window evidence:

| frame | state | track | prediction source | note |
|---:|---|---:|---|---|
| 250 | `BOUND_UNCERTAIN` | 4 | `motion_history` | no wrong candidate hint update |
| 314 | `BOUND_UNCERTAIN` | null | `motion_history` | wrong `track=5` blocked |
| 320 | `BOUND_UNCERTAIN` | null | `motion_history` | ambiguous overlap not visible |
| 422 | `BOUND_VISIBLE` | 6 | null | target relock |

Diagnostics:

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_mars_reference_guard_v3\diagnostics\frames238_330`

### Black female video: MARS x0.25 reference-guard v3

Result dir:

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_mars_reference_guard_v3`

Final video:

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_mars_reference_guard_v3\black_female_mars_reference_guard_v3_overlay.mp4`

Metrics:

| Metric | Value |
|---|---:|
| frames | 498 |
| visible | 292 |
| uncertain | 145 |
| lost | 61 |
| target_identity_id | constant `1` |
| duplicate identity/track | 0 |
| render artifact | ok |
| strict audit | ok |

Key-window evidence:

| frame | state | track | prediction source | note |
|---:|---|---:|---|---|
| 214 | `BOUND_VISIBLE` | 5 | null | partial/edge reentry allowed by strong appearance |
| 320 | `BOUND_UNCERTAIN` | null | `motion_history` | wrong hint rejected |
| 333 | `BOUND_VISIBLE` | 8 | null | appearance-led reentry confirmed |
| 441 | `BOUND_VISIBLE` | 9 | null | final relock |

Diagnostics:

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_mars_reference_guard_v3\diagnostics\frames300_340`

### Public3 model: reference-guard v3

Result dir:

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_public3_reference_guard_v3`

Final video:

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_public3_reference_guard_v3\public3_reference_guard_v3_overlay.mp4`

Metrics:

| Metric | Value |
|---|---:|
| frames | 442 |
| visible | 284 |
| uncertain | 158 |
| lost | 0 |
| target_identity_id | constant `1` |
| duplicate identity/track | 0 |
| strict audit | ok |

Important evidence:

- v2 falsely accepted `track=5` at frame 314.
- v3 blocks frame 314 and frame 320 as `BOUND_UNCERTAIN`.
- Public3 still should not replace MARS by default, because it needed stricter runtime guards to avoid white-male false reentry and has not proven multi-video stability.

## 5. Commands Run

Syntax:

```powershell
.venv_reid\Scripts\python.exe -m py_compile reid\runtime\run_case_runtime_cli.py reid\runtime\identity_registry.py reid\runtime\identity_manager.py
```

MARS white runtime:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir reid\runtime\cases\mp4_detector_test_case --result-dir reid\runtime\results\mp4_detector_test_reid_mars_reference_guard_v3 --detector-json docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --runtime-config reid\runtime\runtime_checkpoint_config.json --tracks-jsonl reid\runtime\debug\bytetrack_tracks_runtime_bridge_20260424\tracks_bytetrack.jsonl --allow-cross-case-calibration --disable-detection-sanitizer
```

Black female runtime:

```powershell
$Video = (Get-Item 'D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4').FullName
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir reid\runtime\results\white_clothes_dataset_20260424\cases\a1dd599e6852fca89e0102959620048d_black_female_target_case --result-dir reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_mars_reference_guard_v3 --detector-json docs\delivery\white_clothes_dataset_20260424\a1dd599e6852fca89e0102959620048d\video_detection.json --video-path $Video --runtime-config reid\runtime\runtime_checkpoint_config.json --tracks-jsonl reid\runtime\results\white_clothes_dataset_20260424\bytetrack_tracks\a1dd599e6852fca89e0102959620048d\tracks_bytetrack.jsonl --allow-cross-case-calibration --disable-detection-sanitizer
```

Public3 white runtime:

```powershell
.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir reid\runtime\cases\mp4_detector_test_case --result-dir reid\runtime\results\mp4_detector_test_reid_public3_reference_guard_v3 --detector-json docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --runtime-config reid\runtime\runtime_checkpoint_config.public3_maxperf_20260425.json --tracks-jsonl reid\runtime\debug\bytetrack_tracks_runtime_bridge_20260424\tracks_bytetrack.jsonl --allow-cross-case-calibration --disable-detection-sanitizer
```

## 6. Residual Risks

- MARS white v3 is safer but more conservative: visible frames dropped from the old bridge result's 245 to 206. This is not a final quality ceiling; it means the previous result was partly using risky hints.
- Black female v3 keeps target reentry and final lock, but lost frames increased under stricter gating. It needs visual inspection before making this branch default.
- Public3 still cannot be promoted as default. It improves some cases but is not consistently safer than MARS.
- Detector crop risks remain dataset-level issues; runtime can suppress memory pollution, but upstream merged/edge boxes still reduce ReID evidence quality.

## 7. Literature / Official References

- Ultralytics tracking documents ByteTrack/BoT-SORT tracker choices and parameters including `track_high_thresh`, `track_low_thresh`, `track_buffer`, `match_thresh`, and ReID support: https://docs.ultralytics.com/modes/track/
- Ultralytics BYTETracker API reference: https://docs.ultralytics.com/reference/trackers/byte_tracker/
- ByteTrack shows why low-score detections matter for occlusion and fragmentation, but it is still MOT association, not long-term specified-person identity: https://arxiv.org/abs/2110.06864
- BoT-SORT combines motion, appearance, camera-motion compensation, and improved Kalman state; it is a useful A/B baseline but not a replacement for target identity logic: https://arxiv.org/abs/2206.14651
- OSNet uses 512-D feature vectors and standard ReID training on Market/Duke/MSMT-style identity labels: https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.pdf

