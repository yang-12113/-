# ReID Training Video-Aware Large Recipe - 2026-04-26

## 1. Current Decision

Do not replace the default MARS x0.25 runtime checkpoint with the current Public3 model.

Reason:

- Public3 helps the black female case, but is still unstable on the white male case.
- Runtime reference-guard v3 can block some Public3 false reentry, but a model that requires stricter guards to avoid obvious wrong target binding is not yet a safer default.
- The root issue is not simply epoch count. The Public3 balanced64 recipe reduced per-identity temporal variation, which is exactly what this project needs for occlusion and reentry.

Default remains:

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`

MARS checkpoint:

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

## 2. Data Volume Comparison

Measured from local manifests/reports.

| Dataset / model | train rows | train IDs | min per ID | median per ID | mean per ID | max per ID | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---|
| MARS x0.25 warm-up | 478,772 | 562 | 37 | 598.5 | 851.9 | 22,641 | fewer IDs but strong video temporal coverage |
| Public3 balanced64 | 78,978 | 2,354 | 2 | 26.0 | 33.6 | 64 | more IDs but much less per-ID time/pose/occlusion variation |

Public3 training log:

`D:\orchard_farmer_group1\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_train.log`

Final public validation:

| Metric | Value |
|---|---:|
| mAP | 37.4% |
| Rank-1 | 55.6% |
| Rank-10 | 77.9% |

This is not enough to promote the model. Public validation did not collapse, but orchard runtime A/B showed unstable target identity behavior.

## 3. Underfitting / Overfitting Diagnosis

The current Public3 result is best described as domain and temporal-coverage mismatch, not a simple single-axis overfit/underfit failure.

Evidence:

- Public3 train accuracy reached high values in later training, so it is not merely undertrained.
- Public3 public validation is moderate, not collapsed.
- Public3 black female result is strong, while white male remains wrong-prone. This means the model has learned useful identity features, but not robustly enough across orchard clothing, scale, edge crops, and long occlusion.
- Balanced64 caps each identity too aggressively. It increases ID diversity but removes much of MARS's same-person temporal sequence variation.

What would indicate underfitting:

- Training accuracy remains low.
- Triplet and classification losses stop improving early.
- Public validation rank/mAP remains low across multiple longer schedules.

What would indicate overfitting:

- Training accuracy/loss becomes excellent, while public validation degrades.
- Orchard A/B gets worse despite public validation improvement.
- The model produces overconfident wrong matches on visually similar clothing.

Current Public3 is closer to the third case: overconfident or unstable cross-domain identity matches caused by insufficient video-domain variation and target-scene mismatch.

## 4. Next Training Recipe: S1 MARS-Heavy x0.25

Goal:

Preserve MARS video-domain temporal variation while adding Market/MSMT appearance diversity.

Model:

`osnet_x0_25`

Initialization:

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

Data design:

- MARS per-ID cap: 384 or 512.
- Market/MSMT per-ID cap: 64 or 96.
- Keep real identity labels only.
- Do not use filename, detection box, image stem, same-frame grouping, or pseudo identity as person ID.
- Keep a validation split that has cross-camera or cross-segment identity separation.

Training parameters:

| Parameter | Recommended value |
|---|---|
| model | `osnet_x0_25` |
| init checkpoint | MARS x0.25 warm-up |
| epochs | 40-50 |
| lr | `1e-4` or `1.5e-4` |
| weight decay | `5e-4` |
| train batch | 96 first, 64 if OOM |
| test batch | 384 first, 256 if OOM |
| num instances | 4 or 8 |
| losses | softmax + triplet |
| augmentation | random flip + random erasing |
| eval interval | every 5 epochs |
| checkpoint selection | not public mAP only; must pass orchard A/B |

Expected runtime:

- cap384: about 4-7 hours on RTX 4060 Laptop 8GB.
- cap512: about 6-10 hours on RTX 4060 Laptop 8GB.

Acceptance gate:

- Must beat MARS x0.25 on white male and black female runtime A/B.
- Must not increase wrong visible locks in frame 238-330 or 300-340 windows.
- Must keep `target_identity_id` constant and duplicate identity/track at 0.
- Must pass strict runtime audit.
- Must not reduce realtime FPS below the target shadow-pipeline requirement.

## 5. S2 Capacity Probe: OSNet x0.5

Only run this after S1 beats MARS x0.25 on runtime A/B.

Goal:

Check whether extra capacity improves orchard reentry without breaking realtime feasibility.

Parameters:

| Parameter | Recommended value |
|---|---|
| model | `osnet_x0_5` |
| epochs | 40 |
| lr | `1e-4` |
| train batch | 48 or 64 |
| test batch | 192 or 256 |
| init | best S1-compatible checkpoint if architecture-compatible, otherwise ImageNet/official initialization |

Acceptance gate:

- Must beat x0.25 S1 and MARS on orchard A/B.
- Must meet realtime latency/FPS limits.
- If not realtime-safe, keep as offline teacher only.

## 6. S3 Large Offline Teacher

Do not use this as vehicle runtime default without a separate latency gate.

Purpose:

- Offline feature teacher.
- Dataset cleanup.
- Similarity mining.
- Distillation target for x0.25/x0.5.

Possible directions:

- OSNet x1.0.
- Stronger modern ReID backbone if licensing and runtime allow it.

Risk:

Larger models can improve public validation while making the vehicle pipeline slower and more brittle.

## 7. Validation Protocol

Every new checkpoint must be evaluated in this order:

1. Embedding sanity:
   - dim = 512 for x0.25 OSNet runtime.
   - norm approximately 1.0.
   - checkpoint loaded with expected keys.

2. Public validation:
   - mAP / Rank-1 / Rank-10.
   - No collapse compared with previous baseline.

3. Orchard runtime A/B:
   - `C:\Users\ASUS\Desktop\test_video.mp4`
   - `D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4`
   - additional videos in `D:\数据测试集` when target binding is available.

4. Required runtime outputs:
   - `target_state.jsonl`
   - `identity_tracks.jsonl`
   - `reid_events.jsonl`
   - `target_candidate_log.jsonl`
   - `track_quality_log.jsonl`
   - `runtime_generalization_audit.json`
   - overlay video

5. Promotion rule:
   - No automatic default replacement.
   - A new checkpoint can become default only if it beats MARS on multiple videos and does not regress target reentry, wrong visible locks, or realtime latency.

## 8. Why More Training Alone Is Not Enough

Adding epochs to the current balanced64 recipe is unlikely to solve the white male failure.

Reason:

- The recipe already trained enough to learn public identities.
- The failure appears in long-occlusion orchard runtime behavior.
- The missing ingredient is per-identity video diversity and orchard-like crop robustness, not simply total optimizer steps.

The next useful training run should change the data recipe first, then tune epochs.

## 9. Literature / Official References

- OSNet reports 512-D features and standard ReID identity classification/triplet-style training with 256x128 images and ReID benchmarks including Market, Duke, and MSMT17: https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhou_Omni-Scale_Feature_Learning_for_Person_Re-Identification_ICCV_2019_paper.pdf
- ByteTrack shows low-score detections help recover occluded objects and reduce fragmented trajectories, but it is still MOT association rather than long-term specified identity: https://arxiv.org/abs/2110.06864
- BoT-SORT combines motion, appearance, camera-motion compensation, and improved Kalman state; it is a tracker A/B candidate, not a complete replacement for target identity memory: https://arxiv.org/abs/2206.14651
- Ultralytics documents tracker parameters and ReID options for ByteTrack/BoT-SORT: https://docs.ultralytics.com/modes/track/

## 10. Next Action

Do not rerun Public3 balanced64 with only more epochs.

Recommended next work:

1. Build a MARS-heavy manifest with cap384 or cap512.
2. Dry-run data QA and class/camera distribution.
3. Train S1 x0.25.
4. Run orchard A/B against MARS v3 and Public3 v3.
5. Promote only if it improves both white male and black female without runtime regressions.

