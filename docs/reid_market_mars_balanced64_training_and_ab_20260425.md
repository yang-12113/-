# Market+MARS Balanced64 ReID Training and A/B Report

## Training

- checkpoint: `D:\orchard_farmer_group1\reid\outputs\market_mars_balanced64_osnet_x025\model\model.pth.tar-6`
- log: `D:\orchard_farmer_group1\reid\outputs\logs\market_mars_balanced64_osnet_x025_train_20260425.log`
- manifest: `D:\orchard_farmer_group1\reid\data\external_warmup\market_mars_balanced64`
- rows: train `48825`, val `20732`; ids: train `1313`, val `814`
- final eval from train log: Rank-1 `0.823`, mAP `0.617`, Rank-10 `0.948`
- note: OSNet x0.25 trained from ImageNet-pretrained torchreid weights on combined public Market-1501 + MARS manifest; not orchard fine-tune.

## Phase A Sanity

| Dataset | Rank-1 | mAP | Embedding dim | Norm mean |
|---|---:|---:|---:|---:|
| Market-1501 sampled query/gallery | `0.9062` | `0.8687` | `512` | `1.000000` |
| MARS sampled bbox_test | `0.9545` | `0.9548` | `512` | `1.000000` |

## Orchard Crop Similarity

| Result dir | Same mean | Diff mean | Gap |
|---|---:|---:|---:|
| `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1` | `0.7843` | `0.6546` | `0.1296` |
| `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5` | `0.7583` | `0.5575` | `0.2008` |

## Runtime A/B

### mp4_detector_test

| Metric | Baseline default MARS x0.25 | Candidate Market+MARS | Delta |
|---|---:|---:|---:|
| visible | `245` | `347` | `102` |
| uncertain | `194` | `95` | `-99` |
| lost | `3` | `0` | `-3` |
| prediction | `197` | `95` | `-102` |
| unique_identities | `8` | `6` | `-2` |
| mean_event_top1_score | `0.9768619958277813` | `0.9573865048463606` | `-0.019475490981420762` |
| target_bbox_refined_events | `25` | `35` | `10` |

- candidate audit_ok: `True`, strict_failures: `[]`
- target_identity_constant: `True`, duplicate_identity_frames: `0`, duplicate_track_frames: `0`
- candidate render: `D:\orchard_farmer_group1\reid\runtime\results\ab_market_mars_balanced64_mp4_detector_test_20260425\ab_market_mars_balanced64_mp4_detector_test_overlay.mp4`

### black_female_a1dd599e

| Metric | Baseline default MARS x0.25 | Candidate Market+MARS | Delta |
|---|---:|---:|---:|
| visible | `324` | `330` | `6` |
| uncertain | `139` | `112` | `-27` |
| lost | `35` | `56` | `21` |
| prediction | `144` | `138` | `-6` |
| unique_identities | `9` | `7` | `-2` |
| mean_event_top1_score | `0.9651385231857841` | `0.9567650565290452` | `-0.008373466656738882` |
| target_bbox_refined_events | `50` | `45` | `-5` |

- candidate audit_ok: `False`, strict_failures: `['TARGET_BBOX_REFINED count 45 exceeds 40']`
- target_identity_constant: `True`, duplicate_identity_frames: `0`, duplicate_track_frames: `0`
- candidate render: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_market_mars_balanced64_a1dd599e6852fca89e0102959620048d_black_female_20260425\ab_market_mars_balanced64_black_female_overlay.mp4`

## Decision

Do not promote to default yet. The candidate improves test_video numeric visibility, but black-female strict audit fails and lost frames increase from 35 to 56. Keep it as candidate for manual video review and further ReID data work.
