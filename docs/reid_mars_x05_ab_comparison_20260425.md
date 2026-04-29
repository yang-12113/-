# ReID MARS x0.5 A/B Comparison

This comparison does not train. It only swaps the runtime ReID checkpoint/config while keeping the same detector JSON, ByteTrack tracks, and case binding.

## mp4_detector_test

| Metric | Baseline x0.25 | Candidate x0.5 | Delta |
|---|---:|---:|---:|
| visible | `245` | `246` | `1` |
| uncertain | `194` | `193` | `-1` |
| lost | `3` | `3` | `0` |
| prediction | `197` | `196` | `-1` |
| unique_identities | `8` | `6` | `-2` |
| mean_event_top1_score | `0.9768619958277813` | `0.98105056953791` | `0.004188573710128707` |

- baseline result: `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- candidate result: `D:\orchard_farmer_group1\reid\runtime\results\ab_mars_x05_mp4_detector_test_20260425`
- candidate render: `D:\orchard_farmer_group1\reid\runtime\results\ab_mars_x05_mp4_detector_test_20260425\ab_mars_x05_mp4_detector_test_overlay.mp4`
- candidate audit_ok: `True`, target_identity_constant: `True`

## black_female_a1dd599e

| Metric | Baseline x0.25 | Candidate x0.5 | Delta |
|---|---:|---:|---:|
| visible | `324` | `167` | `-157` |
| uncertain | `139` | `298` | `159` |
| lost | `35` | `33` | `-2` |
| prediction | `144` | `301` | `157` |
| unique_identities | `9` | `8` | `-1` |
| mean_event_top1_score | `0.9651385231857841` | `0.9838172090587332` | `0.018678685872949075` |

- baseline result: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`
- candidate result: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_mars_x05_a1dd599e6852fca89e0102959620048d_black_female_20260425`
- candidate render: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_mars_x05_a1dd599e6852fca89e0102959620048d_black_female_20260425\ab_mars_x05_black_female_overlay.mp4`
- candidate audit_ok: `True`, target_identity_constant: `True`

## Decision

Do not promote MARS x0.5 to default. It is close on mp4_detector_test but regresses badly on the black-female video, especially visible frames.