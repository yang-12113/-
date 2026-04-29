# Orchard ReID Fine-tune Round1 Result

## Decision

**Do not promote this fine-tuned checkpoint.** It is worse than the default MARS x0.25 baseline on the main `test_video` case.

## Label QA

- package: `D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_target_fix_test_video_287_403_20260425`
- accepted rows: `24`
- uncertain/ignored rows: `110`
- person IDs: `{'P001_target_blue': 19, 'P002_target_white': 5}`
- ok_for_training: `True`

## Manifest

- train rows: `20`
- val rows: `4`
- pid map: `{'P001_target_blue': 0, 'P002_target_white': 1}`
- note: Small manual fine-tune manifest. Validation camera IDs are time-segment labels, not real cameras.

## Training

- checkpoint: `D:\orchard_farmer_group1\reid\outputs\orchard_true_identity_test_video_287_403_round1_finetune_mars_x025_rank1\model\model.pth.tar-8`
- train report: `D:\orchard_farmer_group1\reid\outputs\orchard_true_identity_test_video_287_403_round1_finetune_mars_x025_rank1_report.json`
- training status: `train_run_finished`
- init checkpoint loaded: `True`

## Runtime A/B

| Case | Metric | Default MARS x0.25 | Fine-tune round1 | Delta |
|---|---|---:|---:|---:|
| test_video | visible | `245` | `219` | `-26` |
| test_video | uncertain | `194` | `143` | `-51` |
| test_video | lost | `3` | `80` | `77` |
| test_video | prediction | `197` | `223` | `26` |
| test_video | unique_identities | `8` | `14` | `6` |
| black_female | visible | `324` | `321` | `-3` |
| black_female | uncertain | `139` | `148` | `9` |
| black_female | lost | `35` | `29` | `-6` |
| black_female | prediction | `144` | `147` | `3` |
| black_female | unique_identities | `9` | `10` | `1` |

## Interpretation

- The round1 dataset is too small: only 24 accepted crops and 2 identities.
- It is single-video and single-window; it does not represent full orchard ReID variation.
- The model over-specializes and becomes worse on the original target video: `lost` rises from 3 to 80.
- Keep the checkpoint as a failed experiment only. Do not use it as runtime default.

## Next Required Data

- Add more accepted crops across multiple time windows and videos.
- Each identity should have at least 30-50 clean crops across normal, occluded, reentry, scale changes, and edge cases.
- Include hard negatives that look similar to the target.
- Keep merged/edge-clipped/uncertain crops out of training.