# ReID Phase A Baseline Report

This is a no-training sampled sanity report. It is not an official full-dataset benchmark.

## Backend
- `runtime_config`: `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.market_mars_balanced64_osnet_x025.json`
- `model_name`: `osnet_x0_25`
- `checkpoint_path`: `D:\orchard_farmer_group1\reid\outputs\market_mars_balanced64_osnet_x025\model\model.pth.tar-6`
- `device`: `cuda`
- `height`: `256`
- `width`: `128`
- `num_classes`: `1313`
- `model_training`: `False`

## Public ReID Dataset Sanity
### Market-1501 sampled query/gallery
- query images: `32`
- gallery images: `160`
- embedding dim: `512`
- embedding norm mean: `0.9999999773378173`
- sampled Rank-1: `0.90625`
- sampled mAP: `0.8687356728158537`
- note: sampled sanity check, not official full-dataset benchmark

### MARS sampled bbox_test
- query images: `22`
- gallery images: `108`
- embedding dim: `512`
- embedding norm mean: `0.9999999912885519`
- sampled Rank-1: `0.9545454545454546`
- sampled mAP: `0.9547856814902268`
- note: sampled sanity check, not official full-dataset benchmark

## Orchard Runtime Crop Similarity
### `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- sampled crops: `60`
- runtime summary: `{'num_frames': 442, 'num_visible_frames': 245, 'num_uncertain_frames': 194, 'num_lost_frames': 3, 'target_identity_id': 1}`
- same-identity mean similarity: `0.7842605137588954`
- different-identity mean similarity: `0.6546187753389988`
- same-minus-diff mean: `0.12964173841989657`
- note: orchard identities are runtime-assigned, not human ground truth.

### `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`
- sampled crops: `51`
- runtime summary: `{'num_frames': 498, 'num_visible_frames': 324, 'num_uncertain_frames': 139, 'num_lost_frames': 35, 'target_identity_id': 1}`
- same-identity mean similarity: `0.7583420251806577`
- different-identity mean similarity: `0.5574990743813261`
- same-minus-diff mean: `0.20084295079933168`
- note: orchard identities are runtime-assigned, not human ground truth.

## Interpretation

- If public ReID sampled Rank-1/mAP is reasonable and embedding norm is ~1, the backend/checkpoint path is basically functional.
- If orchard same-vs-different separation is weak, this supports a domain/crop/identity-management issue rather than a broken embedding dimension.
- This report does not replace human identity-labeled orchard ReID validation.