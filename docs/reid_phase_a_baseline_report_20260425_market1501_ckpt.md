# ReID Phase A Baseline Report

This is a no-training sampled sanity report. It is not an official full-dataset benchmark.

## Backend
- `runtime_config`: `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.market1501.json`
- `model_name`: `osnet_x0_25`
- `checkpoint_path`: `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-10`
- `device`: `cuda`
- `height`: `256`
- `width`: `128`
- `num_classes`: `751`
- `model_training`: `False`

## Public ReID Dataset Sanity
### Market-1501 sampled query/gallery
- query images: `32`
- gallery images: `160`
- embedding dim: `512`
- embedding norm mean: `0.9999999882032474`
- sampled Rank-1: `0.875`
- sampled mAP: `0.8437245718510694`
- note: sampled sanity check, not official full-dataset benchmark

### MARS sampled bbox_test
- query images: `22`
- gallery images: `108`
- embedding dim: `512`
- embedding norm mean: `0.999999984411093`
- sampled Rank-1: `0.6818181818181818`
- sampled mAP: `0.7535021457613282`
- note: sampled sanity check, not official full-dataset benchmark

## Orchard Runtime Crop Similarity
### `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- sampled crops: `60`
- runtime summary: `{'num_frames': 442, 'num_visible_frames': 245, 'num_uncertain_frames': 194, 'num_lost_frames': 3, 'target_identity_id': 1}`
- same-identity mean similarity: `0.7473072973218294`
- different-identity mean similarity: `0.6306957400270871`
- same-minus-diff mean: `0.11661155729474237`
- note: orchard identities are runtime-assigned, not human ground truth.

### `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`
- sampled crops: `51`
- runtime summary: `{'num_frames': 498, 'num_visible_frames': 324, 'num_uncertain_frames': 139, 'num_lost_frames': 35, 'target_identity_id': 1}`
- same-identity mean similarity: `0.7818569019436836`
- different-identity mean similarity: `0.6324157026725087`
- same-minus-diff mean: `0.14944119927117494`
- note: orchard identities are runtime-assigned, not human ground truth.

## Interpretation

- If public ReID sampled Rank-1/mAP is reasonable and embedding norm is ~1, the backend/checkpoint path is basically functional.
- If orchard same-vs-different separation is weak, this supports a domain/crop/identity-management issue rather than a broken embedding dimension.
- This report does not replace human identity-labeled orchard ReID validation.