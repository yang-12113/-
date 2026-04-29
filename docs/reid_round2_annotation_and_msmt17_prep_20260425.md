# ReID Round2 Annotation And MSMT17 Prep

## Decision

Do not reuse the round1 24-crop fine-tune as a runtime model. Keep `runtime_checkpoint_config.json` on the MARS x0.25 baseline.

Round1 QA proved the annotation/training pipeline can run, but the dataset is too small and too narrow:

- accepted rows: 24
- person IDs: 2
- source: single video / single problem window
- result: worse than MARS x0.25 on `test_video`

## New Round2 Annotation Package

Package:

`D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_round2_multivideo_20260425`

Generated from seven existing runtime result dirs:

- `mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- `a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`
- `6e43840230df161b18d92b5706e562c9_bytetrack_reid_white_target`
- `85d57dcd874c4147119db43d45104b83_bytetrack_reid_white_target`
- `8f4ffa9f699bd29f0cb7cf810c2099e9_bytetrack_reid_white_target`
- `962ffd826fb824ffc9bad7fde6ef26c7_bytetrack_reid_white_target`
- `cdb97d0606e3a5aa8cfede246d9bf183_bytetrack_reid_white_target`

Package contents:

- candidate crop rows: 631
- runtime identity groups: 56
- `labels_filled.csv`: main file for manual labeling
- `labeling_priority_index.csv`: group-level review index
- `contact_sheets/`: visual sheets for fast labeling
- `README_round2_manual_labeling_cn.md`: Chinese labeling guide
- `qa_empty_labels_filled_report.json`: expected empty-template QA result

Current QA status:

- all rows are pending
- `ok_for_training=false` is expected before manual labeling

## Labeling Target

Before training, target at least:

- 5-10 true `person_id`
- 30-50 clean accepted crops for each key identity
- coverage across normal, occluded, reentry, far/near scale, and similar-clothing hard negatives
- no merged boxes, edge-clipped crops, severe blur, or uncertain identity in accepted training rows

## QA Command

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\qa_reid_annotation_package.py `
  --package-dir D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_round2_multivideo_20260425 `
  --labels-csv D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_round2_multivideo_20260425\labels_filled.csv `
  --out-json D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_round2_multivideo_20260425\qa_report_filled_strict.json
```

## Combined Orchard Manifest Builder

Added:

`D:\orchard_farmer_group1\scripts\build_reid_manifest_from_annotation_packages.py`

Use it after round2 QA passes. It combines round1 and round2 reviewed packages into a single train/val CSV manifest.

Example:

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\scripts\build_reid_manifest_from_annotation_packages.py `
  --package-dir D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_target_fix_test_video_287_403_20260425 `
  --package-dir D:\orchard_farmer_group1\reid\annotation_packages\orchard_reid_round2_multivideo_20260425 `
  --out-dir D:\orchard_farmer_group1\reid\data\orchard_true_identity\round1_round2_multivideo_20260425 `
  --min-pid-images 20 `
  --val-per-pid 4
```

Do not run training until this manifest has enough true identities and passes QA.

## MSMT17 External Data Prep

The Google Drive mirror selected by the user has been downloaded and extracted.

Dataset root:

`D:\orchard_farmer_group1\reid\external_data\msmt17\MSMT17`

Counts:

- `bounding_box_train`: 32621
- `query`: 11659
- `bounding_box_test`: 82161
- total jpg: 126441

Status file:

`D:\orchard_farmer_group1\reid\external_data\msmt17\logs\msmt17_download_status.json`

Important: this mirror is for experimental validation. Official MSMT17 authorization is still recommended for formal use.

## MSMT17 Manifest

Added:

`D:\orchard_farmer_group1\scripts\build_msmt17_manifest.py`

Generated:

`D:\orchard_farmer_group1\reid\data\external_warmup\msmt17_mirror`

Summary:

- train rows: 32621
- val rows: 93820
- train IDs: 1041
- val IDs: 3060

## Public Warm-up Manifest With MSMT17

Updated:

`D:\orchard_farmer_group1\scripts\build_public_reid_combined_manifest.py`

Generated:

`D:\orchard_farmer_group1\reid\data\external_warmup\market_mars_msmt17_balanced32`

Summary:

- train rows: 55045
- val rows: 97072
- train IDs: 2354
- val IDs: 3874

This is public warm-up data only. It must not be treated as orchard identity fine-tuning.

## Next Step

1. Manually fill `labels_filled.csv` in the round2 package.
2. Run strict QA.
3. If QA passes with enough identities/crops, build the combined orchard manifest.
4. Fine-tune from the current MARS x0.25 checkpoint, not from the failed round1 checkpoint.
5. A/B against MARS x0.25 before any promotion.

