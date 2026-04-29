# Detector candidate freeze

- run_name: `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- source_run_dir: `D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- candidate_root: `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- python_executable: `D:\orchard_farmer_group1\.venv\Scripts\python.exe`

## Expected metrics
- source: best
- epoch: 15
- precision: 0.81447
- recall: 0.79339
- mAP50: 0.85565
- mAP50-95: 0.54688

## Actual official val metrics
- precision: 0.8299738108600621
- recall: 0.7841714407930767
- mAP50: 0.8551849109028116
- mAP50-95: 0.5446763154458316

## Notes
- This freeze record is run-specific and does not overwrite a shared day7 file.
- ONNX runtime verification is smoke-only and is not a latency or accuracy proof.
- No training is performed by this script.