# Detector handoff entry

## Current detector candidate
- run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- model: `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

## Previous trusted baseline
- run: `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- model: `D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`

## Strict compare
- candidate_run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- baseline_run: `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- winner_by_map50_95: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- delta_precision: -0.019158443185781082
- delta_recall: 0.0592272035136262
- delta_map50: 0.0341248602529618
- delta_map50_95: 0.05375572023859232

## Freeze / predict status
- pointer_exists: True
- strict_compare_exists: True
- predict_index_exists: True
- freeze_manifest_exists: True
- all_required_records_ready: True

## Conclusion
- 当前 detector 候选的 handoff 入口记录已收齐。