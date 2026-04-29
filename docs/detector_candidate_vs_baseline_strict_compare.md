# Detector candidate vs baseline strict compare

- candidate_run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- baseline_run: `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- winner_by_map50_95: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- delta_precision: -0.019158443185781082
- delta_recall: 0.0592272035136262
- delta_map50: 0.0341248602529618
- delta_map50_95: 0.05375572023859232

- recommended_next: Freeze the current winner orchard_person_v7_clean_dedup_industrial_ft35_8963 as the working detector baseline, keep conf030 predict artifacts, and treat ONNX only as smoke-level evidence.