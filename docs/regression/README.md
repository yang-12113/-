# orchard regression seed pack

- status: seeded_only
- note: buckets are heuristic seeds, not final human verdicts.
- required human labels later: fp / fn / ok / label_suspect

## bucket counts
- single_clear: 10
- trunk_occlusion: 0
- back_or_side: 225
- multi_person_cross: 18
- small_far: 22
- backlight: 0
- motion_blur: 0
- fp_scene: 271

## inputs
- orchard_video_json: D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf030\orchard_video\video_detection.json
- car_video_json: D:\orchard_farmer_group1\docs\predict_pack\current_candidate_conf030\car_video\video_detection.json
- frames_dense_bucket_root: D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963_frames_dense_conf030