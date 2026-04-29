# Handoff Target State Evaluation

Decision: `needs_manual_video_review`

## Handoff Summary

- Rows: 442
- Valid counts: `{'valid': 442}`
- State counts: `{'tracking': 431, 'reidentified': 6, 'occluded': 1, 'extrapolated': 4}`
- Target IDs: `[1]`
- Max consecutive invalid/lost: `0`
- Comparable counts: `{'visible_like': 437, 'uncertain_like': 5, 'lost_like': 0}`

## Adapter Summaries

- Detector: `{'adapter': 'OrchardYOLODetector', 'model_path': 'D:\\orchard_farmer_group1\\runs\\orchard_person_v7_clean_dedup_industrial_ft35_8963\\weights\\best.pt', 'imgsz': 896, 'conf_threshold': 0.3, 'iou': 0.6, 'device': '0', 'person_class_ids': [0], 'started_at_local': '2026-04-24T18:07:39', 'frames': 442, 'frames_with_detections': 442, 'total_detections': 935, 'dropped_invalid_after_clamp': 0, 'score_min': 0.3010176122188568, 'score_max': 0.8987491130828857, 'class_counts': {'0': 935}, 'updated_at_local': '2026-04-24T18:08:10'}`
- ReID: `{'adapter': 'OrchardReIDAdapter', 'runtime_config_path': 'D:\\orchard_farmer_group1\\reid\\runtime\\runtime_checkpoint_config.json', 'input_size': [256, 128], 'embedding_dim': 512, 'similarity_threshold': 0.6, 'started_at_local': '2026-04-24T18:07:40', 'calls': 935, 'invalid_crops': 0, 'crop_width_min': 20.0, 'crop_width_max': 231.0, 'crop_height_min': 122.0, 'crop_height_max': 586.0, 'embedding_dim_observed': 512, 'embedding_norm_min': 0.9999998807907104, 'embedding_norm_max': 1.0000001192092896, 'updated_at_local': '2026-04-24T18:08:10'}`

## Baseline Comparison

### rootfix_v2

- Rows: 442
- State counts: `{'BOUND_VISIBLE': 248, 'BOUND_UNCERTAIN': 183, 'BOUND_LOST': 11}`
- Comparable counts: `{'visible_like': 248, 'uncertain_like': 183, 'lost_like': 11}`
- Target identity IDs: `[1]`

### bytetrack_probe

- Rows: 442
- State counts: `{'BOUND_VISIBLE': 247, 'BOUND_UNCERTAIN': 192, 'BOUND_LOST': 3}`
- Comparable counts: `{'visible_like': 247, 'uncertain_like': 192, 'lost_like': 3}`
- Target identity IDs: `[1]`

## Top Jump Frames

- Center jumps: `[{'frame': 238, 'center_delta': 559.1290733891415, 'state': 'reidentified'}, {'frame': 377, 'center_delta': 426.5752057797077, 'state': 'reidentified'}, {'frame': 163, 'center_delta': 367.1855328985607, 'state': 'reidentified'}, {'frame': 201, 'center_delta': 71.54761002297698, 'state': 'reidentified'}, {'frame': 321, 'center_delta': 43.22593066667275, 'state': 'reidentified'}]`
- Area jumps: `[{'frame': 259, 'area_delta': 20670.316, 'area_ratio': 0.7159586059488984, 'state': 'tracking'}, {'frame': 275, 'area_delta': 19559.975, 'area_ratio': 1.5062623647493516, 'state': 'tracking'}, {'frame': 276, 'area_delta': 17598.820999999996, 'area_ratio': 1.302405925738666, 'state': 'tracking'}, {'frame': 238, 'area_delta': 16036.843999999997, 'area_ratio': 0.695934859614753, 'state': 'reidentified'}, {'frame': 260, 'area_delta': 11646.136999999995, 'area_ratio': 0.776473766397681, 'state': 'tracking'}]`
- Speed jumps: `[{'frame': 238, 'speed_delta': 553.3564461709677, 'speed': 559.1290733891415, 'state': 'reidentified'}, {'frame': 239, 'speed_delta': 523.4675764351435, 'speed': 35.66149695399792, 'state': 'tracking'}, {'frame': 377, 'speed_delta': 419.5792776783047, 'speed': 426.5752057797077, 'state': 'reidentified'}, {'frame': 378, 'speed_delta': 415.20847410345175, 'speed': 11.366731676255943, 'state': 'tracking'}, {'frame': 164, 'speed_delta': 365.6975759099349, 'speed': 1.4879569886257713, 'state': 'tracking'}]`

## Decision Reasons

- Automatic metrics passed hard gates, but handoff TargetManager lacks rootfix_v2 suspicious-crop protection and target identity semantics; review rendered key frames before bridge precheck.

## Risk Notes

- Handoff `target_id` stability is not equivalent to orchard runtime `target_identity_id` correctness.
- Handoff TargetManager prioritizes direct track hold and lacks rootfix_v2 suspicious crop / feature-bank suppression.
- This report is offline evidence only and does not prove car bridge readiness without rendered video review.
