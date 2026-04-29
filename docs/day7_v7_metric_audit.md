# Day7 v7 metric audit

- run_name: `orchard_person_v7_public_bridge_ft_from_v4_e15_896`

## Metric compare
- expected recall: 0.871
- actual recall: 0.890729448667639
- delta recall: 0.019729448667639038

## results.csv last row
- epoch: 15.0
- metrics/precision(B): 0.8797
- metrics/recall(B): 0.8755
- metrics/mAP50(B): 0.94183
- metrics/mAP50-95(B): 0.6693

## results.csv best row
- selected_by: metrics/mAP50-95(B)
- epoch: 15.0
- metrics/precision(B): 0.8797
- metrics/recall(B): 0.8755
- metrics/mAP50(B): 0.94183
- metrics/mAP50-95(B): 0.6693

## dataset leakage check
- train_count: 3395
- val_count: 210
- stem_overlap_count: 0
- sha256_overlap_count: 93

## conclusion
- actual_matches_last_row_better: True
- expected_recall_near_last_row: 0.0044999999999999485
- expected_recall_near_best_row: 0.0044999999999999485
- train_val_stem_overlap_count: 0
- train_val_sha256_overlap_count: 93