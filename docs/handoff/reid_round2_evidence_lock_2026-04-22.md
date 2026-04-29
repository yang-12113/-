# 第一组 ReID round2 证据锁定（2026-04-22）

## 当前主线锁定
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- current runtime model: osnet_x0_25
- current tracking: naive_iou

## 本次动作
- 锁定 round2 证据，不脑补 generator script
- 输出统一 crop 注册表: D:\orchard_farmer_group1\docs\handoff\reid_round2_crop_registry_2026-04-22.csv
- crop registry rows: 170

## round2 资产状态
- round2_orchard_v2: generator_not_found_yet
  - upstream_inference: cluster_manifest.csv exists; crop rows are present, but no confirmed generator script is locked yet
- round2_dense_v1: generator_not_found_yet
  - upstream_inference: upstream raw source includes raw\orchard_mining\frames_dense
  - upstream_inference: dense manifest rows reference output_f*.jpg style mined frame names
- round2_car_v1: generator_not_found_yet
  - upstream_inference: cluster_manifest.csv exists; crop filenames are fXXXXXX_dYY.jpg style
- round2_combined_review_v2: generator_not_found_yet
  - upstream_inference: combined review includes source bucket: car_video
  - upstream_inference: combined review includes source bucket: frames_dense
  - upstream_inference: combined review includes source bucket: orchard_video
- round2_cluster_dedup: generator_not_found_yet
  - upstream_inference: dedup summary references upstream asset dir: round2_orchard_v2
  - upstream_inference: dedup summary references upstream asset dir: round2_dense_v1
  - upstream_inference: dedup summary references upstream asset dir: round2_car_v1

## 边界
- generator_not_found_yet 不等于目录不存在
- upstream_inference 只来自 manifest/summary 证据
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地
- 当前不把 round2 资产写成已确认可复现脚本链