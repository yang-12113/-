# 第一组 ReID 资产来源链审计（2026-04-22）

## 当前主线锁定
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- case: case01_reentry_real
- runtime model: osnet_x0_25
- tracking: naive_iou

## case01 变体结果目录审计
- case01_reentry_real_market1501warmup: generator_found, result_dir_exists=True, generator_hits=2
- case01_reentry_real_marswarmup: generator_found, result_dir_exists=True, generator_hits=2
- case01_reentry_real_mars_x05: generator_found, result_dir_exists=True, generator_hits=2

## round2 资产来源链审计
- round2_orchard_v2: generator_not_found_yet
  - upstream_inference: cluster_manifest.csv exists; upstream raw source is inferable from manifest rows if present
- round2_dense_v1: generator_not_found_yet
  - upstream_inference: upstream raw source includes raw\orchard_mining\frames_dense
  - upstream_inference: dense manifest rows reference output_f*.jpg style mined frame names
- round2_car_v1: generator_not_found_yet
  - upstream_inference: cluster_manifest.csv exists; crop filenames are fXXXXXX_dYY.jpg style
- round2_combined_review_v2: generator_not_found_yet
  - upstream_inference: combined review includes source bucket: orchard_video
  - upstream_inference: combined review includes source bucket: car_video
  - upstream_inference: combined review includes source bucket: frames_dense
- round2_cluster_dedup: generator_not_found_yet
  - upstream_inference: dedup summary references upstream asset dir: round2_orchard_v2
  - upstream_inference: dedup summary references upstream asset dir: round2_dense_v1
  - upstream_inference: dedup summary references upstream asset dir: round2_car_v1

## 边界
- 未找到明确 generator script 的地方，一律只写 generator_not_found_yet
- upstream_inference 仅来自 manifest/summary 证据，不等于脚本入口已确认
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地