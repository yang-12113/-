# 第一组 ReID round2 最小回归包（2026-04-22）

## 当前主线锁定
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- runtime model: osnet_x0_25
- tracking: naive_iou

## 本次动作
- 从已锁定 round2 证据中构建最小回归包
- 不脑补 round2 generator script
- 输出 manifest: D:\orchard_farmer_group1\docs\handoff\reid_round2_minireg_manifest_2026-04-22.csv

## 结果摘要
- manifest_rows: 29
- cluster_representative_rows: 23
- cross_source_pair_rows: 6
- source_count[orchard_video]: 11
- source_count[car_video]: 7
- source_count[frames_dense]: 5
- source_count[round2_cluster_dedup]: 6

## 边界
- 这是回归包，不是训练主粮
- 这是证据整理，不等于 round2 generator script 已确认
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地