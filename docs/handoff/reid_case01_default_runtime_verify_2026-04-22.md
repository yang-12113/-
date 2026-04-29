# 第一组 ReID 默认 runtime 核验记录（2026-04-22）

## 当前锁定项
- detector baseline: orchard_person_v7_clean_dedup_industrial_ft35_8963
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- underlying runner: D:\orchard_farmer_group1\reid\runtime\run_case_offline.py
- runtime model: osnet_x0_25
- runtime checkpoint: D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6
- tracking mode: naive_iou
- case: case01_reentry_real

## 当前结果
- current num_visible_frames: 353
- current num_lost_frames: 86
- current final visibility_state: BOUND_VISIBLE
- current final target_track_id: 14

## 参考旧结果
- old num_visible_frames: 353
- old num_lost_frames: 86
- old final visibility_state: BOUND_VISIBLE
- old final target_track_id: 14

## 差值
- delta visible: 0
- delta lost: 0

## 决策
- current_default_runtime_is_consistent_with_or_better_than_old_marswarmup

## 边界
- 当前 runtime 仍是 case01 固定入口，不是通用多 case CLI
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地
- 当前不回头改 detector
