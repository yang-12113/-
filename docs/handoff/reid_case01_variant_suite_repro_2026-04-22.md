# 第一组 ReID case01 变体复现链（2026-04-22）

## 当前主线
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- base runtime config restored after suite: true
- current tracking remains: naive_iou

## 本次 suite 目标
- 为 case01 三个变体结果目录补正式可复现生成入口
- 不把历史上是否存在生成脚本写成已确认真值

## 变体结果
- market1501warmup: visible=344, lost=96, final_visibility_state=BOUND_VISIBLE, final_target_track_id=14
- marswarmup: visible=353, lost=86, final_visibility_state=BOUND_VISIBLE, final_target_track_id=14
- mars_x05: visible=252, lost=184, final_visibility_state=BOUND_VISIBLE, final_target_track_id=17

## 边界
- 这份 suite 证明现在开始可以正式复现 case01 变体结果
- 不等于历史 generator script 已找到
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地