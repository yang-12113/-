# 第一组 ReID 正式入口锁定记录（2026-04-22）

## 当前状态
- 当前第一组 ReID 正式入口目录：`D:\orchard_farmer_group1\reid\runtime\`
- 不选 `scripts\` 作为正式入口目录
- 原因：当前 runtime 主链源码与 case 资产都集中在 `reid\runtime\`，正式入口应与 runtime 主链同层，不再分出第二条平行链

## 当前锁定项
- detector baseline: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- case: `case01_reentry_real`
- formal entry: `D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py`
- underlying runner: `D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- tracking: `naive IoU`
- default reid model: `osnet_x0_25`
- default runtime checkpoint: `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

## 本入口的边界
- 这是 `case01` 的固定入口，不是假装已经完成的通用多 case CLI
- 不得把当前 tracking 写成 ByteTrack 已落地
- 不得把旧 face/owner 链写回当前主身份链
- 不得把 detector 重训写回当前第一优先级

## 当前正式输出
- `tracks.jsonl`
- `reid_events.jsonl`
- `target_state.jsonl`
- `score_log.jsonl`
- `run_summary.json`