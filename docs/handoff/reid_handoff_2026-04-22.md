# 第一组 ReID 接力日志（2026-04-22，MARS 已接入）

## 当前主线
- 指定果农连续识别与跟随
- YOLO 检测 + ByteTrack 时序关联 + 轻量 ReID 身份连续性增强
- 第一组当前只做：在现有 detector 基线上继续推进 ReID，形成可验证、可回放、可交接版本

## 当前硬约束
- 不重做 detector
- 不让 face recognition 回到主身份主线
- 不扩到第二组、车端控制、ROS 闭环、整车总方案
- 不把 ReID 改成全帧全量常开

## 已完成事项
### 1. ReID 环境
- .venv_reid 已可用
- torch / torchreid / scipy / opencv-python 已打通
- Windows 下 DataLoader 多进程会触发本地类 pickling 问题，因此训练统一用 workers=0

### 2. Market-1501
- 已完成下载、解压、可视化、CSV 化
- 已完成 osnet_x0_25 warm-up
- 已得到 checkpoint:
  - reid/outputs/market1501_warmup/model/model.pth.tar-10

### 3. case01 A/B（Market-1501 warm-up 回接）
- baseline:
  - visible=228
  - uncertain=12
  - lost=202
  - final=BOUND_LOST
  - mean_event_top1_score=0.5623130766968978
- market1501_warmup:
  - visible=344
  - uncertain=2
  - lost=96
  - final=BOUND_VISIBLE
  - mean_event_top1_score=0.7721208415248177
- 裁决：外部 warm-up 对当前主线有效

### 4. orchard 自建数据审计
- 当前 orchard 数据最大问题不是坏图，而是样本密度不足
- manifest_rows=249
- manifest_ids=169
- avg_crops_per_id=1.473
- max_crops_per_id=7
- 裁决：暂不适合直接做大规模 orchard 多轮训练

### 5. Round 2 orchard mining
- orchard_video、car_video、frames_dense 三路 mining 已做完
- 去重后只剩 3 个近似独立身份组：
  1. orchard_video::0
  2. car_video::1 + frames_dense::1
  3. orchard_video::5
- 裁决：仍不足以支撑稳定的 orchard_small 精调

## 为什么切到 MARS
- MARS 是视频 ReID 数据集，更贴近当前“检测 + 跟踪 + 身份连续性增强”主线
- 但当前 repo 训练链是 image-style OSNet + CSV
- 所以采用 “MARS-as-image warm-up” 路线，而不是重写 video trainer

## MARS 当前状态（已完成）
- 目录：D:\orchard_farmer_group1\reid\external_data\mars
- 已存在：
  - bbox_train.zip
  - bbox_test.zip
  - bbox_train\
  - bbox_test\
  - info\
- 已完成 MARS imageize:
  - bbox_train_rows_parsed = 509914
  - num_ids_total = 625
  - num_ids_train = 562
  - num_ids_val = 63
  - train_rows = 478772
  - val_rows = 31142
- 输出：
  - reid/data/external_warmup/mars_imageized/train.csv
  - reid/data/external_warmup/mars_imageized/val.csv

## 下一步（另一个 GPT 接手时直接继续）
1. 跑 MARS-as-image warm-up
   - 模型：osnet_x0_25
   - workers=0
   - save_dir: reid/outputs/mars_imageized_warmup
   - report_json: reid/outputs/mars_imageized_warmup_report.json

2. 训练成功后检查：
   - model.pth.tar-*.ckpt 是否生成
   - mars_imageized_warmup_report.json 是否为 success

3. 再将 MARS checkpoint 回接 case01 做 A/B：
   - 看 visible / uncertain / lost / final_state / mean_event_top1_score
   - 与 market1501_warmup 和 baseline 对比

## 接手禁忌
- 不要重做 detector
- 不要删掉或边缘化 ByteTrack
- 不要把 face recognition 拉回主线
- 不要扩到第二组、车端、闭环
- 不要把 ReID 改成全帧全量常开

## 2026-04-22 补充：MARS x0.5 workers=4 性能烟雾测试
- 已完成 mars_x05_workers4_smoke
- 训练报告显示：
  - status = train_run_finished
  - cuda_available = true
  - use_gpu = true
  - device = NVIDIA GeForce RTX 4060 Laptop GPU
- GPU 日志显示：
  - 大段利用率在 94%~99%
  - 显存占用约 2923 MiB，后段约 3427 MiB
  - 功耗峰值约 82 W
- 裁决：
  - GPU 已正常工作
  - 之前长时间训练慢的主因是 workers=0 导致的数据加载瓶颈
  - 当前不优先继续做性能优化
  - 下一步先跑完整的 MARS x0.5 warm-up，再回接 case01 做 A/B
  - 在 x0.5 没完成 case01 对比前，runtime 默认 external best 仍保持 MARS x0.25

## 2026-04-22 最终裁决（外部 warm-up 模型）
- 已验证 x0.5 在 workers=4 下 GPU 利用率正常，说明之前的慢主要是 workers=0 的数据加载瓶颈
- 但 case01 A/B 显示：
  - MARS x0.25 明显优于 MARS x0.5
- 因此当前默认 external-best 不是 x0.5，而是：
  - MARS x0.25
- x0.5 保留为实验支线，不进当前默认 runtime
- 当前下一步不进入 orchard small 精调，而是先整理第一组可交接物

## 2026-04-22 更新：MARS 最终裁决 + GPU 性能确认

### 一、MARS 当前最终裁决
- 当前默认 external-best 锁定为：
  - checkpoint = `reid/outputs/mars_imageized_warmup/model/model.pth.tar-6`
  - model_name = `osnet_x0_25`
- 对应 runtime 默认配置：
  - `reid/runtime/runtime_checkpoint_config.external_best.json`
- 裁决原因：
  - `case01` A/B 对比中，MARS x0.25 明显优于 MARS x0.5
  - 因此虽然计划级默认曾倾向 x0.5，但当前真实项目结果要求默认改为 x0.25

### 二、case01 最终 A/B 结果
- baseline
  - visible = 228
  - uncertain = 12
  - lost = 202
  - final_state = BOUND_LOST
  - mean_event_top1_score = 0.5623130766968978

- market1501_warmup
  - visible = 344
  - uncertain = 2
  - lost = 96
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7721208415248177

- mars_x025
  - visible = 353
  - uncertain = 3
  - lost = 86
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7357197597622871

- mars_x05
  - visible = 252
  - uncertain = 6
  - lost = 184
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7080761763182554

### 三、关于 GPU / 训练性能的确认
- 之前长时间训练慢，不是因为没开 GPU
- `mars_x05_workers4_smoke_report.json` 已确认：
  - cuda_available = true
  - use_gpu = true
  - device = NVIDIA GeForce RTX 4060 Laptop GPU
- `workers=4` 后，GPU 日志显示利用率大段在 94%~99%
- 说明之前慢的主要原因是：
  - Windows 下 `workers=0` 带来的数据加载瓶颈
- 当前不再优先追训练性能优化，而是以真实 case01 效果作为最终裁决依据

### 四、对 x0.5 的处理
- MARS x0.5 保留为实验分支
- 不进入当前默认 runtime
- 当前不继续追 x0.5 的 loss 曲线，也不继续把 x0.5 往默认链推进

### 五、当前停止线
- 当前不进入 orchard small 精调
- 原因：orchard 自建身份组仍不足，不能稳定支撑下一阶段精调
- 当前不扩到第二组、车端、闭环
- 当前不重做 detector
- 当前不让 face recognition 回潮为主身份主线

### 六、当前第一组正式可交接状态
- 第一组当前可交接版本已经成立：
  - 现有 detector 基线 + ByteTrack 主时序骨架 + ReID 增强层
  - 已有外部 warm-up 训练链
  - 已有 case01 A/B 回放链
  - 已有默认 external-best checkpoint 裁决
- 另一个 GPT / 另一个人接手时，优先读取：
  1. `docs/handoff/reid_external_model_decision_2026-04-22.json`
  2. `reid/runtime/runtime_checkpoint_config.external_best.json`
  3. `docs/handoff/reid_case01_ab_compare_2026-04-22.md`


## 2026-04-22 更新：MARS 最终裁决 + GPU 性能确认

### 一、当前默认 external-best
- 当前默认 external-best 锁定为：
  - checkpoint = `reid/outputs/mars_imageized_warmup/model/model.pth.tar-6`
  - model_name = `osnet_x0_25`
- 当前默认 runtime 配置文件：
  - `reid/runtime/runtime_checkpoint_config.external_best.json`

### 二、case01 最终 A/B 裁决
- baseline
  - visible = 228
  - uncertain = 12
  - lost = 202
  - final_state = BOUND_LOST
  - mean_event_top1_score = 0.5623130766968978

- market1501_warmup
  - visible = 344
  - uncertain = 2
  - lost = 96
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7721208415248177

- mars_x025
  - visible = 353
  - uncertain = 3
  - lost = 86
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7357197597622871

- mars_x05
  - visible = 252
  - uncertain = 6
  - lost = 184
  - final_state = BOUND_VISIBLE
  - mean_event_top1_score = 0.7080761763182554

### 三、关于 x0.5 的最终处理
- MARS x0.5 不作为当前默认 runtime 模型
- 它保留为实验分支
- 当前默认 external-best 仍然是 MARS x0.25
- 原因不是 x0.5 没开 GPU，而是它在当前 case01 实测上不如 x0.25

### 四、关于 GPU / 性能的确认
- `mars_x05_workers4_smoke` 已确认：
  - cuda_available = true
  - use_gpu = true
  - device = NVIDIA GeForce RTX 4060 Laptop GPU
- `workers=4` 后 GPU 利用率大段达到 94%~99%
- 说明之前训练慢的主要原因是：
  - Windows 下 `workers=0` 导致的数据加载瓶颈
- 当前性能问题不再是“没开 GPU”

### 五、当前停止线
- 当前不进入 orchard small 精调
- 原因：orchard 自建身份组仍不足
- 当前不扩到第二组、车端、闭环
- 当前不重做 detector
- 当前不让 face recognition 回潮为主身份主线

### 六、当前第一组正式可交接状态
- 第一组当前可交接版本已经成立：
  - 现有 detector 基线 + ByteTrack 主时序骨架 + ReID 增强层
  - 已有外部 warm-up 训练链
  - 已有 case01 A/B 回放链
  - 已有默认 external-best checkpoint 裁决
- 另一个 GPT / 另一个人接手时，优先读取：
  1. `docs/handoff/reid_external_model_decision_2026-04-22.json`
  2. `reid/runtime/runtime_checkpoint_config.external_best.json`
  3. `docs/handoff/reid_case01_ab_compare_2026-04-22.md`

