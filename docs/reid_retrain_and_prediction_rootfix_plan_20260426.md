# ReID 重训与白衣男预测/误判根因方案 2026-04-26

## 1. 当前结论

白衣男当前仍不行，分两类问题：

1. frame250 后预测框乱跑：主要是 runtime motion prediction / occlusion hint 问题，不是 ReID 训练能单独解决。
2. frame320 后 target 误判：主要是 ReID embedding 对白衣男和相似/邻近人物区分不足，Public3 模型在错误候选上给了过高 appearance。

因此需要两条线同时做：

- 代码层：限制长遮挡期间 `motion+occlusion_hint(...)` 对预测框的牵引，避免错误候选把预测框拖走。
- 模型层：重新设计 ReID 大规模训练，不能继续使用当前 `balanced64` 训练配方。

## 2. 为什么 Public3 训练后反而白衣男更差

### 2.1 数据规模对比

MARS x0.25 warmup：

- 报告：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup_report.json`
- `train_rows = 478772`
- `train_ids = 562`
- `num_train_cams = 6`

Public3 maxperf：

- 报告：`D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_report.json`
- `train_rows = 78978`
- `train_ids = 2354`
- `num_train_cams = 27`
- final public val：`mAP = 37.4%`, `Rank-1 = 55.6%`

Public3 身份数更多，但训练 crop 数只有 MARS warmup 的约 16.5%。这会让模型更“泛化到公共 ReID 数据集”，但不一定更适合当前果园视频。

### 2.2 `balanced64` 的副作用

当前 Public3 manifest：

`D:\orchard_farmer_group1\reid\data\external_warmup\market_mars_msmt17_balanced64_val8`

它把每个身份最多压到 64 张。对 MARS 来说，这等于从 47.8 万 crop 大幅降采样，丢掉了大量同一人跨时间、跨姿态、跨遮挡的变化。

白衣男问题需要的是“同一身份长期变化 + 相似衣着 hard negative”能力，正好会被过强降采样伤害。

### 2.3 已排除的原因

已检查 Public3 CSV：

- MARS person_id：`0..561`
- Market person_id：构建后偏移到 `100000+`
- MSMT17 person_id：源 CSV 已是 `200000+`

所以不是三库 person_id 撞号导致训练标签混乱。

## 3. 预测框乱跑的代码根因

frame250 后的乱跑不是模型训练能直接解决。当前 prediction 会使用：

`motion+occlusion_hint(track=...)`

当目标长时间遮挡或离画时，如果某个错误候选刚好空间上靠近预测轨迹，就可能把预测框拖走。

应修复：

- 长遮挡后只允许高 appearance、高 quality、且 appearance margin 足够的候选参与 occlusion hint。
- 如果候选外观不强或多人候选不拉开差距，只用 `motion_history`，并降低 `prediction_confidence`。
- 对 `prediction_age` 增加更强衰减，长时间预测不能表现得像可靠锁定。
- 不写 frame 特判，不删 detector 框，不强行 hold。

建议修改文件：

`D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py`

目标函数：

- `TargetMotionPredictor._best_candidate_hint`
- `TargetMotionPredictor.predict`

验收：

- `mp4_detector_test` frame250 后 prediction 不被错误 `track=2/5` 长时间拖走。
- frame320 后如果外观不够确定，保持 `BOUND_UNCERTAIN`，不能错变 `BOUND_VISIBLE`。

## 4. 已做 runtime 防错修复

文件：

`D:\orchard_farmer_group1\reid\runtime\identity_manager.py`

已修：

- 经历 `BOUND_UNCERTAIN/lost` 后，旧 `current_track_id` 不能用低门槛直接恢复成 visible。
- 遮挡后 reentry 增加 appearance threshold 和 appearance margin，避免 spatial score 替代 ReID 证据。

结果：

- Public3 white frame298 的低 appearance 错误重入被压住。
- 但 frame314 仍被错误 reentry，因为 Public3 给错误候选 `appearance≈0.76`，说明模型本身已经不够可靠。

## 5. 是否需要重新训练

需要，但不是继续跑当前 Public3 balanced64。

不建议：

- 不建议继续拿 `balanced64` 训练。
- 不建议继续拿 24 张 orchard 小标注包训练。
- 不建议只看 public val mAP 决定是否替换默认模型。
- 不建议直接训练 x1.0 后替换实时 runtime，必须先测 FPS。

建议：

- 保留 MARS x0.25 为默认 baseline。
- 新训练必须以“超过 MARS x0.25 在白衣男 + 黑衣女视频上的 A/B”为目标。
- 训练中 MARS 样本不能再被压得太少。

## 6. 推荐训练方案 A：x0.25 large-mix 保守增强

目标：在不牺牲实时性的前提下，训练一个有机会超过 MARS x0.25 的候选。

### 6.1 数据配方

构建：

`D:\orchard_farmer_group1\reid\data\external_warmup\market_mars_msmt17_balanced256_val64`

建议参数：

- MARS：最多 256 张/ID，而不是 64。
- Market1501：最多 256 张/ID，实际大多低于这个数。
- MSMT17：最多 256 张/ID，实际大多低于这个数。
- Val gallery：最多 64 张/ID。

预计训练行数：

- MARS 约 `562 * 256 ≈ 143k`
- Market 约 `12.9k`
- MSMT17 约 `32.6k`
- 合计约 `190k`

这比当前 Public3 `78,978` 更合理，同时不会像全量 MARS 那样太慢。

### 6.2 构建命令

```powershell
$Root = "D:\orchard_farmer_group1"
$Py = "$Root\.venv_reid\Scripts\python.exe"

& $Py "$Root\scripts\build_public_reid_combined_manifest.py" `
  --out-dir "$Root\reid\data\external_warmup\market_mars_msmt17_balanced256_val64" `
  --max-train-images-per-id 256 `
  --max-val-gallery-per-id 64 `
  --include-msmt17
```

### 6.3 训练参数

从 MARS x0.25 checkpoint 继续训练，不从 ImageNet 或 Public3 继续：

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

建议训练：

- model：`osnet_x0_25`
- image：`256x128`
- batch train：`96`，OOM 则 `64`
- batch test：`384`，OOM 则 `256`
- sampler：`RandomIdentitySampler`
- num instances：`4`
- optimizer：`adam`
- lr：`0.0001`
- weight decay：`0.0005`
- scheduler：`multi_step`
- steps：`18,28`
- epochs：`35`
- eval freq：`5`

为什么 lr 从 `0.0003` 降到 `0.0001`：

当前目标是保留 MARS 已学到的稳定行人特征，再吸收 Market/MSMT 的变化；不是重新大幅覆盖 MARS embedding。`0.0003` 在 Public3 上更容易冲掉 MARS baseline。

### 6.4 训练命令模板

```powershell
$Root = "D:\orchard_farmer_group1"
$Py = "$Root\.venv_reid\Scripts\python.exe"
$TrainCsv = "$Root\reid\data\external_warmup\market_mars_msmt17_balanced256_val64\train.csv"
$ValCsv = "$Root\reid\data\external_warmup\market_mars_msmt17_balanced256_val64\val.csv"
$InitCheckpoint = "$Root\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6"
$SaveDir = "$Root\reid\outputs\public3_market_mars_msmt17_osnet_x025_balanced256_lr1e4_20260426"
$ReportJson = "$Root\reid\outputs\public3_market_mars_msmt17_osnet_x025_balanced256_lr1e4_20260426_report.json"
$LogPath = "$Root\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_balanced256_lr1e4_20260426_train.log"
$ErrLogPath = "$Root\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_balanced256_lr1e4_20260426_train.stderr.log"

& $Py -u "$Root\scripts\reid_train_osnet.py" `
  --train-csv $TrainCsv `
  --val-csv $ValCsv `
  --save-dir $SaveDir `
  --report-json $ReportJson `
  --model-name osnet_x0_25 `
  --init-checkpoint $InitCheckpoint `
  --height 256 --width 128 `
  --batch-size-train 96 --batch-size-test 384 --workers 8 `
  --engine triplet --train-sampler RandomIdentitySampler --num-instances 4 `
  --optimizer adam --lr 0.0001 --weight-decay 0.0005 `
  --lr-scheduler multi_step --stepsize 18,28 --gamma 0.1 `
  --max-epoch 35 --eval-freq 5 --ranks 1,5,10,20 `
  --device cuda 2> $ErrLogPath | Tee-Object -FilePath $LogPath
```

预计时间：

- RTX 4060 Laptop 8GB 上约 `3.5-5.5 小时`。
- 如果 batch 降到 64，约 `5-7 小时`。

## 7. 推荐训练方案 B：x0.5 / x1.0 准确率上限探测

目标：判断模型容量是不是瓶颈。

不建议直接作为实时默认，因为 ReID 每帧多 crop 推理会影响 FPS。

建议：

- 先训练 `osnet_x0_5`。
- 如果 x0.5 明显超过 x0.25，再评估 x1.0。
- 必须跑 runtime FPS。

训练策略：

- batch train：`48` 或 `64`
- lr：`0.0001`
- epochs：`35`
- 其它同方案 A。

预计时间：

- x0.5：约 `6-9 小时`
- x1.0：约 `10-16 小时`，且 OOM 风险更高

## 8. 验收标准

训练完成后不能直接替换默认模型。必须跑固定 A/B：

### 8.1 白衣男

视频：

`C:\Users\ASUS\Desktop\test_video.mp4`

baseline：

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\bytetrack_bridge_prediction_v1.mp4`

必须检查：

- frame250 后 prediction 不乱跑。
- frame320 后不能错绑到其它人。
- frame422 后能稳定回到正确 target。
- `target_identity_id` 恒定。
- duplicate identity/track 为 0。

### 8.2 黑衣女

视频：

`D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4`

baseline：

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`

必须检查：

- frame190-220 重入。
- frame300-340 不被错误 motion hint 长时间拖死。
- frame421 后重入。

### 8.3 通过门槛

候选模型必须同时满足：

- 白衣男视觉不差于 MARS best。
- 黑衣女视觉不差于 MARS v5。
- 不只看 visible 数字。
- `target_identity_id` 恒定。
- `duplicate identity/track = 0`。
- 错绑比 lost 更严重；如果不确定，应输出 `BOUND_UNCERTAIN`，不能假 visible。

## 9. 下一步执行顺序

1. 先修 prediction hint gate，解决 frame250 后预测框乱跑。
2. 保留默认 MARS x0.25。
3. 构建 `balanced256_val64` manifest。
4. 训练 x0.25 large-mix candidate。
5. 跑白衣男/黑衣女 A/B。
6. 若 x0.25 large-mix 不超过 MARS，才考虑 x0.5 准确率探测。
7. 只有两个核心视频都超过 MARS baseline，才考虑更新 runtime config。

