# ReID Public3 失败根因与 runtime 修复记录 2026-04-26

## 1. 结论

Public3 `Market+MARS+MSMT17 balanced64` 训练模型不能替换当前默认 `MARS x0.25` runtime baseline。

原因不是训练没有跑完，而是训练后模型在果园白衣男目标上把错误人物给出过高 appearance，相当于 embedding 排序本身不稳。runtime 只靠阈值或空间分不能根治这个问题；空间和运动只能辅助，不能替代 ReID 外观证据。

当前默认仍应保留：

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`

默认 checkpoint：

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

Public3 checkpoint 只能作为 A/B candidate：

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.public3_maxperf_20260425.json`

## 2. 训练量与模型退化判断

MARS x0.25 warmup 训练数据规模：

- 报告：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup_report.json`
- `train_rows = 478772`
- `train_ids = 562`
- `num_train_cams = 6`

Public3 maxperf 训练数据规模：

- 报告：`D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_report.json`
- `train_rows = 78978`
- `train_ids = 2354`
- `num_train_cams = 27`
- 训练日志：`D:\orchard_farmer_group1\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_train.log`
- final val：`mAP = 37.4%`, `Rank-1 = 55.6%`, `Rank-5 = 71.5%`

判断：

- Public3 身份数更多，但每个身份样本被 `balanced64` 限制，训练总 crop 只有 MARS warmup 的约 16.5%。
- Public3 public-val 指标不等于果园视频 target 正确率。
- 更少的每身份样本、更混杂的数据域和没有果园 hard-negative 验证，会导致 embedding 在果园白衣男相似衣着/遮挡场景中更容易错认。
- 因此“训练量少很多会不会变差”的答案是：会，而且本次已经在白衣男视频上实证变差。

## 3. Runtime 根因

### 3.1 已确认问题

文件：

`D:\orchard_farmer_group1\reid\runtime\identity_manager.py`

问题 1：旧 `current_track_id` 在经历 `BOUND_UNCERTAIN` 后，仍可能用较低 hold threshold 重新变成 `BOUND_VISIBLE`。

修复：

- 只有 `lost_age == 0` 时允许低门槛 hold 当前短时 track。
- 只要进入过 uncertainty/lost，旧 track 必须走 rebind/reentry 的严格确认路径。

问题 2：遮挡后 reentry 使用 `effective_score = appearance + spatial + quality`，空间分可能把外观证据不足或外观不拉开差距的错误候选推成 target。

修复：

- `spatial_reentry_appearance_thresh` 从 `0.64` 提升到 `0.68`。
- 增加候选间 appearance margin 检查，默认 `0.08`。
- 多人候选存在时，空间 proximity 不能覆盖 ReID appearance ambiguity。

这些属于 runtime 防错/部分治本，不等于 Public3 模型已经可用。

## 4. A/B 结果

### 4.1 test_video 白衣男

| 版本 | visible | uncertain | lost | prediction | 关键判断 |
|---|---:|---:|---:|---:|---|
| MARS old best `mp4_detector_test_reid_bytetrack_bridge_prediction_v1` | 245 | 194 | 3 | 197 | 用户认可的最好版本 |
| Public3 old | 343 | 99 | 0 | 99 | 数值更好但视觉错绑，不能用 |
| Public3 holdfix | 341 | 101 | 0 | 101 | 只修旧 track hold，不足 |
| Public3 reentryfix | 325 | 117 | 0 | 117 | 压掉部分错误重入，但仍不够 |

关键日志证据：

- Public3 old frame 298：`track=2`, `appearance=0.665`, `spatial=0.916`, `effective=0.749`，被错误 reentry。
- Public3 reentryfix frame 298：同一候选被压回 `BOUND_UNCERTAIN`。
- Public3 reentryfix frame 314：`track=5`, `appearance=0.760`, `spatial=0.844`, `effective=0.799`，仍被 reentry，说明模型本身已把错误候选打得太像 target。

Public3 白衣男输出：

`D:\orchard_farmer_group1\reid\runtime\results\ab_public3_maxperf_mp4_detector_test_reentryfix_20260426\public3_reentryfix_mp4_detector_test_overlay.mp4`

### 4.2 黑衣女

| 版本 | visible | uncertain | lost | prediction | 关键判断 |
|---|---:|---:|---:|---:|---|
| MARS hypothesis v5 | 324 | 139 | 35 | 144 | 现有强 baseline |
| Public3 old | 189 | 280 | 29 | 279 | 用户视觉认为可接受，但自动 visible 偏少 |
| Public3 reentryfix | 188 | 281 | 29 | 280 | 与 Public3 old 基本一致 |

Public3 黑衣女输出：

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_public3_maxperf_a1dd599e6852fca89e0102959620048d_black_female_reentryfix_20260426\public3_reentryfix_black_female_overlay.mp4`

## 5. 为什么不能靠继续调阈值解决

白衣男错误候选已经出现：

- `appearance_score >= 0.76`
- `spatial_score >= 0.84`
- `quality_score` 看起来正常

这种情况下，阈值再调高会同时伤害真实重入，例如黑衣女和其它遮挡后目标；阈值调低则会错绑。根因是 embedding 对果园目标/相似衣着 hard negative 的区分不足，而不是单一阈值点。

## 6. 是否需要重新大规模训练

需要重新设计训练，但不建议继续重复当前 Public3 balanced64 方案。

如果目标是超过 MARS x0.25，下一轮训练应满足：

1. 不再把 MARS 样本压得过少，至少恢复更大比例 MARS imageized 数据。
2. Public 数据集可以继续用，但需要分阶段训练或更合理采样，而不是简单三库混合 balanced64。
3. 增加 occlusion / hard-negative 公开数据或本地果园 hard-negative 验证集。
4. 训练前先固定果园视频 A/B 验收，不允许只看 public val mAP。
5. 不使用 24 张/2 身份 orchard 小包继续训练，那只能证明链路，不足以提升模型。

建议下一轮不是“盲目更大”，而是：

- 先做 `MARS-large + Market + MSMT17` 更大采样训练；
- 保留 MARS x0.25 作为 teacher/baseline；
- 每个 epoch 或 checkpoint 后跑固定 orchard A/B；
- 只有白衣男和黑衣女同时优于 MARS old best，才允许候选升级。

## 7. 当前保留/禁止

建议保留：

- `identity_manager.py` 中遮挡后 reentry 的 appearance/margin gate，作为 runtime 防错。
- 默认 runtime 继续使用 MARS x0.25。
- Public3 checkpoint 作为实验 A/B，不作为默认。

禁止：

- 把 Public3 当前模型写入 `runtime_checkpoint_config.json`。
- 只因为 `visible` 数字更高就认为模型更好。
- 继续拿 24 张 orchard 小标注包反复训练。
- 用简单阈值强行把白衣男视频调好。

