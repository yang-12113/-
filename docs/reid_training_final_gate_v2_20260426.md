# ReID 训练最终门禁 v2 说明

## 1. 当前结论

当前默认 runtime 模型仍保持为 MARS x0.25：

`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

本轮没有替换默认模型，也没有改 `runtime_checkpoint_config.json`。新训练只允许作为候选，必须先通过 public 分源评估和白衣男/黑衣女 A/B 后才能考虑推广。

## 2. 已修复的训练风险

- Market1501 junk/distractor 清理：`0000/-1` 不再进入组合 val。
- 数据门禁补强：检查 train/val image path overlap、source-original-id overlap、Market junk count、source rows/IDs、single-camera ID。
- 评估补强：新增 source-specific evaluator，支持 `aggregate/mars/market1501/msmt17_mirror` 的 mAP、Rank-1、Rank-5、Rank-10、Rank-20。
- 训练记录补强：`reid_train_osnet.py` 支持 `metrics.jsonl` 和 `live_status.json`。
- 续训语义补强：新增 `--resume-checkpoint`，恢复 model、optimizer、scheduler、epoch；`--init-checkpoint` 只用于初始化。
- A/B 防误用：新增显式 checkpoint 矩阵脚本，不再自动猜 latest checkpoint。

## 3. Clean manifest 状态

目录：

`D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_clean_eval_20260426`

关键文件：

- `train.csv`
- `val.csv`
- `combined_summary.json`
- `manifest_integrity_report.json`
- `data_quality_deep_audit.json`

当前统计：

| 项目 | 数值 |
|---|---:|
| train rows | 290359 |
| train IDs | 2354 |
| val rows | 52096 |
| val IDs | 2832 |
| train/val image overlap | 0 |
| train/val source-original-id overlap | 0 |
| Market1501 train junk rows | 0 |
| Market1501 val junk rows | 0 |

分源：

| source | train rows | train IDs | val rows | 备注 |
|---|---:|---:|---:|---|
| MARS | 245799 | 562 | 1168 | 主视频域来源 |
| Market1501 | 12936 | 751 | 13218 | val 已排除 2798 行 junk |
| MSMT17 mirror | 31624 | 1041 | 37710 | experimental mirror，继续作为补充，不作为单独结论 |

仍存在 warning，不是训练阻断项：

- Market1501 有少量 `<4 images` train ID，RandomIdentitySampler 会重复采样。
- MARS/MSMT 有 single-camera train ID。
- MSMT17 mirror 是 experimental 数据源。
- MSMT17 mirror 有极端 aspect crop，需要通过后续 A/B 判断是否有副作用。

## 4. 已验证的轻量检查

已通过：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe -m py_compile `
  scripts\build_reid_mars_heavy_manifest.py `
  scripts\check_reid_training_manifest.py `
  scripts\audit_reid_training_data_quality.py `
  scripts\reid_train_osnet.py `
  scripts\evaluate_reid_checkpoint_sources.py
```

已通过 dry-run：

- batch train 128
- batch test 256
- workers 6
- pin_memory disabled
- osnet_x0_25
- MARS x0.25 init checkpoint

已通过 true resume dry-run：

- checkpoint：`model.pth.tar-20`
- 恢复字段：`state_dict`、`optimizer`、`scheduler`、`epoch=20`

已通过 source eval smoke：

- checkpoint：epoch20
- source：MARS only
- mAP：72.17
- Rank-1：77.78
- Rank-5：87.30
- Rank-10：92.06
- Rank-20：93.65

## 5. 训练命令

先跑 1 epoch smoke，确认 batch 128 稳定：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_clean_x025_smoke128_20260426.ps1
```

如果 smoke 因 CUDA OOM 失败，依次降低：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_clean_x025_smoke128_20260426.ps1 -BatchSizeTrain 96 -BatchSizeTest 256
```

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_clean_x025_smoke128_20260426.ps1 -BatchSizeTrain 64 -BatchSizeTest 256
```

smoke 通过后跑 full 训练：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_clean_x025_full_20260426.ps1
```

查看训练日志：

```powershell
Get-Content D:\orchard_farmer_group1\reid\outputs\logs\mars_heavy_clean_x025_full_20260426_train.log -Wait -Tail 80
```

查看 GPU：

```powershell
nvidia-smi -l 2
```

查看实时状态 JSON：

```powershell
Get-Content D:\orchard_farmer_group1\reid\outputs\mars_heavy_clean_x025_full_20260426\live_status.json -Wait
```

## 6. 训练后评估

full 脚本默认会在训练结束后运行分源 checkpoint 评估，输出：

- `D:\orchard_farmer_group1\reid\outputs\mars_heavy_clean_x025_full_20260426\metrics.jsonl`
- `D:\orchard_farmer_group1\reid\outputs\mars_heavy_clean_x025_full_20260426\source_metrics.jsonl`
- `D:\orchard_farmer_group1\reid\outputs\mars_heavy_clean_x025_full_20260426\source_eval\*.json`

如果需要单独补跑分源评估：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\evaluate_reid_saved_checkpoints_sources_20260426.ps1
```

## 7. 果园 A/B 命令

训练候选不能直接替换默认。必须跑显式 checkpoint A/B：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\run_reid_checkpoint_ab_matrix_20260426.ps1
```

只跑指定 checkpoint 示例：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\run_reid_checkpoint_ab_matrix_20260426.ps1 -Labels ep20
```

输出：

`D:\orchard_farmer_group1\reid\runtime\results\ab_reid_checkpoint_matrix_20260426`

汇总：

`D:\orchard_farmer_group1\reid\runtime\results\ab_reid_checkpoint_matrix_20260426\ab_matrix_summary.csv`

## 8. Promotion gate

任何新模型只有同时满足以下条件，才允许进入候选 runtime config：

- public aggregate 和 source-specific 指标不出现明显退化。
- 白衣男 `test_video.mp4` 不低于 MARS x0.25，尤其 frame250 后 prediction 不乱跑、frame320 后不误锁。
- 黑衣女 `a1dd...mp4` 不退化。
- `target_identity_id` 不乱变。
- duplicate identity/track 为 0。
- feature-bank suppression/probation 事件能证明可疑 crop 没有污染目标记忆。
- 人工 overlay 视频通过。

不满足以上条件时，模型只归档，不修改默认配置。
