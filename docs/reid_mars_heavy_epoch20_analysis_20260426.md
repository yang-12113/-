# ReID MARS-heavy Epoch20 训练检查与下一版方案

生成时间：2026-04-26

## 1. 结论

当前 `mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426` 到 epoch20 有小幅 public val 提升，但不足以证明它能替换默认 MARS x0.25。

核心判断：

- 训练没有崩，epoch20 checkpoint 已正常写出。
- public val 从 epoch15 到 epoch20 有小幅改善，但幅度不大。
- 当前训练目标、验证集构成、最终果园视频目标不完全一致，因此不能只看 public aggregate mAP/Rank-1。
- 当前 run 是从 epoch5 权重继续训练，不是真正恢复 optimizer/scheduler state；它适合作为补救训练，不适合作为长期标准训练流程。
- 下一版训练必须先修评估设计，再谈加速和扩大模型。

## 2. 本轮证据

训练日志：

- `D:\orchard_farmer_group1\reid\outputs\logs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426_train.log`

检查点：

- `D:\orchard_farmer_group1\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426\model\model.pth.tar-5`
- `D:\orchard_farmer_group1\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426\model\model.pth.tar-10`
- `D:\orchard_farmer_group1\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426\model\model.pth.tar-15`
- `D:\orchard_farmer_group1\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_continue_safe_from_ep5_20260426\model\model.pth.tar-20`

Public val 指标：

| epoch | mAP | Rank-1 | Rank-5 | Rank-10 | Rank-20 |
|---:|---:|---:|---:|---:|---:|
| 5 | 22.8 | 34.5 | 44.9 | 50.0 | 55.7 |
| 10 | 22.6 | 34.3 | 45.0 | 50.7 | 56.1 |
| 15 | 22.6 | 34.4 | 45.7 | 50.9 | 56.8 |
| 20 | 23.3 | 36.1 | 46.8 | 52.7 | 58.5 |

训练过程：

- epoch20 末尾平均 `loss_t=0.1207`、`loss_x=2.1162`、`acc=85.0171`。
- epoch21 已开始，学习率从 `0.000150` 降到 `0.000015`。
- `pin_memory` 已禁用后，未再看到 Windows shared memory error 1455。

## 3. 数据与验证设计问题

训练 CSV：

- `D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16\train.csv`
- 290,359 rows，2,354 IDs。
- MARS：245,799 rows，562 IDs，median 512 samples/ID。
- Market1501：12,936 rows，751 IDs，median 15 samples/ID。
- MSMT17 mirror：31,624 rows，1,041 IDs，median 25 samples/ID。

验证 CSV：

- `D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16\val.csv`
- 52,112 rows，2,833 IDs。
- MARS：1,168 rows，63 IDs。
- Market1501：13,234 rows，751 IDs。
- MSMT17 mirror：37,710 rows，2,019 IDs。

问题：

- 训练是 MARS-heavy，但验证按 identity/query 数量更偏 Market/MSMT。
- aggregate mAP/Rank-1 主要反映混合 public split，不直接反映果园视频目标。
- `reid_train_osnet.py` 的 `build_reid_splits()` 每个 val identity 只取第一 camera 的第一张作为 query，gallery 取其它 camera；这不是 Market/MSMT/MARS 官方 query/gallery 协议，也不是果园 runtime 协议。
- `Market1501` 中 `original_pid` 记录来自中间 CSV 的 remap pid，不等于文件名真实 pid；用于审计时容易误判 train/val identity 关系。

## 4. 速度与硬件利用

当前观察：

- RTX 4060 Laptop 8GB，训练时显存约 2.7GB/8GB。
- 训练 batch 为 96，`batch-size-test=192`，workers=6，`pin_memory=False`。
- 采样 GPU util 约 18%-40%，没有吃满。
- 主要瓶颈不是显存，而是小模型 x0.25 + Windows DataLoader/CPU eval。
- public eval 使用 Python CMC/mAP，日志显示 Cython eval 不可用，验证阶段偏慢。

可安全加速的方向：

- 下一版先做 fast eval，不要每 5 epoch 都跑完整 38k gallery。
- 增加 source-specific fast eval，只在候选 checkpoint 上跑 full eval。
- 训练 batch 可尝试 128，但必须先单 epoch smoke；不要直接改到 192/256。
- `pin_memory` 不建议当前恢复，之前 Windows shared memory 已经出过 1455。

## 5. 当前方案是否设计错误

不是完全错误，但有三处需要修正：

1. 训练配方方向只解决了一半。

MARS-heavy 对视频连续性是合理方向，但 Market/MSMT 的混合验证不能证明果园 runtime 变强。epoch20 的 public val 小涨，也不能证明白衣男问题解决。

2. 验证设计不够严格。

当前 aggregate val 既不是官方 split，也不是 orchard runtime A/B。下一步必须同时输出：

- MARS-only public eval。
- Market-only public eval。
- MSMT-only public eval。
- orchard white-male A/B。
- orchard black-female A/B。

3. 续训方式不标准。

当前是从 epoch5 权重加载，不恢复 optimizer/scheduler。下一版需要真正 resume，或者明确写成 fine-tune-from-checkpoint，不把它当连续 epoch。

## 6. 文献/官方对照结论

参考资料：

- Ultralytics tracking docs: https://docs.ultralytics.com/modes/track/
- ByteTrack paper: https://arxiv.org/abs/2110.06864
- BoT-SORT paper: https://arxiv.org/abs/2206.14651
- OSNet paper: https://arxiv.org/abs/1905.00953

结论：

- ByteTrack 用低分检测降低遮挡下 missing/fragmentation，但它仍是短时 MOT，不解决长期指定身份。
- BoT-SORT 的 motion + appearance + camera motion compensation 思路适合做 tracker A/B，但不应直接替换正式主线。
- OSNet 是合理 ReID backbone，但 x0.25 容量有限；继续堆 epoch 不一定解决白衣男这种 domain/appearance 问题。
- ReID 训练必须以真实 identity 泛化和 runtime A/B 为准，不能只看 public aggregate val。

## 7. 新方案

### 阶段 1：停止盲训，先做 checkpoint A/B

建议先不要继续跑满 45 epoch。epoch20 已经是当前 run 的关键分界点，因为 LR 刚下降。

需要评估：

- default MARS x0.25。
- epoch5。
- epoch10。
- epoch15。
- epoch20。

每个 checkpoint 都必须跑：

- `C:\Users\ASUS\Desktop\test_video.mp4` 白衣男。
- `D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4` 黑衣女。

通过标准：

- 白衣男不能比 default MARS 差。
- 黑衣女不能回退。
- visible/lost 不能只靠错误 BOUND_VISIBLE 提升。
- frame250 后 prediction 不能被错误候选拖走。
- frame320 后不能错误锁别人。

### 阶段 2：修训练评估脚本

修改目标：

- `scripts\reid_train_osnet.py`
  - 增加真正 `--resume-checkpoint`，恢复 optimizer/scheduler。
  - 增加 source-specific eval 输出。
  - 增加 fast eval gallery cap。
  - report 中写入每个 source 的 mAP/Rank。

- `scripts\build_reid_mars_heavy_manifest.py`
  - Market1501 原始 identity 从文件名解析，不再依赖中间 CSV pid。
  - 生成 official-like split audit。
  - 增加 `exclude_junk_pid` 检查，避免 `0000/-1` 之类 junk 误入训练或验证。

### 阶段 3：下一版训练

S1：x0.25 clean-eval 版。

- 模型：`osnet_x0_25`。
- 初始化：当前默认 MARS x0.25。
- 数据：MARS-heavy，Market/MSMT 作为正则补充。
- batch：先 128 smoke，失败则 96。
- pin_memory：保持 disabled。
- max epoch：30，不先跑 45。
- eval：
  - fast eval every 5。
  - full eval at 10/20/30。
  - orchard A/B at 10/20/30。

S2：x0.5 容量探针。

- 只有 S1 的 epoch20 或 epoch30 明确优于 MARS 后再跑。
- 目标是验证容量是否解决白衣男。
- 必须同步测 FPS/latency，不能只看 ReID mAP。

S3：公开数据继续加大不是优先。

如果没有真实果园 identity 标签，继续堆 public dataset 不能保证解决白衣男。更大的 public training 只能作为泛化 warm-up，不能替代果园身份标注。

## 8. 下一步执行建议

立即执行：

1. 等 epoch20 checkpoint 保存后停止当前训练，避免继续浪费到 45 epoch。
2. 跑 checkpoint A/B matrix。
3. 如果 epoch20 不优于 default MARS，则默认仍保留 MARS x0.25。
4. 实施训练脚本修正，再启动 clean-eval S1。

不建议：

- 不建议把 epoch20 直接换进 runtime 默认。
- 不建议继续原样跑到 45 epoch。
- 不建议只因为 public val 从 22.6 到 23.3 就认为训练成功。
- 不建议现在直接上 x1.0 大模型；先用 x0.5 做容量探针。

