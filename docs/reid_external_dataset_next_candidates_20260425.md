# ReID 外部数据集补充筛选报告 2026-04-25

## 结论

当前本地已有 `Market-1501` 和 `MARS`，但这两者不足以解决本项目的“指定果农遮挡/重入长期身份保持”问题。下一步不要盲目下载所有数据集，建议按优先级补充：

1. **MSMT17**：最值得补充的公开强泛化 ReID 数据，真实 identity label，跨 15 摄像头、室内/室外、长时间光照变化。
2. **Occluded-REID / Partial-REID / Partial-iLIDS**：如果能找到可靠下载，适合补遮挡 ReID，但规模小。
3. **Occluded-DukeMTMC**：技术上适合遮挡，但依赖 DukeMTMC-reID，原图不可直接释放，且 DukeMTMC 存在伦理/撤回风险；不建议作为主训练来源。
4. **LUPerson / LUPerson-NL**：大规模无监督/噪声标签预训练数据，不适合作为直接监督 fine-tune 数据；可作为将来预训练路线，不是当前最小闭环。
5. **Hugging Face 的 Market1501-Background-Modified**：可作为背景鲁棒性实验，但它是 Market 变体，不应替代真实果园身份数据。

最关键仍是：继续做本项目真实身份标注。公开数据只能增强泛化，不能替代目标视频里的真实 `person_id`。

## 本地已有数据

| 数据集 | 本地路径 | 状态 | 用途 |
|---|---|---|---|
| Market-1501 | `D:\orchard_farmer_group1\reid\external_data\market1501` | 已存在 | 通用 image ReID baseline |
| MARS | `D:\orchard_farmer_group1\reid\external_data\mars` | 已存在 | 视频 ReID baseline，当前默认模型来源 |

## 推荐补充数据集

### 1. MSMT17

**推荐级别：高。**

依据：

- MSMT17 来自 PTGAN 论文，目标是解决 ReID 中复杂场景、光照、姿态和 domain gap 问题。
- Hugging Face paper page 摘要记录：MSMT17 原始视频来自 `15-camera network`，包含室内/室外、长时间光照变化，`4,101` annotated identities 和 `126,441` bounding boxes。[来源](https://huggingface.co/papers/1711.08565)
- ST-ReID-Datasets 表也列出 MSMT17：`4101` identities、`15` cameras、`126,441` images。[来源](https://github.com/MSNLAB/ST-ReID-Datasets)

为什么适合本项目：

- 比 Market 更复杂，比 MARS 更大。
- 对光照/姿态/domain gap 更有帮助。
- 有真实 person identity label，能用于监督训练或预训练。

限制：

- 需要确认下载地址和 release agreement。
- 官方 release agreement 存在，下载和使用需要遵守其条款。[MSMT17 release agreement](https://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf)

建议动作：

- 下载后放到：`D:\orchard_farmer_group1\reid\external_data\msmt17`
- 先只做数据完整性扫描和 sampled eval，不直接混训。
- 如果要训练，优先路线是：`MARS x0.25 baseline -> MSMT17/Market/MARS mixed warm-up -> orchard true identity fine-tune`。

### 2. Occluded-REID / Partial-REID / Partial-iLIDS

**推荐级别：中高，前提是下载来源可靠。**

依据：

- 遮挡 ReID survey 指出 occlusion ReID 关注真实遮挡造成的位置错位、尺度错位、噪声信息、缺失信息等问题，并总结了 Partial-ReID、Partial-iLIDS、Occluded-REID、Occluded-DukeMTMC 等遮挡数据集。[来源](https://arxiv.org/abs/2207.14452)

为什么适合本项目：

- 本项目大量错误来自遮挡、重叠、crop 缺失和混人。
- 这些数据集比普通 Market 更接近“半身/遮挡后重识别”的问题。

限制：

- 规模通常较小。
- 下载源分散，license/可用性需要逐个核对。
- 不一定适合直接监督大训练，更适合作为 occlusion sanity/eval 或小比例增强。

建议动作：

- 先找可靠公开下载。
- 成功下载后放到：`D:\orchard_farmer_group1\reid\external_data\occluded_reid_family`
- 用作遮挡专项验证集，不要直接替代果园标注数据。

### 3. Occluded-DukeMTMC

**推荐级别：谨慎。技术上有价值，合规上不建议作为主路线。**

依据：

- Occluded-DukeMTMC GitHub README 说明该数据集用于 occluded person re-id，查询图像和 10% gallery 为遮挡图像。[来源](https://github.com/lightas/Occluded-DukeMTMC-Dataset)
- 但该 README 同时说明：由于 DukeMTMC 的隐私影响，不能释放 Occluded-DukeMTMC 图像，只提供列表，需要用户已有 DukeMTMC-reID zip 才能转换。[来源](https://github.com/lightas/Occluded-DukeMTMC-Dataset)
- Reddit 和公开资料中也长期提到 DukeMTMC 已被撤回/存在使用风险；ST-ReID-Datasets 表中把 DukeMTMC-ReID 下载标记为 `Retracted`。[来源](https://github.com/MSNLAB/ST-ReID-Datasets)

为什么不作为主路线：

- 你的项目要面向真实机器人应用，不应该依赖合规风险高的数据。

建议动作：

- 不主动下载 DukeMTMC。
- 可以参考 Occluded-Duke 的评估思想，但训练数据优先用 MSMT17 + 本地人工标注。

### 4. LUPerson / LUPerson-NL

**推荐级别：中，作为预训练路线，不作为当前监督 fine-tune 数据。**

依据：

- LUPerson GitHub 说明其为大规模无标签 ReID 预训练数据，`4M images`、`over 200K identities`，但 `research only`，禁止商业使用。[来源](https://github.com/DengpanFu/LUPerson)
- Hugging Face 上的 LUPerson-NL 页面说明这是从原项目构建出来的大规模 ReID/行人分析数据，并建议 streaming 方式使用。[来源](https://huggingface.co/datasets/wahdan2003/LUPerson-NL)

为什么暂不作为当前主训练：

- LUPerson 主要是无监督预训练，不是干净人工监督 `person_id`。
- 规模过大，下载和训练成本高。
- 当前项目最缺的是少量但精准的本地真实身份标签。

建议动作：

- 暂不下载全量。
- 如果后续需要更强 backbone，可评估已有 LUPerson 预训练模型，而不是自己从头训。

### 5. Hugging Face Market1501-Background-Modified

**推荐级别：中低。**

依据：

- 该 Hugging Face 数据集保留 `pid` 和 `camid` 字段，明确用于 person ReID，并通过背景替换减少背景依赖。[来源](https://huggingface.co/datasets/ideepankarsharma2003/Market1501-Background-Modified)
- 页面记录规模约 `352,781` rows、`5.08 GB`，字段包含 image、pid、camid。[来源](https://huggingface.co/datasets/ideepankarsharma2003/Market1501-Background-Modified)

为什么有用：

- 我们的视频有大量背景/树/果园纹理干扰，背景弱化训练可能帮助模型少依赖背景。

为什么不是优先：

- 它是 Market 的派生增强，不是新真实身份域。
- 我们已经有原始 Market，本项目当前短板不是缺 Market，而是缺本地真实身份标注。

建议动作：

- 如果要做实验，只做小规模 A/B，不作为默认训练数据。

### 6. PersonX / synthetic ReID

**推荐级别：中低。**

依据：

- ST-ReID-Datasets 表列出 PersonX：`1266` identities、`12` cameras、`45,792` images。[来源](https://github.com/MSNLAB/ST-ReID-Datasets)
- 合成 ReID 文献指出 synthetic datasets 可用于 generalizable ReID，但也强调需要评估 synthetic 与真实数据集排名相关性。[来源](https://arxiv.org/abs/2209.05047)

为什么不是当前优先：

- 合成数据可能提升泛化，但不保证果园真实视频有效。
- 当前最直接收益仍来自本地真实身份标注。

## 不建议作为主路线的数据

| 数据 | 原因 |
|---|---|
| DukeMTMC-reID | 原数据撤回/合规风险高，不建议主动依赖 |
| 只有 person detection bbox 的农业/果园数据 | 没有 `person_id`，不能直接训练 ReID |
| LUPerson 全量 | 太大且非干净监督标签，当前不是最小闭环 |
| 只按衣服属性/文本描述的数据 | 可做辅助，不等价于身份标签 |

## 训练路线建议

### 当前立即路线

1. 继续人工标注本地错误窗口 crop。
2. QA 通过后，从当前 MARS x0.25 checkpoint 做低学习率 fine-tune。
3. 用 `test_video` 和黑衣女生视频做 A/B。

### 外部数据补强路线

1. 补充 MSMT17。
2. 复用本地 MARS + Market + MSMT17 做更稳的 public warm-up。
3. 仍然必须最后接本地 orchard true identity fine-tune。

### 遮挡专项路线

1. 找 Occluded-REID / Partial-REID / Partial-iLIDS 可靠下载。
2. 作为遮挡 eval 或小比例增强。
3. 不用 Occluded-DukeMTMC 作为主训练来源，除非合规问题明确解决。

## 推荐优先级

| 优先级 | 动作 | 是否现在做 |
|---:|---|---|
| 1 | 标完当前 134 张 focused package | 是 |
| 2 | 再导出 2-4 个关键错误窗口标注包 | 是 |
| 3 | QA 后用本地真实身份 fine-tune MARS x0.25 | 是，等标注完成 |
| 4 | 下载 MSMT17 并做 dataset adapter/eval | 建议 |
| 5 | 找 Occluded-REID/Partial-REID 可靠下载 | 建议 |
| 6 | LUPerson/LUPerson-NL 全量预训练 | 暂缓 |

## 对当前问题的直接判断

你的 ReID 弱，不是因为完全缺公开数据，而是因为缺“任务一致”的真实身份标签。公开数据集可以补泛化，但无法替代以下信息：

- 目标人遮挡前后是同一个人。
- 干扰人和目标人相似但不是同一个人。
- 哪些 crop 是 merged/edge-clipped/uncertain，不能进 feature bank 和训练。
- 机器人视角下的远近、背影、侧身、局部遮挡。

因此，公开数据建议作为第二层增强；第一层仍是你正在做的本地人工标注。

