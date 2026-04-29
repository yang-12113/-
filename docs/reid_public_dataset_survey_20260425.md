# ReID 公开数据集调研与训练可用性结论

生成时间：2026-04-25  
项目根目录：`D:\orchard_farmer_group1`

## 1. 结论

当前 ReID 问题不能靠继续使用检测数据训练解决。公开可用的 ReID 身份数据主要是通用行人场景，农业/果园方向公开数据多数是“person detection / tracking”，不是“同一人跨帧身份标签”，不能直接当 ReID 训练集。

本项目本地已有两个可用通用 ReID 数据源：

- `D:\orchard_farmer_group1\reid\external_data\mars`
- `D:\orchard_farmer_group1\reid\external_data\market1501`

建议路线：

1. 短期继续以 MARS / Market-1501 做通用 ReID baseline 与 sanity check。
2. 增加 occlusion / aerial-ground / background-diverse 数据做离线评估或预训练候选，但不要直接默认替换 runtime。
3. 真正解决果园指定果农长期身份保持，必须建立本地果园真实身份标注集；公开数据只能缓解通用表征，不能替代果园身份 fine-tune。

## 2. 本地已有数据

| 数据 | 本地路径 | 当前状态 | 说明 |
|---|---|---|---|
| MARS | `D:\orchard_farmer_group1\reid\external_data\mars` | 已存在并展开 | 本地检查到 `bbox_train`、`bbox_test`、`info`、zip 文件；递归统计约 1,191,087 张 jpg。 |
| Market-1501 | `D:\orchard_farmer_group1\reid\external_data\market1501` | 已存在并展开 | 包含 `bounding_box_train`、`bounding_box_test`、`query`、`gt_query`、`gt_bbox`；递归统计约 68,036 张 jpg。 |

注意：这两个数据集是城市/校园/商场类通用行人 ReID，不是果园工人场景。

## 3. 可用于 ReID 的公开数据集

| 数据集 | 类型 | 身份标签 | 与本项目相关性 | 获取/许可风险 | 结论 |
|---|---|---:|---|---|---|
| MARS | video-based person ReID | 有 | 本地已有；适合验证视频 ReID、tracklet ReID 和 OSNet baseline | 官方页面提供下载；本地已具备 | 可立即用于 baseline / sanity check。 |
| Market-1501 | image-based person ReID | 有 | 本地已有；适合 image ReID sanity check | 官方页面提供下载；本地已具备 | 可立即用于 baseline / cross-dataset check。 |
| MSMT17 | image-based person ReID，更多光照/场景变化 | 有 | 比 Market 更难、更接近跨域泛化需求 | 需要单独下载和许可核对 | 推荐作为下一批通用泛化数据候选。 |
| Occluded-Duke / Occluded-ReID / Partial-ReID / Partial-iLIDS | occluded / partial ReID | 有 | 对遮挡和局部人体 crop 更相关 | DukeMTMC 系列存在隐私和可用性风险；需谨慎 | 可作为论文/评估方向，不建议默认下载 Duke 衍生数据。 |
| AG-ReID.v2 | aerial-ground person ReID | 有 | 视角变化、尺度变化、遮挡、背景复杂，适合补充泛化评估 | GitHub 提供下载；需检查 license | 可作为候选评估集，不是果园 ground robot 场景。 |
| LUPerson | 大规模无监督 ReID 预训练 | 多为无监督/弱监督 | 可提升泛化，但不提供果园身份真值 | 下载体量大，许可需核对 | 仅作为预训练/模型候选，不替代本地身份标注。 |
| Person30K / RandPerson | 大规模泛化/合成 ReID | 有或合成身份 | 可缓解 domain gap，但离果园真实视频仍有差距 | 下载/许可需核对 | 候选，不作为第一优先级。 |

## 4. 农业/果园相关数据

| 数据/论文 | 类型 | 身份标签 | 可下载性 | 对本项目的实际价值 |
|---|---|---:|---|---|
| NREC Agricultural Person Detection Dataset | 农业/果园 person detection | 无 ReID 身份标签 | NREC 页面提供 Box 下载，CC BY-NC 4.0 | 很适合检测器/合并框/边缘截断问题，不适合直接训练 ReID。 |
| ForestPersons | forest / canopy person detection | 无 ReID 身份标签 | Hugging Face gated，CC BY-NC-SA 4.0，约 47.6GB | 适合检测/遮挡鲁棒性，不适合直接做身份 ReID。 |
| FWreID | farm worker ReID | 有，论文称 240 workers / 4,464 images | 只找到论文摘要，未确认公开下载 | 最接近项目需求；如果能拿到数据，是第一优先级农业 ReID 候选。 |
| DeepDIMP-ReID orchard transportation robot paper | 果园跟随系统实验数据 | 论文描述有目标与干扰者设置 | 未确认公开视频/数据下载 | 证明果园场景需要 ReID + 保守身份判断；不能直接作为训练数据。 |

## 5. 为什么农业检测数据不能直接训练 ReID

ReID 训练需要 `person_id` 是人工确认的真实身份，并且同一身份跨多个 frame / segment / occlusion / reentry。检测数据只有 `person` 框，不知道两个框是不是同一个人。

错误做法：

- 用图片文件名当 `person_id`。
- 用同一帧/同一图的多个框当同一身份。
- 用 detection track_id 当长期 identity。
- 只用单 source / 单片段身份做 val，然后把高 mAP 当真实 ReID。

这些做法会把“检测分类”伪装成“身份识别”，项目之前的 orchard smoke 训练问题就是这类语义错误。

## 6. 推荐训练路线

### 阶段 A：不训练，先做本地 baseline 验证

使用本地 MARS 和 Market-1501：

- 验证当前 OSNet/MARS x0.25 backend 的 embedding 维度、norm、rank/mAP sanity。
- 对现有果园视频 crop 做 cross-domain similarity 分布分析。
- 输出：`MARS/Market baseline report`、`orchard crop similarity report`。

### 阶段 B：准备果园 ReID 标注包

从以下视频抽样：

- `C:\Users\ASUS\Desktop\test_video.mp4`
- `D:\数据测试集\*.mp4`
- 项目已有 orchard / mp4 detector test 结果。

manifest 必须至少包含：

```csv
source_video,frame_index,bbox_xyxy,person_id,segment_id,camera_id,reviewer,quality_flags
```

QA 必须拒绝：

- 单 source pid。
- 同帧多人同 pid。
- 只有 detection label、没有真实 person_id 的样本。
- val 集中 person_id 只来自单帧/单片段。

### 阶段 C：训练前 gate

训练前最低建议：

- 真实身份数：至少 20-50 个，越多越好。
- 每个身份：至少 3 个时间段或遮挡前后片段。
- 每个身份：包含正常、遮挡、转身、离画/重入 crop。
- 保留 hard negative：相似衣服、同框多人、合并框边界样本。

如果达不到这些条件，不建议训练；先继续标注。

## 7. 推荐优先级

1. 立即使用本地 MARS / Market-1501 做 ReID baseline 评估，不直接改 runtime 默认。
2. 尝试联系或获取 FWreID；这是目前搜索到最贴近“农场工人 ReID”的公开论文数据，但未确认可下载。
3. 下载/评估 AG-ReID.v2 或 MSMT17 作为泛化候选，但它们不是果园真实域。
4. 使用 NREC / ForestPersons 改善 detector/crop 风险分析，不把它们当 ReID identity 数据。
5. 开始本地果园身份标注，这是治本路线。

## 8. 参考来源

- MARS official project: https://zheng-lab-anu.github.io/Project/project_mars.html
- Market-1501 official project: https://zheng-lab-anu.github.io/Project/project_reid.html
- MSMT17 paper summary / PTGAN: https://huggingface.co/papers/1711.08565
- Torchreid documentation: https://kaiyangzhou.github.io/deep-person-reid/user_guide.html
- ForestPersons dataset card: https://huggingface.co/datasets/etri/ForestPersons
- NREC Human Detection and Tracking in Agriculture: https://www.nrec.ri.cmu.edu/solutions/agriculture/human-detection-and-tracking/
- AG-ReID.v2 official repository: https://github.com/huynguyen792/AG-ReID.v2
- Farm Workers ReID paper abstract: https://elibrary.asabe.org/abstract.asp?aid=55628&t=2&redir=&redirType=
- DukeMTMC privacy/discontinuation context: https://exposing.ai/duke_mtmc/
