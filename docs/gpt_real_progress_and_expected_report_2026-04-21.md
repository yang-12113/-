# Latest Detector Real Progress And Expected Report (2026-04-21)

## 1. 当前 detector 真实状态

当前 detector 最新赢家模型已经明确，不需要再做“候选是谁”的判断。

- current candidate run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- current candidate model: `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
- previous trusted baseline run: `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- `ready_for_default_use = true`

当前训练与验证状态：

| 项目 | 当前状态 | 证据文件 |
| --- | --- | --- |
| 训练完成度 | 已完整跑完 `35/35` | `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv` |
| best row 与 last row | `best row == last row` | `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv` |
| 训练起点 | 从 old baseline `...v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt` 起训 | `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\args.yaml` |
| 训练协议 | `imgsz=896`、`batch=4`、`optimizer=AdamW`、`lr0=0.001`、`warmup_epochs=2.0`、`cos_lr=true`、`close_mosaic=10`、`workers=4`、`cache=disk` | `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\args.yaml` |
| official val | 已完成，同协议结果已落盘 | `D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json` |
| strict compare | 已完成，candidate 胜过旧 baseline | `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json` |
| runtime 默认候选 | 已切到 current candidate | `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json` |
| handoff 默认候选 | 已切到 current candidate | `D:\orchard_farmer_group1\docs\detector_handoff_entry.json` |

当前关键指标：

| 指标来源 | Precision | Recall | mAP50 | mAP50-95 | 证据文件 |
| --- | ---: | ---: | ---: | ---: | --- |
| 训练末轮 | 0.81359 | 0.84739 | 0.89019 | 0.59996 | `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv` |
| official val | 0.810815 | 0.843399 | 0.889310 | 0.598432 | `D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json` |
| strict compare delta (candidate - baseline) | -0.019158 | +0.059227 | +0.034125 | +0.053756 | `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json` |

结论：

- detector 训练已经完成，不存在“还没跑完”的问题。
- official val 已完成，不是手工估计。
- strict compare 已完成，当前赢家仍是 `orchard_person_v7_clean_dedup_industrial_ft35_8963`。
- 当前真正缺的不是再训，而是 predict 验证、回归整理、working baseline 快照和交付收口。

## 2. 默认入口与脚本分裂

当前代码入口不是完全统一状态，必须把“哪些脚本已经切到 current candidate、哪些仍在 old baseline”明确写给后续 GPT。

| 入口/文件 | 当前默认指向 | 状态判断 | 证据文件 |
| --- | --- | --- | --- |
| runtime entry | current candidate | 已切到 latest model | `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json` |
| handoff entry | current candidate | 已切到 latest model | `D:\orchard_farmer_group1\docs\detector_handoff_entry.json` |
| `export_video_detection_json.py` | current candidate `best.pt` | 已切到 latest model | `D:\orchard_farmer_group1\scripts\export_video_detection_json.py` |
| `detector_mainline_common.py` | `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896` | 仍停在 old baseline | `D:\orchard_farmer_group1\scripts\detector_mainline_common.py` |
| `freeze_from_official_val.py` | 跟随 `CURRENT_MAINLINE_RUN` | 默认链仍停在 old baseline | `D:\orchard_farmer_group1\scripts\freeze_from_official_val.py` |
| `bucket_orchard_frames_dense.py` | 跟随 `CURRENT_MAINLINE_MODEL` | 默认也仍吃 old baseline | `D:\orchard_farmer_group1\scripts\bucket_orchard_frames_dense.py` |
| `run_official_val.py` | 无默认 current candidate | 通用 CLI，必须显式传 `--model --data` | `D:\orchard_farmer_group1\scripts\run_official_val.py` |
| `run_val_dump.py` | 无默认 current candidate | 通用 CLI，必须显式传 `--model --data` | `D:\orchard_farmer_group1\scripts\run_val_dump.py` |
| `train_industrial_sprint.py` | old baseline 起训 industrial run | 历史训练入口，不是当前 latest model 入口 | `D:\orchard_farmer_group1\scripts\train_industrial_sprint.py` |
| `train_detector_mainline.py` | 更早的 `v4_hard` base | 并非 current candidate 入口 | `D:\orchard_farmer_group1\scripts\train_detector_mainline.py` |

这里的真实结论是：

- “当前默认模型已统一”这句话不能成立。
- 能成立的只有：runtime/handoff/export 已切到 current candidate，但 `detector_mainline_common.py`、`freeze_from_official_val.py`、`bucket_orchard_frames_dense.py` 仍残留 old baseline 默认链。
- 所以后续动作必须显式传入 latest model，不能偷懒依赖 `CURRENT_MAINLINE_MODEL`。

## 3. predict gap 真实状态

`D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` 已明确告诉我们：predict 验证链没有收口。

当前 index 状态：

| 项目 | 状态 | 证据文件 |
| --- | --- | --- |
| `candidate_model` | `true` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `conf025_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `conf030_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `conf036_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `orchard_video_conf030_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `frames_dense_conf030_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `car_video_conf030_dir` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |
| `all_predict_targets_ready` | `false` | `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` |

当前已经能从仓库确认的真实素材路径：

- orchard video: `D:\orchard_farmer_group1\samples\orchard_video.mp4`
- frames dense: `D:\orchard_farmer_group1\raw\orchard_mining\frames_dense`
- car video: `D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi`

这些路径都已存在，不需要再问人确认。

当前 predict index 的真实刷新入口也已经存在：

- `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py`

所以后续 GPT 不能再把以下事项写成“待确认”：

- orchard_video / frames_dense / car_video 的素材路径
- strict compare 的脚本入口
- predict index 的刷新脚本

## 4. generic 计划与真实状态的差异

下面这些点是那份 generic 计划里仍然模糊、但现在已经可以被真实仓库状态修正的部分：

| generic 计划里的说法 | 真实状态 | 证据文件 |
| --- | --- | --- |
| strict compare 生成方式待确认 | 已有真实脚本 `compare_current_candidate_vs_baseline.py` | `D:\orchard_farmer_group1\scripts\compare_current_candidate_vs_baseline.py` |
| predict index 生成方式待确认 | 已有真实脚本 `finalize_detector_predict_index.py` | `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py` |
| orchard / frames_dense / car_video 路径待人工补充 | 三条路径都已能从仓库确认且真实存在 | `D:\orchard_farmer_group1\samples\orchard_video.mp4`、`D:\orchard_farmer_group1\raw\orchard_mining\frames_dense`、`D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi` |
| 还需要决定是否继续训练 | 当前 latest model 已是严格比较赢家，本轮固定不训练 | `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json` |
| working baseline 快照可能已经有了 | 当前该目录不存在 | `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963` |

这意味着后续 GPT 不应该再把重点放在“要不要继续开训练分支”，而应该放在：

1. working baseline 快照
2. detector 默认入口审计
3. conf030 的 3 路 predict 收口
4. orchard 回归与交付材料整理

## 5. ReID 真实状态

ReID 只作为状态说明写入，不进入当前 detector 主执行链。

| 项目 | 当前状态 | 证据文件 |
| --- | --- | --- |
| manifest 样本数 | `249` 张 crop | `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json` |
| unique IDs | `169` | `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json` |
| ids with single sample | `136` | `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json` |
| train / val rows | `221 / 28` | `D:\orchard_farmer_group1\reid\data\splits\split_stats.json` |
| train / val id overlap | `0` | `D:\orchard_farmer_group1\reid\data\splits\split_stats.json`、`D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json` |
| dataset check | 无缺列、无缺图、无 path overlap | `D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json` |
| 训练入口 | 已有 `reid_train_osnet.py`，目标模型 `osnet_x0_25` | `D:\orchard_farmer_group1\scripts\reid_train_osnet.py` |
| 训练准备状态 | `dry_run` 失败，阻塞在 `No module named 'torchreid'` | `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json` |
| checkpoint | 当前没有任何 `.pth/.pt/.ckpt` 训练产物 | 仓库扫描结果 |

ReID 的真实结论只能写成：

- 数据准备基本完成。
- 训练入口已经写好，目标是 `osnet_x0_25`。
- 但当前并没有真正开始训练，也没有可用 checkpoint。
- 所以不能写成“已经用了 OSNet”或“ReID 已进入训练阶段”。

## 6. 现在该做什么

本轮固定不训练，后续动作全部围绕 latest model 的“交付收口”展开。

建议 GPT 后续执行时按下面顺序展开，而且优先写代码脚本，不要把脏活留给人工：

1. **创建 working baseline snapshot**
   - 目标目录：`D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\`
   - 固定复制：`best.pt`、`last.pt`、`args.yaml`、`results.csv`、official val JSON、strict compare JSON、runtime entry、handoff entry、predict index、freeze manifest
   - 不能手工复制，应该用脚本自动做
2. **自动生成 detector entry audit**
   - 生成一份专门记录默认 run/model 分裂状态的 Markdown
   - 必须覆盖 `detector_mainline_common.py`、`freeze_from_official_val.py`、`bucket_orchard_frames_dense.py`、`export_video_detection_json.py`、`run_official_val.py`、`run_val_dump.py`
3. **只补 conf030 的 3 路 predict**
   - orchard_video
   - frames_dense
   - car_video
   - 固定显式使用 `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
   - 不能依赖 `CURRENT_MAINLINE_MODEL`
4. **predict 跑完就自动刷新 index**
   - 用 `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py`
   - 不要再人工改 JSON
5. **自动生成 orchard 回归种子包**
   - 至少生成初版 `orchard_regression_manifest.csv`
   - 先把 conf030 结果收进可回归、可复核的结构，而不是继续散乱人工看图
6. **最后再收口 delivery docs**
   - freeze note
   - delivery readme
   - speed smoke
   - 如需导出，只做当前 baseline 的 `.pt -> onnx smoke`，并明确 `onnx_smoke_only=true`

已完成 / 未完成 / 已知阻塞汇总：

- 已完成：
  - latest detector candidate 已确定
  - 训练已跑满 35/35
  - official val 已完成
  - strict compare 已完成
  - runtime/handoff 已指向 current candidate
- 未完成：
  - working baseline snapshot
  - detector entry audit 文档
  - conf030 三路 predict
  - predict index 收口
  - orchard 回归种子包
  - delivery readme / freeze note / speed smoke 收口
- 已知阻塞：
  - 默认入口仍有 old baseline 残留
  - predict index 尚未补齐
  - ReID 训练缺 `torchreid`

## 7. 做完后的期望状态

本轮不训练，所以“提升”只按交付成熟度、可复现性、验收完整度来写，不承诺 detector 指标继续上涨。

| 项目 | 当前状态 | 做完后的目标状态 |
| --- | --- | --- |
| working baseline snapshot | `0` | `1` |
| detector entry audit | `0` | `1` |
| conf030 predict coverage | `0/3` | `3/3` |
| predict index completeness | 只有 `candidate_model=true`，其它关键目录都没补 | `candidate + orchard_video + frames_dense + car_video` 全部进入规范索引 |
| orchard regression manifest | `0` | `1` |
| delivery docs | partial | complete |
| default entry consistency | split | explicitly audited and partially unified |
| detector delivery maturity | `55%~60%` | `80%~85%` |

进一步的保守预期：

- 如果后续再完成默认入口统一、freeze/readme 全量收口，第一组 detector 的交付成熟度可以接近 `90%`。
- 本轮不训练，所以 detector 指标默认写 `不承诺新增收益`。
- ReID 本轮也不追求“可用模型”，只追求“阻塞说明完整、后续边界清晰”。

给后续 GPT 的一句总裁决：

> 不再训练；直接围绕 latest detector model 做 working baseline 快照、predict 收口、entry audit、回归种子包和交付文档，先把赢家模型做成可复现、可验收、可交付的 baseline。
