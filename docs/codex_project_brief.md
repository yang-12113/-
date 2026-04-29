# Codex 项目理解报告

生成时间：2026-04-24  
审计范围：`D:\orchard_farmer_group1` 本地文件树。  
审计限制：未加载 `.pt/.pth/.onnx/.engine/.om`，未打开图片/视频，未运行训练、验证或推理；模型文件只记录元数据；`results.csv` 只读取表头、前 5 行和后 10 行。

## 1. 项目一句话概述

本项目是果园移动机器人“指定果农识别与跟随”工程，当前主线应理解为：PC 端完成 YOLO11m 人体检测与 ReID/runtime target_state 生成，车端后续消费高置信 `target_state` 做跟随与安全仲裁；它不是普通人脸识别项目，也不是单纯多目标跟踪项目。

证据：
- 当前 detector runtime 指针：`D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- 当前 detector handoff 指针：`D:\orchard_farmer_group1\docs\detector_handoff_entry.json`
- 当前 ReID/runtime handoff 说明：`D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md`
- 当前 ReID runtime 目录：`D:\orchard_farmer_group1\reid\runtime`

## 2. 当前目录结构

只展开到前 3 层；`images`、`videos`、`weights`、`.venv`、`.venv_reid`、数据集图片目录和大型结果目录未展开文件内容。

| 路径 | 主要用途 | 备注 |
|---|---|---|
| `D:\orchard_farmer_group1\baselines` | 历史 detector baseline 权重/导出 | 包含 day2/day3 baseline，非当前主模型。 |
| `D:\orchard_farmer_group1\codex_audit_pack` | 早期审计包 | 本轮未深读。 |
| `D:\orchard_farmer_group1\codex_fix_pack` | 早期修复包 | 本轮未深读。 |
| `D:\orchard_farmer_group1\datasets` | YOLO 数据集 | 包含 `orchard_person_v1` 到 `orchard_person_v7_public_bridge_clean_dedup`，各数据集下有 `images`/`labels`。 |
| `D:\orchard_farmer_group1\docs` | 文档、runtime 指针、验证报告、交付记录 | 重点读取 `current_detector_runtime_entry.json`、`detector_handoff_entry.json`、predict index、official val、compare、handoff 文档。 |
| `D:\orchard_farmer_group1\docs\delivery` | 当前交付相关 JSON/说明 | 包含 detector delivery 资产。 |
| `D:\orchard_farmer_group1\docs\handoff` | handoff 说明 | 本轮未全量展开。 |
| `D:\orchard_farmer_group1\docs\predict_pack` | predict 包 | 本轮只读取索引类小文件。 |
| `D:\orchard_farmer_group1\docs\video_detection_json` | 视频检测 JSON | 包含 case01/round2 等视频检测结果 JSON。 |
| `D:\orchard_farmer_group1\downloads` | 下载资产 | 本轮未深读。 |
| `D:\orchard_farmer_group1\exports` | 模型导出/当前 baseline 导出 | 包含 `exports\current_baseline` 和早期 YOLO 导出。 |
| `D:\orchard_farmer_group1\handoff` | detector candidate/freeze/working baseline 交接区 | 重点读取 current candidate freeze manifest 和 working baseline snapshot。 |
| `D:\orchard_farmer_group1\handoff\candidates` | candidate 冻结资产 | 当前 candidate 为 `orchard_person_v7_clean_dedup_industrial_ft35_8963`。 |
| `D:\orchard_farmer_group1\handoff\working_baselines` | 可交接 working baseline snapshot | 当前 working baseline 为 `orchard_person_v7_clean_dedup_industrial_ft35_8963`。 |
| `D:\orchard_farmer_group1\hard_cases` | 困难样本/问题样本 | 本轮未深读图片/视频。 |
| `D:\orchard_farmer_group1\logs` | 日志 | 本轮未深读。 |
| `D:\orchard_farmer_group1\raw` | 原始图片、标签、视频材料 | 包含 `raw\orchard_videos_from_car` 等，不打开媒体内容。 |
| `D:\orchard_farmer_group1\reid` | ReID 训练、runtime、结果 | 当前 ReID runtime 主入口在 `reid\runtime`。 |
| `D:\orchard_farmer_group1\reid\runtime` | target_state runtime、case、debug、结果 | 包含 `run_case_runtime_cli.py`、`track_adapter.py`、case/results。 |
| `D:\orchard_farmer_group1\runs` | YOLO 训练/验证/predict runs | 当前主 run 在 `runs\orchard_person_v7_clean_dedup_industrial_ft35_8963`。 |
| `D:\orchard_farmer_group1\runs_archive` | 历史训练归档 | 包含多条历史权重；只记录语义与关键模型元数据，不展开大文件。 |
| `D:\orchard_farmer_group1\samples` | 样例视频/素材 | 本轮未打开视频。 |
| `D:\orchard_farmer_group1\scripts` | detector/ReID 数据与交接脚本 | 重点读取 detector 相关 9 个脚本。 |
| `D:\orchard_farmer_group1\temp` | 临时文件 | 本轮未深读。 |
| `D:\orchard_farmer_group1\.venv`、`D:\orchard_farmer_group1\.venv_reid` | Python 虚拟环境 | 不作为项目模型资产扫描正文来源。 |

## 3. 发现的模型文件

以下仅为文件元数据 inventory，未加载模型、未调用 `torch.load`、未跑推理。大小为近似值。

### 当前 detector candidate / working baseline

| 文件 | 大小 | 修改时间 | 推测用途 | 是否可能当前主模型 |
|---|---:|---|---|---|
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt` | 38.65 MB | 2026-04-20 21:33:40 | 当前 YOLO11m detector candidate best 权重 | 是；见 `docs\current_detector_runtime_entry.json` |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\last.pt` | 38.65 MB | 2026-04-20 21:33:40 | 当前 candidate 最后 epoch 权重 | 否，best.pt 才是 runtime 指针 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.onnx` | 76.86 MB | 2026-04-22 21:31:48 | 当前 candidate ONNX 导出 | 可能用于导出/部署验证，不是当前 Python runtime 主指针 |
| `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\best.pt` | 38.65 MB | 2026-04-20 21:33:40 | 当前 detector working baseline snapshot | 是；见 `docs\current_detector_runtime_entry.json` 的 `working_baseline_model` |
| `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\last.pt` | 38.65 MB | 2026-04-20 21:33:40 | working baseline last 权重 | 否 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt` | 38.65 MB | 2026-04-20 21:33:40 | frozen candidate best 权重 | 是，交付候选副本 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\last.pt` | 38.65 MB | 2026-04-20 21:33:40 | frozen candidate last 权重 | 否 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.onnx` | 76.86 MB | 2026-04-22 21:31:48 | frozen candidate ONNX 导出 | 可能用于导出验证 |
| `D:\orchard_farmer_group1\handoff\deliveries\group1_detector_2026-04-21\weights\best.pt` | 38.65 MB | 2026-04-20 21:33:40 | detector delivery 权重 | 可能是交付副本 |
| `D:\orchard_farmer_group1\exports\current_baseline\best.onnx` | 76.86 MB | 2026-04-21 10:52:52 | 当前 baseline ONNX 导出 | 可能用于导出链，不是 Python runtime 主模型 |

### 当前 run 的周期 checkpoint

| 文件 | 大小 | 修改时间 | 推测用途 | 是否可能当前主模型 |
|---|---:|---|---|---|
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch0.pt` | 153.71 MB | 2026-04-20 15:31:22 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch5.pt` | 153.71 MB | 2026-04-20 16:28:15 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch10.pt` | 153.71 MB | 2026-04-20 17:10:00 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch15.pt` | 153.71 MB | 2026-04-20 17:51:48 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch20.pt` | 153.71 MB | 2026-04-20 18:54:03 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch25.pt` | 153.71 MB | 2026-04-20 19:35:57 | 训练周期 checkpoint | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\epoch30.pt` | 153.71 MB | 2026-04-20 20:37:39 | 训练周期 checkpoint | 否 |

### previous trusted baseline / historical detector

| 文件 | 大小 | 修改时间 | 推测用途 | 是否可能当前主模型 |
|---|---:|---|---|---|
| `D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt` | 38.65 MB | 2026-04-20 15:08:49 | previous trusted baseline | 否；仅对比 baseline，见 `docs\current_detector_runtime_entry.json` |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\last.pt` | 38.65 MB | 2026-04-20 15:08:49 | previous baseline last | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.onnx` | 76.86 MB | 2026-04-21 10:40:34 | previous baseline ONNX | 否 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt` | 38.65 MB | 2026-04-20 15:08:49 | previous baseline frozen copy | 否 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\last.pt` | 38.65 MB | 2026-04-20 15:08:49 | previous baseline frozen copy | 否 |
| `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.onnx` | 76.86 MB | 2026-04-21 10:40:34 | previous baseline ONNX frozen copy | 否 |
| `D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.pt` | 38.65 MB | 未在报告中展开秒级细节 | day2 历史 baseline | 否 |
| `D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.onnx` | 76.86 MB | 未在报告中展开秒级细节 | day2 ONNX | 否 |
| `D:\orchard_farmer_group1\baselines\day3_box_only_failed_baseline\best.pt` | 38.65 MB | 未在报告中展开秒级细节 | day3 失败 baseline | 否 |
| `D:\orchard_farmer_group1\handoff\weights\best.pt` | 38.65 MB | 未在报告中展开秒级细节 | 早期 handoff 权重 | 否 |
| `D:\orchard_farmer_group1\handoff\weights\best.onnx` | 76.86 MB | 未在报告中展开秒级细节 | 早期 handoff ONNX | 否 |
| `D:\orchard_farmer_group1\yolo11m.pt` | 38.65 MB | 未在报告中展开秒级细节 | Ultralytics 预训练/起点模型 | 否 |
| `D:\orchard_farmer_group1\yolo26n.pt` | 未确认 | 未在报告中展开秒级细节 | 另一个 YOLO 权重 | 否 |
| `D:\orchard_farmer_group1\exports\yolo11m.pt` | 38.65 MB | 未在报告中展开秒级细节 | 导出区 YOLO 权重副本 | 否 |
| `D:\orchard_farmer_group1\exports\yolo11m.onnx` | 76.86 MB | 未在报告中展开秒级细节 | 导出区 YOLO ONNX | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\weights\best.pt` | 38.65 MB | 未在报告中展开秒级细节 | v4 historical hard fine-tune | 否 |
| `D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\weights\last.pt` | 38.65 MB | 未在报告中展开秒级细节 | v4 historical last | 否 |

### ReID checkpoint

| 文件 | 大小 | 修改时间 | 推测用途 | 是否可能当前主模型 |
|---|---:|---|---|---|
| `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6` | 6.08 MB | 2026-04-22 08:50:33 | 当前 ReID runtime 默认 MARS x0.25 warm-up checkpoint | 是；见 `D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md` 和 `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json` |
| `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-3` | 6.08 MB | 2026-04-22 04:51:55 | MARS x0.25 warm-up earlier checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-5` | 7.19 MB | 2026-04-21 22:12:06 | Market1501 warm-up checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-10` | 7.19 MB | 2026-04-21 22:16:53 | Market1501 warm-up checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-3` | 11.01 MB | 未在报告中展开秒级细节 | MARS x0.5 checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-6` | 11.01 MB | 未在报告中展开秒级细节 | MARS x0.5 checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\mars_x05_workers4_smoke\model\model.pth.tar-1` | 11.01 MB | 未在报告中展开秒级细节 | MARS x0.5 smoke checkpoint | 否 |
| `D:\orchard_farmer_group1\reid\outputs\osnet_smoke\model\model.pth.tar-1` | 3.74 MB | 2026-04-21 18:43:35 | orchard/osnet smoke checkpoint | 否；当前 runtime 未将其作为默认 |

### 历史归档说明

`D:\orchard_farmer_group1\runs_archive\archive_2026-04-21_09-55-16` 中还有多条历史 run 权重。本轮只记录其为历史归档资产，未把其中任何权重判定为当前主模型。原因：当前 detector 指针由 `docs\current_detector_runtime_entry.json`、`docs\detector_handoff_entry.json` 和 `handoff\working_baselines\...\snapshot_manifest.json` 明确指向 `orchard_person_v7_clean_dedup_industrial_ft35_8963`。

## 4. 当前 YOLO11m detector 状态

当前 detector candidate run：
- `orchard_person_v7_clean_dedup_industrial_ft35_8963`

当前 detector runtime model：
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

当前 working baseline snapshot：
- `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963`
- snapshot model：`D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\best.pt`

训练状态：
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv` 记录到 epoch 35，说明本轮 35 epoch 训练已完成。
- `args.yaml` 中 `epochs: 35`，`imgsz: 896`，`batch: 4`，`optimizer: AdamW`，`cos_lr: true`，`save_period: 5`。
- `results.csv` 最后一行 epoch 35 的 `metrics/mAP50-95(B)` 约为 `0.59996`；official val 文件中 mAP50-95 为 `0.5984320356844239`。

训练起点：
- 当前 run 的 `args.yaml` 显示 model 起点是 previous trusted baseline：`D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`。

证据：
- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- `D:\orchard_farmer_group1\docs\detector_handoff_entry.json`
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\args.yaml`
- `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv`
- `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\snapshot_manifest.json`

## 5. baseline 与 candidate 关系

当前 candidate：
- `orchard_person_v7_clean_dedup_industrial_ft35_8963`
- 模型：`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

previous trusted baseline：
- `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- 模型：`D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`

strict compare 指标：

| 指标 | candidate | baseline | delta |
|---|---:|---:|---:|
| precision | 0.8108153677 | 0.8299738109 | -0.0191584432 |
| recall | 0.8433986443 | 0.7841714408 | +0.0592272035 |
| mAP50 | 0.8893097712 | 0.8551849109 | +0.0341248603 |
| mAP50-95 | 0.5984320357 | 0.5446763154 | +0.0537557202 |
| fitness | 0.5984320357 | 0.5446763154 | +0.0537557202 |

结论：
- candidate 在 mAP50、mAP50-95、recall、fitness 上胜过 baseline。
- candidate precision 略低于 baseline。
- `current_detector_runtime_entry.json` 已标记 `ready_for_default_use: true`，并记录 `winner_by_map50_95` 为当前 candidate。

证据：
- `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json`
- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- `D:\orchard_farmer_group1\docs\detector_handoff_entry.json`

## 6. official val / compare / predict 状态

official val：
- candidate official val 文件：`D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json`
- baseline official val 文件：`D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896.json`
- candidate 参数：`data = D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge_clean_dedup\data.yaml`，`imgsz = 896`，`batch = 4`，`device = 0`，`workers = 4`，`conf = 0.001`，`iou = 0.7`。

compare：
- strict compare 文件：`D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json`
- winner by mAP50-95：`orchard_person_v7_clean_dedup_industrial_ft35_8963`

predict 状态：
- `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` 显示 `all_predict_targets_ready: false`。
- `candidate_model: true`
- `conf030_dir: true`
- `orchard_video_conf030_dir: true`
- `frames_dense_conf030_dir: true`
- `car_video_conf030_dir: true`
- `conf025_dir: false`
- `conf036_dir: false`

runtime/handoff 指针：
- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json` 和 `D:\orchard_farmer_group1\docs\detector_handoff_entry.json` 均指向当前 candidate。
- `D:\orchard_farmer_group1\docs\detector_working_baseline_audit_2026-04-23.json` 显示当前 required assets 与 working baseline snapshot 可解析且存在。

未确认：
- `all_predict_targets_ready` 仍为 false 的业务影响未在本轮运行 predict 验证；本轮只读取索引文件。

## 7. scripts 入口扫描结果

| 脚本 | 作用 | 输入 | 输出 | 默认模型/默认 run | 风险/下一步 |
|---|---|---|---|---|---|
| `D:\orchard_farmer_group1\scripts\detector_mainline_common.py` | detector 主线常量和路径工具 | 项目根、run 名 | 路径常量 | `CURRENT_MAINLINE_RUN = orchard_person_v7_clean_dedup_industrial_ft35_8963`；`PREVIOUS_TRUSTED_BASELINE_RUN = orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896` | 当前默认已收口；`CURRENT_BASE_MODEL` 为旧调用兼容，不应被误解为默认工作模型。 |
| `D:\orchard_farmer_group1\scripts\train_industrial_sprint.py` | historical reproduction 训练脚本 | 历史模型、v7 data yaml | YOLO train run | 默认指向 previous trusted baseline，但必须传 `--confirm-historical-reproduction` 才执行 | 仍含历史默认，但有防误跑保护；不应作为新训练默认入口。 |
| `D:\orchard_farmer_group1\scripts\train_detector_mainline.py` | 显式 detector 训练入口 | `--model`、`--data`、训练参数 | YOLO train run | `--model` 默认为 `None`，无隐式 old baseline | 默认安全；真正训练必须显式传模型且 `--execute`。 |
| `D:\orchard_farmer_group1\scripts\run_official_val.py` | official val 入口 | `--model`、`--data`、imgsz/batch/device/workers/conf/iou | json/csv metrics | 不内置 current 模型，必须显式传 | 默认安全；需要用 current runtime entry 驱动更少误差。 |
| `D:\orchard_farmer_group1\scripts\run_val_dump.py` | val dump 包装入口 | `--model`、`--data`、project/name | val dump 输出 | 不内置 current 模型 | 默认安全。 |
| `D:\orchard_farmer_group1\scripts\freeze_industrial_candidate.py` | 冻结 candidate，复制权重/args/results/data/val，导出 ONNX/ORT smoke | run-name、data-yaml、val-json | `handoff\candidates\...` | 参数化，不固定 current | 会调用 ONNX export/ORT smoke；本轮未执行。 |
| `D:\orchard_farmer_group1\scripts\freeze_from_official_val.py` | 从 official val 冻结 current candidate | 默认 current run，可选 strict metric check、skip export | candidate freeze manifest/资产 | 默认 `CURRENT_MAINLINE_RUN`，即当前 candidate | 默认已切 current；执行会导出/检查，需按任务谨慎运行。 |
| `D:\orchard_farmer_group1\scripts\build_current_detector_runtime_entry.py` | 生成 current runtime entry | `docs\detector_handoff_entry.json` | `docs\current_detector_runtime_entry.json` | 从 handoff entry 读取 | 当前文件已包含 working baseline 字段。 |
| `D:\orchard_farmer_group1\scripts\export_video_detection_json.py` | 用 detector 对视频导出 detection JSON，可选 sanitizer sidecar | 默认视频 `C:\Users\ASUS\Desktop\test_video.mp4`，默认 model current best.pt | raw detection JSON、可选 sanitized JSON/report | 默认 model 为 current run best.pt；默认 out 为 `docs\video_detection_json\case01_reentry_real_yolo.json` | 这是 detector 输出入口；raw JSON 不应被 sanitizer 覆盖。 |

脚本默认值残留结论：
- 已确认 `train_detector_mainline.py` 不再隐式使用 old baseline。
- `train_industrial_sprint.py` 仍包含 historical model 默认，但脚本语义和 confirm 参数明确限制为历史复现。
- `export_video_detection_json.py` 默认 detector 模型已指向 current candidate。

证据：
- `D:\orchard_farmer_group1\scripts\detector_mainline_common.py`
- `D:\orchard_farmer_group1\scripts\train_industrial_sprint.py`
- `D:\orchard_farmer_group1\scripts\train_detector_mainline.py`
- `D:\orchard_farmer_group1\scripts\run_official_val.py`
- `D:\orchard_farmer_group1\scripts\run_val_dump.py`
- `D:\orchard_farmer_group1\scripts\freeze_industrial_candidate.py`
- `D:\orchard_farmer_group1\scripts\freeze_from_official_val.py`
- `D:\orchard_farmer_group1\scripts\build_current_detector_runtime_entry.py`
- `D:\orchard_farmer_group1\scripts\export_video_detection_json.py`

## 8. 车端与 PC 端分工

已由仓库证据确认的 PC 端部分：
- YOLO detector 训练、official val、candidate freeze、runtime pointer 都在 PC 本地工程内完成；证据见 `D:\orchard_farmer_group1\scripts`、`D:\orchard_farmer_group1\runs`、`D:\orchard_farmer_group1\handoff`、`D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`。
- ReID/runtime target_state 生成在 `D:\orchard_farmer_group1\reid\runtime`；当前 handoff 文档说明 `latest_target_state.json` 是 PC 端可交接状态文件，不等于车端桥接已完成。证据：`D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md`。
- 当前 ReID runtime tracking 不是 ByteTrack/BoT-SORT/StrongSORT 主骨架，而是 `motion_buffered_iou` / naive-IoU 过渡链。证据：`D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md`，`D:\orchard_farmer_group1\reid\runtime\track_adapter.py`。

未由本轮文件扫描确认的车端部分：
- Ubuntu 22.04、ROS 2 Humble、Ascend 310B、UVC 相机、激光雷达/IMU/编码器等车端环境，本轮没有找到并读取到明确配置证据文件；因此在本报告中标记为“用户背景给出，仓库证据未确认”。
- 本轮 targeted scan 未找到 `pc_status_bridge.py`、`face_follow_controller.py`、`drive_arbiter.py`、`car_sender.py`、`fallback_local_manager.py` 等桥接/控制入口文件；证据为本轮本地文件名扫描结果。

建议理解：
- PC 端当前职责：detector 训练/验证/导出、视频 detection JSON、ReID runtime、target_state 文件产出。
- 车端当前职责：仍待用真实 bridge/control 文件确认；不能把 `latest_target_state.json` 误写成“车端已接通”。

## 9. 旧人脸链哪些保留、哪些废弃

已确认：
- 当前可交接文档明确要求旧 face/owner 语义不能回潮为主线；`latest_target_state.json` 只是 PC 端状态文件，不等于车端桥接完成。证据：`D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md`。
- 本轮未找到 `face_follow_controller.py` 等可直接说明旧 face/owner 链仍是当前主入口的文件。

建议保留：
- face/owner 可作为未来弱辅助信号或历史材料保留。
- 如果后续车端仓库提供 face/owner 文件，应只作为辅助身份确认，不应替代身体级 detector + ReID target_state 主线。

建议废弃/降级：
- 不应把 face-first 或 owner/unknown 逻辑写成当前主方案。
- 不应把普通 Ultralytics tracker 输出当作指定 target_state 验收。

未确认：
- 旧人脸链实际部署位置、车端控制链入口、是否仍有运行中的 ROS 节点，本轮未在此仓库证据内确认。

## 10. 当前最高优先级 TODO

1. 完成 detector predict 缺口收口：`detector_candidate_predict_index.json` 仍显示 `all_predict_targets_ready: false`，`conf025_dir=false`、`conf036_dir=false`。证据：`D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json`。
2. 保持 detector working baseline 作为唯一可交接快照源：当前已有 `handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963` 和 snapshot manifest，应避免后续脚本绕过它。证据：`D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\snapshot_manifest.json`。
3. ReID/runtime 继续围绕指定 target_state 验收，不要把全员稳定 ID 或普通 tracker 视频作为主指标。证据：`D:\orchard_farmer_group1\docs\mainline_repro_handoff_2026-04-23.md`。
4. 车端 bridge/control 入口需要真实文件或仓库证据；本轮未找到 bridge 文件，不能声明已打通。
5. 清理或标记过期文档：部分中文 ReID 文档在控制台读取出现编码乱码，且可能含旧默认 checkpoint 叙述；应以当前 runtime config 和 handoff 文档为准。
6. 若要从 naive-IoU 过渡到 ByteTrack/BoT-SORT/StrongSORT，需要作为独立工程任务设计与验证；当前仓库事实不是 ByteTrack 主骨架。证据：`D:\orchard_farmer_group1\reid\runtime\track_adapter.py`。

## 11. 风险与不确定项

- 模型 inventory 没有加载二进制文件，只基于路径、大小、修改时间和指针文件判断；模型内部结构未确认。
- `runs_archive` 中历史权重较多，本报告没有把历史 archive 逐个作为当前候选分析；当前主模型判断依赖 `current_detector_runtime_entry.json`、handoff entry 和 working baseline snapshot。
- 车端硬件、ROS2、Ascend、控制链等信息本轮缺少可读证据文件；只能标记为用户背景，未确认。
- `all_predict_targets_ready=false` 表示 predict 验证还有索引层缺口；本轮未运行 predict，不能确认缺口是否实际阻塞。
- `docs\reid项目说明.md` 等部分中文文档存在编码/历史叙述风险；应避免用其覆盖当前 handoff/runtime config 事实。
- 本轮未运行任何训练、推理、渲染或视频解码，因此报告只说明项目状态和指针关系，不证明模型实时效果。

## 12. 建议下一次 Codex 任务

建议下一次任务聚焦一个明确闭环，不要同时改 detector、ReID、车端：

1. detector 交付闭环任务：只读核查 `detector_candidate_predict_index.json` 中缺失的 `conf025`/`conf036` 是否仍需要补；如需要，生成明确命令和输出目录，不重训。
2. ReID/runtime 验收任务：基于当前 detector JSON 和 case，跑指定 target_state 回归、artifact check、render 视频，并用人工观感对照，不改 detector。
3. bridge 入口发现任务：请提供车端仓库或控制层路径，定位 `target_state -> drive_arbiter/follow control` 的真实消费点；没有文件证据前不要伪造桥接已完成。
4. 文档收口任务：把 stale ReID/face/owner/ByteTrack 叙述统一到“当前事实：detector current winner + ReID runtime + motion_buffered_iou 过渡链 + target_state PC 端文件”。

