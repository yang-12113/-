# YOLO11m 与 ReID 当前进度详细报告

## 1. 我实际浏览过的 detector 文件

本报告是重新浏览本地文件后写的，不是沿用旧摘要。

- 训练 run
  - `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\args.yaml`
  - `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv`
- 验证与对比
  - `D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json`
  - `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json`
- 当前 detector 指针
  - `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
  - `D:\orchard_farmer_group1\docs\detector_handoff_entry.json`
  - `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json`
  - `D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_clean_dedup_industrial_ft35_8963\manifest\freeze_manifest.json`
- detector 主线脚本入口
  - `D:\orchard_farmer_group1\scripts\detector_mainline_common.py`
  - `D:\orchard_farmer_group1\scripts\train_industrial_sprint.py`
  - `D:\orchard_farmer_group1\scripts\train_detector_mainline.py`
  - `D:\orchard_farmer_group1\scripts\run_official_val.py`
  - `D:\orchard_farmer_group1\scripts\run_val_dump.py`
  - `D:\orchard_farmer_group1\scripts\freeze_industrial_candidate.py`
  - `D:\orchard_farmer_group1\scripts\freeze_from_official_val.py`
  - `D:\orchard_farmer_group1\scripts\build_current_detector_runtime_entry.py`
  - `D:\orchard_farmer_group1\scripts\export_video_detection_json.py`

## 2. detector 当前模型身份

根据 `current_detector_runtime_entry.json` 和 `detector_handoff_entry.json`：

- 当前 detector candidate run：`orchard_person_v7_clean_dedup_industrial_ft35_8963`
- 当前 detector candidate model：`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
- 上一版 trusted baseline run：`orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- 上一版 trusted baseline model：`D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`
- `winner_by_map50_95`：`orchard_person_v7_clean_dedup_industrial_ft35_8963`
- `ready_for_default_use`：`true`

这说明当前 industrial run 已被 runtime/handoff 指针提升为默认 detector 候选。

## 3. detector 训练进度

根据 `args.yaml`：

- task：`detect`
- run：`orchard_person_v7_clean_dedup_industrial_ft35_8963`
- base model：`orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`
- data：`D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge_clean_dedup\data.yaml`
- epochs：`35`
- imgsz：`896`
- batch：`4`
- optimizer：`AdamW`
- lr0：`0.001`
- warmup_epochs：`2.0`
- cos_lr：`true`
- close_mosaic：`10`
- patience：`20`

根据 `results.csv`：

- 实际已跑完 `35/35`
- `best row == last row`
- 最优 epoch：`35`

第 35 轮结果：

- Precision：`0.81359`
- Recall：`0.84739`
- mAP50：`0.89019`
- mAP50-95：`0.59996`
- train/box_loss：`1.17172`
- train/cls_loss：`0.78970`
- train/dfl_loss：`1.33791`
- val/box_loss：`1.06301`
- val/cls_loss：`0.77028`
- val/dfl_loss：`1.38220`

结论：从训练进度本身看，这版 YOLO11m 已经完整收口，不是中断状态。

## 4. detector official val 进度

根据 `official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json`：

- python：`D:\orchard_farmer_group1\.venv\Scripts\python.exe`
- model：`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
- data：`D:\orchard_farmer_group1\datasets\orchard_person_v7_public_bridge_clean_dedup\data.yaml`
- imgsz：`896`
- batch：`4`
- device：`0`
- conf：`0.001`
- iou：`0.7`

official val 指标：

- Precision：`0.810815367674281`
- Recall：`0.8433986443067029`
- mAP50：`0.8893097711557734`
- mAP50-95：`0.5984320356844239`
- fitness：`0.5984320356844239`

这是 same-protocol official val，不是手工估计值。

## 5. detector 相对 baseline 的量化对比

根据 `detector_candidate_vs_baseline_strict_compare.json`：

- candidate run：`orchard_person_v7_clean_dedup_industrial_ft35_8963`
- baseline run：`orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- winner by mAP50-95：`orchard_person_v7_clean_dedup_industrial_ft35_8963`

delta(candidate - baseline)：

- Precision：`-0.019158443185781082`
- Recall：`+0.0592272035136262`
- mAP50：`+0.0341248602529618`
- mAP50-95：`+0.05375572023859232`
- fitness：`+0.05375572023859232`

解释：

- Precision 略降
- Recall、mAP50、mAP50-95 全部上升
- 从 detector 主线质量看，industrial run 已经跑赢上一版 trusted baseline

## 6. detector 入口脚本扫描结论

### 6.1 训练入口

`scripts\train_industrial_sprint.py`：`old-baseline`

- 默认 `MODEL` 仍写死到 `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt`

`scripts\train_detector_mainline.py`：`unrelated`

- 默认 `--model` 使用 `CURRENT_BASE_MODEL`
- `CURRENT_BASE_MODEL` 仍指向 `orchard_person_v4_hard_ft_yolo11m_e25_960\weights\best.pt`

### 6.2 验证入口

`scripts\run_official_val.py`：`unrelated`

- `--model` 和 `--data` 都是必填，不内置 current candidate

`scripts\run_val_dump.py`：`unrelated`

- `--model` 和 `--data` 都是必填，不内置 current candidate

### 6.3 freeze / handoff 入口

`scripts\freeze_industrial_candidate.py`：`unrelated`

- `--run-name`、`--data-yaml`、`--val-json` 都要显式传，属于通用 freeze 工具

`scripts\freeze_from_official_val.py`：`old-baseline`

- 默认使用 `detector_mainline_common.py` 中的 `CURRENT_MAINLINE_RUN`
- 而 `CURRENT_MAINLINE_RUN` 仍是 `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`

`scripts\build_current_detector_runtime_entry.py`：`current-candidate`

- 产出的 `current_detector_runtime_entry.json` 已写入 industrial candidate
- 且 `ready_for_default_use = true`

### 6.4 推理导出入口

`scripts\export_video_detection_json.py`：`current-candidate`

- `DEFAULT_MODEL` 已指向 `orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

### 6.5 主线常量入口

`scripts\detector_mainline_common.py`：`old-baseline`

- `CURRENT_MAINLINE_RUN` 仍是 `orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896`
- `CURRENT_MAINLINE_MODEL` 也仍是旧 baseline

结论：

- runtime/handoff 和视频导出入口已经切到 current candidate
- 但 detector 主线常量和部分 freeze 默认入口还停在 old baseline

## 7. detector freeze / predict 进度

根据 `freeze_manifest.json`：

- industrial candidate freeze 已生成
- best.pt / last.pt / best.onnx / args.yaml / results.csv / data.yaml / official_val_metrics.json 都已记录
- `onnx_smoke_only = true`

根据 `detector_candidate_predict_index.json`：

- `candidate_model = true`
- 但以下状态仍是 `false`
  - `conf025_dir`
  - `conf030_dir`
  - `conf036_dir`
  - `orchard_video_conf030_dir`
  - `frames_dense_conf030_dir`
  - `car_video_conf030_dir`
- `all_predict_targets_ready = false`

结论：

- detector 训练和 official val 已完成
- freeze manifest 也已完成
- 但 predict 验证链还没有收齐
- `car_video` 仍然是明确缺口

## 8. detector 一句话结论

**当前 YOLO11m industrial 版本已经是训练完成、验证完成、可作为默认 detector 候选的状态，但 detector 默认入口仍有旧 baseline 残留，predict 验证尤其 car_video 也还没收口。**

## 9. 我实际浏览过的 ReID 文件

- 数据与统计
  - `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json`
  - `D:\orchard_farmer_group1\reid\data\splits\split_stats.json`
  - `D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json`
  - `D:\orchard_farmer_group1\reid\data\splits\train.csv`
  - `D:\orchard_farmer_group1\reid\data\splits\val.csv`
- 训练与输出
  - `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
- ReID 脚本入口
  - `D:\orchard_farmer_group1\scripts\reid_build_manifest.py`
  - `D:\orchard_farmer_group1\scripts\reid_make_crops.py`
  - `D:\orchard_farmer_group1\scripts\reid_check_dataset.py`
  - `D:\orchard_farmer_group1\scripts\reid_split_train_val.py`
  - `D:\orchard_farmer_group1\scripts\reid_train_osnet.py`

## 10. ReID 数据准备进度

根据 `reid_manifest_stats.json`：

- records：`249`
- unique person ids：`169`
- 缺失 crop 文件：`0`
- duplicate crop paths：`0`
- invalid person_id：`0`
- image_verify_failed：`0`
- samples_per_id_min：`1`
- samples_per_id_max：`7`
- samples_per_id_avg：`1.473`
- ids_with_single_sample：`136`

根据 `split_stats.json`：

- train rows：`221`
- val rows：`28`
- train person ids：`162`
- val person ids：`7`
- eligible val ids：`33`
- forced train ids：`136`
- id_overlap_count：`0`

根据 `dataset_check_stats.json`：

- missing columns：全部为空
- manifest/train/val duplicate path count：全部 `0`
- missing image files：`0`
- invalid person_id rows：`0`
- invalid width_height rows：`0`
- image verify failed：`0`
- train_val_id_overlap_count：`0`
- train_val_path_overlap_count：`0`

结论：

- ReID 数据链已经走到 `manifest -> split -> dataset check`
- 数据结构本身没有明显错误
- train / val 没有 ID 污染
- 但数据极度稀疏，`169` 个 ID 里有 `136` 个是单样本

## 11. ReID 训练进度

根据 `reid_train_osnet.py`：

- 目标模型：`osnet_x0_25`
- 默认输入：
  - `train.csv`
  - `val.csv`
- 默认输出：
  - `save_dir = D:\orchard_farmer_group1\reid\outputs\osnet_smoke`
  - `report_json = D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
- 当前支持 `--dry-run`
- 默认 `device = cuda`

但根据 `train_ready_report.json`：

- status：`failed`
- dry_run：`true`
- torch_available：`true`
- cuda_available：`true`
- torchreid_available：`false`
- model_built：`false`
- datamanager_built：`false`
- engine_built：`false`
- error：`No module named 'torchreid'`

结论：

- ReID 训练入口脚本已经写了
- torch / CUDA 环境也能被检测到
- 但 ReID 训练并没有真正开始
- 当前明确卡点是 `.venv` 里缺少 `torchreid`

## 12. ReID 产物检查

我额外检查了仓库里的 ReID 训练产物：

- `D:\orchard_farmer_group1\reid\outputs` 下面当前只有 `train_ready_report.json`
- 没有发现任何 ReID 相关 `.pth` / `.pt` / `.ckpt` 权重文件
- 没有发现 `osnet_smoke` 训练输出目录

这说明：

- ReID 现在不是“训练中”
- 也不是“已有可用模型”
- 它停在“数据准备完成 + 训练入口已写好 + dry-run 因依赖缺失失败”的阶段

## 13. ReID 一句话结论

**ReID 当前进度是：数据集构建和切分已经完成，数据检查通过，训练入口也已写好，但由于缺少 `torchreid` 依赖，OSNet 训练尚未真正启动，目前没有任何可用的 ReID checkpoint。**
