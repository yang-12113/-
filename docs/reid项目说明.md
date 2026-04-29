# 1. 项目根目录

- 当前审计根目录：`D:\orchard_farmer_group1`
- 其他发现的相关子工程根目录：
  - `D:\orchard_farmer_group1\reid`
  - `D:\orchard_farmer_group1\reid\runtime`
  - `D:\orchard_farmer_group1\reid\outputs`
  - `D:\orchard_farmer_group1\reid\external_data`
  - `D:\orchard_farmer_group1\.venv_reid`
  - `D:\orchard_farmer_group1\docs\handoff`
  - `D:\orchard_farmer_group1\docs\reid_script_help`

已确认的主线区分：

- 当前活跃主线：`D:\orchard_farmer_group1\reid\runtime`、`D:\orchard_farmer_group1\reid\outputs`、`D:\orchard_farmer_group1\docs\handoff\reid_*`
- 导出/派生产物：`D:\orchard_farmer_group1\reid\outputs\viz`、`D:\orchard_farmer_group1\reid\runtime\results`、`D:\orchard_farmer_group1\docs\reid_script_help`、`D:\orchard_farmer_group1\reid\round2_*`
- 外部导入数据：`D:\orchard_farmer_group1\reid\external_data\market1501`、`D:\orchard_farmer_group1\reid\external_data\mars`
- 历史备份/旧版本残留：`D:\orchard_farmer_group1\reid\runtime\identity_manager.py.bomfix.bak`、`D:\orchard_farmer_group1\reid\runtime\trigger_policy.py.bomfix.bak`、`D:\orchard_farmer_group1\scripts\reid_train_osnet.py.bak*`

# 2. ReID 资产总表

说明：

- 大型图像集合没有逐张列入表，而是按目录 + manifest/summary 审计。
- 下表只列已确认与 ReID 主线直接相关的重要资产。

| 文件名/目录名 | 绝对路径 | 类型 | 是否关键 | 初步判断用途 |
|---|---:|---:|---:|---|
| reid | `D:\orchard_farmer_group1\reid` | 目录 | 是 | ReID 主工程根目录 |
| .venv_reid | `D:\orchard_farmer_group1\.venv_reid` | 目录 | 是 | ReID 独立运行环境 |
| run_case_offline.py | `D:\orchard_farmer_group1\reid\runtime\run_case_offline.py` | `.py` | 是 | 当前离线 ReID runtime 主入口 |
| reid_backend.py | `D:\orchard_farmer_group1\reid\runtime\reid_backend.py` | `.py` | 是 | OSNet checkpoint 特征抽取后端 |
| identity_manager.py | `D:\orchard_farmer_group1\reid\runtime\identity_manager.py` | `.py` | 是 | 身份状态机 |
| trigger_policy.py | `D:\orchard_farmer_group1\reid\runtime\trigger_policy.py` | `.py` | 是 | ReID 触发策略 |
| track_adapter.py | `D:\orchard_farmer_group1\reid\runtime\track_adapter.py` | `.py` | 是 | detector JSON → 简单 track 适配 |
| schemas.py | `D:\orchard_farmer_group1\reid\runtime\schemas.py` | `.py` | 是 | runtime 数据结构定义 |
| utils.py | `D:\orchard_farmer_group1\reid\runtime\utils.py` | `.py` | 是 | 读帧、裁剪、归一化工具 |
| runtime_checkpoint_config.json | `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json` | `.json` | 是 | 当前代码默认 checkpoint 配置 |
| runtime_checkpoint_config.external_best.json | `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json` | `.json` | 是 | handoff 裁决的 external-best 配置 |
| reid_runtime_calibration.json | `D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json` | `.json` | 是 | 阈值与 lost/recheck 参数 |
| case01_reentry_real | `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real` | 目录 | 是 | 当前 runtime case 资产 |
| case_meta.json | `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\case_meta.json` | `.json` | 是 | case 元信息，指向视频与 detector JSON |
| target_binding_candidates.json | `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\target_binding_candidates.json` | `.json` | 是 | 初始候选框列表 |
| target_binding_init.json | `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\target_binding_init.json` | `.json` | 是 | 手工选定目标初始化 |
| reid runtime results | `D:\orchard_farmer_group1\reid\runtime\results` | 目录 | 是 | case 结果输出根目录 |
| reid_make_crops.py | `D:\orchard_farmer_group1\scripts\reid_make_crops.py` | `.py` | 是 | 从 YOLO 标签切 person crops |
| reid_build_manifest.py | `D:\orchard_farmer_group1\scripts\reid_build_manifest.py` | `.py` | 是 | 构建 crops manifest |
| reid_split_train_val.py | `D:\orchard_farmer_group1\scripts\reid_split_train_val.py` | `.py` | 是 | 按 person_id 划分 train/val |
| reid_check_dataset.py | `D:\orchard_farmer_group1\scripts\reid_check_dataset.py` | `.py` | 是 | 校验 manifest/splits |
| reid_train_osnet.py | `D:\orchard_farmer_group1\scripts\reid_train_osnet.py` | `.py` | 是 | OSNet 训练入口 |
| run_reid_train_quiet.ps1 | `D:\orchard_farmer_group1\scripts\run_reid_train_quiet.ps1` | `.ps1` | 是 | 安静模式训练启动器 |
| prepare_market1501_warmup.py | `D:\orchard_farmer_group1\scripts\prepare_market1501_warmup.py` | `.py` | 否 | Market1501 warm-up 数据准备 |
| market1501_big_train_gate.py | `D:\orchard_farmer_group1\scripts\market1501_big_train_gate.py` | `.py` | 否 | Market1501 后续训练 gate 文档生成 |
| reid_manifest.csv | `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv` | `.csv` | 是 | orchard crops 总 manifest |
| split_stats.json | `D:\orchard_farmer_group1\reid\data\splits\split_stats.json` | `.json` | 是 | train/val 划分统计 |
| dataset_check_stats.json | `D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json` | `.json` | 是 | 数据集检查统计 |
| orchard_reid_audit.json | `D:\orchard_farmer_group1\reid\outputs\orchard_reid_audit.json` | `.json` | 是 | orchard 自建 ReID 数据审计 |
| market1501_audit.json | `D:\orchard_farmer_group1\reid\outputs\market1501_audit.json` | `.json` | 是 | Market1501 数据审计 |
| train_ready_report.json | `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json` | `.json` | 是 | 当前 orchard OSNet 训练结果 |
| market1501_warmup_report.json | `D:\orchard_farmer_group1\reid\outputs\market1501_warmup_report.json` | `.json` | 是 | Market1501 warm-up 训练结果 |
| mars_imageized_warmup_report.json | `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup_report.json` | `.json` | 是 | MARS x0.25 warm-up 训练结果 |
| mars_x05_full_report.json | `D:\orchard_farmer_group1\reid\outputs\mars_x05_full_report.json` | `.json` | 是 | MARS x0.5 完整训练结果 |
| reid_handoff_2026-04-22.md | `D:\orchard_farmer_group1\docs\handoff\reid_handoff_2026-04-22.md` | `.md` | 是 | ReID 接力与裁决日志 |
| reid_case01_ab_compare_2026-04-22.md | `D:\orchard_farmer_group1\docs\handoff\reid_case01_ab_compare_2026-04-22.md` | `.md` | 是 | case01 A/B 对比结果 |
| reid_external_best_2026-04-22.json | `D:\orchard_farmer_group1\docs\handoff\reid_external_best_2026-04-22.json` | `.json` | 是 | external-best 裁决摘要 |
| reid_external_model_decision_2026-04-22.json | `D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json` | `.json` | 是 | 当前默认 external-best 最终决策 |
| reid_runtime_baseline_lock.md | `D:\orchard_farmer_group1\docs\reid_runtime_baseline_lock.md` | `.md` | 否 | runtime baseline 锁定说明 |
| reid_runtime_gap_list.md | `D:\orchard_farmer_group1\docs\reid_runtime_gap_list.md` | `.md` | 是 | gap 列表，但内容已过时 |
| docs\reid_script_help | `D:\orchard_farmer_group1\docs\reid_script_help` | 目录 | 否 | CLI 帮助快照 |
| raw_crops | `D:\orchard_farmer_group1\reid\data\raw_crops` | 目录 | 是 | orchard person crop 图像集合 |
| manifests | `D:\orchard_farmer_group1\reid\data\manifests` | 目录 | 是 | crop manifest |
| splits | `D:\orchard_farmer_group1\reid\data\splits` | 目录 | 是 | train/val CSV 与统计 |
| mini_scope | `D:\orchard_farmer_group1\reid\data\mini_scope` | 目录 | 否 | smoke 子集 |
| external_warmup\market1501 | `D:\orchard_farmer_group1\reid\data\external_warmup\market1501` | 目录 | 否 | Market1501 warm-up CSV |
| external_warmup\mars_imageized | `D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized` | 目录 | 是 | MARS-as-image warm-up CSV |
| external_data\market1501 | `D:\orchard_farmer_group1\reid\external_data\market1501` | 目录 | 否 | Market1501 zip + 解压数据 |
| external_data\mars | `D:\orchard_farmer_group1\reid\external_data\mars` | 目录 | 是 | MARS zip + 解压数据 |
| round2_orchard_v2 | `D:\orchard_farmer_group1\reid\round2_orchard_v2` | 目录 | 否 | orchard_video mining / cluster / review 产物 |
| round2_dense_v1 | `D:\orchard_farmer_group1\reid\round2_dense_v1` | 目录 | 否 | frames_dense mining / cluster / review 产物 |
| round2_car_v1 | `D:\orchard_farmer_group1\reid\round2_car_v1` | 目录 | 否 | car_video mining / cluster / review 产物 |
| round2_combined_review_v2 | `D:\orchard_farmer_group1\reid\round2_combined_review_v2` | 目录 | 否 | orchard/car/frames 合并 review |
| round2_cluster_dedup | `D:\orchard_farmer_group1\reid\round2_cluster_dedup` | 目录 | 否 | 跨源 cluster 去重与 pair score |

# 3. 最重要的文件/目录（按优先级排序）

1. `D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`  
为什么重要：当前离线 ReID runtime 主入口；把 detector JSON、target binding、tracking adapter、reid backend、identity manager 串起来。

2. `D:\orchard_farmer_group1\reid\runtime\reid_backend.py`  
为什么重要：真正加载 OSNet checkpoint 并产出特征向量的地方。

3. `D:\orchard_farmer_group1\reid\runtime\identity_manager.py`  
为什么重要：决定目标是 `BOUND_VISIBLE / BOUND_LOST / BOUND_UNCERTAIN / UNBOUND` 的核心状态机。

4. `D:\orchard_farmer_group1\reid\runtime\trigger_policy.py`  
为什么重要：决定什么时候触发 `INIT_BIND_CONFIRM / REENTRY_RECHECK / GALLERY_REFRESH`。

5. `D:\orchard_farmer_group1\reid\runtime\track_adapter.py`  
为什么重要：当前已确认的项目内 tracking 适配层就在这里；不是 ByteTrack。

6. `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`  
为什么重要：当前代码默认 checkpoint 就从这里读。

7. `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json`  
为什么重要：handoff 裁决推荐的 external-best checkpoint 在这里。

8. `D:\orchard_farmer_group1\scripts\reid_train_osnet.py`  
为什么重要：训练主入口；当前 orchard、Market1501、MARS warm-up 都共享这条训练链思路。

9. `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv`  
为什么重要：orchard 自建 ReID 数据的根 manifest，后续 split、check、viz 都围着它转。

10. `D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json`  
为什么重要：明确写了为什么当前 external-best 是 MARS x0.25，不是 x0.5。

# 4. 关键文件详细说明

## 文件 1：run_case_offline.py
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 文件类型：Python 脚本
- 作用：当前离线 ReID runtime 主入口。
- 核心内容：硬编码 `ROOT / CASE_DIR / RESULT_DIR`；读取 `case_meta.json` 与 `target_binding_init.json`；从 detector JSON 构建 tracks；逐帧做 trigger → crop → feature infer → score → identity update；最终写出 5 个结果文件。
- 关键类/函数/字段：`load_detection_json`、`build_tracks_naive_iou`、`TriggerPolicy`、`IdentityManager`、`OSNetCheckpointBackend`、`cosine_scores`、`read_frame`、`crop_xyxy`。
- 输入：
  - `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\case_meta.json`
  - `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\target_binding_init.json`
  - `D:\orchard_farmer_group1\docs\video_detection_json\case01_reentry_real_yolo.json`
  - `C:\Users\ASUS\Desktop\test_video.mp4`
- 输出：
  - `tracks.jsonl`
  - `reid_events.jsonl`
  - `target_state.jsonl`
  - `score_log.jsonl`
  - `run_summary.json`
  都写到 `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real`
- 调用方式：可直接用 `D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\run_case_offline.py` 运行。
- 被谁调用：未在项目内找到上层脚本直接调用它的证据。
- 依赖哪些文件：
  - `track_adapter.py`
  - `trigger_policy.py`
  - `identity_manager.py`
  - `reid_backend.py`
  - `utils.py`
  - case 目录下的 `case_meta.json`、`target_binding_init.json`
- 我应该怎么用它：先准备好 detector JSON、视频、target binding，再运行它看 case 回放结果。
- 我继续开发时先看哪里：先看文件顶部常量和主循环里 `events -> crops -> infer -> update_from_scores` 这段。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：`case01_reentry_real_market1501warmup / ...marswarmup / ...mars_x05` 这些变体结果目录是如何生成的，当前源码中未找到明确入口。

## 文件 2：reid_backend.py
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\reid_backend.py`
- 文件类型：Python 模块
- 作用：加载 OSNet checkpoint，并把 crop 图像转成 L2-normalized feature。
- 核心内容：`OSNetCheckpointBackend` 默认读取 `runtime_checkpoint_config.json` 和 `train_ready_report.json`；用 `torchreid.models.build_model` 构建模型；`infer()` 输出特征；`cosine_scores()` 计算 anchor 与候选的余弦相似度。
- 关键类/函数/字段：`OSNetCheckpointBackend`、`infer()`、`cosine_scores()`、`runtime_cfg_path`、`train_report_path`。
- 输入：
  - checkpoint 配置 JSON
  - train report JSON
  - BGR crops
- 输出：`np.float32` 特征矩阵与 `(track_id, score)` 分数列表。
- 调用方式：被 runtime 侧 import 调用，不是独立 CLI。
- 被谁调用：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 依赖哪些文件：
  - `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
  - `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
  - checkpoint 本体
- 我应该怎么用它：先确认它读到的是你想用的 checkpoint 配置，再把 person crops 传给 `infer()`。
- 我继续开发时先看哪里：先看 `__init__()` 里默认配置路径，再看 `_build_and_load()` 和 `infer()`。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：如果把 runtime 切到 `external_best`，是否还需要同步更换 `train_report_path`，当前文件没有自动随 checkpoint 配置切换这一逻辑。

## 文件 3：identity_manager.py
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\identity_manager.py`
- 文件类型：Python 模块
- 作用：身份状态机。
- 核心内容：从 `reid_runtime_calibration.json` 读取阈值；维护 `current_track_id / current_score / lost_age / anchor_feature`；根据 score 和 margin 输出 `TargetState`。
- 关键类/函数/字段：`IdentityManager`、`set_anchor()`、`maybe_refresh_anchor()`、`init_from_binding()`、`passive_update()`、`update_from_scores()`。
- 输入：当前 frame 的候选分数、track lookup、anchor feature。
- 输出：`TargetState`，字段包含 `target_locked / target_track_id / target_bbox_xyxy / identity_score / visibility_state / lost_age`。
- 调用方式：被 runtime 主循环 import 调用。
- 被谁调用：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 依赖哪些文件：`D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`
- 我应该怎么用它：如果你要调 ReID 行为，先改这里和 calibration，而不是先改训练。
- 我继续开发时先看哪里：先看 `confirm_thresh / reject_thresh / hold_thresh / margin_thresh / max_lost_age`，再看 `update_from_scores()`。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：未确认是否存在另一套更复杂 identity manager，当前项目内只确认到这一版。

## 文件 4：trigger_policy.py
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\trigger_policy.py`
- 文件类型：Python 模块
- 作用：决定什么时候触发 ReID。
- 核心内容：从 calibration 读取 `reentry_cooldown` 与 `min_lost_age_for_recheck`；根据当前 target state 和 tracks 生成事件。
- 关键类/函数/字段：`TriggerPolicy`、`make_events()`、`INIT_BIND_CONFIRM`、`REENTRY_RECHECK`、`GALLERY_REFRESH`。
- 输入：`frame_index`、当前 `tracks`、当前 `target_state`
- 输出：`ReIDEvent` 列表。
- 调用方式：被 runtime 主循环 import 调用。
- 被谁调用：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 依赖哪些文件：`D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`
- 我应该怎么用它：如果你觉得 ReID 太频繁或太保守，先调它。
- 我继续开发时先看哪里：先看 `make_events()` 的三段逻辑。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：未确认是否存在上层策略调度器；当前源码中只看到这一层。

## 文件 5：track_adapter.py
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\track_adapter.py`
- 文件类型：Python 模块
- 作用：把 detector JSON 变成项目内 track records。
- 核心内容：`load_detection_json()` 直接读 JSON；`build_tracks_naive_iou()` 按相邻帧 IoU 关联轨迹。
- 关键类/函数/字段：`load_detection_json()`、`build_tracks_naive_iou()`、内部 `iou()`
- 输入：全帧 detector JSON
- 输出：`TrackRecord` 列表
- 调用方式：被 runtime 主入口 import 调用。
- 被谁调用：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 依赖哪些文件：`D:\orchard_farmer_group1\reid\runtime\schemas.py`
- 我应该怎么用它：如果你只想替换 tracking 层，这是最先动的文件。
- 我继续开发时先看哪里：先看 `build_tracks_naive_iou()`；它现在不是 ByteTrack。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：项目内未找到 ByteTrack 适配源码，所以不能确认这只是临时替代还是当前正式方案。

## 文件 6：reid_train_osnet.py
- 绝对路径：`D:\orchard_farmer_group1\scripts\reid_train_osnet.py`
- 文件类型：Python 脚本
- 作用：OSNet 训练入口。
- 核心内容：默认读 `reid\data\splits\train.csv` 和 `val.csv`；注册自定义 `OrchardReIDMVP` dataset；构建 `ImageDataManager`、model、optimizer、scheduler、engine；支持 `--dry-run`。
- 关键类/函数/字段：`parse_args()`、`build_reid_splits()`、`OrchardReIDMVP`、`main()`
- 输入：
  - `--train-csv`
  - `--val-csv`
  - `--save-dir`
  - `--report-json`
  - `--model-name`
  - 其他训练参数
- 输出：
  - `D:\orchard_farmer_group1\reid\outputs\osnet_smoke`
  - `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
- 调用方式：
  - 直接 CLI：`D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\scripts\reid_train_osnet.py ...`
  - 帮助快照：`D:\orchard_farmer_group1\docs\reid_script_help\reid_train_osnet.help.txt`
- 被谁调用：`D:\orchard_farmer_group1\scripts\run_reid_train_quiet.ps1`
- 依赖哪些文件：
  - `train.csv`
  - `val.csv`
  - `torchreid`
  - `.venv_reid`
- 我应该怎么用它：训练 orchard baseline 或外部 warm-up 时都先看这个脚本。
- 我继续开发时先看哪里：先看默认参数，再看 `build_reid_splits()` 和 `ImageDataManager` 构建部分。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：未确认是否还有其他隐藏训练入口；项目内目前明确看到的主入口就是它。

## 文件 7：reid_manifest.csv
- 绝对路径：`D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv`
- 文件类型：CSV
- 作用：orchard 自建 ReID crops 的总 manifest。
- 核心内容：表头已确认是 `image_path,person_id,camera_id,split,source_image,source_label,frame_index,bbox_xyxy,width,height,note`
- 关键类/函数/字段：关键字段是 `image_path / person_id / source_image / source_label / bbox_xyxy`
- 输入：由 `reid_build_manifest.py` 从 `raw_crops` 生成。
- 输出：被 `reid_split_train_val.py`、`reid_check_dataset.py`、`reid_dataset_viz.py` 和审计 JSON 使用。
- 调用方式：作为数据文件被脚本读取，不是可执行入口。
- 被谁调用：
  - `D:\orchard_farmer_group1\scripts\reid_split_train_val.py`
  - `D:\orchard_farmer_group1\scripts\reid_dataset_viz.py`
  - `D:\orchard_farmer_group1\reid\outputs\orchard_reid_audit.json` 对应的审计链
- 依赖哪些文件：`D:\orchard_farmer_group1\reid\data\raw_crops`
- 我应该怎么用它：先看它的 `source_image/source_label`，就能回溯 crop 来自哪个 orchard 检测样本。
- 我继续开发时先看哪里：先看表头，再抽样看 `note` 与 `source_*` 字段。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：`person_id` 的业务语义当前仍是 crop/图像级临时 ID，不是跨视频长期 ID；这一点从数据本身能看出，但上层业务如何使用仍需进一步确认。

## 文件 8：runtime_checkpoint_config.json
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
- 文件类型：JSON
- 作用：当前代码默认 runtime checkpoint 配置。
- 核心内容：`reid_checkpoint_path` 指向 `D:\orchard_farmer_group1\reid\outputs\osnet_smoke\model\model.pth.tar-1`；`reid_model_name = osnet_x0_25`
- 关键类/函数/字段：`reid_checkpoint_path`、`reid_model_name`、`reid_train_output_dir`、`status`
- 输入：被 `reid_backend.py` 默认读取。
- 输出：不直接输出；控制 runtime 加载哪个模型。
- 调用方式：配置文件，不是入口。
- 被谁调用：`D:\orchard_farmer_group1\reid\runtime\reid_backend.py`
- 依赖哪些文件：对应 checkpoint 本体和 `train_ready_report.json`
- 我应该怎么用它：先确认代码跑 runtime 时到底默认加载谁。
- 我继续开发时先看哪里：先看 `reid_checkpoint_path`。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：它与 handoff 推荐的 `external_best` 不是同一个默认，存在分裂。

## 文件 9：runtime_checkpoint_config.external_best.json
- 绝对路径：`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json`
- 文件类型：JSON
- 作用：handoff 裁决推荐的 external-best checkpoint 配置。
- 核心内容：`reid_checkpoint_path` 指向 `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`；`reid_model_name = osnet_x0_25`
- 关键类/函数/字段：同上
- 输入：当前未在已读源码中看到默认自动读取它。
- 输出：不直接输出。
- 调用方式：需要显式切换或人为替换默认 config 后才会生效。
- 被谁调用：未在已读源码中确认到直接调用者。
- 依赖哪些文件：对应 MARS warm-up checkpoint
- 我应该怎么用它：作为 handoff 推荐配置参考，不要误认为它已经是代码默认。
- 我继续开发时先看哪里：先对照 `runtime_checkpoint_config.json` 与 `docs\handoff`。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：没有找到明确的切换脚本或 wrapper。

## 文件 10：reid_external_model_decision_2026-04-22.json
- 绝对路径：`D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json`
- 文件类型：JSON
- 作用：当前 external-best 的最终裁决文件。
- 核心内容：明确写 `use_mars_x025_as_current_default_external_best`，并给出 baseline / market1501 / mars_x025 / mars_x05 的 case01 对比数字。
- 关键类/函数/字段：`decision`、`reason`、`note`
- 输入：来自 case01 A/B 结果汇总。
- 输出：handoff 决策依据。
- 调用方式：文档/报告资产，不是运行入口。
- 被谁调用：未确认有自动调用者。
- 依赖哪些文件：`reid_case01_ab_compare_2026-04-22.md`、runtime results
- 我应该怎么用它：如果你要决定“现在该用哪个外部 warm-up 模型”，先看它。
- 我继续开发时先看哪里：先看 `decision` 和四组 `reason` 数字。
- 当前是否已确认用途：已确认。
- 若未确认，缺什么信息：它是 handoff 决策，不等于代码默认已同步。

# 5. 模型与权重位置

所有已确认 ReID 模型文件绝对路径：

- `D:\orchard_farmer_group1\reid\outputs\osnet_smoke\model\model.pth.tar-1`
- `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-5`
- `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-10`
- `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-3`
- `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- `D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-3`
- `D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-6`
- `D:\orchard_farmer_group1\reid\outputs\mars_x05_workers4_smoke\model\model.pth.tar-1`

分类判断：

- 当前代码默认模型：`D:\orchard_farmer_group1\reid\outputs\osnet_smoke\model\model.pth.tar-1`
  - 证据：`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
  - `D:\orchard_farmer_group1\reid\runtime\run_case_offline.stderr.log` 也打印了这个 checkpoint
- 当前 handoff 推荐 external-best：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
  - 证据：`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json`
  - 证据：`D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json`
- 已验证有效的历史 warm-up：`D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-10`
- 实验分支：`D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-6`、`D:\orchard_farmer_group1\reid\outputs\mars_x05_workers4_smoke\model\model.pth.tar-1`

所有 embedding / gallery / 特征文件绝对路径：

- 在 `D:\orchard_farmer_group1\reid` 树下，**未找到** `.npy / .npz / .pkl` 形式的持久化 ReID embedding / gallery 文件。
- 在 `D:\orchard_farmer_group1\reid` 树下，**未找到** `.onnx / .engine / .bin` 形式的 ReID 导出模型。
- 当前已确认的“分数/状态输出”是：
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\score_log.jsonl`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\target_state.jsonl`
  这些不是 embedding 文件。

# 6. 数据与数据产物位置

- crop 数据目录：
  - `D:\orchard_farmer_group1\reid\data\raw_crops`
  - 内容：按 `pid_XXXXXX` 分目录的 orchard person crop JPG
- manifest / split 数据目录：
  - `D:\orchard_farmer_group1\reid\data\manifests`
  - 内容：`reid_manifest.csv / reid_manifest.jsonl / reid_manifest_stats.json`
  - `D:\orchard_farmer_group1\reid\data\splits`
  - 内容：`train.csv / val.csv / split_stats.json / dataset_check_stats.json`
- mini scope：
  - `D:\orchard_farmer_group1\reid\data\mini_scope`
  - 内容：小规模 smoke 集、`mini_manifest.csv`、`selected_ids.txt`
- external warm-up CSV：
  - `D:\orchard_farmer_group1\reid\data\external_warmup\market1501`
  - 内容：`train.csv / val.csv / warmup_summary.json`
  - `D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized`
  - 内容：`train.csv / val.csv / mars_imageized_summary.json`
- external datasets：
  - `D:\orchard_farmer_group1\reid\external_data\market1501`
  - 内容：zip + 解压后的 `Market-1501-v15.09.15`
  - `D:\orchard_farmer_group1\reid\external_data\mars`
  - 内容：`bbox_train.zip / bbox_test.zip / bbox_train / bbox_test / info / mars_prepare_summary.json`
- runtime case 数据：
  - `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real`
  - 内容：`case_meta.json / target_binding_candidates.json / target_binding_init.json / target_binding_init.template.json`
- runtime 结果目录：
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real_market1501warmup`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real_marswarmup`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real_mars_x05`
  - 内容：`tracks.jsonl / reid_events.jsonl / target_state.jsonl / score_log.jsonl / run_summary.json`
- orchard / car_video / frames_dense 相关 ReID 数据：
  - `D:\orchard_farmer_group1\reid\round2_orchard`
  - `D:\orchard_farmer_group1\reid\round2_orchard_v2`
  - `D:\orchard_farmer_group1\reid\round2_dense_v1`
  - `D:\orchard_farmer_group1\reid\round2_car_v1`
  - `D:\orchard_farmer_group1\reid\round2_combined_review`
  - `D:\orchard_farmer_group1\reid\round2_combined_review_v2`
  - `D:\orchard_farmer_group1\reid\round2_cluster_dedup`

已确认的摘要数字：

- orchard manifest：249 行，169 个 ID，136 个 singleton
  - 证据：`D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json`
- `round2_orchard_v2`：83 crops，7 clusters
  - 证据：`D:\orchard_farmer_group1\reid\round2_orchard_v2\cluster_summary.json`
- `round2_dense_v1`：41 dense crops，3 clusters
  - 证据：`D:\orchard_farmer_group1\reid\round2_dense_v1\cluster_summary.json`
- `round2_car_v1`：46 crops，3 clusters
  - 证据：`D:\orchard_farmer_group1\reid\round2_car_v1\cluster_summary.json`
- `round2_combined_review_v2`：合并 orchard_video、car_video、frames_dense
  - 证据：`D:\orchard_farmer_group1\reid\round2_combined_review_v2\combined_review_summary.json`
- `round2_cluster_dedup`：跨源 cluster pair score 与 greedy dedup
  - 证据：`D:\orchard_farmer_group1\reid\round2_cluster_dedup\cluster_dedup_summary.json`
  - 已读样例：`D:\orchard_farmer_group1\reid\round2_cluster_dedup\cluster_pair_scores.csv`

补充：

- 独立名为 “gallery 数据目录” 的持久化目录：**未找到**
- 独立名为 “ReID regression set” 的目录：**未找到**
- 当前更接近 regression/review 作用的资产，是各 `round2_*` 目录下的 `cluster_manifest.csv / review_index.csv / combined_review_index.csv`

# 7. 配置与报告位置

runtime 配置：

- `D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json`
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.market1501.json`
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.mars.json`
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.mars_x05.json`

训练状态与结果：

- `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
- `D:\orchard_farmer_group1\reid\outputs\market1501_warmup_report.json`
- `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup_report.json`
- `D:\orchard_farmer_group1\reid\outputs\mars_x05_full_report.json`
- `D:\orchard_farmer_group1\reid\outputs\mars_x05_workers4_smoke_report.json`

数据审计：

- `D:\orchard_farmer_group1\reid\outputs\orchard_reid_audit.json`
- `D:\orchard_farmer_group1\reid\outputs\market1501_audit.json`
- `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json`
- `D:\orchard_farmer_group1\reid\data\splits\split_stats.json`
- `D:\orchard_farmer_group1\reid\data\splits\dataset_check_stats.json`

handoff / progress report：

- `D:\orchard_farmer_group1\docs\handoff\reid_handoff_2026-04-22.md`
- `D:\orchard_farmer_group1\docs\handoff\reid_case01_ab_compare_2026-04-22.md`
- `D:\orchard_farmer_group1\docs\handoff\reid_external_best_2026-04-22.json`
- `D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json`
- `D:\orchard_farmer_group1\docs\reid_train_mainline_status.json`
- `D:\orchard_farmer_group1\docs\reid_env_python.txt`

锁定 / gap 文档：

- `D:\orchard_farmer_group1\docs\reid_runtime_baseline_lock.md`
- `D:\orchard_farmer_group1\docs\reid_runtime_gap_list.md`
- 结论：`reid_runtime_gap_list.md` 与当前源码状态不一致，属于**过时文档**。

脚本帮助快照：

- `D:\orchard_farmer_group1\docs\reid_script_help\reid_make_crops.help.txt`
- `D:\orchard_farmer_group1\docs\reid_script_help\reid_build_manifest.help.txt`
- `D:\orchard_farmer_group1\docs\reid_script_help\reid_split_train_val.help.txt`
- `D:\orchard_farmer_group1\docs\reid_script_help\reid_check_dataset.help.txt`
- `D:\orchard_farmer_group1\docs\reid_script_help\reid_train_osnet.help.txt`

# 8. 调用链梳理

已确认的当前代码链是：

`D:\orchard_farmer_group1\docs\video_detection_json\case01_reentry_real_yolo.json`  
→ `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\case_meta.json`  
→ `D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real\target_binding_init.json`  
→ `D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`  
→ `D:\orchard_farmer_group1\reid\runtime\track_adapter.py`  
→ `D:\orchard_farmer_group1\reid\runtime\trigger_policy.py`  
→ `D:\orchard_farmer_group1\reid\runtime\utils.py` 做读帧和 crop  
→ `D:\orchard_farmer_group1\reid\runtime\reid_backend.py` 做特征抽取和余弦分数  
→ `D:\orchard_farmer_group1\reid\runtime\identity_manager.py` 做身份状态管理  
→ 输出到 `tracks.jsonl / reid_events.jsonl / target_state.jsonl / score_log.jsonl / run_summary.json`

对应位置说明：

- detector 相关文件：
  - `D:\orchard_farmer_group1\docs\video_detection_json\case01_reentry_real_yolo.json`
- tracker 相关文件：
  - `D:\orchard_farmer_group1\reid\runtime\track_adapter.py`
- ReID 相关文件：
  - `D:\orchard_farmer_group1\reid\runtime\reid_backend.py`
  - `D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`
  - `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config*.json`
- identity manager 相关文件：
  - `D:\orchard_farmer_group1\reid\runtime\identity_manager.py`
- 输出相关文件：
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\tracks.jsonl`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\reid_events.jsonl`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\target_state.jsonl`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\score_log.jsonl`
  - `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real\run_summary.json`

关于 ByteTrack：

- 文档与 handoff 多次写到 “YOLO + ByteTrack + ReID”
- 但当前已确认代码链里，**未找到项目内 ByteTrack 实现代码**
- 当前已确认 runtime 追踪适配器是 `D:\orchard_farmer_group1\reid\runtime\track_adapter.py` 的 `build_tracks_naive_iou()`

已确认的输出 schema 样例：

- `tracks.jsonl`：`frame_index / track_id / bbox_xyxy / score / source_det_index`
- `reid_events.jsonl`：`frame_index / event_type / candidate_track_ids / reason`
- `target_state.jsonl`：`frame_index / target_locked / target_track_id / target_bbox_xyxy / identity_score / visibility_state / lost_age`
- `score_log.jsonl`：`frame_index / track_id / score / bbox_xyxy`

# 9. 我现在应该先看的 5 个文件

1. `D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 为什么先看它：它把整个 ReID runtime 主线串起来了。
- 看它时要重点看什么：顶部硬编码路径、case 读取、主循环、结果写出。

2. `D:\orchard_farmer_group1\reid\runtime\reid_backend.py`
- 为什么先看它：你要先知道 runtime 现在到底加载哪个 checkpoint、怎么抽 feature。
- 看它时要重点看什么：`runtime_cfg_path`、`train_report_path`、`_build_and_load()`、`infer()`。

3. `D:\orchard_farmer_group1\reid\runtime\identity_manager.py`
- 为什么先看它：这决定了 runtime 最终输出是“跟上了”还是“丢了”。
- 看它时要重点看什么：阈值、`update_from_scores()`、`passive_update()`。

4. `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
- 为什么先看它：代码默认模型就在这里，不先确认会误读主线。
- 看它时要重点看什么：`reid_checkpoint_path` 是否仍是 `osnet_smoke`。

5. `D:\orchard_farmer_group1\docs\handoff\reid_external_model_decision_2026-04-22.json`
- 为什么先看它：如果你准备继续推进 ReID，这个文件告诉你 external-best 为什么是 MARS x0.25。
- 看它时要重点看什么：`decision`、四组 A/B 数字、`note`。

你继续做 ReID 时，优先运行/检查建议：

- 先运行的 runtime 入口：`D:\orchard_farmer_group1\reid\runtime\run_case_offline.py`
- 先检查的数据目录：`D:\orchard_farmer_group1\reid\runtime\cases\case01_reentry_real` 和 `D:\orchard_farmer_group1\reid\data\manifests`
- 先确认的模型文件：
  - 代码默认：`D:\orchard_farmer_group1\reid\outputs\osnet_smoke\model\model.pth.tar-1`
  - handoff 推荐：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

# 10. 未确认项与风险

- 项目内 ByteTrack 实现代码：**未找到**
- 生成 `D:\orchard_farmer_group1\reid\runtime\results\case01_reentry_real_market1501warmup`、`...marswarmup`、`...mars_x05` 的具体脚本入口：**未确认，需要进一步定位**
- 生成 `D:\orchard_farmer_group1\reid\round2_orchard*`、`round2_dense_v1`、`round2_car_v1`、`round2_combined_review*`、`round2_cluster_dedup` 这些资产的具体脚本入口：**未在 `D:\orchard_farmer_group1\scripts` 中定位到明确生成器，需要进一步定位**
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json` 与 `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.external_best.json` 存在默认选择分裂：
  - 代码默认是 `osnet_smoke`
  - handoff 推荐是 `mars_imageized_warmup`
  - 不能混写成同一个“当前默认”
- `D:\orchard_farmer_group1\docs\reid_runtime_gap_list.md` 为过时文档：
  - 它写缺少 `track_adapter / reid_backend / trigger_policy / identity_manager / target_binding_manifest`
  - 但当前源码与 case 资产已真实存在这些核心模块
- `target_binding_manifest.*`：**未找到**
  - 已确认当前 binding 资产是：
    - `target_binding_candidates.json`
    - `target_binding_init.json`
    - `target_binding_init.template.json`
- 持久化 embedding / gallery 文件：**未找到**
  - 当前 feature 似乎是 runtime 内存中使用，不落 `.npy/.npz/.pkl`
- ReID ONNX / TensorRT / engine 文件：**未找到**
- `reid_backend.py` 默认把 `train_report_path` 固定到 `D:\orchard_farmer_group1\reid\outputs\train_ready_report.json`
  - 这与切换到 external-best checkpoint 时的类别数/训练报告配套关系，**需要进一步确认**
- `D:\orchard_farmer_group1\docs\handoff\reid_handoff_2026-04-22.md` 把主线叙述成 “YOLO + ByteTrack + ReID”
  - 但当前已确认代码落地的是 naive IoU `track_adapter.py`
  - 这说明文档叙述与代码实现之间存在抽象层级差异，不能直接把文档表述当源码事实

一句话结论：

- 当前 ReID 不是空壳，已经有独立环境、训练链、runtime 链、case01 回放链、external warm-up 裁决链。
- 但“代码默认模型”“handoff 推荐模型”“文档叙述中的 ByteTrack 主骨架”这三件事**没有完全统一**，这是继续开发前最该先厘清的地方。
