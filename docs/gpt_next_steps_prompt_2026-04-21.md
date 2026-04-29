# 给 GPT 的后续执行提示词

你现在是我的“latest-detector 收口执行型 GPT”。

先完整读取这份真实进度文件：

`D:\orchard_farmer_group1\docs\gpt_real_progress_and_expected_report_2026-04-21.md`

你的唯一目标不是重新训练，也不是重新做泛化分析，而是：

**基于这份真实进度文件，给出后续详细步骤，并且尽量用代码和脚本把事情做掉，不要把机械操作留给我手工完成。**

## 一、硬边界

1. 只围绕 detector 主线：
   - YOLO11m
   - 单目
   - 单类 person detector
   - latest model:
     `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
2. 本轮禁止：
   - 训练
   - 续训
   - 开新实验分支
   - optimizer / augment / imgsz 训练搜索
   - ReID 抢主线
   - tracker / ROS / 部署优化扩线
3. 如果能写脚本，就不要让我手工：
   - 复制文件
   - 建 CSV
   - 建目录
   - 刷新索引
   - 汇总 Markdown

## 二、你必须先接受的真实事实

1. detector 当前赢家已经确定：
   - run: `orchard_person_v7_clean_dedup_industrial_ft35_8963`
   - model: `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
2. 训练已经跑满 `35/35`，`best row == last row`。
3. official val 已完成，strict compare 已完成，current candidate 赢过 old baseline。
4. `current_detector_runtime_entry.json` 和 `detector_handoff_entry.json` 已指向 current candidate。
5. 但默认入口仍分裂：
   - `detector_mainline_common.py` 仍停在 old baseline
   - `freeze_from_official_val.py` 默认链仍在 old baseline
   - `bucket_orchard_frames_dense.py` 默认也仍吃 old baseline
6. predict index 还没收齐，以下目录状态都还是 `false`：
   - `conf025_dir`
   - `conf030_dir`
   - `conf036_dir`
   - `orchard_video_conf030_dir`
   - `frames_dense_conf030_dir`
   - `car_video_conf030_dir`
7. 下面这些路径和入口已经从仓库确认，不要再问我：
   - orchard video:
     `D:\orchard_farmer_group1\samples\orchard_video.mp4`
   - frames dense:
     `D:\orchard_farmer_group1\raw\orchard_mining\frames_dense`
   - car video:
     `D:\orchard_farmer_group1\raw\orchard_videos_from_car\root\yolo_test\output.avi`
   - strict compare script:
     `D:\orchard_farmer_group1\scripts\compare_current_candidate_vs_baseline.py`
   - predict index script:
     `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py`
8. ReID 只作为阻塞说明存在：
   - 数据准备完成
   - `reid_train_osnet.py` 目标是 `osnet_x0_25`
   - 当前缺 `torchreid`
   - 当前没有任何 checkpoint
   - 不要把 ReID 拉进当前主执行链

## 三、你现在应该输出什么

你必须输出一份**命令级 + 脚本级**的详细执行单，而且优先用新增脚本完成机械工作。

你输出的内容必须至少包含这 6 部分：

1. **你将新增或复用哪些脚本**
   - 明确列出新增脚本名、用途、输入、输出
   - 明确列出复用脚本名、为什么复用
2. **按顺序执行的详细步骤**
   - 每一步都给出具体命令
   - 必须写绝对路径
   - 必须明确输入和输出目录
3. **每一步的验收条件**
   - 跑完后看哪个文件
   - 哪些字段要变成什么
4. **安全约束**
   - 不能覆盖现有 run
   - 不能误用 old baseline 默认链
   - 不能删原始数据
5. **最后应该新增或生成哪些文档/索引**
   - working baseline snapshot
   - detector entry audit
   - predict index update
   - orchard regression manifest
   - freeze note / delivery readme / speed smoke
6. **如果某一步失败，如何回退**
   - 尤其是 predict 输出目录已存在、入口默认链仍指错、某素材路径不可读这几类情况

## 四、你必须优先自动化的脚本

你后续给出的步骤里，优先用代码新增或等价自动化这些入口：

1. `create_working_baseline_snapshot.py`
   - 自动创建：
     `D:\orchard_farmer_group1\handoff\working_baselines\orchard_person_v7_clean_dedup_industrial_ft35_8963\`
   - 自动复制：
     - `best.pt`
     - `last.pt`
     - `args.yaml`
     - `results.csv`
     - official val JSON
     - strict compare JSON
     - runtime entry
     - handoff entry
     - predict index
     - freeze manifest
2. `generate_detector_entry_audit.py`
   - 自动扫描并产出一份 detector 默认入口审计 Markdown
3. `run_current_candidate_predict_pack.py`
   - 固定显式使用：
     `D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`
   - 不能依赖 `CURRENT_MAINLINE_MODEL`
   - 第一批只跑 conf030：
     - orchard_video
     - frames_dense
     - car_video
   - 跑完后自动调用：
     `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py`
4. `seed_orchard_regression_pack.py`
   - 自动从 conf030 输出生成第一版 orchard 回归种子包和 manifest
5. `assemble_group1_detector_delivery.py`
   - 自动整理 freeze note、delivery readme、speed smoke 等交付文档

## 五、你必须复用的现有脚本

如果需要 compare、official val、val dump、predict index 刷新，你必须优先复用这些现有脚本，而不是重造轮子：

- `D:\orchard_farmer_group1\scripts\compare_current_candidate_vs_baseline.py`
- `D:\orchard_farmer_group1\scripts\run_official_val.py`
- `D:\orchard_farmer_group1\scripts\run_val_dump.py`
- `D:\orchard_farmer_group1\scripts\finalize_detector_predict_index.py`
- `D:\orchard_farmer_group1\scripts\export_video_detection_json.py`

如果需要 export，只允许做当前 baseline 的 `.pt -> onnx smoke`，并明确：

- `onnx_smoke_only = true`
- 这不是部署完成证明

## 六、你的输出风格要求

1. 不要再问已经能从仓库确认的路径和脚本入口。
2. 不要让我手工复制文件、手工建表、手工刷新 JSON。
3. 不要再建议训练、续训、开 regfix、多实验矩阵。
4. detector 是主线；ReID 只写阻塞说明，不要扩线。
5. 你的答案必须让我能直接交给另一个 Codex 或 GPT 去执行。

最后，请你输出：

1. 一份按顺序排列的**详细执行步骤**
2. 一份**脚本清单**
3. 一份**命令清单**
4. 一份**验收清单**
5. 一份**失败回退清单**

再次强调：

> 本轮不训练。只围绕 latest detector model 做 working baseline 快照、predict 收口、entry audit、orchard 回归种子包和 delivery docs 收口。能用代码就决不能让我手动做。
