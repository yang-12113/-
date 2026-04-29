# orchard_farmer_group1 详细文件目录与说明

## 1. 项目目录树

说明：以下目录树基于已复核的项目结构整理；`.venv` 只展开到环境痕迹层级，不深入 `site-packages`；图片、权重、视频、ROS bag 等二进制资产未直接解析内容，仅记录路径/类型/大小/推测用途。

```text
D:\orchard_farmer_group1
├─ .venv
│  ├─ Include
│  ├─ Lib\site-packages  （第三方包目录，未展开）
│  ├─ Scripts\python.exe / pip.exe / yolo.exe
│  ├─ share
│  └─ pyvenv.cfg
├─ baselines
│  ├─ day2_pennfudan_yolo11m\best.pt / best.onnx
│  └─ day3_box_only_failed_baseline\best.pt
├─ datasets
│  ├─ orchard_person_v1\data.yaml / images\train / images\val / labels\train / labels\val / labels\*.cache
│  ├─ orchard_person_v2\data.yaml / images\train / images\val / labels\train / labels\val / labels\*.cache
│  ├─ orchard_person_v3_mixed\data.yaml / images\train / images\val / labels\train / labels\val
│  ├─ dense_person_pretrain\data.yaml / images\train / images\val / images\*.npy / labels\train / labels\val / labels\*.cache
│  ├─ orchard_person_v4_hard\data.yaml / images\train / images\val / images\*.npy / labels\train / labels\val / labels\*.cache
│  ├─ orchard_person_v5_focus\data.yaml / images\train / images\val / labels\train / labels\val / labels\*.cache
│  └─ orchard_person_v6_targeted\data.yaml / images\train / images\val / labels\train / labels\val / labels\*.cache
├─ docs
│  ├─ env_group1_day1.md
│  ├─ label_rules_v1.md
│  ├─ day2_train_log.md
│  ├─ # Day2 训练记录.txt
│  ├─ day3_error_review.md
│  ├─ day3_train_log.md
│  ├─ day4_train_log.md
│  ├─ label_rules_orchard_v2.md
│  └─ requirements_freeze.txt
├─ downloads
│  ├─ penn_fudan\extract\PennFudanPed\PNGImages / PedMasks / Annotation / readme
│  └─ orchard_v2\incoming  （空目录）
├─ exports\yolo11m.pt / yolo11m.onnx
├─ handoff
│  ├─ weights\best.pt / best.onnx
│  ├─ config  （空目录）
│  ├─ docs  （空目录）
│  ├─ scripts  （空目录）
│  └─ testset  （空目录）
├─ hard_cases\false_positive_bg / multi_person / possible_false_negative
├─ logs\day2_train_console.txt / day2_val_console.txt
├─ packages  （空目录）
├─ raw
│  ├─ dense_people\crowdhuman_rf\data.yaml / README.dataset.txt / train\images / train\labels
│  ├─ dense_people\widerperson_rf\data.yaml / README.dataset.txt / train-valid-test\images / train-valid-test\labels
│  ├─ orchard_v2\box_v2\data.yaml / README.dataset.txt / train-valid-test\images / train-valid-test\labels
│  ├─ orchard_v2\trunk_v3\data.yaml / README.dataset.txt / train-valid-test\images / train-valid-test\labels
│  ├─ orchard_videos_from_car\source_manifest.jsonl / output.avi
│  ├─ orchard_videos_from_car\camera_bag\metadata.yaml / camera_bag_0.db3
│  ├─ orchard_videos_from_car\camera_bag_1\metadata.yaml / camera_bag_1_0.db3
│  ├─ orchard_videos_from_car_new  （空目录）
│  ├─ orchard_mining\frames_all / buckets / to_label / frames_dense / buckets_dense / to_label_dense
│  ├─ orchard_manual_label_package\images / manifest.csv / README_label_rules.txt
│  ├─ orchard_manual_yolo_dense  （空目录）
│  ├─ images  （空目录）
│  └─ labels  （空目录）
├─ runs
│  ├─ smoke_train\args.yaml
│  ├─ orchard_person_v1_e10_640\args.yaml / results.csv / weights
│  ├─ orchard_person_v1_e10_6402 / orchard_person_v1_e10_6403
│  ├─ orchard_person_v2_ft_from_day2_box_e20_6402\args.yaml / results.csv / weights
│  ├─ dense_person_pre_adapt_yolo11m_e10_960 / dense_person_pre_adapt_yolo11m_e10_9602
│  ├─ dense_person_pre_adapt_yolo11m_e25_960_unfreeze
│  ├─ orchard_person_v4_hard_ft_yolo11m_e25_960\args.yaml / results.csv / weights
│  ├─ orchard_person_v4_hard_refine_ms_e15_960 / orchard_person_v4_hard_refine_stable_e12_960
│  ├─ orchard_person_v4_hard_refine_conservative_e10_896
│  ├─ orchard_person_v5_focus_ft_from_box_e20_896\args.yaml / results.csv / weights
│  ├─ orchard_person_v6_targeted_ft_from_v5_e12_896\args.yaml / results.csv / weights
│  ├─ detect\val* / detect\predict*
│  ├─ day3_before_ft_predict* / day3_after_ft_predict*
│  ├─ day4_v4_after_predict*
│  ├─ day5_v5_focus_after_predict_conf036
│  └─ day6_v6_targeted_after_predict_conf036
├─ samples\test.jpg / orchard_video.mp4 / extracted_frames（空目录）
├─ scripts\*.py  （18 个项目自有脚本）
├─ yolo11m.pt
└─ yolo26n.pt
```

## 2. 目录逐项说明

### 目录：D:\orchard_farmer_group1\docs

- 作用：记录环境、标注规范、Day2-Day4 训练过程、错误复盘和依赖清单。
- 重要文件：`env_group1_day1.md`、`day2_train_log.md`、`day3_train_log.md`、`day4_train_log.md`、`label_rules_v1.md`、`label_rules_orchard_v2.md`、`requirements_freeze.txt`。
- 与其他目录关系：为 `scripts` 的数据处理和 `runs` 的训练结果提供文字解释；与 `datasets`、`raw`、`baselines`、`handoff` 对应。
- 所处流程阶段：项目早期到中期记录，覆盖 Day1 环境、Day2 baseline、Day3 果园微调、Day4 主线决策。

### 目录：D:\orchard_farmer_group1\scripts

- 作用：项目自有流程脚本目录，覆盖数据转换、数据集构建、训练前检查、hard case 挖掘、车载抽帧、分桶和人工标注包准备。
- 重要文件：18 个 Python 脚本，重点是 `prepare_pennfudan_to_yolo.py`、`box_to_person_only.py`、`make_orchard_person_v3_mixed.py`、`build_dense_and_v4.py`、`build_orchard_v5_focus.py`、`build_orchard_v6_targeted.py`、`mine_hard_cases.py`、`extract_frames_from_car_data_dense.py`、`bucket_orchard_frames_dense.py`、`plan_orchard_labeling_dense.py`、`prepare_step0_label_package.py`。
- 与其他目录关系：读取 `downloads`、`raw`、`datasets`、`runs`，生成或更新 `datasets`、`hard_cases`、`raw\orchard_mining`、`raw\orchard_manual_label_package`。
- 所处流程阶段：贯穿整个项目，是还原主线进度的核心证据。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v1

- 作用：Day2 Penn-Fudan 转 YOLO 后的首版单类 `person` 数据集。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`、`labels\*.cache`。
- 与其他目录关系：由 `scripts\prepare_pennfudan_to_yolo.py` 生成；被 `runs\orchard_person_v1_e10_640*` 使用。
- 所处流程阶段：Day2 baseline 数据。计数：`train 136 / val 34`。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v2

- 作用：由果园 `box_v2` 转成单类 `person` 的 box-only 果园域数据集。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`。
- 与其他目录关系：由 `scripts\box_to_person_only.py` 从 `raw\orchard_v2\box_v2` 生成；被 `runs\orchard_person_v2_ft_from_day2_box_e20_6402` 使用；也作为 v3/v5/v6 的重要来源。
- 所处流程阶段：Day3 果园域初始微调数据。计数：`train 495 / val 210`。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed

- 作用：把 v2 与 trunk_v3 中 person 正样本及负样本混合，扩展果园域训练覆盖。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`。
- 与其他目录关系：由 `scripts\make_orchard_person_v3_mixed.py` 生成；后续 v4 hard 构建使用它作为 orchard 部分来源。
- 所处流程阶段：Day3/Day4 的混合数据准备。计数：`train 1515 / val 210`。

### 目录：D:\orchard_farmer_group1\datasets\dense_person_pretrain

- 作用：从 CrowdHuman/WiderPerson 等密集行人数据构建的 dense person 预适配数据集。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`、`images\*.npy`、`labels\*.cache`。
- 与其他目录关系：由 `scripts\build_dense_and_v4.py` 从 `raw\dense_people` 生成；被 dense 预适配训练 run 使用。
- 所处流程阶段：Day4 之后的 dense person 预适配阶段。计数：`train 2850 / val 450`。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v4_hard

- 作用：由 v3 orchard 数据和 dense 样本混合而成的 hard 数据集，当前最佳指标分支使用它训练。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`、`images\*.npy`、`labels\*.cache`。
- 与其他目录关系：由 `scripts\build_dense_and_v4.py` 生成；被 `runs\orchard_person_v4_hard_ft_yolo11m_e25_960` 和多个 refine run 使用。
- 所处流程阶段：dense 预适配后的果园 hard 训练阶段。计数：`train 2715 / val 210`。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v5_focus

- 作用：在 box/trunk 基础上加入 hard case 样本形成的 focus 数据集。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`。
- 与其他目录关系：与 `scripts\build_orchard_v5_focus.py`、`hard_cases`、`runs\orchard_person_v5_focus_ft_from_box_e20_896` 相关；后续 v6 从 v5 复制并增强。
- 所处流程阶段：Day5/后续主线数据集。计数：`train 1617 / val 210`。v5 初始完整来源未发现足够证据完全追溯。

### 目录：D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted

- 作用：基于 v5 进一步按 edge、close、crowd、tiny 等困难类别做 targeted 增强的当前主线最新训练数据集。
- 重要文件：`data.yaml`、`images\train`、`images\val`、`labels\train`、`labels\val`。
- 与其他目录关系：由 `scripts\build_orchard_v6_targeted.py` 构建；被 `runs\orchard_person_v6_targeted_ft_from_v5_e12_896` 训练；其 val 推理结果被 `scripts\mine_hard_cases.py` 使用。
- 所处流程阶段：当前主线最新训练数据阶段。计数：`train 2195 / val 210`。

### 目录：D:\orchard_farmer_group1\raw\orchard_v2

- 作用：果园 Roboflow 原始数据目录，包含 box_v2 和 trunk_v3 两套来源。
- 重要文件：`box_v2\data.yaml`、`trunk_v3\data.yaml`、各 split 的 `images`/`labels`。
- 与其他目录关系：`box_v2` 转成 v2；`trunk_v3` 参与 v3 mixed。
- 所处流程阶段：果园域原始标注来源。

### 目录：D:\orchard_farmer_group1\raw\dense_people

- 作用：密集行人外部数据来源，用于 dense person 预适配。
- 重要文件：`crowdhuman_rf\data.yaml`、`widerperson_rf\data.yaml`、对应 `README.dataset.txt` 和 YOLO split。
- 与其他目录关系：由 `scripts\build_dense_and_v4.py` 读取，生成 `datasets\dense_person_pretrain` 和 v4 hard 的 dense 部分。
- 所处流程阶段：dense person 预适配数据准备。

### 目录：D:\orchard_farmer_group1\raw\orchard_videos_from_car

- 作用：真实车载采集数据来源，包含 ROS2 bag 和 AVI。
- 重要文件：`source_manifest.jsonl`、`camera_bag\metadata.yaml`、`camera_bag\camera_bag_0.db3`、`camera_bag_1\metadata.yaml`、`camera_bag_1\camera_bag_1_0.db3`、`output.avi`。
- 与其他目录关系：被 `extract_frames_from_car_data.py` 和 `extract_frames_from_car_data_dense.py` 抽帧到 `raw\orchard_mining`。
- 所处流程阶段：最新真实车载 orchard-only 数据来源。`.db3`、`.avi` 未直接解析内容，仅记录路径/类型/大小/推测用途。

### 目录：D:\orchard_farmer_group1\raw\orchard_mining

- 作用：车载抽帧、自动分桶、待标注抽样工作区。
- 重要文件：`frames_all`、`buckets`、`to_label`、`frames_dense`、`buckets_dense`、`to_label_dense`。
- 与其他目录关系：由抽帧、分桶、规划脚本生成；`to_label_dense` 被 `prepare_step0_label_package.py` 打包到 `raw\orchard_manual_label_package`。
- 所处流程阶段：人工复标前的数据筛选阶段。关键计数：`frames_dense = 255`。

### 目录：D:\orchard_farmer_group1\raw\orchard_manual_label_package

- 作用：最新人工标注输入包。
- 重要文件：`images`、`manifest.csv`、`README_label_rules.txt`。
- 与其他目录关系：由 `scripts\prepare_step0_label_package.py` 从 `raw\orchard_mining\to_label_dense` 生成；标注结果应导出到 `raw\orchard_manual_yolo_dense`。
- 所处流程阶段：当前主线最新落点。关键计数：`images = 255`，`manifest.csv = 255` 行。

### 目录：D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense

- 作用：预期接收人工标注导出的 YOLO 数据。
- 重要文件：当前为空，未发现 `data.yaml`、`images`、`labels` 或标注文件。
- 与其他目录关系：应由人工标注工具导出后成为下一版数据集构建来源。
- 所处流程阶段：尚未完成的人工标注回流阶段。

### 目录：D:\orchard_farmer_group1\runs

- 作用：Ultralytics 训练、验证、推理输出目录。
- 重要文件：各 run 的 `args.yaml`、`results.csv`、`weights\best.pt`、`weights\last.pt`、推理图片和 labels。
- 与其他目录关系：读取 `datasets` 训练；输出权重和推理结果；Day6 推理结果被 `hard_cases` 挖掘使用。
- 所处流程阶段：训练/验证/推理全流程证据目录。

### 目录：D:\orchard_farmer_group1\baselines

- 作用：归档早期稳定基线和失败基线。
- 重要文件：`day2_pennfudan_yolo11m\best.pt`、`day2_pennfudan_yolo11m\best.onnx`、`day3_box_only_failed_baseline\best.pt`。
- 与其他目录关系：Day2 baseline 与 `handoff\weights`、`runs\orchard_person_v1_e10_640` 对应；Day3 failed baseline 与 v2 微调 run 对应。
- 所处流程阶段：历史基线/对照阶段。

### 目录：D:\orchard_farmer_group1\handoff

- 作用：交接目录。
- 重要文件：`weights\best.pt`、`weights\best.onnx`。
- 与其他目录关系：目前只整理了 Day2 权重；`config`、`docs`、`scripts`、`testset` 为空。
- 所处流程阶段：早期 Day2 交接，不是最新主线交接。

### 目录：D:\orchard_farmer_group1\exports

- 作用：Day1 YOLO11m 冒烟/导出产物。
- 重要文件：`yolo11m.pt`、`yolo11m.onnx`。
- 与其他目录关系：对应 `docs\env_group1_day1.md` 的 ONNX 冒烟验证。
- 所处流程阶段：环境验证/模型导出早期阶段。

### 目录：D:\orchard_farmer_group1\logs

- 作用：Day2 控制台日志目录。
- 重要文件：`day2_train_console.txt`、`day2_val_console.txt`。
- 与其他目录关系：补充 `docs\day2_train_log.md` 与 `runs\orchard_person_v1_e10_640*` 的训练/验证证据。
- 所处流程阶段：Day2 baseline 训练验证日志。

### 目录：D:\orchard_farmer_group1\downloads

- 作用：下载/解压的外部数据缓存。
- 重要文件：`penn_fudan\extract\PennFudanPed` 下的 `PNGImages`、`PedMasks`、`Annotation`、`readme`；`orchard_v2\incoming` 为空。
- 与其他目录关系：Penn-Fudan 被转成 v1；`orchard_v2\incoming` 当前未发现有效用途。
- 所处流程阶段：原始外部数据缓存。

### 目录：D:\orchard_farmer_group1\samples

- 作用：样例图片/视频与早期抽帧输出位置。
- 重要文件：`test.jpg`、`orchard_video.mp4`、`extracted_frames`。
- 与其他目录关系：Day2 样例推理使用 `test.jpg`；`extract_frames.py` 可从 `orchard_video.mp4` 抽帧。
- 所处流程阶段：早期样例推理/视频测试。图片和视频未直接解析内容，仅记录路径/类型/大小/推测用途。

### 目录：D:\orchard_farmer_group1\.venv

- 作用：Python 虚拟环境，不属于项目自有源码/数据。
- 重要文件：`pyvenv.cfg`、`Scripts\python.exe`、`Scripts\pip.exe`、第三方包目录 `Lib\site-packages`。
- 与其他目录关系：支撑脚本运行和 YOLO 训练。环境证据还见 `docs\requirements_freeze.txt`。
- 所处流程阶段：环境痕迹。仅汇总，不展开 `site-packages`。关键环境：`Python 3.11.5`、`torch`、`torchvision`、`torchaudio`、`ultralytics`、`onnx`、`onnxruntime-gpu`、`rosbags`、`roboflow`。

### 目录：D:\orchard_farmer_group1\hard_cases

- 作用：hard case 挖掘结果池。
- 重要文件：`false_positive_bg`、`multi_person`、`possible_false_negative`。
- 与其他目录关系：与 `scripts\mine_hard_cases.py`、`runs\day6_v6_targeted_after_predict_conf036` 相关；部分样本也被 v5 focus 使用。
- 所处流程阶段：模型错误回看/困难样本积累。当前是混合池，不能简单当作单轮纯净来源。

### 目录：D:\orchard_farmer_group1\packages

- 作用：预留打包目录。
- 重要文件：当前为空。
- 与其他目录关系：未发现它被当前脚本或主线实际使用。
- 所处流程阶段：空壳/未整理完成。

## 3. 关键文件逐项说明

### 文件：D:\orchard_farmer_group1\docs\env_group1_day1.md

- 路径：`D:\orchard_farmer_group1\docs\env_group1_day1.md`
- 类型：Markdown 文档。
- 作用：记录 Day1 环境搭建与 YOLO11m ONNX 冒烟。
- 关键内容摘要：Windows 11、RTX 4060 Laptop 8GB、i9-13900H、Python 3.11.5、`.venv`、`torch 2.7.1+cu118`、`ultralytics 8.4.38`，并记录 ONNX 导出测试。
- 它说明项目进展到了哪一步：Day1 已完成环境准备和模型导出冒烟。文档提到根目录 `yolo11m.onnx`，当前未发现该文件，实际发现 `D:\orchard_farmer_group1\exports\yolo11m.onnx`。

### 文件：D:\orchard_farmer_group1\docs\label_rules_v1.md

- 路径：`D:\orchard_farmer_group1\docs\label_rules_v1.md`
- 类型：Markdown 文档。
- 作用：早期标注规则。
- 关键内容摘要：单类 `person`，只做 bbox，不做 ID、pose、face。
- 它说明项目进展到了哪一步：项目从一开始就是单类 person 检测，不是跟踪或姿态项目。

### 文件：D:\orchard_farmer_group1\docs\day2_train_log.md

- 路径：`D:\orchard_farmer_group1\docs\day2_train_log.md`
- 类型：Markdown 文档。
- 作用：记录 Day2 Penn-Fudan baseline。
- 关键内容摘要：`orchard_person_v1`，train 136/val 34，YOLO11m，10 epoch，640，batch 4，seed 42，完成验证、样例推理、ONNX 导出和 handoff。
- 它说明项目进展到了哪一步：已完成首个可训练 baseline 和早期交接。

### 文件：D:\orchard_farmer_group1\docs\# Day2 训练记录.txt

- 路径：`D:\orchard_farmer_group1\docs\# Day2 训练记录.txt`
- 类型：TXT 文档。
- 作用：Day2 训练记录的重复/历史版本。
- 关键内容摘要：内容与 `day2_train_log.md` 高度重合，但存在编码异常和路径/输出编号不一致。
- 它说明项目进展到了哪一步：可作为 Day2 辅助证据，但不应作为唯一权威记录。

### 文件：D:\orchard_farmer_group1\docs\day3_error_review.md

- 路径：`D:\orchard_farmer_group1\docs\day3_error_review.md`
- 类型：Markdown 文档。
- 作用：Day3 错误复盘。
- 关键内容摘要：记录 Day2 baseline 和 v2 val 上的问题，包括多人物、背景误检、远处小人漏检。
- 它说明项目进展到了哪一步：项目已从通用行人 baseline 进入果园域错误分析阶段。该文件存在转义异常，阅读时需注意格式噪声。

### 文件：D:\orchard_farmer_group1\docs\day3_train_log.md

- 路径：`D:\orchard_farmer_group1\docs\day3_train_log.md`
- 类型：Markdown 文档。
- 作用：记录 Day3 果园域 box-only 微调和 v3 mixed 数据构建。
- 关键内容摘要：保持 YOLO11m、单目、单类 person；`box_v2` 转 `orchard_person_v2`，v2 train 495/val 210；box-only 微调指标约 `0.739/0.556/0.681/0.393`；同步构建 v3 mixed。
- 它说明项目进展到了哪一步：完成果园域第一轮迁移，但发现 box-only 不足。

### 文件：D:\orchard_farmer_group1\docs\day4_train_log.md

- 路径：`D:\orchard_farmer_group1\docs\day4_train_log.md`
- 类型：Markdown 文档。
- 作用：Day4 主线决策和后续方向记录。
- 关键内容摘要：继续 YOLO11m，单目，单类，不切 tracker/ReID/第二相机；准备 dense/occlusion 数据、hard cases、imgsz 960。
- 它说明项目进展到了哪一步：从单纯微调进入 dense person 预适配和 hard case 数据闭环规划。

### 文件：D:\orchard_farmer_group1\docs\label_rules_orchard_v2.md

- 路径：`D:\orchard_farmer_group1\docs\label_rules_orchard_v2.md`
- 类型：Markdown 文档。
- 作用：果园域标注规则。
- 关键内容摘要：强调低机位、远处小人、背身、弯腰、遮挡等果园场景 person 标注规则。
- 它说明项目进展到了哪一步：人工标注和数据集构建已针对果园域细化。

### 文件：D:\orchard_farmer_group1\docs\requirements_freeze.txt

- 路径：`D:\orchard_farmer_group1\docs\requirements_freeze.txt`
- 类型：依赖冻结清单。
- 作用：记录 Python 环境依赖。
- 关键内容摘要：包含 `torch 2.7.1+cu118`、`torchvision 0.22.1+cu118`、`ultralytics 8.4.38`、`onnx`、`onnxruntime-gpu`、`rosbags`、`roboflow` 等。
- 它说明项目进展到了哪一步：环境已具备训练、导出、ROS bag 读取和 Roboflow 数据处理能力。

### 文件：D:\orchard_farmer_group1\scripts\inspect_pennfudan_layout.py

- 路径：`D:\orchard_farmer_group1\scripts\inspect_pennfudan_layout.py`
- 类型：Python 脚本。
- 作用：检查 Penn-Fudan 数据目录结构。
- 关键内容摘要：用于确认原始数据布局。
- 它说明项目进展到了哪一步：Day2 数据转换前做过结构检查。

### 文件：D:\orchard_farmer_group1\scripts\prepare_pennfudan_to_yolo.py

- 路径：`D:\orchard_farmer_group1\scripts\prepare_pennfudan_to_yolo.py`
- 类型：Python 脚本。
- 作用：把 Penn-Fudan masks 转为 YOLO bbox 标签。
- 关键内容摘要：生成 `D:\orchard_farmer_group1\datasets\orchard_person_v1`。
- 它说明项目进展到了哪一步：完成首个 YOLO person 数据集 v1。

### 文件：D:\orchard_farmer_group1\scripts\check_dataset.py

- 路径：`D:\orchard_farmer_group1\scripts\check_dataset.py`
- 类型：Python 脚本。
- 作用：检查 v1 数据集图片/标签和格式。
- 关键内容摘要：用于训练前数据质量确认。
- 它说明项目进展到了哪一步：Day2 baseline 前做过数据集校验。

### 文件：D:\orchard_farmer_group1\scripts\extract_frames.py

- 路径：`D:\orchard_farmer_group1\scripts\extract_frames.py`
- 类型：Python 脚本。
- 作用：从 `samples\orchard_video.mp4` 抽帧到 `samples\extracted_frames`。
- 关键内容摘要：早期视频抽帧工具。
- 它说明项目进展到了哪一步：有早期视频测试准备，但 `samples\extracted_frames` 当前为空。

### 文件：D:\orchard_farmer_group1\scripts\box_to_person_only.py

- 路径：`D:\orchard_farmer_group1\scripts\box_to_person_only.py`
- 类型：Python 脚本。
- 作用：把 `raw\orchard_v2\box_v2` 的 `palletBox/person` 数据转成单类 person。
- 关键内容摘要：输出 `D:\orchard_farmer_group1\datasets\orchard_person_v2`，跳过 test split。
- 它说明项目进展到了哪一步：完成果园域 box-only 数据集 v2。

### 文件：D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py

- 路径：`D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py`
- 类型：Python 脚本。
- 作用：构建 v3 mixed。
- 关键内容摘要：合并 v2 与 trunk_v3 中 person 正样本和等量负样本；脚本中部分提示字符串存在编码噪声。
- 它说明项目进展到了哪一步：开始补充 box-only 数据不足。

### 文件：D:\orchard_farmer_group1\scripts\build_dense_and_v4.py

- 路径：`D:\orchard_farmer_group1\scripts\build_dense_and_v4.py`
- 类型：Python 脚本。
- 作用：构建 dense person 预训练集和 v4 hard。
- 关键内容摘要：从 `raw\dense_people` 抽取密集行人数据，并和 v3 混合成 `orchard_person_v4_hard`。
- 它说明项目进展到了哪一步：进入 dense 预适配和 hard 数据集阶段。

### 文件：D:\orchard_farmer_group1\scripts\check_yolo_dataset.py

- 路径：`D:\orchard_farmer_group1\scripts\check_yolo_dataset.py`
- 类型：Python 脚本。
- 作用：检查 YOLO 数据集。
- 关键内容摘要：主要用于 `orchard_person_v4_hard` 等数据检查。
- 它说明项目进展到了哪一步：v4 hard 训练前做过数据验证准备。

### 文件：D:\orchard_farmer_group1\scripts\build_orchard_v5_focus.py

- 路径：`D:\orchard_farmer_group1\scripts\build_orchard_v5_focus.py`
- 类型：Python 脚本。
- 作用：把 hard cases 加入 v5 focus 训练集。
- 关键内容摘要：脚本更像追加脚本，不是完整从零初始化脚本；v5 初始来源未发现足够证据完全复原。
- 它说明项目进展到了哪一步：进入针对 hard case 的 v5 主线。

### 文件：D:\orchard_farmer_group1\scripts\build_orchard_v6_targeted.py

- 路径：`D:\orchard_farmer_group1\scripts\build_orchard_v6_targeted.py`
- 类型：Python 脚本。
- 作用：构建 v6 targeted 数据集。
- 关键内容摘要：复制 v5，再按 edge、close、crowd、tiny 等目标样本进行过采样/增强。
- 它说明项目进展到了哪一步：完成当前主线最新训练数据集 v6。

### 文件：D:\orchard_farmer_group1\scripts\mine_hard_cases.py

- 路径：`D:\orchard_farmer_group1\scripts\mine_hard_cases.py`
- 类型：Python 脚本。
- 作用：从 v6 val 推理结果挖掘 hard cases。
- 关键内容摘要：比较 `datasets\orchard_person_v6_targeted\val` GT 和 `runs\day6_v6_targeted_after_predict_conf036\labels`，输出 false positive、possible false negative、multi-person。
- 它说明项目进展到了哪一步：v6 训练后已做错误回看和困难样本挖掘。

### 文件：D:\orchard_farmer_group1\scripts\extract_frames_from_car_data.py

- 路径：`D:\orchard_farmer_group1\scripts\extract_frames_from_car_data.py`
- 类型：Python 脚本。
- 作用：从车载数据稀疏抽帧到 `frames_all`。
- 关键内容摘要：读取 ROS bag/AVI，输出 `raw\orchard_mining\frames_all`。
- 它说明项目进展到了哪一步：已开始利用真实车载采集数据。

### 文件：D:\orchard_farmer_group1\scripts\extract_frames_from_car_data_dense.py

- 路径：`D:\orchard_farmer_group1\scripts\extract_frames_from_car_data_dense.py`
- 类型：Python 脚本。
- 作用：从车载数据密集抽帧到 `frames_dense`。
- 关键内容摘要：输出 `D:\orchard_farmer_group1\raw\orchard_mining\frames_dense`，已复核为 255 张。
- 它说明项目进展到了哪一步：最新人工复标前的数据采集已完成。

### 文件：D:\orchard_farmer_group1\scripts\bucket_orchard_frames.py

- 路径：`D:\orchard_farmer_group1\scripts\bucket_orchard_frames.py`
- 类型：Python 脚本。
- 作用：用模型对 `frames_all` 自动分桶。
- 关键内容摘要：使用 v5 模型 `runs\orchard_person_v5_focus_ft_from_box_e20_896\weights\best.pt`；不清空旧 bucket。
- 它说明项目进展到了哪一步：早期车载帧分桶试验。使用 v5 而非 v6 的原因未发现足够证据。

### 文件：D:\orchard_farmer_group1\scripts\bucket_orchard_frames_dense.py

- 路径：`D:\orchard_farmer_group1\scripts\bucket_orchard_frames_dense.py`
- 类型：Python 脚本。
- 作用：对 `frames_dense` 自动分桶。
- 关键内容摘要：清理旧 bucket 后重新分桶，服务 dense 标注包。
- 它说明项目进展到了哪一步：最新 255 张人工标注包的前置筛选已完成。

### 文件：D:\orchard_farmer_group1\scripts\plan_orchard_labeling.py

- 路径：`D:\orchard_farmer_group1\scripts\plan_orchard_labeling.py`
- 类型：Python 脚本。
- 作用：从稀疏 bucket 规划待标注样本。
- 关键内容摘要：目标抽样约 1400，但实际旧 `to_label` 计数为 47。
- 它说明项目进展到了哪一步：早期抽样不足，后来转向 dense 方案。

### 文件：D:\orchard_farmer_group1\scripts\plan_orchard_labeling_dense.py

- 路径：`D:\orchard_farmer_group1\scripts\plan_orchard_labeling_dense.py`
- 类型：Python 脚本。
- 作用：从 dense bucket 规划待标注样本。
- 关键内容摘要：目标抽样约 1400，但当前实际 `to_label_dense` 为 255。
- 它说明项目进展到了哪一步：已形成当前 255 张人工标注输入。

### 文件：D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py

- 路径：`D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py`
- 类型：Python 脚本。
- 作用：打包人工标注输入。
- 关键内容摘要：把 `raw\orchard_mining\to_label_dense` 打包成 `raw\orchard_manual_label_package\images`、`manifest.csv`、`README_label_rules.txt`，要求导出 YOLO 到 `raw\orchard_manual_yolo_dense`。
- 它说明项目进展到了哪一步：当前主线最新落点是人工标注包准备完成。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v1\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v1\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 v1 训练/验证路径。
- 关键内容摘要：`path: D:/orchard_farmer_group1/datasets/orchard_person_v1`，`train: images/train`，`val: images/val`，`names: 0: person`。
- 它说明项目进展到了哪一步：v1 baseline 数据已可用于 YOLO 训练。计数：`136/34`。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v2\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v2\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 v2 box-only 果园域数据。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：果园域第一版训练数据已完成。计数：`495/210`。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 v3 mixed。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：box/trunk 混合数据已完成。计数：`1515/210`。

### 文件：D:\orchard_farmer_group1\datasets\dense_person_pretrain\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\dense_person_pretrain\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 dense person 预适配数据。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：dense person 预训练数据已完成。计数：`2850/450`。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v4_hard\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v4_hard\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 v4 hard 数据。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：当前最佳指标分支使用的数据已完成。计数：`2715/210`。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v5_focus\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v5_focus\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置 v5 focus 数据。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：v5 hard case focus 主线已完成。计数：`1617/210`。

### 文件：D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted\data.yaml

- 路径：`D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted\data.yaml`
- 类型：YOLO 数据集配置。
- 作用：配置当前主线最新 v6 targeted 数据。
- 关键内容摘要：单类 `person`。
- 它说明项目进展到了哪一步：当前主线最新训练数据已完成。计数：`2195/210`。

### 文件：D:\orchard_farmer_group1\raw\orchard_v2\box_v2\data.yaml

- 路径：`D:\orchard_farmer_group1\raw\orchard_v2\box_v2\data.yaml`
- 类型：YOLO/Roboflow 数据配置。
- 作用：果园 box detector v2 原始数据。
- 关键内容摘要：`nc: 2`，类别 `palletBox`、`person`，Roboflow 项目 `autonomous-orchard-vehicle/box-detector-5bcij`。
- 它说明项目进展到了哪一步：v2 果园 person 数据来源明确。

### 文件：D:\orchard_farmer_group1\raw\orchard_v2\trunk_v3\data.yaml

- 路径：`D:\orchard_farmer_group1\raw\orchard_v2\trunk_v3\data.yaml`
- 类型：YOLO/Roboflow 数据配置。
- 作用：多类果园数据来源。
- 关键内容摘要：`nc: 8`，类别包含 `ffb`、`frond`、`person`、`pole`、`trunk`、`vehicle`、`weed` 等。
- 它说明项目进展到了哪一步：v3 mixed 有更丰富果园背景和负样本来源。

### 文件：D:\orchard_farmer_group1\raw\dense_people\crowdhuman_rf\data.yaml

- 路径：`D:\orchard_farmer_group1\raw\dense_people\crowdhuman_rf\data.yaml`
- 类型：YOLO/Roboflow 数据配置。
- 作用：CrowdHuman 外部密集行人数据。
- 关键内容摘要：`nc: 1`，类别名为 `Calisan`，Roboflow 项目 `wx/crowdhuman-aclcg`，版本 1，许可 MIT。
- 它说明项目进展到了哪一步：dense person 预适配有外部数据来源。

### 文件：D:\orchard_farmer_group1\raw\dense_people\widerperson_rf\data.yaml

- 路径：`D:\orchard_farmer_group1\raw\dense_people\widerperson_rf\data.yaml`
- 类型：YOLO/Roboflow 数据配置。
- 作用：WiderPerson 外部密集行人数据。
- 关键内容摘要：`nc: 1`，类别名为 `Pedestrian`，Roboflow 项目 `horizon-gvs13/widerperson-s1vlr`，版本 3，许可 CC BY 4.0。
- 它说明项目进展到了哪一步：dense person 预适配补充了更大规模行人数据。README 宣称图片数与本地计数存在差异，需注意。

### 文件：D:\orchard_farmer_group1\raw\orchard_videos_from_car\source_manifest.jsonl

- 路径：`D:\orchard_farmer_group1\raw\orchard_videos_from_car\source_manifest.jsonl`
- 类型：JSON Lines manifest。
- 作用：记录车载数据来源。
- 关键内容摘要：来源包含 `/home/racecar/camera_bag/...`、`/home/racecar/camera_bag_1/...`、`/root/yolo_test/output.avi`。
- 它说明项目进展到了哪一步：已引入真实车载采集数据用于下一轮人工复标。

### 文件：D:\orchard_farmer_group1\raw\orchard_videos_from_car\camera_bag\metadata.yaml

- 路径：`D:\orchard_farmer_group1\raw\orchard_videos_from_car\camera_bag\metadata.yaml`
- 类型：ROS bag 元数据。
- 作用：描述 `camera_bag_0.db3`。
- 关键内容摘要：topic 为 `/camera1/image_raw`，duration 约 4.7s，message_count 144，db3 文件大小约 132,882,432 bytes。
- 它说明项目进展到了哪一步：车载相机数据可被抽帧脚本使用。`.db3` 未直接解析内容，仅记录路径/类型/大小/推测用途。

### 文件：D:\orchard_farmer_group1\raw\orchard_videos_from_car\camera_bag_1\metadata.yaml

- 路径：`D:\orchard_farmer_group1\raw\orchard_videos_from_car\camera_bag_1\metadata.yaml`
- 类型：ROS bag 元数据。
- 作用：描述 `camera_bag_1_0.db3`。
- 关键内容摘要：duration 约 69.7s；元数据中总 message_count 与 file section message_count 存在不一致；db3 文件大小约 908,828,672 bytes。
- 它说明项目进展到了哪一步：存在更长车载相机数据来源，但元数据计数有异常需注意。`.db3` 未直接解析内容，仅记录路径/类型/大小/推测用途。

### 文件：D:\orchard_farmer_group1\raw\orchard_manual_label_package\manifest.csv

- 路径：`D:\orchard_farmer_group1\raw\orchard_manual_label_package\manifest.csv`
- 类型：CSV manifest。
- 作用：记录 255 张待人工标注图片。
- 关键内容摘要：已复核 `255` 行，对应 `raw\orchard_manual_label_package\images`。
- 它说明项目进展到了哪一步：最新人工标注包已准备完成。

### 文件：D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt

- 路径：`D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt`
- 类型：TXT 标注说明。
- 作用：给人工标注人员的规则说明。
- 关键内容摘要：要求 bbox-only 标注 `person`，并导出 YOLO 到 `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense`。
- 它说明项目进展到了哪一步：项目等待人工复标导出回流。

### 文件：D:\orchard_farmer_group1\logs\day2_train_console.txt

- 路径：`D:\orchard_farmer_group1\logs\day2_train_console.txt`
- 类型：TXT 日志。
- 作用：Day2 训练控制台输出。
- 关键内容摘要：记录训练过程输出。
- 它说明项目进展到了哪一步：Day2 baseline 训练实际运行过。

### 文件：D:\orchard_farmer_group1\logs\day2_val_console.txt

- 路径：`D:\orchard_farmer_group1\logs\day2_val_console.txt`
- 类型：TXT 日志。
- 作用：Day2 验证控制台输出。
- 关键内容摘要：记录验证过程输出。
- 它说明项目进展到了哪一步：Day2 baseline 做过验证。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\args.yaml

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\args.yaml`
- 类型：Ultralytics 训练参数。
- 作用：记录 Day2 baseline 参数。
- 关键内容摘要：模型 `yolo11m.pt`，数据 v1，10 epoch，640，batch 4。
- 它说明项目进展到了哪一步：首个 baseline 已正式训练。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\results.csv

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\results.csv`
- 类型：训练指标 CSV。
- 作用：记录 Day2 baseline 指标。
- 关键内容摘要：末轮指标约 `P/R/mAP50/mAP50-95 = 0.842/0.896/0.942/0.617`。
- 它说明项目进展到了哪一步：Penn-Fudan baseline 已可用。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402\args.yaml

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402\args.yaml`
- 类型：Ultralytics 训练参数。
- 作用：记录 v2 box-only 微调参数。
- 关键内容摘要：从 Day2 best 继续训练，数据为 v2，20 epoch，640，batch 4。
- 它说明项目进展到了哪一步：完成第一轮果园域迁移训练。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402\results.csv

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402\results.csv`
- 类型：训练指标 CSV。
- 作用：记录 v2 box-only 训练结果。
- 关键内容摘要：末轮指标约 `0.740/0.554/0.678/0.393`。
- 它说明项目进展到了哪一步：box-only 果园域微调有效但不足。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\args.yaml

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\args.yaml`
- 类型：Ultralytics 训练参数。
- 作用：记录 v4 hard 正式训练参数。
- 关键内容摘要：从 dense unfreeze best 继续训练，数据为 v4 hard，25 epoch，960。
- 它说明项目进展到了哪一步：完成当前最佳指标的果园域训练分支。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\results.csv

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\results.csv`
- 类型：训练指标 CSV。
- 作用：记录当前最佳果园域分支指标。
- 关键内容摘要：`P/R/mAP50/mAP50-95 = 0.861/0.699/0.841/0.525`。
- 它说明项目进展到了哪一步：v4_hard_ft 是当前数值最好分支，但不是最新人工标注闭环落点。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896\args.yaml

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896\args.yaml`
- 类型：Ultralytics 训练参数。
- 作用：记录 v5 focus 训练参数。
- 关键内容摘要：模型来源为 v2 best，数据 v5，20 epoch，896，AdamW，mosaic 0.2。
- 它说明项目进展到了哪一步：新主线从 v2/box 方向继续做 focus 数据闭环。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896\results.csv

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896\results.csv`
- 类型：训练指标 CSV。
- 作用：记录 v5 focus 训练结果。
- 关键内容摘要：末轮指标约 `0.785/0.676/0.783/0.479`。
- 它说明项目进展到了哪一步：v5 focus 训练完成并作为 v6 起点。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\args.yaml

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\args.yaml`
- 类型：Ultralytics 训练参数。
- 作用：记录 v6 targeted 训练参数。
- 关键内容摘要：模型来源 v5 best，数据 v6，12 epoch，896，AdamW，mosaic 0.1。
- 它说明项目进展到了哪一步：当前在用主线最新训练已完成。

### 文件：D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\results.csv

- 路径：`D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\results.csv`
- 类型：训练指标 CSV。
- 作用：记录 v6 targeted 训练结果。
- 关键内容摘要：末轮指标 `P/R/mAP50/mAP50-95 = 0.664/0.604/0.624/0.349`。
- 它说明项目进展到了哪一步：v6 是当前主线最新训练，但指标低于 v4_hard_ft。

### 文件：D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.pt

- 路径：`D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.pt`
- 类型：PyTorch 权重。
- 作用：Day2 Penn-Fudan baseline best 权重归档。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：Day2 baseline 已归档。

### 文件：D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.onnx

- 路径：`D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m\best.onnx`
- 类型：ONNX 模型。
- 作用：Day2 baseline ONNX 导出归档。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：Day2 已完成导出。

### 文件：D:\orchard_farmer_group1\baselines\day3_box_only_failed_baseline\best.pt

- 路径：`D:\orchard_farmer_group1\baselines\day3_box_only_failed_baseline\best.pt`
- 类型：PyTorch 权重。
- 作用：Day3 box-only 微调失败/对照基线归档。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：v2 box-only 被保留为对照，不是最终主线。

### 文件：D:\orchard_farmer_group1\handoff\weights\best.pt

- 路径：`D:\orchard_farmer_group1\handoff\weights\best.pt`
- 类型：PyTorch 权重。
- 作用：Day2 handoff 权重。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途；与 Day2 baseline 对应，不是最新 v6 权重。
- 它说明项目进展到了哪一步：早期交接做过，但最新交接未整理完整。

### 文件：D:\orchard_farmer_group1\exports\yolo11m.onnx

- 路径：`D:\orchard_farmer_group1\exports\yolo11m.onnx`
- 类型：ONNX 模型。
- 作用：Day1 YOLO11m 导出/冒烟产物。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：环境和导出链路验证通过。

### 文件：D:\orchard_farmer_group1\yolo11m.pt

- 路径：`D:\orchard_farmer_group1\yolo11m.pt`
- 类型：PyTorch 权重。
- 作用：主线初始 YOLO11m 权重。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：项目使用 YOLO11m 作为主力模型起点。

### 文件：D:\orchard_farmer_group1\yolo26n.pt

- 路径：`D:\orchard_farmer_group1\yolo26n.pt`
- 类型：PyTorch 权重。
- 作用：未知/未确认用途权重。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途；在已复核脚本、文档、`args.yaml`、下游流程中未发现引用。
- 它说明项目进展到了哪一步：证据不足，不能视为当前主线。

### 文件：D:\orchard_farmer_group1\raw\orchard_videos_from_car\output.avi

- 路径：`D:\orchard_farmer_group1\raw\orchard_videos_from_car\output.avi`
- 类型：视频文件。
- 作用：真实车载视频来源之一。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：车载真实数据已进入项目。

### 文件：D:\orchard_farmer_group1\samples\orchard_video.mp4

- 路径：`D:\orchard_farmer_group1\samples\orchard_video.mp4`
- 类型：视频文件。
- 作用：早期样例视频。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：早期存在视频抽帧测试素材。

### 文件：D:\orchard_farmer_group1\samples\test.jpg

- 路径：`D:\orchard_farmer_group1\samples\test.jpg`
- 类型：图片文件。
- 作用：Day2 样例推理图片。
- 关键内容摘要：未直接解析内容，仅记录路径/类型/大小/推测用途。
- 它说明项目进展到了哪一步：Day2 已做样例推理验证。

## 4. 可疑旧文件/中间产物/缓存说明

- `D:\orchard_farmer_group1\docs\# Day2 训练记录.txt` 存在编码异常，并且与 `D:\orchard_farmer_group1\docs\day2_train_log.md` 内容重复；建议以 `day2_train_log.md` 为主。
- `D:\orchard_farmer_group1\docs\day3_error_review.md` 存在转义/格式异常，但仍可读出 Day3 错误复盘方向。
- `D:\orchard_farmer_group1\datasets\*\labels\*.cache` 属于 Ultralytics 训练/扫描缓存，不是人工原始标注资产。
- `D:\orchard_farmer_group1\datasets\dense_person_pretrain\images\*.npy` 与 `D:\orchard_farmer_group1\datasets\orchard_person_v4_hard\images\*.npy` 属于训练/扫描缓存或加速产物，不是原始人工资产。
- `D:\orchard_farmer_group1\runs\detect\*`、`D:\orchard_farmer_group1\runs\day3_*predict*`、`D:\orchard_farmer_group1\runs\day4_*predict*`、`D:\orchard_farmer_group1\runs\day5_*predict*`、`D:\orchard_farmer_group1\runs\day6_*predict*` 是验证、推理或回看中间产物，不应当直接等同训练主线。
- `D:\orchard_farmer_group1\handoff` 目前只整理了 `weights`，`config`、`docs`、`scripts`、`testset` 为空；而且 handoff 权重更接近 Day2 baseline，不是最新 v6 或人工标注闭环成果。
- `D:\orchard_farmer_group1\exports` 更像 Day1 冒烟/导出产物，不是当前主线最终交付目录。
- `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense` 为空，说明人工复标结果尚未回流。
- `D:\orchard_farmer_group1\raw\orchard_videos_from_car_new`、`D:\orchard_farmer_group1\downloads\orchard_v2\incoming`、`D:\orchard_farmer_group1\packages` 为空，当前不能作为有效进度证据。
- `D:\orchard_farmer_group1\hard_cases` 当前是混合池，包含历史/当前不同来源样本，不能简单当作单轮纯净来源；`hc_102` 的完整来源未发现足够证据。
- `D:\orchard_farmer_group1\runs\dense_person_pre_adapt_yolo11m_e10_960` 只有参数痕迹，未发现完整结果，倾向于未完成或废弃 run。
- `D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_ms_e15_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_stable_e12_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_conservative_e10_896` 更像 refine 试验；其中部分 run 实际 epoch 与命名不完全一致，指标未超过 `v4_hard_ft`。
- `D:\orchard_farmer_group1\raw\dense_people\widerperson_rf\README.dataset.txt` 中图片总数与本地文件计数存在差异，需在后续严格复现时重新核对。
- `D:\orchard_farmer_group1\raw\orchard_videos_from_car\camera_bag_1\metadata.yaml` 中 message_count 存在不一致，可能是 ROS bag 元数据记录方式差异，也可能是复制/记录异常；未发现足够证据判断其影响抽帧结果。
- `D:\orchard_farmer_group1\scripts\bucket_orchard_frames.py` 使用 v5 权重而不是 v6 权重进行分桶，原因未发现足够证据；dense 版本脚本会清理旧 bucket，非 dense 版本不清理，使用时需谨慎。
