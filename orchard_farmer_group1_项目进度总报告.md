# orchard_farmer_group1 项目进度总报告

## 1. 项目概览

- 项目目标：基于已读取文件内容判断，`D:\orchard_farmer_group1` 是一个面向果园/车载低视角场景的单目 `person` 检测项目，核心目标是让 YOLO 模型在果园小车视角下识别行人、远处小人、遮挡人、多人、弯腰/背身等困难样本。证据来源：`D:\orchard_farmer_group1\docs\day3_train_log.md`、`D:\orchard_farmer_group1\docs\day4_train_log.md`、`D:\orchard_farmer_group1\docs\label_rules_orchard_v2.md`。
- 当前主要方向：项目已经从 Penn-Fudan 通用行人基线，推进到果园域数据集构建、多轮 YOLO11m 微调、hard case 挖掘、车载 ROS bag/AVI 抽帧、待人工复标数据包准备。证据来源：`D:\orchard_farmer_group1\scripts\prepare_pennfudan_to_yolo.py`、`D:\orchard_farmer_group1\scripts\box_to_person_only.py`、`D:\orchard_farmer_group1\scripts\build_orchard_v6_targeted.py`、`D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py`。
- 关键技术/任务：`YOLO11m` 单类检测、YOLO 数据集生成、Roboflow 数据集转换、dense person 预适配、果园域迁移、困难样本挖掘、车载数据抽帧、人工标注包准备。证据来源：`D:\orchard_farmer_group1\docs\env_group1_day1.md`、`D:\orchard_farmer_group1\scripts\build_dense_and_v4.py`、`D:\orchard_farmer_group1\scripts\mine_hard_cases.py`、`D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt`。
- 当前项目不是多目标跟踪、ReID 或双相机路线。Day3/Day4 文档明确保留 `YOLO11m`、单目、单类 `person` 主线，不切换 tracker、ReID、第二相机。证据来源：`D:\orchard_farmer_group1\docs\day3_train_log.md`、`D:\orchard_farmer_group1\docs\day4_train_log.md`。
- `.venv` 是第三方环境痕迹，不属于项目自有训练数据或主线代码。已发现环境指向 Python 3.11.5，依赖包含 `torch`、`torchvision`、`torchaudio`、`ultralytics`、`onnx`、`onnxruntime-gpu`、`rosbags`、`roboflow`。证据来源：`D:\orchard_farmer_group1\.venv\pyvenv.cfg`、`D:\orchard_farmer_group1\docs\requirements_freeze.txt`。

## 2. 我做了什么

1. Day1 建好了本地深度学习环境，并完成 `yolo11m.pt` 到 ONNX 的冒烟验证。证据来源：`D:\orchard_farmer_group1\docs\env_group1_day1.md` 记录 Windows 11、RTX 4060 Laptop 8GB、Python 3.11.5、`.venv`、`torch 2.7.1+cu118`、`ultralytics 8.4.38`；`D:\orchard_farmer_group1\yolo11m.pt` 为根目录 YOLO11m 权重；`D:\orchard_farmer_group1\exports\yolo11m.pt` 与 `D:\orchard_farmer_group1\exports\yolo11m.onnx` 表明做过 Day1 导出/冒烟产物。注意：文档中提到的根目录 `D:\orchard_farmer_group1\yolo11m.onnx` 当前未发现，实际发现 ONNX 在 `D:\orchard_farmer_group1\exports\yolo11m.onnx`。

2. Day2 把 Penn-Fudan 行人数据转换成 YOLO 格式的 `orchard_person_v1`，训练了首个 baseline，并完成验证、样例推理、导出和 handoff。证据来源：`D:\orchard_farmer_group1\scripts\prepare_pennfudan_to_yolo.py`；`D:\orchard_farmer_group1\datasets\orchard_person_v1\data.yaml`；`D:\orchard_farmer_group1\datasets\orchard_person_v1` 已复核为 `train 136 / val 34`；`D:\orchard_farmer_group1\docs\day2_train_log.md`；`D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\args.yaml` 与 `D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\results.csv`；`D:\orchard_farmer_group1\logs\day2_train_console.txt`、`D:\orchard_farmer_group1\logs\day2_val_console.txt`；`D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m` 和 `D:\orchard_farmer_group1\handoff\weights`。

3. Day3 把 `raw\orchard_v2\box_v2` 转换成单类 `person` 的 `orchard_person_v2`，做了 box-only 果园域微调，并发现果园域误检/漏检问题。证据来源：`D:\orchard_farmer_group1\raw\orchard_v2\box_v2\data.yaml` 原始类别为 `palletBox/person`；`D:\orchard_farmer_group1\scripts\box_to_person_only.py` 将其转换为单类 `person`；`D:\orchard_farmer_group1\datasets\orchard_person_v2\data.yaml`；`D:\orchard_farmer_group1\datasets\orchard_person_v2` 已复核为 `train 495 / val 210`；`D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402\args.yaml` 和 `results.csv`；`D:\orchard_farmer_group1\docs\day3_error_review.md` 和 `D:\orchard_farmer_group1\docs\day3_train_log.md`。

4. Day3 同步构建了 `orchard_person_v3_mixed`，引入 `trunk_v3` 中的正负样本，尝试缓解 box-only 数据覆盖不足。证据来源：`D:\orchard_farmer_group1\raw\orchard_v2\trunk_v3\data.yaml`；`D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py`；`D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed\data.yaml`；`D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed` 已复核为 `train 1515 / val 210`；`D:\orchard_farmer_group1\docs\day3_train_log.md`。

5. Day4 做了路线决策：保持 `YOLO11m`、单目、单类 `person` 检测主线，不切 tracker、ReID 或第二相机，并准备 dense person 预适配。证据来源：`D:\orchard_farmer_group1\docs\day4_train_log.md`；`D:\orchard_farmer_group1\docs\label_rules_v1.md`；`D:\orchard_farmer_group1\docs\label_rules_orchard_v2.md`。

6. 后续实际落地了 `dense_person_pretrain` 和 `orchard_person_v4_hard`，并做了 `v4_hard_ft`、`v4_refine_*` 等试验。证据来源：`D:\orchard_farmer_group1\scripts\build_dense_and_v4.py`；`D:\orchard_farmer_group1\datasets\dense_person_pretrain\data.yaml` 已复核为 `train 2850 / val 450`；`D:\orchard_farmer_group1\datasets\orchard_person_v4_hard\data.yaml` 已复核为 `train 2715 / val 210`；`D:\orchard_farmer_group1\runs\dense_person_pre_adapt_yolo11m_e10_9602`、`D:\orchard_farmer_group1\runs\dense_person_pre_adapt_yolo11m_e25_960_unfreeze`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_ms_e15_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_stable_e12_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_conservative_e10_896`。

7. 之后新开了 `v5_focus` 和 `v6_targeted` 主线，并把 `day6_v6_targeted_after_predict_conf036` 用于 hard case 挖掘。证据来源：`D:\orchard_farmer_group1\scripts\build_orchard_v5_focus.py`；`D:\orchard_farmer_group1\scripts\build_orchard_v6_targeted.py`；`D:\orchard_farmer_group1\datasets\orchard_person_v5_focus\data.yaml` 已复核为 `train 1617 / val 210`；`D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted\data.yaml` 已复核为 `train 2195 / val 210`；`D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896`；`D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896`；`D:\orchard_farmer_group1\runs\day6_v6_targeted_after_predict_conf036`；`D:\orchard_farmer_group1\scripts\mine_hard_cases.py`；`D:\orchard_farmer_group1\hard_cases`。

8. 最新阶段从 `raw\orchard_videos_from_car` 抽帧、自动分桶、生成 `to_label_dense`，再打包成 `raw\orchard_manual_label_package` 供人工标注。证据来源：`D:\orchard_farmer_group1\raw\orchard_videos_from_car\source_manifest.jsonl`；`D:\orchard_farmer_group1\scripts\extract_frames_from_car_data_dense.py`；`D:\orchard_farmer_group1\scripts\bucket_orchard_frames_dense.py`；`D:\orchard_farmer_group1\scripts\plan_orchard_labeling_dense.py`；`D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py`；`D:\orchard_farmer_group1\raw\orchard_mining\frames_dense` 已复核为 `255` 张；`D:\orchard_farmer_group1\raw\orchard_manual_label_package\images` 已复核为 `255` 张；`D:\orchard_farmer_group1\raw\orchard_manual_label_package\manifest.csv` 已复核为 `255` 行；`D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt` 要求人工标注后导出到 `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense`。

## 3. 现在进度在哪

- 当前阶段：项目处于“`v6_targeted` 训练与 Day6 推理/hard case 回看已完成，正在为下一轮 orchard-only 人工复标做数据准备”的阶段。
- 主线最新落点：`D:\orchard_farmer_group1\raw\orchard_manual_label_package` 这批 `255` 张人工标注包已经准备完成。证据来源：`D:\orchard_farmer_group1\raw\orchard_manual_label_package\manifest.csv`、`D:\orchard_farmer_group1\raw\orchard_manual_label_package\images`、`D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt`。
- 已完成的数据构建：`orchard_person_v1 136/34`、`orchard_person_v2 495/210`、`orchard_person_v3_mixed 1515/210`、`dense_person_pretrain 2850/450`、`orchard_person_v4_hard 2715/210`、`orchard_person_v5_focus 1617/210`、`orchard_person_v6_targeted 2195/210`。证据来源：各目录下 `D:\orchard_farmer_group1\datasets\*\data.yaml` 以及图像/标签计数。
- 已完成的训练/验证/推理：Day2 baseline、Day3 box-only 微调、dense 预适配、v4_hard 果园域训练、v5_focus、v6_targeted、Day6 `conf036` 推理和 hard case 挖掘均有 `runs`、`args.yaml`、`results.csv` 或推理输出痕迹。
- 当前在用主线最新训练指标：`v6 = P/R/mAP50/mAP50-95 = 0.664/0.604/0.624/0.349`。证据来源：`D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\results.csv`。
- 当前最好果园域训练指标：`v4_hard_ft = P/R/mAP50/mAP50-95 = 0.861/0.699/0.841/0.525`。证据来源：`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\results.csv`。
- 已完成的数据闭环步骤：已有原始数据转换、混合数据集构建、dense person 预适配、果园 hard 数据构建、v5/v6 针对性数据集、推理回看、hard case 挖掘、车载抽帧、255 张待标注包。
- 尚未完成的人工标注回流步骤：`D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense` 为空；未发现人工导出的 YOLO 标注；未发现基于该目录构建的新数据集；未发现新 `data.yaml`；未发现基于人工回流目录的新训练 run。
- 卡点/风险点：人工标注回流尚未发生；`hc_102` 与部分 `v6` targeted 样本来源在现有目录中不可完全追溯；Day5/Day6 缺少对应 Markdown 文档，主要证据来自脚本和 `runs`；`hard_cases` 当前是混合池，不能简单视作单轮纯净来源；`build_orchard_v5_focus.py` 不是完整初始化脚本，v5 初始数据来源未发现足够证据完全复原。
- 下一步最合理的工作：先把 `D:\orchard_farmer_group1\raw\orchard_manual_label_package` 中的 255 张图片完成 bbox-only `person` 人工标注，并导出 YOLO 格式到 `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense`；随后构建下一版 orchard-only/targeted 数据集，生成新的 `data.yaml`，再基于当前合适权重继续训练。

## 4. 当前主线判断

- 当前在用主线：`D:\orchard_farmer_group1\runs\orchard_person_v5_focus_ft_from_box_e20_896` -> `D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896` -> `D:\orchard_farmer_group1\runs\day6_v6_targeted_after_predict_conf036` -> `D:\orchard_farmer_group1\scripts\mine_hard_cases.py` -> `D:\orchard_farmer_group1\scripts\extract_frames_from_car_data_dense.py` -> `D:\orchard_farmer_group1\scripts\bucket_orchard_frames_dense.py` -> `D:\orchard_farmer_group1\scripts\plan_orchard_labeling_dense.py` -> `D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py` -> `D:\orchard_farmer_group1\raw\orchard_manual_label_package`。
- 判断依据：v5/v6 的数据集、训练 run、Day6 推理结果、hard case 脚本、dense 抽帧和人工标注包脚本在流程上连续；`README_label_rules.txt` 明确要求下一步导出到 `raw\orchard_manual_yolo_dense`。
- 当前最佳指标分支：`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960`。它的指标 `0.861/0.699/0.841/0.525` 高于 v6 最新主线，但它不是最新数据闭环落点。
- 旧版本/基线：`D:\orchard_farmer_group1\datasets\orchard_person_v1`、`D:\orchard_farmer_group1\datasets\orchard_person_v2`、`D:\orchard_farmer_group1\baselines\day2_pennfudan_yolo11m`、`D:\orchard_farmer_group1\baselines\day3_box_only_failed_baseline`。
- 残留/试验：`D:\orchard_farmer_group1\runs\smoke_train`、`D:\orchard_farmer_group1\runs\dense_person_pre_adapt_yolo11m_e10_960`、`D:\orchard_farmer_group1\runs\orchard_person_v4_hard_refine_*`、`D:\orchard_farmer_group1\runs\detect`、`D:\orchard_farmer_group1\runs\day3_*predict*`、`D:\orchard_farmer_group1\runs\day4_*predict*`、`D:\orchard_farmer_group1\runs\day5_*predict*`、`D:\orchard_farmer_group1\runs\day6_*predict*` 更像训练试验或推理回看中间产物。
- 空壳/未整理完成：`D:\orchard_farmer_group1\handoff\config`、`D:\orchard_farmer_group1\handoff\docs`、`D:\orchard_farmer_group1\handoff\scripts`、`D:\orchard_farmer_group1\handoff\testset`、`D:\orchard_farmer_group1\packages`、`D:\orchard_farmer_group1\raw\orchard_videos_from_car_new` 当前未发现有效内容。
- 不把 `D:\orchard_farmer_group1\yolo26n.pt` 视为主线。已复核的脚本、文档、`args.yaml` 和下游流程未发现它被实际引用；证据不足，不能判断其参与了项目主线。

## 5. 关键文件清单

- `D:\orchard_farmer_group1\docs\env_group1_day1.md`：Day1 环境、GPU、Python、Ultralytics、ONNX 冒烟记录。
- `D:\orchard_farmer_group1\docs\day2_train_log.md`：Day2 Penn-Fudan baseline 训练、验证、推理、导出记录。
- `D:\orchard_farmer_group1\docs\day3_train_log.md`：Day3 果园 box-only 微调、v3 mixed 构建和误检/漏检方向记录。
- `D:\orchard_farmer_group1\docs\day4_train_log.md`：Day4 主线决策，确认 YOLO11m、单目、单类、dense/hard case 方向。
- `D:\orchard_farmer_group1\scripts\prepare_pennfudan_to_yolo.py`：Penn-Fudan 到 YOLO 单类 `person` 数据集转换脚本。
- `D:\orchard_farmer_group1\scripts\box_to_person_only.py`：`box_v2` 二分类数据到单类 `person` 的转换脚本。
- `D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py`：把 v2 与 trunk_v3 正负样本混合成 v3 的脚本。
- `D:\orchard_farmer_group1\scripts\build_dense_and_v4.py`：构建 dense 预训练数据和 v4 hard 数据集的脚本。
- `D:\orchard_farmer_group1\scripts\build_orchard_v5_focus.py`：把 hard case 样本加入 v5 focus 的脚本。
- `D:\orchard_farmer_group1\scripts\build_orchard_v6_targeted.py`：基于 v5 构建 v6 targeted 数据集的脚本。
- `D:\orchard_farmer_group1\scripts\mine_hard_cases.py`：基于 v6 val 推理结果挖掘 false positive、possible false negative、multi-person 的脚本。
- `D:\orchard_farmer_group1\scripts\extract_frames_from_car_data_dense.py`：从车载 ROS bag/AVI 密集抽帧到 `frames_dense` 的脚本。
- `D:\orchard_farmer_group1\scripts\prepare_step0_label_package.py`：把 `to_label_dense` 打包成 255 张人工标注包的脚本。
- `D:\orchard_farmer_group1\datasets\orchard_person_v6_targeted\data.yaml`：当前在用主线最新数据集配置。
- `D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\args.yaml`：当前在用主线最新训练参数。
- `D:\orchard_farmer_group1\runs\orchard_person_v6_targeted_ft_from_v5_e12_896\results.csv`：当前在用主线最新训练指标。
- `D:\orchard_farmer_group1\runs\orchard_person_v4_hard_ft_yolo11m_e25_960\results.csv`：当前最佳果园域指标分支的训练指标。
- `D:\orchard_farmer_group1\raw\orchard_manual_label_package\manifest.csv`：255 张待人工标注图片清单。
- `D:\orchard_farmer_group1\raw\orchard_manual_label_package\README_label_rules.txt`：人工标注规则与导出目录说明。

## 6. 结论

这个项目已经从 Penn-Fudan 基线推进到果园域 `v6_targeted` 数据集和 Day6 推理/挖错阶段；主线并不是停在早期训练，而是已经进入“利用真实车载 orchard-only 数据补人工标注”的下一轮数据闭环准备阶段。

当前主线做到：`v6_targeted + Day6 推理 + hard case 挖掘 + 255 张人工标注包准备完成`。

尚未做到：`人工标注回流 -> 新数据集 -> 新一轮训练`。最关键的缺口是 `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense` 仍为空，未发现人工导出的 YOLO 标注、未发现基于该目录的新数据集、未发现新训练 run。

接手人最合理的下一步不是继续盲目训练，而是先完成 `D:\orchard_farmer_group1\raw\orchard_manual_label_package` 中 255 张图片的人工 bbox 标注并导出到 `D:\orchard_farmer_group1\raw\orchard_manual_yolo_dense`，再构建下一版 orchard-only 数据集继续训练。
