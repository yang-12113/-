# Day4 训练记录

## 今日主线
- 保持 YOLO11m 单目 person 检测主线，不切换到 tracker / ReID / 第二相机
- 目标：从 box-only 果园域 baseline 过渡到 mixed 果园域数据 baseline

## 基线回顾（Day2）
- 数据来源：Penn-Fudan 转 YOLO
- train 图片数：136
- val 图片数：34
- 训练起点模型：yolo11m.pt
- Day2 best.pt：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.pt
- Day2 验证结果：
  - Precision：0.83
  - Recall：0.887
  - mAP50：0.934
  - mAP50-95：0.603

## 今日完成 1：下载并整理 Box Detector v2
- 下载方式：Roboflow CLI
- 数据集：Box Detector v2
- 原始类别：person / palletBox
- 转换脚本：D:\orchard_farmer_group1\scripts\box_to_person_only.py
- 转换结果：
  - person_idx：1
  - train -> train：copied=495, with_person=396
  - valid -> val：copied=210, with_person=169
  - test：跳过

## 今日完成 2：检查 orchard_person_v2
- 数据目录：D:\orchard_farmer_group1\datasets\orchard_person_v2
- train images：495
- val images：210
- train labels：495
- val labels：210
- 数据检查结果：
  - images without labels：0
  - labels without images：0
  - bad format lines：0
  - bad class lines：0
  - bad range lines：0

## 今日完成 3：box-only 果园域微调实验
- 训练起点模型：
  D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.pt
- 训练数据：
  D:\orchard_farmer_group1\datasets\orchard_person_v2\data.yaml
- 训练参数：
  - epochs：20
  - imgsz：640
  - batch：4
  - device：0
  - workers：4
  - seed：42
  - deterministic：True
- 训练输出目录：
  D:\orchard_farmer_group1\runs\orchard_person_v2_ft_from_day2_box_e20_6402

## box-only 验证结果
- Precision：0.739
- Recall：0.556
- mAP50：0.681
- mAP50-95：0.393

## box-only 训练现象
- dfl_loss：大致在 1.6 - 1.9 之间
- cls_loss：约 1.4
- box_loss：约 1.4
- 主观观察：loss 改善不明显

## box-only 肉眼误差回看
- 箱体附近：相对还好
- 多人同框：问题非常大，经常识别错误
- 背景：经常误读成人
- 远距离：稍远一点的人经常读不到
- 近距离特例：有几张单人大头照也识别不了

## 今日完成 4：构建 mixed 数据集 orchard_person_v3_mixed
- 脚本：D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py
- mixed 构建输出：
  - copied box train=495, val=210
  - trunk person_idx=3
  - trunk positives=510
  - trunk negatives=8606
  - written trunk positives=510
  - written trunk negatives=510
- mixed 数据集目录：
  D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed

## mixed 数据检查
- train images：1515
- val images：210
- train labels：1515
- val labels：210
- 数据检查结果：
  - images without labels：0
  - labels without images：0
  - bad format lines：0
  - bad class lines：0
  - bad range lines：0

## 今日结论
- Box Detector v2 单独使用，不足以解决多人同框、复杂背景误检、远距离漏检问题
- 当前问题更像是数据覆盖不足，而不是主模型 YOLO11m 本身错误
- mixed 数据集已构建完成，下一步应优先基于 orchard_person_v3_mixed 进行新一轮微调，而不是切换主模型
- 需要额外补强三类样本：
  1. 多人同框 / 遮挡
  2. 远距离小人
  3. 近距离大头照 / 近距离上半身可见人

## 下一步计划
- 不改主模型，继续使用 YOLO11m
- 基于 orchard_person_v3_mixed 做第二轮果园域微调
- 在下一轮前，补写 hard-case 误差清单与 hard validation 思路
- 查阅文献后决定是否加入 CrowdHuman / WiderPerson 这类密集行人数据做预适配
