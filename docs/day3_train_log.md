# Day3 训练记录

## 目标
- 从通用 person baseline 过渡到果园/小车视角 person baseline
- 主模型保持 YOLO11m，不更换模型
- 当前阶段只做单类 person 检测，不切到 tracker / ReID / 第二相机主线

## 基线回顾（Day2）
- 数据来源：Penn-Fudan 转 YOLO
- train 图片数：136
- val 图片数：34
- 起点模型：yolo11m.pt
- Day2 best.pt：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.pt
- Day2 指标：
  - Precision：0.83
  - Recall：0.887
  - mAP50：0.934
  - mAP50-95：0.603

## 标注规范
- 文件：D:\orchard_farmer_group1\docs\label_rules_orchard_v2.md
- 当前仍然只标 1 个类别：person
- 多人同框全部标
- 树干、枝叶、工具、果筐遮挡的人仍然标
- 小车低机位、远距离、背身、弯腰样本优先保留

## 今日完成 1：下载并整理 Box Detector v2
- 数据集：Box Detector v2
- 原始类别：person / palletBox
- 脚本：D:\orchard_farmer_group1\scripts\box_to_person_only.py
- 转换结果：
  - person_idx：1
  - train -> train：copied=495, with_person=396
  - valid -> val：copied=210, with_person=169
  - test：跳过

## 今日完成 2：构建 orchard_person_v2
- 路径：D:\orchard_farmer_group1\datasets\orchard_person_v2
- train images：495
- val images：210
- train labels：495
- val labels：210
- 检查结果：
  - images without labels：0
  - labels without images：0
  - bad format lines：0
  - bad class lines：0
  - bad range lines：0

## 今日完成 3：box-only 果园域微调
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
- loss 下降不理想，改善很差

## box-only 肉眼误差回看
- 箱体附近：相对还好
- 多人同框：问题非常大，经常识别错误
- 背景：经常误读成人
- 远距离：稍远一点的人经常读不到
- 特例：有几张单人大头照也识别不了

## 今日完成 4：构建 mixed 数据集 orchard_person_v3_mixed
- 脚本：D:\orchard_farmer_group1\scripts\make_orchard_person_v3_mixed.py
- mixed 构建输出：
  - copied box train=495, val=210
  - trunk person_idx=3
  - trunk positives=510
  - trunk negatives=8606
  - written trunk positives=510
  - written trunk negatives=510
- mixed 数据目录：
  D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed

## mixed 数据检查
- train images：1515
- val images：210
- train labels：1515
- val labels：210
- 检查结果：
  - images without labels：0
  - labels without images：0
  - bad format lines：0
  - bad class lines：0
  - bad range lines：0

## Day3 结论
- Box Detector v2 单独使用，不足以解决多人同框、复杂背景误检、远距离漏检问题
- 当前问题主要来自数据覆盖结构不够对症，不优先判断为主模型 YOLO11m 本身错误
- mixed 数据集 orchard_person_v3_mixed 已构建完成
- 下一步不换模型，只做优化：
  1. 引入密集行人/遮挡数据
  2. 建立 hard cases 回放集
  3. 提高输入尺度并做多尺度训练
  4. 保持果园 val 不变，避免评估漂移

## 下一步优化方向
- 新增 CrowdHuman / WiderPerson 这类密集人与遮挡数据做 person-only 预适配
- 保持 YOLO11m，不换模型
- 下一轮训练改用更适合远距离小人的配置：
  - imgsz=960
  - multi_scale=0.25
  - close_mosaic=10
- 额外补三类 hard cases：
  1. 多人同框/遮挡
  2. 远距离小人
  3. 近距离大头照/头肩图
