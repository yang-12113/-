# Day2 训练记录

## 数据
- train 图片数：136
- val 图片数：34
- 类别：person
- 数据来源：Penn-Fudan 转 YOLO

## 标注规范
- 文件：D:\orchard_farmer_group1\docs\label_rules_v1.md

## 训练主线
- 训练起点模型：yolo11m.pt
- 训练结果模型：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.pt

## 训练参数
- epochs：10
- imgsz：640
- batch：4
- seed：42
- workers：4
- device：0
- run name：orchard_person_v1_e10_640

## 训练输出
- run 目录：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640
- best.pt：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.pt
- best.onnx：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\best.onnx
- last.pt：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights\last.pt

## 验证结果
- Precision：0.83
- Recall：0.887
- mAP50：0.934
- mAP50-95：0.603
- val 输出目录：D:\orchard_farmer_group1\runs\detect\val3
- val 日志：D:\orchard_farmer_group1\logs\day2_val_console.txt

## 可视化抽查
- predict 输入：D:\orchard_farmer_group1\samples
- 现象：test.jpg 检测到 3 persons
- predict 输出目录：D:\orchard_farmer_group1\runs\detect\predict2

## 导出结果
- best.onnx 输出目录：D:\orchard_farmer_group1\runs\orchard_person_v1_e10_640\weights
- handoff best.pt：D:\orchard_farmer_group1\handoff\weights\best.pt
- handoff best.onnx：D:\orchard_farmer_group1\handoff\weights\best.onnx

## 结论
- Day2 已完成：数据检查 -> 训练 -> 验证 -> 预测抽查 -> ONNX 导出
- 当前结果只代表 Penn-Fudan 上的 person 检测能力
- 下一步应补充更接近果园/小车视角的数据
