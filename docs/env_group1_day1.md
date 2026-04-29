# 第一组环境记录 Day1

## 机器信息
- OS: Windows 11
- GPU: RTX 4060 Laptop 8GB
- CPU: i9-13900H
- RAM: 16GB

## Python / 环境
- Python: 3.11.5
- venv: D:\orchard_farmer_group1\.venv

## 已安装
- torch: 2.7.1+cu118
- torchvision: 0.22.1+cu118
- torchaudio: 2.7.1+cu118
- ultralytics: 8.4.38
- onnx: 已安装

## 检查结果
- nvidia-smi: 正常
- torch.cuda.is_available(): True
- yolo checks: 通过
- yolo predict: 通过

## 当前未安装
- TensorRT
- ONNX Runtime
- OpenVINO
- ROS 2 on Windows

## 版本补充
- yolo version: 8.4.38
- ultralytics.__version__: 8.4.38

## ONNX 导出冒烟测试
- 命令: yolo export model=yolo11m.pt format=onnx imgsz=640 device=0
- 结果: 成功
- 输出文件: D:\orchard_farmer_group1\yolo11m.onnx
- 备注: 自动安装了 onnxslim 0.1.91、onnxruntime-gpu 1.24.4
