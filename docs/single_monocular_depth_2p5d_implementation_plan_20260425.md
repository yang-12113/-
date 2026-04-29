# 单目深度测算 / 2.5D 目标定位实现方案

## 1. 结论

一个单目摄像头可以实现工程可用的目标深度测算，但必须准确表述：

```text
可以实现：指定目标的单目 2.5D 相对定位
不能实现：无约束完整真实 3D 深度
```

对当前小车跟随项目来说，单目 2.5D 已经足够作为第一阶段目标：

```text
前向距离 distance_m
左右偏移 lateral_offset_m
目标地面位置 target_position_base_m
位置置信度 position_confidence
```

小车跟随真正需要的是目标相对小车的位置和置信度，不是完整人体 3D 网格或每个像素的真实深度。

## 2. 推荐总体方案

不要只用一种方法。当前最稳方案是三层融合：

```text
主方法：相机标定 + 地面平面投影
辅助方法：人体高度 / bbox 尺寸约束
诊断方法：单目深度模型，如 Depth Anything V2 / UniDepth / Metric3D
时序层：Kalman / UKF-lite / 多假设预测
身份层：YOLO + ByteTrack + ReID 确认指定果农
```

完整数据流：

```text
YOLO bbox
-> ByteTrack track_id
-> ReID target_identity_id
-> bbox 脚点 footpoint
-> 单目几何投影到地面
-> target_position_base_m
-> 时序滤波
-> target_3d_state
-> shadow bridge
```

## 3. 为什么不能只靠单目深度模型

现在有很强的单目深度模型，例如：

- Depth Anything V2
- UniDepth
- Metric3D

它们能输出视觉上很好的深度图，但不能直接作为小车控制真值。

原因：

- 单目深度天然存在尺度不确定性。
- 果园地面、树影、遮挡、衣服颜色、曝光会影响深度。
- 人体被遮挡时，深度模型可能把背景当人。
- 实时同时跑 YOLO + ReID + depth model 会增加 GPU 延迟。
- 模型在果园场景是否有稳定 metric scale 需要本地验证。

因此当前原则：

```text
控制主依据：几何地面投影
深度模型：辅助检查 / 异常检测 / 离线评估
```

不建议第一版把 Depth Anything / UniDepth 直接接小车速度控制。

## 4. 单目主方法：脚点地面投影

目标人站在地面上时，bbox 底边中心近似人的脚点：

```text
footpoint_u = (x1 + x2) / 2
footpoint_v = y2
```

有以下信息后：

```text
相机内参 K
相机畸变 D
相机到车体外参 R,t
地面平面
```

可以把像素脚点反投影成一条 3D 射线，再和地面平面求交。

输出：

```json
{
  "x_forward_m": 2.8,
  "y_left_m": -0.4,
  "distance_m": 2.83
}
```

这就是单目可实现的工程 3D / 2.5D。

## 5. 必须先完成的硬条件

单目测距必须先有这些文件或数据：

```text
camera_intrinsics_1280x720.yaml
camera_extrinsics_to_base.yaml
ground_plane.yaml
1m-5m 距离验证视频
```

必须满足：

- 摄像头固定不晃。
- 分辨率固定，例如 `1280x720`。
- 相机内参必须按正式分辨率标定。
- 记录相机高度、俯仰角、偏航角。
- 目标 `1m / 2m / 3m / 4m / 5m` 的真实距离要有记录。
- 目标脚部尽量可见。

没有这些，单目距离就是猜。

## 6. 建议的相机配置文件

### 6.1 内参文件

路径建议：

```text
D:\orchard_farmer_group1\configs\camera\camera_intrinsics_1280x720.yaml
```

格式：

```yaml
image_width: 1280
image_height: 720
camera_name: front_uvc
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
distortion_coefficients:
  rows: 1
  cols: 5
  data: [k1, k2, p1, p2, k3]
reprojection_error: 0.0
calibration_resolution: "1280x720"
```

### 6.2 外参文件

路径建议：

```text
D:\orchard_farmer_group1\configs\camera\camera_extrinsics_to_base.yaml
```

格式：

```yaml
camera_frame: camera_front
base_frame: base_link
translation_m:
  x: 0.15
  y: 0.00
  z: 0.82
rotation_rpy_deg:
  roll: 0.0
  pitch: -15.0
  yaw: 0.0
measurement_method: manual_measurement
```

### 6.3 地面平面文件

路径建议：

```text
D:\orchard_farmer_group1\configs\camera\ground_plane.yaml
```

格式：

```yaml
base_frame: base_link
ground_plane:
  normal: [0.0, 0.0, 1.0]
  offset_m: 0.0
assumption: local_flat_ground
valid_distance_m:
  min: 0.6
  max: 6.0
```

## 7. 与现有 YOLO / ByteTrack / ReID 的结合

当前正式主线应保持：

```text
YOLO11m
-> ByteTrack
-> ReID
-> IdentityRegistry / IdentityManager
-> TargetMotionPredictor
-> target_state
-> mono_geometry
-> target_3d_state
```

模块职责：

| 模块 | 职责 | 不负责 |
|---|---|---|
| YOLO | 检测 person bbox | 判断是否目标本人 |
| ByteTrack | 短时 track_id | 长期身份 |
| ReID | target_identity_id | 几何距离 |
| mono_geometry | 单目距离 / 左右偏移 | 身份识别 |
| TargetMotionPredictor | 遮挡短时预测 | 理解复杂人类行为 |
| shadow bridge | 状态输出 | 直接底盘控制 |

## 8. 建议新增代码文件

### 8.1 单目几何核心

```text
reid/runtime/mono_geometry.py
```

职责：

- 读取内参。
- 读取外参。
- 读取地面平面。
- bbox footpoint -> base frame position。
- 输出 distance、lateral offset、confidence。

### 8.2 离线评估脚本

```text
reid/runtime/run_mono_target_geometry_eval.py
```

输入：

```text
--video
--target-state
--intrinsics-yaml
--extrinsics-yaml
--ground-plane-yaml
--out-jsonl target_3d_state.jsonl
--out-report mono_depth_eval.json
```

### 8.3 3D overlay 渲染

```text
reid/runtime/render_target_3d_overlay.py
```

显示内容：

- target bbox。
- predicted bbox。
- target_identity_id。
- distance_m。
- lateral_offset_m。
- visibility_state。
- position_confidence。
- safety flags。

## 9. 输出 target_3d_state

建议新增 sidecar，不破坏原 target_state：

```text
target_state.jsonl
target_3d_state.jsonl
latest_target_state.json
latest_target_3d_state.json
```

示例：

```json
{
  "frame_index": 120,
  "target_identity_id": 1,
  "visibility_state": "BOUND_VISIBLE",
  "target_bbox_xyxy": [510, 130, 681, 690],
  "footpoint_uv": [595, 690],
  "target_position_base_m": {
    "x_forward_m": 2.85,
    "y_left_m": -0.32
  },
  "distance_m": 2.87,
  "position_confidence": 0.74,
  "depth_source": "mono_ground_plane",
  "safety_flags": []
}
```

## 10. 单目深度模型的合理使用方式

单目深度模型建议作为第三层辅助：

```text
Depth Anything V2 / UniDepth / Metric3D
-> 输出 dense depth
-> 在 target bbox 内采样人体区域深度
-> 与 ground-plane distance 比较
-> 如果差异过大，降低 position_confidence
```

用途：

- 检查脚点投影是否明显错。
- 检查 bbox 是否落到背景。
- 遮挡时辅助判断候选是否合理。
- 离线分析果园场景深度误差。

不建议第一版实时每帧跑深度模型。

可选策略：

```text
每 5-10 帧跑一次
只在 uncertain / reentry 时跑
只离线评估使用
```

## 11. 遮挡预测要使用地面坐标

图像平面预测容易出现“预测框不按人的行为走”。

推荐改为：

```text
目标脚点
-> 地面坐标
-> 速度估计
-> 预测地面位置
-> 再投影回图像
```

状态向量：

```text
[x_forward, y_left, vx, vy]
```

更新逻辑：

```text
BOUND_VISIBLE:
  用脚点测量更新位置和速度

BOUND_UNCERTAIN:
  用地面运动模型预测
  confidence 随时间下降

BOUND_LOST:
  停止强预测，只保留搜索区域
```

## 12. 质量门控

以下情况不能信单目深度：

```text
bbox edge clipped
脚点不可见
bbox 合并多人
目标贴近画面边缘
目标脚部被草/树/人遮挡
YOLO bbox 高度突变
ByteTrack track 刚断裂
ReID identity_score 低
```

处理：

```text
position_confidence 降低
depth_source 标记 low_confidence
不直接给小车控制
```

## 13. 距离验证方法

在地面标：

```text
1m
2m
3m
4m
5m
```

目标分别站在：

```text
画面中心
画面左侧
画面右侧
```

记录：

```csv
file,frame_start,frame_end,true_distance_m,true_lateral_offset_m,note
calib_dist_01.mp4,20,70,1.0,0.0,center
calib_dist_01.mp4,90,140,2.0,0.0,center
calib_dist_01.mp4,160,210,3.0,-0.5,left
```

评估指标：

```text
distance_error_m = predicted_distance_m - true_distance_m
lateral_error_m = predicted_y_left_m - true_y_left_m
```

初步验收：

```text
1-3m：误差尽量 < 0.2-0.3m
3-5m：误差尽量 < 0.3-0.5m
方向不能反
深度不能频繁跳变
遮挡时 confidence 应下降
```

## 14. 实施阶段

### 阶段 1：摄像头资料

用户准备：

```text
固定摄像头
1280x720 标定
测相机高度 / 俯仰 / 偏航
拍 1m-5m 距离验证视频
记录真实距离
```

### 阶段 2：离线单目测距

实现：

```text
mono_geometry.py
run_mono_target_geometry_eval.py
render_target_3d_overlay.py
```

输入：

```text
target_state.jsonl
video
camera_intrinsics.yaml
camera_extrinsics.yaml
ground_plane.yaml
```

输出：

```text
target_3d_state.jsonl
target_3d_overlay.mp4
mono_depth_eval.json
```

### 阶段 3：误差评估

对比真实距离：

```text
1m / 2m / 3m / 4m / 5m
```

输出：

```text
distance_error_m
lateral_error_m
position_confidence
```

### 阶段 4：接入 shadow bridge

只发状态，不发速度：

```json
{
  "target_locked": true,
  "distance_m": 2.8,
  "lateral_offset_m": -0.3,
  "visibility_state": "BOUND_VISIBLE",
  "position_confidence": 0.78,
  "control_action": "NO_CONTROL_SHADOW_ONLY"
}
```

## 15. 验收标准

```text
[ ] 摄像头固定不晃
[ ] 标定分辨率与运行分辨率一致
[ ] camera_intrinsics_1280x720.yaml 存在
[ ] camera_extrinsics_to_base.yaml 存在
[ ] ground_plane.yaml 存在
[ ] 1m-5m 距离验证视频存在
[ ] target_3d_state.jsonl 可生成
[ ] target_3d_overlay.mp4 可人工检查
[ ] 距离误差有量化报告
[ ] low confidence 情况不会直接给控制层
```

## 16. 官方与文献依据

- OpenCV Camera Calibration and 3D Reconstruction：相机内参、外参、投影几何基础。  
  https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
- OpenCV Homography：平面投影和透视变换基础。  
  https://docs.opencv.org/3.4/d9/dab/tutorial_homography.html
- Depth Anything V2：强单目深度 foundation model，可作为辅助深度诊断。  
  https://arxiv.org/abs/2406.09414
- UniDepth：单目 metric depth 方向代表方法之一。  
  https://arxiv.org/abs/2403.18913

## 17. 最终判断

一个单目可以实现小车跟随所需的深度测算，但必须按工程定义执行：

```text
单目 2.5D 相对定位
而不是完整无约束 3D
```

优先级：

```text
P0：相机标定 + 脚点地面投影
P1：地面坐标运动预测
P2：单目深度模型辅助校验
P3：第二个单目加入后做双单目接力 / 双目三角化
```

只要相机标定、外参和距离验证完成，就可以开始实现单目测距模块。
