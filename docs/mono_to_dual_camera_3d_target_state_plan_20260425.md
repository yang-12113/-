# 单目到双单目 3D target_state 接入流程

## 1. 一句话结论

当前不要直接照论文做完整双目 3D。项目现阶段应先实现 **单目 2.5D target_state**：用 YOLO + ByteTrack + ReID 确认指定果农，再用相机标定和地面平面投影估计目标相对小车的位置；后期第二个单目加入后，先做双视角身份接力，再升级为严格双目几何。

当前推荐主线：

```text
小车摄像头
-> YOLO 人体检测
-> ByteTrack 短时轨迹
-> ReID 指定身份保持
-> bbox 脚点 / footpoint
-> 单目地面投影 2.5D 位置
-> 遮挡期地面坐标预测
-> target_state + target_3d_state sidecar
-> shadow bridge
-> 后续跟随 / 安全层
```

## 2. 项目当前事实

- 正式目标不是普通 MOT，也不是 face-first，而是指定果农身体级识别、遮挡恢复、重入重关联和 target_state 输出。
- 当前正式 PC 主线已经有 YOLO11m detector、ByteTrack JSONL bridge、ReID runtime、IdentityRegistry、IdentityManager、TargetMotionPredictor 和 target_state 输出。
- 当前 ByteTrack 只能作为短时 tracker；长期指定身份必须由 ReID 和 target_state 逻辑维护。
- 当前 ReID 默认仍是 MARS x0.25 OSNet warm-up，可作为 baseline，但果园真身份 fine-tune 还需要人工真实身份标注。
- 当前小车端真实 bridge 仍应先做 shadow mode，不应直接发底盘速度命令。
- 车端相机实际是单目 UVC，资料中记录过 `1280x720 MJPG @ 25fps`；已有相机标定如果是 `640x480`，不能直接用于当前实际分辨率。

## 3. 为什么现在先做单目 2.5D

论文里的 3D 方法如果依赖双目或深度恢复，需要严格标定、同步、固定基线和足够重叠视野。当前只有一个单目，因此不能稳定恢复完整 3D。

但小车跟随并不一定需要完整人体 3D。接车前最需要的是：

- 目标是否锁定。
- 目标在车体坐标系下的大致前向距离。
- 目标相对车体中心的左右偏移。
- 目标是否处于预测状态、遮挡状态、低置信状态。
- 这组状态是否低延迟、可持续输出、可被安全层仲裁。

因此当前应实现：

```text
2D target_state + 单目地面几何得到的 2.5D 相对位置
```

## 4. 单目 2.5D 的核心数据流

```text
frame
-> YOLO person bbox
-> ByteTrack track_id
-> ReID target_identity_id
-> target bbox bottom-center
-> camera intrinsics / distortion correction
-> camera-to-base extrinsics
-> ray-ground intersection
-> target_position_base_m
-> Kalman / UKF-lite smoothing
-> target_3d_state.jsonl
-> overlay / shadow bridge
```

建议新增 sidecar 输出，不破坏现有 target_state schema：

```json
{
  "frame_index": 120,
  "target_identity_id": 1,
  "visibility_state": "BOUND_VISIBLE",
  "target_bbox_xyxy": [510.2, 130.4, 680.8, 690.0],
  "footpoint_uv": [595.5, 690.0],
  "target_position_base_m": {
    "x_forward_m": 2.85,
    "y_left_m": -0.32
  },
  "distance_m": 2.87,
  "position_confidence": 0.74,
  "depth_source": "mono_ground_plane",
  "prediction_source": "observed",
  "safety_flags": []
}
```

## 5. 单目前必须完成的标定

### 5.1 相机内参标定

必须按实际运行分辨率重新标定，例如 `1280x720`。

输出文件建议：

```text
configs/camera/camera_intrinsics_1280x720.yaml
```

内容至少包括：

```yaml
image_width: 1280
image_height: 720
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
distortion_coefficients:
  model: plumb_bob
  data: [k1, k2, p1, p2, k3]
calibration_date: "2026-04-25"
camera_name: "front_uvc"
```

验收要求：

- 使用小车实际相机。
- 使用实际运行分辨率。
- 标定图像不少于 20 张，覆盖画面中心、边缘、不同角度。
- 记录 reprojection error。

### 5.2 相机到车体外参

输出文件建议：

```text
configs/camera/camera_extrinsics_to_base.yaml
```

内容至少包括：

```yaml
camera_frame: "camera_front"
base_frame: "base_link"
translation_m:
  x: 0.0
  y: 0.0
  z: 0.85
rotation_rpy_deg:
  roll: 0.0
  pitch: -12.0
  yaw: 0.0
measurement_method: "manual_measurement_then_validation"
```

必须测量：

- 相机高度。
- 相机相对车体中心的前后、左右偏移。
- 相机俯仰角。
- 相机偏航角。

### 5.3 地面平面配置

输出文件建议：

```text
configs/camera/ground_plane.yaml
```

内容示例：

```yaml
base_frame: "base_link"
ground_plane:
  normal: [0.0, 0.0, 1.0]
  offset_m: 0.0
assumption: "local_flat_ground"
valid_distance_m:
  min: 0.6
  max: 6.0
```

注意：果园地面不完全平，单目地面投影只能作为近距离跟随辅助，不应作为唯一控制真值。

## 6. 单目几何定位方法

主方法：bbox 脚点射线与地面平面求交。

每帧对确认的 target bbox：

```text
u = (x1 + x2) / 2
v = y2
```

然后：

```text
pixel = [u, v, 1]
ray_cam = inverse(K) * undistort(pixel)
ray_base = R_camera_to_base * ray_cam
origin_base = camera_position_base
target_point_base = intersect(ray_base, ground_plane)
```

得到：

```text
x_forward_m
y_left_m
distance_m
```

优先级：

1. **地面脚点投影**：主方法。
2. **bbox 高度估距**：仅作为 fallback，因为遮挡、弯腰、边缘截断会导致高度不稳定。
3. **单目深度模型**：只作为诊断或辅助，不直接控制。

## 7. 与 YOLO / ByteTrack / ReID 的结合方式

### 7.1 YOLO

YOLO 只负责检测 person bbox。

风险：

- 漏检。
- 多人合并框。
- 边缘截断框。
- 小框。
- 脚点被遮挡。

治理：

- 保留 detection/crop audit。
- 不覆盖 raw detector JSON。
- 对合并框、边缘框输出 quality flags。
- 不把低质量 crop 用于 ReID feature bank 刷新。

### 7.2 ByteTrack

ByteTrack 只负责短时 track_id。

不能要求 ByteTrack 解决：

- 遮挡后是不是同一个人。
- 长时间离画后的身份恢复。
- 指定果农身份保持。

这些必须交给 ReID + IdentityRegistry + target_state。

### 7.3 ReID

ReID 负责 target_identity_id 长期保持。

规则：

- `track_id` 不是人的身份。
- `target_identity_id` 才是正式身份。
- 低质量、合并、边缘截断、重叠 crop 不允许刷新 seed / EMA / recent bank。
- 重入必须由 appearance + motion + quality 共同确认。

### 7.4 单目 2.5D

单目 2.5D 不参与身份判定的主逻辑，只作为：

- spatial gate。
- motion prediction。
- safety flag。
- 小车跟随前状态。

## 8. 遮挡和预测应该改到地面坐标

当前图像平面预测容易出现“预测框不按人的行为走”。更稳的方式是：

```text
observed bbox
-> footpoint
-> target_position_base_m
-> velocity_base_mps
-> Kalman / UKF-lite
-> predicted_position_base_m
-> project back to image predicted_bbox_xyxy
```

遮挡期状态机：

```text
BOUND_VISIBLE:
  使用观测更新位置、速度、尺寸历史。

BOUND_UNCERTAIN:
  使用地面坐标运动模型预测。
  prediction_confidence 随时间下降。
  不允许 suspicious candidate 强拉预测。

BOUND_LOST:
  停止把预测当可控目标，只保留搜索窗口和重入候选。
```

重入确认：

```text
ReID appearance 高
+ 2D/3D 空间门控合理
+ bbox/crop quality clean
+ 连续若干帧一致
=> target reentered
```

## 9. 后期两个单目升级路线

### 阶段 1：双单目协同，不做严格双目

第一步不建议直接 stereo，而是双视角接力：

```text
camera_front
-> YOLO/ByteTrack/ReID
-> target_state_front

camera_aux
-> YOLO/ByteTrack/ReID
-> target_state_aux

cross-camera ReID / time gate
-> fused_target_state
```

用途：

- 主相机被遮挡时，副相机补视野。
- 目标从一个相机视野进入另一个相机视野时，用 ReID 接力。
- 不要求两个相机严格同步。
- 不要求两相机有大重叠视野。

这是最适合当前项目的第一阶段升级。

### 阶段 2：严格双目几何

只有满足以下条件后再做：

- 两个相机刚性固定。
- 有足够重叠视野。
- 时间同步足够好。
- 两个相机都完成内参标定。
- 完成 stereo calibration。
- 完成 stereo rectification。
- 曝光、白平衡尽量一致。

流程：

```text
calibrate camera1 intrinsics
calibrate camera2 intrinsics
stereoCalibrate -> R, T
stereoRectify
detect same target footpoint in both views
triangulate / ground-plane fusion
target_position_base_m
```

如果两个摄像头不是刚性同步，不要强行把它们当 stereo；应保留双单目协同方案。

## 10. 建议新增脚本

### 10.1 标定 readiness

```text
reid/runtime/check_camera_calibration_readiness.py
```

功能：

- 检查内参文件是否存在。
- 检查分辨率是否匹配实际视频。
- 检查外参字段是否完整。
- 检查 ground plane config 是否存在。

### 10.2 单目几何评估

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
--out-report mono_geometry_eval.json
```

### 10.3 单目 3D overlay

```text
reid/runtime/render_target_3d_overlay.py
```

显示：

- target bbox。
- predicted bbox。
- target_identity_id。
- distance_m。
- lateral_offset_m。
- visibility_state。
- position_confidence。

### 10.4 实时 pipeline 扩展

```text
reid/runtime/run_realtime_target_state_pipeline.py
```

后续扩展：

```text
--enable-mono-geometry
--intrinsics-yaml
--extrinsics-yaml
--ground-plane-yaml
--shadow-jsonl
--udp-shadow-host
--udp-shadow-port
--no-control
```

## 11. 验证数据采集要求

当前最急需采集的是标定和距离验证数据，不是继续盲目训练。

### 11.1 标定数据

- 使用小车实际 UVC 相机。
- 分辨率固定为 `1280x720`。
- 棋盘格或 Charuco 板。
- 20-40 张不同角度、不同位置图像。

### 11.2 距离验证视频

拍摄目标站在：

```text
1m / 2m / 3m / 4m / 5m
```

每个距离至少三种位置：

```text
画面中心
画面左侧
画面右侧
```

记录真实距离和横向偏移。

### 11.3 遮挡验证视频

包含：

- 目标短时被树干遮挡。
- 目标被其他人遮挡。
- 目标离画后重新出现。
- 目标转弯、绕人、靠近、远离。

## 12. 验收指标

### 12.1 单目 2.5D 几何

- 1-5m 距离区间内，初始目标误差：
  - 近距离目标：尽量小于 `0.3-0.5m`。
  - 横向偏移方向不能反。
- 边缘框、脚点不可见、合并框必须输出 low confidence。

### 12.2 target_state

- `target_identity_id` 不因 `track_id` 断裂而改变。
- 遮挡期有 `predicted_bbox_xyxy` 和 `prediction_confidence`。
- 长遮挡后不能凭预测直接锁人，必须 ReID + quality 确认。
- duplicate identity / duplicate track 为 0。

### 12.3 shadow bridge

- 只输出状态，不发速度。
- 必须包含：
  - target_locked
  - visibility_state
  - distance_m
  - lateral_offset_m
  - prediction_confidence
  - lost_age
  - safety_flags
- 延迟、FPS、drop frame 要记录。

## 13. 不建议做的方向

- 不建议现在直接上完整双目 3D。
- 不建议把单目深度网络输出直接接控制。
- 不建议把 ByteTrack 的 track_id 当身份。
- 不建议用 face/owner 老链替代 body ReID 主线。
- 不建议在没有标定的情况下输出“真实距离”给控制层。
- 不建议为了视频好看写 frame 特判。

## 14. 推荐实施顺序

### P0：标定与单目几何 sidecar

1. 重新标定 `1280x720` 相机内参。
2. 测量 camera-to-base 外参。
3. 写 `mono_geometry.py`。
4. 用已有 `target_state.jsonl` 生成 `target_3d_state.jsonl`。
5. 渲染 `target_3d_overlay.mp4`。
6. 用 1-5m 实测数据验证误差。

### P1：接入正式 runtime

1. 在正式 runtime 后处理阶段输出 `target_3d_state.jsonl`。
2. 不破坏现有 target_state schema。
3. shadow bridge 增加 distance/lateral offset 字段。
4. 做离线视频回归。

### P2：实时 shadow pipeline

1. 视频或摄像头输入。
2. YOLO -> ByteTrack -> ReID -> target_state。
3. mono geometry -> target_3d_state。
4. overlay 显示。
5. shadow JSONL / UDP。
6. 不发速度命令。

### P3：第二个单目

1. 先做双单目 target_state 接力。
2. 再根据同步、重叠视野和刚性安装情况决定是否做 stereo。

## 15. 官方和论文依据

- OpenCV Camera Calibration：用于内参和畸变标定。  
  https://docs.opencv.org/3.4/dc/dbb/tutorial_py_calibration.html
- OpenCV calib3d：用于 stereoCalibrate、stereoRectify、3D reconstruction。  
  https://docs.opencv.org/master/d9/d0c/group__calib3d.html
- Ultralytics Track 文档：YOLO track 支持 ByteTrack / BoT-SORT。  
  https://docs.ultralytics.com/modes/track/
- ByteTrack 论文：tracking-by-detection，关联高低分检测框，适合短时 MOT，不解决长期指定身份保持。  
  https://arxiv.org/abs/2110.06864
- Depth Anything V2：强单目深度 foundation model，但用于控制前必须做本地尺度验证。  
  https://arxiv.org/abs/2406.09414
- ROS2 Humble QoS：传感器数据需要关注延迟、队列、可靠性和带宽。  
  https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html

## 16. 当前需要用户完成的事

1. 准备棋盘格或 Charuco 标定板。
2. 用小车实际相机拍摄 `1280x720` 标定图。
3. 拍摄 1m-5m 距离验证视频。
4. 记录每段视频的真实距离和横向偏移。
5. 如果后期加第二个单目，先确认：
   - 安装位置。
   - 是否刚性固定。
   - 是否有重叠视野。
   - 是否能同步采集。

## 17. 下一步最小任务

建议下一步直接实施：

```text
新增 mono_geometry.py
新增 run_mono_target_geometry_eval.py
新增 render_target_3d_overlay.py
新增 camera calibration readiness check
用现有 target_state 先跑离线 2.5D 评估
```

只有当离线 2.5D 误差和稳定性达标后，再接实时 shadow bridge。
