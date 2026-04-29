# 摄像头调整与标定详细步骤

## 1. 目标

本文件只处理摄像头调整、固定、标定和验证，不修改 YOLO、ReID、ByteTrack、target_state 代码。

当前目标是让小车单目摄像头满足后续流程：

```text
摄像头画面
-> YOLO 人体检测
-> bbox 脚点
-> 单目地面投影
-> 目标相对小车距离 / 左右偏移
-> target_state / shadow bridge
```

## 2. 固定摄像头物理安装

先固定硬件，再调软件。

要求：

- 摄像头必须刚性固定在车体上，不能晃动。
- 镜头朝向尽量与小车前进方向一致。
- 摄像头高度建议先固定在 `0.6m - 1.0m`。
- 摄像头略微向下俯视，能看到人脚附近地面。
- 不要只拍上半身，否则后续无法用脚点估计距离。
- 画面中小车前方 `0.8m - 5m` 区域应清晰可见。

建议初始参数：

```text
分辨率：1280x720
帧率：25 FPS
安装高度：实际测量
俯仰角：向下 10°-20°
左右偏航：尽量 0°
横滚角：尽量 0°
```

## 3. 记录摄像头物理参数

用卷尺和角度工具记录：

```text
camera_height_m：摄像头离地高度
camera_x_offset_m：摄像头相对车体中心前后偏移
camera_y_offset_m：摄像头相对车体中心左右偏移
camera_pitch_deg：摄像头向下俯仰角
camera_yaw_deg：摄像头左右偏航角
camera_roll_deg：摄像头横向倾斜角
```

示例：

```yaml
camera_height_m: 0.82
camera_x_offset_m: 0.15
camera_y_offset_m: 0.00
camera_pitch_deg: -15.0
camera_yaw_deg: 0.0
camera_roll_deg: 0.0
```

这些参数后续会进入：

```text
camera_extrinsics_to_base.yaml
```

## 4. 固定摄像头采集参数

尽量固定摄像头参数，避免每次画面变化过大。

优先固定：

```text
分辨率：1280x720
帧率：25fps
曝光：尽量固定
白平衡：尽量固定
自动增益：能关则关
```

如果暂时不能关闭自动曝光或自动白平衡，也必须记录：

```text
auto_exposure: enabled
auto_white_balance: enabled
```

原因：

- 曝光大幅变化会影响 YOLO 检测。
- 白平衡变化会影响 ReID 外观特征。
- 帧率不稳定会影响 ByteTrack 和运动预测。

## 5. 检查实时画面是否合格

先采集一段 `10-20 秒` 普通走路视频。

画面合格标准：

- 人从 `1m - 5m` 范围内，身体基本完整可见。
- 人脚或脚底附近地面尽量可见。
- 人靠近画面左右边缘时，不要过早被截断。
- 小车前方 `0.8m - 4m` 区域占画面主要部分。
- 画面不能严重倾斜。
- 目标走动时不能明显拖影。
- 画面不能过曝、过暗。

如果不合格，按下面调整：

```text
看不到脚：摄像头再往下调
画面太低只看地面：摄像头往上调
人太早出画：减小俯仰或调整安装位置
画面倾斜：调整 roll
画面偏左/偏右：调整 yaw
画面模糊：检查对焦、曝光、运动模糊
```

## 6. 拍摄相机内参标定图

准备棋盘格或 Charuco 标定板。

拍摄要求：

- 使用小车实际摄像头。
- 分辨率必须是正式运行分辨率：`1280x720`。
- 拍摄 `20-40 张`。
- 标定板覆盖不同画面区域：
  - 中心
  - 左上
  - 右上
  - 左下
  - 右下
  - 近距离
  - 远一点
  - 不同倾斜角度
- 图像要清晰，不能糊。
- 标定板角点必须完整可见。

不要用 `640x480` 的标定结果套到 `1280x720` 正式画面上。

## 7. 生成相机内参文件

标定完成后应得到：

```text
camera_matrix K
distortion_coefficients D
image_width
image_height
reprojection_error
```

建议保存路径：

```text
D:\orchard_farmer_group1\configs\camera\camera_intrinsics_1280x720.yaml
```

建议格式：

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

验收标准：

```text
reprojection_error < 1.0 px：优先接受
reprojection_error 1.0 - 1.5 px：可用但建议检查
reprojection_error > 1.5 px：建议重拍标定图
```

## 8. 标定摄像头外参

外参是摄像头相对小车的位置和姿态。

先用人工测量法：

1. 测摄像头中心离地高度。
2. 测摄像头到车体中心的前后距离。
3. 测摄像头到车体中心的左右距离。
4. 用手机角度仪或量角工具估计俯仰角。
5. 观察画面中车体正前方是否在画面中心，估计 yaw。

建议保存路径：

```text
D:\orchard_farmer_group1\configs\camera\camera_extrinsics_to_base.yaml
```

示例：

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

## 9. 拍摄距离验证视频

这是最关键的一步。没有真实距离验证，单目距离估计就是猜。

在地上标出：

```text
1m
2m
3m
4m
5m
```

让目标人物分别站在这些位置：

```text
画面中心
画面左侧
画面右侧
```

每个点停留 `2-3 秒`。

记录表格：

```csv
file,frame_start,frame_end,true_distance_m,true_lateral_offset_m,note
calib_dist_01.mp4,20,70,1.0,0.0,center
calib_dist_01.mp4,90,140,2.0,0.0,center
calib_dist_01.mp4,160,210,3.0,-0.5,left
```

## 10. 检查脚点位置

后续单目 3D 会用 bbox 底边中心作为脚点：

```text
footpoint_u = (x1 + x2) / 2
footpoint_v = y2
```

因此要人工检查：

- bbox 底边是否接近脚底。
- 人脚被草、树、车体遮挡时，脚点是否明显错误。
- 人靠近画面底部时，bbox 是否被截断。
- 人靠近画面边缘时，bbox 是否被裁掉。

如果经常看不到脚，必须重新调摄像头角度。

## 11. 推荐目录结构

建议把本轮摄像头资料放在：

```text
D:\orchard_farmer_group1\camera_calibration\front_uvc_1280x720_20260425
```

目录结构：

```text
front_uvc_1280x720_20260425
├─ calibration_images
├─ distance_validation_videos
├─ sample_walk_videos
├─ camera_measurements.yaml
├─ notes.csv
└─ README.md
```

`camera_measurements.yaml` 示例：

```yaml
camera_name: front_uvc
resolution: "1280x720"
fps: 25
camera_height_m: 0.82
camera_x_offset_m: 0.15
camera_y_offset_m: 0.0
camera_pitch_deg: -15.0
camera_yaw_deg: 0.0
camera_roll_deg: 0.0
auto_exposure: enabled
auto_white_balance: enabled
```

`notes.csv` 示例：

```csv
file,frame_start,frame_end,true_distance_m,true_lateral_offset_m,note
```

## 12. 最终验收清单

摄像头调整完成的标准：

```text
[ ] 摄像头固定不晃
[ ] 正式分辨率固定为 1280x720
[ ] 正式帧率固定为 25fps 左右
[ ] 人在 1-5m 内身体和脚点基本可见
[ ] 画面不过曝、不严重拖影
[ ] 目标靠近边缘时不会过早截断
[ ] 相机内参已按 1280x720 标定
[ ] 相机外参已测量并记录
[ ] 已拍摄 1-5m 距离验证视频
[ ] 已记录真实距离和横向偏移
[ ] 已保存 camera_measurements.yaml
[ ] 已保存 notes.csv
```

## 13. 你现在按这个顺序做

1. 把摄像头固定到小车最终位置。
2. 调整角度，让 `1-5m` 的人和脚部可见。
3. 固定分辨率为 `1280x720`，帧率为 `25fps`。
4. 拍一段普通走路视频，用于检查画面。
5. 拍棋盘格或 Charuco 标定图 `20-40 张`。
6. 拍 `1m / 2m / 3m / 4m / 5m` 距离验证视频。
7. 记录真实距离和横向偏移。
8. 把所有文件放到推荐目录。
9. 交给后续脚本做内参、外参、单目距离验证。

## 14. 下一步

完成摄像头资料采集后，下一步应新增或运行：

```text
camera calibration script
camera calibration readiness check
mono geometry evaluator
target_3d_state exporter
target_3d overlay renderer
```

这些脚本应在相机资料齐全后再执行，否则单目 3D 输出没有可信尺度。
