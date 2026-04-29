# YOLO+ReID 到 `/vision/tracks_json` 对接运行说明

## 结论

本对接只把 PC 端 YOLO+ByteTrack+ReID 的目标框转成 `/vision/tracks_json`，供小车端注意力测距旁路节点计算 `distance_m`。它不发布 `/cmd_vel`、`/car_cmd_vel`、`/track_cmd_vel`，不停止 `/scan`，不启动跟随控制链。

PC 当前没有 ROS2 环境，所以采用两段式：

1. PC live pipeline 写出 `/vision/tracks_json` 兼容 JSON。
2. PC UDP sender 把 JSON 发到小车。
3. 小车 receiver-only ROS2 bridge 把 JSON 发布为 `std_msgs/msg/String` 到 `/vision/tracks_json`。

## 输出 JSON 合同

默认使用对方已验证的 `640x640 letterbox` 输入：

```json
{
  "stamp": 123.456,
  "source_width": 1920,
  "source_height": 1080,
  "bbox_width": 640,
  "bbox_height": 640,
  "bbox_coord_mode": "letterbox",
  "tracks": [
    {
      "track_id": 1,
      "class_name": "person",
      "confidence": 0.87,
      "bbox": [0.0, 140.0, 640.0, 500.0]
    }
  ]
}
```

每个 track 只包含测距旁路需要的字段：`track_id`、`class_name`、`confidence`、`bbox`。

## 车端只启动 ROS2 String Bridge

先把脚本复制到小车：

```powershell
scp D:\orchard_farmer_group1\scripts\car_attention_udp_tracks_to_ros2.py root@192.168.5.100:/root/attention_ws/car_attention_udp_tracks_to_ros2.py
```

小车端只启动：

```bash
source /opt/ros/humble/setup.bash
source /root/attention_ws/install/setup.bash 2>/dev/null || true
python3 /root/attention_ws/car_attention_udp_tracks_to_ros2.py \
  --listen-host 0.0.0.0 \
  --listen-port 8892 \
  --topic /vision/tracks_json \
  --status-file /tmp/vision_tracks_json_bridge_status.json
```

禁止启动 `face_follow_controller.py`、`motion_arbiter.py`、`drive_arbiter.py`、`run_tracking_avoidance_stack.sh`、`Run_car.launch.py`。不要发布任何速度 topic。

## PC 端启动 Live Pipeline

如果使用小车 camera-only UDP H264 输入：

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_live_camera_target_state_pipeline.py `
  --video-path "udp://@0.0.0.0:5602?fifo_size=100000&overrun_nonfatal=1" `
  --out-dir D:\orchard_farmer_group1\reid\runtime\results\attention_yolo_reid_live_20260429 `
  --low-latency-stream `
  --stream-backend opencv-ffmpeg `
  --display `
  --imgsz 896 `
  --attention-tracks-json-out D:\orchard_farmer_group1\temp\latest_vision_tracks.json `
  --attention-tracks-jsonl-out D:\orchard_farmer_group1\temp\vision_tracks_json_live.jsonl `
  --attention-source-width 1920 `
  --attention-source-height 1080 `
  --attention-bbox-width 640 `
  --attention-bbox-height 640 `
  --attention-bbox-coord-mode letterbox
```

如果只做本地 dry-run，可以用已有视频替代 `--video-path`。

## PC 端发送 UDP

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe `
  D:\orchard_farmer_group1\reid\runtime\run_attention_tracks_udp_bridge.py `
  --input D:\orchard_farmer_group1\temp\latest_vision_tracks.json `
  --udp-host 192.168.5.100 `
  --udp-port 8892 `
  --send-hz 15 `
  --out-jsonl D:\orchard_farmer_group1\temp\vision_tracks_udp_sent.jsonl
```

## 对方脚本检查

在小车端运行：

```bash
bash /root/attention_ws/switch_from_fake_to_yolo_reid.sh
ros2 topic echo /attention/tracked_objects_json --once
```

通过条件：

- `/vision/tracks_json` 有 `std_msgs/msg/String` 消息。
- `/attention/tracked_objects_json` 中目标 `status=ok`。
- `distance_m` 有数值。
- `/cmd_vel`、`/car_cmd_vel`、`/track_cmd_vel` 没有由本对接创建的 publisher。

如果没有距离，优先检查 `latest_vision_tracks.json` 是否包含 `source_width/source_height/bbox_width/bbox_height/bbox_coord_mode`，以及 bbox 是否落在目标人范围内。
