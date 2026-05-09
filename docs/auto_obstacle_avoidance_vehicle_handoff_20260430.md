# 小车自动避障交付说明

## 1. 当前能力

当前已经完成的是自动避障前置链路，而不是直接上地自动行驶：

```text
PC YOLO/ReID/obstacle tracks
-> UDP /vision/tracks_json
-> 车端 /scan 雷达
-> /attention/tracked_objects_json 雷达测距融合
-> /avoidance/state_json 避障状态
-> /avoidance/cmd_vel_shadow shadow Twist
```

已验证输出：

- `/scan`
- `/vision/tracks_json`
- `/attention/tracked_objects_json`
- `/avoidance/state_json`
- `/avoidance/cmd_vel_shadow`

安全边界：

- PC 视觉程序不能直接发布 `/car_cmd_vel`。
- 当前默认不发布 `/cmd_vel`、`/car_cmd_vel`、`/track_cmd_vel`。
- 真实控车只能通过车端 `car_safety_cmd_gate_node.py --enable-output` 进入 bench 阶段。
- `--enable-output` 只能在 ESC-off 或轮子离地 bench 通过后使用。
- 2026-04-30 修正：车端 `racecar_driver_node` 虽然订阅 `geometry_msgs/Twist`，但实际把 `linear.x` 当电机 PWM、`angular.z` 当舵机角度。真实输出必须使用 `car_safety_cmd_gate_node.py --output-mode racecar_pwm`，不能把 `0.04 m/s` 直接发到 `/car_cmd_vel`。
- 2026-04-30 修正：LSLiDAR `/scan` 角度范围是 `0..2π`。避障 planner 和 safety gate 已修正前方扇区 wrap-around；否则右前方/跨 0° 的墙可能不会触发停车。
- 2026-04-30 修正：地面首测新增 `side_clearance_m=0.45`。前方被挡时，左右绕行方向没有至少 0.45m 雷达余量就输出 `BLOCKED_STOP`，不再按 0.20m 路径 clearance 直接绕行。

## 2. 已部署文件

PC / 本地项目：

- `D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1`
- `D:\orchard_farmer_group1\reid\runtime\run_lidar_avoidance_shadow_planner.py`
- `D:\orchard_farmer_group1\scripts\car_lidar_avoidance_shadow_node.py`
- `D:\orchard_farmer_group1\scripts\car_safety_cmd_gate_node.py`
- `D:\orchard_farmer_group1\scripts\car_check_orchard_attention_stack.sh`
- `D:\orchard_farmer_group1\scripts\car_start_orchard_attention_stack.sh`

车端 `/root/attention_ws/`：

- `/root/attention_ws/start_orchard_attention_stack.sh`
- `/root/attention_ws/car_check_orchard_attention_stack.sh`
- `/root/attention_ws/car_attention_udp_tracks_to_ros2.py`
- `/root/attention_ws/car_lidar_track_distance_node.py`
- `/root/attention_ws/car_lidar_avoidance_shadow_node.py`
- `/root/attention_ws/car_safety_cmd_gate_node.py`

车端日志目录：

```bash
/tmp/orchard_attention_logs
```

## 3. 数据流

PC 端：

```text
run_live_camera_target_state_pipeline.py
-> latest_vision_tracks.json
-> run_attention_tracks_udp_bridge.py
-> UDP 192.168.5.100:8892
```

车端：

```text
car_attention_udp_tracks_to_ros2.py
-> /vision/tracks_json
-> car_lidar_track_distance_node.py + /scan
-> /attention/tracked_objects_json
-> car_lidar_avoidance_shadow_node.py
-> /avoidance/state_json
-> /avoidance/cmd_vel_shadow
```

Bench 安全门：

```text
/avoidance/cmd_vel_shadow
-> car_safety_cmd_gate_node.py
-> /avoidance/cmd_vel_gate_shadow
```

真实控车时必须显式启用：

```text
/avoidance/cmd_vel_shadow
-> car_safety_cmd_gate_node.py --enable-output --output-topic /car_cmd_vel
```

## 4. Shadow 阶段运行命令

车端启动：

```bash
bash /root/attention_ws/start_orchard_attention_stack.sh
```

PC 端测试视频：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -VideoPath C:\Users\ASUS\Desktop\test_video.mp4 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

PC 端摄像头：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -CameraIndex 0 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

车端检查：

```bash
bash /root/attention_ws/car_check_orchard_attention_stack.sh
```

手动查看避障状态：

```bash
export ROS_DOMAIN_ID=42
source /opt/ros/humble/setup.bash
source /home/racecar/install/setup.bash
source /root/attention_ws/install/setup.bash

ros2 topic echo /avoidance/state_json
ros2 topic echo /avoidance/cmd_vel_shadow
```

确认真实控制 topic 没有 publisher：

```bash
ros2 topic info /cmd_vel
ros2 topic info /car_cmd_vel
ros2 topic info /track_cmd_vel
```

## 5. Bench 阶段运行命令

先只跑 shadow gate，不接真实控制：

```bash
export ROS_DOMAIN_ID=42
source /opt/ros/humble/setup.bash
source /home/racecar/install/setup.bash
source /root/attention_ws/install/setup.bash

python3 /root/attention_ws/car_safety_cmd_gate_node.py \
  --input-topic /avoidance/cmd_vel_shadow \
  --scan-topic /scan \
  --output-topic /avoidance/cmd_vel_gate_shadow \
  --stop-distance-m 0.60 \
  --front-half-angle-deg 55 \
  --max-linear-mps 0.10 \
  --max-angular-radps 0.35
```

查看 gate 后 shadow 命令：

```bash
ros2 topic echo /avoidance/cmd_vel_gate_shadow
```

只有在 ESC-off 或轮子离地 bench 通过后，才允许真实输出：

```bash
python3 /root/attention_ws/car_safety_cmd_gate_node.py \
  --input-topic /avoidance/cmd_vel_shadow \
  --scan-topic /scan \
  --output-topic /car_cmd_vel \
  --enable-output \
  --output-mode racecar_pwm \
  --stop-distance-m 0.60 \
  --front-half-angle-deg 55 \
  --max-linear-mps 0.10 \
  --max-angular-radps 0.35 \
  --neutral-speed-pwm 1500 \
  --slow-speed-pwm 1512 \
  --forward-speed-pwm 1514 \
  --neutral-steering-deg 90 \
  --max-steering-delta-deg 45
```

## 6. 真实输出启用条件

必须全部满足：

1. Shadow 连续运行至少 10 分钟。
2. `/scan` 不掉线。
3. `/vision/tracks_json` UDP 状态正常，`invalid_count=0`。
4. `/attention/tracked_objects_json` 持续输出。
5. `/avoidance/state_json` 能稳定输出 `CLEAR / SLOW / AVOID_LEFT / AVOID_RIGHT / BLOCKED_STOP / INVALID_SENSOR`。
6. obstacle 没有雷达点时不能输出可执行绕行动作。
7. `/car_cmd_vel` 在 shadow 阶段没有 publisher。
8. ESC-off 或轮子离地 bench 已准备。
9. 人在旁边，有物理急停或断电手段。
10. 地面低速测试限速：`max_linear_mps <= 0.10`，`max_angular_radps <= 0.25`。

不满足任一条件时，不允许启用 `--enable-output`。

## 7. 0.2m 安全间距规则

规则定义：

- `required_clearance_m = 0.20` 是路径安全间距，不是停车距离。
- 下层 stop distance 建议不低于 `0.60m` 做地面低速首测；`0.25m` 对当前小车和雷达延迟过短，只能作为最终充分验证后的极限值。
- `required_clearance_m` 不允许低于 `0.20`。
- 只有雷达 metric distance 有效时，才能作为安全距离依据。
- 单目视觉 obstacle 没有雷达点时，只能输出风险提示，不能证明 0.2m clearance。

状态含义：

- `CLEAR`：当前没有 metric obstacle 阻挡中心区域。
- `SLOW`：有视觉 obstacle 但缺少雷达距离，或信息不足。
- `AVOID_LEFT`：中心区域受阻，左侧相对可走。
- `AVOID_RIGHT`：中心区域受阻，右侧相对可走。
- `BLOCKED_STOP`：中心和两侧都不安全。
- `INVALID_SENSOR`：雷达、attention 或时间戳异常。

验收要求：

- center 障碍应输出 `AVOID_LEFT / AVOID_RIGHT / BLOCKED_STOP`。
- 左右都堵必须输出 `BLOCKED_STOP`。
- scan 缺失或 stale 必须输出 `INVALID_SENSOR` 或 STOP 类行为。
- obstacle 无雷达点时必须输出 `SLOW` 或 `INVALID_SENSOR`，不能声称 `clearance_proven=true`。

## 8. 故障排查

### `/scan` 没有 publisher

```bash
ln -sfn /dev/ttyACM0 /dev/laser
bash /root/attention_ws/start_orchard_attention_stack.sh
tail -120 /tmp/orchard_attention_logs/lslidar_launch.log
```

### `/vision/tracks_json` 没数据

PC 端重启 sender：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -CameraIndex 0 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

车端查看 UDP 状态：

```bash
cat /tmp/vision_tracks_json_bridge_status.json
```

### `/attention/tracked_objects_json` 没输出

```bash
ros2 topic info /scan
ros2 topic info /vision/tracks_json
tail -120 /tmp/orchard_attention_logs/attention_distance_node.log
```

### `/avoidance/state_json` 没输出

```bash
ros2 topic info /attention/tracked_objects_json
tail -120 /tmp/orchard_attention_logs/avoidance_shadow_node.log
```

### 出现真实速度 publisher

立刻停止相关节点：

```bash
pkill -f car_safety_cmd_gate_node.py || true
ros2 topic info /car_cmd_vel
```

## 9. 已验证证据

本地语法检查通过：

```text
run_lidar_avoidance_shadow_planner.py
car_lidar_avoidance_shadow_node.py
car_safety_cmd_gate_node.py
car_attention_udp_tracks_to_ros2.py
car_lidar_track_distance_node.py
```

合成测试覆盖状态：

```text
CLEAR
AVOID_LEFT
AVOID_RIGHT
BLOCKED_STOP
INVALID_SENSOR
```

合成测试摘要：

```json
{
  "required_clearance_m": 0.2,
  "row_count": 5,
  "metric_valid_rows": 3,
  "state_counts": {
    "CLEAR": 1,
    "AVOID_LEFT": 1,
    "AVOID_RIGHT": 1,
    "BLOCKED_STOP": 1,
    "INVALID_SENSOR": 1
  }
}
```

车端已验证 topic：

```text
/scan
/vision/tracks_json
/attention/tracked_objects_json
/avoidance/state_json
/avoidance/cmd_vel_shadow
```

车端 shadow 阶段安全验证：

```text
/cmd_vel       Unknown topic
/car_cmd_vel   Unknown topic
/track_cmd_vel Unknown topic
```

PC 到车端 UDP 验证样例：

```json
{
  "reason": "published",
  "received_count": 209,
  "published_count": 209,
  "invalid_count": 0,
  "decode_error_count": 0
}
```

## 10. 禁止事项

- 禁止 PC 视觉程序直接发布 `/car_cmd_vel`。
- 禁止在 shadow 阶段启用 `--enable-output`。
- 禁止在没有雷达距离时声称满足 0.2m clearance。
- 禁止把 `/avoidance/cmd_vel_shadow` 当成真实控制命令。
- 禁止在没有 ESC-off、轮子离地或人工急停时进行地面自动避障。
- 禁止把当前 sidecar obstacle 检测当作最终障碍物模型。
- 禁止绕过 safety gate 直接接底盘。

## 11. 下一步实车低速测试流程

### Step 1：Shadow 运行 10 分钟

```bash
bash /root/attention_ws/start_orchard_attention_stack.sh
```

PC：

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\start_attention_shadow_pc_sender.ps1 `
  -ProjectRoot D:\orchard_farmer_group1 `
  -CameraIndex 0 `
  -CarHost 192.168.5.100 `
  -RestartExisting
```

观察：

```bash
ros2 topic echo /avoidance/state_json
```

### Step 2：摆障碍物

测试四种情况：

1. 前方 center 放障碍。
2. 左侧放障碍。
3. 右侧放障碍。
4. 左中右都放障碍。

预期：

```text
center blocked -> AVOID_LEFT / AVOID_RIGHT / BLOCKED_STOP
left blocked   -> AVOID_RIGHT 或 CLEAR/SLOW
right blocked  -> AVOID_LEFT 或 CLEAR/SLOW
all blocked    -> BLOCKED_STOP
```

### Step 3：Safety gate shadow

```bash
python3 /root/attention_ws/car_safety_cmd_gate_node.py \
  --input-topic /avoidance/cmd_vel_shadow \
  --scan-topic /scan \
  --output-topic /avoidance/cmd_vel_gate_shadow \
  --stop-distance-m 0.60 \
  --front-half-angle-deg 55 \
  --max-linear-mps 0.10 \
  --max-angular-radps 0.35
```

观察：

```bash
ros2 topic echo /avoidance/cmd_vel_gate_shadow
```

### Step 4：ESC-off 或轮子离地 bench

确认：

```bash
ros2 topic info /car_cmd_vel
```

只有确认安全后，才运行：

```bash
python3 /root/attention_ws/car_safety_cmd_gate_node.py \
  --input-topic /avoidance/cmd_vel_shadow \
  --scan-topic /scan \
  --output-topic /car_cmd_vel \
  --enable-output \
  --output-mode racecar_pwm \
  --stop-distance-m 0.60 \
  --front-half-angle-deg 55 \
  --max-linear-mps 0.10 \
  --max-angular-radps 0.35 \
  --neutral-speed-pwm 1500 \
  --slow-speed-pwm 1512 \
  --forward-speed-pwm 1514 \
  --neutral-steering-deg 90 \
  --max-steering-delta-deg 45
```

### Step 5：地面低速测试

条件：

- 人在旁边。
- 有急停或断电。
- 速度限制不超过 `0.10 m/s`。
- 先空场，再固定障碍，再动态障碍。

如果出现任一情况，立即停止：

- `/scan` 掉线。
- `/avoidance/state_json` stale。
- 小车未按 `BLOCKED_STOP` 停止。
- 障碍物无雷达点却继续前进。
- `/car_cmd_vel` 出现非预期 publisher。
