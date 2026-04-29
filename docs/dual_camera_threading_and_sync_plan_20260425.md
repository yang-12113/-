# 双相机 / 双目实时线程冲突与同步方案

## 1. 目标

本文件只讨论双相机、双单目或双目 3D 接入时的线程、同步、状态共享和实时输出问题。

目标链路：

```text
left camera
right camera
-> time sync
-> YOLO
-> ByteTrack
-> ReID
-> identity fusion
-> stereo / mono geometry
-> target_state
-> overlay
-> shadow bridge
```

核心要求：

- 不让左右相机帧错配。
- 不让 GPU 推理队列无限积压。
- 不让左右 ByteTrack 状态互相污染。
- 不让 ReID / IdentityRegistry 并发写坏。
- 不让 target_state 文件或 latest json 被多个线程同时写坏。
- 不直接发底盘速度命令，只做 shadow bridge。

## 2. 结论

线程会冲突，但可以通过架构规避。

推荐原则：

```text
每个相机独立采集
每个相机独立 ByteTrack
左右帧必须按 timestamp 配对
ReID backend 可以共享，但推理要串行或 batch
Identity / target_state 只能由一个融合模块更新
文件和 bridge 输出只能由一个 writer 线程负责
```

不要做：

```text
左右相机共用一个 ByteTrack
两个线程同时更新 IdentityRegistry
两个线程同时写 target_state.jsonl
两个线程同时写 latest_target_state.json
不带 timestamp 直接拿最新左右帧三角化
GPU 推理来一帧排一帧无限堆积
```

## 3. 推荐总架构

```text
left_capture_thread
  -> left_frame_queue

right_capture_thread
  -> right_frame_queue

sync_thread
  -> paired_frame_queue

inference_worker
  -> left YOLO + left ByteTrack
  -> right YOLO + right ByteTrack
  -> paired_tracks_queue

reid_worker
  -> crop target/candidates
  -> ReID embedding
  -> identity fusion input

fusion_thread
  -> IdentityRegistry / IdentityManager
  -> TargetMotionPredictor
  -> stereo / mono geometry
  -> target_state_queue

writer_thread
  -> target_state.jsonl
  -> latest_target_state.json
  -> overlay video
  -> shadow bridge JSONL / UDP
```

第一版不建议一开始就做复杂多线程实时双目。推荐先做：

```text
离线 left_video + right_video + timestamps
-> 同步配对
-> 双目 target_3d_state
-> 验证稳定后
-> 再做实时线程版本
```

## 4. 冲突点 1：左右相机不同步

### 4.1 问题

如果左帧和右帧不是同一时刻：

```text
left frame:  t = 100 ms
right frame: t = 140 ms
```

人在移动时，三角化会把两个不同时刻的位置当成同一点。

结果：

- 3D 深度跳动。
- 横向位置漂移。
- target_position_base_m 抖动。
- 小车跟随会产生错误横向修正。

### 4.2 方案

所有帧必须记录 timestamp：

```json
{
  "camera_id": "left",
  "frame_index": 123,
  "timestamp_monotonic_ns": 123456789000,
  "image": "<frame>"
}
```

同步线程按时间戳配对：

```text
abs(left_timestamp - right_timestamp) <= max_sync_delta_ms
```

建议阈值：

```text
25 FPS: frame interval = 40 ms
max_sync_delta_ms = 15 - 20 ms
```

超过阈值：

```text
不做 stereo triangulation
降级为单目 2.5D
输出 safety_flag: stereo_time_mismatch
```

### 4.3 验收

每次运行记录：

```text
paired_frames
unpaired_left_frames
unpaired_right_frames
mean_sync_delta_ms
p95_sync_delta_ms
max_sync_delta_ms
```

验收标准：

```text
p95_sync_delta_ms <= 20ms
max_sync_delta_ms 不应频繁超过 40ms
```

## 5. 冲突点 2：OpenCV VideoCapture 阻塞

### 5.1 问题

两个 USB 摄像头同时用 `cv2.VideoCapture.read()` 可能出现：

- 一个相机阻塞，另一个继续读。
- USB 带宽不足。
- 帧率下降。
- 左右帧时间差变大。
- 读取线程卡死导致整个 pipeline 卡住。

### 5.2 方案

每个相机独立 capture thread：

```text
left_capture_thread
right_capture_thread
```

每个线程只负责：

- 读帧。
- 打 timestamp。
- 放入 bounded queue。

不要在 capture thread 里跑 YOLO / ReID。

队列必须有最大长度：

```text
queue_size = 2 - 5
```

队列满时丢弃旧帧，保留最新帧：

```text
drop_oldest
```

原因：跟随系统需要低延迟，不需要处理过期帧。

### 5.3 验收

记录：

```text
left_capture_fps
right_capture_fps
left_dropped_frames
right_dropped_frames
left_queue_max_depth
right_queue_max_depth
```

如果 drop 很多，优先降低分辨率或帧率，而不是让延迟累积。

## 6. 冲突点 3：GPU 推理排队

### 6.1 问题

左右相机同时跑：

```text
YOLO + ReID
```

会争用同一块 GPU。若每帧都排队，会导致：

- latency 越来越高。
- target_state 滞后。
- 小车看到的是“过去的人”。

### 6.2 方案

第一版建议单 GPU 单 inference worker：

```text
inference_worker:
  receive paired frames
  run YOLO left
  run YOLO right
  run ReID crops as batch
```

ReID crop 尽量 batch：

```text
all_candidate_crops = left_crops + right_crops
embedding_batch = reid_backend.embed_batch(all_candidate_crops)
```

如果延迟高，优先策略：

1. 限制 ReID 调用频率。
2. 只对 target 相关候选做 ReID。
3. 降低输入分辨率。
4. YOLO 隔帧检测，ByteTrack 每帧预测。
5. 后续再考虑 TensorRT/ONNX，不作为当前第一优先级。

### 6.3 关键限制

不要让多个线程同时调用同一个 PyTorch 模型对象，除非明确加锁并验证。

推荐：

```text
YOLO inference lock
ReID inference lock
或者单 inference worker 串行执行
```

### 6.4 验收

记录：

```text
yolo_left_ms
yolo_right_ms
reid_ms
total_inference_ms
end_to_end_latency_ms
fps
gpu_queue_depth
```

接车前建议：

```text
end_to_end_latency_ms p95 < 150-200ms
```

如果超过，需要先 shadow 观察，不接控制。

## 7. 冲突点 4：ByteTrack 状态污染

### 7.1 问题

ByteTrack 是有状态 tracker。

左右相机不能共用一个 ByteTrack 实例，否则：

- 左相机 track 会和右相机 track 混在一起。
- track_id 语义混乱。
- bbox 坐标属于不同相机却进入同一轨迹空间。

### 7.2 方案

每个相机独立 ByteTrack：

```text
left_tracker = RealtimeByteTrackAdapter(camera_id="left")
right_tracker = RealtimeByteTrackAdapter(camera_id="right")
```

输出 track record 必须带 camera_id：

```json
{
  "camera_id": "left",
  "frame_index": 123,
  "track_id": 5,
  "bbox_xyxy": [100, 120, 260, 700],
  "score": 0.91
}
```

融合层统一命名：

```text
global_track_key = camera_id + ":" + track_id
```

例如：

```text
left:5
right:5
```

这两个不是同一个 track。

### 7.3 验收

检查：

```text
left track_id 不出现在 right tracker state 中
right track_id 不出现在 left tracker state 中
fusion 前所有 track 都有 camera_id
```

## 8. 冲突点 5：ReID feature bank 并发污染

### 8.1 问题

ReID backend 可以提 embedding，但 IdentityRegistry / feature bank 是状态对象。

如果左右相机线程同时更新：

```text
seed_feature
ema_feature
recent_feature_bank
target anchor
```

可能出现：

- 写入顺序不确定。
- 低质量 crop 覆盖好特征。
- 左右视角混合但没有质量判断。
- target identity 被错误候选污染。

### 8.2 方案

ReID embedding 可以并行或 batch，但 identity 更新必须单线程：

```text
reid_worker:
  only extracts embedding

fusion_thread:
  only owner of IdentityRegistry / IdentityManager
```

fusion_thread 接收：

```text
left tracks + embeddings + quality
right tracks + embeddings + quality
```

然后统一做：

- one-to-one assignment。
- target_identity update。
- feature bank update。
- suspicious crop suppression。

### 8.3 质量门控

以下情况禁止刷新 feature bank：

```text
merged_suspicious
edge_clipped
track_overlap
containment_risk
low_quality_score
width_spike
height_spike
footpoint_invalid
stereo_time_mismatch
```

但不一定让 target 消失。区别：

```text
可以输出 target_state
不可以刷新身份记忆
```

### 8.4 验收

记录事件：

```text
TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS
TARGET_GALLERY_REFRESH_SUPPRESSED_SUSPICIOUS
```

每条记录包含：

```text
camera_id
track_id
identity_id
reason
quality_score
frame_index
timestamp
```

## 9. 冲突点 6：左右 target_state 融合

### 9.1 问题

如果左右相机各自输出 target_state，会出现：

```text
left says target visible
right says target lost
left says distance 2.0m
right says distance 3.5m
```

不能直接让两个线程分别给车端发状态。

### 9.2 方案

只允许融合层输出一个正式 target_state：

```text
fused_target_state
```

融合优先级：

1. 双目三角化结果，且同步和匹配质量高。
2. 单目 ground-plane 结果，且 target visible。
3. 遮挡期 prediction。
4. lost / search 状态。

示例：

```json
{
  "frame_index": 123,
  "target_identity_id": 1,
  "visibility_state": "BOUND_VISIBLE",
  "source": "stereo_fused",
  "left_track_id": 5,
  "right_track_id": 3,
  "target_position_base_m": {
    "x_forward_m": 2.6,
    "y_left_m": -0.3
  },
  "position_confidence": 0.82
}
```

### 9.3 降级规则

```text
stereo quality high:
  use stereo

stereo unavailable but one camera reliable:
  use best mono target_state

both cameras uncertain:
  use prediction with decaying confidence

lost too long:
  output lost, no control
```

## 10. 冲突点 7：文件写入冲突

### 10.1 问题

多个线程同时写：

```text
target_state.jsonl
latest_target_state.json
target_3d_state.jsonl
overlay video
shadow bridge jsonl
```

可能导致：

- JSONL 半行。
- latest json 被覆盖。
- 视频帧顺序乱。
- bridge 状态跳变。

### 10.2 方案

只允许一个 writer_thread。

其他模块只能把结果放到：

```text
target_state_queue
```

writer_thread 负责：

```text
append target_state.jsonl
atomic write latest_target_state.json
append target_3d_state.jsonl
write overlay frame
write shadow jsonl
send UDP shadow packet
```

latest json 必须 atomic write：

```text
write latest_target_state.json.tmp
flush
replace latest_target_state.json
```

### 10.3 验收

运行 artifact check：

```text
所有 jsonl 全量逐行可解析
latest_target_state.json 可解析
frame_index 单调递增
没有重复 writer
```

## 11. 冲突点 8：overlay 显示卡住主流程

### 11.1 问题

OpenCV `imshow` 或视频写入可能阻塞。

如果显示线程卡住，会拖慢检测和控制状态输出。

### 11.2 方案

overlay 独立从 writer 或 display queue 消费。

实时控制状态优先级高于视频显示。

队列满时：

```text
丢弃旧 overlay frame
保留最新状态
```

不要让视频写入阻塞 target_state 输出。

## 12. 冲突点 9：shadow bridge 发送阻塞

### 12.1 问题

如果 UDP/TCP/ROS publisher 阻塞，不能影响主推理。

### 12.2 方案

shadow bridge 独立线程或非阻塞发送。

发送内容必须是融合后的正式状态，不是左右相机临时状态。

失败时：

```text
记录 bridge_send_failed
不阻塞 target_state 写入
不发底盘速度命令
```

## 13. 推荐线程职责表

| 模块 | 是否独立线程 | 是否有状态 | 是否允许写 target_state |
|---|---:|---:|---:|
| left capture | 是 | 否 | 否 |
| right capture | 是 | 否 | 否 |
| sync | 是 | 少量缓存 | 否 |
| YOLO inference | 可独立 | 模型对象 | 否 |
| left ByteTrack | 是/随 inference | 有 | 否 |
| right ByteTrack | 是/随 inference | 有 | 否 |
| ReID embedding | 可独立 | 模型对象 | 否 |
| Identity fusion | 是 | 有 | 否 |
| Motion predictor | fusion 内 | 有 | 否 |
| Stereo geometry | fusion 内 | 少量 | 否 |
| Writer | 是 | 文件句柄 | 是 |
| Shadow bridge | writer 内或独立 | socket | 否，读 writer 输出 |

## 14. 第一版推荐实现策略

### 14.1 离线双目验证

先不要实时多线程。

输入：

```text
left_video.mp4
right_video.mp4
timestamps.csv
```

流程：

```text
读取左右视频
按 timestamp 配对
跑 YOLO / ByteTrack / ReID
融合 target_state
三角化
输出 target_3d_state.jsonl
渲染 overlay
```

优点：

- 容易复现。
- 容易排查同步误差。
- 容易验证三角化。
- 不受实时线程干扰。

### 14.2 单机实时 shadow

离线稳定后再做实时：

```text
left camera + right camera
-> capture threads
-> sync thread
-> single inference worker
-> fusion thread
-> writer thread
```

### 14.3 最后才接 ROS2 / 小车 bridge

先 shadow：

```text
target_state_shadow.jsonl
optional UDP shadow packet
```

不要直接发速度。

## 15. 推荐配置文件

```yaml
pipeline:
  mode: dual_camera_shadow
  no_control: true

cameras:
  left:
    device: 0
    width: 1280
    height: 720
    fps: 25
    queue_size: 3
  right:
    device: 1
    width: 1280
    height: 720
    fps: 25
    queue_size: 3

sync:
  max_sync_delta_ms: 20
  drop_unpaired_frames: true

inference:
  yolo_device: 0
  reid_device: 0
  single_worker: true
  max_queue_size: 2

tracker:
  type: bytetrack
  per_camera_instance: true

identity:
  single_writer: true
  suppress_suspicious_feature_update: true

writer:
  atomic_latest_json: true
  write_overlay: true
  drop_old_overlay_frames: true

bridge:
  mode: shadow
  udp_enabled: false
```

## 16. 日志和指标必须记录

每次运行必须输出：

```text
capture_left_fps
capture_right_fps
sync_pair_count
sync_drop_count
sync_delta_ms_mean
sync_delta_ms_p95
yolo_latency_ms
reid_latency_ms
fusion_latency_ms
end_to_end_latency_ms
writer_latency_ms
target_state_rows
stereo_valid_rows
mono_fallback_rows
prediction_rows
lost_rows
bridge_send_failed_count
```

## 17. 验收标准

### 17.1 离线双目

```text
[ ] 左右帧可稳定配对
[ ] p95 sync delta <= 20ms
[ ] 左右目标匹配正确
[ ] stereo triangulation 有效
[ ] 1-5m 距离误差可接受
[ ] target_3d_state.jsonl 全量可解析
[ ] overlay 视频可人工检查
```

### 17.2 实时双目 shadow

```text
[ ] capture 不阻塞
[ ] inference 不积压
[ ] end_to_end_latency p95 < 150-200ms
[ ] target_state 单 writer
[ ] latest json atomic write
[ ] shadow bridge 不发速度
[ ] 任一相机异常时可降级单目
```

## 18. 常见失败与排查顺序

### 18.1 3D 距离乱跳

排查顺序：

```text
timestamp sync
stereo calibration
rectification
target left/right match
footpoint quality
camera mount looseness
```

### 18.2 延迟越来越大

排查顺序：

```text
frame queue 是否无限
GPU inference 是否排队
overlay writer 是否阻塞
bridge send 是否阻塞
是否处理旧帧而不是丢旧保新
```

### 18.3 身份错绑

排查顺序：

```text
左右 track 是否分 camera_id
ReID feature bank 是否并发更新
suspicious crop 是否刷新了 gallery
左右 target 是否被错误融合
```

### 18.4 文件损坏

排查顺序：

```text
是否多个线程写同一 jsonl
latest json 是否 atomic replace
writer 是否唯一
```

## 19. 建议新增文件

后续实现时建议新增：

```text
reid/runtime/dual_camera_sync.py
reid/runtime/dual_camera_frame_source.py
reid/runtime/stereo_target_geometry.py
reid/runtime/run_dual_camera_target_state_offline.py
reid/runtime/run_dual_camera_target_state_shadow.py
reid/runtime/check_dual_camera_artifacts.py
```

先实现 offline，再实现 realtime。

## 20. 最终建议

当前最佳实施顺序：

```text
1. 单目 2.5D 稳定
2. 双相机离线同步验证
3. 双单目 target_state 融合
4. 严格 stereo triangulation
5. 实时双相机 shadow pipeline
6. ROS2 / 小车 bridge 前置验证
7. 安全层确认后再考虑控制闭环
```

不要在没有离线验证的情况下直接上实时双目线程。实时问题、同步问题、ReID 问题和三角化问题会混在一起，难以定位根因。
