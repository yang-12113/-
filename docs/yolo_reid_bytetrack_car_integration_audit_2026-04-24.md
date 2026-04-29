# YOLO + ByteTrack + ReID + 小车接入深度审计报告

生成时间：2026-04-24  
项目根目录：`D:\orchard_farmer_group1`

## 1. 一句话结论

当前项目已经形成了 **YOLO detector + ByteTrack 短时轨迹 + ReID runtime 身份层 + target_state 输出** 的离线主链路，但还不能判定为“稳定可上车闭环”。更准确的状态是：**可以进入小车 bridge 前置验证的影子模式/只读联调，但不能直接给小车速度控制闭环使用**。

证据：
- YOLO 当前主模型指针存在且 ready：`D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- 正式 ByteTrack bridge 存在：`D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:175`
- 正式 runtime 可消费 `--tracks-jsonl`：`D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:1496`
- 当前车端 bridge 入口未找到可直接接通文件：本轮 targeted scan 未发现真实 `pc_status_bridge.py`、`car_sender.py`、`drive_arbiter.py`、`face_follow_controller.py`、`fallback_local_manager.py`

## 2. 当前是否稳定结合：YOLO / ByteTrack / ReID

| 模块 | 当前状态 | 证据 | 结论 |
|---|---|---|---|
| YOLO detector | 已有 current winner 和 working baseline | `docs\current_detector_runtime_entry.json` 指向 `runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt` | 检测主模型已收口 |
| ByteTrack | 正式 runtime 通过 JSONL bridge 使用，不是 `track_adapter.py` 原生模式 | `export_bytetrack_tracks_jsonl.py:175,182` 调用 Ultralytics `BYTETracker`；`track_adapter.py:27-28` 标记 native bytetrack 未实现 | 技术接入成立，但入口语义必须说清 |
| ReID | 使用 MARS x0.25 OSNet runtime baseline | `reid\runtime\runtime_checkpoint_config.json` | 可用作 runtime baseline，但 orchard 专属 ReID 训练未完全闭环 |
| target_state | 正式 runtime 有 PC-side target_state schema | `reid\runtime\schemas.py:28-44` | 可作为 bridge 输入候选，但不是车端已接通证明 |
| 实时闭环 | 未确认存在 | 未找到真实 bridge/control sender 文件 | 仍是离线 replay / 文件产物为主 |

判断：**不是“完全稳定结合”，而是“离线主链已打通，ByteTrack bridge 可用，ReID 身份层仍需跨场景验证，实时小车 bridge 尚未完成”。**

## 3. 当前正式主线与 handoff smoke 区别

### 正式 ReID runtime 主线

数据流：

```text
detector JSON
-> export_bytetrack_tracks_jsonl.py
-> tracks_bytetrack.jsonl
-> run_case_runtime_cli.py --tracks-jsonl
-> IdentityRegistry
-> IdentityManager
-> TargetMotionPredictor
-> target_state.jsonl
-> render video / latest_target_state.json
```

证据：
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:150` 定义导出入口说明。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:175` 导入 Ultralytics `BYTETracker`。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:274-276` metadata contract 标明 consumer 是 `run_case_runtime_cli.py --tracks-jsonl`。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:1018` 外部 tracks JSONL 时 `effective_tracker_mode = "external_jsonl"`。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:1434-1437` summary 写出 tracker mode 和 available modes。

正式主线特点：
- ByteTrack 只替换底层短时 track。
- 上层仍使用正式 `IdentityRegistry / IdentityManager / TargetMotionPredictor`。
- target_state 使用 `target_identity_id / target_track_id / visibility_state / predicted_bbox_xyxy`。

### tracking_handoff 包

数据流：

```text
frame
-> OrchardYOLOAdapter
-> tracking.tracker_wrapper.TrackerWrapper(BYTETracker)
-> OrchardReIDAdapter
-> TargetManager
-> handoff target_state.jsonl
```

证据：
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\run_tracking.py:137` 创建 `TargetManager`。
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\tracking\tracker_wrapper.py:105-107` 创建 Ultralytics `BYTETracker`。
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\tracking\target_state.py:14-25` 定义 handoff schema。
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\evaluate_handoff_target_state.py:346` 明确 `handoff target_id is not equivalent to runtime target_identity_id`。

handoff 特点：
- 更像接口 smoke / 包交接 demo。
- target_state schema 是 `valid/state/target_id/source/reid_score`。
- 不是正式 runtime 的 `target_identity_id` 全局身份层。
- 缺少 rootfix_v2/v5 的 suspicious crop feature-bank 防污染和正式 prediction/reentry 逻辑。

结论：**正式小车前置验证应优先基于正式 ReID runtime，不应直接把 handoff TargetManager 当上线链路。**

## 4. YOLO 检测质量

当前 detector：

`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

证据：
- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- `D:\orchard_farmer_group1\scripts\detector_mainline_common.py:13`

official val：

| 指标 | 值 | 证据 |
|---|---:|---|
| precision(B) | 0.8108 | `docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json` |
| recall(B) | 0.8434 | 同上 |
| mAP50(B) | 0.8893 | 同上 |
| mAP50-95(B) | 0.5984 | 同上 |
| training results best epoch by mAP50-95 | epoch 35, mAP50-95 0.59996 | `runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\results.csv` |

candidate vs baseline：

| 指标 | candidate - baseline | 结论 |
|---|---:|---|
| precision | -0.0192 | precision 低一点 |
| recall | +0.0592 | recall 明显提升 |
| mAP50 | +0.0341 | 提升 |
| mAP50-95 | +0.0538 | 提升，candidate 胜 |

证据：`D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json`

predict 状态：
- `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json` 显示 `all_predict_targets_ready=true`。
- `D:\orchard_farmer_group1\docs\detector_handoff_entry.json` 内嵌 predict_validation 仍是旧状态，显示 `all_predict_targets_ready=false`。这是 **文档/指针过期风险**，不影响模型本体，但会误导交接。

检测质量运行风险：
- `mp4_detector_test_reid_bytetrack_bridge_prediction_v1` summary：raw person detections 944，overlap risky pair 43。
- `a1dd599e...black_female...hypothesis_v5` summary：raw person detections 840，overlap risky pair 28。
- 检测合并/重叠框仍会影响 ByteTrack 的短时 ID 和 ReID crop 质量。

结论：YOLO 模型本身已收口为 current winner，但真实视频中仍存在遮挡、多人重叠、边缘截断、低质量框，这些是 ByteTrack/ReID 后续问题的重要上游来源。

## 5. ByteTrack 接入正确性

### 正式 bridge

代码证据：
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:18` 定义 `_TrackerResults`。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:20-30` 提供 `xywh`、mask/slice 支持。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:45` 将 detector `xyxy` 转为 ByteTrack 所需 `xywh`。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:175,182` 调用 Ultralytics `BYTETracker`。
- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py:212-233` 输出 `source_det_index/source_iou` 和 `bbox_xyxy`。
- `D:\orchard_farmer_group1\reid\runtime\check_track_records_contract.py` 存在 TrackRecord 合同检查入口。

本地 metadata 证据：

| 样本 | 帧数 | person detections | track records | track_id count | empty output frames | source_iou mean/min | low source_iou |
|---|---:|---:|---:|---:|---:|---|---:|
| `test_video` bridge | 442 | 944 | 905 | 6 | 0 | 0.908 / 0.534 | 0 |
| 黑衣女生视频 | 498 | 840 | 802 | 8 | 29 | 0.878 / 0.397 | 13 |

证据：
- `D:\orchard_farmer_group1\reid\runtime\debug\bytetrack_tracks_runtime_bridge_20260424\tracks_bytetrack_metadata.json`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\bytetrack_tracks\a1dd599e6852fca89e0102959620048d\tracks_bytetrack_metadata.json`

### `track_adapter.py` 原生 ByteTrack 状态

代码证据：
- `D:\orchard_farmer_group1\reid\runtime\track_adapter.py:9` 默认 `TRACKING_MODE = "motion_buffered_iou"`。
- `D:\orchard_farmer_group1\reid\runtime\track_adapter.py:21-28` `available_tracking_modes()` 中 `bytetrack` 为 `implemented: False`。
- `D:\orchard_farmer_group1\reid\runtime\track_adapter.py:43-44` 直接调用 native `bytetrack` 会 `NotImplementedError`。

结论：**正式 rootfix/v5 的 ByteTrack 是 external JSONL bridge，不是 `track_adapter.py` 原生模式。这个实现是清楚的，但要在文档和报告里持续强调，避免误以为 runtime 已有 native ByteTrack tracker_mode。**

### 官方资料对照

Ultralytics 官方 track 文档说明：
- 支持 BoT-SORT 与 ByteTrack，默认 tracker 是 BoT-SORT。
- ByteTrack 可通过 `tracker="bytetrack.yaml"` 使用。
- tracker 参数包括 `track_high_thresh / track_low_thresh / new_track_thresh / track_buffer / match_thresh / fuse_score`。
- ReID 选项官方文档主要标注为 BoT-SORT 的能力，ByteTrack 本身不是长期身份 ReID 系统。

来源：[Ultralytics Track Mode](https://docs.ultralytics.com/modes/track/)

Ultralytics `BYTETracker` 源码显示：
- `init_track()` 读取 `results.xywh` 或 `results.xywhr`、`results.conf`、`results.cls`。
- `get_dists()` 使用 IoU distance，可融合 score。
- update 中有高分关联、低分二次关联、lost/remove 逻辑。

来源：[Ultralytics byte_tracker.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py)

当前 shim 满足这些字段：`xywh/conf/cls/__len__/__getitem__`，并额外保留 `xyxy` 供映射。格式方向正确。

## 6. ReID backend 和身份管理

### Backend

配置证据：
- `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`
- checkpoint：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- model：`osnet_x0_25`
- source：`external_mars_imageized_warmup_x0_25`

代码证据：
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:16` 默认 runtime config 使用相对 runtime 文件。
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:154` `load_state_dict(..., strict=False)`，有 filtered load。
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:157` `model.eval()`。
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:174-175` BGR -> RGB，PIL bilinear resize。
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:190` `torch.no_grad()`。
- `D:\orchard_farmer_group1\reid\runtime\reid_backend.py:196` L2 normalize。
- `D:\orchard_farmer_group1\reid\runtime\utils.py:13` `crop_xyxy(..., pad=0.10)`。

官方资料对照：
- torchreid transform 官方测试链路是 resize -> ToTensor `[0,1]` -> ImageNet normalize。来源：[torchreid transforms](https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/data/transforms.html)
- torchreid OSNet `forward()` 在 `not self.training` 时返回 feature `v`，不是 classifier logits。来源：[torchreid OSNet source](https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/models/osnet.html)

结论：backend 方向正确：eval feature、512-d、L2 normalize、BGR/RGB 与 resize 已基本对齐。主要风险不在“logits 当 embedding”，而在 crop 质量、身份库更新和跨域泛化。

### Identity 层

代码证据：
- `D:\orchard_farmer_group1\reid\runtime\identity_registry.py:19-30` 定义 `IdentityEntry / IdentityRegistry`。
- `D:\orchard_farmer_group1\reid\runtime\identity_registry.py:43-54` feature bank size 和 EMA 参数。
- `D:\orchard_farmer_group1\reid\runtime\identity_registry.py:347-352` 更新 EMA/recent feature bank。
- `D:\orchard_farmer_group1\reid\runtime\identity_registry.py:369-374` 检查 `feature_update_suppression_map` 和 quality。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:664-730` 构建 target feature update suppression map。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:1261` 写 `TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS`。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:1284` 写 `TARGET_GALLERY_REFRESH_SUPPRESSED_SUSPICIOUS`。

风险：
- calibration 当前仍是 `case01_manual`、`scope=case_specific`、`not_global_default=true`。跨 case 使用时 summary 有 warning。
- 这说明系统已经透明记录了风险，但还不是全局鲁棒参数。

证据：
- `D:\orchard_farmer_group1\reid\runtime\reid_runtime_calibration.json`
- `mp4_detector_test_reid_bytetrack_bridge_prediction_v1\run_summary.json`
- `a1dd599e...hypothesis_v5\run_summary.json`

## 7. prediction / occlusion / reentry

正式 runtime 目前有 `TargetMotionPredictor`：

证据：
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:256`
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:507-508` 写入 predicted bbox。
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py:347-443` 存在 appearance-led / occlusion hint 分支。
- `D:\orchard_farmer_group1\reid\runtime\identity_manager.py:181-230` 存在 spatial reentry 和 appearance-led reentry。

运行证据：
- `test_video` ByteTrack bridge result：442 帧，visible 245，uncertain 194，lost 3，prediction 197。
- 黑衣女生 v5：498 帧，visible 324，uncertain 139，lost 35，prediction 144。
- `frame300_340` 诊断显示 frame300-327 大量 `BOUND_UNCERTAIN`，frame330 起重新 `BOUND_VISIBLE` 到 track 8。

诊断输出：
- `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\diagnostics\frame115_135_audit\frame_window_association.md`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5\diagnostics\frame300_340_audit\frame_window_association.md`

关键观察：
- `test_video` frame121 附近：21 帧窗口中 16 帧 visible、5 帧 uncertain；存在 16 次 `TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS`、12 次 `TARGET_BBOX_REFINED`。
- 黑衣女生 frame300-340：41 帧中 28 帧 uncertain、13 帧 visible；prediction source 主要是 `motion+occlusion_hint(track=1)`，frame327 出现 `motion+appearance_hypothesis(track=8)`，frame330 重新 visible 到 track 8。

结论：
- 当前 prediction 已经比“无预测框”进了一步，但仍是启发式 motion/appearance hint，不是人体行为模型。
- ByteTrack 本身也不是人体意图/路径规划模型；它是 tracking-by-detection，多数时候依靠 Kalman/IoU/score 关联。
- 遮挡、转身、绕行、人群交叉时，需要 target identity 层和多假设 reentry 继续兜底。

## 8. target_state 与小车接入

正式 runtime target_state 证据：
- `D:\orchard_farmer_group1\reid\runtime\schemas.py:28-44`
- 字段包括 `target_identity_id`、`target_track_id`、`bbox_xyxy`、`identity_score`、`visibility_state`、`predicted_bbox_xyxy`、`prediction_source`。

handoff target_state 证据：
- `D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\tracking\target_state.py:14-25`
- 字段为 `valid`、`target_id`、`bbox`、`center`、`confidence`、`state`、`source`、`reid_score`。

小车 bridge 所需建议字段：
- `frame_index`
- `timestamp`
- `target_locked`
- `target_identity_id`
- `target_track_id`
- `visibility_state`
- `target_bbox_xyxy`
- `predicted_bbox_xyxy`
- `identity_score`
- `prediction_confidence`
- `lost_age`
- `safety_flags`

当前缺口：
- 未确认真实 ROS2/UDP/TCP/serial/websocket bridge。
- 未确认实时视频读取 -> 实时 target_state publisher -> 小车接收链路。
- `latest_target_state.json` 只是 PC-side 交接状态文件，不等于车端 bridge 已完成。

ROS2 官方设计对照：
- ROS2 topic 是发布/订阅数据流的基础机制，实时 sensor 类数据通常重视及时性而不是全量可靠传输。
- ROS2 Humble QoS 文档指出 sensor data profile 常用 best effort 和较小队列，以优先获取最新样本。

来源：
- [ROS 2 Topics](https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Understanding-ROS2-Topics/Understanding-ROS2-Topics.html)
- [ROS 2 QoS Humble](https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html)

结论：当前 target_state 语义接近车端前置输入，但实时 bridge 缺失；下一步应做“只读/影子模式 target_state publisher”，不要直接发速度命令。

## 9. 官方文档和论文对照

| 来源 | 关键结论 | 当前项目状态 | 差距 | 优先级 |
|---|---|---|---|---|
| Ultralytics Track Docs | YOLO track 支持 BoT-SORT/ByteTrack，默认 BoT-SORT，ByteTrack 可指定 | 项目正式链路通过 Ultralytics `BYTETracker` JSONL bridge 使用 ByteTrack | 不是 native `tracker_mode=bytetrack` | 中 |
| Ultralytics `byte_tracker.py` | `BYTETracker` 消费 `xywh/conf/cls`，使用 IoU/score 关联和 lost buffer | bridge shim 提供 `xywh/conf/cls/__len__/__getitem__` | 需继续用 metadata 检查低 source_iou | 中 |
| ByteTrack 论文 | 利用低分检测减少遮挡目标 missing 和轨迹碎裂 | 项目导出 ByteTrack tracks 后上层 ReID 处理目标身份 | ByteTrack 不解决指定身份长期保持 | 高 |
| BoT-SORT 论文 | 结合 motion、appearance、camera motion compensation、更准确 Kalman state | 项目没有 BoT-SORT-ReID/CMS 主线 | 移动小车摄像头可能需要 CMC 或更强运动补偿 | 高 |
| OC-SORT 论文 | 针对遮挡/非线性运动改进 SORT | 项目 prediction 仍以 motion/hint 启发式为主 | 遮挡后非线性运动仍风险高 | 中高 |
| StrongSORT 论文 | 从 detection、embedding、association 多方面改进 DeepSORT | 项目 ReID 身份层已有，但与 tracker 分层而非 StrongSORT 内置 | 可借鉴但不建议马上替换主线 | 中 |
| torchreid/OSNet | eval 返回 feature，test transform resize+ToTensor+normalize | backend 已基本对齐并 L2 normalize | domain gap 和 crop 污染仍需治理 | 高 |
| ROS2 QoS | sensor data 注重最新样本和时延 | 当前没有实时 ROS2 target_state publisher | bridge 前置验证必须先做 | 高 |

## 10. 当前最大风险 Top 10

1. **实时 bridge 未完成**：没有真实 PC->车端 target_state publisher/receiver 证据；不能直接接车闭环。
2. **ByteTrack 不是长期身份模块**：ByteTrack 只做短时 MOT，不能替代 ReID 的 `target_identity_id`。
3. **handoff TargetManager schema 不等于正式 runtime**：`target_id` 不等价于 `target_identity_id`。
4. **case-specific calibration 跨视频使用**：`case01_manual` 对新视频只是显式允许，不是全局真值。
5. **遮挡预测不是人体行为模型**：当前仍会在复杂遮挡/转向/绕人时漂移。
6. **检测重叠/合并框仍存在**：summary 中 risky pair 仍明显存在，会污染 crop 和 association。
7. **feature bank 仍依赖 quality 判定**：已有 suppression，但质量判定还是启发式，不是完备证明。
8. **detector_handoff_entry predict 状态过期**：handoff entry 嵌入旧 `all_predict_targets_ready=false`，与 current predict index 冲突。
9. **native `track_adapter.py` ByteTrack 未实现**：正式 ByteTrack 是两步 JSONL bridge，部署时要保证这一步被纳入实时链路或重构为实时 bridge。
10. **车端安全层接口未定义**：缺 `target_locked/lost_age/safety_flags/latency` 等可控字段约束和 fail-safe 策略。

## 11. 必须立即修的系统性问题

1. **统一 detector handoff predict 状态**  
   - 文件：`D:\orchard_farmer_group1\docs\detector_handoff_entry.json` 或生成脚本。  
   - 原因：当前 handoff entry 内嵌旧 predict status，与 `detector_candidate_predict_index.json` 冲突。  
   - 验证：index 与 handoff entry 均显示 `all_predict_targets_ready=true`。

2. **建立实时 target_state publisher 影子模式**  
   - 不发速度命令，只发布/记录 target_state。  
   - 输出字段必须包含 timestamp、latency、target_locked、visibility_state、predicted_bbox、identity_score、lost_age、safety_flags。  
   - 验证：用本机视频流/文件流模拟 15-30 FPS，记录延迟和丢帧。

3. **把 ByteTrack JSONL bridge 变成可实时消费的短时 tracker adapter 或流式 producer**  
   - 当前两步 bridge 适合离线评估；实时小车不应依赖先导出完整 JSONL。  
   - 不改 ByteTrack 内部，只封装 frame-by-frame adapter。

4. **跨视频 calibration 脱离 case01_manual**  
   - 当前 `case01_manual` 可作为 fallback，但必须建立 multi-video calibration profile 或自适应质量门控。

5. **继续增强遮挡 reentry 证据化**  
   - 所有 reentry 拒绝原因必须落盘：appearance/spatial/quality/overlap/edge/prediction source。

## 12. 不建议继续做的方向

- 不建议把 handoff `TargetManager` 直接接车端闭环。
- 不建议为了某一帧写 frame 特判。
- 不建议只调 threshold 当修复。
- 不建议删除低分检测或强行禁 switch；ByteTrack 论文已说明低分框对遮挡恢复有价值。
- 不建议把 old face/owner 主线重新抬为主线；它最多做弱辅助。
- 不建议把 “视频里框看起来对” 当作小车可跟随证明。
- 不建议立刻上 TensorRT/ONNX/Ascend 深部署；当前更关键的是语义稳定和实时 bridge。

## 13. 下一阶段最小实施计划

### 目标

进入“小车 bridge 前置验证”的影子模式：实时读取视频帧，输出正式 runtime schema 的 target_state，显示叠加画面，同时把同一份 target_state 发给模拟 bridge 记录器，但不控制小车。

### 修改文件

- `D:\orchard_farmer_group1\reid\runtime\run_realtime_target_state_bridge.py`：新增实时主入口。
- `D:\orchard_farmer_group1\reid\runtime\realtime_bytetrack_adapter.py`：封装 Ultralytics `BYTETracker` frame-by-frame，不改 ByteTrack 内部。
- `D:\orchard_farmer_group1\reid\runtime\target_state_bridge_schema.py`：定义 bridge 输出字段和 JSON schema。
- `D:\orchard_farmer_group1\docs\realtime_target_state_bridge_precheck.md`：记录运行、字段、限制和验收。

### 不修改

- 不改 YOLO 权重。
- 不训练 YOLO/ReID。
- 不改 ByteTrack 内部。
- 不改正式 `TargetState` 语义。
- 不接真实速度控制。

### 验证

- 用 `C:\Users\ASUS\Desktop\test_video.mp4` 和 `D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4` 跑实时模拟。
- 输出实时 overlay mp4、target_state stream JSONL、latency report。
- 验证 target identity 恒定、duplicate identity/track 为 0、最大 lost/uncertain 连续长度、prediction drift、关键帧人工复核。
- 若延迟超过实时要求或关键片段换人，不能进入车端联调。

### 回滚标准

- 新入口不改变现有离线 runtime。
- 若实时入口错误，保留离线 `run_case_runtime_cli.py` 作为基准。
- 所有 bridge 输出必须带版本和 config 路径，避免缓存误用。

## 14. 是否可以进入小车 bridge 前置验证

结论：**有条件可以进入“bridge 前置验证 / 影子模式”，不可以直接进入“小车跟随闭环”。**

允许进入的范围：
- PC 端实时或准实时生成 target_state。
- 实时画面叠加显示。
- 向模拟 bridge 或日志记录器发送 target_state。
- 车端只接收/记录，不驱动底层速度。

禁止进入的范围：
- 不允许直接控制小车跟随。
- 不允许绕过安全层。
- 不允许用 handoff TargetManager 的 target_id 当指定果农身份真值。
- 不允许把 case01/manual calibration 当全局稳定参数。

进入真正车端闭环前必须补齐：
- 实时 target_state publisher。
- latency/FPS/丢帧报告。
- safety flags 和 lost/uncertain fail-safe。
- 至少两个视频的关键遮挡窗口人工确认。
- 与车端 `drive_arbiter` 或等价安全层的明确接口。

