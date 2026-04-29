# YOLO + ByteTrack + ReID + 小车接入前完整收口报告

生成时间：2026-04-25  
项目根目录：`D:\orchard_farmer_group1`

## 1. 一句话结论

当前项目已经形成可复跑的 **YOLO11m detector -> ByteTrack 短时轨迹 -> ReID 指定身份维护 -> 遮挡预测 -> target_state** 离线正式主链路，并新增了实时 ByteTrack adapter 与 target_state shadow bridge 预检脚本；结论是 **有条件可以进入小车 bridge 前置验证 / shadow mode，不可以直接接底盘速度闭环**。

理由：

- YOLO detector 当前 winner、predict 缺口、handoff 指针已经收口，证据：`D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`、`D:\orchard_farmer_group1\docs\detector_handoff_entry.json`、`D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json`。
- 正式 ByteTrack 不是 `track_adapter.py` 原生模式，而是 `export_bytetrack_tracks_jsonl.py -> run_case_runtime_cli.py --tracks-jsonl` 的 `external_jsonl` bridge，证据：`D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py`、`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\run_summary.json`。
- ReID runtime 输出的是正式 `target_identity_id / visibility_state / predicted_bbox_xyxy` schema，handoff 包输出的是 smoke schema，不能直接替代正式主线，证据：`D:\orchard_farmer_group1\reid\runtime\schemas.py`、`D:\orchard_farmer_group1\tracking_handoff_to_yolo_reid\tracking\target_state.py`。
- 车端真实控制文件在 `D:\orchard_farmer_group1` 内未找到；桌面导出包存在旧 face/owner 控制链文件，但不能视为本仓库已完成车端 bridge。

## 2. 当前是否稳定结合：YOLO / ByteTrack / ReID

| 模块 | 当前状态 | baseline 结论 | 证据 |
|---|---|---|---|
| YOLO detector | 当前 winner 为 `orchard_person_v7_clean_dedup_industrial_ft35_8963` | 达到 detector baseline；无需本轮训练 | `docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json` |
| ByteTrack | 正式链路已通过 JSONL bridge 接入；新增 realtime adapter 预检 | 可作为短时 tracker baseline，但不是长期指定身份保持 | `reid\runtime\export_bytetrack_tracks_jsonl.py`、`reid\runtime\realtime_bytetrack_adapter.py` |
| ReID backend | MARS x0.25 OSNet warm-up，512-d L2 feature，默认 runtime baseline | 可用作 runtime baseline，但果园真身份 fine-tune 仍未闭环 | `reid\runtime\runtime_checkpoint_config.json`、`reid\runtime\reid_backend.py` |
| Identity / target_state | rootfix_v2/v5 防污染、prediction、reentry 已进正式 runtime | 对两个视频通过现有回归；仍需更多数据集长期验证 | `runtime_generalization_audit.json` |
| Handoff 包 | Mock + Orchard YOLO/ReID smoke/full eval 可跑 | 只能作为接口 smoke，不可直接上车 | `tracking_handoff_to_yolo_reid\outputs\orchard_yolo_reid_full_video_eval` |
| 小车 bridge | 新增 shadow bridge 脚本，只发状态日志/可选 UDP，不发速度命令 | 可以进入 bridge precheck；不能直接控车 | `reid\runtime\run_target_state_shadow_bridge.py` |

## 3. 当前正式主线与 handoff smoke 区别

正式主线：

```text
detector JSON
-> reid/runtime/export_bytetrack_tracks_jsonl.py
-> tracks_bytetrack.jsonl
-> reid/runtime/run_case_runtime_cli.py --tracks-jsonl
-> IdentityRegistry
-> IdentityManager
-> TargetMotionPredictor
-> target_state.jsonl / latest_target_state.json
-> render_case_result_video.py
-> run_target_state_shadow_bridge.py (pre-bridge shadow only)
```

handoff smoke：

```text
frame
-> tracking_handoff_to_yolo_reid/orchard_yolo_adapter.py
-> tracking/tracker_wrapper.py (Ultralytics BYTETracker)
-> orchard_reid_adapter.py
-> tracking/target_manager.py
-> handoff target_state.jsonl
```

关键差异：

- 正式主线有 `target_identity_id`、`target_track_id`、`visibility_state`、`predicted_bbox_xyxy`；handoff 是 `valid/state/target_id/source/reid_score`。
- 正式主线有 target-specific crop 防污染、feature update suppression、prediction/reentry 日志；handoff `TargetManager` 更偏 track_id hold。
- 正式主线适合接车前 target_state bridge；handoff 适合作为 ByteTrack + adapter 接口 smoke。

## 4. YOLO 检测质量

当前主模型：

`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

official val：

| 指标 | 数值 |
|---|---:|
| precision(B) | 0.810815367674281 |
| recall(B) | 0.8433986443067029 |
| mAP50(B) | 0.8893097711557734 |
| mAP50-95(B) | 0.5984320356844239 |
| fitness | 0.5984320356844239 |

strict compare：

- candidate 相比 previous trusted baseline：`mAP50-95 +0.05375572023859232`、`recall +0.0592272035136262`。
- `precision -0.019158443185781082`，说明召回提升伴随少量 precision 下降。
- winner by mAP50-95：`orchard_person_v7_clean_dedup_industrial_ft35_8963`。

predict 缺口状态：

- `docs\detector_candidate_predict_index.json`：`all_predict_targets_ready=true`。
- `docs\detector_handoff_entry.json` 已同步：`conf025_dir/conf030_dir/conf036_dir/orchard_video_conf030_dir/frames_dense_conf030_dir/car_video_conf030_dir=true`。

仍有风险：

- 检测框在遮挡、交叉、边缘截断时会产生重叠/合并/窄框；这些不是 ByteTrack 能从根上修复的问题。
- runtime 中 detection sanitizer 当前常用于审计/防御；正式 No-sanitizer 回归仍记录 `risky_pair_count`。
- 如果后续大量视频显示漏检/合并框持续导致 target_state 错误，下一步才需要 detector 数据补标与再训练。

## 5. ByteTrack 接入正确性

本地代码证据：

- `D:\orchard_farmer_group1\reid\runtime\export_bytetrack_tracks_jsonl.py` 使用 `ultralytics.trackers.byte_tracker.BYTETracker`，构造 `_TrackerResults.conf / xywh / xyxy / cls / __len__ / __getitem__`。
- `D:\orchard_farmer_group1\reid\runtime\realtime_bytetrack_adapter.py` 新增 frame-by-frame adapter，保持 TrackRecord-compatible 输出，不修改 Ultralytics 内部。
- `D:\orchard_farmer_group1\reid\runtime\track_adapter.py` 中 `bytetrack` 仍标记为 reserved/not implemented；正式 ByteTrack 是 external JSONL bridge。

本轮轻量验证：

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe reid\runtime\realtime_bytetrack_adapter.py `
  --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json `
  --video-path C:\Users\ASUS\Desktop\test_video.mp4 `
  --out-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_60f.jsonl `
  --out-metadata-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\metadata_60f.json `
  --max-frames 60
```

结果：

- `frame_count=60`
- `track_record_count=180`
- `track_id_count=3`
- `empty_output_frame_count=0`
- `check_track_records_contract.py`：`ok=true`、`line_count=180`、`error_count=0`。

官方对照：

- Ultralytics tracking 官方文档说明 Track mode 支持 BoT-SORT 和 ByteTrack，ByteTrack 通过 `tracker="bytetrack.yaml"` 启用，并且 tracker 参数包括 `track_high_thresh / track_low_thresh / track_buffer / match_thresh / fuse_score` 等：https://docs.ultralytics.com/modes/track/
- Ultralytics `BYTETracker` 当前实现从 results 读取 `xywh/xywhr`、`conf`、`cls` 并用 Kalman + IoU association 更新轨迹：https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py
- ByteTrack 论文核心是 tracking-by-detection 并关联高低分检测框，不等于指定身份长期保持：https://arxiv.org/abs/2110.06864

## 6. ReID backend 和身份管理

当前配置：

- `reid_checkpoint_path = D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- `reid_model_name = osnet_x0_25`
- `checkpoint_source = external_mars_imageized_warmup_x0_25`

本地实现：

- `reid_backend.py` 默认相对 runtime config，加载 checkpoint 后 `eval()`。
- 输入 crop：OpenCV BGR -> RGB，PIL resize 到 backend 设定尺寸，normalize。
- 推理：`torch.no_grad()`，输出 feature 后 L2 normalize。

官方对照：

- torchreid transform 官方链路包含 resize、ToTensor、Normalize：https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/data/transforms.html
- torchreid OSNet 在 `not self.training` 时 forward 返回 feature `v`，不是 classifier logits：https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/models/osnet.html

风险：

- 当前 MARS warm-up 是跨域外部 baseline，不是果园真身份 fine-tune。
- `case01_manual` calibration 仍是 case-specific profile；跨场景使用时必须记录 warning，不能当全局真值。
- 真正要提升跨视频重入，需要经审核的果园身份数据，而不是把检测数据当 ReID 训练标签。

## 7. prediction / occlusion / reentry

现状：

- `TargetMotionPredictor` 已输出 `predicted_bbox_xyxy / prediction_source / prediction_confidence`。
- rootfix_v2/v5 已加入 suspicious crop 防污染和 feature update suppression。
- 黑衣女生 v5 中 frame300-340 的根因诊断显示：不是单纯 ByteTrack 坏，而是检测重叠、候选提示、空间参考漂移、appearance-led reentry 共同作用。

关键结果：

| 结果目录 | frames | visible | uncertain | lost | prediction rows | tracker_mode | target_identity_id |
|---|---:|---:|---:|---:|---:|---|---|
| `mp4_detector_test_reid_rootfix_v2_prediction_motion_v2_no_sanitizer` | 442 | 248 | 183 | 11 | 194 | `motion_buffered_iou` | 1 |
| `mp4_detector_test_reid_bytetrack_bridge_prediction_v1` | 442 | 245 | 194 | 3 | 197 | `external_jsonl` | 1 |
| `a1dd...black_female...hypothesis_v5` | 498 | 324 | 139 | 35 | 144 | `external_jsonl` | 1 |
| handoff full eval | 442 | tracking 431 | occluded/extrapolated 5 | 0 invalid/lost | schema different | handoff ByteTrack | target_id 1 |

诊断输出：

- `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\diagnostics\frame115_135_audit\frame_window_association.md`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5\diagnostics\frame300_340_audit\frame_window_association.md`

当前不能声称“完全理解人的行为”。ByteTrack 与当前 predictor 都主要依赖检测、IoU/Kalman、短时速度和 ReID appearance；遇到转向、绕人、完全遮挡后的再出现，仍需要多假设 reentry、地面约束或更强的行人行为/轨迹模型。

## 8. target_state 与小车接入

正式 target_state 核心字段：

- `frame_index`
- `target_locked`
- `target_identity_id`
- `target_track_id`
- `visibility_state`
- `target_bbox_xyxy`
- `predicted_bbox_xyxy`
- `identity_score`
- `prediction_confidence`
- `lost_age`
- `prediction_source`

本轮新增 bridge shadow 脚本：

`D:\orchard_farmer_group1\reid\runtime\run_target_state_shadow_bridge.py`

用途：

- 读取正式 `target_state.jsonl`。
- 输出 `orchard_target_state_bridge_shadow_v1` JSONL。
- 可选 UDP，但默认关闭。
- 永远不发送底盘速度命令，`control_action=NO_CONTROL_SHADOW_ONLY`。
- 生成 safety flags：`target_lost / target_uncertain / prediction_only / identity_low_confidence / lost_age_nonzero / bbox_edge_clipped / latency_high`。

本轮验证：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\run_target_state_shadow_bridge.py `
  --target-state D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\target_state.jsonl `
  --out-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_shadow_bridge_smoke\target_state_shadow_120f.jsonl `
  --summary-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_shadow_bridge_smoke\target_state_shadow_120f_summary.json `
  --no-sleep `
  --max-frames 120
```

结果：

- `ok=true`
- `mode=shadow_no_control`
- `row_count=120`
- `udp_enabled=false`
- `max_publish_latency_ms=0.005`

车端现状：

- `D:\orchard_farmer_group1` 内未找到 `pc_status_bridge.py / car_sender.py / drive_arbiter.py / face_follow_controller.py / fallback_local_manager.py`。
- 桌面导出包中存在这些旧 face_tools 文件，例如 `C:\Users\ASUS\Desktop\小车追踪识别文件\car_full_export_20260415_231456\root\face_tools\pc_status_bridge.py` 等。
- 这些文件代表旧 face/owner 链，不能直接视为新 body-ReID target_state bridge 已完成。

## 9. 官方文档和论文对照

| 当前实现 | 官方/论文建议 | 差距 | 是否必须修 | 优先级 |
|---|---|---|---|---|
| YOLO11m person detector + predict artifacts | Ultralytics predict/track 支持自定义模型和实时 tracking | detector 已达当前 baseline；遮挡合并框仍需数据治理 | 暂不训练，继续回归 | P1 |
| ByteTrack JSONL bridge | ByteTrack 关联高低分检测框，适合短时 tracking-by-detection | 不是长期指定身份，不能单独接车 | 必须配 ReID target_identity | P0 |
| 正式 ReID runtime | torchreid/OSNet eval 返回 embedding，可用于身份相似度 | 当前模型跨域；果园真身份数据不足 | 需要后续数据训练计划 | P1 |
| TargetMotionPredictor | OC-SORT 强调遮挡期间 observation-centric 修正；BoT-SORT 结合 motion、appearance、camera motion compensation | 当前预测仍是轻量短时，不是行为意图模型 | 继续多假设/观测纠偏 | P1 |
| Handoff TargetManager | StrongSORT/BoT-SORT 类方案使用 appearance 降低 ID switch | handoff schema 和正式 target_state 不一致，防污染弱 | 不作为正式接车主线 | P0 |
| Shadow bridge | ROS2 Humble QoS 要考虑可靠性、延迟和传感器数据 QoS | 本仓库尚无真实 ROS2 topic bridge | 先 shadow，再接真实 bridge | P0 |

参考资料：

- Ultralytics tracking docs：https://docs.ultralytics.com/modes/track/
- Ultralytics BYTETracker source：https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py
- ByteTrack paper：https://arxiv.org/abs/2110.06864
- ByteTrack official repo：https://github.com/FoundationVision/ByteTrack
- BoT-SORT paper：https://arxiv.org/abs/2206.14651
- BoT-SORT repo：https://github.com/NirAharon/BoT-SORT
- OC-SORT paper：https://arxiv.org/abs/2203.14360
- OC-SORT repo：https://github.com/noahcao/OC_SORT
- torchreid transforms：https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/data/transforms.html
- torchreid OSNet：https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/models/osnet.html
- ROS2 Humble QoS：https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html

## 10. 当前最大风险 Top 10

1. **真实车端 bridge 文件不在当前仓库**：只能做 shadow bridge，不能声称已接车。
2. **ReID 仍是 MARS warm-up baseline**：果园真身份 fine-tune 未闭环。
3. **检测合并框/边缘截断仍会污染 crop**：runtime 有防污染，但上游 detector 数据治理仍需要继续量化。
4. **ByteTrack 只能解决短时轨迹**：遮挡后是不是同一人仍要靠 ReID 和 target_state 逻辑。
5. **当前 realtime adapter 只验证 60 帧**：需要实时全视频/摄像头输入压测。
6. **handoff TargetManager 不等于正式身份层**：不能直接把 handoff target_state 接车。
7. **case-specific calibration 跨视频使用有风险**：必须继续记录 provenance 和 warning。
8. **prediction 仍是短时模型**：长遮挡、转向、绕人不能保证预测准确。
9. **网络传输未实测**：桌面资料显示车端 100 Mb/s 链路，必须优先做低延迟 H.264 或受控 MJPEG 测试。
10. **旧 face/owner 链易回潮**：只能作为弱辅助，不能重新成为主身份链。

## 11. 必须立即修的系统性问题

已完成本轮最小修复/准备：

- `docs\detector_handoff_entry.json`：同步 predict validation，避免 handoff 指针仍显示 conf025/conf036 缺口。
- `reid\runtime\realtime_bytetrack_adapter.py`：新增 frame-by-frame ByteTrack adapter，为实时 pipeline 做准备。
- `reid\runtime\run_target_state_shadow_bridge.py`：新增 target_state shadow publisher，接车前只产出状态，不发速度命令。

仍应继续推进：

- 把 `RealtimeByteTrackAdapter` 接入正式实时 runner：`camera/video frame -> YOLO -> RealtimeByteTrackAdapter -> IdentityRegistry/IdentityManager -> target_state -> overlay/shadow bridge`。
- 对 `D:\数据测试集` 全部视频生成同一格式回归报告；目前只完成了两个核心视频的正式结果证据。
- 若 ReID 继续在黑衣/遮挡重入失败，准备果园真实身份标注训练，不再使用检测伪身份。

## 12. 不建议继续做的方向

- 不建议把 handoff smoke 直接接小车。
- 不建议只追求 `switch_count=0`，这会压制合理重入。
- 不建议删除低分框作为最终修复；ByteTrack 论文反而强调低分检测的二次关联价值。
- 不建议继续用 `image_stem` 或检测框伪身份训练 ReID。
- 不建议把 ONNX/TensorRT/Ascend 部署当当前优先级；先把 PC 端 target_state 稳定性和 bridge shadow 跑通。

## 13. 下一阶段最小实施计划

1. **实时正式主线 runner**
   - 新增脚本：`reid\runtime\run_realtime_target_state_pipeline.py`
   - 输入：摄像头/RTSP/视频文件。
   - 模块：YOLO best.pt、`RealtimeByteTrackAdapter`、现有 ReID backend、IdentityRegistry、IdentityManager、TargetMotionPredictor。
   - 输出：overlay window/mp4、`target_state.jsonl`、shadow bridge JSONL/UDP。
   - 不发底盘速度命令。

2. **全数据集离线回归**
   - 覆盖：`C:\Users\ASUS\Desktop\test_video.mp4`、`D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4`、`D:\数据测试集` 其它 5 个视频。
   - 每个视频产出：detector JSON、ByteTrack tracks、runtime result_dir、final overlay video、diagnostics、summary。
   - 统一评估：visible/uncertain/lost、prediction rows、target identity constant、duplicate identity/track、feature suppression、reentry、FPS/latency。

3. **车端 bridge 前置验证**
   - 用户提供真实车端仓库或当前 `/root/face_tools` 文件副本。
   - 在 PC 端 shadow bridge 发送 target_state 到模拟 UDP/ROS2 topic。
   - 车端只记录/显示，不控制速度。
   - 通过后再由 `drive_arbiter` 接入安全仲裁，不直接绕过安全层。

4. **ReID 数据闭环**
   - 如果黑衣/相似衣着场景仍重入失败，建立果园真实身份数据集。
   - 训练前必须有跨帧/跨片段真实 `person_id`，禁止用单图文件名当身份。

## 14. 是否可以进入小车 bridge 前置验证

结论：**有条件可以**。

条件：

- 只进入 shadow mode 或 bridge precheck，不发速度命令。
- 使用正式 runtime schema，不使用 handoff smoke schema。
- 先接 `target_state` 到日志/UDP/ROS2 topic，车端控制层只观测。
- 必须加入 latency、stale frame、prediction_only、target_lost、identity_uncertain safety flags。
- 需要用户提供真实车端 bridge/control 文件，或确认使用桌面导出的旧 `/root/face_tools` 版本作为改造对象。

不可以直接进入：

- 底盘速度闭环。
- 无安全仲裁的目标跟随。
- handoff TargetManager 直接控制。
- 基于旧 face/owner 语义的主线。

## 15. 本轮实际执行命令与结果

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe reid\runtime\realtime_bytetrack_adapter.py --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --out-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_60f.jsonl --out-metadata-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\metadata_60f.json --max-frames 60
```

结果：通过，60 帧、180 条 TrackRecord、3 个 track、0 空输出帧。

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\check_track_records_contract.py --tracks-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_60f.jsonl --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --out-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_contract_check_60f.json
```

结果：`ok=true`，`error_count=0`。

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\run_target_state_shadow_bridge.py --target-state D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\target_state.jsonl --out-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_shadow_bridge_smoke\target_state_shadow_120f.jsonl --summary-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_shadow_bridge_smoke\target_state_shadow_120f_summary.json --no-sleep --max-frames 120
```

结果：`ok=true`，120 帧，`udp_enabled=false`，`max_publish_latency_ms=0.005`。

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe -m py_compile reid\runtime\run_case_runtime_cli.py reid\runtime\export_bytetrack_tracks_jsonl.py reid\runtime\realtime_bytetrack_adapter.py reid\runtime\run_target_state_shadow_bridge.py reid\runtime\identity_manager.py reid\runtime\identity_registry.py reid\runtime\reid_backend.py reid\runtime\schemas.py reid\runtime\debug_frame_window_association.py reid\runtime\render_case_result_video.py
```

结果：通过。

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe -m py_compile tracking_handoff_to_yolo_reid\run_tracking.py tracking_handoff_to_yolo_reid\tracking\tracker_wrapper.py tracking_handoff_to_yolo_reid\tracking\target_manager.py tracking_handoff_to_yolo_reid\orchard_yolo_adapter.py tracking_handoff_to_yolo_reid\orchard_reid_adapter.py
```

结果：通过。

## 16. 当前可运行入口

离线 ByteTrack tracks 导出：

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe reid\runtime\export_bytetrack_tracks_jsonl.py --detection-json <detection_json> --video-path <video> --out-jsonl <tracks_bytetrack.jsonl> --out-metadata-json <metadata.json>
```

正式 ReID runtime：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\run_case_runtime_cli.py --case-dir <case_dir> --result-dir <result_dir> --detector-json <detection_json> --video-path <video> --runtime-config D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json --tracks-jsonl <tracks_bytetrack.jsonl> --allow-cross-case-calibration --disable-detection-sanitizer
```

渲染：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\render_case_result_video.py --case-dir <case_dir> --result-dir <result_dir> --video-path <video> --out-video <out.mp4> --draw-all-tracks --draw-prediction-box
```

实时 ByteTrack adapter smoke：

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe reid\runtime\realtime_bytetrack_adapter.py --detection-json <detection_json> --video-path <video> --out-jsonl <tracks.jsonl> --out-metadata-json <metadata.json> --max-frames 60
```

target_state shadow bridge：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\run_target_state_shadow_bridge.py --target-state <target_state.jsonl> --out-jsonl <shadow.jsonl> --summary-json <summary.json> --no-sleep
```

## 17. 最终视频路径

白衣目标 ByteTrack bridge + prediction：

`D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\bytetrack_bridge_prediction_v1.mp4`

黑衣女生 ByteTrack bridge + hypothesis v5：

`D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5\black_female_hypothesis_v5.mp4`

