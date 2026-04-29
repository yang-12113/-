# Final YOLO + ByteTrack/BoT-SORT + ReID + target_state Car Bridge Readiness

日期：2026-04-25  
项目根目录：`D:\orchard_farmer_group1`

## 1. 总结结论

当前工程已达到 **接车前 shadow bridge 准备状态**，但还不能直接接底盘速度闭环。

已完成：

- YOLO winner 指针、official val、predict artifacts、handoff predict 状态已一致。
- ByteTrack 已通过正式 runtime 的 TrackRecord bridge 接入，并新增 frame-by-frame realtime adapter。
- BoT-SORT 已作为 A/B 对照接入 adapter 层，60 帧 TrackRecord smoke 通过；未提升为默认。
- ReID backend 使用 MARS x0.25 OSNet warm-up，推理链路和 feature 输出可用。
- 正式 `target_state` 可以输出 shadow bridge JSONL，且明确不发底盘速度命令。
- 新增 pre-bridge pipeline runner，能串联 detection JSON、ByteTrack、正式 ReID runtime、artifact audit、shadow bridge、render。

仍未完成：

- 果园真实身份 ReID fine-tune 未闭环；当前 MARS 只是外部 warm-up baseline。
- 其它 `D:\数据测试集` 视频缺少人工 target binding，不能伪造 target identity 回归。
- 摄像头/RTSP 真实时闭环仍未启用；当前 `run_realtime_target_state_pipeline.py` v1 只启用 bounded video source。
- 车端真实 bridge/control 文件不在本仓库；桌面旧 face/owner 文件只能作为改造参考。

结论：**有条件可以进入车端 bridge 前置验证 shadow mode；不可以直接接小车控制。**

## 2. YOLO 是否 baseline 以上

当前主模型：

`D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt`

证据：

- `D:\orchard_farmer_group1\docs\current_detector_runtime_entry.json`
- `D:\orchard_farmer_group1\docs\detector_handoff_entry.json`
- `D:\orchard_farmer_group1\docs\detector_candidate_predict_index.json`
- `D:\orchard_farmer_group1\docs\official_val__orchard_person_v7_clean_dedup_industrial_ft35_8963.json`
- `D:\orchard_farmer_group1\docs\detector_candidate_vs_baseline_strict_compare.json`

official val：

| 指标 | 数值 |
|---|---:|
| precision(B) | 0.810815367674281 |
| recall(B) | 0.8433986443067029 |
| mAP50(B) | 0.8893097711557734 |
| mAP50-95(B) | 0.5984320356844239 |
| fitness | 0.5984320356844239 |

strict compare：

- `mAP50-95 +0.05375572023859232`
- `recall +0.0592272035136262`
- `mAP50 +0.0341248602529618`
- precision 小幅下降：`-0.019158443185781082`

predict gap：

- `all_predict_targets_ready=true`
- `conf025_dir/conf030_dir/conf036_dir=true`
- `orchard_video_conf030_dir/frames_dense_conf030_dir/car_video_conf030_dir=true`

结论：YOLO detector 当前达到项目 detector baseline。暂不建议训练 YOLO；除非后续全数据集 audit 证明合并框/漏检持续阻塞 target_state。

## 3. ByteTrack / BoT-SORT 是否 baseline 以上

正式 ByteTrack 主线：

```text
detector JSON
-> reid/runtime/realtime_bytetrack_adapter.py 或 export_bytetrack_tracks_jsonl.py
-> TrackRecord JSONL
-> run_case_runtime_cli.py --tracks-jsonl
-> IdentityRegistry / IdentityManager / TargetMotionPredictor
```

本轮新增/更新：

- `D:\orchard_farmer_group1\reid\runtime\realtime_bytetrack_adapter.py`
  - 支持 `--tracker-type bytetrack`
  - 支持 `--tracker-type botsort`
  - 输出 TrackRecord-compatible JSONL
  - metadata 记录 tracker 参数、Ultralytics 版本、tracker 源码路径
- `D:\orchard_farmer_group1\reid\runtime\run_realtime_target_state_pipeline.py`
  - 串联 detector JSON / ByteTrack / ReID runtime / audit / shadow bridge / render

ByteTrack smoke：

- 输出：`D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_60f.jsonl`
- 合同检查：`D:\orchard_farmer_group1\reid\runtime\debug\prebridge_realtime_adapter_smoke\tracks_contract_check_60f.json`
- 结果：`ok=true`，60 帧、180 条 TrackRecord、3 个 track、0 error。

BoT-SORT smoke：

- 输出：`D:\orchard_farmer_group1\reid\runtime\debug\prebridge_botsort_adapter_smoke\tracks_botsort_60f.jsonl`
- 合同检查：`D:\orchard_farmer_group1\reid\runtime\debug\prebridge_botsort_adapter_smoke\tracks_contract_check_botsort_60f.json`
- 结果：`ok=true`，60 帧、180 条 TrackRecord、3 个 track、0 error。

prebridge pipeline smoke：

- 输出目录：`D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test`
- TrackRecord 合同：`line_count=905`，`frame_count=442`，`track_id_count=6`，`error_count=0`
- runtime audit：`target_identity_constant=true`，`duplicate_identity_frame_count=0`，`duplicate_track_frame_count=0`
- 状态分布：`BOUND_VISIBLE=347`，`BOUND_UNCERTAIN=92`，`BOUND_LOST=3`

结论：ByteTrack 达到短时 tracker baseline；BoT-SORT 已具备 A/B 对照入口，但不能在只跑 60 帧 smoke 后替换默认。

## 4. ReID 是否 baseline 以上

当前配置：

- `runtime_checkpoint_config.json`
- checkpoint：`D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- model：`osnet_x0_25`
- source：`external_mars_imageized_warmup_x0_25`

本地数据 readiness：

- 报告：`D:\orchard_farmer_group1\docs\reid_dataset_readiness_report_20260425.md`
- JSON：`D:\orchard_farmer_group1\docs\reid_dataset_readiness_report_20260425.json`

本地 MARS 扫描：

| subset | image_count | identity_count_estimate |
|---|---:|---:|
| bbox_train | 509914 | 625 |
| bbox_test | 681089 | 635 |

结论：

- MARS 可继续作为 external warm-up/general pedestrian ReID baseline。
- MARS 不是果园真身份数据，不能闭环“果园指定果农长期身份保持”。
- 果园 ReID fine-tune 需要人工真实身份标注后再训练。

训练 gate：

训练前必须满足：

- 每个 `person_id` 是人工确认的真实人，不是图像名、检测框或同帧分组。
- 每个身份跨帧/跨片段/遮挡/重入。
- manifest 必须包含 `source_video/frame_index/bbox_xyxy/person_id/segment_id/reviewer`。
- QA 必须拒绝单 source pid、同帧多人同 pid、val 单场景伪评估。

目前不建议直接训练；建议先做标注包和 QA。

## 5. Identity / target_state 是否 baseline 以上

正式 schema：

- `target_identity_id`
- `target_track_id`
- `visibility_state`
- `target_bbox_xyxy`
- `predicted_bbox_xyxy`
- `identity_score`
- `prediction_confidence`
- `lost_age`
- `prediction_source`

代表性回归：

| 结果目录 | rows | visible | uncertain | lost | target identity | duplicate identity/track |
|---|---:|---:|---:|---:|---|---|
| `mp4_detector_test_reid_bytetrack_bridge_prediction_v1` | 442 | 245 | 194 | 3 | 恒定 1 | 0/0 |
| `a1dd...black_female...hypothesis_v5` | 498 | 324 | 139 | 35 | 恒定 1 | 0/0 |
| `prebridge_pipeline_smoke_20260425_mp4_detector_test` | 442 | 347 | 92 | 3 | 恒定 1 | 0/0 |

说明：

- 新 prebridge pipeline 与旧 bridge 使用同样 905 条 ByteTrack TrackRecord 分布；visible 提升来自当前 runtime association/prediction 代码，不是换了 detector。
- 这个结果必须人工复核关键帧后才能宣称优于旧版本。

结论：Identity / target_state 达到 pre-bridge baseline，但还需要全数据集和人工关键帧复核。

## 6. Prediction 是否 baseline 以上

当前已具备：

- `predicted_bbox_xyxy`
- `prediction_source`
- `prediction_confidence`
- `lost_age`
- `TARGET_MOTION_PREDICTED`
- appearance-led reentry 相关事件

仍有限制：

- 当前 prediction 仍是短时运动/候选提示模型，不是人体行为意图模型。
- 长遮挡、转向、绕行时必须依赖 ReID appearance + quality + motion 共同纠偏。
- 不应该通过 frame 特判或强 hold 修复。

结论：prediction 可作为接车前 shadow signal，但 safety layer 必须识别 `prediction_only / target_uncertain / target_lost / stale_frame`。

## 7. Bridge shadow 是否可跑

脚本：

`D:\orchard_farmer_group1\reid\runtime\run_target_state_shadow_bridge.py`

prebridge smoke：

- 输出：`D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\target_state_shadow.jsonl`
- summary：`D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\target_state_shadow_summary.json`
- row_count：442
- udp_enabled：false
- max_publish_latency_ms：0.002
- control_action：`NO_CONTROL_SHADOW_ONLY`

结论：shadow bridge 可跑；还不是车端控制闭环。

## 8. Detection / crop 污染量化

核心报告：

- `D:\orchard_farmer_group1\docs\prebridge_detection_crop_risk_audit_20260425.json`
- `D:\orchard_farmer_group1\docs\white_clothes_dataset_detection_crop_risk_audit_20260425.json`

两个核心视频：

- files_with_overlap_iou_risk：2/2
- total_containment_like_pairs：28
- total_score_gap_suppression_candidates：19
- total_edge_clipped_detections：70
- total_small_box_detections：2
- total_width_spike_detections：11

`D:\数据测试集` 6 个视频 detector JSON：

- files_with_overlap_iou_risk：6/6
- total_containment_like_pairs：329
- total_score_gap_suppression_candidates：231
- total_edge_clipped_detections：2896
- total_small_box_detections：137
- total_width_spike_detections：161

结论：

- crop 污染不是单个视频问题，是数据集级风险。
- runtime 防污染必须长期保留。
- detector 是否需要再训练，取决于人工关键帧和错误类型统计；当前只凭这些数值还不能直接开训。

## 9. 公开数据集与 ReID 训练建议

公开数据集初步结论：

| 数据集 | 是否有 identity label | 是否适合果园 fine-tune | 结论 |
|---|---:|---|---|
| MARS | 是 | 中 | 已本地可用，作为 warm-up baseline |
| Market1501 | 是 | 低-中 | benchmark，不是果园域 |
| MSMT17 | 是 | 中 | 可做强泛化预训练对照 |
| Occluded-Duke | 是 | 中 | 适合遮挡 ReID 对照，但 license/ethics 要核查 |
| AG-ReID | 是 | 中 | 视角变化有参考价值 |
| LUPerson / Person30K | varies | 中 | 预训练参考，不能替代果园标注 |
| 农业/果园 detection 数据 | 通常否 | detector 高，ReID 低 | 不能当 ReID identity 数据 |

推荐路线：

1. 继续用 MARS x0.25 作为 runtime baseline。
2. 建立本地果园 ReID identity manifest。
3. QA 通过后再 fine-tune OSNet。
4. 新 checkpoint 只有在多视频 runtime 回归优于 MARS baseline 时才提升默认。

## 10. 官方资料和论文核对

已核对/引用：

- Ultralytics Track docs：`https://docs.ultralytics.com/modes/track/`
- Ultralytics BYTETracker source：`https://github.com/ultralytics/ultralytics/blob/main/ultralytics/trackers/byte_tracker.py`
- ByteTrack paper：`https://arxiv.org/abs/2110.06864`
- ByteTrack repo：`https://github.com/FoundationVision/ByteTrack`
- BoT-SORT paper：`https://arxiv.org/abs/2206.14651`
- BoT-SORT repo：`https://github.com/NirAharon/BoT-SORT`
- OC-SORT paper：`https://arxiv.org/abs/2203.14360`
- OC-SORT repo：`https://github.com/noahcao/OC_SORT`
- torchreid transform：`https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/data/transforms.html`
- torchreid OSNet：`https://kaiyangzhou.github.io/deep-person-reid/_modules/torchreid/models/osnet.html`
- ROS2 Humble QoS：`https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html`

工程结论：

- ByteTrack/BoT-SORT 都是短时 MOT；不是指定身份长期保持的完整方案。
- ReID 是长期身份保持关键，但会被 crop 污染、domain gap、遮挡和相似衣着影响。
- 常速度/短时 motion prediction 不能理解人类行为，只能做临时辅助。
- 小车端应消费 target_state + safety flags，不应直接消费 track_id 或 detector bbox。

## 11. 本轮新增 / 修改文件

新增：

- `D:\orchard_farmer_group1\reid\runtime\run_realtime_target_state_pipeline.py`
  - prebridge video pipeline runner；串联 detector JSON/YOLO、ByteTrack、ReID runtime、artifact audit、render、shadow bridge。
- `D:\orchard_farmer_group1\scripts\audit_reid_dataset_readiness.py`
  - 扫描本地 MARS 和公开 ReID 数据适用性，生成训练 gate 报告。
- `D:\orchard_farmer_group1\docs\reid_dataset_readiness_report_20260425.md`
- `D:\orchard_farmer_group1\docs\reid_dataset_readiness_report_20260425.json`
- `D:\orchard_farmer_group1\docs\prebridge_detection_crop_risk_audit_20260425.json`
- `D:\orchard_farmer_group1\docs\white_clothes_dataset_detection_crop_risk_audit_20260425.json`

修改：

- `D:\orchard_farmer_group1\reid\runtime\realtime_bytetrack_adapter.py`
  - 增加 `--tracker-type bytetrack|botsort`
  - metadata 记录 tracker type、tracker source file、BoT-SORT 参数
- `D:\orchard_farmer_group1\reid\runtime\audit_detection_overlap.py`
  - 增加 edge-clipped、small box、width/height spike、box size 统计。

## 12. 本轮实际验证命令摘要

语法检查：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe -m py_compile reid\runtime\realtime_bytetrack_adapter.py reid\runtime\run_realtime_target_state_pipeline.py reid\runtime\audit_detection_overlap.py scripts\audit_reid_dataset_readiness.py
```

ReID 数据 readiness：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe scripts\audit_reid_dataset_readiness.py --project-root D:\orchard_farmer_group1
```

Detection/crop audit：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\audit_detection_overlap.py --glob "docs/delivery/white_clothes_dataset_20260424/*/video_detection.json" --frame-width 1280 --frame-height 720 --out-json D:\orchard_farmer_group1\docs\white_clothes_dataset_detection_crop_risk_audit_20260425.json
```

BoT-SORT 60 帧 smoke：

```powershell
D:\orchard_farmer_group1\.venv\Scripts\python.exe reid\runtime\realtime_bytetrack_adapter.py --tracker-type botsort --detection-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --video-path C:\Users\ASUS\Desktop\test_video.mp4 --out-jsonl D:\orchard_farmer_group1\reid\runtime\debug\prebridge_botsort_adapter_smoke\tracks_botsort_60f.jsonl --out-metadata-json D:\orchard_farmer_group1\reid\runtime\debug\prebridge_botsort_adapter_smoke\metadata_botsort_60f.json --max-frames 60
```

Prebridge pipeline smoke：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\run_realtime_target_state_pipeline.py --source video --video-path C:\Users\ASUS\Desktop\test_video.mp4 --case-dir D:\orchard_farmer_group1\reid\runtime\cases\mp4_detector_test_case --out-dir D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test --detector-json D:\orchard_farmer_group1\docs\delivery\mp4_detector_test.json --runtime-config D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json --allow-cross-case-calibration --disable-detection-sanitizer
```

Render artifact：

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe reid\runtime\check_render_video_artifact.py --video D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\target_state_overlay.mp4 --render-summary D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\render_summary.json --result-dir D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\runtime_result --out-json D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\render_artifact_check.json
```

## 13. 最终视频与结果路径

本轮 prebridge smoke overlay：

`D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test\target_state_overlay.mp4`

运行结果：

`D:\orchard_farmer_group1\reid\runtime\results\prebridge_pipeline_smoke_20260425_mp4_detector_test`

旧核心对照视频：

- `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\bytetrack_bridge_prediction_v1.mp4`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5\black_female_hypothesis_v5.mp4`

## 14. 仍需用户提供或确认

1. `D:\数据测试集` 其它视频的目标人物是谁；没有人工 target binding 不能做正式 ReID target 回归。
2. 是否授权训练 ReID；训练前必须先做果园真实身份标注。
3. 真实车端 bridge/control 文件路径；当前仓库没有 `pc_status_bridge.py/car_sender.py/drive_arbiter.py`。
4. 是否允许做 BoT-SORT 全视频 A/B；当前只做了 60 帧 smoke。

## 15. 下一步最小任务清单

1. 对 `prebridge_pipeline_smoke_20260425_mp4_detector_test\target_state_overlay.mp4` 做人工关键帧复核。
2. 给 `D:\数据测试集` 每个视频指定目标人物，创建 case binding。
3. 跑全视频 ByteTrack vs BoT-SORT A/B，不替换默认。
4. 生成果园 ReID 标注包和 QA；用户确认后再训练。
5. 拿到车端 bridge 文件后，把 shadow state 映射到 ROS2/UDP topic，只观察不控车。

## 16. 是否可以进入小车 bridge 前置验证

结论：**有条件可以**。

条件：

- 使用正式 runtime target_state，不用 handoff target_state。
- 只跑 shadow bridge，不发速度命令。
- 车端只记录或显示 target_state，不能直接控制。
- 必须带 safety flags。
- 必须先完成至少一个真实车端 bridge 文件的字段映射审计。

不允许：

- 直接接底盘速度。
- 用 `track_id` 代替 `target_identity_id`。
- 用旧 face/owner 状态当主身份。
- 用单视频观感宣布上线。
