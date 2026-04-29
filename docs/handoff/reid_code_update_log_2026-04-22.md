# 第一组 ReID 代码更新日志（2026-04-22）

## 一、今日目标
- 在不改 detector、不回潮 face 主线的前提下，把第一组 ReID 从 fixed-case case01 脚本推进到可复用的多 case 离线 CLI。
- 继续保持项目主线为：指定果农的身体级连续识别与跟随。

## 二、今日确认的输入与 schema 真值
- `case_meta.json` 已固定为：`case_id / video_path / detection_json_path / detector_run / init_frame_index / active_frame_range / notes`
- `target_binding_init.json` 已固定为：`case_id / source / init_frame_index / selected_candidate_id / selected_bbox_xyxy / label`
- `target_binding_candidates.json` 已固定为：`case_id / init_frame_index / candidates`
- detection JSON 已固定为按帧 list，帧内结构：`frame_index / timestamp / detections`；每个 detection 为：`bbox_xyxy / score / class_name / class_id`

## 三、旧固定 runner 的代码事实
- `run_case_offline.py` 存在：true
- 固定 case 路径：`case01_reentry_real`
- 固定 result 路径：`case01_reentry_real`
- 使用 naive_iou：true
- 使用 TriggerPolicy：true
- 使用 IdentityManager：true
- 使用 OSNetCheckpointBackend：true

## 四、今天新增/补齐的代码
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_cli.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\generate_binding_candidates.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\preview_detection_candidates.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\bootstrap_and_run_case.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\freeze_case_expected_summary.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\verify_case_runtime_cli.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\export_case_latest_target_state_cli.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\run_case_runtime_pipeline_cli.py` | exists=true
- `D:\orchard_farmer_group1\reid\runtime\render_case_result_video.py` | exists=true

## 五、通用多 case CLI 的代码事实
- `run_case_runtime_cli.py` 已存在：true
- 支持 `--case-dir`：true
- 支持 `--result-dir`：true
- 支持 `--runtime-config`：true

## 六、bootstrap 脚本的代码事实
- `bootstrap_and_run_case.py` 已存在：true
- 自动写入 `case_meta.json`：true
- 自动写入 `target_binding_candidates.json`：true
- 自动写入 `target_binding_init.json`：true
- 自动调用 CLI runner：true

## 七、今天完成的运行验证
- bootstrap check regression passed: true
- bootstrap check visible: 353
- bootstrap check uncertain: 3
- bootstrap check lost: 86
- bootstrap check final target_track_id: 14
- bootstrap check final visibility_state: BOUND_VISIBLE
- latest_target_state exported: true
- latest target locked: true
- latest target_track_id: 14
- latest visibility_state: BOUND_VISIBLE

## 八、当前锁定主线（读取现有 closure 状态）
- formal entry: `D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py`
- runtime model: `osnet_x0_25`
- runtime checkpoint: `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- tracking: `naive_iou`
- closure passed: true
- closure check `all_required_files_exist`: true
- closure check `default_verify_decision_ok`: true
- closure check `runtime_regression_passed`: true
- closure check `latest_target_state_export_exists`: true
- closure check `latest_target_state_locked`: true
- closure check `variant_suite_succeeded`: true
- closure check `round2_evidence_locked`: true
- closure check `round2_minireg_ready`: true

## 九、变体与 round2 状态
- variant suite count: 3
- variant suite failed: false
- round2 registry rows: 170
- round2 minireg rows: 29

## 十、今天代码层面的净效果
- 项目从“只能跑固定 case01 的离线 runner”，推进到了“可以通过多 case CLI 运行任意新 case”。
- 项目从“手工拼 case 文件”，推进到了“脚本自动生成 case 元数据、binding candidates、binding init，再直接运行”。
- 项目从“仅 case01 主链收口”，推进到了“新 case 也能冻结 expected summary、做 regression verify、导出 latest_target_state”。

## 十一、边界
- 当前 tracking 仍是 naive_iou，不是 ByteTrack 已落地。
- 当前主线已从 fixed-case case01 推进到多 case CLI，但仍然是离线 runtime，不是在线桥接。
- 当前不回头重做 detector。
- 当前 round2 仍是证据锁定与最小回归包，不是已确认生成脚本链。