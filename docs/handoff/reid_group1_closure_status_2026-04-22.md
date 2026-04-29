# 第一组 ReID 收口状态（2026-04-22）

## 当前主线
- formal entry: D:\orchard_farmer_group1\reid\runtime\run_case01_runtime_entry.py
- runtime model: osnet_x0_25
- runtime checkpoint: D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6
- tracking: naive_iou
- case: case01_reentry_real

## 核验结果
- all_required_files_exist: true
- default_verify_decision_ok: true
- runtime_regression_passed: true
- latest_target_state_export_exists: true
- latest_target_state_locked: true
- variant_suite_succeeded: true
- round2_evidence_locked: true
- round2_minireg_ready: true
- passed: true

## 关键指标
- default_case01_visible: 353
- default_case01_lost: 86
- default_case01_final_visibility_state: BOUND_VISIBLE
- variant_suite_count: 3
- round2_registry_rows: 170
- round2_minireg_rows: 29

## 边界
- Current runtime is fixed-case case01 entry, not generic multi-case CLI.
- Current tracking remains naive_iou, not ByteTrack landed.
- Round2 assets are locked as evidence and minireg pack only; generator scripts are not confirmed.
- This closure does not imply online bridge output or vehicle-side integration is finished.