# 2026-04-20 Detector 主线日志（industrial 最终版）

## 1. 今日主线
当前仍然围绕 **YOLO11m / 单目 / 单类 person detector / v4_hard -> v7_public_bridge_clean_dedup** 这条 detector 主线推进。  
今天没有切换到 tracker、ReID、人脸、双相机或 ROS 联调方向，主线未偏移。

## 2. 当前 canonical baseline
- run: orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896
- official val:
  - Precision = 0.829974
  - Recall = 0.784171
  - mAP50 = 0.855185
  - mAP50-95 = 0.544676

## 3. 今日 industrial 分支
- run: orchard_person_v7_clean_dedup_industrial_ft35_8963
- official val:
  - Precision = 0.810815
  - Recall = 0.843399
  - mAP50 = 0.88931
  - mAP50-95 = 0.598432

## 4. 相对 baseline 的量化变化
- delta Precision = -0.019158
- delta Recall = 0.059227
- delta mAP50 = 0.034125
- delta mAP50-95 = 0.053756

## 5. 当前阶段判断
结论：
- industrial 分支在 Recall、mAP50、mAP50-95 上明显优于当前 canonical baseline
- Precision 略有下降，但仍保持在可接受区间
- industrial 分支已经具备升级为新 detector 候选的价值

## 6. freeze / 验证状态
- industrial freeze manifest：已生成
- conf025：已生成
- conf030：已生成
- conf036：已生成
- orchard_video_conf030：已生成
- frames_dense_conf030：已生成
- car_video_conf030：未生成

## 7. 今日核心结论
1. 当前 detector 主线未偏移。
2. 当前 canonical baseline 仍然可信，但已被 industrial 分支在核心指标上超越。
3. industrial 分支已经完成 official val + freeze + ONNX smoke。
4. 当前剩余工作是补齐 car video 验证，并统一回收所有结果做 handoff candidate 判断。

## 8. 明确结论
- industrial 分支应升级为新的 detector 候选
- 原 canonical baseline 转为上一版可信基线
- 下一步不再继续重训，先完成最后的 car video 验证并收口

## 9. 一句话总结
今天完成了 clean_dedup detector 主线内的 industrial 候选确认，得到：
**P=0.811 / R=0.843 / mAP50=0.889 / mAP50-95=0.598**，
当前主线未偏移，industrial 分支已经可以作为新的 detector 候选，现阶段只差 car video 验证收尾。
