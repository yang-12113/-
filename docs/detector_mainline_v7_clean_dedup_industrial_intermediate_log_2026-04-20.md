# 2026-04-20 Detector 主线日志（industrial 分支）

## 1. 今日主线
当前仍然围绕 **YOLO11m / 单目 / 单类 person detector / v4_hard -> v7_public_bridge_clean_dedup** 这条 detector 主线推进。  
今天没有切换到 tracker、ReID、人脸、双相机或 ROS 联调方向，主线未偏移。

## 2. 当前 canonical baseline
当前可信 canonical baseline 为：

- run: orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896
- official val:
  - Precision = 0.829974
  - Recall = 0.784171
  - mAP50 = 0.855185
  - mAP50-95 = 0.544676

## 3. 今日 industrial 旁路线
今日完成 industrial 分支：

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
- Precision 略有下降，但仍保持在 0.81 以上
- 因此 industrial 分支具备升级为新 detector 候选的价值

## 6. freeze / 验证状态
- industrial freeze manifest：未生成
- conf025：已生成
- conf030：已生成
- conf036：已生成
- orchard_video_conf030：已生成
- frames_dense_conf030：已生成
- car_video_conf030：未生成

## 7. 今日问题记录
1. industrial official val 已成功完成。
2. industrial freeze 目前尚未生成。
3. car_video_conf030 目前尚未生成，说明该步骤还未执行或未成功产出。
4. conf sweep、orchard_video、frames_dense 三类目录已存在，说明这几步至少已经产出结果目录。

## 8. 今日核心结论
- 当前 detector 主线未偏移。
- 当前 canonical baseline 仍然有效。
- industrial 分支在同数据链上给出了更强的官方验证结果。
- 下一步应先执行 industrial freeze，再补 car video 验证，最后统一回看结果决定是否升级主候选。

## 9. 下一步动作
1. 对 industrial 分支执行 freeze。
2. 补跑 car video 验证。
3. 汇总 freeze manifest、onnx report、conf sweep、orchard_video、frames_dense、car_video 结果。
4. 再决定是否将 industrial 分支升级为新的 canonical detector 候选。

## 10. 一句话总结
今天完成了 clean_dedup detector 主线内的 industrial 优化分支 official val 复核，结果达到：
**P=0.811 / R=0.843 / mAP50=0.889 / mAP50-95=0.598**，
相对当前 canonical baseline 有明显提升，当前主线未偏移，下一步进入 industrial freeze 与 car video 补验证阶段。
