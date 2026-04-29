# Detector 主线版本日志：v7_clean_dedup_industrial_candidate

## 1. 当前版本定位
当前版本：
$candidateName

当前角色：
- 新的 detector 候选
- 替代上一版 canonical baseline
- 当前主线仍为 YOLO11m / 单目 / 单类 person detector
- 当前主线未偏移

## 2. 当前主线结论
当前 industrial 候选已完成大部分关键步骤，但仍有个别目录或产物未检测到，需按本地实际情况复核。

## 3. 当前版本核心量化结果
### 3.1 上一版 canonical baseline
- run: $baselineName
- Precision = 0.829974
- Recall = 0.784171
- mAP50 = 0.855185
- mAP50-95 = 0.544676

### 3.2 当前 industrial 候选
- run: $candidateName
- Precision = 0.810815
- Recall = 0.843399
- mAP50 = 0.88931
- mAP50-95 = 0.598432

### 3.3 相对 baseline 的变化
- delta Precision = -0.019158
- delta Recall = 0.059227
- delta mAP50 = 0.034125
- delta mAP50-95 = 0.053756

## 4. 当前版本步骤流程（详细）
### Step 0：旧高分版本退场
旧 7_public_bridge 版本虽然历史分数更高，但已不再作为当前可信主线标准。

### Step 1：建立可信数据链
通过 clean + dedup，形成当前 7_public_bridge_clean_dedup 可信数据链。

### Step 2：建立上一版可信 baseline
基于 4_hard 权重训练得到：
$baselineName
并完成 official val、freeze、ONNX smoke。

### Step 3：启动 industrial 优化分支
在不偏移 detector 主线的前提下，继续沿 clean_dedup 数据链训练 industrial 分支，得到：
$candidateName

### Step 4：完成 industrial official val
对 industrial 分支 best.pt 进行同口径 official val，确认核心指标明显优于上一版 baseline。

### Step 5：完成 industrial freeze
- freeze manifest：已生成
- onnx runtime report：已生成

### Step 6：完成阈值小扫
- conf025：已生成
- conf030：已生成
- conf036：已生成

### Step 7：完成视频/帧验证
- orchard_video_conf030：已生成
- frames_dense_conf030：已生成
- car_video_conf030：未生成

### Step 8：当前版本判断
 = 新 industrial 候选已经在 detector 主线内完成核心量化确认，并作为当前候选版本保留。

## 5. 当前版本相关路径
### 5.1 当前最新候选模型
D:\orchard_farmer_group1\runs\orchard_person_v7_clean_dedup_industrial_ft35_8963\weights\best.pt

### 5.2 当前候选 freeze 目录
D:\orchard_farmer_group1\handoff\candidates\orchard_person_v7_clean_dedup_industrial_ft35_8963

### 5.3 上一版 baseline 模型
D:\orchard_farmer_group1\runs\orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896\weights\best.pt

## 6. 当前状态
- industrial freeze：已生成
- industrial onnx smoke：已生成
- conf sweep：025=已生成, 030=已生成, 036=已生成
- orchard_video：已生成
- frames_dense：已生成
- car_video：未生成

## 7. 后续动作


## 8. 一句话总结
当前 detector 主线未偏移；
$candidateName
已成为当前 detector 候选版本，文档命名已收敛为稳定版本日志，不再使用 	oday... 命名。

## 9. runs 目录归档整理
- 归档时间：2026-04-21 09:55:16
- official_val 目录仍保留

## 9. runs 目录归档整理
- 归档时间：2026-04-21 09:55:16
- official_val 目录仍保留

### 9.3 当前整理后结论
- 当前最新 detector 候选仍为：orchard_person_v7_clean_dedup_industrial_ft35_8963
- 上一版可信基线仍为：orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896
- 上游起点权重仍保留：orchard_person_v4_hard_ft_yolo11m_e25_960
- official_val 目录仍保留
- 当前主线未偏移，runs 目录已从全部历史堆叠收敛为主线核心目录 + 独立归档目录
