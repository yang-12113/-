# ReID Public3 MaxPerf Runtime A/B 结果

## 结论

`public3_market_mars_msmt17_osnet_x025_maxperf_20260425` 训练成功，但不能替换当前默认 `MARS x0.25` runtime checkpoint。

原因：它在 `test_video.mp4` 上的 summary 数值看似更好，但人工视频和关键帧复核显示白衣男目标被错误重入到其它人；在黑衣女生视频上反而表现较好。ReID 默认模型必须以“指定目标是否正确”为准，不能只看 visible 数量。

## 训练产物

- checkpoint: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425\model\model.pth.tar-30`
- runtime config: `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.public3_maxperf_20260425.json`
- train report: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_report.json`
- train log: `D:\orchard_farmer_group1\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425_train.log`

训练集与验证集：

- train rows: `78978`
- train ids: `2354`
- query rows: `3874`
- gallery rows: `33734`
- val ids: `3874`
- init checkpoint: `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

训练最终验证：

- mAP: `37.4%`
- Rank-1: `55.6%`
- Rank-5: `71.5%`
- Rank-10: `77.9%`
- Rank-20: `82.9%`
- elapsed: `1:31:22`

## Runtime A/B: test_video

Baseline:

- result: `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1`
- checkpoint: `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- video: `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_bytetrack_bridge_prediction_v1\bytetrack_bridge_prediction_v1.mp4`

Public3:

- result: `D:\orchard_farmer_group1\reid\runtime\results\ab_public3_maxperf_mp4_detector_test_20260426`
- checkpoint: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425\model\model.pth.tar-30`
- video: `D:\orchard_farmer_group1\reid\runtime\results\ab_public3_maxperf_mp4_detector_test_20260426\public3_maxperf_mp4_detector_test_overlay.mp4`

| metric | MARS x0.25 | Public3 maxperf |
|---|---:|---:|
| frames | 442 | 442 |
| visible | 245 | 343 |
| uncertain | 194 | 99 |
| lost | 3 | 0 |
| prediction frames | 197 | 99 |
| unique identities | 8 | 7 |
| target identity constant | true | true |
| duplicate identity frames | 0 | 0 |
| duplicate track frames | 0 | 0 |
| final score | 0.9035 | 0.9008 |

自动指标表面改善，但人工复核判定 Public3 在该视频上更差。

关键证据：

- diagnostics: `D:\orchard_farmer_group1\reid\runtime\results\ab_public3_maxperf_mp4_detector_test_20260426\visual_ab_keyframes`
- frame `238`: Public3 prediction 被 `motion+occlusion_hint(track=2)` 拉向左侧非目标人物区域。
- frame `298-314`: Public3 把 target 绑定到 `track_id=2`。
- frame `315-376`: Public3 把 target 绑定到 `track_id=5`。
- frame `379-403`: Public3 再次把 target 绑定到 `track_id=5`，并产生 `TARGET_REENTERED_REID`。
- 这些帧让 `visible` 变多，但不是正确目标可见。

Public3 相关候选证据：

- frame `379`, `track_id=5`: `appearance_score=0.6251`, `spatial_score=0.7748`, `effective_score=0.6893`，触发 `TARGET_REENTERED_REID`。
- 该行为说明 Public3 对错误候选的 appearance 分数偏高，降低了 target association 的判别性。

## Runtime A/B: 黑衣女生视频

Baseline:

- result: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5`
- checkpoint: `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`
- video: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5\black_female_hypothesis_v5.mp4`

Public3:

- result: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_public3_maxperf_a1dd599e6852fca89e0102959620048d_black_female_20260426`
- checkpoint: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_maxperf_20260425\model\model.pth.tar-30`
- video: `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_public3_maxperf_a1dd599e6852fca89e0102959620048d_black_female_20260426\public3_maxperf_black_female_overlay.mp4`

| metric | MARS x0.25 | Public3 maxperf |
|---|---:|---:|
| frames | 498 | 498 |
| visible | 324 | 189 |
| uncertain | 139 | 280 |
| lost | 35 | 29 |
| prediction frames | 144 | 279 |
| unique identities | 9 | 7 |
| target identity constant | true | true |
| duplicate identity frames | 0 | 0 |
| duplicate track frames | 0 | 0 |
| final score | 0.7415 | 0.6647 |
| target reentered events | 6 | 3 |
| candidate suspicious ratio | 0.2319 | 0.5960 |

自动指标显示 Public3 在该视频上更差；用户视频复核认为黑衣女生观感较好。这个分裂说明 Public3 的泛化不稳定，仍不能升级默认。

## 决策

- 默认 runtime checkpoint 继续保持 `D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json` 指向 MARS x0.25。
- `runtime_checkpoint_config.public3_maxperf_20260425.json` 只保留为 A/B 候选配置。
- 不建议继续只用 public3 训练集硬训；它没有解决果园域内目标身份稳定问题。
- 不允许用 `visible` 增加作为模型升级依据；必须同时通过人工关键帧和“目标是否本人”的负例检查。

## 下一步

优先做三件事：

1. 保留 MARS x0.25 作为默认 runtime baseline。
2. 对 Public3 做错误重入分析：为什么它在白衣男视频中把 `track_id=2/5` 判成 target。
3. 补充 runtime 验证脚本：把 `visible` 改成“可疑重入 + 关键帧目标正确性”联合验收。
4. 如果要继续提升 ReID，必须补果园真实身份数据或做更稳的模型选择/融合策略，而不是直接替换单一 checkpoint。
