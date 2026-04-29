# case01 A/B 对比（2026-04-22）

## baseline
- visible = 228
- uncertain = 12
- lost = 202
- mean_event_top1_score = 0.5623130766968978
- final_state = BOUND_LOST

## market1501_warmup
- visible = 344
- uncertain = 2
- lost = 96
- mean_event_top1_score = 0.7721208415248177
- final_state = BOUND_VISIBLE

## mars_x025
- visible = 353
- uncertain = 3
- lost = 86
- mean_event_top1_score = 0.7357197597622871
- final_state = BOUND_VISIBLE

## mars_x05
- visible = 252
- uncertain = 6
- lost = 184
- mean_event_top1_score = 0.7080761763182554
- final_state = BOUND_VISIBLE

## 裁决
- 当前默认外部 warm-up checkpoint 选 MARS x0.25
- Market1501 仍保留为已验证有效的外部 warm-up 参考
- MARS x0.5 保留为实验分支，不进入当前默认 runtime
- 当前不进入 orchard small 精调，因为 orchard 自建身份组仍不足
