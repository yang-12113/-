# ReID Ablation Gate Report

- baseline_label: `mars_default`
- selected_winner: `NONE`
- promotion_allowed: `False`

## Gate Results

| label | pass | white visible/lost/final | black visible/lost/final | reasons |
|---|---:|---:|---:|---|
| A1_mars_market_ep5 | False | 245/48/BOUND_VISIBLE | 221/38/BOUND_UNCERTAIN | white lost above 8: 48; white frame238-256 has near-continuous lost rows: 17; black visible below 285: 221; black final_state not visible: BOUND_UNCERTAIN; black frame190-220 visible below 12: 7; black frame300-340 visible below 8: 0 |

## Source Metrics

### A1_mars_market_ep5

| source | ok | mAP | Rank-1 | Rank-5 | Rank-10 | Rank-20 |
|---|---:|---:|---:|---:|---:|---:|
| aggregate | True | 65.81945647419627 | 82.16482543945312 | 92.74292755126953 | 95.57195281982422 | 97.66297912597656 |
| market1501 | True | 68.84633819629302 | 85.46666717529297 | 94.4000015258789 | 96.66666412353516 | 98.53333282470703 |
| mars | True | 73.8110536676784 | 82.53968048095703 | 88.8888931274414 | 96.82539367675781 | 96.82539367675781 |

