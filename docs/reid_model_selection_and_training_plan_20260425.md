# ReID Model Selection And Training Plan

Date: 2026-04-25  
Project: `D:\orchard_farmer_group1`

## 1. Current Priority

The current priority is ReID model accuracy and robust person identity recognition. Orchard-specific domain is temporarily lower priority, but the runtime still needs person identity to survive occlusion, re-entry, pose changes, and confusing nearby people.

## 2. Existing Local Datasets

| Dataset | Local path | Status | Use |
|---|---|---|---|
| MARS | `D:\orchard_farmer_group1\reid\external_data\mars` | present and extracted | video-based person ReID baseline / warm-up |
| Market-1501 | `D:\orchard_farmer_group1\reid\external_data\market1501` | present and extracted | image-based person ReID sanity / warm-up |

Prepared CSVs:

- `D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized\train.csv`
- `D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized\val.csv`
- `D:\orchard_farmer_group1\reid\data\external_warmup\market1501\train.csv`
- `D:\orchard_farmer_group1\reid\data\external_warmup\market1501\val.csv`

## 3. Existing Local Checkpoints

| Checkpoint | Model | Path | Status |
|---|---|---|---|
| Default runtime | `osnet_x0_25` | `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6` | current default |
| MARS x0.5 full | `osnet_x0_5` | `D:\orchard_farmer_group1\reid\outputs\mars_x05_full\model\model.pth.tar-6` | trained, not default |
| Market warm-up | `osnet_x0_25` | `D:\orchard_farmer_group1\reid\outputs\market1501_warmup\model\model.pth.tar-10` | trained, not default |

## 4. No-Training Model Comparison

Command basis:

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\reid\runtime\evaluate_reid_phase_a_baselines.py --runtime-config <config> --max-pids 32 --gallery-per-pid 4
```

Reports:

- `D:\orchard_farmer_group1\docs\reid_phase_a_baseline_report_20260425.json`
- `D:\orchard_farmer_group1\docs\reid_phase_a_baseline_report_20260425_mars_x05.json`
- `D:\orchard_farmer_group1\docs\reid_phase_a_baseline_report_20260425_market1501_ckpt.json`

| Runtime config | Market sampled Rank-1 / mAP | MARS sampled Rank-1 / mAP | Orchard gap, test_video | Orchard gap, black-female video | Decision |
|---|---:|---:|---:|---:|---|
| MARS x0.25 default | `0.9063 / 0.8966` | `0.9545 / 0.9622` | `0.1399` | `0.1963` | Keep as default baseline for now |
| MARS x0.5 full | `0.8750 / 0.8710` | `0.9091 / 0.9514` | `0.1560` | `0.1869` | Not clearly better; needs runtime A/B before promotion |
| Market x0.25 | `0.8750 / 0.8437` | `0.6818 / 0.7535` | `0.1166` | `0.1494` | Worse cross-domain; do not promote |

Interpretation:

- Backend is not broken. Embedding dim is `512`, L2 norm is around `1.0`, and checkpoint loading reports no skipped/missing/unexpected keys.
- Default MARS x0.25 is still the safest runtime baseline.
- MARS x0.5 is not automatically better despite larger model size. It must beat default in runtime A/B before promotion.
- Market-only warm-up should not be used as default because cross-domain MARS sanity drops strongly.

## 5. Training Strategy If Accuracy Is The Top Priority

### Immediate training candidates

1. **MARS x0.5 / x1.0 stronger baseline**
   - Goal: stronger generic video ReID.
   - Risk: larger model may be slower and not always better in current runtime.
   - Status: x0.5 already trained; x1.0 not yet trained.

2. **Combined Market + MARS training**
   - Goal: better general person identity features than single dataset.
   - Required work: build combined manifest with non-overlapping remapped person IDs and camera/source fields.
   - Risk: domain mixture may need tuning; must validate against runtime videos.

3. **Add MSMT17 / PRW / AG-ReID.v2**
   - Goal: more diverse public ReID training.
   - Required work: download, license check, convert to common CSV, QA.
   - Risk: dataset size and licensing; not orchard-specific.

4. **Local orchard identity fine-tune**
   - Goal: target actual deployment failure modes.
   - Required work: human `person_id` labels from `orchard_reid_round1_20260425`.
   - Risk: cannot be automated reliably; wrong labels harm model.

## 6. What I Can Do Without Further Approval

- Prepare combined dataset manifests.
- Download public metadata / validate URLs.
- Build QA scripts.
- Run short dry-run or smoke train if explicitly bounded.
- Run runtime A/B with existing checkpoints.

## 7. What Needs Your Confirmation Before Running

Any real training run should be confirmed first because it consumes GPU time and may run for hours.

### Option A: Runtime A/B existing MARS x0.5

No new training. Recommended first.

```powershell
# Run the existing runtime cases with runtime_checkpoint_config.mars_x05.json,
# then compare against current default result dirs.
```

Expected cost: minutes per video.

### Option B: Train OSNet x1.0 on MARS

Purpose: test whether larger OSNet improves identity separation.

Estimated command shape:

```powershell
D:\orchard_farmer_group1\.venv_reid\Scripts\python.exe D:\orchard_farmer_group1\scripts\reid_train_osnet.py `
  --train-csv D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized\train.csv `
  --val-csv D:\orchard_farmer_group1\reid\data\external_warmup\mars_imageized\val.csv `
  --save-dir D:\orchard_farmer_group1\reid\outputs\mars_x10_full `
  --report-json D:\orchard_farmer_group1\reid\outputs\mars_x10_full_report.json `
  --model-name osnet_x1_0 `
  --batch-size-train 8 `
  --batch-size-test 16 `
  --workers 0 `
  --lr 0.0003 `
  --max-epoch 6 `
  --eval-freq 3 `
  --device cuda
```

Expected cost: potentially hours on RTX 4060 Laptop 8GB. Needs confirmation before execution.

### Option C: Build combined Market + MARS training set

Purpose: improve generic person identity recognition.

Required first step: generate `reid\data\external_warmup\market_mars_combined\train.csv` and `val.csv` with remapped non-overlapping IDs.

Expected cost: script preparation + later training. Needs confirmation before real training.

### Option D: Download and convert MSMT17 / PRW / AG-ReID.v2

Purpose: broader public ReID pretraining.

Constraint: license/download terms must be confirmed first. Needs confirmation before large downloads.

## 8. Recommendation

Do not immediately train blindly.

Recommended next action:

1. Run runtime A/B using existing `MARS x0.5` checkpoint on the two core videos.
2. If x0.5 does not beat default in real runtime, do not promote it.
3. If public-data-only accuracy remains the priority, prepare combined MARS + Market manifest, then request approval to train a bounded run.
4. In parallel, continue the local orchard identity labels, because public datasets will not fully solve deployment identity errors.

