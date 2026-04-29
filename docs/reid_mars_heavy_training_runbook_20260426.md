# ReID MARS-Heavy x0.25 Training Runbook - 2026-04-26

## What To Run

Run from `D:\orchard_farmer_group1` in PowerShell.

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_x025_20260426.ps1
```

Open a second PowerShell window to watch GPU usage:

```powershell
nvidia-smi -l 2
```

Watch the live training log:

```powershell
Get-Content D:\orchard_farmer_group1\reid\outputs\logs\mars_heavy512_market96_msmt96_osnet_x025_20260426_train.log -Wait -Tail 60
```

## If CUDA OOM Happens

Do not change learning rate, epochs, sampler, or data recipe first.

Run the batch64 fallback:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_mars_heavy_x025_20260426_batch64.ps1
```

## Prepared Data

Manifest:

`D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16`

Summary:

`D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16\combined_summary.json`

Dry-run report:

`D:\orchard_farmer_group1\reid\outputs\mars_heavy512_market96_msmt96_osnet_x025_20260426_dryrun_report.json`

Manifest integrity report:

`D:\orchard_farmer_group1\reid\data\external_warmup\mars_heavy512_market96_msmt96_val16\manifest_integrity_report.json`

Prepared dataset stats:

| Item | Value |
|---|---:|
| train rows | 290,359 |
| train IDs | 2,354 |
| val rows | 52,112 |
| val IDs | 2,833 |
| query rows | 2,833 |
| gallery rows used by torchreid | 38,782 |
| train cameras | 27 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

Integrity checks:

| Check | Result |
|---|---|
| train/val image path overlap | 0 |
| train/val original identity overlap | 0 for MARS, Market1501, MSMT17 |
| train/val numeric PID conflicts | 0 |
| within-split PID collisions | 0 |
| missing image files | 0 |

Per-source train stats:

| Source | Rows | IDs | Median per ID | Max per ID |
|---|---:|---:|---:|---:|
| MARS | 245,799 | 562 | 512 | 512 |
| Market1501 | 12,936 | 751 | 15 | 72 |
| MSMT17 mirror | 31,624 | 1,041 | 25 | 96 |

## Training Parameters

| Parameter | Value |
|---|---|
| model | `osnet_x0_25` |
| init checkpoint | `reid\outputs\mars_imageized_warmup\model\model.pth.tar-6` |
| input size | `256x128` |
| batch train | `96` |
| batch test | `384` |
| workers | `8` |
| engine | `triplet` |
| sampler | `RandomIdentitySampler` |
| num instances | `4` |
| optimizer | `adam` |
| lr | `0.00015` |
| weight decay | `0.0005` |
| scheduler | `multi_step` |
| stepsize | `25,40` |
| gamma | `0.1` |
| epochs | `50` |
| eval freq | `5` |

## Expected Runtime

Expected on RTX 4060 Laptop 8GB:

- batch96: about 6-10 hours.
- batch64 fallback: about 8-12 hours.

The exact time depends on GPU power limit, cooling, and validation speed.

## Restart Safety

The training scripts archive existing save dirs, reports, and logs before a new run. This prevents an interrupted run from mixing TensorBoard events or reports with the next run.

Before real training starts, the script now runs two hard gates:

- Manifest integrity gate: rejects image overlap, original identity overlap, PID collisions, missing files, and numeric PID conflicts.
- Torchreid dry-run gate: builds datamanager/model/checkpoint with the same batch and config before the long run.

If either gate fails, training does not start.

## Post-Training A/B Gate

After training finishes, do not edit `runtime_checkpoint_config.json`.

Run:

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\run_mars_heavy_candidate_ab_20260426.ps1
```

This script creates an A/B-only runtime config:

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.mars_heavy512_20260426_ab.json`

It runs the fixed white male and black female regressions and renders:

- `D:\orchard_farmer_group1\reid\runtime\results\ab_mars_heavy512_mp4_detector_test_20260426\mars_heavy512_mp4_detector_test_overlay.mp4`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\ab_mars_heavy512_a1dd599e6852fca89e0102959620048d_black_female_20260426\mars_heavy512_black_female_overlay.mp4`

Promotion is blocked unless both videos beat the current MARS reference-guard v3 results in manual key-frame review and runtime audits.

## Promotion Rule

Do not replace `runtime_checkpoint_config.json` after training.

After training, run A/B against:

- `D:\orchard_farmer_group1\reid\runtime\results\mp4_detector_test_reid_mars_reference_guard_v3`
- `D:\orchard_farmer_group1\reid\runtime\results\white_clothes_dataset_20260424\runtime_results\a1dd599e6852fca89e0102959620048d_mars_reference_guard_v3`

The new checkpoint can only become default if it improves both white male and black female results without new wrong-visible locks.
