# ReID Public3 Strong Training Plan

## Decision

Use only public ReID datasets for this run:

- MARS
- Market-1501
- MSMT17 mirror

Do not use local orchard annotation crops in this training run.

The current default runtime checkpoint remains:

`D:\orchard_farmer_group1\reid\runtime\runtime_checkpoint_config.json`

This training is a candidate experiment only. Do not promote it until runtime A/B beats the MARS x0.25 baseline on project videos.

## Hardware

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- VRAM: 8 GB
- Torch: 2.7.1+cu118
- CUDA available: true

## Prepared Manifest

Manifest:

`D:\orchard_farmer_group1\reid\data\external_warmup\market_mars_msmt17_balanced64_val8`

Summary:

- train rows: 78978
- val rows: 45862
- train IDs: 2354
- val IDs: 3874
- train max images per ID: 64
- val gallery max images per ID: 8

The validation set is capped to keep evaluation practical on this machine.

## Training Parameters

Model:

- `osnet_x0_25`
- initialized from `D:\orchard_farmer_group1\reid\outputs\mars_imageized_warmup\model\model.pth.tar-6`

Why initialize from MARS x0.25:

- It is the current best runtime baseline.
- It avoids throwing away the already good MARS pedestrian representation.
- Public3 training should broaden the embedding, not replace a working baseline from scratch.

Loss / engine:

- `ImageTripletEngine`
- `RandomIdentitySampler`
- `num_instances=4`
- `batch_size_train=64`

Why:

- The previous public training used softmax only and did not beat the baseline reliably.
- Triplet + identity sampler is more appropriate for ReID embedding separation.

Schedule:

- epochs: 30
- lr: 0.0003
- optimizer: Adam
- weight decay: 0.0005
- scheduler: multi-step
- steps: 15,25
- eval every 5 epochs

This is a stronger run than smoke training but still feasible on 8 GB VRAM.

## Copy-Paste Command

```powershell
powershell -ExecutionPolicy Bypass -File D:\orchard_farmer_group1\scripts\train_reid_public3_strong_osnet_x025.ps1
```

## Expected Outputs

- checkpoint dir: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_strong_20260425`
- train report: `D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_strong_20260425_report.json`
- log: `D:\orchard_farmer_group1\reid\outputs\logs\public3_market_mars_msmt17_osnet_x025_strong_20260425_train.log`

Expected final checkpoint if all epochs finish:

`D:\orchard_farmer_group1\reid\outputs\public3_market_mars_msmt17_osnet_x025_strong_20260425\model\model.pth.tar-30`

## If CUDA OOM Happens

Do not change the model first. Reduce batch size only:

- `--batch-size-train 64` -> `48`
- if still OOM: `32`

Keep:

- `--engine triplet`
- `--train-sampler RandomIdentitySampler`
- `--num-instances 4`

## After Training

Do not replace runtime default immediately.

Required next step:

1. Create a candidate runtime config pointing to `model.pth.tar-30`.
2. Run Phase A sanity on MARS/Market/MSMT17.
3. Run project runtime A/B on at least:
   - `C:\Users\ASUS\Desktop\test_video.mp4`
   - `D:\数据测试集\a1dd599e6852fca89e0102959620048d.mp4`
4. Promote only if video + metrics beat MARS x0.25.

Promotion rule:

- If `visible` improves but video identity is worse, reject.
- If `lost` decreases by binding to wrong person, reject.
- If only public benchmark improves but orchard runtime gets worse, reject.

