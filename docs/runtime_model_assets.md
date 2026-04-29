# Runtime Model Assets

Date: 2026-04-29

The following runtime-critical assets are tracked with Git LFS. They are included because the default local runtime configuration points to these exact paths.

| Role | Path | Size | SHA256 |
|---|---|---:|---|
| YOLO person detector | `runs/orchard_person_v7_clean_dedup_industrial_ft35_8963/weights/best.pt` | 40,530,284 bytes | `47FEE21C111DA17F3D7BDE20E2C22A8D9DF7ACE0F3B2CE013BD694C13BE7361B` |
| Default ReID checkpoint | `reid/outputs/mars_imageized_warmup/model/model.pth.tar-6` | 6,379,631 bytes | `71E89171D520A540E07355C2F12C122E2EA1207CBE24CE016A52645B23563223` |
| YOLO11n detect base | `yolo11n.pt` | 5,613,764 bytes | `0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1` |
| YOLO11n segmentation base | `yolo11n-seg.pt` | 6,182,636 bytes | `55ED65C56C91713D23E8402371C6C49A6FD84F257F7DCE452E8D70E41DCBE152` |

## Not Included

The repository intentionally does not track:

- public training datasets under `reid/external_data/`
- generated YOLO/ReID training outputs under `reid/outputs/`, except the default ReID checkpoint listed above
- runtime result videos/logs under `reid/runtime/results/`
- historical archives and cleanup bundles
- large raw videos

If Git LFS is not installed on a clone, install it before pulling model assets:

```powershell
git lfs install
git lfs pull
```

