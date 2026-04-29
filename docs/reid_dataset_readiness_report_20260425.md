# ReID Dataset Readiness Report

Generated: 2026-04-25 11:52:08

## 1. Local MARS Status

- Path: `D:\orchard_farmer_group1\reid\external_data\mars`
- Exists: `True`
- Zip files: `3`
- `bbox_train`: exists=`True`, images=`509914`, identity_count_estimate=`625`, min/max images per identity=`37/22641`
- `bbox_test`: exists=`True`, images=`681089`, identity_count_estimate=`635`, min/max images per identity=`29/23380`

Conclusion: MARS is usable as an external warm-up/general pedestrian ReID baseline. It is not orchard-specific and cannot close the orchard identity fine-tune gap by itself.

## 2. Public Dataset Suitability

| Dataset | Identity labels | Orchard fit | Recommended use | Risk | Source |
|---|---:|---|---|---|---|
| MARS | True | medium | runtime warm-up / general pedestrian ReID baseline | urban surveillance domain; not orchard clothing/occlusion distribution | https://github.com/liangzheng06/MARS-evaluation |
| Market1501 | True | low-medium | benchmark comparison, not orchard-specific fine-tune target | campus multi-camera domain; images not video tracklets | https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html |
| MSMT17 | True | medium | strong cross-scene pretraining candidate | still not agriculture; larger training cost | https://arxiv.org/abs/1711.08565 |
| Occluded-DukeMTMC | True | medium | occlusion robustness comparison | DukeMTMC derivatives may have licensing/ethics constraints | https://github.com/lightas/Occluded-DukeMTMC-Dataset |
| AG-ReID / AG-ReID.v2 | True | medium for viewpoint variation | only if accessible and terms allow; useful for viewpoint domain gap | aerial-ground viewpoint differs from robot ground camera | https://arxiv.org/abs/2303.08597 |
| LUPerson / Person30K | varies/noisy or pretraining labels | medium for generalization | pretraining/model selection, not orchard identity ground truth | large data and license constraints; not a substitute for orchard target labels | https://arxiv.org/abs/2012.03753 |
| Generic agriculture/orchard person detection datasets | False | high for detector, low for ReID unless identities are annotated | detector training or crop-domain adaptation only | must not be treated as ReID identity labels | search required per dataset |

## 3. Orchard Fine-tune Gate

Fine-tuning is recommended only after true orchard identity labels exist. Do not use detection crops, image stems, or same-frame grouping as identity labels.

Minimum orchard ReID label requirements:

- Each `person_id` must represent one real person verified by human review.
- Each train identity should span at least two frames/segments; validation identities must span enough sources to test re-entry.
- Same-frame multiple people must never share one identity unless manually confirmed impossible in this project context.
- Store `source_video`, `frame_index`, `bbox_xyxy`, `person_id`, `segment_id`, and reviewer provenance.

Recommended training route after user approval:

1. Build reviewed orchard identity manifest from `D:\数据测试集` and existing orchard videos.
2. Run dataset QA: single-source pid rejection, same-frame collision checks, crop audit, train/val identity split.
3. Fine-tune OSNet from current MARS warm-up checkpoint.
4. Promote checkpoint only if it beats MARS x0.25 on case regression and cross-video invariant audit.

## 4. Local Orchard Asset Warning

Presence of crop manifests is not proof of true identity labels; QA must verify each pid spans real identity across frames/segments.

- Candidate ReID manifests found: `4`
- `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv` (119853 bytes)
- `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.jsonl` (164320 bytes)
- `D:\orchard_farmer_group1\reid\data\manifests\reid_manifest_stats.json` (351 bytes)
- `D:\orchard_farmer_group1\reid\outputs\orchard_reid_audit.json` (1017 bytes)
