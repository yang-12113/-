# Obstacle Public Dataset Acquisition Report

Date: 2026-04-29 15:04:08

## Status

- RoadAnomaly21/RoadObstacle21: downloaded and audited.
- FSOCO segmentation: downloaded, extracted, and audited.
- RUGD/RELLIS-3D: cataloged as large follow-up datasets; not downloaded yet to avoid pulling 5GB+ before cone/anomaly data is validated.

## Local Paths

- Dataset root: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets`
- RoadAnomaly/RoadObstacle: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets\road_anomaly_obstacle_21\kumuji__roadanomaly21_roadobstacle21`
- FSOCO zip: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets\fsoco_segmentation\fsoco_segmentation_train.zip`
- FSOCO extracted root: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets\fsoco_segmentation\extracted`
- FSOCO contact sheet: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets\fsoco_segmentation\fsoco_contact_sheet.jpg`
- Contact sheet: `D:\orchard_farmer_group1\reid\external_data\obstacle_datasets\road_anomaly_obstacle_21\road_obstacle_contact_sheet.jpg`

## RoadAnomaly21 / RoadObstacle21 Audit

```json
{
  "road_anomaly_images": 110,
  "road_anomaly_masks": 10,
  "road_obstacle_images": 442,
  "road_obstacle_masks": 30,
  "road_anomaly_mask_values": {
    "0": 10,
    "1": 10,
    "255": 10
  },
  "road_obstacle_mask_values": {
    "0": 30,
    "1": 30,
    "255": 30
  },
  "contact_sheet": "D:\\orchard_farmer_group1\\reid\\external_data\\obstacle_datasets\\road_anomaly_obstacle_21\\road_obstacle_contact_sheet.jpg"
}
```

Usefulness:

- Strong for road obstacle/anomaly segmentation and false positive control.
- Contains cone examples and many small obstacle categories such as cartons, stumps, logs, buckets, bags, bottles, helmets, water cans.
- Not orchard-specific, so it should be mixed with your own car-camera frames before deployment.

## FSOCO Segmentation Download

```json
{
  "zip_path": "D:\\orchard_farmer_group1\\reid\\external_data\\obstacle_datasets\\fsoco_segmentation\\fsoco_segmentation_train.zip",
  "downloaded_bytes": 4058965726,
  "expected_bytes": 4058965726,
  "percent": 100.0,
  "download_log": "D:\\orchard_farmer_group1\\reid\\external_data\\obstacle_datasets\\fsoco_segmentation\\fsoco_curl_stderr.log",
  "extracted_root": "D:\\orchard_farmer_group1\\reid\\external_data\\obstacle_datasets\\fsoco_segmentation\\extracted",
  "contact_sheet": "D:\\orchard_farmer_group1\\reid\\external_data\\obstacle_datasets\\fsoco_segmentation\\fsoco_contact_sheet.jpg",
  "counts": {
    "available": true,
    "teams": 30,
    "images": 1517,
    "annotations": 1517,
    "class_counts": {
      "seg_blue_cone": 10383,
      "seg_yellow_cone": 9706,
      "seg_orange_cone": 2633,
      "seg_large_orange_cone": 665,
      "seg_unknown_cone": 564
    },
    "shape_counts": {
      "bitmap": 23951
    },
    "tag_counts": {
      "sticker_band_removed": 2469,
      "truncated": 2288,
      "knocked_over": 154,
      "fixed_issue": 33
    }
  }
}
```

Usefulness:

- Strongest public match for cone segmentation.
- Expected to help with the cone case that COCO `yolo11n-seg.pt` currently misclassifies.
- Contains bitmap masks for blue/yellow/orange/large/unknown cones. For this project we should collapse them to a binary `obstacle` class first.

## Selected External Sources

- RoadAnomaly21/RoadObstacle21 HF mirror: https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21
- SegmentMeIfYouCan benchmark: https://segmentmeifyoucan.com/
- FSOCO dataset: http://fsoco.cs.uni-freiburg.de/
- RUGD dataset: https://rugd.vision/
- RELLIS-3D dataset: https://www.unmannedlab.org/research/RELLIS-3D

## Recommendation

Do not train only on public data. Use public data for pretraining and negative/background coverage, then add your own car-camera obstacle recordings:

1. Real cone/box/tool/branch obstacles from the car camera.
2. Ground reflection, shadows, wet ground, and no-obstacle negatives.
3. Orchard-specific surfaces and lighting.

The first useful model should be a lightweight `obstacle` binary segmentation/detection model, still running as sidecar shadow-only.
