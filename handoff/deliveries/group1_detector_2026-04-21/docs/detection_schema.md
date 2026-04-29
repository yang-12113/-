# detection schema

## top-level fields
- frame_index
- timestamp
- image_size
- detections

## detections fields
- bbox_xyxy
- score
- class_name
- class_id

## rules
- 仅保留 person 检测
- class_name 固定为 person
- class_id 固定为 0
- bbox 使用原图坐标系 xyxy
- 空检测输出空数组 []
- 本文档只覆盖 detector，不包含 tracking / identity / target_state
