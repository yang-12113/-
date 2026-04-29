# YOLO + ReID Integration Guide

## 1. 整体数据流

```text
frame
-> DetectorAdapter.infer(frame)
-> ReIDAdapter.extract(frame, bbox)
-> TrackerWrapper.update(...)
-> TargetManager.update(...)
-> target_state
-> 车端
```

车端只看 `target_state`，不看 YOLO、ReID、ByteTrack、BoT-SORT 的内部对象。

## 2. DetectorAdapter 输出格式

YOLO 组实现 `tracking/detector_adapter.py` 中的接口：

```python
class DetectorAdapter:
    def infer(self, frame) -> list[dict]:
        raise NotImplementedError
```

`infer(frame)` 输入是 OpenCV BGR 原图，输出必须是：

```python
[
    {
        "bbox": [x1, y1, x2, y2],
        "score": 0.92,
        "class_id": 0,
        "class_name": "person",
    }
]
```

要求：

- `bbox` 是像素坐标 `xyxy`。
- 不允许 normalized bbox。
- 不允许 `xywh`。
- `score` 必须在 `[0, 1]`。
- `class_id` 必须匹配 `configs/tracking.yaml` 中的 `detector.person_class_ids`。
- tracking 只保留人/果农目标。

校验逻辑在 `validate_detections(...)` 中。如果 bbox 或 score 错误会报错；如果 class_id 不匹配会日志提示并过滤。

## 3. ReIDAdapter 输出格式

ReID 组实现 `tracking/reid_adapter.py` 中的接口：

```python
class ReIDAdapter:
    def extract(self, frame, bbox) -> np.ndarray:
        raise NotImplementedError
```

输入：

- `frame`: OpenCV BGR 原图
- `bbox`: `[x1, y1, x2, y2]` 像素坐标

输出：

- `embedding: np.ndarray`
- shape = `[D]`
- 必须 L2 normalize

`input_size`、`embedding_dim`、`similarity_threshold` 从 `configs/tracking.yaml` 的 `reid` 段读取。

## 4. Tracker 输入输出格式

`TrackerWrapper.update(frame, detections, embeddings, timestamp)` 输入：

- `frame`: 当前 BGR 图像
- `detections`: `Detection` 列表，由 `validate_detections` 生成
- `embeddings`: `{detection_index: np.ndarray}`，ReID 未启用时为空

输出统一为：

```python
[
    {
        "track_id": 1,
        "bbox": [x1, y1, x2, y2],
        "score": 0.91,
        "state": "tracked",
        "embedding": embedding_or_none,
        "source": "bytetrack",
    }
]
```

`tracker_type` 从配置读取：

```yaml
tracker_type: bytetrack
```

可切换为：

```yaml
tracker_type: botsort
```

YOLO + ReID 组不要直接修改 ByteTrack 或 BoT-SORT 主逻辑。

## 5. target_state 输出格式

固定格式：

```json
{
  "timestamp": 1713950000.123,
  "frame_id": 128,
  "valid": true,
  "target_id": 3,
  "bbox": [320, 180, 430, 520],
  "center": [375, 350],
  "area": 37400,
  "confidence": 0.91,
  "state": "tracking",
  "lost_frames": 0,
  "source": "bytetrack",
  "reid_score": 0.82
}
```

`state` 只允许：

- `tracking`
- `occluded`
- `lost`
- `extrapolated`
- `reidentified`

`source` 只允许：

- `bytetrack`
- `botsort`

## 6. YOLO 组如何接入

建议新增文件，例如 `my_yolo_adapter.py`，实现：

```python
from tracking.detector_adapter import DetectorAdapter


class MyYOLODetector(DetectorAdapter):
    def __init__(self, config):
        self.weight_path = config["weight_path"]
        self.person_class_ids = config["person_class_ids"]
        self.conf_threshold = config["conf_threshold"]

    def infer(self, frame):
        # 1. BGR/RGB 转换按模型需要处理
        # 2. YOLO forward
        # 3. NMS
        # 4. 转成 pixel xyxy detections
        return [
            {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "score": float(score),
                "class_id": int(class_id),
                "class_name": "person",
            }
        ]
```

然后修改配置：

```yaml
detector:
  type: custom
  adapter_class: my_yolo_adapter:MyYOLODetector
  weight_path: path/to/yolo.weights
  person_class_ids: [0]
  conf_threshold: 0.3
```

YOLO 输出如果是 normalized 或 `xywh`，必须在 adapter 内转成像素 `xyxy`。

## 7. ReID 组如何接入

建议新增文件，例如 `my_reid_adapter.py`，实现：

```python
import numpy as np
from tracking.reid_adapter import ReIDAdapter, validate_embedding


class MyReID(ReIDAdapter):
    def __init__(self, config):
        super().__init__(
            input_size=config["input_size"],
            embedding_dim=config["embedding_dim"],
            similarity_threshold=config["similarity_threshold"],
        )
        self.weight_path = config["weight_path"]

    def extract(self, frame, bbox):
        # 1. 从 BGR frame 中按 bbox crop
        # 2. resize 到 self.input_size
        # 3. 做模型需要的 normalize
        # 4. forward 得到 embedding
        # 5. squeeze 成 [D]
        # 6. L2 normalize
        embedding = np.asarray(...)
        embedding = embedding / np.linalg.norm(embedding)
        return validate_embedding(embedding, expected_dim=self.embedding_dim)
```

然后修改配置：

```yaml
reid:
  enabled: true
  type: custom
  adapter_class: my_reid_adapter:MyReID
  weight_path: path/to/reid.weights
  input_size: [256, 128]
  embedding_dim: 512
  similarity_threshold: 0.6
```

## 8. 常见错误排查

### bbox 是 xywh，不是 xyxy

现象：目标框位置跳动、面积异常、直接报 `x2>x1` 错误。

处理：在 YOLO adapter 内把 `[cx, cy, w, h]` 或 `[x, y, w, h]` 转成 `[x1, y1, x2, y2]`。

### bbox 是 normalized 坐标

现象：报 `bbox appears normalized`。

处理：乘以图像宽高，转成像素坐标。

### class_id 不匹配

现象：detector 有输出，但 tracking 没有目标。

处理：检查 `detector.person_class_ids` 是否和 YOLO 的 person/farmer 类别 id 一致。

### score 阈值过低

现象：误检进入 tracker，指定目标容易跳。

处理：提高 `detector.conf_threshold`，先用 `0.3` 到 `0.5` 联调。

### ReID embedding 没有 L2 normalize

现象：日志提示 embedding 未归一化，重识别阈值不稳定。

处理：ReID adapter 返回前执行 L2 normalize。

### ReID embedding 维度不一致

现象：报 `embedding_dim mismatch`。

处理：确保每次返回同一维度，并和 `reid.embedding_dim` 一致。

### frame 的 RGB/BGR 不一致

现象：YOLO/ReID 单独测试正常，接进来效果差。

处理：本包传入的是 OpenCV BGR。模型需要 RGB 时在 adapter 内转换。

### detector 输出空结果

现象：`target_state.valid=false` 或持续 `lost`。

处理：打印 YOLO adapter 的原始输出，检查阈值、类别过滤、输入尺寸。

### target_state valid 一直为 false

排查顺序：

1. `DetectorAdapter.infer(frame)` 是否有输出。
2. `class_id` 是否被过滤。
3. `bbox` 是否 pixel xyxy。
4. ByteTrack/BoT-SORT 是否初始化成功。
5. `target.selection_mode` 是否能选中目标。
