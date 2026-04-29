# Tracking Handoff To YOLO + ReID

这是第 2 组交付给 YOLO + ReID 组的 tracking 对接包。它把电脑端已跑通的 tracking 主线整理成稳定接口，让 YOLO + ReID 组只需要接入 detector 和 ReID adapter。

## 分工边界

第 2 组负责：

- ByteTrack 主线
- BoT-SORT 对照
- ReID 接口预留
- 遮挡状态机
- 离画后短时外推
- 重入重关联
- 输出给车端的 `target_state`

YOLO + ReID 组负责：

- 实现 `DetectorAdapter`
- 实现 `ReIDAdapter`
- 把自己的 YOLO 输出转换为本包要求的 detection 格式
- 在 ReID adapter 内完成 crop、resize、normalize、forward、L2 normalize

第 2 组不负责 YOLO 训练、ReID 训练、detector 重新训练、激光避障、安全停车逻辑。

## 先看哪些文件

建议阅读顺序：

1. `docs/yolo_reid_integration.md`
2. `configs/tracking.yaml`
3. `tracking/detector_adapter.py`
4. `tracking/reid_adapter.py`
5. `run_tracking.py`

## 运行 Mock Demo

在本目录下运行：

```bash
python run_tracking.py --config configs/tracking.yaml --source examples/demo.mp4
```

如果 `examples/demo.mp4` 不存在，脚本会自动使用 synthetic mock frames。摄像头运行：

```bash
python run_tracking.py --config configs/tracking.yaml --source 0
```

## YOLO + ReID 组只需要实现

- `DetectorAdapter`
- `ReIDAdapter`

请不要直接修改：

- ByteTrack 主逻辑
- BoT-SORT 主逻辑
- `TargetManager`
- `target_state` 输出格式

## 替换 DetectorAdapter

新增自己的 detector adapter，例如 `my_yolo_adapter.py`：

```python
from tracking.detector_adapter import DetectorAdapter


class MyYOLODetector(DetectorAdapter):
    def __init__(self, config):
        self.weight_path = config["weight_path"]

    def infer(self, frame):
        return [
            {
                "bbox": [100, 120, 260, 520],
                "score": 0.92,
                "class_id": 0,
                "class_name": "person",
            }
        ]
```

修改 `configs/tracking.yaml`：

```yaml
detector:
  type: custom
  adapter_class: my_yolo_adapter:MyYOLODetector
  weight_path: path/to/yolo.weights
  person_class_ids: [0]
  conf_threshold: 0.3
```

## 替换 ReIDAdapter

新增自己的 ReID adapter，例如 `my_reid_adapter.py`：

```python
from tracking.reid_adapter import ReIDAdapter, validate_embedding


class MyReID(ReIDAdapter):
    def __init__(self, config):
        super().__init__(
            input_size=config["input_size"],
            embedding_dim=config["embedding_dim"],
            similarity_threshold=config["similarity_threshold"],
        )

    def extract(self, frame, bbox):
        embedding = ...  # crop, resize, normalize, forward, L2 normalize
        return validate_embedding(embedding, expected_dim=self.embedding_dim)
```

修改 `configs/tracking.yaml`：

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

## 查看 target_state

逐帧输出默认写入：

```text
outputs/target_state.jsonl
```

样例见：

```text
examples/sample_target_state.json
```

车端只依赖 `target_state`，不依赖 YOLO、ReID、ByteTrack、BoT-SORT 的内部结构。
