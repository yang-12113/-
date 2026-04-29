from pathlib import Path
import shutil
from ultralytics import YOLO

ROOT = Path(r"D:\orchard_farmer_group1")
SRC = ROOT / "raw" / "orchard_mining" / "frames_all"
DST = ROOT / "raw" / "orchard_mining" / "buckets"

MODEL_PATH = ROOT / "runs" / "orchard_person_v5_focus_ft_from_box_e20_896" / "weights" / "best.pt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for name in ["edge", "close", "crowd", "tiny", "empty", "normal"]:
    (DST / name).mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))
summary = {k: 0 for k in ["edge", "close", "crowd", "tiny", "empty", "normal"]}

for img in SRC.iterdir():
    if img.suffix.lower() not in IMG_EXTS:
        continue

    result = model.predict(
        source=str(img),
        imgsz=896,
        conf=0.15,
        iou=0.60,
        verbose=False,
        device=0
    )[0]

    boxes = []
    if result.boxes is not None and len(result.boxes) > 0:
        xywhn = result.boxes.xywhn.cpu().numpy()
        for x, y, w, h in xywhn:
            boxes.append((float(x), float(y), float(w), float(h)))

    if len(boxes) == 0:
        bucket = "empty"
    else:
        crowd = len(boxes) >= 2
        edge = any((x - w/2 <= 0.05 or x + w/2 >= 0.95 or y - h/2 <= 0.05 or y + h/2 >= 0.95) for x, y, w, h in boxes)
        close = any((w*h >= 0.18 or w >= 0.45 or h >= 0.75) for x, y, w, h in boxes)
        tiny = any((w*h <= 0.02) for x, y, w, h in boxes)

        if crowd:
            bucket = "crowd"
        elif close:
            bucket = "close"
        elif edge:
            bucket = "edge"
        elif tiny:
            bucket = "tiny"
        else:
            bucket = "normal"

    shutil.copy2(img, DST / bucket / img.name)
    summary[bucket] += 1

print(summary)
