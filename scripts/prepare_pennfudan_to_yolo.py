import logging

logger = logging.getLogger(__name__)
from pathlib import Path
from PIL import Image
import random
import shutil

SEED = 42
VAL_RATIO = 0.2

SRC_ROOT = Path(r"D:\orchard_farmer_group1\downloads\penn_fudan\extract\PennFudanPed")
IMG_DIR = SRC_ROOT / "PNGImages"
MASK_DIR = SRC_ROOT / "PedMasks"

DST_ROOT = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v1")
TRAIN_IMG = DST_ROOT / "images" / "train"
VAL_IMG   = DST_ROOT / "images" / "val"
TRAIN_LBL = DST_ROOT / "labels" / "train"
VAL_LBL   = DST_ROOT / "labels" / "val"

for p in [TRAIN_IMG, VAL_IMG, TRAIN_LBL, VAL_LBL]:
    p.mkdir(parents=True, exist_ok=True)

for folder in [TRAIN_IMG, VAL_IMG, TRAIN_LBL, VAL_LBL]:
    for f in folder.glob("*"):
        if f.is_file():
            f.unlink()

img_files = sorted(IMG_DIR.glob("*.png"))
rng = random.Random(SEED)
rng.shuffle(img_files)

val_count = max(10, round(len(img_files) * VAL_RATIO))
val_set = set(img_files[:val_count])

def mask_to_yolo_lines(mask_path):
    mask = Image.open(mask_path).convert("L")
    w, h = mask.size
    pixels = mask.load()

    ids = set()
    for y in range(h):
        for x in range(w):
            v = pixels[x, y]
            if v != 0:
                ids.add(v)

    lines = []
    for obj_id in sorted(ids):
        xs, ys = [], []
        for y in range(h):
            for x in range(w):
                if pixels[x, y] == obj_id:
                    xs.append(x)
                    ys.append(y)
        if not xs or not ys:
            continue

        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        bw = x_max - x_min + 1
        bh = y_max - y_min + 1
        cx = x_min + bw / 2
        cy = y_min + bh / 2

        cx /= w
        cy /= h
        bw /= w
        bh /= h

        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines

for img_path in sorted(img_files):
    stem = img_path.stem
    mask_path = MASK_DIR / f"{stem}_mask.png"
    if not mask_path.exists():
        logger.info(f"[WARN] mask not found for {img_path.name}")
        continue

    yolo_lines = mask_to_yolo_lines(mask_path)

    if img_path in val_set:
        dst_img = VAL_IMG / img_path.name
        dst_lbl = VAL_LBL / f"{stem}.txt"
    else:
        dst_img = TRAIN_IMG / img_path.name
        dst_lbl = TRAIN_LBL / f"{stem}.txt"

    shutil.copy2(img_path, dst_img)
    dst_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")

print("DONE")
print("train images:", len(list(TRAIN_IMG.glob('*.png'))))
print("val images:", len(list(VAL_IMG.glob('*.png'))))
print("train labels:", len(list(TRAIN_LBL.glob('*.txt'))))
print("val labels:", len(list(VAL_LBL.glob('*.txt'))))
