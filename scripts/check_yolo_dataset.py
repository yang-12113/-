import logging

logger = logging.getLogger(__name__)
from pathlib import Path

ROOT = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v4_hard")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def check_split(split: str):
    img_dir = ROOT / "images" / split
    lbl_dir = ROOT / "labels" / split

    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    lbls = sorted([p for p in lbl_dir.iterdir() if p.suffix.lower() == ".txt"])

    img_stems = {p.stem for p in imgs}
    lbl_stems = {p.stem for p in lbls}

    only_img = sorted(img_stems - lbl_stems)
    only_lbl = sorted(lbl_stems - img_stems)

    logger.info(f"\n=== {split} ===")
    logger.info(f"images: {len(imgs)}")
    logger.info(f"labels: {len(lbls)}")
    logger.info(f"images without labels: {len(only_img)}")
    logger.info(f"labels without images: {len(only_lbl)}")

    bad_lines = []
    bad_class = []
    bad_range = []

    for lb in lbls:
        for i, line in enumerate(lb.read_text(encoding='utf-8').splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                bad_lines.append((lb.name, i, line))
                continue
            try:
                cls = int(float(parts[0]))
                x, y, w, h = map(float, parts[1:])
            except Exception:
                bad_lines.append((lb.name, i, line))
                continue

            if cls != 0:
                bad_class.append((lb.name, i, cls))
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                bad_range.append((lb.name, i, (x, y, w, h)))

    logger.info(f"bad format lines: {len(bad_lines)}")
    logger.info(f"bad class lines : {len(bad_class)}")
    logger.info(f"bad range lines : {len(bad_range)}")

if __name__ == "__main__":
    check_split("train")
    check_split("val")




