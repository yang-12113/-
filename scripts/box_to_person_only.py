import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import shutil
import yaml

SRC = Path(r"D:\orchard_farmer_group1\raw\orchard_v2\box_v2")
DST = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v2")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def find_data_yaml(root: Path) -> Path:
    files = list(root.rglob("data.yaml"))
    if not files:
        raise FileNotFoundError("没找到 data.yaml")
    return files[0]

def load_person_index(yaml_path: Path) -> int:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names")
    if names is None:
        raise ValueError("data.yaml 中没有 names")

    if isinstance(names, dict):
        items = [(int(k), str(v)) for k, v in names.items()]
    else:
        items = list(enumerate([str(x) for x in names]))

    for idx, name in items:
        if name.strip().lower() == "person":
            return idx
    raise ValueError("没有找到 person 类")

def resolve_split_dirs(root: Path):
    split_candidates = []
    for split_name in ["train", "valid", "val", "test"]:
        img_dir = root / split_name / "images"
        lbl_dir = root / split_name / "labels"
        if img_dir.exists() and lbl_dir.exists():
            split_candidates.append((split_name, img_dir, lbl_dir))
    return split_candidates

def dst_split_name(src_split: str):
    if src_split == "train":
        return "train"
    if src_split in ("valid", "val"):
        return "val"
    return None

def convert_split(src_split: str, img_dir: Path, lbl_dir: Path, person_idx: int):
    out_split = dst_split_name(src_split)
    if out_split is None:
        logger.info(f"skip split: {src_split}")
        return

    out_img = DST / "images" / out_split
    out_lbl = DST / "labels" / out_split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    copied = 0
    with_person = 0

    for img in img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXTS:
            continue

        label_path = lbl_dir / f"{img.stem}.txt"
        person_lines = []

        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    _ = [float(x) for x in parts[1:]]
                except Exception:
                    continue

                if cls == person_idx:
                    person_lines.append("0 " + " ".join(parts[1:]))

        shutil.copy2(img, out_img / img.name)
        (out_lbl / f"{img.stem}.txt").write_text("\n".join(person_lines), encoding="utf-8")

        copied += 1
        if person_lines:
            with_person += 1

    logger.info(f"{src_split} -> {out_split}: copied={copied}, with_person={with_person}")

if __name__ == "__main__":
    yaml_path = find_data_yaml(SRC)
    logger.info("data.yaml =", yaml_path)

    person_idx = load_person_index(yaml_path)
    logger.info("person_idx =", person_idx)

    splits = resolve_split_dirs(SRC)
    if not splits:
        raise FileNotFoundError("没有找到 train/valid/val/test + images/labels 结构")

    for src_split, img_dir, lbl_dir in splits:
        convert_split(src_split, img_dir, lbl_dir, person_idx)
