import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import shutil
import yaml
import random

random.seed(42)

BOX_SRC = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v2")
TRUNK_SRC = Path(r"D:\orchard_farmer_group1\raw\orchard_v2\trunk_v3")
DST = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def copy_tree(src_img_dir: Path, src_lbl_dir: Path, dst_img_dir: Path, dst_lbl_dir: Path, prefix=""):
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for img in src_img_dir.iterdir():
        if img.suffix.lower() not in IMG_EXTS:
            continue
        new_name = prefix + img.name
        shutil.copy2(img, dst_img_dir / new_name)

        src_label = src_lbl_dir / f"{img.stem}.txt"
        dst_label = dst_lbl_dir / f"{Path(new_name).stem}.txt"

        if src_label.exists():
            shutil.copy2(src_label, dst_label)
        else:
            dst_label.write_text("", encoding="utf-8")
        count += 1
    return count

def find_data_yaml(root: Path) -> Path:
    ys = list(root.rglob("data.yaml"))
    if not ys:
        raise FileNotFoundError("trunk_v3 没找到 data.yaml")
    return ys[0]

def load_person_index(yaml_path: Path) -> int:
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, dict):
        items = [(int(k), str(v)) for k, v in names.items()]
    else:
        items = list(enumerate([str(x) for x in names]))
    for idx, name in items:
        if name.strip().lower() == "person":
            return idx
    raise ValueError("trunk_v3 中没找到 person 类")

def trunk_split(root: Path, split: str):
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"缺少 {split}/images 或 {split}/labels")
    return img_dir, lbl_dir

def collect_trunk_train(person_idx: int):
    img_dir, lbl_dir = trunk_split(TRUNK_SRC, "train")

    positives = []
    negatives = []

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

        if person_lines:
            positives.append((img, person_lines))
        else:
            negatives.append((img, []))

    return positives, negatives

def write_samples(samples, dst_img_dir: Path, dst_lbl_dir: Path, prefix: str):
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img, lines in samples:
        new_name = prefix + img.name
        shutil.copy2(img, dst_img_dir / new_name)
        (dst_lbl_dir / f"{Path(new_name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

def main():
    # 1) 先把 v2 原样复制到 v3
    copied_train = copy_tree(
        BOX_SRC / "images" / "train",
        BOX_SRC / "labels" / "train",
        DST / "images" / "train",
        DST / "labels" / "train",
        prefix="box_"
    )
    copied_val = copy_tree(
        BOX_SRC / "images" / "val",
        BOX_SRC / "labels" / "val",
        DST / "images" / "val",
        DST / "labels" / "val",
        prefix="box_"
    )
    logger.info(f"copied box train={copied_train}, val={copied_val}")

    # 2) trunk_v3 只加到 train，不动 val
    yaml_path = find_data_yaml(TRUNK_SRC)
    person_idx = load_person_index(yaml_path)
    logger.info("trunk person_idx =", person_idx)

    positives, negatives = collect_trunk_train(person_idx)
    logger.info(f"trunk positives={len(positives)}, negatives={len(negatives)}")

    # 3) 保留全部 person-positive，再采样等量 negatives 抑制背景误检
    neg_keep = min(len(negatives), len(positives))
    sampled_negatives = random.sample(negatives, neg_keep) if neg_keep > 0 else []

    write_samples(
        positives,
        DST / "images" / "train",
        DST / "labels" / "train",
        prefix="trunk_pos_"
    )
    write_samples(
        sampled_negatives,
        DST / "images" / "train",
        DST / "labels" / "train",
        prefix="trunk_neg_"
    )

    logger.info(f"written trunk positives={len(positives)}")
    logger.info(f"written trunk negatives={len(sampled_negatives)}")
    logger.info("done.")

if __name__ == "__main__":
    main()