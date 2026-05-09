from pathlib import Path
import shutil
import random
import yaml

random.seed(42)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CROWD = Path(r"D:\orchard_farmer_group1\raw\dense_people\crowdhuman_rf")
WIDER = Path(r"D:\orchard_farmer_group1\raw\dense_people\widerperson_rf")
ORCHARD_V3 = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v3_mixed")

DENSE_DST = Path(r"D:\orchard_farmer_group1\datasets\dense_person_pretrain")
V4_DST = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v4_hard")

def reset_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)

def write_yaml(dst_root: Path):
    text = """path: D:/orchard_farmer_group1/datasets/{name}
train: images/train
val: images/val

names:
  0: person
"""
    (DENSE_DST / "data.yaml").write_text(
        text.format(name="dense_person_pretrain"),
        encoding="utf-8"
    )
    (V4_DST / "data.yaml").write_text(
        text.format(name="orchard_person_v4_hard"),
        encoding="utf-8"
    )

def read_names(yaml_path: Path):
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data["names"]
    if isinstance(names, dict):
        return {int(k): str(v).strip().lower() for k, v in names.items()}
    return {i: str(v).strip().lower() for i, v in enumerate(names)}

def person_like_indices(name_map: dict):
    person_words = {
        "person", "pedestrian", "partially-visible", "partially visible",
        "human", "people", "worker", "calisan", "man", "woman", "adult", "child"
    }
    keep = []
    for idx, name in name_map.items():
        n = name.strip().lower()
        if any(word in n for word in person_words):
            keep.append(idx)
    if not keep and len(name_map) == 1:
        keep = list(name_map.keys())
    return keep

def load_keep_ids(root: Path):
    yaml_path = next(root.rglob("data.yaml"))
    name_map = read_names(yaml_path)
    keep_ids = set(person_like_indices(name_map))
    if not keep_ids:
        raise ValueError(f"{root} 没找到 person-like classes: {name_map}")
    print(f"[{root.name}] names={name_map}, keep_ids={sorted(keep_ids)}")
    return keep_ids

def gather_samples(img_dir: Path, lbl_dir: Path, keep_ids: set):
    samples = []
    for img in sorted(img_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
            continue
        src_label = lbl_dir / f"{img.stem}.txt"
        lines_out = []
        if src_label.exists():
            for line in src_label.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                try:
                    cls = int(float(parts[0]))
                    _ = [float(x) for x in parts[1:]]
                except Exception:
                    continue
                if cls in keep_ids:
                    lines_out.append("0 " + " ".join(parts[1:]))
        samples.append((img, lines_out))
    return samples

def write_samples(samples, dst_root: Path, split_name: str, prefix: str):
    out_img = dst_root / "images" / split_name
    out_lbl = dst_root / "labels" / split_name
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    copied = 0
    with_person = 0
    for img, lines_out in samples:
        new_name = prefix + img.name
        shutil.copy2(img, out_img / new_name)
        (out_lbl / f"{Path(new_name).stem}.txt").write_text("\n".join(lines_out), encoding="utf-8")
        copied += 1
        if lines_out:
            with_person += 1
    return copied, with_person

def build_crowdhuman(dst_root: Path, train_cap=1500, val_cap=300, val_ratio=0.1):
    keep_ids = load_keep_ids(CROWD)

    train_img = CROWD / "train" / "images"
    train_lbl = CROWD / "train" / "labels"
    if not train_img.exists() or not train_lbl.exists():
        raise FileNotFoundError("crowdhuman_rf 缺少 train/images 或 train/labels")

    samples = gather_samples(train_img, train_lbl, keep_ids)
    if len(samples) > train_cap:
        samples = random.sample(samples, train_cap)

    val_n = max(1, int(len(samples) * val_ratio))
    val_n = min(val_n, val_cap)
    val_samples = random.sample(samples, val_n)
    val_names = {x[0].name for x in val_samples}
    train_samples = [x for x in samples if x[0].name not in val_names]

    c1, p1 = write_samples(train_samples, dst_root, "train", "crowd_")
    c2, p2 = write_samples(val_samples, dst_root, "val", "crowd_")

    print(f"crowdhuman_rf train: copied={c1}, with_person={p1}")
    print(f"crowdhuman_rf val  : copied={c2}, with_person={p2}")

def build_widerperson(dst_root: Path, train_cap=1500, val_cap=300):
    keep_ids = load_keep_ids(WIDER)

    train_img = WIDER / "train" / "images"
    train_lbl = WIDER / "train" / "labels"
    val_img = WIDER / "valid" / "images"
    val_lbl = WIDER / "valid" / "labels"

    if not train_img.exists() or not train_lbl.exists():
        raise FileNotFoundError("widerperson_rf 缺少 train/images 或 train/labels")
    if not val_img.exists() or not val_lbl.exists():
        raise FileNotFoundError("widerperson_rf 缺少 valid/images 或 valid/labels")

    train_samples = gather_samples(train_img, train_lbl, keep_ids)
    val_samples = gather_samples(val_img, val_lbl, keep_ids)

    if len(train_samples) > train_cap:
        train_samples = random.sample(train_samples, train_cap)
    if len(val_samples) > val_cap:
        val_samples = random.sample(val_samples, val_cap)

    c1, p1 = write_samples(train_samples, dst_root, "train", "wider_")
    c2, p2 = write_samples(val_samples, dst_root, "val", "wider_")

    print(f"widerperson_rf train: copied={c1}, with_person={p1}")
    print(f"widerperson_rf val  : copied={c2}, with_person={p2}")

def copy_tree(src_root: Path, dst_root: Path, prefix=""):
    for split in ["train", "val"]:
        src_img = src_root / "images" / split
        src_lbl = src_root / "labels" / split
        dst_img = dst_root / "images" / split
        dst_lbl = dst_root / "labels" / split
        dst_img.mkdir(parents=True, exist_ok=True)
        dst_lbl.mkdir(parents=True, exist_ok=True)

        for img in src_img.iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue
            new_name = prefix + img.name
            shutil.copy2(img, dst_img / new_name)

            src_label = src_lbl / f"{img.stem}.txt"
            dst_label = dst_lbl / f"{Path(new_name).stem}.txt"
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
            else:
                dst_label.write_text("", encoding="utf-8")

def sample_dense_into_v4(dense_root: Path, v4_root: Path, add_train=1200):
    dense_imgs = sorted([p for p in (dense_root / "images" / "train").iterdir() if p.suffix.lower() in IMG_EXTS])
    if len(dense_imgs) > add_train:
        dense_imgs = random.sample(dense_imgs, add_train)

    dst_img = v4_root / "images" / "train"
    dst_lbl = v4_root / "labels" / "train"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    copied = 0
    for img in dense_imgs:
        new_name = "dense_" + img.name
        shutil.copy2(img, dst_img / new_name)
        src_label = dense_root / "labels" / "train" / f"{img.stem}.txt"
        dst_label = dst_lbl / f"{Path(new_name).stem}.txt"
        if src_label.exists():
            shutil.copy2(src_label, dst_label)
        else:
            dst_label.write_text("", encoding="utf-8")
        copied += 1
    print(f"sampled dense train into v4: {copied}")

if __name__ == "__main__":
    reset_dir(DENSE_DST)
    reset_dir(V4_DST)
    write_yaml(DENSE_DST)
    write_yaml(V4_DST)

    build_crowdhuman(DENSE_DST, train_cap=1500, val_cap=300, val_ratio=0.1)
    build_widerperson(DENSE_DST, train_cap=1500, val_cap=300)

    copy_tree(ORCHARD_V3, V4_DST, prefix="orchard_")
    sample_dense_into_v4(DENSE_DST, V4_DST, add_train=1200)

    print("build done.")
