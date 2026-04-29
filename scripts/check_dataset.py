from pathlib import Path

root = Path(r"D:\orchard_farmer_group1\datasets\orchard_person_v1")

def check_split(split: str):
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split

    img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    lbl_files = sorted(lbl_dir.glob("*.txt"))

    img_stems = {p.stem for p in img_files}
    lbl_stems = {p.stem for p in lbl_files}

    missing_labels = sorted(img_stems - lbl_stems)
    missing_images = sorted(lbl_stems - img_stems)

    print(f"\n=== {split.upper()} ===")
    print(f"images: {len(img_files)}")
    print(f"labels: {len(lbl_files)}")
    print(f"missing label count: {len(missing_labels)}")
    print(f"missing image count: {len(missing_images)}")

    bad_lines = []
    empty_files = []
    for txt in lbl_files:
        content = txt.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            empty_files.append(txt.name)
            continue

        for i, line in enumerate(content.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                bad_lines.append((txt.name, i, line))
                continue
            try:
                cls_id = int(parts[0])
                vals = list(map(float, parts[1:]))
                if cls_id != 0:
                    bad_lines.append((txt.name, i, line))
                if not all(0.0 <= v <= 1.0 for v in vals):
                    bad_lines.append((txt.name, i, line))
            except Exception:
                bad_lines.append((txt.name, i, line))

    print(f"empty label files: {len(empty_files)}")
    print(f"bad label lines: {len(bad_lines)}")

for s in ["train", "val"]:
    check_split(s)
