from pathlib import Path
import csv
import json
from collections import Counter, defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise RuntimeError("matplotlib is required. Please install it first.") from e

ROOT = Path(r"D:\orchard_farmer_group1")
REID = ROOT / "reid"
OUT = REID / "outputs" / "viz"
OUT.mkdir(parents=True, exist_ok=True)

manifest_csv = REID / "data" / "manifests" / "reid_manifest.csv"
train_csv = REID / "data" / "splits" / "train.csv"
val_csv = REID / "data" / "splits" / "val.csv"

def read_csv_rows(path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def pick_col(cols, candidates):
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None

manifest_rows = read_csv_rows(manifest_csv)
train_rows = read_csv_rows(train_csv)
val_rows = read_csv_rows(val_csv)

if not manifest_rows:
    raise RuntimeError(f"Missing or empty manifest: {manifest_csv}")

cols = list(manifest_rows[0].keys())
pid_col = pick_col(cols, ["pid", "person_id", "identity_id", "id", "label"])
path_col = pick_col(cols, ["img_path", "image_path", "path", "filepath", "file_path"])
src_col = pick_col(cols, ["source_video", "video", "video_name", "source", "source_path"])

if pid_col is None:
    raise RuntimeError(f"Cannot find identity column in {manifest_csv}. Columns={cols}")
if path_col is None:
    raise RuntimeError(f"Cannot find image path column in {manifest_csv}. Columns={cols}")

pid_counter = Counter()
video_counter = Counter()

for r in manifest_rows:
    pid = str(r.get(pid_col, "")).strip()
    if not pid:
        continue
    pid_counter[pid] += 1

    src = None
    if src_col and r.get(src_col):
        src = str(r.get(src_col)).strip()
    else:
        p = str(r.get(path_col, "")).replace("\\", "/")
        parts = [x for x in p.split("/") if x]
        src = parts[-3] if len(parts) >= 3 else (parts[-2] if len(parts) >= 2 else "unknown")

    video_counter[src] += 1

top_ids = pid_counter.most_common(20)
all_counts = sorted(pid_counter.values(), reverse=True)

summary = {
    "manifest_csv": str(manifest_csv),
    "train_csv": str(train_csv),
    "val_csv": str(val_csv),
    "manifest_rows": len(manifest_rows),
    "train_rows": len(train_rows),
    "val_rows": len(val_rows),
    "num_identities": len(pid_counter),
    "top20_identities_by_crops": top_ids,
    "top10_sources_by_rows": video_counter.most_common(10),
    "min_crops_per_id": min(all_counts) if all_counts else 0,
    "max_crops_per_id": max(all_counts) if all_counts else 0,
    "avg_crops_per_id": round(sum(all_counts) / len(all_counts), 3) if all_counts else 0
}

(OUT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# 图1：Top20 ID
if top_ids:
    ids = [x[0] for x in top_ids]
    vals = [x[1] for x in top_ids]
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(ids)), vals)
    plt.xticks(range(len(ids)), ids, rotation=75, ha="right")
    plt.ylabel("crop count")
    plt.title("Top 20 identities by crop count")
    plt.tight_layout()
    plt.savefig(OUT / "crops_per_identity_top20.png", dpi=180)
    plt.close()

# 图2：每个 ID 的 crop 数直方图
if all_counts:
    plt.figure(figsize=(8, 5))
    plt.hist(all_counts, bins=min(20, max(5, len(set(all_counts)))))
    plt.xlabel("crops per identity")
    plt.ylabel("num identities")
    plt.title("Distribution of crops per identity")
    plt.tight_layout()
    plt.savefig(OUT / "crops_per_identity_hist.png", dpi=180)
    plt.close()

# 图3：train/val 行数
plt.figure(figsize=(6, 4))
plt.bar(["train", "val"], [len(train_rows), len(val_rows)])
plt.ylabel("rows")
plt.title("Rows by split")
plt.tight_layout()
plt.savefig(OUT / "rows_by_split.png", dpi=180)
plt.close()

# 图4：top source videos
top_videos = video_counter.most_common(12)
if top_videos:
    vids = [x[0] for x in top_videos]
    vals = [x[1] for x in top_videos]
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(vids)), vals)
    plt.xticks(range(len(vids)), vids, rotation=75, ha="right")
    plt.ylabel("rows")
    plt.title("Top source videos by rows")
    plt.tight_layout()
    plt.savefig(OUT / "top_sources.png", dpi=180)
    plt.close()

print(OUT)
print(json.dumps(summary, ensure_ascii=False, indent=2))