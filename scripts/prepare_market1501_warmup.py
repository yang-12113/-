import logging

logger = logging.getLogger(__name__)
from pathlib import Path
import csv
import json
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\orchard_farmer_group1")
EXTERNAL = ROOT / "reid" / "external_data"
OUTDATA = ROOT / "reid" / "data" / "external_warmup" / "market1501"
OUTVIZ = ROOT / "reid" / "outputs" / "market1501_viz"
OUTDATA.mkdir(parents=True, exist_ok=True)
OUTVIZ.mkdir(parents=True, exist_ok=True)

CURRENT_TRAIN = ROOT / "reid" / "data" / "splits" / "train.csv"
CURRENT_VAL = ROOT / "reid" / "data" / "splits" / "val.csv"

def read_csv_headers(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or []

def pick_col(cols, candidates):
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None

# 1) 触发 torchreid 自动准备 / 下载
import torchreid
from torchreid.data.datasets.image.market1501 import Market1501

try:
    _ = Market1501(root=str(EXTERNAL))
except Exception as e:
    logger.info("AUTO_PREP_FAILED")
    logger.info(str(e))
    logger.info("EXPECTED_STRUCTURE:")
    logger.info(str(EXTERNAL / "market1501" / "Market-1501-v15.09.15"))
    raise

# 2) 定位实际目录
dataset_root = EXTERNAL / "market1501"
if (dataset_root / "Market-1501-v15.09.15").exists():
    data_dir = dataset_root / "Market-1501-v15.09.15"
else:
    data_dir = dataset_root

train_dir = data_dir / "bounding_box_train"
query_dir = data_dir / "query"
gallery_dir = data_dir / "bounding_box_test"

for p in [train_dir, query_dir, gallery_dir]:
    if not p.exists():
        raise RuntimeError(f"Missing required Market1501 dir: {p}")

# 3) 解析图片
pat = re.compile(r"([-\d]+)_c(\d)")
def parse_dir(img_dir, subset):
    rows = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        m = pat.search(img_path.name)
        if not m:
            continue
        pid = int(m.group(1))
        camid = int(m.group(2)) - 1
        if pid == -1:
            continue
        rows.append({
            "img_path": str(img_path),
            "pid": str(pid),
            "camid": str(camid),
            "subset": subset
        })
    return rows

train_rows_raw = parse_dir(train_dir, "train")
query_rows_raw = parse_dir(query_dir, "query")
gallery_rows_raw = parse_dir(gallery_dir, "gallery")

# 4) 可视化统计
train_pid_counter = Counter(r["pid"] for r in train_rows_raw)
query_pid_counter = Counter(r["pid"] for r in query_rows_raw)
gallery_pid_counter = Counter(r["pid"] for r in gallery_rows_raw)

summary = {
    "dataset": "market1501",
    "external_root": str(dataset_root),
    "data_dir": str(data_dir),
    "train_rows": len(train_rows_raw),
    "query_rows": len(query_rows_raw),
    "gallery_rows": len(gallery_rows_raw),
    "train_ids": len(train_pid_counter),
    "query_ids": len(query_pid_counter),
    "gallery_ids": len(gallery_pid_counter),
    "top20_train_ids": train_pid_counter.most_common(20)
}
(OUTVIZ / "market1501_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

top20 = train_pid_counter.most_common(20)
if top20:
    xs = [x[0] for x in top20]
    ys = [x[1] for x in top20]
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(xs)), ys)
    plt.xticks(range(len(xs)), xs, rotation=75, ha="right")
    plt.ylabel("images")
    plt.title("Market1501 top20 train IDs")
    plt.tight_layout()
    plt.savefig(OUTVIZ / "market1501_top20_train_ids.png", dpi=180)
    plt.close()

plt.figure(figsize=(6, 4))
plt.bar(["train", "query", "gallery"], [len(train_rows_raw), len(query_rows_raw), len(gallery_rows_raw)])
plt.ylabel("rows")
plt.title("Market1501 split sizes")
plt.tight_layout()
plt.savefig(OUTVIZ / "market1501_split_sizes.png", dpi=180)
plt.close()

# 5) 按你现有 CSV schema 输出 warm-up CSV
train_headers = read_csv_headers(CURRENT_TRAIN)
val_headers = read_csv_headers(CURRENT_VAL)

if not train_headers:
    raise RuntimeError(f"Cannot read current train schema: {CURRENT_TRAIN}")
if not val_headers:
    raise RuntimeError(f"Cannot read current val schema: {CURRENT_VAL}")

train_path_col = pick_col(train_headers, ["img_path", "image_path", "path", "file_path", "filepath"])
train_pid_col = pick_col(train_headers, ["pid", "person_id", "identity_id", "id", "label"])
train_cam_col = pick_col(train_headers, ["camid", "camera_id", "camera", "cam"])

val_path_col = pick_col(val_headers, ["img_path", "image_path", "path", "file_path", "filepath"])
val_pid_col = pick_col(val_headers, ["pid", "person_id", "identity_id", "id", "label"])
val_cam_col = pick_col(val_headers, ["camid", "camera_id", "camera", "cam"])
val_split_col = pick_col(val_headers, ["subset", "split", "role", "part", "set"])

if train_path_col is None or train_pid_col is None:
    raise RuntimeError(f"Unsupported current train.csv schema: {train_headers}")
if val_path_col is None or val_pid_col is None or val_split_col is None:
    raise RuntimeError(f"Unsupported current val.csv schema: {val_headers}")

def make_row(headers, path_col, pid_col, cam_col, split_col, src):
    row = {h: "" for h in headers}
    row[path_col] = src["img_path"]
    row[pid_col] = src["pid"]
    if cam_col:
        row[cam_col] = src["camid"]
    if split_col:
        row[split_col] = src["subset"]
    return row

train_rows = [make_row(train_headers, train_path_col, train_pid_col, train_cam_col, None, r) for r in train_rows_raw]
val_rows = [make_row(val_headers, val_path_col, val_pid_col, val_cam_col, val_split_col, r) for r in (query_rows_raw + gallery_rows_raw)]

with open(OUTDATA / "train.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=train_headers)
    w.writeheader()
    w.writerows(train_rows)

with open(OUTDATA / "val.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=val_headers)
    w.writeheader()
    w.writerows(val_rows)

warmup_summary = {
    "purpose": "external_market1501_warmup_only",
    "train_csv": str(OUTDATA / "train.csv"),
    "val_csv": str(OUTDATA / "val.csv"),
    "save_dir_default": str(ROOT / "reid" / "outputs" / "market1501_warmup"),
    "report_json_default": str(ROOT / "reid" / "outputs" / "market1501_warmup_report.json"),
    "train_rows": len(train_rows),
    "val_rows": len(val_rows),
    "note": "Use for warm-up only; stop after small run before any larger dataset stage."
}
(OUTDATA / "warmup_summary.json").write_text(json.dumps(warmup_summary, ensure_ascii=False, indent=2), encoding="utf-8")

print(OUTDATA)
print(json.dumps(warmup_summary, ensure_ascii=False, indent=2))