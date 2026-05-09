from pathlib import Path
import csv
import json
import os
import re
import urllib.request
import zipfile
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"D:\orchard_farmer_group1")
DATA_ROOT = ROOT / "reid" / "external_data" / "market1501"
ZIP_PATH = DATA_ROOT / "Market-1501-v15.09.15.zip"
DATA_DIR = DATA_ROOT / "Market-1501-v15.09.15"

TRAIN_DIR = DATA_DIR / "bounding_box_train"
QUERY_DIR = DATA_DIR / "query"
GALLERY_DIR = DATA_DIR / "bounding_box_test"

OUTDATA = ROOT / "reid" / "data" / "external_warmup" / "market1501"
OUTVIZ = ROOT / "reid" / "outputs" / "market1501_viz"
OUT = ROOT / "reid" / "outputs"

CURRENT_TRAIN = ROOT / "reid" / "data" / "splits" / "train.csv"
CURRENT_VAL = ROOT / "reid" / "data" / "splits" / "val.csv"

DATA_ROOT.mkdir(parents=True, exist_ok=True)
OUTDATA.mkdir(parents=True, exist_ok=True)
OUTVIZ.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ZIP_URL = "http://188.138.127.15:81/Datasets/Market-1501-v15.09.15.zip"

def download_with_progress(url, dst):
    print(f"Downloading: {url}")
    with urllib.request.urlopen(url) as resp, open(dst, "wb") as f:
        total = resp.headers.get("Content-Length")
        total = int(total) if total is not None else None
        downloaded = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded * 100.0 / total
                print(f"  {downloaded}/{total} bytes ({pct:.1f}%)")
            else:
                print(f"  {downloaded} bytes")

def ensure_market1501():
    if TRAIN_DIR.exists() and QUERY_DIR.exists() and GALLERY_DIR.exists():
        print("Market1501 already prepared.")
        return

    if not ZIP_PATH.exists():
        download_with_progress(ZIP_URL, ZIP_PATH)

    if not DATA_DIR.exists():
        print("Extracting zip...")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            for member in zf.namelist():
                target = (DATA_ROOT / member).resolve()
                dest_resolved = DATA_ROOT.resolve()
                if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                    raise ValueError(f"Path traversal detected: {member}")
                zf.extract(member, DATA_ROOT)

    missing = [str(p) for p in [TRAIN_DIR, QUERY_DIR, GALLERY_DIR] if not p.exists()]
    if missing:
        raise RuntimeError("Market1501 extracted, but required dirs missing: " + "; ".join(missing))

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

pat = re.compile(r"([-\d]+)_c(\d)")

def parse_dir(img_dir, subset, relabel=False, pid2label=None):
    rows = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        m = pat.search(img_path.name)
        if not m:
            continue
        pid = int(m.group(1))
        camid = int(m.group(2)) - 1
        if pid == -1:
            continue
        pid_out = pid2label[pid] if (relabel and pid2label is not None) else pid
        rows.append({
            "img_path": str(img_path),
            "pid": str(pid_out),
            "camid": str(camid),
            "subset": subset,
            "orig_pid": str(pid),
        })
    return rows

def make_row(headers, path_col, pid_col, cam_col, split_col, src):
    row = {h: "" for h in headers}
    row[path_col] = src["img_path"]
    row[pid_col] = src["pid"]
    if cam_col:
        row[cam_col] = src["camid"]
    if split_col:
        row[split_col] = src["subset"]
    return row

def write_csv_rows(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

ensure_market1501()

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

train_pids = []
for img_path in sorted(TRAIN_DIR.glob("*.jpg")):
    m = pat.search(img_path.name)
    if not m:
        continue
    pid = int(m.group(1))
    if pid == -1:
        continue
    train_pids.append(pid)

pid2label = {pid: idx for idx, pid in enumerate(sorted(set(train_pids)))}

train_rows_raw = parse_dir(TRAIN_DIR, "train", relabel=True, pid2label=pid2label)
query_rows_raw = parse_dir(QUERY_DIR, "query", relabel=False, pid2label=None)
gallery_rows_raw = parse_dir(GALLERY_DIR, "gallery", relabel=False, pid2label=None)

train_rows = [make_row(train_headers, train_path_col, train_pid_col, train_cam_col, None, r) for r in train_rows_raw]
val_rows = [make_row(val_headers, val_path_col, val_pid_col, val_cam_col, val_split_col, r) for r in (query_rows_raw + gallery_rows_raw)]

write_csv_rows(OUTDATA / "train.csv", train_rows, train_headers)
write_csv_rows(OUTDATA / "val.csv", val_rows, val_headers)

train_pid_counter = Counter(r["pid"] for r in train_rows_raw)
summary = {
    "dataset": "market1501",
    "data_dir": str(DATA_DIR),
    "train_rows": len(train_rows_raw),
    "query_rows": len(query_rows_raw),
    "gallery_rows": len(gallery_rows_raw),
    "train_ids": len(train_pid_counter),
    "warmup_train_csv": str(OUTDATA / "train.csv"),
    "warmup_val_csv": str(OUTDATA / "val.csv"),
    "save_dir_default": str(ROOT / "reid" / "outputs" / "market1501_warmup"),
    "report_json_default": str(ROOT / "reid" / "outputs" / "market1501_warmup_report.json")
}
(OUTVIZ / "market1501_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(OUTDATA / "warmup_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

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

gate_payload = {
    "status": "STOP_AFTER_MARKET1501_WARMUP",
    "must_check_first": [
        str(OUTVIZ / "market1501_summary.json"),
        str(OUTDATA / "warmup_summary.json"),
        str(ROOT / "reid" / "runtime" / "results" / "case01_reentry_real" / "run_summary.json")
    ],
    "message": "Do not continue to larger datasets (including MSMT17 or large orchard training) until Market-1501 warm-up results and current case01 runtime behavior are reviewed."
}
(OUT / "STOP_AFTER_MARKET1501_WARMUP.txt").write_text(
    "STOP_AFTER_MARKET1501_WARMUP\\n\\n"
    "Check these first:\\n"
    f"1. {gate_payload['must_check_first'][0]}\\n"
    f"2. {gate_payload['must_check_first'][1]}\\n"
    f"3. {gate_payload['must_check_first'][2]}\\n",
    encoding="utf-8"
)
(OUT / "STOP_AFTER_MARKET1501_WARMUP.json").write_text(json.dumps(gate_payload, ensure_ascii=False, indent=2), encoding="utf-8")

print("DONE")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(gate_payload, ensure_ascii=False, indent=2))