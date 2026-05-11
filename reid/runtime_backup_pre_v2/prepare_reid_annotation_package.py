import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    from .utils import crop_xyxy
except ImportError:
    from utils import crop_xyxy


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reid" / "annotation_packages" / "orchard_reid_round1_20260425"
DEFAULT_RESULT_DIRS = [
    PROJECT_ROOT / "reid" / "runtime" / "results" / "mp4_detector_test_reid_bytetrack_bridge_prediction_v1",
    PROJECT_ROOT
    / "reid"
    / "runtime"
    / "results"
    / "white_clothes_dataset_20260424"
    / "runtime_results"
    / "a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5",
]


def _resolve_video_path(path_like):
    p = Path(str(path_like))
    if p.exists():
        return p
    raw_text = str(path_like)
    dataset_root = Path("D:\\\u6570\u636e\u6d4b\u8bd5\u96c6")
    for match in re.findall(r"([A-Za-z0-9_-]+\.mp4)", raw_text):
        candidate = dataset_root / match
        if candidate.exists():
            return candidate
    name = p.name
    if not name:
        return p
    dataset_candidate = Path("D:\\\u6570\u636e\u6d4b\u8bd5\u96c6") / name
    if dataset_candidate.exists():
        return dataset_candidate
    for root in [
        PROJECT_ROOT,
    ]:
        candidate = root / name
        if candidate.exists():
            return candidate
    return p


def _read_json(path):
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(Path(path).read_text(encoding=enc))
        except Exception:
            continue
    raise RuntimeError(f"failed to read json: {path}")


def _read_jsonl(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with p.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _slug(text):
    text = str(text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")[:120] or "source"


def _quality_by_key(result_dir):
    out = {}
    for row in _read_jsonl(Path(result_dir) / "track_quality_log.jsonl"):
        key = (int(row.get("frame_index", -1)), int(row.get("track_id", -1)))
        out[key] = row
    return out


def _sample_identity_records(rows, samples_per_identity, max_identities):
    by_identity = defaultdict(list)
    for row in rows:
        if row.get("identity_id") is None or row.get("bbox_xyxy") is None:
            continue
        by_identity[int(row["identity_id"])].append(row)

    identities = sorted(by_identity.keys(), key=lambda iid: (-len(by_identity[iid]), iid))
    if max_identities > 0:
        identities = identities[:max_identities]

    sampled = []
    for iid in identities:
        records = sorted(by_identity[iid], key=lambda r: int(r.get("frame_index", 0)))
        if len(records) <= samples_per_identity:
            chosen = records
        else:
            idxs = np.linspace(0, len(records) - 1, samples_per_identity).round().astype(int).tolist()
            chosen = [records[i] for i in idxs]
        sampled.extend(chosen)
    return sampled, {str(iid): len(by_identity[iid]) for iid in identities}


def _draw_crop_label(img, text):
    if img is None or img.size == 0:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    bar_h = max(22, min(36, h // 6))
    cv2.rectangle(out, (0, 0), (w, bar_h), (0, 0, 0), -1)
    cv2.putText(out, text, (4, bar_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _make_contact_sheet(items, out_path, cell_w=160, cell_h=300, cols=5):
    if not items:
        return
    rows = int(np.ceil(len(items) / cols))
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 245, dtype=np.uint8)
    for idx, item in enumerate(items):
        img = cv2.imread(str(item["crop_abs_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        label = f"row {item['row_id']} f{item['frame_index']} t{item['track_id']}"
        img = _draw_crop_label(img, label)
        h, w = img.shape[:2]
        scale = min(cell_w / max(1, w), cell_h / max(1, h))
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = (idx % cols) * cell_w + (cell_w - nw) // 2
        y = (idx // cols) * cell_h + (cell_h - nh) // 2
        sheet[y : y + nh, x : x + nw] = resized
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def _write_instructions(out_dir, result_dirs, rows_count):
    text = f"""# Orchard ReID Round1 标注说明

标注包路径：`{out_dir}`

本包由现有 runtime 结果自动抽样生成，共 `{rows_count}` 个候选 crop。注意：`runtime_identity_id` 只是算法候选分组，不是真实身份标签。

## 你需要填写哪个文件

请复制并填写：

- 模板：`labels_template.csv`
- 建议另存为：`labels_filled.csv`

必须填写/检查的列：

- `review_status`：`accept` / `ignore` / `uncertain`
- `person_id`：真实人物 ID，例如 `P001_white_male`、`P002_black_female`
- `ignore_reason`：如果不是 accept，写原因，例如 `merged`、`blur`、`too_small`、`not_target_person`、`uncertain_identity`
- `reviewer`：你的名字或缩写
- `review_note`：可选备注

## 标注规则

1. 同一个 `person_id` 必须是同一个真实人，不要相信 `track_id` 或 `runtime_identity_id`。
2. 看不清、多人合并、边缘截断、背影无法确认的样本标 `ignore` 或 `uncertain`。
3. 同一帧里两个空间分离的人不能标成同一个 `person_id`。
4. 训练需要跨帧/跨片段身份；如果某个 `person_id` 只出现一帧，QA 会拒绝。
5. 不要用衣服颜色直接代替身份；颜色只能作为辅助描述。

## 看图方式

- 单张 crop：`crops/`
- contact sheet：`contact_sheets/`
- 每个格子左上角显示 `row <row_id> f<frame_index> t<track_id>`，用 `row_id` 对应 CSV 行。

## 本轮来源结果目录

{chr(10).join(f'- `{p}`' for p in result_dirs)}

## QA 命令

空模板检查：

```powershell
D:\\orchard_farmer_group1\\.venv_reid\\Scripts\\python.exe D:\\orchard_farmer_group1\\reid\\runtime\\qa_reid_annotation_package.py --package-dir {out_dir}
```

填写后检查：

```powershell
D:\\orchard_farmer_group1\\.venv_reid\\Scripts\\python.exe D:\\orchard_farmer_group1\\reid\\runtime\\qa_reid_annotation_package.py --package-dir {out_dir} --labels-csv {out_dir}\\labels_filled.csv
```
"""
    (out_dir / "README_标注说明.md").write_text(text, encoding="utf-8")


def _process_result_dirs(result_dirs, crops_dir, out_dir, samples_per_identity, max_identities_per_result):
    """Process each result dir: load data, sample identities, extract crops, build label rows."""
    rows = []
    package_summary = {
        "out_dir": str(out_dir),
        "result_dirs": [str(p) for p in result_dirs],
        "samples_per_identity": samples_per_identity,
        "max_identities_per_result": max_identities_per_result,
        "sources": [],
    }
    row_id = 1
    grouped_for_sheets = defaultdict(list)

    for result_dir in result_dirs:
        result_dir = Path(result_dir)
        summary_path = result_dir / "run_summary.json"
        identity_path = result_dir / "identity_tracks.jsonl"
        if not summary_path.exists() or not identity_path.exists():
            package_summary["sources"].append({"result_dir": str(result_dir), "error": "missing run_summary or identity_tracks"})
            continue
        summary = _read_json(summary_path)
        video_path = _resolve_video_path(summary.get("video_path", ""))
        if not video_path.exists():
            package_summary["sources"].append({"result_dir": str(result_dir), "video_path": str(video_path), "error": "video missing"})
            continue
        identity_rows = _read_jsonl(identity_path)
        quality = _quality_by_key(result_dir)
        sampled, counts = _sample_identity_records(identity_rows, samples_per_identity, max_identities_per_result)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            package_summary["sources"].append({"result_dir": str(result_dir), "video_path": str(video_path), "error": "video open failed"})
            continue
        source_slug = _slug(result_dir.name)
        saved = 0
        for record in sampled:
            frame_index = int(record.get("frame_index", 0))
            track_id = int(record.get("track_id", -1))
            runtime_identity_id = int(record.get("identity_id", -1))
            bbox = record.get("bbox_xyxy")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            crop = crop_xyxy(frame, bbox, pad=0.04)
            if crop is None:
                continue
            identity_dir = crops_dir / source_slug / f"runtime_identity_{runtime_identity_id:03d}"
            identity_dir.mkdir(parents=True, exist_ok=True)
            crop_rel = Path("crops") / source_slug / f"runtime_identity_{runtime_identity_id:03d}" / f"row_{row_id:04d}_f{frame_index:06d}_trk{track_id}.jpg"
            crop_abs = out_dir / crop_rel
            cv2.imwrite(str(crop_abs), crop)
            q = quality.get((frame_index, track_id), {})
            row = {
                "row_id": row_id,
                "review_status": "",
                "person_id": "",
                "ignore_reason": "",
                "reviewer": "",
                "review_note": "",
                "crop_rel_path": str(crop_rel).replace("\\", "/"),
                "source_video": str(video_path),
                "source_result_dir": str(result_dir),
                "frame_index": frame_index,
                "bbox_xyxy": json.dumps(bbox),
                "runtime_identity_id": runtime_identity_id,
                "track_id": track_id,
                "identity_score": record.get("identity_score", ""),
                "visibility_state": record.get("visibility_state", ""),
                "quality_score": q.get("quality_score", ""),
                "quality_reasons": json.dumps(q.get("quality_reasons", []), ensure_ascii=False),
                "merged_suspicious": q.get("merged_suspicious", ""),
                "max_pair_iou": q.get("max_pair_iou", ""),
                "max_overlap_over_smaller": q.get("max_overlap_over_smaller", ""),
            }
            rows.append(row)
            sheet_key = (source_slug, runtime_identity_id)
            grouped_for_sheets[sheet_key].append({**row, "crop_abs_path": str(crop_abs)})
            row_id += 1
            saved += 1
        cap.release()
        package_summary["sources"].append(
            {
                "result_dir": str(result_dir),
                "video_path": str(video_path),
                "sampled_records": len(sampled),
                "saved_crops": saved,
                "identity_record_counts": counts,
            }
        )

    return rows, grouped_for_sheets, row_id, package_summary


def _write_labels_csv(out_dir, rows):
    """Write labels_template.csv with all row data."""
    fieldnames = [
        "row_id",
        "review_status",
        "person_id",
        "ignore_reason",
        "reviewer",
        "review_note",
        "crop_rel_path",
        "source_video",
        "source_result_dir",
        "frame_index",
        "bbox_xyxy",
        "runtime_identity_id",
        "track_id",
        "identity_score",
        "visibility_state",
        "quality_score",
        "quality_reasons",
        "merged_suspicious",
        "max_pair_iou",
        "max_overlap_over_smaller",
    ]
    labels_csv = out_dir / "labels_template.csv"
    with labels_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return labels_csv


def _write_readmes_and_summary(out_dir, sheets_dir, result_dirs, rows, grouped_for_sheets, package_summary, labels_csv):
    """Generate contact sheets, write package_summary.json, and write both README files."""
    for (source_slug, runtime_identity_id), items in grouped_for_sheets.items():
        out_sheet = sheets_dir / source_slug / f"runtime_identity_{runtime_identity_id:03d}.jpg"
        _make_contact_sheet(items, out_sheet)

    package_summary["rows"] = len(rows)
    package_summary["labels_template_csv"] = str(labels_csv)
    package_summary["contact_sheet_groups"] = len(grouped_for_sheets)
    (out_dir / "package_summary.json").write_text(json.dumps(package_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_instructions(out_dir, result_dirs, len(rows))
    english_readme = f"""# Orchard ReID Round1 Labeling Instructions

Package path: `{out_dir}`

This package was generated from existing runtime results and contains `{len(rows)}` candidate crops.

Important: `runtime_identity_id` is only an algorithm-generated grouping hint. It is not a true human identity label.

## File to fill

Copy this template and fill the copy:

- Template: `labels_template.csv`
- Fill as: `labels_filled.csv`

Columns you must check:

- `review_status`: `accept` / `ignore` / `uncertain`
- `person_id`: true person ID, for example `P001_white_male` or `P002_black_female`
- `ignore_reason`: required when not accepted, for example `merged`, `blur`, `too_small`, `not_target_person`, `uncertain_identity`
- `reviewer`: your name or initials
- `review_note`: optional note

## Labeling rules

1. One `person_id` must mean one real person. Do not trust `track_id` or `runtime_identity_id`.
2. Mark unclear, merged, edge-clipped, badly occluded, or unidentifiable crops as `ignore` or `uncertain`.
3. Two spatially separated people in the same frame must not share one `person_id`.
4. Training needs identities across frames/segments. QA will reject one-frame-only identities.
5. Clothing color is only a description aid. Do not use it as proof of identity.

## How to review images

- Single crops: `crops/`
- Contact sheets: `contact_sheets/`
- Each contact-sheet cell shows `row <row_id> f<frame_index> t<track_id>`. Match `row_id` back to the CSV.

## Source result dirs

{chr(10).join(f'- `{p}`' for p in result_dirs)}

## QA commands

Check the empty template:

```powershell
D:\\orchard_farmer_group1\\.venv_reid\\Scripts\\python.exe D:\\orchard_farmer_group1\\reid\\runtime\\qa_reid_annotation_package.py --package-dir {out_dir}
```

Check your filled labels:

```powershell
D:\\orchard_farmer_group1\\.venv_reid\\Scripts\\python.exe D:\\orchard_farmer_group1\\reid\\runtime\\qa_reid_annotation_package.py --package-dir {out_dir} --labels-csv {out_dir}\\labels_filled.csv
```
"""
    (out_dir / "README_labeling_instructions.md").write_text(english_readme, encoding="utf-8")


def build_package(result_dirs, out_dir, samples_per_identity, max_identities_per_result, overwrite):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"output dir already exists and is not empty: {out_dir} (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    sheets_dir = out_dir / "contact_sheets"
    crops_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    rows, grouped_for_sheets, _row_id, package_summary = _process_result_dirs(
        result_dirs, crops_dir, out_dir, samples_per_identity, max_identities_per_result,
    )

    labels_csv = _write_labels_csv(out_dir, rows)

    _write_readmes_and_summary(out_dir, sheets_dir, result_dirs, rows, grouped_for_sheets, package_summary, labels_csv)

    return package_summary


def main():
    ap = argparse.ArgumentParser(description="Prepare a reviewed orchard ReID annotation package from runtime crops.")
    ap.add_argument("--result-dir", action="append", default=[], help="Runtime result dir containing run_summary.json and identity_tracks.jsonl.")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--samples-per-identity", type=int, default=10)
    ap.add_argument("--max-identities-per-result", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    result_dirs = [Path(p) for p in args.result_dir] if args.result_dir else DEFAULT_RESULT_DIRS
    summary = build_package(result_dirs, Path(args.out_dir), args.samples_per_identity, args.max_identities_per_result, args.overwrite)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
