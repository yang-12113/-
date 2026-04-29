from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"D:\orchard_farmer_group1")
ACCEPT_STATUSES = {"accept", "accepted", "keep", "use"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def frame_segment(frame_index: int, segment_size: int) -> int:
    return int(frame_index) // max(1, segment_size)


def row_int(row: dict[str, str], key: str, default: int = 0) -> int:
    try:
        return int(float(str(row.get(key, default)).strip() or default))
    except Exception:
        return default


def make_image_name(row: dict[str, str], numeric_pid: int, package_idx: int) -> str:
    frame_index = row_int(row, "frame_index")
    track_id = row_int(row, "track_id")
    row_id = row_int(row, "row_id")
    return f"pid{numeric_pid:04d}_pkg{package_idx:02d}_row{row_id:04d}_f{frame_index:06d}_trk{track_id}.jpg"


def split_identity_rows(rows: list[dict[str, str]], val_per_pid: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows = sorted(rows, key=lambda r: (str(r.get("source_video", "")), row_int(r, "frame_index"), row_int(r, "row_id")))
    if len(rows) <= 3:
        return rows, []
    val_count = min(max(2, val_per_pid), max(2, len(rows) // 4), len(rows) - 2)
    if val_count < 2:
        return rows, []
    idxs = sorted({round(i * (len(rows) - 1) / (val_count - 1)) for i in range(val_count)})
    val_idx = set(idxs)
    train = [row for idx, row in enumerate(rows) if idx not in val_idx]
    val = [row for idx, row in enumerate(rows) if idx in val_idx]
    if len(train) < 2:
        train, val = rows[:-2], rows[-2:]
    return train, val


def load_package_rows(package_dir: Path, labels_csv: Path | None, package_idx: int) -> list[dict[str, str]]:
    labels_path = labels_csv or package_dir / "labels_filled.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path}")
    out: list[dict[str, str]] = []
    for row in read_csv(labels_path):
        status = str(row.get("review_status", "")).strip().lower()
        if status not in ACCEPT_STATUSES:
            continue
        pid = str(row.get("person_id", "")).strip()
        if not pid:
            continue
        crop_rel = str(row.get("crop_rel_path", "")).strip()
        if not crop_rel:
            continue
        enriched = dict(row)
        enriched["_package_dir"] = str(package_dir)
        enriched["_package_idx"] = str(package_idx)
        enriched["_labels_csv"] = str(labels_path)
        out.append(enriched)
    return out


def build_manifest(
    package_dirs: list[Path],
    labels_csvs: list[Path | None],
    out_dir: Path,
    segment_size: int,
    val_per_pid: int,
    min_pid_images: int,
    overwrite: bool,
) -> dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"output dir already exists and is not empty: {out_dir} (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = out_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    accepted: list[dict[str, str]] = []
    package_summaries = []
    for idx, package_dir in enumerate(package_dirs, start=1):
        rows = load_package_rows(package_dir, labels_csvs[idx - 1] if idx - 1 < len(labels_csvs) else None, idx)
        accepted.extend(rows)
        package_summaries.append({"package_dir": str(package_dir), "accepted_rows": len(rows)})

    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in accepted:
        by_pid[str(row.get("person_id", "")).strip()].append(row)

    trainable = {pid: rows for pid, rows in by_pid.items() if len(rows) >= min_pid_images}
    if len(trainable) < 2:
        raise ValueError(
            f"Need at least two person_id values with >= {min_pid_images} accepted images. "
            f"Current counts: { {pid: len(rows) for pid, rows in by_pid.items()} }"
        )

    pid_map = {pid: idx for idx, pid in enumerate(sorted(trainable.keys()))}
    fieldnames = [
        "image_path",
        "person_id",
        "camera_id",
        "split",
        "source_image",
        "source_label",
        "frame_index",
        "bbox_xyxy",
        "source_video",
        "source_segment",
        "real_camera_id",
        "identity_verified",
        "reviewer",
        "review_note",
        "original_person_id",
        "source_package",
        "source_labels_csv",
        "note",
    ]

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    skipped_missing: list[str] = []
    copied = 0

    for pid, group in sorted(trainable.items(), key=lambda kv: pid_map[kv[0]]):
        numeric_pid = pid_map[pid]
        train_group, val_group = split_identity_rows(group, val_per_pid=val_per_pid)
        for split, split_rows in (("train", train_group), ("val", val_group)):
            for local_idx, row in enumerate(split_rows):
                package_dir = Path(row["_package_dir"])
                src = package_dir / str(row.get("crop_rel_path", ""))
                if not src.exists():
                    skipped_missing.append(str(src))
                    continue
                dst_dir = image_root / f"pid_{numeric_pid:04d}"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / make_image_name(row, numeric_pid, int(row["_package_idx"]))
                shutil.copy2(src, dst)
                copied += 1
                frame_index = row_int(row, "frame_index")
                segment = frame_segment(frame_index, segment_size)
                source_video = row.get("source_video", "")
                camera_id = abs(hash(f"{source_video}::segment_{segment}")) % 100000
                if split == "val":
                    camera_id = 100000 + local_idx
                out_row = {
                    "image_path": str(dst),
                    "person_id": numeric_pid,
                    "camera_id": camera_id,
                    "split": split,
                    "source_image": str(src),
                    "source_label": "orchard_manual_reid_multiround",
                    "frame_index": frame_index,
                    "bbox_xyxy": row.get("bbox_xyxy", ""),
                    "source_video": source_video,
                    "source_segment": f"{source_video}::segment_{segment}",
                    "real_camera_id": camera_id,
                    "identity_verified": "1",
                    "reviewer": row.get("reviewer", ""),
                    "review_note": row.get("review_note", ""),
                    "original_person_id": pid,
                    "source_package": row["_package_dir"],
                    "source_labels_csv": row["_labels_csv"],
                    "note": "manual_true_identity; multi_package_orchard_reid; time_segment_camera_for_val",
                }
                if split == "train":
                    train_rows.append(out_row)
                else:
                    val_rows.append(out_row)

    if not train_rows or not val_rows:
        raise ValueError("No train/val rows built.")

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    write_csv(train_csv, train_rows, fieldnames)
    write_csv(val_csv, val_rows, fieldnames)

    summary = {
        "package_dirs": [str(p) for p in package_dirs],
        "out_dir": str(out_dir),
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "image_root": str(image_root),
        "package_summaries": package_summaries,
        "accepted_rows_total": len(accepted),
        "copied_images": copied,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "all_person_id_counts": {pid: len(rows) for pid, rows in sorted(by_pid.items())},
        "trainable_person_id_counts": {pid: len(rows) for pid, rows in sorted(trainable.items())},
        "person_id_count": len(trainable),
        "pid_map": pid_map,
        "segment_size": segment_size,
        "val_per_pid": val_per_pid,
        "min_pid_images": min_pid_images,
        "skipped_missing": skipped_missing,
        "note": "Use only after manual QA passes. Validation camera IDs are time/source segments, not real orchard cameras.",
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a combined ReID train/val manifest from multiple reviewed annotation packages.")
    parser.add_argument("--package-dir", action="append", required=True, help="Reviewed annotation package directory. Repeatable.")
    parser.add_argument("--labels-csv", action="append", default=[], help="Optional labels CSV matching each --package-dir. Defaults to labels_filled.csv.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--segment-size", type=int, default=30)
    parser.add_argument("--val-per-pid", type=int, default=4)
    parser.add_argument("--min-pid-images", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    package_dirs = [Path(p).resolve() for p in args.package_dir]
    labels_csvs = [Path(p).resolve() if p else None for p in args.labels_csv]
    while len(labels_csvs) < len(package_dirs):
        labels_csvs.append(None)
    summary = build_manifest(
        package_dirs=package_dirs,
        labels_csvs=labels_csvs,
        out_dir=Path(args.out_dir).resolve(),
        segment_size=args.segment_size,
        val_per_pid=args.val_per_pid,
        min_pid_images=args.min_pid_images,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
