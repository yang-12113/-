from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"D:\orchard_farmer_group1")
DEFAULT_PACKAGE_DIR = ROOT / "reid" / "annotation_packages" / "orchard_reid_target_fix_test_video_287_403_20260425"
DEFAULT_OUT_DIR = ROOT / "reid" / "data" / "orchard_true_identity" / "test_video_287_403_round1_20260425"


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


def make_image_name(row: dict[str, str], numeric_pid: int) -> str:
    frame_index = int(float(row.get("frame_index", 0)))
    track_id = int(float(row.get("track_id", 0)))
    row_id = int(float(row.get("row_id", 0)))
    return f"pid{numeric_pid:04d}_row{row_id:04d}_f{frame_index:06d}_trk{track_id}.jpg"


def split_identity_rows(rows: list[dict[str, str]], val_per_pid: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rows = sorted(rows, key=lambda r: (int(float(r.get("frame_index", 0))), int(float(r.get("row_id", 0)))))
    if len(rows) <= 3:
        return rows, []
    val_count = min(max(2, val_per_pid), max(2, len(rows) // 3), len(rows) - 2)
    if val_count < 2:
        return rows, []

    # Evenly sample validation frames from the identity's time span; train uses the rest.
    idxs = sorted({round(i * (len(rows) - 1) / (val_count - 1)) for i in range(val_count)})
    val_idx = set(idxs)
    train = [row for idx, row in enumerate(rows) if idx not in val_idx]
    val = [row for idx, row in enumerate(rows) if idx in val_idx]
    if len(train) < 2:
        train, val = rows[:-2], rows[-2:]
    return train, val


def build_manifest(package_dir: Path, labels_csv: Path, out_dir: Path, segment_size: int, val_per_pid: int, overwrite: bool) -> dict[str, object]:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(f"output dir already exists and is not empty: {out_dir} (use --overwrite)")
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = out_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    rows = read_csv(labels_csv)
    accepted = [row for row in rows if str(row.get("review_status", "")).strip().lower() in ACCEPT_STATUSES]
    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in accepted:
        pid = str(row.get("person_id", "")).strip()
        if pid:
            by_pid[pid].append(row)
    if len(by_pid) < 2:
        raise ValueError("Need at least two accepted person_id values to build a fine-tune manifest.")

    pid_map = {pid: idx for idx, pid in enumerate(sorted(by_pid.keys()))}
    fieldnames = [
        "image_path",
        "person_id",
        "camera_id",
        "split",
        "source_image",
        "source_label",
        "frame_index",
        "bbox_xyxy",
        "width",
        "height",
        "source_video",
        "source_segment",
        "real_camera_id",
        "identity_verified",
        "reviewer",
        "review_note",
        "original_person_id",
        "note",
    ]

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    copied = 0
    skipped_missing = []

    for pid, group in sorted(by_pid.items(), key=lambda kv: pid_map[kv[0]]):
        numeric_pid = pid_map[pid]
        train_group, val_group = split_identity_rows(group, val_per_pid=val_per_pid)
        for split, split_rows in (("train", train_group), ("val", val_group)):
            for local_idx, row in enumerate(split_rows):
                src = package_dir / str(row.get("crop_rel_path", ""))
                if not src.exists():
                    skipped_missing.append(str(src))
                    continue
                dst_dir = image_root / f"pid_{numeric_pid:04d}"
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / make_image_name(row, numeric_pid)
                shutil.copy2(src, dst)
                copied += 1
                frame_index = int(float(row.get("frame_index", 0)))
                segment = frame_segment(frame_index, segment_size)
                # This is a single-video fine-tune package. We use time-segment camera
                # labels only to build a query/gallery split; this is explicitly not a
                # real multi-camera benchmark.
                camera_id = segment if split == "train" else local_idx
                out_row = {
                    "image_path": str(dst),
                    "person_id": numeric_pid,
                    "camera_id": camera_id,
                    "split": split,
                    "source_image": str(src),
                    "source_label": "orchard_manual_reid_window",
                    "frame_index": frame_index,
                    "bbox_xyxy": row.get("bbox_xyxy", ""),
                    "width": "",
                    "height": "",
                    "source_video": row.get("source_video", ""),
                    "source_segment": f"{row.get('source_video', '')}::segment_{segment}",
                    "real_camera_id": camera_id,
                    "identity_verified": "1",
                    "reviewer": row.get("reviewer", ""),
                    "review_note": row.get("review_note", ""),
                    "original_person_id": pid,
                    "note": "manual_true_identity; single_video_time_segment_camera_for_val; not_public_benchmark",
                }
                if split == "train":
                    train_rows.append(out_row)
                else:
                    val_rows.append(out_row)

    if not train_rows:
        raise ValueError("No train rows built.")
    if not val_rows:
        raise ValueError("No val rows built.")

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    write_csv(train_csv, train_rows, fieldnames)
    write_csv(val_csv, val_rows, fieldnames)

    summary = {
        "package_dir": str(package_dir),
        "labels_csv": str(labels_csv),
        "out_dir": str(out_dir),
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "image_root": str(image_root),
        "accepted_rows": len(accepted),
        "copied_images": copied,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "person_id_count": len(by_pid),
        "pid_map": pid_map,
        "segment_size": segment_size,
        "val_per_pid": val_per_pid,
        "skipped_missing": skipped_missing,
        "note": "Small manual fine-tune manifest. Validation camera IDs are time-segment labels, not real cameras.",
    }
    (out_dir / "manifest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train/val CSVs from a reviewed ReID annotation package.")
    parser.add_argument("--package-dir", default=str(DEFAULT_PACKAGE_DIR))
    parser.add_argument("--labels-csv", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--segment-size", type=int, default=30)
    parser.add_argument("--val-per-pid", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    package_dir = Path(args.package_dir).resolve()
    labels_csv = Path(args.labels_csv).resolve() if args.labels_csv else package_dir / "labels_filled.csv"
    summary = build_manifest(
        package_dir=package_dir,
        labels_csv=labels_csv,
        out_dir=Path(args.out_dir).resolve(),
        segment_size=args.segment_size,
        val_per_pid=args.val_per_pid,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
