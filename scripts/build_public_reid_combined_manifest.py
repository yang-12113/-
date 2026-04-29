from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"D:\orchard_farmer_group1")
DEFAULT_OUT = ROOT / "reid" / "data" / "external_warmup" / "market_mars_balanced64"
DATASETS = [
    {
        "name": "mars",
        "train_csv": ROOT / "reid" / "data" / "external_warmup" / "mars_imageized" / "train.csv",
        "val_csv": ROOT / "reid" / "data" / "external_warmup" / "mars_imageized" / "val.csv",
        "pid_offset": 0,
        "camera_offset": 0,
    },
    {
        "name": "market1501",
        "train_csv": ROOT / "reid" / "data" / "external_warmup" / "market1501" / "train.csv",
        "val_csv": ROOT / "reid" / "data" / "external_warmup" / "market1501" / "val.csv",
        "pid_offset": 100000,
        "camera_offset": 100,
    },
]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def remap_row(row: dict[str, str], dataset: dict[str, object], *, split: str) -> dict[str, str]:
    out = dict(row)
    old_pid = int(float(str(row.get("person_id", -1))))
    old_cam = int(float(str(row.get("camera_id", 0)))) if str(row.get("camera_id", "")).strip() else 0
    out["person_id"] = str(int(dataset["pid_offset"]) + old_pid)
    out["camera_id"] = str(int(dataset["camera_offset"]) + old_cam)
    out["split"] = split or row.get("split", "")
    note = row.get("note", "")
    extra = f"public_reid_dataset={dataset['name']}; original_pid={old_pid}; original_camera_id={old_cam}"
    out["note"] = f"{note}; {extra}".strip("; ")
    out["source_label"] = dataset["name"]
    if not out.get("source_image"):
        out["source_image"] = row.get("image_path", "")
    return out


def balanced_sample(rows: list[dict[str, str]], max_per_pid: int) -> list[dict[str, str]]:
    if max_per_pid <= 0:
        return rows
    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_pid[str(row.get("person_id"))].append(row)

    selected: list[dict[str, str]] = []
    for pid in sorted(by_pid.keys(), key=lambda x: int(float(x))):
        items = sorted(by_pid[pid], key=lambda r: str(r.get("image_path", "")).lower())
        if len(items) <= max_per_pid:
            chosen = items
        else:
            # Evenly sample across the sorted tracklet/image order to reduce redundant adjacent frames.
            idxs = [round(i * (len(items) - 1) / (max_per_pid - 1)) for i in range(max_per_pid)]
            chosen = [items[i] for i in idxs]
        selected.extend(chosen)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a combined public ReID warm-up manifest from local MARS and Market-1501 CSVs.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max-train-images-per-id", type=int, default=64)
    parser.add_argument("--max-val-gallery-per-id", type=int, default=64)
    parser.add_argument("--include-msmt17", action="store_true", help="Include local MSMT17 mirror manifest if available.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    datasets = list(DATASETS)
    if args.include_msmt17:
        datasets.append(
            {
                "name": "msmt17_mirror",
                "train_csv": ROOT / "reid" / "data" / "external_warmup" / "msmt17_mirror" / "train.csv",
                "val_csv": ROOT / "reid" / "data" / "external_warmup" / "msmt17_mirror" / "val.csv",
                "pid_offset": 0,
                "camera_offset": 0,
            }
        )
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    summary = {
        "out_dir": str(out_dir),
        "max_train_images_per_id": args.max_train_images_per_id,
        "max_val_gallery_per_id": args.max_val_gallery_per_id,
        "datasets": [],
    }

    for dataset in datasets:
        raw_train = read_rows(Path(dataset["train_csv"]))
        raw_val = read_rows(Path(dataset["val_csv"]))
        if fieldnames is None:
            fieldnames = list(raw_train[0].keys())
        remapped_train = [remap_row(r, dataset, split=r.get("split", "train") or "train") for r in raw_train]
        remapped_train = balanced_sample(remapped_train, args.max_train_images_per_id)

        # Keep validation manageable while preserving all query rows and a bounded gallery per identity.
        val_by_pid_split: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        for r in raw_val:
            split = r.get("split", "") or "gallery"
            rr = remap_row(r, dataset, split=split)
            val_by_pid_split[(rr["person_id"], split)].append(rr)
        remapped_val = []
        for (pid, split), items in sorted(val_by_pid_split.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
            items = sorted(items, key=lambda r: str(r.get("image_path", "")).lower())
            if split == "gallery" and len(items) > args.max_val_gallery_per_id:
                idxs = [round(i * (len(items) - 1) / (args.max_val_gallery_per_id - 1)) for i in range(args.max_val_gallery_per_id)]
                items = [items[i] for i in idxs]
            remapped_val.extend(items)

        train_rows.extend(remapped_train)
        val_rows.extend(remapped_val)
        summary["datasets"].append(
            {
                "name": dataset["name"],
                "raw_train_rows": len(raw_train),
                "raw_val_rows": len(raw_val),
                "combined_train_rows": len(remapped_train),
                "combined_val_rows": len(remapped_val),
                "pid_offset": dataset["pid_offset"],
                "camera_offset": dataset["camera_offset"],
            }
        )

    if fieldnames is None:
        raise RuntimeError("No input rows found.")
    train_rows.sort(key=lambda r: (int(float(r["person_id"])), str(r.get("image_path", "")).lower()))
    val_rows.sort(key=lambda r: (int(float(r["person_id"])), str(r.get("split", "")), str(r.get("image_path", "")).lower()))

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    write_rows(train_csv, fieldnames, train_rows)
    write_rows(val_csv, fieldnames, val_rows)

    summary.update(
        {
            "train_csv": str(train_csv),
            "val_csv": str(val_csv),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "train_ids": len({r["person_id"] for r in train_rows}),
            "val_ids": len({r["person_id"] for r in val_rows}),
            "note": "Public ReID warm-up only. Do not treat this as orchard identity fine-tuning.",
        }
    )
    summary_path = out_dir / "combined_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
