from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


ROOT = Path(r"D:\orchard_farmer_group1")
DEFAULT_OUT = ROOT / "reid" / "data" / "external_warmup" / "mars_heavy512_market96_msmt96_clean_eval_20260426"


DATASETS = [
    {
        "name": "mars",
        "train_csv": ROOT / "reid" / "data" / "external_warmup" / "mars_imageized" / "train.csv",
        "val_csv": ROOT / "reid" / "data" / "external_warmup" / "mars_imageized" / "val.csv",
        "pid_offset": 0,
        "val_pid_offset": 300000,
        "camera_offset": 0,
        "default_train_cap": 512,
    },
    {
        "name": "market1501",
        "train_csv": ROOT / "reid" / "data" / "external_warmup" / "market1501" / "train.csv",
        "val_csv": ROOT / "reid" / "data" / "external_warmup" / "market1501" / "val.csv",
        "pid_offset": 100000,
        "val_pid_offset": 400000,
        "camera_offset": 100,
        "default_train_cap": 96,
    },
    {
        "name": "msmt17_mirror",
        "train_csv": ROOT / "reid" / "data" / "external_warmup" / "msmt17_mirror" / "train.csv",
        "val_csv": ROOT / "reid" / "data" / "external_warmup" / "msmt17_mirror" / "val.csv",
        "pid_offset": 0,
        "val_pid_offset": 500000,
        "camera_offset": 0,
        "default_train_cap": 96,
    },
]

ORIG_ID_PATTERNS = [
    re.compile(r"^(\d+)_c", re.IGNORECASE),
    re.compile(r"^(\d+)C", re.IGNORECASE),
]


def source_name(row: dict[str, str], dataset_name: str | None = None) -> str:
    if dataset_name:
        return dataset_name
    label = str(row.get("source_label") or "").strip().lower()
    if label:
        return label
    text = str(row.get("image_path") or "").lower().replace("/", "\\")
    if "\\market1501\\" in text or "\\market-1501" in text:
        return "market1501"
    if "\\mars\\" in text:
        return "mars"
    if "\\msmt17" in text:
        return "msmt17_mirror"
    return "unknown"


def filename_original_id(row: dict[str, str]) -> str:
    filename = Path(str(row.get("image_path", ""))).name
    for pattern in ORIG_ID_PATTERNS:
        match = pattern.search(filename)
        if match:
            return match.group(1)
    return str(row.get("person_id", ""))


def is_market1501_junk(row: dict[str, str], dataset_name: str | None = None) -> bool:
    if source_name(row, dataset_name) != "market1501":
        return False
    token = filename_original_id(row).strip().lower()
    return token in {"0000", "0", "-1", "-001"}


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_int(value: object, default: int = 0) -> int:
    try:
        text = str(value).strip()
        if not text:
            return default
        return int(float(text))
    except Exception:
        return default


def row_sort_key(row: dict[str, str]) -> tuple[str, int, str]:
    # Keep temporal frame order where filenames encode it, while still being stable.
    return (
        str(row.get("source_label") or row.get("split") or ""),
        parse_int(row.get("frame_index"), default=-1),
        str(row.get("image_path", "")).lower(),
    )


def original_identity_key(row: dict[str, str]) -> str:
    """Return a source-local original identity key for leakage checks.

    The source manifests may remap train and query/gallery IDs independently.
    For leakage auditing, the filename identity token is more reliable than the
    already-remapped CSV person_id.
    """
    source = source_name(row)
    return f"{source}:{filename_original_id(row)}"


def balanced_sample(rows: list[dict[str, str]], max_per_pid: int) -> list[dict[str, str]]:
    if max_per_pid <= 0:
        return rows
    by_pid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_pid[str(row.get("person_id"))].append(row)

    selected: list[dict[str, str]] = []
    for pid in sorted(by_pid.keys(), key=lambda x: parse_int(x)):
        items = sorted(by_pid[pid], key=row_sort_key)
        if len(items) <= max_per_pid:
            chosen = items
        elif max_per_pid == 1:
            chosen = [items[len(items) // 2]]
        else:
            # Even sampling keeps long-video MARS pose/time coverage without taking
            # all adjacent frames from the same tracklet.
            idxs = [round(i * (len(items) - 1) / (max_per_pid - 1)) for i in range(max_per_pid)]
            chosen = [items[i] for i in idxs]
        selected.extend(chosen)
    return selected


def remap_row(row: dict[str, str], dataset: dict[str, object], *, split: str, pid_offset_key: str = "pid_offset") -> dict[str, str]:
    out = dict(row)
    old_pid = parse_int(row.get("person_id"), default=-1)
    old_cam = parse_int(row.get("camera_id"), default=0)
    source_original_pid = filename_original_id(row)
    out["person_id"] = str(int(dataset[pid_offset_key]) + old_pid)
    out["camera_id"] = str(int(dataset["camera_offset"]) + old_cam)
    out["split"] = split or row.get("split", "")
    out["source_label"] = str(dataset["name"])
    if not out.get("source_image"):
        out["source_image"] = row.get("image_path", "")
    note = row.get("note", "")
    extra = (
        f"public_reid_dataset={dataset['name']}; "
        f"source_original_pid={source_original_pid}; "
        f"remapped_input_pid={old_pid}; "
        f"original_camera_id={old_cam}; mars_heavy_recipe=20260426"
    )
    out["note"] = f"{note}; {extra}".strip("; ")
    return out


def per_pid_stats(rows: list[dict[str, str]]) -> dict[str, object]:
    by_pid: dict[str, int] = defaultdict(int)
    for row in rows:
        by_pid[str(row.get("person_id"))] += 1
    counts = sorted(by_pid.values())
    if not counts:
        return {"ids": 0, "min": 0, "median": 0, "max": 0, "rows": 0}
    return {
        "rows": len(rows),
        "ids": len(counts),
        "min": counts[0],
        "median": counts[len(counts) // 2] if len(counts) % 2 else (counts[len(counts) // 2 - 1] + counts[len(counts) // 2]) / 2,
        "max": counts[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a MARS-heavy public ReID manifest for video-aware x0.25 training.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--mars-cap", type=int, default=512)
    parser.add_argument("--market-cap", type=int, default=96)
    parser.add_argument("--msmt-cap", type=int, default=96)
    parser.add_argument("--max-val-gallery-per-id", type=int, default=16)
    parser.add_argument(
        "--zero-cap-means-exclude",
        action="store_true",
        help="Treat a dataset train cap of 0 as an explicit source exclusion. "
        "Without this flag, cap<=0 keeps all rows for backward compatibility.",
    )
    parser.add_argument(
        "--include-market1501-junk",
        action="store_true",
        help="Keep Market1501 0000/-1 junk rows. Default is to exclude them from train/query/gallery.",
    )
    parser.add_argument(
        "--allow-val-train-original-id-overlap",
        action="store_true",
        help="Do not filter query/gallery rows whose source-local original ID also appears in training.",
    )
    args = parser.parse_args()

    cap_by_name = {
        "mars": int(args.mars_cap),
        "market1501": int(args.market_cap),
        "msmt17_mirror": int(args.msmt_cap),
    }
    out_dir = Path(args.out_dir)

    fieldnames: list[str] | None = None
    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    summary: dict[str, object] = {
        "out_dir": str(out_dir),
        "recipe": "mars_heavy_videoaware_public_reid_20260426",
        "caps": {
            "mars": args.mars_cap,
            "market1501": args.market_cap,
            "msmt17_mirror": args.msmt_cap,
            "max_val_gallery_per_id": args.max_val_gallery_per_id,
        },
        "datasets": [],
        "note": "Public ReID warm-up only. This is not orchard true-identity fine-tuning.",
    }

    for dataset in DATASETS:
        name = str(dataset["name"])
        if args.zero_cap_means_exclude and cap_by_name[name] <= 0:
            summary["datasets"].append(
                {
                    "name": name,
                    "excluded": True,
                    "train_cap": cap_by_name[name],
                    "reason": "zero cap with --zero-cap-means-exclude",
                }
            )
            continue
        raw_train = read_rows(Path(dataset["train_csv"]))
        raw_val = read_rows(Path(dataset["val_csv"]))
        if fieldnames is None:
            fieldnames = list(raw_train[0].keys())

        skipped_train_market_junk = 0
        filtered_train: list[dict[str, str]] = []
        for row in raw_train:
            if not args.include_market1501_junk and is_market1501_junk(row, name):
                skipped_train_market_junk += 1
                continue
            filtered_train.append(row)

        remapped_train = [remap_row(r, dataset, split=r.get("split", "train") or "train") for r in filtered_train]
        sampled_train = balanced_sample(remapped_train, cap_by_name[name])
        train_original_ids = {original_identity_key(r) for r in remapped_train}

        val_by_pid_split: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
        skipped_val_train_orig_id_overlap = 0
        skipped_val_market_junk = 0
        for row in raw_val:
            if not args.include_market1501_junk and is_market1501_junk(row, name):
                skipped_val_market_junk += 1
                continue
            split = row.get("split", "") or "gallery"
            rr = remap_row(row, dataset, split=split, pid_offset_key="val_pid_offset")
            if not args.allow_val_train_original_id_overlap and original_identity_key(rr) in train_original_ids:
                skipped_val_train_orig_id_overlap += 1
                continue
            val_by_pid_split[(rr["person_id"], split)].append(rr)

        sampled_val: list[dict[str, str]] = []
        for (pid, split), items in sorted(val_by_pid_split.items(), key=lambda kv: (parse_int(kv[0][0]), kv[0][1])):
            items = sorted(items, key=row_sort_key)
            # Keep all query rows bounded enough by source manifests; cap gallery
            # to keep torchreid evaluation time reasonable on local GPU.
            if split == "gallery" and len(items) > args.max_val_gallery_per_id:
                items = balanced_sample(items, args.max_val_gallery_per_id)
            sampled_val.extend(items)

        train_rows.extend(sampled_train)
        val_rows.extend(sampled_val)
        summary["datasets"].append(
            {
                "name": name,
                "train_cap": cap_by_name[name],
                "raw_train": per_pid_stats(raw_train),
                "sampled_train": per_pid_stats(sampled_train),
                "raw_val_rows": len(raw_val),
                "sampled_val_rows": len(sampled_val),
                "skipped_train_market1501_junk_rows": skipped_train_market_junk,
                "skipped_val_market1501_junk_rows": skipped_val_market_junk,
                "skipped_val_train_original_id_overlap_rows": skipped_val_train_orig_id_overlap,
                "train_pid_offset": dataset["pid_offset"],
                "val_pid_offset": dataset["val_pid_offset"],
                "camera_offset": dataset["camera_offset"],
            }
        )

    if fieldnames is None:
        raise RuntimeError("No source rows found.")

    train_rows.sort(key=lambda r: (parse_int(r["person_id"]), row_sort_key(r)))
    val_rows.sort(key=lambda r: (parse_int(r["person_id"]), str(r.get("split", "")), row_sort_key(r)))

    train_csv = out_dir / "train.csv"
    val_csv = out_dir / "val.csv"
    write_rows(train_csv, fieldnames, train_rows)
    write_rows(val_csv, fieldnames, val_rows)

    summary.update(
        {
            "train_csv": str(train_csv),
            "val_csv": str(val_csv),
            "train": per_pid_stats(train_rows),
            "val_rows": len(val_rows),
            "val_ids": len({r["person_id"] for r in val_rows}),
        }
    )
    summary_path = out_dir / "combined_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
