from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def safe_int(value: object, default: int = -1) -> int:
    try:
        text = str(value).strip()
        if not text:
            return default
        return int(float(text))
    except Exception:
        return default


def source_name(path_text: str, row: dict[str, str] | None = None) -> str:
    if row and row.get("source_label"):
        label = str(row.get("source_label", "")).strip().lower()
        if label:
            return label
    text = path_text.lower().replace("/", "\\")
    if "\\mars\\" in text:
        return "mars"
    if "\\market1501\\" in text or "\\market-1501" in text:
        return "market1501"
    if "\\msmt17" in text:
        return "msmt17_mirror"
    return "unknown"


def original_id(path_text: str, row: dict[str, str] | None = None) -> str:
    name = Path(path_text).name
    source = source_name(path_text, row)
    if source == "mars":
        match = re.search(r"^(\d+)C", name, re.I)
        if match:
            return match.group(1)
    if source == "market1501":
        match = re.search(r"^([-\d]{4})_c\d", name, re.I)
        if match:
            return match.group(1)
    if source == "msmt17_mirror":
        match = re.search(r"^(\d{4})_", name, re.I)
        if match:
            return match.group(1)
    note = str(row.get("note", "")) if row else ""
    matches = re.findall(r"original_pid=([-\d]+)", note)
    if matches:
        return matches[0]
    return str(row.get("person_id", "unknown")) if row else "unknown"


def is_market1501_junk(row: dict[str, str]) -> bool:
    if source_name(str(row.get("image_path", "")), row) != "market1501":
        return False
    token = original_id(str(row.get("image_path", "")), row).strip().lower()
    return token in {"0000", "0", "-1", "-001"}


def stats(values: list[int]) -> dict[str, float | int]:
    values = sorted(values)
    if not values:
        return {"count": 0, "min": 0, "median": 0, "p90": 0, "max": 0}
    return {
        "count": len(values),
        "min": values[0],
        "median": values[len(values) // 2] if len(values) % 2 else (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2,
        "p90": values[min(len(values) - 1, int(round((len(values) - 1) * 0.90)))],
        "max": values[-1],
    }


def split_source_summary(rows: list[dict[str, str]], *, split_name: str) -> dict[str, object]:
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_source[source_name(str(row.get("image_path", "")), row)].append(row)

    payload: dict[str, object] = {}
    for source, items in sorted(by_source.items()):
        pid_counts: Counter[str] = Counter(str(row.get("person_id", "")) for row in items)
        pid_cameras: dict[str, set[str]] = defaultdict(set)
        pid_orig: dict[str, set[str]] = defaultdict(set)
        orig_pid: dict[str, set[str]] = defaultdict(set)
        split_counts: Counter[str] = Counter()
        notes: Counter[str] = Counter()
        market1501_junk = 0
        for row in items:
            pid = str(row.get("person_id", ""))
            image_path = str(row.get("image_path", ""))
            orig_key = f"{source}:{original_id(image_path, row)}"
            pid_cameras[pid].add(str(row.get("camera_id", "")))
            pid_orig[pid].add(orig_key)
            orig_pid[orig_key].add(pid)
            split_counts[str(row.get("split", ""))] += 1
            note = str(row.get("note", ""))
            if "mirror_experimental" in note:
                notes["mirror_experimental"] += 1
            if "public_reid_dataset" in note:
                notes["public_reid_dataset"] += 1
            if is_market1501_junk(row):
                market1501_junk += 1

        low_sample = {pid: count for pid, count in pid_counts.items() if count < 4}
        single_camera = [pid for pid, cams in pid_cameras.items() if len(cams) <= 1]
        payload[source] = {
            "rows": len(items),
            "person_ids": len(pid_counts),
            "camera_ids": len({str(row.get("camera_id", "")) for row in items}),
            "split_counts": dict(split_counts),
            "per_pid_sample_stats": stats(list(pid_counts.values())),
            "ids_with_less_than_num_instances_4": len(low_sample),
            "ids_with_less_than_num_instances_4_examples": dict(list(sorted(low_sample.items(), key=lambda kv: (kv[1], kv[0])))[:20]),
            "single_camera_person_ids": len(single_camera),
            "single_camera_examples": single_camera[:20],
            "pid_to_multiple_original_ids": sum(1 for v in pid_orig.values() if len(v) > 1),
            "original_id_to_multiple_pids": sum(1 for v in orig_pid.values() if len(v) > 1),
            "note_counts": dict(notes),
            "market1501_junk_rows": market1501_junk,
        }
    return payload


def source_overlap(train_rows: list[dict[str, str]], val_rows: list[dict[str, str]]) -> dict[str, int]:
    train: dict[str, set[str]] = defaultdict(set)
    val: dict[str, set[str]] = defaultdict(set)
    for row in train_rows:
        source = source_name(str(row.get("image_path", "")), row)
        train[source].add(f"{source}:{original_id(str(row.get('image_path', '')), row)}")
    for row in val_rows:
        source = source_name(str(row.get("image_path", "")), row)
        val[source].add(f"{source}:{original_id(str(row.get('image_path', '')), row)}")
    return {source: len(train[source] & val[source]) for source in sorted(set(train) | set(val))}


def sample_images(rows: list[dict[str, str]], *, sample_per_source_split: int, seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        buckets[(source_name(str(row.get("image_path", "")), row), str(row.get("split", "")))].append(row)

    report: dict[str, object] = {}
    for (source, split), items in sorted(buckets.items()):
        sample = list(items)
        if len(sample) > sample_per_source_split:
            sample = rng.sample(sample, sample_per_source_split)
        unreadable = []
        dims = []
        aspect = []
        for row in sample:
            image_path = str(row.get("image_path", ""))
            img = cv2.imread(image_path)
            if img is None:
                unreadable.append(image_path)
                continue
            h, w = img.shape[:2]
            dims.append((w, h))
            if h > 0:
                aspect.append(w / h)
        widths = [w for w, _h in dims]
        heights = [h for _w, h in dims]
        report[f"{source}:{split or 'unknown'}"] = {
            "source_rows": len(items),
            "sampled": len(sample),
            "readable": len(dims),
            "unreadable": len(unreadable),
            "unreadable_examples": unreadable[:20],
            "width_stats": stats(widths),
            "height_stats": stats(heights),
            "aspect_ratio_stats": {
                "count": len(aspect),
                "min": min(aspect) if aspect else 0,
                "median": sorted(aspect)[len(aspect) // 2] if aspect else 0,
                "max": max(aspect) if aspect else 0,
            },
            "very_small_sample_count": sum(1 for w, h in dims if w < 24 or h < 48),
            "extreme_aspect_sample_count": sum(1 for a in aspect if a < 0.18 or a > 0.90),
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep audit ReID train/val manifest quality without heavy image loading.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--sample-per-source-split", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260426)
    args = parser.parse_args()

    train_rows = read_rows(Path(args.train_csv))
    val_rows = read_rows(Path(args.val_csv))
    all_rows = train_rows + val_rows
    train_images = {str(row.get("image_path", "")) for row in train_rows}
    val_images = {str(row.get("image_path", "")) for row in val_rows}

    report = {
        "train_csv": str(Path(args.train_csv).resolve()),
        "val_csv": str(Path(args.val_csv).resolve()),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_val_image_path_overlap": len(train_images & val_images),
        "train_val_original_identity_overlap_by_source": source_overlap(train_rows, val_rows),
        "train_by_source": split_source_summary(train_rows, split_name="train"),
        "val_by_source": split_source_summary(val_rows, split_name="val"),
        "image_sample_audit": sample_images(all_rows, sample_per_source_split=args.sample_per_source_split, seed=args.seed),
        "risk_flags": [],
    }

    risk_flags: list[str] = []
    if report["train_val_image_path_overlap"]:
        risk_flags.append("blocking: train/val image path overlap")
    if any(report["train_val_original_identity_overlap_by_source"].values()):
        risk_flags.append("blocking: train/val original identity overlap")
    for source, item in report["train_by_source"].items():
        if item.get("market1501_junk_rows"):
            risk_flags.append(f"blocking: {source} has Market1501 junk rows in train")
        if item["ids_with_less_than_num_instances_4"]:
            risk_flags.append(f"warning: {source} has train IDs with <4 images; RandomIdentitySampler may repeat samples")
        if item["single_camera_person_ids"]:
            risk_flags.append(f"warning: {source} has single-camera train IDs")
        if item["note_counts"].get("mirror_experimental"):
            risk_flags.append(f"warning: {source} is marked mirror_experimental")
    for source, item in report["val_by_source"].items():
        if item.get("market1501_junk_rows"):
            risk_flags.append(f"blocking: {source} has Market1501 junk rows in val")
    for key, item in report["image_sample_audit"].items():
        if item["unreadable"]:
            risk_flags.append(f"blocking: unreadable sampled images in {key}")
        if item["very_small_sample_count"]:
            risk_flags.append(f"warning: very small sampled crops in {key}")
        if item["extreme_aspect_sample_count"]:
            risk_flags.append(f"warning: extreme aspect sampled crops in {key}")

    report["risk_flags"] = risk_flags
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"risk_flags": risk_flags, "out_json": str(out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
