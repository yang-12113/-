from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def source_name(path_text: str) -> str:
    text = path_text.lower().replace("/", "\\")
    if "\\mars\\" in text:
        return "mars"
    if "\\market1501\\" in text or "\\market-1501" in text:
        return "market1501"
    if "\\msmt17" in text:
        return "msmt17"
    return "unknown"


def original_id(path_text: str) -> str:
    name = Path(path_text).name
    source = source_name(path_text)
    patterns = {
        "mars": [re.compile(r"^(\d{4})C\d+T", re.IGNORECASE)],
        "market1501": [re.compile(r"^([-\d]{4})_c\d", re.IGNORECASE)],
        "msmt17": [re.compile(r"^(\d{4})_", re.IGNORECASE)],
    }
    for pattern in patterns.get(source, []):
        match = pattern.search(name)
        if match:
            return match.group(1)
    return "unknown"


def identity_key(row: dict[str, str]) -> str:
    image_path = row.get("image_path", "")
    return f"{source_name(image_path)}:{original_id(image_path)}"


def is_market1501_junk(row: dict[str, str]) -> bool:
    image_path = str(row.get("image_path", ""))
    if source_name(image_path) != "market1501":
        return False
    token = original_id(image_path).strip().lower()
    return token in {"0000", "0", "-1", "-001"}


def split_report(name: str, rows: list[dict[str, str]], *, check_files: bool) -> dict[str, object]:
    pid_to_orig: dict[str, set[str]] = defaultdict(set)
    orig_to_pid: dict[str, set[str]] = defaultdict(set)
    source_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    camera_by_pid: dict[str, set[str]] = defaultdict(set)
    image_paths: list[str] = []
    missing_files: list[str] = []
    market1501_junk_rows: list[str] = []

    for row in rows:
        pid = str(row.get("person_id", ""))
        image_path = str(row.get("image_path", ""))
        key = identity_key(row)
        pid_to_orig[pid].add(key)
        orig_to_pid[key].add(pid)
        source_counts[source_name(image_path)] += 1
        split_counts[str(row.get("split", ""))] += 1
        camera_by_pid[pid].add(str(row.get("camera_id", "")))
        image_paths.append(image_path)
        if is_market1501_junk(row):
            market1501_junk_rows.append(image_path)
        if check_files and not Path(image_path).exists():
            missing_files.append(image_path)

    duplicate_images = [path for path, count in Counter(image_paths).items() if count > 1]
    pid_collisions = {pid: sorted(keys) for pid, keys in pid_to_orig.items() if len(keys) > 1}
    orig_multi_pids = {key: sorted(pids) for key, pids in orig_to_pid.items() if len(pids) > 1}
    single_camera_pids = [pid for pid, cams in camera_by_pid.items() if len(cams) <= 1]

    return {
        "name": name,
        "rows": len(rows),
        "person_ids": len(pid_to_orig),
        "source_local_original_ids": len(orig_to_pid),
        "source_counts": dict(source_counts),
        "split_counts": dict(split_counts),
        "duplicate_image_paths": len(duplicate_images),
        "duplicate_image_path_examples": duplicate_images[:20],
        "pid_collisions": len(pid_collisions),
        "pid_collision_examples": dict(list(pid_collisions.items())[:20]),
        "original_identity_to_multiple_pids": len(orig_multi_pids),
        "original_identity_to_multiple_pid_examples": dict(list(orig_multi_pids.items())[:20]),
        "single_camera_person_ids": len(single_camera_pids),
        "single_camera_person_id_examples": single_camera_pids[:20],
        "missing_files": len(missing_files),
        "missing_file_examples": missing_files[:20],
        "market1501_junk_rows": len(market1501_junk_rows),
        "market1501_junk_examples": market1501_junk_rows[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit a ReID train/val manifest for leakage and label collisions.")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--check-files", action="store_true", help="Check path existence without opening image contents.")
    args = parser.parse_args()

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    train_rows = read_rows(train_csv)
    val_rows = read_rows(val_csv)

    train_images = {str(row.get("image_path", "")) for row in train_rows}
    val_images = {str(row.get("image_path", "")) for row in val_rows}
    train_orig_by_source: dict[str, set[str]] = defaultdict(set)
    val_orig_by_source: dict[str, set[str]] = defaultdict(set)
    train_pid_to_orig: dict[str, set[str]] = defaultdict(set)
    val_pid_to_orig: dict[str, set[str]] = defaultdict(set)

    for row in train_rows:
        key = identity_key(row)
        train_orig_by_source[source_name(str(row.get("image_path", "")))].add(key)
        train_pid_to_orig[str(row.get("person_id", ""))].add(key)
    for row in val_rows:
        key = identity_key(row)
        val_orig_by_source[source_name(str(row.get("image_path", "")))].add(key)
        val_pid_to_orig[str(row.get("person_id", ""))].add(key)

    original_overlap_by_source = {
        source: len(train_orig_by_source[source] & val_orig_by_source[source])
        for source in sorted(set(train_orig_by_source) | set(val_orig_by_source))
    }
    train_val_pid_conflicts = []
    for pid in sorted(set(train_pid_to_orig) & set(val_pid_to_orig)):
        if train_pid_to_orig[pid] != val_pid_to_orig[pid]:
            train_val_pid_conflicts.append(
                {
                    "person_id": pid,
                    "train_original_ids": sorted(train_pid_to_orig[pid])[:10],
                    "val_original_ids": sorted(val_pid_to_orig[pid])[:10],
                }
            )

    report = {
        "train_csv": str(train_csv.resolve()),
        "val_csv": str(val_csv.resolve()),
        "train": split_report("train", train_rows, check_files=args.check_files),
        "val": split_report("val", val_rows, check_files=args.check_files),
        "train_val_image_path_overlap": len(train_images & val_images),
        "train_val_image_path_overlap_examples": sorted(train_images & val_images)[:20],
        "train_val_original_identity_overlap_by_source": original_overlap_by_source,
        "train_val_numeric_pid_conflicts": len(train_val_pid_conflicts),
        "train_val_numeric_pid_conflict_examples": train_val_pid_conflicts[:20],
    }

    blocking_errors = []
    if report["train_val_image_path_overlap"]:
        blocking_errors.append("train/val image_path overlap")
    if any(original_overlap_by_source.values()):
        blocking_errors.append("train/val source-local original identity overlap")
    if report["train"]["duplicate_image_paths"] or report["val"]["duplicate_image_paths"]:
        blocking_errors.append("duplicate image_path within split")
    if report["train"]["pid_collisions"] or report["val"]["pid_collisions"]:
        blocking_errors.append("person_id maps to multiple source-local identities")
    if report["train"]["original_identity_to_multiple_pids"] or report["val"]["original_identity_to_multiple_pids"]:
        blocking_errors.append("source-local identity maps to multiple person_id values")
    if report["train"]["missing_files"] or report["val"]["missing_files"]:
        blocking_errors.append("missing image files")
    if report["train"]["market1501_junk_rows"] or report["val"]["market1501_junk_rows"]:
        blocking_errors.append("Market1501 junk/distractor rows present")
    if report["train_val_numeric_pid_conflicts"]:
        blocking_errors.append("train/val numeric person_id conflicts")

    report["blocking_errors"] = blocking_errors
    report["ok_for_training"] = not blocking_errors

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("ok_for_training", "blocking_errors")}, ensure_ascii=False, indent=2))
    return 0 if report["ok_for_training"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
