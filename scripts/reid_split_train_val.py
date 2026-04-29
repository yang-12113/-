from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

from reid_identity_tools import (
    collect_identity_stats,
    has_pseudo_identity_note,
    row_identity_verified,
    safe_int,
    serialize_identity_stats,
    summarize_identity_stats,
)


LOGGER = logging.getLogger("reid_split_train_val")


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split ReID manifest into train/val by person_id.")
    parser.add_argument(
        "--input-csv",
        default=r"D:\orchard_farmer_group1\reid\data\manifests\reid_manifest.csv",
        help="Input manifest CSV."
    )
    parser.add_argument(
        "--train-csv",
        default=r"D:\orchard_farmer_group1\reid\data\splits\train.csv",
        help="Output train CSV."
    )
    parser.add_argument(
        "--val-csv",
        default=r"D:\orchard_farmer_group1\reid\data\splits\val.csv",
        help="Output val CSV."
    )
    parser.add_argument(
        "--stats-json",
        default=r"D:\orchard_farmer_group1\reid\data\splits\split_stats.json",
        help="Output split stats JSON."
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation identity ratio.")
    parser.add_argument("--min-samples-for-val", type=int, default=2, help="Only ids with >= this count can enter val.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    input_csv = Path(args.input_csv).resolve()
    train_csv = Path(args.train_csv).resolve()
    val_csv = Path(args.val_csv).resolve()
    stats_json = Path(args.stats_json).resolve()

    if not input_csv.exists():
        LOGGER.error("Input manifest not found: %s", input_csv)
        return 2

    with input_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    if not rows:
        LOGGER.error("Input manifest is empty: %s", input_csv)
        return 2

    required_columns = {"image_path", "person_id", "camera_id", "split"}
    missing_cols = sorted(required_columns - set(fieldnames))
    if missing_cols:
        LOGGER.error("Manifest missing required columns: %s", missing_cols)
        return 2

    rows_by_pid: dict[int, list[dict[str, object]]] = defaultdict(list)
    invalid_pid_rows = 0
    pseudo_identity_rows = 0
    explicit_verified_true_rows = 0
    explicit_verified_false_rows = 0

    for row in rows:
        pid = safe_int(row.get("person_id"), default=-1)
        if pid < 0:
            invalid_pid_rows += 1
            continue
        rows_by_pid[pid].append(dict(row))
        if has_pseudo_identity_note(row):
            pseudo_identity_rows += 1
        verified = row_identity_verified(row)
        if verified is True:
            explicit_verified_true_rows += 1
        elif verified is False:
            explicit_verified_false_rows += 1

    if not rows_by_pid:
        LOGGER.error("No valid person_id rows found in manifest.")
        return 2

    pid_stats = collect_identity_stats(rows)
    identity_summary = summarize_identity_stats(pid_stats)

    verified_manifest_present = explicit_verified_true_rows > 0 or explicit_verified_false_rows > 0
    verified_pid_ids = {
        pid
        for pid, item in pid_stats.items()
        if item["identity_verified_true_rows"] > 0
        or item["identity_verified_false_rows"] > 0
    }
    train_blocked_single_source_ids = sorted(
        pid for pid, item in pid_stats.items()
        if pid in verified_pid_ids and len(item["source_images"]) <= 1
    )
    val_ineligible_single_source_ids = sorted(
        pid for pid, item in pid_stats.items()
        if len(item["source_images"]) <= 1
    )
    val_ineligible_single_segment_ids = sorted(
        pid for pid, item in pid_stats.items()
        if len(item["source_segments"]) <= 1
    )
    val_ineligible_single_camera_ids = sorted(
        pid for pid, item in pid_stats.items()
        if len(item["real_camera_ids"]) <= 1
    )

    if pseudo_identity_rows > 0:
        LOGGER.error("Manifest still contains temp_pid_from=image_stem rows. Abort split.")
        return 2

    if explicit_verified_false_rows > 0:
        LOGGER.error("Manifest contains explicit identity_verified=0 rows. Refusing to split unverified detector crops into ReID train/val.")
        return 2

    if train_blocked_single_source_ids:
        LOGGER.error("Verified identity set still contains person_ids from only one source image: %s", train_blocked_single_source_ids[:10])
        return 2

    eligible_val_ids = [
        pid for pid, items in rows_by_pid.items()
        if len(items) >= args.min_samples_for_val
        and len(pid_stats[pid]["source_images"]) > 1
        and len(pid_stats[pid]["source_segments"]) > 1
        and len(pid_stats[pid]["real_camera_ids"]) > 1
    ]
    forced_train_ids = [pid for pid, items in rows_by_pid.items() if len(items) < args.min_samples_for_val]
    forced_train_ids.extend(
        pid for pid in rows_by_pid
        if pid not in forced_train_ids and pid not in eligible_val_ids
    )
    forced_train_ids = sorted(set(forced_train_ids))

    rng = random.Random(args.seed)
    rng.shuffle(eligible_val_ids)

    if len(eligible_val_ids) >= 1 and len(rows_by_pid) >= 2:
        target_val_id_count = max(1, round(len(eligible_val_ids) * args.val_ratio))
        target_val_id_count = min(target_val_id_count, len(eligible_val_ids))
    else:
        target_val_id_count = 0

    val_id_set = set(eligible_val_ids[:target_val_id_count])
    train_id_set = set(rows_by_pid.keys()) - val_id_set

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []

    for pid, items in rows_by_pid.items():
        target = "val" if pid in val_id_set else "train"
        for row in items:
            out_row = dict(row)
            out_row["split"] = target
            if target == "val":
                val_rows.append(out_row)
            else:
                train_rows.append(out_row)

    write_csv(train_csv, train_rows, fieldnames)
    write_csv(val_csv, val_rows, fieldnames)

    stats = {
        "input_csv": str(input_csv),
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "min_samples_for_val": args.min_samples_for_val,
        "manifest_rows_total": len(rows),
        "invalid_pid_rows": invalid_pid_rows,
        "pseudo_identity_rows": pseudo_identity_rows,
        "identity_verified_true_rows": explicit_verified_true_rows,
        "identity_verified_false_rows": explicit_verified_false_rows,
        "identity_summary": identity_summary,
        "unique_person_ids_total": len(rows_by_pid),
        "eligible_val_ids": len(eligible_val_ids),
        "forced_train_ids": len(forced_train_ids),
        "train_person_ids": len(train_id_set),
        "val_person_ids": len(val_id_set),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_only_singleton_ids": sum(1 for pid in forced_train_ids if pid in train_id_set),
        "id_overlap_count": len(train_id_set & val_id_set),
        "blocked_train_single_source_ids": train_blocked_single_source_ids,
        "val_ineligible_single_source_ids": val_ineligible_single_source_ids,
        "val_ineligible_single_segment_ids": val_ineligible_single_segment_ids,
        "val_ineligible_single_real_camera_ids": val_ineligible_single_camera_ids,
        "person_id_examples": serialize_identity_stats(pid_stats, limit=20),
    }

    ensure_parent(stats_json)
    stats_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    LOGGER.info("Split done. train_rows=%s | val_rows=%s", len(train_rows), len(val_rows))
    LOGGER.info("train_csv=%s", train_csv)
    LOGGER.info("val_csv=%s", val_csv)
    LOGGER.info("stats_json=%s", stats_json)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
