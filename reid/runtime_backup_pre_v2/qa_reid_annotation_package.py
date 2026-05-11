import argparse
import csv
import json
import logging
logger = logging.getLogger(__name__)
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE_DIR = PROJECT_ROOT / "reid" / "annotation_packages" / "orchard_reid_round1_20260425"
REQUIRED_COLUMNS = {
    "row_id",
    "review_status",
    "person_id",
    "ignore_reason",
    "crop_rel_path",
    "source_video",
    "source_result_dir",
    "frame_index",
    "bbox_xyxy",
    "runtime_identity_id",
    "track_id",
}
ACCEPT_STATUSES = {"accept", "accepted", "keep", "use"}
IGNORE_STATUSES = {"ignore", "ignored", "uncertain", "reject", "rejected"}
MIN_ACCEPTED_ROWS_PER_PERSON_ID = 3
MIN_TIME_SEGMENTS_PER_PERSON_ID = 2
MIN_TRAINABLE_PERSON_IDS = 2


def _read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_bbox(text):
    try:
        val = json.loads(text)
        if isinstance(val, list) and len(val) == 4:
            return [float(x) for x in val]
    except Exception as e:
        logger.debug("bbox parse error: %s", e)
    return None


def _bbox_iou(a, b):
    if not a or not b:
        return 0.0
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _is_accept(row):
    return str(row.get("review_status", "")).strip().lower() in ACCEPT_STATUSES


def run_qa(package_dir, labels_csv, out_json):
    package_dir = Path(package_dir)
    labels_csv = Path(labels_csv)
    rows = _read_csv(labels_csv)
    errors = []
    warnings = []
    training_blockers = []
    pending = []

    if rows:
        missing = sorted(REQUIRED_COLUMNS - set(rows[0].keys()))
        if missing:
            errors.append({"type": "missing_columns", "columns": missing})

    accepted = []
    ignored = []
    for row in rows:
        row_id = row.get("row_id")
        status = str(row.get("review_status", "")).strip().lower()
        person_id = str(row.get("person_id", "")).strip()
        crop_path = package_dir / str(row.get("crop_rel_path", ""))
        if not crop_path.exists():
            errors.append({"type": "missing_crop", "row_id": row_id, "path": str(crop_path)})
        if not status:
            pending.append(row_id)
            continue
        if status in ACCEPT_STATUSES:
            if not person_id:
                errors.append({"type": "accepted_without_person_id", "row_id": row_id})
            else:
                accepted.append(row)
        elif status in IGNORE_STATUSES:
            ignored.append(row)
            if not str(row.get("ignore_reason", "")).strip():
                warnings.append({"type": "ignored_without_reason", "row_id": row_id})
        else:
            errors.append({"type": "unknown_review_status", "row_id": row_id, "status": status})

    by_pid = defaultdict(list)
    by_pid_source = defaultdict(set)
    by_pid_segment = defaultdict(set)
    for row in accepted:
        pid = row["person_id"].strip()
        by_pid[pid].append(row)
        by_pid_source[pid].add(str(row.get("source_video", "")))
        by_pid_segment[pid].add(f"{row.get('source_video')}::{int(row.get('frame_index', 0)) // 30}")

    for pid, group in sorted(by_pid.items()):
        if len(group) < MIN_ACCEPTED_ROWS_PER_PERSON_ID:
            warnings.append({"type": "person_id_few_samples", "person_id": pid, "accepted_rows": len(group)})
            training_blockers.append(
                {
                    "type": "person_id_too_few_samples_for_training",
                    "person_id": pid,
                    "accepted_rows": len(group),
                    "min_required": MIN_ACCEPTED_ROWS_PER_PERSON_ID,
                }
            )
        if len(by_pid_source[pid]) < 2:
            warnings.append({"type": "person_id_single_source_video", "person_id": pid, "sources": sorted(by_pid_source[pid])})
        if len(by_pid_segment[pid]) < MIN_TIME_SEGMENTS_PER_PERSON_ID:
            warnings.append({"type": "person_id_single_time_segment", "person_id": pid})
            training_blockers.append(
                {
                    "type": "person_id_too_few_time_segments_for_training",
                    "person_id": pid,
                    "time_segments": len(by_pid_segment[pid]),
                    "min_required": MIN_TIME_SEGMENTS_PER_PERSON_ID,
                }
            )

    trainable_pids = [
        pid
        for pid, group in by_pid.items()
        if len(group) >= MIN_ACCEPTED_ROWS_PER_PERSON_ID
        and len(by_pid_segment[pid]) >= MIN_TIME_SEGMENTS_PER_PERSON_ID
    ]
    if len(trainable_pids) < MIN_TRAINABLE_PERSON_IDS:
        training_blockers.append(
            {
                "type": "too_few_trainable_person_ids",
                "trainable_person_id_count": len(trainable_pids),
                "min_required": MIN_TRAINABLE_PERSON_IDS,
                "trainable_person_ids": sorted(trainable_pids),
            }
        )
    if accepted and len(by_pid) / max(1, len(accepted)) > 0.4:
        training_blockers.append(
            {
                "type": "identity_fragmentation_suspected",
                "person_id_count": len(by_pid),
                "accepted_rows": len(accepted),
                "ratio": len(by_pid) / max(1, len(accepted)),
                "hint": "Same real person should keep the same person_id across frames. Do not create a new person_id for each row.",
            }
        )

    by_frame_pid = defaultdict(list)
    for row in accepted:
        key = (row.get("source_video"), int(row.get("frame_index", 0)), row.get("person_id", "").strip())
        by_frame_pid[key].append(row)
    for (source_video, frame_index, pid), group in by_frame_pid.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                iou = _bbox_iou(_parse_bbox(group[i].get("bbox_xyxy", "")), _parse_bbox(group[j].get("bbox_xyxy", "")))
                if iou < 0.5:
                    errors.append(
                        {
                            "type": "same_frame_same_person_spatial_conflict",
                            "source_video": source_video,
                            "frame_index": frame_index,
                            "person_id": pid,
                            "row_id_a": group[i].get("row_id"),
                            "row_id_b": group[j].get("row_id"),
                            "iou": iou,
                        }
                    )

    status_counts = defaultdict(int)
    for row in rows:
        status_counts[str(row.get("review_status", "")).strip().lower() or "pending"] += 1

    payload = {
        "package_dir": str(package_dir),
        "labels_csv": str(labels_csv),
        "rows": len(rows),
        "status_counts": dict(sorted(status_counts.items())),
        "accepted_rows": len(accepted),
        "ignored_rows": len(ignored),
        "pending_rows": len(pending),
        "person_id_count": len(by_pid),
        "person_id_counts": {pid: len(group) for pid, group in sorted(by_pid.items())},
        "errors": errors,
        "warnings": warnings,
        "training_blockers": training_blockers,
        "trainable_person_ids": sorted(trainable_pids),
        "ok_for_training": len(errors) == 0 and len(training_blockers) == 0 and len(accepted) > 0 and len(pending) == 0,
        "note": "Training readiness requires true identities with repeated samples across time segments. Do not create a new person_id for every row.",
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main():
    ap = argparse.ArgumentParser(description="QA a reviewed orchard ReID annotation package.")
    ap.add_argument("--package-dir", default=str(DEFAULT_PACKAGE_DIR))
    ap.add_argument("--labels-csv", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    package_dir = Path(args.package_dir)
    labels_csv = Path(args.labels_csv) if args.labels_csv else package_dir / "labels_template.csv"
    out_json = Path(args.out_json) if args.out_json else package_dir / "qa_report.json"
    payload = run_qa(package_dir, labels_csv, out_json)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if len(payload["errors"]) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
