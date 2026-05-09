from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BUCKETS = [
    "single_clear",
    "trunk_occlusion",
    "back_or_side",
    "multi_person_cross",
    "small_far",
    "backlight",
    "motion_blur",
    "fp_scene",
]

FRAMES_DENSE_BUCKET_MAP = {
    "crowd": "multi_person_cross",
    "tiny": "small_far",
    "empty": "fp_scene",
    "normal": "single_clear",
    "close": "single_clear",
    "edge": "back_or_side",
}


def ensure_dirs(out_root: Path) -> None:
    (out_root / "buckets").mkdir(parents=True, exist_ok=True)
    for b in BUCKETS:
        (out_root / "buckets" / b).mkdir(parents=True, exist_ok=True)


def bbox_area_ratio(det: dict, w: int, h: int) -> float:
    x1, y1, x2, y2 = det["bbox_xyxy"]
    bw = max(0.0, float(x2) - float(x1))
    bh = max(0.0, float(y2) - float(y1))
    denom = max(1.0, float(w) * float(h))
    return (bw * bh) / denom


def edge_like(det: dict, w: int, h: int) -> bool:
    x1, y1, x2, y2 = det["bbox_xyxy"]
    return (
        float(x1) <= 0.05 * w or
        float(x2) >= 0.95 * w or
        float(y1) <= 0.05 * h or
        float(y2) >= 0.95 * h
    )


def choose_video_bucket(detections: list[dict], image_size: list[int]) -> tuple[str, str]:
    if not image_size or len(image_size) < 2:
        w, h = 1280, 720
    else:
        w, h = image_size[0], image_size[1]

    if not detections:
        return "fp_scene", "no_person_detection"

    if len(detections) >= 2:
        return "multi_person_cross", "two_or_more_person_detections"

    det = detections[0]
    area = bbox_area_ratio(det, w, h)
    if area <= 0.03:
        return "small_far", f"single_person_area_ratio={area:.4f}"
    if edge_like(det, w, h):
        return "back_or_side", "single_person_near_frame_edge"
    return "single_clear", f"single_person_area_ratio={area:.4f}"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    run = args.run_name

    orchard_json = root / "docs" / "predict_pack" / "current_candidate_conf030" / "orchard_video" / "video_detection.json"
    car_json = root / "docs" / "predict_pack" / "current_candidate_conf030" / "car_video" / "video_detection.json"
    frames_run_root = root / "runs" / f"{run}_frames_dense_conf030"

    required = [orchard_json, car_json, frames_run_root]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"required input missing: {p}")

    out_root = root / "docs" / "regression"
    ensure_dirs(out_root)

    rows: list[dict] = []

    def add_row(source: str, frame_or_file: str, predict_path: Path, bucket: str, note: str, source_path: str = ""):
        rows.append({
            "source": source,
            "sample_id": f"{source}::{frame_or_file}",
            "frame_or_file": frame_or_file,
            "predict_path": str(predict_path),
            "bucket": bucket,
            "review_status": "seeded",
            "note": note,
            "source_path": source_path,
        })

    orchard_records = load_json(orchard_json)
    for rec in orchard_records:
        frame_index = rec["frame_index"]
        detections = rec.get("detections", [])
        image_size = rec.get("image_size", [1280, 720])
        bucket, note = choose_video_bucket(detections, image_size)
        add_row(
            "orchard_video",
            f"frame_{int(frame_index):06d}",
            orchard_json,
            bucket,
            note,
            source_path="video_frame",
        )

    car_records = load_json(car_json)
    for rec in car_records:
        frame_index = rec["frame_index"]
        detections = rec.get("detections", [])
        image_size = rec.get("image_size", [1280, 720])
        bucket, note = choose_video_bucket(detections, image_size)
        add_row(
            "car_video",
            f"frame_{int(frame_index):06d}",
            car_json,
            bucket,
            note,
            source_path="video_frame",
        )

    for original_bucket, target_bucket in FRAMES_DENSE_BUCKET_MAP.items():
        bucket_dir = frames_run_root / original_bucket
        if not bucket_dir.exists():
            continue
        for img in sorted(bucket_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            add_row(
                "frames_dense",
                img.name,
                frames_run_root / "bucket_report.json",
                target_bucket,
                f"frames_dense_original_bucket={original_bucket}",
                source_path=str(img),
            )

    manifest_csv = out_root / "orchard_regression_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "source",
            "sample_id",
            "frame_or_file",
            "predict_path",
            "bucket",
            "review_status",
            "note",
            "source_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    bucket_counts = {b: 0 for b in BUCKETS}
    for r in rows:
        bucket_counts[r["bucket"]] += 1

    for b in BUCKETS:
        idx_csv = out_root / "buckets" / b / "index.csv"
        with idx_csv.open("w", newline="", encoding="utf-8-sig") as f:
            fieldnames = [
                "source",
                "sample_id",
                "frame_or_file",
                "predict_path",
                "bucket",
                "review_status",
                "note",
                "source_path",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                if r["bucket"] == b:
                    writer.writerow(r)

    readme = out_root / "README.md"
    readme.write_text(
        "\n".join([
            "# orchard regression seed pack",
            "",
            "- status: seeded_only",
            "- note: buckets are heuristic seeds, not final human verdicts.",
            "- required human labels later: fp / fn / ok / label_suspect",
            "",
            "## bucket counts",
            *[f"- {k}: {v}" for k, v in bucket_counts.items()],
            "",
            "## inputs",
            f"- orchard_video_json: {orchard_json}",
            f"- car_video_json: {car_json}",
            f"- frames_dense_bucket_root: {frames_run_root}",
        ]),
        encoding="utf-8",
    )

    summary = {
        "manifest_csv": str(manifest_csv),
        "readme": str(readme),
        "bucket_counts": bucket_counts,
        "row_count": len(rows),
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
