from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "reid" / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from obstacle_sidecar import risk_zone_from_boxes  # noqa: E402


@dataclass(frozen=True)
class Candidate:
    name: str
    model: str
    task: str
    imgsz: int
    every_n: int
    roi_y_start_ratio: float
    conf: float
    iou: float


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * pct))))
    return float(ordered[index])


def find_recent_raw_videos(root: Path, limit: int = 3) -> list[Path]:
    result_root = root / "reid" / "runtime" / "results"
    if not result_root.exists():
        return []
    videos = [p for p in result_root.rglob("live_raw.mp4") if p.is_file() and p.stat().st_size > 1024 * 1024]
    videos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return videos[:limit]


def parse_candidates(text: str) -> list[Candidate]:
    if text.strip():
        specs = [item.strip() for item in text.split(";") if item.strip()]
    else:
        specs = [
            "detect_n_640:yolo11n.pt:detect:640:1:0.45",
            "detect_s_640:yolo11s.pt:detect:640:1:0.45",
            "seg_n_640_e5:yolo11n-seg.pt:seg:640:5:0.45",
            "seg_n_736_e5:yolo11n-seg.pt:seg:736:5:0.45",
            "seg_s_640_e10:yolo11s-seg.pt:seg:640:10:0.45",
        ]
    candidates: list[Candidate] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) < 6:
            raise ValueError(f"Invalid candidate spec: {spec}")
        name = parts[0]
        model = ":".join(parts[1:-4])
        task, imgsz, every_n, roi_ratio = parts[-4:]
        if task not in {"detect", "seg"}:
            raise ValueError(f"Invalid candidate task in {spec}; expected detect or seg")
        candidates.append(
            Candidate(
                name=name,
                model=model,
                task=task,
                imgsz=int(imgsz),
                every_n=max(1, int(every_n)),
                roi_y_start_ratio=float(roi_ratio),
                conf=0.25,
                iou=0.60,
            )
        )
    return candidates


def collect_frames(video_path: Path, *, max_frames: int, stride: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    source_index = 0
    while len(frames) < int(max_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if source_index % max(1, int(stride)) == 0:
            frames.append(frame)
        source_index += 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or (frames[0].shape[1] if frames else 0))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or (frames[0].shape[0] if frames else 0))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return frames, {
        "path": str(video_path),
        "frames_read": len(frames),
        "source_frame_count": frame_count,
        "width": width,
        "height": height,
        "fps": fps,
        "stride": int(stride),
    }


def run_candidate(
    candidate: Candidate,
    frames: list[np.ndarray],
    *,
    device: str,
    exclude_person: bool,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    model = YOLO(candidate.model)
    latencies: list[float] = []
    risk_count = 0
    processed = 0
    total_boxes = 0
    class_counts: Counter[str] = Counter()
    coverage_values: list[float] = []
    samples: list[np.ndarray] = []
    for frame_index, frame in enumerate(frames):
        if frame_index % candidate.every_n != 0:
            continue
        height, width = frame.shape[:2]
        roi_y = int(round(height * candidate.roi_y_start_ratio))
        roi = frame[roi_y:height, :]
        if roi.size == 0:
            continue
        started = time.perf_counter()
        result = model.predict(
            roi,
            imgsz=int(candidate.imgsz),
            conf=float(candidate.conf),
            iou=float(candidate.iou),
            device=str(device),
            verbose=False,
        )[0]
        latency_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(float(latency_ms))
        processed += 1

        boxes_xyxy: list[list[float]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            conf = boxes.conf.detach().cpu().numpy()
            cls = boxes.cls.detach().cpu().numpy()
            names = getattr(result, "names", {}) or {}
            for box, score, class_id in zip(xyxy, conf, cls):
                class_id_int = int(class_id)
                if exclude_person and class_id_int == 0:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                full_box = [x1, y1 + roi_y, x2, y2 + roi_y]
                boxes_xyxy.append(full_box)
                class_counts[str(names.get(class_id_int, class_id_int))] += 1
                total_boxes += 1
        risk = risk_zone_from_boxes(boxes_xyxy, frame_width=width, frame_height=height, roi_y_start=roi_y)
        if risk.get("front"):
            risk_count += 1
        coverage_values.append(float(risk.get("coverage_ratio", 0.0) or 0.0))

        if len(samples) < 6 and (boxes_xyxy or frame_index == 0):
            sample = frame.copy()
            cv2.line(sample, (0, roi_y), (width - 1, roi_y), (0, 165, 255), 1)
            color = (0, 0, 255) if risk.get("front") else (0, 165, 255)
            for box in boxes_xyxy[:8]:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(sample, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                sample,
                f"{candidate.name} risk={bool(risk.get('front'))} lat={latency_ms:.1f}ms",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
                cv2.LINE_AA,
            )
            samples.append(sample)

    total_frames = max(1, len(frames))
    amortized_p95 = (percentile(latencies, 0.95) or 0.0) / max(1, candidate.every_n)
    summary = {
        "name": candidate.name,
        "model": candidate.model,
        "task": candidate.task,
        "imgsz": int(candidate.imgsz),
        "every_n": int(candidate.every_n),
        "roi_y_start_ratio": float(candidate.roi_y_start_ratio),
        "frames_total": int(len(frames)),
        "frames_processed": int(processed),
        "processed_ratio": float(processed / total_frames),
        "latency_ms_avg_processed": float(mean(latencies)) if latencies else None,
        "latency_ms_p50_processed": percentile(latencies, 0.50),
        "latency_ms_p95_processed": percentile(latencies, 0.95),
        "latency_ms_max_processed": max(latencies) if latencies else None,
        "amortized_latency_ms_p95_per_frame": float(amortized_p95),
        "risk_frame_count": int(risk_count),
        "risk_frame_ratio_processed": float(risk_count / max(1, processed)),
        "total_boxes": int(total_boxes),
        "top_classes": dict(class_counts.most_common(12)),
        "coverage_ratio_avg": float(mean(coverage_values)) if coverage_values else 0.0,
        "coverage_ratio_p95": percentile(coverage_values, 0.95) or 0.0,
    }
    return summary, samples


def make_contact_sheet(images: list[np.ndarray], output_path: Path, *, cell_width: int = 320) -> None:
    if not images:
        return
    resized: list[np.ndarray] = []
    for image in images[:12]:
        h, w = image.shape[:2]
        scale = cell_width / max(1, w)
        resized.append(cv2.resize(image, (cell_width, max(1, int(round(h * scale))))))
    cell_h = max(img.shape[0] for img in resized)
    cols = min(3, len(resized))
    rows = int(np.ceil(len(resized) / cols))
    sheet = np.zeros((rows * cell_h, cols * cell_width, 3), dtype=np.uint8)
    for idx, img in enumerate(resized):
        r, c = divmod(idx, cols)
        sheet[r * cell_h : r * cell_h + img.shape[0], c * cell_width : c * cell_width + img.shape[1]] = img
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), sheet)


def write_report(
    report_path: Path,
    *,
    videos_info: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    contact_sheet_path: Path,
    output_dir: Path,
) -> None:
    best = None
    viable = [
        row
        for row in summaries
        if (row.get("amortized_latency_ms_p95_per_frame") or 999.0) <= 16.0 and row.get("risk_frame_count", 0) > 0
    ]
    if viable:
        best = min(viable, key=lambda row: (row.get("amortized_latency_ms_p95_per_frame") or 999.0, -row.get("risk_frame_count", 0)))
    lines = [
        "# Obstacle Segmentation Latency Feasibility Report",
        "",
        f"Created: {datetime.now().isoformat(sep=' ', timespec='seconds')}",
        f"Output dir: `{output_dir}`",
        "",
        "## Conclusion",
        "",
    ]
    if best is None:
        lines.extend(
            [
                "No candidate is promoted automatically. Keep the live target pipeline unchanged and use this report for manual inspection.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"Recommended offline candidate for the next live shadow test: `{best['name']}`.",
                "This is not a control recommendation. It only means the sidecar is worth a shadow-only live test.",
                "",
            ]
        )
    lines.extend(
        [
            "## Input Videos",
            "",
        ]
    )
    for video in videos_info:
        lines.append(
            f"- `{video['path']}`: frames_used={video['frames_read']}, size={video['width']}x{video['height']}, source_fps={video['fps']:.2f}"
        )
    lines.extend(
        [
            "",
            "## Candidate Metrics",
            "",
            "| candidate | model | task | imgsz | every_n | processed | p95 processed ms | amortized p95 ms/frame | risk frames | top classes |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summaries:
        lines.append(
            "| {name} | {model} | {task} | {imgsz} | {every_n} | {frames_processed} | {p95} | {amortized} | {risk} | {classes} |".format(
                name=row["name"],
                model=row["model"],
                task=row["task"],
                imgsz=row["imgsz"],
                every_n=row["every_n"],
                frames_processed=row["frames_processed"],
                p95=f"{row['latency_ms_p95_processed']:.1f}" if row["latency_ms_p95_processed"] is not None else "--",
                amortized=f"{row['amortized_latency_ms_p95_per_frame']:.1f}",
                risk=row["risk_frame_count"],
                classes=", ".join(f"{k}:{v}" for k, v in list((row.get("top_classes") or {}).items())[:5]) or "--",
            )
        )
    lines.extend(
        [
            "",
            "## Contact Sheet",
            "",
            f"`{contact_sheet_path}`",
            "",
            "## Safety Boundary",
            "",
            "- This report does not modify YOLO/ReID/ByteTrack weights or training data.",
            "- This report does not publish `/car_cmd_vel` and does not create vehicle commands.",
            "- Sidecar promotion requires a separate shadow-only live test.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile obstacle detection/segmentation sidecar candidates offline.")
    parser.add_argument("--video", action="append", default=[], help="Input video. Can be passed multiple times.")
    parser.add_argument("--auto-recent", action="store_true", help="Use recent reid runtime live_raw.mp4 videos when --video is omitted.")
    parser.add_argument("--max-videos", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=220)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--candidates", default="", help="Semicolon list: name:model:task:imgsz:every_n:roi_ratio")
    parser.add_argument("--output-dir", default=str(ROOT / "reid" / "runtime" / "results" / "obstacle_sidecar_feasibility"))
    parser.add_argument("--report-path", default="")
    parser.add_argument("--desktop-copy", action="store_true")
    parser.add_argument("--include-person", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_dir / stamp
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = [Path(v).resolve() for v in args.video]
    if not videos and args.auto_recent:
        videos = find_recent_raw_videos(ROOT, limit=int(args.max_videos))
    if not videos:
        fallback = Path(r"C:\Users\ASUS\Desktop\test_video.mp4")
        if fallback.exists():
            videos = [fallback]
    if not videos:
        raise FileNotFoundError("No input videos found. Pass --video or run after a live recording exists.")

    candidates = parse_candidates(str(args.candidates))
    videos_info: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    sample_images: list[np.ndarray] = []

    for video in videos[: int(args.max_videos)]:
        frames, info = collect_frames(video, max_frames=int(args.max_frames), stride=int(args.frame_stride))
        if not frames:
            continue
        videos_info.append(info)
        for candidate in candidates:
            summary, samples = run_candidate(
                candidate,
                frames,
                device=str(args.device),
                exclude_person=not bool(args.include_person),
            )
            summary["video_path"] = str(video)
            all_summaries.append(summary)
            sample_images.extend(samples[:2])

    if not all_summaries:
        raise RuntimeError("No candidate results were generated.")

    json_path = output_dir / "obstacle_sidecar_profile_results.json"
    csv_path = output_dir / "obstacle_sidecar_profile_results.csv"
    contact_sheet_path = output_dir / "obstacle_sidecar_contact_sheet.jpg"
    json_path.write_text(
        json.dumps(
            {
                "created_at_local": datetime.now().isoformat(sep=" ", timespec="seconds"),
                "videos": videos_info,
                "results": all_summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in all_summaries for key in row.keys() if key != "top_classes"})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_summaries:
            writer.writerow({key: row.get(key) for key in fieldnames})
    make_contact_sheet(sample_images, contact_sheet_path)

    report_path = Path(args.report_path).resolve() if args.report_path else ROOT / "docs" / f"obstacle_segmentation_latency_feasibility_{datetime.now().strftime('%Y%m%d')}.md"
    write_report(
        report_path,
        videos_info=videos_info,
        summaries=all_summaries,
        contact_sheet_path=contact_sheet_path,
        output_dir=output_dir,
    )
    desktop_report = None
    if args.desktop_copy:
        desktop = Path.home() / "Desktop"
        if desktop.exists():
            desktop_report = desktop / report_path.name
            desktop_report.write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "output_dir": str(output_dir),
                "report_path": str(report_path),
                "desktop_report": str(desktop_report) if desktop_report else None,
                "json_path": str(json_path),
                "csv_path": str(csv_path),
                "contact_sheet": str(contact_sheet_path),
                "videos": videos_info,
                "candidate_count": len(all_summaries),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
