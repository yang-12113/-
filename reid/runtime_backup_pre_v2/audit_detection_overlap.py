from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from typing import Any


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def box_area(bbox: list[float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def box_size(bbox: list[float]) -> tuple[float, float]:
    return max(0.0, float(bbox[2]) - float(bbox[0])), max(0.0, float(bbox[3]) - float(bbox[1]))


def intersection_area(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: list[float], b: list[float]) -> float:
    inter = intersection_area(a, b)
    denom = box_area(a) + box_area(b) - inter
    return inter / denom if denom > 0 else 0.0


def overlap_over_smaller(a: list[float], b: list[float]) -> float:
    inter = intersection_area(a, b)
    smaller = min(box_area(a), box_area(b))
    return inter / smaller if smaller > 0 else 0.0


def person_detections(frame: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for det in frame.get("detections", []):
        if det.get("class_name") == "person" or det.get("class_id") == 0:
            if "bbox_xyxy" in det:
                out.append(det)
    return out


def _compute_size_metrics(dets, frame_index, frame_width, frame_height, edge_margin_px, min_box_area_ratio, min_box_height_ratio, frame_area):
    """Compute per-detection size metrics, edge clipping, and small-box risk."""
    frame_widths, frame_heights = [], []
    edge_clipped = 0
    small_box = 0
    widths_local, heights_local, areas_local = [], [], []
    risk_examples = []
    for det_index, det in enumerate(dets):
        bbox = det["bbox_xyxy"]
        w, h = box_size(bbox)
        area = w * h
        widths_local.append(w)
        heights_local.append(h)
        areas_local.append(area)
        frame_widths.append(w)
        frame_heights.append(h)
        is_edge = False
        if frame_width is not None and frame_height is not None:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            is_edge = x1 <= edge_margin_px or y1 <= edge_margin_px or x2 >= float(frame_width) - edge_margin_px or y2 >= float(frame_height) - edge_margin_px
            if is_edge:
                edge_clipped += 1
        is_small = False
        if frame_area:
            is_small = (area / frame_area) < min_box_area_ratio or (h / float(frame_height)) < min_box_height_ratio
            if is_small:
                small_box += 1
        if is_edge or is_small:
            risk_examples.append({"frame_index": frame_index, "det_index": det_index, "bbox_xyxy": bbox, "score": float(det.get("score", 0.0)), "edge_clipped": bool(is_edge), "small_box": bool(is_small), "width": w, "height": h, "area": area})
    return frame_widths, frame_heights, widths_local, heights_local, areas_local, edge_clipped, small_box, risk_examples


def _detect_size_spikes(dets, frame_widths, frame_heights, frame_index, size_spike_ratio):
    """Detect per-detection size spikes vs frame median."""
    spike_count_w, spike_count_h = 0, 0
    risk_examples = []
    if len(frame_widths) < 2:
        return spike_count_w, spike_count_h, risk_examples
    med_w, med_h = median(frame_widths), median(frame_heights)
    for det_index, det in enumerate(dets):
        w, h = box_size(det["bbox_xyxy"])
        ws = med_w > 0 and w / med_w >= size_spike_ratio
        hs = med_h > 0 and h / med_h >= size_spike_ratio
        if ws:
            spike_count_w += 1
        if hs:
            spike_count_h += 1
        if ws or hs:
            risk_examples.append({"frame_index": frame_index, "det_index": det_index, "bbox_xyxy": det["bbox_xyxy"], "score": float(det.get("score", 0.0)), "width_spike": bool(ws), "height_spike": bool(hs), "width": w, "height": h, "median_frame_width": med_w, "median_frame_height": med_h})
    return spike_count_w, spike_count_h, risk_examples


def _compute_overlap_metrics(dets, frame, frame_index, iou_threshold, overlap_small_threshold, containment_overlap_threshold, score_gap_threshold, acc):
    """Compute pairwise overlap metrics and update accumulators."""
    frame_max_iou, frame_max_overlap_small = 0.0, 0.0
    for a, b in combinations(dets, 2):
        pair_iou = iou(a["bbox_xyxy"], b["bbox_xyxy"])
        pair_overlap_small = overlap_over_smaller(a["bbox_xyxy"], b["bbox_xyxy"])
        score_gap = abs(float(a.get("score", 0.0)) - float(b.get("score", 0.0)))
        frame_max_iou = max(frame_max_iou, pair_iou)
        frame_max_overlap_small = max(frame_max_overlap_small, pair_overlap_small)
        if pair_iou >= iou_threshold or pair_overlap_small >= overlap_small_threshold:
            acc["risky_pair_count"] += 1
        if pair_overlap_small >= containment_overlap_threshold:
            acc["containment_like_pair_count"] += 1
        if pair_overlap_small >= containment_overlap_threshold and score_gap >= score_gap_threshold:
            acc["score_gap_suppression_candidate_count"] += 1
            pair_indexes = [idx for idx, det in enumerate(frame.get("detections", [])) if det is a or det is b]
            if len(pair_indexes) == 2:
                suppressed_index = pair_indexes[0] if float(a.get("score", 0.0)) < float(b.get("score", 0.0)) else pair_indexes[1]
                acc["simulated_suppressed_indexes_by_frame"].setdefault(frame_index, set()).add(suppressed_index)
    acc["max_iou"] = max(acc["max_iou"], frame_max_iou)
    acc["max_overlap_small"] = max(acc["max_overlap_small"], frame_max_overlap_small)
    if frame_max_iou >= iou_threshold:
        acc["overlap_frames_iou"] += 1
    if frame_max_overlap_small >= overlap_small_threshold:
        acc["overlap_frames_small"] += 1
    if frame_max_iou >= iou_threshold or frame_max_overlap_small >= overlap_small_threshold:
        acc["risky_frames"].append({"frame_index": frame_index, "person_count": len(dets), "max_pair_iou": frame_max_iou, "max_overlap_over_smaller": frame_max_overlap_small})


def audit_one(
    path: Path,
    iou_threshold: float,
    overlap_small_threshold: float,
    containment_overlap_threshold: float,
    score_gap_threshold: float,
    frame_width: int | None,
    frame_height: int | None,
    edge_margin_px: float,
    min_box_area_ratio: float,
    min_box_height_ratio: float,
    size_spike_ratio: float,
) -> dict[str, Any]:
    frames = read_json(path)
    if not isinstance(frames, list):
        raise RuntimeError(f"Detection JSON must be a list of frames: {path}")

    total_detections = 0
    person_counts, confidences = [], []
    widths, heights, areas = [], [], []
    size_risk_examples = []
    frame_area = float(frame_width * frame_height) if frame_width and frame_height else None
    acc = {
        "overlap_frames_iou": 0, "overlap_frames_small": 0, "risky_frames": [],
        "max_iou": 0.0, "max_overlap_small": 0.0, "risky_pair_count": 0,
        "containment_like_pair_count": 0, "score_gap_suppression_candidate_count": 0,
        "simulated_suppressed_indexes_by_frame": {},
    }
    edge_clipped_total = small_box_total = spike_w_total = spike_h_total = 0

    for frame in frames:
        frame_index = int(frame.get("frame_index", len(person_counts)))
        dets = person_detections(frame)
        total_detections += len(dets)
        person_counts.append(len(dets))
        confidences.extend(float(det.get("score", 0.0)) for det in dets)

        fw, fh, wl, hl, al, ec, sb, se = _compute_size_metrics(dets, frame_index, frame_width, frame_height, edge_margin_px, min_box_area_ratio, min_box_height_ratio, frame_area)
        widths.extend(wl)
        heights.extend(hl)
        areas.extend(al)
        edge_clipped_total += ec
        small_box_total += sb
        size_risk_examples.extend(se)

        sw, sh, sse = _detect_size_spikes(dets, fw, fh, frame_index, size_spike_ratio)
        spike_w_total += sw
        spike_h_total += sh
        size_risk_examples.extend(sse)

        _compute_overlap_metrics(dets, frame, frame_index, iou_threshold, overlap_small_threshold, containment_overlap_threshold, score_gap_threshold, acc)

    frame_count = len(frames)
    multi_person_frames = sum(1 for count in person_counts if count >= 2)
    suppressed_total = sum(len(items) for items in acc["simulated_suppressed_indexes_by_frame"].values())
    return {
        "path": str(path.resolve()), "frame_count": frame_count,
        "person_detection_count": total_detections, "multi_person_frames": multi_person_frames,
        "multi_person_frame_ratio": multi_person_frames / frame_count if frame_count else None,
        "mean_persons_per_frame": mean(person_counts) if person_counts else 0.0,
        "mean_confidence": mean(confidences) if confidences else None,
        "overlap_frames_iou_threshold": iou_threshold, "overlap_frames_gt_iou_threshold": acc["overlap_frames_iou"],
        "overlap_frames_overlap_smaller_threshold": overlap_small_threshold, "overlap_frames_gt_overlap_smaller_threshold": acc["overlap_frames_small"],
        "max_pair_iou": acc["max_iou"], "max_overlap_over_smaller": acc["max_overlap_small"],
        "risky_pair_count": acc["risky_pair_count"], "containment_like_pair_count": acc["containment_like_pair_count"],
        "score_gap_suppression_candidate_count": acc["score_gap_suppression_candidate_count"],
        "edge_clipped_count": edge_clipped_total, "small_box_count": small_box_total,
        "width_spike_count": spike_w_total, "height_spike_count": spike_h_total,
        "mean_box_width": mean(widths) if widths else None, "mean_box_height": mean(heights) if heights else None,
        "median_box_width": median(widths) if widths else None, "median_box_height": median(heights) if heights else None,
        "min_box_area": min(areas) if areas else None, "max_box_area": max(areas) if areas else None,
        "simulated_suppressed_detection_count": suppressed_total,
        "simulated_sanitized_person_detection_count": total_detections - suppressed_total,
        "containment_overlap_threshold": containment_overlap_threshold, "score_gap_threshold": score_gap_threshold,
        "risky_frame_examples": acc["risky_frames"][:40], "size_risk_examples": size_risk_examples[:40],
        "risk_note": "Overlap risk is a detector/crop upstream signal; this script does not judge identity correctness.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit person-detection overlap/merge risk across detection JSON files.")
    parser.add_argument("--detection-json", action="append", default=[], help="Detection JSON path. Can be passed multiple times.")
    parser.add_argument("--glob", default=None, help="Optional glob pattern for additional detection JSON files.")
    parser.add_argument("--iou-threshold", type=float, default=0.25)
    parser.add_argument("--overlap-small-threshold", type=float, default=0.55)
    parser.add_argument("--containment-overlap-threshold", type=float, default=0.90)
    parser.add_argument("--score-gap-threshold", type=float, default=0.18)
    parser.add_argument("--frame-width", type=int, default=None, help="Optional video width for edge/small-box risk checks.")
    parser.add_argument("--frame-height", type=int, default=None, help="Optional video height for edge/small-box risk checks.")
    parser.add_argument("--edge-margin-px", type=float, default=4.0)
    parser.add_argument("--min-box-area-ratio", type=float, default=0.003)
    parser.add_argument("--min-box-height-ratio", type=float, default=0.08)
    parser.add_argument("--size-spike-ratio", type=float, default=1.75)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    paths = [Path(item).resolve() for item in args.detection_json]
    if args.glob:
        paths.extend(Path().glob(args.glob))
        paths = [path.resolve() for path in paths]
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("Pass at least one --detection-json or --glob.")

    reports = [
        audit_one(
            path,
            args.iou_threshold,
            args.overlap_small_threshold,
            args.containment_overlap_threshold,
            args.score_gap_threshold,
            args.frame_width,
            args.frame_height,
            args.edge_margin_px,
            args.min_box_area_ratio,
            args.min_box_height_ratio,
            args.size_spike_ratio,
        )
        for path in paths
    ]
    payload = {
        "ok": True,
        "file_count": len(reports),
        "reports": reports,
        "summary": {
            "files_with_overlap_iou_risk": sum(1 for row in reports if row["overlap_frames_gt_iou_threshold"] > 0),
            "files_with_overlap_over_smaller_risk": sum(
                1 for row in reports if row["overlap_frames_gt_overlap_smaller_threshold"] > 0
            ),
            "total_containment_like_pairs": sum(row["containment_like_pair_count"] for row in reports),
            "total_score_gap_suppression_candidates": sum(row["score_gap_suppression_candidate_count"] for row in reports),
            "total_simulated_suppressed_detections": sum(row["simulated_suppressed_detection_count"] for row in reports),
            "total_edge_clipped_detections": sum(row["edge_clipped_count"] for row in reports),
            "total_small_box_detections": sum(row["small_box_count"] for row in reports),
            "total_width_spike_detections": sum(row["width_spike_count"] for row in reports),
            "total_height_spike_detections": sum(row["height_spike_count"] for row in reports),
        },
    }

    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
