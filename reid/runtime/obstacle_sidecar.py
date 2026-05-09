from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO


COCO_PERSON_CLASS_ID = 0


@dataclass
class ObstacleSidecarConfig:
    mode: str = "none"
    model_path: str = "auto"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.60
    device: str = "0"
    every_n_frames: int = 5
    roi_y_start_ratio: float = 0.32
    max_latency_ms: float = 80.0
    min_runtime_fps: float = 18.0
    disable_after_violations: int = 8
    exclude_person: bool = True
    draw_bboxes: bool = False
    draw_mask_contours: bool = True
    mask_alpha: float = 0.42
    mask_contour_thickness: int = 4
    min_box_height_ratio: float = 0.10
    max_flat_box_aspect_ratio: float = 3.5
    min_mask_area_ratio: float = 0.003
    max_mask_area_ratio: float = 0.35
    min_mask_confidence: float = 0.35
    keep_last_positive_frames: int = 10


def clamp_float(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def risk_zone_from_boxes(
    boxes_xyxy: list[list[float]],
    *,
    frame_width: int,
    frame_height: int,
    roi_y_start: int,
) -> dict[str, Any]:
    if not boxes_xyxy:
        return {
            "front": False,
            "left": False,
            "center": False,
            "right": False,
            "nearest_y": None,
            "coverage_ratio": 0.0,
        }
    zones = {"left": False, "center": False, "right": False}
    nearest_y = frame_height
    covered_area = 0.0
    roi_area = max(1.0, float(frame_width * max(1, frame_height - roi_y_start)))
    for box in boxes_xyxy:
        x1, y1, x2, y2 = [float(v) for v in box]
        x1 = clamp_float(x1, 0.0, frame_width - 1.0)
        x2 = clamp_float(x2, 0.0, frame_width - 1.0)
        y1 = clamp_float(y1, 0.0, frame_height - 1.0)
        y2 = clamp_float(y2, 0.0, frame_height - 1.0)
        if x2 <= x1 or y2 <= y1:
            continue
        roi_y1 = max(float(roi_y_start), y1)
        if y2 <= roi_y1:
            continue
        covered_area += max(0.0, x2 - x1) * max(0.0, y2 - roi_y1)
        nearest_y = min(nearest_y, int(round(roi_y1)))
        center_x = (x1 + x2) * 0.5
        if center_x < frame_width / 3.0:
            zones["left"] = True
        elif center_x > frame_width * 2.0 / 3.0:
            zones["right"] = True
        else:
            zones["center"] = True
    return {
        "front": bool(any(zones.values())),
        "left": bool(zones["left"]),
        "center": bool(zones["center"]),
        "right": bool(zones["right"]),
        "nearest_y": None if nearest_y == frame_height else int(nearest_y),
        "coverage_ratio": float(min(1.0, covered_area / roi_area)),
    }


class ObstacleSidecar:
    """Optional obstacle perception sidecar.

    This never emits control commands and is disabled unless explicitly requested.
    The sidecar uses a separate YOLO model from the person detector and only
    summarizes risk zones for shadow logging/overlay.
    """

    def __init__(self, config: ObstacleSidecarConfig) -> None:
        self.config = config
        self.mode = str(config.mode or "none")
        model_path = str(config.model_path or "auto")
        if model_path == "auto":
            if self.mode == "detect":
                model_path = "yolo11n.pt"
            elif self.mode == "seg-lowfreq":
                model_path = "yolo11n-seg.pt"
            else:
                model_path = "none"
        self.model_path = model_path
        self.model = None if self.mode == "none" else YOLO(model_path)
        self.last_row: dict[str, Any] | None = None
        self.latency_window: list[float] = []
        self.fps_window: list[float] = []
        self.violation_count = 0
        self.auto_disabled_reason: str | None = None
        self.last_positive_row: dict[str, Any] | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "none" and self.auto_disabled_reason is None and self.model is not None

    def _should_run(self, frame_index: int) -> bool:
        if not self.enabled:
            return False
        if self.mode == "detect":
            return True
        every_n = max(1, int(self.config.every_n_frames))
        return int(frame_index) % every_n == 0 or self.last_row is None

    def _disabled_row(self, frame_index: int, frame_shape: tuple[int, int, int]) -> dict[str, Any]:
        height, width = frame_shape[:2]
        return {
            "frame_index": int(frame_index),
            "mode": self.mode,
            "active_mode": "none",
            "auto_disabled_reason": self.auto_disabled_reason or "disabled",
            "stale_age_frames": None,
            "frame_width": int(width),
            "frame_height": int(height),
            "roi_y_start": int(round(height * clamp_float(self.config.roi_y_start_ratio, 0.0, 0.95))),
            "obstacle_bboxes": [],
            "mask_polygons": [],
            "mask_summary": {"available": False, "mask_count": 0, "coverage_ratio": 0.0},
            "risk_zone": {
                "front": False,
                "left": False,
                "center": False,
                "right": False,
                "nearest_y": None,
                "coverage_ratio": 0.0,
            },
            "confidence": 0.0,
            "latency_ms": 0.0,
            "filtered_detections": [],
            "temporal_hold": False,
        }

    def update_runtime_fps(self, fps: float) -> None:
        if self.mode == "none" or self.auto_disabled_reason is not None:
            return
        fps_value = _safe_float(fps, 0.0)
        if fps_value <= 0:
            return
        self.fps_window.append(fps_value)
        self.fps_window = self.fps_window[-30:]
        if len(self.fps_window) >= 12 and mean(self.fps_window) < float(self.config.min_runtime_fps):
            self.violation_count += 1
        if self.violation_count >= max(1, int(self.config.disable_after_violations)):
            self.auto_disabled_reason = "runtime_fps_below_threshold"

    def _check_latency_budget(self, latency_ms: float) -> None:
        self.latency_window.append(float(latency_ms))
        self.latency_window = self.latency_window[-30:]
        if len(self.latency_window) < 8:
            return
        sorted_vals = sorted(self.latency_window)
        p95 = sorted_vals[min(len(sorted_vals) - 1, int(round((len(sorted_vals) - 1) * 0.95)))]
        if p95 > float(self.config.max_latency_ms):
            self.violation_count += 1
        if self.violation_count >= max(1, int(self.config.disable_after_violations)):
            self.auto_disabled_reason = "sidecar_latency_p95_over_budget"

    def _filter_box_detections(self, result, roi_y_start: int, height: int) -> tuple[list, list, list, dict, list]:
        """Filter YOLO box detections by geometry and confidence. Returns (boxes_out, boxes_xyxy, confidences, candidate_boxes, filtered)."""
        boxes_out: list[dict[str, Any]] = []
        boxes_xyxy: list[list[float]] = []
        confidences: list[float] = []
        candidate_boxes: dict[int, dict[str, Any]] = {}
        filtered_detections: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return boxes_out, boxes_xyxy, confidences, candidate_boxes, filtered_detections
        xyxy = boxes.xyxy.detach().cpu().numpy()
        conf = boxes.conf.detach().cpu().numpy()
        cls = boxes.cls.detach().cpu().numpy()
        names = getattr(result, "names", {}) or {}
        for det_index, (box, score, class_id) in enumerate(zip(xyxy, conf, cls)):
            class_id_int = int(class_id)
            if self.config.exclude_person and class_id_int == COCO_PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            full_box = [x1, y1 + roi_y_start, x2, y2 + roi_y_start]
            box_width = max(0.0, full_box[2] - full_box[0])
            box_height = max(0.0, full_box[3] - full_box[1])
            box_height_ratio = max(0.0, full_box[3] - full_box[1]) / max(1.0, float(height))
            box_aspect = box_width / max(1.0, box_height)
            reject_reasons: list[str] = []
            if box_height_ratio < float(self.config.min_box_height_ratio):
                reject_reasons.append("short_box_likely_ground_reflection")
            if box_aspect > float(self.config.max_flat_box_aspect_ratio):
                reject_reasons.append("flat_wide_box_likely_reflection")
            if self.mode == "seg-lowfreq" and float(score) < float(self.config.min_mask_confidence):
                reject_reasons.append("low_mask_confidence")
            item = {
                "det_index": int(det_index), "bbox_xyxy": [float(v) for v in full_box],
                "confidence": float(score), "class_id": class_id_int,
                "class_name": str(names.get(class_id_int, class_id_int)),
                "box_height_ratio": float(box_height_ratio), "box_aspect_ratio": float(box_aspect),
            }
            if reject_reasons:
                filtered_detections.append({**item, "reject_reasons": reject_reasons})
                continue
            candidate_boxes[int(det_index)] = item
            if self.mode != "seg-lowfreq":
                boxes_xyxy.append(full_box)
                confidences.append(float(score))
                boxes_out.append(item)
        return boxes_out, boxes_xyxy, confidences, candidate_boxes, filtered_detections

    def _process_segmentation_masks(self, result, candidate_boxes: dict, boxes_out: list, boxes_xyxy: list, confidences: list, filtered_detections: list, roi_y_start: int) -> tuple[dict, list]:
        """Process segmentation masks in seg-lowfreq mode. Returns (mask_summary, mask_polygons)."""
        mask_summary = {"available": False, "mask_count": 0, "coverage_ratio": 0.0}
        mask_polygons: list[dict[str, Any]] = []
        masks = getattr(result, "masks", None)
        if masks is None or getattr(masks, "data", None) is None:
            return mask_summary, mask_polygons
        mask_data = masks.data.detach().cpu().numpy()
        if mask_data.size == 0:
            return mask_summary, mask_polygons
        xy_polygons = getattr(masks, "xy", []) or []
        accepted_mask_binaries: list[np.ndarray] = []
        for det_index, box_item in list(candidate_boxes.items())[:12]:
            if not (0 <= det_index < int(mask_data.shape[0])):
                continue
            mask_binary_one = mask_data[det_index] > 0.5
            mask_area_ratio = float(mask_binary_one.sum() / max(1, mask_binary_one.size))
            reject_reasons = []
            if mask_area_ratio < float(self.config.min_mask_area_ratio):
                reject_reasons.append("tiny_mask")
            if mask_area_ratio > float(self.config.max_mask_area_ratio):
                reject_reasons.append("oversized_mask")
            if det_index >= len(xy_polygons):
                reject_reasons.append("missing_polygon")
            if reject_reasons:
                filtered_detections.append({**box_item, "mask_area_ratio": mask_area_ratio, "reject_reasons": reject_reasons})
                continue
            polygon = xy_polygons[det_index]
            if polygon is None or len(polygon) < 3:
                filtered_detections.append({**box_item, "mask_area_ratio": mask_area_ratio, "reject_reasons": ["invalid_polygon"]})
                continue
            points: list[list[float]] = []
            for x, y in np.asarray(polygon, dtype=np.float32)[:: max(1, len(polygon) // 80)]:
                points.append([float(x), float(y + roi_y_start)])
            if len(points) < 3:
                filtered_detections.append({**box_item, "mask_area_ratio": mask_area_ratio, "reject_reasons": ["too_few_polygon_points"]})
                continue
            mask_polygons.append({
                "det_index": int(det_index), "class_id": box_item.get("class_id"),
                "class_name": box_item.get("class_name"), "confidence": box_item.get("confidence"),
                "mask_area_ratio": float(mask_area_ratio), "points": points,
            })
            boxes_out.append(box_item)
            boxes_xyxy.append([float(v) for v in box_item.get("bbox_xyxy", [])])
            confidences.append(float(box_item.get("confidence", 0.0) or 0.0))
            accepted_mask_binaries.append(mask_binary_one)
        if accepted_mask_binaries:
            mask_binary = np.any(np.stack(accepted_mask_binaries, axis=0), axis=0)
            mask_summary = {
                "available": True, "mask_count": int(len(accepted_mask_binaries)),
                "coverage_ratio": float(mask_binary.sum() / max(1, mask_binary.size)),
            }
        else:
            mask_summary = {"available": True, "mask_count": 0, "coverage_ratio": 0.0}
        return mask_summary, mask_polygons

    def _try_temporal_hold(self, row: dict, boxes_out: list, mask_polygons: list, frame_index: int, latency_ms: float, filtered_detections: list) -> dict | None:
        """Try to hold last positive result. Returns held row or None."""
        positive = bool(boxes_out or mask_polygons or (row.get("risk_zone") or {}).get("front"))
        if not positive and self.last_positive_row is not None:
            positive_age = int(frame_index) - int(self.last_positive_row.get("frame_index", frame_index))
            if 0 < positive_age <= max(0, int(self.config.keep_last_positive_frames)):
                held_row = dict(self.last_positive_row)
                held_row["frame_index"] = int(frame_index)
                held_row["stale_age_frames"] = int(positive_age)
                held_row["latency_ms"] = latency_ms
                held_row["temporal_hold"] = True
                held_row["filtered_detections"] = filtered_detections
                self.last_row = held_row
                return held_row
        if positive:
            self.last_positive_row = dict(row)
        return None

    def process(self, frame_bgr: np.ndarray, frame_index: int) -> dict[str, Any]:
        if not self.enabled:
            row = self._disabled_row(frame_index, frame_bgr.shape)
            self.last_row = row
            return row
        if not self._should_run(frame_index) and self.last_row is not None:
            row = dict(self.last_row)
            row["frame_index"] = int(frame_index)
            row["stale_age_frames"] = int(frame_index) - int(self.last_row.get("frame_index", frame_index))
            row["latency_ms"] = 0.0
            return row

        start = time.perf_counter()
        height, width = frame_bgr.shape[:2]
        roi_y_start = int(round(height * clamp_float(self.config.roi_y_start_ratio, 0.0, 0.95)))
        roi = frame_bgr[roi_y_start:height, :]
        if roi.size == 0:
            row = self._disabled_row(frame_index, frame_bgr.shape)
            row["active_mode"] = self.mode
            row["auto_disabled_reason"] = "empty_roi"
            self.last_row = row
            return row

        assert self.model is not None
        result = self.model.predict(
            roi, imgsz=int(self.config.imgsz), conf=float(self.config.conf),
            iou=float(self.config.iou), device=str(self.config.device), verbose=False,
        )[0]

        boxes_out, boxes_xyxy, confidences, candidate_boxes, filtered_detections = self._filter_box_detections(result, roi_y_start, height)
        mask_summary, mask_polygons = self._process_segmentation_masks(result, candidate_boxes, boxes_out, boxes_xyxy, confidences, filtered_detections, roi_y_start)

        latency_ms = float((time.perf_counter() - start) * 1000.0)
        self._check_latency_budget(latency_ms)
        row = {
            "frame_index": int(frame_index), "mode": self.mode,
            "active_mode": "none" if self.auto_disabled_reason else self.mode,
            "auto_disabled_reason": self.auto_disabled_reason, "stale_age_frames": 0,
            "frame_width": int(width), "frame_height": int(height), "roi_y_start": int(roi_y_start),
            "obstacle_bboxes": boxes_out, "mask_polygons": mask_polygons, "mask_summary": mask_summary,
            "risk_zone": risk_zone_from_boxes(boxes_xyxy, frame_width=int(width), frame_height=int(height), roi_y_start=int(roi_y_start)),
            "confidence": float(max(confidences) if confidences else 0.0),
            "latency_ms": latency_ms, "filtered_detections": filtered_detections, "temporal_hold": False,
        }
        held = self._try_temporal_hold(row, boxes_out, mask_polygons, frame_index, latency_ms, filtered_detections)
        if held is not None:
            return held
        self.last_row = row
        return row

    def draw_overlay(self, frame_bgr: np.ndarray, row: dict[str, Any] | None) -> np.ndarray:
        if not row or row.get("mode") == "none":
            return frame_bgr
        out = frame_bgr
        roi_y = _safe_int(row.get("roi_y_start"), 0)
        height, width = out.shape[:2]
        cv2.line(out, (0, roi_y), (width - 1, roi_y), (0, 165, 255), 1)
        risk_zone = row.get("risk_zone", {}) or {}
        color = (0, 0, 255) if risk_zone.get("front") else (0, 165, 255)
        mask_layer = out.copy()
        mask_drawn = False
        for polygon in row.get("mask_polygons", []) or []:
            points = polygon.get("points", [])
            if len(points) < 3:
                continue
            pts = np.array([[int(round(float(x))), int(round(float(y)))] for x, y in points], dtype=np.int32)
            if pts.shape[0] < 3:
                continue
            cv2.fillPoly(mask_layer, [pts], color)
            if self.config.draw_mask_contours:
                cv2.polylines(
                    out,
                    [pts],
                    isClosed=True,
                    color=color,
                    thickness=max(1, int(self.config.mask_contour_thickness)),
                    lineType=cv2.LINE_AA,
                )
            mask_drawn = True
        if mask_drawn:
            alpha = clamp_float(float(self.config.mask_alpha), 0.05, 0.85)
            cv2.addWeighted(mask_layer, alpha, out, 1.0 - alpha, 0.0, out)
        if self.config.draw_bboxes:
            for item in row.get("obstacle_bboxes", []) or []:
                box = item.get("bbox_xyxy", [])
                if len(box) != 4:
                    continue
                x1, y1, x2, y2 = [int(round(float(v))) for v in box]
                cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
                label = f"obs {item.get('class_name', '?')} {float(item.get('confidence', 0.0)):.2f}"
                cv2.putText(out, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)
        status = (
            f"obstacle={row.get('active_mode')} masks={int((row.get('mask_summary') or {}).get('mask_count', 0) or 0)} "
            f"risk={bool(risk_zone.get('front'))} "
            f"lat={float(row.get('latency_ms', 0.0) or 0.0):.1f}ms"
        )
        if row.get("temporal_hold"):
            status += f" hold={row.get('stale_age_frames')}"
        if row.get("auto_disabled_reason"):
            status += f" disabled={row.get('auto_disabled_reason')}"
        y = max(70, roi_y - 10)
        cv2.putText(out, status, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
        return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows
