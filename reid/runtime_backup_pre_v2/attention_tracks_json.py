from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def _float_list(values: Any) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return [0.0, 0.0, 0.0, 0.0]
    out = []
    for value in values:
        try:
            out.append(float(value))
        except (TypeError, ValueError):
            out.append(0.0)
    return out


def clamp_box(box: list[float], width: float, height: float) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(width) - 1.0, x1))
    x2 = max(0.0, min(float(width) - 1.0, x2))
    y1 = max(0.0, min(float(height) - 1.0, y1))
    y2 = max(0.0, min(float(height) - 1.0, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def frame_box_to_source_box(
    bbox_xyxy: list[float],
    *,
    frame_width: int,
    frame_height: int,
    source_width: int,
    source_height: int,
) -> list[float]:
    x1, y1, x2, y2 = _float_list(bbox_xyxy)
    fw = max(1.0, float(frame_width))
    fh = max(1.0, float(frame_height))
    sw = max(1.0, float(source_width))
    sh = max(1.0, float(source_height))
    return clamp_box([x1 / fw * sw, y1 / fh * sh, x2 / fw * sw, y2 / fh * sh], sw, sh)


def source_box_to_letterbox_box(
    source_box_xyxy: list[float],
    *,
    source_width: int,
    source_height: int,
    bbox_width: int,
    bbox_height: int,
) -> list[float]:
    sw = max(1.0, float(source_width))
    sh = max(1.0, float(source_height))
    bw = max(1.0, float(bbox_width))
    bh = max(1.0, float(bbox_height))
    scale = min(bw / sw, bh / sh)
    new_w = sw * scale
    new_h = sh * scale
    pad_x = (bw - new_w) * 0.5
    pad_y = (bh - new_h) * 0.5
    x1, y1, x2, y2 = clamp_box(source_box_xyxy, sw, sh)
    return clamp_box([x1 * scale + pad_x, y1 * scale + pad_y, x2 * scale + pad_x, y2 * scale + pad_y], bw, bh)


def frame_box_to_attention_box(
    bbox_xyxy: list[float],
    *,
    frame_width: int,
    frame_height: int,
    source_width: int,
    source_height: int,
    bbox_width: int,
    bbox_height: int,
    bbox_coord_mode: str,
) -> list[float]:
    mode = str(bbox_coord_mode or "letterbox").strip().lower()
    if mode == "frame":
        return clamp_box(_float_list(bbox_xyxy), float(frame_width), float(frame_height))
    source_box = frame_box_to_source_box(
        bbox_xyxy,
        frame_width=int(frame_width),
        frame_height=int(frame_height),
        source_width=int(source_width),
        source_height=int(source_height),
    )
    if mode == "source":
        return source_box
    if mode == "letterbox":
        return source_box_to_letterbox_box(
            source_box,
            source_width=int(source_width),
            source_height=int(source_height),
            bbox_width=int(bbox_width),
            bbox_height=int(bbox_height),
        )
    raise ValueError(f"Unsupported bbox_coord_mode: {bbox_coord_mode!r}")


def build_vertical_column_distance_roi(
    bbox: list[float],
    *,
    all_bboxes: list[list[float]],
    canvas_width: int,
    canvas_height: int,
    x_expand_ratio: float = 0.25,
    min_width: float = 96.0,
    y_top_expand_ratio: float = 0.05,
) -> list[float]:
    """Build a LiDAR-friendly ROI without changing the detector bbox.

    A 2D LiDAR often projects to a narrow horizontal band near the lower part of
    the person. This ROI keeps the target's horizontal column but extends downward
    to the bottom of the letterbox/source canvas. Neighbor centers are used as
    soft boundaries to reduce cross-person distance association.
    """
    width = max(1.0, float(canvas_width))
    height = max(1.0, float(canvas_height))
    x1, y1, x2, y2 = clamp_box(_float_list(bbox), width, height)
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    center_x = (x1 + x2) * 0.5
    roi_width = max(float(min_width), box_width * (1.0 + 2.0 * float(x_expand_ratio)))
    roi_x1 = center_x - roi_width * 0.5
    roi_x2 = center_x + roi_width * 0.5

    centers = []
    for other in all_bboxes:
        ox1, oy1, ox2, oy2 = clamp_box(_float_list(other), width, height)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        other_center = (ox1 + ox2) * 0.5
        if abs(other_center - center_x) <= 1e-6:
            continue
        centers.append(other_center)
    left_neighbors = [value for value in centers if value < center_x]
    right_neighbors = [value for value in centers if value > center_x]
    if left_neighbors:
        roi_x1 = max(roi_x1, (max(left_neighbors) + center_x) * 0.5)
    if right_neighbors:
        roi_x2 = min(roi_x2, (min(right_neighbors) + center_x) * 0.5)

    roi_y1 = y1 - box_height * float(y_top_expand_ratio)
    roi_y2 = height - 1.0
    return clamp_box([roi_x1, roi_y1, roi_x2, roi_y2], width, height)


def build_attention_tracks_message(
    track_rows: list[dict[str, Any]],
    *,
    frame_index: int,
    frame_width: int,
    frame_height: int,
    source_width: int = 1920,
    source_height: int = 1080,
    bbox_width: int = 640,
    bbox_height: int = 640,
    bbox_coord_mode: str = "letterbox",
    distance_roi_policy: str = "none",
    stamp: float | None = None,
) -> dict[str, Any]:
    mode = str(bbox_coord_mode or "letterbox").strip().lower()
    roi_policy = str(distance_roi_policy or "none").strip().lower()
    converted_bboxes = []
    for row in track_rows:
        converted_bboxes.append(
            frame_box_to_attention_box(
                _float_list(row.get("bbox_xyxy")),
                frame_width=int(frame_width),
                frame_height=int(frame_height),
                source_width=int(source_width),
                source_height=int(source_height),
                bbox_width=int(bbox_width),
                bbox_height=int(bbox_height),
                bbox_coord_mode=mode,
            )
        )
    canvas_width = int(bbox_width) if mode == "letterbox" else int(source_width if mode == "source" else frame_width)
    canvas_height = int(bbox_height) if mode == "letterbox" else int(source_height if mode == "source" else frame_height)
    tracks = []
    for row, bbox in zip(track_rows, converted_bboxes):
        track = {
            "track_id": row.get("track_id"),
            "class_name": str(row.get("class_name") or "person"),
            "confidence": float(row.get("score", row.get("confidence", 0.0)) or 0.0),
            "bbox": [float(v) for v in bbox],
        }
        if roi_policy == "vertical-column":
            track["distance_roi_bbox"] = [
                float(v)
                for v in build_vertical_column_distance_roi(
                    bbox,
                    all_bboxes=converted_bboxes,
                    canvas_width=canvas_width,
                    canvas_height=canvas_height,
                )
            ]
            track["distance_roi_policy"] = "vertical_column_v1"
        elif roi_policy != "none":
            raise ValueError(f"Unsupported distance_roi_policy: {distance_roi_policy!r}")
        tracks.append(track)

    payload: dict[str, Any] = {
        "stamp": float(time.time() if stamp is None else stamp),
        "frame_index": int(frame_index),
        "image_width": int(source_width),
        "image_height": int(source_height),
        "source_width": int(source_width),
        "source_height": int(source_height),
        "tracks": tracks,
    }
    if mode == "letterbox":
        payload.update(
            {
                "bbox_width": int(bbox_width),
                "bbox_height": int(bbox_height),
                "bbox_coord_mode": "letterbox",
            }
        )
    else:
        payload["bbox_coord_mode"] = mode
    return payload


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
