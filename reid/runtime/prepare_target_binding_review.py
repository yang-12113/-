from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_json(path: Path) -> Any:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def is_person(det: dict[str, Any]) -> bool:
    return det.get("class_name") == "person" or det.get("class_id") == 0


def person_detections(frame: dict[str, Any], min_score: float) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for det_index, det in enumerate(frame.get("detections", []) or []):
        if not isinstance(det, dict) or not is_person(det):
            continue
        bbox = det.get("bbox_xyxy")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        if float(det.get("score", 0.0)) < float(min_score):
            continue
        out.append((int(det_index), det))
    return out


def parse_frames(text: str | None) -> list[int] | None:
    if not text:
        return None
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    return values


def choose_review_frames(frames: list[dict[str, Any]], *, num_frames: int, min_score: float) -> list[int]:
    candidates = []
    multi = []
    for frame in frames:
        frame_index = int(frame.get("frame_index", 0))
        dets = person_detections(frame, min_score)
        if not dets:
            continue
        best_score = max(float(det.get("score", 0.0)) for _idx, det in dets)
        candidates.append({"frame_index": frame_index, "best_score": best_score, "count": len(dets)})
        if len(dets) > 1:
            multi.append(frame_index)
    if not candidates:
        return []

    selected: list[int] = []

    def add(frame_index: int) -> None:
        if frame_index not in selected:
            selected.append(int(frame_index))

    add(candidates[0]["frame_index"])
    add(candidates[-1]["frame_index"])
    for item in sorted(candidates, key=lambda x: (x["best_score"], x["count"]), reverse=True)[: max(2, num_frames // 3)]:
        add(item["frame_index"])
    for frame_index in multi[: max(1, num_frames // 4)]:
        add(frame_index)

    ordered = [item["frame_index"] for item in candidates]
    if len(ordered) > 1:
        for pos in np.linspace(0, len(ordered) - 1, num=max(1, int(num_frames))):
            add(ordered[int(round(float(pos)))])

    return sorted(selected[: int(num_frames)])


def clamp_box(bbox: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width - 1, int(round(x2))))
    y2 = max(0, min(height - 1, int(round(y2))))
    return x1, y1, x2, y2


def draw_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y0 = max(0, y - th - 10)
    cv2.rectangle(frame, (x, y0), (x + tw + 8, y0 + th + 8), color, -1)
    cv2.putText(frame, text, (x + 4, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def make_contact_sheet(images: list[np.ndarray], cols: int = 3, tile_width: int = 480) -> np.ndarray:
    if not images:
        raise ValueError("No images for contact sheet")
    tiles = []
    for img in images:
        h, w = img.shape[:2]
        scale = float(tile_width) / max(1.0, float(w))
        tile = cv2.resize(img, (tile_width, max(1, int(round(h * scale)))))
        tiles.append(tile)
    max_h = max(tile.shape[0] for tile in tiles)
    padded = []
    for tile in tiles:
        if tile.shape[0] < max_h:
            pad = np.zeros((max_h - tile.shape[0], tile.shape[1], 3), dtype=tile.dtype)
            tile = cv2.vconcat([tile, pad])
        padded.append(tile)
    while len(padded) % cols:
        padded.append(np.zeros_like(padded[0]))
    rows = []
    for start in range(0, len(padded), cols):
        rows.append(cv2.hconcat(padded[start : start + cols]))
    return cv2.vconcat(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create annotated target-binding review frames from video detections.")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--detection-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--frames", default=None, help="Optional comma-separated frame indices to render.")
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--topk-per-frame", type=int, default=8)
    args = parser.parse_args()

    video_path = Path(args.video_path).resolve()
    detection_json = Path(args.detection_json).resolve()
    out_dir = Path(args.out_dir).resolve()
    image_dir = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")
    if not detection_json.exists():
        raise FileNotFoundError(f"Missing detection JSON: {detection_json}")

    frames = read_json(detection_json)
    if not isinstance(frames, list):
        raise ValueError(f"Detection JSON root must be list: {detection_json}")
    by_frame = {int(frame.get("frame_index", pos)): frame for pos, frame in enumerate(frames)}
    selected_frames = parse_frames(args.frames) or choose_review_frames(frames, num_frames=args.num_frames, min_score=args.min_score)
    if not selected_frames:
        raise RuntimeError("No review frames with person detections were found")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    candidates: list[dict[str, Any]] = []
    rendered_images = []
    for frame_index in selected_frames:
        frame_payload = by_frame.get(int(frame_index))
        if frame_payload is None:
            continue
        dets = person_detections(frame_payload, args.min_score)
        dets = sorted(dets, key=lambda pair: float(pair[1].get("score", 0.0)), reverse=True)[: args.topk_per_frame]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if not ok:
            continue
        height, width = frame.shape[:2]
        annotated = frame.copy()
        cv2.putText(
            annotated,
            f"case={args.case_id} frame={frame_index}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for det_index, det in dets:
            candidate_id = len(candidates)
            bbox = [float(v) for v in det["bbox_xyxy"]]
            x1, y1, x2, y2 = clamp_box(bbox, width, height)
            color = (0, 200, 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            label = f"cand={candidate_id} det={det_index} s={float(det.get('score', 0.0)):.3f}"
            draw_label(annotated, label, x1, y1, color)
            candidates.append(
                {
                    "candidate_id": int(candidate_id),
                    "frame_index": int(frame_index),
                    "det_index": int(det_index),
                    "bbox_xyxy": bbox,
                    "score": float(det.get("score", 0.0)),
                    "class_id": int(det.get("class_id", 0)),
                    "class_name": str(det.get("class_name", "person")),
                    "target_binding_init": {
                        "init_frame_index": int(frame_index),
                        "selected_bbox_xyxy": bbox,
                    },
                }
            )
        image_path = image_dir / f"frame_{int(frame_index):04d}_candidates.jpg"
        cv2.imwrite(str(image_path), annotated)
        rendered_images.append(annotated)
    cap.release()

    sheet_path = out_dir / "candidate_contact_sheet.jpg"
    if rendered_images:
        cv2.imwrite(str(sheet_path), make_contact_sheet(rendered_images))

    manifest = {
        "case_id": args.case_id,
        "video_path": str(video_path),
        "detection_json": str(detection_json),
        "out_dir": str(out_dir),
        "selected_frames": selected_frames,
        "min_score": float(args.min_score),
        "topk_per_frame": int(args.topk_per_frame),
        "candidate_count": len(candidates),
        "contact_sheet": str(sheet_path),
        "frame_image_dir": str(image_dir),
        "candidates": candidates,
        "instructions": "Pick one candidate_id that is the target person. Copy its target_binding_init object into target_binding_init.json for a real case.",
    }
    write_json(out_dir / "target_binding_review_manifest.json", manifest)
    readme = [
        f"# Target Binding Review: {args.case_id}",
        "",
        "This review pack is for selecting a real target initialization box.",
        "Round2 probe results are not identity ground truth until a human picks the target.",
        "",
        f"- Video: `{video_path}`",
        f"- Detection JSON: `{detection_json}`",
        f"- Contact sheet: `{sheet_path}`",
        f"- Manifest: `{out_dir / 'target_binding_review_manifest.json'}`",
        "",
        "How to use:",
        "1. Open the contact sheet or individual frame images.",
        "2. Choose the `cand=<id>` that corresponds to the target person.",
        "3. Copy that candidate's `target_binding_init` JSON into a case directory.",
        "4. Re-run ByteTrack bridge crosscase with a real case instead of auto-selected probe.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(json.dumps({"ok": True, "out_dir": str(out_dir), "candidate_count": len(candidates), "contact_sheet": str(sheet_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
