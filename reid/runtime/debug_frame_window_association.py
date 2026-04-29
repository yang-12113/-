from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


IMPORTANT_EVENTS = {
    "TARGET_MOTION_PREDICTED",
    "TARGET_REENTERED_REID",
    "TARGET_TRACK_SWITCHED_COMPETITIVE",
    "TARGET_BBOX_REFINED",
    "TARGET_FEATURE_UPDATE_SUPPRESSED_SUSPICIOUS",
    "TARGET_GALLERY_REFRESH_SUPPRESSED_SUSPICIOUS",
    "IDENTITY_REACTIVATED",
    "KEEP_TRACK_BIND",
    "GALLERY_REFRESH",
}


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def parse_frame_range(value: str) -> tuple[int, int]:
    if ":" not in value:
        frame = int(value)
        return frame, frame
    start, end = value.split(":", 1)
    return int(start), int(end)


def group_by_frame(rows: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for row in rows:
        frame_index = row.get("frame_index")
        if frame_index is None:
            continue
        out.setdefault(int(frame_index), []).append(row)
    return out


def load_detections(path: Path) -> dict[int, list[dict]]:
    raw = read_json(path)
    frames = raw.get("frames", []) if isinstance(raw, dict) else raw
    out: dict[int, list[dict]] = {}
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue
        frame_index = int(frame.get("frame_index", index))
        rows = []
        for det_index, det in enumerate(frame.get("detections", [])):
            if det.get("class_name") != "person" and det.get("class_id") != 0:
                continue
            bbox = det.get("bbox_xyxy")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            rows.append(
                {
                    "det_index": int(det_index),
                    "bbox_xyxy": [float(v) for v in bbox],
                    "score": float(det.get("score", 0.0)),
                }
            )
        out[frame_index] = rows
    return out


def rounded_bbox(bbox):
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    return [round(float(v), 1) for v in bbox]


def draw_box(frame, bbox, color, label):
    if not isinstance(bbox, list) or len(bbox) != 4:
        return
    h, w = frame.shape[:2]
    x1 = int(max(0, min(w - 1, round(float(bbox[0])))))
    y1 = int(max(0, min(h - 1, round(float(bbox[1])))))
    x2 = int(max(0, min(w - 1, round(float(bbox[2])))))
    y2 = int(max(0, min(h - 1, round(float(bbox[3])))))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)


def render_text_panel(lines: list[str], width: int, height: int) -> np.ndarray:
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    y = 22
    for line in lines:
        cv2.putText(panel, line[:95], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1, cv2.LINE_AA)
        y += 20
        if y > height - 10:
            break
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit detector/ByteTrack/runtime association over a frame window.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--detection-json", required=True)
    parser.add_argument("--tracks-jsonl", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--frames", default="300:340")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = parse_frame_range(args.frames)

    detections_by_frame = load_detections(Path(args.detection_json))
    bytetrack_by_frame = group_by_frame(read_jsonl(Path(args.tracks_jsonl)))
    runtime_tracks_by_frame = group_by_frame(read_jsonl(result_dir / "tracks.jsonl"))
    identity_rows = [row for row in read_jsonl(result_dir / "identity_tracks.jsonl") if row.get("identity_id") == 1]
    identity_by_frame = group_by_frame(identity_rows)
    candidate_by_frame = group_by_frame(read_jsonl(result_dir / "target_candidate_log.jsonl"))
    events_by_frame = group_by_frame(read_jsonl(result_dir / "reid_events.jsonl"))
    target_state_by_frame = {int(row["frame_index"]): row for row in read_jsonl(result_dir / "target_state.jsonl")}

    cap = cv2.VideoCapture(str(Path(args.video_path)))
    rows = []
    for frame_index in range(start, end + 1):
        candidates = sorted(
            candidate_by_frame.get(frame_index, []),
            key=lambda row: float(row.get("effective_score", 0.0) or 0.0),
            reverse=True,
        )
        events = [
            row
            for row in events_by_frame.get(frame_index, [])
            if (row.get("event_type") or row.get("event")) in IMPORTANT_EVENTS
        ]
        state = target_state_by_frame.get(frame_index, {})
        row = {
            "frame_index": int(frame_index),
            "detections": [
                {"det_index": det["det_index"], "bbox_xyxy": rounded_bbox(det["bbox_xyxy"]), "score": round(det["score"], 4)}
                for det in detections_by_frame.get(frame_index, [])
            ],
            "bytetrack": [
                {
                    "track_id": track.get("track_id"),
                    "bbox_xyxy": rounded_bbox(track.get("bbox_xyxy")),
                    "score": round(float(track.get("score", 0.0)), 4),
                    "source_det_index": track.get("source_det_index"),
                    "source_iou": round(float(track.get("source_iou", 0.0)), 4),
                }
                for track in bytetrack_by_frame.get(frame_index, [])
            ],
            "runtime_tracks": [
                {
                    "track_id": track.get("track_id"),
                    "identity_id": track.get("identity_id"),
                    "bbox_xyxy": rounded_bbox(track.get("bbox_xyxy")),
                    "score": round(float(track.get("score", 0.0)), 4),
                    "source_det_index": track.get("source_det_index"),
                }
                for track in runtime_tracks_by_frame.get(frame_index, [])
            ],
            "target_state": {
                key: state.get(key)
                for key in [
                    "visibility_state",
                    "target_track_id",
                    "target_identity_id",
                    "identity_score",
                    "target_bbox_xyxy",
                    "predicted_bbox_xyxy",
                    "prediction_source",
                    "prediction_age",
                    "lost_age",
                ]
            },
            "target_identity_rows": [
                {
                    "track_id": item.get("track_id"),
                    "bbox_xyxy": rounded_bbox(item.get("bbox_xyxy")),
                    "identity_score": round(float(item.get("identity_score", 0.0)), 4),
                }
                for item in identity_by_frame.get(frame_index, [])
            ],
            "top_candidates": [
                {
                    "track_id": item.get("track_id"),
                    "appearance_score": round(float(item.get("appearance_score", 0.0) or 0.0), 4),
                    "spatial_score": round(float(item.get("spatial_score", 0.0) or 0.0), 4),
                    "quality_score": round(float(item.get("quality_score", 0.0) or 0.0), 4),
                    "effective_score": round(float(item.get("effective_score", 0.0) or 0.0), 4),
                    "merged_suspicious": bool(item.get("merged_suspicious", False)),
                    "quality_reasons": item.get("quality_reasons", []),
                }
                for item in candidates[:5]
            ],
            "events": [
                {
                    "event_type": item.get("event_type") or item.get("event"),
                    "track_id": item.get("track_id"),
                    "reason": item.get("reason"),
                }
                for item in events
            ],
        }
        rows.append(row)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if ok:
            raw = frame.copy()
            overlay = frame.copy()
            for det in row["detections"]:
                draw_box(raw, det["bbox_xyxy"], (255, 180, 0), f"det{det['det_index']} {det['score']:.2f}")
            for track in row["bytetrack"]:
                draw_box(raw, track["bbox_xyxy"], (255, 255, 0), f"bt{track['track_id']} {track['score']:.2f}")
            for track in row["runtime_tracks"]:
                color = (255, 120, 0) if track.get("identity_id") != 1 else (0, 255, 0)
                draw_box(overlay, track["bbox_xyxy"], color, f"id{track.get('identity_id')} trk{track.get('track_id')}")
            state = row["target_state"]
            draw_box(overlay, state.get("target_bbox_xyxy"), (0, 255, 0), "target")
            draw_box(overlay, state.get("predicted_bbox_xyxy"), (0, 165, 255), "prediction")
            panel_lines = [
                f"frame={frame_index}",
                f"state={state.get('visibility_state')} tid={state.get('target_track_id')} score={state.get('identity_score')}",
                f"pred={state.get('prediction_source')} age={state.get('prediction_age')}",
                "candidates:",
            ]
            for cand in row["top_candidates"]:
                panel_lines.append(
                    f"trk={cand['track_id']} app={cand['appearance_score']:.3f} sp={cand['spatial_score']:.3f} "
                    f"q={cand['quality_score']:.3f} eff={cand['effective_score']:.3f} {','.join(cand['quality_reasons'])}"
                )
            panel_lines.append("events: " + ",".join(event["event_type"] for event in row["events"][:5]))
            panel = render_text_panel(panel_lines, 720, frame.shape[0])
            montage = np.hstack([raw, overlay, panel])
            cv2.imwrite(str(out_dir / f"frame_{frame_index:04d}_diagnostic.jpg"), montage)
    cap.release()

    (out_dir / "frame_window_association.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Frame Window Association Audit", "", f"- result_dir: `{result_dir}`", f"- frames: `{start}:{end}`", ""]
    lines.append("| frame | state | target_track | pred_source | top candidates | events |")
    lines.append("|---:|---|---:|---|---|---|")
    for row in rows:
        state = row["target_state"]
        top = "; ".join(
            f"t{cand['track_id']} app={cand['appearance_score']:.2f} sp={cand['spatial_score']:.2f} eff={cand['effective_score']:.2f}"
            for cand in row["top_candidates"][:3]
        )
        events = ",".join(event["event_type"] for event in row["events"][:4])
        lines.append(
            f"| {row['frame_index']} | {state.get('visibility_state')} | {state.get('target_track_id')} | "
            f"{state.get('prediction_source')} | {top} | {events} |"
        )
    (out_dir / "frame_window_association.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"out_dir = {out_dir}")
    print(f"json = {out_dir / 'frame_window_association.json'}")
    print(f"md = {out_dir / 'frame_window_association.md'}")


if __name__ == "__main__":
    main()
