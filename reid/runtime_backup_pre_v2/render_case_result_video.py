from __future__ import annotations
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"Failed to parse JSON with supported encodings: {path}")


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def clamp_xyxy(bbox, w, h):
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(w - 1, round(x1))))
    y1 = int(max(0, min(h - 1, round(y1))))
    x2 = int(max(0, min(w - 1, round(x2))))
    y2 = int(max(0, min(h - 1, round(y2))))
    return x1, y1, x2, y2


def fit_xyxy_to_frame(bbox, w, h):
    """Shift an out-of-frame render-only bbox back into view while preserving size."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    max_w = max(2.0, float(w - 1))
    max_h = max(2.0, float(h - 1))
    if bw > max_w:
        x1, x2 = 0.0, max_w
    else:
        if x1 < 0.0:
            x2 -= x1
            x1 = 0.0
        if x2 > max_w:
            x1 -= x2 - max_w
            x2 = max_w
    if bh > max_h:
        y1, y2 = 0.0, max_h
    else:
        if y1 < 0.0:
            y2 -= y1
            y1 = 0.0
        if y2 > max_h:
            y1 -= y2 - max_h
            y2 = max_h

    return clamp_xyxy([x1, y1, x2, y2], w, h)


def draw_box(frame, bbox, color, label=None, thickness=2):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_xyxy(bbox, w, h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def draw_dashed_box(frame, bbox, color, label=None, thickness=2, dash=12, gap=8):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = fit_xyxy_to_frame(bbox, w, h)
    if x2 <= x1 or y2 <= y1:
        return
    for start in range(x1, x2, dash + gap):
        end = min(x2, start + dash)
        cv2.line(frame, (start, y1), (end, y1), color, thickness)
        cv2.line(frame, (start, y2), (end, y2), color, thickness)
    for start in range(y1, y2, dash + gap):
        end = min(y2, start + dash)
        cv2.line(frame, (x1, start), (x1, end), color, thickness)
        cv2.line(frame, (x2, start), (x2, end), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def bbox_center(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def bbox_diag(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)


def make_bbox_from_center(cx, cy, width, height):
    half_w = max(1.0, float(width) / 2.0)
    half_h = max(1.0, float(height) / 2.0)
    return [float(cx) - half_w, float(cy) - half_h, float(cx) + half_w, float(cy) + half_h]


def bbox_size(bbox):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return max(2.0, x2 - x1), max(2.0, y2 - y1)


def shift_bbox_center_into_frame(bbox, w, h):
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = bbox_size([x1, y1, x2, y2])
    max_x = max(0.0, float(w - 1) - bw / 2.0)
    max_y = max(0.0, float(h - 1) - bh / 2.0)
    min_x = min(float(w - 1), bw / 2.0)
    min_y = min(float(h - 1), bh / 2.0)
    cx, cy = bbox_center([x1, y1, x2, y2])
    cx = max(min_x, min(max_x, cx))
    cy = max(min_y, min(max_y, cy))
    return make_bbox_from_center(cx, cy, min(bw, float(w - 1)), min(bh, float(h - 1)))


def predict_bbox(last_bbox, velocity, delta_frames, mode, max_center_offset_ratio):
    if not last_bbox:
        return None
    if mode == "hold" or velocity is None:
        return list(last_bbox)
    predicted = [float(v) + float(dv) * float(delta_frames) for v, dv in zip(last_bbox, velocity)]
    if mode == "linear_capped":
        last_cx, last_cy = bbox_center(last_bbox)
        pred_cx, pred_cy = bbox_center(predicted)
        dx = pred_cx - last_cx
        dy = pred_cy - last_cy
        offset = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        max_offset = bbox_diag(last_bbox) * float(max_center_offset_ratio)
        if offset > max_offset:
            scale = max_offset / offset
            predicted = [float(v) + float(dv) * float(delta_frames) * scale for v, dv in zip(last_bbox, velocity)]
    return predicted


def predict_bbox_step(previous_prediction_bbox, last_bbox, center_velocity, frame_shape, velocity_decay, age_frames):
    """Step a persistent render-only prediction until the target is visible again."""
    if previous_prediction_bbox is None:
        base = list(last_bbox)
    else:
        base = list(previous_prediction_bbox)

    h, w = frame_shape[:2]
    bw, bh = bbox_size(last_bbox)
    cx, cy = bbox_center(base)
    vx, vy = center_velocity if center_velocity is not None else (0.0, 0.0)
    decay = float(velocity_decay) ** max(0, int(age_frames) - 1)
    predicted = make_bbox_from_center(cx + float(vx) * decay, cy + float(vy) * decay, bw, bh)
    return shift_bbox_center_into_frame(predicted, w, h)


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def _load_render_data(result_dir: Path):
    """Load JSONL data files and build frame-indexed lookup dicts."""
    tracks_path = result_dir / "tracks.jsonl"
    identity_tracks_path = result_dir / "identity_tracks.jsonl"
    states_path = result_dir / "target_state.jsonl"
    score_path = result_dir / "score_log.jsonl"
    run_summary_path = result_dir / "run_summary.json"

    require_file(tracks_path, "tracks.jsonl")
    require_file(states_path, "target_state.jsonl")
    require_file(run_summary_path, "run_summary.json")

    tracks = read_jsonl(tracks_path)
    identity_tracks = read_jsonl(identity_tracks_path) if identity_tracks_path.exists() else []
    states = read_jsonl(states_path)
    scores = read_jsonl(score_path) if score_path.exists() else []

    tracks_by_frame = {}
    for t in tracks:
        fi = int(t.get("frame_index", -1))
        tracks_by_frame.setdefault(fi, []).append(t)

    state_by_frame = {}
    for s in states:
        fi = int(s.get("frame_index", -1))
        state_by_frame[fi] = s

    identity_by_frame = {}
    for row in identity_tracks:
        fi = int(row.get("frame_index", -1))
        identity_by_frame.setdefault(fi, []).append(row)

    score_map = {}
    for s in scores:
        score_map[(int(s.get("frame_index", -1)), s.get("track_id"))] = s.get("score")

    return {
        "tracks_by_frame": tracks_by_frame,
        "state_by_frame": state_by_frame,
        "identity_by_frame": identity_by_frame,
        "score_map": score_map,
        "run_summary_path": run_summary_path,
    }


def _render_all_frames(
    cap,
    writer,
    data,
    case_meta,
    video_path,
    case_dir,
    result_dir,
    fps,
    width,
    height,
    total_frames,
    out_video,
    draw_all_tracks,
    draw_prediction_box,
    prediction_max_age,
    prediction_mode,
    prediction_max_center_offset_ratio,
    prediction_velocity_decay,
    max_frames,
):
    """Main rendering loop: read frames, draw annotations, write output."""
    tracks_by_frame = data["tracks_by_frame"]
    state_by_frame = data["state_by_frame"]
    identity_by_frame = data["identity_by_frame"]
    score_map = data["score_map"]

    frame_index = 0
    written = 0
    last_target_bbox = None
    last_target_frame = None
    last_target_velocity = None
    last_target_center = None
    last_target_center_frame = None
    last_target_center_velocity = None
    prediction_bbox = None
    prediction_started_frame = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and written >= max_frames:
            break

        cur_tracks = tracks_by_frame.get(frame_index, [])
        cur_identity_rows = identity_by_frame.get(frame_index, [])
        cur_state = state_by_frame.get(frame_index, {})

        target_tid = cur_state.get("target_track_id")
        target_identity_id = cur_state.get("target_identity_id")
        target_locked = bool(cur_state.get("target_locked", False))
        vis_state = cur_state.get("visibility_state")
        target_bbox = cur_state.get("target_bbox_xyxy")
        state_prediction_bbox = cur_state.get("predicted_bbox_xyxy")
        state_prediction_source = cur_state.get("prediction_source")
        state_prediction_confidence = cur_state.get("prediction_confidence")
        state_prediction_age = cur_state.get("prediction_age")
        identity_score = cur_state.get("identity_score")
        lost_age = cur_state.get("lost_age")

        if draw_all_tracks:
            draw_rows = cur_identity_rows if cur_identity_rows else cur_tracks
            for t in draw_rows:
                bbox = t.get("bbox_xyxy")
                tid = t.get("track_id")
                identity_id = t.get("identity_id")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                if target_locked and tid == target_tid and identity_id == target_identity_id:
                    continue
                label = f"ID={identity_id} trk={tid}" if identity_id is not None else f"trk={tid}"
                sc = t.get("identity_score")
                if sc is None:
                    sc = score_map.get((frame_index, tid))
                if sc is not None:
                    label += f" s={float(sc):.3f}"
                draw_box(frame, bbox, (180, 180, 180), label=label, thickness=1)

        if isinstance(target_bbox, list) and len(target_bbox) == 4:
            if last_target_bbox is not None and last_target_frame is not None:
                delta = max(1, int(frame_index) - int(last_target_frame))
                last_target_velocity = [
                    (float(cur) - float(prev)) / float(delta)
                    for cur, prev in zip(target_bbox, last_target_bbox)
                ]
            cur_center = bbox_center(target_bbox)
            if last_target_center is not None and last_target_center_frame is not None:
                delta = max(1, int(frame_index) - int(last_target_center_frame))
                last_target_center_velocity = [
                    (float(cur_center[0]) - float(last_target_center[0])) / float(delta),
                    (float(cur_center[1]) - float(last_target_center[1])) / float(delta),
                ]
            last_target_center = cur_center
            last_target_center_frame = int(frame_index)
            last_target_bbox = [float(v) for v in target_bbox]
            last_target_frame = int(frame_index)
            prediction_bbox = None
            prediction_started_frame = None

            if vis_state == "BOUND_VISIBLE":
                color = (0, 255, 0)
            elif vis_state == "BOUND_UNCERTAIN":
                color = (0, 255, 255)
            else:
                color = (0, 0, 255)

            label = f"TARGET ID={target_identity_id} trk={target_tid} state={vis_state}"
            if identity_score is not None:
                label += f" score={float(identity_score):.3f}"
            draw_box(frame, target_bbox, color, label=label, thickness=3)
        else:
            draw_prediction_bbox = None
            prediction_age = None
            prediction_source = None
            prediction_confidence = None
            if draw_prediction_box and isinstance(state_prediction_bbox, list) and len(state_prediction_bbox) == 4:
                draw_prediction_bbox = [float(v) for v in state_prediction_bbox]
                prediction_age = int(state_prediction_age or 0)
                prediction_source = state_prediction_source or "target_state"
                prediction_confidence = state_prediction_confidence
            elif draw_prediction_box and last_target_bbox is not None and last_target_frame is not None:
                prediction_age = int(lost_age) if lost_age is not None else int(frame_index) - int(last_target_frame)
                if prediction_age <= int(prediction_max_age):
                    if prediction_mode == "center_decay":
                        if prediction_started_frame is None:
                            prediction_started_frame = int(frame_index)
                        age_from_start = max(1, int(frame_index) - int(prediction_started_frame) + 1)
                        prediction_bbox = predict_bbox_step(
                            prediction_bbox,
                            last_target_bbox,
                            last_target_center_velocity,
                            frame.shape,
                            prediction_velocity_decay,
                            age_from_start,
                        )
                        draw_prediction_bbox = prediction_bbox
                    else:
                        delta_frames = max(1, int(frame_index) - int(last_target_frame))
                        draw_prediction_bbox = predict_bbox(
                            last_target_bbox,
                            last_target_velocity,
                            delta_frames,
                            prediction_mode,
                            prediction_max_center_offset_ratio,
                        )
                    prediction_source = f"render_{prediction_mode}"
            if draw_prediction_bbox is not None:
                pred_label = f"PRED ID={target_identity_id} age={prediction_age} state={vis_state}"
                if prediction_source:
                    pred_label += f" src={prediction_source}"
                if prediction_confidence is not None:
                    pred_label += f" p={float(prediction_confidence):.3f}"
                if identity_score is not None:
                    pred_label += f" score={float(identity_score):.3f}"
                pred_color = (0, 165, 255) if vis_state == "BOUND_UNCERTAIN" else (0, 0, 255)
                draw_dashed_box(frame, draw_prediction_bbox, pred_color, label=pred_label, thickness=3)
            txt = f"TARGET ID={target_identity_id} state={vis_state} score={identity_score}"
            cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        header = f"case={case_meta.get('case_id')} frame={frame_index}/{max(total_frames-1,0)}"
        cv2.putText(frame, header, (20, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        footer = f"video={video_path.name}"
        cv2.putText(frame, footer, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)
        frame_index += 1
        written += 1

    return written


def _write_render_summary(
    result_dir,
    case_dir,
    case_meta,
    video_path,
    out_video,
    fps,
    width,
    height,
    total_frames,
    written,
    draw_all_tracks,
    draw_prediction_box,
    prediction_max_age,
    prediction_mode,
    prediction_max_center_offset_ratio,
    prediction_velocity_decay,
    max_frames,
    out_summary_json_path,
    run_summary_path,
    video_path_override_used,
):
    """Release resources, write render summary JSON, and print summary."""
    render_summary = {
        "created_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "case_dir": str(case_dir),
        "result_dir": str(result_dir),
        "run_summary_path": str(run_summary_path),
        "source_video": str(video_path),
        "case_meta_video_path": str(Path(case_meta["video_path"]).resolve()),
        "video_path_override_used": bool(video_path_override_used),
        "out_video": str(out_video),
        "out_video_exists": out_video.exists(),
        "out_video_size_bytes": out_video.stat().st_size if out_video.exists() else None,
        "written_frames": int(written),
        "source_fps": float(fps),
        "source_width": int(width),
        "source_height": int(height),
        "source_total_frames": int(total_frames),
        "draw_all_tracks": bool(draw_all_tracks),
        "draw_prediction_box": bool(draw_prediction_box),
        "prediction_max_age": int(prediction_max_age),
        "prediction_mode": prediction_mode,
        "prediction_max_center_offset_ratio": float(prediction_max_center_offset_ratio),
        "prediction_velocity_decay": float(prediction_velocity_decay),
        "max_frames": max_frames,
        "script_path": str(Path(__file__).resolve()),
        "script_mtime_local": datetime.fromtimestamp(Path(__file__).stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
    }
    if out_summary_json_path:
        out_summary_json = Path(out_summary_json_path).resolve()
        out_summary_json.parent.mkdir(parents=True, exist_ok=True)
        out_summary_json.write_text(json.dumps(render_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("case_dir =", case_dir)
    print("result_dir =", result_dir)
    print("source_video =", video_path)
    print("out_video =", out_video)
    print("written_frames =", written)
    print("draw_all_tracks =", bool(draw_all_tracks))
    print("draw_prediction_box =", bool(draw_prediction_box))
    if out_summary_json_path:
        print("render_summary =", Path(out_summary_json_path).resolve())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-video", required=True)
    parser.add_argument("--video-path", default=None, help="Optional source video override. Does not modify case_meta.json.")
    parser.add_argument("--out-summary-json", default=None, help="Optional render provenance summary JSON.")
    parser.add_argument("--draw-all-tracks", action="store_true")
    parser.add_argument("--draw-prediction-box", action="store_true", help="Draw render-only predicted target bbox when target bbox is null.")
    parser.add_argument("--prediction-max-age", type=int, default=180, help="Max target lost_age/frame age to draw prediction boxes.")
    parser.add_argument(
        "--prediction-mode",
        choices=("hold", "linear", "linear_capped", "center_decay"),
        default="center_decay",
        help="Render-only prediction from the last visible target bbox.",
    )
    parser.add_argument(
        "--prediction-max-center-offset-ratio",
        type=float,
        default=0.75,
        help="Cap linear_capped prediction center drift to this multiple of last target bbox diagonal.",
    )
    parser.add_argument(
        "--prediction-velocity-decay",
        type=float,
        default=0.96,
        help="Per-frame center velocity decay used by center_decay prediction mode.",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    out_video = Path(args.out_video).resolve()

    case_meta = read_json(case_dir / "case_meta.json")
    video_path = Path(args.video_path).resolve() if args.video_path else Path(case_meta["video_path"]).resolve()
    require_file(video_path, "source video")

    data = _load_render_data(result_dir)
    run_summary_path = data["run_summary_path"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {out_video}")

    written = _render_all_frames(
        cap, writer, data, case_meta, video_path, case_dir, result_dir,
        fps, width, height, total_frames, out_video,
        args.draw_all_tracks, args.draw_prediction_box,
        args.prediction_max_age, args.prediction_mode,
        args.prediction_max_center_offset_ratio,
        args.prediction_velocity_decay, args.max_frames,
    )

    cap.release()
    writer.release()

    _write_render_summary(
        result_dir, case_dir, case_meta, video_path, out_video,
        fps, width, height, total_frames, written,
        args.draw_all_tracks, args.draw_prediction_box,
        args.prediction_max_age, args.prediction_mode,
        args.prediction_max_center_offset_ratio,
        args.prediction_velocity_decay, args.max_frames,
        args.out_summary_json, run_summary_path, args.video_path,
    )


if __name__ == "__main__":
    main()
