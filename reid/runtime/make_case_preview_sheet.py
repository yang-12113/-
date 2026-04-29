from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"无法读取 JSON: {path}")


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


def draw_box(frame, bbox, color, label=None, thickness=2):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clamp_xyxy(bbox, w, h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def choose_frame_indices(states, count):
    if not states:
        return []
    idxs = sorted(int(s.get("frame_index", -1)) for s in states if s.get("frame_index") is not None)
    if not idxs:
        return []
    if count <= 1:
        return [idxs[-1]]
    picks = []
    n = len(idxs)
    for i in range(count):
        pos = round(i * (n - 1) / (count - 1))
        picks.append(idxs[pos])
    # 去重保序
    out = []
    seen = set()
    for x in picks:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-image", required=True)
    parser.add_argument("--num-frames", type=int, default=6)
    parser.add_argument("--cols", type=int, default=3)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    out_image = Path(args.out_image).resolve()

    case_meta = read_json(case_dir / "case_meta.json")
    video_path = Path(case_meta["video_path"]).resolve()
    states = read_jsonl(result_dir / "target_state.jsonl")

    if not video_path.exists():
        raise FileNotFoundError(f"原视频不存在: {video_path}")

    state_by_frame = {}
    for s in states:
        state_by_frame[int(s.get("frame_index", -1))] = s

    frame_ids = choose_frame_indices(states, args.num_frames)
    if not frame_ids:
        raise RuntimeError("没有可用于预览的 frame_index")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    tiles = []
    for fi in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok:
            continue
        st = state_by_frame.get(fi, {})
        bbox = st.get("target_bbox_xyxy")
        vis_state = st.get("visibility_state")
        identity_id = st.get("target_identity_id")
        tid = st.get("target_track_id")
        score = st.get("identity_score")

        if isinstance(bbox, list) and len(bbox) == 4:
            color = (0, 255, 0) if vis_state == "BOUND_VISIBLE" else (0, 255, 255) if vis_state == "BOUND_UNCERTAIN" else (0, 0, 255)
            label = f"f={fi} ID={identity_id} trk={tid} {vis_state}"
            if score is not None:
                label += f" s={float(score):.3f}"
            draw_box(frame, bbox, color, label=label, thickness=3)
        else:
            cv2.putText(frame, f"f={fi} ID={identity_id} state={vis_state}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        tiles.append(frame)

    cap.release()

    if not tiles:
        raise RuntimeError("未成功读取任何关键帧")

    cols = max(1, int(args.cols))
    rows = (len(tiles) + cols - 1) // cols
    h, w = tiles[0].shape[:2]

    while len(tiles) < rows * cols:
        tiles.append(np.zeros_like(tiles[0]))

    row_imgs = []
    for r in range(rows):
        row_imgs.append(cv2.hconcat(tiles[r*cols:(r+1)*cols]))
    sheet = cv2.vconcat(row_imgs)

    out_image.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_image), sheet)
    if not ok:
        raise RuntimeError(f"写出失败: {out_image}")

    print("case_dir =", case_dir)
    print("result_dir =", result_dir)
    print("source_video =", video_path)
    print("out_image =", out_image)
    print("frame_ids =", frame_ids)
    print("num_tiles =", len(frame_ids))


if __name__ == "__main__":
    main()
