from __future__ import annotations
import argparse
import json
from pathlib import Path

def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"无法读取 JSON: {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detection-json-path", required=True)
    parser.add_argument("--init-frame-index", type=int, required=True)
    parser.add_argument("--class-name", default="person")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    det_json_path = Path(args.detection_json_path).resolve()
    if not det_json_path.exists():
        raise FileNotFoundError(f"detection_json_path 不存在: {det_json_path}")

    frames = read_json(det_json_path)
    if not isinstance(frames, list):
        raise RuntimeError("detection json 顶层必须是 list")

    frame_obj = None
    for fr in frames:
        if int(fr.get("frame_index", -1)) == args.init_frame_index:
            frame_obj = fr
            break
    if frame_obj is None:
        raise RuntimeError(f"未找到 init_frame_index={args.init_frame_index}")

    dets = frame_obj.get("detections", [])
    if not isinstance(dets, list):
        raise RuntimeError("detections 字段必须是 list")

    candidates = []
    for det in dets:
        if not isinstance(det, dict):
            continue
        if det.get("class_name") != args.class_name:
            continue
        score = float(det.get("score", 0.0))
        if score < args.min_score:
            continue
        bbox = det.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        candidates.append({
            "candidate_id": len(candidates),
            "bbox_xyxy": bbox,
            "score": score,
            "class_name": det.get("class_name"),
            "class_id": det.get("class_id"),
        })

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)[: args.topk]
    for i, item in enumerate(candidates):
        item["candidate_id"] = i

    print("detection_json_path =", det_json_path)
    print("init_frame_index =", args.init_frame_index)
    print("num_candidates =", len(candidates))
    print(json.dumps({
        "init_frame_index": args.init_frame_index,
        "candidates": candidates
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()