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


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--init-frame-index", type=int, required=True)
    parser.add_argument("--class-name", default="person")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    case_meta_path = case_dir / "case_meta.json"
    if not case_meta_path.exists():
        raise FileNotFoundError(f"缺失文件: {case_meta_path}")

    case_meta = read_json(case_meta_path)
    det_json_path = Path(case_meta["detection_json_path"])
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
    # 重新编号，避免截断后 id 不连续
    for i, item in enumerate(candidates):
        item["candidate_id"] = i

    out = {
        "case_id": case_meta["case_id"],
        "init_frame_index": args.init_frame_index,
        "candidates": candidates,
    }

    out_path = case_dir / "target_binding_candidates.json"
    write_json(out_path, out)

    print("case_dir =", case_dir)
    print("init_frame_index =", args.init_frame_index)
    print("detection_json_path =", det_json_path)
    print("num_candidates =", len(candidates))
    print("out =", out_path)
    if candidates:
        print("top_candidate_bbox_xyxy =", candidates[0]["bbox_xyxy"])
        print("top_candidate_score =", candidates[0]["score"])


if __name__ == "__main__":
    main()