from __future__ import annotations
import argparse
import json
from pathlib import Path


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"无法读取 JSON: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--detection-json-path", required=True)
    parser.add_argument("--detector-run", required=True)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--init-frame-index", type=int, required=True)
    parser.add_argument("--selected-candidate-id", type=int, default=0)
    parser.add_argument("--selected-bbox-xyxy", default=None, help='可选；若不传，则默认取 candidates[0].bbox_xyxy')
    parser.add_argument("--label", default="target_farmer")
    parser.add_argument("--class-name", default="person")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)

    case_meta = {
        "case_id": args.case_id,
        "video_path": str(Path(args.video_path).resolve()),
        "detection_json_path": str(Path(args.detection_json_path).resolve()),
        "detector_run": args.detector_run,
        "init_frame_index": args.init_frame_index,
        "active_frame_range": None,
        "notes": "auto-generated-by-bootstrap_new_case.py"
    }
    write_json(case_dir / "case_meta.json", case_meta)

    det_json = read_json(Path(args.detection_json_path))
    frame_obj = None
    for fr in det_json:
        if int(fr.get("frame_index", -1)) == args.init_frame_index:
            frame_obj = fr
            break
    if frame_obj is None:
        raise RuntimeError(f"未找到 init_frame_index={args.init_frame_index}")

    dets = frame_obj.get("detections", [])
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

    if not candidates:
        raise RuntimeError("init frame 没有可用候选框，无法生成 binding")

    write_json(case_dir / "target_binding_candidates.json", {
        "case_id": args.case_id,
        "init_frame_index": args.init_frame_index,
        "candidates": candidates,
    })

    if args.selected_bbox_xyxy is not None:
        bbox = json.loads(args.selected_bbox_xyxy)
    else:
        sel = None
        for item in candidates:
            if int(item["candidate_id"]) == int(args.selected_candidate_id):
                sel = item
                break
        if sel is None:
            raise RuntimeError(f"selected_candidate_id={args.selected_candidate_id} 不在 candidates 中")
        bbox = sel["bbox_xyxy"]

    binding_init = {
        "case_id": args.case_id,
        "source": "manual_select_from_candidates",
        "init_frame_index": args.init_frame_index,
        "selected_candidate_id": int(args.selected_candidate_id),
        "selected_bbox_xyxy": bbox,
        "label": args.label
    }
    write_json(case_dir / "target_binding_init.json", binding_init)

    print("created_case_dir =", case_dir)
    print("created =", case_dir / "case_meta.json")
    print("created =", case_dir / "target_binding_candidates.json")
    print("created =", case_dir / "target_binding_init.json")
    print("num_candidates =", len(candidates))
    print("selected_candidate_id =", args.selected_candidate_id)
    print("selected_bbox_xyxy =", bbox)


if __name__ == "__main__":
    main()