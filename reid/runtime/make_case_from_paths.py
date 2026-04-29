from __future__ import annotations
import argparse
import json
from pathlib import Path

def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--detection-json-path", required=True)
    parser.add_argument("--detector-run", required=True)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--init-frame-index", type=int, required=True)
    parser.add_argument("--selected-candidate-id", type=int, required=True)
    parser.add_argument("--selected-bbox-xyxy", required=True, help='格式: "[x1,y1,x2,y2]"')
    parser.add_argument("--label", default="target_farmer")
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)

    try:
        bbox = json.loads(args.selected_bbox_xyxy)
    except Exception as e:
        raise RuntimeError(f"selected_bbox_xyxy 解析失败: {e}")

    case_meta = {
        "case_id": args.case_id,
        "video_path": str(Path(args.video_path).resolve()),
        "detection_json_path": str(Path(args.detection_json_path).resolve()),
        "detector_run": args.detector_run,
        "init_frame_index": args.init_frame_index,
        "active_frame_range": None,
        "notes": "auto-generated-by-make_case_from_paths.py"
    }

    binding_init = {
        "case_id": args.case_id,
        "source": "manual_select_from_candidates",
        "init_frame_index": args.init_frame_index,
        "selected_candidate_id": args.selected_candidate_id,
        "selected_bbox_xyxy": bbox,
        "label": args.label
    }

    write_json(case_dir / "case_meta.json", case_meta)
    write_json(case_dir / "target_binding_init.json", binding_init)

    print("created_case_dir =", case_dir)
    print("created =", case_dir / "case_meta.json")
    print("created =", case_dir / "target_binding_init.json")
    print("note = target_binding_candidates.json 需要你按 init frame 的检测结果手工补齐或另行生成")

if __name__ == "__main__":
    main()