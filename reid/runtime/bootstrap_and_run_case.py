from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "reid" / "runtime"
CLI = RUNTIME / "run_case_runtime_cli.py"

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
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--detection-json-path", required=True)
    parser.add_argument("--detector-run", required=True)
    parser.add_argument("--case-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--init-frame-index", type=int, required=True)
    parser.add_argument("--selected-candidate-id", type=int, required=True)
    parser.add_argument("--label", default="target_farmer")
    parser.add_argument("--class-name", default="person")
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--runtime-config", default=None)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    video_path = Path(args.video_path).resolve()
    det_json_path = Path(args.detection_json_path).resolve()

    if not CLI.exists():
        raise FileNotFoundError(f"缺失脚本: {CLI}")
    if not video_path.exists():
        raise FileNotFoundError(f"video_path 不存在: {video_path}")
    if not det_json_path.exists():
        raise FileNotFoundError(f"detection_json_path 不存在: {det_json_path}")

    case_dir.mkdir(parents=True, exist_ok=True)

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

    if not candidates:
        raise RuntimeError("init frame 没有可用候选框")
    sel = None
    for item in candidates:
        if int(item["candidate_id"]) == int(args.selected_candidate_id):
            sel = item
            break
    if sel is None:
        raise RuntimeError(f"selected_candidate_id={args.selected_candidate_id} 不在 candidates 中")

    case_meta = {
        "case_id": args.case_id,
        "video_path": str(video_path),
        "detection_json_path": str(det_json_path),
        "detector_run": args.detector_run,
        "init_frame_index": args.init_frame_index,
        "active_frame_range": None,
        "notes": "auto-generated-by-bootstrap_and_run_case.py"
    }
    write_json(case_dir / "case_meta.json", case_meta)

    cand_json = {
        "case_id": args.case_id,
        "init_frame_index": args.init_frame_index,
        "candidates": candidates,
    }
    write_json(case_dir / "target_binding_candidates.json", cand_json)

    binding_init = {
        "case_id": args.case_id,
        "source": "manual_select_from_candidates",
        "init_frame_index": args.init_frame_index,
        "selected_candidate_id": int(args.selected_candidate_id),
        "selected_bbox_xyxy": sel["bbox_xyxy"],
        "label": args.label
    }
    write_json(case_dir / "target_binding_init.json", binding_init)

    print("case_dir =", case_dir)
    print("result_dir =", result_dir)
    print("created =", case_dir / "case_meta.json")
    print("created =", case_dir / "target_binding_candidates.json")
    print("created =", case_dir / "target_binding_init.json")
    print("selected_candidate_id =", sel["candidate_id"])
    print("selected_bbox_xyxy =", sel["bbox_xyxy"])
    print("selected_score =", sel["score"])

    cmd = [
        sys.executable,
        str(CLI),
        "--case-dir", str(case_dir),
        "--result-dir", str(result_dir),
    ]
    if args.runtime_config:
        cmd.extend(["--runtime-config", str(Path(args.runtime_config).resolve())])

    print("run_cmd =", cmd)
    proc = subprocess.run(cmd, cwd=str(RUNTIME), timeout=300)
    print("cli_exit_code =", proc.returncode)
    raise SystemExit(proc.returncode)

if __name__ == "__main__":
    main()
