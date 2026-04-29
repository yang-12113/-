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
    parser.add_argument("--result-dir", required=True)
    args = parser.parse_args()

    case_dir = Path(args.case_dir).resolve()
    result_dir = Path(args.result_dir).resolve()
    run_summary_path = result_dir / "run_summary.json"
    if not run_summary_path.exists():
        raise FileNotFoundError(f"缺失文件: {run_summary_path}")

    summary = read_json(run_summary_path)
    final_state = summary.get("final_state", {}) or {}

    expected = {
        "case_id": summary.get("case_id"),
        "num_tracks_records": summary.get("num_tracks_records"),
        "num_visible_frames": summary.get("num_visible_frames"),
        "num_uncertain_frames": summary.get("num_uncertain_frames"),
        "num_lost_frames": summary.get("num_lost_frames"),
        "final_state": {
            "target_locked": final_state.get("target_locked"),
            "target_track_id": final_state.get("target_track_id"),
            "visibility_state": final_state.get("visibility_state"),
        },
        "note": "Frozen from a successful run. Use for later regression checks."
    }

    out = case_dir / "expected_run_summary.json"
    write_json(out, expected)

    print("case_dir =", case_dir)
    print("result_dir =", result_dir)
    print("out =", out)
    print(json.dumps(expected, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()