import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_JSON = PROJECT_ROOT / "docs" / "reid_mars_x05_ab_comparison_20260425.json"
DEFAULT_OUT_MD = PROJECT_ROOT / "docs" / "reid_mars_x05_ab_comparison_20260425.md"


def _read_json(path):
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return json.loads(Path(path).read_text(encoding=enc))
        except Exception:
            continue
    raise RuntimeError(f"failed to read json: {path}")


def _event_counts(result_dir):
    counts = {}
    path = Path(result_dir) / "reid_events.jsonl"
    if not path.exists():
        return counts
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            et = row.get("event_type", "")
            counts[et] = counts.get(et, 0) + 1
    return dict(sorted(counts.items()))


def _summarize(name, result_dir):
    result_dir = Path(result_dir)
    summary = _read_json(result_dir / "run_summary.json")
    audit_path = result_dir / "runtime_generalization_audit.json"
    render_check_path = result_dir / "render_artifact_check.json"
    artifact_path = result_dir / "artifact_check.json"
    audit = _read_json(audit_path) if audit_path.exists() else {}
    render_check = _read_json(render_check_path) if render_check_path.exists() else {}
    artifact = _read_json(artifact_path) if artifact_path.exists() else {}
    return {
        "name": name,
        "result_dir": str(result_dir),
        "runtime_config_path": summary.get("runtime_config_path"),
        "target_identity_id": summary.get("target_identity_id"),
        "num_frames": summary.get("num_frames"),
        "visible": summary.get("num_visible_frames"),
        "uncertain": summary.get("num_uncertain_frames"),
        "lost": summary.get("num_lost_frames"),
        "prediction": summary.get("num_prediction_frames"),
        "unique_identities": summary.get("num_unique_identity_ids"),
        "mean_event_top1_score": summary.get("mean_event_top1_score"),
        "max_identity_score_seen": summary.get("max_identity_score_seen"),
        "final_state": summary.get("final_state"),
        "audit_ok": audit.get("ok"),
        "target_identity_constant": audit.get("target_check", {}).get("target_identity_constant"),
        "duplicate_identity_frame_count": audit.get("same_frame_assignment_check", {}).get("duplicate_identity_frame_count"),
        "duplicate_track_frame_count": audit.get("same_frame_assignment_check", {}).get("duplicate_track_frame_count"),
        "generic_suspicious_ratio": audit.get("event_quality_stats", {}).get("generic_track_merged_suspicious_ratio"),
        "candidate_suspicious_ratio": audit.get("event_quality_stats", {}).get("candidate_merged_suspicious_ratio"),
        "event_counts": _event_counts(result_dir),
        "artifact_ok": artifact.get("ok"),
        "render_ok": render_check.get("ok"),
        "render_video": render_check.get("video", {}).get("path"),
    }


def _delta(candidate, baseline):
    keys = ["visible", "uncertain", "lost", "prediction", "unique_identities", "mean_event_top1_score"]
    return {k: (candidate.get(k) - baseline.get(k) if candidate.get(k) is not None and baseline.get(k) is not None else None) for k in keys}


def _write_md(payload, out_md):
    lines = ["# ReID MARS x0.5 A/B Comparison", ""]
    lines.append("This comparison does not train. It only swaps the runtime ReID checkpoint/config while keeping the same detector JSON, ByteTrack tracks, and case binding.")
    lines.append("")
    for case in payload["cases"]:
        lines.append(f"## {case['case_name']}")
        lines.append("")
        b = case["baseline"]
        c = case["candidate"]
        d = case["delta_candidate_minus_baseline"]
        lines.append("| Metric | Baseline x0.25 | Candidate x0.5 | Delta |")
        lines.append("|---|---:|---:|---:|")
        for key in ["visible", "uncertain", "lost", "prediction", "unique_identities", "mean_event_top1_score"]:
            lines.append(f"| {key} | `{b.get(key)}` | `{c.get(key)}` | `{d.get(key)}` |")
        lines.append("")
        lines.append(f"- baseline result: `{b['result_dir']}`")
        lines.append(f"- candidate result: `{c['result_dir']}`")
        lines.append(f"- candidate render: `{c.get('render_video')}`")
        lines.append(f"- candidate audit_ok: `{c.get('audit_ok')}`, target_identity_constant: `{c.get('target_identity_constant')}`")
        lines.append("")
    lines.append("## Decision")
    lines.append("")
    lines.append(payload["decision"])
    Path(out_md).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--out-md", default=str(DEFAULT_OUT_MD))
    args = ap.parse_args()

    cases = [
        {
            "case_name": "mp4_detector_test",
            "baseline_dir": PROJECT_ROOT / "reid" / "runtime" / "results" / "mp4_detector_test_reid_bytetrack_bridge_prediction_v1",
            "candidate_dir": PROJECT_ROOT / "reid" / "runtime" / "results" / "ab_mars_x05_mp4_detector_test_20260425",
        },
        {
            "case_name": "black_female_a1dd599e",
            "baseline_dir": PROJECT_ROOT
            / "reid"
            / "runtime"
            / "results"
            / "white_clothes_dataset_20260424"
            / "runtime_results"
            / "a1dd599e6852fca89e0102959620048d_bytetrack_reid_black_female_target_hypothesis_v5",
            "candidate_dir": PROJECT_ROOT
            / "reid"
            / "runtime"
            / "results"
            / "white_clothes_dataset_20260424"
            / "runtime_results"
            / "ab_mars_x05_a1dd599e6852fca89e0102959620048d_black_female_20260425",
        },
    ]
    payload = {"cases": []}
    promote = True
    for case in cases:
        baseline = _summarize("baseline_mars_x025", case["baseline_dir"])
        candidate = _summarize("candidate_mars_x05", case["candidate_dir"])
        delta = _delta(candidate, baseline)
        if delta.get("visible") is not None and delta["visible"] < -5:
            promote = False
        if delta.get("lost") is not None and delta["lost"] > 5:
            promote = False
        payload["cases"].append(
            {
                "case_name": case["case_name"],
                "baseline": baseline,
                "candidate": candidate,
                "delta_candidate_minus_baseline": delta,
            }
        )
    payload["decision"] = (
        "Do not promote MARS x0.5 to default. It is close on mp4_detector_test but regresses badly on the black-female video, especially visible frames."
        if not promote
        else "Candidate MARS x0.5 passed basic numeric gates; still requires manual video review before promotion."
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_md(payload, args.out_md)
    print(f"wrote_json={out_json}")
    print(f"wrote_md={args.out_md}")
    print(payload["decision"])


if __name__ == "__main__":
    main()
