from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1")
DOCS_DIR = PROJECT_ROOT / "docs"

pointer_path = DOCS_DIR / "current_detector_candidate.json"
compare_path = DOCS_DIR / "detector_candidate_vs_baseline_strict_compare.json"
predict_index_path = DOCS_DIR / "detector_candidate_predict_index.json"


def read_json_auto(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def main() -> int:
    payload = {
        "current_detector_candidate": None,
        "previous_trusted_baseline": None,
        "strict_compare": None,
        "freeze_manifest_path": None,
        "predict_index_path": str(predict_index_path),
        "status": {
            "pointer_exists": pointer_path.exists(),
            "strict_compare_exists": compare_path.exists(),
            "predict_index_exists": predict_index_path.exists(),
            "freeze_manifest_exists": False,
        },
        "recommended_use": "Use the current detector candidate as the default detector model if all required records exist.",
    }

    if pointer_path.exists():
        pointer = read_json_auto(pointer_path)
        payload["current_detector_candidate"] = {
            "run": pointer.get("current_detector_candidate_run"),
            "model": pointer.get("current_detector_candidate_model"),
        }
        payload["previous_trusted_baseline"] = {
            "run": pointer.get("previous_trusted_baseline_run"),
            "model": pointer.get("previous_trusted_baseline_model"),
        }

        run_name = pointer.get("current_detector_candidate_run")
        if run_name:
            freeze_manifest = PROJECT_ROOT / "handoff" / "candidates" / run_name / "manifest" / "freeze_manifest.json"
            payload["freeze_manifest_path"] = str(freeze_manifest)
            payload["status"]["freeze_manifest_exists"] = freeze_manifest.exists()

    if compare_path.exists():
        compare = read_json_auto(compare_path)
        payload["strict_compare"] = {
            "candidate_run": compare.get("candidate_run"),
            "baseline_run": compare.get("baseline_run"),
            "winner_by_map50_95": compare.get("winner_by_map50_95"),
            "delta_candidate_minus_baseline": compare.get("delta_candidate_minus_baseline"),
        }

    if predict_index_path.exists():
        predict_index = read_json_auto(predict_index_path)
        payload["predict_validation"] = {
            "candidate_run": predict_index.get("candidate_run"),
            "all_predict_targets_ready": predict_index.get("all_predict_targets_ready"),
            "predict_validation_status": predict_index.get("predict_validation_status"),
        }

    payload["all_required_records_ready"] = all(payload["status"].values())

    out_json = DOCS_DIR / "detector_handoff_entry.json"
    out_md = DOCS_DIR / "detector_handoff_entry.md"
    write_text(out_json, json.dumps(payload, ensure_ascii=False, indent=2))

    md: list[str] = []
    md.append("# Detector handoff entry")
    md.append("")
    md.append("## Current detector candidate")
    if payload["current_detector_candidate"]:
        md.append(f"- run: `{payload['current_detector_candidate']['run']}`")
        md.append(f"- model: `{payload['current_detector_candidate']['model']}`")
    else:
        md.append("- not confirmed")
    md.append("")
    md.append("## Previous trusted baseline")
    if payload["previous_trusted_baseline"]:
        md.append(f"- run: `{payload['previous_trusted_baseline']['run']}`")
        md.append(f"- model: `{payload['previous_trusted_baseline']['model']}`")
    else:
        md.append("- not confirmed")
    md.append("")
    md.append("## Strict compare")
    if payload["strict_compare"]:
        md.append(f"- candidate_run: `{payload['strict_compare']['candidate_run']}`")
        md.append(f"- baseline_run: `{payload['strict_compare']['baseline_run']}`")
        md.append(f"- winner_by_map50_95: `{payload['strict_compare']['winner_by_map50_95']}`")
        delta = payload["strict_compare"]["delta_candidate_minus_baseline"] or {}
        md.append(f"- delta_precision: {delta.get('precision')}")
        md.append(f"- delta_recall: {delta.get('recall')}")
        md.append(f"- delta_map50: {delta.get('map50')}")
        md.append(f"- delta_map50_95: {delta.get('map50_95')}")
    else:
        md.append("- not confirmed")
    md.append("")
    md.append("## Freeze / predict status")
    md.append(f"- pointer_exists: {payload['status']['pointer_exists']}")
    md.append(f"- strict_compare_exists: {payload['status']['strict_compare_exists']}")
    md.append(f"- predict_index_exists: {payload['status']['predict_index_exists']}")
    md.append(f"- freeze_manifest_exists: {payload['status']['freeze_manifest_exists']}")
    md.append(f"- all_required_records_ready: {payload['all_required_records_ready']}")
    if payload.get("predict_validation"):
        md.append(f"- all_predict_targets_ready: {payload['predict_validation'].get('all_predict_targets_ready')}")
    md.append("")
    md.append("## Conclusion")
    if payload["all_required_records_ready"]:
        md.append("- Handoff records are present for the current detector candidate.")
    else:
        md.append("- Handoff records are incomplete for the current detector candidate and need review.")
    write_text(out_md, "\n".join(md))

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"HANDOFF_JSON={out_json}")
    print(f"HANDOFF_MD={out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
