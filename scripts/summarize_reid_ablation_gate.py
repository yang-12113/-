from __future__ import annotations

import argparse
import csv
import json
import logging

logger = logging.getLogger(__name__)
from collections import defaultdict
from pathlib import Path
from typing import Any


WHITE_CASE = "mp4_detector_test_white_male"
BLACK_CASE = "a1dd_black_female"


def parse_int(value: Any, default: int = 0) -> int:
    try:
        text = str(value).strip()
        if not text:
            return default
        return int(float(text))
    except Exception as e:
        logger.debug("Parse error: %s", e)
    return default


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        text = str(value).strip()
        if not text:
            return default
        return float(text)
    except Exception as e:
        logger.debug("Parse error: %s", e)
    return default


def parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "ok"}


def parse_window_counts(value: Any) -> dict[str, int]:
    text = str(value or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return {str(k): parse_int(v) for k, v in data.items()}
    except Exception as e:
        logger.debug("Parse error: %s", e)
        pass
    return {}


def read_ab_rows(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    rows_by_label: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            label = str(row.get("label") or "").strip()
            case = str(row.get("case") or "").strip()
            if label and case:
                rows_by_label[label][case] = row
    return dict(rows_by_label)


def read_source_metrics(path: Path | None) -> dict[str, dict[str, dict[str, Any]]]:
    if not path or not path.exists():
        return {}
    output: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            label = str(row.get("label") or "").strip()
            source = str(row.get("source") or "").strip()
            if label and source:
                output[label][source] = row
    return dict(output)


def row_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "visible": parse_int(row.get("visible")),
        "uncertain": parse_int(row.get("uncertain")),
        "lost": parse_int(row.get("lost")),
        "prediction": parse_int(row.get("prediction")),
        "final_state": str(row.get("final_state") or ""),
        "target_identity_id": str(row.get("target_identity_id") or ""),
        "dup_identity_frames": parse_int(row.get("dup_identity_frames")),
        "dup_track_frames": parse_int(row.get("dup_track_frames")),
        "audit_ok": parse_bool(row.get("audit_ok")),
        "render_ok": parse_bool(row.get("render_ok")),
        "result_dir": str(row.get("result_dir") or ""),
        "out_video": str(row.get("out_video") or ""),
        "window_238_256": parse_window_counts(row.get("window_238_256")),
        "window_287_330": parse_window_counts(row.get("window_287_330")),
        "window_377_427": parse_window_counts(row.get("window_377_427")),
        "window_190_220": parse_window_counts(row.get("window_190_220")),
        "window_300_340": parse_window_counts(row.get("window_300_340")),
    }


def evaluate_candidate(label: str, cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    reasons: list[str] = []
    white_raw = cases.get(WHITE_CASE)
    black_raw = cases.get(BLACK_CASE)
    if not white_raw:
        reasons.append("missing white male case")
    if not black_raw:
        reasons.append("missing black female case")
    white = row_summary(white_raw) if white_raw else {}
    black = row_summary(black_raw) if black_raw else {}

    if white:
        if white["lost"] > 8:
            reasons.append(f"white lost above 8: {white['lost']}")
        if white["final_state"] != "BOUND_VISIBLE":
            reasons.append(f"white final_state not visible: {white['final_state']}")
        if white["dup_identity_frames"] or white["dup_track_frames"]:
            reasons.append("white duplicate identity/track frames")
        if not white["audit_ok"]:
            reasons.append("white runtime audit failed")
        if white["window_238_256"].get("BOUND_LOST", 0) >= 10:
            reasons.append(f"white frame238-256 has near-continuous lost rows: {white['window_238_256'].get('BOUND_LOST', 0)}")
        if white["window_287_330"].get("BOUND_VISIBLE", 0) > 0:
            reasons.append("white frame287-330 has visible rows; possible wrong relock window")

    if black:
        if black["visible"] < 285:
            reasons.append(f"black visible below 285: {black['visible']}")
        if black["final_state"] != "BOUND_VISIBLE":
            reasons.append(f"black final_state not visible: {black['final_state']}")
        if black["dup_identity_frames"] or black["dup_track_frames"]:
            reasons.append("black duplicate identity/track frames")
        if not black["audit_ok"]:
            reasons.append("black runtime audit failed")
        if black["window_190_220"].get("BOUND_VISIBLE", 0) < 12:
            reasons.append(f"black frame190-220 visible below 12: {black['window_190_220'].get('BOUND_VISIBLE', 0)}")
        if black["window_300_340"].get("BOUND_VISIBLE", 0) < 8:
            reasons.append(f"black frame300-340 visible below 8: {black['window_300_340'].get('BOUND_VISIBLE', 0)}")

    return {
        "label": label,
        "pass": not reasons,
        "reasons": reasons,
        "white": white,
        "black": black,
    }


def candidate_score(result: dict[str, Any], source_metrics: dict[str, dict[str, Any]]) -> tuple[float, int, int, float]:
    black_visible = int(result.get("black", {}).get("visible", 0))
    white_visible = int(result.get("white", {}).get("visible", 0))
    black_lost = int(result.get("black", {}).get("lost", 9999))
    aggregate = source_metrics.get(result["label"], {}).get("aggregate", {})
    aggregate_map = parse_float(aggregate.get("mAP"))
    return (black_visible, white_visible, -black_lost, aggregate_map)


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# ReID Ablation Gate Report",
        "",
        f"- baseline_label: `{payload['baseline_label']}`",
        f"- selected_winner: `{payload.get('selected_winner') or 'NONE'}`",
        f"- promotion_allowed: `{payload['promotion_allowed']}`",
        "",
        "## Gate Results",
        "",
        "| label | pass | white visible/lost/final | black visible/lost/final | reasons |",
        "|---|---:|---:|---:|---|",
    ]
    for item in payload["candidates"]:
        white = item.get("white", {})
        black = item.get("black", {})
        reasons = "; ".join(item.get("reasons") or [])
        lines.append(
            f"| {item['label']} | {item['pass']} | "
            f"{white.get('visible', '')}/{white.get('lost', '')}/{white.get('final_state', '')} | "
            f"{black.get('visible', '')}/{black.get('lost', '')}/{black.get('final_state', '')} | "
            f"{reasons} |"
        )
    lines.extend(["", "## Source Metrics", ""])
    for label, sources in sorted(payload.get("source_metrics", {}).items()):
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| source | ok | mAP | Rank-1 | Rank-5 | Rank-10 | Rank-20 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for source, row in sorted(sources.items()):
            lines.append(
                f"| {source} | {row.get('ok')} | {row.get('mAP')} | "
                f"{row.get('Rank-1')} | {row.get('Rank-5')} | {row.get('Rank-10')} | {row.get('Rank-20')} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize ReID ablation A/B gates and select a safe epoch10 winner.")
    parser.add_argument("--ab-summary-csv", required=True)
    parser.add_argument("--source-metrics-jsonl", default="")
    parser.add_argument("--baseline-label", default="mars_default")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    ab_rows = read_ab_rows(Path(args.ab_summary_csv))
    source_metrics = read_source_metrics(Path(args.source_metrics_jsonl) if args.source_metrics_jsonl else None)
    candidates = []
    for label in sorted(ab_rows):
        if label == args.baseline_label:
            continue
        candidates.append(evaluate_candidate(label, ab_rows[label]))

    passing = [item for item in candidates if item["pass"]]
    winner = None
    if passing:
        winner = sorted(passing, key=lambda item: candidate_score(item, source_metrics), reverse=True)[0]["label"]

    payload = {
        "baseline_label": args.baseline_label,
        "promotion_allowed": bool(winner),
        "selected_winner": winner,
        "candidates": candidates,
        "source_metrics": source_metrics,
        "ab_summary_csv": str(Path(args.ab_summary_csv).resolve()),
        "source_metrics_jsonl": str(Path(args.source_metrics_jsonl).resolve()) if args.source_metrics_jsonl else "",
    }
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out_md, payload)
    print(json.dumps({"promotion_allowed": bool(winner), "selected_winner": winner, "out_json": str(out_json), "out_md": str(out_md)}, ensure_ascii=False, indent=2))
    return 0 if winner else 3


if __name__ == "__main__":
    raise SystemExit(main())
