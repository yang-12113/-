from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_JSON = ["run_summary.json", "latest_target_state.json"]
REQUIRED_JSONL = [
    "target_state.jsonl",
    "identity_tracks.jsonl",
    "reid_events.jsonl",
    "score_log.jsonl",
    "tracks.jsonl",
    "target_candidate_log.jsonl",
    "track_quality_log.jsonl",
    "detection_sanitizer_events.jsonl",
]


def parse_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_jsonl_all(path: Path) -> dict[str, Any]:
    first = None
    last = None
    line_count = 0
    parse_errors: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                parse_errors.append(
                    {
                        "line_number": line_number,
                        "error": str(exc),
                        "line_preview": line[:240],
                    }
                )
                continue
            if first is None:
                first = obj
            last = obj
            line_count += 1
    if first is None:
        raise RuntimeError(f"JSONL has no parseable rows: {path}")
    if parse_errors:
        raise RuntimeError(f"JSONL parse errors in {path}: {parse_errors[:5]}")
    return {
        "line_count": line_count,
        "first_keys": sorted(first.keys()) if isinstance(first, dict) else None,
        "last_keys": sorted(last.keys()) if isinstance(last, dict) else None,
        "parse_errors": parse_errors,
    }


def check_file(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        "nonempty": path.exists() and path.is_file() and path.stat().st_size > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Strictly check ReID case result artifacts.")
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    payload: dict[str, Any] = {
        "result_dir": str(result_dir),
        "json_checks": {},
        "jsonl_checks": {},
        "ok": True,
        "errors": [],
    }

    for name in REQUIRED_JSON:
        path = result_dir / name
        info = check_file(path)
        try:
            if not info["nonempty"]:
                raise RuntimeError(f"Missing or empty JSON artifact: {path}")
            parsed = parse_json(path)
            info["parse_ok"] = True
            info["top_level_keys"] = sorted(parsed.keys()) if isinstance(parsed, dict) else None
        except Exception as exc:
            info["parse_ok"] = False
            info["error"] = str(exc)
            payload["ok"] = False
            payload["errors"].append(f"{name}: {exc}")
        payload["json_checks"][name] = info

    for name in REQUIRED_JSONL:
        path = result_dir / name
        info = check_file(path)
        try:
            if not info["nonempty"]:
                raise RuntimeError(f"Missing or empty JSONL artifact: {path}")
            info.update(parse_jsonl_all(path))
            info["parse_all_ok"] = True
        except Exception as exc:
            info["parse_all_ok"] = False
            info["error"] = str(exc)
            payload["ok"] = False
            payload["errors"].append(f"{name}: {exc}")
        payload["jsonl_checks"][name] = info

    if args.out_json:
        out_json = Path(args.out_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
