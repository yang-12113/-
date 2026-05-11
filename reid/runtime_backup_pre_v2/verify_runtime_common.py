from __future__ import annotations

import json
from pathlib import Path


SUMMARY_FIELDS = (
    "case_id",
    "num_frames",
    "num_tracks_records",
    "num_events",
    "num_visible_frames",
    "num_uncertain_frames",
    "num_lost_frames",
)


def read_json(path: Path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    raise RuntimeError(f"Failed to parse JSON with supported encodings: {path}")


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        rows.append(json.loads(text))
    return rows


def bbox_iou(a, b) -> float:
    if not a or not b:
        return 0.0
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _as_forbidden_boxes(item: dict[str, object]) -> list[dict[str, object]]:
    raw = item.get("forbidden_bbox_xyxy", [])
    if not raw:
        return []
    if isinstance(raw, list) and len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
        return [{"bbox_xyxy": raw}]
    out = []
    if isinstance(raw, list):
        for box_item in raw:
            if isinstance(box_item, dict):
                out.append(box_item)
            elif isinstance(box_item, list) and len(box_item) == 4:
                out.append({"bbox_xyxy": box_item})
    return out


def compare_optional_summary(expected: dict[str, object], current: dict[str, object]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for field in SUMMARY_FIELDS:
        if field in expected:
            checks[f"{field}_match"] = current.get(field) == expected.get(field)

    exp_final = expected.get("final_state", {}) or {}
    cur_final = current.get("final_state", {}) or {}
    for field, expected_value in exp_final.items():
        checks[f"final_state_{field}_match"] = cur_final.get(field) == expected_value
    return checks


def verify_identity_keyframes(expected_path: Path, target_state_path: Path) -> tuple[list[dict[str, object]], dict[str, object], bool]:
    if not expected_path.exists():
        return [], {"enabled": False, "passed": True, "reference_identity_id": None, "frames": []}, True
    if not target_state_path.exists():
        raise FileNotFoundError(f"Missing target_state.jsonl: {target_state_path}")

    expected_doc = read_json(expected_path)
    keyframes = list(expected_doc.get("keyframes", []))
    require_consistent_target_identity = bool(expected_doc.get("require_consistent_target_identity", False))
    consistent_identity_keyframes = {
        int(frame_index) for frame_index in expected_doc.get("consistent_identity_keyframes", [])
    }
    state_rows = load_jsonl(target_state_path)
    state_by_frame = {int(row["frame_index"]): row for row in state_rows}

    results: list[dict[str, object]] = []
    passed = True
    for item in keyframes:
        frame_index = int(item["frame_index"])
        actual = state_by_frame.get(frame_index)
        check_passed = True
        reason_parts = []

        if actual is None:
            check_passed = False
            reason_parts.append("missing_frame_state")
            actual_iou = None
        else:
            allowed_states = list(item.get("allowed_visibility_states", []))
            if allowed_states and actual.get("visibility_state") not in allowed_states:
                check_passed = False
                reason_parts.append(f"visibility={actual.get('visibility_state')}")

            expected_bbox = item.get("expected_bbox_xyxy")
            min_iou = float(item.get("min_iou", 0.3))
            if expected_bbox:
                actual_bbox = actual.get("target_bbox_xyxy")
                actual_iou = bbox_iou(expected_bbox, actual_bbox)
                if actual_iou < min_iou:
                    check_passed = False
                    reason_parts.append(f"bbox_iou={actual_iou:.3f}<min_iou={min_iou:.3f}")
            else:
                actual_iou = None

            actual_bbox = actual.get("target_bbox_xyxy")
            for forbidden in _as_forbidden_boxes(item):
                forbidden_bbox = forbidden.get("bbox_xyxy")
                if not forbidden_bbox:
                    continue
                max_iou = float(forbidden.get("max_iou", item.get("max_forbidden_iou", 0.35)))
                forbidden_iou = bbox_iou(forbidden_bbox, actual_bbox)
                if forbidden_iou > max_iou:
                    check_passed = False
                    reason_parts.append(f"forbidden_iou={forbidden_iou:.3f}>max_iou={max_iou:.3f}")

        passed = passed and check_passed
        results.append(
            {
                "frame_index": frame_index,
                "label": item.get("label", ""),
                "passed": check_passed,
                "expected": item,
                "actual": actual,
                "reason": "; ".join(reason_parts),
                "actual_iou": actual_iou,
            }
        )

    identity_consistency = {
        "enabled": require_consistent_target_identity,
        "passed": True,
        "reference_identity_id": None,
        "frames": [],
        "reason": "",
    }
    if require_consistent_target_identity:
        candidate_frames = consistent_identity_keyframes or {
            int(item["frame_index"])
            for item in keyframes
            if "BOUND_VISIBLE" in list(item.get("allowed_visibility_states", []))
        }
        seen_identity_id = None
        reason_parts = []
        for frame_index in sorted(candidate_frames):
            actual = state_by_frame.get(frame_index)
            actual_identity_id = actual.get("target_identity_id") if actual else None
            identity_consistency["frames"].append(
                {
                    "frame_index": frame_index,
                    "target_identity_id": actual_identity_id,
                    "visibility_state": actual.get("visibility_state") if actual else None,
                }
            )
            if actual is None or actual.get("visibility_state") != "BOUND_VISIBLE":
                identity_consistency["passed"] = False
                reason_parts.append(f"frame={frame_index}:not_visible")
                continue
            if actual_identity_id is None:
                identity_consistency["passed"] = False
                reason_parts.append(f"frame={frame_index}:missing_target_identity_id")
                continue
            if seen_identity_id is None:
                seen_identity_id = int(actual_identity_id)
                identity_consistency["reference_identity_id"] = int(actual_identity_id)
                continue
            if int(actual_identity_id) != int(seen_identity_id):
                identity_consistency["passed"] = False
                reason_parts.append(f"frame={frame_index}:identity_id={actual_identity_id}!=reference={seen_identity_id}")

        if not identity_consistency["frames"]:
            identity_consistency["passed"] = False
            reason_parts.append("no_consistency_frames")
        identity_consistency["reason"] = "; ".join(reason_parts)
        passed = passed and bool(identity_consistency["passed"])

    return results, identity_consistency, passed
