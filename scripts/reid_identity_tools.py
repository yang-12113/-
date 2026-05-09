from __future__ import annotations

from collections import Counter


TRUTHY_VALUES = {"1", "true", "yes", "y", "verified"}
FALSY_VALUES = {"0", "false", "no", "n", "unverified"}


def safe_int(value: object, default: int = -1) -> int:
    try:
        return int(float(str(value)))
    except Exception as e:
        logger.debug("safe_int parse error for %r: %s", value, e)
        return default


def normalize_text(value: object) -> str:
    text = str(value or "").strip()
    return text


def parse_bool_flag(value: object) -> bool | None:
    text = normalize_text(value).lower()
    if not text:
        return None
    if text in TRUTHY_VALUES:
        return True
    if text in FALSY_VALUES:
        return False
    return None


def row_note(row: dict[str, object]) -> str:
    return normalize_text(row.get("note"))


def has_pseudo_identity_note(row: dict[str, object]) -> bool:
    return "temp_pid_from=image_stem" in row_note(row)


def row_identity_verified(row: dict[str, object]) -> bool | None:
    return parse_bool_flag(row.get("identity_verified"))


def row_source_image(row: dict[str, object]) -> str:
    value = normalize_text(row.get("source_image"))
    if value:
        return value
    return normalize_text(row.get("image_path"))


def row_source_segment(row: dict[str, object]) -> str:
    for key in ("source_segment", "segment_id", "frame_index", "source_rel_image"):
        value = normalize_text(row.get(key))
        if value:
            return value
    return row_source_image(row)


def row_real_camera_id(row: dict[str, object]) -> str:
    for key in ("real_camera_id", "camera_id"):
        value = normalize_text(row.get(key))
        if value:
            return value
    return "unknown"


def collect_identity_stats(rows: list[dict[str, object]]) -> dict[int, dict[str, object]]:
    pid_stats: dict[int, dict[str, object]] = {}

    for row in rows:
        pid = safe_int(row.get("person_id"), default=-1)
        if pid < 0:
            continue

        stats = pid_stats.setdefault(
            pid,
            {
                "person_id": pid,
                "samples": 0,
                "source_images": set(),
                "source_segments": set(),
                "real_camera_ids": set(),
                "identity_verified_true_rows": 0,
                "identity_verified_false_rows": 0,
                "identity_verified_missing_rows": 0,
                "pseudo_rows": 0,
                "splits": Counter(),
            },
        )

        stats["samples"] += 1
        stats["source_images"].add(row_source_image(row))
        stats["source_segments"].add(row_source_segment(row))
        stats["real_camera_ids"].add(row_real_camera_id(row))
        stats["splits"][normalize_text(row.get("split")) or ""] += 1

        verified = row_identity_verified(row)
        if verified is True:
            stats["identity_verified_true_rows"] += 1
        elif verified is False:
            stats["identity_verified_false_rows"] += 1
        else:
            stats["identity_verified_missing_rows"] += 1

        if has_pseudo_identity_note(row):
            stats["pseudo_rows"] += 1

    return pid_stats


def summarize_identity_stats(pid_stats: dict[int, dict[str, object]]) -> dict[str, int]:
    values = list(pid_stats.values())
    return {
        "unique_person_ids": len(values),
        "ids_with_single_sample": sum(1 for item in values if item["samples"] <= 1),
        "ids_with_single_source_image": sum(1 for item in values if len(item["source_images"]) <= 1),
        "ids_with_single_source_segment": sum(1 for item in values if len(item["source_segments"]) <= 1),
        "ids_with_single_real_camera": sum(1 for item in values if len(item["real_camera_ids"]) <= 1),
        "pseudo_identity_person_ids": sum(1 for item in values if item["pseudo_rows"] > 0),
        "identity_verified_false_person_ids": sum(1 for item in values if item["identity_verified_false_rows"] > 0),
        "identity_verified_missing_person_ids": sum(1 for item in values if item["identity_verified_missing_rows"] > 0),
    }


def serialize_identity_stats(
    pid_stats: dict[int, dict[str, object]],
    *,
    limit: int | None = None,
    max_examples_per_identity: int = 12,
) -> list[dict[str, object]]:
    items = sorted(pid_stats.values(), key=lambda item: (item["person_id"]))
    if limit is not None:
        items = items[:limit]

    payload: list[dict[str, object]] = []
    for item in items:
        source_images = sorted(item["source_images"])
        source_segments = sorted(item["source_segments"])
        payload.append(
            {
                "person_id": item["person_id"],
                "samples": item["samples"],
                "num_source_images": len(item["source_images"]),
                "num_source_segments": len(item["source_segments"]),
                "num_real_camera_ids": len(item["real_camera_ids"]),
                "source_images": source_images[:max_examples_per_identity],
                "source_segments": source_segments[:max_examples_per_identity],
                "source_images_truncated": len(source_images) > max_examples_per_identity,
                "source_segments_truncated": len(source_segments) > max_examples_per_identity,
                "real_camera_ids": sorted(item["real_camera_ids"]),
                "identity_verified_true_rows": item["identity_verified_true_rows"],
                "identity_verified_false_rows": item["identity_verified_false_rows"],
                "identity_verified_missing_rows": item["identity_verified_missing_rows"],
                "pseudo_rows": item["pseudo_rows"],
                "splits": dict(item["splits"]),
            }
        )
    return payload
