from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parent.parent
DEFAULT_CALIBRATION_CONFIG = RUNTIME_DIR / "reid_runtime_calibration.json"
ENV_CALIBRATION_CONFIG = "REID_RUNTIME_CALIBRATION_CONFIG"


def read_json_auto(path: Path) -> dict[str, Any]:
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            payload = json.loads(path.read_text(encoding=encoding))
            if not isinstance(payload, dict):
                raise RuntimeError(f"Calibration JSON must be an object: {path}")
            return payload
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Failed to decode JSON as UTF-8/UTF-8-SIG: {path}")


def _validate_path_within_project(path: Path) -> Path:
    resolved = path.resolve()
    project_resolved = PROJECT_ROOT.resolve()
    if not str(resolved).startswith(str(project_resolved)):
        raise ValueError(
            f"Calibration config path must be within project directory. "
            f"Got: {resolved}, project: {project_resolved}"
        )
    return resolved


def resolve_calibration_config_path(path_override: Path | str | None = None) -> Path:
    if path_override:
        return _validate_path_within_project(Path(path_override))
    env_path = os.environ.get(ENV_CALIBRATION_CONFIG)
    if env_path:
        return _validate_path_within_project(Path(env_path))
    return DEFAULT_CALIBRATION_CONFIG.resolve()


def load_calibration_payload(path_override: Path | str | None = None) -> tuple[Path, dict[str, Any]]:
    path = resolve_calibration_config_path(path_override)
    if not path.exists():
        return path, {}
    if not path.is_file():
        raise FileNotFoundError(f"Calibration config is not a file: {path}")
    return path, read_json_auto(path)


def recommended_values(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    values = payload.get("recommended", {})
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise RuntimeError("Calibration field 'recommended' must be an object.")
    return dict(values)


def calibration_metadata(path: Path, payload: dict[str, Any], case_id: str | None) -> dict[str, Any]:
    return {
        "calibration_config_path": str(path),
        "calibration_config_exists": bool(payload),
        "calibration_profile_name": payload.get("profile_name"),
        "calibration_scope": payload.get("scope"),
        "calibration_source_case": payload.get("source_case"),
        "calibration_allowed_case_ids": payload.get("default_allowed_case_ids"),
        "manual_override": payload.get("manual_override"),
        "not_global_default": payload.get("not_global_default"),
        "calibration_case_id": case_id,
        "calibration_warning": None,
    }


def validate_calibration_for_case(
    *,
    case_id: str,
    path: Path,
    payload: dict[str, Any],
    allow_cross_case: bool = False,
) -> dict[str, Any]:
    metadata = calibration_metadata(path, payload, case_id)
    if not payload:
        metadata["calibration_warning"] = "Calibration config file not found; constructor fallback defaults are in use."
        return metadata

    source_case = payload.get("source_case")
    allowed = payload.get("default_allowed_case_ids") or []
    allowed_set = {str(item) for item in allowed if item is not None}
    manual = bool(payload.get("manual_override", False))
    not_global = bool(payload.get("not_global_default", False))

    if manual and not_global and str(case_id) not in allowed_set:
        message = (
            f"Calibration profile {payload.get('profile_name')!r} is case-specific "
            f"(source_case={source_case!r}) and case_id={case_id!r} is not in default_allowed_case_ids."
        )
        if not allow_cross_case:
            raise RuntimeError(message + " Pass --allow-cross-case-calibration only for smoke/probe runs.")
        metadata["calibration_warning"] = message + " Cross-case use was explicitly allowed; do not treat as global proof."
    elif manual:
        metadata["calibration_warning"] = (
            f"Manual calibration source_case={source_case!r} is active; this is not a multi-video global calibration."
        )
    return metadata


def pick_calibration_value(
    explicit_value: Any,
    values: dict[str, Any],
    key: str,
    fallback: Any,
) -> Any:
    if explicit_value is not None:
        return explicit_value
    return values.get(key, fallback)
