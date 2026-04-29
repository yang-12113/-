from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(r"D:\orchard_farmer_group1").resolve()
PROJECT_VENV_PYTHON = (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").resolve()

CURRENT_MAINLINE_RUN = "orchard_person_v7_clean_dedup_industrial_ft35_8963"
PREVIOUS_TRUSTED_BASELINE_RUN = "orchard_person_v7_public_bridge_clean_dedup_ft_from_v4_e15_896"
CURRENT_MAINLINE_DATA_YAML = (
    PROJECT_ROOT / "datasets" / "orchard_person_v7_public_bridge_clean_dedup" / "data.yaml"
).resolve()
CURRENT_MAINLINE_MODEL = (
    PROJECT_ROOT / "runs" / CURRENT_MAINLINE_RUN / "weights" / "best.pt"
).resolve()
PREVIOUS_TRUSTED_BASELINE_MODEL = (
    PROJECT_ROOT / "runs" / PREVIOUS_TRUSTED_BASELINE_RUN / "weights" / "best.pt"
).resolve()
# Kept only for old callers that import this name. It is not the default working detector.
CURRENT_BASE_MODEL = PREVIOUS_TRUSTED_BASELINE_MODEL

DATASETS_ROOT = (PROJECT_ROOT / "datasets").resolve()
RUNS_ROOT = (PROJECT_ROOT / "runs").resolve()
DOCS_ROOT = (PROJECT_ROOT / "docs").resolve()
HANDOFF_ROOT = (PROJECT_ROOT / "handoff" / "candidates").resolve()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return slug or "unnamed"


def ensure_within(path: Path, root: Path, label: str) -> Path:
    resolved_path = path.resolve()
    resolved_root = root.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay inside {resolved_root}: {resolved_path}") from exc
    return resolved_path


def assert_project_venv() -> Path:
    current = Path(sys.executable).resolve()
    if current != PROJECT_VENV_PYTHON:
        raise RuntimeError(
            f"Use the project venv Python explicitly. current={current} expected={PROJECT_VENV_PYTHON}"
        )
    return current


def assert_safe_output_dir(
    path: Path,
    *,
    allowed_root: Path,
    source_roots: list[Path] | None = None,
) -> Path:
    resolved = ensure_within(path, allowed_root, "output path")
    if resolved == allowed_root.resolve():
        raise ValueError(f"Refusing to use root directory itself as output: {resolved}")

    for source_root in source_roots or []:
        source = source_root.resolve()
        if resolved == source:
            raise ValueError(f"Output path cannot equal source path: {resolved}")
        try:
            source.relative_to(resolved)
        except ValueError:
            pass
        else:
            raise ValueError(f"Output path cannot contain a source path: output={resolved} source={source}")
    return resolved


def reset_output_dir(
    path: Path,
    *,
    allowed_root: Path,
    force: bool,
    source_roots: list[Path] | None = None,
) -> Path:
    resolved = assert_safe_output_dir(path, allowed_root=allowed_root, source_roots=source_roots)
    if resolved.exists():
        has_contents = any(resolved.iterdir())
        if has_contents and not force:
            raise FileExistsError(
                f"Output directory is not empty: {resolved}. Re-run with --force-reset-dst to clear it."
            )
        if has_contents:
            shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def candidate_root_for_run(run_name: str) -> Path:
    return (HANDOFF_ROOT / slugify(run_name)).resolve()


def docs_report_path(prefix: str, run_name: str, suffix: str) -> Path:
    return (DOCS_ROOT / f"{prefix}__{slugify(run_name)}{suffix}").resolve()
