"""Tests for reid/runtime/calibration.py path validation."""
from __future__ import annotations

import os
import pytest
from pathlib import Path


def test_resolve_within_project():
    from calibration import resolve_calibration_config_path, RUNTIME_DIR
    # Default path should be within project
    path = resolve_calibration_config_path()
    assert str(path).startswith(str(RUNTIME_DIR.parent.parent))


def test_reject_path_outside_project(tmp_path):
    from calibration import resolve_calibration_config_path
    outside = tmp_path / "evil" / "config.json"
    outside.parent.mkdir(parents=True)
    outside.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be within project directory"):
        resolve_calibration_config_path(str(outside))


def test_accept_path_within_project():
    from calibration import resolve_calibration_config_path, RUNTIME_DIR
    # The default calibration config path should be accepted
    path = resolve_calibration_config_path(str(RUNTIME_DIR / "reid_runtime_calibration.json"))
    assert path.exists()


def test_env_var_rejected_if_outside(tmp_path, monkeypatch):
    from calibration import resolve_calibration_config_path
    outside = tmp_path / "bad.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("REID_RUNTIME_CALIBRATION_CONFIG", str(outside))
    with pytest.raises(ValueError, match="must be within project directory"):
        resolve_calibration_config_path()
