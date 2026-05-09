"""Tests for reid/runtime/common_utils.py shared utility functions."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


def test_read_json_utf8(tmp_path):
    from common_utils import read_json
    p = tmp_path / "test.json"
    p.write_text('{"a": 1}', encoding="utf-8")
    assert read_json(p) == {"a": 1}


def test_read_json_utf8_bom(tmp_path):
    from common_utils import read_json
    p = tmp_path / "test_bom.json"
    p.write_bytes(b'\xef\xbb\xbf{"b": 2}')
    assert read_json(p) == {"b": 2}


def test_read_json_missing(tmp_path):
    from common_utils import read_json
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "nonexistent.json")


def test_read_jsonl(tmp_path):
    from common_utils import read_jsonl
    p = tmp_path / "test.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}\n\n', encoding="utf-8")
    rows = read_jsonl(p)
    assert len(rows) == 2
    assert rows[0] == {"a": 1}
    assert rows[1] == {"b": 2}


def test_write_json(tmp_path):
    from common_utils import write_json
    p = tmp_path / "sub" / "out.json"
    write_json(p, {"x": 42})
    assert json.loads(p.read_text(encoding="utf-8")) == {"x": 42}


def test_bbox_iou_no_overlap():
    from common_utils import bbox_iou
    assert bbox_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0.0


def test_bbox_iou_full_overlap():
    from common_utils import bbox_iou
    assert bbox_iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1.0


def test_bbox_iou_partial():
    from common_utils import bbox_iou
    iou = bbox_iou([0, 0, 2, 2], [1, 1, 3, 3])
    # intersection = 1x1 = 1, union = 4+4-1 = 7
    assert abs(iou - 1.0 / 7.0) < 1e-6


def test_bbox_area():
    from common_utils import bbox_area
    assert bbox_area([0, 0, 10, 5]) == 50.0
    assert bbox_area(None) == 0.0
    assert bbox_area([5, 5, 3, 3]) == 0.0  # inverted box


def test_xyxy_to_xywh():
    from common_utils import xyxy_to_xywh
    assert xyxy_to_xywh([10, 20, 30, 50]) == [10, 20, 20, 30]


def test_sha256_file(tmp_path):
    from common_utils import sha256_file
    p = tmp_path / "data.bin"
    p.write_bytes(b"hello world")
    digest = sha256_file(p)
    assert len(digest) == 64
    assert digest == sha256_file(p)  # deterministic
