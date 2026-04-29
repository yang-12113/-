from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reid.runtime.attention_tracks_json import (
    atomic_write_json,
    build_attention_tracks_message,
    frame_box_to_attention_box,
)


class AttentionTracksJsonTests(unittest.TestCase):
    def test_letterbox_payload_has_required_contract_fields(self) -> None:
        payload = build_attention_tracks_message(
            [{"track_id": 7, "bbox_xyxy": [0, 0, 640, 480], "score": 0.91}],
            frame_index=12,
            frame_width=640,
            frame_height=480,
            source_width=1920,
            source_height=1080,
            bbox_width=640,
            bbox_height=640,
            bbox_coord_mode="letterbox",
            stamp=123.5,
        )
        self.assertEqual(payload["stamp"], 123.5)
        self.assertEqual(payload["source_width"], 1920)
        self.assertEqual(payload["source_height"], 1080)
        self.assertEqual(payload["bbox_width"], 640)
        self.assertEqual(payload["bbox_height"], 640)
        self.assertEqual(payload["bbox_coord_mode"], "letterbox")
        self.assertEqual(len(payload["tracks"]), 1)
        track = payload["tracks"][0]
        self.assertEqual(track["track_id"], 7)
        self.assertEqual(track["class_name"], "person")
        self.assertAlmostEqual(track["confidence"], 0.91)
        self.assertEqual(len(track["bbox"]), 4)

    def test_letterbox_bbox_is_clamped_to_bbox_canvas(self) -> None:
        bbox = frame_box_to_attention_box(
            [-100, -20, 9999, 9999],
            frame_width=640,
            frame_height=480,
            source_width=1920,
            source_height=1080,
            bbox_width=640,
            bbox_height=640,
            bbox_coord_mode="letterbox",
        )
        self.assertTrue(all(0.0 <= value <= 639.0 for value in bbox))
        self.assertLessEqual(bbox[0], bbox[2])
        self.assertLessEqual(bbox[1], bbox[3])

    def test_source_mode_outputs_source_dimensions(self) -> None:
        payload = build_attention_tracks_message(
            [{"track_id": "a", "bbox_xyxy": [320, 240, 640, 480], "confidence": 0.5}],
            frame_index=1,
            frame_width=640,
            frame_height=480,
            source_width=1920,
            source_height=1080,
            bbox_coord_mode="source",
            stamp=1.0,
        )
        self.assertEqual(payload["bbox_coord_mode"], "source")
        self.assertNotIn("bbox_width", payload)
        self.assertEqual(payload["tracks"][0]["bbox"], [960.0, 540.0, 1919.0, 1079.0])

    def test_atomic_write_json_writes_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "latest_vision_tracks.json"
            atomic_write_json(path, {"tracks": [], "source_width": 1920, "source_height": 1080})
            self.assertTrue(path.exists())
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["tracks"], [])


if __name__ == "__main__":
    unittest.main()
