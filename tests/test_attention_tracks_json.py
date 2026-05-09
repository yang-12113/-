from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reid.runtime.attention_tracks_json import (
    atomic_write_json,
    build_attention_tracks_message,
    build_vertical_column_distance_roi,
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

    def test_distance_roi_keeps_detector_bbox_unchanged(self) -> None:
        payload = build_attention_tracks_message(
            [{"track_id": 1, "bbox_xyxy": [200, 100, 260, 260], "score": 0.8}],
            frame_index=1,
            frame_width=640,
            frame_height=480,
            source_width=1920,
            source_height=1080,
            bbox_width=640,
            bbox_height=640,
            bbox_coord_mode="letterbox",
            distance_roi_policy="vertical-column",
            stamp=1.0,
        )
        track = payload["tracks"][0]
        self.assertEqual(track["bbox"], [200.0, 215.0, 260.0, 335.0])
        self.assertIn("distance_roi_bbox", track)
        self.assertEqual(track["distance_roi_policy"], "vertical_column_v1")
        self.assertEqual(track["bbox"], [200.0, 215.0, 260.0, 335.0])
        self.assertGreater(track["distance_roi_bbox"][3], track["bbox"][3])
        self.assertEqual(track["distance_roi_bbox"][3], 639.0)

    def test_distance_roi_is_clamped(self) -> None:
        roi = build_vertical_column_distance_roi(
            [620, 10, 639, 200],
            all_bboxes=[[620, 10, 639, 200]],
            canvas_width=640,
            canvas_height=640,
        )
        self.assertTrue(all(0.0 <= value <= 639.0 for value in roi))
        self.assertEqual(roi[3], 639.0)

    def test_distance_roi_is_clipped_between_neighbor_centers(self) -> None:
        payload = build_attention_tracks_message(
            [
                {"track_id": 1, "bbox_xyxy": [100, 100, 160, 300], "score": 0.8},
                {"track_id": 2, "bbox_xyxy": [180, 100, 240, 300], "score": 0.8},
            ],
            frame_index=1,
            frame_width=640,
            frame_height=480,
            source_width=640,
            source_height=480,
            bbox_width=640,
            bbox_height=640,
            bbox_coord_mode="frame",
            distance_roi_policy="vertical-column",
            stamp=1.0,
        )
        first_roi = payload["tracks"][0]["distance_roi_bbox"]
        second_roi = payload["tracks"][1]["distance_roi_bbox"]
        midpoint = ((100 + 160) * 0.5 + (180 + 240) * 0.5) * 0.5
        self.assertLessEqual(first_roi[2], midpoint)
        self.assertGreaterEqual(second_roi[0], midpoint)


if __name__ == "__main__":
    unittest.main()
