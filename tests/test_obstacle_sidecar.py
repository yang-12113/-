from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reid.runtime.obstacle_sidecar import (  # noqa: E402
    ObstacleSidecar,
    ObstacleSidecarConfig,
    risk_zone_from_boxes,
)


class ObstacleSidecarTests(unittest.TestCase):
    def test_risk_zone_splits_left_center_right(self):
        risk = risk_zone_from_boxes(
            [
                [10, 300, 120, 470],
                [260, 280, 380, 470],
                [520, 300, 630, 470],
            ],
            frame_width=640,
            frame_height=480,
            roi_y_start=240,
        )
        self.assertTrue(risk["front"])
        self.assertTrue(risk["left"])
        self.assertTrue(risk["center"])
        self.assertTrue(risk["right"])
        self.assertGreater(risk["coverage_ratio"], 0.0)

    def test_no_boxes_means_no_front_risk(self):
        risk = risk_zone_from_boxes([], frame_width=640, frame_height=480, roi_y_start=240)
        self.assertFalse(risk["front"])
        self.assertEqual(risk["coverage_ratio"], 0.0)

    def test_default_none_mode_does_not_load_model_or_emit_risk(self):
        sidecar = ObstacleSidecar(ObstacleSidecarConfig(mode="none"))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        row = sidecar.process(frame, 3)
        self.assertEqual(row["active_mode"], "none")
        self.assertEqual(row["auto_disabled_reason"], "disabled")
        self.assertFalse(row["risk_zone"]["front"])
        self.assertEqual(row["obstacle_bboxes"], [])
        self.assertFalse(sidecar.config.draw_bboxes)

    def test_config_defaults_are_mask_only_and_conservative(self):
        cfg = ObstacleSidecarConfig(mode="seg-lowfreq")
        self.assertFalse(cfg.draw_bboxes)
        self.assertTrue(cfg.draw_mask_contours)
        self.assertGreaterEqual(cfg.mask_alpha, 0.40)
        self.assertGreaterEqual(cfg.mask_contour_thickness, 4)
        self.assertLess(cfg.roi_y_start_ratio, 0.35)
        self.assertGreaterEqual(cfg.min_mask_confidence, 0.30)
        self.assertGreater(cfg.min_box_height_ratio, 0.0)
        self.assertGreater(cfg.max_flat_box_aspect_ratio, 1.0)
        self.assertGreater(cfg.keep_last_positive_frames, 0)


if __name__ == "__main__":
    unittest.main()
