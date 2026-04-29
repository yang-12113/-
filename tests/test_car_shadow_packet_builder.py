from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reid.runtime.car_shadow_packet_builder import (  # noqa: E402
    CarShadowPacketBuilder,
    build_safe_packet,
    compute_payload_crc32,
    verify_payload_crc32,
)


def sample_state(**overrides):
    state = {
        "frame_index": 12,
        "target_locked": True,
        "target_identity_id": 1,
        "target_track_id": 4,
        "target_bbox_xyxy": [100.0, 80.0, 300.0, 420.0],
        "predicted_bbox_xyxy": None,
        "identity_score": 0.82,
        "prediction_confidence": None,
        "visibility_state": "BOUND_VISIBLE",
        "lost_age": 0,
        "prediction_source": None,
    }
    state.update(overrides)
    return state


class CarShadowPacketBuilderTests(unittest.TestCase):
    def test_required_schema_fields_exist(self):
        builder = CarShadowPacketBuilder(session_id="session-a", start_seq=1)
        packet = builder.build_packet(sample_state(), state_age_ms=10, frame_width=640, frame_height=480)
        self.assertEqual(packet["schema_version"], 1)
        self.assertEqual(packet["source"], "pc_vision_pipeline")
        self.assertEqual(packet["session_id"], "session-a")
        self.assertEqual(packet["seq"], 1)
        self.assertIn("payload_crc32", packet)
        self.assertTrue(verify_payload_crc32(packet))

    def test_seq_strictly_increases(self):
        builder = CarShadowPacketBuilder(session_id="session-b", start_seq=0)
        packets = [builder.build_packet(sample_state(frame_index=i), state_age_ms=1) for i in range(3)]
        self.assertEqual([p["seq"] for p in packets], [0, 1, 2])

    def test_crc_recompute_and_detect_mutation(self):
        builder = CarShadowPacketBuilder(session_id="session-c", start_seq=5)
        packet = builder.build_packet(sample_state(), state_age_ms=1, frame_width=640, frame_height=480)
        self.assertEqual(packet["payload_crc32"], compute_payload_crc32(packet))
        mutated = copy.deepcopy(packet)
        mutated["target_state"]["tracking_confidence"] = 0.01
        self.assertFalse(verify_payload_crc32(mutated))

    def test_unbound_maps_to_inactive_safe_stop_shadow(self):
        builder = CarShadowPacketBuilder(session_id="session-d")
        packet = builder.build_packet(
            sample_state(
                visibility_state="UNBOUND",
                target_locked=False,
                target_bbox_xyxy=None,
                identity_score=None,
            ),
            state_age_ms=1,
            frame_width=640,
            frame_height=480,
        )
        target = packet["target_state"]
        self.assertFalse(target["active"])
        self.assertEqual(target["visibility_state"], "INACTIVE")
        self.assertEqual(target["car_visibility"], "NO_TARGET")
        self.assertEqual(target["shadow_mode"], "SAFE_STOP_SHADOW")
        self.assertIn("target_unbound", target["safety_flags"])
        self.assertIn("no_motion_shadow_only", target["safety_flags"])

    def test_visible_maps_to_visible_but_no_vehicle_command(self):
        builder = CarShadowPacketBuilder(session_id="session-e")
        packet = builder.build_packet(sample_state(), state_age_ms=1, frame_width=640, frame_height=480)
        target = packet["target_state"]
        self.assertTrue(target["active"])
        self.assertEqual(target["visibility_state"], "VISIBLE")
        self.assertEqual(target["car_visibility"], "VISIBLE")
        self.assertEqual(target["shadow_mode"], "TRACK_READY_SHADOW")
        self.assertEqual(packet["control_action"], "NO_CONTROL_SHADOW_ONLY")
        self.assertIsNone(packet["vehicle_command"])

    def test_uncertain_prediction_only_is_not_followable(self):
        builder = CarShadowPacketBuilder(session_id="session-f")
        packet = builder.build_packet(
            sample_state(
                visibility_state="BOUND_UNCERTAIN",
                target_bbox_xyxy=None,
                predicted_bbox_xyxy=[120.0, 90.0, 280.0, 400.0],
                identity_score=0.9,
                prediction_confidence=0.6,
                prediction_source="prediction_only",
            ),
            state_age_ms=1,
            frame_width=640,
            frame_height=480,
        )
        target = packet["target_state"]
        self.assertFalse(target["active"])
        self.assertEqual(target["visibility_state"], "LOST_PREDICT")
        self.assertEqual(target["car_visibility"], "UNCERTAIN")
        self.assertIn("prediction_only_not_followable", target["safety_flags"])

    def test_lost_maps_to_inactive_or_lost_predict(self):
        builder = CarShadowPacketBuilder(session_id="session-g")
        packet = builder.build_packet(
            sample_state(visibility_state="BOUND_LOST", target_locked=False, target_bbox_xyxy=None, identity_score=None),
            state_age_ms=1,
        )
        target = packet["target_state"]
        self.assertFalse(target["active"])
        self.assertEqual(target["car_visibility"], "LOST")
        self.assertEqual(target["visibility_state"], "INACTIVE")
        self.assertIn("target_lost", target["safety_flags"])

    def test_stale_state_forces_inactive(self):
        builder = CarShadowPacketBuilder(session_id="session-h")
        packet = builder.build_packet(sample_state(), state_age_ms=250, stale_ms=200, frame_width=640, frame_height=480)
        target = packet["target_state"]
        self.assertFalse(target["active"])
        self.assertEqual(target["car_visibility"], "STALE")
        self.assertEqual(target["shadow_mode"], "SAFE_STOP_SHADOW")
        self.assertIn("stale_state", target["safety_flags"])

    def test_safe_packet_for_bad_input(self):
        packet = build_safe_packet("json_parse_error", session_id="session-i", seq=9)
        self.assertEqual(packet["seq"], 9)
        self.assertTrue(verify_payload_crc32(packet))
        self.assertFalse(packet["target_state"]["active"])
        self.assertEqual(packet["target_state"]["shadow_mode"], "SAFE_STOP_SHADOW")
        self.assertIn("safe_packet", packet["target_state"]["safety_flags"])

    def test_all_packets_never_emit_vehicle_command(self):
        builder = CarShadowPacketBuilder(session_id="session-j")
        packets = [
            builder.build_packet(sample_state(), state_age_ms=1),
            builder.build_packet(sample_state(visibility_state="BOUND_LOST"), state_age_ms=1),
            builder.build_safe_packet("missing_latest_target_state"),
        ]
        for packet in packets:
            self.assertEqual(packet["control_action"], "NO_CONTROL_SHADOW_ONLY")
            self.assertIsNone(packet["vehicle_command"])


if __name__ == "__main__":
    unittest.main()

