from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reid.runtime.car_shadow_packet_builder import CarShadowPacketBuilder  # noqa: E402
from reid.runtime.validate_shadow_safety_gate import validate_packets  # noqa: E402


def sample_state(**overrides):
    state = {
        "frame_index": 1,
        "target_locked": True,
        "target_identity_id": 1,
        "target_track_id": 3,
        "target_bbox_xyxy": [120.0, 80.0, 310.0, 430.0],
        "predicted_bbox_xyxy": None,
        "identity_score": 0.86,
        "prediction_confidence": None,
        "visibility_state": "BOUND_VISIBLE",
        "lost_age": 0,
        "prediction_source": None,
    }
    state.update(overrides)
    return state


def make_packets(count=3, **state_overrides):
    builder = CarShadowPacketBuilder(session_id="gate-test", start_seq=0)
    return [
        builder.build_packet(sample_state(frame_index=i, **state_overrides), state_age_ms=10, frame_width=640, frame_height=480)
        for i in range(count)
    ]


def assert_fail(testcase: unittest.TestCase, packets, reason_fragment: str):
    result = validate_packets(packets, require_packets=3, max_stale_rate=1.0)
    testcase.assertFalse(result["ok"])
    testcase.assertTrue(any(reason_fragment in reason for reason in result["failure_reasons"]), result)


class ShadowSafetyGateValidatorTests(unittest.TestCase):
    def test_normal_receiver_only_jsonl_passes(self):
        result = validate_packets(make_packets(3), require_packets=3, max_stale_rate=0.05)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["result"], "PASS")

    def test_crc_error_fails(self):
        packets = make_packets(3)
        packets[1]["target_state"]["tracking_confidence"] = 0.1
        assert_fail(self, packets, "crc_invalid")

    def test_seq_rollback_or_repeat_fails(self):
        packets = make_packets(3)
        packets[2]["seq"] = packets[1]["seq"]
        assert_fail(self, packets, "seq_not_strictly_increasing")

    def test_vehicle_command_non_null_fails(self):
        packets = make_packets(3)
        packets[0]["vehicle_command"] = {"speed": 1}
        assert_fail(self, packets, "vehicle_command_not_null")

    def test_non_shadow_control_action_fails(self):
        packets = make_packets(3)
        packets[0]["control_action"] = "CONTROL"
        assert_fail(self, packets, "control_action_not_shadow")

    def test_non_safe_stop_mode_fails(self):
        packets = make_packets(3)
        packets[0]["mode"] = "TRACK"
        assert_fail(self, packets, "mode_not_safe_stop")

    def test_lost_active_fails(self):
        packets = make_packets(3, visibility_state="BOUND_LOST", target_locked=False, target_bbox_xyxy=None, identity_score=None)
        packets[0]["target_state"]["active"] = True
        assert_fail(self, packets, "unsafe_active_count")

    def test_uncertain_active_fails(self):
        packets = make_packets(3, visibility_state="BOUND_UNCERTAIN", prediction_confidence=0.4)
        packets[0]["target_state"]["active"] = True
        assert_fail(self, packets, "unsafe_active_count")

    def test_prediction_only_active_fails(self):
        packets = make_packets(
            3,
            visibility_state="BOUND_UNCERTAIN",
            target_bbox_xyxy=None,
            predicted_bbox_xyxy=[120.0, 90.0, 280.0, 400.0],
            prediction_confidence=0.5,
            prediction_source="prediction_only",
        )
        packets[0]["target_state"]["active"] = True
        assert_fail(self, packets, "unsafe_active_count")

    def test_stale_state_active_fails(self):
        packets = make_packets(3)
        packets[0]["target_state"]["safety_flags"].append("stale_state")
        packets[0]["target_state"]["active"] = True
        assert_fail(self, packets, "unsafe_active_count")

    def test_active_non_visible_fails(self):
        packets = make_packets(3)
        packets[0]["target_state"]["shadow_mode"] = "SAFE_STOP_SHADOW"
        packets[0]["target_state"]["active"] = True
        assert_fail(self, packets, "disallowed_active_count")

    def test_insufficient_samples_fail(self):
        result = validate_packets(make_packets(2), require_packets=3)
        self.assertFalse(result["ok"])
        self.assertTrue(any("packet_count_below_required" in reason for reason in result["failure_reasons"]), result)

    def test_mutating_copy_does_not_hide_crc_failure(self):
        packets = make_packets(3)
        mutated = copy.deepcopy(packets)
        mutated[0]["target_state"]["car_visibility"] = "LOST"
        result = validate_packets(mutated, require_packets=3)
        self.assertFalse(result["ok"])
        self.assertIn("crc_invalid", result["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
