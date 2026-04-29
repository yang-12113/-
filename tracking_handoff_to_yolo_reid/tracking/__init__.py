"""Tracking handoff package for YOLO + ReID integration."""

from .detector_adapter import Detection, DetectorAdapter, validate_detections
from .reid_adapter import ReIDAdapter
from .target_manager import TargetManager
from .target_state import TargetState
from .tracker_wrapper import TrackerWrapper

__all__ = [
    "Detection",
    "DetectorAdapter",
    "ReIDAdapter",
    "TargetManager",
    "TargetState",
    "TrackerWrapper",
    "validate_detections",
]
