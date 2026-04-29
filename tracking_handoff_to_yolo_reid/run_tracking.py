#!/usr/bin/env python3
"""Minimal handoff demo: detector -> ReID -> tracker -> target_state."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import yaml

from mocks.mock_detector import MockDetector
from mocks.mock_reid import MockReID
from tracking.detector_adapter import validate_detections
from tracking.reid_adapter import validate_embedding
from tracking.target_manager import TargetManager
from tracking.tracker_wrapper import TrackerWrapper


LOGGER = logging.getLogger("run_tracking")
PACKAGE_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tracking handoff demo.")
    parser.add_argument("--config", default="configs/tracking.yaml")
    parser.add_argument("--source", default="examples/demo.mp4")
    parser.add_argument("--max-frames", type=int, default=60)
    return parser.parse_args()


def load_config(path_text: str) -> Dict[str, Any]:
    path = Path(path_text)
    if not path.is_absolute():
        path = PACKAGE_ROOT / path
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_class(path_text: str):
    module_name, class_name = path_text.split(":", 1) if ":" in path_text else path_text.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def build_detector(config: Dict[str, Any]):
    detector_cfg = config["detector"]
    if detector_cfg.get("type", "mock") == "mock":
        return MockDetector(
            person_class_ids=detector_cfg.get("person_class_ids", [0]),
            conf_threshold=detector_cfg.get("conf_threshold", 0.3),
        )
    adapter_class = load_class(detector_cfg["adapter_class"])
    return adapter_class(detector_cfg)


def build_reid(config: Dict[str, Any]):
    reid_cfg = config["reid"]
    if not reid_cfg.get("enabled", True):
        return None
    if reid_cfg.get("type", "mock") == "mock":
        return MockReID(
            input_size=reid_cfg.get("input_size", [256, 128]),
            embedding_dim=reid_cfg.get("embedding_dim", 512),
            similarity_threshold=reid_cfg.get("similarity_threshold", 0.6),
        )
    adapter_class = load_class(reid_cfg["adapter_class"])
    return adapter_class(reid_cfg)


def iter_frames(source: str, max_frames: int):
    if str(source).isdigit():
        capture = cv2.VideoCapture(int(source))
        if not capture.isOpened():
            raise RuntimeError(f"Failed to open camera source {source}.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_id = 0
        try:
            while frame_id < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                yield frame_id, frame_id / fps, frame
                frame_id += 1
        finally:
            capture.release()
        return

    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = PACKAGE_ROOT / source_path
    if not source_path.exists():
        LOGGER.warning("Source %s not found; using synthetic mock frames.", source_path)
        for frame_id in range(max_frames):
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            frame[:] = (24, 24, 24)
            yield frame_id, frame_id / 25.0, frame
        return

    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open source video: {source_path}.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_id = 0
    try:
        while frame_id < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame_id, frame_id / fps, frame
            frame_id += 1
    finally:
        capture.release()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    config = load_config(args.config)

    detector_cfg = config["detector"]
    reid_cfg = config["reid"]
    target_cfg = config["target"]
    output_cfg = config["output"]

    detector = build_detector(config)
    reid = build_reid(config)
    tracker = TrackerWrapper(
        tracker_type=config.get("tracker_type", "bytetrack"),
        track_buffer=target_cfg.get("max_lost_frames", 30),
    )
    target_manager = TargetManager(
        source=tracker.source,
        selection_mode=target_cfg.get("selection_mode", "largest_bbox"),
        initial_track_id=target_cfg.get("initial_track_id"),
        max_lost_frames=target_cfg.get("max_lost_frames", 30),
        max_extrapolate_frames=target_cfg.get("max_extrapolate_frames", 10),
        reid_enabled=reid is not None,
        reid_similarity_threshold=reid_cfg.get("similarity_threshold", 0.6),
        embedding_bank_size=target_cfg.get("embedding_bank_size", 20),
        reid_max_center_jump_ratio=target_cfg.get("reid_max_center_jump_ratio"),
        reid_max_center_jump_px=target_cfg.get("reid_max_center_jump_px"),
        reid_far_jump_min_score=target_cfg.get("reid_far_jump_min_score"),
        reid_min_area_ratio=target_cfg.get("reid_min_area_ratio"),
        reid_max_area_ratio=target_cfg.get("reid_max_area_ratio"),
    )

    output_path = PACKAGE_ROOT / output_cfg.get("target_state_path", "outputs/target_state.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as target_state_file:
        for frame_id, timestamp, frame in iter_frames(args.source, args.max_frames):
            raw_detections = detector.infer(frame)
            detections = validate_detections(
                raw_detections,
                frame.shape,
                person_class_ids=detector_cfg.get("person_class_ids", []),
                conf_threshold=detector_cfg.get("conf_threshold", 0.3),
            )

            embeddings_by_detection_index = {}
            if reid is not None:
                for index, detection in enumerate(detections):
                    embedding = validate_embedding(reid.extract(frame, detection.bbox), expected_dim=reid_cfg.get("embedding_dim"))
                    detection.embedding = embedding
                    embeddings_by_detection_index[index] = embedding

            tracks = tracker.update(
                frame=frame,
                detections=detections,
                embeddings=embeddings_by_detection_index,
                timestamp=timestamp,
            )
            target_state = target_manager.update(frame_id=frame_id, timestamp=timestamp, tracks=tracks)
            target_state_file.write(json.dumps(target_state, ensure_ascii=False) + "\n")
            target_state_file.flush()
            print(json.dumps(target_state, ensure_ascii=False))

            if output_cfg.get("visualization_enabled", False):
                _ = draw_target_state(frame, target_state)
                if output_cfg.get("display_window", False):
                    cv2.imshow("tracking_handoff", draw_target_state(frame, target_state))
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

    if output_cfg.get("display_window", False):
        cv2.destroyAllWindows()


def draw_target_state(frame: np.ndarray, target_state: Dict[str, Any]) -> np.ndarray:
    output = frame.copy()
    bbox = target_state.get("bbox")
    if bbox is not None:
        x1, y1, x2, y2 = [int(round(value)) for value in bbox]
        color = (0, 255, 0) if target_state.get("valid") else (0, 0, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        output,
        f"{target_state.get('state')} id={target_state.get('target_id')}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return output


if __name__ == "__main__":
    main()
