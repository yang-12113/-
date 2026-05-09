from __future__ import annotations

import argparse
import logging
logger = logging.getLogger(__name__)
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_LOW_LATENCY_FFMPEG_OPTIONS = "fflags;nobuffer|flags;low_delay|probesize;32|analyzeduration;0"


def _early_argv_value(name: str, default: str) -> str:
    prefix = f"{name}="
    argv = sys.argv[1:]
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith(prefix):
            return arg[len(prefix) :]
    return default


if "--low-latency-stream" in sys.argv[1:]:
    # OpenCV may read this during cv2 import on Windows, so set it before importing cv2.
    early_options = _early_argv_value("--ffmpeg-capture-options", DEFAULT_LOW_LATENCY_FFMPEG_OPTIONS)
    if early_options:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = str(early_options)

import cv2
import numpy as np
from ultralytics import YOLO

RUNTIME_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUNTIME_DIR.parents[1]
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from identity_manager import IdentityManager  # noqa: E402
from identity_registry import IdentityRegistry  # noqa: E402
from attention_tracks_json import atomic_write_json as atomic_write_attention_json  # noqa: E402
from attention_tracks_json import build_attention_tracks_message  # noqa: E402
from obstacle_sidecar import ObstacleSidecar, ObstacleSidecarConfig  # noqa: E402
from realtime_bytetrack_adapter import RealtimeByteTrackAdapter  # noqa: E402
from reid_backend import OSNetCheckpointBackend  # noqa: E402
from run_case_runtime_cli import (  # noqa: E402
    TargetMotionPredictor,
    build_generic_track_quality_map,
    build_target_candidate_context,
    build_target_feature_update_suppression_map,
    build_target_runtime_state,
    color_histogram,
    crop_xyxy,
    histogram_similarity,
    override_target_identity,
    refine_target_merged_bbox,
)
from schemas import TargetState, TrackRecord  # noqa: E402


DEFAULT_MODEL = PROJECT_ROOT / "runs" / "orchard_person_v7_clean_dedup_industrial_ft35_8963" / "weights" / "best.pt"
DEFAULT_RUNTIME_CONFIG = RUNTIME_DIR / "runtime_checkpoint_config.json"
WINDOW_NAME = "orchard_live_target_state"


@dataclass
class CapturedFrame:
    frame: np.ndarray
    source_frame_index: int
    grabbed_at_perf: float
    dropped_since_last_read: int


class LatestFrameReader:
    """Continuously drains a live stream and exposes only the newest frame."""

    def __init__(self, cap: cv2.VideoCapture, *, timeout_sec: float = 5.0) -> None:
        self.cap = cap
        self.timeout_sec = float(timeout_sec)
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_index = -1
        self._latest_grabbed_at = 0.0
        self._consumed_index = -1
        self._stop = False
        self._ended = False
        self._read_errors = 0
        self._thread = threading.Thread(target=self._run, name="live-latest-frame-reader", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stop:
                    self._ended = True
                    self._cond.notify_all()
                    return
            ok, frame = self.cap.read()
            now = time.perf_counter()
            if not ok or frame is None:
                with self._cond:
                    self._read_errors += 1
                    self._ended = True
                    self._cond.notify_all()
                return
            with self._cond:
                self._latest_index += 1
                self._latest_frame = frame
                self._latest_grabbed_at = now
                self._cond.notify_all()

    def read(self) -> CapturedFrame | None:
        deadline = time.perf_counter() + max(0.01, self.timeout_sec)
        with self._cond:
            while self._latest_frame is None or self._latest_index == self._consumed_index:
                if self._ended:
                    return None
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            latest_index = int(self._latest_index)
            dropped = max(0, latest_index - self._consumed_index - 1) if self._consumed_index >= 0 else 0
            self._consumed_index = latest_index
            return CapturedFrame(
                frame=self._latest_frame,
                source_frame_index=latest_index,
                grabbed_at_perf=float(self._latest_grabbed_at),
                dropped_since_last_read=int(dropped),
            )

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    @property
    def read_errors(self) -> int:
        with self._cond:
            return int(self._read_errors)


class FfmpegPipeFrameReader:
    """Decodes a network stream through ffmpeg and keeps only the newest raw BGR frame."""

    def __init__(
        self,
        source_url: str,
        *,
        width: int,
        height: int,
        timeout_sec: float = 5.0,
        ffmpeg_binary: str = "ffmpeg",
    ) -> None:
        self.source_url = str(source_url)
        self.width = int(width)
        self.height = int(height)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("ffmpeg-pipe requires positive stream width and height")
        self.timeout_sec = float(timeout_sec)
        self.ffmpeg_binary = str(ffmpeg_binary or "ffmpeg")
        self.frame_size = int(self.width * self.height * 3)
        self.process: subprocess.Popen | None = None
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_index = -1
        self._latest_grabbed_at = 0.0
        self._consumed_index = -1
        self._stop = False
        self._ended = False
        self._read_errors = 0
        self._thread = threading.Thread(target=self._run, name="ffmpeg-pipe-frame-reader", daemon=True)

    def start(self) -> None:
        ffmpeg_exe = resolve_ffmpeg_binary(self.ffmpeg_binary)
        command = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-probesize",
            "32",
            "-analyzeduration",
            "0",
            "-i",
            self.source_url,
            "-an",
            "-vf",
            f"scale={self.width}:{self.height}",
            "-vsync",
            "0",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            creationflags=creationflags,
        )
        self._thread.start()

    def _read_exact(self, size: int) -> bytes | None:
        assert self.process is not None and self.process.stdout is not None
        chunks: list[bytes] = []
        remaining = int(size)
        while remaining > 0:
            chunk = self.process.stdout.read(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stop:
                    self._ended = True
                    self._cond.notify_all()
                    return
            payload = self._read_exact(self.frame_size)
            now = time.perf_counter()
            if payload is None:
                with self._cond:
                    self._read_errors += 1
                    self._ended = True
                    self._cond.notify_all()
                return
            frame = np.frombuffer(payload, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
            with self._cond:
                self._latest_index += 1
                self._latest_frame = frame
                self._latest_grabbed_at = now
                self._cond.notify_all()

    def read(self) -> CapturedFrame | None:
        deadline = time.perf_counter() + max(0.01, self.timeout_sec)
        with self._cond:
            while self._latest_frame is None or self._latest_index == self._consumed_index:
                if self._ended:
                    return None
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            latest_index = int(self._latest_index)
            dropped = max(0, latest_index - self._consumed_index - 1) if self._consumed_index >= 0 else 0
            self._consumed_index = latest_index
            return CapturedFrame(
                frame=self._latest_frame,
                source_frame_index=latest_index,
                grabbed_at_perf=float(self._latest_grabbed_at),
                dropped_since_last_read=int(dropped),
            )

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self.process is not None and self.process.poll() is None:
            self.process.kill()

    @property
    def read_errors(self) -> int:
        with self._cond:
            return int(self._read_errors)


def resolve_ffmpeg_binary(ffmpeg_binary: str) -> str:
    requested = str(ffmpeg_binary or "ffmpeg")
    found = shutil.which(requested)
    if found:
        return found
    if requested.lower() != "ffmpeg":
        return requested
    try:
        import imageio_ffmpeg  # type: ignore

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return requested


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")

    def write(self, row: dict[str, Any]) -> None:
        self.handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class MouseSelector:
    def __init__(self) -> None:
        self.pending_click: tuple[int, int] | None = None

    def callback(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = (int(x), int(y))

    def pop(self) -> tuple[int, int] | None:
        click = self.pending_click
        self.pending_click = None
        return click


class OpenCvDisplay:
    def __init__(self, selector: MouseSelector) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, selector.callback)

    def show(self, frame_bgr: np.ndarray) -> str | None:
        cv2.imshow(WINDOW_NAME, frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "quit"
        if key == ord("r"):
            return "reset"
        return None

    def close(self) -> None:
        cv2.destroyAllWindows()


class TkDisplay:
    def __init__(self, selector: MouseSelector) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        self._tk = tk
        self._image_module = Image
        self._image_tk_module = ImageTk
        self._selector = selector
        self._photo = None
        self._action: str | None = None
        self.root = tk.Tk()
        self.root.title(WINDOW_NAME)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.label.bind("<Button-1>", self._on_click)
        self.root.bind("<KeyPress-q>", lambda _event: self._set_action("quit"))
        self.root.bind("<Escape>", lambda _event: self._set_action("quit"))
        self.root.bind("<KeyPress-r>", lambda _event: self._set_action("reset"))
        self.root.protocol("WM_DELETE_WINDOW", lambda: self._set_action("quit"))

    def _set_action(self, action: str) -> None:
        self._action = action

    def _on_click(self, event) -> None:
        self._selector.pending_click = (int(event.x), int(event.y))

    def show(self, frame_bgr: np.ndarray) -> str | None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._image_module.fromarray(frame_rgb)
        self._photo = self._image_tk_module.PhotoImage(image=image)
        self.label.configure(image=self._photo)
        self.root.update_idletasks()
        self.root.update()
        action = self._action
        self._action = None
        return action

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def create_display(selector: MouseSelector):
    try:
        return OpenCvDisplay(selector), "opencv"
    except Exception as exc:
        print(f"OpenCV HighGUI display unavailable; falling back to Tkinter display: {exc}")
        return TkDisplay(selector), "tkinter"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Live PC-camera YOLO + ByteTrack + ReID target_state pipeline. "
            "This is shadow-only and never emits vehicle control commands."
        )
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--video-path", default="", help="Optional replay video path. If set, camera-index is ignored.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--runtime-config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--track-high-thresh", type=float, default=0.50)
    parser.add_argument("--track-low-thresh", type=float, default=0.10)
    parser.add_argument("--new-track-thresh", type=float, default=0.60)
    parser.add_argument("--match-thresh", type=float, default=0.80)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--frame-rate", type=int, default=30)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--write-video", action="store_true")
    parser.add_argument("--write-raw-video", action="store_true")
    parser.add_argument("--record-debug", action="store_true", help="Write both raw and overlay debug videos.")
    parser.add_argument(
        "--low-latency-stream",
        action="store_true",
        help="For network streams, drain capture in a reader thread and process only the newest frame.",
    )
    parser.add_argument(
        "--stream-backend",
        choices=("opencv-ffmpeg", "ffmpeg-pipe"),
        default="opencv-ffmpeg",
        help="Network stream receiver backend. ffmpeg-pipe bypasses OpenCV network buffering.",
    )
    parser.add_argument(
        "--ffmpeg-capture-options",
        default=DEFAULT_LOW_LATENCY_FFMPEG_OPTIONS,
        help="OpenCV FFmpeg capture options used with --low-latency-stream.",
    )
    parser.add_argument("--ffmpeg-binary", default="ffmpeg", help="ffmpeg executable for --stream-backend ffmpeg-pipe.")
    parser.add_argument("--stream-width", type=int, default=640, help="Decoded frame width for --stream-backend ffmpeg-pipe.")
    parser.add_argument("--stream-height", type=int, default=480, help="Decoded frame height for --stream-backend ffmpeg-pipe.")
    parser.add_argument("--stream-read-timeout-sec", type=float, default=5.0)
    parser.add_argument("--display-stride", type=int, default=1, help="Show every Nth frame only; model still processes every frame.")
    parser.add_argument("--allow-click-reselect", action="store_true")
    parser.add_argument("--enable-live-bbox-refine", action="store_true")
    parser.add_argument(
        "--disable-bytetrack-same-track-hold",
        action="store_true",
        help="Disable short-term same-track ByteTrack fallback when the confirmed target track is still detected but ReID dips.",
    )
    parser.add_argument(
        "--bytetrack-same-track-hold-score",
        type=float,
        default=0.62,
        help="Identity score floor used only for confirmed same-track ByteTrack fallback so shadow bridge keeps it active.",
    )
    parser.add_argument(
        "--bytetrack-same-track-hold-max-frames",
        type=int,
        default=90,
        help="Maximum target lost_age frames allowed for confirmed same-track ByteTrack fallback.",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="0 means run until q/Esc or camera ends.")
    parser.add_argument("--width", type=int, default=0, help="Optional camera capture width.")
    parser.add_argument("--height", type=int, default=0, help="Optional camera capture height.")
    parser.add_argument("--gallery-bootstrap-frames", type=int, default=16)
    parser.add_argument("--gallery-recent-size", type=int, default=12)
    parser.add_argument("--reentry-probation-frames", type=int, default=5)
    parser.add_argument("--reentry-min-confirmed-absence-frames", type=int, default=12)
    parser.add_argument("--reentry-single-anchor-floor", type=float, default=0.82)
    parser.add_argument("--auto-select-frame", type=int, default=-1, help="Replay/debug only. Auto-select a track at this frame.")
    parser.add_argument("--auto-select-track-id", type=int, default=0, help="Replay/debug only. Track id to auto-select.")
    parser.add_argument("--attention-tracks-json-out", default="", help="Write latest /vision/tracks_json-compatible JSON for the attention sidecar.")
    parser.add_argument("--attention-tracks-jsonl-out", default="", help="Optional JSONL audit log for /vision/tracks_json-compatible payloads.")
    parser.add_argument("--attention-source-width", type=int, default=1920)
    parser.add_argument("--attention-source-height", type=int, default=1080)
    parser.add_argument("--attention-bbox-width", type=int, default=640)
    parser.add_argument("--attention-bbox-height", type=int, default=640)
    parser.add_argument("--attention-bbox-coord-mode", choices=("letterbox", "source", "frame"), default="letterbox")
    parser.add_argument("--attention-distance-roi", choices=("none", "vertical-column"), default="none")
    parser.add_argument(
        "--attention-exclude-obstacles",
        action="store_true",
        help="Do not add obstacle sidecar boxes to /vision/tracks_json payloads. Person target tracks are still emitted.",
    )
    parser.add_argument(
        "--obstacle-sidecar",
        choices=("none", "detect", "seg-lowfreq"),
        default="none",
        help="Optional shadow-only obstacle perception sidecar. Default keeps current target pipeline unchanged.",
    )
    parser.add_argument("--obstacle-model", default="auto", help="YOLO model used only by --obstacle-sidecar. auto uses yolo11n.pt for detect and yolo11n-seg.pt for seg-lowfreq.")
    parser.add_argument("--obstacle-imgsz", type=int, default=640)
    parser.add_argument("--obstacle-conf", type=float, default=0.25)
    parser.add_argument("--obstacle-iou", type=float, default=0.60)
    parser.add_argument("--obstacle-every-n-frames", type=int, default=5)
    parser.add_argument("--obstacle-roi-y-start-ratio", type=float, default=0.32)
    parser.add_argument("--obstacle-max-latency-ms", type=float, default=80.0)
    parser.add_argument("--obstacle-min-runtime-fps", type=float, default=18.0)
    parser.add_argument("--obstacle-include-person", action="store_true", help="Include COCO person class in sidecar outputs.")
    parser.add_argument("--obstacle-show-bboxes", action="store_true", help="Draw obstacle bboxes. Default draws segmentation masks only.")
    parser.add_argument("--obstacle-hide-mask-contours", action="store_true", help="Draw filled masks without contour outlines.")
    parser.add_argument("--obstacle-mask-alpha", type=float, default=0.42)
    parser.add_argument("--obstacle-mask-contour-thickness", type=int, default=4)
    parser.add_argument("--obstacle-min-box-height-ratio", type=float, default=0.10)
    parser.add_argument("--obstacle-max-flat-box-aspect-ratio", type=float, default=3.5)
    parser.add_argument("--obstacle-min-mask-area-ratio", type=float, default=0.003)
    parser.add_argument("--obstacle-max-mask-area-ratio", type=float, default=0.35)
    parser.add_argument("--obstacle-min-mask-confidence", type=float, default=0.35)
    parser.add_argument("--obstacle-keep-last-positive-frames", type=int, default=10)
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def is_video_stream_url(value: str) -> bool:
    text = str(value or "").strip().lower()
    return text.startswith(("udp://", "tcp://", "rtsp://", "http://", "https://"))


def argv_has_option(name: str) -> bool:
    prefix = f"{name}="
    return any(arg == name or arg.startswith(prefix) for arg in sys.argv[1:])


def configure_low_latency_ffmpeg(options: str) -> str | None:
    previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
    if options:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = str(options)
    return previous


def detection_rows_from_yolo(result: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return detections
    xyxy = boxes.xyxy.detach().cpu().numpy()
    conf = boxes.conf.detach().cpu().numpy()
    cls = boxes.cls.detach().cpu().numpy()
    for det_index, (box, score, class_id) in enumerate(zip(xyxy, conf, cls)):
        class_id_int = int(class_id)
        if class_id_int != 0:
            continue
        detections.append(
            {
                "bbox_xyxy": [float(v) for v in box.tolist()],
                "score": float(score),
                "class_id": class_id_int,
                "class_name": "person",
                "source_det_index": int(det_index),
            }
        )
    return detections


def as_track_records(rows: list[dict[str, Any]]) -> list[TrackRecord]:
    return [
        TrackRecord(
            frame_index=int(row["frame_index"]),
            track_id=int(row["track_id"]),
            bbox_xyxy=[float(v) for v in row["bbox_xyxy"]],
            score=float(row.get("score", 0.0)),
            source_det_index=row.get("source_det_index"),
        )
        for row in rows
    ]


def build_obstacle_attention_track_rows(obstacle_row: dict[str, Any] | None, frame_index: int) -> list[dict[str, Any]]:
    """Convert obstacle sidecar boxes into /vision/tracks_json-compatible rows.

    These rows are semantic ROI hints for lidar projection. They are intentionally
    not fed back into the person tracker or target identity logic.
    """
    if not obstacle_row or str(obstacle_row.get("active_mode", "none")) == "none":
        return []
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(obstacle_row.get("obstacle_bboxes", []) or []):
        bbox = item.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            box = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        rows.append(
            {
                "frame_index": int(frame_index),
                "track_id": f"obs_{int(frame_index)}_{int(index)}",
                "bbox_xyxy": box,
                "score": float(item.get("confidence", obstacle_row.get("confidence", 0.0)) or 0.0),
                "class_id": item.get("class_id"),
                "class_name": "obstacle",
                "source_det_index": item.get("det_index"),
                "source_sidecar_mode": obstacle_row.get("active_mode", obstacle_row.get("mode")),
                "temporal_hold": bool(obstacle_row.get("temporal_hold", False)),
            }
        )
    return rows


def point_in_box(point: tuple[int, int], bbox: list[float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = bbox
    return float(x1) <= x <= float(x2) and float(y1) <= y <= float(y2)


def choose_clicked_track(point: tuple[int, int], tracks: list[TrackRecord]) -> TrackRecord | None:
    containing = [track for track in tracks if point_in_box(point, track.bbox_xyxy)]
    if containing:
        return min(
            containing,
            key=lambda track: (track.bbox_xyxy[2] - track.bbox_xyxy[0]) * (track.bbox_xyxy[3] - track.bbox_xyxy[1]),
        )
    if not tracks:
        return None
    px, py = point
    return min(
        tracks,
        key=lambda track: (
            ((track.bbox_xyxy[0] + track.bbox_xyxy[2]) * 0.5 - px) ** 2
            + ((track.bbox_xyxy[1] + track.bbox_xyxy[3]) * 0.5 - py) ** 2
        ),
    )


REGION_ORDER = ("full", "head", "upper", "torso", "lower")


def normalize_feature(feature: np.ndarray | None) -> np.ndarray | None:
    if feature is None:
        return None
    arr = np.asarray(feature, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return (arr / norm).astype(np.float32)


def feature_score(anchor: np.ndarray | None, feat: np.ndarray | None) -> float | None:
    anchor_n = normalize_feature(anchor)
    feat_n = normalize_feature(feat)
    if anchor_n is None or feat_n is None:
        return None
    return float(np.dot(anchor_n, feat_n))


def region_bbox_xyxy(bbox_xyxy: list[float], region: str) -> tuple[list[float], float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    h = max(1.0, y2 - y1)
    if region == "head":
        return [x1, y1, x2, y1 + h * 0.15], 0.04
    if region == "upper":
        return [x1, y1, x2, y1 + h * 0.62], 0.06
    if region == "torso":
        return [x1, y1 + h * 0.18, x2, y1 + h * 0.78], 0.04
    if region == "lower":
        return [x1, y1 + h * 0.65, x2, y1 + h * 0.85], 0.04
    return [x1, y1, x2, y2], 0.10


def extract_multigrain_features(
    frame_bgr: np.ndarray,
    tracks: list[TrackRecord],
    backend: OSNetCheckpointBackend,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, np.ndarray]], list[dict[str, Any]]]:
    crops: list[np.ndarray] = []
    crop_keys: list[tuple[int, str]] = []
    crop_rows: list[dict[str, Any]] = []
    for track in tracks:
        track_id = int(track.track_id)
        for region in REGION_ORDER:
            region_bbox, pad = region_bbox_xyxy(track.bbox_xyxy, region)
            crop = crop_xyxy(frame_bgr, region_bbox, pad=pad)
            if crop is None or crop.size == 0:
                crop_rows.append(
                    {
                        "track_id": track_id,
                        "region": region,
                        "crop_ok": False,
                        "bbox_xyxy": region_bbox,
                        "reason": "empty_crop",
                    }
                )
                continue
            ch, cw = crop.shape[:2]
            if ch < 24 or cw < 12:
                crop_rows.append(
                    {
                        "track_id": track_id,
                        "region": region,
                        "crop_ok": False,
                        "bbox_xyxy": region_bbox,
                        "crop_width": int(cw),
                        "crop_height": int(ch),
                        "reason": "crop_too_small",
                    }
                )
                continue
            crops.append(crop)
            crop_keys.append((track_id, region))
            crop_rows.append(
                {
                    "track_id": track_id,
                    "region": region,
                    "crop_ok": True,
                    "bbox_xyxy": region_bbox,
                    "crop_width": int(cw),
                    "crop_height": int(ch),
                }
            )
    multi_feature_map: dict[int, dict[str, np.ndarray]] = {}
    feature_map: dict[int, np.ndarray] = {}
    if crops:
        feats = backend.infer(crops)
        for (track_id, region), feat in zip(crop_keys, feats):
            feat_n = normalize_feature(feat)
            if feat_n is None:
                continue
            multi_feature_map.setdefault(track_id, {})[region] = feat_n
    for track_id, features in multi_feature_map.items():
        if "full" in features:
            feature_map[track_id] = features["full"]
        elif features:
            feature_map[track_id] = next(iter(features.values()))
    return feature_map, multi_feature_map, crop_rows


def extract_features(frame_bgr: np.ndarray, tracks: list[TrackRecord], backend: OSNetCheckpointBackend) -> dict[int, np.ndarray]:
    crops = []
    valid_track_ids = []
    for track in tracks:
        crop = crop_xyxy(frame_bgr, track.bbox_xyxy, pad=0.10)
        if crop is None:
            continue
        crops.append(crop)
        valid_track_ids.append(int(track.track_id))
    if not crops:
        return {}
    feats = backend.infer(crops)
    return {track_id: feat for track_id, feat in zip(valid_track_ids, feats)}


class TargetAppearanceGallery:
    """Multi-frame, multi-region memory for a clicked live target."""

    def __init__(self, *, bootstrap_frames: int = 16, recent_size: int = 12, ema_keep: float = 0.90) -> None:
        self.bootstrap_frames = max(1, int(bootstrap_frames))
        self.recent_size = max(2, int(recent_size))
        self.ema_keep = float(ema_keep)
        self.seed_features: dict[str, np.ndarray] = {}
        self.ema_features: dict[str, np.ndarray] = {}
        self.recent_features: dict[str, deque[np.ndarray]] = {region: deque(maxlen=self.recent_size) for region in REGION_ORDER}
        self.selected_track_id: int | None = None
        self.selected_frame_index: int | None = None
        self.clean_update_count = 0
        self.total_update_count = 0
        self.last_update_frame: int | None = None
        self.last_update_reason: str | None = None

    def reset(self, *, track_id: int, frame_index: int, features_by_region: dict[str, np.ndarray]) -> None:
        self.seed_features = {}
        self.ema_features = {}
        self.recent_features = {region: deque(maxlen=self.recent_size) for region in REGION_ORDER}
        for region, feat in features_by_region.items():
            feat_n = normalize_feature(feat)
            if feat_n is None:
                continue
            self.seed_features[region] = feat_n
            self.ema_features[region] = feat_n
            self.recent_features.setdefault(region, deque(maxlen=self.recent_size)).append(feat_n)
        self.selected_track_id = int(track_id)
        self.selected_frame_index = int(frame_index)
        self.clean_update_count = 1 if self.seed_features else 0
        self.total_update_count = 1 if self.seed_features else 0
        self.last_update_frame = int(frame_index) if self.seed_features else None
        self.last_update_reason = "reset_from_click" if self.seed_features else "reset_failed_no_features"

    @property
    def is_ready(self) -> bool:
        return self.clean_update_count >= self.bootstrap_frames

    @property
    def is_bootstrapping(self) -> bool:
        return bool(self.seed_features) and not self.is_ready

    def primary_feature(self) -> np.ndarray | None:
        for source in (self.ema_features, self.seed_features):
            if "full" in source:
                return source["full"]
        for region in REGION_ORDER:
            if region in self.ema_features:
                return self.ema_features[region]
            if region in self.seed_features:
                return self.seed_features[region]
        return None

    def can_update(self, target_ctx: dict[str, Any] | None, generic_ctx: dict[str, Any] | None) -> tuple[bool, str]:
        target_ctx = target_ctx or {}
        generic_ctx = generic_ctx or {}
        target_reasons = {str(v) for v in target_ctx.get("quality_reasons", []) or []}
        generic_reasons = {str(v) for v in generic_ctx.get("quality_reasons", []) or []}
        blocking = {
            "invalid_bbox_size",
            "bbox_out_of_frame_bounds",
            "contained_lower_score_duplicate_like",
            "same_frame_overlap_risk",
            "low_quality_score",
            "height_spike",
            "width_spike",
            "track_overlap",
        }
        if bool(target_ctx.get("merged_suspicious", False)) or bool(generic_ctx.get("merged_suspicious", False)):
            return False, "merged_suspicious"
        if float(target_ctx.get("quality_score", 1.0) or 0.0) < 0.65:
            return False, "target_quality_low"
        if float(generic_ctx.get("quality_score", 1.0) or 0.0) < 0.65:
            return False, "generic_quality_low"
        overlap_reasons = (target_reasons | generic_reasons) & blocking
        if overlap_reasons:
            return False, ",".join(sorted(overlap_reasons))
        return True, "clean"

    def update(
        self,
        *,
        frame_index: int,
        track_id: int,
        features_by_region: dict[str, np.ndarray],
        target_ctx: dict[str, Any] | None,
        generic_ctx: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        can_update, reason = self.can_update(target_ctx, generic_ctx)
        if not can_update:
            self.last_update_reason = f"suppressed:{reason}"
            return False, reason
        updated = False
        for region, feat in features_by_region.items():
            feat_n = normalize_feature(feat)
            if feat_n is None:
                continue
            if region not in self.seed_features:
                self.seed_features[region] = feat_n
            prev = self.ema_features.get(region, feat_n)
            ema = normalize_feature(prev * self.ema_keep + feat_n * (1.0 - self.ema_keep))
            if ema is not None:
                self.ema_features[region] = ema
            self.recent_features.setdefault(region, deque(maxlen=self.recent_size)).append(feat_n)
            updated = True
        if not updated:
            self.last_update_reason = "suppressed:no_region_features"
            return False, "no_region_features"
        self.selected_track_id = int(track_id)
        self.clean_update_count += 1
        self.total_update_count += 1
        self.last_update_frame = int(frame_index)
        self.last_update_reason = "clean"
        return True, "clean"

    def score(self, features_by_region: dict[str, np.ndarray] | None) -> dict[str, Any]:
        features_by_region = features_by_region or {}
        per_region: dict[str, dict[str, float | None]] = {}
        best_region = None
        stable_scores: list[tuple[str, float]] = []
        recent_scores: list[tuple[str, float]] = []
        for region in REGION_ORDER:
            feat = features_by_region.get(region)
            seed = feature_score(self.seed_features.get(region), feat)
            ema = feature_score(self.ema_features.get(region), feat)
            recent_vals = [
                score
                for score in (feature_score(anchor, feat) for anchor in self.recent_features.get(region, []))
                if score is not None
            ]
            recent = max(recent_vals) if recent_vals else None
            stable_candidates = [v for v in (seed, ema) if v is not None]
            stable = max(stable_candidates) if stable_candidates else None
            per_region[region] = {
                "seed": seed,
                "ema": ema,
                "recent": recent,
                "stable": stable,
            }
            if stable is not None:
                stable_scores.append((region, float(stable)))
            if recent is not None:
                recent_scores.append((region, float(recent)))
        stable_region, stable_score = max(stable_scores, key=lambda item: item[1]) if stable_scores else (None, 0.0)
        recent_region, recent_score = max(recent_scores, key=lambda item: item[1]) if recent_scores else (None, 0.0)
        best_region = stable_region or recent_region
        if stable_scores:
            if recent_scores and stable_score >= 0.62:
                appearance = max(stable_score, min(recent_score, stable_score + 0.04))
            elif recent_scores:
                appearance = max(stable_score, recent_score * 0.85)
            else:
                appearance = stable_score
        else:
            appearance = recent_score * 0.70 if recent_scores else 0.0
        full_score = float(per_region.get("full", {}).get("stable") or 0.0)
        head_score = float(per_region.get("head", {}).get("stable") or 0.0)
        upper_score = float(per_region.get("upper", {}).get("stable") or 0.0)
        torso_score = float(per_region.get("torso", {}).get("stable") or 0.0)
        lower_score = float(per_region.get("lower", {}).get("stable") or 0.0)
        partial_supported = bool(
            best_region in {"head", "upper", "torso", "lower"}
            and max(head_score, upper_score, torso_score, lower_score) >= full_score + 0.04
        )
        return {
            "available": bool(features_by_region) and bool(self.seed_features),
            "appearance_score": float(appearance),
            "stable_score": float(stable_score),
            "recent_score": float(recent_score),
            "best_region": best_region,
            "full_score": full_score,
            "head_score": head_score,
            "upper_score": upper_score,
            "torso_score": torso_score,
            "lower_score": lower_score,
            "partial_supported": partial_supported,
            "per_region": per_region,
            "gallery_clean_updates": int(self.clean_update_count),
            "gallery_ready": bool(self.is_ready),
        }

    def status_row(self, frame_index: int) -> dict[str, Any]:
        return {
            "frame_index": int(frame_index),
            "selected_track_id": self.selected_track_id,
            "selected_frame_index": self.selected_frame_index,
            "clean_update_count": int(self.clean_update_count),
            "total_update_count": int(self.total_update_count),
            "bootstrap_frames": int(self.bootstrap_frames),
            "gallery_ready": bool(self.is_ready),
            "gallery_bootstrap": bool(self.is_bootstrapping),
            "regions": sorted(self.seed_features.keys()),
            "recent_counts": {region: len(self.recent_features.get(region, [])) for region in REGION_ORDER},
            "last_update_frame": self.last_update_frame,
            "last_update_reason": self.last_update_reason,
        }


def apply_gallery_scores(
    candidate_context: dict[int, dict[str, Any]],
    multi_feature_map: dict[int, dict[str, np.ndarray]],
    gallery: TargetAppearanceGallery,
    reference_bbox_xyxy: list[float] | None,
) -> dict[int, dict[str, Any]]:
    for track_id, ctx in candidate_context.items():
        components = gallery.score(multi_feature_map.get(int(track_id), {}))
        ctx["single_anchor_score"] = float(ctx.get("appearance_score", 0.0) or 0.0)
        ctx["appearance_components"] = components
        if components.get("available"):
            appearance = float(components.get("appearance_score", 0.0) or 0.0)
            spatial = float(ctx.get("spatial_score", 0.0) or 0.0)
            quality = float(ctx.get("quality_score", 1.0) or 0.0)
            ctx["appearance_score"] = float(appearance)
            if reference_bbox_xyxy is None:
                effective = appearance
            else:
                effective = 0.72 * appearance + 0.18 * spatial + 0.10 * quality
            ctx["effective_score"] = float(effective)
    for track_id, ctx in candidate_context.items():
        alternatives = []
        for other_track_id, other_ctx in candidate_context.items():
            if int(other_track_id) == int(track_id):
                continue
            other_quality = float(other_ctx.get("quality_score", 1.0) or 0.0)
            other_reasons = set(other_ctx.get("quality_reasons", []) or [])
            if other_quality < 0.50 or "invalid_bbox_size" in other_reasons or "low_quality_score" in other_reasons:
                continue
            alternatives.append(float(other_ctx.get("appearance_score", 0.0) or 0.0))
        appearance = float(ctx.get("appearance_score", 0.0) or 0.0)
        effective = float(ctx.get("effective_score", appearance) or appearance)
        appearance_margin = None if not alternatives else float(appearance - max(alternatives))
        margin_bonus = 0.0 if appearance_margin is None else min(0.06, max(0.0, appearance_margin) * 0.5)
        ctx["appearance_margin"] = appearance_margin
        ctx["reentry_score"] = float(min(effective, appearance + margin_bonus))
    return candidate_context


def add_color_similarity_scores(
    candidate_context: dict[int, dict[str, Any]],
    frame_bgr: np.ndarray,
    anchor_histogram: np.ndarray | None,
) -> dict[int, dict[str, Any]]:
    if anchor_histogram is None:
        return candidate_context
    for ctx in candidate_context.values():
        bbox = ctx.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        crop = crop_xyxy(frame_bgr, bbox, pad=0.10)
        if crop is None:
            continue
        ctx["color_histogram_score"] = float(histogram_similarity(anchor_histogram, color_histogram(crop)))
    return candidate_context


def candidate_log_rows(frame_index: int, candidate_context: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track_id, ctx in sorted(candidate_context.items()):
        components = ctx.get("appearance_components", {}) or {}
        rows.append(
            {
                "frame_index": int(frame_index),
                "track_id": int(track_id),
                "appearance_score": float(ctx.get("appearance_score", 0.0) or 0.0),
                "single_anchor_score": float(ctx.get("single_anchor_score", ctx.get("appearance_score", 0.0)) or 0.0),
                "full_score": float(components.get("full_score", 0.0) or 0.0),
                "upper_score": float(components.get("upper_score", 0.0) or 0.0),
                "torso_score": float(components.get("torso_score", 0.0) or 0.0),
                "stable_score": float(components.get("stable_score", 0.0) or 0.0),
                "recent_score": float(components.get("recent_score", 0.0) or 0.0),
                "best_region": components.get("best_region"),
                "partial_supported": bool(components.get("partial_supported", False)),
                "appearance_margin": ctx.get("appearance_margin"),
                "spatial_score": float(ctx.get("spatial_score", 0.0) or 0.0),
                "quality_score": float(ctx.get("quality_score", 0.0) or 0.0),
                "effective_score": float(ctx.get("effective_score", 0.0) or 0.0),
                "reentry_score": float(ctx.get("reentry_score", 0.0) or 0.0),
                "merged_suspicious": bool(ctx.get("merged_suspicious", False)),
                "soft_quality_risk": bool(ctx.get("soft_quality_risk", False)),
                "quality_reasons": list(ctx.get("quality_reasons", []) or []),
                "bbox_xyxy": ctx.get("bbox_xyxy"),
                "det_score": float(ctx.get("det_score", 0.0) or 0.0),
                "live_reentry_decision": ctx.get("live_reentry_decision"),
                "live_reentry_reason": ctx.get("live_reentry_reason"),
                "live_reentry_streak": int(ctx.get("live_reentry_streak", 0) or 0),
                "live_reentry_cluster_key": ctx.get("live_reentry_cluster_key"),
                "color_histogram_score": ctx.get("color_histogram_score"),
            }
        )
    return rows


def bbox_iou_xyxy(a: list[float] | tuple[float, ...] | None, b: list[float] | tuple[float, ...] | None) -> float:
    if a is None or b is None or len(a) != 4 or len(b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


class LiveReentryGate:
    """Prevents a new ByteTrack id from becoming the target before confirmation."""

    def __init__(self, *, min_streak: int = 3, single_anchor_floor: float = 0.82) -> None:
        self.min_streak = max(1, int(min_streak))
        self.single_anchor_floor = float(single_anchor_floor)
        self.pending_track_id: int | None = None
        self.pending_cluster_key: int | None = None
        self.pending_streak = 0
        self.pending_last_frame: int | None = None
        self.last_confirmed_switch_track_id: int | None = None
        self.last_confirmed_soft_risk = False

    def reset(self) -> None:
        self.pending_track_id = None
        self.pending_cluster_key = None
        self.pending_streak = 0
        self.pending_last_frame = None
        self.last_confirmed_switch_track_id = None
        self.last_confirmed_soft_risk = False

    @staticmethod
    def _quality_block_reason(ctx: dict[str, Any]) -> tuple[str | None, bool]:
        reasons = {str(v) for v in ctx.get("quality_reasons", []) or []}
        hard_blocking = {
            "invalid_bbox_size",
            "bbox_out_of_frame_bounds",
        }
        soft_blocking = {
            "width_spike",
            "height_spike",
            "track_overlap",
            "low_quality_score",
        }
        hit = sorted(reasons & hard_blocking)
        if hit:
            return ",".join(hit), False
        soft_hit = sorted(reasons & soft_blocking)
        soft_risk = bool(ctx.get("merged_suspicious", False)) or bool(soft_hit)
        ctx["soft_quality_risk"] = bool(soft_risk)
        if float(ctx.get("quality_score", 0.0) or 0.0) < (0.42 if soft_risk else 0.70):
            return "quality_below_reentry_floor", soft_risk
        return None, soft_risk

    def _appearance_block_reason(self, ctx: dict[str, Any]) -> str | None:
        components = ctx.get("appearance_components", {}) or {}
        appearance = float(ctx.get("appearance_score", 0.0) or 0.0)
        single_anchor_score = float(ctx.get("single_anchor_score", 0.0) or 0.0)
        full_score = float(components.get("full_score", 0.0) or 0.0)
        upper_score = float(components.get("upper_score", 0.0) or 0.0)
        torso_score = float(components.get("torso_score", 0.0) or 0.0)
        margin = ctx.get("appearance_margin")
        color_score = ctx.get("color_histogram_score")
        if color_score is None or float(color_score) < 0.55:
            return "color_histogram_mismatch"
        if single_anchor_score < self.single_anchor_floor:
            return "single_anchor_below_reentry_floor"
        soft_quality_risk = bool(ctx.get("soft_quality_risk", False))
        reasons = {str(v) for v in ctx.get("quality_reasons", []) or []}
        overlap_cluster_like = soft_quality_risk and (
            bool(ctx.get("merged_suspicious", False)) or bool(reasons & {"track_overlap", "width_spike", "height_spike"})
        )
        if overlap_cluster_like:
            if float(color_score) < 0.58:
                return "soft_quality_color_below_cluster_floor"
            cluster_supported = appearance >= 0.83 and full_score >= 0.82 and max(upper_score, torso_score) >= 0.79
            if cluster_supported:
                ctx["live_cluster_soft_pass"] = True
                return None
        if appearance < 0.86:
            return "appearance_below_reentry_floor"
        far_reentry_supported = (
            appearance >= 0.88
            and full_score >= 0.83
            and max(upper_score, torso_score) >= 0.86
            and float(color_score) >= 0.60
            and (margin is None or float(margin) >= 0.08)
        )
        full_supported = full_score >= 0.88 or (full_score >= 0.85 and upper_score >= 0.88 and torso_score >= 0.84) or far_reentry_supported
        if not full_supported:
            return "partial_only_without_full_support"
        if margin is not None and float(margin) < 0.12 and not far_reentry_supported:
            return "appearance_margin_ambiguous"
        if far_reentry_supported:
            ctx["live_appearance_led_far_reentry"] = True
        if soft_quality_risk and float(color_score) < 0.70:
            return "soft_quality_color_below_cluster_floor"
        return None

    def _candidate_allowed(self, ctx: dict[str, Any]) -> tuple[bool, str]:
        quality_reason, soft_risk = self._quality_block_reason(ctx)
        if quality_reason is not None:
            return False, quality_reason
        appearance_reason = self._appearance_block_reason(ctx)
        if appearance_reason is not None:
            return False, appearance_reason
        return True, "cluster_probation_pass" if soft_risk else "probation_pass"

    @staticmethod
    def _cluster_key(track_id: int, candidate_context: dict[int, dict[str, Any]]) -> int:
        ctx = candidate_context.get(int(track_id), {}) or {}
        bbox = ctx.get("bbox_xyxy")
        members = [int(track_id)]
        for other_track_id, other_ctx in candidate_context.items():
            other_track_id = int(other_track_id)
            if other_track_id == int(track_id):
                continue
            other_bbox = (other_ctx or {}).get("bbox_xyxy")
            if bbox_iou_xyxy(bbox, other_bbox) >= 0.30:
                members.append(other_track_id)
        return int(min(members))

    def filter_scores(
        self,
        *,
        frame_index: int,
        scores: list[tuple[int, float]],
        candidate_context: dict[int, dict[str, Any]],
        confirmed_track_id: int | None,
        confirmed_absent_frames: int,
        min_confirmed_absence_frames: int,
        reject_score: float,
    ) -> tuple[list[tuple[int, float]], list[dict[str, Any]], int | None]:
        if confirmed_track_id is None:
            return scores, [], None

        events: list[dict[str, Any]] = []
        allowed_switch_track_id = None
        filtered: list[tuple[int, float]] = []
        confirmed_present = any(int(track_id) == int(confirmed_track_id) for track_id, _score in scores)
        best_new_track_id = None
        best_new_score = -1.0
        for track_id, score in scores:
            track_id = int(track_id)
            if track_id == int(confirmed_track_id):
                filtered.append((track_id, float(score)))
                ctx = candidate_context.get(track_id)
                if ctx is not None:
                    ctx["live_reentry_decision"] = "confirmed_track"
                    ctx["live_reentry_reason"] = "already_confirmed"
                    ctx["live_reentry_streak"] = 0
                continue
            if float(score) > best_new_score:
                best_new_track_id = track_id
                best_new_score = float(score)

        for track_id, score in scores:
            track_id = int(track_id)
            if track_id == int(confirmed_track_id):
                continue
            ctx = candidate_context.get(track_id, {})
            cluster_key = self._cluster_key(track_id, candidate_context)
            ctx["live_reentry_cluster_key"] = int(cluster_key)
            if int(confirmed_absent_frames) < int(min_confirmed_absence_frames):
                self.pending_track_id = None
                self.pending_cluster_key = None
                self.pending_streak = 0
                self.pending_last_frame = None
                ctx["live_reentry_decision"] = "rejected"
                ctx["live_reentry_reason"] = "confirmed_track_recently_present"
                ctx["live_reentry_streak"] = 0
                filtered.append((track_id, min(float(score), float(reject_score))))
                events.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": "LIVE_SWITCH_REJECTED_CONFIRMED_TRACK_RECENT",
                        "track_id": track_id,
                        "cluster_key": int(cluster_key),
                        "confirmed_track_id": int(confirmed_track_id),
                        "confirmed_absent_frames": int(confirmed_absent_frames),
                        "min_confirmed_absence_frames": int(min_confirmed_absence_frames),
                        "score": float(score),
                    }
                )
                continue
            can_pass, reason = self._candidate_allowed(ctx)
            if not can_pass:
                cluster_has_allowed_peer = False
                for other_track_id, other_ctx in candidate_context.items():
                    other_track_id = int(other_track_id)
                    if other_track_id == track_id:
                        continue
                    if self._cluster_key(other_track_id, candidate_context) != cluster_key:
                        continue
                    other_can_pass, _other_reason = self._candidate_allowed(other_ctx or {})
                    if other_can_pass:
                        cluster_has_allowed_peer = True
                        break
                if self.pending_cluster_key == cluster_key and not cluster_has_allowed_peer:
                    self.pending_track_id = None
                    self.pending_cluster_key = None
                    self.pending_streak = 0
                    self.pending_last_frame = None
                    events.append(
                        {
                            "frame_index": int(frame_index),
                            "event_type": "LIVE_REENTRY_PROBATION_REJECTED",
                            "track_id": track_id,
                            "cluster_key": int(cluster_key),
                            "reason": reason,
                        }
                    )
                event_type = "LIVE_CANDIDATE_REJECTED_PARTIAL_ONLY" if reason == "partial_only_without_full_support" else "LIVE_SWITCH_REJECTED_AMBIGUOUS_MARGIN"
                ctx["live_reentry_decision"] = "rejected"
                ctx["live_reentry_reason"] = reason
                ctx["live_reentry_streak"] = 0
                filtered.append((track_id, min(float(score), float(reject_score))))
                events.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": event_type,
                        "track_id": track_id,
                        "cluster_key": int(cluster_key),
                        "reason": reason,
                        "score": float(score),
                    }
                )
                continue

            if track_id != best_new_track_id and confirmed_present:
                ctx["live_reentry_decision"] = "blocked_lower_new_candidate"
                ctx["live_reentry_reason"] = "confirmed_track_present"
                ctx["live_reentry_streak"] = 0
                filtered.append((track_id, min(float(score), float(reject_score))))
                continue

            if self.pending_cluster_key == cluster_key:
                if self.pending_last_frame != int(frame_index):
                    self.pending_streak += 1
                    self.pending_last_frame = int(frame_index)
            else:
                self.pending_track_id = track_id
                self.pending_cluster_key = cluster_key
                self.pending_streak = 1
                self.pending_last_frame = int(frame_index)
                events.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": "LIVE_REENTRY_PROBATION_STARTED",
                        "track_id": track_id,
                        "cluster_key": int(cluster_key),
                        "reason": reason,
                        "score": float(score),
                    }
                )
            ctx["live_reentry_decision"] = "probation"
            ctx["live_reentry_reason"] = reason
            ctx["live_reentry_streak"] = int(self.pending_streak)
            ctx["live_reentry_cluster_key"] = int(cluster_key)
            if self.pending_streak >= self.min_streak:
                allowed_switch_track_id = track_id
                self.last_confirmed_switch_track_id = track_id
                self.last_confirmed_soft_risk = bool(ctx.get("soft_quality_risk", False))
                events.append(
                    {
                        "frame_index": int(frame_index),
                        "event_type": "LIVE_REENTRY_PROBATION_CONFIRMED",
                        "track_id": track_id,
                        "cluster_key": int(cluster_key),
                        "streak": int(self.pending_streak),
                        "score": float(score),
                    }
                )
                filtered.append((track_id, float(score)))
            else:
                filtered.append((track_id, min(float(score), float(reject_score))))
        return filtered, events, allowed_switch_track_id


def force_uncertain_state(state: TargetState, *, confirmed_track_id: int | None, reason: str) -> TargetState:
    state.target_locked = False
    state.visibility_state = "BOUND_UNCERTAIN"
    state.target_track_id = confirmed_track_id
    state.target_bbox_xyxy = None
    state.predicted_bbox_xyxy = None
    state.prediction_source = reason
    return state


def apply_bytetrack_same_track_hold(
    state: TargetState,
    *,
    frame_index: int,
    confirmed_track_id: int | None,
    track_lookup: dict[int, TrackRecord],
    score_floor: float,
    max_lost_age: int,
) -> tuple[TargetState, dict[str, Any] | None]:
    if confirmed_track_id is None:
        return state, None
    track_id = int(confirmed_track_id)
    track = track_lookup.get(track_id)
    if track is None:
        return state, None
    if int(state.lost_age or 0) > int(max_lost_age):
        return state, None

    current_score = 0.0 if state.identity_score is None else float(state.identity_score)
    needs_hold = state.visibility_state != "BOUND_VISIBLE" or current_score < float(score_floor)
    if not needs_hold:
        return state, None

    original_visibility = state.visibility_state
    original_score = state.identity_score
    state.target_locked = True
    state.visibility_state = "BOUND_VISIBLE"
    state.target_track_id = track_id
    state.target_bbox_xyxy = [float(v) for v in track.bbox_xyxy]
    state.identity_score = max(current_score, float(score_floor))
    state.lost_age = 0
    state.predicted_bbox_xyxy = None
    state.prediction_source = "bytetrack_same_track_hold"
    state.prediction_age = 0
    state.prediction_confidence = None
    return state, {
        "frame_index": int(frame_index),
        "event_type": "LIVE_BYTETRACK_SAME_TRACK_HOLD_VISIBLE",
        "track_id": track_id,
        "original_visibility_state": original_visibility,
        "original_identity_score": original_score,
        "identity_score": float(state.identity_score),
        "reason": "confirmed_track_still_detected_reid_dipped",
    }


def make_unbound_state(frame_index: int) -> TargetState:
    return TargetState(
        frame_index=int(frame_index),
        target_locked=False,
        target_identity_id=None,
        target_track_id=None,
        target_bbox_xyxy=None,
        identity_score=None,
        visibility_state="UNBOUND",
        lost_age=0,
    )


def write_latest(path: Path, state: TargetState, latency: dict[str, Any]) -> None:
    payload = {
        **state.__dict__,
        "updated_at_local": datetime.now().isoformat(sep=" ", timespec="milliseconds"),
        "latency": latency,
        "control_action": "NO_CONTROL_SHADOW_ONLY",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(8):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            # On Windows, a concurrent bridge/read can briefly hold the target file.
            # Dropping one latest-state write is safer than killing the live pipeline.
            time.sleep(0.005 * (attempt + 1))
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass


def draw_overlay(
    frame: np.ndarray,
    tracks: list[TrackRecord],
    state: TargetState,
    *,
    selected: bool,
    fps: float,
    gallery_status: dict[str, Any] | None = None,
    target_candidate_context: dict[int, dict[str, Any]] | None = None,
) -> np.ndarray:
    out = frame.copy()
    target_track_id = state.target_track_id if state.target_track_id is not None else None
    for track in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in track.bbox_xyxy]
        is_target = target_track_id is not None and int(track.track_id) == int(target_track_id)
        color = (0, 255, 0) if is_target and state.visibility_state == "BOUND_VISIBLE" else (255, 180, 40)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            f"trk={track.track_id} s={track.score:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    if state.predicted_bbox_xyxy is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in state.predicted_bbox_xyxy]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(out, "prediction", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    if not selected:
        text = "click target person | q/Esc quit"
        color = (0, 220, 255)
    else:
        components = {}
        if state.target_track_id is not None and target_candidate_context:
            components = (target_candidate_context.get(int(state.target_track_id), {}) or {}).get("appearance_components", {}) or {}
        gallery_ready = bool((gallery_status or {}).get("gallery_ready", False))
        gallery_count = int((gallery_status or {}).get("clean_update_count", 0) or 0)
        gallery_need = int((gallery_status or {}).get("bootstrap_frames", 0) or 0)
        gallery_text = "gallery=ready" if gallery_ready else f"gallery=boot {gallery_count}/{gallery_need}"
        score_text = (
            f"full={float(components.get('full_score', 0.0) or 0.0):.2f} "
            f"upper={float(components.get('upper_score', 0.0) or 0.0):.2f} "
            f"torso={float(components.get('torso_score', 0.0) or 0.0):.2f}"
            if components
            else "full=-- upper=-- torso=--"
        )
        text = (
            f"id={state.target_identity_id} track={state.target_track_id} "
            f"{state.visibility_state} score={state.identity_score if state.identity_score is not None else 0:.2f} "
            f"{gallery_text} {score_text} | r reset | q quit"
        )
        color = (0, 255, 0) if state.visibility_state == "BOUND_VISIBLE" else (0, 220, 255)
    cv2.rectangle(out, (8, 8), (min(out.shape[1] - 8, 1260), 42), (0, 0, 0), -1)
    cv2.putText(out, f"{text} | fps={fps:.1f}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.66, color, 2, cv2.LINE_AA)
    return out


def _setup_live_paths_and_source(args: argparse.Namespace) -> dict:
    """Post-process args, resolve paths, validate files, and open the video source."""
    if args.record_debug:
        args.write_video = True
        args.write_raw_video = True
    if args.low_latency_stream and not argv_has_option("--imgsz"):
        args.imgsz = 640
    args.display_stride = max(1, int(args.display_stride))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model).resolve()
    runtime_config = Path(args.runtime_config).resolve()
    require_file(model_path, "YOLO model")
    require_file(runtime_config, "ReID runtime config")

    video_source = str(args.video_path).strip()
    is_stream_source = bool(video_source and is_video_stream_url(video_source))
    video_path = Path(video_source).resolve() if video_source and not is_video_stream_url(video_source) else None
    cap = None
    stream_backend_used = str(args.stream_backend)
    stream_backend_fallback_reason = None
    if video_source:
        if video_path is not None:
            require_file(video_path, "replay video")
            cap = cv2.VideoCapture(str(video_path))
        else:
            if stream_backend_used == "ffmpeg-pipe":
                cap = None
            else:
                stream_backend_used = "opencv-ffmpeg"
            if args.low_latency_stream and stream_backend_used == "opencv-ffmpeg":
                configure_low_latency_ffmpeg(str(args.ffmpeg_capture_options))
            if stream_backend_used == "opencv-ffmpeg":
                cap = cv2.VideoCapture(video_source, cv2.CAP_FFMPEG)
    else:
        stream_backend_used = "camera"
        cap = cv2.VideoCapture(int(args.camera_index), cv2.CAP_DSHOW)
        if args.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
        if args.height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))
    if cap is not None and not cap.isOpened():
        source_label = video_source if video_source else f"camera index {args.camera_index}"
        raise RuntimeError(f"Failed to open {source_label}")
    if args.low_latency_stream and is_stream_source and cap is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return {
        "out_dir": out_dir,
        "model_path": model_path,
        "runtime_config": runtime_config,
        "video_source": video_source,
        "is_stream_source": is_stream_source,
        "video_path": video_path,
        "cap": cap,
        "stream_backend_used": stream_backend_used,
        "stream_backend_fallback_reason": stream_backend_fallback_reason,
    }


def _init_live_pipeline_components(paths: dict, args: argparse.Namespace) -> dict:
    """Create YOLO, tracker, identity management, and obstacle sidecar components."""
    yolo = YOLO(str(paths["model_path"]))
    backend = OSNetCheckpointBackend(runtime_cfg_path=paths["runtime_config"])
    tracker = RealtimeByteTrackAdapter(
        tracker_type="bytetrack",
        frame_rate=int(args.frame_rate),
        track_high_thresh=float(args.track_high_thresh),
        track_low_thresh=float(args.track_low_thresh),
        new_track_thresh=float(args.new_track_thresh),
        match_thresh=float(args.match_thresh),
        track_buffer=int(args.track_buffer),
    )
    registry = IdentityRegistry()
    registry.next_identity_id = 2
    idm = IdentityManager()
    motion_predictor = TargetMotionPredictor()
    target_gallery = TargetAppearanceGallery(
        bootstrap_frames=int(args.gallery_bootstrap_frames),
        recent_size=int(args.gallery_recent_size),
    )
    reentry_gate = LiveReentryGate(
        min_streak=int(args.reentry_probation_frames),
        single_anchor_floor=float(args.reentry_single_anchor_floor),
    )
    obstacle_sidecar = ObstacleSidecar(
        ObstacleSidecarConfig(
            mode=str(args.obstacle_sidecar),
            model_path=str(args.obstacle_model),
            imgsz=int(args.obstacle_imgsz),
            conf=float(args.obstacle_conf),
            iou=float(args.obstacle_iou),
            device=str(args.device),
            every_n_frames=int(args.obstacle_every_n_frames),
            roi_y_start_ratio=float(args.obstacle_roi_y_start_ratio),
            max_latency_ms=float(args.obstacle_max_latency_ms),
            min_runtime_fps=float(args.obstacle_min_runtime_fps),
            exclude_person=not bool(args.obstacle_include_person),
            draw_bboxes=bool(args.obstacle_show_bboxes),
            draw_mask_contours=not bool(args.obstacle_hide_mask_contours),
            mask_alpha=float(args.obstacle_mask_alpha),
            mask_contour_thickness=int(args.obstacle_mask_contour_thickness),
            min_box_height_ratio=float(args.obstacle_min_box_height_ratio),
            max_flat_box_aspect_ratio=float(args.obstacle_max_flat_box_aspect_ratio),
            min_mask_area_ratio=float(args.obstacle_min_mask_area_ratio),
            max_mask_area_ratio=float(args.obstacle_max_mask_area_ratio),
            min_mask_confidence=float(args.obstacle_min_mask_confidence),
            keep_last_positive_frames=int(args.obstacle_keep_last_positive_frames),
        )
    )

    return {
        "yolo": yolo,
        "backend": backend,
        "tracker": tracker,
        "registry": registry,
        "idm": idm,
        "motion_predictor": motion_predictor,
        "target_gallery": target_gallery,
        "reentry_gate": reentry_gate,
        "obstacle_sidecar": obstacle_sidecar,
    }


def _setup_live_output_writers(paths: dict, args: argparse.Namespace) -> dict:
    """Create JSONL writers, display, and stream frame readers."""
    out_dir = paths["out_dir"]
    writers = {
        "target_state": JsonlWriter(out_dir / "target_state_live.jsonl"),
        "tracks": JsonlWriter(out_dir / "tracks_live.jsonl"),
        "identity_tracks": JsonlWriter(out_dir / "identity_tracks_live.jsonl"),
        "events": JsonlWriter(out_dir / "reid_events_live.jsonl"),
        "latency": JsonlWriter(out_dir / "latency_live.jsonl"),
        "target_gallery": JsonlWriter(out_dir / "target_gallery_live.jsonl"),
        "target_candidate": JsonlWriter(out_dir / "target_candidate_live.jsonl"),
        "crop_quality": JsonlWriter(out_dir / "crop_quality_live.jsonl"),
        "obstacle_state": JsonlWriter(out_dir / "obstacle_state_live.jsonl"),
    }
    latest_path = out_dir / "latest_target_state.json"
    attention_tracks_latest_path = Path(args.attention_tracks_json_out).resolve() if args.attention_tracks_json_out else None
    attention_tracks_jsonl_path = Path(args.attention_tracks_jsonl_out).resolve() if args.attention_tracks_jsonl_out else None
    attention_tracks_jsonl_handle = None
    if attention_tracks_jsonl_path is not None:
        attention_tracks_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        attention_tracks_jsonl_handle = attention_tracks_jsonl_path.open("w", encoding="utf-8")
    video_writer = None
    raw_video_writer = None
    selector = MouseSelector()
    display = None
    display_backend = None
    if args.display:
        display, display_backend = create_display(selector)

    cap = paths["cap"]
    stream_backend_used = paths["stream_backend_used"]
    stream_backend_fallback_reason = paths["stream_backend_fallback_reason"]
    is_stream_source = paths["is_stream_source"]
    video_source = paths["video_source"]
    latest_reader = None
    prefetched_frame: CapturedFrame | None = None
    if is_stream_source and stream_backend_used == "ffmpeg-pipe":
        try:
            latest_reader = FfmpegPipeFrameReader(
                video_source,
                width=int(args.stream_width),
                height=int(args.stream_height),
                timeout_sec=float(args.stream_read_timeout_sec),
                ffmpeg_binary=str(args.ffmpeg_binary),
            )
            latest_reader.start()
            prefetched_frame = latest_reader.read()
            if prefetched_frame is None:
                raise RuntimeError("ffmpeg-pipe did not produce an initial frame")
        except Exception as exc:
            if latest_reader is not None:
                latest_reader.close()
            stream_backend_fallback_reason = str(exc)
            print(f"ffmpeg-pipe backend failed; falling back to OpenCV FFmpeg: {exc}")
            stream_backend_used = "opencv-ffmpeg"
            latest_reader = None
            prefetched_frame = None
            configure_low_latency_ffmpeg(str(args.ffmpeg_capture_options))
            cap = cv2.VideoCapture(video_source, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open {video_source} after ffmpeg-pipe fallback")
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if latest_reader is None and args.low_latency_stream and is_stream_source:
        if cap is None:
            raise RuntimeError("OpenCV stream backend selected without an open VideoCapture")
        latest_reader = LatestFrameReader(cap, timeout_sec=float(args.stream_read_timeout_sec))
        latest_reader.start()

    return {
        "writers": writers,
        "latest_path": latest_path,
        "attention_tracks_latest_path": attention_tracks_latest_path,
        "attention_tracks_jsonl_path": attention_tracks_jsonl_path,
        "attention_tracks_jsonl_handle": attention_tracks_jsonl_handle,
        "video_writer": video_writer,
        "raw_video_writer": raw_video_writer,
        "selector": selector,
        "display": display,
        "display_backend": display_backend,
        "latest_reader": latest_reader,
        "prefetched_frame": prefetched_frame,
        "cap": cap,
        "stream_backend_used": stream_backend_used,
        "stream_backend_fallback_reason": stream_backend_fallback_reason,
    }


def _write_live_summary(
    *,
    out_dir: Path,
    model_path: Path,
    runtime_config: Path,
    latest_path: Path,
    attention_tracks_latest_path: Path | None,
    attention_tracks_jsonl_path: Path | None,
    obstacle_sidecar: ObstacleSidecar,
    args: argparse.Namespace,
    frame_index: int,
    elapsed: float,
    selected: bool,
    display_backend: str | None,
    stream_backend_used: str,
    stream_backend_fallback_reason: str | None,
) -> None:
    """Build and write live_summary.json."""
    summary = {
        "created_at_local": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "camera_index": int(args.camera_index),
        "model": str(model_path),
        "runtime_config": str(runtime_config),
        "out_dir": str(out_dir),
        "frames": int(frame_index),
        "elapsed_sec": float(elapsed),
        "average_fps": float(frame_index / elapsed) if elapsed > 0 else None,
        "target_was_selected": bool(selected),
        "display_backend": display_backend,
        "low_latency_stream": bool(args.low_latency_stream),
        "stream_backend": stream_backend_used,
        "stream_backend_fallback_reason": stream_backend_fallback_reason,
        "stream_width": int(args.stream_width),
        "stream_height": int(args.stream_height),
        "display_stride": int(args.display_stride),
        "ffmpeg_capture_options": str(args.ffmpeg_capture_options) if args.low_latency_stream else None,
        "record_debug": bool(args.record_debug),
        "obstacle_sidecar": str(args.obstacle_sidecar),
        "obstacle_model": str(obstacle_sidecar.model_path),
        "obstacle_imgsz": int(args.obstacle_imgsz),
        "obstacle_every_n_frames": int(args.obstacle_every_n_frames),
        "obstacle_draw_bboxes": bool(args.obstacle_show_bboxes),
        "obstacle_roi_y_start_ratio": float(args.obstacle_roi_y_start_ratio),
        "obstacle_mask_alpha": float(args.obstacle_mask_alpha),
        "obstacle_mask_contour_thickness": int(args.obstacle_mask_contour_thickness),
        "obstacle_min_box_height_ratio": float(args.obstacle_min_box_height_ratio),
        "obstacle_max_flat_box_aspect_ratio": float(args.obstacle_max_flat_box_aspect_ratio),
        "obstacle_min_mask_area_ratio": float(args.obstacle_min_mask_area_ratio),
        "obstacle_max_mask_area_ratio": float(args.obstacle_max_mask_area_ratio),
        "obstacle_min_mask_confidence": float(args.obstacle_min_mask_confidence),
        "obstacle_keep_last_positive_frames": int(args.obstacle_keep_last_positive_frames),
        "obstacle_auto_disabled_reason": obstacle_sidecar.auto_disabled_reason,
        "control_action": "NO_CONTROL_SHADOW_ONLY",
        "outputs": {
            "target_state_live": str(out_dir / "target_state_live.jsonl"),
            "latest_target_state": str(latest_path),
            "tracks_live": str(out_dir / "tracks_live.jsonl"),
            "identity_tracks_live": str(out_dir / "identity_tracks_live.jsonl"),
            "reid_events_live": str(out_dir / "reid_events_live.jsonl"),
            "latency_live": str(out_dir / "latency_live.jsonl"),
            "target_gallery_live": str(out_dir / "target_gallery_live.jsonl"),
            "target_candidate_live": str(out_dir / "target_candidate_live.jsonl"),
            "crop_quality_live": str(out_dir / "crop_quality_live.jsonl"),
            "obstacle_state_live": str(out_dir / "obstacle_state_live.jsonl"),
            "attention_tracks_latest": str(attention_tracks_latest_path) if attention_tracks_latest_path is not None else None,
            "attention_tracks_jsonl": str(attention_tracks_jsonl_path) if attention_tracks_jsonl_path is not None else None,
            "live_overlay": str(out_dir / "live_overlay.mp4") if args.write_video else None,
            "live_raw": str(out_dir / "live_raw.mp4") if args.write_raw_video else None,
        },
    }
    (out_dir / "live_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()
    paths = _setup_live_paths_and_source(args)
    components = _init_live_pipeline_components(paths, args)
    writers_ctx = _setup_live_output_writers(paths, args)

    out_dir = paths["out_dir"]
    model_path = paths["model_path"]
    runtime_config = paths["runtime_config"]
    cap = writers_ctx["cap"]
    stream_backend_used = writers_ctx["stream_backend_used"]
    stream_backend_fallback_reason = writers_ctx["stream_backend_fallback_reason"]
    latest_reader = writers_ctx["latest_reader"]
    prefetched_frame = writers_ctx["prefetched_frame"]
    video_writer = writers_ctx["video_writer"]
    raw_video_writer = writers_ctx["raw_video_writer"]
    selector = writers_ctx["selector"]
    display = writers_ctx["display"]
    display_backend = writers_ctx["display_backend"]
    writers = writers_ctx["writers"]
    latest_path = writers_ctx["latest_path"]
    attention_tracks_latest_path = writers_ctx["attention_tracks_latest_path"]
    attention_tracks_jsonl_path = writers_ctx["attention_tracks_jsonl_path"]
    attention_tracks_jsonl_handle = writers_ctx["attention_tracks_jsonl_handle"]

    yolo = components["yolo"]
    backend = components["backend"]
    tracker = components["tracker"]
    registry = components["registry"]
    idm = components["idm"]
    motion_predictor = components["motion_predictor"]
    target_gallery = components["target_gallery"]
    reentry_gate = components["reentry_gate"]
    obstacle_sidecar = components["obstacle_sidecar"]

    selected = False
    target_identity_id = 1
    target_logic_state: TargetState | None = None
    target_bbox_history: list[list[float]] = []
    anchor_feat = None
    anchor_hist = None
    frame_index = 0
    started = time.perf_counter()
    last_target_track_id = None
    target_track_streak = 0
    initial_target_track_id: int | None = None
    confirmed_target_track_id: int | None = None
    last_confirmed_track_seen_frame: int | None = None
    reentry_confirmed_frame: int | None = None
    reentry_gallery_freeze_until_frame: int | None = None

    try:
        while True:
            if args.max_frames > 0 and frame_index >= int(args.max_frames):
                break
            frame_start = time.perf_counter()
            source_frame_index = None
            stream_dropped_frames = 0
            stream_reader_age_sec = None
            stream_read_errors = 0
            read_start = time.perf_counter()
            if latest_reader is not None:
                if prefetched_frame is not None:
                    captured = prefetched_frame
                    prefetched_frame = None
                else:
                    captured = latest_reader.read()
                read_end = time.perf_counter()
                if captured is None:
                    break
                frame = captured.frame
                source_frame_index = int(captured.source_frame_index)
                stream_dropped_frames = int(captured.dropped_since_last_read)
                stream_reader_age_sec = float(read_end - captured.grabbed_at_perf)
                stream_read_errors = int(latest_reader.read_errors)
            else:
                if cap is None:
                    break
                ok, frame = cap.read()
                read_end = time.perf_counter()
                if not ok or frame is None:
                    break
            if video_writer is None and args.write_video:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                height, width = frame.shape[:2]
                video_writer = cv2.VideoWriter(str(out_dir / "live_overlay.mp4"), fourcc, float(args.frame_rate), (width, height))
            if raw_video_writer is None and args.write_raw_video:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                height, width = frame.shape[:2]
                raw_video_writer = cv2.VideoWriter(str(out_dir / "live_raw.mp4"), fourcc, float(args.frame_rate), (width, height))
            if raw_video_writer is not None:
                raw_video_writer.write(frame)

            yolo_start = time.perf_counter()
            result = yolo.predict(
                frame,
                imgsz=int(args.imgsz),
                conf=float(args.conf),
                iou=float(args.iou),
                device=str(args.device),
                verbose=False,
            )[0]
            yolo_end = time.perf_counter()
            detections = detection_rows_from_yolo(result)

            tracker_start = time.perf_counter()
            track_rows = tracker.update(frame_index=frame_index, frame_bgr=frame, detections=detections)
            tracks = as_track_records(track_rows)
            tracker_end = time.perf_counter()
            track_lookup = {int(track.track_id): track for track in tracks}

            reid_start = time.perf_counter()
            feature_map, multi_feature_map, crop_rows = extract_multigrain_features(frame, tracks, backend)
            reid_end = time.perf_counter()

            click = selector.pop()
            if click is not None and selected and not args.allow_click_reselect:
                event_rows_click = {
                    "frame_index": int(frame_index),
                    "event_type": "LIVE_CLICK_IGNORED_TARGET_ALREADY_SELECTED",
                    "reason": "press_r_before_selecting_new_target",
                    "click_xy": [int(click[0]), int(click[1])],
                }
            else:
                event_rows_click = None
            if click is not None and tracks and (not selected or args.allow_click_reselect):
                clicked = choose_clicked_track(click, tracks)
                if clicked is not None and int(clicked.track_id) in multi_feature_map:
                    target_gallery.reset(
                        track_id=int(clicked.track_id),
                        frame_index=frame_index,
                        features_by_region=multi_feature_map[int(clicked.track_id)],
                    )
                    anchor_feat = target_gallery.primary_feature()
                    if anchor_feat is None:
                        anchor_feat = feature_map.get(int(clicked.track_id))
                    if anchor_feat is not None:
                        anchor_crop = crop_xyxy(frame, clicked.bbox_xyxy, pad=0.10)
                        anchor_hist = color_histogram(anchor_crop) if anchor_crop is not None else None
                        idm = IdentityManager()
                        idm.set_anchor(anchor_feat)
                        target_logic_state = idm.force_switch(frame_index, int(clicked.track_id), 1.0, track_lookup)
                        target_bbox_history = [list(clicked.bbox_xyxy)]
                        motion_predictor = TargetMotionPredictor()
                        selected = True
                        last_target_track_id = int(clicked.track_id)
                        target_track_streak = 1
                        initial_target_track_id = int(clicked.track_id)
                        confirmed_target_track_id = int(clicked.track_id)
                        last_confirmed_track_seen_frame = int(frame_index)
                        reentry_confirmed_frame = None
                        reentry_gallery_freeze_until_frame = None
                        reentry_gate.reset()
            if (
                not selected
                and int(args.auto_select_frame) >= 0
                and frame_index == int(args.auto_select_frame)
                and int(args.auto_select_track_id) in track_lookup
                and int(args.auto_select_track_id) in multi_feature_map
            ):
                clicked = track_lookup[int(args.auto_select_track_id)]
                target_gallery.reset(
                    track_id=int(clicked.track_id),
                    frame_index=frame_index,
                    features_by_region=multi_feature_map[int(clicked.track_id)],
                )
                anchor_feat = target_gallery.primary_feature()
                if anchor_feat is None:
                    anchor_feat = feature_map.get(int(clicked.track_id))
                if anchor_feat is not None:
                    anchor_crop = crop_xyxy(frame, clicked.bbox_xyxy, pad=0.10)
                    anchor_hist = color_histogram(anchor_crop) if anchor_crop is not None else None
                    idm = IdentityManager()
                    idm.set_anchor(anchor_feat)
                    target_logic_state = idm.force_switch(frame_index, int(clicked.track_id), 1.0, track_lookup)
                    target_bbox_history = [list(clicked.bbox_xyxy)]
                    motion_predictor = TargetMotionPredictor()
                    selected = True
                    last_target_track_id = int(clicked.track_id)
                    target_track_streak = 1
                    initial_target_track_id = int(clicked.track_id)
                    confirmed_target_track_id = int(clicked.track_id)
                    last_confirmed_track_seen_frame = int(frame_index)
                    reentry_confirmed_frame = None
                    reentry_gallery_freeze_until_frame = None
                    reentry_gate.reset()

            event_rows: list[dict[str, Any]] = []
            if event_rows_click is not None:
                event_rows.append(event_rows_click)
            identity_rows: list[dict[str, Any]] = []
            state = make_unbound_state(frame_index)
            generic_quality_map, _quality_rows = build_generic_track_quality_map(tracks, frame)
            candidate_context: dict[int, dict[str, Any]] = {}
            gallery_status = target_gallery.status_row(frame_index) if selected else None
            if selected and target_logic_state is not None and anchor_feat is not None:
                frame_height, frame_width = int(frame.shape[0]), int(frame.shape[1])
                fallback_reference_bbox = target_bbox_history[-1] if target_bbox_history else target_logic_state.target_bbox_xyxy
                if target_logic_state.visibility_state != "BOUND_VISIBLE":
                    reference_bbox = motion_predictor.association_reference_bbox(fallback_reference_bbox)
                else:
                    reference_bbox = fallback_reference_bbox
                gallery_anchor = target_gallery.primary_feature()
                if gallery_anchor is not None:
                    anchor_feat = gallery_anchor
                    idm.set_anchor(anchor_feat)
                candidate_context = build_target_candidate_context(
                    tracks,
                    feature_map,
                    anchor_feat,
                    target_bbox_history,
                    reference_bbox,
                    frame_width=frame_width,
                )
                candidate_context = apply_gallery_scores(candidate_context, multi_feature_map, target_gallery, reference_bbox)
                candidate_context = add_color_similarity_scores(candidate_context, frame, anchor_hist)
                if confirmed_target_track_id is not None and int(confirmed_target_track_id) in track_lookup:
                    last_confirmed_track_seen_frame = int(frame_index)
                confirmed_absent_frames = (
                    10**9
                    if last_confirmed_track_seen_frame is None
                    else max(0, int(frame_index) - int(last_confirmed_track_seen_frame))
                )
                suppression_map = build_target_feature_update_suppression_map(
                    target_identity_id=target_identity_id,
                    target_candidate_context=candidate_context,
                    generic_track_quality_map=generic_quality_map,
                )
                allowed_reentry_track_id = None
                candidate_track_ids = [track_id for track_id in sorted(feature_map) if track_id in track_lookup]
                if candidate_track_ids:
                    use_reentry_scores = target_logic_state.visibility_state != "BOUND_VISIBLE" or int(target_logic_state.lost_age) > 0
                    scores = [
                        (
                            track_id,
                            float(
                                candidate_context.get(track_id, {}).get(
                                    "reentry_score" if use_reentry_scores else "effective_score",
                                    0.0,
                                )
                            ),
                        )
                        for track_id in candidate_track_ids
                    ]
                    scores, gate_events, allowed_reentry_track_id = reentry_gate.filter_scores(
                        frame_index=frame_index,
                        scores=scores,
                        candidate_context=candidate_context,
                        confirmed_track_id=confirmed_target_track_id,
                        confirmed_absent_frames=int(confirmed_absent_frames),
                        min_confirmed_absence_frames=int(args.reentry_min_confirmed_absence_frames),
                        reject_score=float(getattr(idm, "reject_thresh", 0.50)) - 0.02,
                    )
                    event_rows.extend(gate_events)
                    target_logic_state = idm.update_from_scores(
                        frame_index,
                        scores,
                        track_lookup,
                        candidate_context=candidate_context,
                    )
                    if allowed_reentry_track_id is not None and int(allowed_reentry_track_id) in track_lookup:
                        allowed_score = next(
                            (float(score) for track_id, score in scores if int(track_id) == int(allowed_reentry_track_id)),
                            float(candidate_context.get(int(allowed_reentry_track_id), {}).get("reentry_score", 0.0) or 0.0),
                        )
                        if (
                            target_logic_state.visibility_state != "BOUND_VISIBLE"
                            or target_logic_state.target_track_id is None
                            or int(target_logic_state.target_track_id) != int(allowed_reentry_track_id)
                        ):
                            target_logic_state = idm.force_switch(
                                frame_index,
                                int(allowed_reentry_track_id),
                                allowed_score,
                                track_lookup,
                            )
                            event_rows.append(
                                {
                                    "frame_index": int(frame_index),
                                    "event_type": "LIVE_APPEARANCE_LED_REENTRY_FORCED_VISIBLE",
                                    "track_id": int(allowed_reentry_track_id),
                                    "score": float(allowed_score),
                                    "reason": candidate_context.get(int(allowed_reentry_track_id), {}).get(
                                        "live_reentry_reason",
                                        "reentry_probation_confirmed",
                                    ),
                                }
                            )
                else:
                    target_logic_state = idm.passive_update(frame_index, track_lookup)

                selected_suppression: dict[tuple[int, int], dict[str, object]] = {}
                if target_logic_state.target_locked and target_logic_state.target_track_id is not None:
                    selected_track_id = int(target_logic_state.target_track_id)
                    suppression = suppression_map.get((int(target_identity_id), selected_track_id))
                    if suppression is not None:
                        selected_suppression[(0, selected_track_id)] = suppression
                        selected_suppression[(int(target_identity_id), selected_track_id)] = suppression

                registry_result = registry.update(
                    frame_index,
                    tracks,
                    feature_map,
                    track_quality_map=generic_quality_map,
                    feature_update_suppression_map=selected_suppression,
                )
                event_rows.extend(registry_result["events"])
                identity_rows.extend(registry_result["identity_rows"])

                if (
                    target_logic_state.target_locked
                    and target_logic_state.target_track_id in feature_map
                    and target_logic_state.identity_score is not None
                ):
                    target_track_id = int(target_logic_state.target_track_id)
                    ctx = candidate_context.get(target_track_id, {})
                    suppression = selected_suppression.get((0, target_track_id))
                    confirmed_for_gallery_update = (
                        confirmed_target_track_id is not None
                        and target_track_id == int(confirmed_target_track_id)
                    ) or (
                        allowed_reentry_track_id is not None
                        and target_track_id == int(allowed_reentry_track_id)
                    )
                    soft_quality_risk = bool(ctx.get("soft_quality_risk", False))
                    freeze_active = reentry_gallery_freeze_until_frame is not None and frame_index <= int(reentry_gallery_freeze_until_frame)
                    is_initial_target_track = initial_target_track_id is not None and target_track_id == int(initial_target_track_id)
                    if freeze_active:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "LIVE_GALLERY_UPDATE_BLOCKED_UNCONFIRMED_TRACK",
                                "track_id": int(target_track_id),
                                "confirmed_track_id": confirmed_target_track_id,
                                "reason": "post_reentry_gallery_freeze",
                                "freeze_until_frame": int(reentry_gallery_freeze_until_frame),
                                "reentry_confirmed_frame": reentry_confirmed_frame,
                            }
                        )
                    elif soft_quality_risk:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "LIVE_GALLERY_UPDATE_BLOCKED_UNCONFIRMED_TRACK",
                                "track_id": int(target_track_id),
                                "confirmed_track_id": confirmed_target_track_id,
                                "reason": "soft_quality_cluster_visible_no_gallery_update",
                            }
                        )
                    elif not is_initial_target_track:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "LIVE_GALLERY_UPDATE_BLOCKED_REENTRY_TRACK",
                                "track_id": int(target_track_id),
                                "initial_track_id": initial_target_track_id,
                                "confirmed_track_id": confirmed_target_track_id,
                                "reason": "reentry_track_cannot_modify_anchor_gallery",
                            }
                        )
                    elif not confirmed_for_gallery_update:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "LIVE_GALLERY_UPDATE_BLOCKED_UNCONFIRMED_TRACK",
                                "track_id": int(target_track_id),
                                "confirmed_track_id": confirmed_target_track_id,
                                "reason": "target_track_not_confirmed_for_gallery_update",
                            }
                        )
                    elif suppression is None:
                        updated, update_reason = target_gallery.update(
                            frame_index=frame_index,
                            track_id=target_track_id,
                            features_by_region=multi_feature_map.get(target_track_id, {}),
                            target_ctx=ctx,
                            generic_ctx=generic_quality_map.get(target_track_id),
                        )
                        if updated:
                            gallery_anchor = target_gallery.primary_feature()
                            if gallery_anchor is not None:
                                anchor_feat = gallery_anchor
                                idm.set_anchor(anchor_feat)
                        else:
                            event_rows.append(
                                {
                                    "frame_index": int(frame_index),
                                    "event_type": "TARGET_GALLERY_UPDATE_SUPPRESSED",
                                    "track_id": int(target_track_id),
                                    "reason": update_reason,
                                }
                            )
                    else:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "TARGET_GALLERY_UPDATE_SUPPRESSED",
                                "track_id": int(target_track_id),
                                "reason": suppression.get("reason", "feature_update_suppression"),
                            }
                        )

                state = build_target_runtime_state(target_logic_state, target_identity_id)
                if (
                    state.visibility_state == "BOUND_VISIBLE"
                    and state.target_track_id is not None
                    and confirmed_target_track_id is not None
                    and int(state.target_track_id) != int(confirmed_target_track_id)
                ):
                    if allowed_reentry_track_id is not None and int(state.target_track_id) == int(allowed_reentry_track_id):
                        confirmed_target_track_id = int(state.target_track_id)
                        last_confirmed_track_seen_frame = int(frame_index)
                        reentry_confirmed_frame = int(frame_index)
                        reentry_gallery_freeze_until_frame = int(frame_index) + (30 if reentry_gate.last_confirmed_soft_risk else 12)
                        reentry_gate.reset()
                        allowed_ctx = candidate_context.get(int(state.target_track_id), {})
                        if bool(allowed_ctx.get("soft_quality_risk", False)):
                            event_rows.append(
                                {
                                    "frame_index": int(frame_index),
                                    "event_type": "LIVE_REENTRY_CLUSTER_VISIBLE_NO_GALLERY_UPDATE",
                                    "track_id": int(state.target_track_id),
                                    "reason": allowed_ctx.get("live_reentry_reason", "soft_quality_cluster"),
                                }
                            )
                    else:
                        event_rows.append(
                            {
                                "frame_index": int(frame_index),
                                "event_type": "LIVE_GALLERY_UPDATE_BLOCKED_UNCONFIRMED_TRACK",
                                "track_id": int(state.target_track_id),
                                "confirmed_track_id": int(confirmed_target_track_id),
                                "reason": "visible_state_from_unconfirmed_track",
                            }
                        )
                        if hasattr(idm, "current_track_id"):
                            idm.current_track_id = int(confirmed_target_track_id)
                        state = force_uncertain_state(
                            state,
                            confirmed_track_id=confirmed_target_track_id,
                            reason="unconfirmed_reentry_blocked",
                        )
                if not args.disable_bytetrack_same_track_hold:
                    state, hold_event = apply_bytetrack_same_track_hold(
                        state,
                        frame_index=frame_index,
                        confirmed_track_id=confirmed_target_track_id,
                        track_lookup=track_lookup,
                        score_floor=float(args.bytetrack_same_track_hold_score),
                        max_lost_age=int(args.bytetrack_same_track_hold_max_frames),
                    )
                    if hold_event is not None:
                        event_rows.append(hold_event)
                if target_gallery.is_bootstrapping and state.visibility_state == "BOUND_VISIBLE" and state.identity_score is not None:
                    state.identity_score = min(float(state.identity_score), 0.72)
                if state.visibility_state == "BOUND_VISIBLE" and state.target_track_id is not None:
                    if last_target_track_id == state.target_track_id:
                        target_track_streak += 1
                    else:
                        target_track_streak = 1
                    last_target_track_id = state.target_track_id
                else:
                    target_track_streak = 0

                if args.enable_live_bbox_refine and anchor_hist is not None and state.visibility_state == "BOUND_VISIBLE" and target_track_streak >= 8:
                    refined, refine_event = refine_target_merged_bbox(
                        state=state,
                        registry=registry,
                        target_history=target_bbox_history,
                        frame_index=frame_index,
                        target_track_streak=target_track_streak,
                        frame_bgr=frame,
                        backend=backend,
                        anchor_feature=anchor_feat,
                        anchor_histogram=anchor_hist,
                    )
                    if refined and refine_event is not None:
                        event_rows.append(refine_event)

                override_target_identity(
                    cur_tracks=tracks,
                    identity_rows=identity_rows,
                    score_rows=registry_result["score_rows"],
                    state=state,
                    target_identity_id=target_identity_id,
                )
                state = motion_predictor.update(
                    frame_index=frame_index,
                    state=state,
                    candidate_context=candidate_context,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )
                event_rows.extend(motion_predictor.pop_events())
                if state.visibility_state == "BOUND_VISIBLE" and state.target_bbox_xyxy is not None:
                    target_bbox_history.append(list(state.target_bbox_xyxy))
                    target_bbox_history = target_bbox_history[-30:]

            obstacle_start = time.perf_counter()
            obstacle_row = obstacle_sidecar.process(frame, frame_index)
            obstacle_end = time.perf_counter()

            attention_obstacle_track_count = 0
            if attention_tracks_latest_path is not None or attention_tracks_jsonl_handle is not None:
                attention_track_rows = list(track_rows)
                if not args.attention_exclude_obstacles:
                    obstacle_attention_rows = build_obstacle_attention_track_rows(obstacle_row, frame_index)
                    attention_obstacle_track_count = len(obstacle_attention_rows)
                    attention_track_rows.extend(obstacle_attention_rows)
                attention_payload = build_attention_tracks_message(
                    attention_track_rows,
                    frame_index=int(frame_index),
                    frame_width=int(frame.shape[1]),
                    frame_height=int(frame.shape[0]),
                    source_width=int(args.attention_source_width),
                    source_height=int(args.attention_source_height),
                    bbox_width=int(args.attention_bbox_width),
                    bbox_height=int(args.attention_bbox_height),
                    bbox_coord_mode=str(args.attention_bbox_coord_mode),
                    distance_roi_policy=str(args.attention_distance_roi),
                )
                attention_payload["safety_contract"] = {
                    "message_role": "vision_tracks_for_lidar_attention",
                    "contains_control_command": False,
                    "obstacle_metric_distance_requires_lidar": True,
                }
                attention_payload["track_counts"] = {
                    "person": int(len(track_rows)),
                    "obstacle": int(attention_obstacle_track_count),
                    "total": int(len(attention_track_rows)),
                }
                if attention_tracks_latest_path is not None:
                    atomic_write_attention_json(attention_tracks_latest_path, attention_payload)
                if attention_tracks_jsonl_handle is not None:
                    attention_tracks_jsonl_handle.write(json.dumps(attention_payload, ensure_ascii=False, separators=(",", ":")) + "\n")
                    attention_tracks_jsonl_handle.flush()

            compute_end = time.perf_counter()
            compute_fps = 1.0 / max(1e-6, compute_end - frame_start)

            draw_start = time.perf_counter()
            overlay = draw_overlay(
                frame,
                tracks,
                state,
                selected=selected,
                fps=compute_fps,
                gallery_status=gallery_status,
                target_candidate_context=candidate_context,
            )
            overlay = obstacle_sidecar.draw_overlay(overlay, obstacle_row)
            draw_end = time.perf_counter()

            video_write_start = time.perf_counter()
            if video_writer is not None:
                video_writer.write(overlay)
            video_write_end = time.perf_counter()

            display_start = time.perf_counter()
            pending_display_action = None
            if display is not None and frame_index % int(args.display_stride) == 0:
                pending_display_action = display.show(overlay)
            display_end = time.perf_counter()

            total_end = time.perf_counter()
            fps = 1.0 / max(1e-6, total_end - frame_start)
            obstacle_sidecar.update_runtime_fps(fps)
            latency = {
                "frame_index": int(frame_index),
                "source_frame_index": source_frame_index,
                "capture_to_output_sec": float(total_end - frame_start),
                "pipeline_compute_ms": float((compute_end - frame_start) * 1000.0),
                "camera_stream_lag_ms": float(stream_reader_age_sec * 1000.0) if stream_reader_age_sec is not None else None,
                "display_write_ms": float(((video_write_end - video_write_start) + (display_end - display_start)) * 1000.0),
                "frame_read_sec": float(read_end - read_start),
                "stream_reader_age_sec": stream_reader_age_sec,
                "stream_dropped_frames": int(stream_dropped_frames),
                "stream_read_errors": int(stream_read_errors),
                "yolo_sec": float(yolo_end - yolo_start),
                "bytetrack_sec": float(tracker_end - tracker_start),
                "reid_sec": float(reid_end - reid_start),
                "obstacle_sec": float(obstacle_end - obstacle_start),
                "draw_overlay_sec": float(draw_end - draw_start),
                "video_write_sec": float(video_write_end - video_write_start),
                "display_sec": float(display_end - display_start),
                "compute_to_output_sec": float(total_end - compute_end),
                "fps_instant": float(fps),
                "detections": int(len(detections)),
                "tracks": int(len(tracks)),
                "selected": bool(selected),
                "stream_backend": stream_backend_used,
                "display_stride": int(args.display_stride),
                "obstacle_sidecar_mode": str(args.obstacle_sidecar),
                "obstacle_active_mode": str(obstacle_row.get("active_mode", "none") if obstacle_row else "none"),
                "obstacle_auto_disabled_reason": obstacle_row.get("auto_disabled_reason") if obstacle_row else None,
                "attention_obstacle_tracks": int(attention_obstacle_track_count),
            }

            for row in track_rows:
                writers["tracks"].write(row)
            for row in identity_rows:
                writers["identity_tracks"].write(row)
            for row in event_rows:
                writers["events"].write(row)
            for row in crop_rows:
                enriched = {"frame_index": int(frame_index), **row}
                track_id = int(row.get("track_id", -1))
                generic_ctx = generic_quality_map.get(track_id, {})
                if generic_ctx:
                    enriched.update(
                        {
                            "track_quality_score": float(generic_ctx.get("quality_score", 0.0) or 0.0),
                            "track_merged_suspicious": bool(generic_ctx.get("merged_suspicious", False)),
                            "track_quality_reasons": list(generic_ctx.get("quality_reasons", []) or []),
                        }
                    )
                writers["crop_quality"].write(enriched)
            for row in candidate_log_rows(frame_index, candidate_context):
                writers["target_candidate"].write(row)
            if selected:
                gallery_status = target_gallery.status_row(frame_index)
                writers["target_gallery"].write(gallery_status)
            writers["obstacle_state"].write(obstacle_row)
            writers["target_state"].write(state.__dict__)
            writers["latency"].write(latency)
            write_latest(latest_path, state, latency)

            if pending_display_action == "quit":
                break
            if pending_display_action == "reset":
                selected = False
                target_logic_state = None
                target_bbox_history = []
                anchor_feat = None
                anchor_hist = None
                idm = IdentityManager()
                registry = IdentityRegistry()
                registry.next_identity_id = 2
                motion_predictor = TargetMotionPredictor()
                target_gallery = TargetAppearanceGallery(
                    bootstrap_frames=int(args.gallery_bootstrap_frames),
                    recent_size=int(args.gallery_recent_size),
                )
                reentry_gate.reset()
                initial_target_track_id = None
                confirmed_target_track_id = None
                reentry_confirmed_frame = None
                reentry_gallery_freeze_until_frame = None
                last_confirmed_track_seen_frame = None
                last_target_track_id = None
                target_track_streak = 0

            frame_index += 1
    finally:
        if latest_reader is not None:
            latest_reader.close()
        if cap is not None:
            cap.release()
        if video_writer is not None:
            video_writer.release()
        if raw_video_writer is not None:
            raw_video_writer.release()
        if display is not None:
            display.close()
        for writer in writers.values():
            writer.close()
        if attention_tracks_jsonl_handle is not None:
            attention_tracks_jsonl_handle.close()

    elapsed = time.perf_counter() - started
    _write_live_summary(
        out_dir=out_dir,
        model_path=model_path,
        runtime_config=runtime_config,
        latest_path=latest_path,
        attention_tracks_latest_path=attention_tracks_latest_path,
        attention_tracks_jsonl_path=attention_tracks_jsonl_path,
        obstacle_sidecar=obstacle_sidecar,
        args=args,
        frame_index=frame_index,
        elapsed=elapsed,
        selected=selected,
        display_backend=display_backend,
        stream_backend_used=stream_backend_used,
        stream_backend_fallback_reason=stream_backend_fallback_reason,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
