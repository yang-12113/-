"""Vehicle-facing target_state schema."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional


VALID_STATES = {"tracking", "occluded", "lost", "extrapolated", "reidentified"}
VALID_SOURCES = {"bytetrack", "botsort"}


@dataclass
class TargetState:
    timestamp: float
    frame_id: int
    valid: bool
    target_id: Optional[int]
    bbox: Optional[List[float]]
    center: Optional[List[float]]
    area: Optional[float]
    confidence: float
    state: str
    lost_frames: int
    source: str
    reid_score: Optional[float]

    def __post_init__(self) -> None:
        if self.state not in VALID_STATES:
            raise ValueError(f"Invalid target_state.state={self.state!r}.")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"Invalid target_state.source={self.source!r}.")
        if self.bbox is not None and len(self.bbox) != 4:
            raise ValueError("target_state.bbox must be [x1, y1, x2, y2] or null.")
        if self.center is not None and len(self.center) != 2:
            raise ValueError("target_state.center must be [cx, cy] or null.")

    def to_dict(self) -> dict:
        return asdict(self)
