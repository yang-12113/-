from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class DetectionBox:
    bbox_xyxy: List[float]
    score: float
    class_name: str
    class_id: int

@dataclass
class TrackRecord:
    frame_index: int
    track_id: int
    bbox_xyxy: List[float]
    score: float
    identity_id: Optional[int] = None
    source_det_index: Optional[int] = None

@dataclass
class ReIDEvent:
    frame_index: int
    event_type: str
    candidate_track_ids: List[int] = field(default_factory=list)
    reason: str = ""

@dataclass
class TargetState:
    """PC-side target state for downstream follow/safety layers.

    This schema documents the handoff shape only. It does not mean vehicle-side
    bridge or control arbitration has been implemented.
    """

    frame_index: int
    target_locked: bool
    target_identity_id: Optional[int]
    target_track_id: Optional[int]
    target_bbox_xyxy: Optional[List[float]]
    identity_score: Optional[float]
    visibility_state: str
    lost_age: int = 0
    predicted_bbox_xyxy: Optional[List[float]] = None
    prediction_source: Optional[str] = None
    prediction_age: int = 0
    prediction_confidence: Optional[float] = None


@dataclass
class IdentityTrackRecord:
    frame_index: int
    identity_id: int
    track_id: int
    bbox_xyxy: List[float]
    identity_score: float
    visibility_state: str
