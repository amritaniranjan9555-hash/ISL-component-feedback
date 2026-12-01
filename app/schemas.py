"""Result format between backend and frontend (pydantic v2). Every result is
validated against this schema before it is written or returned."""

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

Status = Literal["experimental", "not_assessable", "not_applicable"]
Decision = Literal["possible_difference", "unclear", "no_difference_detected"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelInfo(Strict):
    name: str
    bundle: str
    scheme: str
    fold: int
    members: List[int]
    status: Literal["experimental"]
    evaluation: str


class VideoInfo(Strict):
    filename: str
    fps_in: float
    frames_in: int
    width_in: int
    height_in: int
    duration_s: float
    converted: bool
    mirrored: bool
    frames_processed: int
    fps_processed: float


class HandQuality(Strict):
    status: Literal["ok", "not_visible_enough", "not_used"]
    coverage: float
    reasons: List[str]


class Quality(Strict):
    pose_coverage: float
    signing_detected: bool
    active_range_s: Optional[List[float]]
    hands: dict  # role -> HandQuality (validated in Result)


class Segment(Strict):
    label: str
    start_s: float
    end_s: float


class SignCheck(Strict):
    status: Literal["consistent", "uncertain_match"]
    probability: float
    message: Optional[str]
    action: Optional[Literal["warn", "gate"]]
    components_hidden: bool = False


class Recognition(Strict):
    top_sign: str
    chosen_sign: str
    status: Literal["agrees", "agrees_unsure", "other_sign"]
    message: str
    ranking: List[str]
    method: str


class HandHeight(Strict):
    """Rule-based measurement (isl/hand_height.py), not the model."""
    hand: Literal["dominant", "nondominant"]
    status: Literal["higher", "ok", "not_measured"]
    peak: Optional[float]
    reference_highest: Optional[float]
    margin: float
    peak_time_s: Optional[float] = None
    reference_time_s: Optional[float] = None
    moment: Optional[str] = None
    message: str
    tip: Optional[str] = None


class SpeedCheck(Strict):
    status: Literal["ok", "too_fast", "too_slow", "unknown"]
    ratio: Optional[float]
    attempt_s: Optional[float]
    reference_s: Optional[float]
    range: Optional[List[float]] = None
    message: Optional[str]
    components_hidden: bool = False


class Component(Strict):
    component: Literal["handshape", "location", "movement", "orientation"]
    hand: Literal["dominant", "nondominant"]
    status: Status
    decision: Optional[Decision]
    probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    peak_time_s: Optional[float]
    reference_time_s: Optional[float] = None
    moment: Optional[str] = None
    message: Optional[str]
    reason: Optional[str]
    checks: Optional[str] = None
    hints: List[str] = []
    hint_types: List[str] = []
    hint_note: Optional[str] = None
    tips: List[str] = []
    reference_description: Optional[str] = None

    @model_validator(mode="after")
    def _consistent(self):
        from isl.hints import ALLOWED_HINT_TYPES
        if self.tips and not self.hints:
            raise ValueError("tips only together with validated hints")
        if self.hints or self.hint_types or self.hint_note:
            if not (self.component == "handshape" and self.status == "experimental"
                    and self.decision == "possible_difference"):
                raise ValueError("hints only on a handshape card flagged as a possible difference")
            if not set(self.hint_types) <= ALLOWED_HINT_TYPES or len(self.hints) != len(self.hint_types):
                raise ValueError("hint type not enabled")
        if self.status == "experimental":
            if self.decision is None or self.probability is None or self.message is None:
                raise ValueError("experimental component needs decision, probability and message")
        else:
            if self.decision is not None or self.probability is not None or self.reason is None:
                raise ValueError("non-experimental component must carry a reason and no model numbers")
        if self.component in ("location", "movement") and self.status == "experimental":
            raise ValueError("location and movement must never be shown (team decision)")
        return self


class Summary(Strict):
    kind: Literal["clear", "flagged", "check_sign", "check_speed"]
    level: Optional[Literal[1, 2, 3]] = None     # 1 recognised, 2 with differences, 3 not this sign
    headline: str
    lines: List[str]


class Reference(Strict):
    available: bool
    url: Optional[str]
    note: str
    handshape: Optional[str] = None


class Result(Strict):
    job_id: str
    sign: str
    created_utc: str
    model: ModelInfo
    video: VideoInfo
    quality: Quality
    segments: List[Segment]
    summary: Optional[Summary] = None
    reference: Optional[Reference] = None
    sign_check: SignCheck
    recognition: Optional[Recognition] = None
    hand_height: List[HandHeight] = []
    speed: Optional[SpeedCheck] = None
    components: List[Component]
    warnings: List[str]
    disclaimer: str
    limitations: List[str]
    artifacts: dict
    comparison: Optional[dict] = None      # measured landmarks + DTW frame map for the visual comparison
    @model_validator(mode="after")
    def _hands(self):
        for role in ("dominant", "nondominant"):
            HandQuality(**self.quality.hands[role])
        if len(self.components) != 8:
            raise ValueError("expected 8 component entries (2 hands x 4 components)")
        return self
