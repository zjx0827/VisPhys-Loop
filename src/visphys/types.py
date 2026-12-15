"""Strict non-privileged Observation contract and isolated OfflineGroundTruth types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

DIAGNOSTIC_CLASSES = (
    "VALID_PROGRESS",
    "BENIGN_CONTACT_PROGRESS",
    "EMPTY_GRASP_OR_SLIP",
    "WRONG_PART_ACTUATION",
    "GEOMETRIC_JAM",
)

EVENT_CLASSES = (
    "grasp_attached",
    "slip_or_drop",
    "part_actuated",
    "wrong_part_actuated",
    "clean_place",
    "no_effect",
)

RELATION_CLASSES = ("improved", "unchanged", "degraded")
TERMINATION_CLASSES = ("nominal_motion", "benign_expected_stop", "geometric_jam")
SUFFICIENCY_CLASSES = ("SUFFICIENT", "INSUFFICIENT_EVIDENCE")

SKILL_CHAINS = (
    "Direct-Grasp-Place",
    "Topple-and-Regrasp",
    "In-Hand-Reorient",
    "Clearance-Detour",
)


@dataclass
class CameraCalibration:
    """Calibrated intrinsics and robot-base extrinsics (FK-derived for wrist)."""

    fovy_deg: float
    width: int
    height: int
    pos: np.ndarray  # (3,)
    rot: np.ndarray  # (3, 3)


@dataclass
class Observation:
    """Strictly non-privileged online sensor payload.

    Simulator GT poses, object dimensions, joint ranges, segmentation IDs,
    and contact forces MUST NEVER appear in this structure.
    """

    rgb_ext: np.ndarray  # (H, W, 3) uint8
    depth_ext: np.ndarray  # (H, W) float32 metric meters
    rgb_wrist: np.ndarray  # (H, W, 3) uint8
    depth_wrist: np.ndarray  # (H, W) float32 metric meters
    cal_ext: CameraCalibration
    cal_wrist: CameraCalibration
    robot_encoder: np.ndarray  # (7,) [x, y, z, rx, ry, rz, finger_width]
    commanded_action: np.ndarray  # (7,) target encoder pose
    skill_token: str
    controller_status: str  # 'reached' or 'blocked' from encoder tracking error ONLY
    encoder_tracking_err_m: float
    task_spec: dict[str, Any] = field(default_factory=dict)


@dataclass
class OfflineGroundTruth:
    """Strictly offline evaluation & Oracle-only state. Never exposed to online modules."""

    scene_id: str
    split: str
    geometry_family: str
    pair_id: str | None
    diagnostic_label: str
    event_label: str
    relation_label: str
    termination_label: str
    sufficiency_label: str
    true_bottle_pos: np.ndarray | None = None
    true_drawer_q: dict[str, float] = field(default_factory=dict)
    true_success: bool = False
    identifiable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StructuredPrediction:
    """Structured V_post prediction Z_t = (E_t, R_t, T_t, O_t) + diagnostic class."""

    diagnostic_probs: np.ndarray  # (5,)
    event_probs: np.ndarray  # (6,)
    relation_probs: np.ndarray  # (3,)
    termination_probs: np.ndarray  # (3,)
    sufficiency_prob: float  # P(SUFFICIENT)
    pred_diagnostic: str
    abstain: bool
    confidence: float
