"""Strong non-strawman baselines for V_post (E1) and V_pre (E2)."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from visphys.types import DIAGNOSTIC_CLASSES, SKILL_CHAINS


def dimure_style_heuristic_predict(feat: np.ndarray, skill_token: str) -> int:
    """B4 Baseline: DiMuRe-style local geometric verifier (EE-object residual + aperture + support + distractor).

    Uses engineered features indices from `extract_engineered_features`:
      0: obj_disp_med, 5: tpart_disp, 8: dpart_disp, 11: ee_disp, 12: cos_align,
      14: d_grip_obj_1, 17: protr_1, 19: obj_min_z1, 26: aperture_1, 28: is_blocked.
    """
    obj_disp = feat[0]
    tpart_disp = feat[5]
    dpart_disp = feat[8]
    d_grip_obj = feat[14]
    protr_1 = feat[17]
    is_blocked = feat[28] > 0.5

    if "drawer" in skill_token:
        if dpart_disp > max(0.02, tpart_disp * 1.4):
            return DIAGNOSTIC_CLASSES.index("WRONG_PART_ACTUATION")
        if is_blocked:
            # DiMuRe-style checks global flushness threshold; fooled by lip/bezel offsets!
            if abs(protr_1) < 0.025:
                return DIAGNOSTIC_CLASSES.index("BENIGN_CONTACT_PROGRESS")
            return DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
        if tpart_disp > 0.02:
            return DIAGNOSTIC_CLASSES.index("VALID_PROGRESS")
        return DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")

    if "place" in skill_token:
        if is_blocked:
            if feat[19] < 0.045:
                return DIAGNOSTIC_CLASSES.index("BENIGN_CONTACT_PROGRESS")
            return DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
        return DIAGNOSTIC_CLASSES.index("VALID_PROGRESS")

    # grasp / transport
    if d_grip_obj < 0.035 and obj_disp > 0.025 and feat[18] > 0.06:
        return DIAGNOSTIC_CLASSES.index("VALID_PROGRESS")
    return DIAGNOSTIC_CLASSES.index("EMPTY_GRASP_OR_SLIP")


def controller_only_predict(is_blocked: bool, skill_token: str) -> int:
    """B1 Rule: Raw controller status (reached -> valid, blocked -> jam)."""
    if is_blocked:
        return DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
    return DIAGNOSTIC_CLASSES.index("VALID_PROGRESS")


def target_disp_threshold_predict(obj_disp: float, part_disp: float, is_blocked: bool) -> int:
    """B2 Rule: Scalar target displacement threshold."""
    if is_blocked:
        return DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
    if max(obj_disp, part_disp) > 0.025:
        return DIAGNOSTIC_CLASSES.index("VALID_PROGRESS")
    return DIAGNOSTIC_CLASSES.index("EMPTY_GRASP_OR_SLIP")


class TabularVerifierWrapper:
    """B5 (HistGBDT / MLP on engineered 3D features) & Metadata-Only Negative Control."""

    def __init__(self, kind: str = "histgbdt", seed: int = 42) -> None:
        self.kind = kind
        self.scaler = StandardScaler()
        if kind == "histgbdt":
            self.clf = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=seed)
        elif kind == "mlp":
            self.clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=350, random_state=seed)
        else:
            self.clf = LogisticRegression(max_iter=500, random_state=seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        probs = self.clf.predict_proba(Xs)
        # Ensure shape (N, 5) even if a tiny subset lacked a class
        if probs.shape[1] < len(DIAGNOSTIC_CLASSES):
            full = np.zeros((len(X), len(DIAGNOSTIC_CLASSES)), dtype=np.float32)
            for idx, cls_id in enumerate(self.clf.classes_):
                full[:, int(cls_id)] = probs[:, idx]
            return full
        return probs.astype(np.float32)


# ------------------------------------------------------------------
# V_pre Baselines (Track B: E2)
# ------------------------------------------------------------------

def heuristic_vpre_scores(
    obj_ext: np.ndarray,      # (3,) dx, dy, dz from RGB-D
    obj_z_max: float,
    cab_clearance_est: float,
    has_lip: bool,
    observed_swept_collision: bool,
) -> dict[str, float]:
    """Produces probabilities for Height-only, OBB+Clearance, and Observed-Swept-Volume rules."""
    h = obj_z_max
    w_min = float(min(obj_ext[0], obj_ext[1]))
    clr = cab_clearance_est

    # Simple height-only prefers Direct if h < clr - 0.01 else Topple
    if h < clr - 0.015 and not has_lip:
        return {
            "Direct-Grasp-Place": 0.85,
            "Topple-and-Regrasp": 0.65 if w_min < clr - 0.01 else 0.25,
            "In-Hand-Reorient": 0.60 if w_min < clr - 0.01 else 0.25,
            "Clearance-Detour": 0.70 if not observed_swept_collision else 0.35,
        }
    return {
        "Direct-Grasp-Place": 0.15,
        "Topple-and-Regrasp": 0.78 if w_min < clr - 0.01 else 0.20,
        "In-Hand-Reorient": 0.70 if w_min < clr - 0.01 else 0.20,
        "Clearance-Detour": 0.68 if (not observed_swept_collision and h < clr) else 0.30,
    }


def stap_style_chain_product(per_skill_probs: np.ndarray) -> float:
    """STAP-style chain success approximation: product of per-skill probabilities."""
    return float(np.prod(np.clip(per_skill_probs, 1e-4, 1.0)))
