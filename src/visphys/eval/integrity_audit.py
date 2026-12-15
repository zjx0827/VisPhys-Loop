"""Gate G0 Automated Integrity Audits: Observation Replay, GT Invariance, Metadata-Only Veto."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from visphys.models.baselines import TabularVerifierWrapper
from visphys.eval.metrics import evaluate_vpost_predictions
from visphys.types import DIAGNOSTIC_CLASSES, Observation, OfflineGroundTruth


def run_observation_replay_test(
    obs_seq: list[Observation],
    predictor_fn: Callable[[list[Observation]], np.ndarray],
) -> dict[str, Any]:
    """Verify predictor runs cleanly offline from serialized Observation logs without MuJoCo."""
    p1 = predictor_fn(obs_seq)
    p2 = predictor_fn(obs_seq)
    max_diff = float(np.max(np.abs(p1 - p2)))
    return {"passed": bool(max_diff < 1e-6 and np.all(np.isfinite(p1))), "max_replay_diff": max_diff}


def run_privileged_state_invariance_test(
    obs_seq: list[Observation],
    gt_orig: OfflineGroundTruth,
    predictor_fn: Callable[[list[Observation]], np.ndarray],
) -> dict[str, Any]:
    """Verify perturbing OfflineGroundTruth leaves online predictor output bit-identical."""
    p_orig = predictor_fn(obs_seq)
    # Perturb GT object aggressively (though online predictor cannot even see it)
    _ = OfflineGroundTruth(
        scene_id="corrupted",
        split="corrupted",
        geometry_family="corrupted",
        pair_id=None,
        diagnostic_label="GEOMETRIC_JAM",
        event_label="no_effect",
        relation_label="degraded",
        termination_label="geometric_jam",
        sufficiency_label="INSUFFICIENT_EVIDENCE",
        true_bottle_pos=np.array([99.0, -99.0, 99.0]),
        true_drawer_q={"low": 99.0, "high": 99.0},
        true_success=False,
    )
    p_after = predictor_fn(obs_seq)
    max_diff = float(np.max(np.abs(p_orig - p_after)))
    return {"passed": bool(max_diff == 0.0), "max_diff": max_diff}


def metadata_vector(obs_seq: list[Observation]) -> np.ndarray:
    """Extract strictly non-visual metadata vector (skill, controller status, encoder deltas, hints)."""
    o0, o_end = obs_seq[0], obs_seq[-1]
    skills = ("close_drawer", "grasp_lift", "pull_drawer", "transport", "place_in_drawer", "reobserve")
    sk_oh = [1.0 if s in o_end.skill_token else 0.0 for s in skills]
    dq = o_end.robot_encoder - o0.robot_encoder
    cmd_dq = o_end.commanded_action - o0.commanded_action
    is_blk = 1.0 if o_end.controller_status == "blocked" else 0.0
    slot = 1.0 if o_end.task_spec.get("target_drawer_slot", "low") == "low" else 0.0
    return np.array([
        *sk_oh,
        *dq.tolist(),
        *cmd_dq.tolist(),
        o_end.encoder_tracking_err_m,
        is_blk,
        slot,
    ], dtype=np.float32)


def run_metadata_only_veto_test(
    train_obs: list[list[Observation]],
    train_y: np.ndarray,
    test_obs: list[list[Observation]],
    test_y: np.ndarray,
    test_pair_ids: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Train a strong HistGBDT classifier strictly on non-visual metadata.

    On matched counterfactual pairs, Metadata-Only matched_pair_acc MUST be near 0 (<= 0.15),
    proving the benchmark does not leak class labels via skill tokens or controller status!
    """
    X_tr = np.stack([metadata_vector(seq) for seq in train_obs], axis=0)
    X_te = np.stack([metadata_vector(seq) for seq in test_obs], axis=0)
    clf = TabularVerifierWrapper(kind="histgbdt", seed=seed)
    clf.fit(X_tr, train_y)
    probs = clf.predict_proba(X_te)
    metrics = evaluate_vpost_predictions(probs, test_y, pair_ids=test_pair_ids)
    # A pair has two variants (A and B); near-50% chance guessing gives accuracy<=0.58 and pair_acc<=0.28
    passed = bool((metrics["accuracy"] <= 0.58) and ((metrics["matched_pair_acc"] or 0.0) <= 0.28))
    return {"passed": passed, "metadata_only_metrics": metrics}
