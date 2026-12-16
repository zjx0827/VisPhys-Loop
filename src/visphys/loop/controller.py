"""Strictly non-privileged belief state and Empirical Bayes causal chain revision controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from visphys.types import SKILL_CHAINS

STAGE_TO_IDX: dict[str, int] = {"grasp": 0, "insert": 1, "close": 2}

# Exact Laplace-smoothed (alpha=2.0) empirical Bayes lift ratios P(c2|c1 fail at stage) / P(c2)
# fit strictly on Stage 2B S0_train (N=540); kept as fallback when cache is absent.
_DEFAULT_S0_TRAIN_LIFT = np.array(
    [
        [
            [0.0, 1.109873, 0.25, 0.883803],
            [0.0, 0.251607, 0.516432, 1.223435],
            [0.0, 1.43426, 0.995935, 0.678003],
        ],
        [
            [0.544464, 0.0, 0.708861, 0.314138],
            [0.441072, 0.0, 0.599515, 1.301928],
            [1.46519, 0.0, 0.862981, 0.994312],
        ],
        [
            [1.0, 1.0, 0.0, 1.0],
            [0.389228, 0.569797, 0.0, 1.068515],
            [1.202412, 1.226235, 0.0, 0.870449],
        ],
        [
            [0.631103, 0.142857, 1.107143, 0.0],
            [0.588072, 1.122223, 0.748756, 0.0],
            [1.001716, 0.978841, 1.161017, 0.0],
        ],
    ],
    dtype=np.float32,
)

_CACHED_EB_LIFT: np.ndarray | None = None


@dataclass
class BeliefState:
    """Persistent closed-loop belief over skill chains during an episode."""

    chain_scores: np.ndarray  # (4,)
    tried_chains: list[int] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    def select_next_chain(self, allow_retry_same: bool = False) -> int:
        scores = self.chain_scores.copy()
        if not allow_retry_same:
            for cid in self.tried_chains:
                scores[cid] = -1.0
        return int(np.argmax(scores))


def extract_loop_state_features() -> tuple[str, ...]:
    """Documented chain indices: 0=Direct, 1=Topple, 2=In-Hand, 3=Clearance-Detour."""
    return SKILL_CHAINS


def fit_empirical_bayes_lift(
    chain_success: np.ndarray,
    chain_bottleneck: np.ndarray,
    alpha: float = 2.0,
) -> np.ndarray:
    """Compute Laplace-smoothed Empirical Bayes lift tensor Lambda[c1, stage, c2]."""
    n_ch = int(chain_success.shape[1])
    prior = np.maximum(chain_success.mean(axis=0), 1e-4)
    lift = np.ones((n_ch, 3, n_ch), dtype=np.float32)
    for c1 in range(n_ch):
        for st in range(3):
            mask = (chain_success[:, c1] < 0.5) & (chain_bottleneck[:, c1] == st)
            cnt = int(np.sum(mask))
            if cnt >= 5:
                p_cond = (chain_success[mask].sum(axis=0) + alpha * prior) / (cnt + alpha)
                lift[c1, st] = (p_cond / prior).astype(np.float32)
            lift[c1, st, c1] = 0.0
    return lift


def get_default_eb_lift() -> np.ndarray:
    """Load Empirical Bayes lift fitted strictly on Stage 2B S0_train (cached)."""
    global _CACHED_EB_LIFT
    if _CACHED_EB_LIFT is not None:
        return _CACHED_EB_LIFT
    root = Path(__file__).resolve().parents[3]
    cache_path = root / "data_cache" / "stage2b" / "e2_vpre_S0_train.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        _CACHED_EB_LIFT = fit_empirical_bayes_lift(d["chain_success"], d["chain_bottleneck"], alpha=2.0)
    else:
        _CACHED_EB_LIFT = _DEFAULT_S0_TRAIN_LIFT.copy()
    return _CACHED_EB_LIFT


def revise_chain_belief(
    chain_scores: np.ndarray,
    tried_chain: int,
    diag_class: str,
    stage_failed: str,
    lift_matrix: np.ndarray | None = None,
    tried_chains: list[int] | None = None,
    beta: float = 0.75,
) -> np.ndarray:
    """Update pre-execution feasibility beliefs via tempered Empirical Bayes (chain, stage) lift.

    Strictly non-privileged: operates solely on V_pre probabilities, V_post prediction,
    and current execution skill stage (`grasp`, `insert`, or `close`).
    """
    _ = diag_class  # retained in signature for causal audit telemetry & callers
    updated = np.clip(chain_scores.astype(np.float32).copy(), 1e-4, 1.0)
    lift = get_default_eb_lift() if lift_matrix is None else lift_matrix
    st_idx = STAGE_TO_IDX.get(stage_failed, 2)

    pos = updated > 0
    if tried_chains:
        for cid in tried_chains:
            pos[cid] = False
    pos[tried_chain] = False

    updated[pos] = updated[pos] * (np.maximum(lift[tried_chain, st_idx, pos], 1e-4) ** beta)
    if tried_chains:
        for cid in tried_chains:
            updated[cid] = -1.0
    updated[tried_chain] = -1.0

    if np.any(pos):
        max_v = float(np.max(updated[pos]))
        if max_v > 1.0:
            updated[pos] = np.clip(updated[pos] / max_v, 0.0, 1.0)
    return updated
