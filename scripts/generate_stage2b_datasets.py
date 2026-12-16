"""Parallel generator & .npz cache builder for Stage 2B (Track A E1 V_post + Track B E2 V_pre)."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.counterfactuals import generate_counterfactual_pair  # noqa: E402
from visphys.env.hard_scenes import (
    HARD_SUBFAMILIES,
    evaluate_scene_all_chains,
    extract_scene_geom_features,
    sample_hard_scene,
)
from visphys.env.sensor_adapter import SensorNoiseConfig
from visphys.eval.integrity_audit import metadata_vector
from visphys.perception.featurizer import featurize_interaction_sequence
from visphys.perception.relational_graph import build_relational_graph
from visphys.perception.rgbd_fusion import fuse_observation_clouds
from visphys.perception.segmentation import segment_observation
from visphys.types import (
    DIAGNOSTIC_CLASSES,
    EVENT_CLASSES,
    RELATION_CLASSES,
    TERMINATION_CLASSES,
)

OUT_DIR = ROOT / "data_cache" / "stage2b"

# Pairs per type across P1..P6 (each pair = 2 eps; for P6 on non-train splits include_unidentifiable optionally in E3)
E1_SPLIT_PAIRS: dict[str, tuple[int, int]] = {
    "S0_train": (100, 101),  # 100 * 6 * 2 = 1,200
    "S0_val": (20, 202),     # 240
    "S0_test": (20, 303),    # 240
    "S1_inst": (20, 404),    # 240
    "S2_geom": (25, 505),    # 300
    "S3_comp": (15, 606),    # 180
    "S5_sensor": (20, 707),  # 240
    "S6_dyn": (20, 808),     # 240
}

E2_SPLIT_REPS: dict[str, tuple[int, int]] = {
    "S0_train": (60, 1101),  # 60 * 9 = 540 scenes (2,160 chains)
    "S0_val": (8, 1202),     # 72
    "S0_test": (8, 1303),    # 72
    "S1_inst": (8, 1404),    # 72
    "S2_geom": (12, 1505),   # 108
    "S3_comp": (6, 1606),    # 54
    "S5_sensor": (8, 1707),  # 72
    "S6_dyn": (8, 1808),     # 72
}


def _s5_noise() -> SensorNoiseConfig:
    return SensorNoiseConfig(
        depth_quad_sigma=0.004,
        hole_prob=0.03,
        edge_drop_prob=0.15,
        extrinsic_pos_jitter_m=0.008,
        extrinsic_rot_jitter_rad=0.015,
    )


def _e1_worker(args: tuple[str, int, str, int]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ptype, pair_idx, split, seed = args
    rng = np.random.default_rng(seed)
    ncfg = _s5_noise() if split == "S5_sensor" else None
    inc_unident = (ptype == "P6_occluded_active_vs_unidentifiable") and (split != "S0_train")
    eps = generate_counterfactual_pair(
        ptype, pair_idx, split, rng, noise_cfg=ncfg, include_unidentifiable=inc_unident
    )
    rows = []
    for ep in eps:
        f = featurize_interaction_sequence(ep.obs_seq, n_pts=128)
        has_extra = ep.extra_wrist_obs is not None
        if has_extra:
            reobs_seq = [ep.obs_seq[0], ep.obs_seq[1], ep.extra_wrist_obs]
            fr = featurize_interaction_sequence(reobs_seq, n_pts=128)
        else:
            fr = f
        rows.append({
            "patches": f["patches_seq"],
            "meta": f["meta_seq"],
            "edges": f["edges_seq"],
            "node_disp": f["node_disp"],
            "proprio": f["proprio"],
            "skill_id": np.int64(f["skill_id"]),
            "eng": f["eng_feat"],
            "rgbd": f["rgbd_2f"],
            "meta_vec": metadata_vector(ep.obs_seq),
            "reobs_patches": fr["patches_seq"],
            "reobs_meta": fr["meta_seq"],
            "reobs_edges": fr["edges_seq"],
            "reobs_node_disp": fr["node_disp"],
            "reobs_eng": fr["eng_feat"],
            "has_extra_view": has_extra,
            "identifiable": bool(ep.gt.identifiable),
            "y_diag": DIAGNOSTIC_CLASSES.index(ep.gt.diagnostic_label),
            "y_evt": EVENT_CLASSES.index(ep.gt.event_label),
            "y_rel": RELATION_CLASSES.index(ep.gt.relation_label),
            "y_term": TERMINATION_CLASSES.index(ep.gt.termination_label),
            "y_suff": 1.0 if ep.gt.sufficiency_label == "SUFFICIENT" else 0.0,
            "pair_id": ep.gt.pair_id or "",
            "pair_type": ep.gt.metadata.get("pair_type", ""),
            "skill": ep.obs_seq[-1].skill_token,
        })
    return rows


def _pack_obs0_rgbd(obs0) -> np.ndarray:
    chans = []
    for rgb, dep in ((obs0.rgb_ext, obs0.depth_ext), (obs0.rgb_wrist, obs0.depth_wrist)):
        r_s = cv2.resize(rgb, (80, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        d_s = cv2.resize(dep, (80, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 2.0
        chans.append(np.transpose(r_s, (2, 0, 1)))
        chans.append(d_s[None, ...])
    return np.concatenate(chans, axis=0).astype(np.float32)


def _e2_worker(args: tuple[str, int, str, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    split, idx, sf, seed = args
    rng = np.random.default_rng(seed)
    ncfg = _s5_noise() if split == "S5_sensor" else None
    cfg, open_q = sample_hard_scene(f"{split}_e2_{idx}", split, sf, rng)
    obs0, succ, bneck = evaluate_scene_all_chains(cfg, open_q, noise_cfg=ncfg)
    pts, cols, nrm, _ = fuse_observation_clouds(obs0, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs0)
    g0 = build_relational_graph(seg, obs0, n_pts=128)
    geom_f = extract_scene_geom_features(obs0)
    return {
        "patches_0": g0.node_patches,
        "meta_0": g0.node_meta,
        "edges_0": g0.edge_feats,
        "geom_feat": geom_f,
        "rgbd_0": _pack_obs0_rgbd(obs0),
        "chain_success": succ,
        "chain_bottleneck": bneck,
        "sub_family": sf,
        "shape": cfg.object_shape,
        "cab_style": cfg.cabinet_style,
    }


def _generate_e1_split(split: str, pairs_per_type: int, seed: int) -> None:
    path = OUT_DIR / f"e1_vpost_{split}.npz"
    if path.exists():
        print(f"  [Skip] {path.name} already exists", flush=True)
        return
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    ptypes = (
        "P1_endstop_vs_jam",
        "P2_grasp_vs_nudge",
        "P3_target_vs_wrong_part",
        "P4_stable_vs_slip",
        "P5_support_vs_rim_jam",
        "P6_occluded_active_vs_unidentifiable",
    )
    tasks = [(pt, i, split, int(rng.integers(0, 2**31 - 1))) for pt in ptypes for i in range(pairs_per_type)]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for pair_rows in ex.map(_e1_worker, tasks):
            rows.extend(pair_rows)

    arrs = {
        k: np.stack([r[k] for r in rows])
        if isinstance(rows[0][k], np.ndarray)
        else np.array([r[k] for r in rows])
        for k in rows[0]
    }
    arrs["y_diag"] = arrs["y_diag"].astype(np.int64)
    arrs["y_evt"] = arrs["y_evt"].astype(np.int64)
    arrs["y_rel"] = arrs["y_rel"].astype(np.int64)
    arrs["y_term"] = arrs["y_term"].astype(np.int64)
    arrs["y_suff"] = arrs["y_suff"].astype(np.float32)
    arrs["skill_id"] = arrs["skill_id"].astype(np.int64)
    np.savez(path, **arrs)
    print(f"  [E1] {split:10s}: n={len(rows):4d} saved ({path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)


def _generate_e2_split(split: str, reps: int, seed: int) -> None:
    path = OUT_DIR / f"e2_vpre_{split}.npz"
    if path.exists():
        print(f"  [Skip] {path.name} already exists", flush=True)
        return
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    tasks = [
        (split, r * len(HARD_SUBFAMILIES) + s_i, sf, int(rng.integers(0, 2**31 - 1)))
        for r in range(reps)
        for s_i, sf in enumerate(HARD_SUBFAMILIES)
    ]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_e2_worker, tasks))

    arrs = {
        k: np.stack([r[k] for r in rows])
        if isinstance(rows[0][k], np.ndarray)
        else np.array([r[k] for r in rows])
        for k in rows[0]
    }
    np.savez(path, **arrs)
    succ = arrs["chain_success"]
    print(
        f"  [E2] {split:10s}: n={len(rows):4d} scenes ({len(rows)*4} chains), "
        f"chain_means={np.round(succ.mean(0), 2).tolist()} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stage 2B DataGen] Building Track A (E1 V_post) splits...", flush=True)
    for sp, (pairs, seed) in E1_SPLIT_PAIRS.items():
        _generate_e1_split(sp, pairs, seed)

    print("[Stage 2B DataGen] Building Track B (E2 V_pre) splits...", flush=True)
    for sp, (reps, seed) in E2_SPLIT_REPS.items():
        _generate_e2_split(sp, reps, seed)

    print(f"[Stage 2B DataGen] ALL DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
