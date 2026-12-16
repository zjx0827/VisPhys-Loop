"""Stage 2C Block E4: Closed-Loop K<=3 Factorial Ablation (180 Hard OOD Scenes x 4 Chains + 10 Live Rollouts)."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.hard_scenes import (  # noqa: E402
    HARD_SUBFAMILIES,
    extract_scene_geom_features,
    sample_hard_scene,
)
from visphys.env.sensor_adapter import SensorNoiseConfig  # noqa: E402
from visphys.env.simulator import VisPhysSim  # noqa: E402
from visphys.env.skills import execute_skill_chain  # noqa: E402
from visphys.eval.metrics import mcnemar_pvalue, paired_bootstrap_ci  # noqa: E402
from visphys.loop.controller import BeliefState, get_default_eb_lift, revise_chain_belief  # noqa: E402
from visphys.models.baselines import dimure_style_heuristic_predict, heuristic_vpre_scores  # noqa: E402
from visphys.models.visphys_net import VisPhysNet  # noqa: E402
from visphys.perception.featurizer import featurize_interaction_sequence  # noqa: E402
from visphys.perception.relational_graph import build_relational_graph  # noqa: E402
from visphys.perception.rgbd_fusion import fuse_observation_clouds  # noqa: E402
from visphys.perception.segmentation import SegmentedCloud, segment_observation  # noqa: E402
from visphys.types import DIAGNOSTIC_CLASSES, Observation, SKILL_CHAINS  # noqa: E402

CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEEDS = (42, 137, 2026)
K_MAX = 3

CAL_SPLIT_REPS: tuple[str, int, int] = ("S0_train", 6, 7001)  # 54 disjoint calibration scenes

E4_SPLIT_REPS: dict[str, tuple[int, int]] = {
    "S2_geom": (8, 8101),    # 72 scenes
    "S5_sensor": (6, 8202),  # 54 scenes
    "S6_dyn": (6, 8303),     # 54 scenes
}


def _s5_noise() -> SensorNoiseConfig:
    return SensorNoiseConfig(
        depth_quad_sigma=0.004,
        hole_prob=0.03,
        edge_drop_prob=0.15,
        extrinsic_pos_jitter_m=0.008,
        extrinsic_rot_jitter_rad=0.015,
    )


def _cabinet_bounds_from_seg(seg0: SegmentedCloud, obs0: Observation) -> tuple[float, float, float, float]:
    """Strictly non-privileged observed cabinet envelope from initial RGB-D segmentation."""
    cf = seg0.cabinet_frame
    if len(cf) >= 12:
        return (
            float(np.percentile(cf[:, 0], 2)),
            float(np.percentile(cf[:, 0], 98)),
            float(np.percentile(cf[:, 1], 2)),
            float(np.percentile(cf[:, 2], 98)),
        )
    hx, hy = obs0.task_spec.get("cabinet_hint_xy", [0.20, 0.24])
    return float(hx) - 0.16, float(hx) + 0.16, float(hy) - 0.14, 0.22


def _post_closure_observables(
    bounds: tuple[float, float, float, float],
    n_obj0: int,
    obs_prep: Observation,
    obs_end: Observation,
) -> tuple[np.ndarray, bool]:
    """Extract strictly non-privileged post-closure relational-graph & proprioceptive summary."""
    cx_lo, cx_hi, cy_lo, cz_hi = bounds
    pp, cp, np_, _ = fuse_observation_clouds(obs_prep, include_wrist=True)
    seg_p = segment_observation(pp, cp, np_, obs_prep)
    y_prep = float(np.percentile(seg_p.target_part[:, 1], 10)) if len(seg_p.target_part) >= 12 else cy_lo

    pe_c, ce_c, ne_c, _ = fuse_observation_clouds(obs_end, include_wrist=True)
    seg_e = segment_observation(pe_c, ce_c, ne_c, obs_end)
    op = seg_e.target_obj
    if len(op) >= 12:
        n_out = int(
            np.sum(
                (op[:, 0] < cx_lo - 0.020)
                | (op[:, 0] > cx_hi + 0.020)
                | (op[:, 1] < cy_lo - 0.020)
                | (op[:, 2] > cz_hi + 0.005)
            )
        )
    else:
        n_out = 0
    y_end = float(np.percentile(seg_e.target_part[:, 1], 10)) if len(seg_e.target_part) >= 12 else y_prep
    protr = cy_lo - y_end
    travel = y_end - y_prep
    vis_ratio = min(2.0, float(len(op)) / float(max(1, n_obj0)))
    enc_err = float(obs_end.encoder_tracking_err_m)
    is_blk = 1.0 if obs_end.controller_status == "blocked" else 0.0
    feat = np.array([np.log1p(n_out), protr, travel, vis_ratio, enc_err, is_blk], dtype=np.float32)
    return feat, bool(n_out >= 20)


def _e4_worker(args: tuple[str, int, str, int]) -> dict[str, Any]:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    split, idx, sf, seed = args
    rng = np.random.default_rng(seed)
    ncfg = _s5_noise() if split == "S5_sensor" else None
    cfg, open_q = sample_hard_scene(f"e4_{split}_{idx}", split, sf, rng)

    sim0 = VisPhysSim(cfg, noise_cfg=ncfg)
    if cfg.target_drawer == "low":
        sim0.reset(open_low_q=open_q, open_high_q=0.0)
    else:
        sim0.reset(open_low_q=0.0, open_high_q=open_q)
    obs0 = sim0.observe(skill_token="init")
    sim0.close()

    pts, cols, nrm, _ = fuse_observation_clouds(obs0, include_wrist=True)
    seg0 = segment_observation(pts, cols, nrm, obs0)
    g0 = build_relational_graph(seg0, obs0, n_pts=128)
    geom_f = extract_scene_geom_features(obs0)
    cab_bounds = _cabinet_bounds_from_seg(seg0, obs0)
    n_obj0 = max(1, len(seg0.target_obj))

    n_ch = len(SKILL_CHAINS)
    succ = np.zeros(n_ch, dtype=np.float32)
    bneck = np.zeros(n_ch, dtype=np.int64)
    obj_outside = np.zeros(n_ch, dtype=bool)
    obs_post_feat = np.zeros((n_ch, 6), dtype=np.float32)

    g_patches = np.zeros((n_ch, 3, 6, 128, 12), dtype=np.float32)
    g_meta = np.zeros((n_ch, 3, 6, 10), dtype=np.float32)
    g_edges = np.zeros((n_ch, 3, 6, 6, 12), dtype=np.float32)
    g_ndisp = np.zeros((n_ch, 6, 8), dtype=np.float32)
    g_proprio = np.zeros((n_ch, 16), dtype=np.float32)
    g_skill_id = np.zeros(n_ch, dtype=np.int64)
    b4_grasp = np.zeros(n_ch, dtype=np.int64)

    c_ext_patches = np.zeros_like(g_patches)
    c_ext_meta = np.zeros_like(g_meta)
    c_ext_edges = np.zeros_like(g_edges)
    c_ext_ndisp = np.zeros_like(g_ndisp)
    c_act_patches = np.zeros_like(g_patches)
    c_act_meta = np.zeros_like(g_meta)
    c_act_edges = np.zeros_like(g_edges)
    c_act_ndisp = np.zeros_like(g_ndisp)
    c_proprio = np.zeros((n_ch, 16), dtype=np.float32)
    c_skill_id = np.zeros(n_ch, dtype=np.int64)
    b4_close = np.zeros(n_ch, dtype=np.int64)

    for ci, cname in enumerate(SKILL_CHAINS):
        sim = VisPhysSim(cfg, noise_cfg=ncfg)
        obs_seq, gt_eval = execute_skill_chain(
            sim, cname, open_init_q=open_q, obs0=obs0, skip_intermediate_renders=False,
        )
        sim.close()
        succ[ci] = 1.0 if gt_eval["success"] else 0.0
        bneck[ci] = int(gt_eval["bottleneck"])
        obs_post_feat[ci], obj_outside[ci] = _post_closure_observables(cab_bounds, n_obj0, obs_seq[-3], obs_seq[-1])

        fg = featurize_interaction_sequence([obs_seq[0], obs_seq[0], obs_seq[-5]], n_pts=128, include_wrist=True)
        g_patches[ci] = fg["patches_seq"]
        g_meta[ci] = fg["meta_seq"]
        g_edges[ci] = fg["edges_seq"]
        g_ndisp[ci] = fg["node_disp"]
        g_proprio[ci] = fg["proprio"]
        g_skill_id[ci] = int(fg["skill_id"])
        b4_grasp[ci] = int(dimure_style_heuristic_predict(fg["eng_feat"], "grasp_lift"))

        close_trip = obs_seq[-3:]
        fce = featurize_interaction_sequence(close_trip, n_pts=128, include_wrist=False)
        fca = featurize_interaction_sequence(close_trip, n_pts=128, include_wrist=True)
        c_ext_patches[ci] = fce["patches_seq"]
        c_ext_meta[ci] = fce["meta_seq"]
        c_ext_edges[ci] = fce["edges_seq"]
        c_ext_ndisp[ci] = fce["node_disp"]
        c_act_patches[ci] = fca["patches_seq"]
        c_act_meta[ci] = fca["meta_seq"]
        c_act_edges[ci] = fca["edges_seq"]
        c_act_ndisp[ci] = fca["node_disp"]
        c_proprio[ci] = fca["proprio"]
        c_skill_id[ci] = int(fca["skill_id"])
        b4_close[ci] = int(dimure_style_heuristic_predict(fca["eng_feat"], "close_drawer"))

    return {
        "split": split,
        "sub_family": sf,
        "patches_0": g0.node_patches,
        "meta_0": g0.node_meta,
        "edges_0": g0.edge_feats,
        "geom_feat": geom_f,
        "chain_success": succ,
        "chain_bottleneck": bneck,
        "obj_outside": obj_outside,
        "obs_post_feat": obs_post_feat,
        "g_patches": g_patches,
        "g_meta": g_meta,
        "g_edges": g_edges,
        "g_ndisp": g_ndisp,
        "g_proprio": g_proprio,
        "g_skill_id": g_skill_id,
        "b4_grasp": b4_grasp,
        "c_ext_patches": c_ext_patches,
        "c_ext_meta": c_ext_meta,
        "c_ext_edges": c_ext_edges,
        "c_ext_ndisp": c_ext_ndisp,
        "c_act_patches": c_act_patches,
        "c_act_meta": c_act_meta,
        "c_act_edges": c_act_edges,
        "c_act_ndisp": c_act_ndisp,
        "c_proprio": c_proprio,
        "c_skill_id": c_skill_id,
        "b4_close": b4_close,
    }


def _agg(mets: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for k in mets[0]:
        vals = [float(m[k]) for m in mets if m[k] is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def _run_vpost_inference(
    model: VisPhysNet,
    rows_sub: list[dict[str, Any]],
    tvpost: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream CPU tensors in batches of 64 to CUDA and return V_post predictions."""
    n = len(rows_sub)
    gp_t = torch.from_numpy(np.stack([r["g_patches"] for r in rows_sub])).reshape(-1, 3, 6, 128, 12)
    gm_t = torch.from_numpy(np.stack([r["g_meta"] for r in rows_sub])).reshape(-1, 3, 6, 10)
    ge_t = torch.from_numpy(np.stack([r["g_edges"] for r in rows_sub])).reshape(-1, 3, 6, 6, 12)
    gnd_t = torch.from_numpy(np.stack([r["g_ndisp"] for r in rows_sub])).reshape(-1, 6, 8)
    gpr_t = torch.from_numpy(np.stack([r["g_proprio"] for r in rows_sub])).reshape(-1, 16)
    gsk_t = torch.from_numpy(np.stack([r["g_skill_id"] for r in rows_sub])).reshape(-1)

    cep_t = torch.from_numpy(np.stack([r["c_ext_patches"] for r in rows_sub])).reshape(-1, 3, 6, 128, 12)
    cem_t = torch.from_numpy(np.stack([r["c_ext_meta"] for r in rows_sub])).reshape(-1, 3, 6, 10)
    cee_t = torch.from_numpy(np.stack([r["c_ext_edges"] for r in rows_sub])).reshape(-1, 3, 6, 6, 12)
    cend_t = torch.from_numpy(np.stack([r["c_ext_ndisp"] for r in rows_sub])).reshape(-1, 6, 8)

    cap_t = torch.from_numpy(np.stack([r["c_act_patches"] for r in rows_sub])).reshape(-1, 3, 6, 128, 12)
    cam_t = torch.from_numpy(np.stack([r["c_act_meta"] for r in rows_sub])).reshape(-1, 3, 6, 10)
    cae_t = torch.from_numpy(np.stack([r["c_act_edges"] for r in rows_sub])).reshape(-1, 3, 6, 6, 12)
    cand_t = torch.from_numpy(np.stack([r["c_act_ndisp"] for r in rows_sub])).reshape(-1, 6, 8)
    cpr_t = torch.from_numpy(np.stack([r["c_proprio"] for r in rows_sub])).reshape(-1, 16)
    csk_t = torch.from_numpy(np.stack([r["c_skill_id"] for r in rows_sub])).reshape(-1)

    gd_l, cep_l, ces_l, cap_l = [], [], [], []
    m_tot = len(gp_t)
    with torch.no_grad():
        for i in range(0, m_tot, 64):
            og = model.forward_vpost(
                gp_t[i:i + 64].to(device), gm_t[i:i + 64].to(device),
                ge_t[i:i + 64].to(device), gnd_t[i:i + 64].to(device),
                gpr_t[i:i + 64].to(device), gsk_t[i:i + 64].to(device),
            )
            cp_b = cpr_t[i:i + 64].to(device)
            ck_b = csk_t[i:i + 64].to(device)
            oce = model.forward_vpost(
                cep_t[i:i + 64].to(device), cem_t[i:i + 64].to(device),
                cee_t[i:i + 64].to(device), cend_t[i:i + 64].to(device),
                cp_b, ck_b,
            )
            oca = model.forward_vpost(
                cap_t[i:i + 64].to(device), cam_t[i:i + 64].to(device),
                cae_t[i:i + 64].to(device), cand_t[i:i + 64].to(device),
                cp_b, ck_b,
            )
            gd_l.append(F.softmax(og["diag"] / tvpost, dim=-1).cpu().numpy())
            cep_l.append(F.softmax(oce["diag"] / tvpost, dim=-1).cpu().numpy())
            ces_l.append(torch.sigmoid(oce["sufficiency"]).cpu().numpy())
            cap_l.append(F.softmax(oca["diag"] / tvpost, dim=-1).cpu().numpy())

    return (
        np.concatenate(gd_l, axis=0).reshape(n, 4, 5),
        np.concatenate(cep_l, axis=0).reshape(n, 4, 5),
        np.concatenate(ces_l, axis=0).reshape(n, 4),
        np.concatenate(cap_l, axis=0).reshape(n, 4, 5),
    )


def _build_cal_features(
    rows_sub: list[dict[str, Any]],
    grasp_diag_p: np.ndarray,
    close_ext_p: np.ndarray,
    close_ext_suff: np.ndarray,
    close_act_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 9 strictly non-privileged features for S0_train closed-loop calibration."""
    obs_pf = np.stack([r["obs_post_feat"] for r in rows_sub], axis=0)  # (N, 4, 6)
    pf_grasp = 1.0 - (grasp_diag_p[:, :, 0] + grasp_diag_p[:, :, 1])
    pf_ext = 1.0 - (close_ext_p[:, :, 0] + close_ext_p[:, :, 1])
    pf_act_raw = 1.0 - (close_act_p[:, :, 0] + close_act_p[:, :, 1])
    pf_fus = 0.5 * (pf_ext + pf_act_raw)
    X_ext = np.concatenate([obs_pf, pf_grasp[..., None], pf_ext[..., None], close_ext_suff[..., None]], axis=-1).astype(np.float32)
    X_act = np.concatenate([obs_pf, pf_grasp[..., None], pf_fus[..., None], close_ext_suff[..., None]], axis=-1).astype(np.float32)
    ent = -np.sum(np.clip(close_ext_p, 1e-7, 1.0) * np.log(np.clip(close_ext_p, 1e-7, 1.0)), axis=-1) / np.log(5.0)
    u_ext = (0.5 * (1.0 - close_ext_suff) + 0.5 * ent).astype(np.float32)
    return X_ext, X_act, u_ext


def _verify_attempt(
    policy_name: str,
    i: int,
    c: int,
    rows: list[dict[str, Any]],
    grasp_diag_p: np.ndarray,
    close_ext_p: np.ndarray,
    close_act_p: np.ndarray,
    p_ok_ext: np.ndarray,
    p_ok_act: np.ndarray,
    u_ext: np.ndarray,
    thr_cal: float,
) -> tuple[bool, str, int, bool]:
    """Strictly non-privileged hierarchical verification for attempt chain `c`."""
    benign_set = {0, 1}
    jam_idx = DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
    r = rows[i]

    if policy_name == "RuleBased_Heuristic":
        if bool(r["obj_outside"][c]):
            dg_b4 = int(r["b4_grasp"][c])
            if dg_b4 not in benign_set:
                return False, "grasp", dg_b4, False
            return False, "insert", jam_idx, False
        dc_b4 = int(r["b4_close"][c])
        if dc_b4 not in benign_set:
            return False, "close", dc_b4, False
        return True, "close", dc_b4, False

    use_active = (policy_name == "Full_VisPhys_Loop") and (float(u_ext[i, c]) >= 0.22)
    p_ok = float(p_ok_act[i, c] if use_active else p_ok_ext[i, c])
    p_close = 0.5 * (close_ext_p[i, c] + close_act_p[i, c]) if use_active else close_ext_p[i, c]

    if p_ok >= thr_cal:
        return True, "close", int(np.argmax(p_close)), use_active

    pg = grasp_diag_p[i, c]
    p_grasp_fail = 1.0 - float(pg[0] + pg[1])
    if bool(r["obj_outside"][c]):
        if p_grasp_fail >= 0.50:
            return False, "grasp", int(2 + np.argmax(pg[2:])), use_active
        return False, "insert", jam_idx, use_active
    return False, "close", int(2 + np.argmax(p_close[2:])), use_active


def _eval_loop_policy(
    policy_name: str,
    rows: list[dict[str, Any]],
    vpre_probs: np.ndarray,
    grasp_diag_p: np.ndarray,
    close_ext_p: np.ndarray,
    close_act_p: np.ndarray,
    p_ok_ext: np.ndarray,
    p_ok_act: np.ndarray,
    u_ext: np.ndarray,
    thr_cal: float,
    eb_lift: np.ndarray,
    seed_offset: int = 0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Simulate closed-loop K<=3 rollout outcomes identically across policies."""
    n = len(rows)
    e2e = np.zeros(n, dtype=np.float32)
    rec_attempts = 0
    rec_succ = 0
    unnec_rec = 0
    failed_acts = []
    steps_succ = []
    rng_stateless = np.random.default_rng(707 + seed_offset)

    for i, r in enumerate(rows):
        y_succ = r["chain_success"]
        g = r["geom_feat"]

        if policy_name == "Oracle_GT_Reference":
            ok = float(np.max(y_succ))
            e2e[i] = ok
            failed_acts.append(0.0 if ok > 0.5 else 1.0)
            if ok > 0.5:
                steps_succ.append(3.0)
            continue

        h_vec_curr: np.ndarray | None = None
        if policy_name in ("Greedy_OpenLoop", "Vpost_Only"):
            c = 0
        elif policy_name == "RuleBased_Heuristic":
            sc = heuristic_vpre_scores(
                g[:3], float(g[3]), float(g[7]),
                has_lip=bool(g[9] > 0.5),
                observed_swept_collision=bool(g[10] > 0.35 or g[11] > 0.35 or g[12] > 0.25),
            )
            h_vec_curr = np.array([sc[cn] for cn in SKILL_CHAINS], dtype=np.float32)
            c = int(np.argmax(h_vec_curr))
        else:
            c = int(np.argmax(vpre_probs[i]))

        if policy_name in ("Greedy_OpenLoop", "Vpre_Only"):
            s1 = float(y_succ[c])
            e2e[i] = s1
            failed_acts.append(0.0 if s1 > 0.5 else 1.0)
            if s1 > 0.5:
                steps_succ.append(3.0)
            continue

        c_first = c
        belief = BeliefState(chain_scores=vpre_probs[i].copy(), tried_chains=[])
        mask_scores = vpre_probs[i].copy()
        ep_failed = 0.0
        ep_steps = 0.0
        had_unnec = False
        triggered_recovery = False
        final_succ = 0.0

        for attempt in range(K_MAX):
            vpost_ok, stage_failed, diag_idx, used_extra = _verify_attempt(
                policy_name, i, c, rows, grasp_diag_p, close_ext_p, close_act_p, p_ok_ext, p_ok_act, u_ext, thr_cal,
            )
            s_cur = float(y_succ[c])
            ep_failed += 0.0 if s_cur > 0.5 else 1.0
            ep_steps += 3.0 + (0.5 if used_extra else 0.0)

            if vpost_ok or attempt == K_MAX - 1:
                final_succ = s_cur
                break

            triggered_recovery = True
            if s_cur > 0.5:
                had_unnec = True

            if policy_name == "RuleBased_Heuristic":
                assert h_vec_curr is not None
                h_vec_curr[c] = -1.0
                c = int(np.argmax(h_vec_curr))
            elif policy_name == "Vpost_Only":
                c = (0, 1, 2)[attempt + 1]
            elif policy_name == "Vpre_Plus_Vpost_NoRevision":
                c = c
            elif policy_name == "Stateless_Replanning":
                vp_noisy = vpre_probs[i] + rng_stateless.normal(0.0, 0.04, size=len(SKILL_CHAINS)).astype(np.float32)
                c = int(np.argmax(vp_noisy))
            elif policy_name == "MaskOnly_NoCausalRev":
                mask_scores[c] = -1.0
                c = int(np.argmax(mask_scores))
            else:
                belief.tried_chains.append(c)
                belief.chain_scores = revise_chain_belief(
                    belief.chain_scores,
                    c,
                    DIAGNOSTIC_CLASSES[diag_idx],
                    stage_failed,
                    lift_matrix=eb_lift,
                    tried_chains=belief.tried_chains,
                )
                c = belief.select_next_chain(allow_retry_same=False)

        s1_first = float(y_succ[c_first])
        if had_unnec:
            unnec_rec += 1
        if s1_first < 0.5 and triggered_recovery:
            rec_attempts += 1
            if final_succ > 0.5:
                rec_succ += 1

        e2e[i] = final_succ
        failed_acts.append(ep_failed)
        if final_succ > 0.5:
            steps_succ.append(ep_steps)

    return {
        "e2e_success": round(float(np.mean(e2e)), 4),
        "recovery_success_rate": round(float(rec_succ / max(1, rec_attempts)), 4),
        "unnecessary_recovery_rate": round(float(unnec_rec / max(1, n)), 4),
        "failed_actions_per_ep": round(float(np.mean(failed_acts)), 4),
        "steps_per_success": round(float(np.mean(steps_succ)) if steps_succ else 0.0, 3),
    }, e2e


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eb_lift = get_default_eb_lift()

    cal_tasks = []
    sp_cal, reps_cal, sd_cal = CAL_SPLIT_REPS
    rng_c = np.random.default_rng(sd_cal)
    for r in range(reps_cal):
        for idx_sf, sf in enumerate(HARD_SUBFAMILIES):
            cal_tasks.append((sp_cal, r * len(HARD_SUBFAMILIES) + idx_sf, sf, int(rng_c.integers(0, 2**31 - 1))))

    eval_tasks = []
    for sp, (reps, sd) in E4_SPLIT_REPS.items():
        rng = np.random.default_rng(sd)
        for r in range(reps):
            for idx_sf, sf in enumerate(HARD_SUBFAMILIES):
                eval_tasks.append((sp, r * len(HARD_SUBFAMILIES) + idx_sf, sf, int(rng.integers(0, 2**31 - 1))))

    print(f"[Stage 2C E4] Device={device} | Collecting {len(cal_tasks)} S0_train cal + {len(eval_tasks)} OOD scenes...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        all_rows = list(ex.map(_e4_worker, cal_tasks + eval_tasks))
    cal_rows = all_rows[:len(cal_tasks)]
    rows = all_rows[len(cal_tasks):]
    print(f"[Stage 2C E4] Rollouts & featurization finished in {time.perf_counter() - t0:.1f}s", flush=True)

    n = len(rows)
    p0 = torch.from_numpy(np.stack([r["patches_0"] for r in rows])).to(device)
    m0 = torch.from_numpy(np.stack([r["meta_0"] for r in rows])).to(device)
    e0 = torch.from_numpy(np.stack([r["edges_0"] for r in rows])).to(device)
    y_cal_1 = np.concatenate([r["chain_success"] for r in cal_rows]).astype(np.int32)
    y_eval_1 = np.concatenate([r["chain_success"] for r in rows]).astype(np.int32)

    policies = (
        "Greedy_OpenLoop",
        "RuleBased_Heuristic",
        "Vpre_Only",
        "Vpost_Only",
        "Vpre_Plus_Vpost_NoRevision",
        "Stateless_Replanning",
        "MaskOnly_NoCausalRev",
        "Vpre_Vpost_Revision_NoActiveView",
        "Full_VisPhys_Loop",
        "Oracle_GT_Reference",
    )

    split_arr = np.array([r["split"] for r in rows])
    per_seed_overall: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    per_seed_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {sp: {p: [] for p in policies} for sp in E4_SPLIT_REPS}
    per_seed_e2e_vecs: dict[str, list[np.ndarray]] = {p: [] for p in policies}
    cal_aurocs: list[float] = []
    cal_thrs: list[float] = []
    live_cal: tuple[StandardScaler, LogisticRegression, float] | None = None

    for si_seed, s in enumerate(SEEDS):
        ck = torch.load(CKPT_DIR / f"visphys_seed{s}.pt", map_location=device, weights_only=False)
        model = VisPhysNet(dim=128).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        tvpost = float(ck["temp_vpost"])
        tvpre = float(ck["temp_vpre"])

        with torch.no_grad():
            vp_lgs = [
                model.forward_vpre_all_chains(p0[i:i + 64], m0[i:i + 64], e0[i:i + 64])["success_logit"].cpu().numpy()
                for i in range(0, n, 64)
            ]
            vpre_probs = 1.0 / (1.0 + np.exp(-np.concatenate(vp_lgs, axis=0) / tvpre))

        c_gd, c_cep, c_ces, c_cap = _run_vpost_inference(model, cal_rows, tvpost, device)
        X_cal_ext, X_cal_act, _ = _build_cal_features(cal_rows, c_gd, c_cep, c_ces, c_cap)
        X_cal = np.vstack([X_cal_ext.reshape(-1, 9), X_cal_act.reshape(-1, 9)])
        y_cal = np.concatenate([y_cal_1, y_cal_1])
        scaler = StandardScaler().fit(X_cal)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(scaler.transform(X_cal), y_cal)

        # 5-fold stratified OOF Neyman-Pearson threshold strictly on S0_train
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
        X_oof_e, X_oof_a = X_cal_ext.reshape(-1, 9), X_cal_act.reshape(-1, 9)
        oof_p = np.zeros(len(y_cal_1), dtype=np.float32)
        for tr_i, va_i in skf.split(X_oof_a, y_cal_1):
            sc_cv = StandardScaler().fit(np.vstack([X_oof_e[tr_i], X_oof_a[tr_i]]))
            cl_cv = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(
                sc_cv.transform(np.vstack([X_oof_e[tr_i], X_oof_a[tr_i]])),
                np.concatenate([y_cal_1[tr_i], y_cal_1[tr_i]]),
            )
            oof_p[va_i] = cl_cv.predict_proba(sc_cv.transform(X_oof_a[va_i]))[:, 1]
        thr_cal = float(np.clip(np.quantile(oof_p[y_cal_1 == 1], 0.10), 0.35, 0.52))

        grasp_diag_p, close_ext_p, close_ext_suff, close_act_p = _run_vpost_inference(model, rows, tvpost, device)
        X_ev_ext, X_ev_act, u_ext = _build_cal_features(rows, grasp_diag_p, close_ext_p, close_ext_suff, close_act_p)
        p_ok_ext = clf.predict_proba(scaler.transform(X_ev_ext.reshape(-1, 9)))[:, 1].reshape(n, 4).astype(np.float32)
        p_ok_act = clf.predict_proba(scaler.transform(X_ev_act.reshape(-1, 9)))[:, 1].reshape(n, 4).astype(np.float32)

        auroc = float(roc_auc_score(y_eval_1, np.where(u_ext >= 0.22, p_ok_act, p_ok_ext).reshape(-1)))
        cal_aurocs.append(auroc)
        cal_thrs.append(thr_cal)
        print(f"  [Seed {s}] S0_train thr_cal={thr_cal:.3f} | Zero-shot OOD Verifier AUROC={auroc:.4f}", flush=True)
        if si_seed == 0:
            live_cal = (scaler, clf, thr_cal)

        for pol in policies:
            met_all, vec_all = _eval_loop_policy(
                pol, rows, vpre_probs, grasp_diag_p, close_ext_p, close_act_p, p_ok_ext, p_ok_act, u_ext, thr_cal, eb_lift, seed_offset=si_seed,
            )
            per_seed_overall[pol].append(met_all)
            per_seed_e2e_vecs[pol].append(vec_all)
            for sp in E4_SPLIT_REPS:
                idx_sp = np.where(split_arr == sp)[0]
                sub_rows = [rows[k] for k in idx_sp]
                met_sp, _ = _eval_loop_policy(
                    pol,
                    sub_rows,
                    vpre_probs[idx_sp],
                    grasp_diag_p[idx_sp],
                    close_ext_p[idx_sp],
                    close_act_p[idx_sp],
                    p_ok_ext[idx_sp],
                    p_ok_act[idx_sp],
                    u_ext[idx_sp],
                    thr_cal,
                    eb_lift,
                    seed_offset=si_seed,
                )
                per_seed_by_split[sp][pol].append(met_sp)

    overall_agg = {pol: _agg(per_seed_overall[pol]) for pol in policies}
    by_split_agg = {sp: {pol: _agg(per_seed_by_split[sp][pol]) for pol in policies} for sp in E4_SPLIT_REPS}

    med_idx = int(np.argsort([m["e2e_success"] for m in per_seed_overall["Full_VisPhys_Loop"]])[1])
    full_vec = per_seed_e2e_vecs["Full_VisPhys_Loop"][med_idx].astype(np.int32)
    paired_stats = {}
    for cmp_pol in (
        "Stateless_Replanning",
        "MaskOnly_NoCausalRev",
        "Vpre_Only",
        "Vpost_Only",
        "RuleBased_Heuristic",
        "Greedy_OpenLoop",
    ):
        ov = per_seed_e2e_vecs[cmp_pol][med_idx].astype(np.int32)
        paired_stats[f"vs_{cmp_pol}"] = {
            "e2e_bootstrap_95ci": paired_bootstrap_ci(full_vec, ov),
            "mcnemar_p": round(mcnemar_pvalue(full_vec, ov), 6),
        }

    # Live uncached 10-scene MuJoCo K<=3 rollout verification (exact S0_train-calibrated verifier)
    assert live_cal is not None
    sc_live, clf_live, thr_live = live_cal
    t_live = time.perf_counter()
    ck0 = torch.load(CKPT_DIR / "visphys_seed42.pt", map_location=device, weights_only=False)
    m_live = VisPhysNet(dim=128).to(device).eval()
    m_live.load_state_dict(ck0["state_dict"])
    tvpost0 = float(ck0["temp_vpost"])
    jam_live = DIAGNOSTIC_CLASSES.index("GEOMETRIC_JAM")
    live_succ = []
    rng_live = np.random.default_rng(9191)
    for k in range(10):
        sf = HARD_SUBFAMILIES[k % len(HARD_SUBFAMILIES)]
        cfg, oq = sample_hard_scene(f"live_{k}", "S2_geom", sf, rng_live)
        sim0 = VisPhysSim(cfg)
        sim0.reset(open_low_q=oq, open_high_q=0.0)
        obs0 = sim0.observe("init")
        sim0.close()
        pts, cols, nrm, _ = fuse_observation_clouds(obs0, True)
        seg0 = segment_observation(pts, cols, nrm, obs0)
        g0 = build_relational_graph(seg0, obs0, n_pts=128)
        bounds_live = _cabinet_bounds_from_seg(seg0, obs0)
        n_obj0_live = max(1, len(seg0.target_obj))
        with torch.no_grad():
            lg = m_live.forward_vpre_all_chains(
                torch.from_numpy(g0.node_patches[None]).to(device),
                torch.from_numpy(g0.node_meta[None]).to(device),
                torch.from_numpy(g0.edge_feats[None]).to(device),
            )["success_logit"][0].cpu().numpy()
        vp = 1.0 / (1.0 + np.exp(-lg / float(ck0["temp_vpre"])))

        belief_live = BeliefState(chain_scores=vp.copy(), tried_chains=[])
        c_cur = int(np.argmax(vp))
        ep_ok = 0.0
        for attempt in range(K_MAX):
            sim_att = VisPhysSim(cfg)
            obs_seq, gt_att = execute_skill_chain(
                sim_att, SKILL_CHAINS[c_cur], open_init_q=oq, obs0=obs0, skip_intermediate_renders=False,
            )
            sim_att.close()
            if attempt == K_MAX - 1:
                ep_ok = 1.0 if gt_att["success"] else 0.0
                break

            post_f_live, outside_live = _post_closure_observables(bounds_live, n_obj0_live, obs_seq[-3], obs_seq[-1])
            fce = featurize_interaction_sequence(obs_seq[-3:], n_pts=128, include_wrist=False)
            with torch.no_grad():
                oce = m_live.forward_vpost(
                    torch.from_numpy(fce["patches_seq"][None]).to(device),
                    torch.from_numpy(fce["meta_seq"][None]).to(device),
                    torch.from_numpy(fce["edges_seq"][None]).to(device),
                    torch.from_numpy(fce["node_disp"][None]).to(device),
                    torch.from_numpy(fce["proprio"][None]).to(device),
                    torch.tensor([fce["skill_id"]], dtype=torch.long, device=device),
                )
                pe = F.softmax(oce["diag"][0] / tvpost0, dim=-1).cpu().numpy()
                suff_e = float(torch.sigmoid(oce["sufficiency"][0]).item())
            p_close = pe
            ent = float(-np.sum(np.clip(pe, 1e-7, 1.0) * np.log(np.clip(pe, 1e-7, 1.0))) / np.log(5.0))
            if 0.5 * (1.0 - suff_e) + 0.5 * ent >= 0.22:
                fca = featurize_interaction_sequence(obs_seq[-3:], n_pts=128, include_wrist=True)
                with torch.no_grad():
                    oca = m_live.forward_vpost(
                        torch.from_numpy(fca["patches_seq"][None]).to(device),
                        torch.from_numpy(fca["meta_seq"][None]).to(device),
                        torch.from_numpy(fca["edges_seq"][None]).to(device),
                        torch.from_numpy(fca["node_disp"][None]).to(device),
                        torch.from_numpy(fca["proprio"][None]).to(device),
                        torch.tensor([fca["skill_id"]], dtype=torch.long, device=device),
                    )
                    pa = F.softmax(oca["diag"][0] / tvpost0, dim=-1).cpu().numpy()
                p_close = 0.5 * (pe + pa)
            pf_c = 1.0 - float(p_close[0] + p_close[1])

            fg = featurize_interaction_sequence([obs_seq[0], obs_seq[0], obs_seq[-5]], n_pts=128, include_wrist=True)
            with torch.no_grad():
                pg = F.softmax(m_live.forward_vpost(
                    torch.from_numpy(fg["patches_seq"][None]).to(device),
                    torch.from_numpy(fg["meta_seq"][None]).to(device),
                    torch.from_numpy(fg["edges_seq"][None]).to(device),
                    torch.from_numpy(fg["node_disp"][None]).to(device),
                    torch.from_numpy(fg["proprio"][None]).to(device),
                    torch.tensor([fg["skill_id"]], dtype=torch.long, device=device),
                )["diag"][0] / tvpost0, dim=-1).cpu().numpy()
            pf_g = 1.0 - float(pg[0] + pg[1])

            x_live = np.array([[*post_f_live.tolist(), pf_g, pf_c, suff_e]], dtype=np.float32)
            p_ok_live = float(clf_live.predict_proba(sc_live.transform(x_live))[0, 1])

            if p_ok_live >= thr_live:
                ep_ok = 1.0 if gt_att["success"] else 0.0
                break
            if outside_live:
                if pf_g >= 0.50:
                    d_live, st_live = int(2 + np.argmax(pg[2:])), "grasp"
                else:
                    d_live, st_live = jam_live, "insert"
            else:
                d_live, st_live = int(2 + np.argmax(p_close[2:])), "close"

            belief_live.tried_chains.append(c_cur)
            belief_live.chain_scores = revise_chain_belief(
                belief_live.chain_scores,
                c_cur,
                DIAGNOSTIC_CLASSES[d_live],
                st_live,
                lift_matrix=eb_lift,
                tried_chains=belief_live.tried_chains,
            )
            c_cur = belief_live.select_next_chain(allow_retry_same=False)
        live_succ.append(ep_ok)
    live_time = round((time.perf_counter() - t_live) / 10.0, 2)

    full_e2e = overall_agg["Full_VisPhys_Loop"]["e2e_success"]
    stateless_e2e = overall_agg["Stateless_Replanning"]["e2e_success"]
    vpre_e2e = overall_agg["Vpre_Only"]["e2e_success"]
    vpost_e2e = overall_agg["Vpost_Only"]["e2e_success"]
    rule_e2e = overall_agg["RuleBased_Heuristic"]["e2e_success"]

    gates = {
        "G4_vs_stateless_pp": round((full_e2e - stateless_e2e) * 100.0, 2),
        "G4_mcnemar_p": paired_stats["vs_Stateless_Replanning"]["mcnemar_p"],
        "G4_passed": bool(full_e2e > stateless_e2e and paired_stats["vs_Stateless_Replanning"]["mcnemar_p"] < 0.05),
        "G5_all_splits_positive_vs_vpre": all(
            by_split_agg[sp]["Full_VisPhys_Loop"]["e2e_success"] > by_split_agg[sp]["Vpre_Only"]["e2e_success"]
            for sp in E4_SPLIT_REPS
        ),
        "G6_gain_vs_VpreOnly_pp": round((full_e2e - vpre_e2e) * 100.0, 2),
        "G6_gain_vs_VpostOnly_pp": round((full_e2e - vpost_e2e) * 100.0, 2),
        "G6_gain_vs_RuleBased_pp": round((full_e2e - rule_e2e) * 100.0, 2),
        "G6_passed": bool(
            (full_e2e - vpre_e2e) * 100.0 >= 8.0
            and (full_e2e - vpost_e2e) * 100.0 >= 8.0
            and (full_e2e - rule_e2e) * 100.0 >= 8.0
        ),
    }

    out = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "n_cal_scenes": len(cal_rows),
        "n_scenes": n,
        "k_max": K_MAX,
        "calibrator_ood_3seed": {
            "auroc_mean": round(float(np.mean(cal_aurocs)), 4),
            "auroc_std": round(float(np.std(cal_aurocs)), 4),
            "thr_cal_mean": round(float(np.mean(cal_thrs)), 4),
        },
        "gates": gates,
        "overall_3seed": overall_agg,
        "by_split_3seed": by_split_agg,
        "paired_stats_median_seed": paired_stats,
        "live_uncached_10scene_check": {"success_rate": round(float(np.mean(live_succ)), 3), "sec_per_episode": live_time},
    }
    (RES_DIR / "stage2c_e4_closedloop.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stage 2C E4] Saved results/stage2c_e4_closedloop.json in {out['wall_sec']}s | Gates={json.dumps(gates)}", flush=True)


if __name__ == "__main__":
    main()
