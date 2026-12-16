"""Stage 2C Block E3: Active Re-Observation Pareto Curve, Selective Prediction & Latency/VRAM Benchmark."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.counterfactuals import generate_counterfactual_pair  # noqa: E402
from visphys.env.sensor_adapter import SensorNoiseConfig, _apply_depth_noise  # noqa: E402
from visphys.eval.metrics import evaluate_vpost_predictions  # noqa: E402
from visphys.models.visphys_net import VisPhysNet  # noqa: E402
from visphys.perception.featurizer import featurize_interaction_sequence  # noqa: E402
from visphys.types import DIAGNOSTIC_CLASSES, Observation  # noqa: E402

DATA_DIR = ROOT / "data_cache" / "stage2b"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
SEEDS = (42, 137, 2026)
PTYPES = (
    "P1_endstop_vs_jam",
    "P2_grasp_vs_nudge",
    "P3_target_vs_wrong_part",
    "P4_stable_vs_slip",
    "P5_support_vs_rim_jam",
    "P6_occluded_active_vs_unidentifiable",
)


def _s5_noise() -> SensorNoiseConfig:
    return SensorNoiseConfig(
        depth_quad_sigma=0.004,
        hole_prob=0.03,
        edge_drop_prob=0.15,
        extrinsic_pos_jitter_m=0.008,
        extrinsic_rot_jitter_rad=0.015,
    )


def _e3_worker(args: tuple[str, int, str, int]) -> list[dict[str, Any]]:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ptype, pair_idx, split, seed = args
    rng = np.random.default_rng(seed)
    ncfg = _s5_noise() if split == "S5_sensor" else None
    eps = generate_counterfactual_pair(ptype, pair_idx, split, rng, noise_cfg=ncfg, include_unidentifiable=False)
    rows = []
    for ep in eps:
        f_ext = featurize_interaction_sequence(ep.obs_seq, n_pts=128, include_wrist=False)

        # Static wait control: independent static ext_cam depth noise draw (no viewpoint change)
        o_end = ep.obs_seq[-1]
        wait_dep = _apply_depth_noise(o_end.depth_ext, SensorNoiseConfig(depth_quad_sigma=0.003, hole_prob=0.01), rng)
        o_wait = Observation(
            rgb_ext=o_end.rgb_ext,
            depth_ext=wait_dep,
            rgb_wrist=o_end.rgb_wrist,
            depth_wrist=o_end.depth_wrist,
            cal_ext=o_end.cal_ext,
            cal_wrist=o_end.cal_wrist,
            robot_encoder=o_end.robot_encoder,
            commanded_action=o_end.commanded_action,
            skill_token=o_end.skill_token,
            controller_status=o_end.controller_status,
            encoder_tracking_err_m=o_end.encoder_tracking_err_m,
            task_spec=o_end.task_spec,
        )
        f_wait = featurize_interaction_sequence([ep.obs_seq[0], ep.obs_seq[1], o_wait], n_pts=128, include_wrist=False)

        # Active wrist view: include wrist_cam + optional active extra wrist observation
        seq_act = [ep.obs_seq[0], ep.obs_seq[1], ep.extra_wrist_obs] if ep.extra_wrist_obs is not None else ep.obs_seq
        f_act = featurize_interaction_sequence(seq_act, n_pts=128, include_wrist=True)

        rows.append({
            "ext_patches": f_ext["patches_seq"],
            "ext_meta": f_ext["meta_seq"],
            "ext_edges": f_ext["edges_seq"],
            "ext_node_disp": f_ext["node_disp"],
            "wait_patches": f_wait["patches_seq"],
            "wait_meta": f_wait["meta_seq"],
            "wait_edges": f_wait["edges_seq"],
            "wait_node_disp": f_wait["node_disp"],
            "act_patches": f_act["patches_seq"],
            "act_meta": f_act["meta_seq"],
            "act_edges": f_act["edges_seq"],
            "act_node_disp": f_act["node_disp"],
            "proprio": f_ext["proprio"],
            "skill_id": np.int64(f_ext["skill_id"]),
            "y_diag": np.int64(DIAGNOSTIC_CLASSES.index(ep.gt.diagnostic_label)),
            "pair_id": ep.gt.pair_id or "",
            "pair_type": ep.gt.metadata.get("pair_type", ""),
            "min_vis_ext": np.float32(min(f_ext["meta_seq"][-1, 0, 6], f_ext["meta_seq"][-1, 1, 6])),
        })
    return rows


def _build_e3_split(split: str, pairs_per_type: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tasks = [(pt, i, split, int(rng.integers(0, 2**31 - 1))) for pt in PTYPES for i in range(pairs_per_type)]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for pair_rows in ex.map(_e3_worker, tasks):
            rows.extend(pair_rows)
    return {
        k: np.stack([r[k] for r in rows]) if isinstance(rows[0][k], np.ndarray) else np.array([r[k] for r in rows])
        for k in rows[0]
    }


@torch.no_grad()
def _infer_mode(
    model: VisPhysNet,
    d: dict[str, Any],
    prefix: str,
    temp: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(d["y_diag"])
    probs_all, suff_all = [], []
    p_t = torch.from_numpy(d[f"{prefix}patches"]).to(device)
    m_t = torch.from_numpy(d[f"{prefix}meta"]).to(device)
    e_t = torch.from_numpy(d[f"{prefix}edges"]).to(device)
    nd_t = torch.from_numpy(d[f"{prefix}node_disp"]).to(device)
    pr_t = torch.from_numpy(d["proprio"]).to(device)
    sk_t = torch.from_numpy(d["skill_id"]).to(device)
    for i in range(0, n, 64):
        out = model.forward_vpost(p_t[i:i + 64], m_t[i:i + 64], e_t[i:i + 64], nd_t[i:i + 64], pr_t[i:i + 64], sk_t[i:i + 64])
        probs_all.append(F.softmax(out["diag"] / temp, dim=-1).cpu().numpy())
        suff_all.append(torch.sigmoid(out["sufficiency"]).cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(suff_all, axis=0)


def _entropy_norm(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0)
    return (-np.sum(p * np.log(p), axis=1) / np.log(probs.shape[1])).astype(np.float32)


def _apply_budget_mask(score: np.ndarray, budget: float) -> np.ndarray:
    n = len(score)
    k = int(round(budget * n))
    mask = np.zeros(n, dtype=bool)
    if k > 0:
        idx = np.argsort(-score)[:k]
        mask[idx] = True
    return mask


def _agg(list_of_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for k in list_of_dicts[0]:
        vals = [float(x[k]) for x in list_of_dicts if x[k] is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2C E3] Device={device}", flush=True)

    # Load 3 checkpoints
    ckpts = []
    for s in SEEDS:
        ck = torch.load(CKPT_DIR / f"visphys_seed{s}.pt", map_location=device, weights_only=False)
        m = VisPhysNet(dim=128).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        ckpts.append({"seed": s, "model": m, "temp_vpost": float(ck["temp_vpost"])})

    # Generate E3-A test sets (S2_geom=120, S5_sensor=96)
    splits_e3 = {
        "S2_geom": _build_e3_split("S2_geom", pairs_per_type=10, seed=5505),
        "S5_sensor": _build_e3_split("S5_sensor", pairs_per_type=8, seed=7707),
    }
    print(f"[Stage 2C E3] Generated E3 episodes (S2={len(splits_e3['S2_geom']['y_diag'])}, S5={len(splits_e3['S5_sensor']['y_diag'])}) in {time.perf_counter() - t0:.1f}s", flush=True)

    budgets = (0.15, 0.25, 0.35, 0.50, 0.70, 1.00)
    op_budget = 0.35
    e3a_results: dict[str, Any] = {}

    for sp, d in splits_e3.items():
        y = d["y_diag"]
        pids = d["pair_id"].tolist()
        min_vis = d["min_vis_ext"]
        rng_rand = np.random.default_rng(42)

        pareto_vp: dict[str, Any] = {}
        pareto_ent: dict[str, Any] = {}
        pareto_vis: dict[str, Any] = {}
        pareto_rand: dict[str, Any] = {}
        policies_at_op: dict[str, list[dict[str, Any]]] = {
            "No_Reobs": [],
            "SameView_WaitControl": [],
            "Random_Reobs_BudgetMatched": [],
            "Visibility_Threshold": [],
            "Entropy_Trigger": [],
            "VisPhys_ActiveView_Ours": [],
            "Always_Reobs": [],
        }

        per_seed_inf = []
        for c in ckpts:
            p_ext, suff_ext = _infer_mode(c["model"], d, "ext_", c["temp_vpost"], device)
            p_wait, _ = _infer_mode(c["model"], d, "wait_", c["temp_vpost"], device)
            p_act, suff_act = _infer_mode(c["model"], d, "act_", c["temp_vpost"], device)
            ent_ext = _entropy_norm(p_ext)
            u_vp = 0.5 * (1.0 - suff_ext) + 0.5 * ent_ext
            u_vis = 1.0 - min_vis
            per_seed_inf.append((p_ext, suff_ext, p_wait, p_act, suff_act, ent_ext, u_vp, u_vis))

        for b in budgets:
            b_str = f"{b:.2f}"
            vp_l, ent_l, vis_l, rnd_l = [], [], [], []
            for p_ext, suff_ext, p_wait, p_act, suff_act, ent_ext, u_vp, u_vis in per_seed_inf:
                m_vp = _apply_budget_mask(u_vp, b)
                m_ent = _apply_budget_mask(ent_ext, b)
                m_vis = _apply_budget_mask(u_vis, b)

                vp_l.append(evaluate_vpost_predictions(
                    np.where(m_vp[:, None], p_act, p_ext), y, pids, np.where(m_vp, suff_act, suff_ext),
                ))
                ent_l.append(evaluate_vpost_predictions(
                    np.where(m_ent[:, None], p_act, p_ext), y, pids, np.where(m_ent, suff_act, suff_ext),
                ))
                vis_l.append(evaluate_vpost_predictions(
                    np.where(m_vis[:, None], p_act, p_ext), y, pids, np.where(m_vis, suff_act, suff_ext),
                ))

                # Budget-matched random average (20 draws)
                r_sub = []
                n = len(y)
                k = int(round(b * n))
                for _ in range(20):
                    mr = np.zeros(n, dtype=bool)
                    if k > 0:
                        mr[rng_rand.choice(n, size=k, replace=False)] = True
                    r_sub.append(evaluate_vpost_predictions(
                        np.where(mr[:, None], p_act, p_ext), y, pids, np.where(mr, suff_act, suff_ext),
                    ))
                rnd_l.append(_agg(r_sub))

            pareto_vp[b_str] = _agg(vp_l)
            pareto_ent[b_str] = _agg(ent_l)
            pareto_vis[b_str] = _agg(vis_l)
            pareto_rand[b_str] = _agg(rnd_l)

        # Named policy table at op_budget = 0.35
        for p_ext, suff_ext, p_wait, p_act, suff_act, ent_ext, u_vp, u_vis in per_seed_inf:
            policies_at_op["No_Reobs"].append(evaluate_vpost_predictions(p_ext, y, pids, suff_ext))
            m_op = _apply_budget_mask(u_vp, op_budget)
            policies_at_op["SameView_WaitControl"].append(evaluate_vpost_predictions(
                np.where(m_op[:, None], p_wait, p_ext), y, pids, suff_ext,
            ))
            policies_at_op["VisPhys_ActiveView_Ours"].append(evaluate_vpost_predictions(
                np.where(m_op[:, None], p_act, p_ext), y, pids, np.where(m_op, suff_act, suff_ext),
            ))
            m_ent = _apply_budget_mask(ent_ext, op_budget)
            policies_at_op["Entropy_Trigger"].append(evaluate_vpost_predictions(
                np.where(m_ent[:, None], p_act, p_ext), y, pids, np.where(m_ent, suff_act, suff_ext),
            ))
            m_vis = _apply_budget_mask(u_vis, op_budget)
            policies_at_op["Visibility_Threshold"].append(evaluate_vpost_predictions(
                np.where(m_vis[:, None], p_act, p_ext), y, pids, np.where(m_vis, suff_act, suff_ext),
            ))
            policies_at_op["Always_Reobs"].append(evaluate_vpost_predictions(p_act, y, pids, suff_act))

        op_table = {k: _agg(v) for k, v in policies_at_op.items() if v}
        op_table["Random_Reobs_BudgetMatched"] = pareto_rand[f"{op_budget:.2f}"]
        e3a_results[sp] = {
            "op_budget": op_budget,
            "policies_at_op_budget": op_table,
            "pareto_curves": {
                "VisPhys_ActiveView_Ours": pareto_vp,
                "Entropy_Trigger": pareto_ent,
                "Visibility_Threshold": pareto_vis,
                "Random_Reobs_BudgetMatched": pareto_rand,
            },
        }

    # E3-B: Selective Prediction on Unidentifiable C_unident_jam (from cached stage2b e1_vpost)
    e3b_results: dict[str, Any] = {}
    for sp in ("S2_geom", "S5_sensor"):
        d = np.load(DATA_DIR / f"e1_vpost_{sp}.npz", allow_pickle=False)
        unident_gt = (~d["identifiable"]).astype(np.int64)
        p_t = torch.from_numpy(d["patches"]).to(device)
        m_t = torch.from_numpy(d["meta"]).to(device)
        e_t = torch.from_numpy(d["edges"]).to(device)
        nd_t = torch.from_numpy(d["node_disp"]).to(device)
        pr_t = torch.from_numpy(d["proprio"]).to(device)
        sk_t = torch.from_numpy(d["skill_id"]).to(device)
        rp_t = torch.from_numpy(d["reobs_patches"]).to(device)
        rm_t = torch.from_numpy(d["reobs_meta"]).to(device)
        re_t = torch.from_numpy(d["reobs_edges"]).to(device)
        rnd_t = torch.from_numpy(d["reobs_node_disp"]).to(device)
        cav_reobs = d["reobs_meta"][:, 2, 5, 7]

        seed_scores_ent, seed_scores_vp_pre, seed_scores_vp_post = [], [], []
        for c in ckpts:
            with torch.no_grad():
                o1 = c["model"].forward_vpost(p_t, m_t, e_t, nd_t, pr_t, sk_t)
                o2 = c["model"].forward_vpost(rp_t, rm_t, re_t, rnd_t, pr_t, sk_t)
                p1 = F.softmax(o1["diag"] / c["temp_vpost"], dim=-1).cpu().numpy()
                s1 = torch.sigmoid(o1["sufficiency"]).cpu().numpy()
                s2 = torch.sigmoid(o2["sufficiency"]).cpu().numpy()

            sc_ent = _entropy_norm(p1)
            sc_pre = 1.0 - s1
            sc_post = (1.0 - 0.5 * (s1 + s2)) * (1.0 - 0.85 * cav_reobs)
            seed_scores_ent.append({"auroc": roc_auc_score(unident_gt, sc_ent), "auprc": average_precision_score(unident_gt, sc_ent)})
            seed_scores_vp_pre.append({"auroc": roc_auc_score(unident_gt, sc_pre), "auprc": average_precision_score(unident_gt, sc_pre)})
            seed_scores_vp_post.append({"auroc": roc_auc_score(unident_gt, sc_post), "auprc": average_precision_score(unident_gt, sc_post)})

        e3b_results[sp] = {
            "n_total": int(len(unident_gt)),
            "n_unidentifiable": int(unident_gt.sum()),
            "Entropy_Only": _agg(seed_scores_ent),
            "VisPhys_Sufficiency_PreReobs": _agg(seed_scores_vp_pre),
            "VisPhys_Sufficiency_PostActiveView": _agg(seed_scores_vp_post),
        }

    # Latency & VRAM benchmark on RTX 5060
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    m_bench = ckpts[0]["model"]
    sample_p = torch.randn(1, 3, 6, 128, 12, device=device)
    sample_m = torch.randn(1, 3, 6, 10, device=device)
    sample_e = torch.randn(1, 3, 6, 6, 12, device=device)
    sample_nd = torch.randn(1, 6, 8, device=device)
    sample_pr = torch.randn(1, 16, device=device)
    sample_sk = torch.zeros(1, dtype=torch.long, device=device)
    sample_p0 = torch.randn(1, 6, 128, 12, device=device)
    sample_m0 = torch.randn(1, 6, 10, device=device)
    sample_e0 = torch.randn(1, 6, 6, 12, device=device)

    lat_vpost, lat_vpre = [], []
    with torch.no_grad():
        for _ in range(15):
            _ = m_bench.forward_vpost(sample_p, sample_m, sample_e, sample_nd, sample_pr, sample_sk)
            _ = m_bench.forward_vpre_all_chains(sample_p0, sample_m0, sample_e0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(100):
            ts = time.perf_counter()
            _ = m_bench.forward_vpost(sample_p, sample_m, sample_e, sample_nd, sample_pr, sample_sk)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_vpost.append((time.perf_counter() - ts) * 1000.0)

            ts = time.perf_counter()
            _ = m_bench.forward_vpre_all_chains(sample_p0, sample_m0, sample_e0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_vpre.append((time.perf_counter() - ts) * 1000.0)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 2) if device.type == "cuda" else 0.0
    out = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "e3a_active_view": e3a_results,
        "e3b_unidentifiable_detection": e3b_results,
        "runtime_profile": {
            "vpost_latency_ms_p50": round(float(np.percentile(lat_vpost, 50)), 3),
            "vpost_latency_ms_p95": round(float(np.percentile(lat_vpost, 95)), 3),
            "vpre_latency_ms_p50": round(float(np.percentile(lat_vpre, 50)), 3),
            "vpre_latency_ms_p95": round(float(np.percentile(lat_vpre, 95)), 3),
            "peak_vram_mb": peak_vram_mb,
        },
    }
    (RES_DIR / "stage2c_e3_active.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Stage 2C E3] Saved results/stage2c_e3_active.json in {out['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
