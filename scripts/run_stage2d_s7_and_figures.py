"""Stage 2D: Zero-Shot External Split S7_ext + 4 CVPR 2026 Publication PDF Figures."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_and_eval_stage2b import (  # noqa: E402
    NonRelationalChainMLP,
    STAPChainProductModel,
    _fit_temp_binary,
    _predict_heuristic_vpre,
    _tune_tau_vpre,
    evaluate_vpre_predictions,
)
from visphys.env.counterfactuals import generate_counterfactual_pair  # noqa: E402
from visphys.env.hard_scenes import (  # noqa: E402
    HARD_SUBFAMILIES,
    evaluate_scene_all_chains,
    extract_scene_geom_features,
    sample_hard_scene,
)
from visphys.env.simulator import VisPhysSim  # noqa: E402
from visphys.eval.integrity_audit import metadata_vector  # noqa: E402
from visphys.eval.metrics import evaluate_vpost_predictions  # noqa: E402
from visphys.models.baselines import (  # noqa: E402
    TabularVerifierWrapper,
    controller_only_predict,
    dimure_style_heuristic_predict,
)
from visphys.models.visphys_net import VisPhysNet  # noqa: E402
from visphys.perception.featurizer import featurize_interaction_sequence  # noqa: E402
from visphys.perception.relational_graph import build_relational_graph  # noqa: E402
from visphys.perception.rgbd_fusion import fuse_observation_clouds  # noqa: E402
from visphys.perception.segmentation import segment_observation  # noqa: E402
from visphys.types import DIAGNOSTIC_CLASSES  # noqa: E402

DATA_DIR = ROOT / "data_cache" / "stage2b"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"

SEEDS = (42, 137, 2026)
PTYPES = (
    "P1_endstop_vs_jam",
    "P2_grasp_vs_nudge",
    "P3_target_vs_wrong_part",
    "P4_stable_vs_slip",
    "P5_support_vs_rim_jam",
    "P6_occluded_active_vs_unidentifiable",
)


def _s7_e1_worker(args: tuple[str, int, int]) -> list[dict[str, Any]]:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ptype, pair_idx, seed = args
    rng = np.random.default_rng(seed)
    eps = generate_counterfactual_pair(ptype, pair_idx, "S7_ext", rng, include_unidentifiable=False)
    rows = []
    for ep in eps:
        f = featurize_interaction_sequence(ep.obs_seq, n_pts=128)
        rows.append({
            "patches": f["patches_seq"],
            "meta": f["meta_seq"],
            "edges": f["edges_seq"],
            "node_disp": f["node_disp"],
            "proprio": f["proprio"],
            "skill_id": np.int64(f["skill_id"]),
            "eng": f["eng_feat"],
            "meta_vec": metadata_vector(ep.obs_seq),
            "y_diag": np.int64(DIAGNOSTIC_CLASSES.index(ep.gt.diagnostic_label)),
            "pair_id": ep.gt.pair_id or "",
            "pair_type": ep.gt.metadata.get("pair_type", ""),
            "skill": ep.obs_seq[-1].skill_token,
        })
    return rows


def _s7_e2_worker(args: tuple[int, str, int]) -> dict[str, Any]:
    import os

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    idx, sf, seed = args
    rng = np.random.default_rng(seed)
    cfg, oq = sample_hard_scene(f"S7_ext_{idx}", "S7_ext", sf, rng)
    obs0, succ, bneck = evaluate_scene_all_chains(cfg, oq)
    pts, cols, nrm, _ = fuse_observation_clouds(obs0, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs0)
    g0 = build_relational_graph(seg, obs0, n_pts=128)
    return {
        "patches_0": g0.node_patches,
        "meta_0": g0.node_meta,
        "edges_0": g0.edge_feats,
        "geom_feat": extract_scene_geom_features(obs0),
        "chain_success": succ,
        "chain_bottleneck": bneck,
        "sub_family": sf,
    }


def _agg(mets: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for k in mets[0]:
        vals = [float(m[k]) for m in mets if m[k] is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def _eval_s7_external(device: torch.device) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng1 = np.random.default_rng(9101)
    t1 = [(pt, i, int(rng1.integers(0, 2**31 - 1))) for pt in PTYPES for i in range(10)]
    e1_rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for pr in ex.map(_s7_e1_worker, t1):
            e1_rows.extend(pr)
    e1_s7 = {k: np.stack([r[k] for r in e1_rows]) if isinstance(e1_rows[0][k], np.ndarray) else np.array([r[k] for r in e1_rows]) for k in e1_rows[0]}

    rng2 = np.random.default_rng(9202)
    t2 = [(r * 9 + i, sf, int(rng2.integers(0, 2**31 - 1))) for r in range(8) for i, sf in enumerate(HARD_SUBFAMILIES)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        e2_rows = list(ex.map(_s7_e2_worker, t2))
    e2_s7 = {k: np.stack([r[k] for r in e2_rows]) if isinstance(e2_rows[0][k], np.ndarray) else np.array([r[k] for r in e2_rows]) for k in e2_rows[0]}
    print(f"[Stage 2D] Generated S7_ext (E1={len(e1_s7['y_diag'])}, E2={len(e2_s7['chain_success'])}) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Fit tabular E1 baselines on S0_train
    e1_tr = np.load(DATA_DIR / "e1_vpost_S0_train.npz", allow_pickle=False)
    y_s7 = e1_s7["y_diag"]
    pids_s7 = e1_s7["pair_id"].tolist()
    sk_s7 = e1_s7["skill"].tolist()
    eng_s7 = e1_s7["eng"]

    b3 = TabularVerifierWrapper("histgbdt", 42)
    b3_cols = [0, 5, 11, 12, 14, 15, 28]
    b3.fit(e1_tr["eng"][:, b3_cols], e1_tr["y_diag"])

    b5g = TabularVerifierWrapper("histgbdt", 42)
    b5g.fit(e1_tr["eng"], e1_tr["y_diag"])

    b5m = TabularVerifierWrapper("mlp", 42)
    b5m.fit(e1_tr["eng"], e1_tr["y_diag"])

    meta_c = TabularVerifierWrapper("histgbdt", 42)
    meta_c.fit(e1_tr["meta_vec"], e1_tr["y_diag"])

    e1_s7_res: dict[str, Any] = {
        "B1_ControllerOnly": evaluate_vpost_predictions(
            np.eye(5, dtype=np.float32)[[controller_only_predict(eng_s7[i, 28] > 0.5, sk_s7[i]) for i in range(len(y_s7))]],
            y_s7, pids_s7,
        ),
        "B3_CoMotionResidual": evaluate_vpost_predictions(b3.predict_proba(eng_s7[:, b3_cols]), y_s7, pids_s7),
        "B4_DiMuReStyle": evaluate_vpost_predictions(
            np.eye(5, dtype=np.float32)[[dimure_style_heuristic_predict(eng_s7[i], sk_s7[i]) for i in range(len(y_s7))]],
            y_s7, pids_s7,
        ),
        "B5_HistGBDT_3DFeat": evaluate_vpost_predictions(b5g.predict_proba(eng_s7), y_s7, pids_s7),
        "B5_MLP_3DFeat": evaluate_vpost_predictions(b5m.predict_proba(eng_s7), y_s7, pids_s7),
        "MetadataOnly_Control": evaluate_vpost_predictions(meta_c.predict_proba(e1_s7["meta_vec"]), y_s7, pids_s7),
        "B11_Oracle": evaluate_vpost_predictions(np.eye(5, dtype=np.float32)[y_s7], y_s7, pids_s7),
    }

    # Fit E2 baselines on S0_train / S0_val
    e2_tr = np.load(DATA_DIR / "e2_vpre_S0_train.npz", allow_pickle=False)
    e2_va = np.load(DATA_DIR / "e2_vpre_S0_val.npz", allow_pickle=False)

    stap = STAPChainProductModel(seed=42)
    stap.fit(e2_tr["geom_feat"], e2_tr["chain_bottleneck"])
    tau_stap = _tune_tau_vpre(stap.predict(e2_va["geom_feat"])[0], e2_va["chain_success"])
    tau_swp = _tune_tau_vpre(_predict_heuristic_vpre(e2_va["geom_feat"], "swept"), e2_va["chain_success"])

    sc = StandardScaler()
    g_tr = sc.fit_transform(e2_tr["geom_feat"]).astype(np.float32)
    g_va = sc.transform(e2_va["geom_feat"]).astype(np.float32)
    g_s7 = sc.transform(e2_s7["geom_feat"]).astype(np.float32)

    def _exp_t(gs: np.ndarray) -> torch.Tensor:
        n = len(gs)
        e4 = np.eye(4, dtype=np.float32)
        return torch.from_numpy(np.stack([np.concatenate([gs, np.broadcast_to(e4[c], (n, 4))], axis=1) for c in range(4)], axis=1)).to(device)

    nr_tr_x, nr_va_x, nr_s7_x = _exp_t(g_tr), _exp_t(g_va), _exp_t(g_s7)
    tr_y_t = torch.from_numpy(e2_tr["chain_success"]).to(device)
    tr_b_t = torch.from_numpy(e2_tr["chain_bottleneck"]).to(device)
    va_y_t = torch.from_numpy(e2_va["chain_success"]).to(device)
    torch.manual_seed(42)
    nr = NonRelationalChainMLP(in_dim=20).to(device)
    opt = torch.optim.AdamW(nr.parameters(), lr=1e-3, weight_decay=3e-4)
    best_l, best_st = 1e9, None
    for ep in range(60):
        nr.train()
        perm = torch.randperm(len(g_tr), device=device)
        for i in range(0, len(g_tr), 16):
            idx = perm[i:i + 16]
            bs = len(idx)
            opt.zero_grad()
            ls, lb = nr(nr_tr_x[idx].reshape(bs * 4, 20))
            ls = ls.reshape(bs, 4)
            ys = tr_y_t[idx]
            diff = ls.unsqueeze(2) - ls.unsqueeze(1)
            pm = ((ys.unsqueeze(2) > 0.5) & (ys.unsqueeze(1) < 0.5)).float()
            loss = F.binary_cross_entropy_with_logits(ls, ys) + 0.30 * F.cross_entropy(lb, tr_b_t[idx].reshape(bs * 4)) + 0.25 * (F.softplus(-diff) * pm).sum() / pm.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
        if (ep + 1) % 3 == 0 or ep == 59:
            nr.eval()
            with torch.no_grad():
                vl = nr(nr_va_x.reshape(-1, 20))[0].reshape(-1, 4)
                loss_v = float(F.binary_cross_entropy_with_logits(vl, va_y_t).item())
                if loss_v < best_l:
                    best_l = loss_v
                    best_st = {k: v.detach().cpu().clone() for k, v in nr.state_dict().items()}
    if best_st is not None:
        nr.load_state_dict(best_st)
    nr.eval()
    with torch.no_grad():
        nr_va_lg = nr(nr_va_x.reshape(-1, 20))[0].reshape(-1, 4).cpu().numpy()
        nr_s7_lg, nr_s7_bn = nr(nr_s7_x.reshape(-1, 20))
        nr_s7_lg = nr_s7_lg.reshape(-1, 4).cpu().numpy()
        nr_s7_bn = nr_s7_bn.argmax(dim=-1).reshape(-1, 4).cpu().numpy()
    t_nr = _fit_temp_binary(nr_va_lg, e2_va["chain_success"])
    tau_nr = _tune_tau_vpre(1.0 / (1.0 + np.exp(-nr_va_lg / t_nr)), e2_va["chain_success"])

    p_swp_s7 = _predict_heuristic_vpre(e2_s7["geom_feat"], "swept")
    p_stap_s7, bn_stap_s7 = stap.predict(e2_s7["geom_feat"])
    p_nr_s7 = 1.0 / (1.0 + np.exp(-nr_s7_lg / t_nr))

    ys2 = e2_s7["chain_success"]
    yb2 = e2_s7["chain_bottleneck"]
    e2_s7_res: dict[str, Any] = {
        "Observed_SweptVolume": evaluate_vpre_predictions(p_swp_s7, ys2, yb2, None, tau_swp)[0],
        "STAP_ChainProduct": evaluate_vpre_predictions(p_stap_s7, ys2, yb2, bn_stap_s7, tau_stap)[0],
        "NonRelational_ChainMLP": evaluate_vpre_predictions(p_nr_s7, ys2, yb2, nr_s7_bn, tau_nr)[0],
        "Oracle_BestChain": evaluate_vpre_predictions(ys2, ys2, yb2, None, 0.5)[0],
    }

    # Zero-shot VisPhysNet 3-seed eval on S7_ext
    p1_t = torch.from_numpy(e1_s7["patches"]).to(device)
    m1_t = torch.from_numpy(e1_s7["meta"]).to(device)
    e1_t = torch.from_numpy(e1_s7["edges"]).to(device)
    nd1_t = torch.from_numpy(e1_s7["node_disp"]).to(device)
    pr1_t = torch.from_numpy(e1_s7["proprio"]).to(device)
    sk1_t = torch.from_numpy(e1_s7["skill_id"]).to(device)

    p2_t = torch.from_numpy(e2_s7["patches_0"]).to(device)
    m2_t = torch.from_numpy(e2_s7["meta_0"]).to(device)
    e2_t = torch.from_numpy(e2_s7["edges_0"]).to(device)

    vp1_seeds, vp2_seeds = [], []
    for s in SEEDS:
        ck = torch.load(CKPT_DIR / f"visphys_seed{s}.pt", map_location=device, weights_only=False)
        model = VisPhysNet(dim=128).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        with torch.no_grad():
            o1 = model.forward_vpost(p1_t, m1_t, e1_t, nd1_t, pr1_t, sk1_t)
            pv1 = F.softmax(o1["diag"] / float(ck["temp_vpost"]), dim=-1).cpu().numpy()
            sf1 = torch.sigmoid(o1["sufficiency"]).cpu().numpy()
            o2 = model.forward_vpre_all_chains(p2_t, m2_t, e2_t)
            lg2 = o2["success_logit"].cpu().numpy()
            pv2 = 1.0 / (1.0 + np.exp(-np.clip(lg2 / float(ck["temp_vpre"]), -30.0, 30.0)))
            bn2 = o2["bottleneck"].argmax(dim=-1).cpu().numpy()
        vp1_seeds.append(evaluate_vpost_predictions(pv1, y_s7, pids_s7, sf1))
        vp2_seeds.append(evaluate_vpre_predictions(pv2, ys2, yb2, bn2, float(ck["tau_vpre"]))[0])

    e1_s7_res["B10_VisPhysNet_Ours_3SeedMean"] = _agg(vp1_seeds)
    e2_s7_res["VisPhysNet_Vpre_Ours_3SeedMean"] = _agg(vp2_seeds)

    out = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "split": "S7_ext",
        "counts": {"e1_episodes": int(len(y_s7)), "e2_scenes": int(len(ys2))},
        "e1_vpost_s7": e1_s7_res,
        "e2_vpre_s7": e2_s7_res,
    }
    (RES_DIR / "stage2d_s7_external.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Stage 2D] Saved results/stage2d_s7_external.json", flush=True)
    return out


# ----------------------------------------------------------------------
# Publication Figures (CVPR 2026)
# ----------------------------------------------------------------------


def _setup_plt() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _make_fig1_qualitative() -> None:
    """Render live MuJoCo counterfactual pairs & hard scenes into fig1_qualitative_scenes.pdf."""
    rng = np.random.default_rng(777)
    p1_a, p1_b = generate_counterfactual_pair("P1_endstop_vs_jam", 0, "S2_geom", rng)
    p2_a, p2_b = generate_counterfactual_pair("P2_grasp_vs_nudge", 0, "S2_geom", rng)
    cfg_h, q_h = sample_hard_scene("fig1_ovh", "S2_geom", "wrist_housing_overhang", rng)
    sim_h = VisPhysSim(cfg_h)
    sim_h.reset(open_low_q=q_h, open_high_q=0.0)
    obs_h = sim_h.observe("init")
    sim_h.close()

    panels = [
        (p1_a.obs_seq[-1].rgb_ext, "P1-A: Expected End-Stop\n(Flush; Expected Contact)"),
        (p1_b.obs_seq[-1].rgb_ext, "P1-B: Mid-Stroke Jam\n(Matched disp.; Geometric Jam)"),
        (p2_a.obs_seq[-1].rgb_ext, "P2-A: Valid Grasp & Lift\n(Co-motion; Valid Progress)"),
        (p2_b.obs_seq[-1].rgb_ext, "P2-B: Empty Nudge\n(No lift; Empty Grasp/Slip)"),
        (obs_h.rgb_ext, "Track B Hard Scene\n(Overhang + lip -> Detour)"),
        (obs_h.rgb_wrist, "Wrist Close-Up RGB\n(Non-privileged active view)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.4))
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title, pad=5, fontweight="semibold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(pad=0.8, h_pad=1.8)
    fig.savefig(FIG_DIR / "fig1_qualitative_scenes.pdf", bbox_inches="tight")
    plt.close(fig)


def _make_fig2_e1(e1: dict[str, Any], s7: dict[str, Any]) -> None:
    splits = ("S0_test", "S1_inst", "S2_geom", "S3_comp", "S5_sensor", "S6_dyn", "S7_ext")
    x_labels = ("S0\nIID", "S1\nInst", "S2\nGeom", "S3\nComp", "S5\nSensor", "S6\nDyn", "S7\nExt")

    def _get(m_name: str, metric: str) -> list[float]:
        vals = []
        for sp in splits:
            src = s7["e1_vpost_s7"] if sp == "S7_ext" else e1["metrics_by_split"][sp]
            vals.append(float(src[m_name][metric]))
        return vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    x = np.arange(len(splits))
    colors = {
        "B10_VisPhysNet_Ours_3SeedMean": ("#0072B2", "VisPhysNet (Ours)"),
        "B5_MLP_3DFeat": ("#E69F00", "B5 MLP (3D Feat)"),
        "B5_HistGBDT_3DFeat": ("#009E73", "B5 HistGBDT (3D)"),
        "B4_DiMuReStyle": ("#CC79A7", "B4 DiMuRe-style"),
        "MetadataOnly_Control": ("#7F7F7F", "Metadata-Only Control"),
    }
    for k, (col, lbl) in colors.items():
        ys = _get(k, "matched_pair_acc")
        lw = 2.4 if "VisPhysNet" in k else 1.5
        mk = "o" if "VisPhysNet" in k else "s"
        ax1.plot(x, ys, marker=mk, linewidth=lw, markersize=5, color=col, label=lbl)
    ax1.axhline(0.28, linestyle="--", color="#7F7F7F", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Matched-Pair Accuracy")
    ax1.set_title("(a) Counterfactual Matched-Pair Accuracy Across OOD Splits")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Panel (b): Per-pair S2_geom breakdown
    pts = ("P1_endstop_vs_jam", "P2_grasp_vs_nudge", "P3_target_vs_wrong_part", "P4_stable_vs_slip", "P5_support_vs_rim_jam", "P6_occluded_active_vs_unidentifiable")
    pt_lbl = ("P1\nStop/Jam", "P2\nGrasp/Nudge", "P3\nPart/Wrong", "P4\nStable/Slip", "P5\nSeat/Rim", "P6\nOccl.")
    bd = e1["per_pair_breakdown_s2_geom"]
    xb = np.arange(len(pts))
    w = 0.20
    bars = [
        ("B10_VisPhysNet_Ours", "#0072B2", "VisPhysNet"),
        ("B5_MLP_3DFeat", "#E69F00", "B5 MLP"),
        ("B7_RGBD2FrameCNN", "#56B4E9", "B7 RGBD-CNN"),
        ("MetadataOnly_Control", "#7F7F7F", "Metadata-Only"),
    ]
    for bi, (mname, col, lbl) in enumerate(bars):
        vals = [float(bd[p][mname]["pair_acc"]) for p in pts]
        ax2.bar(xb + (bi - 1.5) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(pt_lbl)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Matched-Pair Accuracy (S2_geom)")
    ax2.set_title("(b) Per-Pair Breakdown on Unseen Geometry (S2)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig2_e1_vpost_results.pdf", bbox_inches="tight")
    plt.close(fig)


def _make_fig3_e2_e3(e2: dict[str, Any], s7: dict[str, Any], e3: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel (a): E2 V_pre Top-1 Executed Success across key splits
    splits = ("S0_test", "S1_inst", "S2_geom", "S3_comp", "S6_dyn", "S7_ext")
    x_lbl = ("S0", "S1", "S2 (Geom)", "S3", "S6", "S7 (Ext)")
    methods = [
        ("VisPhysNet_Vpre_Ours_3SeedMean", "#0072B2", "VisPhysNet V_pre (Ours)"),
        ("NonRelational_ChainMLP", "#E69F00", "Non-Rel Chain MLP"),
        ("STAP_ChainProduct", "#009E73", "STAP Chain Product"),
        ("Observed_SweptVolume", "#D55E00", "Observed Swept-Vol"),
    ]
    x = np.arange(len(splits))
    w = 0.19
    for mi, (mk, col, lbl) in enumerate(methods):
        vals = []
        for sp in splits:
            src = s7["e2_vpre_s7"] if sp == "S7_ext" else e2["metrics_by_split"][sp]
            vals.append(float(src[mk]["top1_executed_success"]))
        ax1.bar(x + (mi - 1.5) * w, vals, width=w, color=col, label=lbl)
    oracs = [float((s7["e2_vpre_s7"] if sp == "S7_ext" else e2["metrics_by_split"][sp])["Oracle_BestChain"]["top1_executed_success"]) for sp in splits]
    ax1.plot(x, oracs, linestyle="--", marker="^", color="#222222", linewidth=1.2, label="Oracle Best-Chain")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbl)
    ax1.set_ylim(0.0, 0.80)
    ax1.set_ylabel("Top-1 Executed Success")
    ax1.set_title("(a) Track B (E2): Pre-Execution Skill-Chain Selection")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    # Panel (b): E3 Pareto curve on S2_geom
    par = e3["e3a_active_view"]["S2_geom"]["pareto_curves"]
    bs = [0.15, 0.25, 0.35, 0.50, 0.70, 1.00]
    curves = [
        ("VisPhys_ActiveView_Ours", "#0072B2", "o", "VisPhys ActiveView (Ours)"),
        ("Entropy_Trigger", "#E69F00", "s", "Entropy Trigger"),
        ("Random_Reobs_BudgetMatched", "#7F7F7F", "d", "Random Re-Observe"),
    ]
    for ck, col, mk, lbl in curves:
        ys = [float(par[ck][f"{b:.2f}"]["matched_pair_acc"]) for b in bs]
        ax2.plot(bs, ys, marker=mk, color=col, linewidth=2.0 if "VisPhys" in ck else 1.5, label=lbl)
    op_pol = e3["e3a_active_view"]["S2_geom"]["policies_at_op_budget"]
    ax2.scatter([0.0], [op_pol["No_Reobs"]["matched_pair_acc"]], color="#D55E00", s=55, zorder=5, label="No Re-Obs (Ext Only)")
    ax2.scatter([0.35], [op_pol["SameView_WaitControl"]["matched_pair_acc"]], color="#CC79A7", marker="X", s=65, zorder=5, label="Same-View Wait (@0.35)")
    ax2.set_xlabel("Extra Wrist Re-Observation Budget (views / ep)")
    ax2.set_ylabel("Matched-Pair Accuracy (S2_geom)")
    ax2.set_title("(b) E3: Active View Disambiguation Pareto Curve")
    ax2.set_xlim(-0.04, 1.04)
    ax2.set_ylim(0.89, 1.00)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig3_e2_vpre_and_e3_active.pdf", bbox_inches="tight")
    plt.close(fig)


def _make_fig4_e4_e5(e4: dict[str, Any], e5: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): E4 Closed-Loop Factorial Success
    pols = [
        ("Greedy_OpenLoop", "Greedy\nOpen-Loop", "#999999"),
        ("RuleBased_Heuristic", "Rule\nHeuristic", "#D55E00"),
        ("Vpre_Only", "V_pre\nOnly", "#E69F00"),
        ("Vpost_Only", "V_post\nOnly", "#56B4E9"),
        ("Stateless_Replanning", "Stateless\nReplan", "#CC79A7"),
        ("Vpre_Vpost_Revision_NoActiveView", "Loop\n(No Act)", "#009E73"),
        ("Full_VisPhys_Loop", "Full Loop\n(Ours)", "#0072B2"),
        ("Oracle_GT_Reference", "Oracle\nGT", "#222222"),
    ]
    ov = e4["overall_3seed"]
    x = np.arange(len(pols))
    vals = [float(ov[k]["e2e_success"]) for k, _, _ in pols]
    errs = [float(ov[k].get("e2e_success_std", 0.0)) for k, _, _ in pols]
    cols = [c for _, _, c in pols]
    bars = ax1.bar(x, vals, yerr=errs, capsize=3, color=cols, alpha=0.92)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in pols])
    ax1.set_ylim(0.0, 0.78)
    ax1.set_ylabel("End-to-End Task Success (N=180 OOD)")
    ax1.set_title("(a) Track C (E4): Closed-Loop 2x2 Factorial Ablation")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): E5 Component Ablations on E1 & E2
    ab_names = [
        ("VisPhysNet_Full", "Full Model"),
        ("Independent_Encoders", "Indep. Encoders"),
        ("No_Relational_Graph", "No Rel. Graph"),
        ("No_CrossSurface_Patch_Vectors", "No Cross-Surf."),
        ("TwoFrame_Only", "2-Frame Only"),
    ]
    ab = e5["ablations"]
    y_pos = np.arange(len(ab_names))
    e1_vals = [float(ab[k]["E1_S2_geom"]["macro_f1"]) for k, _ in ab_names]
    e2_vals = [float(ab[k]["E2_S2_geom"]["top1_executed_success"]) for k, _ in ab_names]
    h = 0.36
    ax2.barh(y_pos - h / 2, e1_vals, height=h, color="#0072B2", label="E1 S2_geom Macro-F1")
    ax2.barh(y_pos + h / 2, e2_vals, height=h, color="#E69F00", label="E2 S2_geom Top-1 Exec")
    for yp, v1, v2 in zip(y_pos, e1_vals, e2_vals):
        ax2.text(v1 + 0.012, yp - h / 2, f"{v1:.3f}", va="center", fontsize=7.2)
        ax2.text(v2 + 0.012, yp + h / 2, f"{v2:.3f}", va="center", fontsize=7.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in ab_names])
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 1.13)
    ax2.set_xlabel("Score on Unseen S2_geom")
    ax2.set_title("(b) E5 Architecture & Temporal Ablations")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig4_e4_closedloop_and_e5.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s7 = _eval_s7_external(device)

    e1 = json.loads((RES_DIR / "stage2b_e1_vpost.json").read_text(encoding="utf-8"))
    e2 = json.loads((RES_DIR / "stage2b_e2_vpre.json").read_text(encoding="utf-8"))
    e5 = json.loads((RES_DIR / "stage2b_e5_ablations.json").read_text(encoding="utf-8"))
    e3 = json.loads((RES_DIR / "stage2c_e3_active.json").read_text(encoding="utf-8"))
    e4 = json.loads((RES_DIR / "stage2c_e4_closedloop.json").read_text(encoding="utf-8"))

    _setup_plt()
    _make_fig1_qualitative()
    _make_fig2_e1(e1, s7)
    _make_fig3_e2_e3(e2, s7, e3)
    _make_fig4_e4_e5(e4, e5)
    print(f"[Stage 2D] Generated all 4 CVPR PDF figures in paper/figures/ ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
