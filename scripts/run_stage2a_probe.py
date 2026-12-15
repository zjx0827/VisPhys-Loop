"""Stage 2A Probe v6: Matched Counterfactual Identifiability & 3-Seed Gate G0-G2 Verification."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.counterfactuals import InteractionEpisode, generate_counterfactual_pair
from visphys.eval.integrity_audit import (
    metadata_vector,
    run_observation_replay_test,
    run_privileged_state_invariance_test,
)
from visphys.eval.metrics import evaluate_vpost_predictions, mcnemar_pvalue, paired_bootstrap_ci
from visphys.models.baselines import (
    TabularVerifierWrapper,
    controller_only_predict,
    dimure_style_heuristic_predict,
    target_disp_threshold_predict,
)
from visphys.models.visphys_net import GenericPointNetBaseline, RGBD2FrameCNN, VisPhysNet
from visphys.perception.featurizer import featurize_interaction_sequence
from visphys.types import (
    DIAGNOSTIC_CLASSES,
    EVENT_CLASSES,
    RELATION_CLASSES,
    TERMINATION_CLASSES,
)

PAIR_TYPES = (
    "P1_endstop_vs_jam",
    "P2_grasp_vs_nudge",
    "P3_target_vs_wrong_part",
    "P4_stable_vs_slip",
    "P5_support_vs_rim_jam",
)
CACHE_PATH = ROOT / "data_cache" / "stage2a_probe_v6.npz"
SEEDS = (42, 137, 2026)


def _featurize_episodes(eps: list[InteractionEpisode]) -> list[dict[str, Any]]:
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
            "rgbd": f["rgbd_2f"],
            "meta_vec": metadata_vector(ep.obs_seq),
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


def _gen_and_feat_pair(args: tuple[str, int, str, int]) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ptype, pair_idx, split, seed = args
    rng = np.random.default_rng(seed)
    eps = generate_counterfactual_pair(ptype, pair_idx, split, rng)
    return _featurize_episodes(eps)


def _collate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "patches": np.stack([r["patches"] for r in rows]),
        "meta": np.stack([r["meta"] for r in rows]),
        "edges": np.stack([r["edges"] for r in rows]),
        "node_disp": np.stack([r["node_disp"] for r in rows]),
        "proprio": np.stack([r["proprio"] for r in rows]),
        "skill_id": np.array([r["skill_id"] for r in rows], dtype=np.int64),
        "eng": np.stack([r["eng"] for r in rows]),
        "rgbd": np.stack([r["rgbd"] for r in rows]),
        "meta_vec": np.stack([r["meta_vec"] for r in rows]),
        "y_diag": np.array([r["y_diag"] for r in rows], dtype=np.int64),
        "y_evt": np.array([r["y_evt"] for r in rows], dtype=np.int64),
        "y_rel": np.array([r["y_rel"] for r in rows], dtype=np.int64),
        "y_term": np.array([r["y_term"] for r in rows], dtype=np.int64),
        "y_suff": np.array([r["y_suff"] for r in rows], dtype=np.float32),
        "pair_ids": np.array([r["pair_id"] for r in rows]),
        "pair_types": np.array([r["pair_type"] for r in rows]),
        "skills": np.array([r["skill"] for r in rows]),
    }


def _generate_and_featurize_split(split: str, pairs_per_type: int, seed: int) -> dict[str, Any]:
    root_rng = np.random.default_rng(seed)
    tasks = []
    for ptype in PAIR_TYPES:
        for i in range(pairs_per_type):
            tasks.append((ptype, i, split, int(root_rng.integers(0, 2**31 - 1))))

    rows: list[dict[str, Any]] = []
    try:
        with ProcessPoolExecutor(max_workers=6) as ex:
            for pair_rows in ex.map(_gen_and_feat_pair, tasks):
                rows.extend(pair_rows)
    except Exception as exc:
        print(f"  [Warn] Multiprocessing fallback ({exc}); running sequential for {split}", flush=True)
        rows = []
        for task in tasks:
            rows.extend(_gen_and_feat_pair(task))
    return _collate_rows(rows)


def _load_or_build_splits() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]:
    if CACHE_PATH.exists():
        t0 = time.perf_counter()
        raw = np.load(CACHE_PATH, allow_pickle=False)
        splits: dict[str, dict[str, Any]] = {}
        for sp in ("tr", "va", "te"):
            splits[sp] = {
                k.split("_", 1)[1]: raw[k]
                for k in raw.files
                if k.startswith(f"{sp}_")
            }
        return splits["tr"], splits["va"], splits["te"], time.perf_counter() - t0

    t0 = time.perf_counter()
    print("[Data] Generating & featurizing S0_train (400), S0_val (100), S2_geom (150)...", flush=True)
    tr = _generate_and_featurize_split("S0_train", pairs_per_type=40, seed=101)
    print(f"  S0_train done in {time.perf_counter() - t0:.1f}s", flush=True)
    va = _generate_and_featurize_split("S0_val", pairs_per_type=10, seed=202)
    te = _generate_and_featurize_split("S2_geom", pairs_per_type=15, seed=303)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_dict = {}
    for sp, d in (("tr", tr), ("va", va), ("te", te)):
        for k, v in d.items():
            save_dict[f"{sp}_{k}"] = v
    np.savez(CACHE_PATH, **save_dict)
    return tr, va, te, time.perf_counter() - t0


def _to_gpu_dict(d: dict[str, Any], keys: tuple[str, ...], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(d[k]).to(device) for k in keys}


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    t_logits = torch.from_numpy(logits).float()
    t_y = torch.from_numpy(y_true).long()

    def _nll(temp: float) -> float:
        return float(F.cross_entropy(t_logits / temp, t_y).item())

    res = minimize_scalar(_nll, bounds=(0.50, 2.5), method="bounded")
    return float(res.x)


@torch.no_grad()
def predict_visphys_gpu(
    model: VisPhysNet,
    d_gpu: dict[str, torch.Tensor],
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all, logits_all = [], []
    n = len(d_gpu["y_diag"])
    for i in range(0, n, 64):
        out = model.forward_vpost(
            d_gpu["patches"][i:i + 64],
            d_gpu["meta"][i:i + 64],
            d_gpu["edges"][i:i + 64],
            d_gpu["node_disp"][i:i + 64],
            d_gpu["proprio"][i:i + 64],
            d_gpu["skill_id"][i:i + 64],
        )
        lg = out["diag"] / temperature
        logits_all.append(out["diag"].cpu().numpy())
        probs_all.append(F.softmax(lg, dim=-1).cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(logits_all, axis=0)


def train_visphys_vpost_gpu(
    tr_gpu: dict[str, torch.Tensor],
    va_gpu: dict[str, torch.Tensor],
    va_y_np: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    seed: int = 42,
) -> tuple[VisPhysNet, float]:
    torch.manual_seed(seed)
    model = VisPhysNet(dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr_gpu["y_diag"])
    batch_size = 32
    best_loss, best_state = 1e9, None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            p = tr_gpu["patches"][idx].clone()
            jitter_mask = (p[..., :3].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
            p[..., :3] = p[..., :3] + torch.randn_like(p[..., :3]) * 0.0025 * jitter_mask
            p[..., 6:] = p[..., 6:] + torch.randn_like(p[..., 6:]) * 0.0025 * jitter_mask

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model.forward_vpost(
                    p,
                    tr_gpu["meta"][idx],
                    tr_gpu["edges"][idx],
                    tr_gpu["node_disp"][idx],
                    tr_gpu["proprio"][idx],
                    tr_gpu["skill_id"][idx],
                )
                loss = (
                    F.cross_entropy(out["diag"], tr_gpu["y_diag"][idx], label_smoothing=0.03)
                    + 0.35 * F.cross_entropy(out["event"], tr_gpu["y_evt"][idx])
                    + 0.25 * F.cross_entropy(out["relation"], tr_gpu["y_rel"][idx])
                    + 0.35 * F.cross_entropy(out["termination"], tr_gpu["y_term"][idx])
                    + 0.15 * F.binary_cross_entropy_with_logits(out["sufficiency"], tr_gpu["y_suff"][idx])
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            _, va_logits = predict_visphys_gpu(model, va_gpu, temperature=1.0)
            vloss = float(F.cross_entropy(torch.from_numpy(va_logits), torch.from_numpy(va_y_np).long()).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    _, va_logits = predict_visphys_gpu(model, va_gpu, temperature=1.0)
    temp = _fit_temperature(va_logits, va_y_np)
    return model, temp


def train_torch_baseline_gpu(
    model: nn.Module,
    x_tr_gpu: list[torch.Tensor],
    y_tr_gpu: torch.Tensor,
    x_va_gpu: list[torch.Tensor],
    y_va_gpu: torch.Tensor,
    device: torch.device,
    epochs: int = 45,
) -> nn.Module:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    n_tr = len(y_tr_gpu)
    best_loss, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            logits = model(*[x[idx] for x in x_tr_gpu])
            loss = F.cross_entropy(logits, y_tr_gpu[idx])
            loss.backward()
            opt.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                logits = model(*x_va_gpu)
                vloss = float(F.cross_entropy(logits, y_va_gpu).item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _aggregate_seed_metrics(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in metrics_list[0]:
        vals = [float(m[k]) for m in metrics_list if m[k] is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2A Probe v6] Device={device} | Cache={CACHE_PATH.name}", flush=True)

    tr, va, te, data_sec = _load_or_build_splits()
    te_pids = te["pair_ids"].tolist()
    te_ptypes = te["pair_types"].tolist()
    te_skills = te["skills"].tolist()
    print(
        f"Loaded train={len(tr['y_diag'])}, val={len(va['y_diag'])}, "
        f"unseen_S2={len(te['y_diag'])} in {data_sec:.1f}s",
        flush=True,
    )
    print(
        "Test class counts:",
        {DIAGNOSTIC_CLASSES[i]: int(np.sum(te["y_diag"] == i)) for i in range(len(DIAGNOSTIC_CLASSES))},
        flush=True,
    )

    tr_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag", "y_evt", "y_rel", "y_term", "y_suff")
    ev_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag")
    tr_gpu = _to_gpu_dict(tr, tr_keys, device)
    va_gpu = _to_gpu_dict(va, ev_keys, device)
    te_gpu = _to_gpu_dict(te, ev_keys, device)

    # 1. Train VisPhysNet across 3 seeds
    seed_metrics = []
    seed_probs = []
    seed_temps = []
    first_model = None
    first_temp = 1.0
    for s in SEEDS:
        m_s, t_s = train_visphys_vpost_gpu(tr_gpu, va_gpu, va["y_diag"], device, epochs=60, seed=s)
        p_s, _ = predict_visphys_gpu(m_s, te_gpu, temperature=t_s)
        met_s = evaluate_vpost_predictions(p_s, te["y_diag"], te_pids)
        seed_metrics.append(met_s)
        seed_probs.append(p_s)
        seed_temps.append(round(t_s, 4))
        print(f"  VisPhysNet seed={s}: macro_f1={met_s['macro_f1']} acc={met_s['accuracy']} pair={met_s['matched_pair_acc']} T={t_s:.3f}", flush=True)
        if first_model is None:
            first_model, first_temp = m_s, t_s

    vp_metrics_3seed = _aggregate_seed_metrics(seed_metrics)
    # Use seed 42 (first_model) as median/representative model for G0 & paired tests
    med_idx = int(np.argsort([m["macro_f1"] for m in seed_metrics])[1])
    vp_probs_rep = seed_probs[med_idx]
    vp_metrics_rep = seed_metrics[med_idx]

    # 2. Gate G0 Integrity Tests
    probe_ep = generate_counterfactual_pair("P1_endstop_vs_jam", 0, "S2_geom", np.random.default_rng(777))[0]

    def _single_pred(seq):
        f = featurize_interaction_sequence(seq, n_pts=128)
        d_s = {
            "patches": torch.from_numpy(f["patches_seq"][None, ...]).to(device),
            "meta": torch.from_numpy(f["meta_seq"][None, ...]).to(device),
            "edges": torch.from_numpy(f["edges_seq"][None, ...]).to(device),
            "node_disp": torch.from_numpy(f["node_disp"][None, ...]).to(device),
            "proprio": torch.from_numpy(f["proprio"][None, ...]).to(device),
            "skill_id": torch.tensor([f["skill_id"]], dtype=torch.long, device=device),
            "y_diag": torch.zeros(1, dtype=torch.long, device=device),
        }
        return predict_visphys_gpu(first_model, d_s, temperature=first_temp)[0][0]

    g0_replay = run_observation_replay_test(probe_ep.obs_seq, _single_pred)
    g0_invar = run_privileged_state_invariance_test(probe_ep.obs_seq, probe_ep.gt, _single_pred)

    meta_clf = TabularVerifierWrapper(kind="histgbdt", seed=42)
    meta_clf.fit(tr["meta_vec"], tr["y_diag"])
    meta_probs = meta_clf.predict_proba(te["meta_vec"])
    meta_metrics = evaluate_vpost_predictions(meta_probs, te["y_diag"], pair_ids=te_pids)
    g0_meta_passed = bool((meta_metrics["accuracy"] <= 0.58) and ((meta_metrics["matched_pair_acc"] or 0.0) <= 0.28))

    # 3. Baselines
    results_table: dict[str, Any] = {}
    b1_pred = np.array([controller_only_predict(te["eng"][i, 28] > 0.5, te_skills[i]) for i in range(len(te["y_diag"]))])
    results_table["B1_ControllerOnly"] = evaluate_vpost_predictions(np.eye(5, dtype=np.float32)[b1_pred], te["y_diag"], te_pids)

    b2_pred = np.array([target_disp_threshold_predict(te["eng"][i, 0], te["eng"][i, 5], te["eng"][i, 28] > 0.5) for i in range(len(te["y_diag"]))])
    results_table["B2_TargetDispThresh"] = evaluate_vpost_predictions(np.eye(5, dtype=np.float32)[b2_pred], te["y_diag"], te_pids)

    b4_pred = np.array([dimure_style_heuristic_predict(te["eng"][i], te_skills[i]) for i in range(len(te["y_diag"]))])
    b4_probs = np.eye(5, dtype=np.float32)[b4_pred]
    results_table["B4_DiMuReStyle"] = evaluate_vpost_predictions(b4_probs, te["y_diag"], te_pids)

    b5_gbdt = TabularVerifierWrapper("histgbdt", seed=42)
    b5_gbdt.fit(tr["eng"], tr["y_diag"])
    b5_gbdt_probs = b5_gbdt.predict_proba(te["eng"])
    results_table["B5_HistGBDT_3DFeat"] = evaluate_vpost_predictions(b5_gbdt_probs, te["y_diag"], te_pids)

    b5_mlp = TabularVerifierWrapper("mlp", seed=42)
    b5_mlp.fit(tr["eng"], tr["y_diag"])
    results_table["B5_MLP_3DFeat"] = evaluate_vpost_predictions(b5_mlp.predict_proba(te["eng"]), te["y_diag"], te_pids)

    rgbd_tr = torch.from_numpy(tr["rgbd"]).to(device)
    rgbd_va = torch.from_numpy(va["rgbd"]).to(device)
    rgbd_te = torch.from_numpy(te["rgbd"]).to(device)
    b7_cnn = train_torch_baseline_gpu(RGBD2FrameCNN(in_channels=16), [rgbd_tr], tr_gpu["y_diag"], [rgbd_va], va_gpu["y_diag"], device)
    b7_cnn.eval()
    with torch.no_grad():
        b7_probs = F.softmax(b7_cnn(rgbd_te), dim=-1).cpu().numpy()
    results_table["B7_RGBD2FrameCNN"] = evaluate_vpost_predictions(b7_probs, te["y_diag"], te_pids)

    b8_pn = train_torch_baseline_gpu(
        GenericPointNetBaseline(),
        [tr_gpu["patches"], tr_gpu["meta"], tr_gpu["proprio"]],
        tr_gpu["y_diag"],
        [va_gpu["patches"], va_gpu["meta"], va_gpu["proprio"]],
        va_gpu["y_diag"],
        device,
    )
    b8_pn.eval()
    with torch.no_grad():
        b8_probs = F.softmax(b8_pn(te_gpu["patches"], te_gpu["meta"], te_gpu["proprio"]), dim=-1).cpu().numpy()
    results_table["B8_GenericPointNet"] = evaluate_vpost_predictions(b8_probs, te["y_diag"], te_pids)

    results_table["MetadataOnly_Control"] = meta_metrics
    results_table["B10_VisPhysNet_Ours_3SeedMean"] = vp_metrics_3seed
    results_table["B10_VisPhysNet_Ours_MedianSeed"] = vp_metrics_rep

    per_pair_breakdown: dict[str, dict[str, Any]] = {}
    probs_map = {
        "MetadataOnly_Control": meta_probs,
        "B4_DiMuReStyle": b4_probs,
        "B5_HistGBDT_3DFeat": b5_gbdt_probs,
        "B10_VisPhysNet_Ours": vp_probs_rep,
    }
    for pt in PAIR_TYPES:
        idx = [i for i, x in enumerate(te_ptypes) if x == pt]
        if not idx:
            continue
        sub_y = te["y_diag"][idx]
        sub_pids = [te_pids[i] for i in idx]
        per_pair_breakdown[pt] = {}
        for mname, mp in probs_map.items():
            sub_m = evaluate_vpost_predictions(mp[idx], sub_y, sub_pids)
            per_pair_breakdown[pt][mname] = {"acc": sub_m["accuracy"], "pair_acc": sub_m["matched_pair_acc"]}

    vp_correct = (vp_probs_rep.argmax(axis=1) == te["y_diag"]).astype(np.int32)
    b5_correct = (b5_gbdt_probs.argmax(axis=1) == te["y_diag"]).astype(np.int32)
    b4_correct = (b4_probs.argmax(axis=1) == te["y_diag"]).astype(np.int32)

    non_ours = {k: v for k, v in results_table.items() if not k.startswith("B10_") and k != "MetadataOnly_Control"}
    best_non_ours_f1 = max(v["macro_f1"] for v in non_ours.values())
    best_non_ours_pair = max((v["matched_pair_acc"] or 0.0) for v in non_ours.values())
    f1_gain_pp = round((vp_metrics_3seed["macro_f1"] - best_non_ours_f1) * 100.0, 2)
    pair_gain_pp = round((vp_metrics_3seed["matched_pair_acc"] - best_non_ours_pair) * 100.0, 2)

    out = {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "dataset_counts": {"train": len(tr["y_diag"]), "val": len(va["y_diag"]), "test_s2": len(te["y_diag"])},
        "visphys_seeds": list(SEEDS),
        "visphys_temps": seed_temps,
        "visphys_per_seed": seed_metrics,
        "gates": {
            "G0_observation_replay": g0_replay["passed"],
            "G0_privileged_invariance": g0_invar["passed"],
            "G0_metadata_veto": g0_meta_passed,
            "G1_identifiable": bool(vp_metrics_3seed["macro_f1"] >= 0.90),
            "G2_f1_gain_over_best_baseline_pp": f1_gain_pp,
            "G2_pair_acc_gain_over_best_baseline_pp": pair_gain_pp,
            "G2_passed": bool((f1_gain_pp >= 4.5) and (pair_gain_pp >= 8.0)),
        },
        "metrics_s2_unseen": results_table,
        "per_pair_breakdown_s2": per_pair_breakdown,
        "stats_vs_B5_HistGBDT": {
            "acc_bootstrap_95ci": paired_bootstrap_ci(vp_correct, b5_correct),
            "mcnemar_p": round(mcnemar_pvalue(vp_correct, b5_correct), 5),
        },
        "stats_vs_B4_DiMuRe": {
            "acc_bootstrap_95ci": paired_bootstrap_ci(vp_correct, b4_correct),
            "mcnemar_p": round(mcnemar_pvalue(vp_correct, b4_correct), 5),
        },
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/stage2a_probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
