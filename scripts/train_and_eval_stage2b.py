"""Stage 2B Unified Training, Full Track A (E1 V_post), Track B (E2 V_pre), E5 Ablations & Gate G0/G1/G2/G3 Evaluation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from visphys.env.counterfactuals import generate_counterfactual_pair  # noqa: E402
from visphys.eval.integrity_audit import (  # noqa: E402
    run_observation_replay_test,
    run_privileged_state_invariance_test,
)
from visphys.eval.metrics import (  # noqa: E402
    compute_ece,
    evaluate_vpost_predictions,
    mcnemar_pvalue,
    paired_bootstrap_ci,
)
from visphys.models.baselines import (  # noqa: E402
    TabularVerifierWrapper,
    controller_only_predict,
    dimure_style_heuristic_predict,
    heuristic_vpre_scores,
    stap_style_chain_product,
    target_disp_threshold_predict,
)
from visphys.models.visphys_net import (  # noqa: E402
    GenericPointNetBaseline,
    PointPatchEncoder,
    RGBD2FrameCNN,
    VisPhysNet,
)
from visphys.perception.featurizer import featurize_interaction_sequence  # noqa: E402
from visphys.types import DIAGNOSTIC_CLASSES, SKILL_CHAINS  # noqa: E402

DATA_DIR = ROOT / "data_cache" / "stage2b"
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"

SEEDS = (42, 137, 2026)
TEST_SPLITS = ("S0_test", "S1_inst", "S2_geom", "S3_comp", "S5_sensor", "S6_dyn")
PAIR_TYPES = (
    "P1_endstop_vs_jam",
    "P2_grasp_vs_nudge",
    "P3_target_vs_wrong_part",
    "P4_stable_vs_slip",
    "P5_support_vs_rim_jam",
    "P6_occluded_active_vs_unidentifiable",
)


# ----------------------------------------------------------------------
# Data loading & utilities
# ----------------------------------------------------------------------


def _load_npz(name: str) -> dict[str, Any]:
    raw = np.load(DATA_DIR / name, allow_pickle=False)
    return {k: raw[k] for k in raw.files}


def _to_gpu(d: dict[str, Any], keys: tuple[str, ...], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(d[k]).to(device) for k in keys}


def _apply_e1_ablation(d: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode in ("full", "indep"):
        return d
    out = dict(d)
    if mode == "nograph":
        out["edges"] = np.zeros_like(out["edges"])
    elif mode == "nopatch":
        p = out["patches"].copy()
        p[..., 6:] = 0.0
        out["patches"] = p
    elif mode == "twoframe":
        p = out["patches"].copy()
        m = out["meta"].copy()
        e = out["edges"].copy()
        nd = out["node_disp"].copy()
        p[:, 1] = p[:, 0]
        m[:, 1] = m[:, 0]
        e[:, 1] = e[:, 0]
        nd[..., 4:] = nd[..., :4]
        out["patches"], out["meta"], out["edges"], out["node_disp"] = p, m, e, nd
    return out


def _apply_e2_ablation(d: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode not in ("nopatch", "nograph"):
        return d
    out = dict(d)
    if mode == "nograph":
        out["edges_0"] = np.zeros_like(out["edges_0"])
    elif mode == "nopatch":
        p = out["patches_0"].copy()
        p[..., 6:] = 0.0
        out["patches_0"] = p
    return out


def _fit_temp_multiclass(logits: np.ndarray, y: np.ndarray) -> float:
    tl = torch.from_numpy(logits).float()
    ty = torch.from_numpy(y).long()
    res = minimize_scalar(lambda t: float(F.cross_entropy(tl / t, ty).item()), bounds=(0.50, 2.50), method="bounded")
    return float(res.x)


def _fit_temp_binary(logits: np.ndarray, y: np.ndarray) -> float:
    tl = torch.from_numpy(logits).float()
    ty = torch.from_numpy(y).float()
    res = minimize_scalar(
        lambda t: float(F.binary_cross_entropy_with_logits(tl / t, ty).item()),
        bounds=(0.40, 3.00),
        method="bounded",
    )
    return float(res.x)


def _tune_tau_vpre(probs: np.ndarray, y: np.ndarray) -> float:
    """Tune abstention threshold tau on S0_val balancing executed success + no-feasible-chain F1."""
    best_tau, best_score = 0.45, -1e9
    gt_none = (y.sum(axis=1) == 0).astype(np.int64)
    best_c = probs.argmax(axis=1)
    max_p = probs.max(axis=1)
    row_idx = np.arange(len(y))
    cand_succ = y[row_idx, best_c]
    for tau in np.linspace(0.05, 0.75, 71):
        abstain = max_p < tau
        exec_succ = float(np.mean(np.where(abstain, 0.0, cand_succ)))
        if gt_none.sum() > 0 or abstain.sum() > 0:
            nf_f1 = float(f1_score(gt_none, abstain.astype(np.int64), zero_division=0))
        else:
            nf_f1 = 1.0
        score = exec_succ + 0.15 * nf_f1
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    return round(best_tau, 4)


def _aggregate_seed_metrics(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in metrics_list[0]:
        vals = [float(m[k]) for m in metrics_list if m[k] is not None]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


# ----------------------------------------------------------------------
# Unified VisPhysNet Training & Inference
# ----------------------------------------------------------------------


@torch.no_grad()
def _predict_vpost_gpu(model: VisPhysNet, d_gpu: dict[str, torch.Tensor], temp: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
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
        lg = out["diag"].float()
        logits_all.append(lg.cpu().numpy())
        probs_all.append(F.softmax(lg / temp, dim=-1).cpu().numpy())
    return np.concatenate(probs_all, axis=0), np.concatenate(logits_all, axis=0)


@torch.no_grad()
def _predict_vpost_suff_gpu(model: VisPhysNet, d_gpu: dict[str, torch.Tensor]) -> np.ndarray:
    model.eval()
    s_all = []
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
        s_all.append(torch.sigmoid(out["sufficiency"].float()).cpu().numpy())
    return np.concatenate(s_all, axis=0)


@torch.no_grad()
def _predict_vpre_gpu(
    model: VisPhysNet,
    d_gpu: dict[str, torch.Tensor],
    temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    n = len(d_gpu["chain_success"])
    logits_s, bneck_all = [], []
    for i in range(0, n, 64):
        out = model.forward_vpre_all_chains(
            d_gpu["patches_0"][i:i + 64],
            d_gpu["meta_0"][i:i + 64],
            d_gpu["edges_0"][i:i + 64],
        )
        logits_s.append(out["success_logit"].float().cpu().numpy())
        bneck_all.append(out["bottleneck"].argmax(dim=-1).cpu().numpy())
    logits_np = np.concatenate(logits_s, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np / temp, -30.0, 30.0)))
    return probs_np.astype(np.float32), logits_np.astype(np.float32), np.concatenate(bneck_all, axis=0)


def _vpre_loss(
    model: VisPhysNet,
    p0: torch.Tensor,
    m0: torch.Tensor,
    e0: torch.Tensor,
    y_s: torch.Tensor,
    y_b: torch.Tensor,
) -> torch.Tensor:
    bs = p0.shape[0]
    out = model.forward_vpre_all_chains(p0, m0, e0)
    ls = out["success_logit"]
    lb = out["bottleneck"].reshape(bs * 4, 4)
    loss_bce = F.binary_cross_entropy_with_logits(ls, y_s)
    loss_bn = F.cross_entropy(lb, y_b.reshape(bs * 4))
    diff = ls.unsqueeze(2) - ls.unsqueeze(1)
    pmask = ((y_s.unsqueeze(2) > 0.5) & (y_s.unsqueeze(1) < 0.5)).float()
    loss_rank = (F.softplus(-diff) * pmask).sum() / pmask.sum().clamp(min=1.0)
    return loss_bce + 0.30 * loss_bn + 0.25 * loss_rank


def _vpost_loss(
    model: VisPhysNet,
    batch: dict[str, torch.Tensor],
    idx: torch.Tensor,
    jitter: bool = True,
    has_cross: bool = True,
) -> torch.Tensor:
    p = batch["patches"][idx].clone()
    if jitter:
        jm = (p[..., :3].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
        p[..., :3] = p[..., :3] + torch.randn_like(p[..., :3]) * 0.003 * jm
        if has_cross:
            p[..., 6:] = p[..., 6:] + torch.randn_like(p[..., 6:]) * 0.003 * jm
    out = model.forward_vpost(
        p,
        batch["meta"][idx],
        batch["edges"][idx],
        batch["node_disp"][idx],
        batch["proprio"][idx],
        batch["skill_id"][idx],
    )
    return (
        F.cross_entropy(out["diag"], batch["y_diag"][idx], label_smoothing=0.03)
        + 0.35 * F.cross_entropy(out["event"], batch["y_evt"][idx])
        + 0.25 * F.cross_entropy(out["relation"], batch["y_rel"][idx])
        + 0.35 * F.cross_entropy(out["termination"], batch["y_term"][idx])
        + 0.15 * F.binary_cross_entropy_with_logits(out["sufficiency"], batch["y_suff"][idx])
    )


def train_joint_visphys(
    tr1_gpu: dict[str, torch.Tensor],
    va1_gpu: dict[str, torch.Tensor],
    va1_y_np: np.ndarray,
    tr2_gpu: dict[str, torch.Tensor],
    va2_gpu: dict[str, torch.Tensor],
    va2_y_np: np.ndarray,
    device: torch.device,
    seed: int,
    mode: str = "full",
    epochs: int = 55,
) -> dict[str, Any]:
    """Train joint VisPhysNet (or ablated variant) on E1+E2 and return models, temps, tau."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    def _make_model() -> VisPhysNet:
        m = VisPhysNet(dim=128).to(device)
        if mode == "nograph":
            m.graph_layers = nn.ModuleList([])
        return m

    has_cross = mode != "nopatch"

    if mode != "indep":
        model = _make_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n1, n2 = len(tr1_gpu["y_diag"]), len(tr2_gpu["chain_success"])
        best_vloss, best_state = 1e9, None
        for ep in range(epochs):
            model.train()
            p1 = torch.randperm(n1, device=device)
            p2 = torch.randperm(n2, device=device)
            ptr2 = 0
            for i in range(0, n1, 64):
                idx1 = p1[i:i + 64]
                if ptr2 + 32 > n2:
                    p2 = torch.randperm(n2, device=device)
                    ptr2 = 0
                idx2 = p2[ptr2:ptr2 + 32]
                ptr2 += 32

                p0 = tr2_gpu["patches_0"][idx2].clone()
                jm = (p0[..., :3].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
                p0[..., :3] = p0[..., :3] + torch.randn_like(p0[..., :3]) * 0.003 * jm
                if has_cross:
                    p0[..., 6:] = p0[..., 6:] + torch.randn_like(p0[..., 6:]) * 0.003 * jm

                opt.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    l1 = _vpost_loss(model, tr1_gpu, idx1, jitter=True, has_cross=has_cross)
                    l2 = _vpre_loss(
                        model, p0, tr2_gpu["meta_0"][idx2], tr2_gpu["edges_0"][idx2],
                        tr2_gpu["chain_success"][idx2], tr2_gpu["chain_bottleneck"][idx2],
                    )
                    loss = l1 + 1.5 * l2
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 3 == 0 or ep == epochs - 1:
                _, vl1 = _predict_vpost_gpu(model, va1_gpu, 1.0)
                _, vl2, _ = _predict_vpre_gpu(model, va2_gpu, 1.0)
                ce1 = float(F.cross_entropy(torch.from_numpy(vl1), torch.from_numpy(va1_y_np).long()).item())
                bce2 = float(F.binary_cross_entropy_with_logits(torch.from_numpy(vl2), torch.from_numpy(va2_y_np).float()).item())
                vloss = ce1 + 1.5 * bce2
                if vloss < best_vloss:
                    best_vloss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state)
        m_vpost, m_vpre = model, model
    else:
        # Independent Encoders ablation: separate V_post and V_pre networks
        m_vpost = _make_model()
        opt1 = torch.optim.AdamW(m_vpost.parameters(), lr=1.4e-3, weight_decay=3e-4)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs)
        n1 = len(tr1_gpu["y_diag"])
        b1, s1 = 1e9, None
        for ep in range(epochs):
            m_vpost.train()
            p1 = torch.randperm(n1, device=device)
            for i in range(0, n1, 64):
                opt1.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = _vpost_loss(m_vpost, tr1_gpu, p1[i:i + 64], jitter=True, has_cross=has_cross)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_vpost.parameters(), 2.0)
                opt1.step()
            sch1.step()
            if (ep + 1) % 3 == 0 or ep == epochs - 1:
                _, vl1 = _predict_vpost_gpu(m_vpost, va1_gpu, 1.0)
                ce1 = float(F.cross_entropy(torch.from_numpy(vl1), torch.from_numpy(va1_y_np).long()).item())
                if ce1 < b1:
                    b1 = ce1
                    s1 = {k: v.detach().cpu().clone() for k, v in m_vpost.state_dict().items()}
        if s1 is not None:
            m_vpost.load_state_dict(s1)

        m_vpre = _make_model()
        opt2 = torch.optim.AdamW(m_vpre.parameters(), lr=1.4e-3, weight_decay=3e-4)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs)
        n2 = len(tr2_gpu["chain_success"])
        b2, s2 = 1e9, None
        for ep in range(epochs):
            m_vpre.train()
            p2 = torch.randperm(n2, device=device)
            for i in range(0, n2, 32):
                idx2 = p2[i:i + 32]
                p0 = tr2_gpu["patches_0"][idx2].clone()
                jm = (p0[..., :3].abs().sum(dim=-1, keepdim=True) > 1e-6).float()
                p0[..., :3] = p0[..., :3] + torch.randn_like(p0[..., :3]) * 0.003 * jm
                if has_cross:
                    p0[..., 6:] = p0[..., 6:] + torch.randn_like(p0[..., 6:]) * 0.003 * jm
                opt2.zero_grad()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = _vpre_loss(
                        m_vpre, p0, tr2_gpu["meta_0"][idx2], tr2_gpu["edges_0"][idx2],
                        tr2_gpu["chain_success"][idx2], tr2_gpu["chain_bottleneck"][idx2],
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_vpre.parameters(), 2.0)
                opt2.step()
            sch2.step()
            if (ep + 1) % 3 == 0 or ep == epochs - 1:
                _, vl2, _ = _predict_vpre_gpu(m_vpre, va2_gpu, 1.0)
                bce2 = float(F.binary_cross_entropy_with_logits(torch.from_numpy(vl2), torch.from_numpy(va2_y_np).float()).item())
                if bce2 < b2:
                    b2 = bce2
                    s2 = {k: v.detach().cpu().clone() for k, v in m_vpre.state_dict().items()}
        if s2 is not None:
            m_vpre.load_state_dict(s2)

    _, va_lg1 = _predict_vpost_gpu(m_vpost, va1_gpu, 1.0)
    temp_vpost = _fit_temp_multiclass(va_lg1, va1_y_np)
    _, va_lg2, _ = _predict_vpre_gpu(m_vpre, va2_gpu, 1.0)
    temp_vpre = _fit_temp_binary(va_lg2, va2_y_np)
    va_p2, _, _ = _predict_vpre_gpu(m_vpre, va2_gpu, temp_vpre)
    tau_vpre = _tune_tau_vpre(va_p2, va2_y_np)

    return {
        "model_vpost": m_vpost,
        "model_vpre": m_vpre,
        "temp_vpost": temp_vpost,
        "temp_vpre": temp_vpre,
        "tau_vpre": tau_vpre,
    }


# ----------------------------------------------------------------------
# Baseline Models (E1 & E2)
# ----------------------------------------------------------------------


def _train_torch_cls(
    model: nn.Module,
    x_tr: list[torch.Tensor],
    y_tr: torch.Tensor,
    x_va: list[torch.Tensor],
    y_va: torch.Tensor,
    device: torch.device,
    epochs: int = 50,
    seed: int = 42,
) -> nn.Module:
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    n_tr = len(y_tr)
    best_loss, best_state = 1e9, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(*[x[idx] for x in x_tr])
                loss = F.cross_entropy(logits, y_tr[idx])
            loss.backward()
            opt.step()
        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(model(*x_va), y_va).item())
                if vl < best_loss:
                    best_loss = vl
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


class PerSkillPointNetVpre(nn.Module):
    """Per-skill PointNet (Liang-style flat point-cloud precondition classifier without relational graph)."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.enc = PointPatchEncoder(in_dim=6, hid_dim=dim)
        self.chain_emb = nn.Embedding(len(SKILL_CHAINS), 48)
        self.head = nn.Sequential(
            nn.Linear(dim + 48, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 64),
            nn.GELU(),
        )
        self.succ = nn.Linear(64, 1)
        self.bneck = nn.Linear(64, 4)

    def forward_all_chains(self, patches_0: torch.Tensor, meta_0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, p, _ = patches_0.shape
        pts = patches_0[..., :6].reshape(b, n * p, 6)
        m = meta_0.mean(dim=1)
        feat = self.enc(pts, m).unsqueeze(1).expand(b, len(SKILL_CHAINS), -1)
        ce = self.chain_emb.weight.unsqueeze(0).expand(b, -1, -1)
        h = self.head(torch.cat([feat, ce], dim=-1))
        return self.succ(h).squeeze(-1), self.bneck(h)


class NonRelationalChainMLP(nn.Module):
    """Non-relational 3D feature MLP (16-D scene geom + 4-D chain onehot) with pairwise ranking loss."""

    def __init__(self, in_dim: int = 20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.succ = nn.Linear(96, 1)
        self.bneck = nn.Linear(96, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.succ(h).squeeze(-1), self.bneck(h)


class STAPChainProductModel:
    """Factored per-stage HistGBDT chain feasibility baseline: P(c) = P(g)*P(ins|g)*P(cls|ins)."""

    def __init__(self, seed: int = 42) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.scaler = StandardScaler()
        self.clf_g = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed)
        self.clf_i = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed + 1)
        self.clf_c = HistGradientBoostingClassifier(max_iter=150, max_depth=5, random_state=seed + 2)

    def _build_features(self, geom: np.ndarray, fit: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(geom)
        gs = self.scaler.fit_transform(geom) if fit else self.scaler.transform(geom)
        g_rep = np.repeat(gs, 4, axis=0)
        grasp_oh = np.tile(np.array([[1, 0], [0, 1], [1, 0], [1, 0]], dtype=np.float32), (n, 1))
        insert_oh = np.tile(np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32), (n, 1))
        return np.concatenate([g_rep, grasp_oh], axis=1), np.concatenate([g_rep, insert_oh], axis=1), g_rep

    def fit(self, geom: np.ndarray, bneck: np.ndarray) -> None:
        Xg, Xi, Xc = self._build_features(geom, fit=True)
        bn = bneck.reshape(-1)
        # bottleneck (skills.py): 0=grasp_fail, 1=insert_fail, 2=close_fail, 3=success/none
        y_g = (bn > 0).astype(np.int64)
        self.clf_g.fit(Xg, y_g)

        mask_i = bn > 0
        y_i = (bn[mask_i] > 1).astype(np.int64)
        self.clf_i.fit(Xi[mask_i], y_i)

        mask_c = bn >= 2
        y_c = (bn[mask_c] == 3).astype(np.int64)
        self.clf_c.fit(Xc[mask_c], y_c)

    def predict(self, geom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(geom)
        Xg, Xi, Xc = self._build_features(geom, fit=False)
        pg = self.clf_g.predict_proba(Xg)[:, 1]
        pi = self.clf_i.predict_proba(Xi)[:, 1]
        pc = self.clf_c.predict_proba(Xc)[:, 1]
        prod = np.array([stap_style_chain_product(np.array([g, i, c])) for g, i, c in zip(pg, pi, pc)], dtype=np.float32)
        # Bottleneck hazard probs: [0:grasp_fail, 1:insert_fail, 2:close_fail, 3:success]
        haz = np.stack([1.0 - pg, pg * (1.0 - pi), pg * pi * (1.0 - pc), pg * pi * pc], axis=1)
        return prod.reshape(n, 4), haz.argmax(axis=1).reshape(n, 4)


def _predict_heuristic_vpre(geom: np.ndarray, mode: str) -> np.ndarray:
    probs = np.zeros((len(geom), 4), dtype=np.float32)
    for i, g in enumerate(geom):
        obj_ext = g[:3]
        obj_z_max = float(g[3])
        clr_est = float(g[7])
        has_lip = bool(g[9] > 0.5) if mode in ("obb", "swept") else False
        obs_col = bool(g[10] > 0.35 or g[11] > 0.35 or g[12] > 0.25) if mode == "swept" else False
        d = heuristic_vpre_scores(obj_ext, obj_z_max, clr_est, has_lip=has_lip, observed_swept_collision=obs_col)
        probs[i] = [d[c] for c in SKILL_CHAINS]
    return probs


# ----------------------------------------------------------------------
# E2 Evaluation Metrics
# ----------------------------------------------------------------------


def evaluate_vpre_predictions(
    probs: np.ndarray,
    y_succ: np.ndarray,
    y_bneck: np.ndarray | None = None,
    pred_bneck: np.ndarray | None = None,
    tau: float = 0.45,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute full Track B (E2) metrics + per-scene binary execution outcomes."""
    n = len(y_succ)
    row = np.arange(n)
    best_c = probs.argmax(axis=1)
    max_p = probs.max(axis=1)
    abstain = max_p < tau

    exec_outcome = np.where(abstain, 0.0, y_succ[row, best_c]).astype(np.float32)
    argmax_outcome = y_succ[row, best_c].astype(np.float32)
    oracle_outcome = y_succ.max(axis=1).astype(np.float32)

    top1_exec = float(np.mean(exec_outcome))
    top1_argmax = float(np.mean(argmax_outcome))
    oracle_best = float(np.mean(oracle_outcome))
    regret = float(oracle_best - top1_exec)

    # Pairwise ranking across feasible vs infeasible chains inside same scene
    pair_ok = []
    for i in range(n):
        pos = np.where(y_succ[i] > 0.5)[0]
        neg = np.where(y_succ[i] < 0.5)[0]
        for c1 in pos:
            for c2 in neg:
                pair_ok.append(float(probs[i, c1] > probs[i, c2]))
    rank_acc = float(np.mean(pair_ok)) if pair_ok else 0.0

    y_flat = y_succ.ravel().astype(np.int64)
    p_flat = np.clip(probs.ravel(), 1e-6, 1.0 - 1e-6)
    auroc = float(roc_auc_score(y_flat, p_flat)) if len(np.unique(y_flat)) > 1 else 0.5
    auprc = float(average_precision_score(y_flat, p_flat)) if y_flat.sum() > 0 else 0.0

    gt_none = (y_succ.sum(axis=1) == 0).astype(np.int64)
    nf_f1 = float(f1_score(gt_none, abstain.astype(np.int64), zero_division=0)) if (gt_none.sum() > 0 or abstain.sum() > 0) else 1.0

    bneck_acc = None
    if y_bneck is not None and pred_bneck is not None:
        bneck_acc = round(float(np.mean(pred_bneck.ravel() == y_bneck.ravel())), 4)

    ece = compute_ece(np.stack([1.0 - p_flat, p_flat], axis=1), y_flat)

    metrics = {
        "top1_executed_success": round(top1_exec, 4),
        "top1_argmax_success": round(top1_argmax, 4),
        "oracle_best_success": round(oracle_best, 4),
        "regret_vs_oracle": round(regret, 4),
        "pairwise_ranking_acc": round(rank_acc, 4),
        "candidate_auroc": round(auroc, 4),
        "candidate_auprc": round(auprc, 4),
        "bottleneck_stage_acc": bneck_acc,
        "no_feasible_chain_f1": round(nf_f1, 4),
        "ece": round(ece, 4),
    }
    return metrics, exec_outcome


# ----------------------------------------------------------------------
# Main Stage 2B Execution
# ----------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    CKPT_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2B] Device={device} | Seeds={SEEDS}", flush=True)

    # Load splits
    e1_tr = _load_npz("e1_vpost_S0_train.npz")
    e1_va = _load_npz("e1_vpost_S0_val.npz")
    e1_tests = {sp: _load_npz(f"e1_vpost_{sp}.npz") for sp in TEST_SPLITS}

    e2_tr = _load_npz("e2_vpre_S0_train.npz")
    e2_va = _load_npz("e2_vpre_S0_val.npz")
    e2_tests = {sp: _load_npz(f"e2_vpre_{sp}.npz") for sp in TEST_SPLITS}

    e1_split_counts = {
        sp: {
            "total": int(len(d["y_diag"])),
            "identifiable": int(d["identifiable"].sum()),
            "unidentifiable": int((~d["identifiable"]).sum()),
        }
        for sp, d in [("S0_train", e1_tr), ("S0_val", e1_va), *e1_tests.items()]
    }
    print("[Stage 2B] E1 counts:", json.dumps(e1_split_counts), flush=True)

    va1_mask = e1_va["identifiable"].astype(bool)
    e1_va_id = {k: e1_va[k][va1_mask] for k in e1_va}
    tr1_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag", "y_evt", "y_rel", "y_term", "y_suff")
    ev1_keys = ("patches", "meta", "edges", "node_disp", "proprio", "skill_id", "y_diag")
    tr1_gpu = _to_gpu(e1_tr, tr1_keys, device)
    va1_gpu = _to_gpu(e1_va_id, ev1_keys, device)
    e1_tests_gpu = {}
    e1_ident_masks = {}
    for sp, d in e1_tests.items():
        m = d["identifiable"].astype(bool)
        e1_ident_masks[sp] = m
        sub = {k: d[k][m] for k in ev1_keys}
        e1_tests_gpu[sp] = _to_gpu(sub, ev1_keys, device)

    e2_keys = ("patches_0", "meta_0", "edges_0", "chain_success", "chain_bottleneck")
    tr2_gpu = _to_gpu(e2_tr, e2_keys, device)
    va2_gpu = _to_gpu(e2_va, e2_keys, device)
    e2_tests_gpu = {sp: _to_gpu(d, e2_keys, device) for sp, d in e2_tests.items()}

    # 1. Jointly train unified VisPhysNet (3 seeds)
    print("[Stage 2B] Training unified VisPhysNet across 3 seeds...", flush=True)
    vp_bundles: list[dict[str, Any]] = []
    for s in SEEDS:
        t_seed = time.perf_counter()
        b = train_joint_visphys(
            tr1_gpu, va1_gpu, e1_va_id["y_diag"],
            tr2_gpu, va2_gpu, e2_va["chain_success"],
            device=device, seed=s, mode="full", epochs=55,
        )
        vp_bundles.append(b)
        torch.save({
            "state_dict": b["model_vpost"].state_dict(),
            "temp_vpost": b["temp_vpost"],
            "temp_vpre": b["temp_vpre"],
            "tau_vpre": b["tau_vpre"],
            "seed": s,
        }, CKPT_DIR / f"visphys_seed{s}.pt")
        print(
            f"  seed={s}: T_vpost={b['temp_vpost']:.3f}, T_vpre={b['temp_vpre']:.3f}, "
            f"tau_vpre={b['tau_vpre']:.3f} ({time.perf_counter() - t_seed:.1f}s)",
            flush=True,
        )

    # Median seed on S2_geom E1 macro_f1 for paired tests & G0
    s2_f1s = []
    for b in vp_bundles:
        p, _ = _predict_vpost_gpu(b["model_vpost"], e1_tests_gpu["S2_geom"], b["temp_vpost"])
        m_id = e1_ident_masks["S2_geom"]
        met = evaluate_vpost_predictions(p, e1_tests["S2_geom"]["y_diag"][m_id], e1_tests["S2_geom"]["pair_id"][m_id].tolist())
        s2_f1s.append(met["macro_f1"])
    med_seed_idx = int(np.argsort(s2_f1s)[1])
    rep_bundle = vp_bundles[med_seed_idx]

    # 2. Gate G0 Integrity Audits
    probe_ep = generate_counterfactual_pair("P1_endstop_vs_jam", 0, "S2_geom", np.random.default_rng(777))[0]

    def _single_pred(seq: list[Any]) -> np.ndarray:
        f = featurize_interaction_sequence(seq, n_pts=128)
        ds = {
            "patches": torch.from_numpy(f["patches_seq"][None, ...]).to(device),
            "meta": torch.from_numpy(f["meta_seq"][None, ...]).to(device),
            "edges": torch.from_numpy(f["edges_seq"][None, ...]).to(device),
            "node_disp": torch.from_numpy(f["node_disp"][None, ...]).to(device),
            "proprio": torch.from_numpy(f["proprio"][None, ...]).to(device),
            "skill_id": torch.tensor([f["skill_id"]], dtype=torch.long, device=device),
            "y_diag": torch.zeros(1, dtype=torch.long, device=device),
        }
        return _predict_vpost_gpu(rep_bundle["model_vpost"], ds, rep_bundle["temp_vpost"])[0][0]

    g0_replay = run_observation_replay_test(probe_ep.obs_seq, _single_pred)
    g0_invar = run_privileged_state_invariance_test(probe_ep.obs_seq, probe_ep.gt, _single_pred)

    meta_clf = TabularVerifierWrapper("histgbdt", seed=42)
    meta_clf.fit(e1_tr["meta_vec"], e1_tr["y_diag"])

    # 3. Track A (E1 V_post) - ALL 13 Systems across ALL 6 splits
    print("[Stage 2B] Evaluating Track A (E1 V_post, 13 systems x 6 splits)...", flush=True)
    maj_cls = int(np.bincount(e1_tr["y_diag"]).argmax())
    b3_clf = TabularVerifierWrapper("histgbdt", seed=42)
    b3_cols = [0, 5, 11, 12, 14, 15, 28]
    b3_clf.fit(e1_tr["eng"][:, b3_cols], e1_tr["y_diag"])

    b5_gbdt = TabularVerifierWrapper("histgbdt", seed=42)
    b5_gbdt.fit(e1_tr["eng"], e1_tr["y_diag"])

    b5_mlp = TabularVerifierWrapper("mlp", seed=42)
    b5_mlp.fit(e1_tr["eng"], e1_tr["y_diag"])

    rgb_tr = torch.from_numpy(np.delete(e1_tr["rgbd"], [3, 7, 11, 15], axis=1)).to(device)
    rgb_va = torch.from_numpy(np.delete(e1_va_id["rgbd"], [3, 7, 11, 15], axis=1)).to(device)
    b6_cnn = _train_torch_cls(RGBD2FrameCNN(in_channels=12), [rgb_tr], tr1_gpu["y_diag"], [rgb_va], va1_gpu["y_diag"], device)

    rgbd_tr = torch.from_numpy(e1_tr["rgbd"]).to(device)
    rgbd_va = torch.from_numpy(e1_va_id["rgbd"]).to(device)
    b7_cnn = _train_torch_cls(RGBD2FrameCNN(in_channels=16), [rgbd_tr], tr1_gpu["y_diag"], [rgbd_va], va1_gpu["y_diag"], device)

    b8_pn = _train_torch_cls(
        GenericPointNetBaseline(),
        [tr1_gpu["patches"], tr1_gpu["meta"], tr1_gpu["proprio"]],
        tr1_gpu["y_diag"],
        [va1_gpu["patches"], va1_gpu["meta"], va1_gpu["proprio"]],
        va1_gpu["y_diag"],
        device,
    )

    e1_results: dict[str, dict[str, Any]] = {}
    e1_split_probs_s2: dict[str, np.ndarray] = {}
    e1_split_probs_s5: dict[str, np.ndarray] = {}
    meta_veto_by_split: dict[str, bool] = {}

    for sp in TEST_SPLITS:
        d = e1_tests[sp]
        m = e1_ident_masks[sp]
        y_sp = d["y_diag"][m]
        pids = d["pair_id"][m].tolist()
        eng = d["eng"][m]
        sk = d["skill"][m].tolist()

        res_sp: dict[str, Any] = {}
        probs_sp: dict[str, np.ndarray] = {}

        # B0..B5
        p0 = np.eye(5, dtype=np.float32)[np.full(len(y_sp), maj_cls)]
        p1 = np.eye(5, dtype=np.float32)[[controller_only_predict(eng[i, 28] > 0.5, sk[i]) for i in range(len(y_sp))]]
        p2 = np.eye(5, dtype=np.float32)[[target_disp_threshold_predict(eng[i, 0], eng[i, 5], eng[i, 28] > 0.5) for i in range(len(y_sp))]]
        p3 = b3_clf.predict_proba(eng[:, b3_cols])
        p4 = np.eye(5, dtype=np.float32)[[dimure_style_heuristic_predict(eng[i], sk[i]) for i in range(len(y_sp))]]
        p5g = b5_gbdt.predict_proba(eng)
        p5m = b5_mlp.predict_proba(eng)

        b6_cnn.eval()
        b7_cnn.eval()
        b8_pn.eval()
        with torch.no_grad():
            rgb_sp = torch.from_numpy(np.delete(d["rgbd"][m], [3, 7, 11, 15], axis=1)).to(device)
            rgbd_sp = torch.from_numpy(d["rgbd"][m]).to(device)
            p6 = F.softmax(b6_cnn(rgb_sp), dim=-1).cpu().numpy()
            p7 = F.softmax(b7_cnn(rgbd_sp), dim=-1).cpu().numpy()
            g_sp = e1_tests_gpu[sp]
            p8 = F.softmax(b8_pn(g_sp["patches"], g_sp["meta"], g_sp["proprio"]), dim=-1).cpu().numpy()

        p_meta = meta_clf.predict_proba(d["meta_vec"][m])
        p_orac = np.eye(5, dtype=np.float32)[y_sp]

        seed_mets = []
        seed_p_vp = []
        for idx_s, b in enumerate(vp_bundles):
            pv, _ = _predict_vpost_gpu(b["model_vpost"], e1_tests_gpu[sp], b["temp_vpost"])
            sf = _predict_vpost_suff_gpu(b["model_vpost"], e1_tests_gpu[sp])
            seed_mets.append(evaluate_vpost_predictions(pv, y_sp, pids, sf))
            seed_p_vp.append(pv)

        p_vp_rep = seed_p_vp[med_seed_idx]

        probs_sp = {
            "B0_Majority": p0,
            "B1_ControllerOnly": p1,
            "B2_TargetDispThresh": p2,
            "B3_CoMotionResidual": p3,
            "B4_DiMuReStyle": p4,
            "B5_HistGBDT_3DFeat": p5g,
            "B5_MLP_3DFeat": p5m,
            "B6_RGB2FrameCNN": p6,
            "B7_RGBD2FrameCNN": p7,
            "B8_GenericPointNet": p8,
            "MetadataOnly_Control": p_meta,
            "B11_Oracle": p_orac,
        }
        for name, pr in probs_sp.items():
            res_sp[name] = evaluate_vpost_predictions(pr, y_sp, pids)
        res_sp["B10_VisPhysNet_Ours_3SeedMean"] = _aggregate_seed_metrics(seed_mets)
        res_sp["B10_VisPhysNet_Ours_MedianSeed"] = seed_mets[med_seed_idx]
        probs_sp["B10_VisPhysNet_Ours"] = p_vp_rep

        meta_veto_by_split[sp] = bool(
            (res_sp["MetadataOnly_Control"]["accuracy"] <= 0.58)
            and ((res_sp["MetadataOnly_Control"]["matched_pair_acc"] or 0.0) <= 0.28)
        )
        e1_results[sp] = res_sp
        if sp == "S2_geom":
            e1_split_probs_s2 = probs_sp
        elif sp == "S5_sensor":
            e1_split_probs_s5 = probs_sp

    # Per-pair breakdown on S2_geom
    d_s2 = e1_tests["S2_geom"]
    m_s2 = e1_ident_masks["S2_geom"]
    y_s2 = d_s2["y_diag"][m_s2]
    pids_s2 = d_s2["pair_id"][m_s2].tolist()
    ptypes_s2 = d_s2["pair_type"][m_s2].tolist()
    per_pair_s2: dict[str, Any] = {}
    for pt in PAIR_TYPES:
        idx = [i for i, x in enumerate(ptypes_s2) if x == pt]
        if idx:
            sub_y = y_s2[idx]
            sub_p = [pids_s2[i] for i in idx]
            per_pair_s2[pt] = {}
            for mn in ("MetadataOnly_Control", "B4_DiMuReStyle", "B5_HistGBDT_3DFeat", "B5_MLP_3DFeat", "B7_RGBD2FrameCNN", "B8_GenericPointNet", "B10_VisPhysNet_Ours"):
                sm = evaluate_vpost_predictions(e1_split_probs_s2[mn][idx], sub_y, sub_p)
                per_pair_s2[pt][mn] = {"acc": sm["accuracy"], "pair_acc": sm["matched_pair_acc"]}

    # Paired stats E1 on S2_geom & S5_sensor
    def _e1_stats(probs_map: dict[str, np.ndarray], y_true: np.ndarray) -> dict[str, Any]:
        vp_c = (probs_map["B10_VisPhysNet_Ours"].argmax(axis=1) == y_true).astype(np.int32)
        out_st = {}
        for cmp_name in ("B5_MLP_3DFeat", "B5_HistGBDT_3DFeat", "B7_RGBD2FrameCNN", "B8_GenericPointNet", "B4_DiMuReStyle"):
            oc = (probs_map[cmp_name].argmax(axis=1) == y_true).astype(np.int32)
            out_st[f"vs_{cmp_name}"] = {
                "acc_bootstrap_95ci": paired_bootstrap_ci(vp_c, oc),
                "mcnemar_p": round(mcnemar_pvalue(vp_c, oc), 6),
            }
        return out_st

    e1_stats_s2 = _e1_stats(e1_split_probs_s2, e1_tests["S2_geom"]["y_diag"][e1_ident_masks["S2_geom"]])
    e1_stats_s5 = _e1_stats(e1_split_probs_s5, e1_tests["S5_sensor"]["y_diag"][e1_ident_masks["S5_sensor"]])

    # Best non-oracle baseline on S2_geom E1
    s2_non_ours = {
        k: v for k, v in e1_results["S2_geom"].items()
        if not k.startswith("B10_") and k not in ("MetadataOnly_Control", "B11_Oracle")
    }
    best_e1_f1 = max(v["macro_f1"] for v in s2_non_ours.values())
    best_e1_pair = max((v["matched_pair_acc"] or 0.0) for v in s2_non_ours.values())
    g2_f1_pp = round((e1_results["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"] - best_e1_f1) * 100.0, 2)
    g2_pair_pp = round((e1_results["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["matched_pair_acc"] - best_e1_pair) * 100.0, 2)

    e1_out = {
        "wall_sec_so_far": round(time.perf_counter() - t0, 2),
        "split_counts": e1_split_counts,
        "gates": {
            "G0_observation_replay": g0_replay["passed"],
            "G0_privileged_invariance": g0_invar["passed"],
            "G0_metadata_veto_all_splits": all(meta_veto_by_split.values()),
            "G0_metadata_veto_per_split": meta_veto_by_split,
            "G1_identifiable_s2_f1": e1_results["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"],
            "G1_passed": bool(e1_results["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"]["macro_f1"] >= 0.90),
            "G2_f1_gain_over_best_baseline_pp": g2_f1_pp,
            "G2_pair_gain_over_best_baseline_pp": g2_pair_pp,
            "G2_passed": bool(g2_f1_pp >= 4.5 and g2_pair_pp >= 8.0),
        },
        "metrics_by_split": e1_results,
        "per_pair_breakdown_s2_geom": per_pair_s2,
        "paired_stats_s2_geom": e1_stats_s2,
        "paired_stats_s5_sensor": e1_stats_s5,
    }
    (RES_DIR / "stage2b_e1_vpost.json").write_text(json.dumps(e1_out, indent=2), encoding="utf-8")
    print("[Stage 2B] Saved results/stage2b_e1_vpost.json", flush=True)

    # 4. Track B (E2 V_pre) - ALL 8 Systems across ALL 6 splits
    print("[Stage 2B] Training & evaluating Track B (E2 V_pre, 8 systems x 6 splits)...", flush=True)

    # Train STAP_ChainProduct
    stap_model = STAPChainProductModel(seed=42)
    stap_model.fit(e2_tr["geom_feat"], e2_tr["chain_bottleneck"])
    stap_va_p, _ = stap_model.predict(e2_va["geom_feat"])
    tau_stap = _tune_tau_vpre(stap_va_p, e2_va["chain_success"])

    # Heuristic baselines tau tuning on S0_val
    tau_h = _tune_tau_vpre(_predict_heuristic_vpre(e2_va["geom_feat"], "height"), e2_va["chain_success"])
    tau_obb = _tune_tau_vpre(_predict_heuristic_vpre(e2_va["geom_feat"], "obb"), e2_va["chain_success"])
    tau_swept = _tune_tau_vpre(_predict_heuristic_vpre(e2_va["geom_feat"], "swept"), e2_va["chain_success"])

    # Train NonRelational_ChainMLP (PyTorch with BCE + CE(bottleneck) + pairwise ranking)
    geom_scaler = StandardScaler()
    g_tr_s = geom_scaler.fit_transform(e2_tr["geom_feat"]).astype(np.float32)
    g_va_s = geom_scaler.transform(e2_va["geom_feat"]).astype(np.float32)

    def _expand_geom_torch(gs: np.ndarray) -> torch.Tensor:
        n = len(gs)
        eye4 = np.eye(4, dtype=np.float32)
        x = np.stack([np.concatenate([gs, np.broadcast_to(eye4[c], (n, 4))], axis=1) for c in range(4)], axis=1)
        return torch.from_numpy(x).to(device)

    nr_tr_x = _expand_geom_torch(g_tr_s)
    nr_va_x = _expand_geom_torch(g_va_s)
    torch.manual_seed(42)
    nr_mlp = NonRelationalChainMLP(in_dim=20).to(device)
    opt_nr = torch.optim.AdamW(nr_mlp.parameters(), lr=1e-3, weight_decay=3e-4)
    best_nr_l, best_nr_s = 1e9, None
    n2_tr = len(e2_tr["chain_success"])
    for ep in range(60):
        nr_mlp.train()
        perm = torch.randperm(n2_tr, device=device)
        for i in range(0, n2_tr, 16):
            idx = perm[i:i + 16]
            bs = len(idx)
            opt_nr.zero_grad()
            ls, lb = nr_mlp(nr_tr_x[idx].reshape(bs * 4, 20))
            ls = ls.reshape(bs, 4)
            ys = tr2_gpu["chain_success"][idx]
            yb = tr2_gpu["chain_bottleneck"][idx].reshape(bs * 4)
            diff = ls.unsqueeze(2) - ls.unsqueeze(1)
            pm = ((ys.unsqueeze(2) > 0.5) & (ys.unsqueeze(1) < 0.5)).float()
            l_rank = (F.softplus(-diff) * pm).sum() / pm.sum().clamp(min=1.0)
            loss = F.binary_cross_entropy_with_logits(ls, ys) + 0.30 * F.cross_entropy(lb, yb) + 0.25 * l_rank
            loss.backward()
            opt_nr.step()
        if (ep + 1) % 3 == 0 or ep == 59:
            nr_mlp.eval()
            with torch.no_grad():
                vl, _ = nr_mlp(nr_va_x.reshape(-1, 20))
                vl = vl.reshape(-1, 4)
                vloss = float(F.binary_cross_entropy_with_logits(vl, va2_gpu["chain_success"]).item())
                if vloss < best_nr_l:
                    best_nr_l = vloss
                    best_nr_s = {k: v.detach().cpu().clone() for k, v in nr_mlp.state_dict().items()}
    if best_nr_s is not None:
        nr_mlp.load_state_dict(best_nr_s)
    nr_mlp.eval()
    with torch.no_grad():
        nr_va_lg, _ = nr_mlp(nr_va_x.reshape(-1, 20))
        nr_va_lg = nr_va_lg.reshape(-1, 4).cpu().numpy()
    temp_nr = _fit_temp_binary(nr_va_lg, e2_va["chain_success"])
    tau_nr = _tune_tau_vpre(1.0 / (1.0 + np.exp(-nr_va_lg / temp_nr)), e2_va["chain_success"])

    # Train PerSkill_PointNet_LiangStyle
    torch.manual_seed(42)
    ps_pn = PerSkillPointNetVpre(dim=128).to(device)
    opt_ps = torch.optim.AdamW(ps_pn.parameters(), lr=1e-3, weight_decay=3e-4)
    best_ps_l, best_ps_s = 1e9, None
    for ep in range(60):
        ps_pn.train()
        perm = torch.randperm(n2_tr, device=device)
        for i in range(0, n2_tr, 32):
            idx = perm[i:i + 32]
            bs = len(idx)
            opt_ps.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ls, lb = ps_pn.forward_all_chains(tr2_gpu["patches_0"][idx], tr2_gpu["meta_0"][idx])
                ys = tr2_gpu["chain_success"][idx]
                yb = tr2_gpu["chain_bottleneck"][idx].reshape(bs * 4)
                diff = ls.unsqueeze(2) - ls.unsqueeze(1)
                pm = ((ys.unsqueeze(2) > 0.5) & (ys.unsqueeze(1) < 0.5)).float()
                l_rank = (F.softplus(-diff) * pm).sum() / pm.sum().clamp(min=1.0)
                loss = F.binary_cross_entropy_with_logits(ls, ys) + 0.30 * F.cross_entropy(lb.reshape(bs * 4, 4), yb) + 0.25 * l_rank
            loss.backward()
            opt_ps.step()
        if (ep + 1) % 3 == 0 or ep == 59:
            ps_pn.eval()
            with torch.no_grad():
                nva = len(e2_va["chain_success"])
                vls = []
                for j in range(0, nva, 64):
                    ls, _ = ps_pn.forward_all_chains(va2_gpu["patches_0"][j:j + 64], va2_gpu["meta_0"][j:j + 64])
                    vls.append(ls.float())
                vl = torch.cat(vls, dim=0)
                vloss = float(F.binary_cross_entropy_with_logits(vl, va2_gpu["chain_success"]).item())
                if vloss < best_ps_l:
                    best_ps_l = vloss
                    best_ps_s = {k: v.detach().cpu().clone() for k, v in ps_pn.state_dict().items()}
    if best_ps_s is not None:
        ps_pn.load_state_dict(best_ps_s)
    ps_pn.eval()
    with torch.no_grad():
        nva = len(e2_va["chain_success"])
        vls = [ps_pn.forward_all_chains(va2_gpu["patches_0"][j:j + 64], va2_gpu["meta_0"][j:j + 64])[0].float() for j in range(0, nva, 64)]
        ps_va_lg = torch.cat(vls, dim=0).cpu().numpy()
    temp_ps = _fit_temp_binary(ps_va_lg, e2_va["chain_success"])
    tau_ps = _tune_tau_vpre(1.0 / (1.0 + np.exp(-ps_va_lg / temp_ps)), e2_va["chain_success"])

    def _eval_e2_all_models(sp_name: str, sub_idx: np.ndarray | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        d = e2_tests[sp_name]
        g_sp = e2_tests_gpu[sp_name]
        idx = np.arange(len(d["chain_success"])) if sub_idx is None else sub_idx
        ys = d["chain_success"][idx]
        yb = d["chain_bottleneck"][idx]
        geom = d["geom_feat"][idx]

        p_h = _predict_heuristic_vpre(geom, "height")
        p_obb = _predict_heuristic_vpre(geom, "obb")
        p_swp = _predict_heuristic_vpre(geom, "swept")
        p_stap, bn_stap = stap_model.predict(geom)

        nr_x = _expand_geom_torch(geom_scaler.transform(geom).astype(np.float32))
        with torch.no_grad():
            nr_lg, nr_bn = nr_mlp(nr_x.reshape(-1, 20))
            p_nr = 1.0 / (1.0 + np.exp(-nr_lg.reshape(-1, 4).cpu().numpy() / temp_nr))
            bn_nr = nr_bn.argmax(dim=-1).reshape(-1, 4).cpu().numpy()

            sub_t = torch.from_numpy(idx).long().to(device)
            p_raw = g_sp["patches_0"][sub_t]
            m_raw = g_sp["meta_0"][sub_t]
            bs = len(idx)
            ps_lgs, ps_bns = [], []
            for j in range(0, bs, 64):
                l, bn = ps_pn.forward_all_chains(p_raw[j:j + 64], m_raw[j:j + 64])
                ps_lgs.append(l.float().cpu().numpy())
                ps_bns.append(bn.argmax(dim=-1).cpu().numpy())
            p_ps = 1.0 / (1.0 + np.exp(-np.concatenate(ps_lgs, axis=0) / temp_ps))
            bn_ps = np.concatenate(ps_bns, axis=0)

        sub_gpu = {k: v[torch.from_numpy(idx).long().to(device)] for k, v in g_sp.items()}
        vp_mets, vp_outcomes = [], []
        for b in vp_bundles:
            p_vp, _, bn_vp = _predict_vpre_gpu(b["model_vpre"], sub_gpu, b["temp_vpre"])
            mv, ov = evaluate_vpre_predictions(p_vp, ys, yb, bn_vp, b["tau_vpre"])
            vp_mets.append(mv)
            vp_outcomes.append(ov)

        out_res: dict[str, Any] = {}
        out_exec: dict[str, np.ndarray] = {}

        for name, pr, bnp, tau in (
            ("HeightOnly", p_h, None, tau_h),
            ("OBB_Clearance", p_obb, None, tau_obb),
            ("Observed_SweptVolume", p_swp, None, tau_swept),
            ("PerSkill_PointNet_LiangStyle", p_ps, bn_ps, tau_ps),
            ("STAP_ChainProduct", p_stap, bn_stap, tau_stap),
            ("NonRelational_ChainMLP", p_nr, bn_nr, tau_nr),
            ("Oracle_BestChain", ys, yb, 0.5),
        ):
            m_eval, ex_out = evaluate_vpre_predictions(pr, ys, yb, bnp, tau)
            out_res[name] = m_eval
            out_exec[name] = ex_out

        out_res["VisPhysNet_Vpre_Ours_3SeedMean"] = _aggregate_seed_metrics(vp_mets)
        out_res["VisPhysNet_Vpre_Ours_MedianSeed"] = vp_mets[med_seed_idx]
        out_exec["VisPhysNet_Vpre_Ours"] = vp_outcomes[med_seed_idx]
        return out_res, out_exec

    e2_results: dict[str, Any] = {}
    s2_exec_map: dict[str, np.ndarray] = {}
    for sp in TEST_SPLITS:
        rm, ex = _eval_e2_all_models(sp)
        e2_results[sp] = rm
        if sp == "S2_geom":
            s2_exec_map = ex

    # Special hard sub-family slice: identical_bbox_concavity + lip_overhang_entry on S2_geom
    s2_sf = e2_tests["S2_geom"]["sub_family"]
    concav_idx = np.where(s2_sf == "identical_bbox_concavity")[0]
    e2_concav_res, _ = _eval_e2_all_models("S2_geom", concav_idx)
    e2_subfamily_s2 = {}
    for sf in np.unique(s2_sf):
        sf_idx = np.where(s2_sf == sf)[0]
        sf_res, _ = _eval_e2_all_models("S2_geom", sf_idx)
        e2_subfamily_s2[str(sf)] = {
            m: sf_res[m]["top1_executed_success"]
            for m in ("Observed_SweptVolume", "STAP_ChainProduct", "PerSkill_PointNet_LiangStyle", "NonRelational_ChainMLP", "VisPhysNet_Vpre_Ours_3SeedMean", "Oracle_BestChain")
        }

    # Gate G3 & Paired Stats on S2_geom
    vp_s2_succ = e2_results["S2_geom"]["VisPhysNet_Vpre_Ours_3SeedMean"]["top1_executed_success"]
    stap_s2_succ = e2_results["S2_geom"]["STAP_ChainProduct"]["top1_executed_success"]
    swp_s2_succ = e2_results["S2_geom"]["Observed_SweptVolume"]["top1_executed_success"]
    gain_stap_pp = round((vp_s2_succ - stap_s2_succ) * 100.0, 2)
    gain_swp_pp = round((vp_s2_succ - swp_s2_succ) * 100.0, 2)
    g3_passed = bool(gain_stap_pp >= 8.0 and gain_swp_pp >= 8.0)

    vp_ex_int = s2_exec_map["VisPhysNet_Vpre_Ours"].astype(np.int32)
    e2_paired_s2 = {}
    for cmp_m in ("STAP_ChainProduct", "Observed_SweptVolume", "PerSkill_PointNet_LiangStyle", "NonRelational_ChainMLP"):
        oc = s2_exec_map[cmp_m].astype(np.int32)
        e2_paired_s2[f"vs_{cmp_m}"] = {
            "top1_exec_bootstrap_95ci": paired_bootstrap_ci(vp_ex_int, oc),
            "mcnemar_p": round(mcnemar_pvalue(vp_ex_int, oc), 6),
        }

    e2_out = {
        "wall_sec_so_far": round(time.perf_counter() - t0, 2),
        "gates": {
            "G3_visphys_s2_top1_exec": vp_s2_succ,
            "G3_stap_s2_top1_exec": stap_s2_succ,
            "G3_swept_s2_top1_exec": swp_s2_succ,
            "G3_gain_over_STAP_pp": gain_stap_pp,
            "G3_gain_over_SweptVolume_pp": gain_swp_pp,
            "G3_passed": g3_passed,
        },
        "metrics_by_split": e2_results,
        "s2_identical_bbox_concavity_metrics": e2_concav_res,
        "s2_subfamily_top1_exec": e2_subfamily_s2,
        "paired_stats_s2_geom": e2_paired_s2,
    }
    (RES_DIR / "stage2b_e2_vpre.json").write_text(json.dumps(e2_out, indent=2), encoding="utf-8")
    print(f"[Stage 2B] Saved results/stage2b_e2_vpre.json | Gate G3 passed={g3_passed} (+{gain_stap_pp}pp vs STAP, +{gain_swp_pp}pp vs Swept)", flush=True)

    # 5. E5 Ablations (3 seeds each)
    del rgb_tr, rgb_va, rgbd_tr, rgbd_va, b6_cnn, b7_cnn, b8_pn, ps_pn, nr_mlp, nr_tr_x, nr_va_x
    del tr1_gpu, va1_gpu, tr2_gpu, va2_gpu, e1_tests_gpu, e2_tests_gpu, vp_bundles
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Stage 2B] Running E5 Ablations (3 seeds x 4 variants)...", flush=True)
    e5_out: dict[str, Any] = {
        "VisPhysNet_Full": {
            "E1_S2_geom": e1_results["S2_geom"]["B10_VisPhysNet_Ours_3SeedMean"],
            "E1_S5_sensor": e1_results["S5_sensor"]["B10_VisPhysNet_Ours_3SeedMean"],
            "E2_S2_geom": e2_results["S2_geom"]["VisPhysNet_Vpre_Ours_3SeedMean"],
        }
    }
    ablation_modes = (
        ("Independent_Encoders", "indep"),
        ("No_Relational_Graph", "nograph"),
        ("No_CrossSurface_Patch_Vectors", "nopatch"),
        ("TwoFrame_Only", "twoframe"),
    )
    for label, mode in ablation_modes:
        e1_tr_m = _apply_e1_ablation(e1_tr, mode)
        e1_va_m = _apply_e1_ablation(e1_va_id, mode)
        e1_s2_m = _apply_e1_ablation(e1_tests["S2_geom"], mode)
        e1_s5_m = _apply_e1_ablation(e1_tests["S5_sensor"], mode)
        e2_tr_m = _apply_e2_ablation(e2_tr, mode)
        e2_va_m = _apply_e2_ablation(e2_va, mode)
        e2_s2_m = _apply_e2_ablation(e2_tests["S2_geom"], mode)

        tr1_m_gpu = _to_gpu(e1_tr_m, tr1_keys, device)
        va1_m_gpu = _to_gpu(e1_va_m, ev1_keys, device)
        s2_1_m_gpu = _to_gpu({k: e1_s2_m[k][e1_ident_masks["S2_geom"]] for k in ev1_keys}, ev1_keys, device)
        s5_1_m_gpu = _to_gpu({k: e1_s5_m[k][e1_ident_masks["S5_sensor"]] for k in ev1_keys}, ev1_keys, device)
        tr2_m_gpu = _to_gpu(e2_tr_m, e2_keys, device)
        va2_m_gpu = _to_gpu(e2_va_m, e2_keys, device)
        s2_2_m_gpu = _to_gpu(e2_s2_m, e2_keys, device)

        e1_s2_seeds, e1_s5_seeds, e2_s2_seeds = [], [], []
        for s in SEEDS:
            bm = train_joint_visphys(
                tr1_m_gpu, va1_m_gpu, e1_va_m["y_diag"],
                tr2_m_gpu, va2_m_gpu, e2_va_m["chain_success"],
                device=device, seed=s, mode=mode, epochs=55,
            )
            p_s2, _ = _predict_vpost_gpu(bm["model_vpost"], s2_1_m_gpu, bm["temp_vpost"])
            sf_s2 = _predict_vpost_suff_gpu(bm["model_vpost"], s2_1_m_gpu)
            m_s2_id = e1_ident_masks["S2_geom"]
            e1_s2_seeds.append(evaluate_vpost_predictions(
                p_s2, e1_s2_m["y_diag"][m_s2_id], e1_s2_m["pair_id"][m_s2_id].tolist(), sf_s2,
            ))

            p_s5, _ = _predict_vpost_gpu(bm["model_vpost"], s5_1_m_gpu, bm["temp_vpost"])
            sf_s5 = _predict_vpost_suff_gpu(bm["model_vpost"], s5_1_m_gpu)
            m_s5_id = e1_ident_masks["S5_sensor"]
            e1_s5_seeds.append(evaluate_vpost_predictions(
                p_s5, e1_s5_m["y_diag"][m_s5_id], e1_s5_m["pair_id"][m_s5_id].tolist(), sf_s5,
            ))

            p_e2, _, bn_e2 = _predict_vpre_gpu(bm["model_vpre"], s2_2_m_gpu, bm["temp_vpre"])
            e2_met, _ = evaluate_vpre_predictions(
                p_e2, e2_s2_m["chain_success"], e2_s2_m["chain_bottleneck"], bn_e2, bm["tau_vpre"],
            )
            e2_s2_seeds.append(e2_met)

        e5_out[label] = {
            "E1_S2_geom": _aggregate_seed_metrics(e1_s2_seeds),
            "E1_S5_sensor": _aggregate_seed_metrics(e1_s5_seeds),
            "E2_S2_geom": _aggregate_seed_metrics(e2_s2_seeds),
        }
        print(
            f"  [E5] {label:32s}: E1_S2 F1={e5_out[label]['E1_S2_geom']['macro_f1']} | "
            f"E2_S2 exec={e5_out[label]['E2_S2_geom']['top1_executed_success']}",
            flush=True,
        )

    final_e5 = {
        "wall_sec_total": round(time.perf_counter() - t0, 2),
        "ablations": e5_out,
    }
    (RES_DIR / "stage2b_e5_ablations.json").write_text(json.dumps(final_e5, indent=2), encoding="utf-8")
    print(f"[Stage 2B] ALL DONE in {final_e5['wall_sec_total']}s", flush=True)


if __name__ == "__main__":
    main()
