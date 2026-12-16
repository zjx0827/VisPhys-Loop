"""VisPhysNet: Shared 3D point-patch & task-conditioned relational graph network."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from visphys.perception.relational_graph import NUM_NODES
from visphys.types import (
    DIAGNOSTIC_CLASSES,
    EVENT_CLASSES,
    RELATION_CLASSES,
    SKILL_CHAINS,
    TERMINATION_CLASSES,
)


class PointPatchEncoder(nn.Module):
    """Lightweight PointNet++/EdgeConv-style local surface encoder over (xyz, normal) patches."""

    def __init__(self, in_dim: int = 12, hid_dim: int = 128) -> None:
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
        )
        # Local multi-scale context via residual concatenation with global patch summary
        self.mlp2 = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
        )
        self.meta_proj = nn.Sequential(
            nn.Linear(10, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, hid_dim),
        )

    def forward(self, patches: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        """
        patches: (..., N_pts, 6)
        meta: (..., 10)
        returns: (..., hid_dim)
        """
        f = self.mlp1(patches)  # (..., P, D)
        g_max = f.max(dim=-2).values
        g_exp = g_max.unsqueeze(-2).expand_as(f)
        f2 = self.mlp2(torch.cat([f, g_exp], dim=-1))
        pooled = 0.5 * f2.max(dim=-2).values + 0.5 * f2.mean(dim=-2)
        has_pts = meta[..., 7:8]
        return pooled * has_pts + self.meta_proj(meta)


class EdgeConditionedGraphLayer(nn.Module):
    """Relational Graph Transformer layer over G_t = (V_t, E_t) with directed edge bias."""

    def __init__(self, dim: int = 128, edge_dim: int = 12, n_heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.edge_attn = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.edge_msg = nn.Sequential(
            nn.Linear(edge_dim, dim),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, D)
        edges: (B, N, N, E)
        """
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, N, H, Hd)
        q = q.permute(0, 2, 1, 3)  # (B, H, N, Hd)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        e_bias = self.edge_attn(edges).permute(0, 3, 1, 2)  # (B, H, N, N)
        attn = F.softmax(attn + e_bias, dim=-1)

        msg = torch.matmul(attn, v).permute(0, 2, 1, 3).reshape(b, n, d)
        # Aggregate edge geometry directly into node update weighted by attn mean
        attn_mean = attn.mean(dim=1).unsqueeze(-1)  # (B, N, N, 1)
        e_upd = (attn_mean * self.edge_msg(edges)).sum(dim=2)  # (B, N, D)

        x = x + self.out_proj(msg + 0.5 * e_upd)
        x = x + self.ffn(self.norm2(x))
        return x


class VisPhysNet(nn.Module):
    """Unified Shared Relational Graph Model for V_post and V_pre."""

    def __init__(self, dim: int = 128, n_skills: int = 8, edge_dim: int = 12) -> None:
        super().__init__()
        self.dim = dim
        self.patch_enc = PointPatchEncoder(in_dim=12, hid_dim=dim)
        self.node_role_emb = nn.Embedding(NUM_NODES, dim)
        self.graph_layers = nn.ModuleList([
            EdgeConditionedGraphLayer(dim=dim, edge_dim=edge_dim, n_heads=4),
            EdgeConditionedGraphLayer(dim=dim, edge_dim=edge_dim, n_heads=4),
        ])

        # Temporal & proprioceptive fusion for V_post
        self.skill_emb = nn.Embedding(n_skills, 32)
        self.proprio_enc = nn.Sequential(
            nn.Linear(16, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.node_temp_proj = nn.Sequential(
            nn.Linear(dim * 3 + 8, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.edge_temp_enc = nn.Sequential(
            nn.Linear(NUM_NODES * NUM_NODES * edge_dim * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        vpost_in = NUM_NODES * 48 + 128 + 64 + 32
        self.vpost_trunk = nn.Sequential(
            nn.Linear(vpost_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.head_diag = nn.Linear(192, len(DIAGNOSTIC_CLASSES))
        self.head_event = nn.Linear(192, len(EVENT_CLASSES))
        self.head_rel = nn.Linear(192, len(RELATION_CLASSES))
        self.head_term = nn.Linear(192, len(TERMINATION_CLASSES))
        self.head_suff = nn.Linear(192, 1)  # logit for SUFFICIENT vs INSUFFICIENT_EVIDENCE

        # Pre-execution skill-chain feasibility head (V_pre) via chain-conditioned cross-attention
        self.chain_emb = nn.Embedding(len(SKILL_CHAINS), dim)
        self.vpre_key = nn.Linear(dim, dim)
        self.vpre_val = nn.Linear(dim, dim)
        self.vpre_head = nn.Sequential(
            nn.Linear(dim * 6, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.head_chain_succ = nn.Linear(128, 1)
        self.head_bottleneck = nn.Linear(128, 4)  # 0:grasp, 1:insert, 2:release/closure, 3:none

    def encode_graph(self, patches: torch.Tensor, meta: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """Encode one graph snapshot: (B, N, P, 12), (B, N, 10), (B, N, N, 12) -> (B, N, D)."""
        b, n, _, _ = patches.shape
        node_x = self.patch_enc(patches, meta)
        roles = torch.arange(n, device=patches.device).unsqueeze(0).expand(b, n)
        node_x = node_x + self.node_role_emb(roles)
        for layer in self.graph_layers:
            node_x = layer(node_x, edges)
        return node_x

    def forward_vpost(
        self,
        patches_seq: torch.Tensor,  # (B, T, N, P, 12)
        meta_seq: torch.Tensor,     # (B, T, N, 10)
        edges_seq: torch.Tensor,    # (B, T, N, N, 12)
        node_disp: torch.Tensor,    # (B, N, 8)
        proprio_feat: torch.Tensor, # (B, 16)
        skill_id: torch.Tensor,     # (B,)
    ) -> dict[str, torch.Tensor]:
        b, t, n, p, c = patches_seq.shape
        g_all = self.encode_graph(
            patches_seq.reshape(b * t, n, p, c),
            meta_seq.reshape(b * t, n, -1),
            edges_seq.reshape(b * t, n, n, -1),
        ).reshape(b, t, n, self.dim)
        g0, g1, g2 = g_all[:, 0], g_all[:, t // 2], g_all[:, -1]
        nt = torch.cat([g2, g2 - g0, g2 - g1, node_disp], dim=-1)
        role_temp = self.node_temp_proj(nt).reshape(b, -1)

        et_cat = torch.cat([
            edges_seq[:, -1],
            edges_seq[:, -1] - edges_seq[:, 0],
            edges_seq[:, -1] - edges_seq[:, t // 2],
        ], dim=-1).reshape(b, -1)
        ef = self.edge_temp_enc(et_cat)
        pf = self.proprio_enc(proprio_feat)
        sf = self.skill_emb(skill_id)

        h = self.vpost_trunk(torch.cat([role_temp, ef, pf, sf], dim=-1))
        return {
            "diag": self.head_diag(h),
            "event": self.head_event(h),
            "relation": self.head_rel(h),
            "termination": self.head_term(h),
            "sufficiency": self.head_suff(h).squeeze(-1),
        }

    def forward_vpre(
        self,
        patches_0: torch.Tensor,  # (B, N, P, 12)
        meta_0: torch.Tensor,     # (B, N, 10)
        edges_0: torch.Tensor,    # (B, N, N, 12)
        chain_id: torch.Tensor,   # (B,)
    ) -> dict[str, torch.Tensor]:
        g0 = self.encode_graph(patches_0, meta_0, edges_0)
        cq = self.chain_emb(chain_id)
        attn = F.softmax(torch.einsum("bd,bnd->bn", cq, self.vpre_key(g0)) / (self.dim ** 0.5), dim=-1)
        ctx = torch.einsum("bn,bnd->bd", attn, self.vpre_val(g0))
        h = self.vpre_head(torch.cat([ctx, g0[:, 0], g0[:, 1], g0[:, 3], g0[:, 5], cq], dim=-1))
        return {
            "success_logit": self.head_chain_succ(h).squeeze(-1),
            "bottleneck": self.head_bottleneck(h),
        }

    def forward_vpre_all_chains(
        self,
        patches_0: torch.Tensor,  # (B, N, P, 12)
        meta_0: torch.Tensor,     # (B, N, 10)
        edges_0: torch.Tensor,    # (B, N, N, 12)
    ) -> dict[str, torch.Tensor]:
        """Score all candidate skill chains in parallel with a single encode_graph pass."""
        b = patches_0.shape[0]
        n_chains = len(SKILL_CHAINS)
        g0 = self.encode_graph(patches_0, meta_0, edges_0)
        cids = torch.arange(n_chains, device=patches_0.device)
        cq = self.chain_emb(cids).unsqueeze(0).expand(b, n_chains, -1)
        attn = F.softmax(torch.einsum("bcd,bnd->bcn", cq, self.vpre_key(g0)) / (self.dim ** 0.5), dim=-1)
        ctx = torch.einsum("bcn,bnd->bcd", attn, self.vpre_val(g0))
        g_key = torch.cat([g0[:, 0], g0[:, 1], g0[:, 3], g0[:, 5]], dim=-1).unsqueeze(1).expand(b, n_chains, -1)
        h = self.vpre_head(torch.cat([ctx, g_key, cq], dim=-1))
        return {
            "success_logit": self.head_chain_succ(h).squeeze(-1),
            "bottleneck": self.head_bottleneck(h),
        }


class GenericPointNetBaseline(nn.Module):
    """B8 Baseline: Generic flat scene point-cloud classifier without relational graph G_t."""

    def __init__(self, n_classes: int = 5, dim: int = 128) -> None:
        super().__init__()
        self.enc = PointPatchEncoder(in_dim=6, hid_dim=dim)
        self.head = nn.Sequential(
            nn.Linear(dim * 2 + 16, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, n_classes),
        )

    def forward(self, patches_seq: torch.Tensor, meta_seq: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        # Flatten nodes at t0 and t_end into unordered global point pool (xyz+normal only, no relational graph)
        b, t, n, p, _ = patches_seq.shape
        pts0 = patches_seq[:, 0, ..., :6].reshape(b, n * p, 6)
        pts1 = patches_seq[:, -1, ..., :6].reshape(b, n * p, 6)
        m0 = meta_seq[:, 0].mean(dim=1)
        m1 = meta_seq[:, -1].mean(dim=1)
        f0 = self.enc(pts0, m0)
        f1 = self.enc(pts1, m1)
        return self.head(torch.cat([f1, f1 - f0, proprio], dim=-1))


class RGBD2FrameCNN(nn.Module):
    """B6/B7 Baseline: Lightweight 2D CNN on external+wrist RGB (B6) or RGB-D (B7) frames."""

    def __init__(self, in_channels: int = 16, n_classes: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, img_tensor: torch.Tensor) -> torch.Tensor:
        return self.net(img_tensor)
