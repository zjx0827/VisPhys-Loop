"""Shared task-conditioned 3D relational graph G_t = (V_t, E_t) & strong engineered features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visphys.perception.segmentation import SegmentedCloud
from visphys.types import Observation

NODE_NAMES = (
    "target_obj",
    "target_part",
    "distractor_part",
    "cabinet_frame",
    "gripper",
    "cavity_obstacle",
)
NUM_NODES = len(NODE_NAMES)


def _nearest_vectors(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    fallback_pt: np.ndarray | None = None,
    max_dst: int = 128,
    clip_val: float = 0.25,
) -> np.ndarray:
    """For each point in `src_pts`, return clipped displacement vector to nearest point in `dst_pts`."""
    if len(src_pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(dst_pts) == 0:
        if fallback_pt is not None:
            return np.clip(fallback_pt[None, :] - src_pts, -clip_val, clip_val).astype(np.float32)
        return np.zeros((len(src_pts), 3), dtype=np.float32)
    dst = dst_pts[::max(1, len(dst_pts) // max_dst)]
    dmat = np.linalg.norm(src_pts[:, None, :] - dst[None, :, :], axis=-1)
    nn_idx = np.argmin(dmat, axis=1)
    return np.clip(dst[nn_idx] - src_pts, -clip_val, clip_val).astype(np.float32)


def sample_node_patch(
    pts: np.ndarray,
    nrm: np.ndarray,
    n_pts: int = 128,
    center: np.ndarray | None = None,
    partner1: tuple[np.ndarray, np.ndarray | None] | None = None,
    partner2: tuple[np.ndarray, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Subsample `n_pts` centered local 3D points + normals + cross-surface partner vectors -> (n_pts, 12)."""
    if len(pts) == 0:
        c = center if center is not None else np.zeros(3, dtype=np.float32)
        return np.zeros((n_pts, 12), dtype=np.float32), c.astype(np.float32), 0.0
    c = np.median(pts, axis=0).astype(np.float32) if center is None else center.astype(np.float32)
    idx = np.linspace(0, len(pts) - 1, num=n_pts, dtype=np.int64)
    p_world = pts[idx].astype(np.float32)
    p_sub = (p_world - c[None, :]).astype(np.float32)
    n_sub = nrm[idx].astype(np.float32) if len(nrm) == len(pts) else np.zeros((n_pts, 3), dtype=np.float32)
    v1 = _nearest_vectors(p_world, partner1[0], partner1[1]) if partner1 is not None else np.zeros((n_pts, 3), dtype=np.float32)
    v2 = _nearest_vectors(p_world, partner2[0], partner2[1]) if partner2 is not None else np.zeros((n_pts, 3), dtype=np.float32)
    patch = np.concatenate([p_sub, n_sub, v1, v2], axis=-1)
    vis = float(min(1.0, len(pts) / 180.0))
    return patch, c, vis


def surface_motion_stats(pre_pts: np.ndarray, post_pts: np.ndarray) -> tuple[float, float, float]:
    """Compute occlusion-robust unidirectional 3D surface displacement (median, p90, signed_y)."""
    if len(pre_pts) < 4 or len(post_pts) < 4:
        return 0.0, 0.0, 0.0
    pre = pre_pts[::max(1, len(pre_pts) // 160)]
    post = post_pts[::max(1, len(post_pts) // 160)]
    dmat = np.linalg.norm(post[:, None, :] - pre[None, :, :], axis=-1)
    nn = dmat.min(axis=1)
    dy = float(np.median(post[:, 1]) - np.median(pre[:, 1]))
    return float(np.median(nn)), float(np.percentile(nn, 90)), dy


def min_surface_dist(a_pts: np.ndarray, b_pts: np.ndarray) -> float:
    if len(a_pts) < 2 or len(b_pts) < 2:
        return 0.5
    a = a_pts[::max(1, len(a_pts) // 96)]
    b = b_pts[::max(1, len(b_pts) // 96)]
    dmat = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(dmat.min())


def drawer_cabinet_flush_gap(drawer_pts: np.ndarray, cab_pts: np.ndarray) -> tuple[float, float]:
    """Measure 3D alignment (Y protrusion gap and flushness) between drawer front and cabinet front edge."""
    if len(drawer_pts) < 5 or len(cab_pts) < 10:
        return 0.15, 0.15
    # Cabinet front edge is minimum-y cluster of cabinet frame
    cab_front_y = float(np.percentile(cab_pts[:, 1], 8))
    drv_front_y = float(np.median(drawer_pts[:, 1]))
    # Drawer protrusion forward toward -Y relative to cabinet front plane:
    protrusion = float(cab_front_y - drv_front_y)
    # Drawer height relative to cabinet lower/upper bays
    z_span = float(drawer_pts[:, 2].max() - drawer_pts[:, 2].min())
    return protrusion, z_span


@dataclass
class RelationalGraphSnapshot:
    node_patches: np.ndarray  # (NUM_NODES, n_pts, 12): [local_xyz, nrm, vec_p1, vec_p2]
    node_meta: np.ndarray     # (NUM_NODES, 10): [c-ee_pos, ext_xyz, vis, has_pts, z_min-ee_z, z_max-ee_z]
    edge_feats: np.ndarray    # (NUM_NODES, NUM_NODES, 12)
    node_centers: np.ndarray  # (NUM_NODES, 3): world centers used ONLY for temporal delta node_disp


def build_relational_graph(seg: SegmentedCloud, obs: Observation, n_pts: int = 128) -> RelationalGraphSnapshot:
    """Construct task-conditioned 3D relational graph G_t = (V_t, E_t) from non-privileged SegmentedCloud."""
    ee_pos = obs.robot_encoder[:3].astype(np.float32)
    raw_clouds = [
        (seg.target_obj, seg.target_obj_nrm, None),
        (seg.target_part, seg.target_part_nrm, None),
        (seg.distractor_part, seg.distractor_part_nrm, None),
        (seg.cabinet_frame, seg.cabinet_frame_nrm, None),
        (seg.gripper, np.zeros((len(seg.gripper), 3), dtype=np.float32), ee_pos),
        (seg.cavity_obstacle, np.zeros((len(seg.cavity_obstacle), 3), dtype=np.float32), None),
    ]
    partners = [
        ((seg.gripper, ee_pos), (seg.target_part, None)),        # 0: target_obj
        ((seg.cabinet_frame, None), (seg.cavity_obstacle, None)),  # 1: target_part
        ((seg.cabinet_frame, None), (seg.gripper, ee_pos)),      # 2: distractor_part
        ((seg.target_part, None), (seg.target_obj, None)),       # 3: cabinet_frame
        ((seg.target_obj, None), (seg.target_part, None)),       # 4: gripper
        ((seg.target_part, None), (seg.cabinet_frame, None)),    # 5: cavity_obstacle
    ]

    patches = np.zeros((NUM_NODES, n_pts, 12), dtype=np.float32)
    meta = np.zeros((NUM_NODES, 10), dtype=np.float32)
    centers = np.zeros((NUM_NODES, 3), dtype=np.float32)
    pts_list = []
    pct_stats: list[tuple[float, float, float, float, float, float, float]] = []

    for i, (pts, nrm, fixed_c) in enumerate(raw_clouds):
        p1, p2 = partners[i]
        patch, c, vis = sample_node_patch(pts, nrm, n_pts=n_pts, center=fixed_c, partner1=p1, partner2=p2)
        patches[i] = patch
        centers[i] = c
        pts_list.append(pts)
        if len(pts) > 0:
            ext = (pts.max(axis=0) - pts.min(axis=0)).astype(np.float32)
            zmin, zmax = float(pts[:, 2].min()), float(pts[:, 2].max())
            has = 1.0
            rel_c = c - ee_pos
            meta[i] = np.array([
                rel_c[0], rel_c[1], rel_c[2],
                ext[0], ext[1], ext[2],
                vis, has,
                zmin - float(ee_pos[2]), zmax - float(ee_pos[2]),
            ], dtype=np.float32)
            p10_y = float(np.percentile(pts[:, 1], 10))
            p10_z = float(np.percentile(pts[:, 2], 10))
            p90_z = float(np.percentile(pts[:, 2], 90))
            x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
            y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
            pct_stats.append((p10_y, p10_z, p90_z, x0, x1, y0, y1))
        else:
            meta[i] = np.zeros(10, dtype=np.float32)
            pct_stats.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    edges = np.zeros((NUM_NODES, NUM_NODES, 12), dtype=np.float32)
    for i in range(NUM_NODES):
        for j in range(NUM_NODES):
            if i == j:
                continue
            valid_pair = 1.0 if (meta[i, 7] > 0.5 and meta[j, 7] > 0.5) else 0.0
            if valid_pair < 0.5:
                edges[i, j, 4] = 0.5
                continue
            ci, cj = centers[i], centers[j]
            dvec = cj - ci
            cdist = float(np.linalg.norm(dvec))
            msd = min_surface_dist(pts_list[i], pts_list[j])
            vert_gap = float(meta[i, 8] - meta[j, 9])
            sup = 1.0 if abs(vert_gap) < 0.018 and np.linalg.norm(dvec[:2]) < 0.12 else 0.0
            pi_y, pi_zb, pi_zt, ix0, ix1, iy0, iy1 = pct_stats[i]
            pj_y, pj_zb, pj_zt, jx0, jx1, jy0, jy1 = pct_stats[j]
            ox = max(0.0, min(ix1, jx1) - max(ix0, jx0))
            oy = max(0.0, min(iy1, jy1) - max(iy0, jy0))
            area_i = max(1e-5, (ix1 - ix0) * (iy1 - iy0))
            xy_overlap = float((ox * oy) / area_i)
            edges[i, j] = np.array([
                dvec[0], dvec[1], dvec[2], cdist, msd,
                float(abs(dvec[1])), sup, valid_pair,
                pi_y - pj_y, pi_zb - pj_zb, pi_zt - pj_zt, xy_overlap,
            ], dtype=np.float32)

    return RelationalGraphSnapshot(node_patches=patches, node_meta=meta, edge_feats=edges, node_centers=centers)


def extract_engineered_features(
    seg_seq: list[SegmentedCloud],
    obs_seq: list[Observation],
) -> np.ndarray:
    """Strong hand-engineered 3D geometric & temporal features for B4 (DiMuRe-style) and B5 (HistGBDT/MLP)."""
    s0, s_end = seg_seq[0], seg_seq[-1]
    s_mid = seg_seq[len(seg_seq) // 2]
    o0, o_end = obs_seq[0], obs_seq[-1]

    # Target object motion across t0->t_mid and t0->t_end
    obj_disp_med, obj_disp_p90, obj_dy = surface_motion_stats(s0.target_obj, s_end.target_obj)
    obj_disp_mid, _, _ = surface_motion_stats(s0.target_obj, s_mid.target_obj)
    obj_disp_tail, _, _ = surface_motion_stats(s_mid.target_obj, s_end.target_obj)

    # Target & distractor part motion
    tpart_disp, tpart_p90, tpart_dy = surface_motion_stats(s0.target_part, s_end.target_part)
    dpart_disp, dpart_p90, dpart_dy = surface_motion_stats(s0.distractor_part, s_end.distractor_part)

    # Gripper-object proximity & co-motion
    ee_disp = float(np.linalg.norm(o_end.robot_encoder[:3] - o0.robot_encoder[:3]))
    ee_vec = o_end.robot_encoder[:3] - o0.robot_encoder[:3]
    obj_c0 = np.median(s0.target_obj, axis=0) if len(s0.target_obj) else np.zeros(3)
    obj_c1 = np.median(s_end.target_obj, axis=0) if len(s_end.target_obj) else np.zeros(3)
    obj_vec = obj_c1 - obj_c0
    cos_align = float(np.dot(ee_vec, obj_vec) / (np.linalg.norm(ee_vec) * np.linalg.norm(obj_vec) + 1e-6))

    d_grip_obj_0 = min_surface_dist(s0.gripper, s0.target_obj) if len(s0.gripper) else float(np.linalg.norm(o0.robot_encoder[:3] - obj_c0))
    d_grip_obj_1 = min_surface_dist(s_end.gripper, s_end.target_obj) if len(s_end.gripper) else float(np.linalg.norm(o_end.robot_encoder[:3] - obj_c1))
    d_ee_obj_c1 = float(np.linalg.norm(o_end.robot_encoder[:3] - obj_c1)) if len(s_end.target_obj) else 0.5

    # Drawer-cabinet flushness pre & post
    protr_0, _ = drawer_cabinet_flush_gap(s0.target_part, s0.cabinet_frame)
    protr_1, _ = drawer_cabinet_flush_gap(s_end.target_part, s_end.cabinet_frame)

    # Object support/clearance relative to cabinet
    obj_z1 = float(np.median(s_end.target_obj[:, 2])) if len(s_end.target_obj) else 0.0
    obj_min_z1 = float(s_end.target_obj[:, 2].min()) if len(s_end.target_obj) else 0.0
    obj_dist_to_cab = min_surface_dist(s_end.target_obj, s_end.cabinet_frame)

    # Visibility & cavity obstacle stats
    vis_obj_0 = float(min(1.0, len(s0.target_obj) / 180.0))
    vis_obj_1 = float(min(1.0, len(s_end.target_obj) / 180.0))
    vis_tpart_1 = float(min(1.0, len(s_end.target_part) / 180.0))
    n_cav_obs = float(min(1.0, len(s_end.cavity_obstacle) / 80.0))

    # Proprioception & controller tracking (non-privileged)
    aperture_0 = float(o0.robot_encoder[6])
    aperture_1 = float(o_end.robot_encoder[6])
    track_err = float(o_end.encoder_tracking_err_m)
    is_blocked = 1.0 if o_end.controller_status == "blocked" else 0.0

    return np.array([
        obj_disp_med, obj_disp_p90, obj_dy, obj_disp_mid, obj_disp_tail,
        tpart_disp, tpart_p90, tpart_dy,
        dpart_disp, dpart_p90, dpart_dy,
        ee_disp, cos_align, d_grip_obj_0, d_grip_obj_1, d_ee_obj_c1,
        protr_0, protr_1, obj_z1, obj_min_z1, obj_dist_to_cab,
        vis_obj_0, vis_obj_1, vis_tpart_1, n_cav_obs,
        aperture_0, aperture_1, track_err, is_blocked,
    ], dtype=np.float32)
