"""Convert Observation sequences into RelationalGraph tensors, proprioceptive vectors, and baseline inputs."""

from __future__ import annotations

import numpy as np

from visphys.perception.relational_graph import (
    build_relational_graph,
    extract_engineered_features,
)
from visphys.perception.rgbd_fusion import fuse_observation_clouds
from visphys.perception.segmentation import SegmentedCloud, segment_observation
from visphys.types import Observation

SKILL_VOCAB = (
    "idle",
    "close_drawer",
    "grasp_lift",
    "pull_drawer",
    "transport",
    "place_in_drawer",
    "reobserve",
    "other",
)


def skill_to_id(token: str) -> int:
    for idx, name in enumerate(SKILL_VOCAB[:-1]):
        if name in token:
            return idx
    return len(SKILL_VOCAB) - 1


def extract_proprio_vector(obs_seq: list[Observation]) -> np.ndarray:
    """16-D non-privileged proprioception + controller summary."""
    o0, o_end = obs_seq[0], obs_seq[-1]
    dq = o_end.robot_encoder - o0.robot_encoder  # 7
    cmd_diff = o_end.commanded_action[:3] - o0.robot_encoder[:3]  # 3
    err = float(o_end.encoder_tracking_err_m)
    is_blk = 1.0 if o_end.controller_status == "blocked" else 0.0
    slot = 1.0 if o_end.task_spec.get("target_drawer_slot", "low") == "low" else 0.0
    return np.array([
        *dq.tolist(),
        *cmd_diff.tolist(),
        float(o0.robot_encoder[6]),
        float(o_end.robot_encoder[6]),
        err,
        is_blk,
        slot,
        float(np.linalg.norm(dq[:3])),
    ], dtype=np.float32)


def pack_rgbd_2frame(obs_seq: list[Observation], size_hw: tuple[int, int] = (64, 80)) -> np.ndarray:
    """Downsample [pre, post] x [ext, wrist] RGB-D to (16, H, W) tensor for B6/B7 CNN baselines."""
    import cv2

    o0, o1 = obs_seq[0], obs_seq[-1]
    chans = []
    for o in (o0, o1):
        for rgb, dep in ((o.rgb_ext, o.depth_ext), (o.rgb_wrist, o.depth_wrist)):
            r_s = cv2.resize(rgb, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            d_s = cv2.resize(dep, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 2.0
            chans.append(np.transpose(r_s, (2, 0, 1)))
            chans.append(d_s[None, ...])
    return np.concatenate(chans, axis=0).astype(np.float32)


def featurize_interaction_sequence(
    obs_seq: list[Observation],
    n_pts: int = 128,
    include_wrist: bool = True,
) -> dict[str, np.ndarray]:
    """Process a 3-frame Observation sequence into all non-privileged model & baseline inputs."""
    if len(obs_seq) == 2:
        obs_seq = [obs_seq[0], obs_seq[0], obs_seq[1]]

    seg_seq: list[SegmentedCloud] = []
    graphs = []
    prev_c = None
    for obs in obs_seq:
        pts, cols, nrm, _ = fuse_observation_clouds(obs, include_wrist=include_wrist)
        seg = segment_observation(pts, cols, nrm, obs, prev_obj_center=prev_c)
        if len(seg.target_obj) >= 8:
            prev_c = np.median(seg.target_obj, axis=0)
        seg_seq.append(seg)
        graphs.append(build_relational_graph(seg, obs, n_pts=n_pts))

    c0, c1, c2 = graphs[0].node_centers, graphs[1].node_centers, graphs[2].node_centers
    h0 = graphs[0].node_meta[:, 7:8]
    h1 = graphs[1].node_meta[:, 7:8]
    h2 = graphs[2].node_meta[:, 7:8]
    d02 = (c2 - c0) * (h0 * h2)
    d12 = (c2 - c1) * (h1 * h2)
    n02 = np.linalg.norm(d02, axis=-1, keepdims=True)
    n12 = np.linalg.norm(d12, axis=-1, keepdims=True)
    node_disp = np.concatenate([d02, n02, d12, n12], axis=-1).astype(np.float32)  # (N, 8)

    return {
        "patches_seq": np.stack([g.node_patches for g in graphs], axis=0),  # (3, N, P, 12)
        "meta_seq": np.stack([g.node_meta for g in graphs], axis=0),        # (3, N, 10)
        "edges_seq": np.stack([g.edge_feats for g in graphs], axis=0),      # (3, N, N, 12)
        "node_disp": node_disp,                                             # (N, 8)
        "proprio": extract_proprio_vector(obs_seq),                         # (16,)
        "skill_id": np.int64(skill_to_id(obs_seq[-1].skill_token)),
        "eng_feat": extract_engineered_features(seg_seq, obs_seq),          # (29,)
        "rgbd_2f": pack_rgbd_2frame(obs_seq),                               # (16, 64, 80)
    }
