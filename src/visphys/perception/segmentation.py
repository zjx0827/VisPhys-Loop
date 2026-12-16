"""Non-privileged RGB-D part and object segmentation (zero simulator GT IDs)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visphys.types import Observation


@dataclass
class SegmentedCloud:
    """Segmented 3D point clouds per semantic role in robot-base frame."""

    target_obj: np.ndarray  # (M1, 3)
    target_obj_nrm: np.ndarray
    target_part: np.ndarray  # (M2, 3)
    target_part_nrm: np.ndarray
    distractor_part: np.ndarray  # (M3, 3)
    distractor_part_nrm: np.ndarray
    cabinet_frame: np.ndarray  # (M4, 3)
    cabinet_frame_nrm: np.ndarray
    gripper: np.ndarray  # (M5, 3)
    cavity_obstacle: np.ndarray  # (M6, 3)
    support_surface_z: float


def _spatial_cluster_filter(pts: np.ndarray, nrm: np.ndarray, radius: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) <= 5:
        return pts, nrm
    med = np.median(pts, axis=0)
    keep = np.linalg.norm(pts - med, axis=1) < radius
    if np.any(keep):
        return pts[keep], nrm[keep]
    return pts, nrm


def segment_observation(
    pts: np.ndarray,
    cols: np.ndarray,
    nrm: np.ndarray,
    obs: Observation,
    prev_obj_center: np.ndarray | None = None,
) -> SegmentedCloud:
    """Segment object, target drawer, distractor drawer, cabinet shell, gripper, and cavity obstacles
    using ONLY calibrated RGB-D points, encoder FK gripper location, and task_spec hints.
    """
    spec = obs.task_spec
    ee_pos = obs.robot_encoder[:3]
    cab_xy = np.array(spec.get("cabinet_hint_xy", [0.20, 0.24]), dtype=np.float32)
    obj_rgb = np.array(spec.get("target_obj_rgb", [0.84, 0.18, 0.18]), dtype=np.float32)
    drv_rgb = np.array(spec.get("target_drawer_rgb", [0.22, 0.45, 0.78]), dtype=np.float32)

    sat = cols.max(axis=1) - cols.min(axis=1)
    col_mean = cols.mean(axis=1)
    norm_cols = cols / (cols.sum(axis=1, keepdims=True) + 1e-6)

    # 1. Gripper mask from FK encoder box restricted to achromatic dark-gray hardware
    d_ee = np.abs(pts - ee_pos[None, :])
    in_fk_box = (
        (d_ee[:, 0] < 0.068)
        & (d_ee[:, 1] < 0.068)
        & (pts[:, 2] < ee_pos[2] + 0.055)
        & (pts[:, 2] > ee_pos[2] - 0.070)
    )
    gripper_mask = in_fk_box & (sat < 0.12) & (col_mean < 0.45)
    gripper_pts = pts[gripper_mask]

    # Exclude gripper & table plane from environment points
    non_grip = (~gripper_mask) & (pts[:, 2] > 0.003) & (pts[:, 2] < 0.45)

    # 2. Target object segmentation: color similarity + coarse spatial hint + spatial continuity
    col_dist_obj = np.linalg.norm(cols - obj_rgb[None, :], axis=1)
    norm_obj = obj_rgb / (obj_rgb.sum() + 1e-6)
    chroma_dist_obj = np.linalg.norm(norm_cols - norm_obj[None, :], axis=1)
    obj_mask = non_grip & (sat > 0.12) & ((col_dist_obj < 0.28) | (chroma_dist_obj < 0.11))
    if prev_obj_center is None and np.any(obj_mask) and "target_obj_hint_xy" in spec:
        hint_xy = np.array(spec["target_obj_hint_xy"], dtype=np.float32)
        near_hint = np.linalg.norm(pts[:, :2] - hint_xy[None, :], axis=1) < 0.18
        if np.sum(obj_mask & near_hint) >= 10:
            obj_mask = obj_mask & near_hint
    if prev_obj_center is not None and np.any(obj_mask):
        near = np.linalg.norm(pts - prev_obj_center[None, :], axis=1) < 0.40
        if np.sum(obj_mask & near) >= 12:
            obj_mask = obj_mask & near
    obj_pts, obj_nrm = _spatial_cluster_filter(pts[obj_mask], nrm[obj_mask], radius=0.14)

    # 3. Cabinet neighborhood
    in_cab = non_grip & (np.abs(pts[:, 0] - cab_xy[0]) < 0.30) & (np.abs(pts[:, 1] - cab_xy[1]) < 0.28)

    # Target drawer vs distractor drawer fronts (chromaticity + Euclidean distance for shaded vertical panels)
    col_dist_t = np.linalg.norm(cols - drv_rgb[None, :], axis=1)
    norm_drv = drv_rgb / (drv_rgb.sum() + 1e-6)
    chroma_dist_t = np.linalg.norm(norm_cols - norm_drv[None, :], axis=1)
    # Yellow handle has high R and G, low B
    is_handle = in_cab & (cols[:, 0] > 0.78) & (cols[:, 1] > 0.62) & (cols[:, 2] < 0.30)
    is_drawer_panel = in_cab & (~obj_mask) & (~is_handle) & (sat > 0.12)
    drawer_all = is_drawer_panel | is_handle

    slot = spec.get("target_drawer_slot", "low")
    cab_style = spec.get("cabinet_style", "stacked2")
    if cab_style == "side2":
        slot_mask = (pts[:, 0] < cab_xy[0]) if slot == "low" else (pts[:, 0] >= cab_xy[0])
    else:
        slot_mask = (pts[:, 2] < 0.102) if slot == "low" else (pts[:, 2] >= 0.098)

    t_mask = is_drawer_panel & slot_mask & ((col_dist_t < 0.24) | (chroma_dist_t < 0.12))
    d_mask = is_drawer_panel & (~slot_mask)

    # Fallback spatial disambiguation by slot if color match is sparse
    if np.sum(t_mask) < 10 and np.any(drawer_all):
        t_mask = drawer_all & slot_mask
        d_mask = drawer_all & (~slot_mask)

    t_pts, t_nrm = _spatial_cluster_filter(pts[t_mask], nrm[t_mask], radius=0.20)
    d_pts, d_nrm = _spatial_cluster_filter(pts[d_mask], nrm[d_mask], radius=0.20)

    # 4. Cabinet shell/frame points (brownish/neutral structure surrounding drawers)
    frame_mask = in_cab & (~obj_mask) & (~t_mask) & (~d_mask) & (sat <= 0.22)
    frame_pts, frame_nrm = pts[frame_mask], nrm[frame_mask]

    # 5. Potential cavity & tabletop obstacles (dark/neutral blocks in drawer mouth or workspace)
    norm_sat = norm_cols.max(axis=1) - norm_cols.min(axis=1)
    near_grip_wide = (d_ee[:, 0] < 0.10) & (d_ee[:, 1] < 0.10) & (pts[:, 2] > ee_pos[2] - 0.095)
    obs_z_max = 0.135 if (slot == "low" or cab_style == "side2") else 0.22
    obs_mask = (
        non_grip
        & (~near_grip_wide)
        & (~obj_mask)
        & (~t_mask)
        & (~d_mask)
        & (pts[:, 2] > 0.012)
        & (pts[:, 2] < obs_z_max)
        & (cols.mean(axis=1) < 0.24)
        & (norm_sat < 0.060)
    )
    obs_pts, _ = _spatial_cluster_filter(pts[obs_mask], nrm[obs_mask], radius=0.09)
    if len(obs_pts) < 15:
        obs_pts = np.zeros((0, 3), dtype=np.float32)

    return SegmentedCloud(
        target_obj=obj_pts,
        target_obj_nrm=obj_nrm,
        target_part=t_pts,
        target_part_nrm=t_nrm,
        distractor_part=d_pts,
        distractor_part_nrm=d_nrm,
        cabinet_frame=frame_pts,
        cabinet_frame_nrm=frame_nrm,
        gripper=gripper_pts,
        cavity_obstacle=obs_pts,
        support_surface_z=0.0,
    )
