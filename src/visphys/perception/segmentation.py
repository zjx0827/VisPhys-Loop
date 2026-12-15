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

    # 2. Target object segmentation: color similarity + spatial continuity (excluding cabinet exterior)
    col_dist_obj = np.linalg.norm(cols - obj_rgb[None, :], axis=1)
    # Also ensure not pure cabinet brown/gray
    obj_mask = non_grip & (col_dist_obj < 0.28)
    if prev_obj_center is not None and np.any(obj_mask):
        # Prefer points within 0.40 m of previous tracked center unless lost
        near = np.linalg.norm(pts - prev_obj_center[None, :], axis=1) < 0.40
        if np.sum(obj_mask & near) >= 12:
            obj_mask = obj_mask & near
    obj_pts, obj_nrm = _spatial_cluster_filter(pts[obj_mask], nrm[obj_mask], radius=0.14)

    # 3. Cabinet neighborhood
    in_cab = non_grip & (np.abs(pts[:, 0] - cab_xy[0]) < 0.30) & (np.abs(pts[:, 1] - cab_xy[1]) < 0.28)

    # Target drawer vs distractor drawer fronts (distinct color from cabinet wood + slot hint)
    col_dist_t = np.linalg.norm(cols - drv_rgb[None, :], axis=1)
    # Yellow handle has high R and G, low B
    is_handle = in_cab & (cols[:, 0] > 0.78) & (cols[:, 1] > 0.62) & (cols[:, 2] < 0.30)
    is_drawer_panel = in_cab & (~obj_mask) & (~is_handle) & (sat > 0.16)
    drawer_all = is_drawer_panel | is_handle

    # Target drawer points match target_drawer_rgb OR spatial slot when colors overlap
    t_mask = is_drawer_panel & (col_dist_t < 0.22)
    d_mask = is_drawer_panel & (col_dist_t >= 0.22)

    # Fallback spatial disambiguation by slot if color match is sparse
    slot = spec.get("target_drawer_slot", "low")
    cab_style = spec.get("cabinet_style", "stacked2")
    if np.sum(t_mask) < 10 and np.any(drawer_all):
        if cab_style == "side2":
            t_mask = drawer_all & ((pts[:, 0] < cab_xy[0]) if slot == "low" else (pts[:, 0] >= cab_xy[0]))
            d_mask = drawer_all & (~t_mask)
        else:
            t_mask = drawer_all & ((pts[:, 2] < 0.115) if slot == "low" else (pts[:, 2] >= 0.115))
            d_mask = drawer_all & (~t_mask)

    t_pts, t_nrm = _spatial_cluster_filter(pts[t_mask], nrm[t_mask], radius=0.20)
    d_pts, d_nrm = _spatial_cluster_filter(pts[d_mask], nrm[d_mask], radius=0.20)

    # 4. Cabinet shell/frame points (brownish/neutral structure surrounding drawers)
    frame_mask = in_cab & (~obj_mask) & (~t_mask) & (~d_mask) & (sat <= 0.22)
    frame_pts, frame_nrm = pts[frame_mask], nrm[frame_mask]

    # 5. Potential cavity obstacles (dark/neutral non-frame blocks inside drawer mouth/rail)
    obs_mask = (
        in_cab
        & (~obj_mask)
        & (~t_mask)
        & (~d_mask)
        & (pts[:, 2] > 0.015)
        & (pts[:, 2] < 0.30)
        & (pts[:, 1] < cab_xy[1] + 0.05)
        & (cols.mean(axis=1) < 0.30)
    )
    obs_pts = pts[obs_mask]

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
