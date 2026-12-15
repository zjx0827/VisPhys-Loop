"""Calibrated RGB-D back-projection and egomotion-compensated 3D point-cloud fusion."""

from __future__ import annotations

import numpy as np

from visphys.types import CameraCalibration, Observation


def backproject_camera(rgb: np.ndarray, depth: np.ndarray, cal: CameraCalibration,
                       max_depth: float = 2.2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project RGB-D frame into world/base 3D coordinates + approximate surface normals."""
    h, w = depth.shape
    fy = 0.5 * h / np.tan(np.deg2rad(cal.fovy_deg) * 0.5)
    fx = fy
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    valid = (depth > 0.05) & (depth < max_depth) & np.isfinite(depth)

    # Local camera-space 3D image for fast screen-space normal estimation
    x_img = (u - cx) / fx * depth
    y_img = -(v - cy) / fy * depth
    z_img = -depth

    # Screen-space central finite differences for normals
    pts_img = np.stack([x_img, y_img, z_img], axis=-1)
    dx = np.zeros_like(pts_img)
    dy = np.zeros_like(pts_img)
    dx[:, 1:-1] = pts_img[:, 2:] - pts_img[:, :-2]
    dy[1:-1, :] = pts_img[:-2, :] - pts_img[2:, :]  # image +v is down -> -dy is up
    normals_cam = np.cross(dx, dy)
    n_norm = np.linalg.norm(normals_cam, axis=-1, keepdims=True) + 1e-8
    normals_cam = normals_cam / n_norm

    pts_cam = pts_img[valid]
    nrm_cam = normals_cam[valid]
    pts_world = (pts_cam @ cal.rot.T + cal.pos).astype(np.float32)
    nrm_world = (nrm_cam @ cal.rot.T).astype(np.float32)
    cols = (rgb[valid].astype(np.float32) / 255.0)
    return pts_world, cols, nrm_world


def fuse_observation_clouds(obs: Observation, include_wrist: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fuse external and (optionally) wrist RGB-D into unified base-frame point cloud.

    Returns (pts, cols, normals, view_mask) where view_mask=0 for ext, 1 for wrist.
    """
    p_e, c_e, n_e = backproject_camera(obs.rgb_ext, obs.depth_ext, obs.cal_ext)
    m_e = np.zeros(len(p_e), dtype=np.int8)
    if not include_wrist:
        return p_e, c_e, n_e, m_e
    p_w, c_w, n_w = backproject_camera(obs.rgb_wrist, obs.depth_wrist, obs.cal_wrist)
    m_w = np.ones(len(p_w), dtype=np.int8)
    return (
        np.concatenate([p_e, p_w], axis=0),
        np.concatenate([c_e, c_w], axis=0),
        np.concatenate([n_e, n_w], axis=0),
        np.concatenate([m_e, m_w], axis=0),
    )
