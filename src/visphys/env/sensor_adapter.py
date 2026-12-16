"""MuJoCo 4.1.0 non-privileged sensor adapter with optional S5 sensor realism."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from visphys.types import CameraCalibration, Observation


@dataclass
class SensorNoiseConfig:
    """Realistic RGB-D noise and extrinsic jitter for S5 sensor-shift evaluation."""

    depth_quad_sigma: float = 0.0  # e.g. 0.004 -> ~2-4 mm noise at 0.8 m
    hole_prob: float = 0.0  # e.g. 0.03 random NaN/0 depth holes
    edge_drop_prob: float = 0.0  # e.g. 0.15 depth edge dropout
    extrinsic_pos_jitter_m: float = 0.0  # e.g. 0.008
    extrinsic_rot_jitter_rad: float = 0.0  # e.g. 0.015


def _cam_calibration(model: mujoco.MjModel, data: mujoco.MjData, cam_name: str,
                     width: int, height: int) -> CameraCalibration:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    return CameraCalibration(
        fovy_deg=float(model.cam_fovy[cam_id]),
        width=width,
        height=height,
        pos=data.cam_xpos[cam_id].copy().astype(np.float32),
        rot=data.cam_xmat[cam_id].reshape(3, 3).copy().astype(np.float32),
    )


def _apply_depth_noise(depth: np.ndarray, cfg: SensorNoiseConfig, rng: np.random.Generator) -> np.ndarray:
    out = depth.copy()
    if cfg.depth_quad_sigma > 0.0:
        sigma = cfg.depth_quad_sigma * np.square(np.clip(out, 0.2, 2.5))
        out = out + rng.normal(0.0, sigma).astype(np.float32)
    if cfg.edge_drop_prob > 0.0:
        gy, gx = np.gradient(out)
        edges = (np.abs(gx) + np.abs(gy)) > 0.025
        drop = edges & (rng.random(out.shape) < cfg.edge_drop_prob)
        out[drop] = 0.0
    if cfg.hole_prob > 0.0:
        holes = rng.random(out.shape) < cfg.hole_prob
        out[holes] = 0.0
    return np.clip(out, 0.0, 5.0).astype(np.float32)


def _jitter_cal(cal: CameraCalibration, cfg: SensorNoiseConfig, rng: np.random.Generator) -> CameraCalibration:
    if cfg.extrinsic_pos_jitter_m <= 0.0 and cfg.extrinsic_rot_jitter_rad <= 0.0:
        return cal
    dp = rng.normal(0.0, cfg.extrinsic_pos_jitter_m, size=3).astype(np.float32)
    ax = rng.normal(0.0, cfg.extrinsic_rot_jitter_rad, size=3)
    angle = float(np.linalg.norm(ax))
    if angle > 1e-8:
        k = ax / angle
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float32)
        dR = np.eye(3, dtype=np.float32) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    else:
        dR = np.eye(3, dtype=np.float32)
    return CameraCalibration(
        fovy_deg=cal.fovy_deg,
        width=cal.width,
        height=cal.height,
        pos=cal.pos + dp,
        rot=dR @ cal.rot,
    )


def _read_robot_encoder(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base0: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Read simulated joint encoders + compliant fingertip aperture (never object GT)."""
    j_names = ("gx", "gy", "gz", "grx", "gry", "grz", "fl", "fr")
    vals = []
    for jn in j_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        vals.append(float(data.qpos[model.jnt_qposadr[jid]]))
    xyz = base0 + np.array(vals[:3], dtype=np.float32) + rng.normal(0.0, 0.0014, size=3).astype(np.float32)
    rot = np.array(vals[3:6], dtype=np.float32) + rng.normal(0.0, 0.0060, size=3).astype(np.float32)
    # Finger opening width with realistic compliant silicone-pad & backlash uncertainty (~5.2 mm)
    aperture = float(max(0.0, 2.0 * (0.028 - 0.5 * (vals[6] + vals[7])) + rng.normal(0.0, 0.0052)))
    return np.concatenate([xyz, rot, np.array([aperture], dtype=np.float32)], axis=0)


class MuJoCoSensorAdapter:
    """Renders calibrated RGB-D observations and reads encoder state."""

    def __init__(self, width: int = 320, height: int = 240,
                 noise_cfg: SensorNoiseConfig | None = None, seed: int = 0) -> None:
        self.width = width
        self.height = height
        self.noise_cfg = noise_cfg or SensorNoiseConfig()
        self.rng = np.random.default_rng(seed)

    def _render_cam(self, model: mujoco.MjModel, data: mujoco.MjData,
                    renderer: mujoco.Renderer, cam_name: str) -> tuple[np.ndarray, np.ndarray]:
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=cam_name)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_name)
        depth = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        depth = _apply_depth_noise(depth, self.noise_cfg, self.rng)
        return rgb, depth

    def capture(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        renderer: mujoco.Renderer,
        base0: np.ndarray,
        commanded_target: np.ndarray,
        skill_token: str,
        task_spec: dict[str, Any],
        ext_cam: str = "ext_cam",
        wrist_cam: str = "wrist_cam",
    ) -> Observation:
        rgb_e, dep_e = self._render_cam(model, data, renderer, ext_cam)
        rgb_w, dep_w = self._render_cam(model, data, renderer, wrist_cam)
        cal_e = _jitter_cal(_cam_calibration(model, data, ext_cam, self.width, self.height), self.noise_cfg, self.rng)
        cal_w = _jitter_cal(_cam_calibration(model, data, wrist_cam, self.width, self.height), self.noise_cfg, self.rng)
        enc = _read_robot_encoder(model, data, base0, self.rng)
        pos_err = float(np.linalg.norm(enc[:3] - commanded_target[:3]))
        status = "reached" if pos_err < 0.018 else "blocked"
        return Observation(
            rgb_ext=rgb_e,
            depth_ext=dep_e,
            rgb_wrist=rgb_w,
            depth_wrist=dep_w,
            cal_ext=cal_e,
            cal_wrist=cal_w,
            robot_encoder=enc,
            commanded_action=commanded_target.astype(np.float32),
            skill_token=skill_token,
            controller_status=status,
            encoder_tracking_err_m=pos_err,
            task_spec=dict(task_spec),
        )
