"""Unified same-goal manipulation skill chains and physical task-success evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np

from visphys.env.simulator import VisPhysSim
from visphys.perception.rgbd_fusion import fuse_observation_clouds
from visphys.perception.segmentation import segment_observation
from visphys.types import Observation


def _estimate_object_from_obs(obs: Observation) -> tuple[np.ndarray, float, float, float]:
    """Non-GT RGB-D estimation of object center, height, minor width, and major axis angle."""
    pts, cols, nrm, _ = fuse_observation_clouds(obs, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs)
    op = seg.target_obj
    if len(op) < 8:
        hx, hy = obs.task_spec.get("target_obj_hint_xy", [-0.12, -0.05])
        return np.array([hx, hy, 0.06], dtype=np.float32), 0.12, 0.05, 0.0
    cx, cy = float(np.median(op[:, 0])), float(np.median(op[:, 1]))
    cz = float(np.median(op[:, 2]))
    h_est = float(op[:, 2].max())
    cov = np.cov(op[:, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    maj = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(maj[1], maj[0]) - np.pi * 0.5)
    w_est = float(min(op[:, 0].max() - op[:, 0].min(), op[:, 1].max() - op[:, 1].min()))
    return np.array([cx, cy, cz], dtype=np.float32), h_est, w_est, yaw


def _estimate_drawer_entry(obs: Observation) -> tuple[float, float, float]:
    """Non-GT RGB-D estimation of open target drawer insertion (x, y, z_floor)."""
    pts, cols, nrm, _ = fuse_observation_clouds(obs, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs)
    tp = seg.target_part
    cab = seg.cabinet_frame
    cx_h, cy_h = obs.task_spec.get("cabinet_hint_xy", [0.20, 0.24])
    if len(tp) >= 8:
        tx = float(np.median(tp[:, 0]))
        front_y = float(np.median(tp[:, 1]))
        z_bot = float(tp[:, 2].min())
        # Open drawer cavity sits just behind drawer front (+Y) and slightly above drawer bottom
        return tx, front_y + 0.085, z_bot + 0.055
    return float(cx_h), float(cy_h - 0.16), 0.075


def evaluate_insertion_and_closure_gt(sim: VisPhysSim) -> dict[str, Any]:
    """Strictly offline GT evaluator for whether object is seated inside target drawer & drawer closed."""
    gt = sim.gt_state()
    cfg = sim.cfg
    cx, cy = cfg.cab_pos
    tx = cx - 0.125 if (cfg.cabinet_style == "side2" and cfg.target_drawer == "low") else (
        cx + 0.125 if (cfg.cabinet_style == "side2" and cfg.target_drawer == "high") else cx
    )
    half_w = 0.105 if cfg.cabinet_style == "side2" else 0.135
    bpos = gt["bottle_pos"]
    q_target = gt["drawer_low_q"] if cfg.target_drawer == "low" else gt["drawer_high_q"]

    z_low_bound = 0.015 if cfg.target_drawer == "low" or cfg.cabinet_style == "side2" else (0.018 + cfg.drawer_clearance_m + 0.008)
    z_high_bound = z_low_bound + cfg.drawer_clearance_m + 0.012
    in_x = abs(float(bpos[0]) - tx) < half_w
    in_y = (cy - 0.125) < float(bpos[1]) < (cy + 0.125)
    in_z = z_low_bound <= float(bpos[2]) <= z_high_bound
    closed = q_target < 0.038
    success = bool(in_x and in_y and in_z and closed)
    return {
        "success": success,
        "in_cavity": bool(in_x and in_y and in_z),
        "drawer_closed": bool(closed),
        "q_target": float(q_target),
        "bottle_pos": bpos.round(4).tolist(),
    }


def execute_skill_chain(sim: VisPhysSim, chain_name: str,
                        open_init_q: float = 0.16) -> tuple[list[Observation], dict[str, Any]]:
    """Execute one of the 4 same-goal candidate skill chains using ONLY RGB-D observations."""
    if sim.cfg.target_drawer == "low":
        sim.reset(open_low_q=open_init_q, open_high_q=0.0)
    else:
        sim.reset(open_low_q=0.0, open_high_q=open_init_q)

    obs_seq: list[Observation] = []
    obs0 = sim.observe(skill_token=f"{chain_name}:init")
    obs_seq.append(obs0)

    obj_c, h_est, _, yaw_est = _estimate_object_from_obs(obs0)
    dx_in, dy_in, dz_in = _estimate_drawer_entry(obs0)
    ox, oy = float(obj_c[0]), float(obj_c[1])

    if chain_name == "Direct-Grasp-Place":
        grasp_z = max(0.055, min(0.115, h_est * 0.72 + 0.025))
        sim.move_to((ox, oy, 0.24), finger_ctrl=-0.022, steps=130, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=150, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=0.018, steps=130, skill_token="grasp")
        sim.move_to((ox, oy, 0.25), finger_ctrl=0.018, steps=150, skill_token="lift")
        obs_seq.append(sim.observe(skill_token="grasp_lift"))
        sim.move_to((dx_in, dy_in - 0.04, 0.23), finger_ctrl=0.018, steps=150, skill_token="transport")
        sim.move_to((dx_in, dy_in, dz_in + 0.045), finger_ctrl=0.018, steps=170, skill_token="insert")
        obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in, dz_in + 0.045), finger_ctrl=-0.020, steps=100, skill_token="release")
        sim.move_to((dx_in, dy_in - 0.10, 0.23), finger_ctrl=-0.020, steps=120, skill_token="retract")

    elif chain_name == "Topple-and-Regrasp":
        # Push top edge horizontally away from cabinet (-X)
        push_z = max(0.075, h_est - 0.010)
        sim.move_to((ox + 0.07, oy, push_z), finger_ctrl=0.020, steps=130, skill_token="topple_prep")
        sim.move_to((ox - 0.06, oy, push_z), finger_ctrl=0.020, steps=180, skill_token="topple")
        sim.move_to((ox - 0.06, oy, 0.26), finger_ctrl=-0.022, steps=140, skill_token="topple_clear")
        sim.step_idle(200)
        obs_mid = sim.observe(skill_token="post_topple")
        obs_seq.append(obs_mid)
        obj_c2, _, _, yaw2 = _estimate_object_from_obs(obs_mid)
        cx2, cy2 = float(obj_c2[0]), float(obj_c2[1])
        sim.move_to((cx2, cy2, 0.16), euler_xyz=(0, 0, yaw2), finger_ctrl=-0.022, steps=130, skill_token="regrasp_prep")
        sim.move_to((cx2, cy2, 0.047), euler_xyz=(0, 0, yaw2), finger_ctrl=-0.022, steps=150, skill_token="regrasp_down")
        sim.move_to((cx2, cy2, 0.047), euler_xyz=(0, 0, yaw2), finger_ctrl=0.016, steps=140, skill_token="regrasp_close")
        sim.move_to((cx2, cy2, 0.21), euler_xyz=(0, 0, yaw2), finger_ctrl=0.016, steps=150, skill_token="regrasp_lift")
        obs_seq.append(sim.observe(skill_token="grasp_lift"))
        sim.move_to((dx_in, dy_in - 0.04, 0.21), euler_xyz=(0, 0, 1.57), finger_ctrl=0.016, steps=160, skill_token="transport")
        sim.move_to((dx_in, dy_in, dz_in + 0.025), euler_xyz=(0, 0, 1.57), finger_ctrl=0.016, steps=170, skill_token="insert")
        obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in, dz_in + 0.025), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=100, skill_token="release")
        sim.move_to((dx_in, dy_in - 0.10, 0.22), euler_xyz=(0, 0, 0.0), finger_ctrl=-0.020, steps=120, skill_token="retract")

    elif chain_name == "In-Hand-Reorient":
        grasp_z = max(0.055, min(0.115, h_est * 0.72 + 0.025))
        sim.move_to((ox, oy, 0.24), finger_ctrl=-0.022, steps=130, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=150, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=0.018, steps=130, skill_token="grasp")
        sim.move_to((ox, oy, 0.24), finger_ctrl=0.018, steps=150, skill_token="lift")
        # Pitch wrist sideways so tall axis lies horizontal
        sim.move_to((ox, oy, 0.24), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=0.018, steps=160, skill_token="reorient")
        obs_seq.append(sim.observe(skill_token="grasp_lift"))
        sim.move_to((dx_in, dy_in - 0.05, 0.20), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=0.018, steps=150, skill_token="transport")
        sim.move_to((dx_in, dy_in, dz_in + 0.030), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=0.018, steps=170, skill_token="insert")
        obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in, dz_in + 0.030), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=-0.020, steps=100, skill_token="release")
        sim.move_to((dx_in, dy_in - 0.12, 0.22), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=-0.020, steps=130, skill_token="retract")

    else:  # Clearance-Detour: low front-entry slide beneath cabinet overhang lip
        grasp_z = max(0.050, min(0.105, h_est * 0.65 + 0.020))
        sim.move_to((ox, oy, 0.22), euler_xyz=(0, 0, yaw_est), finger_ctrl=-0.022, steps=130, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), euler_xyz=(0, 0, yaw_est), finger_ctrl=-0.022, steps=150, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), euler_xyz=(0, 0, yaw_est), finger_ctrl=0.018, steps=130, skill_token="grasp")
        sim.move_to((ox, oy, 0.16), euler_xyz=(0, 0, yaw_est), finger_ctrl=0.018, steps=140, skill_token="lift_low")
        obs_seq.append(sim.observe(skill_token="grasp_lift"))
        # Enter from low front approach (dx_in, dy_in - 0.11, dz_in + 0.025) then slide +Y under lip
        sim.move_to((dx_in, dy_in - 0.12, dz_in + 0.028), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=150, skill_token="detour_align")
        sim.move_to((dx_in, dy_in + 0.01, dz_in + 0.028), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=170, skill_token="detour_slide")
        obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in + 0.01, dz_in + 0.028), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=100, skill_token="release")
        sim.move_to((dx_in, dy_in - 0.14, dz_in + 0.035), euler_xyz=(0, 0, 0.0), finger_ctrl=-0.020, steps=130, skill_token="detour_exit")

    # Common closure stage across all 4 chains
    close_z = dz_in + 0.005
    sim.move_to((dx_in, dy_in - 0.21, close_z), finger_ctrl=0.020, steps=130, skill_token="close_prep")
    sim.move_to((dx_in, dy_in + 0.035, close_z), finger_ctrl=0.020, steps=210, skill_token="close_drawer")
    obs_seq.append(sim.observe(skill_token="close_drawer"))

    gt_eval = evaluate_insertion_and_closure_gt(sim)
    return obs_seq, gt_eval
