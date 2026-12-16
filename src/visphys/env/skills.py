"""Unified same-goal manipulation skill chains and offline physical bottleneck/success evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np

from visphys.env.simulator import VisPhysSim
from visphys.perception.rgbd_fusion import fuse_observation_clouds
from visphys.perception.segmentation import segment_observation
from visphys.types import Observation


def _estimate_object_from_obs(obs: Observation) -> tuple[np.ndarray, float, float, float, float]:
    """Non-GT RGB-D estimation of object center, height, minor width, major axis angle, and grasp Z."""
    pts, cols, nrm, _ = fuse_observation_clouds(obs, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs)
    op = seg.target_obj
    if len(op) < 8:
        hx, hy = obs.task_spec.get("target_obj_hint_xy", [-0.12, -0.05])
        return np.array([hx, hy, 0.06], dtype=np.float32), 0.12, 0.05, 0.0, 0.075
    p5_x, p95_x = float(np.percentile(op[:, 0], 5)), float(np.percentile(op[:, 0], 95))
    p5_y, p95_y = float(np.percentile(op[:, 1], 5)), float(np.percentile(op[:, 1], 95))
    cx, cy = 0.5 * (p5_x + p95_x), 0.5 * (p5_y + p95_y)
    cz = float(np.median(op[:, 2]))
    h_est = float(np.percentile(op[:, 2], 98))
    cov = np.cov(op[:, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    maj = eigvecs[:, int(np.argmax(eigvals))]
    yaw = float(np.arctan2(maj[1], maj[0]) - np.pi * 0.5)
    dx, dy = p95_x - p5_x, p95_y - p5_y
    w_est = float(np.clip(min(dx, dy) * 1.15, 0.036, 0.064))

    # Non-privileged RGB-D T-bottle flange detection: check if upper band is wider than mid stem
    upper = op[op[:, 2] > h_est * 0.72]
    mid = op[(op[:, 2] > h_est * 0.25) & (op[:, 2] < h_est * 0.65)]
    if len(upper) >= 5 and len(mid) >= 5:
        u_dx = float(np.percentile(upper[:, 0], 95) - np.percentile(upper[:, 0], 5))
        m_dx = float(np.percentile(mid[:, 0], 95) - np.percentile(mid[:, 0], 5))
        if u_dx > 1.25 * max(0.015, m_dx):
            grasp_z = max(0.052, min(0.118, h_est * 0.82 + 0.025))
            w_est = float(np.clip(u_dx * 1.10, 0.036, 0.064))
            return np.array([cx, cy, cz], dtype=np.float32), h_est, w_est, yaw, grasp_z

    grasp_z = max(0.048, min(0.115, h_est * 0.52 + 0.025))
    return np.array([cx, cy, cz], dtype=np.float32), h_est, w_est, yaw, grasp_z


def _estimate_drawer_entry(obs: Observation) -> tuple[float, float, float, float]:
    """Non-GT RGB-D estimation of open target drawer (x, y, z_bot, rim_z)."""
    pts, cols, nrm, _ = fuse_observation_clouds(obs, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs)
    tp = seg.target_part
    cx_h, cy_h = obs.task_spec.get("cabinet_hint_xy", [0.20, 0.24])
    if len(tp) >= 8:
        tx = 0.5 * (float(np.percentile(tp[:, 0], 2)) + float(np.percentile(tp[:, 0], 98)))
        front_y = float(np.percentile(tp[:, 1], 15))
        rim_z = float(np.percentile(tp[:, 2], 95))
        z_bot = max(0.014, rim_z - 0.072)
        return tx, front_y + 0.085, z_bot, rim_z
    return float(cx_h), float(cy_h - 0.16), 0.018, 0.090


def _f_close_from_width(w_est: float, preload: float = 0.0011) -> float:
    half_w = max(0.017, min(0.031, 0.5 * w_est))
    return float(np.clip(0.028 - (half_w - preload), -0.015, 0.020))


def _check_in_cavity(sim: VisPhysSim) -> tuple[bool, float, np.ndarray]:
    gt = sim.gt_state()
    cfg = sim.cfg
    cx, cy = cfg.cab_pos
    tx = cx - 0.125 if (cfg.cabinet_style == "side2" and cfg.target_drawer == "low") else (
        cx + 0.125 if (cfg.cabinet_style == "side2" and cfg.target_drawer == "high") else cx
    )
    half_w = 0.095 if cfg.cabinet_style == "side2" else 0.130
    bpos = gt["bottle_pos"]
    q_target = gt["drawer_low_q"] if cfg.target_drawer == "low" else gt["drawer_high_q"]
    z_low_bound = 0.015 if cfg.target_drawer == "low" or cfg.cabinet_style == "side2" else (0.018 + cfg.drawer_clearance_m + 0.008)
    z_high_bound = z_low_bound + cfg.drawer_clearance_m + 0.012
    in_x = abs(float(bpos[0]) - tx) < half_w
    in_y = (cy - 0.125 - q_target) < float(bpos[1]) < (cy + 0.125)
    in_z = z_low_bound <= float(bpos[2]) <= z_high_bound
    return bool(in_x and in_y and in_z), float(q_target), bpos


def evaluate_insertion_and_closure_gt(
    sim: VisPhysSim,
    grasp_ok: bool = True,
    insert_ok: bool = True,
    closure_hit: bool = False,
) -> dict[str, Any]:
    """Strictly offline GT evaluator for insertion, closure, and physical bottleneck stage."""
    in_cav, q_target, bpos = _check_in_cavity(sim)
    closed = q_target < 0.042
    success = bool(in_cav and closed and not closure_hit)
    if success:
        bottleneck = 3  # none
    elif not grasp_ok:
        bottleneck = 0  # grasp
    elif not insert_ok:
        bottleneck = 1  # insert
    else:
        bottleneck = 2  # closure/release interference
    return {
        "success": success,
        "in_cavity": in_cav,
        "drawer_closed": bool(closed),
        "closure_hit": bool(closure_hit),
        "grasp_ok": bool(grasp_ok),
        "insert_ok": bool(insert_ok),
        "bottleneck": int(bottleneck),
        "q_target": float(q_target),
        "bottle_pos": bpos.round(4).tolist(),
    }


def execute_skill_chain(
    sim: VisPhysSim,
    chain_name: str,
    open_init_q: float = 0.14,
    obs0: Observation | None = None,
    skip_intermediate_renders: bool = False,
) -> tuple[list[Observation], dict[str, Any]]:
    """Execute one of the 4 same-goal candidate skill chains using ONLY RGB-D observations."""
    if sim.cfg.target_drawer == "low":
        sim.reset(open_low_q=open_init_q, open_high_q=0.0)
    else:
        sim.reset(open_low_q=0.0, open_high_q=open_init_q)

    obs_seq: list[Observation] = []
    if obs0 is None:
        obs0 = sim.observe(skill_token=f"{chain_name}:init")
    obs_seq.append(obs0)

    obj_c, h_est, w_est, yaw_est, grasp_z_est = _estimate_object_from_obs(obs0)
    dx_in, dy_in, z_bot, rim_z = _estimate_drawer_entry(obs0)
    ox, oy = float(obj_c[0]), float(obj_c[1])
    f_close = _f_close_from_width(w_est, preload=0.0012)
    grasp_ok = False
    insert_ok = False

    if chain_name == "Direct-Grasp-Place":
        grasp_z = grasp_z_est
        sim.move_to((ox, oy, 0.22), finger_ctrl=-0.022, steps=110, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=120, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=f_close, steps=120, skill_token="grasp")
        sim.move_to((ox, oy, 0.26), finger_ctrl=f_close, steps=150, skill_token="lift")
        st_g = sim.gt_state()
        grasp_ok = float(st_g["bottle_pos"][2]) > 0.10 and float(np.linalg.norm(st_g["bottle_pos"] - st_g["palm_pos"])) < 0.14
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="grasp_lift"))
        # High vertical descent above open drawer, then gentle placement inside drawer
        sim.move_to((dx_in, dy_in - 0.01, 0.25), finger_ctrl=f_close, steps=140, skill_token="transport")
        sim.move_to((dx_in, dy_in, z_bot + grasp_z + 0.008), finger_ctrl=f_close, steps=160, skill_token="insert")
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in, z_bot + grasp_z + 0.008), finger_ctrl=-0.020, steps=90, skill_token="release")
        sim.step_idle(60)
        insert_ok = _check_in_cavity(sim)[0]
        sim.move_to((dx_in, dy_in, 0.25), finger_ctrl=-0.020, steps=90, skill_token="retract_up")
        sim.move_to((dx_in, dy_in - 0.22, 0.25), finger_ctrl=-0.020, steps=90, skill_token="retract")

    elif chain_name == "Topple-and-Regrasp":
        push_z = max(0.062, h_est - 0.016)
        sim.move_to((ox, oy + 0.085, 0.24), finger_ctrl=0.020, steps=110, skill_token="topple_high")
        sim.move_to((ox, oy + 0.085, push_z), finger_ctrl=0.020, steps=100, skill_token="topple_prep")
        sim.move_to((ox, oy - 0.045, push_z), finger_ctrl=0.020, steps=180, skill_token="topple")
        sim.move_to((ox, oy - 0.08, 0.24), finger_ctrl=-0.022, steps=120, skill_token="topple_clear")
        sim.step_idle(140)
        obs_mid = sim.observe(skill_token="post_topple")
        if not skip_intermediate_renders:
            obs_seq.append(obs_mid)
        obj_c2, _, w2, yaw2, _ = _estimate_object_from_obs(obs_mid)
        cx2, cy2 = float(obj_c2[0]), float(obj_c2[1])
        fc2 = _f_close_from_width(w2 * 0.82, preload=0.0022)
        sim.move_to((cx2, cy2, 0.17), euler_xyz=(0, 0, yaw2), finger_ctrl=-0.022, steps=120, skill_token="regrasp_prep")
        sim.move_to((cx2, cy2, 0.048), euler_xyz=(0, 0, yaw2), finger_ctrl=-0.022, steps=120, skill_token="regrasp_down")
        sim.move_to((cx2, cy2, 0.048), euler_xyz=(0, 0, yaw2), finger_ctrl=fc2, steps=120, skill_token="regrasp_close")
        sim.move_to((cx2, cy2, 0.23), euler_xyz=(0, 0, yaw2), finger_ctrl=fc2, steps=140, skill_token="regrasp_lift")
        st_g = sim.gt_state()
        grasp_ok = float(st_g["bottle_pos"][2]) > 0.09 and float(np.linalg.norm(st_g["bottle_pos"] - st_g["palm_pos"])) < 0.14
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="grasp_lift"))
        sim.move_to((dx_in, dy_in - 0.01, 0.23), euler_xyz=(0, 0, 1.57), finger_ctrl=fc2, steps=150, skill_token="transport")
        sim.move_to((dx_in, dy_in, z_bot + 0.062), euler_xyz=(0, 0, 1.57), finger_ctrl=fc2, steps=150, skill_token="insert")
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in, z_bot + 0.062), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=90, skill_token="release")
        sim.step_idle(60)
        insert_ok = _check_in_cavity(sim)[0]
        sim.move_to((dx_in, dy_in, 0.23), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=90, skill_token="retract_up")
        sim.move_to((dx_in, dy_in - 0.22, 0.23), euler_xyz=(0, 0, 0.0), finger_ctrl=-0.020, steps=100, skill_token="retract")

    elif chain_name == "In-Hand-Reorient":
        grasp_z = grasp_z_est
        f_close_ih = _f_close_from_width(w_est, preload=0.0020)
        x_shift = -float(np.clip((grasp_z - 0.5 * h_est - 0.025) * 0.75, -0.045, 0.045))
        sim.move_to((ox, oy, 0.22), finger_ctrl=-0.022, steps=110, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=120, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), finger_ctrl=f_close_ih, steps=120, skill_token="grasp")
        sim.move_to((ox, oy, 0.24), finger_ctrl=f_close_ih, steps=140, skill_token="lift")
        sim.move_to((ox, oy, 0.24), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=f_close_ih, steps=160, skill_token="reorient")
        st_g = sim.gt_state()
        grasp_ok = float(st_g["bottle_pos"][2]) > 0.10 and float(np.linalg.norm(st_g["bottle_pos"] - st_g["palm_pos"])) < 0.15
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="grasp_lift"))
        # Wrist sits sideways, so finger grasp height is small; descend gently inside drawer
        sim.move_to((dx_in + x_shift, dy_in - 0.02, 0.23), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=f_close_ih, steps=140, skill_token="transport")
        sim.move_to((dx_in + x_shift, dy_in, z_bot + 0.074), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=f_close_ih, steps=150, skill_token="insert")
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in + x_shift, dy_in, z_bot + 0.074), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=-0.020, steps=90, skill_token="release")
        sim.step_idle(60)
        insert_ok = _check_in_cavity(sim)[0]
        sim.move_to((dx_in + x_shift, dy_in, 0.23), euler_xyz=(0.0, 1.48, 0.0), finger_ctrl=-0.020, steps=90, skill_token="retract_up")
        sim.move_to((dx_in, dy_in - 0.22, 0.23), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=-0.020, steps=100, skill_token="retract")

    else:  # Clearance-Detour: low front-entry horizontal slide under upper shelf overhang
        grasp_z = grasp_z_est
        slide_z = min(rim_z + grasp_z + 0.010, 0.174)
        sim.move_to((ox, oy, 0.22), euler_xyz=(0, 0, yaw_est), finger_ctrl=-0.022, steps=110, skill_token="approach")
        sim.move_to((ox, oy, grasp_z), euler_xyz=(0, 0, yaw_est), finger_ctrl=-0.022, steps=120, skill_token="descend")
        sim.move_to((ox, oy, grasp_z), euler_xyz=(0, 0, yaw_est), finger_ctrl=f_close, steps=120, skill_token="grasp")
        sim.move_to((ox, oy, slide_z), euler_xyz=(0, 0, yaw_est), finger_ctrl=f_close, steps=130, skill_token="lift_low")
        st_g = sim.gt_state()
        grasp_ok = float(st_g["bottle_pos"][2]) > 0.08 and float(np.linalg.norm(st_g["bottle_pos"] - st_g["palm_pos"])) < 0.14
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="grasp_lift"))
        # Enter from low front approach and slide +Y over rim beneath upper overhang slab
        sim.move_to((dx_in, dy_in - 0.15, slide_z), euler_xyz=(0, 0, 1.57), finger_ctrl=f_close, steps=150, skill_token="detour_align")
        sim.move_to((dx_in, dy_in + 0.015, slide_z), euler_xyz=(0, 0, 1.57), finger_ctrl=f_close, steps=150, skill_token="detour_slide")
        sim.move_to((dx_in, dy_in + 0.015, z_bot + grasp_z + 0.008), euler_xyz=(0, 0, 1.57), finger_ctrl=f_close, steps=100, skill_token="detour_lower")
        if not skip_intermediate_renders:
            obs_seq.append(sim.observe(skill_token="place_in_drawer"))
        sim.move_to((dx_in, dy_in + 0.015, z_bot + grasp_z + 0.008), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=90, skill_token="release")
        sim.step_idle(60)
        insert_ok = _check_in_cavity(sim)[0]
        sim.move_to((dx_in, dy_in + 0.015, slide_z), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=80, skill_token="detour_up")
        sim.move_to((dx_in, dy_in - 0.22, slide_z), euler_xyz=(0, 0, 0.0), finger_ctrl=-0.020, steps=110, skill_token="detour_exit")

    # Common closure stage below cab_lip (palm top ~0.088 < 0.093 cab_lip bottom)
    close_z = z_bot + 0.050
    sim.move_to((dx_in, dy_in - 0.22, close_z), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=0.020, steps=130, skill_token="close_prep")
    if not skip_intermediate_renders:
        obs_seq.append(sim.observe(skill_token="close_drawer"))
    sim.move_to(
        (dx_in, dy_in - 0.06, close_z),
        euler_xyz=(0.0, 0.0, 0.0),
        finger_ctrl=0.020,
        steps=105,
        skill_token="close_drawer",
        track_obj_cab_collision=True,
    )
    hit1 = sim.last_move_obj_cab_hit
    if not skip_intermediate_renders:
        obs_seq.append(sim.observe(skill_token="close_drawer"))
    sim.move_to(
        (dx_in, dy_in + 0.095, close_z),
        euler_xyz=(0.0, 0.0, 0.0),
        finger_ctrl=0.020,
        steps=105,
        skill_token="close_drawer",
        track_obj_cab_collision=True,
    )
    hit2 = sim.last_move_obj_cab_hit
    closure_hit = bool(hit1 or hit2)
    if not skip_intermediate_renders:
        obs_seq.append(sim.observe(skill_token="close_drawer"))

    gt_eval = evaluate_insertion_and_closure_gt(sim, grasp_ok=grasp_ok, insert_ok=insert_ok, closure_hit=closure_hit)
    return obs_seq, gt_eval
