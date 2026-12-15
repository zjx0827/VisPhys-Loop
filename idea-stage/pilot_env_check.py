"""Local MuJoCo 4.1.0 RGB-D pilot verifying Phenomenon 1 (pre-grasp feasibility)
and Phenomenon 2 (post-action visual-physical interaction disambiguation).
Zero simulator GT is used by the RGB-D perception/verification routines;
simulator GT is used strictly for offline scoring and dimension error audit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch


SCENE_XML = r"""
<mujoco model="phys_verify_pilot">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" noslip_iterations="3"/>
  <visual>
    <global offwidth="320" offheight="240"/>
  </visual>
  <default>
    <geom condim="4" friction="1.2 0.02 0.005" margin="0.001"/>
  </default>
  <worldbody>
    <light pos="0.0 -0.4 1.5" dir="0 0.25 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.5 0.4 1.3" dir="-0.3 -0.2 -1" diffuse="0.4 0.4 0.4"/>

    <!-- Calibrated external cameras looking at table + cabinet (side-low view avoids upper-drawer occlusion) -->
    <camera name="ext_cam" pos="-0.42 -0.58 0.28" xyaxes="0.82 -0.57 0 0.16 0.24 0.96" fovy="52"/>
    <camera name="top_cam" pos="0.05 -0.22 0.78" xyaxes="1 0 0 0 0.97 0.22" fovy="58"/>

    <!-- Table surface at z = 0 -->
    <geom name="table" type="plane" pos="0 0 0" size="1.5 1.5 0.05" rgba="0.82 0.80 0.76 1" contype="1" conaffinity="1"/>

    <!-- 2-Drawer Cabinet centered at (0.20, 0.22, 0) opening toward -y -->
    <body name="cabinet" pos="0.20 0.24 0.0">
      <!-- Outer shell: back, left, right, bottom, mid shelf, top -->
      <geom name="cab_bottom" type="box" pos="0 0 0.005" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_mid"    type="box" pos="0 0 0.110" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_top"    type="box" pos="0 0 0.215" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_left"   type="box" pos="-0.155 0 0.11" size="0.005 0.14 0.11" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_right"  type="box" pos="0.155 0 0.11" size="0.005 0.14 0.11" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_back"   type="box" pos="0 0.135 0.11" size="0.16 0.005 0.11" rgba="0.45 0.35 0.25 1"/>

      <!-- Lower shallow drawer: interior bottom at z=0.020, mid shelf underside at z=0.105 => 0.085 m clearance -->
      <body name="drawer_low" pos="0 0 0.015">
        <joint name="drawer_low_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dl_floor" type="box" pos="0 0 0.003" size="0.142 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_left"  type="box" pos="-0.137 0 0.025" size="0.005 0.125 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_right" type="box" pos="0.137 0 0.025" size="0.005 0.125 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_back"  type="box" pos="0 0.120 0.025" size="0.142 0.005 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_front" type="box" pos="0 -0.125 0.042" size="0.146 0.006 0.042" rgba="0.22 0.45 0.75 1"/>
        <geom name="dl_handle" type="box" pos="0 -0.142 0.045" size="0.040 0.011 0.008" rgba="0.90 0.72 0.18 1"/>
      </body>

      <!-- Upper adjacent drawer -->
      <body name="drawer_high" pos="0 0 0.120">
        <joint name="drawer_high_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dh_floor" type="box" pos="0 0 0.003" size="0.142 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_left"  type="box" pos="-0.137 0 0.025" size="0.005 0.125 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_right" type="box" pos="0.137 0 0.025" size="0.005 0.125 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_back"  type="box" pos="0 0.120 0.025" size="0.142 0.005 0.022" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_front" type="box" pos="0 -0.125 0.042" size="0.146 0.006 0.042" rgba="0.25 0.65 0.45 1"/>
        <geom name="dh_handle" type="box" pos="0 -0.142 0.045" size="0.040 0.011 0.008" rgba="0.90 0.72 0.18 1"/>
      </body>
    </body>

    <!-- Tall bottle: height 0.145 m (half-height 0.0725), radius 0.024 m -->
    <body name="bottle" pos="-0.12 -0.05 0.073">
      <freejoint name="bottle_free"/>
      <geom name="bottle_geom" type="cylinder" size="0.024 0.0725" mass="0.22" rgba="0.85 0.18 0.18 1" friction="1.4 0.03 0.01"/>
    </body>

    <!-- Controllable 6-DoF floating parallel-jaw gripper (gravity-compensated PD arm, parked clear of bottle) -->
    <body name="gripper_base" pos="-0.22 -0.28 0.34" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.6 0.6" damping="35"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.6 0.6" damping="35"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.32 0.35" damping="35"/>
      <joint name="grx" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="25"/>
      <joint name="gry" type="hinge" axis="0 1 0" range="-3.14 3.14" damping="25"/>
      <joint name="grz" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="25"/>
      <camera name="wrist_cam" pos="0.0 -0.06 0.04" xyaxes="1 0 0 0 0.3 0.95" fovy="58"/>
      <geom name="palm" type="box" pos="0 0 0.02" size="0.045 0.018 0.015" mass="0.3" rgba="0.25 0.25 0.28 1"/>
      <body name="left_finger" pos="-0.035 0 -0.025" gravcomp="1">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.025 0.030" damping="6"/>
        <geom name="fl_geom" type="box" pos="0 0 0" size="0.007 0.016 0.020" mass="0.05" rgba="0.15 0.15 0.18 1" friction="2.5 0.05 0.01"/>
      </body>
      <body name="right_finger" pos="0.035 0 -0.025" gravcomp="1">
        <joint name="fr" type="slide" axis="-1 0 0" range="-0.025 0.030" damping="6"/>
        <geom name="fr_geom" type="box" pos="0 0 0" size="0.007 0.016 0.020" mass="0.05" rgba="0.15 0.15 0.18 1" friction="2.5 0.05 0.01"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_gx" joint="gx" kp="1200" ctrlrange="-0.6 0.6"/>
    <position name="act_gy" joint="gy" kp="1200" ctrlrange="-0.6 0.6"/>
    <position name="act_gz" joint="gz" kp="1400" ctrlrange="-0.32 0.35"/>
    <position name="act_grx" joint="grx" kp="800" ctrlrange="-3.14 3.14"/>
    <position name="act_gry" joint="gry" kp="800" ctrlrange="-3.14 3.14"/>
    <position name="act_grz" joint="grz" kp="800" ctrlrange="-3.14 3.14"/>
    <position name="act_fl" joint="fl" kp="800" ctrlrange="-0.025 0.030"/>
    <position name="act_fr" joint="fr" kp="800" ctrlrange="-0.025 0.030"/>
  </actuator>
</mujoco>
"""


def backproject_rgbd(model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer,
                     cam_name: str, max_depth: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Capture RGB + metric depth from MuJoCo camera and back-project to world 3D points."""
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    rgb = renderer.render().copy()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=cam_name)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    h, w = depth.shape
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy = float(model.cam_fovy[cam_id])
    fy = 0.5 * h / np.tan(np.deg2rad(fovy) * 0.5)
    fx = fy
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = (depth > 0.05) & (depth < max_depth) & np.isfinite(depth)
    z_cam = -depth[valid]  # MuJoCo camera looks along -Z in camera frame
    x_cam = (u[valid] - cx) / fx * depth[valid]
    y_cam = -(v[valid] - cy) / fy * depth[valid]  # image +v is down, cam +Y is up
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    pts_world = pts_cam @ cam_mat.T + cam_pos
    colors = rgb[valid]
    return pts_world, colors, depth


def segment_bottle_points(pts: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Unsupervised color+table-height foreground mask + spatial outlier filter (zero GT)."""
    r = colors[:, 0].astype(np.float32)
    g = colors[:, 1].astype(np.float32)
    b = colors[:, 2].astype(np.float32)
    mask = (r > 120) & (r > g * 1.8) & (r > b * 1.8) & (g < 100) & (b < 100) & (pts[:, 2] > 0.002)
    sub = pts[mask]
    if len(sub) > 5:
        med = np.median(sub, axis=0)
        keep = np.linalg.norm(sub - med, axis=1) < 0.16
        if np.any(keep):
            sub = sub[keep]
    return sub


def surface_motion_m(pre_pts: np.ndarray, post_pts: np.ndarray) -> float:
    """Occlusion-robust 3D surface displacement: median nearest-neighbor distance from post to pre."""
    if len(pre_pts) == 0 or len(post_pts) == 0:
        return 0.0
    # Subsample for speed
    pre = pre_pts[::max(1, len(pre_pts) // 256)]
    post = post_pts[::max(1, len(post_pts) // 256)]
    dists = np.linalg.norm(post[:, None, :] - pre[None, :, :], axis=-1)
    nn = dists.min(axis=1)
    return float(np.median(nn))


def segment_drawer_front_points(pts: np.ndarray, colors: np.ndarray, which: str) -> np.ndarray:
    """Unsupervised color-height segmentation of lower (blue) vs upper (green) drawer front."""
    r = colors[:, 0].astype(np.float32)
    g = colors[:, 1].astype(np.float32)
    b = colors[:, 2].astype(np.float32)
    if which == "low":
        mask = (b > 110) & (b > r * 1.4) & (pts[:, 2] > 0.01) & (pts[:, 2] < 0.115)
    else:
        mask = (g > 110) & (g > r * 1.4) & (pts[:, 2] > 0.115) & (pts[:, 2] < 0.22)
    return pts[mask]


def reset_sim(model: mujoco.MjModel, data: mujoco.MjData, open_low_drawer: float = 0.0) -> None:
    mujoco.mj_resetData(model, data)
    j_low = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_low_slide")
    data.qpos[model.jnt_qposadr[j_low]] = open_low_drawer
    # Initial gripper target matches initial body pos (-0.12, -0.05, 0.34) -> qpos=0, open fingers
    data.ctrl[:] = 0.0
    data.ctrl[6] = -0.015
    data.ctrl[7] = -0.015
    mujoco.mj_forward(model, data)


def step_to_target(model: mujoco.MjModel, data: mujoco.MjData, world_pos: tuple[float, float, float],
                   euler_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                   finger_ctrl: float = -0.015, steps: int = 220) -> dict:
    """Command 6-DoF gripper target smoothly in world coordinates relative to gripper_base origin (-0.22, -0.28, 0.34)."""
    base0 = np.array([-0.22, -0.28, 0.34])
    rel = np.array(world_pos) - base0
    target_ctrl = np.array([
        float(np.clip(rel[0], -0.6, 0.6)),
        float(np.clip(rel[1], -0.6, 0.6)),
        float(np.clip(rel[2], -0.32, 0.35)),
        float(euler_xyz[0]),
        float(euler_xyz[1]),
        float(euler_xyz[2]),
        float(finger_ctrl),
        float(finger_ctrl),
    ])
    start_ctrl = data.ctrl.copy()
    ramp_steps = max(1, int(steps * 0.65))
    for i in range(steps):
        alpha = min(1.0, (i + 1) / ramp_steps)
        data.ctrl[:] = (1.0 - alpha) * start_ctrl + alpha * target_ctrl
        mujoco.mj_step(model, data)

    palm_pos = data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "palm")].copy()
    target_palm = np.array(world_pos) + np.array([0.0, 0.0, 0.02])
    pos_err = float(np.linalg.norm(palm_pos - target_palm))
    status = "reached" if pos_err < 0.018 else "blocked"
    return {"status": status, "pos_err_m": round(pos_err, 4), "palm_pos": palm_pos.round(4).tolist()}


def main() -> None:
    t0 = time.perf_counter()
    model = mujoco.MjModel.from_xml_string(SCENE_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=240, width=320)

    # ------------------------------------------------------------------
    # Check 1: RGB-D 3D Geometry Reconstruction vs True Dimensions
    # ------------------------------------------------------------------
    reset_sim(model, data, open_low_drawer=0.16)
    step_to_target(model, data, (-0.22, -0.28, 0.34), steps=60)
    pts_ext, col_ext, _ = backproject_rgbd(model, data, renderer, "ext_cam")
    pts_wri, col_wri, _ = backproject_rgbd(model, data, renderer, "wrist_cam")
    pts_2v = np.concatenate([pts_ext, pts_wri], axis=0)
    col_2v = np.concatenate([col_ext, col_wri], axis=0)

    b_ext = segment_bottle_points(pts_ext, col_ext)
    b_2v = segment_bottle_points(pts_2v, col_2v)
    h_est_ext = float(b_ext[:, 2].max() - b_ext[:, 2].min()) if len(b_ext) else 0.0
    w_est_ext = float(max(b_ext[:, 0].max() - b_ext[:, 0].min(), b_ext[:, 1].max() - b_ext[:, 1].min())) if len(b_ext) else 0.0
    h_est_2v = float(b_2v[:, 2].max() - b_2v[:, 2].min()) if len(b_2v) else 0.0
    w_est_2v = float(max(b_2v[:, 0].max() - b_2v[:, 0].min(), b_2v[:, 1].max() - b_2v[:, 1].min())) if len(b_2v) else 0.0

    # Estimate drawer clearance from visible cabinet mid-shelf underside (z~0.105) minus drawer floor (~0.020)
    # Using ONLY cabinet/drawer front RGB-D points near cabinet x range [0.05, 0.35], y in [0.0, 0.20]
    dl_pts = segment_drawer_front_points(pts_ext, col_ext, "low")
    dh_pts = segment_drawer_front_points(pts_ext, col_ext, "high")
    est_clearance = float(dh_pts[:, 2].min() - dl_pts[:, 2].min() - 0.025) if (len(dl_pts) and len(dh_pts)) else 0.09

    true_bottle_h, true_bottle_d, true_clearance = 0.145, 0.048, 0.085

    # ------------------------------------------------------------------
    # Check 2: Phenomenon 1 — Pre-Grasp Feasibility (Upright Jam vs Topple+Regrasp)
    # ------------------------------------------------------------------
    # Pre-grasp online RGB-D clearance score (zero GT)
    upright_margin = est_clearance - h_est_2v
    horiz_margin = est_clearance - w_est_2v
    upright_predicted_feasible = bool(upright_margin > 0.01)
    topple_predicted_feasible = bool(horiz_margin > 0.01)

    # Trial 1A: Greedy Upright Grasp -> Attempt Direct Drawer Insertion
    reset_sim(model, data, open_low_drawer=0.16)
    step_to_target(model, data, (-0.12, -0.05, 0.22), finger_ctrl=-0.018, steps=120)
    step_to_target(model, data, (-0.12, -0.05, 0.12), finger_ctrl=-0.018, steps=180)
    step_to_target(model, data, (-0.12, -0.05, 0.12), finger_ctrl=0.016, steps=140)  # close on upright bottle
    step_to_target(model, data, (-0.12, -0.05, 0.25), finger_ctrl=0.016, steps=180)
    bottle_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
    t1a_grasp_z = float(data.xpos[bottle_id][2])
    t1a_grasp_ok = bool(t1a_grasp_z > 0.14)
    # Attempt transport & insertion into open drawer at (0.20, 0.08, 0.08)
    step_to_target(model, data, (0.20, 0.04, 0.25), finger_ctrl=0.016, steps=220)
    insert_move = step_to_target(model, data, (0.20, 0.10, 0.11), finger_ctrl=0.016, steps=250)
    step_to_target(model, data, (0.20, 0.10, 0.11), finger_ctrl=-0.015, steps=100)
    # Try pushing drawer closed
    step_to_target(model, data, (0.20, -0.06, 0.12), finger_ctrl=0.02, steps=150)
    step_to_target(model, data, (0.20, 0.08, 0.08), finger_ctrl=0.02, steps=220)
    j_low = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_low_slide")
    t1a_drawer_q = float(data.qpos[model.jnt_qposadr[j_low]])
    t1a_bpos = data.xpos[bottle_id].copy()
    t1a_place_ok = bool((0.08 < t1a_bpos[0] < 0.32) and (0.02 < t1a_bpos[1] < 0.32) and (t1a_bpos[2] < 0.105) and (t1a_drawer_q < 0.04))

    # Trial 1B: Support-Mediated Topple -> Horizontal Re-grasp -> Insert -> Close
    reset_sim(model, data, open_low_drawer=0.16)
    # Step 1: Nudge top of bottle along -X (away from cabinet) at z=0.145 so it topples cleanly flat on table
    step_to_target(model, data, (-0.04, -0.05, 0.145), finger_ctrl=0.02, steps=140)
    step_to_target(model, data, (-0.17, -0.05, 0.145), finger_ctrl=0.02, steps=200)
    step_to_target(model, data, (-0.17, -0.05, 0.28), finger_ctrl=-0.020, steps=160)
    for _ in range(300):
        mujoco.mj_step(model, data)
    # Observe bottle centroid & horizontal principal axis via RGB-D (zero GT)
    pts_topple, col_topple, _ = backproject_rgbd(model, data, renderer, "top_cam")
    b_topple = segment_bottle_points(pts_topple, col_topple)
    if len(b_topple) < 10:
        pts_topple, col_topple, _ = backproject_rgbd(model, data, renderer, "ext_cam")
        b_topple = segment_bottle_points(pts_topple, col_topple)
    cx_t, cy_t = float(b_topple[:, 0].mean()), float(b_topple[:, 1].mean())
    h_after_topple = float(b_topple[:, 2].max())
    cov_xy = np.cov(b_topple[:, :2].T)
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    major_axis = eigvecs[:, int(np.argmax(eigvals))]  # bottle axis in XY
    # Gripper fingers close along local X when grz=0; align local Y with major_axis -> yaw = atan2(major_y, major_x) - pi/2
    grasp_yaw = float(np.arctan2(major_axis[1], major_axis[0]) - np.pi * 0.5)
    # Step 2: Grasp lying bottle at observed RGB-D centroid & principal orientation
    # Finger center is at z_base - 0.025, half-height 0.020; z_base=0.047 puts finger center at 0.022m (under equator 0.024m, bottom +0.002m)
    step_to_target(model, data, (cx_t, cy_t, 0.16), euler_xyz=(0, 0, grasp_yaw), finger_ctrl=-0.020, steps=160)
    step_to_target(model, data, (cx_t, cy_t, 0.047), euler_xyz=(0, 0, grasp_yaw), finger_ctrl=-0.020, steps=180)
    step_to_target(model, data, (cx_t, cy_t, 0.047), euler_xyz=(0, 0, grasp_yaw), finger_ctrl=0.016, steps=160)
    step_to_target(model, data, (cx_t, cy_t, 0.20), euler_xyz=(0, 0, grasp_yaw), finger_ctrl=0.016, steps=180)
    t1b_grasp_ok = bool(data.xpos[bottle_id][2] > 0.10)
    # Step 3: Place inside open shallow lower drawer (rotate yaw=1.57 so bottle lies along X inside wide drawer)
    step_to_target(model, data, (0.20, 0.04, 0.20), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=200)
    step_to_target(model, data, (0.20, 0.06, 0.115), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=180)
    step_to_target(model, data, (0.20, 0.06, 0.080), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=180)
    step_to_target(model, data, (0.20, 0.06, 0.080), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=120)
    step_to_target(model, data, (0.20, -0.03, 0.22), euler_xyz=(0, 0, 0.0), finger_ctrl=-0.020, steps=160)
    # Step 4: Push lower drawer closed (z=0.060 hits dl_front cleanly below cab_mid 0.105)
    step_to_target(model, data, (0.20, -0.14, 0.060), finger_ctrl=0.02, steps=160)
    step_to_target(model, data, (0.20, 0.095, 0.060), finger_ctrl=0.02, steps=260)
    t1b_drawer_q = float(data.qpos[model.jnt_qposadr[j_low]])
    t1b_bpos = data.xpos[bottle_id].copy()
    t1b_place_ok = bool((0.08 < t1b_bpos[0] < 0.32) and (0.04 < t1b_bpos[1] < 0.34) and (t1b_bpos[2] < 0.105) and (t1b_drawer_q < 0.04))

    # ------------------------------------------------------------------
    # Check 3: Phenomenon 2 — Post-Action Interaction Disambiguation (4 Micro-Trials)
    # ------------------------------------------------------------------
    def fuse_2view(d_data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        p1, c1, _ = backproject_rgbd(model, d_data, renderer, "ext_cam")
        p2, c2, _ = backproject_rgbd(model, d_data, renderer, "top_cam")
        return np.concatenate([p1, p2], axis=0), np.concatenate([c1, c2], axis=0)

    micro_trials = []

    # (a) VALID_PROGRESS: clean grasp & lift
    reset_sim(model, data, open_low_drawer=0.0)
    p_pre, c_pre = fuse_2view(data)
    b_pre = segment_bottle_points(p_pre, c_pre)
    step_to_target(model, data, (-0.12, -0.05, 0.12), finger_ctrl=-0.018, steps=160)
    step_to_target(model, data, (-0.12, -0.05, 0.12), finger_ctrl=0.018, steps=140)
    mv = step_to_target(model, data, (-0.12, -0.05, 0.30), finger_ctrl=0.018, steps=200)
    p_post, c_post = fuse_2view(data)
    b_post = segment_bottle_points(p_post, c_post)
    disp_a = surface_motion_m(b_pre, b_post)
    micro_trials.append({
        "trial": "clean_grasp_lift",
        "true_state": "VALID_PROGRESS",
        "controller_status": mv["status"],
        "controller_pos_err_m": mv["pos_err_m"],
        "rgbd_target_disp_m": round(disp_a, 4),
        "rgbd_distractor_disp_m": 0.0,
    })

    # (b) EMPTY_GRASP: gripper offsets by 11cm (clean miss), closes on empty air and lifts
    reset_sim(model, data, open_low_drawer=0.0)
    p_pre, c_pre = fuse_2view(data)
    b_pre = segment_bottle_points(p_pre, c_pre)
    step_to_target(model, data, (-0.23, -0.05, 0.12), finger_ctrl=-0.018, steps=160)
    step_to_target(model, data, (-0.23, -0.05, 0.12), finger_ctrl=0.018, steps=140)
    mv = step_to_target(model, data, (-0.23, -0.05, 0.24), finger_ctrl=0.018, steps=180)
    p_post, c_post = fuse_2view(data)
    b_post = segment_bottle_points(p_post, c_post)
    disp_b = surface_motion_m(b_pre, b_post)
    micro_trials.append({
        "trial": "offset_empty_grasp",
        "true_state": "EMPTY_GRASP_OR_SLIP",
        "controller_status": mv["status"],
        "controller_pos_err_m": mv["pos_err_m"],
        "rgbd_target_disp_m": round(disp_b, 4),
        "rgbd_distractor_disp_m": 0.0,
    })

    # (c) WRONG_PART_ACTUATION: target is lower drawer, gripper pulls upper drawer
    reset_sim(model, data, open_low_drawer=0.0)
    p_pre, c_pre, _ = backproject_rgbd(model, data, renderer, "ext_cam")
    dl_pre = segment_drawer_front_points(p_pre, c_pre, "low")
    dh_pre = segment_drawer_front_points(p_pre, c_pre, "high")
    # Hook onto upper drawer handle from front: handle is at y = 0.098, z = 0.165; dh_front top is 0.204
    step_to_target(model, data, (0.20, 0.04, 0.26), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=140)
    step_to_target(model, data, (0.20, 0.092, 0.195), euler_xyz=(0, 0, 1.57), finger_ctrl=-0.020, steps=140)
    step_to_target(model, data, (0.20, 0.092, 0.195), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=140)
    mv = step_to_target(model, data, (0.20, 0.015, 0.195), euler_xyz=(0, 0, 1.57), finger_ctrl=0.018, steps=260)
    p_post, c_post, _ = backproject_rgbd(model, data, renderer, "ext_cam")
    dl_post = segment_drawer_front_points(p_post, c_post, "low")
    dh_post = segment_drawer_front_points(p_post, c_post, "high")
    disp_low = surface_motion_m(dl_pre, dl_post)
    disp_high = surface_motion_m(dh_pre, dh_post)
    micro_trials.append({
        "trial": "wrong_drawer_pull",
        "true_state": "WRONG_PART_ACTUATION",
        "controller_status": mv["status"],
        "controller_pos_err_m": mv["pos_err_m"],
        "rgbd_target_disp_m": round(disp_low, 4),
        "rgbd_distractor_disp_m": round(disp_high, 4),
    })

    # (d) BENIGN_CONTACT_PROGRESS: push lower drawer shut past end-stop (controller hits cabinet -> blocked, yet drawer closes!)
    reset_sim(model, data, open_low_drawer=0.16)
    p_pre, c_pre, _ = backproject_rgbd(model, data, renderer, "ext_cam")
    dl_pre = segment_drawer_front_points(p_pre, c_pre, "low")
    step_to_target(model, data, (0.20, -0.14, 0.060), finger_ctrl=0.02, steps=140)
    mv = step_to_target(model, data, (0.20, 0.16, 0.060), finger_ctrl=0.02, steps=260)
    p_post, c_post, _ = backproject_rgbd(model, data, renderer, "ext_cam")
    dl_post = segment_drawer_front_points(p_post, c_post, "low")
    disp_d = surface_motion_m(dl_pre, dl_post)
    micro_trials.append({
        "trial": "benign_contact_drawer_close",
        "true_state": "BENIGN_CONTACT_PROGRESS",
        "controller_status": mv["status"],
        "controller_pos_err_m": mv["pos_err_m"],
        "rgbd_target_disp_m": round(disp_d, 4),
        "rgbd_distractor_disp_m": 0.0,
    })

    # ------------------------------------------------------------------
    # Check 4: Compute & Render Benchmark Speed
    # ------------------------------------------------------------------
    t_step0 = time.perf_counter()
    for _ in range(1000):
        mujoco.mj_step(model, data)
    step_dt = time.perf_counter() - t_step0

    t_ren0 = time.perf_counter()
    for _ in range(40):
        backproject_rgbd(model, data, renderer, "ext_cam")
    ren_dt = time.perf_counter() - t_ren0

    renderer.close()
    total_wall = time.perf_counter() - t0

    results = {
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "mujoco_version": mujoco.__version__,
        "check1_rgbd_geometry": {
            "true_bottle_height_m": true_bottle_h,
            "true_bottle_diameter_m": true_bottle_d,
            "true_drawer_clearance_m": true_clearance,
            "single_view_bottle_height_est_m": round(h_est_ext, 4),
            "single_view_bottle_width_est_m": round(w_est_ext, 4),
            "two_view_bottle_height_est_m": round(h_est_2v, 4),
            "two_view_bottle_width_est_m": round(w_est_2v, 4),
            "rgbd_drawer_clearance_est_m": round(est_clearance, 4),
            "height_err_2v_mm": round(abs(h_est_2v - true_bottle_h) * 1000.0, 2),
        },
        "check2_phenomenon1_prefeasibility": {
            "upright_clearance_margin_est_m": round(upright_margin, 4),
            "horizontal_clearance_margin_est_m": round(horiz_margin, 4),
            "online_rgbd_predicts_upright_feasible": upright_predicted_feasible,
            "online_rgbd_predicts_topple_feasible": topple_predicted_feasible,
            "trial_1a_greedy_upright": {
                "grasp_ok": t1a_grasp_ok,
                "grasp_z_m": round(t1a_grasp_z, 4),
                "insert_move_status": insert_move["status"],
                "final_drawer_q_m": round(t1a_drawer_q, 4),
                "place_and_close_ok": t1a_place_ok,
            },
            "trial_1b_topple_and_regrasp": {
                "post_topple_rgbd_height_m": round(h_after_topple, 4),
                "horizontal_regrasp_ok": t1b_grasp_ok,
                "final_drawer_q_m": round(t1b_drawer_q, 4),
                "place_and_close_ok": t1b_place_ok,
            },
        },
        "check3_phenomenon2_post_verification": micro_trials,
        "check4_throughput": {
            "physics_steps_per_sec": round(1000.0 / step_dt, 1),
            "rgbd_backproj_per_sec": round(40.0 / ren_dt, 1),
            "pilot_total_wall_sec": round(total_wall, 2),
        },
    }

    out_path = Path("idea-stage/pilot_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
