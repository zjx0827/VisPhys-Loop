"""Procedural MuJoCo XML scene generator for VisPhys-Bench (S0-S7 & P1-P6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SceneConfig:
    scene_id: str
    split: str  # S0_train, S0_val, S0_test, S1_inst, S2_geom, S3_comp, S5_sensor, S6_dyn, S7_ext
    geometry_family: str  # cyl, box, l_shape, t_bottle, lip_cabinet, side_cabinet, shelf_3
    object_shape: str  # cyl, box, l_shape, t_bottle
    cabinet_style: str  # stacked2, side2, lip2, ext3
    obj_pos: tuple[float, float]
    obj_dims: tuple[float, float, float]  # (hx, hy, hz) full bbox half-sizes
    obj_mass: float
    obj_friction: float
    obj_rgba: tuple[float, float, float, float]
    cab_pos: tuple[float, float]
    drawer_clearance_m: float
    entry_lip_drop_m: float
    target_drawer: str  # "low" or "high" (or "left"/"right" mapped to drawer_a/drawer_b)
    drawer_a_rgba: tuple[float, float, float, float]
    drawer_b_rgba: tuple[float, float, float, float]
    jam_block_pos_q: float | None = None  # >0 places rigid stop block inside drawer rail
    jam_block_visible: bool = False  # places visible block in front/inside opening
    jam_side_sign: float = -1.0  # -1.0 = -X side (visible to ext_cam), +1.0 = +X side (occluded)
    overhang_depth_m: float = 0.0  # forward overhanging upper shelf blocking vertical insertion
    table_obstacle_pos: tuple[float, float] | None = None  # tabletop obstacle blocking topple
    kp_scale: float = 1.0
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


def _rgba_str(c: tuple[float, float, float, float]) -> str:
    return f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} {c[3]:.3f}"


def sample_scene_config(scene_id: str, split: str, rng: np.random.Generator,
                        force_family: str | None = None) -> SceneConfig:
    """Sample a randomized scene respecting strict split-level geometry isolation."""
    if split in ("S0_train", "S0_val", "S0_test"):
        shape = force_family if force_family in ("cyl", "box") else str(rng.choice(["cyl", "box"]))
        cab = "stacked2"
        fam = f"{shape}_{cab}"
    elif split == "S1_inst":
        shape = force_family if force_family in ("cyl", "box") else str(rng.choice(["cyl", "box"]))
        cab = "stacked2"
        fam = f"{shape}_unseen_inst"
    elif split == "S2_geom":
        shape = force_family if force_family in ("l_shape", "t_bottle", "cyl", "box") else str(rng.choice(["l_shape", "t_bottle"]))
        cab = force_family if force_family in ("lip2", "side2") else str(rng.choice(["lip2", "side2"]))
        fam = f"{shape}_{cab}"
    elif split == "S3_comp":
        shape = str(rng.choice(["cyl", "box"]))
        cab = "lip2"
        fam = f"{shape}_{cab}_comp"
    elif split in ("S5_sensor", "S6_dyn"):
        shape = str(rng.choice(["cyl", "box", "l_shape"]))
        cab = str(rng.choice(["stacked2", "lip2"]))
        fam = f"{shape}_{cab}_{split}"
    else:  # S7_ext: independent external generator
        shape = force_family or str(rng.choice(["l_shape", "t_bottle"]))
        cab = "ext3"
        fam = f"ext_{shape}_{cab}"

    # Randomize object dimensions
    if split == "S0_train":
        hx = float(rng.uniform(0.020, 0.028))
        hy = float(rng.uniform(0.020, 0.028))
        hz = float(rng.uniform(0.036, 0.075))
    else:
        hx = float(rng.uniform(0.019, 0.031))
        hy = float(rng.uniform(0.019, 0.031))
        hz = float(rng.uniform(0.032, 0.078))

    if shape == "cyl":
        hy = hx  # symmetric cylinder

    obj_pos = (float(rng.uniform(-0.16, -0.07)), float(rng.uniform(-0.10, -0.01)))
    cab_pos = (float(rng.uniform(0.16, 0.24)), float(rng.uniform(0.21, 0.27)))
    clearance = float(rng.uniform(0.092, 0.122)) if cab in ("lip2", "ext3") else float(rng.uniform(0.078, 0.118))
    lip_drop = float(rng.uniform(0.016, 0.026)) if cab in ("lip2", "ext3") else 0.0

    palette = [
        (0.84, 0.18, 0.18, 1.0),
        (0.86, 0.45, 0.12, 1.0),
        (0.68, 0.16, 0.56, 1.0),
    ]
    obj_rgba = palette[int(rng.integers(0, len(palette)))]
    drawer_pal = [
        (0.22, 0.45, 0.78, 1.0),
        (0.22, 0.65, 0.45, 1.0),
        (0.14, 0.62, 0.72, 1.0),
    ]
    idx_a, idx_b = rng.choice(len(drawer_pal), size=2, replace=False)
    target_drawer = str(rng.choice(["low", "high"]))

    mass = float(rng.uniform(0.12, 0.65)) if split == "S6_dyn" else float(rng.uniform(0.18, 0.30))
    fric = float(rng.uniform(0.50, 2.30)) if split == "S6_dyn" else 1.4
    kp_scale = float(rng.uniform(0.70, 1.30)) if split == "S6_dyn" else 1.0

    return SceneConfig(
        scene_id=scene_id,
        split=split,
        geometry_family=fam,
        object_shape=shape,
        cabinet_style=cab,
        obj_pos=obj_pos,
        obj_dims=(hx, hy, hz),
        obj_mass=mass,
        obj_friction=fric,
        obj_rgba=obj_rgba,
        cab_pos=cab_pos,
        drawer_clearance_m=clearance,
        entry_lip_drop_m=lip_drop,
        target_drawer=target_drawer,
        drawer_a_rgba=drawer_pal[int(idx_a)],
        drawer_b_rgba=drawer_pal[int(idx_b)],
        kp_scale=kp_scale,
        seed=int(rng.integers(0, 1_000_000)),
    )


def build_scene_xml(cfg: SceneConfig) -> str:
    """Compile a valid MuJoCo 4.1.0 XML string for `cfg`."""
    hx, hy, hz = cfg.obj_dims
    ox, oy = cfg.obj_pos
    cx, cy = cfg.cab_pos
    clr = cfg.drawer_clearance_m
    lip = cfg.entry_lip_drop_m

    # Object geometry XML (priority="1" & margin="0.0" so cfg.obj_friction governs contact cleanly)
    half_m = cfg.obj_mass * 0.5
    fric_str = f"{cfg.obj_friction:.2f} {0.05 * cfg.obj_friction:.3f} {0.015 * cfg.obj_friction:.3f}"
    if cfg.object_shape == "cyl":
        obj_geoms = f'<geom name="obj_main" type="cylinder" size="{hx:.4f} {hz:.4f}" mass="{cfg.obj_mass:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
    elif cfg.object_shape == "box":
        obj_geoms = f'<geom name="obj_main" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" mass="{cfg.obj_mass:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
    elif cfg.object_shape == "l_shape":
        # Non-convex L-block in Y-Z plane with identical outer bbox (hx, hy, hz) and symmetric X grasp
        base_hz = hz * 0.42
        stem_hy = hy * 0.48
        stem_y = hy - stem_hy
        stem_hz = hz - base_hz
        obj_geoms = (
            f'<geom name="obj_main" type="box" pos="0 0 {-hz + base_hz:.4f}" size="{hx:.4f} {hy:.4f} {base_hz:.4f}" mass="{half_m:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
            f'<geom name="obj_stem" type="box" pos="0 {stem_y:.4f} {base_hz:.4f}" size="{hx:.4f} {stem_hy:.4f} {stem_hz:.4f}" mass="{half_m:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
        )
    else:  # t_bottle: narrower stem + thicker top flange (identical outer bbox)
        flange_hz = hz * 0.30
        stem_r = hx * 0.65
        stem_hz = hz - flange_hz
        obj_geoms = (
            f'<geom name="obj_main" type="cylinder" pos="0 0 {-flange_hz:.4f}" size="{stem_r:.4f} {stem_hz:.4f}" mass="{half_m:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
            f'<geom name="obj_flange" type="cylinder" pos="0 0 {hz - flange_hz:.4f}" size="{hx:.4f} {flange_hz:.4f}" mass="{half_m:.3f}" rgba="{_rgba_str(cfg.obj_rgba)}" friction="{fric_str}" margin="0.0" priority="1"/>'
        )

    # Cabinet geometry XML
    d_floor_z = 0.018
    mid_z = d_floor_z + clr + 0.008  # underside at d_floor_z + clr + 0.003
    top_z = mid_z + clr + 0.018
    dh_z = mid_z + 0.008
    overhang_xml = ""
    if cfg.overhang_depth_m > 0.01:
        ov_y = -0.135 - cfg.overhang_depth_m * 0.5
        ov_z = mid_z + 0.084
        ov_wx = 0.26 if cfg.cabinet_style == "side2" else 0.16
        overhang_xml = (
            f'<geom name="cab_overhang" type="box" pos="0 {ov_y:.4f} {ov_z:.4f}" '
            f'size="{ov_wx:.2f} {cfg.overhang_depth_m * 0.5:.4f} 0.008" rgba="0.42 0.30 0.20 1"/>'
        )
    table_obs_xml = ""
    if cfg.table_obstacle_pos is not None:
        tx_o, ty_o = cfg.table_obstacle_pos
        table_obs_xml = f'<geom name="table_obs" type="box" pos="{tx_o:.4f} {ty_o:.4f} 0.055" size="0.032 0.014 0.055" rgba="0.18 0.16 0.16 1"/>'
    lip_xml = ""
    if lip > 0.001:
        lip_top = d_floor_z + clr
        lip_bot = max(0.093, lip_top - lip)
        lip_z = 0.5 * (lip_top + lip_bot)
        lip_hz = max(0.002, 0.5 * (lip_top - lip_bot))
        lip_xml = (
            f'<geom name="cab_lip" type="box" pos="0 -0.134 {lip_z:.4f}" size="0.155 0.008 {lip_hz:.4f}" rgba="0.42 0.30 0.20 1"/>'
            f'<geom name="cab_counter_lip" type="box" pos="0 -0.158 {top_z + 0.008:.4f}" size="0.16 0.025 0.006" rgba="0.42 0.30 0.20 1"/>'
        )

    # Optional physical jam obstacle aligned to target drawer (drawer_low vs drawer_high, side2 vs stacked2)
    jam_xml = ""
    if cfg.jam_block_pos_q is not None:
        if cfg.cabinet_style == "side2":
            jam_dx_center = -0.125 if cfg.target_drawer == "low" else 0.125
            drawer_base_z = 0.015
        else:
            jam_dx_center = 0.0
            drawer_base_z = 0.015 if cfg.target_drawer == "low" else dh_z
        stop_y = -0.1055 - cfg.jam_block_pos_q
        jam_x = jam_dx_center + cfg.jam_side_sign * 0.062
        jam_z = drawer_base_z + 0.036
        jam_rgba = "0.18 0.16 0.16 1" if cfg.jam_block_visible else "0.45 0.35 0.25 0.0"
        jam_xml = f'<geom name="jam_stop" type="box" pos="{jam_x:.4f} {stop_y:.4f} {jam_z:.4f}" size="0.022 0.010 0.022" rgba="{jam_rgba}"/>'

    if cfg.cabinet_style == "side2":
        # Two drawers side-by-side (left = drawer_low, right = drawer_high)
        cab_xml = f"""
    <body name="cabinet" pos="{cx:.4f} {cy:.4f} 0.0">
      <geom name="cab_bottom" type="box" pos="0 0 0.005" size="0.26 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_top"    type="box" pos="0 0 {mid_z:.4f}" size="0.26 0.14 0.006" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_left"   type="box" pos="-0.255 0 {mid_z*0.5:.4f}" size="0.006 0.14 {mid_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_mid_v"  type="box" pos="0.0 0 {mid_z*0.5:.4f}" size="0.006 0.14 {mid_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_right"  type="box" pos="0.255 0 {mid_z*0.5:.4f}" size="0.006 0.14 {mid_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_back"   type="box" pos="0 0.135 {mid_z*0.5:.4f}" size="0.26 0.006 {mid_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      {overhang_xml}
      {jam_xml}
      <body name="drawer_low" pos="-0.125 0 0.015">
        <joint name="drawer_low_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dl_floor" type="box" pos="0 0 0.003" size="0.108 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_left"  type="box" pos="-0.103 0 0.022" size="0.005 0.125 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_right" type="box" pos="0.103 0 0.022" size="0.005 0.125 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_back"  type="box" pos="0 0.120 0.022" size="0.108 0.005 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_front" type="box" pos="0 -0.125 0.040" size="0.111 0.006 0.038" rgba="{_rgba_str(cfg.drawer_a_rgba)}"/>
        <geom name="dl_handle" type="box" pos="0 -0.149 0.042" size="0.024 0.019 0.010" rgba="0.90 0.72 0.18 1"/>
      </body>
      <body name="drawer_high" pos="0.125 0 0.015">
        <joint name="drawer_high_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dh_floor" type="box" pos="0 0 0.003" size="0.108 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_left"  type="box" pos="-0.103 0 0.022" size="0.005 0.125 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_right" type="box" pos="0.103 0 0.022" size="0.005 0.125 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_back"  type="box" pos="0 0.120 0.022" size="0.108 0.005 0.020" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_front" type="box" pos="0 -0.125 0.040" size="0.111 0.006 0.038" rgba="{_rgba_str(cfg.drawer_b_rgba)}"/>
        <geom name="dh_handle" type="box" pos="0 -0.149 0.042" size="0.024 0.019 0.010" rgba="0.90 0.72 0.18 1"/>
      </body>
    </body>"""
    else:
        # Stacked 2-drawer cabinet (or ext3 style with extra top shelf divider)
        ext_top = f'<geom name="cab_ext_shelf" type="box" pos="0 0 {top_z + 0.07:.4f}" size="0.16 0.14 0.005" rgba="0.38 0.32 0.28 1"/>' if cfg.cabinet_style == "ext3" else ""
        cab_xml = f"""
    <body name="cabinet" pos="{cx:.4f} {cy:.4f} 0.0">
      <geom name="cab_bottom" type="box" pos="0 0 0.005" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_mid"    type="box" pos="0 0 {mid_z:.4f}" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_top"    type="box" pos="0 0 {top_z:.4f}" size="0.16 0.14 0.005" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_left"   type="box" pos="-0.155 0 {top_z*0.5:.4f}" size="0.005 0.14 {top_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_right"  type="box" pos="0.155 0 {top_z*0.5:.4f}" size="0.005 0.14 {top_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      <geom name="cab_back"   type="box" pos="0 0.135 {top_z*0.5:.4f}" size="0.16 0.005 {top_z*0.5:.4f}" rgba="0.45 0.35 0.25 1"/>
      {lip_xml}
      {overhang_xml}
      {ext_top}
      {jam_xml}
      <body name="drawer_low" pos="0 0 0.015">
        <joint name="drawer_low_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dl_floor" type="box" pos="0 0 0.003" size="0.142 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_left"  type="box" pos="-0.137 0 0.022" size="0.005 0.125 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_right" type="box" pos="0.137 0 0.022" size="0.005 0.125 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_back"  type="box" pos="0 0.120 0.022" size="0.142 0.005 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dl_front" type="box" pos="0 -0.125 0.038" size="0.146 0.006 0.036" rgba="{_rgba_str(cfg.drawer_a_rgba)}"/>
        <geom name="dl_handle" type="box" pos="0 -0.149 0.040" size="0.024 0.019 0.010" rgba="0.90 0.72 0.18 1"/>
      </body>
      <body name="drawer_high" pos="0 0 {dh_z:.4f}">
        <joint name="drawer_high_slide" type="slide" axis="0 -1 0" range="0.0 0.24" damping="6.0"/>
        <geom name="dh_floor" type="box" pos="0 0 0.003" size="0.142 0.125 0.003" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_left"  type="box" pos="-0.137 0 0.022" size="0.005 0.125 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_right" type="box" pos="0.137 0 0.022" size="0.005 0.125 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_back"  type="box" pos="0 0.120 0.022" size="0.142 0.005 0.019" rgba="0.65 0.48 0.32 1"/>
        <geom name="dh_front" type="box" pos="0 -0.125 0.038" size="0.146 0.006 0.036" rgba="{_rgba_str(cfg.drawer_b_rgba)}"/>
        <geom name="dh_handle" type="box" pos="0 -0.149 0.040" size="0.024 0.019 0.010" rgba="0.90 0.72 0.18 1"/>
      </body>
    </body>"""

    kp_xy = 1200.0 * cfg.kp_scale
    kp_z = 2200.0 * cfg.kp_scale
    kp_r = 22.0 * cfg.kp_scale
    kp_f = 5200.0 * cfg.kp_scale

    return f"""
<mujoco model="{cfg.scene_id}">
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

    <camera name="ext_cam" pos="-0.42 -0.58 0.30" xyaxes="0.82 -0.57 0 0.18 0.25 0.95" fovy="52"/>
    <camera name="top_cam" pos="0.05 -0.22 0.78" xyaxes="1 0 0 0 0.97 0.22" fovy="58"/>

    <geom name="table" type="plane" pos="0 0 0" size="1.5 1.5 0.05" rgba="0.82 0.80 0.76 1"/>
    {table_obs_xml}
    {cab_xml}
    <body name="bottle" pos="{ox:.4f} {oy:.4f} {hz + 0.001:.4f}">
      <freejoint name="bottle_free"/>
      {obj_geoms}
    </body>

    <body name="gripper_base" pos="-0.22 -0.28 0.34" gravcomp="1">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.7 0.7" damping="35"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.7 0.7" damping="35"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.32 0.35" damping="35"/>
      <joint name="grx" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="1.8"/>
      <joint name="gry" type="hinge" axis="0 1 0" range="-3.14 3.14" damping="1.8"/>
      <joint name="grz" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.8"/>
      <camera name="wrist_cam" pos="0.0 -0.105 0.085" xyaxes="1 0 0 0 0.60 0.80" fovy="65"/>
      <geom name="palm" type="box" pos="0 0 0.02" size="0.045 0.018 0.015" mass="0.3" rgba="0.25 0.25 0.28 1"/>
      <body name="left_finger" pos="-0.035 0 -0.025" gravcomp="1">
        <joint name="fl" type="slide" axis="1 0 0" range="-0.028 0.030" damping="36"/>
        <geom name="fl_geom" type="box" pos="0 0 0" size="0.007 0.016 0.020" mass="0.14" rgba="0.15 0.15 0.18 1" friction="1.8 0.04 0.01" margin="0.0"/>
      </body>
      <body name="right_finger" pos="0.035 0 -0.025" gravcomp="1">
        <joint name="fr" type="slide" axis="-1 0 0" range="-0.028 0.030" damping="36"/>
        <geom name="fr_geom" type="box" pos="0 0 0" size="0.007 0.016 0.020" mass="0.14" rgba="0.15 0.15 0.18 1" friction="1.8 0.04 0.01" margin="0.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_gx" joint="gx" kp="{kp_xy:.1f}" ctrlrange="-0.7 0.7"/>
    <position name="act_gy" joint="gy" kp="{kp_xy:.1f}" ctrlrange="-0.7 0.7"/>
    <position name="act_gz" joint="gz" kp="{kp_z:.1f}" ctrlrange="-0.32 0.35"/>
    <position name="act_grx" joint="grx" kp="{kp_r:.1f}" ctrlrange="-3.14 3.14"/>
    <position name="act_gry" joint="gry" kp="{kp_r:.1f}" ctrlrange="-3.14 3.14"/>
    <position name="act_grz" joint="grz" kp="{kp_r:.1f}" ctrlrange="-3.14 3.14"/>
    <position name="act_fl" joint="fl" kp="{kp_f:.1f}" ctrlrange="-0.028 0.030"/>
    <position name="act_fr" joint="fr" kp="{kp_f:.1f}" ctrlrange="-0.028 0.030"/>
  </actuator>
</mujoco>
"""
