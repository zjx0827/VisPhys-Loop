"""Track B (E2) Hard-Geometry Scene Suite & Non-Privileged Baseline Feature Extractor."""

from __future__ import annotations

import numpy as np

from visphys.env.scenes import SceneConfig, sample_scene_config
from visphys.env.sensor_adapter import SensorNoiseConfig
from visphys.env.simulator import VisPhysSim
from visphys.env.skills import execute_skill_chain
from visphys.perception.rgbd_fusion import fuse_observation_clouds
from visphys.perception.segmentation import segment_observation
from visphys.types import Observation, SKILL_CHAINS

HARD_SUBFAMILIES = (
    "all_succeed_control",
    "tall_closure_interference",
    "lip_overhang_entry",
    "identical_bbox_concavity",
    "finger_clearance_tight",
    "wrist_housing_overhang",
    "orientation_narrow_passage",
    "rear_cavity_obstruction",
    "all_fail_control",
)


def sample_hard_scene(
    scene_id: str,
    split: str,
    sub_family: str,
    rng: np.random.Generator,
) -> tuple[SceneConfig, float]:
    """Generate a Track B (E2) scene across 9 hard sub-families preserving split isolation."""
    if split in ("S0_train", "S0_val", "S0_test", "S1_inst"):
        allowed_shapes = ("cyl", "box")
        allowed_cabs = ("stacked2", "lip2")
    elif split == "S2_geom":
        allowed_shapes = ("l_shape", "t_bottle")
        allowed_cabs = ("lip2", "side2")
    elif split == "S3_comp":
        allowed_shapes = ("cyl", "box")
        allowed_cabs = ("lip2",)
    elif split in ("S5_sensor", "S6_dyn"):
        allowed_shapes = ("cyl", "box", "l_shape", "t_bottle")
        allowed_cabs = ("stacked2", "lip2")
    else:
        allowed_shapes = ("l_shape", "t_bottle")
        allowed_cabs = ("ext3",)

    base = sample_scene_config(scene_id, split, rng)
    shape = str(rng.choice(allowed_shapes))
    cab = str(rng.choice(allowed_cabs))
    target_drawer = "low"
    open_q = 0.165

    hx = float(rng.uniform(0.020, 0.024))
    hy = hx if shape in ("cyl", "t_bottle") else float(rng.uniform(0.020, 0.025))
    hz = float(rng.uniform(0.035, 0.050))
    clr = float(rng.uniform(0.095, 0.115))
    lip = float(rng.uniform(0.018, 0.026)) if cab in ("lip2", "ext3") else 0.0
    jam_q = None
    jam_vis = False
    overhang = 0.0
    table_obs = None

    if sub_family == "all_succeed_control":
        cab = "stacked2" if "stacked2" in allowed_cabs else allowed_cabs[0]
        lip = 0.0
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.024, 0.030))
        clr = float(rng.uniform(0.112, 0.128))
        open_q = 0.165

    elif sub_family == "tall_closure_interference":
        cab = "stacked2" if "stacked2" in allowed_cabs else allowed_cabs[0]
        lip = 0.0
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.058, 0.070))  # 2*hz = 0.116..0.140 > clr!
        clr = float(rng.uniform(0.090, 0.102))
        open_q = 0.165

    elif sub_family == "lip_overhang_entry":
        cab = "lip2" if split != "S7_ext" else "ext3"
        lip = float(rng.uniform(0.018, 0.026))
        overhang = float(rng.uniform(0.145, 0.175))
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.026, 0.033))
        clr = float(rng.uniform(0.105, 0.120))
        open_q = 0.165

    elif sub_family == "identical_bbox_concavity":
        if split in ("S2_geom", "S5_sensor", "S6_dyn", "S7_ext"):
            shape = str(rng.choice(["l_shape", "t_bottle", "box", "cyl"]))
        hx = float(rng.uniform(0.020, 0.025))
        hy = hx if shape in ("cyl", "t_bottle") else float(rng.uniform(0.021, 0.027))
        hz = float(rng.uniform(0.050, 0.064))
        clr = float(rng.uniform(0.092, 0.106))
        lip = float(rng.uniform(0.018, 0.024)) if cab in ("lip2", "ext3") else 0.0
        if rng.random() < 0.5:
            table_obs = (base.obj_pos[0], base.obj_pos[1] - 0.068)
        open_q = 0.165

    elif sub_family == "finger_clearance_tight":
        cab = "stacked2" if "stacked2" in allowed_cabs else allowed_cabs[0]
        lip = 0.0
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.052, 0.062))
        clr = float(rng.uniform(0.086, 0.096))
        table_obs = (base.obj_pos[0], base.obj_pos[1] - 0.070)
        open_q = 0.165

    elif sub_family == "wrist_housing_overhang":
        cab = "lip2" if split != "S7_ext" else "ext3"
        lip = float(rng.uniform(0.018, 0.026))
        overhang = float(rng.uniform(0.145, 0.175))
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.026, 0.034))
        clr = float(rng.uniform(0.104, 0.118))
        open_q = 0.160

    elif sub_family == "orientation_narrow_passage":
        if "side2" in allowed_cabs:
            cab = "side2"
        lip = 0.0
        hx = float(rng.uniform(0.019, 0.023))
        hy = float(rng.uniform(0.026, 0.032)) if shape not in ("cyl", "t_bottle") else hx
        hz = float(rng.uniform(0.056, 0.066))
        clr = float(rng.uniform(0.090, 0.102))
        open_q = 0.165

    elif sub_family == "rear_cavity_obstruction":
        cab = "stacked2" if "stacked2" in allowed_cabs else allowed_cabs[0]
        lip = 0.0
        hx = float(rng.uniform(0.020, 0.024))
        hy = hx
        hz = float(rng.uniform(0.056, 0.066))
        clr = float(rng.uniform(0.092, 0.104))
        table_obs = (base.obj_pos[0], base.obj_pos[1] - 0.068)
        open_q = 0.165

    else:  # all_fail_control
        cab = "lip2" if split != "S7_ext" else "ext3"
        hx = float(rng.uniform(0.034, 0.038))
        hy = hx
        hz = float(rng.uniform(0.054, 0.064))
        clr = 0.074
        lip = 0.028
        jam_q = 0.105
        jam_vis = True
        open_q = 0.125

    cfg = SceneConfig(**{
        **base.__dict__,
        "geometry_family": f"{sub_family}_{shape}_{cab}",
        "object_shape": shape,
        "cabinet_style": cab,
        "obj_dims": (hx, hy, hz),
        "drawer_clearance_m": clr,
        "entry_lip_drop_m": lip,
        "target_drawer": target_drawer,
        "jam_block_pos_q": jam_q,
        "jam_block_visible": jam_vis,
        "jam_side_sign": -1.0,
        "overhang_depth_m": overhang,
        "table_obstacle_pos": table_obs,
        "extra": {"sub_family": sub_family, "open_init_q": open_q},
    })
    return cfg, open_q


def evaluate_scene_all_chains(
    cfg: SceneConfig,
    open_init_q: float,
    noise_cfg: SensorNoiseConfig | None = None,
) -> tuple[Observation, np.ndarray, np.ndarray]:
    """Capture ONE shared non-privileged initial Observation, then evaluate all 4 candidate chains."""
    sim0 = VisPhysSim(cfg, noise_cfg=noise_cfg)
    if cfg.target_drawer == "low":
        sim0.reset(open_low_q=open_init_q, open_high_q=0.0)
    else:
        sim0.reset(open_low_q=0.0, open_high_q=open_init_q)
    obs0 = sim0.observe(skill_token="init")
    sim0.close()

    succ = np.zeros(len(SKILL_CHAINS), dtype=np.float32)
    bneck = np.zeros(len(SKILL_CHAINS), dtype=np.int64)
    for ci, cname in enumerate(SKILL_CHAINS):
        sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
        _, gt_eval = execute_skill_chain(
            sim,
            cname,
            open_init_q=open_init_q,
            obs0=obs0,
            skip_intermediate_renders=True,
        )
        succ[ci] = 1.0 if gt_eval["success"] else 0.0
        bneck[ci] = int(gt_eval["bottleneck"])
        sim.close()

    return obs0, succ, bneck


def extract_scene_geom_features(obs0: Observation) -> np.ndarray:
    """Strictly non-privileged RGB-D initial scene geometry features (16-D) for E2 baselines."""
    pts, cols, nrm, _ = fuse_observation_clouds(obs0, include_wrist=True)
    seg = segment_observation(pts, cols, nrm, obs0)

    if len(seg.target_obj) >= 8:
        op = seg.target_obj
        ext_x = float(op[:, 0].max() - op[:, 0].min())
        ext_y = float(op[:, 1].max() - op[:, 1].min())
        ext_z = float(op[:, 2].max() - op[:, 2].min())
        obj_top_z = float(op[:, 2].max())
        z_mid = float(0.5 * (op[:, 2].min() + op[:, 2].max()))
        upper_frac = float(np.mean(op[:, 2] > z_mid))
        upper_dx = float((op[op[:, 2] > z_mid, 0].max() - op[op[:, 2] > z_mid, 0].min()) if np.any(op[:, 2] > z_mid) else ext_x)
    else:
        ext_x, ext_y, ext_z, obj_top_z, upper_frac, upper_dx = 0.05, 0.05, 0.08, 0.08, 0.5, 0.05

    tp = seg.target_part
    cab = seg.cabinet_frame
    if len(tp) >= 8 and len(cab) >= 8:
        tp_x = float(np.median(tp[:, 0]))
        tp_y = float(np.median(tp[:, 1]))
        tp_zmin = float(tp[:, 2].min())
        tp_zmax = float(tp[:, 2].max())
        above = cab[(np.abs(cab[:, 0] - tp_x) < 0.14) & (cab[:, 2] > tp_zmin + 0.05) & (cab[:, 2] < tp_zmin + 0.16)]
        clr_est = float(above[:, 2].min() - tp_zmin) if len(above) >= 5 else 0.105
        front_edge_y = float(np.percentile(cab[:, 1], 10))
        protr_open = float(front_edge_y - tp_y)
        lip_points = cab[(np.abs(cab[:, 0] - tp_x) < 0.12) & (cab[:, 1] < front_edge_y + 0.03) & (cab[:, 2] > tp_zmax) & (cab[:, 2] < tp_zmin + clr_est + 0.03)]
        has_lip = 1.0 if len(lip_points) >= 8 else 0.0
        # Swept-volume occupancy near vertical drawer opening & overhead overhang
        corridor_vert = cab[(np.abs(cab[:, 0] - tp_x) < 0.08) & (cab[:, 1] < tp_y + 0.04) & (cab[:, 2] > tp_zmin + 0.14) & (cab[:, 2] < tp_zmin + 0.24)]
        swept_occ_vert = float(min(1.0, len(corridor_vert) / 35.0))
        corridor_low = cab[(np.abs(cab[:, 0] - tp_x) < 0.07) & (np.abs(cab[:, 1] - (tp_y + 0.06)) < 0.06) & (cab[:, 2] > tp_zmin + 0.02) & (cab[:, 2] < tp_zmin + min(ext_x, ext_y) + 0.04)]
        swept_occ_low = float(min(1.0, len(corridor_low) / 40.0))
    else:
        clr_est, protr_open, has_lip, swept_occ_vert, swept_occ_low = 0.105, 0.14, 0.0, 0.0, 0.0

    n_cav_obs = float(min(1.0, len(seg.cavity_obstacle) / 40.0))
    w_min = min(ext_x, ext_y)
    ratio_h_clr = float(obj_top_z / max(0.03, clr_est))
    ratio_w_clr = float(w_min / max(0.03, clr_est))
    return np.array([
        ext_x, ext_y, ext_z, obj_top_z, w_min,
        upper_frac, upper_dx,
        clr_est, protr_open, has_lip,
        swept_occ_vert, swept_occ_low, n_cav_obs,
        ratio_h_clr, ratio_w_clr,
        1.0 if obs0.task_spec.get("cabinet_style") == "side2" else 0.0,
    ], dtype=np.float32)
