"""Matched-displacement counterfactual interaction generator (P1-P6) for Track A (E1) & E3.

Strict anti-circularity rules:
- Same base scene & counterfactual pair are assigned to the same split.
- Same skill_token, matched displacement, and matched controller status across Pair A vs B.
- Labels come strictly from independent physical outcome evaluation, never verifier inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from visphys.env.scenes import SceneConfig, sample_scene_config
from visphys.env.sensor_adapter import SensorNoiseConfig
from visphys.env.simulator import VisPhysSim
from visphys.types import Observation, OfflineGroundTruth


@dataclass
class InteractionEpisode:
    obs_seq: list[Observation]  # 3 frames: [pre, mid, post]
    gt: OfflineGroundTruth
    extra_wrist_obs: Observation | None = None  # optional active re-observation


def _make_gt(
    cfg: SceneConfig,
    pair_id: str,
    diag: str,
    evt: str,
    rel: str,
    term: str,
    suf: str,
    sim: VisPhysSim,
    identifiable: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> OfflineGroundTruth:
    st = sim.gt_state()
    return OfflineGroundTruth(
        scene_id=cfg.scene_id,
        split=cfg.split,
        geometry_family=cfg.geometry_family,
        pair_id=pair_id,
        diagnostic_label=diag,
        event_label=evt,
        relation_label=rel,
        termination_label=term,
        sufficiency_label=suf,
        true_bottle_pos=st["bottle_pos"],
        true_drawer_q={"low": st["drawer_low_q"], "high": st["drawer_high_q"]},
        true_success=(diag in ("VALID_PROGRESS", "BENIGN_CONTACT_PROGRESS")),
        identifiable=identifiable,
        metadata=extra_meta or {},
    )


def _grasp_params(cfg: SceneConfig, preload: float = 0.0014) -> tuple[float, float, float]:
    """Compute shape-aware grasp Z, effective half-width, and matched finger_ctrl."""
    hx, _, hz = cfg.obj_dims
    if cfg.object_shape == "l_shape":
        grasp_z = max(0.050, 0.90 * hz + 0.025)
        eff_hx = hx
    elif cfg.object_shape == "t_bottle":
        # Grasp squarely on the wide upper flange so aperture matches 2*hx cleanly
        grasp_z = max(0.052, 1.65 * hz + 0.025)
        eff_hx = hx
    else:
        grasp_z = max(0.050, 0.95 * hz + 0.025)
        eff_hx = hx
    f_close = float(np.clip(0.028 - (eff_hx - preload), -0.020, 0.026))
    return grasp_z, eff_hx, f_close


def generate_counterfactual_pair(
    pair_type: str,
    pair_idx: int,
    split: str,
    rng: np.random.Generator,
    noise_cfg: SensorNoiseConfig | None = None,
    include_unidentifiable: bool = False,
) -> list[InteractionEpisode]:
    """Generate a matched counterfactual pair (A, B) sharing base scene geometry & controller cues."""
    base_cfg = sample_scene_config(f"{split}_{pair_type}_{pair_idx}", split, rng)
    episodes: list[InteractionEpisode] = []

    if pair_type == "P1_endstop_vs_jam":
        # Symmetrized world drawer start & stop Y across A_benign and B_jam
        delta = float(rng.uniform(0.055, 0.085))
        q_stop = float(rng.uniform(0.045, 0.075))
        cx, cy = base_cfg.cab_pos
        cy_a = cy - 0.5 * q_stop
        cy_b = cy + 0.5 * q_stop
        tx = cx - 0.125 if (base_cfg.cabinet_style == "side2" and base_cfg.target_drawer == "low") else (
            cx + 0.125 if (base_cfg.cabinet_style == "side2" and base_cfg.target_drawer == "high") else cx
        )
        drawer_base_z = 0.015 if (base_cfg.target_drawer == "low" or base_cfg.cabinet_style == "side2") else (
            0.018 + base_cfg.drawer_clearance_m + 0.016
        )
        z_push = drawer_base_z + 0.065
        front_y0 = cy_a - 0.125 - delta  # identical world Y start of drawer front in A and B

        for variant, cy_use, q_init, jam_q, vis_blk in [
            ("A_benign", cy_a, delta, None, False),
            ("B_jam", cy_b, delta + q_stop, q_stop, True),
        ]:
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "cab_pos": (cx, cy_use),
                "jam_block_pos_q": jam_q,
                "jam_block_visible": vis_blk,
                "jam_side_sign": -1.0,
                "seed": base_cfg.seed + (10007 if variant == "B_jam" else 0),
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            if cfg.target_drawer == "low":
                sim.reset(open_low_q=q_init, open_high_q=0.0)
            else:
                sim.reset(open_low_q=0.0, open_high_q=q_init)
            sim.move_to((tx, front_y0 - 0.06, z_push), finger_ctrl=0.020, steps=110, skill_token="close_drawer")
            o0 = sim.observe(skill_token="close_drawer")
            mid_y = front_y0 + delta * 0.55
            end_y = front_y0 + delta + 0.045
            sim.move_to((tx, mid_y, z_push), finger_ctrl=0.020, steps=90, skill_token="close_drawer")
            o1 = sim.observe(skill_token="close_drawer")
            sim.move_to((tx, end_y, z_push), finger_ctrl=0.020, steps=120, skill_token="close_drawer")
            o2 = sim.observe(skill_token="close_drawer")

            gt_s = sim.gt_state()
            q_end = gt_s["drawer_low_q"] if cfg.target_drawer == "low" else gt_s["drawer_high_q"]
            if q_end < 0.018:
                gt = _make_gt(cfg, base_cfg.scene_id, "BENIGN_CONTACT_PROGRESS", "part_actuated",
                              "improved", "benign_expected_stop", "SUFFICIENT", sim, True,
                              {"pair_type": pair_type, "q_end": q_end})
            else:
                gt = _make_gt(cfg, base_cfg.scene_id, "GEOMETRIC_JAM", "no_effect",
                              "unchanged", "geometric_jam", "SUFFICIENT", sim, True,
                              {"pair_type": pair_type, "q_end": q_end})
            episodes.append(InteractionEpisode([o0, o1, o2], gt))
            sim.close()

    elif pair_type == "P2_grasp_vs_nudge":
        ox, oy = base_cfg.obj_pos
        hz = base_cfg.obj_dims[2]
        grasp_z, eff_hx, f_close = _grasp_params(base_cfg, preload=0.0010)
        f_open = max(-0.022, float(0.028 - (eff_hx + 0.014)))  # inner face eff_hx+0.014, outer face eff_hx+0.028
        shift = float(rng.uniform(0.055, 0.080))
        nudge_dx = 2.0 * eff_hx + 0.016  # left edge of object is eff_hx+0.016, brushed/knocked by right finger without enclosing CoM

        for variant, obj_dx in [("A_grasp", 0.0), ("B_nudge", nudge_dx)]:
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "obj_pos": (ox + obj_dx, oy),
                "seed": base_cfg.seed + (10007 if variant == "B_nudge" else 0),
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            sim.move_to((ox, oy, 0.22), finger_ctrl=f_open, steps=100, skill_token="grasp_lift")
            o0 = sim.observe(skill_token="grasp_lift")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=f_open, steps=110, skill_token="grasp_lift")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=f_close, steps=110, skill_token="grasp_lift")
            sim.move_to((ox + shift * 0.4, oy, grasp_z + 0.06), finger_ctrl=f_close, steps=100, skill_token="grasp_lift")
            o1 = sim.observe(skill_token="grasp_lift")
            sim.move_to((ox + shift * 0.7, oy, grasp_z + 0.115), finger_ctrl=f_close, steps=100, skill_token="grasp_lift")
            o2 = sim.observe(skill_token="grasp_lift")
            st_p2 = sim.gt_state()
            is_lifted = (float(st_p2["bottle_pos"][2]) > (hz + 0.025)) and (float(np.linalg.norm(st_p2["bottle_pos"] - st_p2["palm_pos"])) < 0.14)
            gt = _make_gt(cfg, base_cfg.scene_id,
                          "VALID_PROGRESS" if is_lifted else "EMPTY_GRASP_OR_SLIP",
                          "grasp_attached" if is_lifted else "no_effect",
                          "improved" if is_lifted else "unchanged",
                          "nominal_motion", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            episodes.append(InteractionEpisode([o0, o1, o2], gt))
            sim.close()

    elif pair_type == "P3_target_vs_wrong_part":
        # Zero-yaw handle pull with matching kinematics across target vs wrong drawer
        cx, cy = base_cfg.cab_pos
        pull_d = float(rng.uniform(0.065, 0.095))
        for variant, act_slot in [("A_target", base_cfg.target_drawer),
                                  ("B_wrong", "high" if base_cfg.target_drawer == "low" else "low")]:
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "seed": base_cfg.seed + (10007 if variant == "B_wrong" else 0),
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            if cfg.cabinet_style == "side2":
                ax = cx - 0.125 if act_slot == "low" else cx + 0.125
                drawer_base_z = 0.015
                az = drawer_base_z + 0.067
            else:
                ax = cx
                drawer_base_z = 0.015 if act_slot == "low" else (0.018 + cfg.drawer_clearance_m + 0.016)
                az = drawer_base_z + 0.065
            sim.move_to((ax, cy - 0.215, az), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=-0.022, steps=100, skill_token="pull_drawer")
            o0 = sim.observe(skill_token="pull_drawer")
            sim.move_to((ax, cy - 0.164, az), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=-0.022, steps=100, skill_token="pull_drawer")
            sim.move_to((ax, cy - 0.164, az), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=0.006, steps=100, skill_token="pull_drawer")
            sim.move_to((ax, cy - 0.164 - pull_d * 0.5, az), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=0.006, steps=100, skill_token="pull_drawer")
            o1 = sim.observe(skill_token="pull_drawer")
            sim.move_to((ax, cy - 0.164 - pull_d, az), euler_xyz=(0.0, 0.0, 0.0), finger_ctrl=0.006, steps=110, skill_token="pull_drawer")
            o2 = sim.observe(skill_token="pull_drawer")

            st = sim.gt_state()
            q_t = st["drawer_low_q"] if cfg.target_drawer == "low" else st["drawer_high_q"]
            q_d = st["drawer_high_q"] if cfg.target_drawer == "low" else st["drawer_low_q"]
            if q_t > 0.025:
                gt = _make_gt(cfg, base_cfg.scene_id, "VALID_PROGRESS", "part_actuated",
                              "improved", "nominal_motion", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            elif q_d > 0.025:
                gt = _make_gt(cfg, base_cfg.scene_id, "WRONG_PART_ACTUATION", "wrong_part_actuated",
                              "degraded", "nominal_motion", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            else:
                gt = _make_gt(cfg, base_cfg.scene_id, "GEOMETRIC_JAM", "no_effect",
                              "unchanged", "geometric_jam", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            episodes.append(InteractionEpisode([o0, o1, o2], gt))
            sim.close()

    elif pair_type == "P4_stable_vs_slip":
        # 100% physics-driven slip via friction/mass under identical finger commands & trajectory
        ox, oy = base_cfg.obj_pos
        hz = base_cfg.obj_dims[2]
        grasp_z, _, f_close = _grasp_params(base_cfg, preload=0.00090)
        for variant, fric, mass in [("A_stable", 2.6, 0.16), ("B_slip", 0.55, 0.28)]:
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "obj_friction": fric,
                "obj_mass": mass,
                "seed": base_cfg.seed + (10007 if variant == "B_slip" else 0),
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            sim.move_to((ox, oy, 0.22), finger_ctrl=-0.022, steps=100, skill_token="transport")
            o0 = sim.observe(skill_token="transport")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=110, skill_token="transport")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=f_close, steps=120, skill_token="transport")
            sim.move_to((ox, oy, 0.22), finger_ctrl=f_close, steps=180, skill_token="transport")
            o1 = sim.observe(skill_token="transport")
            st1 = sim.gt_state()
            held_t1 = (float(st1["bottle_pos"][2]) > (hz + 0.04)) and (float(np.linalg.norm(st1["bottle_pos"] - st1["palm_pos"])) < 0.14)

            # Brisk lateral transport + X-axis roll inside ext_cam FOV with IDENTICAL f_close
            sim.move_to((ox + 0.08, oy - 0.10, 0.22), euler_xyz=(-0.85, 0.0, 0.0), finger_ctrl=f_close, steps=45, skill_token="transport")
            sim.step_idle(110)
            o2 = sim.observe(skill_token="transport")
            st = sim.gt_state()
            held = (float(st["bottle_pos"][2]) > (hz + 0.04)) and (float(np.linalg.norm(st["bottle_pos"] - st["palm_pos"])) < 0.14)
            gt = _make_gt(cfg, base_cfg.scene_id,
                          "VALID_PROGRESS" if held else "EMPTY_GRASP_OR_SLIP",
                          "grasp_attached" if held else "slip_or_drop",
                          "improved" if held else "degraded",
                          "nominal_motion", "SUFFICIENT", sim, True,
                          {"pair_type": pair_type, "held_t1": held_t1})
            episodes.append(InteractionEpisode([o0, o1, o2], gt))
            sim.close()

    elif pair_type == "P5_support_vs_rim_jam":
        # Pick bottle from clean table, position above place_y, then lower identically in relative dz
        cx, cy = base_cfg.cab_pos
        ox, oy = base_cfg.obj_pos
        tx = cx - 0.125 if (base_cfg.cabinet_style == "side2" and base_cfg.target_drawer == "low") else (
            cx + 0.125 if (base_cfg.cabinet_style == "side2" and base_cfg.target_drawer == "high") else cx
        )
        hz = min(base_cfg.obj_dims[2], 0.038)
        place_y = cy - 0.22
        dz_drop = float(rng.uniform(0.048, 0.068))
        overshoot = float(rng.uniform(0.036, 0.048))
        drawer_base_z = 0.015 if (base_cfg.target_drawer == "low" or base_cfg.cabinet_style == "side2") else (
            0.018 + base_cfg.drawer_clearance_m + 0.016
        )
        z_floor = drawer_base_z + 0.006
        z_rim = drawer_base_z + (0.0750 if base_cfg.cabinet_style == "side2" else 0.0710)
        base_dims = (base_cfg.obj_dims[0], base_cfg.obj_dims[1], hz)
        temp_cfg = SceneConfig(**{**base_cfg.__dict__, "obj_dims": base_dims})
        grasp_z, _, f_close = _grasp_params(temp_cfg, preload=0.0012)

        for variant, open_q, z_stop in [
            ("A_seated", 0.165, None),
            ("B_rim_jam", 0.095, None),
        ]:
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "obj_dims": base_dims,
                "obj_pos": (ox, oy),
                "seed": base_cfg.seed + (10007 if variant == "B_rim_jam" else 0),
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            if cfg.target_drawer == "low":
                sim.reset(open_low_q=open_q, open_high_q=0.0)
            else:
                sim.reset(open_low_q=0.0, open_high_q=open_q)
            sim.move_to((ox, oy, 0.22), finger_ctrl=-0.022, steps=90, skill_token="place_in_drawer")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=-0.022, steps=100, skill_token="place_in_drawer")
            sim.move_to((ox, oy, grasp_z), finger_ctrl=f_close, steps=100, skill_token="place_in_drawer")
            sim.move_to((ox, oy, 0.28), finger_ctrl=f_close, steps=110, skill_token="place_in_drawer")
            st_lift = sim.gt_state()
            hold_off = float((st_lift["palm_pos"][2] - 0.02) - (st_lift["bottle_pos"][2] - hz))
            target_z = z_floor if variant == "A_seated" else z_rim
            z_stop_use = target_z + hold_off
            z_start = z_stop_use + dz_drop
            z_mid = z_stop_use + 0.45 * dz_drop
            z_cmd_end = z_stop_use - overshoot

            sim.move_to((tx, place_y, max(0.28, z_start + 0.02)), finger_ctrl=f_close, steps=120, skill_token="place_in_drawer")
            sim.move_to((tx, place_y, z_start), finger_ctrl=f_close, steps=90, skill_token="place_in_drawer")
            o0 = sim.observe(skill_token="place_in_drawer")
            sim.move_to((tx, place_y, z_mid), finger_ctrl=f_close, steps=90, skill_token="place_in_drawer")
            o1 = sim.observe(skill_token="place_in_drawer")
            sim.move_to((tx, place_y, z_cmd_end), finger_ctrl=f_close, steps=120, skill_token="place_in_drawer")
            o2 = sim.observe(skill_token="place_in_drawer")

            bpos = sim.gt_state()["bottle_pos"]
            front_y = cy - 0.125 - open_q
            seated = (float(bpos[1]) > front_y + 0.022) and (float(bpos[2]) - hz) < (z_floor + 0.028)
            if seated:
                gt = _make_gt(cfg, base_cfg.scene_id, "BENIGN_CONTACT_PROGRESS", "clean_place",
                              "improved", "benign_expected_stop", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            else:
                gt = _make_gt(cfg, base_cfg.scene_id, "GEOMETRIC_JAM", "no_effect",
                              "degraded", "geometric_jam", "SUFFICIENT", sim, True, {"pair_type": pair_type})
            episodes.append(InteractionEpisode([o0, o1, o2], gt))
            sim.close()

    else:  # P6_occluded_active_vs_unidentifiable
        cx, cy = base_cfg.cab_pos
        delta = 0.060
        q_stop = 0.055
        cy_a = cy - 0.5 * q_stop
        cy_b = cy + 0.5 * q_stop
        front_y0 = cy_a - 0.125 - delta
        variants = [("A_ident_benign", cy_a, delta, None, True, True),
                    ("B_ident_jam", cy_b, delta + q_stop, q_stop, True, True)]
        if include_unidentifiable:
            variants.append(("C_unident_jam", cy_b, delta + q_stop, q_stop, False, False))

        for variant, cy_use, q_init, jam_q, vis_blk, ident in variants:
            s_off = 10007 if variant == "B_ident_jam" else (20011 if variant == "C_unident_jam" else 0)
            cfg = SceneConfig(**{
                **base_cfg.__dict__,
                "scene_id": f"{base_cfg.scene_id}_{variant}",
                "cabinet_style": "lip2",
                "entry_lip_drop_m": 0.025,
                "cab_pos": (cx, cy_use),
                "jam_block_pos_q": jam_q,
                "jam_block_visible": vis_blk,
                "jam_side_sign": 1.0,  # +X side hidden from ext_cam
                "target_drawer": "low",
                "seed": base_cfg.seed + s_off,
            })
            sim = VisPhysSim(cfg, noise_cfg=noise_cfg)
            sim.reset(open_low_q=q_init, open_high_q=0.0)
            sim.move_to((cx - 0.08, front_y0 - 0.08, 0.080), finger_ctrl=0.020, steps=100, skill_token="close_drawer")
            o0 = sim.observe(skill_token="close_drawer")
            sim.move_to((cx - 0.03, front_y0 + delta * 0.5, 0.080), finger_ctrl=0.020, steps=90, skill_token="close_drawer")
            o1 = sim.observe(skill_token="close_drawer")
            sim.move_to((cx - 0.03, front_y0 + delta + 0.04, 0.080), finger_ctrl=0.020, steps=120, skill_token="close_drawer")
            o2 = sim.observe(skill_token="close_drawer")
            # Active wrist re-observation looking into +X rail
            sim.move_to((cx + 0.08, front_y0 + delta - 0.10, 0.23), euler_xyz=(0.35, 0.0, 0.0), finger_ctrl=-0.020, steps=100, skill_token="reobserve")
            o_wrist_extra = sim.observe(skill_token="reobserve")
            q_end = sim.gt_state()["drawer_low_q"]
            diag = "BENIGN_CONTACT_PROGRESS" if q_end < 0.018 else "GEOMETRIC_JAM"
            term = "benign_expected_stop" if q_end < 0.018 else "geometric_jam"
            suf = "INSUFFICIENT_EVIDENCE"
            gt = _make_gt(cfg, base_cfg.scene_id, diag,
                          "part_actuated" if diag == "BENIGN_CONTACT_PROGRESS" else "no_effect",
                          "improved" if diag == "BENIGN_CONTACT_PROGRESS" else "unchanged",
                          term, suf, sim, ident, {"pair_type": pair_type})
            episodes.append(InteractionEpisode([o0, o1, o2], gt, extra_wrist_obs=o_wrist_extra))
            sim.close()

    return episodes
