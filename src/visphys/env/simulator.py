"""MuJoCo 4.1.0 simulator wrapper, interpolated controller, and offline GT evaluator."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from visphys.env.scenes import SceneConfig, build_scene_xml
from visphys.env.sensor_adapter import MuJoCoSensorAdapter, SensorNoiseConfig
from visphys.types import Observation


class VisPhysSim:
    """Encapsulates MuJoCo physics + non-privileged Observation capture.

    Online perception/models receive ONLY `Observation` from `observe()`.
    GT methods (`gt_state()`) are exclusively for offline evaluation / Oracle.
    """

    BASE0 = np.array([-0.22, -0.28, 0.34], dtype=np.float32)

    def __init__(self, cfg: SceneConfig, noise_cfg: SensorNoiseConfig | None = None) -> None:
        self.cfg = cfg
        self.xml = build_scene_xml(cfg)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=240, width=320)
        self.sensor = MuJoCoSensorAdapter(width=320, height=240, noise_cfg=noise_cfg, seed=cfg.seed)
        self.last_cmd = np.array([-0.22, -0.28, 0.34, 0.0, 0.0, 0.0, 0.056], dtype=np.float32)
        self.last_skill = "idle"
        self.last_move_obj_cab_hit: bool = False
        self.reset()

    def reset(self, open_low_q: float = 0.0, open_high_q: float = 0.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        jl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_low_slide")
        jh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_high_slide")
        self.data.qpos[self.model.jnt_qposadr[jl]] = open_low_q
        self.data.qpos[self.model.jnt_qposadr[jh]] = open_high_q
        self.data.ctrl[:] = 0.0
        self.data.ctrl[6] = -0.020
        self.data.ctrl[7] = -0.020
        mujoco.mj_forward(self.model, self.data)

    def move_to(self, world_pos: tuple[float, float, float],
                euler_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                finger_ctrl: float = -0.020, steps: int = 180,
                skill_token: str = "move",
                track_obj_cab_collision: bool = False) -> None:
        self.last_move_obj_cab_hit = False
        obj_ids: set[int] = set()
        cab_ids: set[int] = set()
        if track_obj_cab_collision:
            for name in ("obj_main", "obj_stem", "obj_flange"):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid >= 0:
                    obj_ids.add(gid)
            for name in ("cab_mid", "cab_top", "cab_lip", "cab_overhang"):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid >= 0:
                    cab_ids.add(gid)
        rel = np.array(world_pos, dtype=np.float32) - self.BASE0
        target_ctrl = np.array([
            float(np.clip(rel[0], -0.68, 0.68)),
            float(np.clip(rel[1], -0.68, 0.68)),
            float(np.clip(rel[2], -0.32, 0.35)),
            float(euler_xyz[0]),
            float(euler_xyz[1]),
            float(euler_xyz[2]),
            float(np.clip(finger_ctrl, -0.028, 0.030)),
            float(np.clip(finger_ctrl, -0.028, 0.030)),
        ], dtype=np.float32)
        start_ctrl = self.data.ctrl.copy()
        ramp = max(1, int(steps * 0.65))
        for i in range(steps):
            alpha = min(1.0, (i + 1) / ramp)
            self.data.ctrl[:] = (1.0 - alpha) * start_ctrl + alpha * target_ctrl
            mujoco.mj_step(self.model, self.data)
            if track_obj_cab_collision and not self.last_move_obj_cab_hit:
                for ci in range(self.data.ncon):
                    con = self.data.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 in obj_ids and g2 in cab_ids) or (g2 in obj_ids and g1 in cab_ids):
                        self.last_move_obj_cab_hit = True
                        break
        aperture = float(max(0.0, 2.0 * (0.028 - finger_ctrl)))
        self.last_cmd = np.array([*world_pos, *euler_xyz, aperture], dtype=np.float32)
        self.last_skill = skill_token

    def step_idle(self, steps: int = 60) -> None:
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def task_spec(self) -> dict[str, Any]:
        """Non-privileged spatial/color target hints available to the robot."""
        t_rgba = self.cfg.drawer_a_rgba if self.cfg.target_drawer == "low" else self.cfg.drawer_b_rgba
        # Coarse noisy region hint (±2cm) rather than exact GT pose
        rng = np.random.default_rng(self.cfg.seed + 7)
        ox_hint = float(self.cfg.obj_pos[0] + rng.normal(0.0, 0.012))
        oy_hint = float(self.cfg.obj_pos[1] + rng.normal(0.0, 0.012))
        cx_hint = float(self.cfg.cab_pos[0] + rng.normal(0.0, 0.012))
        cy_hint = float(self.cfg.cab_pos[1] + rng.normal(0.0, 0.012))
        return {
            "target_obj_hint_xy": [round(ox_hint, 3), round(oy_hint, 3)],
            "target_obj_rgb": [round(float(c), 2) for c in self.cfg.obj_rgba[:3]],
            "target_drawer_slot": self.cfg.target_drawer,
            "target_drawer_rgb": [round(float(c), 2) for c in t_rgba[:3]],
            "cabinet_hint_xy": [round(cx_hint, 3), round(cy_hint, 3)],
            "cabinet_style": self.cfg.cabinet_style,
        }

    def observe(self, skill_token: str | None = None, ext_cam: str = "ext_cam") -> Observation:
        return self.sensor.capture(
            self.model, self.data, self.renderer, self.BASE0,
            self.last_cmd, skill_token or self.last_skill, self.task_spec(),
            ext_cam=ext_cam, wrist_cam="wrist_cam",
        )

    def gt_state(self) -> dict[str, Any]:
        """Strictly offline ground truth for evaluation/Oracle ONLY."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bottle")
        jl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_low_slide")
        jh = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_high_slide")
        palm_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "palm")
        b_pos = self.data.xpos[bid].copy()
        b_mat = self.data.xmat[bid].reshape(3, 3).copy()
        ql = float(self.data.qpos[self.model.jnt_qposadr[jl]])
        qh = float(self.data.qpos[self.model.jnt_qposadr[jh]])
        palm = self.data.geom_xpos[palm_id].copy()
        return {
            "bottle_pos": b_pos,
            "bottle_mat": b_mat,
            "drawer_low_q": ql,
            "drawer_high_q": qh,
            "palm_pos": palm,
        }

    def close(self) -> None:
        self.renderer.close()
