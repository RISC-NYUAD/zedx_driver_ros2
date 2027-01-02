"""GMR (General Motion Retargeting) wrapper for Unitree G1 11-DoF upper-body control."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import mink
import mujoco as mj
import numpy as np

CONTROLLED_JOINTS: Tuple[str, ...] = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

# Matches human_mapping.yaml limits so targets stay inside G1's RL policy range.
DEFAULT_Q_HOME = np.array(
    [0.0, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87, 0.35, -0.18, 0.0, 0.87], dtype=np.float64
)
DEFAULT_Q_MIN = np.array(
    [-2.094, -0.416, -0.416, -2.471, -1.271, -2.094, -0.838, -2.471, -1.801, -2.094, -0.838],
    dtype=np.float64,
)
DEFAULT_Q_MAX = np.array(
    [2.094, 0.416, 0.416, 2.136, 1.801, 2.094, 1.676, 2.136, 1.271, 2.094, 1.676],
    dtype=np.float64,
)

_UPPER_BODY_FRAMES = frozenset(
    {
        "pelvis",
        "torso_link",
        "left_shoulder_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
        "right_shoulder_yaw_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
    }
)
_WRIST_FRAMES = frozenset({"left_wrist_yaw_link", "right_wrist_yaw_link"})
_LOCKED_WRIST_JOINTS = frozenset(
    {
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    }
)


class G1UpperBodyGMR:
    """Real-time SMPL -> Unitree G1 11-DoF upper-body retargeter backed by YanjieZe/GMR.

    Uses GMR's MuJoCo G1 29-DoF model and smplx_to_g1 IK calibration while:
    - Dropping lower-body foot/leg tasks so occluded legs never perturb the waist.
    - Locking the 6 wrist joints (out-of-distribution for the deployed RL policy)
      and the 12 leg joints at 0 via a PostureTask, while still matching 3D wrist
      positions using shoulder + elbow DOFs.
    """

    def __init__(
        self,
        actual_human_height: float = 1.72,
        solver: str = "daqp",
        damping: float = 0.5,
        q_min: Optional[Sequence[float]] = None,
        q_max: Optional[Sequence[float]] = None,
        q_home: Optional[Sequence[float]] = None,
        max_iter: int = 8,
    ) -> None:
        import importlib.util
        import sys
        import types

        # GMR's __init__.py eagerly imports its unused video viewer (imageio).
        if importlib.util.find_spec("imageio") is None and "imageio" not in sys.modules:
            sys.modules["imageio"] = types.ModuleType("imageio")
        from general_motion_retargeting import GeneralMotionRetargeting

        self.q_min = np.asarray(DEFAULT_Q_MIN if q_min is None else q_min, dtype=np.float64)
        self.q_max = np.asarray(DEFAULT_Q_MAX if q_max is None else q_max, dtype=np.float64)
        self.q_home = np.asarray(DEFAULT_Q_HOME if q_home is None else q_home, dtype=np.float64)

        self._gmr = GeneralMotionRetargeting(
            src_human="smplx",
            tgt_robot="unitree_g1",
            actual_human_height=actual_human_height,
            solver=solver,
            damping=damping,
            verbose=False,
            use_velocity_limit=False,
        )
        self._gmr.max_iter = max_iter
        self._model = self._gmr.model

        # Prune GMR's task lists to upper-body + upright pelvis only and remove
        # orientation cost on wrists (keeping wrist 3D position tracking in stage 2).
        self._configure_upper_body_tasks()

        # Map the 11 controlled joints to exact MuJoCo qpos / dof indices by name.
        self._qpos_indices = np.empty(len(CONTROLLED_JOINTS), dtype=np.int32)
        controlled_dof_set = set()
        for idx, name in enumerate(CONTROLLED_JOINTS):
            jnt_id = mj.mj_name2id(self._model, mj.mjtObj.mjOBJ_JOINT, name)
            if jnt_id < 0:
                raise RuntimeError(f"GMR G1 model missing joint '{name}'")
            self._qpos_indices[idx] = int(self._model.jnt_qposadr[jnt_id])
            controlled_dof_set.add(int(self._model.jnt_dofadr[jnt_id]))

        # Tighten MuJoCo joint limits on controlled joints to match policy limits,
        # and clamp locked wrist/leg joints tightly around 0.
        self._locked_qpos_indices = []
        posture_costs = np.zeros(self._model.nv, dtype=np.float64)
        for jnt_id in range(self._model.njnt):
            jnt_type = int(self._model.jnt_type[jnt_id])
            if jnt_type == int(mj.mjtJoint.mjJNT_FREE):
                # Pelvis freejoint is tracked by the high-weight pelvis FrameTask.
                continue
            name = mj.mj_id2name(self._model, mj.mjtObj.mjOBJ_JOINT, jnt_id)
            dof_adr = int(self._model.jnt_dofadr[jnt_id])
            qpos_adr = int(self._model.jnt_qposadr[jnt_id])
            if dof_adr in controlled_dof_set:
                c_idx = CONTROLLED_JOINTS.index(name)
                lo = max(float(self._model.jnt_range[jnt_id, 0]), float(self.q_min[c_idx]))
                hi = min(float(self._model.jnt_range[jnt_id, 1]), float(self.q_max[c_idx]))
                self._model.jnt_range[jnt_id, 0] = lo
                self._model.jnt_range[jnt_id, 1] = hi
                # Gentle null-space regularization toward neutral avoids elbow/shoulder drift.
                posture_costs[dof_adr] = 0.08
            else:
                # Lock wrists and legs firmly at 0.
                self._locked_qpos_indices.append(qpos_adr)
                self._model.jnt_range[jnt_id, 0] = -1e-4
                self._model.jnt_range[jnt_id, 1] = 1e-4
                posture_costs[dof_adr] = 200.0 if name in _LOCKED_WRIST_JOINTS else 100.0

        # Rebuild ConfigurationLimit after updating model.jnt_range.
        self._gmr.ik_limits = [mink.ConfigurationLimit(self._model)]

        # Add PostureTask to both GMR stages so locked DOFs stay at 0 and
        # controlled DOFs have light null-space damping.
        self._posture_task = mink.PostureTask(self._model, cost=posture_costs)
        q_target = self._gmr.configuration.q.copy()
        q_target[7:] = 0.0
        for idx, qpos_idx in enumerate(self._qpos_indices):
            q_target[qpos_idx] = self.q_home[idx]
        self._posture_task.set_target(q_target)
        self._gmr.tasks1.append(self._posture_task)
        self._gmr.tasks2.append(self._posture_task)

        self.reset()

    def _configure_upper_body_tasks(self) -> None:
        def _prune(
            table: Mapping[str, list],
            body_to_task: Dict[str, mink.FrameTask],
            tasks: list,
        ) -> None:
            keep_bodies = set()
            for frame_name, entry in table.items():
                if frame_name in _UPPER_BODY_FRAMES:
                    body_name = entry[0]
                    keep_bodies.add(body_name)
                    task = body_to_task.get(body_name)
                    if task is not None and frame_name in _WRIST_FRAMES:
                        # Wrist joints stay locked at 0; match wrist 3D position only.
                        task.set_orientation_cost(0.0)
            for body_name in list(body_to_task.keys()):
                if body_name not in keep_bodies:
                    task = body_to_task.pop(body_name)
                    if task in tasks:
                        tasks.remove(task)

        _prune(self._gmr.ik_match_table1, self._gmr.human_body_to_task1, self._gmr.tasks1)
        _prune(self._gmr.ik_match_table2, self._gmr.human_body_to_task2, self._gmr.tasks2)

    def reset(self) -> None:
        """Reset GMR IK warm-start to upright G1 home pose."""
        q0 = np.zeros(self._model.nq, dtype=np.float64)
        # Pelvis freejoint: (x, y, z, qw, qx, qy, qz) facing -Y to match levelled GMR pelvis.
        q0[2] = 0.78
        q0[3:7] = np.array([0.70710678, 0.0, 0.0, -0.70710678], dtype=np.float64)
        for idx, qpos_idx in enumerate(self._qpos_indices):
            q0[qpos_idx] = self.q_home[idx]
        self._gmr.configuration.update(q0)

    def retarget(
        self,
        human_data: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Solve GMR IK and return the 11 controlled G1 upper-body joint angles (rad)."""
        # Keep only joints present in human_data + GMR's offset tables.
        filtered = {
            name: (np.asarray(val[0], dtype=np.float64), np.asarray(val[1], dtype=np.float64))
            for name, val in human_data.items()
            if name in self._gmr.pos_offsets1 or name in self._gmr.pos_offsets2
        }
        qpos = self._gmr.retarget(filtered, offset_to_ground=False)

        # Keep locked joints strictly at 0 in the warm-start state.
        if self._locked_qpos_indices:
            q_clean = qpos.copy()
            q_clean[self._locked_qpos_indices] = 0.0
            self._gmr.configuration.update(q_clean)

        q_out = qpos[self._qpos_indices].astype(np.float64, copy=True)
        return np.clip(q_out, self.q_min, self.q_max)
