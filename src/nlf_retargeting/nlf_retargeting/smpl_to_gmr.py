"""SMPL kinematics, gravity-levelled GMR frame conversion, and view/person selection."""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

# Standard SMPL 24-joint order (first 22 joints are identical in SMPL and SMPL-X).
SMPL_JOINT_NAMES: Tuple[str, ...] = (
    "pelvis",           # 0
    "left_hip",         # 1
    "right_hip",        # 2
    "spine1",           # 3
    "left_knee",        # 4
    "right_knee",       # 5
    "spine2",           # 6
    "left_ankle",       # 7
    "right_ankle",      # 8
    "spine3",           # 9
    "left_foot",        # 10
    "right_foot",       # 11
    "neck",             # 12
    "left_collar",      # 13
    "right_collar",     # 14
    "head",             # 15
    "left_shoulder",    # 16
    "right_shoulder",   # 17
    "left_elbow",       # 18
    "right_elbow",      # 19
    "left_wrist",       # 20
    "right_wrist",      # 21
    "left_hand",        # 22
    "right_hand",       # 23
)

SMPL_PARENTS: Tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
)

# OpenCV optical frame (+X right, +Y down, +Z forward) -> ROS camera link (+X fwd, +Y left, +Z up).
R_ROS_FROM_CV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# GMR canonical SMPL-to-Z-up transform (matching YanjieZe/GMR utils/smpl.py):
#   SMPL +X (left)    -> GMR +X
#   SMPL +Y (up)      -> GMR +Z
#   SMPL +Z (forward) -> GMR -Y
R_GMR_ZUP_FROM_SMPL = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Neutral standing lower-body offsets in GMR Z-up frame (relative to pelvis at 0.85 m)
# so leg entries exist in human_data if ever queried.
_DEFAULT_PELVIS_Z = 0.85


def _mat_to_wxyz(mat: np.ndarray) -> np.ndarray:
    q_xyzw = R.from_matrix(mat).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def smpl_to_gmr_human_data(
    pose_axis_angle: np.ndarray,
    joints3d_cv: np.ndarray,
    r_world_from_ros_cam: Optional[np.ndarray] = None,
    level_pelvis: bool = True,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Convert one person's NLF SMPL output into GMR's Z-up human_data dict.

    Parameters
    ----------
    pose_axis_angle:
        SMPL/SMPL-X pose parameters of shape (72,), (24, 3), or (>=22, 3)
        in OpenCV camera coordinates (index 0 = global root orientation,
        indices 1..21 = parent-relative axis-angle rotations).
    joints3d_cv:
        SMPL 3D joint positions of shape (>=22, 3) in OpenCV camera coordinates,
        either in millimeters (NLF default) or meters (auto-detected).
    r_world_from_ros_cam:
        Optional 3x3 rotation matrix from ROS camera link frame (+X fwd, +Y left,
        +Z up) into gravity-aligned world frame (+Z up). Removes downward camera
        mount tilt so standing upright reads 0 waist pitch/roll.
    level_pelvis:
        If True, sets GMR's pelvis target orientation to exact gravity-levelled
        upright so the G1's upright balance policy expresses torso lean in
        waist_pitch/waist_roll rather than floating-base tilt.
    """
    pose = np.asarray(pose_axis_angle, dtype=np.float64).reshape(-1, 3)
    joints = np.asarray(joints3d_cv, dtype=np.float64).reshape(-1, 3)
    num_joints = min(len(SMPL_JOINT_NAMES), pose.shape[0], joints.shape[0])
    if num_joints < 22:
        raise ValueError(f"Need at least 22 SMPL joints, got {num_joints}")

    # NLF outputs joints3d in millimeters; auto-convert to meters.
    torso_len = float(np.linalg.norm(joints[9] - joints[0]))
    scale = 1e-3 if torso_len > 10.0 else 1.0
    joints_m = (joints[:num_joints] - joints[0:1]) * scale

    # Compose SMPL forward-kinematics global rotations in OpenCV camera frame.
    r_local = R.from_rotvec(pose[:num_joints]).as_matrix()
    r_cv = np.empty((num_joints, 3, 3), dtype=np.float64)
    r_cv[0] = r_local[0]
    for idx in range(1, num_joints):
        r_cv[idx] = r_cv[SMPL_PARENTS[idx]] @ r_local[idx]

    # Map OpenCV camera optical frame -> gravity-aligned world (+Z up).
    if r_world_from_ros_cam is not None:
        r_world_from_cv = np.asarray(r_world_from_ros_cam, dtype=np.float64) @ R_ROS_FROM_CV
    else:
        r_world_from_cv = R_ROS_FROM_CV

    r_world = np.einsum("ij,njk->nik", r_world_from_cv, r_cv)
    p_world = (r_world_from_cv @ joints_m.T).T

    # Rotate around world +Z so pelvis faces GMR's canonical -Y heading.
    # This makes upper-body retargeting invariant to room heading and camera switches.
    pelvis_fwd = r_world[0, :, 2]  # SMPL +Z is chest forward
    pelvis_left = r_world[0, :, 0]  # SMPL +X is subject left
    if math.hypot(pelvis_fwd[0], pelvis_fwd[1]) >= 0.25:
        pelvis_yaw = math.atan2(pelvis_fwd[1], pelvis_fwd[0])
    else:
        # Fallback from horizontal left axis (forward = left x up).
        pelvis_yaw = math.atan2(-pelvis_left[0], pelvis_left[1])

    r_align = _rot_z(-0.5 * math.pi - pelvis_yaw)
    r_gmr = np.einsum("ij,njk->nik", r_align, r_world)
    p_gmr = (r_align @ p_world.T).T
    p_gmr[:, 2] += _DEFAULT_PELVIS_Z

    if level_pelvis:
        r_gmr[0] = R_GMR_ZUP_FROM_SMPL.copy()

    human_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for idx in range(num_joints):
        human_data[SMPL_JOINT_NAMES[idx]] = (
            p_gmr[idx].copy(),
            _mat_to_wxyz(r_gmr[idx]),
        )
    return human_data


def estimate_human_height_m(joints3d_cv: np.ndarray, default_m: float = 1.72) -> float:
    """Estimate subject height in meters from SMPL 3D joints (clamped to sane range)."""
    joints = np.asarray(joints3d_cv, dtype=np.float64).reshape(-1, 3)
    if joints.shape[0] < 16:
        return default_m
    torso_len = float(np.linalg.norm(joints[9] - joints[0]))
    scale = 1e-3 if torso_len > 10.0 else 1.0
    # Pelvis -> head + pelvis -> mid-ankle gives a reliable proxy (~0.92 * stature).
    head_span = float(np.linalg.norm(joints[15] - joints[0])) * scale
    leg_l = float(np.linalg.norm(joints[7] - joints[1])) * scale
    leg_r = float(np.linalg.norm(joints[8] - joints[2])) * scale
    est = (head_span + 0.5 * (leg_l + leg_r)) / 0.88
    if not math.isfinite(est):
        return default_m
    return float(np.clip(est, 1.35, 2.10))


def is_robot_detection_cv(
    joints3d_cv: np.ndarray,
    robot_pelvis_cv_m: np.ndarray,
    ray_radius_m: float = 0.32,
    front_margin_m: float = 0.25,
    max_depth_scale: float = 1.48,
    depth_margin_m: float = 0.25,
) -> bool:
    """Return True if an NLF detection aligns with the humanoid in camera optical frame.

    Uses ray-to-pelvis distance rather than raw 3D Euclidean distance because NLF
    assumes adult human height (~1.72 m) while G1 is ~1.32 m, which stretches a
    monocular G1 detection ~25-30% deeper along the same camera ray.
    """
    if ray_radius_m <= 0.0:
        return False
    robot_p = np.asarray(robot_pelvis_cv_m, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(robot_p)) or robot_p[2] <= 0.2:
        return False

    joints = np.asarray(joints3d_cv, dtype=np.float64).reshape(-1, 3)
    if joints.shape[0] < 10 or not np.all(np.isfinite(joints[0])):
        return False
    torso_len = float(np.linalg.norm(joints[9] - joints[0]))
    scale = 1e-3 if torso_len > 10.0 else 1.0
    pel_m = joints[0] * scale
    if pel_m[2] <= 0.2:
        return False

    # Keep humans standing in front of the robot (close CBF tests) or far behind it.
    if pel_m[2] < robot_p[2] - front_margin_m:
        return False
    if pel_m[2] > robot_p[2] * max_depth_scale + depth_margin_m:
        return False

    ray_norm = float(np.linalg.norm(pel_m))
    if ray_norm <= 1e-6:
        return False
    ray_dir = pel_m / ray_norm
    proj = float(np.dot(robot_p, ray_dir))
    if proj <= 0.0:
        return False
    d_perp = float(np.linalg.norm(robot_p - proj * ray_dir))
    return d_perp <= ray_radius_m


class StickyPersonSelector:
    """Selects one consistent person from multi-person NLF detections."""

    def __init__(
        self,
        min_confidence: float = 0.35,
        max_pelvis_match_m: float = 1.2,
    ) -> None:
        self.min_confidence = min_confidence
        self.max_pelvis_match_m = max_pelvis_match_m
        self._last_box_center: Optional[np.ndarray] = None
        self._last_camera: Optional[str] = None

    def reset(self) -> None:
        self._last_box_center = None
        self._last_camera = None

    def select(
        self,
        boxes: np.ndarray,
        joints3d_cv: np.ndarray,
        camera_name: str,
        target_pelvis_cv_m: Optional[np.ndarray] = None,
        robot_pelvis_cv_m: Optional[np.ndarray] = None,
        robot_exclusion_radius_m: float = 0.32,
    ) -> Optional[int]:
        """Return index of best person detection, or None if none pass threshold."""
        if boxes is None or len(boxes) == 0 or joints3d_cv is None or len(joints3d_cv) == 0:
            return None

        boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, boxes.shape[-1])
        joints_arr = np.asarray(joints3d_cv, dtype=np.float64)
        count = min(len(boxes_arr), len(joints_arr))

        valid = []
        for idx in range(count):
            conf = float(boxes_arr[idx, 4]) if boxes_arr.shape[1] >= 5 else 1.0
            if conf < self.min_confidence:
                continue
            if not np.all(np.isfinite(joints_arr[idx, :22])):
                continue
            if robot_pelvis_cv_m is not None and is_robot_detection_cv(
                joints_arr[idx],
                robot_pelvis_cv_m,
                ray_radius_m=robot_exclusion_radius_m,
            ):
                continue
            valid.append((idx, conf))
        if not valid:
            return None

        # 1. If we know the ZED-selected /human/pose pelvis in this camera's optical
        #    frame, pick the NLF person closest to it in 3D (keeps /human/pose and
        #    /human/upper_body_targets locked to the exact same person!).
        if target_pelvis_cv_m is not None and np.all(np.isfinite(target_pelvis_cv_m)):
            best_idx = None
            best_dist = float("inf")
            for idx, _ in valid:
                torso_len = float(np.linalg.norm(joints_arr[idx, 9] - joints_arr[idx, 0]))
                scale = 1e-3 if torso_len > 10.0 else 1.0
                pel_m = joints_arr[idx, 0] * scale
                dist = float(np.linalg.norm(pel_m - target_pelvis_cv_m))
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None and best_dist <= self.max_pelvis_match_m:
                self._remember(boxes_arr[best_idx], camera_name)
                return best_idx

        # 2. Otherwise stay sticky to the previously tracked person on the same camera.
        if self._last_box_center is not None and self._last_camera == camera_name:
            best_idx = None
            best_dist = float("inf")
            for idx, _ in valid:
                cx = boxes_arr[idx, 0] + 0.5 * boxes_arr[idx, 2]
                cy = boxes_arr[idx, 1] + 0.5 * boxes_arr[idx, 3]
                dist = float(np.hypot(cx - self._last_box_center[0], cy - self._last_box_center[1]))
                diag = max(100.0, float(np.hypot(boxes_arr[idx, 2], boxes_arr[idx, 3])))
                if dist <= 0.75 * diag and dist < best_dist:
                    best_dist = dist
                    best_idx = idx
            if best_idx is not None:
                self._remember(boxes_arr[best_idx], camera_name)
                return best_idx

        # 3. Cold start: largest high-confidence person (area * confidence).
        best_idx = max(
            valid,
            key=lambda pair: max(1.0, float(boxes_arr[pair[0], 2] * boxes_arr[pair[0], 3])) * pair[1],
        )[0]
        self._remember(boxes_arr[best_idx], camera_name)
        return best_idx

    def _remember(self, box: np.ndarray, camera_name: str) -> None:
        self._last_box_center = np.array(
            [box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]], dtype=np.float64
        )
        self._last_camera = camera_name


class BestCameraSelector:
    """Selects the camera that best faces the tracked human, with hysteresis."""

    def __init__(
        self,
        switch_margin: float = 0.25,
        switch_hold_sec: float = 0.6,
        detection_loss_sec: float = 0.5,
    ) -> None:
        self.switch_margin = switch_margin
        self.switch_hold_sec = switch_hold_sec
        self.detection_loss_sec = detection_loss_sec
        self._current: Optional[str] = None
        self._challenger: Optional[str] = None
        self._challenger_since: Optional[float] = None
        self._last_detected_t: Optional[float] = None

    @property
    def current(self) -> Optional[str]:
        return self._current

    def note_detection(self, now_sec: float) -> None:
        self._last_detected_t = now_sec

    def select(
        self,
        active_cameras: Sequence[str],
        now_sec: float,
        human_pos_world: Optional[np.ndarray] = None,
        human_yaw_world: Optional[float] = None,
        camera_poses_world: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray]]] = None,
        robot_pos_world: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        """Choose which active camera to run NLF on.

        camera_poses_world maps camera_name -> (cam_pos_world_3, r_world_from_ros_cam_3x3).
        """
        if not active_cameras:
            self._current = None
            self._challenger = None
            self._challenger_since = None
            return None

        if len(active_cameras) == 1:
            self._current = active_cameras[0]
            self._challenger = None
            self._challenger_since = None
            return self._current

        if self._current not in active_cameras:
            self._current = None
            self._challenger = None
            self._challenger_since = None

        # Score cameras geometrically when /human/pose and static camera TFs are available.
        scores: Dict[str, float] = {}
        if (
            human_pos_world is not None
            and human_yaw_world is not None
            and camera_poses_world is not None
        ):
            human_fwd = np.array(
                [math.cos(human_yaw_world), math.sin(human_yaw_world)], dtype=np.float64
            )
            for cam in active_cameras:
                if cam not in camera_poses_world:
                    continue
                cam_pos, r_w_cam = camera_poses_world[cam]
                vec_h_to_c = cam_pos[:2] - human_pos_world[:2]
                dist = float(np.linalg.norm(vec_h_to_c))
                if dist < 0.2:
                    continue
                dir_h_to_c = vec_h_to_c / dist
                # +1 when camera is directly in front of the human's chest.
                facing_score = float(np.dot(human_fwd, dir_h_to_c))
                # +1 when human lies along camera's +X forward axis.
                cam_fwd = r_w_cam[:2, 0]
                cam_fwd_norm = float(np.linalg.norm(cam_fwd))
                if cam_fwd_norm < 1e-3:
                    continue
                cam_fwd = cam_fwd / cam_fwd_norm
                in_fov_score = float(np.dot(cam_fwd, -dir_h_to_c))
                # Strongly penalize cameras that aren't even pointed toward the human.
                if in_fov_score < 0.35:
                    score = -2.0 + in_fov_score
                else:
                    score = 0.65 * facing_score + 0.35 * in_fov_score
                # Down-rank a camera if the humanoid stands on the line of sight to the human.
                if robot_pos_world is not None and np.all(np.isfinite(robot_pos_world)):
                    v_ch = human_pos_world - cam_pos
                    dist_ch = float(np.linalg.norm(v_ch))
                    if dist_ch > 0.3:
                        u_ch = v_ch / dist_ch
                        v_cr = robot_pos_world - cam_pos
                        t_proj = float(np.dot(v_cr, u_ch))
                        if 0.2 < t_proj < dist_ch - 0.15:
                            if float(np.linalg.norm(v_cr - t_proj * u_ch)) < 0.45:
                                score -= 0.75
                scores[cam] = score

        if scores:
            best_cam = max(scores, key=scores.__getitem__)
            if self._current is None or self._current not in scores:
                self._current = best_cam
                self._challenger = None
                self._challenger_since = None
                return self._current

            if best_cam == self._current:
                self._challenger = None
                self._challenger_since = None
                return self._current

            lost = (
                self._last_detected_t is not None
                and (now_sec - self._last_detected_t) > self.detection_loss_sec
            )
            if lost:
                self._current = best_cam
                self._challenger = None
                self._challenger_since = None
                self._last_detected_t = now_sec
                return self._current

            if scores[best_cam] >= scores[self._current] + self.switch_margin:
                if self._challenger == best_cam:
                    if (
                        self._challenger_since is not None
                        and (now_sec - self._challenger_since) >= self.switch_hold_sec
                    ):
                        self._current = best_cam
                        self._challenger = None
                        self._challenger_since = None
                else:
                    self._challenger = best_cam
                    self._challenger_since = now_sec
            else:
                self._challenger = None
                self._challenger_since = None
            return self._current

        # No geometric pose/TF yet: stick to current camera, round-robin on detection loss.
        if self._current is None:
            self._current = active_cameras[0]
            return self._current
        if (
            self._last_detected_t is not None
            and (now_sec - self._last_detected_t) > self.detection_loss_sec
        ):
            idx = (active_cameras.index(self._current) + 1) % len(active_cameras)
            self._current = active_cameras[idx]
            self._last_detected_t = now_sec
        return self._current
