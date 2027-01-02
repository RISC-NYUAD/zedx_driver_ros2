"""Unit tests for NLF + GMR upper-body retargeting."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from nlf_retargeting.gmr_retargeter import (
    CONTROLLED_JOINTS,
    DEFAULT_Q_HOME,
    DEFAULT_Q_MAX,
    DEFAULT_Q_MIN,
    G1UpperBodyGMR,
)
from nlf_retargeting.smpl_to_gmr import (
    BestCameraSelector,
    R_ROS_FROM_CV,
    SMPL_PARENTS,
    StickyPersonSelector,
    is_robot_detection_cv,
    smpl_to_gmr_human_data,
)
from nlf_retargeting.smoother import CriticallyDampedSmoother, OneEuroJointFilter

# Canonical T-pose offsets in SMPL local frame (+X left, +Y up, +Z forward), meters.
_SMPL_TPOSE_OFFSETS = np.array(
    [
        [0.00, 0.00, 0.00],   # 0 pelvis
        [0.09, -0.07, 0.00],  # 1 left_hip
        [-0.09, -0.07, 0.00], # 2 right_hip
        [0.00, 0.11, 0.00],   # 3 spine1
        [0.00, -0.40, 0.00],  # 4 left_knee
        [0.00, -0.40, 0.00],  # 5 right_knee
        [0.00, 0.14, 0.00],   # 6 spine2
        [0.00, -0.40, 0.00],  # 7 left_ankle
        [0.00, -0.40, 0.00],  # 8 right_ankle
        [0.00, 0.14, 0.00],   # 9 spine3
        [0.00, -0.05, 0.12],  # 10 left_foot
        [0.00, -0.05, 0.12],  # 11 right_foot
        [0.00, 0.15, 0.00],   # 12 neck
        [0.06, 0.10, 0.00],   # 13 left_collar
        [-0.06, 0.10, 0.00],  # 14 right_collar
        [0.00, 0.12, 0.00],   # 15 head
        [0.12, 0.00, 0.00],   # 16 left_shoulder
        [-0.12, 0.00, 0.00],  # 17 right_shoulder
        [0.26, 0.00, 0.00],   # 18 left_elbow
        [-0.26, 0.00, 0.00],  # 19 right_elbow
        [0.25, 0.00, 0.00],   # 20 left_wrist
        [-0.25, 0.00, 0.00],  # 21 right_wrist
        [0.08, 0.00, 0.00],   # 22 left_hand
        [-0.08, 0.00, 0.00],  # 23 right_hand
    ],
    dtype=np.float64,
)


def _synth_smpl_in_camera(
    joint_rotvecs: dict[int, np.ndarray],
    world_yaw: float = 0.0,
    cam_tilt_down_deg: float = 0.0,
    in_mm: bool = True,
):
    """Synthesize SMPL pose + joints3d as seen by a tilted camera in OpenCV frame."""
    # World (+Z up, +X fwd, +Y left) -> ROS camera tilted downward by cam_tilt_down_deg.
    r_world_from_ros_cam = R.from_euler("y", cam_tilt_down_deg, degrees=True).as_matrix()
    r_world_from_cv = r_world_from_ros_cam @ R_ROS_FROM_CV

    # Build SMPL root orientation in world frame: upright facing world_yaw.
    # In SMPL rest pose: +X=left, +Y=up, +Z=forward.
    # World frame for yaw=0: forward=+X, left=+Y, up=+Z -> cols [left, up, fwd] = [+Y, +Z, +X].
    r_world_smpl_neutral = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    r_world_root = R.from_euler("z", world_yaw).as_matrix() @ r_world_smpl_neutral
    r_cv_root = r_world_from_cv.T @ r_world_root

    pose = np.zeros((24, 3), dtype=np.float64)
    pose[0] = R.from_matrix(r_cv_root).as_rotvec()
    for idx, rv in joint_rotvecs.items():
        pose[idx] = np.asarray(rv, dtype=np.float64)

    # FK in OpenCV camera frame.
    r_glob = np.zeros((24, 3, 3), dtype=np.float64)
    joints = np.zeros((24, 3), dtype=np.float64)
    r_glob[0] = R.from_rotvec(pose[0]).as_matrix()
    joints[0] = np.array([0.0, 0.0, 3.0], dtype=np.float64)
    for i in range(1, 24):
        p = SMPL_PARENTS[i]
        joints[i] = joints[p] + r_glob[p] @ _SMPL_TPOSE_OFFSETS[i]
        r_glob[i] = r_glob[p] @ R.from_rotvec(pose[i]).as_matrix()

    if in_mm:
        joints = joints * 1000.0
    return pose.reshape(-1), joints, r_world_from_ros_cam


def test_gmr_tracks_waist_yaw_pitch_arms_and_ignores_camera_tilt():
    retargeter = G1UpperBodyGMR()
    idx = {name: i for i, name in enumerate(CONTROLLED_JOINTS)}

    # 1. Neutral upright T-pose with a 25 deg downward-tilted camera at arbitrary yaw!
    pose, joints, r_w_cam = _synth_smpl_in_camera({}, world_yaw=1.1, cam_tilt_down_deg=25.0)
    hd = smpl_to_gmr_human_data(pose, joints, r_world_from_ros_cam=r_w_cam, level_pelvis=True)
    for _ in range(5):
        q_t = retargeter.retarget(hd)
    assert abs(q_t[idx["waist_yaw_joint"]]) < 0.08
    assert abs(q_t[idx["waist_roll_joint"]]) < 0.08
    assert abs(q_t[idx["waist_pitch_joint"]]) < 0.08
    # T-pose arms out horizontally: left_shoulder_roll ~ +pi/2, right_shoulder_roll ~ -pi/2.
    assert q_t[idx["left_shoulder_roll_joint"]] > 1.0
    assert q_t[idx["right_shoulder_roll_joint"]] < -1.0

    # 2. Twist waist +35 deg left (SMPL +Y is up -> positive rotation around +Y = CCW/left!).
    twist = math.radians(35.0)
    pose, joints, r_w_cam = _synth_smpl_in_camera(
        {3: [0.0, twist / 3, 0.0], 6: [0.0, twist / 3, 0.0], 9: [0.0, twist / 3, 0.0]},
        world_yaw=-2.0,
        cam_tilt_down_deg=20.0,
    )
    hd = smpl_to_gmr_human_data(pose, joints, r_world_from_ros_cam=r_w_cam, level_pelvis=True)
    for _ in range(5):
        q_tw = retargeter.retarget(hd)
    assert q_tw[idx["waist_yaw_joint"]] == pytest.approx(twist, abs=0.12)

    # 3. Lean torso forward 20 deg (SMPL +X is left -> positive rotation around +X pitches chest down/forward!).
    lean = math.radians(20.0)
    pose, joints, r_w_cam = _synth_smpl_in_camera(
        {3: [lean / 3, 0.0, 0.0], 6: [lean / 3, 0.0, 0.0], 9: [lean / 3, 0.0, 0.0]},
        world_yaw=0.4,
        cam_tilt_down_deg=25.0,
    )
    hd = smpl_to_gmr_human_data(pose, joints, r_world_from_ros_cam=r_w_cam, level_pelvis=True)
    for _ in range(5):
        q_lean = retargeter.retarget(hd)
    assert q_lean[idx["waist_pitch_joint"]] == pytest.approx(lean, abs=0.12)

    # 4. Left elbow bent 90 deg forward from T-pose (SMPL +Y rotation moves +X arm toward +Z fwd?
    #    Wait: R_y(-pi/2) @ [+1,0,0] = [0, 0, +1] -> -pi/2 around +Y bends left forearm forward!).
    pose, joints, r_w_cam = _synth_smpl_in_camera(
        {18: [0.0, -math.pi / 2.0, 0.0], 19: [0.0, +math.pi / 2.0, 0.0]},
        world_yaw=0.0,
        cam_tilt_down_deg=0.0,
    )
    hd = smpl_to_gmr_human_data(pose, joints, r_world_from_ros_cam=r_w_cam, level_pelvis=True)
    for _ in range(6):
        q_el = retargeter.retarget(hd)
    # G1 elbow=0 is ~90 deg bent, elbow~1.5 is straight -> bent elbows must be well below 0.5 rad.
    assert q_el[idx["left_elbow_joint"]] < 0.45
    assert q_el[idx["right_elbow_joint"]] < 0.45

    # Always within policy limits.
    assert np.all(q_el >= DEFAULT_Q_MIN - 1e-6)
    assert np.all(q_el <= DEFAULT_Q_MAX + 1e-6)


def test_best_camera_selector_picks_front_facing_view_with_hysteresis():
    sel = BestCameraSelector(switch_margin=0.25, switch_hold_sec=0.5)
    # 3 cameras around workspace at (0, 0):
    # cam_north at (+3, 0) looking -X, cam_south at (-3, 0) looking +X, cam_east at (0, -3) looking +Y.
    cam_poses = {
        "cam_north": (np.array([3.0, 0.0, 2.0]), R.from_euler("z", math.pi).as_matrix()),
        "cam_south": (np.array([-3.0, 0.0, 2.0]), np.eye(3)),
        "cam_east": (np.array([0.0, -3.0, 2.0]), R.from_euler("z", math.pi / 2).as_matrix()),
    }
    cams = list(cam_poses.keys())
    human_pos = np.array([0.0, 0.0, 0.9])

    # Facing +X -> cam_north is directly in front of the human.
    assert sel.select(cams, 0.0, human_pos, 0.0, cam_poses) == "cam_north"
    sel.note_detection(0.0)

    # Turn 180 deg to face -X: must hold cam_north briefly (hysteresis) then switch to cam_south.
    assert sel.select(cams, 0.1, human_pos, math.pi, cam_poses) == "cam_north"
    sel.note_detection(0.2)
    assert sel.select(cams, 0.7, human_pos, math.pi, cam_poses) == "cam_south"


def test_sticky_person_selector_matches_target_pelvis():
    sel = StickyPersonSelector(min_confidence=0.35, max_pelvis_match_m=1.0)
    boxes = np.array([[100, 100, 200, 400, 0.95], [500, 100, 200, 400, 0.90]], dtype=np.float64)
    j3d = np.zeros((2, 24, 3), dtype=np.float64)
    j3d[0, :, 2] = 3000.0
    j3d[0, 0] = [-1000.0, 0.0, 3000.0]
    j3d[0, 9] = [-1000.0, -400.0, 3000.0]
    j3d[1, :, 2] = 3000.0
    j3d[1, 0] = [1000.0, 0.0, 3000.0]
    j3d[1, 9] = [1000.0, -400.0, 3000.0]

    # Target pelvis near person 1 (+1m, 0, 3m) must pick person 1 even though person 0 has higher conf.
    chosen = sel.select(boxes, j3d, "zed_center", target_pelvis_cv_m=np.array([0.95, 0.0, 3.05]))
    assert chosen == 1


def test_robot_exclusion_rejects_stretched_g1_but_keeps_close_cbf_human():
    # G1 actual pelvis at (0, 0, 2.0 m) in camera optical frame.
    robot_cv = np.array([0.0, 0.0, 2.0], dtype=np.float64)

    def _joints(pelvis_m):
        j = np.zeros((24, 3), dtype=np.float64)
        j[:, :] = np.asarray(pelvis_m, dtype=np.float64) * 1000.0
        j[9, 1] -= 400.0  # spine3 0.4 m up (-Y in OpenCV) so mm-vs-m detection triggers
        return j

    # 1. NLF detection of G1 itself: ~1.30x deeper along the same camera ray -> rejected.
    g1_det = _joints([0.02, -0.03, 2.60])
    assert is_robot_detection_cv(g1_det, robot_cv, ray_radius_m=0.32)

    # 2. Human standing close beside G1 (0.45 m away, testing CBF) -> kept.
    close_side_human = _joints([0.45, 0.0, 2.00])
    assert not is_robot_detection_cv(close_side_human, robot_cv, ray_radius_m=0.32)

    # 3. Human standing close in front of G1 (0.35 m closer along same ray) -> kept.
    close_front_human = _joints([0.0, 0.0, 1.65])
    assert not is_robot_detection_cv(close_front_human, robot_cv, ray_radius_m=0.32)

    # 4. When only G1 is in frame, StickyPersonSelector returns None (returns to home).
    sel = StickyPersonSelector(min_confidence=0.35)
    boxes_only_g1 = np.array([[400, 150, 180, 350, 0.98]], dtype=np.float64)
    assert sel.select(boxes_only_g1, np.stack([g1_det]), "zed_center", robot_pelvis_cv_m=robot_cv) is None

    # 5. When G1 (higher conf) and close human are both in frame, picks the human.
    boxes_both = np.array([[400, 150, 180, 350, 0.98], [520, 100, 200, 420, 0.85]], dtype=np.float64)
    chosen = sel.select(
        boxes_both,
        np.stack([g1_det, close_side_human]),
        "zed_center",
        robot_pelvis_cv_m=robot_cv,
    )
    assert chosen == 1


def test_best_camera_selector_avoids_robot_occluded_camera():
    sel = BestCameraSelector(switch_margin=0.25, switch_hold_sec=0.5)
    cam_poses = {
        "cam_north": (np.array([3.0, 0.0, 1.2]), R.from_euler("z", math.pi).as_matrix()),
        "cam_east": (np.array([0.0, -3.0, 1.2]), R.from_euler("z", math.pi / 2).as_matrix()),
    }
    human_pos = np.array([0.0, 0.0, 0.9])
    # Robot stands directly between cam_north and the human -> should prefer unobstructed cam_east.
    robot_pos = np.array([1.2, 0.0, 0.8])
    assert sel.select(["cam_north", "cam_east"], 0.0, human_pos, 0.0, cam_poses, robot_pos) == "cam_east"


def test_smoother_and_one_euro_obey_velocity_accel_and_limits():
    f = OneEuroJointFilter(len(CONTROLLED_JOINTS))
    q1 = f.update(DEFAULT_Q_HOME, 1.0 / 30.0)
    assert np.allclose(q1, DEFAULT_Q_HOME)

    sm = CriticallyDampedSmoother(14.0, 3.0, 18.0, DEFAULT_Q_HOME, DEFAULT_Q_MIN, DEFAULT_Q_MAX)
    tgt = DEFAULT_Q_HOME.copy()
    tgt[0] = 1.0
    tgt[3] = -5.0  # out of range -> must clamp to q_min[3]
    prev_v = sm.qd.copy()
    dt = 1.0 / 60.0
    for _ in range(120):
        q, v = sm.step(tgt, dt)
        assert np.all(q >= DEFAULT_Q_MIN - 1e-9)
        assert np.all(q <= DEFAULT_Q_MAX + 1e-9)
        assert np.all(np.abs(v) <= 3.0 + 1e-9)
        assert np.all(np.abs(v - prev_v) / dt <= 18.0 + 1e-5)
        prev_v = v
    assert sm.q[0] == pytest.approx(1.0, abs=5e-3)
    assert sm.q[3] == pytest.approx(DEFAULT_Q_MIN[3], abs=5e-3)
