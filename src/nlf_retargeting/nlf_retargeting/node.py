"""ROS 2 node: rectified ZED RGB -> NLF (+ smplfitter) -> GMR -> 60 Hz G1 targets."""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Dict, Optional, Tuple

import cv2
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
import tf2_ros

from .gmr_retargeter import (
    CONTROLLED_JOINTS,
    DEFAULT_Q_HOME,
    DEFAULT_Q_MAX,
    DEFAULT_Q_MIN,
    G1UpperBodyGMR,
)
from .nlf_runner import DEFAULT_MODEL_PATH, NlfRunner
from .smpl_to_gmr import (
    BestCameraSelector,
    R_ROS_FROM_CV,
    StickyPersonSelector,
    smpl_to_gmr_human_data,
)
from .smoother import CriticallyDampedSmoother, OneEuroJointFilter


@dataclass
class _CameraBuffer:
    jpeg_bytes: Optional[bytes] = None
    stamp_ns: int = 0
    recv_monotonic: float = 0.0
    frame_id: str = ""
    k_matrix: Optional[np.ndarray] = None


class NlfRetargetingNode(Node):
    """Subscribes to ZED rectified RGB + /human/pose + TF and publishes G1 targets."""

    def __init__(self) -> None:
        super().__init__("nlf_retargeting_node")

        self.camera_names = list(
            self.declare_parameter(
                "camera_names", ["zed_left", "zed_center", "zed_right", "zed"]
            ).value
        )
        self.joint_command_topic = str(
            self.declare_parameter("joint_command_topic", "/human/upper_body_targets").value
        )
        self.human_pose_topic = str(
            self.declare_parameter("human_pose_topic", "/human/pose").value
        )
        self.world_frame = str(self.declare_parameter("world_frame", "fusion_world").value)
        self.robot_pelvis_frame = str(
            self.declare_parameter("robot_pelvis_frame", "pelvis").value
        )
        self.robot_exclusion_radius_m = float(
            self.declare_parameter("robot_exclusion_radius_m", 0.32).value
        )
        self.robot_tf_timeout_sec = float(
            self.declare_parameter("robot_tf_timeout_sec", 1.0).value
        )

        self.model_path = str(self.declare_parameter("model_path", DEFAULT_MODEL_PATH).value)
        self.nlf_model_name = str(self.declare_parameter("nlf_model_name", "smpl").value)
        self.nlf_num_aug = int(self.declare_parameter("nlf_num_aug", 1).value)
        self.nlf_max_detections = int(self.declare_parameter("nlf_max_detections", 3).value)
        self.nlf_detector_threshold = float(
            self.declare_parameter("nlf_detector_threshold", 0.35).value
        )
        self.nlf_use_fp16 = bool(self.declare_parameter("nlf_use_fp16", False).value)
        self.max_image_width = int(self.declare_parameter("max_image_width", 960).value)

        self.actual_human_height = float(
            self.declare_parameter("actual_human_height", 1.72).value
        )
        self.gmr_solver = str(self.declare_parameter("gmr_solver", "daqp").value)
        self.gmr_damping = float(self.declare_parameter("gmr_damping", 0.5).value)
        self.gmr_max_iter = int(self.declare_parameter("gmr_max_iter", 8).value)
        self.level_pelvis = bool(self.declare_parameter("level_pelvis", True).value)

        self.publish_rate_hz = float(self.declare_parameter("publish_rate_hz", 60.0).value)
        self.stale_timeout_sec = float(self.declare_parameter("stale_timeout_sec", 1.0).value)
        self.image_stale_sec = float(self.declare_parameter("image_stale_sec", 0.5).value)
        self.pose_stale_sec = float(self.declare_parameter("pose_stale_sec", 0.6).value)

        self.joint_names = list(
            self.declare_parameter("joint_names", list(CONTROLLED_JOINTS)).value
        )
        self.q_home = np.asarray(
            self.declare_parameter("q_home", DEFAULT_Q_HOME.tolist()).value, dtype=np.float64
        )
        self.q_min = np.asarray(
            self.declare_parameter("q_min", DEFAULT_Q_MIN.tolist()).value, dtype=np.float64
        )
        self.q_max = np.asarray(
            self.declare_parameter("q_max", DEFAULT_Q_MAX.tolist()).value, dtype=np.float64
        )

        angle_min_cutoff = float(self.declare_parameter("angle_min_cutoff_hz", 2.0).value)
        angle_beta = float(self.declare_parameter("angle_beta", 0.35).value)
        angle_d_cutoff = float(self.declare_parameter("angle_d_cutoff_hz", 1.0).value)
        angle_max_rate_deg = float(self.declare_parameter("angle_max_rate_deg", 280.0).value)
        traj_omega = float(self.declare_parameter("trajectory_natural_freq_rad_s", 14.0).value)
        traj_max_vel = float(self.declare_parameter("trajectory_max_velocity_rad_s", 3.0).value)
        traj_max_acc = float(
            self.declare_parameter("trajectory_max_acceleration_rad_s2", 18.0).value
        )

        self._angle_filter = OneEuroJointFilter(
            num_joints=len(self.joint_names),
            min_cutoff_hz=angle_min_cutoff,
            beta=angle_beta,
            d_cutoff_hz=angle_d_cutoff,
            max_rate_deg=angle_max_rate_deg,
        )
        self._smoother = CriticallyDampedSmoother(
            natural_freq_rad_s=traj_omega,
            max_vel_rad_s=traj_max_vel,
            max_accel_rad_s2=traj_max_acc,
            q_init=self.q_home,
            q_min=self.q_min,
            q_max=self.q_max,
        )
        self._person_selector = StickyPersonSelector(
            min_confidence=self.nlf_detector_threshold
        )
        self._camera_selector = BestCameraSelector()

        self.get_logger().info(
            f"Loading NLF TorchScript model '{self.model_path}' and GMR (unitree_g1)..."
        )
        self._nlf = NlfRunner(
            model_path=self.model_path,
            model_name=self.nlf_model_name,
            num_aug=self.nlf_num_aug,
            max_detections=self.nlf_max_detections,
            detector_threshold=self.nlf_detector_threshold,
            use_fp16=self.nlf_use_fp16,
        )
        self._gmr = G1UpperBodyGMR(
            actual_human_height=self.actual_human_height,
            solver=self.gmr_solver,
            damping=self.gmr_damping,
            q_min=self.q_min,
            q_max=self.q_max,
            q_home=self.q_home,
            max_iter=self.gmr_max_iter,
        )
        self._nlf.warmup()
        self.get_logger().info("NLF + GMR warmup complete.")

        # Shared state guarded by locks (callbacks <-> GPU inference thread <-> 60 Hz timer).
        self._input_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._cameras: Dict[str, _CameraBuffer] = {
            name: _CameraBuffer() for name in self.camera_names
        }
        self._human_pos_world: Optional[np.ndarray] = None
        self._human_yaw_world: Optional[float] = None
        self._human_pose_t: float = 0.0
        self._tf_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        self._target_lock = threading.Lock()
        self._latest_q_des: Optional[np.ndarray] = None
        self._latest_stamp_ns: int = 0
        self._latest_result_t: float = 0.0
        self._joints_at_home: bool = True
        self._last_timer_t: Optional[float] = None
        self._last_filter_t: Optional[float] = None

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        info_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._joint_pub = self.create_publisher(JointState, self.joint_command_topic, sensor_qos)
        self._subs = []
        for cam in self.camera_names:
            img_topic = f"/{cam}/zed_node/rgb/color/rect/image/compressed"
            info_topic = f"/{cam}/zed_node/rgb/color/rect/camera_info"
            self._subs.append(
                self.create_subscription(
                    CompressedImage,
                    img_topic,
                    lambda msg, c=cam: self._on_image(c, msg),
                    sensor_qos,
                )
            )
            self._subs.append(
                self.create_subscription(
                    CameraInfo,
                    info_topic,
                    lambda msg, c=cam: self._on_camera_info(c, msg),
                    info_qos,
                )
            )

        if self.human_pose_topic:
            self._subs.append(
                self.create_subscription(
                    PoseStamped, self.human_pose_topic, self._on_human_pose, sensor_qos
                )
            )

        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._inference_loop, daemon=True)
        self._worker.start()

        period = 1.0 / max(self.publish_rate_hz, 1.0)
        self._timer = self.create_timer(period, self._on_timer)

        self.get_logger().info(
            f"nlf_retargeting_node ready: cameras={self.camera_names} -> "
            f"{self.joint_command_topic} @ {self.publish_rate_hz:.1f} Hz"
        )

    def _on_image(self, cam: str, msg: CompressedImage) -> None:
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        with self._input_lock:
            buf = self._cameras[cam]
            buf.jpeg_bytes = bytes(msg.data)
            buf.stamp_ns = stamp_ns
            buf.recv_monotonic = time.monotonic()
            buf.frame_id = msg.header.frame_id or f"{cam}_left_camera_frame"
        self._frame_event.set()

    def _on_camera_info(self, cam: str, msg: CameraInfo) -> None:
        k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        if k[0, 0] <= 0.0 or k[1, 1] <= 0.0:
            return
        with self._input_lock:
            self._cameras[cam].k_matrix = k

    def _on_human_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._input_lock:
            self._human_pos_world = np.array([p.x, p.y, p.z], dtype=np.float64)
            self._human_yaw_world = yaw
            self._human_pose_t = time.monotonic()

    def _lookup_camera_tfs(self, active_cameras: list[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        for cam in active_cameras:
            if cam in self._tf_cache:
                continue
            frame_id = self._cameras[cam].frame_id or f"{cam}_left_camera_frame"
            try:
                tf = self._tf_buffer.lookup_transform(
                    self.world_frame, frame_id, rclpy.time.Time()
                )
                t = tf.transform.translation
                q = tf.transform.rotation
                pos = np.array([t.x, t.y, t.z], dtype=np.float64)
                rot = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                self._tf_cache[cam] = (pos, rot)
            except Exception:
                continue
        return self._tf_cache

    def _lookup_robot_pelvis_world(self) -> Optional[np.ndarray]:
        if not self.robot_pelvis_frame or self.robot_exclusion_radius_m <= 0.0:
            return None
        try:
            tf = self._tf_buffer.lookup_transform(
                self.world_frame, self.robot_pelvis_frame, rclpy.time.Time()
            )
        except Exception:
            return None
        stamp = tf.header.stamp
        is_static = stamp.sec == 0 and stamp.nanosec == 0
        if not is_static and self.robot_tf_timeout_sec > 0.0:
            tf_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
            age_sec = (self.get_clock().now().nanoseconds - tf_ns) * 1e-9
            if not math.isfinite(age_sec) or age_sec > self.robot_tf_timeout_sec or age_sec < -0.5:
                return None
        t = tf.transform.translation
        pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        return pos if np.all(np.isfinite(pos)) else None

    def _inference_loop(self) -> None:
        last_log_t = time.monotonic()
        frames_done = 0
        nlf_ms_acc = 0.0
        gmr_ms_acc = 0.0
        last_processed: Dict[str, int] = {}

        while not self._stop_event.is_set():
            self._frame_event.wait(timeout=0.05)
            self._frame_event.clear()
            if self._stop_event.is_set():
                break

            now = time.monotonic()
            with self._input_lock:
                active = [
                    c
                    for c, b in self._cameras.items()
                    if b.jpeg_bytes is not None and (now - b.recv_monotonic) <= self.image_stale_sec
                ]
                human_pos = (
                    self._human_pos_world.copy()
                    if self._human_pos_world is not None
                    and (now - self._human_pose_t) <= self.pose_stale_sec
                    else None
                )
                human_yaw = self._human_yaw_world if human_pos is not None else None

            if not active:
                continue

            cam_tfs = self._lookup_camera_tfs(active)
            robot_pos_world = self._lookup_robot_pelvis_world()
            cam = self._camera_selector.select(
                active_cameras=active,
                now_sec=now,
                human_pos_world=human_pos,
                human_yaw_world=human_yaw,
                camera_poses_world=cam_tfs,
                robot_pos_world=robot_pos_world,
            )
            if cam is None:
                continue

            with self._input_lock:
                buf = self._cameras[cam]
                jpeg = buf.jpeg_bytes
                stamp_ns = buf.stamp_ns
                k_mat = None if buf.k_matrix is None else buf.k_matrix.copy()

            if jpeg is None or last_processed.get(cam) == stamp_ns:
                continue
            last_processed[cam] = stamp_ns

            bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h_orig, w_orig = bgr.shape[:2]
            if self.max_image_width > 0 and w_orig > self.max_image_width:
                scale = self.max_image_width / float(w_orig)
                new_w = self.max_image_width
                new_h = max(1, int(round(h_orig * scale)))
                bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                if k_mat is not None:
                    k_mat[0, :] *= scale
                    k_mat[1, :] *= scale
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            t0 = time.monotonic()
            det = self._nlf.infer(rgb, intrinsic_matrix=k_mat)
            t1 = time.monotonic()

            # Transform /human/pose and robot pelvis into active camera optical frame.
            target_pelvis_cv = None
            robot_pelvis_cv = None
            r_world_from_ros_cam = None
            if cam in cam_tfs:
                cam_pos_w, r_world_from_ros_cam = cam_tfs[cam]
                if human_pos is not None:
                    p_ros = r_world_from_ros_cam.T @ (human_pos - cam_pos_w)
                    target_pelvis_cv = R_ROS_FROM_CV.T @ p_ros
                if robot_pos_world is not None:
                    r_ros = r_world_from_ros_cam.T @ (robot_pos_world - cam_pos_w)
                    robot_pelvis_cv = R_ROS_FROM_CV.T @ r_ros

            person_idx = self._person_selector.select(
                boxes=det.boxes,
                joints3d_cv=det.joints3d,
                camera_name=cam,
                target_pelvis_cv_m=target_pelvis_cv,
                robot_pelvis_cv_m=robot_pelvis_cv,
                robot_exclusion_radius_m=self.robot_exclusion_radius_m,
            )
            if person_idx is None:
                continue

            self._camera_selector.note_detection(t1)
            human_data = smpl_to_gmr_human_data(
                pose_axis_angle=det.poses[person_idx],
                joints3d_cv=det.joints3d[person_idx],
                r_world_from_ros_cam=r_world_from_ros_cam,
                level_pelvis=self.level_pelvis,
            )

            q_gmr = self._gmr.retarget(human_data)
            t2 = time.monotonic()

            with self._target_lock:
                if self._joints_at_home:
                    self._angle_filter.reset(self.q_home)
                    self._last_filter_t = None
                dt_f = (
                    (t2 - self._last_filter_t)
                    if self._last_filter_t is not None
                    else (1.0 / 30.0)
                )
                self._last_filter_t = t2
                q_filt = np.clip(self._angle_filter.update(q_gmr, dt_f), self.q_min, self.q_max)
                self._latest_q_des = q_filt
                self._latest_stamp_ns = stamp_ns
                self._latest_result_t = t2
                self._joints_at_home = False

            frames_done += 1
            nlf_ms_acc += (t1 - t0) * 1e3
            gmr_ms_acc += (t2 - t1) * 1e3
            if (t2 - last_log_t) >= 3.0 and frames_done > 0:
                fps = frames_done / (t2 - last_log_t)
                self.get_logger().info(
                    f"[NLF+GMR] cam={cam} active={active} fps={fps:.1f} "
                    f"nlf={nlf_ms_acc/frames_done:.1f}ms gmr={gmr_ms_acc/frames_done:.1f}ms "
                    f"det={len(det.boxes)} tf={'yes' if r_world_from_ros_cam is not None else 'no'}"
                )
                last_log_t = t2
                frames_done = 0
                nlf_ms_acc = 0.0
                gmr_ms_acc = 0.0

    def _on_timer(self) -> None:
        now = time.monotonic()
        dt = (
            (now - self._last_timer_t)
            if self._last_timer_t is not None
            else (1.0 / max(self.publish_rate_hz, 1.0))
        )
        self._last_timer_t = now

        with self._target_lock:
            stale = (
                self._latest_q_des is None
                or (now - self._latest_result_t) > self.stale_timeout_sec
            )
            if stale:
                if not self._joints_at_home:
                    q_pos, q_vel = self._smoother.step(self.q_home, dt)
                    if self._smoother.settled_at(self.q_home):
                        self._smoother.snap(self.q_home)
                        self._joints_at_home = True
                        self._gmr.reset()
                        q_pos = self._smoother.q.copy()
                        q_vel = self._smoother.qd.copy()
                else:
                    q_pos = self._smoother.q.copy()
                    q_vel = self._smoother.qd.copy()
                stamp = self.get_clock().now().to_msg()
            else:
                q_pos, q_vel = self._smoother.step(self._latest_q_des, dt)
                stamp = self.get_clock().now().to_msg()
                if self._latest_stamp_ns > 0:
                    stamp.sec = int(self._latest_stamp_ns // 1_000_000_000)
                    stamp.nanosec = int(self._latest_stamp_ns % 1_000_000_000)

        msg = JointState()
        msg.header.stamp = stamp
        msg.name = self.joint_names
        msg.position = q_pos.tolist()
        msg.velocity = q_vel.tolist()
        self._joint_pub.publish(msg)

    def destroy_node(self) -> bool:
        self._stop_event.set()
        self._frame_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NlfRetargetingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
