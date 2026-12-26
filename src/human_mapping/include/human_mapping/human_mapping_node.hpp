#pragma once

#include "human_mapping/geometry.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <g1_cbf_msg/msg/capsule.hpp>
#include <g1_cbf_msg/msg/capsule_array.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <zed_msgs/msg/object.hpp>
#include <zed_msgs/msg/objects_stamped.hpp>

namespace human_mapping {

using Time = builtin_interfaces::msg::Time;
using Capsule = g1_cbf_msg::msg::Capsule;
using CapsuleArray = g1_cbf_msg::msg::CapsuleArray;
using JointState = sensor_msgs::msg::JointState;
using PoseArray = geometry_msgs::msg::PoseArray;
using PoseStamped = geometry_msgs::msg::PoseStamped;
using Object = zed_msgs::msg::Object;
using ObjectsStamped = zed_msgs::msg::ObjectsStamped;

inline constexpr std::size_t kNumJoints = 17;
inline constexpr std::size_t kNumBody38Points = 38;
inline constexpr double kPi = 3.14159265358979323846;

inline constexpr int kPelvis = 0;
inline constexpr int kSpine1 = 1;
inline constexpr int kSpine2 = 2;
inline constexpr int kSpine3 = 3;
inline constexpr int kNeck = 4;
inline constexpr int kLeftClavicle = 10;
inline constexpr int kRightClavicle = 11;
inline constexpr int kLeftShoulder = 12;
inline constexpr int kRightShoulder = 13;
inline constexpr int kLeftElbow = 14;
inline constexpr int kRightElbow = 15;
inline constexpr int kLeftWrist = 16;
inline constexpr int kRightWrist = 17;
inline constexpr int kLeftHip = 18;
inline constexpr int kRightHip = 19;
inline constexpr int kLeftKnee = 20;
inline constexpr int kRightKnee = 21;
inline constexpr int kLeftAnkle = 22;
inline constexpr int kRightAnkle = 23;
inline constexpr int kLeftHandThumb4 = 30;
inline constexpr int kRightHandThumb4 = 31;
inline constexpr int kLeftHandIndex1 = 32;
inline constexpr int kRightHandIndex1 = 33;
inline constexpr int kLeftHandMiddle4 = 34;
inline constexpr int kRightHandMiddle4 = 35;
inline constexpr int kLeftHandPinky1 = 36;
inline constexpr int kRightHandPinky1 = 37;

enum class JointIndex : std::size_t {
  WaistYaw = 0,
  WaistRoll,
  WaistPitch,
  LeftShoulderPitch,
  LeftShoulderRoll,
  LeftShoulderYaw,
  LeftElbow,
  LeftWristRoll,
  LeftWristPitch,
  LeftWristYaw,
  RightShoulderPitch,
  RightShoulderRoll,
  RightShoulderYaw,
  RightElbow,
  RightWristRoll,
  RightWristPitch,
  RightWristYaw,
};

inline constexpr std::size_t jointIndex(JointIndex index) {
  return static_cast<std::size_t>(index);
}

using BodyPoints = std::array<std::optional<Vec3>, kNumBody38Points>;

struct Quat {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 1.0;
};

// ZED body-fitted skeleton orientations (global pelvis root + parent-relative
// joint quaternions and rest-frame local translations) in canonical BODY_38
// indices. Empty when using BODY_18 or when body fitting is off.
struct BodyOrientations {
  std::optional<Quat> global_root;
  std::array<std::optional<Quat>, kNumBody38Points> local{};
  std::array<std::optional<Vec3>, kNumBody38Points> local_pos{};

  bool hasAny() const;
};

enum class SkeletonBodyFormat {
  Body18,
  Body34,
  Body38,
  Unsupported,
};

SkeletonBodyFormat decodeBodyFormat(int body_format);

std::size_t bodyFormatKeypointCount(SkeletonBodyFormat body_format);

bool bodyFormatSupportsCapsules(int body_format);

bool bodyFormatSupportsJointAngles(int body_format);

BodyPoints canonicalBodyPoints(const Object &obj);

BodyOrientations canonicalBodyOrientations(const PoseArray &poses_msg,
                                           std::size_t body_index,
                                           std::size_t body_count,
                                           int body_format);

// Geodesic SLERP low-pass filter on fitted ZED joint orientations.
class OrientationFilter {
public:
  explicit OrientationFilter(double time_constant_sec = 0.035);

  BodyOrientations update(const BodyOrientations &raw, int64_t observation_ns);

  void reset();

private:
  double time_constant_sec_;
  std::optional<int64_t> last_update_ns_;
  std::optional<Quat> root_;
  std::array<std::optional<Quat>, kNumBody38Points> local_{};
};

enum class BodyTrackingQuality {
  Measured,
  Predicted,
  Invalid,
};

BodyTrackingQuality bodyTrackingQuality(const Object &obj);

struct BodyCandidate {
  int label_id = -1;
  double confidence = 0.0;
};

// Chooses which tracked body to follow and keeps following it. The held
// label_id is replaced at once when it is missing from a message, and
// otherwise only after one other body has had at least switch_margin more
// confidence for switch_frames messages in a row. Bodies without a tracking id
// (label_id < 0) cannot be recognised in the next message, so they are never
// held.
class StickyBodySelector {
public:
  StickyBodySelector(double switch_margin, int switch_frames);

  // Index into candidates of the body to use, or -1 when there is none.
  int select(const std::vector<BodyCandidate> &candidates);

  void reset();

  const std::optional<int> &currentId() const;

private:
  void clearChallenger();

  double switch_margin_;
  int switch_frames_;
  std::optional<int> current_id_;
  std::optional<int> challenger_id_;
  int challenger_frames_ = 0;
};

struct JointAngles {
  std::array<double, kNumJoints> values{};
  std::array<bool, kNumJoints> valid{};
};

bool isCircularJoint(std::size_t index);

double wrapAngle(double angle);

// Exact G1 upper-arm and forearm unit vectors in torso_link (+X fwd, +Y left, +Z up).
std::pair<Vec3, Vec3> g1ArmUnitVectors(bool is_left, double shoulder_pitch,
                                       double shoulder_roll,
                                       double shoulder_yaw, double elbow);

// Direct G1 upper-body retargeting:
// - When ZED fitted orientations are available (BODY_38 / BODY_34), uses the
//   fitted spine chain for the waist and full SO(3) + bone-direction LM IK for
//   each 4-DoF arm (singularity-free even on straight arms).
// - Automatically falls back to keypoint-only IK for BODY_18 / simulated
//   skeletons or if orientations disagree with world keypoints.
JointAngles estimateJointAngles(
    const BodyPoints &points,
    const std::array<double, kNumJoints> *q_seed = nullptr,
    const BodyOrientations *orientations = nullptr);

// Yaw of the pelvis in the frame's horizontal plane from ZED's fitted
// global_root_orientation (using local_pos / keypoints to verify rest basis).
std::optional<double> estimateHeadingYawFromOrientations(
    const BodyOrientations &orientations,
    const BodyPoints *world_points = nullptr);

// Yaw of the direction the body faces about the frame's +z axis, from the hip
// line, or from the shoulder line when a hip is missing. Empty when neither
// pair is present or the line is too short in the horizontal plane to give a
// direction.
std::optional<double> estimateHeadingYaw(const BodyPoints &points);

// estimateHeadingYaw for one body over time. The shoulder line turns with the
// waist, so while it stands in for a missing hip the last measured twist
// between the two lines is taken off it and the heading stays the hips'.
class HeadingEstimator {
public:
  std::optional<double> update(const BodyPoints &points);

  void reset();

private:
  std::optional<double> twist_;
};

// Wrap-aware EMA of a heading. A sample more than max_step from the filtered
// value is not a turn between two messages: it is left out, and update returns
// nothing, until confirm_frames samples in a row agree with each other. The
// filter then restarts at the new heading, so the step is not smoothed.
class HeadingFilter {
public:
  explicit HeadingFilter(double alpha, double max_step = kPi,
                         int confirm_frames = 1);

  std::optional<double> update(double yaw);

  void reset();

  const std::optional<double> &value() const;

private:
  void clearPending();

  double alpha_;
  double max_step_;
  int confirm_frames_;
  std::optional<double> value_;
  std::optional<double> pending_;
  int pending_frames_ = 0;
};

class TimeAwarePointFilter {
public:
  TimeAwarePointFilter(double time_constant_sec, double max_speed_mps,
                       double max_step_m);

  Vec3 update(const Vec3 &measurement, double dt_sec);

  void reset();

  const std::optional<Vec3> &value() const;

private:
  double time_constant_sec_;
  double max_speed_mps_;
  double max_step_m_;
  std::optional<Vec3> value_;
};

class RootRelativeBodyFilter {
public:
  RootRelativeBodyFilter(double root_position_time_constant_sec,
                         double root_velocity_time_constant_sec,
                         double relative_position_time_constant_sec,
                         double root_max_speed_mps,
                         double relative_max_speed_mps, double root_max_step_m,
                         double relative_max_step_m,
                         double velocity_decay_time_constant_sec,
                         double missing_point_hold_sec,
                         double prediction_timeout_sec,
                         double root_jump_distance_m = 0.5,
                         int root_jump_confirm_frames = 5);

  // A measured root more than root_jump_distance_m from the filtered one is
  // treated as an unmeasured message until root_jump_confirm_frames of them
  // have come in a row. The filter then restarts at the new place, because a
  // body that far away is a different one or a new track, not a movement.
  BodyPoints update(const BodyPoints &raw_points,
                    BodyTrackingQuality tracking_quality,
                    int64_t observation_ns);

  void reset();

  // Whether the last update restarted the filter at a new root position.
  bool jumped() const;

private:
  Vec3 updateMeasuredRoot(const Vec3 &measurement, double dt_sec,
                          int64_t observation_ns);

  Vec3 predictRoot(double dt_sec, int64_t observation_ns);

  bool predictionActive(int64_t observation_ns) const;

  double root_position_time_constant_sec_;
  double root_velocity_time_constant_sec_;
  double root_max_speed_mps_;
  double root_max_step_m_;
  double velocity_decay_time_constant_sec_;
  double missing_point_hold_sec_;
  double prediction_timeout_sec_;
  double root_jump_distance_m_;
  int root_jump_confirm_frames_;
  int root_jump_frames_ = 0;
  bool jumped_ = false;
  std::optional<Vec3> root_;
  Vec3 root_velocity_{};
  std::optional<int64_t> last_update_ns_;
  std::optional<int64_t> last_measured_root_ns_;
  std::vector<TimeAwarePointFilter> relative_filters_;
  std::array<std::optional<int64_t>, kNumBody38Points>
      last_relative_observation_ns_{};
};

bool shouldResetPointFilters(
    const std::optional<int> &previous_body_id,
    const std::optional<int64_t> &previous_observation_ns, int current_body_id,
    int64_t current_observation_ns, double reset_gap_sec);

class AngleFilter {
public:
  // dt-aware One-Euro adaptive low-pass filter + per-joint rate limiter.
  AngleFilter(double min_cutoff_hz, double beta, double max_rate_deg,
              double d_cutoff_hz = 1.0);

  JointAngles update(const JointAngles &angles, double dt);

  void reset();

  // Makes value the joint's last output, so the next one is smoothed and
  // rate-limited from there.
  void seed(std::size_t index, double value);

private:
  double min_cutoff_hz_;
  double beta_;
  double d_cutoff_hz_;
  double max_rate_;
  std::array<double, kNumJoints> filtered_;
  std::array<double, kNumJoints> dx_filtered_;
  std::array<double, kNumJoints> prev_;
  std::array<bool, kNumJoints> has_filtered_;
  std::array<bool, kNumJoints> has_prev_;
  // Exact 80% MJLab G1 upper-body target limits (matches CONTROLLED_JOINT_TARGET_LIMITS).
  const std::array<std::pair<double, double>, kNumJoints> limits_ = {
      std::pair<double, double>{-2.094, 2.094},
      std::pair<double, double>{-0.416, 0.416},
      std::pair<double, double>{-0.416, 0.416},
      std::pair<double, double>{-2.471, 2.136},
      std::pair<double, double>{-1.271, 1.801},
      std::pair<double, double>{-2.094, 2.094},
      std::pair<double, double>{-0.838, 1.676},
      std::pair<double, double>{-1.578, 1.578},
      std::pair<double, double>{-1.292, 1.292},
      std::pair<double, double>{-1.292, 1.292},
      std::pair<double, double>{-2.471, 2.136},
      std::pair<double, double>{-1.801, 1.271},
      std::pair<double, double>{-2.094, 2.094},
      std::pair<double, double>{-0.838, 1.676},
      std::pair<double, double>{-1.578, 1.578},
      std::pair<double, double>{-1.292, 1.292},
      std::pair<double, double>{-1.292, 1.292}};
};

struct CapsuleData {
  std::string name;
  Vec3 a;
  Vec3 b;
  double radius = 0.0;
};

struct BodyCapsuleConfig {
  double radius_scale = 1.5;
  double torso_radius = 0.10;
  double shoulder_radius = 0.05;
  double arm_radius = 0.05;
  double thigh_radius = 0.065;
  double shin_radius = 0.065;
};

std::vector<CapsuleData> buildBodyCapsules(const BodyPoints &points,
                                           const BodyCapsuleConfig &config);

bool hasUsableObservation(const JointAngles &angles,
                          const std::vector<CapsuleData> &capsules);

class CapsuleAnatomyFilter {
public:
  explicit CapsuleAnatomyFilter(double max_length_change_fraction = 0.5,
                                double missing_hold_sec = 0.25);

  std::vector<CapsuleData>
  update(const std::vector<CapsuleData> &candidates,
         const std::optional<Vec3> &body_root = std::nullopt,
         std::optional<int64_t> observation_ns = std::nullopt);

  void reset();

private:
  bool plausible(const CapsuleData &candidate) const;

  double max_length_change_fraction_;
  double missing_hold_sec_;
  std::unordered_map<std::string, CapsuleData> previous_;
  std::unordered_map<std::string, int64_t> last_accepted_ns_;
  std::optional<Vec3> previous_body_root_;
};

struct HumanPose {
  Vec3 position;
  double yaw = 0.0;
};

// Critically-damped (zeta = 1.0) 2nd-order joint trajectory tracker run at the
// publish rate (60 Hz) so 30 Hz ZED updates and home-pose transitions become
// C1-continuous positions and velocities with bounded velocity & acceleration.
class TrajectorySmoother {
public:
  TrajectorySmoother(double natural_freq_rad_s, double max_velocity_rad_s,
                     double max_acceleration_rad_s2,
                     const std::array<double, kNumJoints> &q_init,
                     const std::array<double, kNumJoints> &q_min,
                     const std::array<double, kNumJoints> &q_max);

  void step(const std::array<double, kNumJoints> &target, double dt_sec);

  void snap(const std::array<double, kNumJoints> &q);

  bool settledAt(const std::array<double, kNumJoints> &target,
                 double pos_tol = 5e-4, double vel_tol = 5e-3) const;

  const std::array<double, kNumJoints> &positions() const { return q_; }

  const std::array<double, kNumJoints> &velocities() const { return qd_; }

private:
  double omega_n_;
  double max_vel_;
  double max_accel_;
  std::array<double, kNumJoints> q_{};
  std::array<double, kNumJoints> qd_{};
  std::array<double, kNumJoints> q_min_{};
  std::array<double, kNumJoints> q_max_{};
};

// Joint targets and pose of the selected body.
struct MappingResult {
  Time stamp;
  std::string frame_id;
  std::array<double, kNumJoints> q_des{};
  std::optional<HumanPose> pose;
};

// Colliders of every body in the last skeleton message.
struct ColliderResult {
  Time stamp;
  std::string frame_id;
  std::vector<CapsuleData> capsules;
};

// Settings of the point and capsule filters, of which every body has its own.
struct BodyFilterConfig {
  double root_position_time_constant_sec = 0.12;
  double root_velocity_time_constant_sec = 0.30;
  double relative_position_time_constant_sec = 0.10;
  double root_max_speed_mps = 3.0;
  double relative_max_speed_mps = 6.0;
  double root_max_step_m = 0.25;
  double relative_max_step_m = 0.25;
  double root_velocity_decay_time_constant_sec = 0.35;
  double missing_point_hold_sec = 0.25;
  double point_prediction_timeout_sec = 0.50;
  double root_jump_distance_m = 0.5;
  int jump_confirm_frames = 5;
  double capsule_max_length_change_fraction = 0.5;
  double capsule_missing_hold_sec = 0.25;
};

// A body in the skeleton messages that is not the selected one. Only its
// colliders are published.
struct BodyTrack {
  std::unique_ptr<RootRelativeBodyFilter> point_filter;
  std::unique_ptr<CapsuleAnatomyFilter> capsule_filter;
  // Its capsules from the last message it was in, published for
  // capsule_missing_hold_sec while it is missing from the messages.
  std::vector<CapsuleData> capsules;
  int64_t last_seen_ns = 0;
};

class HumanMappingNode : public rclcpp::Node {
public:
  explicit HumanMappingNode(
      const rclcpp::NodeOptions &options = rclcpp::NodeOptions());

private:
  void skeletonCallback(const ObjectsStamped::SharedPtr msg);

  void posesCallback(const PoseArray::SharedPtr msg);

  // The bodies of a message that can be tracked at all.
  std::vector<const Object *> eligibleBodies(const ObjectsStamped &msg);

  // The body whose joint targets and pose are published.
  const Object *selectBody(const std::vector<const Object *> &eligible);

  // Joint targets and pose of the selected body. Returns its capsules, or
  // none when this message gives nothing usable for it.
  std::vector<CapsuleData> updateSelectedBody(const Object &obj,
                                              std::size_t object_index,
                                              const ObjectsStamped &msg,
                                              int64_t observation_ns,
                                              int64_t now_ns);

  BodyOrientations lookupSelectedOrientations(const ObjectsStamped &msg,
                                              std::size_t object_index,
                                              int body_format,
                                              int64_t now_ns) const;

  // Appends the capsules of every other body, those held for a body that is
  // missing from this message included.
  void appendOtherBodies(const std::vector<const Object *> &eligible,
                         const Object *selected, int64_t observation_ns,
                         std::vector<CapsuleData> &capsules);

  void updateTrack(BodyTrack &track, const Object &obj, int64_t observation_ns,
                   const std::string &name_prefix);

  // Hands the capsules of the body that was selected until now to the other
  // bodies, so they are held like those of any body that goes missing.
  void keepAsOtherBody(int body_id);

  std::unique_ptr<RootRelativeBodyFilter> makePointFilter() const;

  std::unique_ptr<CapsuleAnatomyFilter> makeCapsuleFilter() const;

  BodyTrack makeBodyTrack() const;

  void warnRejectedBodyFormat(int body_format);

  BodyPoints filteredPoints(const Object &obj, int64_t observation_ns);

  void preparePointFilters(int body_id, int64_t observation_ns);

  void resetBodyFilters();

  std::optional<HumanPose> estimatePose(const BodyPoints &points,
                                        const BodyOrientations *orientations,
                                        int64_t observation_ns);

  void restartAnglesFromHome();

  double angleDt(int64_t now_ns);

  std::array<double, kNumJoints> jointTargets(const JointAngles &angles);

  std::vector<CapsuleData> buildCapsules(const BodyPoints &points);

  void timerCallback();

  bool isStale(const std::optional<int64_t> &result_time_ns,
               int64_t now_ns) const;

  void publishJointCommand(const Time &stamp,
                           const std::array<double, kNumJoints> &q_des,
                           const std::array<double, kNumJoints> &qd_des);

  void publishJointCommand(const rclcpp::Time &stamp,
                           const std::array<double, kNumJoints> &q_des,
                           const std::array<double, kNumJoints> &qd_des);

  void publishColliders(const Time &stamp, const std::string &frame_id,
                        const std::vector<CapsuleData> &capsules);

  void publishColliders(const rclcpp::Time &stamp, const std::string &frame_id,
                        const std::vector<CapsuleData> &capsules);

  void publishPose(const Time &stamp, const std::string &frame_id,
                   const HumanPose &pose);

  Time toMsg(const rclcpp::Time &stamp) const;

  std::string input_skeleton_topic_;

  std::string input_poses_topic_;

  std::string joint_command_topic_;

  std::string collider_topic_;

  std::string pose_topic_;

  std::string fallback_frame_id_;

  double publish_rate_hz_ = 30.0;

  double stale_timeout_sec_ = 0.5;

  double min_confidence_ = 70.0;

  bool require_body_38_ = false;

  double point_filter_reset_gap_sec_ = 0.5;

  std::array<double, kNumJoints> last_target_{};

  std::array<bool, kNumJoints> has_last_target_{};

  std::array<double, kNumJoints> ik_seed_{};
  bool has_ik_seed_ = false;

  std::optional<int64_t> last_angle_time_ns_;

  std::vector<std::string> joint_names_;

  std::array<double, kNumJoints> q_home_{};

  std::array<double, kNumJoints> signs_{};

  std::array<double, kNumJoints> gains_{};

  std::array<double, kNumJoints> bias_{};

  std::array<double, kNumJoints> q_min_{};

  std::array<double, kNumJoints> q_max_{};

  double human_radius_scale_ = 1.5;

  double torso_radius_ = 0.10;

  double shoulder_radius_ = 0.05;

  double arm_radius_ = 0.05;

  double thigh_radius_ = 0.065;

  double shin_radius_ = 0.065;

  BodyFilterConfig filter_config_;

  // Filters of the selected body.
  std::unique_ptr<RootRelativeBodyFilter> point_filter_;

  std::unique_ptr<CapsuleAnatomyFilter> capsule_filter_;

  // Capsules of the selected body from its last usable observation.
  std::vector<CapsuleData> selected_capsules_;

  int64_t selected_capsules_ns_ = 0;

  // The other bodies, by label_id.
  std::unordered_map<int, BodyTrack> other_bodies_;

  std::optional<int> filtered_body_id_;

  // Stamp of the last usable observation, or of the first message since the
  // filters were reset while there has been none.
  std::optional<int64_t> last_usable_observation_ns_;

  std::optional<int64_t> last_heading_observation_ns_;

  // The joint topic last carried q_home, not a mapped pose.
  bool joints_at_home_ = true;

  std::unique_ptr<AngleFilter> angle_filter_;

  std::unique_ptr<OrientationFilter> orientation_filter_;

  std::unique_ptr<TrajectorySmoother> trajectory_smoother_;

  std::optional<int64_t> last_timer_ns_;

  std::optional<PoseArray> latest_poses_;

  std::optional<int64_t> latest_poses_recv_ns_;

  double orientation_match_timeout_sec_ = 0.2;

  std::unique_ptr<StickyBodySelector> body_selector_;

  HeadingEstimator heading_estimator_;

  std::unique_ptr<HeadingFilter> heading_filter_;

  std::optional<MappingResult> latest_result_;

  std::optional<int64_t> latest_result_time_ns_;

  std::optional<ColliderResult> latest_colliders_;

  std::optional<int64_t> latest_colliders_time_ns_;

  int64_t last_body_format_warn_ns_ = 0;

  rclcpp::Publisher<JointState>::SharedPtr joint_pub_;

  rclcpp::Publisher<CapsuleArray>::SharedPtr collider_pub_;

  rclcpp::Publisher<PoseStamped>::SharedPtr pose_pub_;

  rclcpp::Subscription<ObjectsStamped>::SharedPtr skeleton_sub_;

  rclcpp::Subscription<PoseArray>::SharedPtr poses_sub_;

  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace human_mapping
