#include "zed_launcher/zed_body_fusion_node.hpp"

#include "zed_launcher/body_format_utils.hpp"
#include "zed_launcher/body_tracking_utils.hpp"
#include "zed_launcher/camera_body_consensus.hpp"
#include "zed_launcher/skeleton_draw_utils.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>

namespace zed_launcher {
namespace {
constexpr auto kRosCoordinateSystem =
    sl::COORDINATE_SYSTEM::RIGHT_HANDED_Z_UP_X_FWD;
constexpr auto kRosUnits = sl::UNIT::METER;

std::string upper(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

std::string lower(std::string value) {
  std::transform(
      value.begin(), value.end(), value.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

sl::BODY_TRACKING_MODEL parseBodyModel(const std::string &value) {
  const auto normalized = upper(value);
  if (normalized == "HUMAN_BODY_FAST") {
    return sl::BODY_TRACKING_MODEL::HUMAN_BODY_FAST;
  }
  if (normalized == "HUMAN_BODY_MEDIUM") {
    return sl::BODY_TRACKING_MODEL::HUMAN_BODY_MEDIUM;
  }
  if (normalized == "HUMAN_BODY_ACCURATE") {
    return sl::BODY_TRACKING_MODEL::HUMAN_BODY_ACCURATE;
  }
  throw std::invalid_argument("Unsupported body_model: " + value);
}

sl::BODY_FORMAT parseBodyFormat(const std::string &value) {
  const auto normalized = upper(value);
  if (normalized == "BODY_18") {
    return sl::BODY_FORMAT::BODY_18;
  }
  if (normalized == "BODY_34") {
    return sl::BODY_FORMAT::BODY_34;
  }
  if (normalized == "BODY_38") {
    return sl::BODY_FORMAT::BODY_38;
  }
  throw std::invalid_argument("Unsupported body_format: " + value);
}

sl::DEPTH_MODE parseDepthMode(const std::string &value) {
  const auto normalized = upper(value);
  if (normalized == "PERFORMANCE") {
    return sl::DEPTH_MODE::PERFORMANCE;
  }
  if (normalized == "QUALITY") {
    return sl::DEPTH_MODE::QUALITY;
  }
  if (normalized == "ULTRA") {
    return sl::DEPTH_MODE::ULTRA;
  }
  if (normalized == "NEURAL_LIGHT") {
    return sl::DEPTH_MODE::NEURAL_LIGHT;
  }
  if (normalized == "NEURAL") {
    return sl::DEPTH_MODE::NEURAL;
  }
  if (normalized == "NEURAL_PLUS") {
    return sl::DEPTH_MODE::NEURAL_PLUS;
  }
  throw std::invalid_argument("Unsupported depth_mode: " + value);
}

sl::RESOLUTION parseResolution(const std::string &value) {
  const auto normalized = upper(value);
  if (normalized == "AUTO") {
    return sl::RESOLUTION::AUTO;
  }
  if (normalized == "HD1200") {
    return sl::RESOLUTION::HD1200;
  }
  if (normalized == "HD1080") {
    return sl::RESOLUTION::HD1080;
  }
  if (normalized == "HD720") {
    return sl::RESOLUTION::HD720;
  }
  if (normalized == "SVGA") {
    return sl::RESOLUTION::SVGA;
  }
  if (normalized == "VGA") {
    return sl::RESOLUTION::VGA;
  }
  throw std::invalid_argument("Unsupported camera_resolution: " + value);
}

sl::FUSION_REFERENCE_FRAME parseFusionReferenceFrame(const std::string &value) {
  const auto normalized = upper(value);
  if (normalized == "BASELINK") {
    return sl::FUSION_REFERENCE_FRAME::BASELINK;
  }
  if (normalized == "WORLD") {
    return sl::FUSION_REFERENCE_FRAME::WORLD;
  }
  throw std::invalid_argument("Unsupported fusion_reference_frame: " + value);
}

std::string zedErrorToString(sl::ERROR_CODE code) {
  std::ostringstream out;
  out << sl::toString(code);
  return out.str();
}

std::string fusionErrorToString(sl::FUSION_ERROR_CODE code) {
  std::ostringstream out;
  out << sl::toString(code);
  return out.str();
}

std::string senderErrorToString(sl::SENDER_ERROR_CODE code) {
  std::ostringstream out;
  out << sl::toString(code);
  return out.str();
}

template <typename Value>
void addDiagnosticValue(diagnostic_msgs::msg::DiagnosticStatus &status,
                        const std::string &key, const Value &value) {
  diagnostic_msgs::msg::KeyValue item;
  item.key = key;
  std::ostringstream out;
  out << value;
  item.value = out.str();
  status.values.push_back(std::move(item));
}

void addDiagnosticFloat(diagnostic_msgs::msg::DiagnosticStatus &status,
                        const std::string &key, double value) {
  diagnostic_msgs::msg::KeyValue item;
  item.key = key;
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << value;
  item.value = out.str();
  status.values.push_back(std::move(item));
}

void raiseDiagnostic(diagnostic_msgs::msg::DiagnosticStatus &status,
                     uint8_t level, const std::string &message) {
  if (level > status.level) {
    status.level = level;
    status.message = message;
  } else if (level == status.level &&
             level != diagnostic_msgs::msg::DiagnosticStatus::OK &&
             status.message.find(message) == std::string::npos) {
    status.message += "; " + message;
  }
}

double downwardTiltDegrees(const sl::Transform &pose) {
  const auto orientation = pose.getOrientation();
  const double quaternion_norm =
      std::sqrt(static_cast<double>(orientation.x) * orientation.x +
                static_cast<double>(orientation.y) * orientation.y +
                static_cast<double>(orientation.z) * orientation.z +
                static_cast<double>(orientation.w) * orientation.w);
  if (!std::isfinite(quaternion_norm) || quaternion_norm <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  const double x = orientation.x / quaternion_norm;
  const double y = orientation.y / quaternion_norm;
  const double z = orientation.z / quaternion_norm;
  const double w = orientation.w / quaternion_norm;
  const double forward_x = 1.0 - 2.0 * (y * y + z * z);
  const double forward_y = 2.0 * (x * y + w * z);
  const double forward_z = 2.0 * (x * z - w * y);
  return -std::atan2(forward_z, std::hypot(forward_x, forward_y)) * 180.0 /
         std::acos(-1.0);
}

template <typename RosArray, typename SlVector>
void copyVector3(RosArray &dest, const SlVector &src) {
  const auto count = std::min<size_t>(dest.size(), 3);
  for (size_t i = 0; i < count; ++i) {
    dest[i] = static_cast<float>(src[i]);
  }
}

template <typename RosArray, typename SlVector>
void copyFlat(RosArray &dest, const SlVector &src) {
  const auto count = std::min<size_t>(std::size(dest), std::size(src));
  for (size_t i = 0; i < count; ++i) {
    dest[i] = static_cast<float>(src[i]);
  }
}

template <typename RosBox, typename SlBox>
void copyBox2d(RosBox &dest, const SlBox &src) {
  const auto count = std::min<size_t>(dest.corners.size(), src.size());
  for (size_t i = 0; i < count; ++i) {
    dest.corners[i].kp[0] = static_cast<unsigned int>(src[i][0]);
    dest.corners[i].kp[1] = static_cast<unsigned int>(src[i][1]);
  }
}

template <typename RosBox, typename SlBox>
void copyBox3d(RosBox &dest, const SlBox &src) {
  const auto count = std::min<size_t>(dest.corners.size(), src.size());
  for (size_t i = 0; i < count; ++i) {
    dest.corners[i].kp[0] = static_cast<float>(src[i][0]);
    dest.corners[i].kp[1] = static_cast<float>(src[i][1]);
    dest.corners[i].kp[2] = static_cast<float>(src[i][2]);
  }
}

template <typename RosSkeleton, typename SlKeypoints>
void copySkeleton2d(RosSkeleton &dest, const SlKeypoints &src) {
  const auto count = std::min<size_t>(dest.keypoints.size(), src.size());
  for (size_t i = 0; i < count; ++i) {
    dest.keypoints[i].kp[0] = static_cast<float>(src[i][0]);
    dest.keypoints[i].kp[1] = static_cast<float>(src[i][1]);
  }
}

template <typename RosSkeleton, typename SlKeypoints>
void copySkeleton3d(RosSkeleton &dest, const SlKeypoints &src) {
  const auto count = std::min<size_t>(dest.keypoints.size(), src.size());
  for (size_t i = 0; i < count; ++i) {
    dest.keypoints[i].kp[0] = static_cast<float>(src[i][0]);
    dest.keypoints[i].kp[1] = static_cast<float>(src[i][1]);
    dest.keypoints[i].kp[2] = static_cast<float>(src[i][2]);
  }
}

std::size_t orientationJointCount(int8_t ros_body_format) {
  switch (ros_body_format) {
  case 1:
    return 34;
  case 2:
    return 38;
  default:
    return 0;
  }
}

bool copyNormalizedQuaternion(const sl::float4 &src,
                              geometry_msgs::msg::Quaternion &dst) {
  const double x = static_cast<double>(src.x);
  const double y = static_cast<double>(src.y);
  const double z = static_cast<double>(src.z);
  const double w = static_cast<double>(src.w);
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (!std::isfinite(n) || n < 0.5) {
    dst.x = 0.0;
    dst.y = 0.0;
    dst.z = 0.0;
    dst.w = 0.0;
    return false;
  }
  dst.x = x / n;
  dst.y = y / n;
  dst.z = z / n;
  dst.w = w / n;
  return true;
}

std::vector<geometry_msgs::msg::Pose>
extractBodyJointPoses(const sl::Bodies &bodies, const sl::BodyData &body) {
  const std::size_t count = orientationJointCount(rosBodyFormat(bodies));
  if (count == 0 || body.local_orientation_per_joint.size() < count) {
    return {};
  }

  std::vector<geometry_msgs::msg::Pose> poses(count);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (auto &pose : poses) {
    pose.position.x = nan;
    pose.position.y = nan;
    pose.position.z = nan;
    pose.orientation.x = 0.0;
    pose.orientation.y = 0.0;
    pose.orientation.z = 0.0;
    pose.orientation.w = 0.0;
  }

  // Root (index 0): global pelvis position + global_root_orientation, matching
  // Stereolabs' FBX/avatar skeleton export convention.
  if (!body.keypoint.empty()) {
    const auto &kp0 = body.keypoint[0];
    if (std::isfinite(kp0[0]) && std::isfinite(kp0[1]) &&
        std::isfinite(kp0[2])) {
      poses[0].position.x = static_cast<double>(kp0[0]);
      poses[0].position.y = static_cast<double>(kp0[1]);
      poses[0].position.z = static_cast<double>(kp0[2]);
    }
  }
  const bool root_valid =
      copyNormalizedQuaternion(body.global_root_orientation,
                               poses[0].orientation);
  bool any_nonidentity_rot =
      root_valid && std::abs(poses[0].orientation.w) < 1.0 - 1e-5;
  bool any_nonzero_local_pos = false;

  bool any_local_valid = false;
  for (std::size_t j = 1; j < count; ++j) {
    if (j < body.local_position_per_joint.size()) {
      const auto &lp = body.local_position_per_joint[j];
      if (std::isfinite(lp[0]) && std::isfinite(lp[1]) &&
          std::isfinite(lp[2])) {
        const double px = static_cast<double>(lp[0]);
        const double py = static_cast<double>(lp[1]);
        const double pz = static_cast<double>(lp[2]);
        poses[j].position.x = px;
        poses[j].position.y = py;
        poses[j].position.z = pz;
        if (px * px + py * py + pz * pz > 1e-6) {
          any_nonzero_local_pos = true;
        }
      }
    }
    if (copyNormalizedQuaternion(body.local_orientation_per_joint[j],
                                 poses[j].orientation)) {
      any_local_valid = true;
      if (std::abs(poses[j].orientation.w) < 1.0 - 1e-5) {
        any_nonidentity_rot = true;
      }
    }
  }
  // ZED Fusion occasionally emits uninitialized frames with zero bone lengths
  // and all-identity [0,0,0,1] T-pose quaternions; drop them so downstream
  // orientation filters are not pulled toward T-pose mid-motion.
  if ((!root_valid && !any_local_valid) ||
      (!any_nonzero_local_pos && !any_nonidentity_rot)) {
    return {};
  }
  return poses;
}

void updateRootPosePosition(std::vector<geometry_msgs::msg::Pose> &poses,
                            const zed_msgs::msg::Object &object) {
  if (poses.empty() || object.skeleton_3d.keypoints.empty()) {
    return;
  }
  const auto &kp0 = object.skeleton_3d.keypoints[0].kp;
  if (std::isfinite(kp0[0]) && std::isfinite(kp0[1]) && std::isfinite(kp0[2])) {
    poses[0].position.x = static_cast<double>(kp0[0]);
    poses[0].position.y = static_cast<double>(kp0[1]);
    poses[0].position.z = static_cast<double>(kp0[2]);
  }
}

} // namespace

ZedBodyFusionNode::ZedBodyFusionNode(const rclcpp::NodeOptions &options,
                                     const std::string &node_namespace,
                                     const std::atomic_bool *external_stop,
                                     std::function<void()> on_fatal_stop)
    : Node("zed_body_fusion_node", node_namespace, options),
      external_stop_(external_stop),
      on_fatal_stop_(std::move(on_fatal_stop)) {
  loadParameters();

  normalizeMode();

  if (role_ != "local") {
    throw std::runtime_error("zed_body_fusion_node currently runs local "
                             "in-process Fusion only; requested role: " +
                             role_);
  }

  pub_bodies_ = create_publisher<zed_msgs::msg::ObjectsStamped>(
      output_topic_, rclcpp::SensorDataQoS());
  if (!output_poses_topic_.empty()) {
    pub_body_poses_ = create_publisher<geometry_msgs::msg::PoseArray>(
        output_poses_topic_, rclcpp::SensorDataQoS());
  }
  if (fusion_diagnostics_rate_hz_ > 0.0) {
    diagnostics_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
        "/zed_fusion/diagnostics", rclcpp::QoS(10));
  }
  static_tf_broadcaster_ =
      std::make_unique<tf2_ros::StaticTransformBroadcaster>(this);
  if (!robot_pelvis_frame_.empty() && robot_exclusion_radius_m_ > 0.0) {
    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
    // Attach to this node's executor so TF callbacks shut down cleanly with it.
    tf_listener_ =
        std::make_unique<tf2_ros::TransformListener>(*tf_buffer_, this, false);
  }

  resolveCameraSerials();
  if (fusion_config_path_.empty()) {
    buildUncalibratedFusionConfigurations();
  } else {
    RCLCPP_INFO(get_logger(), "Loading ZED Fusion configuration: %s",
                fusion_config_path_.c_str());
    fusion_configs_ = sl::readFusionConfigurationFile(
        fusion_config_path_, kRosCoordinateSystem, kRosUnits);
    selectConfiguredFusionConfigurations();
  }
  validateFusionConfigurations();

  configureRuntimeParameters();

  try {
    startCameraPublishers();
    if (!isStopRequested()) {
      startFusion();
    }
  } catch (...) {
    shutdown();
    throw;
  }

  if (isStopRequested()) {
    shutdown();
    return;
  }

  const auto timer_period =
      std::chrono::duration<double>(1.0 / fusion_publish_rate_hz_);
  fusion_timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(timer_period),
      [this]() { processFusion(); });

  if (fusion_diagnostics_rate_hz_ > 0.0) {
    diagnostics_started_at_ = std::chrono::steady_clock::now();
    diagnostics_last_sample_at_ = diagnostics_started_at_;
    const auto diagnostics_period =
        std::chrono::duration<double>(1.0 / fusion_diagnostics_rate_hz_);
    diagnostics_timer_ =
        create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              diagnostics_period),
                          [this]() { publishDiagnostics(); });
  }
}

ZedBodyFusionNode::~ZedBodyFusionNode() { shutdown(); }

void ZedBodyFusionNode::loadParameters() {
  role_ = declare_parameter<std::string>("role", "local");
  input_mode_ = declare_parameter<std::string>("input_mode", "stream");
  fusion_config_path_ =
      declare_parameter<std::string>("fusion_config_path", "");
  output_topic_ =
      declare_parameter<std::string>("output_topic", "body_trk/skeletons");
  output_poses_topic_ = declare_parameter<std::string>(
      "output_poses_topic", "body_trk/skeleton_poses");
  publish_frame_id_ =
      declare_parameter<std::string>("publish_frame_id", "fusion_world");
  stream_address_ = declare_parameter<std::string>("stream_address", "");

  const auto camera_names = declare_parameter<std::vector<std::string>>(
      "camera_names",
      std::vector<std::string>{"zed_left", "zed_center", "zed_right"});
  const auto camera_serials = declare_parameter<std::vector<int64_t>>(
      "camera_serials", std::vector<int64_t>{41235597, 46229474, 49967328});
  const auto stream_ports = declare_parameter<std::vector<int64_t>>(
      "stream_ports", std::vector<int64_t>{30000, 30004, 30002});

  if (camera_names.empty()) {
    throw std::runtime_error("camera_names must contain at least one camera");
  }
  if (camera_names.size() != camera_serials.size() ||
      camera_names.size() != stream_ports.size()) {
    throw std::runtime_error(
        "camera_names, camera_serials, and stream_ports must have equal "
        "lengths");
  }

  std::unordered_set<std::string> unique_names;
  std::unordered_set<int64_t> unique_serials;
  std::unordered_set<int64_t> unique_ports;
  camera_specs_.reserve(camera_names.size());
  for (size_t idx = 0; idx < camera_names.size(); ++idx) {
    const auto &name = camera_names[idx];
    const auto serial = camera_serials[idx];
    const auto port = stream_ports[idx];

    if (name.empty()) {
      throw std::runtime_error("camera_names entries must be non-empty");
    }
    // 0 stands for "the one camera plugged in"; resolveCameraSerials() checks
    // that it is used that way and replaces it with the real serial.
    if (serial < 0 || serial > static_cast<int64_t>(
                                   std::numeric_limits<unsigned int>::max())) {
      throw std::runtime_error(
          "camera_serials entries must be valid ZED serials, or 0 for the "
          "only connected camera");
    }
    if (port <= 0 || port > 65534 || port % 2 != 0) {
      throw std::runtime_error(
          "stream_ports entries must be even and in the range [2, 65534]");
    }
    if (!unique_names.insert(name).second) {
      throw std::runtime_error("camera_names entries must be unique: " + name);
    }
    if (!unique_serials.insert(serial).second) {
      throw std::runtime_error("camera_serials entries must be unique: " +
                               std::to_string(serial));
    }
    if (!unique_ports.insert(port).second) {
      throw std::runtime_error("stream_ports entries must be unique: " +
                               std::to_string(port));
    }

    camera_specs_.push_back(CameraSpec{name, static_cast<unsigned int>(serial),
                                       static_cast<int>(port)});
  }

  body_model_ = parseBodyModel(
      declare_parameter<std::string>("body_model", "HUMAN_BODY_ACCURATE"));
  body_format_ =
      parseBodyFormat(declare_parameter<std::string>("body_format", "BODY_18"));
  depth_mode_ =
      parseDepthMode(declare_parameter<std::string>("depth_mode", "NEURAL"));
  camera_resolution_ = parseResolution(
      declare_parameter<std::string>("camera_resolution", "HD1080"));
  fusion_reference_frame_ = parseFusionReferenceFrame(
      declare_parameter<std::string>("fusion_reference_frame", "BASELINK"));

  confidence_threshold_ =
      declare_parameter<double>("confidence_threshold", 65.0);
  single_body_switch_margin_ =
      declare_parameter<double>("single_body_switch_margin", 10.0);
  fusion_skeleton_smoothing_ =
      declare_parameter<double>("fusion_skeleton_smoothing", 0.1);
  fusion_minimum_allowed_cameras_ =
      declare_parameter<int>("fusion_minimum_allowed_cameras", 1);
  fusion_minimum_allowed_keypoints_ =
      declare_parameter<int>("fusion_minimum_allowed_keypoints", 7);
  camera_fps_ = declare_parameter<int>("camera_fps", 30);
  sdk_gpu_id_ = declare_parameter<int>("sdk_gpu_id", -1);
  fusion_publish_rate_hz_ =
      declare_parameter<double>("fusion_publish_rate_hz", 20.0);
  fusion_diagnostics_rate_hz_ =
      declare_parameter<double>("fusion_diagnostics_rate_hz", 1.0);
  body_prediction_timeout_sec_ =
      declare_parameter<double>("body_prediction_timeout_sec", 1.0);
  single_body_switch_frames_ =
      declare_parameter<int>("single_body_switch_frames", 30);
  single_body_logical_id_ = declare_parameter<int>("single_body_logical_id", 0);
  single_body_bridge_timeout_sec_ =
      declare_parameter<double>("single_body_bridge_timeout_sec", 0.5);
  single_body_bridge_max_speed_mps_ =
      declare_parameter<double>("single_body_bridge_max_speed_mps", 2.0);
  camera_body_fallback_enabled_ =
      declare_parameter<bool>("camera_body_fallback_enabled", true);
  camera_body_fallback_minimum_cameras_ =
      declare_parameter<int>("camera_body_fallback_minimum_cameras", 2);
  camera_body_fallback_consensus_distance_m_ = declare_parameter<double>(
      "camera_body_fallback_consensus_distance_m", 0.5);
  fused_body_max_jump_m_ =
      declare_parameter<double>("fused_body_max_jump_m", 0.5);
  robot_pelvis_frame_ =
      declare_parameter<std::string>("robot_pelvis_frame", "pelvis");
  robot_exclusion_radius_m_ =
      declare_parameter<double>("robot_exclusion_radius_m", 0.35);
  robot_tf_timeout_sec_ =
      declare_parameter<double>("robot_tf_timeout_sec", 1.0);

  single_body_enabled_ = declare_parameter<bool>("single_body_enabled", true);
  publish_overlay_images_ =
      declare_parameter<bool>("publish_overlay_images", true);
  publish_per_camera_skeletons_ =
      declare_parameter<bool>("publish_per_camera_skeletons", false);
  overlay_min_confidence_ = declare_parameter<double>("overlay_min_confidence",
                                                      confidence_threshold_);
  overlay_max_skeleton_age_sec_ =
      declare_parameter<double>("overlay_max_skeleton_age_sec", 0.5);
  image_publish_rate_hz_ =
      declare_parameter<double>("image_publish_rate_hz", 5.0);
  image_jpeg_quality_ = declare_parameter<int>("image_jpeg_quality", 95);
  sender_tracking_enabled_ =
      declare_parameter<bool>("sender_tracking_enabled", true);
  fusion_tracking_enabled_ =
      declare_parameter<bool>("fusion_tracking_enabled", true);
  body_fitting_enabled_ = declare_parameter<bool>("body_fitting_enabled", true);
  set_as_static_ = declare_parameter<bool>("set_as_static", true);
  allow_reduced_precision_inference_ =
      declare_parameter<bool>("allow_reduced_precision_inference", false);
  sdk_verbose_ = declare_parameter<int>("sdk_verbose", 1);

  if (fusion_config_path_.empty() && camera_specs_.size() != 1) {
    throw std::runtime_error(
        "fusion_config_path is required with more than one camera: the "
        "calibration file holds the cameras' poses relative to each other");
  }
  if (!std::isfinite(fusion_publish_rate_hz_) ||
      fusion_publish_rate_hz_ <= 0.0) {
    throw std::runtime_error(
        "fusion_publish_rate_hz must be finite and positive");
  }
  if (!std::isfinite(fusion_diagnostics_rate_hz_) ||
      fusion_diagnostics_rate_hz_ < 0.0) {
    throw std::runtime_error(
        "fusion_diagnostics_rate_hz must be finite and non-negative");
  }
  if (!std::isfinite(body_prediction_timeout_sec_) ||
      body_prediction_timeout_sec_ < 0.0 ||
      body_prediction_timeout_sec_ > 1.0) {
    throw std::runtime_error(
        "body_prediction_timeout_sec must be finite and in the range [0, 1]");
  }
  if (!std::isfinite(fusion_skeleton_smoothing_) ||
      fusion_skeleton_smoothing_ < 0.0 || fusion_skeleton_smoothing_ > 1.0) {
    throw std::runtime_error(
        "fusion_skeleton_smoothing must be finite and in the range [0, 1]");
  }
  if (confidence_threshold_ < 0.0 || confidence_threshold_ > 100.0) {
    throw std::runtime_error(
        "confidence_threshold must be in the range [0, 100]");
  }
  if (overlay_min_confidence_ < 0.0 || overlay_min_confidence_ > 100.0) {
    throw std::runtime_error(
        "overlay_min_confidence must be in the range [0, 100]");
  }
  if (overlay_max_skeleton_age_sec_ < 0.0) {
    throw std::runtime_error(
        "overlay_max_skeleton_age_sec must be non-negative");
  }
  if (!std::isfinite(image_publish_rate_hz_) || image_publish_rate_hz_ < 0.0) {
    throw std::runtime_error(
        "image_publish_rate_hz must be finite and non-negative");
  }
  if (image_jpeg_quality_ < 1 || image_jpeg_quality_ > 100) {
    throw std::runtime_error(
        "image_jpeg_quality must be in the range [1, 100]");
  }
  if (camera_fps_ <= 0) {
    throw std::runtime_error("camera_fps must be positive");
  }
  if (single_body_switch_margin_ < 0.0) {
    throw std::runtime_error("single_body_switch_margin must be non-negative");
  }
  if (single_body_switch_frames_ <= 0) {
    throw std::runtime_error("single_body_switch_frames must be positive");
  }
  if (single_body_logical_id_ < 0 ||
      single_body_logical_id_ >
          static_cast<int>(std::numeric_limits<int16_t>::max())) {
    throw std::runtime_error(
        "single_body_logical_id must be in the range [0, 32767]");
  }
  if (!std::isfinite(single_body_bridge_timeout_sec_) ||
      single_body_bridge_timeout_sec_ < 0.0) {
    throw std::runtime_error(
        "single_body_bridge_timeout_sec must be finite and non-negative");
  }
  if (!std::isfinite(single_body_bridge_max_speed_mps_) ||
      single_body_bridge_max_speed_mps_ < 0.0) {
    throw std::runtime_error(
        "single_body_bridge_max_speed_mps must be finite and non-negative");
  }
  if (!std::isfinite(robot_exclusion_radius_m_) ||
      robot_exclusion_radius_m_ < 0.0) {
    throw std::runtime_error(
        "robot_exclusion_radius_m must be finite and non-negative");
  }
  if (!std::isfinite(robot_tf_timeout_sec_) || robot_tf_timeout_sec_ < 0.0) {
    throw std::runtime_error(
        "robot_tf_timeout_sec must be finite and non-negative");
  }
  if (single_body_enabled_ && camera_body_fallback_enabled_) {
    if (camera_body_fallback_minimum_cameras_ <= 0 ||
        camera_body_fallback_minimum_cameras_ >
            static_cast<int>(camera_specs_.size())) {
      throw std::runtime_error(
          "camera_body_fallback_minimum_cameras must be in the range [1, " +
          std::to_string(camera_specs_.size()) + "]");
    }
    if (!std::isfinite(camera_body_fallback_consensus_distance_m_) ||
        camera_body_fallback_consensus_distance_m_ <= 0.0) {
      throw std::runtime_error(
          "camera_body_fallback_consensus_distance_m must be finite and "
          "positive");
    }
    if (!std::isfinite(fused_body_max_jump_m_) ||
        fused_body_max_jump_m_ <= 0.0) {
      throw std::runtime_error(
          "fused_body_max_jump_m must be finite and positive");
    }
  }
  if (fusion_minimum_allowed_cameras_ <= 0 ||
      fusion_minimum_allowed_cameras_ >
          static_cast<int>(camera_specs_.size())) {
    throw std::runtime_error(
        "fusion_minimum_allowed_cameras must be in the range [1, " +
        std::to_string(camera_specs_.size()) + "]");
  }
  if (fusion_minimum_allowed_keypoints_ <= 0) {
    throw std::runtime_error(
        "fusion_minimum_allowed_keypoints must be positive");
  }

  single_body_continuity_ = std::make_unique<SingleBodyContinuity>(
      single_body_logical_id_, single_body_bridge_timeout_sec_,
      single_body_bridge_max_speed_mps_);
}

void ZedBodyFusionNode::normalizeMode() {
  role_ = lower(role_);
  input_mode_ = lower(input_mode_);

  if (role_ == "remote" || role_ == "stream_client") {
    role_ = "local";
    input_mode_ = "stream";
  }

  if (input_mode_ != "live" && input_mode_ != "stream") {
    throw std::runtime_error("input_mode must be 'live' or 'stream'");
  }

  if (input_mode_ == "stream" && stream_address_.empty()) {
    throw std::runtime_error(
        "stream_address is required when input_mode:=stream");
  }
}

void ZedBodyFusionNode::resolveCameraSerials() {
  const bool any_unset = std::any_of(
      camera_specs_.begin(), camera_specs_.end(),
      [](const CameraSpec &spec) { return spec.serial_number == 0; });
  if (!any_unset) {
    return;
  }
  if (camera_specs_.size() != 1 || input_mode_ != "live") {
    throw std::runtime_error(
        "camera_serials may be 0 only for a single camera with "
        "input_mode:=live");
  }

  const auto devices = sl::Camera::getDeviceList();
  if (devices.empty()) {
    throw std::runtime_error(
        "camera_serials is 0 and no ZED camera is connected");
  }
  if (devices.size() > 1) {
    std::string serials;
    for (const auto &device : devices) {
      serials += (serials.empty() ? "" : ", ") +
                 std::to_string(device.serial_number);
    }
    throw std::runtime_error(
        "camera_serials is 0 but several ZED cameras are connected (" +
        serials + "); pass camera_serials:=\"[<serial>]\"");
  }
  camera_specs_.front().serial_number = devices.front().serial_number;
  RCLCPP_INFO(get_logger(), "Using the connected ZED camera, serial %u",
              camera_specs_.front().serial_number);
}

void ZedBodyFusionNode::buildUncalibratedFusionConfigurations() {
  // Without a calibration file the single camera is the Fusion origin:
  // publish_frame_id sits at its left lens, levelled by the camera's IMU
  // (override_gravity false), with x along the camera's heading. Where that
  // is in the room has to come from outside, for example from a tracked
  // pose of the camera.
  fusion_configs_.clear();
  for (const auto &spec : camera_specs_) {
    sl::FusionConfiguration config;
    config.serial_number = static_cast<int>(spec.serial_number);
    config.input_type.setFromSerialNumber(spec.serial_number);
    config.communication_parameters.setForSharedMemory();
    config.pose.setIdentity();
    config.override_gravity = false;
    fusion_configs_.push_back(config);
  }
  RCLCPP_INFO(get_logger(),
              "No Fusion calibration file: camera serial %u is the origin "
              "of %s",
              camera_specs_.front().serial_number, publish_frame_id_.c_str());
}

void ZedBodyFusionNode::selectConfiguredFusionConfigurations() {
  std::unordered_set<unsigned int> loaded_serials;
  for (const auto &config : fusion_configs_) {
    const auto serial = static_cast<int64_t>(config.serial_number);
    if (serial <= 0 || serial > static_cast<int64_t>(
                                    std::numeric_limits<unsigned int>::max())) {
      throw std::runtime_error(
          "Fusion configuration contains an invalid camera serial: " +
          std::to_string(serial));
    }

    if (!loaded_serials.insert(static_cast<unsigned int>(serial)).second) {
      throw std::runtime_error(
          "Fusion configuration contains duplicate camera serial: " +
          std::to_string(serial));
    }
  }

  std::vector<sl::FusionConfiguration> selected_configs;
  selected_configs.reserve(camera_specs_.size());
  for (const auto &spec : camera_specs_) {
    const auto config = std::find_if(
        fusion_configs_.begin(), fusion_configs_.end(),
        [&spec](const sl::FusionConfiguration &candidate) {
          return static_cast<unsigned int>(candidate.serial_number) ==
                 spec.serial_number;
        });
    if (config == fusion_configs_.end()) {
      throw std::runtime_error("Configured camera serial " +
                               std::to_string(spec.serial_number) +
                               " is not present in the Fusion calibration");
    }
    selected_configs.push_back(*config);
  }

  if (selected_configs.size() != fusion_configs_.size()) {
    RCLCPP_INFO(get_logger(),
                "Selected %zu of %zu calibrated cameras for this launch",
                selected_configs.size(), fusion_configs_.size());
  }
  fusion_configs_ = std::move(selected_configs);
}

void ZedBodyFusionNode::validateFusionConfigurations() const {
  if (fusion_configs_.size() != camera_specs_.size()) {
    throw std::runtime_error("Fusion configuration camera count " +
                             std::to_string(fusion_configs_.size()) +
                             " does not match configured camera count " +
                             std::to_string(camera_specs_.size()));
  }

  std::unordered_set<unsigned int> calibration_serials;
  for (const auto &config : fusion_configs_) {
    const auto serial = static_cast<int64_t>(config.serial_number);
    if (serial <= 0 || serial > static_cast<int64_t>(
                                    std::numeric_limits<unsigned int>::max())) {
      throw std::runtime_error(
          "Fusion configuration contains an invalid camera serial: " +
          std::to_string(serial));
    }

    const auto unsigned_serial = static_cast<unsigned int>(serial);
    if (!calibration_serials.insert(unsigned_serial).second) {
      throw std::runtime_error(
          "Fusion configuration contains duplicate camera serial: " +
          std::to_string(serial));
    }

    (void)cameraSpecForConfig(config);
  }
}

const ZedBodyFusionNode::CameraSpec &ZedBodyFusionNode::cameraSpecForConfig(
    const sl::FusionConfiguration &config) const {
  const auto serial = static_cast<int64_t>(config.serial_number);
  const auto spec = std::find_if(
      camera_specs_.begin(), camera_specs_.end(),
      [serial](const CameraSpec &candidate) {
        return static_cast<int64_t>(candidate.serial_number) == serial;
      });
  if (spec == camera_specs_.end()) {
    throw std::runtime_error("Calibration camera serial " +
                             std::to_string(serial) +
                             " is not present in camera_serials");
  }
  return *spec;
}

int ZedBodyFusionNode::streamPortForConfig(
    const sl::FusionConfiguration &config) const {
  return cameraSpecForConfig(config).stream_port;
}

std::string ZedBodyFusionNode::cameraNameForConfig(
    const sl::FusionConfiguration &config) const {
  return cameraSpecForConfig(config).name;
}

std::string ZedBodyFusionNode::overlayImageTopicForCamera(
    const std::string &camera_name) const {
  return "/" + camera_name + "/zed_node/rgb/color/rect/body_tracking_overlay";
}

std::string ZedBodyFusionNode::compressedImageTopicForCamera(
    const std::string &camera_name) const {
  return "/" + camera_name + "/zed_node/rgb/color/rect/image/compressed";
}

std::string ZedBodyFusionNode::cameraInfoTopicForCamera(
    const std::string &camera_name) const {
  return "/" + camera_name + "/zed_node/rgb/color/rect/camera_info";
}

std::string
ZedBodyFusionNode::bodiesTopicForCamera(const std::string &camera_name) const {
  return "/" + camera_name + "/zed_node/body_trk/skeletons";
}

std::string
ZedBodyFusionNode::cameraFrameForCamera(const std::string &camera_name) const {
  return camera_name + "_left_camera_frame";
}

geometry_msgs::msg::TransformStamped
ZedBodyFusionNode::staticCameraTransformForConfig(
    const sl::FusionConfiguration &config, const sl::Transform &absolute_pose) {
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = now();
  transform.header.frame_id = publish_frame_id_;
  transform.child_frame_id = cameraFrameForCamera(cameraNameForConfig(config));

  const auto translation = absolute_pose.getTranslation();
  const auto orientation = absolute_pose.getOrientation();
  transform.transform.translation.x = static_cast<double>(translation.x);
  transform.transform.translation.y = static_cast<double>(translation.y);
  transform.transform.translation.z = static_cast<double>(translation.z);
  transform.transform.rotation.x = static_cast<double>(orientation.x);
  transform.transform.rotation.y = static_cast<double>(orientation.y);
  transform.transform.rotation.z = static_cast<double>(orientation.z);
  transform.transform.rotation.w = static_cast<double>(orientation.w);

  return transform;
}

bool ZedBodyFusionNode::publishStaticCameraTransforms() {
  std::vector<geometry_msgs::msg::TransformStamped> transforms;
  std::vector<double> downward_tilts_deg;
  transforms.reserve(fusion_configs_.size());
  downward_tilts_deg.reserve(fusion_configs_.size());

  for (const auto &config : fusion_configs_) {
    sl::Transform absolute_pose = config.pose;
    if (!config.override_gravity) {
      const auto worker = std::find_if(
          workers_.begin(), workers_.end(), [&config](const auto &candidate) {
            return candidate->serial_number ==
                   static_cast<unsigned int>(config.serial_number);
          });
      if (worker == workers_.end()) {
        RCLCPP_ERROR(get_logger(),
                     "No camera worker exists for calibration serial %u",
                     static_cast<unsigned int>(config.serial_number));
        return false;
      }

      std::array<double, 4> gravity_quaternion;
      bool has_gravity_pose = false;
      {
        std::lock_guard<std::mutex> lock((*worker)->gravity_pose_mutex);
        gravity_quaternion = (*worker)->gravity_quaternion;
        has_gravity_pose = (*worker)->has_gravity_pose;
      }
      if (!has_gravity_pose) {
        RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000,
            "Waiting for gravity-aligned SDK pose for camera serial %u",
            static_cast<unsigned int>(config.serial_number));
        return false;
      }

      const double quaternion_norm =
          std::sqrt(gravity_quaternion[0] * gravity_quaternion[0] +
                    gravity_quaternion[1] * gravity_quaternion[1] +
                    gravity_quaternion[2] * gravity_quaternion[2] +
                    gravity_quaternion[3] * gravity_quaternion[3]);
      if (!std::isfinite(quaternion_norm) || quaternion_norm <= 0.0) {
        RCLCPP_ERROR(get_logger(),
                     "Invalid SDK gravity rotation for camera serial %u",
                     static_cast<unsigned int>(config.serial_number));
        return false;
      }

      sl::Orientation gravity_orientation;
      gravity_orientation.x =
          static_cast<float>(gravity_quaternion[0] / quaternion_norm);
      gravity_orientation.y =
          static_cast<float>(gravity_quaternion[1] / quaternion_norm);
      gravity_orientation.z =
          static_cast<float>(gravity_quaternion[2] / quaternion_norm);
      gravity_orientation.w =
          static_cast<float>(gravity_quaternion[3] / quaternion_norm);
      sl::Transform gravity_rotation;
      gravity_rotation.setIdentity();
      gravity_rotation.setOrientation(gravity_orientation);
      absolute_pose = config.pose * gravity_rotation;
    }

    auto transform = staticCameraTransformForConfig(config, absolute_pose);
    downward_tilts_deg.push_back(downwardTiltDegrees(absolute_pose));
    transforms.push_back(std::move(transform));
  }

  for (std::size_t index = 0; index < transforms.size(); ++index) {
    const auto &config = fusion_configs_[index];
    const auto &transform = transforms[index];
    RCLCPP_INFO(
        get_logger(),
        "Publishing SDK-resolved static camera TF %s -> %s for serial %u: "
        "position [%.3f, %.3f, %.3f] m, downward tilt %.3f deg",
        transform.header.frame_id.c_str(), transform.child_frame_id.c_str(),
        static_cast<unsigned int>(config.serial_number),
        transform.transform.translation.x, transform.transform.translation.y,
        transform.transform.translation.z, downward_tilts_deg[index]);
  }

  static_tf_broadcaster_->sendTransform(transforms);
  return true;
}

void ZedBodyFusionNode::updateCameraGravityRotation(CameraWorker &worker) {
  {
    std::lock_guard<std::mutex> lock(worker.gravity_pose_mutex);
    if (worker.has_gravity_pose) {
      return;
    }
  }

  sl::Pose gravity_pose;
  const auto tracking_state =
      worker.camera.getPosition(gravity_pose, sl::REFERENCE_FRAME::WORLD);
  if (tracking_state != sl::POSITIONAL_TRACKING_STATE::OK) {
    return;
  }

  const auto orientation = gravity_pose.getOrientation();
  const double quaternion_norm =
      std::sqrt(static_cast<double>(orientation.x) * orientation.x +
                static_cast<double>(orientation.y) * orientation.y +
                static_cast<double>(orientation.z) * orientation.z +
                static_cast<double>(orientation.w) * orientation.w);
  if (!std::isfinite(quaternion_norm) || quaternion_norm <= 0.0) {
    return;
  }

  const std::array<double, 4> quaternion{
      orientation.x / quaternion_norm, orientation.y / quaternion_norm,
      orientation.z / quaternion_norm, orientation.w / quaternion_norm};
  std::lock_guard<std::mutex> lock(worker.gravity_pose_mutex);
  if (worker.has_gravity_pose) {
    return;
  }
  worker.gravity_quaternion = quaternion;
  worker.has_gravity_pose = true;
}

void ZedBodyFusionNode::configureOverlayPublishing(CameraWorker &worker) {
  if (!publish_overlay_images_) {
    return;
  }

  worker.overlay_image_pub = create_publisher<sensor_msgs::msg::Image>(
      overlayImageTopicForCamera(worker.camera_name), rclcpp::SensorDataQoS());

  RCLCPP_INFO(get_logger(),
              "Publishing body-tracking overlay images for serial %u on %s",
              worker.serial_number, worker.overlay_image_pub->get_topic_name());
}

void ZedBodyFusionNode::configureImageAndInfoPublishing(
    CameraWorker &worker, const sl::CameraInformation &camera_info) {
  const auto &left_cam =
      camera_info.camera_configuration.calibration_parameters.left_cam;
  const auto width =
      static_cast<uint32_t>(camera_info.camera_configuration.resolution.width);
  const auto height =
      static_cast<uint32_t>(camera_info.camera_configuration.resolution.height);

  auto &info_msg = worker.camera_info_template;
  info_msg.header.stamp = now();
  info_msg.header.frame_id = worker.camera_frame_id;
  info_msg.width = width;
  info_msg.height = height;
  info_msg.distortion_model = "plumb_bob";
  info_msg.d = {0.0, 0.0, 0.0, 0.0, 0.0};
  info_msg.k = {left_cam.fx, 0.0, left_cam.cx, 0.0, left_cam.fy,
                left_cam.cy, 0.0, 0.0,         1.0};
  info_msg.r = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  info_msg.p = {left_cam.fx, 0.0, left_cam.cx, 0.0, 0.0, left_cam.fy,
                left_cam.cy, 0.0, 0.0,         0.0, 1.0, 0.0};

  worker.camera_info_pub = create_publisher<sensor_msgs::msg::CameraInfo>(
      cameraInfoTopicForCamera(worker.camera_name),
      rclcpp::QoS(1).transient_local().reliable());
  worker.camera_info_pub->publish(info_msg);
  RCLCPP_INFO(get_logger(),
              "Publishing rectified camera_info for serial %u on %s "
              "(%ux%u, fx=%.2f fy=%.2f cx=%.2f cy=%.2f)",
              worker.serial_number, worker.camera_info_pub->get_topic_name(),
              width, height, left_cam.fx, left_cam.fy, left_cam.cx,
              left_cam.cy);

  if (image_publish_rate_hz_ > 0.0) {
    worker.compressed_image_pub =
        create_publisher<sensor_msgs::msg::CompressedImage>(
            compressedImageTopicForCamera(worker.camera_name),
            rclcpp::SensorDataQoS());
    RCLCPP_INFO(
        get_logger(),
        "Compressed rectified images ready for serial %u on %s (%.1f Hz, "
        "JPEG q=%d, subscriber-gated)",
        worker.serial_number, worker.compressed_image_pub->get_topic_name(),
        image_publish_rate_hz_, image_jpeg_quality_);
  }
}

void ZedBodyFusionNode::configurePerCameraBodyPublishing(CameraWorker &worker) {
  if (!publish_per_camera_skeletons_) {
    return;
  }

  worker.bodies_pub = create_publisher<zed_msgs::msg::ObjectsStamped>(
      bodiesTopicForCamera(worker.camera_name), rclcpp::SensorDataQoS());

  RCLCPP_INFO(get_logger(),
              "Publishing per-camera skeletons for serial %u on %s",
              worker.serial_number, worker.bodies_pub->get_topic_name());
}

bool ZedBodyFusionNode::hasOverlayImageSubscribers(
    const CameraWorker &worker) const {
  return publish_overlay_images_ && worker.overlay_image_pub &&
         worker.overlay_image_pub->get_subscription_count() > 0;
}

bool ZedBodyFusionNode::hasCompressedImageSubscribers(
    const CameraWorker &worker) const {
  return image_publish_rate_hz_ > 0.0 && worker.compressed_image_pub &&
         worker.compressed_image_pub->get_subscription_count() > 0;
}

builtin_interfaces::msg::Time
ZedBodyFusionNode::timeFromNanoseconds(uint64_t timestamp_ns) const {
  builtin_interfaces::msg::Time stamp;
  stamp.sec = static_cast<int32_t>(timestamp_ns / 1000000000ULL);
  stamp.nanosec = static_cast<uint32_t>(timestamp_ns % 1000000000ULL);
  return stamp;
}

builtin_interfaces::msg::Time
ZedBodyFusionNode::imageTimestamp(sl::Camera &camera) {
  const uint64_t timestamp_ns =
      camera.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();
  if (timestamp_ns == 0 ||
      timestamp_ns >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return timeFromNanoseconds(static_cast<uint64_t>(now().nanoseconds()));
  }

  return timeFromNanoseconds(timestamp_ns);
}

void ZedBodyFusionNode::publishCameraImages(CameraWorker &worker,
                                            rclcpp::Clock &steady_clock) {
  if (isStopRequested()) {
    return;
  }

  const bool need_overlay = hasOverlayImageSubscribers(worker);
  const auto steady_now = std::chrono::steady_clock::now();
  const bool need_compressed =
      hasCompressedImageSubscribers(worker) &&
      steady_now >= worker.next_compressed_image_publish_at;
  if (!need_overlay && !need_compressed) {
    return;
  }

  const auto image_retrieval_start = std::chrono::steady_clock::now();
  const auto err = worker.camera.retrieveImage(worker.image, sl::VIEW::LEFT_BGR,
                                               sl::MEM::CPU);
  worker.last_image_retrieval_ns.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - image_retrieval_start)
          .count(),
      std::memory_order_relaxed);
  if (err != sl::ERROR_CODE::SUCCESS) {
    RCLCPP_WARN_THROTTLE(get_logger(), steady_clock, 2000,
                         "Camera serial %u image retrieval failed: %s",
                         worker.serial_number, zedErrorToString(err).c_str());
    return;
  }

  const auto *src = reinterpret_cast<const uint8_t *>(
      worker.image.getPtr<sl::uchar1>(sl::MEM::CPU));
  if (src == nullptr) {
    RCLCPP_WARN_THROTTLE(get_logger(), steady_clock, 2000,
                         "Camera serial %u returned an empty image buffer",
                         worker.serial_number);
    return;
  }

  const uint32_t width = static_cast<uint32_t>(worker.image.getWidth());
  const uint32_t height = static_cast<uint32_t>(worker.image.getHeight());
  const uint32_t row_bytes = width * 3U;
  const size_t src_step = worker.image.getStepBytes(sl::MEM::CPU);
  if (src_step < row_bytes) {
    RCLCPP_WARN_THROTTLE(get_logger(), steady_clock, 2000,
                         "Camera serial %u image step is smaller than expected",
                         worker.serial_number);
    return;
  }

  const auto stamp = imageTimestamp(worker.camera);

  if (need_compressed) {
    const auto period =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0 / image_publish_rate_hz_));
    if (worker.next_compressed_image_publish_at ==
            std::chrono::steady_clock::time_point{} ||
        steady_now - worker.next_compressed_image_publish_at > period) {
      worker.next_compressed_image_publish_at = steady_now + period;
    } else {
      worker.next_compressed_image_publish_at += period;
    }

    cv::Mat bgr_view(static_cast<int>(height), static_cast<int>(width), CV_8UC3,
                     const_cast<uint8_t *>(src), src_step);
    sensor_msgs::msg::CompressedImage compressed_msg;
    compressed_msg.header.stamp = stamp;
    compressed_msg.header.frame_id = worker.camera_frame_id;
    compressed_msg.format = "bgr8; jpeg compressed bgr8";
    const std::vector<int> encode_params{cv::IMWRITE_JPEG_QUALITY,
                                         image_jpeg_quality_};
    if (cv::imencode(".jpg", bgr_view, compressed_msg.data, encode_params)) {
      if (!isStopRequested() && worker.running.load() && rclcpp::ok()) {
        worker.compressed_image_pub->publish(std::move(compressed_msg));
        if (worker.camera_info_pub) {
          auto info_msg = worker.camera_info_template;
          info_msg.header.stamp = stamp;
          worker.camera_info_pub->publish(std::move(info_msg));
        }
      }
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), steady_clock, 2000,
                           "Camera serial %u JPEG encoding failed",
                           worker.serial_number);
    }
  }

  if (!need_overlay) {
    return;
  }

  sensor_msgs::msg::Image image_msg;
  image_msg.header.stamp = stamp;
  image_msg.header.frame_id = worker.camera_frame_id;
  image_msg.height = height;
  image_msg.width = width;
  image_msg.encoding = sensor_msgs::image_encodings::BGR8;
  image_msg.is_bigendian = false;
  image_msg.step = row_bytes;

  image_msg.data.resize(static_cast<size_t>(image_msg.height) * image_msg.step);
  for (uint32_t row = 0; row < image_msg.height; ++row) {
    std::memcpy(image_msg.data.data() +
                    static_cast<size_t>(row) * image_msg.step,
                src + static_cast<size_t>(row) * src_step, image_msg.step);
  }

  try {
    drawSkeletonOverlay(worker, image_msg);
  } catch (const cv::Exception &error) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), steady_clock, 2000,
        "Camera serial %u skeleton overlay drawing failed: %s",
        worker.serial_number, error.what());
  } catch (const std::exception &error) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), steady_clock, 2000,
        "Camera serial %u skeleton overlay processing failed: %s",
        worker.serial_number, error.what());
  }

  if (isStopRequested() || !worker.running.load() || !rclcpp::ok()) {
    return;
  }
  worker.overlay_image_pub->publish(std::move(image_msg));
}

double ZedBodyFusionNode::overlayTimestampDeltaSec(
    const sl::Bodies &bodies, const sensor_msgs::msg::Image &image_msg) const {
  const auto bodies_timestamp_ns = bodies.timestamp.getNanoseconds();
  const rclcpp::Time image_stamp(image_msg.header.stamp);
  if (bodies_timestamp_ns == 0 ||
      bodies_timestamp_ns >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      image_stamp.nanoseconds() == 0) {
    return std::numeric_limits<double>::infinity();
  }

  const auto delta_ns =
      image_stamp.nanoseconds() - static_cast<int64_t>(bodies_timestamp_ns);
  return std::abs(static_cast<double>(delta_ns) / 1e9);
}

bool ZedBodyFusionNode::validOverlayPoint(const sl::float2 &keypoint,
                                          const cv::Size &size) const {
  const float x = keypoint[0];
  const float y = keypoint[1];
  return std::isfinite(x) && std::isfinite(y) && x > 0.0f && y > 0.0f &&
         x < static_cast<float>(size.width) &&
         y < static_cast<float>(size.height);
}

cv::Point ZedBodyFusionNode::overlayPoint(const sl::float2 &keypoint) const {
  return cv::Point(static_cast<int>(std::lround(keypoint[0])),
                   static_cast<int>(std::lround(keypoint[1])));
}

void ZedBodyFusionNode::drawOverlayBody(cv::Mat &image,
                                        const sl::BodyData &body,
                                        int8_t body_format) const {
  if (body.confidence < overlay_min_confidence_) {
    return;
  }

  const auto color = colorForId(body.id);
  const auto &keypoints = body.keypoint_2d;
  const auto &bones = bonesForFormat(body_format);
  const auto image_size = image.size();

  for (const auto &bone : bones) {
    if (bone.first < 0 || bone.second < 0 ||
        static_cast<size_t>(bone.first) >= keypoints.size() ||
        static_cast<size_t>(bone.second) >= keypoints.size()) {
      continue;
    }
    const auto &first = keypoints[static_cast<size_t>(bone.first)];
    const auto &second = keypoints[static_cast<size_t>(bone.second)];
    if (!validOverlayPoint(first, image_size) ||
        !validOverlayPoint(second, image_size)) {
      continue;
    }
    cv::line(image, overlayPoint(first), overlayPoint(second), color, 2,
             cv::LINE_AA);
  }

  for (const auto &keypoint : keypoints) {
    if (!validOverlayPoint(keypoint, image_size)) {
      continue;
    }
    cv::circle(image, overlayPoint(keypoint), 4, color, -1, cv::LINE_AA);
  }
}

void ZedBodyFusionNode::drawSkeletonOverlay(
    CameraWorker &worker, sensor_msgs::msg::Image &image_msg) {
  const auto bodies_err = worker.camera.retrieveBodies(worker.overlay_bodies);
  if (bodies_err != sl::ERROR_CODE::SUCCESS) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "Camera serial %u body retrieval for overlay failed: %s",
        worker.serial_number, zedErrorToString(bodies_err).c_str());
  } else if (worker.overlay_bodies.is_new) {
    const double timestamp_delta =
        overlayTimestampDeltaSec(worker.overlay_bodies, image_msg);
    const bool timestamp_ok =
        overlay_max_skeleton_age_sec_ == 0.0 ||
        (std::isfinite(timestamp_delta) &&
         timestamp_delta <= overlay_max_skeleton_age_sec_);
    if (!timestamp_ok) {
      if (std::isfinite(timestamp_delta)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Skipping skeleton overlay for camera serial %u: "
                             "image/body timestamp delta %.3fs "
                             "exceeds %.3fs",
                             worker.serial_number, timestamp_delta,
                             overlay_max_skeleton_age_sec_);
      } else {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                             "Skipping skeleton overlay for camera serial %u: "
                             "invalid image/body timestamp",
                             worker.serial_number);
      }
    } else {
      const auto body_format =
          static_cast<int8_t>(worker.overlay_bodies.body_format);
      cv::Mat image(static_cast<int>(image_msg.height),
                    static_cast<int>(image_msg.width), CV_8UC3,
                    image_msg.data.data(), image_msg.step);
      for (const auto &body : worker.overlay_bodies.body_list) {
        // SEARCHING and TERMINATE are retained SDK tracks, not current camera
        // measurements. Drawing them makes a stale false positive appear to
        // persist even though it is already excluded from fused output.
        if (!isMeasuredBodyTrackingState(body.tracking_state,
                                         sender_tracking_enabled_)) {
          continue;
        }
        drawOverlayBody(image, body, body_format);
      }
    }
  }
}

void ZedBodyFusionNode::configureRuntimeParameters() {
  sender_runtime_params_.detection_confidence_threshold =
      static_cast<float>(confidence_threshold_);
  sender_runtime_params_.skeleton_smoothing = 0.0f;

  fusion_runtime_params_.skeleton_smoothing =
      static_cast<float>(fusion_skeleton_smoothing_);
  fusion_runtime_params_.skeleton_minimum_allowed_camera =
      fusion_minimum_allowed_cameras_;
  fusion_runtime_params_.skeleton_minimum_allowed_keypoints =
      fusion_minimum_allowed_keypoints_;
}

void ZedBodyFusionNode::startCameraPublishers() {
  workers_.reserve(fusion_configs_.size());

  for (size_t idx = 0; idx < fusion_configs_.size(); ++idx) {
    if (isStopRequested()) {
      return;
    }
    auto &config = fusion_configs_[idx];
    config.communication_parameters.setForSharedMemory();

    auto worker = std::make_unique<CameraWorker>();
    worker->config = config;
    worker->serial_number = static_cast<unsigned int>(config.serial_number);

    sl::InitParameters init_params;
    if (input_mode_ == "stream") {
      const auto stream_port = streamPortForConfig(config);
      init_params.input.setFromStream(stream_address_.c_str(),
                                      static_cast<unsigned short>(stream_port));
      RCLCPP_INFO(
          get_logger(),
          "Opening ZED SDK stream %s:%d for calibrated camera serial %u",
          stream_address_.c_str(), stream_port, worker->serial_number);
    } else {
      init_params.input = config.input_type;
      RCLCPP_INFO(get_logger(),
                  "Opening local ZED camera serial %u for Fusion publishing",
                  worker->serial_number);
    }
    init_params.camera_resolution = camera_resolution_;
    init_params.camera_fps = camera_fps_;
    init_params.depth_mode = depth_mode_;
    init_params.coordinate_system = kRosCoordinateSystem;
    init_params.coordinate_units = kRosUnits;
    init_params.sdk_gpu_id = sdk_gpu_id_;
    init_params.sdk_verbose = sdk_verbose_;

    auto err = worker->camera.open(init_params);
    if (err != sl::ERROR_CODE::SUCCESS) {
      throw std::runtime_error("Failed to open ZED camera serial " +
                               std::to_string(worker->serial_number) + ": " +
                               zedErrorToString(err));
    }
    if (isStopRequested()) {
      worker->camera.close();
      return;
    }

    const auto opened_information = worker->camera.getCameraInformation();
    const auto opened_serial = opened_information.serial_number;
    if (opened_serial != worker->serial_number) {
      throw std::runtime_error(
          "ZED source on port " + std::to_string(streamPortForConfig(config)) +
          " reports serial " + std::to_string(opened_serial) + ", expected " +
          std::to_string(worker->serial_number));
    }
    worker->opened_camera_fps = opened_information.camera_configuration.fps;
    worker->opened_image_width =
        opened_information.camera_configuration.resolution.width;
    worker->opened_image_height =
        opened_information.camera_configuration.resolution.height;
    RCLCPP_INFO(get_logger(),
                "Camera serial %u reports an active %zux%zu stream at %d FPS",
                worker->serial_number, worker->opened_image_width,
                worker->opened_image_height, worker->opened_camera_fps);
    if (input_mode_ == "stream" && worker->opened_camera_fps != camera_fps_) {
      RCLCPP_WARN(
          get_logger(),
          "Camera serial %u is streaming at %d FPS, not the requested %d FPS; "
          "restart the remote server with matching stream settings",
          worker->serial_number, worker->opened_camera_fps, camera_fps_);
    }

    worker->camera_name = cameraNameForConfig(config);
    worker->camera_frame_id = cameraFrameForCamera(worker->camera_name);
    configurePerCameraBodyPublishing(*worker);
    configureOverlayPublishing(*worker);
    configureImageAndInfoPublishing(*worker, opened_information);

    sl::PositionalTrackingParameters tracking_params;
    tracking_params.set_as_static = set_as_static_;
    tracking_params.enable_area_memory = false;
    tracking_params.enable_pose_smoothing = false;
    tracking_params.set_gravity_as_origin = true;

    err = worker->camera.enablePositionalTracking(tracking_params);
    if (err != sl::ERROR_CODE::SUCCESS) {
      throw std::runtime_error(
          "Failed to enable positional tracking for camera serial " +
          std::to_string(worker->serial_number) + ": " + zedErrorToString(err));
    }

    sl::BodyTrackingParameters body_params;
    body_params.detection_model = body_model_;
    body_params.body_format = body_format_;
    body_params.enable_tracking = sender_tracking_enabled_;
    // Tracking and fitting belong to Fusion in this architecture. Enabling
    // fitting here would fit every sender skeleton before Fusion fits it again.
    body_params.enable_body_fitting = false;
    body_params.enable_segmentation = false;
    body_params.prediction_timeout_s =
        static_cast<float>(body_prediction_timeout_sec_);
    body_params.allow_reduced_precision_inference =
        allow_reduced_precision_inference_;

    err = worker->camera.enableBodyTracking(body_params);
    if (err != sl::ERROR_CODE::SUCCESS) {
      throw std::runtime_error(
          "Failed to enable body tracking for camera serial " +
          std::to_string(worker->serial_number) + ": " + zedErrorToString(err));
    }
    RCLCPP_INFO(get_logger(),
                "Camera serial %u sender body detection ready (tracking=%s, "
                "fitting=false; Fusion owns tracking/fitting)",
                worker->serial_number,
                sender_tracking_enabled_ ? "true" : "false");

    err =
        worker->camera.setBodyTrackingRuntimeParameters(sender_runtime_params_);
    if (err != sl::ERROR_CODE::SUCCESS) {
      throw std::runtime_error(
          "Failed to set body tracking runtime parameters for camera serial " +
          std::to_string(worker->serial_number) + ": " + zedErrorToString(err));
    }

    err = worker->camera.startPublishing(config.communication_parameters);
    if (err != sl::ERROR_CODE::SUCCESS) {
      throw std::runtime_error(
          "Failed to start Fusion publishing for camera serial " +
          std::to_string(worker->serial_number) + ": " + zedErrorToString(err));
    }

    active_camera_workers_.fetch_add(1, std::memory_order_relaxed);
    worker->running = true;
    worker->thread = std::thread(
        [this, raw_worker = worker.get()]() { runCameraWorker(*raw_worker); });

    workers_.push_back(std::move(worker));
  }
}

void ZedBodyFusionNode::startFusion() {
  sl::InitFusionParameters init_params;
  init_params.coordinate_system = kRosCoordinateSystem;
  init_params.coordinate_units = kRosUnits;
  init_params.sdk_gpu_id = sdk_gpu_id_;
  init_params.verbose = sdk_verbose_ != 0;
  init_params.output_performance_metrics = true;
  init_params.timeout_period_number = 20;

  auto fusion_err = fusion_.init(init_params);
  if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
    throw std::runtime_error("Failed to initialize Fusion: " +
                             fusionErrorToString(fusion_err));
  }
  fusion_started_ = true;

  for (const auto &config : fusion_configs_) {
    sl::CameraIdentifier uuid;
    uuid.sn = static_cast<unsigned int>(config.serial_number);

    fusion_err = fusion_.subscribe(uuid, config.communication_parameters,
                                   config.pose, config.override_gravity);
    if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
      throw std::runtime_error("Failed to subscribe Fusion to camera serial " +
                               std::to_string(config.serial_number) + ": " +
                               fusionErrorToString(fusion_err));
    }

    RCLCPP_INFO(get_logger(), "Fusion subscribed to camera serial %d",
                config.serial_number);
  }

  sl::BodyTrackingFusionParameters body_fusion_params;
  body_fusion_params.enable_tracking = fusion_tracking_enabled_;
  body_fusion_params.enable_body_fitting = body_fitting_enabled_;

  fusion_err = fusion_.enableBodyTracking(body_fusion_params);
  if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
    throw std::runtime_error("Failed to enable Fusion body tracking: " +
                             fusionErrorToString(fusion_err));
  }

  RCLCPP_INFO(get_logger(),
              "ZED body Fusion ready (tracking=%s, fitting=%s); publishing %s "
              "in frame '%s'",
              fusion_tracking_enabled_ ? "true" : "false",
              body_fitting_enabled_ ? "true" : "false",
              pub_bodies_->get_topic_name(), publish_frame_id_.c_str());
}

void ZedBodyFusionNode::runCameraWorker(CameraWorker &worker) {
  rclcpp::Clock steady_clock(RCL_STEADY_TIME);

  while (!isStopRequested() && worker.running.load() && rclcpp::ok()) {
    auto err = worker.camera.grab();
    if (err != sl::ERROR_CODE::SUCCESS) {
      worker.grab_failure_count.fetch_add(1, std::memory_order_relaxed);
      if (err == sl::ERROR_CODE::CORRUPTED_FRAME) {
        worker.corrupted_frame_count.fetch_add(1, std::memory_order_relaxed);
      }
      if (err == sl::ERROR_CODE::CAMERA_NOT_INITIALIZED) {
        RCLCPP_ERROR(get_logger(),
                     "Camera serial %u stream lost (%s); stopping worker",
                     worker.serial_number, zedErrorToString(err).c_str());
        worker.running = false;
        if (active_camera_workers_.fetch_sub(1, std::memory_order_acq_rel) ==
                1 &&
            !isStopRequested()) {
          RCLCPP_ERROR(
              get_logger(),
              "All camera streams lost; shutting down body tracking node");
          fatal_stop_triggered_.store(true, std::memory_order_relaxed);
          if (on_fatal_stop_) {
            on_fatal_stop_();
          }
        }
        break;
      }
      RCLCPP_WARN_THROTTLE(get_logger(), steady_clock, 2000,
                           "Camera serial %u grab failed: %s",
                           worker.serial_number, zedErrorToString(err).c_str());
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } else {
      worker.grab_success_count.fetch_add(1, std::memory_order_relaxed);
      updateCameraGravityRotation(worker);
      publishCameraImages(worker, steady_clock);
    }
  }
}

void ZedBodyFusionNode::processFusion() {
  if (isStopRequested() || !rclcpp::ok()) {
    return;
  }
  auto fusion_err = fusion_.process();
  if (fusion_err == sl::FUSION_ERROR_CODE::NO_NEW_DATA_AVAILABLE) {
    fusion_no_data_count_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
    fusion_process_failure_count_.fetch_add(1, std::memory_order_relaxed);
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Fusion process failed: %s",
                         fusionErrorToString(fusion_err).c_str());
    return;
  }
  fusion_process_success_count_.fetch_add(1, std::memory_order_relaxed);

  if (!camera_transforms_published_) {
    camera_transforms_published_ = publishStaticCameraTransforms();
  }

  sl::Bodies bodies;
  fusion_err =
      fusion_.retrieveBodies(bodies, fusion_runtime_params_,
                             sl::CameraIdentifier(), fusion_reference_frame_);
  if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                         "Fusion retrieveBodies failed: %s",
                         fusionErrorToString(fusion_err).c_str());
    return;
  }
  if (!bodies.is_new) {
    return;
  }

  if (isStopRequested() || !rclcpp::ok()) {
    return;
  }
  refreshRobotPelvisPosition();
  per_camera_bodies_retrieved_this_cycle_ = false;
  geometry_msgs::msg::PoseArray poses_msg;
  auto message =
      toRosMessage(bodies, pub_body_poses_ ? &poses_msg : nullptr);
  recordFusedMessage(!message.objects.empty());
  // Publish poses before skeletons so downstream consumers matching on
  // skeleton callbacks already hold the same-timestamp orientations.
  if (pub_body_poses_) {
    pub_body_poses_->publish(std::move(poses_msg));
  }
  pub_bodies_->publish(std::move(message));
  if (publish_per_camera_skeletons_ &&
      !per_camera_bodies_retrieved_this_cycle_) {
    publishPerCameraBodies();
  }
}

void ZedBodyFusionNode::recordFusedMessage(bool nonempty) {
  fused_message_count_.fetch_add(1, std::memory_order_relaxed);
  if (nonempty) {
    fused_nonempty_message_count_.fetch_add(1, std::memory_order_relaxed);
  }

  const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  const auto previous_ns =
      last_fused_message_steady_ns_.exchange(now_ns, std::memory_order_relaxed);
  if (previous_ns <= 0 || now_ns <= previous_ns) {
    return;
  }

  const auto gap_ns = static_cast<uint64_t>(now_ns - previous_ns);
  auto previous_max = max_fused_message_gap_ns_.load(std::memory_order_relaxed);
  while (gap_ns > previous_max &&
         !max_fused_message_gap_ns_.compare_exchange_weak(
             previous_max, gap_ns, std::memory_order_relaxed,
             std::memory_order_relaxed)) {
  }
}

void ZedBodyFusionNode::publishDiagnostics() {
  if (!diagnostics_pub_ || isStopRequested() || !rclcpp::ok()) {
    return;
  }

  using DiagnosticStatus = diagnostic_msgs::msg::DiagnosticStatus;

  const auto steady_now = std::chrono::steady_clock::now();
  const double sample_duration_sec =
      std::chrono::duration<double>(steady_now - diagnostics_last_sample_at_)
          .count();
  const bool warmup_complete =
      steady_now - diagnostics_started_at_ >= std::chrono::seconds(5);

  const auto fused_message_count =
      fused_message_count_.load(std::memory_order_relaxed);
  const auto nonempty_message_count =
      fused_nonempty_message_count_.load(std::memory_order_relaxed);
  auto maximum_gap_ns =
      max_fused_message_gap_ns_.load(std::memory_order_relaxed);
  const auto last_message_ns =
      last_fused_message_steady_ns_.load(std::memory_order_relaxed);
  const auto steady_now_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          steady_now.time_since_epoch())
          .count();
  if (last_message_ns > 0 && steady_now_ns > last_message_ns) {
    maximum_gap_ns = std::max(
        maximum_gap_ns, static_cast<uint64_t>(steady_now_ns - last_message_ns));
  }
  const double fused_rate_hz =
      sample_duration_sec > 0.0
          ? static_cast<double>(fused_message_count -
                                diagnostics_last_fused_message_count_) /
                sample_duration_sec
          : 0.0;
  const double nonempty_rate_hz =
      sample_duration_sec > 0.0
          ? static_cast<double>(nonempty_message_count -
                                diagnostics_last_nonempty_message_count_) /
                sample_duration_sec
          : 0.0;

  diagnostics_last_sample_at_ = steady_now;
  diagnostics_last_fused_message_count_ = fused_message_count;
  diagnostics_last_nonempty_message_count_ = nonempty_message_count;

  sl::FusionMetrics metrics;
  const auto metrics_error = fusion_.getProcessMetrics(metrics);
  const auto sender_states = fusion_.getSenderState();

  diagnostic_msgs::msg::DiagnosticArray message;
  message.header.stamp = now();
  message.status.reserve(workers_.size() + 1);

  DiagnosticStatus fusion_status;
  fusion_status.name = "zed_fusion/fusion";
  fusion_status.hardware_id = "zed_fusion";
  fusion_status.level = DiagnosticStatus::OK;
  fusion_status.message = "Fusion operating normally";

  addDiagnosticValue(
      fusion_status, "process_success_total",
      fusion_process_success_count_.load(std::memory_order_relaxed));
  addDiagnosticValue(fusion_status, "process_no_data_total",
                     fusion_no_data_count_.load(std::memory_order_relaxed));
  addDiagnosticValue(
      fusion_status, "process_failure_total",
      fusion_process_failure_count_.load(std::memory_order_relaxed));
  addDiagnosticValue(fusion_status, "fused_messages_total",
                     fused_message_count);
  addDiagnosticValue(fusion_status, "fused_nonempty_messages_total",
                     nonempty_message_count);
  addDiagnosticFloat(fusion_status, "fused_message_rate_hz", fused_rate_hz);
  addDiagnosticFloat(fusion_status, "fused_nonempty_rate_hz", nonempty_rate_hz);
  addDiagnosticFloat(fusion_status, "maximum_fused_message_gap_sec",
                     static_cast<double>(maximum_gap_ns) / 1.0e9);

  if (metrics_error == sl::FUSION_ERROR_CODE::SUCCESS) {
    addDiagnosticFloat(fusion_status, "mean_cameras_fused",
                       metrics.mean_camera_fused);
    addDiagnosticFloat(fusion_status, "mean_inter_camera_timestamp_stdev_sec",
                       metrics.mean_stdev_between_camera);
    if (warmup_complete &&
        metrics.mean_camera_fused <
            static_cast<float>(fusion_minimum_allowed_cameras_)) {
      raiseDiagnostic(fusion_status, DiagnosticStatus::WARN,
                      "Too few cameras contributing to Fusion");
    }
  } else {
    addDiagnosticValue(fusion_status, "metrics_error",
                       fusionErrorToString(metrics_error));
    raiseDiagnostic(fusion_status, DiagnosticStatus::WARN,
                    "Fusion performance metrics unavailable");
  }

  message.status.push_back(std::move(fusion_status));

  constexpr double kMaximumCorruptedFrameRatio = 0.001;
  const auto history_cutoff = steady_now - std::chrono::minutes(1);

  for (auto &worker : workers_) {
    DiagnosticStatus camera_status;
    camera_status.name = "zed_fusion/camera/" + worker->camera_name;
    camera_status.hardware_id = std::to_string(worker->serial_number);
    camera_status.level = DiagnosticStatus::OK;
    camera_status.message = "Camera sender operating normally";

    const auto grab_success =
        worker->grab_success_count.load(std::memory_order_relaxed);
    const auto grab_failure =
        worker->grab_failure_count.load(std::memory_order_relaxed);
    const auto corrupted_frames =
        worker->corrupted_frame_count.load(std::memory_order_relaxed);
    const auto total_grabs = grab_success + grab_failure;

    if (worker->diagnostic_grab_history.empty()) {
      worker->diagnostic_grab_history.push_back(
          CameraWorker::GrabCounterSample{diagnostics_started_at_, 0, 0, 0});
    }
    worker->diagnostic_grab_history.push_back(CameraWorker::GrabCounterSample{
        steady_now, grab_success, total_grabs, corrupted_frames});
    while (worker->diagnostic_grab_history.size() > 2 &&
           worker->diagnostic_grab_history[1].timestamp <= history_cutoff) {
      worker->diagnostic_grab_history.pop_front();
    }

    const auto &window_start = worker->diagnostic_grab_history.front();
    const auto window_successful = grab_success - window_start.successful;
    const auto window_grabs = total_grabs - window_start.total;
    const auto window_corrupted = corrupted_frames - window_start.corrupted;
    const double window_duration_sec =
        std::chrono::duration<double>(steady_now - window_start.timestamp)
            .count();
    const double local_grab_rate_hz =
        window_duration_sec > 0.0
            ? static_cast<double>(window_successful) / window_duration_sec
            : 0.0;
    const double corrupted_ratio = window_grabs > 0
                                       ? static_cast<double>(window_corrupted) /
                                             static_cast<double>(window_grabs)
                                       : 0.0;

    addDiagnosticValue(camera_status, "grab_success_total", grab_success);
    addDiagnosticValue(camera_status, "grab_failure_total", grab_failure);
    addDiagnosticValue(camera_status, "corrupted_frames_total",
                       corrupted_frames);
    addDiagnosticValue(camera_status, "opened_stream_width",
                       worker->opened_image_width);
    addDiagnosticValue(camera_status, "opened_stream_height",
                       worker->opened_image_height);
    addDiagnosticValue(camera_status, "opened_stream_fps",
                       worker->opened_camera_fps);
    addDiagnosticValue(camera_status, "requested_camera_fps", camera_fps_);
    addDiagnosticValue(camera_status, "rolling_window_successful_grabs",
                       window_successful);
    addDiagnosticValue(camera_status, "rolling_window_grabs", window_grabs);
    addDiagnosticFloat(camera_status, "rolling_local_grab_rate_hz",
                       local_grab_rate_hz);
    addDiagnosticFloat(camera_status, "rolling_corrupted_frame_ratio",
                       corrupted_ratio);
    addDiagnosticFloat(camera_status, "last_image_retrieval_ms",
                       static_cast<double>(worker->last_image_retrieval_ns.load(
                           std::memory_order_relaxed)) /
                           1.0e6);

    sl::CameraIdentifier identifier(worker->serial_number);
    const auto sender = sender_states.find(identifier);
    if (sender != sender_states.end()) {
      addDiagnosticValue(camera_status, "sender_state",
                         senderErrorToString(sender->second));
      if (warmup_complete && sender->second != sl::SENDER_ERROR_CODE::SUCCESS) {
        const auto level =
            sender->second == sl::SENDER_ERROR_CODE::DISCONNECTED ||
                    sender->second == sl::SENDER_ERROR_CODE::GRAB_ERROR
                ? DiagnosticStatus::ERROR
                : DiagnosticStatus::WARN;
        raiseDiagnostic(camera_status, level,
                        "Fusion sender state is " +
                            senderErrorToString(sender->second));
      }
    } else {
      addDiagnosticValue(camera_status, "sender_state", "UNKNOWN");
      if (warmup_complete) {
        raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                        "Fusion sender state unavailable");
      }
    }

    bool has_camera_metrics = false;
    if (metrics_error == sl::FUSION_ERROR_CODE::SUCCESS) {
      const auto camera_metrics =
          metrics.camera_individual_stats.find(identifier);
      if (camera_metrics != metrics.camera_individual_stats.end() &&
          camera_metrics->second.is_present) {
        has_camera_metrics = true;
        const auto &stats = camera_metrics->second;
        addDiagnosticFloat(camera_status, "received_fps", stats.received_fps);
        addDiagnosticFloat(camera_status, "receive_latency_sec",
                           stats.received_latency);
        addDiagnosticFloat(camera_status, "synchronization_latency_sec",
                           stats.synced_latency);
        addDiagnosticFloat(camera_status, "timestamp_deviation_sec",
                           stats.delta_ts);
        addDiagnosticFloat(camera_status, "body_detection_ratio",
                           stats.ratio_detection);
        const double minimum_sender_fps =
            0.9 * static_cast<double>(worker->opened_camera_fps);
        if (warmup_complete && minimum_sender_fps > 0.0 &&
            stats.received_fps < minimum_sender_fps) {
          raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                          "Fusion sender rate below 90% of opened stream FPS");
        }
      }
    }
    if (!has_camera_metrics && warmup_complete) {
      raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                      "Camera performance metrics unavailable");
    }

    if (warmup_complete && window_grabs > 0 &&
        corrupted_ratio > kMaximumCorruptedFrameRatio) {
      raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                      "Corrupted grabs exceed 0.1% over the rolling minute");
    }
    if (warmup_complete && worker->opened_camera_fps > 0 &&
        local_grab_rate_hz <
            0.9 * static_cast<double>(worker->opened_camera_fps)) {
      raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                      "Local grab rate below 90% of the opened stream FPS");
    }
    if (worker->opened_camera_fps > 0 &&
        worker->opened_camera_fps != camera_fps_) {
      raiseDiagnostic(camera_status, DiagnosticStatus::WARN,
                      "Opened stream FPS does not match requested camera FPS");
    }

    message.status.push_back(std::move(camera_status));
  }

  if (!isStopRequested() && rclcpp::ok()) {
    diagnostics_pub_->publish(std::move(message));
  }
}

void ZedBodyFusionNode::refreshRobotPelvisPosition() {
  robot_pelvis_world_.reset();
  if (!tf_buffer_ || robot_pelvis_frame_.empty() ||
      robot_exclusion_radius_m_ <= 0.0) {
    return;
  }
  try {
    const auto tf = tf_buffer_->lookupTransform(
        publish_frame_id_, robot_pelvis_frame_, tf2::TimePointZero);
    const bool is_static =
        tf.header.stamp.sec == 0 && tf.header.stamp.nanosec == 0;
    if (!is_static && robot_tf_timeout_sec_ > 0.0) {
      const double age_sec =
          (now() - rclcpp::Time(tf.header.stamp, get_clock()->get_clock_type()))
              .seconds();
      if (!std::isfinite(age_sec) || age_sec > robot_tf_timeout_sec_ ||
          age_sec < -0.5) {
        return;
      }
    }
    const auto &t = tf.transform.translation;
    if (std::isfinite(t.x) && std::isfinite(t.y) && std::isfinite(t.z)) {
      robot_pelvis_world_ = std::array<double, 3>{t.x, t.y, t.z};
    }
  } catch (const tf2::TransformException &) {
    // Fail open when robot TF is absent (e.g. standalone camera test without Vicon).
  }
}

bool ZedBodyFusionNode::bodyPassesConfidence(const sl::BodyData &body) const {
  return body.confidence >= static_cast<float>(confidence_threshold_);
}

int ZedBodyFusionNode::validKeypointCount(const sl::BodyData &body) const {
  int count_2d = 0;
  for (const auto &keypoint : body.keypoint_2d) {
    if (std::isfinite(keypoint[0]) && std::isfinite(keypoint[1]) &&
        keypoint[0] >= 0.0f && keypoint[1] >= 0.0f) {
      ++count_2d;
    }
  }

  int count_3d = 0;
  for (const auto &keypoint : body.keypoint) {
    if (std::isfinite(keypoint[0]) && std::isfinite(keypoint[1]) &&
        std::isfinite(keypoint[2])) {
      ++count_3d;
    }
  }

  return std::max(count_2d, count_3d);
}

bool ZedBodyFusionNode::bodyPassesRosFilter(const sl::BodyData &body) const {
  if (!bodyPassesConfidence(body)) {
    return false;
  }
  if (robot_pelvis_world_ &&
      isInsideRobotExclusionCylinder(
          {body.position.x, body.position.y, body.position.z},
          *robot_pelvis_world_, robot_exclusion_radius_m_)) {
    return false;
  }
  if (fusion_minimum_allowed_keypoints_ <= 0) {
    return true;
  }
  return validKeypointCount(body) >= fusion_minimum_allowed_keypoints_;
}

bool ZedBodyFusionNode::bodyPassesMeasuredFilter(
    const sl::BodyData &body, bool tracking_available) const {
  return bodyPassesRosFilter(body) &&
         isMeasuredBodyTrackingState(body.tracking_state, tracking_available);
}

int ZedBodyFusionNode::bestConfidenceIndex(
    const std::vector<sl::BodyData> &bodies) const {
  if (bodies.empty()) {
    return -1;
  }

  int best_index = -1;
  float best_confidence = -1.0f;
  for (size_t idx = 0; idx < bodies.size(); ++idx) {
    const auto &body = bodies[idx];
    if (!bodyPassesMeasuredFilter(body, fusion_tracking_enabled_)) {
      continue;
    }
    if (body.confidence > best_confidence) {
      best_confidence = body.confidence;
      best_index = static_cast<int>(idx);
    }
  }

  return best_index;
}

int ZedBodyFusionNode::bodyIndexById(const std::vector<sl::BodyData> &bodies,
                                     int body_id) const {
  if (body_id < 0) {
    return -1;
  }

  const auto it = std::find_if(
      bodies.begin(), bodies.end(), [this, body_id](const sl::BodyData &body) {
        return body.id == body_id &&
               bodyPassesMeasuredFilter(body, fusion_tracking_enabled_);
      });

  if (it == bodies.end()) {
    return -1;
  }

  return static_cast<int>(std::distance(bodies.begin(), it));
}

int ZedBodyFusionNode::selectedBodyIndex(
    const std::vector<sl::BodyData> &bodies) {
  const int best_index = bestConfidenceIndex(bodies);
  if (best_index < 0) {
    selected_body_id_ = -1;
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return -1;
  }

  const auto &best_body = bodies[static_cast<size_t>(best_index)];
  if (best_body.id < 0) {
    selected_body_id_ = -1;
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return best_index;
  }

  const int current_index = bodyIndexById(bodies, selected_body_id_);
  if (current_index < 0) {
    selected_body_id_ = best_body.id;
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return best_index;
  }

  if (best_body.id == selected_body_id_) {
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return current_index;
  }

  const auto &current_body = bodies[static_cast<size_t>(current_index)];
  const bool best_is_clearly_better =
      best_body.confidence >=
      current_body.confidence + static_cast<float>(single_body_switch_margin_);
  if (!best_is_clearly_better) {
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return current_index;
  }

  if (candidate_body_id_ == best_body.id) {
    ++candidate_switch_count_;
  } else {
    candidate_body_id_ = best_body.id;
    candidate_switch_count_ = 1;
  }

  if (candidate_switch_count_ >= single_body_switch_frames_) {
    selected_body_id_ = best_body.id;
    candidate_body_id_ = -1;
    candidate_switch_count_ = 0;
    return best_index;
  }

  return current_index;
}

void ZedBodyFusionNode::copyBodyToRosObject(const sl::Bodies &bodies,
                                            const sl::BodyData &body,
                                            zed_msgs::msg::Object &object,
                                            bool tracking_available) {
  object.label = "Body_" + std::to_string(body.id);
  object.sublabel = "";
  object.label_id = body.id;
  object.confidence = body.confidence;
  copyVector3(object.position, body.position);
  copyFlat(object.position_covariance, body.position_covariance);
  copyVector3(object.velocity, body.velocity);
  object.tracking_available = tracking_available;
  object.tracking_state = static_cast<int8_t>(body.tracking_state);
  object.action_state = static_cast<int8_t>(body.action_state);

  if (body.bounding_box_2d.size() == 4) {
    copyBox2d(object.bounding_box_2d, body.bounding_box_2d);
  }
  if (body.bounding_box.size() == 8) {
    copyBox3d(object.bounding_box_3d, body.bounding_box);
  }
  copyVector3(object.dimensions_3d, body.dimensions);

  object.body_format = rosBodyFormat(bodies);

  if (body.head_bounding_box_2d.size() == 4) {
    copyBox2d(object.head_bounding_box_2d, body.head_bounding_box_2d);
  }
  if (body.head_bounding_box.size() == 8) {
    copyBox3d(object.head_bounding_box_3d, body.head_bounding_box);
  }
  copyVector3(object.head_position, body.head_position);

  object.skeleton_available = true;
  copySkeleton2d(object.skeleton_2d, body.keypoint_2d);
  copySkeleton3d(object.skeleton_3d, body.keypoint);
}

zed_msgs::msg::ObjectsStamped
ZedBodyFusionNode::toRosMessage(const sl::Bodies &bodies,
                                geometry_msgs::msg::PoseArray *poses_out) {
  return toRosMessage(bodies, publish_frame_id_, single_body_enabled_,
                      fusion_tracking_enabled_, poses_out);
}

zed_msgs::msg::ObjectsStamped ZedBodyFusionNode::toRosMessage(
    const sl::Bodies &bodies, const std::string &frame_id,
    bool apply_single_body_filter, bool tracking_available,
    geometry_msgs::msg::PoseArray *poses_out) {
  zed_msgs::msg::ObjectsStamped msg;
  msg.header.stamp = now();
  msg.header.frame_id = frame_id;
  if (poses_out != nullptr) {
    poses_out->header = msg.header;
    poses_out->poses.clear();
  }

  if (apply_single_body_filter) {
    const auto steady_now = SingleBodyContinuity::Clock::now();
    if (last_single_body_position_at_) {
      const double baseline_age_sec =
          std::chrono::duration<double>(steady_now -
                                        *last_single_body_position_at_)
              .count();
      if (!std::isfinite(baseline_age_sec) || baseline_age_sec < 0.0 ||
          baseline_age_sec > single_body_bridge_timeout_sec_) {
        single_body_continuity_->reset();
        last_single_body_position_.reset();
        last_single_body_position_at_.reset();
        last_single_body_poses_.reset();
      }
    }

    std::optional<zed_msgs::msg::Object> observation;
    std::vector<geometry_msgs::msg::Pose> observation_poses;
    const int selected_index = selectedBodyIndex(bodies.body_list);
    if (selected_index >= 0) {
      const auto &selected_body =
          bodies.body_list[static_cast<size_t>(selected_index)];
      observation.emplace();
      copyBodyToRosObject(bodies, selected_body, *observation,
                          tracking_available);
      if (poses_out != nullptr) {
        observation_poses = extractBodyJointPoses(bodies, selected_body);
      }
    }

    if (observation && !hasFiniteBodyPosition(*observation)) {
      observation.reset();
      observation_poses.clear();
    }

    bool fused_observation_is_suspicious = false;
    if (camera_body_fallback_enabled_ && observation &&
        last_single_body_position_) {
      const double dx = static_cast<double>(observation->position[0]) -
                        (*last_single_body_position_)[0];
      const double dy = static_cast<double>(observation->position[1]) -
                        (*last_single_body_position_)[1];
      const double dz = static_cast<double>(observation->position[2]) -
                        (*last_single_body_position_)[2];
      fused_observation_is_suspicious =
          std::sqrt(dx * dx + dy * dy + dz * dz) > fused_body_max_jump_m_;
    }

    bool using_camera_fallback = false;
    if (camera_body_fallback_enabled_ &&
        (!observation || fused_observation_is_suspicious)) {
      const auto fallback = retrieveCameraBodyFallback();
      if (!observation) {
        observation = fallback;
        using_camera_fallback = fallback.has_value();
        observation_poses.clear();
      } else if (fused_observation_is_suspicious) {
        if (fallback && bodyPositionDistance(*observation, *fallback) <=
                            camera_body_fallback_consensus_distance_m_) {
          // All independent cameras agree with the jump, so it represents a
          // coherent coordinate/person movement rather than a fusion ghost.
        } else {
          observation = fallback;
          using_camera_fallback = fallback.has_value();
          observation_poses.clear();
        }
      }
    }

    if (observation) {
      auto accepted =
          using_camera_fallback
              ? single_body_continuity_->observeFallbackPosition(*observation,
                                                                 steady_now)
              : single_body_continuity_->observe(*observation, steady_now);
      if (hasFiniteBodyPosition(accepted)) {
        last_single_body_position_ = std::array<double, 3>{
            accepted.position[0], accepted.position[1], accepted.position[2]};
        last_single_body_position_at_ = steady_now;
      }
      if (poses_out != nullptr) {
        if (!using_camera_fallback && !observation_poses.empty()) {
          updateRootPosePosition(observation_poses, accepted);
          last_single_body_poses_ = observation_poses;
          poses_out->poses = std::move(observation_poses);
        } else if (using_camera_fallback && last_single_body_poses_) {
          auto held_poses = *last_single_body_poses_;
          updateRootPosePosition(held_poses, accepted);
          poses_out->poses = std::move(held_poses);
        } else if (!using_camera_fallback) {
          last_single_body_poses_.reset();
        }
      }
      msg.objects.push_back(std::move(accepted));
    } else if (const auto bridged =
                   single_body_continuity_->bridge(steady_now)) {
      if (poses_out != nullptr && last_single_body_poses_) {
        auto held_poses = *last_single_body_poses_;
        updateRootPosePosition(held_poses, *bridged);
        poses_out->poses = std::move(held_poses);
      }
      msg.objects.push_back(*bridged);
      if (hasFiniteBodyPosition(*bridged)) {
        last_single_body_position_ = std::array<double, 3>{
            bridged->position[0], bridged->position[1], bridged->position[2]};
        last_single_body_position_at_ = steady_now;
      }
    } else {
      single_body_continuity_->reset();
      last_single_body_position_.reset();
      last_single_body_position_at_.reset();
      last_single_body_poses_.reset();
    }
    return msg;
  }

  const std::size_t stride = orientationJointCount(rosBodyFormat(bodies));
  for (const auto &body : bodies.body_list) {
    if (!bodyPassesRosFilter(body)) {
      continue;
    }
    auto &object = msg.objects.emplace_back();
    copyBodyToRosObject(bodies, body, object, tracking_available);
    if (poses_out != nullptr && stride > 0) {
      auto extracted = extractBodyJointPoses(bodies, body);
      if (extracted.size() == stride) {
        poses_out->poses.insert(poses_out->poses.end(), extracted.begin(),
                                extracted.end());
      } else {
        geometry_msgs::msg::Pose invalid_pose;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        invalid_pose.position.x = nan;
        invalid_pose.position.y = nan;
        invalid_pose.position.z = nan;
        invalid_pose.orientation.x = 0.0;
        invalid_pose.orientation.y = 0.0;
        invalid_pose.orientation.z = 0.0;
        invalid_pose.orientation.w = 0.0;
        poses_out->poses.insert(poses_out->poses.end(), stride, invalid_pose);
      }
    }
  }

  return msg;
}

std::optional<zed_msgs::msg::Object>
ZedBodyFusionNode::retrieveCameraBodyFallback() {
  per_camera_bodies_retrieved_this_cycle_ = true;
  std::vector<zed_msgs::msg::Object> candidates;
  candidates.reserve(workers_.size());

  for (const auto &worker : workers_) {
    sl::CameraIdentifier uuid;
    uuid.sn = worker->serial_number;

    sl::Bodies camera_bodies;
    const auto fusion_err = fusion_.retrieveBodies(
        camera_bodies, fusion_runtime_params_, uuid, fusion_reference_frame_);
    if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Fusion fallback retrieveBodies failed for camera serial %u: %s",
          worker->serial_number, fusionErrorToString(fusion_err).c_str());
      continue;
    }
    if (!camera_bodies.is_new) {
      continue;
    }

    // Per-camera bodies requested from Fusion are already expressed in the
    // common Fusion reference frame, so no additional TF is required.
    const sl::BodyData *best_measured = nullptr;
    for (const auto &body : camera_bodies.body_list) {
      if (!bodyPassesMeasuredFilter(body, sender_tracking_enabled_)) {
        continue;
      }
      if (best_measured == nullptr ||
          body.confidence > best_measured->confidence) {
        best_measured = &body;
      }
    }
    if (best_measured != nullptr) {
      auto &candidate = candidates.emplace_back();
      copyBodyToRosObject(camera_bodies, *best_measured, candidate,
                          sender_tracking_enabled_);
    }

    if (publish_per_camera_skeletons_ && worker->bodies_pub &&
        worker->bodies_pub->get_subscription_count() > 0 &&
        !isStopRequested() && rclcpp::ok()) {
      auto camera_msg = toRosMessage(camera_bodies, publish_frame_id_, false,
                                     sender_tracking_enabled_);
      worker->bodies_pub->publish(std::move(camera_msg));
    }
  }

  const auto selected = selectCameraBodyConsensus(
      candidates,
      static_cast<std::size_t>(camera_body_fallback_minimum_cameras_),
      camera_body_fallback_consensus_distance_m_);
  if (!selected) {
    return std::nullopt;
  }
  return candidates[*selected];
}

void ZedBodyFusionNode::publishPerCameraBodies() {
  for (const auto &worker : workers_) {
    const bool publish_bodies =
        worker->bodies_pub && worker->bodies_pub->get_subscription_count() > 0;
    if (!publish_bodies) {
      continue;
    }

    sl::CameraIdentifier uuid;
    uuid.sn = worker->serial_number;

    sl::Bodies camera_bodies;
    const auto fusion_err = fusion_.retrieveBodies(
        camera_bodies, fusion_runtime_params_, uuid, fusion_reference_frame_);
    if (fusion_err != sl::FUSION_ERROR_CODE::SUCCESS) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "Fusion retrieveBodies failed for camera serial %u: %s",
          worker->serial_number, fusionErrorToString(fusion_err).c_str());
      continue;
    }
    if (!camera_bodies.is_new) {
      continue;
    }

    // Even when retrieving one sender's raw bodies, Fusion expresses
    // coordinates in the requested Fusion reference frame.
    if (isStopRequested() || !rclcpp::ok()) {
      return;
    }
    auto msg = toRosMessage(camera_bodies, publish_frame_id_, false,
                            sender_tracking_enabled_);
    worker->bodies_pub->publish(std::move(msg));
  }
}

void ZedBodyFusionNode::shutdown() {
  if (shutting_down_.exchange(true)) {
    return;
  }

  if (fusion_timer_) {
    fusion_timer_->cancel();
  }
  if (diagnostics_timer_) {
    diagnostics_timer_->cancel();
  }
  tf_listener_.reset();

  for (auto &worker : workers_) {
    worker->running = false;
  }
  for (auto &worker : workers_) {
    if (worker->thread.joinable()) {
      worker->thread.join();
    }
  }

  if (fusion_started_) {
    fusion_.disableBodyTracking();
    fusion_.close();
    fusion_started_ = false;
  }

  for (auto &worker : workers_) {
    worker->camera.stopPublishing();
    worker->camera.disableBodyTracking();
    worker->camera.disablePositionalTracking();
    worker->camera.close();
  }
}

} // namespace zed_launcher
