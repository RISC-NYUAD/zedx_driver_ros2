#include "human_mapping/human_mapping_node.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace human_mapping {
namespace {

const std::vector<std::string> kControlledJoints = {
    "waist_yaw_joint",           "waist_roll_joint",
    "waist_pitch_joint",         "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",  "left_shoulder_yaw_joint",
    "left_elbow_joint",          "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint",
};

constexpr std::array<const char *, 9> kBodyCapsuleNames = {
    "torso",      "left_arm",    "right_arm", "left_shoulder", "right_shoulder",
    "left_thigh", "right_thigh", "left_shin", "right_shin",
};

constexpr double kMinUpperArmM = 0.10;
constexpr double kMaxUpperArmM = 0.65;
constexpr double kMinForearmM = 0.08;
constexpr double kMaxForearmM = 0.60;
// Hips are about 0.2 m apart (0.13 m on a G1-shaped simulated human) and
// shoulders 0.35 m. With centimetres of keypoint noise, a horizontal
// projection shorter than this gives a heading that is wrong by tens of
// degrees: the line is nearly vertical, or a person seen side-on has both
// points detected in almost the same place.
constexpr double kMinHeadingBaselineM = 0.08;

struct Mat3 {
  double m[3][3];
};

Mat3 matMul(const Mat3 &a, const Mat3 &b) {
  Mat3 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] +
                    a.m[i][2] * b.m[2][j];
    }
  }
  return out;
}

Vec3 matVec(const Mat3 &a, const Vec3 &v) {
  return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
          a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
          a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}

Mat3 rotX(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{1.0, 0.0, 0.0}, {0.0, c, -s}, {0.0, s, c}}};
}

Mat3 rotY(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{c, 0.0, s}, {0.0, 1.0, 0.0}, {-s, 0.0, c}}};
}

Mat3 rotZ(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3 rpyMat(double r, double p, double y) {
  return matMul(rotZ(y), matMul(rotY(p), rotX(r)));
}

bool solve4x4(double a[4][4], double b[4], double x[4]) {
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    double best = std::abs(a[col][col]);
    for (int row = col + 1; row < 4; ++row) {
      if (std::abs(a[row][col]) > best) {
        best = std::abs(a[row][col]);
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1e-12) {
      return false;
    }
    if (pivot != col) {
      for (int k = col; k < 4; ++k) {
        std::swap(a[col][k], a[pivot][k]);
      }
      std::swap(b[col], b[pivot]);
    }
    for (int row = col + 1; row < 4; ++row) {
      const double factor = a[row][col] / a[col][col];
      for (int k = col + 1; k < 4; ++k) {
        a[row][k] -= factor * a[col][k];
      }
      b[row] -= factor * b[col];
    }
  }
  for (int row = 3; row >= 0; --row) {
    double sum = b[row];
    for (int k = row + 1; k < 4; ++k) {
      sum -= a[row][k] * x[k];
    }
    x[row] = sum / a[row][row];
    if (!std::isfinite(x[row])) {
      return false;
    }
  }
  return true;
}

bool validPoint(const Vec3 &p) {
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
         norm(p) > kEps;
}

bool validPoint(const std::optional<Vec3> &p) {
  return p.has_value() && validPoint(*p);
}

double smoothingGain(double time_constant_sec, double dt_sec) {
  if (!std::isfinite(dt_sec) || dt_sec <= 0.0) {
    return 0.0;
  }
  dt_sec = std::clamp(dt_sec, 1e-3, 0.5);
  return 1.0 - std::exp(-dt_sec / time_constant_sec);
}

double oneEuroAlpha(double dt_sec, double cutoff_hz) {
  const double r = 2.0 * kPi * cutoff_hz * dt_sec;
  return r / (r + 1.0);
}

Vec3 limitVector(const Vec3 &value, double maximum_norm) {
  const double length = norm(value);
  if (!std::isfinite(length) || !std::isfinite(maximum_norm) ||
      maximum_norm <= 0.0) {
    return {};
  }
  if (length <= maximum_norm || length <= kEps) {
    return value;
  }
  return value * (maximum_norm / length);
}

Vec3 boundedStep(const Vec3 &step, double max_speed_mps, double max_step_m,
                 double dt_sec) {
  if (!std::isfinite(dt_sec) || dt_sec <= 0.0) {
    return {};
  }
  const double speed_limit = max_speed_mps * std::clamp(dt_sec, 1e-3, 0.5);
  return limitVector(step, std::min(speed_limit, max_step_m));
}

// Right-handed torso basis matching G1 torso_link (+X forward, +Y left, +Z up).
struct TorsoFrame {
  Vec3 forward;
  Vec3 left;
  Vec3 up;
};

std::optional<TorsoFrame> buildTorsoFrame(const BodyPoints &points) {
  if (!validPoint(points[kPelvis]) || !validPoint(points[kLeftShoulder]) ||
      !validPoint(points[kRightShoulder])) {
    return std::nullopt;
  }

  const Vec3 pelvis = *points[kPelvis];
  const Vec3 l_sh = *points[kLeftShoulder];
  const Vec3 r_sh = *points[kRightShoulder];

  // Prefer rigid BODY_38/BODY_34 spine keypoints over shoulder midpoint so
  // raising or shrugging one arm does not tilt the torso frame.
  std::optional<Vec3> torso_up;
  if (validPoint(points[kSpine3]) && norm(*points[kSpine3] - pelvis) >= 0.12) {
    torso_up = normalize(*points[kSpine3] - pelvis);
  } else if (validPoint(points[kSpine2]) &&
             norm(*points[kSpine2] - pelvis) >= 0.12) {
    torso_up = normalize(*points[kSpine2] - pelvis);
  } else if (validPoint(points[kNeck]) &&
             norm(*points[kNeck] - pelvis) >= 0.12) {
    torso_up = normalize(*points[kNeck] - pelvis);
  } else {
    torso_up = normalize(0.5 * (l_sh + r_sh) - pelvis);
  }
  if (!torso_up) {
    return std::nullopt;
  }

  const auto shoulder_left = normalize(l_sh - r_sh);
  if (!shoulder_left) {
    return std::nullopt;
  }
  Vec3 raw_left = *shoulder_left;
  if (validPoint(points[kLeftClavicle]) && validPoint(points[kRightClavicle]) &&
      norm(*points[kLeftClavicle] - *points[kRightClavicle]) >= 0.06) {
    if (const auto clav_left =
            normalize(*points[kLeftClavicle] - *points[kRightClavicle])) {
      raw_left = 0.65 * (*clav_left) + 0.35 * (*shoulder_left);
    }
  }
  const auto torso_left =
      normalize(raw_left - (*torso_up) * dot(raw_left, *torso_up));
  if (!torso_left) {
    return std::nullopt;
  }

  const auto torso_forward = normalize(cross(*torso_left, *torso_up));
  if (!torso_forward) {
    return std::nullopt;
  }

  return TorsoFrame{*torso_forward, *torso_left, *torso_up};
}

Vec3 toTorsoFrame(const TorsoFrame &frame, const Vec3 &v) {
  return {dot(frame.forward, v), dot(frame.left, v), dot(frame.up, v)};
}

struct ArmLimits {
  std::array<double, 4> lo;
  std::array<double, 4> hi;
  std::array<double, 4> rest;
};

ArmLimits armLimits(bool is_left) {
  if (is_left) {
    return {{-2.471, -1.271, -2.094, -0.838},
            {2.136, 1.801, 2.094, 1.676},
            {0.0, 0.18, 0.0, 0.87}};
  }
  return {{-2.471, -1.801, -2.094, -0.838},
          {2.136, 1.271, 2.094, 1.676},
          {0.0, -0.18, 0.0, 0.87}};
}

std::array<double, 4> clampArm(const std::array<double, 4> &q,
                               const ArmLimits &lim) {
  std::array<double, 4> out{};
  for (int i = 0; i < 4; ++i) {
    out[i] = std::clamp(q[i], lim.lo[i], lim.hi[i]);
  }
  return out;
}

double armGeomCost(bool is_left, const std::array<double, 4> &q,
                   const Vec3 &u_des, const std::optional<Vec3> &f_des) {
  const auto [u, f] = g1ArmUnitVectors(is_left, q[0], q[1], q[2], q[3]);
  const Vec3 du = u - u_des;
  double cost = dot(du, du);
  if (f_des) {
    const Vec3 df = f - *f_des;
    cost += dot(df, df);
  }
  return cost;
}

std::array<double, 4> runArmLM(bool is_left, std::array<double, 4> q,
                               const Vec3 &u_des,
                               const std::optional<Vec3> &f_des,
                               const ArmLimits &lim,
                               const std::array<double, 4> *q_prev,
                               int max_iters) {
  // Tiny rest pull keeps straight-arm shoulder_yaw well-conditioned; continuity
  // prevents branch flips across T-pose and overhead transitions.
  constexpr std::array<double, 4> kWReg{2e-4, 2e-4, 2e-3, 2e-4};
  constexpr std::array<double, 4> kWCont{0.040, 0.020, 0.030, 0.010};
  constexpr double kFdEps = 1e-5;

  auto total_cost = [&](const std::array<double, 4> &cand) {
    double c = armGeomCost(is_left, cand, u_des, f_des);
    for (int i = 0; i < 4; ++i) {
      const double dr = cand[i] - lim.rest[i];
      c += kWReg[i] * dr * dr;
      if (q_prev) {
        const double dp = cand[i] - (*q_prev)[i];
        c += kWCont[i] * dp * dp;
      }
    }
    return c;
  };

  q = clampArm(q, lim);
  double cost = total_cost(q);
  double lambda = 1e-3;

  for (int iter = 0; iter < max_iters; ++iter) {
    const auto [u0, f0] = g1ArmUnitVectors(is_left, q[0], q[1], q[2], q[3]);
    double r[6] = {u0.x - u_des.x, u0.y - u_des.y, u0.z - u_des.z, 0.0, 0.0,
                   0.0};
    if (f_des) {
      r[3] = f0.x - f_des->x;
      r[4] = f0.y - f_des->y;
      r[5] = f0.z - f_des->z;
    }

    double J[6][4]{};
    for (int j = 0; j < 4; ++j) {
      std::array<double, 4> qp = q;
      std::array<double, 4> qm = q;
      qp[j] += kFdEps;
      qm[j] -= kFdEps;
      const auto [up, fp] =
          g1ArmUnitVectors(is_left, qp[0], qp[1], qp[2], qp[3]);
      const auto [um, fm] =
          g1ArmUnitVectors(is_left, qm[0], qm[1], qm[2], qm[3]);
      const double inv = 0.5 / kFdEps;
      J[0][j] = (up.x - um.x) * inv;
      J[1][j] = (up.y - um.y) * inv;
      J[2][j] = (up.z - um.z) * inv;
      if (f_des) {
        J[3][j] = (fp.x - fm.x) * inv;
        J[4][j] = (fp.y - fm.y) * inv;
        J[5][j] = (fp.z - fm.z) * inv;
      }
    }

    double H[4][4]{};
    double g[4]{};
    const int rows = f_des ? 6 : 3;
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        double s = 0.0;
        for (int k = 0; k < rows; ++k) {
          s += J[k][i] * J[k][j];
        }
        H[i][j] = s;
      }
      double gi = 0.0;
      for (int k = 0; k < rows; ++k) {
        gi += J[k][i] * r[k];
      }
      H[i][i] += kWReg[i] + lambda;
      gi += kWReg[i] * (q[i] - lim.rest[i]);
      if (q_prev) {
        H[i][i] += kWCont[i];
        gi += kWCont[i] * (q[i] - (*q_prev)[i]);
      }
      g[i] = -gi;
    }

    double dq[4]{};
    if (!solve4x4(H, g, dq)) {
      lambda = std::min(1e3, lambda * 5.0);
      continue;
    }

    std::array<double, 4> cand{};
    double max_step = 0.0;
    for (int i = 0; i < 4; ++i) {
      cand[i] = std::clamp(q[i] + dq[i], lim.lo[i], lim.hi[i]);
      max_step = std::max(max_step, std::abs(cand[i] - q[i]));
    }
    const double cand_cost = total_cost(cand);
    if (cand_cost < cost) {
      q = cand;
      cost = cand_cost;
      lambda = std::max(1e-6, lambda * 0.3);
      if (max_step < 1e-6) {
        break;
      }
    } else {
      lambda = std::min(1e3, lambda * 5.0);
      if (lambda >= 1e3) {
        break;
      }
    }
  }
  return q;
}

std::array<double, 4> solveArmIK(bool is_left, const Vec3 &u_des,
                                 const std::optional<Vec3> &f_des,
                                 const std::array<double, 4> *q_prev) {
  const ArmLimits lim = armLimits(is_left);
  double q_e_init = 0.87;
  if (f_des) {
    const double flex = std::acos(std::clamp(dot(u_des, *f_des), -1.0, 1.0));
    q_e_init = std::clamp(1.385 - flex, lim.lo[3], lim.hi[3]);
  }
  const double side = is_left ? 1.0 : -1.0;
  const std::array<double, 4> analytical{
      std::atan2(-u_des.x, -u_des.z),
      std::asin(std::clamp(u_des.y, -1.0, 1.0)),
      0.0,
      q_e_init,
  };

  std::array<double, 4> best{};
  double best_geom = 1e9;
  if (q_prev) {
    best = runArmLM(is_left, *q_prev, u_des, f_des, lim, q_prev, 12);
    best_geom = armGeomCost(is_left, best, u_des, f_des);
    if (best_geom <= 0.08) {
      return best;
    }
  }

  // Global multi-start when unseeded or warm solve is stuck in a local minimum.
  const std::array<std::array<double, 4>, 4> seeds{{
      analytical,
      {-1.5, side * 0.35, 0.0, q_e_init},
      {0.0, side * 1.2, 0.0, q_e_init},
      {0.35, side * 0.18, 0.0, q_e_init},
  }};
  std::array<double, 4> global_best = best;
  double global_geom = 1e9;
  for (const auto &seed : seeds) {
    const auto sol = runArmLM(is_left, seed, u_des, f_des, lim, nullptr, 18);
    const double g = armGeomCost(is_left, sol, u_des, f_des);
    if (g < global_geom) {
      global_geom = g;
      global_best = sol;
    }
  }
  if (!q_prev || global_geom < 0.35 * best_geom) {
    return global_best;
  }
  return best;
}

// Heading of a body whose left-to-right line runs between the two points.
std::optional<double> lineHeadingYaw(const std::optional<Vec3> &left,
                                     const std::optional<Vec3> &right) {
  if (!validPoint(left) || !validPoint(right)) {
    return std::nullopt;
  }
  // up x right has no vertical component, so it is already the horizontal
  // forward direction.
  const Vec3 forward = cross(Vec3{0.0, 0.0, 1.0}, *right - *left);
  const double length = norm(forward);
  if (!std::isfinite(length) || length < kMinHeadingBaselineM) {
    return std::nullopt;
  }
  return std::atan2(forward.y, forward.x);
}

std::array<double, kNumJoints> vectorToArray(const std::vector<double> &values,
                                             const std::string &name) {
  if (values.size() != kNumJoints) {
    throw std::runtime_error("Parameter '" + name + "' must contain " +
                             std::to_string(kNumJoints) + " values");
  }

  std::array<double, kNumJoints> out{};
  std::copy(values.begin(), values.end(), out.begin());
  return out;
}

} // namespace

bool isCircularJoint(std::size_t index) {
  return index == jointIndex(JointIndex::WaistYaw) ||
         index == jointIndex(JointIndex::LeftShoulderYaw) ||
         index == jointIndex(JointIndex::RightShoulderYaw);
}

double wrapAngle(double angle) {
  return std::atan2(std::sin(angle), std::cos(angle));
}

SkeletonBodyFormat decodeBodyFormat(int body_format) {
  switch (body_format) {
  case 0:
  case 18:
    return SkeletonBodyFormat::Body18;
  case 1:
  case 34:
    return SkeletonBodyFormat::Body34;
  case 2:
  case 38:
    return SkeletonBodyFormat::Body38;
  default:
    return SkeletonBodyFormat::Unsupported;
  }
}

std::size_t bodyFormatKeypointCount(SkeletonBodyFormat body_format) {
  switch (body_format) {
  case SkeletonBodyFormat::Body18:
    return 18;
  case SkeletonBodyFormat::Body34:
    return 34;
  case SkeletonBodyFormat::Body38:
    return 38;
  case SkeletonBodyFormat::Unsupported:
    return 0;
  }
  return 0;
}

bool bodyFormatSupportsCapsules(int body_format) {
  return decodeBodyFormat(body_format) != SkeletonBodyFormat::Unsupported;
}

bool bodyFormatSupportsJointAngles(int body_format) {
  // estimateJointAngles reads only the pelvis, hips, shoulders, elbows and
  // wrists, which canonicalBodyPoints fills for every supported format.
  return decodeBodyFormat(body_format) != SkeletonBodyFormat::Unsupported;
}

BodyTrackingQuality bodyTrackingQuality(const Object &obj) {
  // ZED tracking states: OFF=0, OK=1, SEARCHING=2, TERMINATE=3. When
  // positional tracking is disabled, OFF observations are still measured
  // camera-frame skeletons and remain usable.
  if (obj.tracking_state == 1 ||
      (obj.tracking_state == 0 && !obj.tracking_available)) {
    return BodyTrackingQuality::Measured;
  }
  if (obj.tracking_state == 2) {
    return BodyTrackingQuality::Predicted;
  }
  return BodyTrackingQuality::Invalid;
}

StickyBodySelector::StickyBodySelector(double switch_margin, int switch_frames)
    : switch_margin_(switch_margin), switch_frames_(switch_frames) {
  if (!std::isfinite(switch_margin_) || switch_margin_ < 0.0) {
    throw std::invalid_argument(
        "Body selection switch margin must be finite and non-negative");
  }
  if (switch_frames_ < 1) {
    throw std::invalid_argument(
        "Body selection switch frames must be at least 1");
  }
}

int StickyBodySelector::select(const std::vector<BodyCandidate> &candidates) {
  if (candidates.empty()) {
    clearChallenger();
    return -1;
  }

  // The first of equally confident bodies wins, as it did before selection
  // became sticky.
  auto best_excluding = [&](int excluded) {
    int best = -1;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const int index = static_cast<int>(i);
      if (index == excluded) {
        continue;
      }
      if (best < 0 || candidates[i].confidence > candidates[best].confidence) {
        best = index;
      }
    }
    return best;
  };
  auto hold = [&](int index) {
    const int label_id = candidates[index].label_id;
    current_id_ = label_id >= 0 ? std::optional<int>(label_id) : std::nullopt;
    clearChallenger();
    return index;
  };

  int current = -1;
  if (current_id_) {
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (candidates[i].label_id == *current_id_) {
        current = static_cast<int>(i);
        break;
      }
    }
  }
  if (current < 0) {
    return hold(best_excluding(-1));
  }

  const int challenger = best_excluding(current);
  if (challenger < 0 || candidates[challenger].confidence <
                            candidates[current].confidence + switch_margin_) {
    clearChallenger();
    return current;
  }

  const int challenger_id = candidates[challenger].label_id;
  if (challenger_id_ && *challenger_id_ == challenger_id) {
    ++challenger_frames_;
  } else {
    challenger_id_ = challenger_id;
    challenger_frames_ = 1;
  }
  if (challenger_frames_ >= switch_frames_) {
    return hold(challenger);
  }
  return current;
}

void StickyBodySelector::reset() {
  current_id_.reset();
  clearChallenger();
}

const std::optional<int> &StickyBodySelector::currentId() const {
  return current_id_;
}

void StickyBodySelector::clearChallenger() {
  challenger_id_.reset();
  challenger_frames_ = 0;
}

BodyPoints canonicalBodyPoints(const Object &obj) {
  BodyPoints points{};

  auto copy = [&](int destination, int source) {
    if (source < 0 ||
        static_cast<std::size_t>(source) >= obj.skeleton_3d.keypoints.size()) {
      return;
    }
    const auto &kp = obj.skeleton_3d.keypoints[source].kp;
    const Vec3 point{static_cast<double>(kp[0]), static_cast<double>(kp[1]),
                     static_cast<double>(kp[2])};
    if (validPoint(point)) {
      points[destination] = point;
    }
  };

  switch (decodeBodyFormat(obj.body_format)) {
  case SkeletonBodyFormat::Body18:
    // BODY_18 has no pelvis joint. All canonical segments remain the same;
    // the midpoint of the two tracked hips is the anatomical pelvis proxy.
    copy(kNeck, 1);
    copy(kRightShoulder, 2);
    copy(kRightElbow, 3);
    copy(kRightWrist, 4);
    copy(kLeftShoulder, 5);
    copy(kLeftElbow, 6);
    copy(kLeftWrist, 7);
    copy(kRightHip, 8);
    copy(kRightKnee, 9);
    copy(kRightAnkle, 10);
    copy(kLeftHip, 11);
    copy(kLeftKnee, 12);
    copy(kLeftAnkle, 13);
    if (validPoint(points[kLeftHip]) && validPoint(points[kRightHip])) {
      points[kPelvis] = 0.5 * (*points[kLeftHip] + *points[kRightHip]);
    }
    break;

  case SkeletonBodyFormat::Body34:
    copy(kPelvis, 0);
    copy(kSpine1, 1);
    copy(kSpine2, 2);
    copy(kNeck, 3);
    copy(kLeftClavicle, 4);
    copy(kLeftShoulder, 5);
    copy(kLeftElbow, 6);
    copy(kLeftWrist, 7);
    copy(kRightClavicle, 11);
    copy(kRightShoulder, 12);
    copy(kRightElbow, 13);
    copy(kRightWrist, 14);
    copy(kLeftHip, 18);
    copy(kLeftKnee, 19);
    copy(kLeftAnkle, 20);
    copy(kRightHip, 22);
    copy(kRightKnee, 23);
    copy(kRightAnkle, 24);
    break;

  case SkeletonBodyFormat::Body38:
    for (std::size_t index = 0; index < kNumBody38Points; ++index) {
      copy(static_cast<int>(index), static_cast<int>(index));
    }
    break;

  case SkeletonBodyFormat::Unsupported:
    break;
  }

  return points;
}

std::pair<Vec3, Vec3> g1ArmUnitVectors(bool is_left, double shoulder_pitch,
                                       double shoulder_roll,
                                       double shoulder_yaw, double elbow) {
  // Exact URDF link transforms matching g1_cbf/jax_kinematics.py.
  const double s = is_left ? 1.0 : -1.0;
  const Mat3 r_t_sp = rpyMat(s * 0.27931, 5.49e-5, -s * 1.9159e-4);
  const Mat3 r_sp_sr = rotX(-s * 0.27925);
  const Vec3 t_sr_sy{0.0, s * 0.00624, -0.1032};
  const Vec3 t_sy_el{0.015783, 0.0, -0.080518};
  const Vec3 t_el_wr{0.100, s * 0.00188791, -0.010};

  const Mat3 r_sr =
      matMul(matMul(r_t_sp, rotY(shoulder_pitch)),
             matMul(r_sp_sr, rotX(shoulder_roll)));
  const Mat3 r_sy = matMul(r_sr, rotZ(shoulder_yaw));
  const Vec3 p_el = matVec(r_sr, t_sr_sy) + matVec(r_sy, t_sy_el);
  const Mat3 r_el = matMul(r_sy, rotY(elbow));
  return {normalizeOr(p_el, {0.0, 0.0, -1.0}),
          normalizeOr(matVec(r_el, t_el_wr), {1.0, 0.0, 0.0})};
}

JointAngles estimateJointAngles(
    const BodyPoints &points,
    const std::array<double, kNumJoints> *q_seed) {
  JointAngles result;
  auto set = [&](std::size_t index, double value) {
    if (std::isfinite(value)) {
      result.values[index] = value;
      result.valid[index] = true;
    }
  };

  const auto torso_frame = buildTorsoFrame(points);
  if (!torso_frame) {
    return result;
  }

  // Exact intrinsic Z-X-Y waist decomposition (waist_yaw -> waist_roll -> waist_pitch).
  const Vec3 pelvis_up{0.0, 0.0, 1.0};
  std::optional<Vec3> pelvis_left;
  bool has_hip_yaw = false;
  if (validPoint(points[kLeftHip]) && validPoint(points[kRightHip])) {
    Vec3 hip_left = *points[kLeftHip] - *points[kRightHip];
    hip_left.z = 0.0;
    if (norm(hip_left) >= kMinHeadingBaselineM) {
      pelvis_left = normalize(hip_left);
      has_hip_yaw = pelvis_left.has_value();
    }
  }
  if (!pelvis_left) {
    Vec3 horiz_torso = torso_frame->left;
    horiz_torso.z = 0.0;
    pelvis_left = normalize(horiz_torso);
  }
  if (pelvis_left) {
    if (const auto pelvis_fwd = normalize(cross(*pelvis_left, pelvis_up))) {
      const double r01 = dot(*pelvis_fwd, torso_frame->left);
      const double r11 = dot(*pelvis_left, torso_frame->left);
      const double r20 = dot(pelvis_up, torso_frame->forward);
      const double r21 = dot(pelvis_up, torso_frame->left);
      const double r22 = dot(pelvis_up, torso_frame->up);
      if (has_hip_yaw) {
        set(jointIndex(JointIndex::WaistYaw), std::atan2(-r01, r11));
      }
      set(jointIndex(JointIndex::WaistRoll),
          std::asin(std::clamp(r21, -1.0, 1.0)));
      set(jointIndex(JointIndex::WaistPitch), std::atan2(-r20, r22));
    }
  }

  auto estimate_arm = [&](int shoulder_idx, int elbow_idx, int wrist_idx,
                          bool is_left) {
    if (!validPoint(points[elbow_idx])) {
      return;
    }
    const Vec3 upper = *points[elbow_idx] - *points[shoulder_idx];
    const double upper_len = norm(upper);
    if (!std::isfinite(upper_len) || upper_len < kMinUpperArmM ||
        upper_len > kMaxUpperArmM) {
      return;
    }
    const Vec3 u_des = toTorsoFrame(*torso_frame, upper * (1.0 / upper_len));

    std::optional<Vec3> f_des;
    if (validPoint(points[wrist_idx])) {
      const Vec3 forearm = *points[wrist_idx] - *points[elbow_idx];
      const double fore_len = norm(forearm);
      if (std::isfinite(fore_len) && fore_len >= kMinForearmM &&
          fore_len <= kMaxForearmM) {
        f_des = toTorsoFrame(*torso_frame, forearm * (1.0 / fore_len));
      }
    }

    const std::size_t base = jointIndex(
        is_left ? JointIndex::LeftShoulderPitch : JointIndex::RightShoulderPitch);
    std::array<double, 4> seed_buf{};
    const std::array<double, 4> *arm_seed = nullptr;
    if (q_seed) {
      seed_buf = {(*q_seed)[base], (*q_seed)[base + 1], (*q_seed)[base + 2],
                  (*q_seed)[base + 3]};
      arm_seed = &seed_buf;
    }

    const auto q_arm = solveArmIK(is_left, u_des, f_des, arm_seed);
    set(base + 0, q_arm[0]);
    set(base + 1, q_arm[1]);
    if (f_des || arm_seed) {
      set(base + 2, q_arm[2]);
      set(base + 3, q_arm[3]);
    }
  };

  estimate_arm(kLeftShoulder, kLeftElbow, kLeftWrist, true);
  estimate_arm(kRightShoulder, kRightElbow, kRightWrist, false);
  return result;
}

std::optional<double> estimateHeadingYaw(const BodyPoints &points) {
  if (validPoint(points[kLeftHip]) && validPoint(points[kRightHip])) {
    return lineHeadingYaw(points[kLeftHip], points[kRightHip]);
  }
  return lineHeadingYaw(points[kLeftShoulder], points[kRightShoulder]);
}

std::optional<double> HeadingEstimator::update(const BodyPoints &points) {
  const auto shoulders =
      lineHeadingYaw(points[kLeftShoulder], points[kRightShoulder]);
  if (validPoint(points[kLeftHip]) && validPoint(points[kRightHip])) {
    const auto hips = lineHeadingYaw(points[kLeftHip], points[kRightHip]);
    if (hips && shoulders) {
      twist_ = wrapAngle(*shoulders - *hips);
    }
    return hips;
  }
  if (!shoulders) {
    return std::nullopt;
  }
  return wrapAngle(*shoulders - twist_.value_or(0.0));
}

void HeadingEstimator::reset() { twist_.reset(); }

HeadingFilter::HeadingFilter(double alpha, double max_step, int confirm_frames)
    : alpha_(alpha), max_step_(max_step), confirm_frames_(confirm_frames) {
  if (!std::isfinite(alpha_) || alpha_ <= 0.0 || alpha_ > 1.0) {
    throw std::invalid_argument("Heading EMA alpha must be in (0, 1]");
  }
  if (!std::isfinite(max_step_) || max_step_ <= 0.0) {
    throw std::invalid_argument("Heading max step must be finite and positive");
  }
  if (confirm_frames_ < 1) {
    throw std::invalid_argument("Heading confirm frames must be at least 1");
  }
}

std::optional<double> HeadingFilter::update(double yaw) {
  yaw = wrapAngle(yaw);
  if (!value_) {
    value_ = yaw;
    return value_;
  }

  const double step = wrapAngle(yaw - *value_);
  if (std::abs(step) <= max_step_) {
    clearPending();
    value_ = wrapAngle(*value_ + alpha_ * step);
    return value_;
  }

  if (pending_ && std::abs(wrapAngle(yaw - *pending_)) <= max_step_) {
    ++pending_frames_;
  } else {
    pending_frames_ = 1;
  }
  pending_ = yaw;
  if (pending_frames_ < confirm_frames_) {
    return std::nullopt;
  }
  clearPending();
  value_ = yaw;
  return value_;
}

void HeadingFilter::reset() {
  value_.reset();
  clearPending();
}

const std::optional<double> &HeadingFilter::value() const { return value_; }

void HeadingFilter::clearPending() {
  pending_.reset();
  pending_frames_ = 0;
}

std::vector<CapsuleData> buildBodyCapsules(const BodyPoints &points,
                                           const BodyCapsuleConfig &config) {
  std::vector<CapsuleData> capsules;

  auto add = [&](const std::string &name, int a_idx, int b_idx, double radius) {
    const auto &a = points[a_idx];
    const auto &b = points[b_idx];
    if (validPoint(a) && validPoint(b)) {
      capsules.push_back({name, *a, *b, radius * config.radius_scale});
    }
  };

  add("torso", kPelvis, kNeck, config.torso_radius);
  add("left_arm", kLeftElbow, kLeftWrist, config.arm_radius);
  add("right_arm", kRightElbow, kRightWrist, config.arm_radius);
  add("left_shoulder", kLeftShoulder, kLeftElbow, config.shoulder_radius);
  add("right_shoulder", kRightShoulder, kRightElbow, config.shoulder_radius);
  add("left_thigh", kLeftHip, kLeftKnee, config.thigh_radius);
  add("right_thigh", kRightHip, kRightKnee, config.thigh_radius);
  add("left_shin", kLeftKnee, kLeftAnkle, config.shin_radius);
  add("right_shin", kRightKnee, kRightAnkle, config.shin_radius);

  return capsules;
}

CapsuleAnatomyFilter::CapsuleAnatomyFilter(double max_length_change_fraction,
                                           double missing_hold_sec)
    : max_length_change_fraction_(max_length_change_fraction),
      missing_hold_sec_(missing_hold_sec) {
  if (!std::isfinite(max_length_change_fraction_) ||
      max_length_change_fraction_ < 0.0 || max_length_change_fraction_ > 1.0) {
    throw std::invalid_argument(
        "Capsule max length change fraction must be in [0, 1]");
  }
  if (!std::isfinite(missing_hold_sec_) || missing_hold_sec_ < 0.0) {
    throw std::invalid_argument(
        "Capsule missing hold duration must be finite and non-negative");
  }
}

std::vector<CapsuleData>
CapsuleAnatomyFilter::update(const std::vector<CapsuleData> &candidates,
                             const std::optional<Vec3> &body_root,
                             std::optional<int64_t> observation_ns) {
  if (body_root && previous_body_root_) {
    const Vec3 root_delta = *body_root - *previous_body_root_;
    for (auto &[name, capsule] : previous_) {
      (void)name;
      capsule.a = capsule.a + root_delta;
      capsule.b = capsule.b + root_delta;
    }
  }
  if (body_root) {
    previous_body_root_ = body_root;
  }

  std::unordered_map<std::string, const CapsuleData *> by_name;
  by_name.reserve(candidates.size());
  for (const auto &candidate : candidates) {
    by_name[candidate.name] = &candidate;
  }

  std::vector<CapsuleData> filtered;
  filtered.reserve(kBodyCapsuleNames.size());
  for (const char *name : kBodyCapsuleNames) {
    const auto candidate = by_name.find(name);
    auto previous = previous_.find(name);
    if (candidate != by_name.end() && plausible(*candidate->second)) {
      previous_[name] = *candidate->second;
      if (observation_ns) {
        last_accepted_ns_[name] = *observation_ns;
      }
      filtered.push_back(*candidate->second);
      continue;
    }

    if (previous == previous_.end()) {
      continue;
    }

    // A present but anatomically implausible segment is not a dropout. Keep
    // its last plausible root-relative shape until the continuously bounded
    // point filter brings the candidate back inside the length limits.
    if (candidate != by_name.end()) {
      filtered.push_back(previous->second);
      continue;
    }

    bool within_hold = true;
    if (observation_ns) {
      const auto last_accepted = last_accepted_ns_.find(name);
      within_hold =
          last_accepted != last_accepted_ns_.end() &&
          *observation_ns >= last_accepted->second &&
          static_cast<double>(*observation_ns - last_accepted->second) * 1e-9 <=
              missing_hold_sec_;
    }
    if (within_hold) {
      filtered.push_back(previous->second);
    } else {
      previous_.erase(previous);
      last_accepted_ns_.erase(name);
    }
  }
  return filtered;
}

void CapsuleAnatomyFilter::reset() {
  previous_.clear();
  last_accepted_ns_.clear();
  previous_body_root_.reset();
}

bool CapsuleAnatomyFilter::plausible(const CapsuleData &candidate) const {
  const double length = norm(candidate.a - candidate.b);
  if (!std::isfinite(length)) {
    return false;
  }

  double minimum_length = 0.05;
  double maximum_length = 1.0;
  if (candidate.name == "torso") {
    minimum_length = 0.20;
  } else if (candidate.name == "left_arm" || candidate.name == "right_arm" ||
             candidate.name == "left_shoulder" ||
             candidate.name == "right_shoulder") {
    minimum_length = 0.08;
    maximum_length = 0.65;
  } else if (candidate.name == "left_thigh" ||
             candidate.name == "right_thigh" || candidate.name == "left_shin" ||
             candidate.name == "right_shin") {
    minimum_length = 0.12;
    maximum_length = 0.90;
  }
  if (length < minimum_length || length > maximum_length) {
    return false;
  }

  const auto previous = previous_.find(candidate.name);
  if (previous == previous_.end()) {
    return true;
  }
  const double previous_length = norm(previous->second.a - previous->second.b);
  const double minimum_change =
      previous_length * (1.0 - max_length_change_fraction_);
  const double maximum_change =
      previous_length * (1.0 + max_length_change_fraction_);
  return length >= minimum_change && length <= maximum_change;
}

bool hasUsableObservation(const JointAngles &angles,
                          const std::vector<CapsuleData> &capsules) {
  if (!capsules.empty()) {
    return true;
  }
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    if (angles.valid[i] && std::isfinite(angles.values[i])) {
      return true;
    }
  }
  return false;
}

TimeAwarePointFilter::TimeAwarePointFilter(double time_constant_sec,
                                           double max_speed_mps,
                                           double max_step_m)
    : time_constant_sec_(time_constant_sec), max_speed_mps_(max_speed_mps),
      max_step_m_(max_step_m) {
  if (!std::isfinite(time_constant_sec_) || time_constant_sec_ <= 0.0 ||
      !std::isfinite(max_speed_mps_) || max_speed_mps_ <= 0.0 ||
      !std::isfinite(max_step_m_) || max_step_m_ <= 0.0) {
    throw std::invalid_argument(
        "Point filter time constant, speed and step limits must be finite and "
        "positive");
  }
}

Vec3 TimeAwarePointFilter::update(const Vec3 &measurement, double dt_sec) {
  if (!value_) {
    value_ = measurement;
    return *value_;
  }

  const Vec3 correction =
      (measurement - *value_) * smoothingGain(time_constant_sec_, dt_sec);
  value_ =
      *value_ + boundedStep(correction, max_speed_mps_, max_step_m_, dt_sec);
  return *value_;
}

void TimeAwarePointFilter::reset() { value_.reset(); }

const std::optional<Vec3> &TimeAwarePointFilter::value() const {
  return value_;
}

RootRelativeBodyFilter::RootRelativeBodyFilter(
    double root_position_time_constant_sec,
    double root_velocity_time_constant_sec,
    double relative_position_time_constant_sec, double root_max_speed_mps,
    double relative_max_speed_mps, double root_max_step_m,
    double relative_max_step_m, double velocity_decay_time_constant_sec,
    double missing_point_hold_sec, double prediction_timeout_sec,
    double root_jump_distance_m, int root_jump_confirm_frames)
    : root_position_time_constant_sec_(root_position_time_constant_sec),
      root_velocity_time_constant_sec_(root_velocity_time_constant_sec),
      root_max_speed_mps_(root_max_speed_mps),
      root_max_step_m_(root_max_step_m),
      velocity_decay_time_constant_sec_(velocity_decay_time_constant_sec),
      missing_point_hold_sec_(missing_point_hold_sec),
      prediction_timeout_sec_(prediction_timeout_sec),
      root_jump_distance_m_(root_jump_distance_m),
      root_jump_confirm_frames_(root_jump_confirm_frames) {
  if (!std::isfinite(root_position_time_constant_sec_) ||
      root_position_time_constant_sec_ <= 0.0 ||
      !std::isfinite(root_velocity_time_constant_sec_) ||
      root_velocity_time_constant_sec_ <= 0.0 ||
      !std::isfinite(root_max_speed_mps_) || root_max_speed_mps_ <= 0.0 ||
      !std::isfinite(root_max_step_m_) || root_max_step_m_ <= 0.0 ||
      !std::isfinite(velocity_decay_time_constant_sec_) ||
      velocity_decay_time_constant_sec_ <= 0.0 ||
      !std::isfinite(missing_point_hold_sec_) ||
      missing_point_hold_sec_ < 0.0 ||
      !std::isfinite(prediction_timeout_sec_) ||
      prediction_timeout_sec_ < 0.0 || !std::isfinite(root_jump_distance_m_) ||
      root_jump_distance_m_ <= 0.0 || root_jump_confirm_frames_ < 1) {
    throw std::invalid_argument(
        "Root-relative body filter parameters must be finite and valid");
  }

  relative_filters_.reserve(kNumBody38Points);
  for (std::size_t index = 0; index < kNumBody38Points; ++index) {
    relative_filters_.emplace_back(relative_position_time_constant_sec,
                                   relative_max_speed_mps, relative_max_step_m);
  }
}

BodyPoints RootRelativeBodyFilter::update(const BodyPoints &raw_points,
                                          BodyTrackingQuality tracking_quality,
                                          int64_t observation_ns) {
  if (last_update_ns_ && observation_ns < *last_update_ns_) {
    reset();
  }

  double dt_sec = 1.0 / 30.0;
  if (last_update_ns_ && observation_ns > *last_update_ns_) {
    dt_sec = static_cast<double>(observation_ns - *last_update_ns_) * 1e-9;
  } else if (last_update_ns_) {
    dt_sec = 0.0;
  }
  if (dt_sec > 0.0) {
    dt_sec = std::clamp(dt_sec, 1e-3, 0.5);
  }

  // BODY_18 has no pelvis unless both hips are seen. The neck, moved back by
  // the filtered pelvis-to-neck offset, then stands in for it, so the points
  // that are still seen keep updating.
  std::optional<Vec3> raw_root;
  if (validPoint(raw_points[kPelvis])) {
    raw_root = raw_points[kPelvis];
  } else if (validPoint(raw_points[kNeck]) &&
             relative_filters_[kNeck].value()) {
    raw_root = *raw_points[kNeck] - *relative_filters_[kNeck].value();
  }

  jumped_ = false;
  bool measured =
      tracking_quality == BodyTrackingQuality::Measured && raw_root.has_value();
  if (measured && root_ && dt_sec > 0.0) {
    if (norm(*raw_root - *root_) <= root_jump_distance_m_) {
      root_jump_frames_ = 0;
    } else if (++root_jump_frames_ < root_jump_confirm_frames_) {
      measured = false;
    } else {
      reset();
      jumped_ = true;
    }
  }
  if (measured) {
    updateMeasuredRoot(*raw_root, dt_sec, observation_ns);
  } else if (root_) {
    predictRoot(dt_sec, observation_ns);
  }

  BodyPoints filtered{};
  if (!root_) {
    last_update_ns_ = observation_ns;
    return filtered;
  }
  filtered[kPelvis] = *root_;

  const bool predicted = tracking_quality == BodyTrackingQuality::Predicted &&
                         predictionActive(observation_ns);
  for (std::size_t index = 1; index < kNumBody38Points; ++index) {
    if (measured && validPoint(raw_points[index])) {
      relative_filters_[index].update(*raw_points[index] - *raw_root, dt_sec);
      last_relative_observation_ns_[index] = observation_ns;
    } else if (predicted && relative_filters_[index].value()) {
      // Predicted poses deliberately retain the last measured articulation
      // while the shared root moves. Start the missing-point grace period only
      // after measured tracking resumes.
      last_relative_observation_ns_[index] = observation_ns;
    }

    const auto &relative = relative_filters_[index].value();
    const auto &last_observed = last_relative_observation_ns_[index];
    if (!relative || !last_observed || observation_ns < *last_observed) {
      continue;
    }
    const double age_sec =
        static_cast<double>(observation_ns - *last_observed) * 1e-9;
    if (age_sec <= missing_point_hold_sec_) {
      filtered[index] = *root_ + *relative;
    }
  }

  last_update_ns_ = observation_ns;
  return filtered;
}

void RootRelativeBodyFilter::reset() {
  root_.reset();
  root_jump_frames_ = 0;
  root_velocity_ = {};
  last_update_ns_.reset();
  last_measured_root_ns_.reset();
  for (auto &filter : relative_filters_) {
    filter.reset();
  }
  last_relative_observation_ns_.fill(std::nullopt);
}

bool RootRelativeBodyFilter::jumped() const { return jumped_; }

Vec3 RootRelativeBodyFilter::updateMeasuredRoot(const Vec3 &measurement,
                                                double dt_sec,
                                                int64_t observation_ns) {
  if (!root_) {
    root_ = measurement;
    root_velocity_ = {};
    last_measured_root_ns_ = observation_ns;
    return *root_;
  }
  if (dt_sec <= 0.0) {
    last_measured_root_ns_ = observation_ns;
    return *root_;
  }

  const Vec3 previous = *root_;
  const Vec3 predicted = previous + root_velocity_ * dt_sec;
  const Vec3 candidate =
      predicted + (measurement - predicted) *
                      smoothingGain(root_position_time_constant_sec_, dt_sec);
  const Vec3 displacement = boundedStep(
      candidate - previous, root_max_speed_mps_, root_max_step_m_, dt_sec);
  root_ = previous + displacement;

  const Vec3 observed_velocity = displacement * (1.0 / dt_sec);
  const double velocity_gain =
      smoothingGain(root_velocity_time_constant_sec_, dt_sec);
  root_velocity_ = root_velocity_ * (1.0 - velocity_gain) +
                   observed_velocity * velocity_gain;
  root_velocity_ = limitVector(root_velocity_, root_max_speed_mps_);
  last_measured_root_ns_ = observation_ns;
  return *root_;
}

Vec3 RootRelativeBodyFilter::predictRoot(double dt_sec,
                                         int64_t observation_ns) {
  if (!root_ || !predictionActive(observation_ns)) {
    root_velocity_ = {};
    return root_.value_or(Vec3{});
  }

  const Vec3 displacement = boundedStep(
      root_velocity_ * dt_sec, root_max_speed_mps_, root_max_step_m_, dt_sec);
  root_ = *root_ + displacement;
  root_velocity_ =
      root_velocity_ * std::exp(-dt_sec / velocity_decay_time_constant_sec_);
  return *root_;
}

bool RootRelativeBodyFilter::predictionActive(int64_t observation_ns) const {
  if (!last_measured_root_ns_ || observation_ns < *last_measured_root_ns_) {
    return false;
  }
  return static_cast<double>(observation_ns - *last_measured_root_ns_) * 1e-9 <=
         prediction_timeout_sec_;
}

bool shouldResetPointFilters(
    const std::optional<int> &previous_body_id,
    const std::optional<int64_t> &previous_observation_ns, int current_body_id,
    int64_t current_observation_ns, double reset_gap_sec) {
  if (previous_body_id && *previous_body_id != current_body_id) {
    return true;
  }
  if (!previous_observation_ns) {
    return false;
  }
  if (current_observation_ns < *previous_observation_ns) {
    return true;
  }
  return static_cast<double>(current_observation_ns -
                             *previous_observation_ns) *
             1e-9 >
         reset_gap_sec;
}

AngleFilter::AngleFilter(double min_cutoff_hz, double beta,
                         double max_rate_deg, double d_cutoff_hz)
    : min_cutoff_hz_(min_cutoff_hz), beta_(beta), d_cutoff_hz_(d_cutoff_hz),
      max_rate_(max_rate_deg * kPi / 180.0) {
  if (!std::isfinite(min_cutoff_hz_) || min_cutoff_hz_ <= 0.0 ||
      !std::isfinite(beta_) || beta_ < 0.0 || !std::isfinite(d_cutoff_hz_) ||
      d_cutoff_hz_ <= 0.0 || !std::isfinite(max_rate_) || max_rate_ <= 0.0) {
    throw std::invalid_argument(
        "AngleFilter cutoffs and rate limit must be finite and valid");
  }
  filtered_.fill(0.0);
  dx_filtered_.fill(0.0);
  prev_.fill(0.0);
  has_filtered_.fill(false);
  has_prev_.fill(false);
}

JointAngles AngleFilter::update(const JointAngles &angles, double dt) {
  dt = std::clamp(dt, 1e-3, 0.2);

  JointAngles out;
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    if (!angles.valid[i] || !std::isfinite(angles.values[i])) {
      out.values[i] = has_prev_[i] ? prev_[i] : 0.0;
      continue;
    }

    double y = angles.values[i];
    if (has_filtered_[i]) {
      const double diff = isCircularJoint(i)
                              ? wrapAngle(angles.values[i] - filtered_[i])
                              : (angles.values[i] - filtered_[i]);
      const double dx = diff / dt;
      const double a_d = oneEuroAlpha(dt, d_cutoff_hz_);
      dx_filtered_[i] = a_d * dx + (1.0 - a_d) * dx_filtered_[i];
      const double cutoff = min_cutoff_hz_ + beta_ * std::abs(dx_filtered_[i]);
      const double a = oneEuroAlpha(dt, cutoff);
      y = filtered_[i] + a * diff;
      if (isCircularJoint(i)) {
        y = wrapAngle(y);
      }
    } else {
      dx_filtered_[i] = 0.0;
    }
    filtered_[i] = y;
    has_filtered_[i] = true;

    if (has_prev_[i]) {
      const double max_step = max_rate_ * dt;
      const double difference =
          isCircularJoint(i) ? wrapAngle(y - prev_[i]) : y - prev_[i];
      y = prev_[i] + std::clamp(difference, -max_step, max_step);
    }

    y = isCircularJoint(i) ? wrapAngle(y)
                           : std::clamp(y, limits_[i].first, limits_[i].second);
    prev_[i] = y;
    has_prev_[i] = true;
    out.values[i] = y;
    out.valid[i] = true;
  }
  return out;
}

void AngleFilter::reset() {
  dx_filtered_.fill(0.0);
  has_filtered_.fill(false);
  has_prev_.fill(false);
}

void AngleFilter::seed(std::size_t index, double value) {
  filtered_[index] = value;
  dx_filtered_[index] = 0.0;
  prev_[index] = value;
  has_filtered_[index] = true;
  has_prev_[index] = true;
}

HumanMappingNode::HumanMappingNode(const rclcpp::NodeOptions &options)
    : Node("human_mapping_node", options) {
  input_skeleton_topic_ = declare_parameter<std::string>(
      "input_skeleton_topic", "/zed_fusion/body_trk/skeletons");
  joint_command_topic_ = declare_parameter<std::string>(
      "joint_command_topic", "/human/upper_body_targets");
  collider_topic_ =
      declare_parameter<std::string>("collider_topic", "/human/body_colliders");
  pose_topic_ = declare_parameter<std::string>("pose_topic", "/human/pose");
  fallback_frame_id_ =
      declare_parameter<std::string>("fallback_frame_id", "fusion_world");
  publish_rate_hz_ = declare_parameter<double>("publish_rate_hz", 30.0);
  stale_timeout_sec_ = declare_parameter<double>("stale_timeout_sec", 0.5);
  min_confidence_ = declare_parameter<double>("min_confidence", 70.0);
  require_body_38_ = declare_parameter<bool>("require_body_38", false);
  const double selection_switch_margin =
      declare_parameter<double>("selection_switch_margin", 10.0);
  const int selection_switch_frames = static_cast<int>(
      declare_parameter<int64_t>("selection_switch_frames", 30));

  const double root_position_time_constant_sec =
      declare_parameter<double>("root_position_time_constant_sec", 0.08);
  const double root_velocity_time_constant_sec =
      declare_parameter<double>("root_velocity_time_constant_sec", 0.25);
  const double relative_position_time_constant_sec =
      declare_parameter<double>("relative_position_time_constant_sec", 0.045);
  const double root_max_speed_mps =
      declare_parameter<double>("root_max_speed_mps", 3.0);
  const double relative_max_speed_mps =
      declare_parameter<double>("relative_max_speed_mps", 6.0);
  const double root_max_step_m =
      declare_parameter<double>("root_max_step_m", 0.25);
  const double relative_max_step_m =
      declare_parameter<double>("relative_max_step_m", 0.25);
  const double root_velocity_decay_time_constant_sec =
      declare_parameter<double>("root_velocity_decay_time_constant_sec", 0.35);
  const double missing_point_hold_sec =
      declare_parameter<double>("missing_point_hold_sec", 0.25);
  const double point_prediction_timeout_sec =
      declare_parameter<double>("point_prediction_timeout_sec", 0.50);
  point_filter_reset_gap_sec_ =
      declare_parameter<double>("point_filter_reset_gap_sec", 0.5);
  const double capsule_max_length_change_fraction =
      declare_parameter<double>("capsule_max_length_change_fraction", 0.5);
  const double capsule_missing_hold_sec =
      declare_parameter<double>("capsule_missing_hold_sec", 0.25);
  const double angle_min_cutoff_hz =
      declare_parameter<double>("angle_min_cutoff_hz", 1.6);
  const double angle_beta = declare_parameter<double>("angle_beta", 0.45);
  const double angle_d_cutoff_hz =
      declare_parameter<double>("angle_d_cutoff_hz", 1.0);
  const double angle_max_rate_deg =
      declare_parameter<double>("angle_max_rate_deg", 220.0);
  const double heading_alpha =
      declare_parameter<double>("heading_ema_alpha", 0.25);
  const double root_jump_distance_m =
      declare_parameter<double>("root_jump_distance_m", 0.5);
  const double heading_jump_deg =
      declare_parameter<double>("heading_jump_deg", 60.0);
  const int jump_confirm_frames =
      static_cast<int>(declare_parameter<int64_t>("jump_confirm_frames", 5));

  joint_names_ = declare_parameter<std::vector<std::string>>("joint_names",
                                                             kControlledJoints);
  q_home_ = vectorToArray(declare_parameter<std::vector<double>>(
                              "q_home", {0.0, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87,
                                         0.35, -0.18, 0.0, 0.87}),
                          "q_home");
  signs_ = vectorToArray(declare_parameter<std::vector<double>>(
                             "signs", {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                                       1.0, 1.0, 1.0}),
                         "signs");
  gains_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "gains", {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}),
      "gains");
  bias_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "bias", {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}),
      "bias");
  q_min_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "q_min", {-2.094, -0.416, -0.416, -2.471, -1.271, -2.094, -0.838,
                    -2.471, -1.801, -2.094, -0.838}),
      "q_min");
  q_max_ = vectorToArray(declare_parameter<std::vector<double>>(
                             "q_max", {2.094, 0.416, 0.416, 2.136, 1.801, 2.094,
                                       1.676, 2.136, 1.271, 2.094, 1.676}),
                         "q_max");

  human_radius_scale_ = declare_parameter<double>("human_radius_scale", 1.5);
  torso_radius_ = declare_parameter<double>("torso_radius", 0.10);
  shoulder_radius_ = declare_parameter<double>("shoulder_radius", 0.05);
  arm_radius_ = declare_parameter<double>("arm_radius", 0.05);
  thigh_radius_ = declare_parameter<double>("thigh_radius", 0.065);
  shin_radius_ = declare_parameter<double>("shin_radius", 0.065);

  if (joint_names_.size() != kNumJoints) {
    throw std::runtime_error("Parameter 'joint_names' must contain " +
                             std::to_string(kNumJoints) + " values");
  }
  if (publish_rate_hz_ <= 0.0) {
    throw std::runtime_error("Parameter 'publish_rate_hz' must be positive");
  }
  if (!std::isfinite(point_filter_reset_gap_sec_) ||
      point_filter_reset_gap_sec_ <= 0.0) {
    throw std::runtime_error(
        "Parameter 'point_filter_reset_gap_sec' must be finite and positive");
  }

  filter_config_ = BodyFilterConfig{root_position_time_constant_sec,
                                    root_velocity_time_constant_sec,
                                    relative_position_time_constant_sec,
                                    root_max_speed_mps,
                                    relative_max_speed_mps,
                                    root_max_step_m,
                                    relative_max_step_m,
                                    root_velocity_decay_time_constant_sec,
                                    missing_point_hold_sec,
                                    point_prediction_timeout_sec,
                                    root_jump_distance_m,
                                    jump_confirm_frames,
                                    capsule_max_length_change_fraction,
                                    capsule_missing_hold_sec};
  point_filter_ = makePointFilter();
  capsule_filter_ = makeCapsuleFilter();
  angle_filter_ = std::make_unique<AngleFilter>(
      angle_min_cutoff_hz, angle_beta, angle_max_rate_deg, angle_d_cutoff_hz);
  body_selector_ = std::make_unique<StickyBodySelector>(
      selection_switch_margin, selection_switch_frames);
  heading_filter_ = std::make_unique<HeadingFilter>(
      heading_alpha, heading_jump_deg * kPi / 180.0, jump_confirm_frames);

  last_target_.fill(0.0);
  has_last_target_.fill(false);
  ik_seed_ = q_home_;
  has_ik_seed_ = false;

  rclcpp::QoS sensor_qos(rclcpp::KeepLast(1));
  sensor_qos.best_effort();
  sensor_qos.durability_volatile();

  joint_pub_ = create_publisher<JointState>(joint_command_topic_, sensor_qos);
  collider_pub_ = create_publisher<CapsuleArray>(collider_topic_, sensor_qos);
  pose_pub_ = create_publisher<PoseStamped>(pose_topic_, sensor_qos);
  skeleton_sub_ = create_subscription<ObjectsStamped>(
      input_skeleton_topic_, sensor_qos,
      std::bind(&HumanMappingNode::skeletonCallback, this,
                std::placeholders::_1));

  const auto period = std::chrono::nanoseconds(
      static_cast<int64_t>(1e9 / std::max(publish_rate_hz_, 1.0)));
  timer_ = create_wall_timer(period,
                             std::bind(&HumanMappingNode::timerCallback, this));

  RCLCPP_INFO(get_logger(), "human_mapping_node ready: %s -> %s, %s, %s",
              input_skeleton_topic_.c_str(), joint_command_topic_.c_str(),
              collider_topic_.c_str(), pose_topic_.c_str());
}

void HumanMappingNode::skeletonCallback(const ObjectsStamped::SharedPtr msg) {
  const auto eligible = eligibleBodies(*msg);
  const Object *selected = selectBody(eligible);
  if (eligible.empty()) {
    // A message without anybody removes no collider: the last ones stay
    // until stale_timeout_sec.
    return;
  }

  const int64_t now_ns = now().nanoseconds();
  int64_t observation_ns =
      static_cast<int64_t>(msg->header.stamp.sec) * 1'000'000'000LL +
      static_cast<int64_t>(msg->header.stamp.nanosec);
  if (observation_ns <= 0) {
    observation_ns = now_ns;
  }

  // Every body gets colliders; only the selected one gives the joint targets
  // and the pose.
  std::vector<CapsuleData> capsules;
  if (selected != nullptr) {
    capsules = updateSelectedBody(*selected, *msg, observation_ns, now_ns);
  }
  appendOtherBodies(eligible, selected, observation_ns, capsules);
  latest_colliders_ = ColliderResult{
      msg->header.stamp,
      msg->header.frame_id.empty() ? fallback_frame_id_ : msg->header.frame_id,
      std::move(capsules)};
  latest_colliders_time_ns_ = now_ns;
}

std::vector<CapsuleData>
HumanMappingNode::updateSelectedBody(const Object &obj,
                                     const ObjectsStamped &msg,
                                     int64_t observation_ns, int64_t now_ns) {
  preparePointFilters(obj.label_id, observation_ns);
  const auto points = filteredPoints(obj, observation_ns);
  if (point_filter_->jumped()) {
    capsule_filter_->reset();
    heading_filter_->reset();
    heading_estimator_.reset();
    has_ik_seed_ = false;
  }
  JointAngles raw_angles;
  const bool estimate_angles = bodyFormatSupportsJointAngles(obj.body_format);
  if (estimate_angles) {
    raw_angles =
        estimateJointAngles(points, has_ik_seed_ ? &ik_seed_ : nullptr);
    for (std::size_t i = 0; i < kNumJoints; ++i) {
      if (raw_angles.valid[i]) {
        ik_seed_[i] = raw_angles.values[i];
        has_ik_seed_ = true;
      }
    }
  }
  auto capsules = capsule_filter_->update(buildCapsules(points),
                                          points[kPelvis], observation_ns);
  if (!hasUsableObservation(raw_angles, capsules)) {
    // A held body that no longer gives anything must not keep out one that
    // does: the next message picks the most confident body again.
    body_selector_->reset();
    return {};
  }
  last_usable_observation_ns_ = observation_ns;
  selected_capsules_ = capsules;
  selected_capsules_ns_ = observation_ns;

  std::array<double, kNumJoints> q_des = q_home_;
  if (estimate_angles) {
    if (joints_at_home_) {
      restartAnglesFromHome();
    }
    const double angle_dt = angleDt(now_ns);
    q_des = jointTargets(angle_filter_->update(raw_angles, angle_dt));
  }

  latest_result_ = MappingResult{
      msg.header.stamp,
      msg.header.frame_id.empty() ? fallback_frame_id_ : msg.header.frame_id,
      q_des, estimatePose(points, observation_ns)};
  latest_result_time_ns_ = now_ns;
  joints_at_home_ = false;
  return capsules;
}

void HumanMappingNode::appendOtherBodies(
    const std::vector<const Object *> &eligible, const Object *selected,
    int64_t observation_ns, std::vector<CapsuleData> &capsules) {
  int untracked = 0;
  for (const Object *obj : eligible) {
    if (obj == selected) {
      continue;
    }
    if (obj->label_id < 0) {
      // Without a tracking id there is nothing to keep filters under, so
      // these capsules are the measured ones and are not held.
      BodyTrack track = makeBodyTrack();
      updateTrack(track, *obj, observation_ns,
                  "untracked" + std::to_string(untracked++) + "/");
      capsules.insert(capsules.end(), track.capsules.begin(),
                      track.capsules.end());
      continue;
    }
    auto found = other_bodies_.find(obj->label_id);
    if (found != other_bodies_.end()) {
      const double gap_sec =
          static_cast<double>(observation_ns - found->second.last_seen_ns) *
          1e-9;
      if (gap_sec < 0.0 || gap_sec > point_filter_reset_gap_sec_) {
        other_bodies_.erase(found);
        found = other_bodies_.end();
      }
    }
    if (found == other_bodies_.end()) {
      found = other_bodies_.emplace(obj->label_id, makeBodyTrack()).first;
    }
    updateTrack(found->second, *obj, observation_ns,
                "body" + std::to_string(obj->label_id) + "/");
  }

  for (auto it = other_bodies_.begin(); it != other_bodies_.end();) {
    const BodyTrack &track = it->second;
    const double age_sec =
        static_cast<double>(observation_ns - track.last_seen_ns) * 1e-9;
    // The selected body has its own filters, and a body missing from the
    // messages keeps its last capsules for the hold time only.
    const bool is_selected = selected != nullptr && selected->label_id >= 0 &&
                             it->first == selected->label_id;
    if (is_selected || age_sec < 0.0 ||
        age_sec > filter_config_.capsule_missing_hold_sec) {
      it = other_bodies_.erase(it);
      continue;
    }
    capsules.insert(capsules.end(), track.capsules.begin(),
                    track.capsules.end());
    ++it;
  }
}

void HumanMappingNode::updateTrack(BodyTrack &track, const Object &obj,
                                   int64_t observation_ns,
                                   const std::string &name_prefix) {
  const BodyPoints points = track.point_filter->update(
      canonicalBodyPoints(obj), bodyTrackingQuality(obj), observation_ns);
  if (track.point_filter->jumped()) {
    track.capsule_filter->reset();
  }
  track.capsules = track.capsule_filter->update(
      buildCapsules(points), points[kPelvis], observation_ns);
  // The selected body keeps the plain capsule names; the others say whose
  // they are.
  for (auto &capsule : track.capsules) {
    capsule.name = name_prefix + capsule.name;
  }
  track.last_seen_ns = observation_ns;
}

void HumanMappingNode::keepAsOtherBody(int body_id) {
  if (body_id < 0 || selected_capsules_.empty()) {
    selected_capsules_.clear();
    return;
  }
  BodyTrack track = makeBodyTrack();
  track.capsules = std::move(selected_capsules_);
  selected_capsules_.clear();
  for (auto &capsule : track.capsules) {
    capsule.name = "body" + std::to_string(body_id) + "/" + capsule.name;
  }
  track.last_seen_ns = selected_capsules_ns_;
  other_bodies_.insert_or_assign(body_id, std::move(track));
}

std::unique_ptr<RootRelativeBodyFilter>
HumanMappingNode::makePointFilter() const {
  const auto &config = filter_config_;
  return std::make_unique<RootRelativeBodyFilter>(
      config.root_position_time_constant_sec,
      config.root_velocity_time_constant_sec,
      config.relative_position_time_constant_sec, config.root_max_speed_mps,
      config.relative_max_speed_mps, config.root_max_step_m,
      config.relative_max_step_m, config.root_velocity_decay_time_constant_sec,
      config.missing_point_hold_sec, config.point_prediction_timeout_sec,
      config.root_jump_distance_m, config.jump_confirm_frames);
}

std::unique_ptr<CapsuleAnatomyFilter>
HumanMappingNode::makeCapsuleFilter() const {
  return std::make_unique<CapsuleAnatomyFilter>(
      filter_config_.capsule_max_length_change_fraction,
      filter_config_.capsule_missing_hold_sec);
}

BodyTrack HumanMappingNode::makeBodyTrack() const {
  BodyTrack track;
  track.point_filter = makePointFilter();
  track.capsule_filter = makeCapsuleFilter();
  return track;
}

std::optional<HumanPose>
HumanMappingNode::estimatePose(const BodyPoints &points,
                               int64_t observation_ns) {
  // A heading that cannot be measured in this message is not replaced by an
  // older one: the pose is left out and its consumer sees the topic go quiet.
  const auto heading = heading_estimator_.update(points);
  if (!heading) {
    return std::nullopt;
  }
  if (last_heading_observation_ns_ &&
      static_cast<double>(observation_ns - *last_heading_observation_ns_) *
              1e-9 >
          point_filter_reset_gap_sec_) {
    heading_filter_->reset();
  }
  last_heading_observation_ns_ = observation_ns;

  const auto yaw = heading_filter_->update(*heading);
  if (!yaw || !validPoint(points[kPelvis])) {
    return std::nullopt;
  }
  return HumanPose{*points[kPelvis], *yaw};
}

// The joint topic has been carrying q_home, and the robot is there. Smoothing
// and rate limiting start again from the measured angles that map to q_home,
// not from the pose of before the gap, so the targets leave q_home at
// angle_max_rate_deg.
void HumanMappingNode::restartAnglesFromHome() {
  angle_filter_->reset();
  last_angle_time_ns_.reset();
  has_last_target_.fill(false);
  ik_seed_ = q_home_;
  has_ik_seed_ = false;
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    const double scale = signs_[i] * gains_[i];
    if (std::abs(scale) <= kEps) {
      continue;
    }
    const double home = (q_home_[i] - bias_[i]) / scale;
    angle_filter_->seed(i, isCircularJoint(i) ? wrapAngle(home) : home);
  }
}

std::vector<const Object *>
HumanMappingNode::eligibleBodies(const ObjectsStamped &msg) {
  std::vector<const Object *> eligible;
  for (const auto &obj : msg.objects) {
    if (!obj.skeleton_available) {
      continue;
    }
    if (bodyTrackingQuality(obj) == BodyTrackingQuality::Invalid) {
      continue;
    }
    const auto body_format = decodeBodyFormat(obj.body_format);
    if (body_format == SkeletonBodyFormat::Unsupported ||
        (require_body_38_ && body_format != SkeletonBodyFormat::Body38)) {
      warnRejectedBodyFormat(obj.body_format);
      continue;
    }
    if (static_cast<double>(obj.confidence) < min_confidence_) {
      continue;
    }
    if (obj.skeleton_3d.keypoints.size() <
        bodyFormatKeypointCount(body_format)) {
      continue;
    }
    eligible.push_back(&obj);
  }
  return eligible;
}

const Object *
HumanMappingNode::selectBody(const std::vector<const Object *> &eligible) {
  std::vector<BodyCandidate> candidates;
  candidates.reserve(eligible.size());
  for (const Object *obj : eligible) {
    candidates.push_back({obj->label_id, static_cast<double>(obj->confidence)});
  }
  const int selected = body_selector_->select(candidates);
  return selected < 0 ? nullptr : eligible[selected];
}

void HumanMappingNode::warnRejectedBodyFormat(int body_format) {
  const int64_t now_ns = now().nanoseconds();
  if (now_ns - last_body_format_warn_ns_ < 2'000'000'000LL) {
    return;
  }
  last_body_format_warn_ns_ = now_ns;
  if (bodyFormatSupportsCapsules(body_format)) {
    RCLCPP_WARN(
        get_logger(),
        "Ignoring skeleton with body_format=%d because require_body_38=true.",
        body_format);
  } else {
    RCLCPP_WARN(get_logger(),
                "Ignoring skeleton with unsupported body_format=%d.",
                body_format);
  }
}

BodyPoints HumanMappingNode::filteredPoints(const Object &obj,
                                            int64_t observation_ns) {
  const BodyPoints raw_points = canonicalBodyPoints(obj);
  return point_filter_->update(raw_points, bodyTrackingQuality(obj),
                               observation_ns);
}

void HumanMappingNode::preparePointFilters(int body_id,
                                           int64_t observation_ns) {
  // The gap is measured from the last usable observation, not from the last
  // message with this body in it: a body that stays in the messages without
  // giving anything usable must not resume from where it was before.
  if (filtered_body_id_ && *filtered_body_id_ != body_id) {
    keepAsOtherBody(*filtered_body_id_);
  }
  if (shouldResetPointFilters(filtered_body_id_, last_usable_observation_ns_,
                              body_id, observation_ns,
                              point_filter_reset_gap_sec_)) {
    resetBodyFilters();
    last_usable_observation_ns_.reset();
  }
  filtered_body_id_ = body_id;
  if (!last_usable_observation_ns_) {
    last_usable_observation_ns_ = observation_ns;
  }
}

void HumanMappingNode::resetBodyFilters() {
  point_filter_->reset();
  capsule_filter_->reset();
  heading_filter_->reset();
  heading_estimator_.reset();
  last_heading_observation_ns_.reset();
  has_ik_seed_ = false;
}

double HumanMappingNode::angleDt(int64_t now_ns) {
  double dt = 1.0 / std::max(publish_rate_hz_, 1.0);
  if (last_angle_time_ns_) {
    dt = static_cast<double>(now_ns - *last_angle_time_ns_) * 1e-9;
  }
  last_angle_time_ns_ = now_ns;
  return std::clamp(dt, 1e-3, 0.2);
}

// The robot copies the human's angles as they are measured: a target is the
// angle times its sign and gain, plus a fixed offset (bias) where the robot's
// zero is another pose than the measured angle's zero. No pose of the human
// is taken as a reference. A joint that this message does not measure holds
// its last target, or q_home when it has had none since the targets were last
// at q_home.
std::array<double, kNumJoints>
HumanMappingNode::jointTargets(const JointAngles &angles) {
  std::array<double, kNumJoints> out{};
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    if (angles.valid[i]) {
      double target = signs_[i] * gains_[i] * angles.values[i] + bias_[i];
      if (isCircularJoint(i)) {
        target = wrapAngle(target);
      }
      last_target_[i] = std::clamp(target, q_min_[i], q_max_[i]);
      has_last_target_[i] = true;
    }
    out[i] = has_last_target_[i] ? last_target_[i] : q_home_[i];
  }
  return out;
}

std::vector<CapsuleData>
HumanMappingNode::buildCapsules(const BodyPoints &points) {
  return buildBodyCapsules(points,
                           BodyCapsuleConfig{human_radius_scale_, torso_radius_,
                                             shoulder_radius_, arm_radius_,
                                             thigh_radius_, shin_radius_});
}

void HumanMappingNode::timerCallback() {
  const auto now_time = now();
  const int64_t now_ns = now_time.nanoseconds();
  // The colliders cover every body and the joint targets one of them, so
  // each goes stale by itself.
  if (!latest_colliders_ || isStale(latest_colliders_time_ns_, now_ns)) {
    publishColliders(now_time, fallback_frame_id_, {});
  } else {
    publishColliders(latest_colliders_->stamp, latest_colliders_->frame_id,
                     latest_colliders_->capsules);
  }

  if (!latest_result_ || isStale(latest_result_time_ns_, now_ns)) {
    publishJointCommand(now_time, q_home_);
    joints_at_home_ = true;
    return;
  }

  publishJointCommand(latest_result_->stamp, latest_result_->q_des);
  if (latest_result_->pose) {
    publishPose(latest_result_->stamp, latest_result_->frame_id,
                *latest_result_->pose);
  }
}

bool HumanMappingNode::isStale(const std::optional<int64_t> &result_time_ns,
                               int64_t now_ns) const {
  if (!result_time_ns) {
    return true;
  }
  return static_cast<double>(now_ns - *result_time_ns) * 1e-9 >
         stale_timeout_sec_;
}

void HumanMappingNode::publishJointCommand(
    const Time &stamp, const std::array<double, kNumJoints> &q_des) {
  JointState msg;
  msg.header.stamp = stamp;
  msg.name = joint_names_;
  msg.position.assign(q_des.begin(), q_des.end());
  msg.velocity.assign(joint_names_.size(), 0.0);
  joint_pub_->publish(msg);
}

void HumanMappingNode::publishJointCommand(
    const rclcpp::Time &stamp, const std::array<double, kNumJoints> &q_des) {
  publishJointCommand(toMsg(stamp), q_des);
}

void HumanMappingNode::publishColliders(
    const Time &stamp, const std::string &frame_id,
    const std::vector<CapsuleData> &capsules) {
  CapsuleArray msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id.empty() ? fallback_frame_id_ : frame_id;
  msg.capsules.reserve(capsules.size());
  for (const auto &src : capsules) {
    Capsule cap;
    cap.name = src.name;
    cap.a.x = src.a.x;
    cap.a.y = src.a.y;
    cap.a.z = src.a.z;
    cap.b.x = src.b.x;
    cap.b.y = src.b.y;
    cap.b.z = src.b.z;
    cap.radius = src.radius;
    msg.capsules.push_back(cap);
  }
  collider_pub_->publish(msg);
}

void HumanMappingNode::publishColliders(
    const rclcpp::Time &stamp, const std::string &frame_id,
    const std::vector<CapsuleData> &capsules) {
  publishColliders(toMsg(stamp), frame_id, capsules);
}

void HumanMappingNode::publishPose(const Time &stamp,
                                   const std::string &frame_id,
                                   const HumanPose &pose) {
  PoseStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id.empty() ? fallback_frame_id_ : frame_id;
  msg.pose.position = toPoint(pose.position);
  msg.pose.orientation.x = 0.0;
  msg.pose.orientation.y = 0.0;
  msg.pose.orientation.z = std::sin(0.5 * pose.yaw);
  msg.pose.orientation.w = std::cos(0.5 * pose.yaw);
  pose_pub_->publish(msg);
}

Time HumanMappingNode::toMsg(const rclcpp::Time &stamp) const {
  Time msg;
  const int64_t ns = stamp.nanoseconds();
  msg.sec = static_cast<int32_t>(ns / 1'000'000'000LL);
  msg.nanosec = static_cast<uint32_t>(ns % 1'000'000'000LL);
  return msg;
}

} // namespace human_mapping
