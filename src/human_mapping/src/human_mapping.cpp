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
    "left_elbow_joint",          "left_wrist_roll_joint",
    "left_wrist_pitch_joint",    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint","right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",  "right_elbow_joint",
    "right_wrist_roll_joint",    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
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

Mat3 matIdentity() {
  return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3 matTranspose(const Mat3 &a) {
  Mat3 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.m[i][j] = a.m[j][i];
    }
  }
  return out;
}

Vec3 matCol(const Mat3 &a, int col) {
  return {a.m[0][col], a.m[1][col], a.m[2][col]};
}

Mat3 matFromCols(const Vec3 &c0, const Vec3 &c1, const Vec3 &c2) {
  return {{{c0.x, c1.x, c2.x}, {c0.y, c1.y, c2.y}, {c0.z, c1.z, c2.z}}};
}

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

std::optional<Quat> normalizeQuat(double x, double y, double z, double w) {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
      !std::isfinite(w)) {
    return std::nullopt;
  }
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  if (!std::isfinite(n) || n < 0.5) {
    return std::nullopt;
  }
  return Quat{x / n, y / n, z / n, w / n};
}

Quat slerpQuat(const Quat &a, const Quat &b_in, double alpha) {
  alpha = std::clamp(alpha, 0.0, 1.0);
  double d = a.x * b_in.x + a.y * b_in.y + a.z * b_in.z + a.w * b_in.w;
  Quat b = b_in;
  if (d < 0.0) {
    d = -d;
    b = {-b.x, -b.y, -b.z, -b.w};
  }
  if (d > 0.9995) {
    Quat out{a.x + alpha * (b.x - a.x), a.y + alpha * (b.y - a.y),
             a.z + alpha * (b.z - a.z), a.w + alpha * (b.w - a.w)};
    return normalizeQuat(out.x, out.y, out.z, out.w).value_or(b);
  }
  const double theta = std::acos(std::clamp(d, -1.0, 1.0));
  const double sin_theta = std::sin(theta);
  const double w0 = std::sin((1.0 - alpha) * theta) / sin_theta;
  const double w1 = std::sin(alpha * theta) / sin_theta;
  Quat out{w0 * a.x + w1 * b.x, w0 * a.y + w1 * b.y, w0 * a.z + w1 * b.z,
           w0 * a.w + w1 * b.w};
  return normalizeQuat(out.x, out.y, out.z, out.w).value_or(b);
}

Mat3 quatToMat(const Quat &q) {
  const double xx = q.x * q.x;
  const double yy = q.y * q.y;
  const double zz = q.z * q.z;
  const double xy = q.x * q.y;
  const double xz = q.x * q.z;
  const double yz = q.y * q.z;
  const double wx = q.w * q.x;
  const double wy = q.w * q.y;
  const double wz = q.w * q.z;
  return {{{1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)},
           {2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)},
           {2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)}}};
}

Vec3 so3Log(const Mat3 &r) {
  const double tr = r.m[0][0] + r.m[1][1] + r.m[2][2];
  const double cos_theta = std::clamp(0.5 * (tr - 1.0), -1.0, 1.0);
  const Vec3 vee{0.5 * (r.m[2][1] - r.m[1][2]), 0.5 * (r.m[0][2] - r.m[2][0]),
                 0.5 * (r.m[1][0] - r.m[0][1])};
  const double sin_theta = norm(vee);
  const double theta = std::atan2(sin_theta, cos_theta);
  if (sin_theta < 1e-7) {
    if (cos_theta >= 0.0) {
      return vee;
    }
    Vec3 axis{std::sqrt(std::max(0.0, 0.5 * (r.m[0][0] + 1.0))),
              std::sqrt(std::max(0.0, 0.5 * (r.m[1][1] + 1.0))),
              std::sqrt(std::max(0.0, 0.5 * (r.m[2][2] + 1.0)))};
    if (axis.x >= axis.y && axis.x >= axis.z) {
      if (r.m[0][1] < 0.0) {
        axis.y = -axis.y;
      }
      if (r.m[0][2] < 0.0) {
        axis.z = -axis.z;
      }
    } else if (axis.y >= axis.z) {
      if (r.m[0][1] < 0.0) {
        axis.x = -axis.x;
      }
      if (r.m[1][2] < 0.0) {
        axis.z = -axis.z;
      }
    } else {
      if (r.m[0][2] < 0.0) {
        axis.x = -axis.x;
      }
      if (r.m[1][2] < 0.0) {
        axis.y = -axis.y;
      }
    }
    return normalizeOr(axis, {1.0, 0.0, 0.0}) * kPi;
  }
  return vee * (theta / sin_theta);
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
  // Use the full shoulder baseline for horizontal yaw; projecting orthogonal to
  // the spine-based torso_up already rejects vertical shoulder shrugs.
  const auto torso_left =
      normalize(*shoulder_left - (*torso_up) * dot(*shoulder_left, *torso_up));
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

struct G1ArmFK {
  Vec3 u;
  Vec3 f;
  Mat3 r_ua;
  Mat3 r_el;
};

G1ArmFK g1ArmFK(bool is_left, double shoulder_pitch, double shoulder_roll,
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
          normalizeOr(matVec(r_el, t_el_wr), {1.0, 0.0, 0.0}), r_sy, r_el};
}

// Reconstruct world-frame G1 hand basis [distal (+X), robot-left (+Y),
// radial/index-pinky (+Z)] from BODY_38 rigid palm MCP knuckles (INDEX_1,
// PINKY_1) and WRIST so open hands and closed fists both track cleanly.
std::optional<Mat3> buildHandFrameFromKeypoints(const BodyPoints &points,
                                                int wrist_idx, int index1_idx,
                                                int pinky1_idx) {
  if (!validPoint(points[wrist_idx]) || !validPoint(points[index1_idx]) ||
      !validPoint(points[pinky1_idx])) {
    return std::nullopt;
  }
  const Vec3 wrist = *points[wrist_idx];
  const Vec3 index1 = *points[index1_idx];
  const Vec3 pinky1 = *points[pinky1_idx];
  const Vec3 knuckle_mid = 0.5 * (index1 + pinky1);
  const Vec3 distal = knuckle_mid - wrist;
  const double palm_len = norm(distal);
  if (!std::isfinite(palm_len) || palm_len < 0.035 || palm_len > 0.25) {
    return std::nullopt;
  }
  const auto x_hand = normalize(distal);
  const Vec3 knuckle_vec = index1 - pinky1;
  const double knuckle_len = norm(knuckle_vec);
  if (!x_hand || !std::isfinite(knuckle_len) || knuckle_len < 0.025 ||
      knuckle_len > 0.18) {
    return std::nullopt;
  }
  const Vec3 z_perp = knuckle_vec - (*x_hand) * dot(knuckle_vec, *x_hand);
  if (norm(z_perp) < 0.3 * knuckle_len) {
    return std::nullopt;
  }
  const auto z_hand = normalize(z_perp);
  if (!z_hand) {
    return std::nullopt;
  }
  const auto y_hand = normalize(cross(*z_hand, *x_hand));
  if (!y_hand) {
    return std::nullopt;
  }
  return matFromCols(*x_hand, *y_hand, *z_hand);
}

// Exact intrinsic X-Y-Z inversion of G1 wrist chain:
// R_x(roll) * R_y(pitch) * R_z(yaw) = r_wrist.
std::array<double, 3> extractWristAngles(const Mat3 &r, double seed_roll) {
  const double pitch = std::asin(std::clamp(r.m[0][2], -1.0, 1.0));
  double roll = seed_roll;
  double yaw = 0.0;
  if (std::abs(std::cos(pitch)) > 1e-2) {
    roll = std::atan2(-r.m[1][2], r.m[2][2]);
    yaw = std::atan2(-r.m[0][1], r.m[0][0]);
  } else {
    const double s = r.m[0][2] >= 0.0 ? 1.0 : -1.0;
    yaw = wrapAngle(std::atan2(r.m[1][0], r.m[1][1]) - s * roll);
  }
  return {std::clamp(roll, -1.578, 1.578), std::clamp(pitch, -1.292, 1.292),
          std::clamp(yaw, -1.292, 1.292)};
}

std::optional<double> matHeadingYaw(const Mat3 &r) {
  const Vec3 fwd = matCol(r, 0);
  if (std::hypot(fwd.x, fwd.y) >= 0.25) {
    return std::atan2(fwd.y, fwd.x);
  }
  const Vec3 left = matCol(r, 1);
  if (std::hypot(left.x, left.y) >= 0.25) {
    return std::atan2(-left.x, left.y);
  }
  return std::nullopt;
}

// Residual weight on full 3D upper-arm orientation from ZED body fitting.
// When ZED fitted orientations are present, matching fk.r_ua directly in SO(3)
// avoids conflict with the 15.8 mm URDF shoulder->elbow link offset while
// locking humeral twist (shoulder_yaw) even on straight arms.
constexpr double kArmRotWeight = 1.0;

double armGeomCost(bool is_left, const std::array<double, 4> &q,
                   const Vec3 &u_des, const std::optional<Vec3> &f_des,
                   const Mat3 *r_ua_des) {
  const auto fk = g1ArmFK(is_left, q[0], q[1], q[2], q[3]);
  double cost = 0.0;
  if (r_ua_des != nullptr) {
    const Vec3 dr = so3Log(matMul(matTranspose(*r_ua_des), fk.r_ua));
    cost += (kArmRotWeight * kArmRotWeight) * dot(dr, dr);
  } else {
    const Vec3 du = fk.u - u_des;
    cost += dot(du, du);
  }
  if (f_des) {
    const Vec3 df = fk.f - *f_des;
    cost += dot(df, df);
  }
  return cost;
}

std::array<double, 4> runArmLM(bool is_left, std::array<double, 4> q,
                               const Vec3 &u_des,
                               const std::optional<Vec3> &f_des,
                               const Mat3 *r_ua_des, const ArmLimits &lim,
                               const std::array<double, 4> *q_prev,
                               int max_iters) {
  std::array<double, 4> w_reg{2e-4, 2e-4, 1e-3, 2e-4};
  // Fitted SO(3) orientations are already smoothed on SO(3) and well-conditioned,
  // so light continuity regularization tracks fast without lag. Keypoint-only
  // fallback uses stronger shoulder continuity to damp sideways gimbal noise.
  std::array<double, 4> w_cont =
      r_ua_des != nullptr ? std::array<double, 4>{4e-3, 4e-3, 4e-3, 2e-3}
                          : std::array<double, 4>{0.03, 0.03, 0.03, 0.01};
  // In keypoint-only mode without fitted orientations, a nearly straight arm
  // cannot observe shoulder_yaw cleanly; damp it so the 15.8 mm URDF elbow
  // offset does not spin shoulder_yaw to absorb depth noise.
  if (r_ua_des == nullptr) {
    double sin_flex = 0.0;
    if (f_des) {
      const double c = std::clamp(dot(u_des, *f_des), -1.0, 1.0);
      sin_flex = std::sqrt(std::max(0.0, 1.0 - c * c));
    }
    if (sin_flex < 0.35) {
      const double t = 1.0 - sin_flex / 0.35;
      const double extra = 0.08 * t * t;
      w_reg[2] += 0.25 * extra;
      w_cont[2] += extra;
    }
  }
  constexpr double kFdEps = 1e-5;

  auto total_cost = [&](const std::array<double, 4> &cand) {
    double c = armGeomCost(is_left, cand, u_des, f_des, r_ua_des);
    for (int i = 0; i < 4; ++i) {
      const double dr = cand[i] - lim.rest[i];
      c += w_reg[i] * dr * dr;
      if (q_prev) {
        const double dp = cand[i] - (*q_prev)[i];
        c += w_cont[i] * dp * dp;
      }
    }
    return c;
  };

  q = clampArm(q, lim);
  double cost = total_cost(q);
  double lambda = 1e-3;

  for (int iter = 0; iter < max_iters; ++iter) {
    const auto fk0 = g1ArmFK(is_left, q[0], q[1], q[2], q[3]);
    double r[6]{};
    int rows = 3;
    Mat3 r_des_t{};
    if (r_ua_des != nullptr) {
      r_des_t = matTranspose(*r_ua_des);
      const Vec3 er = so3Log(matMul(r_des_t, fk0.r_ua)) * kArmRotWeight;
      r[0] = er.x;
      r[1] = er.y;
      r[2] = er.z;
    } else {
      r[0] = fk0.u.x - u_des.x;
      r[1] = fk0.u.y - u_des.y;
      r[2] = fk0.u.z - u_des.z;
    }
    if (f_des) {
      r[3] = fk0.f.x - f_des->x;
      r[4] = fk0.f.y - f_des->y;
      r[5] = fk0.f.z - f_des->z;
      rows = 6;
    }

    double J[6][4]{};
    for (int j = 0; j < 4; ++j) {
      std::array<double, 4> qp = q;
      std::array<double, 4> qm = q;
      qp[j] += kFdEps;
      qm[j] -= kFdEps;
      const auto fkp = g1ArmFK(is_left, qp[0], qp[1], qp[2], qp[3]);
      const auto fkm = g1ArmFK(is_left, qm[0], qm[1], qm[2], qm[3]);
      const double inv = 0.5 / kFdEps;
      if (r_ua_des != nullptr) {
        const Vec3 erp = so3Log(matMul(r_des_t, fkp.r_ua)) * kArmRotWeight;
        const Vec3 erm = so3Log(matMul(r_des_t, fkm.r_ua)) * kArmRotWeight;
        J[0][j] = (erp.x - erm.x) * inv;
        J[1][j] = (erp.y - erm.y) * inv;
        J[2][j] = (erp.z - erm.z) * inv;
      } else {
        J[0][j] = (fkp.u.x - fkm.u.x) * inv;
        J[1][j] = (fkp.u.y - fkm.u.y) * inv;
        J[2][j] = (fkp.u.z - fkm.u.z) * inv;
      }
      if (f_des) {
        J[3][j] = (fkp.f.x - fkm.f.x) * inv;
        J[4][j] = (fkp.f.y - fkm.f.y) * inv;
        J[5][j] = (fkp.f.z - fkm.f.z) * inv;
      }
    }

    double H[4][4]{};
    double g[4]{};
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
      H[i][i] += w_reg[i] + lambda;
      gi += w_reg[i] * (q[i] - lim.rest[i]);
      if (q_prev) {
        H[i][i] += w_cont[i];
        gi += w_cont[i] * (q[i] - (*q_prev)[i]);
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
                                 const Mat3 *r_ua_des,
                                 const std::array<double, 4> *q_prev) {
  const ArmLimits lim = armLimits(is_left);
  double q_e_init = 0.87;
  if (f_des) {
    const double flex = std::acos(std::clamp(dot(u_des, *f_des), -1.0, 1.0));
    q_e_init = std::clamp(1.385 - flex, lim.lo[3], lim.hi[3]);
  }
  const double side = is_left ? 1.0 : -1.0;

  // Exact intrinsic Y-X-Z seed when full 3D upper-arm orientation is available.
  std::array<double, 4> analytical{
      std::atan2(-u_des.x, -u_des.z),
      std::asin(std::clamp(u_des.y, -1.0, 1.0)),
      0.0,
      q_e_init,
  };
  if (r_ua_des != nullptr) {
    // Exact Y-X-Z inversion of R_x(tilt) * R_y(q_sp) * R_x(q_sr - tilt) * R_z(q_sy).
    const double tilt = side * 0.27931;
    const Mat3 m = matMul(rotX(-tilt), *r_ua_des);
    const double alpha = std::asin(std::clamp(-m.m[1][2], -1.0, 1.0));
    if (std::abs(std::cos(alpha)) > 0.15) {
      analytical = {
          std::atan2(m.m[0][2], m.m[2][2]),
          alpha + tilt,
          std::atan2(m.m[1][0], m.m[1][1]),
          q_e_init,
      };
    }
  }

  std::array<double, 4> best{};
  double best_geom = 1e9;
  if (q_prev) {
    best = runArmLM(is_left, *q_prev, u_des, f_des, r_ua_des, lim, q_prev, 15);
    best_geom = armGeomCost(is_left, best, u_des, f_des, r_ua_des);
    // Avoid random mid-motion branch flips: only consult global seeds if the
    // warm-started solve is genuinely stuck in a poor local minimum.
    if (best_geom <= 0.25) {
      return best;
    }
  }

  const std::array<std::array<double, 4>, 4> seeds{{
      analytical,
      {-1.5, side * 0.35, 0.0, q_e_init},
      {0.0, side * 1.2, 0.0, q_e_init},
      {0.35, side * 0.18, 0.0, q_e_init},
  }};
  std::array<double, 4> global_best = best;
  double global_geom = 1e9;
  for (const auto &seed : seeds) {
    const auto sol =
        runArmLM(is_left, seed, u_des, f_des, r_ua_des, lim, nullptr, 18);
    const double g = armGeomCost(is_left, sol, u_des, f_des, r_ua_des);
    if (g < global_geom) {
      global_geom = g;
      global_best = sol;
    }
  }
  if (!q_prev || global_geom < 0.25 * best_geom) {
    return global_best;
  }
  return best;
}

Vec3 snapToSignedAxis(const Vec3 &v) {
  const double ax = std::abs(v.x);
  const double ay = std::abs(v.y);
  const double az = std::abs(v.z);
  if (ax >= ay && ax >= az) {
    return {v.x >= 0.0 ? 1.0 : -1.0, 0.0, 0.0};
  }
  if (ay >= ax && ay >= az) {
    return {0.0, v.y >= 0.0 ? 1.0 : -1.0, 0.0};
  }
  return {0.0, 0.0, v.z >= 0.0 ? 1.0 : -1.0};
}

// Detect ZED's rest T-pose basis B0 = [forward, left, up] in ZED's local frame
// so any coordinate system (Z-up X-fwd, Z-up -X-fwd, Y-up) maps identically to
// G1's anatomical frame (+X forward, +Y left, +Z up).
Mat3 detectRestBasis(const BodyOrientations &orient,
                     const BodyPoints *world_points) {
  std::optional<Vec3> up_raw;
  for (const int idx : {kSpine2, kSpine3, kSpine1, kNeck}) {
    if (validPoint(orient.local_pos[idx]) &&
        norm(*orient.local_pos[idx]) >= 0.03) {
      up_raw = normalize(*orient.local_pos[idx]);
      break;
    }
  }
  std::optional<Vec3> left_raw;
  if (validPoint(orient.local_pos[kLeftElbow]) &&
      validPoint(orient.local_pos[kRightElbow])) {
    const Vec3 diff =
        *orient.local_pos[kLeftElbow] - *orient.local_pos[kRightElbow];
    if (norm(diff) >= 0.05) {
      left_raw = normalize(diff);
    }
  } else if (validPoint(orient.local_pos[kLeftElbow]) &&
             norm(*orient.local_pos[kLeftElbow]) >= 0.05) {
    left_raw = normalize(*orient.local_pos[kLeftElbow]);
  } else if (validPoint(orient.local_pos[kRightElbow]) &&
             norm(*orient.local_pos[kRightElbow]) >= 0.05) {
    left_raw = normalize(*orient.local_pos[kRightElbow] * -1.0);
  } else if (validPoint(orient.local_pos[kLeftShoulder]) &&
             validPoint(orient.local_pos[kRightShoulder])) {
    const Vec3 diff =
        *orient.local_pos[kLeftShoulder] - *orient.local_pos[kRightShoulder];
    if (norm(diff) >= 0.05) {
      left_raw = normalize(diff);
    }
  }

  if (up_raw && left_raw) {
    const auto left = normalize(*left_raw - (*up_raw) * dot(*left_raw, *up_raw));
    if (left) {
      if (const auto fwd = normalize(cross(*left, *up_raw))) {
        return matFromCols(*fwd, *left, *up_raw);
      }
    }
  }

  // Fallback when local_position_per_joint is absent: infer ZED's signed
  // canonical rest axes directly from global_root_orientation and world
  // hip/shoulder/spine keypoints without leaking keypoint noise into B0.
  if (orient.global_root && world_points != nullptr) {
    const Mat3 r_root_t = matTranspose(quatToMat(*orient.global_root));
    Vec3 world_up{0.0, 0.0, 1.0};
    if (validPoint((*world_points)[kPelvis]) &&
        validPoint((*world_points)[kNeck])) {
      if (const auto u =
              normalize(*(*world_points)[kNeck] - *(*world_points)[kPelvis])) {
        world_up = *u;
      }
    }
    std::optional<Vec3> world_left;
    if (validPoint((*world_points)[kLeftHip]) &&
        validPoint((*world_points)[kRightHip])) {
      const Vec3 hl = *(*world_points)[kLeftHip] - *(*world_points)[kRightHip];
      if (norm(hl) >= kMinHeadingBaselineM) {
        world_left = normalize(hl);
      }
    }
    if (!world_left && validPoint((*world_points)[kLeftShoulder]) &&
        validPoint((*world_points)[kRightShoulder])) {
      const Vec3 sl =
          *(*world_points)[kLeftShoulder] - *(*world_points)[kRightShoulder];
      if (norm(sl) >= kMinHeadingBaselineM) {
        world_left = normalize(sl);
      }
    }
    if (world_left) {
      const Vec3 u_axis = snapToSignedAxis(matVec(r_root_t, world_up));
      const Vec3 l_local = matVec(r_root_t, *world_left);
      const Vec3 l_perp = l_local - u_axis * dot(l_local, u_axis);
      if (norm(l_perp) >= 0.4) {
        const Vec3 l_axis = snapToSignedAxis(l_perp);
        const Vec3 f_axis = cross(l_axis, u_axis);
        if (norm(f_axis) > 0.5) {
          return matFromCols(f_axis, l_axis, u_axis);
        }
      }
    }
  }

  return matIdentity();
}

Mat3 toAnatomical(const std::optional<Quat> &q, const Mat3 &b0,
                  const Mat3 &b0_t) {
  if (!q) {
    return matIdentity();
  }
  return matMul(b0_t, matMul(quatToMat(*q), b0));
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

bool BodyOrientations::hasAny() const {
  if (global_root) {
    return true;
  }
  for (const auto &q : local) {
    if (q) {
      return true;
    }
  }
  return false;
}

BodyOrientations canonicalBodyOrientations(const PoseArray &poses_msg,
                                           std::size_t body_index,
                                           std::size_t body_count,
                                           int body_format) {
  BodyOrientations out;
  const auto format = decodeBodyFormat(body_format);
  if (format != SkeletonBodyFormat::Body34 &&
      format != SkeletonBodyFormat::Body38) {
    return out;
  }
  const std::size_t stride = bodyFormatKeypointCount(format);
  if (stride == 0 || poses_msg.poses.empty()) {
    return out;
  }

  std::size_t offset = 0;
  if (poses_msg.poses.size() == stride) {
    if (body_count > 1 && body_index > 0) {
      return out;
    }
    offset = 0;
  } else if (body_count > 0 && poses_msg.poses.size() == body_count * stride &&
             body_index < body_count) {
    offset = body_index * stride;
  } else {
    return out;
  }

  auto read_quat = [&](std::size_t source) -> std::optional<Quat> {
    const auto &q = poses_msg.poses[offset + source].orientation;
    return normalizeQuat(q.x, q.y, q.z, q.w);
  };
  auto read_pos = [&](std::size_t source) -> std::optional<Vec3> {
    const auto &p = poses_msg.poses[offset + source].position;
    const Vec3 v{p.x, p.y, p.z};
    if (std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)) {
      return v;
    }
    return std::nullopt;
  };

  out.global_root = read_quat(0);
  auto copy = [&](int destination, std::size_t source) {
    out.local[destination] = read_quat(source);
    out.local_pos[destination] = read_pos(source);
  };

  if (format == SkeletonBodyFormat::Body38) {
    for (std::size_t idx = 1; idx < kNumBody38Points; ++idx) {
      copy(static_cast<int>(idx), idx);
    }
  } else {
    // BODY_34 canonical mapping: PELVIS(0)->NAVAL_SPINE(1)->CHEST_SPINE(2)->
    // NECK(3) / LEFT_CLAVICLE(4)->L_SH(5)->L_EL(6)->L_WR(7) /
    // RIGHT_CLAVICLE(11)->R_SH(12)->R_EL(13)->R_WR(14).
    copy(kSpine1, 1);
    copy(kSpine2, 2);
    out.local[kSpine3] = Quat{0.0, 0.0, 0.0, 1.0};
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
    copy(kRightHip, 22);
  }
  return out;
}

OrientationFilter::OrientationFilter(double time_constant_sec)
    : time_constant_sec_(time_constant_sec) {
  if (!std::isfinite(time_constant_sec_) || time_constant_sec_ < 0.0) {
    throw std::invalid_argument(
        "OrientationFilter time constant must be finite and non-negative");
  }
}

BodyOrientations OrientationFilter::update(const BodyOrientations &raw,
                                           int64_t observation_ns) {
  if (!raw.hasAny()) {
    return raw;
  }
  if (last_update_ns_ && observation_ns < *last_update_ns_) {
    reset();
  }
  double dt_sec = 1.0 / 30.0;
  if (last_update_ns_ && observation_ns > *last_update_ns_) {
    dt_sec = static_cast<double>(observation_ns - *last_update_ns_) * 1e-9;
  } else if (last_update_ns_) {
    dt_sec = 0.0;
  }
  last_update_ns_ = observation_ns;

  const double alpha =
      time_constant_sec_ <= 0.0
          ? 1.0
          : smoothingGain(time_constant_sec_, std::max(dt_sec, 0.0));

  BodyOrientations filtered = raw;
  if (raw.global_root) {
    if (!root_ || alpha >= 1.0) {
      root_ = raw.global_root;
    } else if (alpha > 0.0) {
      root_ = slerpQuat(*root_, *raw.global_root, alpha);
    }
    filtered.global_root = root_;
  } else if (root_) {
    filtered.global_root = root_;
  }

  for (std::size_t idx = 1; idx < kNumBody38Points; ++idx) {
    if (raw.local[idx]) {
      if (!local_[idx] || alpha >= 1.0) {
        local_[idx] = raw.local[idx];
      } else if (alpha > 0.0) {
        local_[idx] = slerpQuat(*local_[idx], *raw.local[idx], alpha);
      }
      filtered.local[idx] = local_[idx];
    } else if (local_[idx]) {
      filtered.local[idx] = local_[idx];
    }
  }
  return filtered;
}

void OrientationFilter::reset() {
  last_update_ns_.reset();
  root_.reset();
  local_.fill(std::nullopt);
}

std::pair<Vec3, Vec3> g1ArmUnitVectors(bool is_left, double shoulder_pitch,
                                       double shoulder_roll,
                                       double shoulder_yaw, double elbow) {
  const auto fk =
      g1ArmFK(is_left, shoulder_pitch, shoulder_roll, shoulder_yaw, elbow);
  return {fk.u, fk.f};
}

JointAngles estimateJointAngles(
    const BodyPoints &points,
    const std::array<double, kNumJoints> *q_seed,
    const BodyOrientations *orientations) {
  JointAngles result;
  auto set = [&](std::size_t index, double value) {
    if (std::isfinite(value)) {
      result.values[index] = value;
      result.valid[index] = true;
    }
  };

  const auto torso_frame = buildTorsoFrame(points);

  // Check if ZED fitted orientations are available and determine rest basis B0.
  const bool have_orient = orientations != nullptr && orientations->hasAny();
  const Mat3 b0 = have_orient ? detectRestBasis(*orientations, &points)
                              : matIdentity();
  const Mat3 b0_t = matTranspose(b0);

  // Compose spine chain from ZED body fitting when present.
  const bool has_spine_orient =
      have_orient && (orientations->local[kSpine1] ||
                      orientations->local[kSpine2] ||
                      orientations->local[kSpine3]);
  Mat3 r_spine_anat = matIdentity();
  if (has_spine_orient) {
    r_spine_anat = matMul(
        toAnatomical(orientations->local[kSpine1], b0, b0_t),
        matMul(toAnatomical(orientations->local[kSpine2], b0, b0_t),
               toAnatomical(orientations->local[kSpine3], b0, b0_t)));
  }

  std::optional<Mat3> r_world_spine3;
  std::optional<Mat3> r_world_pelvis;
  bool torso_orient_consistent = false;
  if (have_orient && orientations->global_root) {
    r_world_pelvis = matMul(quatToMat(*orientations->global_root), b0);
    r_world_spine3 = matMul(*r_world_pelvis, r_spine_anat);
    torso_orient_consistent = true;
    if (torso_frame) {
      const double up_align = dot(matCol(*r_world_spine3, 2), torso_frame->up);
      if (up_align < 0.35) {
        torso_orient_consistent = false;
      }
    }
  }

  // 1. Waist (3 DoF): exact intrinsic Z-X-Y decomposition matching G1 URDF.
  // ZED BODY_38 spine fitting tracks roll/pitch lean well along the 1D spine
  // chain but heavily regularizes axial spine yaw toward zero, so prefer the
  // wide-baseline 3D shoulder vs hip horizontal lines for waist_yaw whenever
  // keypoints are visible and keep arm orientations consistent via the true
  // world torso frame r_world_torso_true.
  const auto kp_hip_yaw = lineHeadingYaw(points[kLeftHip], points[kRightHip]);
  const auto kp_shoulder_yaw =
      lineHeadingYaw(points[kLeftShoulder], points[kRightShoulder]);

  std::optional<double> waist_yaw;
  std::optional<double> waist_roll;
  std::optional<double> waist_pitch;
  std::optional<Mat3> r_world_torso_true;
  Mat3 delta_spine_to_torso = matIdentity();

  if (have_orient && r_world_spine3 && torso_orient_consistent) {
    // Exact intrinsic Z-X-Y yaw from the torso's left column (-r01, r11) avoids
    // roll*pitch cross-coupling in atan2(fwd.y, fwd.x).
    std::optional<double> spine3_yaw;
    if (std::hypot(r_world_spine3->m[0][1], r_world_spine3->m[1][1]) >= 0.25) {
      spine3_yaw =
          std::atan2(-r_world_spine3->m[0][1], r_world_spine3->m[1][1]);
    } else {
      spine3_yaw = matHeadingYaw(*r_world_spine3);
    }
    const auto pelvis_orient_yaw = matHeadingYaw(*r_world_pelvis);
    if (spine3_yaw) {
      const Mat3 r_spine_level = matMul(rotZ(-(*spine3_yaw)), *r_world_spine3);
      waist_roll = std::asin(std::clamp(r_spine_level.m[2][1], -1.0, 1.0));
      waist_pitch =
          std::atan2(-r_spine_level.m[2][0], r_spine_level.m[2][2]);

      if (kp_shoulder_yaw && kp_hip_yaw) {
        waist_yaw = wrapAngle(*kp_shoulder_yaw - *kp_hip_yaw);
      } else if (kp_shoulder_yaw && pelvis_orient_yaw) {
        waist_yaw = wrapAngle(*kp_shoulder_yaw - *pelvis_orient_yaw);
      } else if (pelvis_orient_yaw) {
        const Mat3 r_waist =
            matMul(rotZ(-(*pelvis_orient_yaw)), *r_world_spine3);
        waist_yaw = std::atan2(-r_waist.m[0][1], r_waist.m[1][1]);
      }

      const double torso_yaw_world =
          kp_shoulder_yaw ? *kp_shoulder_yaw : *spine3_yaw;
      r_world_torso_true =
          matMul(rotZ(torso_yaw_world),
                 matMul(rotX(*waist_roll), rotY(*waist_pitch)));
      delta_spine_to_torso =
          matMul(matTranspose(*r_world_torso_true), *r_world_spine3);
    }
  } else if (have_orient && has_spine_orient && !orientations->global_root) {
    waist_yaw = std::atan2(-r_spine_anat.m[0][1], r_spine_anat.m[1][1]);
    waist_roll = std::asin(std::clamp(r_spine_anat.m[2][1], -1.0, 1.0));
    waist_pitch = std::atan2(-r_spine_anat.m[2][0], r_spine_anat.m[2][2]);
  }

  if (!waist_roll && torso_frame) {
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
          waist_yaw = std::atan2(-r01, r11);
        }
        waist_roll = std::asin(std::clamp(r21, -1.0, 1.0));
        waist_pitch = std::atan2(-r20, r22);
      }
    }
  }

  if (!r_world_torso_true && torso_frame) {
    r_world_torso_true =
        matFromCols(torso_frame->forward, torso_frame->left, torso_frame->up);
  }

  if (waist_yaw) {
    set(jointIndex(JointIndex::WaistYaw), *waist_yaw);
  }
  if (waist_roll) {
    set(jointIndex(JointIndex::WaistRoll), *waist_roll);
  }
  if (waist_pitch) {
    set(jointIndex(JointIndex::WaistPitch), *waist_pitch);
  }

  // 2. Arms (4 DoF shoulder/elbow) + Wrists (3 DoF roll/pitch/yaw):
  // ZED fitted SO(3) + bone direction IK, with automatic fallback to keypoints
  // if orientations are absent or disagree with world keypoints.
  auto estimate_arm = [&](int clavicle_idx, int shoulder_idx, int elbow_idx,
                          int wrist_idx, int index1_idx, int pinky1_idx,
                          bool is_left) {
    const std::size_t base = jointIndex(
        is_left ? JointIndex::LeftShoulderPitch : JointIndex::RightShoulderPitch);
    std::array<double, 4> seed_buf{};
    const std::array<double, 4> *arm_seed = nullptr;
    if (q_seed) {
      seed_buf = {(*q_seed)[base], (*q_seed)[base + 1], (*q_seed)[base + 2],
                  (*q_seed)[base + 3]};
      arm_seed = &seed_buf;
    }

    const double side = is_left ? 1.0 : -1.0;
    const Mat3 r_hand_rest =
        matFromCols({0.0, side, 0.0}, {0.0, 0.0, side}, {1.0, 0.0, 0.0});
    const auto r_world_hand_kp =
        buildHandFrameFromKeypoints(points, wrist_idx, index1_idx, pinky1_idx);

    std::array<double, 4> q_arm{};
    bool arm_solved = false;
    bool elbow_valid = false;
    std::optional<Mat3> r_hand_in_torso;

    if (have_orient && orientations->local[shoulder_idx]) {
      const Mat3 r_clav =
          toAnatomical(orientations->local[clavicle_idx], b0, b0_t);
      const Mat3 r_sh =
          toAnatomical(orientations->local[shoulder_idx], b0, b0_t);
      const Mat3 r_ua_in_spine = matMul(r_clav, r_sh);
      // Express ZED's upper arm inside G1's true torso frame so waist yaw
      // computed from shoulders never double-counts arm yaw.
      const Mat3 r_ua_human = matMul(delta_spine_to_torso, r_ua_in_spine);
      const Vec3 rest_arm{0.0, side, 0.0};
      const Vec3 u_des = normalizeOr(matVec(r_ua_human, rest_arm),
                                     {0.0, 0.0, -1.0});

      // Cross-check fitted orientation against world keypoints when available.
      bool consistent = true;
      if (r_world_spine3 && validPoint(points[shoulder_idx]) &&
          validPoint(points[elbow_idx])) {
        const Vec3 upper_kp = *points[elbow_idx] - *points[shoulder_idx];
        const double upper_len = norm(upper_kp);
        if (std::isfinite(upper_len) && upper_len >= kMinUpperArmM &&
            upper_len <= kMaxUpperArmM) {
          const Vec3 u_world_orient =
              matVec(*r_world_spine3, matVec(r_ua_in_spine, rest_arm));
          if (dot(u_world_orient, upper_kp * (1.0 / upper_len)) < 0.35) {
            consistent = false;
          }
        }
      }

      if (consistent) {
        // Exact ZED T-pose to G1 shoulder_yaw_link orientation mapping.
        const Mat3 r_ua_des = matMul(r_ua_human, rotX(side * 0.5 * kPi));

        std::optional<Vec3> f_des;
        std::optional<Mat3> r_fa_human;
        if (orientations->local[elbow_idx]) {
          const Mat3 r_el =
              toAnatomical(orientations->local[elbow_idx], b0, b0_t);
          r_fa_human = matMul(r_ua_human, r_el);
          f_des = normalize(matVec(*r_fa_human, rest_arm));
        } else if (r_world_torso_true && validPoint(points[elbow_idx]) &&
                   validPoint(points[wrist_idx])) {
          const Vec3 forearm = *points[wrist_idx] - *points[elbow_idx];
          const double fore_len = norm(forearm);
          if (std::isfinite(fore_len) && fore_len >= kMinForearmM &&
              fore_len <= kMaxForearmM) {
            f_des = matVec(matTranspose(*r_world_torso_true),
                           forearm * (1.0 / fore_len));
          }
        }

        q_arm = solveArmIK(is_left, u_des, f_des, &r_ua_des, arm_seed);
        set(base + 0, q_arm[0]);
        set(base + 1, q_arm[1]);
        set(base + 2, q_arm[2]);
        elbow_valid = f_des.has_value() || arm_seed != nullptr;
        if (elbow_valid) {
          set(base + 3, q_arm[3]);
        }
        arm_solved = true;

        // Hand / wrist orientation in torso frame.
        if (r_fa_human) {
          const bool has_wr_quat = orientations->local[wrist_idx].has_value();
          const bool wr_is_identity =
              !has_wr_quat ||
              std::abs(orientations->local[wrist_idx]->w) > 0.99999;
          const Mat3 r_wr =
              toAnatomical(orientations->local[wrist_idx], b0, b0_t);
          const Mat3 r_hand_orient =
              matMul(matMul(*r_fa_human, r_wr), r_hand_rest);

          if (r_world_hand_kp && r_world_torso_true) {
            const Mat3 r_hand_kp =
                matMul(matTranspose(*r_world_torso_true), *r_world_hand_kp);
            const double x_align =
                dot(matCol(r_hand_orient, 0), matCol(r_hand_kp, 0));
            const double z_align =
                dot(matCol(r_hand_orient, 2), matCol(r_hand_kp, 2));
            if (wr_is_identity || x_align < 0.35 || z_align < 0.35) {
              r_hand_in_torso = r_hand_kp;
            } else {
              r_hand_in_torso = r_hand_orient;
            }
          } else if (has_wr_quat) {
            r_hand_in_torso = r_hand_orient;
          }
        }
      }
    }

    if (!arm_solved && torso_frame && validPoint(points[elbow_idx])) {
      const Vec3 upper = *points[elbow_idx] - *points[shoulder_idx];
      const double upper_len = norm(upper);
      if (std::isfinite(upper_len) && upper_len >= kMinUpperArmM &&
          upper_len <= kMaxUpperArmM) {
        const Vec3 u_des =
            toTorsoFrame(*torso_frame, upper * (1.0 / upper_len));

        std::optional<Vec3> f_des;
        if (validPoint(points[wrist_idx])) {
          const Vec3 forearm = *points[wrist_idx] - *points[elbow_idx];
          const double fore_len = norm(forearm);
          if (std::isfinite(fore_len) && fore_len >= kMinForearmM &&
              fore_len <= kMaxForearmM) {
            f_des = toTorsoFrame(*torso_frame, forearm * (1.0 / fore_len));
          }
        }

        q_arm = solveArmIK(is_left, u_des, f_des, nullptr, arm_seed);
        set(base + 0, q_arm[0]);
        set(base + 1, q_arm[1]);
        elbow_valid = f_des.has_value() || arm_seed != nullptr;
        if (elbow_valid) {
          set(base + 2, q_arm[2]);
          set(base + 3, q_arm[3]);
        }
        arm_solved = true;
      }
    }

    if (!r_hand_in_torso && r_world_hand_kp && r_world_torso_true) {
      r_hand_in_torso =
          matMul(matTranspose(*r_world_torso_true), *r_world_hand_kp);
    }

    if (arm_solved && elbow_valid && r_hand_in_torso) {
      const auto fk_solved =
          g1ArmFK(is_left, q_arm[0], q_arm[1], q_arm[2], q_arm[3]);
      const Mat3 r_wrist_g1 =
          matMul(matTranspose(fk_solved.r_el), *r_hand_in_torso);
      const double seed_roll = q_seed ? (*q_seed)[base + 4] : 0.0;
      const auto q_wrist = extractWristAngles(r_wrist_g1, seed_roll);
      set(base + 4, q_wrist[0]);
      set(base + 5, q_wrist[1]);
      set(base + 6, q_wrist[2]);
    }
  };

  estimate_arm(kLeftClavicle, kLeftShoulder, kLeftElbow, kLeftWrist,
               kLeftHandIndex1, kLeftHandPinky1, true);
  estimate_arm(kRightClavicle, kRightShoulder, kRightElbow, kRightWrist,
               kRightHandIndex1, kRightHandPinky1, false);
  return result;
}

std::optional<double> estimateHeadingYawFromOrientations(
    const BodyOrientations &orientations, const BodyPoints *world_points) {
  if (!orientations.global_root) {
    return std::nullopt;
  }
  const Mat3 b0 = detectRestBasis(orientations, world_points);
  const Mat3 r_world_pelvis = matMul(quatToMat(*orientations.global_root), b0);
  const Vec3 fwd = matCol(r_world_pelvis, 0);
  if (std::hypot(fwd.x, fwd.y) < 0.25) {
    return std::nullopt;
  }
  return std::atan2(fwd.y, fwd.x);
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

    // All 11 G1 upper-body joints have mechanical stops well inside +-pi;
    // clamp directly instead of wrapping across +-pi through the stop.
    const double raw = std::clamp(angles.values[i], limits_[i].first,
                                  limits_[i].second);
    double y = raw;
    if (has_filtered_[i]) {
      const double diff = raw - filtered_[i];
      const double dx = diff / dt;
      const double a_d = oneEuroAlpha(dt, d_cutoff_hz_);
      dx_filtered_[i] = a_d * dx + (1.0 - a_d) * dx_filtered_[i];
      const double cutoff = min_cutoff_hz_ + beta_ * std::abs(dx_filtered_[i]);
      const double a = oneEuroAlpha(dt, cutoff);
      y = filtered_[i] + a * diff;
    } else {
      dx_filtered_[i] = 0.0;
    }
    filtered_[i] = std::clamp(y, limits_[i].first, limits_[i].second);
    has_filtered_[i] = true;

    if (has_prev_[i]) {
      const double max_step = max_rate_ * dt;
      const double difference = filtered_[i] - prev_[i];
      y = prev_[i] + std::clamp(difference, -max_step, max_step);
    } else {
      y = filtered_[i];
    }

    y = std::clamp(y, limits_[i].first, limits_[i].second);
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
  const double clamped = std::clamp(value, limits_[index].first,
                                    limits_[index].second);
  filtered_[index] = clamped;
  dx_filtered_[index] = 0.0;
  prev_[index] = clamped;
  has_filtered_[index] = true;
  has_prev_[index] = true;
}

TrajectorySmoother::TrajectorySmoother(
    double natural_freq_rad_s, double max_velocity_rad_s,
    double max_acceleration_rad_s2,
    const std::array<double, kNumJoints> &q_init,
    const std::array<double, kNumJoints> &q_min,
    const std::array<double, kNumJoints> &q_max)
    : omega_n_(natural_freq_rad_s), max_vel_(max_velocity_rad_s),
      max_accel_(max_acceleration_rad_s2), q_(q_init), q_min_(q_min),
      q_max_(q_max) {
  if (!std::isfinite(omega_n_) || omega_n_ <= 0.0 ||
      !std::isfinite(max_vel_) || max_vel_ <= 0.0 ||
      !std::isfinite(max_accel_) || max_accel_ <= 0.0) {
    throw std::invalid_argument(
        "TrajectorySmoother frequency, velocity and acceleration must be "
        "finite and positive");
  }
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    q_[i] = std::clamp(q_[i], q_min_[i], q_max_[i]);
  }
  qd_.fill(0.0);
}

void TrajectorySmoother::step(const std::array<double, kNumJoints> &target,
                              double dt_sec) {
  if (!std::isfinite(dt_sec) || dt_sec <= 0.0) {
    return;
  }
  const double dt = std::clamp(dt_sec, 1e-3, 0.05);
  const double wn = std::min(omega_n_, 0.5 / dt);
  const double wn2 = wn * wn;
  const double two_wn = 2.0 * wn;

  for (std::size_t i = 0; i < kNumJoints; ++i) {
    const double q_ref = std::clamp(target[i], q_min_[i], q_max_[i]);
    double a = wn2 * (q_ref - q_[i]) - two_wn * qd_[i];
    a = std::clamp(a, -max_accel_, max_accel_);
    double qd_next = std::clamp(qd_[i] + a * dt, -max_vel_, max_vel_);
    double q_next = q_[i] + 0.5 * (qd_[i] + qd_next) * dt;
    if (q_next <= q_min_[i]) {
      q_next = q_min_[i];
      if (qd_next < 0.0) {
        qd_next = 0.0;
      }
    } else if (q_next >= q_max_[i]) {
      q_next = q_max_[i];
      if (qd_next > 0.0) {
        qd_next = 0.0;
      }
    }
    q_[i] = q_next;
    qd_[i] = qd_next;
  }
}

void TrajectorySmoother::snap(const std::array<double, kNumJoints> &q) {
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    q_[i] = std::clamp(q[i], q_min_[i], q_max_[i]);
  }
  qd_.fill(0.0);
}

bool TrajectorySmoother::settledAt(const std::array<double, kNumJoints> &target,
                                   double pos_tol, double vel_tol) const {
  for (std::size_t i = 0; i < kNumJoints; ++i) {
    if (std::abs(q_[i] - target[i]) > pos_tol || std::abs(qd_[i]) > vel_tol) {
      return false;
    }
  }
  return true;
}

HumanMappingNode::HumanMappingNode(const rclcpp::NodeOptions &options)
    : Node("human_mapping_node", options) {
  input_skeleton_topic_ = declare_parameter<std::string>(
      "input_skeleton_topic", "/zed_fusion/body_trk/skeletons");
  input_poses_topic_ = declare_parameter<std::string>(
      "input_poses_topic", "/zed_fusion/body_trk/skeleton_poses");
  joint_command_topic_ = declare_parameter<std::string>(
      "joint_command_topic", "/human/upper_body_targets");
  collider_topic_ =
      declare_parameter<std::string>("collider_topic", "/human/body_colliders");
  pose_topic_ = declare_parameter<std::string>("pose_topic", "/human/pose");
  fallback_frame_id_ =
      declare_parameter<std::string>("fallback_frame_id", "fusion_world");
  publish_rate_hz_ = declare_parameter<double>("publish_rate_hz", 60.0);
  stale_timeout_sec_ = declare_parameter<double>("stale_timeout_sec", 1.0);
  min_confidence_ = declare_parameter<double>("min_confidence", 30.0);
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
  const double orientation_time_constant_sec =
      declare_parameter<double>("orientation_time_constant_sec", 0.035);
  orientation_match_timeout_sec_ =
      declare_parameter<double>("orientation_match_timeout_sec", 0.2);
  const double angle_min_cutoff_hz =
      declare_parameter<double>("angle_min_cutoff_hz", 1.8);
  const double angle_beta = declare_parameter<double>("angle_beta", 0.25);
  const double angle_d_cutoff_hz =
      declare_parameter<double>("angle_d_cutoff_hz", 1.0);
  const double angle_max_rate_deg =
      declare_parameter<double>("angle_max_rate_deg", 260.0);
  const double trajectory_natural_freq_rad_s =
      declare_parameter<double>("trajectory_natural_freq_rad_s", 14.0);
  const double trajectory_max_velocity_rad_s =
      declare_parameter<double>("trajectory_max_velocity_rad_s", 3.0);
  const double trajectory_max_acceleration_rad_s2 =
      declare_parameter<double>("trajectory_max_acceleration_rad_s2", 18.0);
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
  q_home_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "q_home", {0.0, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
                     0.35, -0.18, 0.0, 0.87, 0.0, 0.0, 0.0}),
      "q_home");
  signs_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "signs", std::vector<double>(kNumJoints, 1.0)),
      "signs");
  gains_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "gains", std::vector<double>(kNumJoints, 1.0)),
      "gains");
  bias_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "bias", std::vector<double>(kNumJoints, 0.0)),
      "bias");
  q_min_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "q_min", {-2.094, -0.416, -0.416, -2.471, -1.271, -2.094, -0.838,
                    -1.578, -1.292, -1.292, -2.471, -1.801, -2.094, -0.838,
                    -1.578, -1.292, -1.292}),
      "q_min");
  q_max_ = vectorToArray(
      declare_parameter<std::vector<double>>(
          "q_max", {2.094, 0.416, 0.416, 2.136, 1.801, 2.094, 1.676,
                    1.578, 1.292, 1.292, 2.136, 1.271, 2.094, 1.676,
                    1.578, 1.292, 1.292}),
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
  orientation_filter_ =
      std::make_unique<OrientationFilter>(orientation_time_constant_sec);
  trajectory_smoother_ = std::make_unique<TrajectorySmoother>(
      trajectory_natural_freq_rad_s, trajectory_max_velocity_rad_s,
      trajectory_max_acceleration_rad_s2, q_home_, q_min_, q_max_);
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
  if (!input_poses_topic_.empty()) {
    poses_sub_ = create_subscription<PoseArray>(
        input_poses_topic_, sensor_qos,
        std::bind(&HumanMappingNode::posesCallback, this,
                  std::placeholders::_1));
  }

  const auto period = std::chrono::nanoseconds(
      static_cast<int64_t>(1e9 / std::max(publish_rate_hz_, 1.0)));
  timer_ = create_wall_timer(period,
                             std::bind(&HumanMappingNode::timerCallback, this));

  RCLCPP_INFO(get_logger(), "human_mapping_node ready: %s (+ %s) -> %s, %s, %s",
              input_skeleton_topic_.c_str(), input_poses_topic_.c_str(),
              joint_command_topic_.c_str(), collider_topic_.c_str(),
              pose_topic_.c_str());
}

void HumanMappingNode::posesCallback(const PoseArray::SharedPtr msg) {
  latest_poses_ = *msg;
  latest_poses_recv_ns_ = now().nanoseconds();
}

BodyOrientations HumanMappingNode::lookupSelectedOrientations(
    const ObjectsStamped &msg, std::size_t object_index, int body_format,
    int64_t now_ns) const {
  if (!latest_poses_ || !latest_poses_recv_ns_) {
    return {};
  }
  const double recv_age =
      static_cast<double>(now_ns - *latest_poses_recv_ns_) * 1e-9;
  if (recv_age < 0.0 || recv_age > orientation_match_timeout_sec_) {
    return {};
  }
  const int64_t skel_ns =
      static_cast<int64_t>(msg.header.stamp.sec) * 1'000'000'000LL +
      static_cast<int64_t>(msg.header.stamp.nanosec);
  const int64_t pose_ns =
      static_cast<int64_t>(latest_poses_->header.stamp.sec) * 1'000'000'000LL +
      static_cast<int64_t>(latest_poses_->header.stamp.nanosec);
  if (skel_ns > 0 && pose_ns > 0 &&
      std::abs(static_cast<double>(skel_ns - pose_ns) * 1e-9) >
          orientation_match_timeout_sec_) {
    return {};
  }
  return canonicalBodyOrientations(*latest_poses_, object_index,
                                   msg.objects.size(), body_format);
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
    const std::size_t object_index =
        static_cast<std::size_t>(selected - msg->objects.data());
    capsules = updateSelectedBody(*selected, object_index, *msg, observation_ns,
                                  now_ns);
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
                                     std::size_t object_index,
                                     const ObjectsStamped &msg,
                                     int64_t observation_ns, int64_t now_ns) {
  preparePointFilters(obj.label_id, observation_ns);
  const auto points = filteredPoints(obj, observation_ns);
  if (point_filter_->jumped()) {
    capsule_filter_->reset();
    heading_filter_->reset();
    heading_estimator_.reset();
    orientation_filter_->reset();
    has_ik_seed_ = false;
  }

  const BodyOrientations raw_orient =
      lookupSelectedOrientations(msg, object_index, obj.body_format, now_ns);
  BodyOrientations filtered_orient;
  const BodyOrientations *orient_ptr = nullptr;
  if (raw_orient.hasAny() &&
      bodyTrackingQuality(obj) != BodyTrackingQuality::Invalid) {
    filtered_orient = orientation_filter_->update(raw_orient, observation_ns);
    orient_ptr = &filtered_orient;
  }

  JointAngles raw_angles;
  const bool estimate_angles = bodyFormatSupportsJointAngles(obj.body_format);
  if (estimate_angles) {
    raw_angles = estimateJointAngles(points, has_ik_seed_ ? &ik_seed_ : nullptr,
                                     orient_ptr);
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
      q_des, estimatePose(points, orient_ptr, observation_ns)};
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
                               const BodyOrientations *orientations,
                               int64_t observation_ns) {
  // Prefer keypoint hip/shoulder heading when available; fall back to fitted
  // global_root_orientation when standing side-on hides the hip baseline.
  auto heading = heading_estimator_.update(points);
  if (!heading && orientations != nullptr) {
    heading = estimateHeadingYawFromOrientations(*orientations, &points);
  }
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
    angle_filter_->seed(i, home);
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
  orientation_filter_->reset();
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
      const double target = signs_[i] * gains_[i] * angles.values[i] + bias_[i];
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
  double dt_sec = 1.0 / std::max(publish_rate_hz_, 1.0);
  if (last_timer_ns_ && now_ns > *last_timer_ns_) {
    dt_sec = static_cast<double>(now_ns - *last_timer_ns_) * 1e-9;
  }
  last_timer_ns_ = now_ns;

  // The colliders cover every body and the joint targets one of them, so
  // each goes stale by itself.
  if (!latest_colliders_ || isStale(latest_colliders_time_ns_, now_ns)) {
    publishColliders(now_time, fallback_frame_id_, {});
  } else {
    publishColliders(latest_colliders_->stamp, latest_colliders_->frame_id,
                     latest_colliders_->capsules);
  }

  if (!latest_result_ || isStale(latest_result_time_ns_, now_ns)) {
    if (!joints_at_home_) {
      trajectory_smoother_->step(q_home_, dt_sec);
      if (trajectory_smoother_->settledAt(q_home_)) {
        trajectory_smoother_->snap(q_home_);
        joints_at_home_ = true;
      }
    }
    publishJointCommand(now_time, trajectory_smoother_->positions(),
                        trajectory_smoother_->velocities());
    return;
  }

  trajectory_smoother_->step(latest_result_->q_des, dt_sec);
  publishJointCommand(latest_result_->stamp, trajectory_smoother_->positions(),
                      trajectory_smoother_->velocities());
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
    const Time &stamp, const std::array<double, kNumJoints> &q_des,
    const std::array<double, kNumJoints> &qd_des) {
  JointState msg;
  msg.header.stamp = stamp;
  msg.name = joint_names_;
  msg.position.assign(q_des.begin(), q_des.end());
  msg.velocity.assign(qd_des.begin(), qd_des.end());
  joint_pub_->publish(msg);
}

void HumanMappingNode::publishJointCommand(
    const rclcpp::Time &stamp, const std::array<double, kNumJoints> &q_des,
    const std::array<double, kNumJoints> &qd_des) {
  publishJointCommand(toMsg(stamp), q_des, qd_des);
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
