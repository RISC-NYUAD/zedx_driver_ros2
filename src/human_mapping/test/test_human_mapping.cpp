#include "human_mapping/human_mapping_node.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

namespace human_mapping {
namespace {

constexpr std::size_t kWaistYaw = jointIndex(JointIndex::WaistYaw);
constexpr std::size_t kWaistRoll = jointIndex(JointIndex::WaistRoll);
constexpr std::size_t kWaistPitch = jointIndex(JointIndex::WaistPitch);
constexpr std::size_t kLeftShoulderPitch =
    jointIndex(JointIndex::LeftShoulderPitch);
constexpr std::size_t kLeftShoulderRoll =
    jointIndex(JointIndex::LeftShoulderRoll);
constexpr std::size_t kLeftShoulderYaw =
    jointIndex(JointIndex::LeftShoulderYaw);
constexpr std::size_t kLeftElbowPitch = jointIndex(JointIndex::LeftElbow);
constexpr std::size_t kLeftWristRoll = jointIndex(JointIndex::LeftWristRoll);
constexpr std::size_t kLeftWristPitch = jointIndex(JointIndex::LeftWristPitch);
constexpr std::size_t kLeftWristYaw = jointIndex(JointIndex::LeftWristYaw);
constexpr std::size_t kRightShoulderPitch =
    jointIndex(JointIndex::RightShoulderPitch);
constexpr std::size_t kRightShoulderRoll =
    jointIndex(JointIndex::RightShoulderRoll);
constexpr std::size_t kRightShoulderYaw =
    jointIndex(JointIndex::RightShoulderYaw);
constexpr std::size_t kRightElbowPitch = jointIndex(JointIndex::RightElbow);
constexpr std::size_t kRightWristRoll = jointIndex(JointIndex::RightWristRoll);
constexpr std::size_t kRightWristPitch =
    jointIndex(JointIndex::RightWristPitch);
constexpr std::size_t kRightWristYaw = jointIndex(JointIndex::RightWristYaw);

double radians(double degrees) { return degrees * kPi / 180.0; }

Vec3 rotateZ(const Vec3 &point, double angle) {
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  return {cosine * point.x - sine * point.y, sine * point.x + cosine * point.y,
          point.z};
}

Vec3 rotateAroundAxis(const Vec3 &point, const Vec3 &axis, double angle) {
  const Vec3 unit = axis * (1.0 / norm(axis));
  const double cosine = std::cos(angle);
  const double sine = std::sin(angle);
  return point * cosine + cross(unit, point) * sine +
         unit * (dot(unit, point) * (1.0 - cosine));
}

BodyPoints makePose(double waist_yaw = 0.0, double left_shoulder_yaw = 0.0,
                    double right_shoulder_yaw = 0.0) {
  BodyPoints points{};
  points[kPelvis] = Vec3{0.0, 0.0, 1.0};
  points[kNeck] = Vec3{0.0, 0.0, 1.7};
  points[kLeftHip] = Vec3{-0.2, 0.0, 0.9};
  points[kRightHip] = Vec3{0.2, 0.0, 0.9};
  points[kLeftKnee] = Vec3{-0.2, 0.0, 0.5};
  points[kRightKnee] = Vec3{0.2, 0.0, 0.5};
  points[kLeftAnkle] = Vec3{-0.2, 0.0, 0.1};
  points[kRightAnkle] = Vec3{0.2, 0.0, 0.1};

  const Vec3 shoulder_center{0.0, 0.0, 1.5};
  const Vec3 left_offset = rotateZ({-0.3, 0.0, 0.0}, waist_yaw);
  const Vec3 right_offset = rotateZ({0.3, 0.0, 0.0}, waist_yaw);
  points[kLeftShoulder] = shoulder_center + left_offset;
  points[kRightShoulder] = shoulder_center + right_offset;

  const Vec3 upper_arm{0.0, 0.0, -0.4};
  points[kLeftElbow] = *points[kLeftShoulder] + upper_arm;
  points[kRightElbow] = *points[kRightShoulder] + upper_arm;

  const Vec3 torso_forward = rotateZ({0.0, 0.3, 0.0}, waist_yaw);
  points[kLeftWrist] =
      *points[kLeftElbow] + rotateZ(torso_forward, left_shoulder_yaw);
  points[kRightWrist] =
      *points[kRightElbow] + rotateZ(torso_forward, right_shoulder_yaw);
  return points;
}

BodyPoints rotatePoseAroundWorldZ(const BodyPoints &input, double angle) {
  BodyPoints output = input;
  for (auto &point : output) {
    if (point) {
      point = rotateZ(*point, angle);
    }
  }
  return output;
}

BodyPoints translatePose(const BodyPoints &input, const Vec3 &offset) {
  BodyPoints output = input;
  for (auto &point : output) {
    if (point) {
      point = *point + offset;
    }
  }
  return output;
}

// Place an arm in makePose()'s frame (+X right, +Y forward, +Z up) from exact G1 FK.
void setArmFromG1Shoulder(BodyPoints &points, bool is_left, double pitch,
                          double roll, double yaw, double elbow = 0.0,
                          double upper_len = 0.4, double fore_len = 0.3) {
  const int shoulder = is_left ? kLeftShoulder : kRightShoulder;
  const int elbow_idx = is_left ? kLeftElbow : kRightElbow;
  const int wrist = is_left ? kLeftWrist : kRightWrist;

  const auto [u_t, f_t] = g1ArmUnitVectors(is_left, pitch, roll, yaw, elbow);
  // makePose torso: fwd=(0,1,0), left=(-1,0,0), up=(0,0,1).
  const Vec3 u_w{-u_t.y, u_t.x, u_t.z};
  const Vec3 f_w{-f_t.y, f_t.x, f_t.z};
  points[elbow_idx] = *points[shoulder] + u_w * upper_len;
  points[wrist] = *points[elbow_idx] + f_w * fore_len;
}

void expectNear(double actual, double expected, double tolerance = 1e-9) {
  EXPECT_NEAR(wrapAngle(actual - expected), 0.0, tolerance);
}

const CapsuleData *findCapsule(const std::vector<CapsuleData> &capsules,
                               const std::string &name) {
  const auto match = std::find_if(
      capsules.begin(), capsules.end(),
      [&](const CapsuleData &capsule) { return capsule.name == name; });
  return match == capsules.end() ? nullptr : &*match;
}

void expectVecNear(const Vec3 &actual, const Vec3 &expected,
                   double tolerance = 1e-9) {
  EXPECT_NEAR(actual.x, expected.x, tolerance);
  EXPECT_NEAR(actual.y, expected.y, tolerance);
  EXPECT_NEAR(actual.z, expected.z, tolerance);
}

void setObjectPoint(Object &object, std::size_t index, const Vec3 &point) {
  object.skeleton_3d.keypoints[index].kp = {static_cast<float>(point.x),
                                            static_cast<float>(point.y),
                                            static_cast<float>(point.z)};
}

Object encodePose(const BodyPoints &points, int body_format) {
  Object object;
  object.body_format = static_cast<int8_t>(body_format);

  auto copy = [&](std::size_t destination, int source) {
    if (points[source]) {
      setObjectPoint(object, destination, *points[source]);
    }
  };

  switch (decodeBodyFormat(body_format)) {
  case SkeletonBodyFormat::Body18:
    copy(1, kNeck);
    copy(2, kRightShoulder);
    copy(3, kRightElbow);
    copy(4, kRightWrist);
    copy(5, kLeftShoulder);
    copy(6, kLeftElbow);
    copy(7, kLeftWrist);
    copy(8, kRightHip);
    copy(9, kRightKnee);
    copy(10, kRightAnkle);
    copy(11, kLeftHip);
    copy(12, kLeftKnee);
    copy(13, kLeftAnkle);
    break;
  case SkeletonBodyFormat::Body34:
    copy(0, kPelvis);
    copy(3, kNeck);
    copy(5, kLeftShoulder);
    copy(6, kLeftElbow);
    copy(7, kLeftWrist);
    copy(12, kRightShoulder);
    copy(13, kRightElbow);
    copy(14, kRightWrist);
    copy(18, kLeftHip);
    copy(19, kLeftKnee);
    copy(20, kLeftAnkle);
    copy(22, kRightHip);
    copy(23, kRightKnee);
    copy(24, kRightAnkle);
    break;
  case SkeletonBodyFormat::Body38:
    for (std::size_t index = 0; index < kNumBody38Points; ++index) {
      copy(index, static_cast<int>(index));
    }
    break;
  case SkeletonBodyFormat::Unsupported:
    break;
  }
  return object;
}

TEST(BodyFormat, SupportsSdkAndLegacyValuesForCapsules) {
  EXPECT_EQ(decodeBodyFormat(0), SkeletonBodyFormat::Body18);
  EXPECT_EQ(decodeBodyFormat(1), SkeletonBodyFormat::Body34);
  EXPECT_EQ(decodeBodyFormat(2), SkeletonBodyFormat::Body38);
  EXPECT_EQ(decodeBodyFormat(18), SkeletonBodyFormat::Body18);
  EXPECT_EQ(decodeBodyFormat(34), SkeletonBodyFormat::Body34);
  EXPECT_EQ(decodeBodyFormat(38), SkeletonBodyFormat::Body38);
  EXPECT_EQ(decodeBodyFormat(17), SkeletonBodyFormat::Unsupported);

  EXPECT_EQ(bodyFormatKeypointCount(SkeletonBodyFormat::Body18), 18U);
  EXPECT_EQ(bodyFormatKeypointCount(SkeletonBodyFormat::Body34), 34U);
  EXPECT_EQ(bodyFormatKeypointCount(SkeletonBodyFormat::Body38), 38U);
  EXPECT_TRUE(bodyFormatSupportsCapsules(0));
  EXPECT_TRUE(bodyFormatSupportsCapsules(1));
  EXPECT_TRUE(bodyFormatSupportsCapsules(2));
  EXPECT_FALSE(bodyFormatSupportsCapsules(17));

  EXPECT_TRUE(bodyFormatSupportsJointAngles(0));
  EXPECT_TRUE(bodyFormatSupportsJointAngles(1));
  EXPECT_TRUE(bodyFormatSupportsJointAngles(2));
  EXPECT_FALSE(bodyFormatSupportsJointAngles(17));
}

TEST(BodyFormat, Body18SynthesizesPelvisAtHipMidpoint) {
  BodyPoints source = makePose();
  source[kLeftHip] = Vec3{-0.24, 0.08, 0.92};
  source[kRightHip] = Vec3{0.18, 0.04, 0.96};

  const BodyPoints canonical = canonicalBodyPoints(encodePose(source, 0));
  ASSERT_TRUE(canonical[kPelvis]);
  ASSERT_TRUE(canonical[kLeftHip]);
  ASSERT_TRUE(canonical[kRightHip]);
  expectVecNear(*canonical[kPelvis], {-0.03, 0.06, 0.94}, 1e-7);
  expectVecNear(*canonical[kLeftHip], *source[kLeftHip], 1e-7);
  expectVecNear(*canonical[kRightHip], *source[kRightHip], 1e-7);
}

TEST(BodyFormat, AllSupportedFormatsBuildEquivalentCapsules) {
  BodyPoints source = makePose();
  source[kPelvis] = 0.5 * (*source[kLeftHip] + *source[kRightHip]);

  const auto reference = buildBodyCapsules(
      canonicalBodyPoints(encodePose(source, 2)), BodyCapsuleConfig{});
  ASSERT_EQ(reference.size(), 9U);

  for (const int body_format : {0, 1, 2}) {
    const BodyPoints canonical =
        canonicalBodyPoints(encodePose(source, body_format));
    const auto capsules = buildBodyCapsules(canonical, BodyCapsuleConfig{});
    ASSERT_EQ(capsules.size(), reference.size())
        << "body_format=" << body_format;
    for (std::size_t index = 0; index < reference.size(); ++index) {
      EXPECT_EQ(capsules[index].name, reference[index].name);
      expectVecNear(capsules[index].a, reference[index].a, 1e-7);
      expectVecNear(capsules[index].b, reference[index].b, 1e-7);
      EXPECT_DOUBLE_EQ(capsules[index].radius, reference[index].radius);
    }
  }
}

TEST(BodyFormat, AllSupportedFormatsGiveTheSameJointAngles) {
  BodyPoints source = makePose();
  setArmFromG1Shoulder(source, true, -0.8, 0.55, radians(40.0), 0.15);
  setArmFromG1Shoulder(source, false, 0.65, -0.45, radians(-35.0), -0.2);
  // BODY_18 has no pelvis keypoint, so the reference pose puts it where
  // BODY_18 reconstructs it.
  source[kPelvis] = 0.5 * (*source[kLeftHip] + *source[kRightHip]);

  const JointAngles reference =
      estimateJointAngles(canonicalBodyPoints(encodePose(source, 2)));
  for (const std::size_t index :
       {kLeftShoulderPitch, kLeftShoulderRoll, kLeftShoulderYaw,
        kLeftElbowPitch, kRightShoulderPitch, kRightShoulderRoll,
        kRightShoulderYaw, kRightElbowPitch}) {
    ASSERT_TRUE(reference.valid[index]) << "joint " << index;
  }
  expectNear(reference.values[kLeftShoulderPitch], -0.8, 1e-2);
  expectNear(reference.values[kLeftShoulderRoll], 0.55, 1e-2);
  expectNear(reference.values[kLeftShoulderYaw], radians(40.0), 1e-2);
  expectNear(reference.values[kLeftElbowPitch], 0.15, 1e-2);
  expectNear(reference.values[kRightShoulderPitch], 0.65, 1e-2);
  expectNear(reference.values[kRightShoulderRoll], -0.45, 1e-2);
  expectNear(reference.values[kRightShoulderYaw], radians(-35.0), 1e-2);
  expectNear(reference.values[kRightElbowPitch], -0.2, 1e-2);

  for (const int body_format : {0, 1}) {
    const JointAngles angles = estimateJointAngles(
        canonicalBodyPoints(encodePose(source, body_format)));
    for (std::size_t index = 0; index < kNumJoints; ++index) {
      EXPECT_EQ(angles.valid[index], reference.valid[index])
          << "body_format=" << body_format << " joint " << index;
      EXPECT_NEAR(angles.values[index], reference.values[index], 1e-4)
          << "body_format=" << body_format << " joint " << index;
    }
  }
}

TEST(StickyBodySelector, PicksTheMostConfidentBodyFirstAndThenHoldsIt) {
  StickyBodySelector selector(10.0, 3);
  EXPECT_EQ(selector.select({}), -1);
  EXPECT_FALSE(selector.currentId());

  EXPECT_EQ(selector.select({{4, 80.0}, {7, 90.0}}), 1);
  ASSERT_TRUE(selector.currentId());
  EXPECT_EQ(*selector.currentId(), 7);

  // Body 7 keeps the selection wherever it sits in the message and however
  // long another body is more confident by less than the margin.
  for (int frame = 0; frame < 20; ++frame) {
    EXPECT_EQ(selector.select({{7, 85.0}, {4, 94.9}}), 0);
    EXPECT_EQ(selector.select({{4, 94.9}, {7, 85.0}}), 1);
  }
  EXPECT_EQ(*selector.currentId(), 7);
}

TEST(StickyBodySelector, SwitchesAfterTheMarginHoldsForEnoughFrames) {
  StickyBodySelector selector(10.0, 3);
  ASSERT_EQ(selector.select({{7, 80.0}, {4, 60.0}}), 0);

  EXPECT_EQ(selector.select({{7, 80.0}, {4, 90.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 90.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 90.0}}), 1);
  EXPECT_EQ(*selector.currentId(), 4);

  // The new body is held in the same way.
  EXPECT_EQ(selector.select({{7, 95.0}, {4, 90.0}}), 1);
}

TEST(StickyBodySelector, InterruptedOrChangedChallengerStartsTheCountAgain) {
  StickyBodySelector selector(10.0, 3);
  ASSERT_EQ(selector.select({{7, 80.0}, {4, 60.0}, {5, 60.0}}), 0);

  // Two frames clearly better, one frame not, then two more: never three in
  // a row.
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 60.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 60.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 89.0}, {5, 60.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 60.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 60.0}}), 0);

  // A different body becomes the best challenger: its count starts at one.
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 99.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 99.0}}), 0);
  EXPECT_EQ(selector.select({{7, 80.0}, {4, 95.0}, {5, 99.0}}), 2);
  EXPECT_EQ(*selector.currentId(), 5);

  // A message without bodies also interrupts a challenger.
  EXPECT_EQ(selector.select({{5, 70.0}, {4, 95.0}}), 0);
  EXPECT_EQ(selector.select({{5, 70.0}, {4, 95.0}}), 0);
  EXPECT_EQ(selector.select({}), -1);
  EXPECT_EQ(selector.select({{5, 70.0}, {4, 95.0}}), 0);
  EXPECT_EQ(*selector.currentId(), 5);
}

TEST(StickyBodySelector, AbsentBodyIsReplacedAtOnce) {
  StickyBodySelector selector(10.0, 30);
  ASSERT_EQ(selector.select({{7, 90.0}, {4, 60.0}, {5, 70.0}}), 0);

  EXPECT_EQ(selector.select({{4, 60.0}, {5, 70.0}}), 1);
  EXPECT_EQ(*selector.currentId(), 5);

  // Body 7 coming back does not take the selection back without the margin.
  EXPECT_EQ(selector.select({{7, 79.0}, {4, 60.0}, {5, 70.0}}), 2);
}

TEST(StickyBodySelector, BodiesWithoutATrackingIdAreNeverHeld) {
  StickyBodySelector selector(10.0, 3);
  EXPECT_EQ(selector.select({{-1, 60.0}, {-1, 90.0}}), 1);
  EXPECT_FALSE(selector.currentId());
  EXPECT_EQ(selector.select({{-1, 61.0}, {-1, 60.0}}), 0);
  EXPECT_FALSE(selector.currentId());

  // A tracked body is held once it is the best one, also against untracked
  // bodies inside the margin.
  EXPECT_EQ(selector.select({{-1, 60.0}, {3, 70.0}}), 1);
  EXPECT_EQ(*selector.currentId(), 3);
  EXPECT_EQ(selector.select({{-1, 79.0}, {3, 70.0}}), 1);

  // An untracked body that wins is used but not held.
  EXPECT_EQ(selector.select({{-1, 95.0}, {3, 70.0}}), 1);
  EXPECT_EQ(selector.select({{-1, 95.0}, {3, 70.0}}), 1);
  EXPECT_EQ(selector.select({{-1, 95.0}, {3, 70.0}}), 0);
  EXPECT_FALSE(selector.currentId());
  EXPECT_EQ(selector.select({{-1, 60.0}, {3, 70.0}}), 1);
  EXPECT_EQ(*selector.currentId(), 3);
}

TEST(StickyBodySelector, ResetAndInvalidParameters) {
  StickyBodySelector selector(10.0, 30);
  ASSERT_EQ(selector.select({{7, 60.0}, {4, 50.0}}), 0);
  selector.reset();
  EXPECT_FALSE(selector.currentId());
  EXPECT_EQ(selector.select({{7, 60.0}, {4, 65.0}}), 1);

  // One frame is enough when switch_frames is 1.
  StickyBodySelector immediate(10.0, 1);
  ASSERT_EQ(immediate.select({{7, 60.0}, {4, 50.0}}), 0);
  EXPECT_EQ(immediate.select({{7, 60.0}, {4, 70.0}}), 1);

  EXPECT_THROW(StickyBodySelector(-1.0, 30), std::invalid_argument);
  EXPECT_THROW(
      StickyBodySelector(std::numeric_limits<double>::quiet_NaN(), 30),
      std::invalid_argument);
  EXPECT_THROW(StickyBodySelector(10.0, 0), std::invalid_argument);
}

TEST(EstimateHeadingYaw, HipLineGivesTheFacingDirection) {
  // makePose has the right hip at +x, so the body faces +y.
  const auto yaw = estimateHeadingYaw(makePose());
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0);

  // A G1-shaped human facing +x in a z-up world has its right hip at -y.
  BodyPoints facing_x{};
  facing_x[kLeftHip] = Vec3{0.3, 0.1, 0.8};
  facing_x[kRightHip] = Vec3{0.3, -0.1, 0.8};
  const auto facing_x_yaw = estimateHeadingYaw(facing_x);
  ASSERT_TRUE(facing_x_yaw);
  expectNear(*facing_x_yaw, 0.0);

  // The hips decide, not the shoulders, and a height difference between the
  // hips does not change the heading.
  BodyPoints twisted = makePose(radians(50.0));
  twisted[kRightHip] = *twisted[kRightHip] + Vec3{0.0, 0.0, 0.07};
  const auto twisted_yaw = estimateHeadingYaw(twisted);
  ASSERT_TRUE(twisted_yaw);
  expectNear(*twisted_yaw, kPi / 2.0);
}

TEST(EstimateHeadingYaw, FollowsARotationAboutTheVerticalAxis) {
  for (const double rotation :
       {radians(35.0), radians(-120.0), radians(170.0), radians(-90.0)}) {
    const auto yaw =
        estimateHeadingYaw(rotatePoseAroundWorldZ(makePose(), rotation));
    ASSERT_TRUE(yaw) << "rotation=" << rotation;
    expectNear(*yaw, kPi / 2.0 + rotation);
  }
}

TEST(EstimateHeadingYaw, FallsBackToTheShoulderLineWhenAHipIsMissing) {
  BodyPoints points = makePose(radians(30.0));
  points[kLeftHip].reset();
  const auto yaw = estimateHeadingYaw(points);
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0 + radians(30.0));
}

TEST(EstimateHeadingYaw, InvalidWithoutAUsableLine) {
  BodyPoints no_lines = makePose();
  no_lines[kRightHip].reset();
  no_lines[kLeftShoulder].reset();
  EXPECT_FALSE(estimateHeadingYaw(no_lines));
  EXPECT_FALSE(estimateHeadingYaw(BodyPoints{}));

  BodyPoints vertical = makePose();
  vertical[kRightHip] = *vertical[kLeftHip] + Vec3{0.0, 0.0, 0.4};
  EXPECT_FALSE(estimateHeadingYaw(vertical));

  BodyPoints collapsed = makePose();
  collapsed[kRightHip] = *collapsed[kLeftHip] + Vec3{0.005, 0.0, 0.0};
  EXPECT_FALSE(estimateHeadingYaw(collapsed));

  // A hip line of a few centimetres, as for a person seen side-on, is mostly
  // keypoint noise. The 0.13 m of a G1-shaped simulated human is enough.
  BodyPoints side_on = makePose();
  side_on[kRightHip] = *side_on[kLeftHip] + Vec3{0.06, 0.0, 0.3};
  EXPECT_FALSE(estimateHeadingYaw(side_on));
  BodyPoints narrow = makePose();
  narrow[kRightHip] = *narrow[kLeftHip] + Vec3{0.129, 0.0, 0.0};
  const auto narrow_yaw = estimateHeadingYaw(narrow);
  ASSERT_TRUE(narrow_yaw);
  expectNear(*narrow_yaw, kPi / 2.0);
}

TEST(HeadingEstimator, ShoulderFallbackContinuesTheHipHeading) {
  HeadingEstimator estimator;
  BodyPoints twisted = makePose(radians(40.0));
  auto yaw = estimator.update(twisted);
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0);

  // The shoulders are 40 deg ahead of the hips. Without the left hip the
  // heading must not move by that twist.
  twisted[kLeftHip].reset();
  yaw = estimator.update(twisted);
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0);

  // It still follows the body turning as a whole.
  yaw = estimator.update(rotatePoseAroundWorldZ(twisted, radians(25.0)));
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0 + radians(25.0));

  // A body whose hips were never seen has only the shoulder line.
  estimator.reset();
  yaw = estimator.update(twisted);
  ASSERT_TRUE(yaw);
  expectNear(*yaw, kPi / 2.0 + radians(40.0));

  BodyPoints no_line = twisted;
  no_line[kLeftShoulder].reset();
  EXPECT_FALSE(estimator.update(no_line));

  // Hips that are both seen but too close together are not replaced by the
  // shoulders.
  BodyPoints collapsed = makePose(radians(40.0));
  collapsed[kRightHip] = *collapsed[kLeftHip] + Vec3{0.005, 0.0, 0.0};
  EXPECT_FALSE(estimator.update(collapsed));
}

TEST(HeadingFilter, SmoothsAcrossTheWrapAndRestartsAfterReset) {
  HeadingFilter filter(0.25);
  EXPECT_FALSE(filter.value());
  expectNear(*filter.update(radians(170.0)), radians(170.0));

  // From 170 deg toward -170 deg is +20 deg through 180, not -340 deg.
  expectNear(*filter.update(radians(-170.0)), radians(175.0));
  expectNear(*filter.update(radians(-170.0)), radians(178.75));
  const double crossed = *filter.update(radians(-170.0));
  expectNear(crossed, radians(-178.4375));
  EXPECT_LE(std::abs(crossed), kPi);
  ASSERT_TRUE(filter.value());
  expectNear(*filter.value(), crossed);

  filter.reset();
  EXPECT_FALSE(filter.value());
  expectNear(*filter.update(radians(-40.0)), radians(-40.0));

  HeadingFilter unfiltered(1.0);
  unfiltered.update(radians(10.0));
  expectNear(*unfiltered.update(radians(-95.0)), radians(-95.0));

  EXPECT_THROW(HeadingFilter(0.0), std::invalid_argument);
  EXPECT_THROW(HeadingFilter(1.5), std::invalid_argument);
  EXPECT_THROW(HeadingFilter(0.25, 0.0), std::invalid_argument);
  EXPECT_THROW(HeadingFilter(0.25, 1.0, 0), std::invalid_argument);
}

TEST(HeadingFilter, JumpIsLeftOutUntilItPersistsAndThenTakenUnsmoothed) {
  HeadingFilter filter(0.25, radians(60.0), 3);
  expectNear(*filter.update(radians(10.0)), radians(10.0));

  // One message with left and right swapped changes nothing.
  EXPECT_FALSE(filter.update(radians(190.0)));
  expectNear(*filter.value(), radians(10.0));
  expectNear(*filter.update(radians(14.0)), radians(11.0));

  // Two messages at one far heading, then a different far heading: the count
  // starts again, and the third message in a row at that one is taken as it
  // is.
  EXPECT_FALSE(filter.update(radians(190.0)));
  EXPECT_FALSE(filter.update(radians(-170.0)));
  EXPECT_FALSE(filter.update(radians(100.0)));
  EXPECT_FALSE(filter.update(radians(110.0)));
  const auto taken = filter.update(radians(105.0));
  ASSERT_TRUE(taken);
  expectNear(*taken, radians(105.0));

  expectNear(*filter.update(radians(125.0)), radians(110.0));
}

TEST(HeadingFilter, OutputNeverSweepsThroughAJump) {
  // With the node's defaults, every output step is either at most
  // alpha * max_step = 15 deg, or the whole jump at once. A consumer with a
  // 45 deg jump threshold therefore sees a flip as one jump, never as a turn.
  for (const double jump : {radians(180.0), radians(120.0), radians(-90.0),
                            radians(61.0)}) {
    HeadingFilter filter(0.25, radians(60.0), 5);
    double previous = *filter.update(0.3);
    int outputs_during_confirmation = 0;
    int large_steps = 0;
    for (int frame = 0; frame < 20; ++frame) {
      const auto output = filter.update(0.3 + jump);
      if (!output) {
        continue;
      }
      if (frame < 4) {
        ++outputs_during_confirmation;
      }
      const double step = std::abs(wrapAngle(*output - previous));
      if (step > radians(45.0)) {
        ++large_steps;
      } else {
        EXPECT_LE(step, radians(15.0) + 1e-12) << "jump=" << jump;
      }
      previous = *output;
    }
    EXPECT_EQ(outputs_during_confirmation, 0) << "jump=" << jump;
    EXPECT_EQ(large_steps, 1) << "jump=" << jump;
    expectNear(previous, 0.3 + jump);
  }

  // A turn inside the limit is followed, smoothed.
  HeadingFilter filter(0.25, radians(60.0), 5);
  double previous = *filter.update(0.3);
  for (int frame = 0; frame < 40; ++frame) {
    const auto output = filter.update(0.3 + radians(55.0));
    ASSERT_TRUE(output);
    EXPECT_LE(std::abs(wrapAngle(*output - previous)), radians(15.0));
    previous = *output;
  }
  expectNear(previous, 0.3 + radians(55.0), 1e-4);
}

TEST(EstimateJointAngles, WaistYawTracksRelativeShoulderTwist) {
  for (const double expected : {radians(45.0), radians(-35.0)}) {
    const JointAngles angles = estimateJointAngles(makePose(expected));
    ASSERT_TRUE(angles.valid[kWaistYaw]);
    expectNear(angles.values[kWaistYaw], expected, 1e-6);
  }
}

TEST(EstimateJointAngles, ExactG1FKRoundsTripsCoupledShoulderAndWaistPoses) {
  // Coupled pitch + roll + yaw + elbow across both arms (tests the +-16 deg
  // G1 shoulder-pitch tilt and link offsets) plus scale invariance.
  const std::array<std::array<double, 4>, 4> left_cases{{
      {-1.2, 0.45, 0.5, 0.1},
      {-2.0, 0.30, -0.4, 0.35},
      {0.4, 1.15, 0.7, -0.25},
      {0.0, 0.18, 0.0, 0.87},
  }};
  for (const auto &q : left_cases) {
    for (const double scale : {0.7, 1.0, 1.4}) {
      BodyPoints pose = makePose();
      setArmFromG1Shoulder(pose, true, q[0], q[1], q[2], q[3], 0.3 * scale,
                           0.25 * scale);
      setArmFromG1Shoulder(pose, false, q[0], -q[1], -q[2], q[3], 0.3 * scale,
                           0.25 * scale);
      const JointAngles out = estimateJointAngles(pose);
      EXPECT_NEAR(out.values[kLeftShoulderPitch], q[0], 0.015);
      EXPECT_NEAR(out.values[kLeftShoulderRoll], q[1], 0.015);
      EXPECT_NEAR(out.values[kLeftShoulderYaw], q[2], 0.02);
      EXPECT_NEAR(out.values[kLeftElbowPitch], q[3], 0.015);
      EXPECT_NEAR(out.values[kRightShoulderPitch], q[0], 0.015);
      EXPECT_NEAR(out.values[kRightShoulderRoll], -q[1], 0.015);
      EXPECT_NEAR(out.values[kRightShoulderYaw], -q[2], 0.02);
      EXPECT_NEAR(out.values[kRightElbowPitch], q[3], 0.015);
    }
  }
}

TEST(EstimateJointAngles, RelativeYawsIgnoreRigidWorldHeading) {
  BodyPoints original = makePose(radians(30.0));
  setArmFromG1Shoulder(original, true, -0.6, 0.4, radians(40.0), 0.2);
  setArmFromG1Shoulder(original, false, -0.5, -0.35, radians(-25.0), 0.3);
  const BodyPoints rotated = rotatePoseAroundWorldZ(original, radians(70.0));

  const JointAngles before = estimateJointAngles(original);
  const JointAngles after = estimateJointAngles(rotated);
  for (const std::size_t index :
       {kWaistYaw, kWaistRoll, kWaistPitch, kLeftShoulderPitch,
        kLeftShoulderRoll, kLeftShoulderYaw, kLeftElbowPitch,
        kRightShoulderPitch, kRightShoulderRoll, kRightShoulderYaw,
        kRightElbowPitch}) {
    ASSERT_TRUE(before.valid[index]) << index;
    ASSERT_TRUE(after.valid[index]) << index;
    expectNear(after.values[index], before.values[index], 1e-4);
  }
}

TEST(EstimateJointAngles, Body38SpineAndClaviclesResistShoulderShrugs) {
  BodyPoints shrugged = makePose();
  shrugged[kSpine3] = Vec3{0.0, 0.0, 1.55};
  shrugged[kLeftClavicle] = Vec3{-0.12, 0.0, 1.52};
  shrugged[kRightClavicle] = Vec3{0.12, 0.0, 1.53};
  // Raise right shoulder 8 cm (typical single-arm overhead shrug).
  shrugged[kRightShoulder] = *shrugged[kRightShoulder] + Vec3{0.0, 0.0, 0.08};
  const JointAngles out = estimateJointAngles(shrugged);
  ASSERT_TRUE(out.valid[kWaistRoll]);
  ASSERT_TRUE(out.valid[kWaistPitch]);
  EXPECT_LT(std::abs(out.values[kWaistRoll]), 0.04);
  EXPECT_LT(std::abs(out.values[kWaistPitch]), 0.04);
}

TEST(EstimateJointAngles, StraightArmAndMissingWristDegradeSmoothly) {
  // Straight hanging arm: valid, finite, elbow near G1 straight angle (1.385).
  BodyPoints straight = makePose();
  straight[kLeftWrist] = *straight[kLeftElbow] + Vec3{0.0, 0.0, -0.3};
  const JointAngles straight_out = estimateJointAngles(straight);
  ASSERT_TRUE(straight_out.valid[kLeftShoulderPitch]);
  ASSERT_TRUE(straight_out.valid[kLeftShoulderRoll]);
  ASSERT_TRUE(straight_out.valid[kLeftShoulderYaw]);
  ASSERT_TRUE(straight_out.valid[kLeftElbowPitch]);
  EXPECT_NEAR(straight_out.values[kLeftElbowPitch], 1.385, 0.05);

  // Missing wrist still solves shoulder pitch & roll accurately.
  BodyPoints no_wrist = makePose();
  setArmFromG1Shoulder(no_wrist, true, -0.9, 0.5, 0.0, 0.2);
  no_wrist[kLeftWrist].reset();
  const JointAngles missing_out = estimateJointAngles(no_wrist);
  ASSERT_TRUE(missing_out.valid[kLeftShoulderPitch]);
  ASSERT_TRUE(missing_out.valid[kLeftShoulderRoll]);
  EXPECT_NEAR(missing_out.values[kLeftShoulderPitch], -0.9, 0.05);
  EXPECT_NEAR(missing_out.values[kLeftShoulderRoll], 0.5, 0.05);
}

// The upper arm raised sideways by `degrees` from hanging, with the elbow
// `fore_aft` metres in front of the shoulder line.
BodyPoints sidewaysRaise(bool is_left, double degrees, double fore_aft) {
  BodyPoints points = makePose();
  const int shoulder = is_left ? kLeftShoulder : kRightShoulder;
  const int elbow = is_left ? kLeftElbow : kRightElbow;
  const int wrist = is_left ? kLeftWrist : kRightWrist;
  const double side = is_left ? -1.0 : 1.0;
  points[elbow] = *points[shoulder] +
                  Vec3{side * 0.3 * std::sin(radians(degrees)), fore_aft,
                       -0.3 * std::cos(radians(degrees))};
  points[wrist] = *points[elbow] + Vec3{0.0, 0.25, 0.0};
  return points;
}

TEST(EstimateJointAngles, SidewaysRaiseWithNoisyElbowNeverFlipsShoulderPitch) {
  for (const bool is_left : {true, false}) {
    const std::size_t pitch =
        is_left ? kLeftShoulderPitch : kRightShoulderPitch;
    const std::size_t roll = is_left ? kLeftShoulderRoll : kRightShoulderRoll;
    std::array<double, kNumJoints> seed{};
    AngleFilter filter(1.6, 0.45, 220.0);
    bool seeded = false;
    double prev_pitch = 0.0;
    double prev_filt_pitch = 0.0;
    int frame = 0;
    for (int degrees = 30; degrees <= 130; degrees += 2) {
      const double fore_aft = (frame++ % 2 == 0) ? 0.03 : -0.03;
      const JointAngles angles = estimateJointAngles(
          sidewaysRaise(is_left, degrees, fore_aft), seeded ? &seed : nullptr);
      const JointAngles filt = filter.update(angles, 1.0 / 30.0);
      ASSERT_TRUE(angles.valid[pitch]) << degrees;
      ASSERT_TRUE(angles.valid[roll]) << degrees;
      if (seeded) {
        // Warm-started LM IK never jumps 180 deg across horizontal T-pose.
        EXPECT_LT(std::abs(angles.values[pitch] - prev_pitch), radians(30.0))
            << "raw pitch jumped at degrees=" << degrees;
        EXPECT_LT(std::abs(filt.values[pitch] - prev_filt_pitch), radians(10.0))
            << "filtered pitch jumped at degrees=" << degrees;
      }
      prev_pitch = angles.values[pitch];
      prev_filt_pitch = filt.values[pitch];
      seed = angles.values;
      seeded = true;
    }
  }
}

TEST(BodyCapsules, WaistTwistDoesNotRotateIndependentTrackedLimbs) {
  const BodyPoints neutral = makePose();
  BodyPoints twisted = makePose(radians(55.0), radians(30.0), radians(-25.0));
  twisted[kLeftWrist] = *twisted[kLeftElbow] + Vec3{0.0, 0.0, -0.3};

  const auto neutral_capsules = buildBodyCapsules(neutral, BodyCapsuleConfig{});
  const auto twisted_capsules = buildBodyCapsules(twisted, BodyCapsuleConfig{});

  struct ExpectedCapsule {
    const char *name;
    int a;
    int b;
    double radius;
  };
  const std::array<ExpectedCapsule, 9> expected = {{
      {"torso", kPelvis, kNeck, 0.15},
      {"left_arm", kLeftElbow, kLeftWrist, 0.075},
      {"right_arm", kRightElbow, kRightWrist, 0.075},
      {"left_shoulder", kLeftShoulder, kLeftElbow, 0.075},
      {"right_shoulder", kRightShoulder, kRightElbow, 0.075},
      {"left_thigh", kLeftHip, kLeftKnee, 0.0975},
      {"right_thigh", kRightHip, kRightKnee, 0.0975},
      {"left_shin", kLeftKnee, kLeftAnkle, 0.0975},
      {"right_shin", kRightKnee, kRightAnkle, 0.0975},
  }};
  ASSERT_EQ(twisted_capsules.size(), expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(twisted_capsules[i].name, expected[i].name);
    expectVecNear(twisted_capsules[i].a, *twisted[expected[i].a]);
    expectVecNear(twisted_capsules[i].b, *twisted[expected[i].b]);
    EXPECT_NEAR(twisted_capsules[i].radius, expected[i].radius, 1e-12);
  }

  for (const std::string &name :
       {"left_thigh", "right_thigh", "left_shin", "right_shin"}) {
    const CapsuleData *before = findCapsule(neutral_capsules, name);
    const CapsuleData *after = findCapsule(twisted_capsules, name);
    ASSERT_NE(before, nullptr);
    ASSERT_NE(after, nullptr);
    expectVecNear(after->a, before->a);
    expectVecNear(after->b, before->b);
  }

  const CapsuleData *left_upper =
      findCapsule(twisted_capsules, "left_shoulder");
  const CapsuleData *left_lower = findCapsule(twisted_capsules, "left_arm");
  ASSERT_NE(left_upper, nullptr);
  ASSERT_NE(left_lower, nullptr);
  expectVecNear(left_upper->a, *twisted[kLeftShoulder]);
  expectVecNear(left_upper->b, *twisted[kLeftElbow]);
  expectVecNear(left_lower->a, *twisted[kLeftElbow]);
  expectVecNear(left_lower->b, *twisted[kLeftWrist]);
}

TEST(CapsuleAnatomyFilter, HoldsPreviousSegmentForImpossibleLength) {
  CapsuleAnatomyFilter filter;
  const CapsuleData valid{"left_arm", {0.0, 0.0, 1.0}, {0.26, 0.0, 1.0}, 0.075};
  const CapsuleData impossible{
      "left_arm", {0.0, 0.0, 1.0}, {3.04, 0.0, 1.0}, 0.075};

  const auto first = filter.update({valid});
  ASSERT_EQ(first.size(), 1U);
  expectVecNear(first.front().a, valid.a);
  expectVecNear(first.front().b, valid.b);

  const auto held = filter.update({impossible});
  ASSERT_EQ(held.size(), 1U);
  expectVecNear(held.front().a, valid.a);
  expectVecNear(held.front().b, valid.b);
}

TEST(CapsuleAnatomyFilter, ResetDoesNotHoldThePreviousTrack) {
  CapsuleAnatomyFilter filter;
  const CapsuleData valid{"left_arm", {0.0, 0.0, 1.0}, {0.26, 0.0, 1.0}, 0.075};
  const CapsuleData impossible{
      "left_arm", {0.0, 0.0, 1.0}, {3.04, 0.0, 1.0}, 0.075};

  ASSERT_EQ(filter.update({valid}).size(), 1U);
  filter.reset();
  EXPECT_TRUE(filter.update({impossible}).empty());
}

TEST(CapsuleAnatomyFilter, HoldsSuddenBoneLengthChangeWithinAbsoluteBounds) {
  CapsuleAnatomyFilter filter(0.25);
  const CapsuleData valid{
      "right_thigh", {0.0, 0.0, 1.0}, {0.4, 0.0, 1.0}, 0.0975};
  const CapsuleData stretched{
      "right_thigh", {0.0, 0.0, 1.0}, {0.7, 0.0, 1.0}, 0.0975};

  ASSERT_EQ(filter.update({valid}).size(), 1U);
  const auto held = filter.update({stretched});
  ASSERT_EQ(held.size(), 1U);
  expectVecNear(held.front().a, valid.a);
  expectVecNear(held.front().b, valid.b);
}

TEST(CapsuleAnatomyFilter, MissingSegmentFollowsRootDuringBoundedGrace) {
  CapsuleAnatomyFilter filter(0.5, 0.25);
  const CapsuleData valid{"torso", {0.0, 0.0, 1.0}, {0.0, 0.0, 1.5}, 0.15};
  constexpr int64_t kSecond = 1'000'000'000LL;

  ASSERT_EQ(filter.update({valid}, Vec3{0.0, 0.0, 1.0}, kSecond).size(), 1U);
  const auto translated =
      filter.update({}, Vec3{0.2, -0.1, 1.0}, kSecond + 100'000'000LL);
  ASSERT_EQ(translated.size(), 1U);
  expectVecNear(translated.front().a, Vec3{0.2, -0.1, 1.0});
  expectVecNear(translated.front().b, Vec3{0.2, -0.1, 1.5});

  EXPECT_TRUE(
      filter.update({}, Vec3{0.3, -0.1, 1.0}, kSecond + 300'000'001LL).empty());
}

TEST(MappingObservation, CompletelyInvalidSkeletonDoesNotRefreshState) {
  JointAngles angles;
  std::vector<CapsuleData> capsules;
  EXPECT_FALSE(hasUsableObservation(angles, capsules));

  angles.valid[kWaistYaw] = true;
  angles.values[kWaistYaw] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(hasUsableObservation(angles, capsules));

  angles.values[kWaistYaw] = 0.2;
  EXPECT_TRUE(hasUsableObservation(angles, capsules));

  angles.valid[kWaistYaw] = false;
  capsules.push_back({"tracked", Vec3{}, Vec3{}, 0.1});
  EXPECT_TRUE(hasUsableObservation(angles, capsules));
}

TEST(TimeAwarePointFilter, RepeatedOutlierIsSlewLimitedAndNeverSnaps) {
  TimeAwarePointFilter filter(0.10, 2.0, 0.25);
  const Vec3 previous_track{0.0, 0.0, 1.0};
  const Vec3 next_track{4.0, 0.0, 1.0};

  expectVecNear(filter.update(previous_track, 0.05), previous_track);
  Vec3 previous = previous_track;
  for (int sample = 0; sample < 4; ++sample) {
    const Vec3 output = filter.update(next_track, 0.05);
    EXPECT_LE(norm(output - previous), 0.100000001);
    EXPECT_LT(output.x, next_track.x);
    previous = output;
  }

  filter.reset();
  expectVecNear(filter.update(next_track, 0.05), next_track);
}

TEST(BodyTrackingQuality, SeparatesMeasuredPredictedAndTerminalStates) {
  Object object;
  object.tracking_available = true;

  object.tracking_state = 1;
  EXPECT_EQ(bodyTrackingQuality(object), BodyTrackingQuality::Measured);
  object.tracking_state = 2;
  EXPECT_EQ(bodyTrackingQuality(object), BodyTrackingQuality::Predicted);
  object.tracking_state = 3;
  EXPECT_EQ(bodyTrackingQuality(object), BodyTrackingQuality::Invalid);
  object.tracking_state = 0;
  EXPECT_EQ(bodyTrackingQuality(object), BodyTrackingQuality::Invalid);
  object.tracking_available = false;
  EXPECT_EQ(bodyTrackingQuality(object), BodyTrackingQuality::Measured);
}

TEST(RootRelativeBodyFilter, IgnoresTranslatedSearchingKeypoints) {
  auto make_filter = [] {
    return RootRelativeBodyFilter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25, 0.35,
                                  0.25, 0.50);
  };
  auto positive_filter = make_filter();
  auto negative_filter = make_filter();
  constexpr int64_t kSecond = 1'000'000'000LL;

  BodyPoints measured = makePose();
  BodyPoints moved = measured;
  for (auto &point : moved) {
    if (point) {
      *point = *point + Vec3{0.1, 0.0, 0.0};
    }
  }
  for (auto *filter : {&positive_filter, &negative_filter}) {
    filter->update(measured, BodyTrackingQuality::Measured, kSecond);
    filter->update(moved, BodyTrackingQuality::Measured,
                   kSecond + 100'000'000LL);
  }

  BodyPoints positive_prediction = moved;
  BodyPoints negative_prediction = moved;
  for (auto &point : positive_prediction) {
    if (point) {
      *point = *point + Vec3{5.0, 0.0, 0.0};
    }
  }
  for (auto &point : negative_prediction) {
    if (point) {
      *point = *point + Vec3{-5.0, 0.0, 0.0};
    }
  }

  const auto positive = positive_filter.update(positive_prediction,
                                               BodyTrackingQuality::Predicted,
                                               kSecond + 200'000'000LL);
  const auto negative = negative_filter.update(negative_prediction,
                                               BodyTrackingQuality::Predicted,
                                               kSecond + 200'000'000LL);
  ASSERT_TRUE(positive[kPelvis]);
  ASSERT_TRUE(negative[kPelvis]);
  expectVecNear(*positive[kPelvis], *negative[kPelvis]);
  EXPECT_LT(norm(*positive[kPelvis] - *moved[kPelvis]), 0.25);
}

TEST(RootRelativeBodyFilter, MissingEndpointMovesWithMeasuredRoot) {
  RootRelativeBodyFilter filter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25, 0.35,
                                0.25, 0.50);
  constexpr int64_t kSecond = 1'000'000'000LL;
  const BodyPoints first_pose = makePose();
  const auto first =
      filter.update(first_pose, BodyTrackingQuality::Measured, kSecond);

  BodyPoints second_pose = first_pose;
  for (auto &point : second_pose) {
    if (point) {
      *point = *point + Vec3{0.2, 0.0, 0.0};
    }
  }
  second_pose[kLeftWrist].reset();
  const auto second = filter.update(second_pose, BodyTrackingQuality::Measured,
                                    kSecond + 100'000'000LL);

  ASSERT_TRUE(first[kPelvis]);
  ASSERT_TRUE(first[kLeftWrist]);
  ASSERT_TRUE(second[kPelvis]);
  ASSERT_TRUE(second[kLeftWrist]);
  expectVecNear(*second[kLeftWrist] - *first[kLeftWrist],
                *second[kPelvis] - *first[kPelvis]);
}

TEST(RootRelativeBodyFilter, DuplicateTimestampsDoNotAdvancePrediction) {
  RootRelativeBodyFilter filter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25, 0.35,
                                0.25, 0.50);
  constexpr int64_t kSecond = 1'000'000'000LL;
  BodyPoints first_pose = makePose();
  filter.update(first_pose, BodyTrackingQuality::Measured, kSecond);

  BodyPoints moved_pose = first_pose;
  for (auto &point : moved_pose) {
    if (point) {
      *point = *point + Vec3{0.2, 0.0, 0.0};
    }
  }
  const auto moved = filter.update(moved_pose, BodyTrackingQuality::Measured,
                                   kSecond + 100'000'000LL);
  ASSERT_TRUE(moved[kPelvis]);

  BodyPoints searching_pose = moved_pose;
  for (auto &point : searching_pose) {
    if (point) {
      *point = *point + Vec3{5.0, 0.0, 0.0};
    }
  }
  for (int duplicate = 0; duplicate < 10; ++duplicate) {
    const auto held =
        filter.update(searching_pose, BodyTrackingQuality::Predicted,
                      kSecond + 100'000'000LL);
    ASSERT_TRUE(held[kPelvis]);
    expectVecNear(*held[kPelvis], *moved[kPelvis]);
  }
}

TEST(RootRelativeBodyFilter, FarRootIsIgnoredUntilItPersistsThenRestarts) {
  RootRelativeBodyFilter filter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25, 0.35,
                                0.25, 0.50, 0.5, 3);
  constexpr int64_t kStep = 40'000'000LL;
  int64_t stamp = 1'000'000'000LL;
  const BodyPoints here = makePose();
  BodyPoints there = translatePose(here, {3.0, 0.0, 0.0});
  there[kLeftWrist] = *there[kLeftElbow] + Vec3{0.0, 0.0, -0.3};

  filter.update(here, BodyTrackingQuality::Measured, stamp);
  filter.update(here, BodyTrackingQuality::Measured, stamp += kStep);
  EXPECT_FALSE(filter.jumped());

  // One message from 3 m away is an outlier: nothing moves.
  const auto outlier =
      filter.update(there, BodyTrackingQuality::Measured, stamp += kStep);
  EXPECT_FALSE(filter.jumped());
  ASSERT_TRUE(outlier[kPelvis]);
  ASSERT_TRUE(outlier[kLeftWrist]);
  expectVecNear(*outlier[kPelvis], *here[kPelvis]);
  expectVecNear(*outlier[kLeftWrist], *here[kLeftWrist]);
  filter.update(here, BodyTrackingQuality::Measured, stamp += kStep);

  // Three in a row: the filter starts again at the new place, without
  // passing through the places in between.
  for (int frame = 0; frame < 2; ++frame) {
    const auto pending =
        filter.update(there, BodyTrackingQuality::Measured, stamp += kStep);
    EXPECT_FALSE(filter.jumped());
    ASSERT_TRUE(pending[kPelvis]);
    expectVecNear(*pending[kPelvis], *here[kPelvis]);
  }
  const auto restarted =
      filter.update(there, BodyTrackingQuality::Measured, stamp += kStep);
  EXPECT_TRUE(filter.jumped());
  ASSERT_TRUE(restarted[kPelvis]);
  ASSERT_TRUE(restarted[kLeftWrist]);
  expectVecNear(*restarted[kPelvis], *there[kPelvis]);
  expectVecNear(*restarted[kLeftWrist], *there[kLeftWrist]);

  // A step inside the distance is still followed as a movement.
  const auto moved =
      filter.update(translatePose(there, {0.4, 0.0, 0.0}),
                    BodyTrackingQuality::Measured, stamp += kStep);
  EXPECT_FALSE(filter.jumped());
  ASSERT_TRUE(moved[kPelvis]);
  EXPECT_GT(moved[kPelvis]->x, there[kPelvis]->x);
  EXPECT_LT(moved[kPelvis]->x, there[kPelvis]->x + 0.4);

  EXPECT_THROW(RootRelativeBodyFilter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25,
                                      0.35, 0.25, 0.50, 0.0, 3),
               std::invalid_argument);
  EXPECT_THROW(RootRelativeBodyFilter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25,
                                      0.35, 0.25, 0.50, 0.5, 0),
               std::invalid_argument);
}

TEST(RootRelativeBodyFilter, NeckCarriesABody18SkeletonWhileAHipIsHidden) {
  auto make_filter = [] {
    return RootRelativeBodyFilter(0.12, 0.30, 0.10, 3.0, 6.0, 0.25, 0.25, 0.35,
                                  0.25, 0.50);
  };
  auto filter = make_filter();
  auto reference = make_filter();
  constexpr int64_t kSecond = 1'000'000'000LL;

  const BodyPoints first = canonicalBodyPoints(encodePose(makePose(), 0));
  filter.update(first, BodyTrackingQuality::Measured, kSecond);
  reference.update(first, BodyTrackingQuality::Measured, kSecond);

  BodyPoints moved = translatePose(makePose(), {0.1, 0.05, 0.0});
  setArmFromG1Shoulder(moved, true, -0.8, 0.3, 0.0);
  BodyPoints hidden = moved;
  hidden[kLeftHip].reset();
  const BodyPoints hidden_points = canonicalBodyPoints(encodePose(hidden, 0));
  ASSERT_FALSE(hidden_points[kPelvis]);

  const auto carried = filter.update(hidden_points,
                                     BodyTrackingQuality::Measured,
                                     kSecond + 50'000'000LL);
  const auto expected =
      reference.update(canonicalBodyPoints(encodePose(moved, 0)),
                       BodyTrackingQuality::Measured, kSecond + 50'000'000LL);
  for (const int index : {kPelvis, kNeck, kLeftElbow, kLeftWrist, kRightHip}) {
    ASSERT_TRUE(carried[index]) << index;
    ASSERT_TRUE(expected[index]) << index;
    expectVecNear(*carried[index], *expected[index], 1e-6);
  }
  const JointAngles angles = estimateJointAngles(carried);
  EXPECT_TRUE(angles.valid[kLeftShoulderPitch]);
  EXPECT_TRUE(angles.valid[kLeftElbowPitch]);

  // A body whose pelvis was never seen has no offset to place it with.
  auto unseen = make_filter();
  EXPECT_FALSE(unseen.update(hidden_points, BodyTrackingQuality::Measured,
                             kSecond)[kPelvis]);
}

TEST(PointFilterResetPolicy, ResetsOnIdentityChangeOrObservationGap) {
  constexpr int64_t kSecond = 1'000'000'000LL;
  const std::optional<int> body_id = 7;
  const std::optional<int64_t> previous_time = 10 * kSecond;

  EXPECT_FALSE(shouldResetPointFilters(std::nullopt, std::nullopt, 7,
                                       10 * kSecond, 0.5));
  EXPECT_FALSE(shouldResetPointFilters(body_id, previous_time, 7,
                                       10 * kSecond + 500'000'000LL, 0.5));
  EXPECT_TRUE(shouldResetPointFilters(body_id, previous_time, 8,
                                      10 * kSecond + 1, 0.5));
  EXPECT_TRUE(shouldResetPointFilters(body_id, previous_time, 7,
                                      10 * kSecond + 500'000'001LL, 0.5));
  EXPECT_TRUE(
      shouldResetPointFilters(body_id, previous_time, 7, 9 * kSecond, 0.5));
}

TEST(AngleFilter, JointsClampInsideStopsWithoutWrappingAndInvalidValuesHold) {
  AngleFilter filter(1.6, 0.45, 1.0e9);
  JointAngles first;
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    first.values[index] = 3.0; // Past +-2.094 stop.
    first.valid[index] = true;
  }
  const JointAngles first_output = filter.update(first, 0.1);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    ASSERT_TRUE(first_output.valid[index]);
    EXPECT_NEAR(first_output.values[index], 2.094, 1e-9);
  }

  // Moving to the opposite stop stays finite and clamped without wrapping
  // across +-pi.
  JointAngles second;
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    second.values[index] = -3.0;
    second.valid[index] = true;
  }
  const JointAngles second_output = filter.update(second, 0.1);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    ASSERT_TRUE(second_output.valid[index]);
    EXPECT_GE(second_output.values[index], -2.094 - 1e-9);
    EXPECT_LE(second_output.values[index], 2.094 + 1e-9);
  }

  JointAngles missing;
  const JointAngles held = filter.update(missing, 0.1);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    EXPECT_FALSE(held.valid[index]);
    EXPECT_NEAR(held.values[index], second_output.values[index], 1e-9);
  }
}

TEST(AngleFilter, SeededJointContinuesFromTheSeedAndResetForgets) {
  AngleFilter filter(1000.0, 0.0, 100.0);
  filter.seed(kLeftShoulderPitch, 0.2);
  JointAngles angles;
  angles.values[kLeftShoulderPitch] = 2.0;
  angles.valid[kLeftShoulderPitch] = true;
  angles.values[kLeftElbowPitch] = 1.0;
  angles.valid[kLeftElbowPitch] = true;

  JointAngles output = filter.update(angles, 0.05);
  EXPECT_NEAR(output.values[kLeftShoulderPitch], 0.2 + radians(100.0) * 0.05,
              1e-3);
  EXPECT_NEAR(output.values[kLeftElbowPitch], 1.0, 1e-12);

  filter.reset();
  output = filter.update(angles, 0.05);
  EXPECT_NEAR(output.values[kLeftShoulderPitch], 2.0, 1e-12);
}

TEST(AngleUtilities, WrapAngleAndCircularJointIndicesMatchContract) {
  EXPECT_NEAR(wrapAngle(2.0 * kPi + 0.25), 0.25, 1e-12);
  EXPECT_NEAR(wrapAngle(-2.0 * kPi - 0.25), -0.25, 1e-12);
  EXPECT_NEAR(std::abs(wrapAngle(kPi)), kPi, 1e-12);

  for (std::size_t index = 0; index < kNumJoints; ++index) {
    EXPECT_EQ(isCircularJoint(index), index == kWaistYaw ||
                                          index == kLeftShoulderYaw ||
                                          index == kRightShoulderYaw);
  }
}

class HumanMappingNodeDefaultsTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    if (!rclcpp::ok()) {
      const char *argv[] = {"test_human_mapping", nullptr};
      rclcpp::init(1, argv);
    }
  }

  static void TearDownTestSuite() {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

TEST_F(HumanMappingNodeDefaultsTest, MatchesG1MimicContract) {
  const auto node = std::make_shared<HumanMappingNode>();

  EXPECT_EQ(node->get_parameter("joint_command_topic").as_string(),
            "/human/upper_body_targets");
  EXPECT_EQ(node->get_parameter("pose_topic").as_string(), "/human/pose");
  EXPECT_DOUBLE_EQ(node->get_parameter("selection_switch_margin").as_double(),
                   10.0);
  EXPECT_EQ(node->get_parameter("selection_switch_frames").as_int(), 30);
  EXPECT_DOUBLE_EQ(node->get_parameter("heading_ema_alpha").as_double(), 0.25);
  // The G1 mimic mode re-anchors on pose steps above 0.5 m and 45 deg; a jump
  // taken here must be at least that large.
  EXPECT_DOUBLE_EQ(node->get_parameter("root_jump_distance_m").as_double(),
                   0.5);
  EXPECT_DOUBLE_EQ(node->get_parameter("heading_jump_deg").as_double(), 60.0);
  EXPECT_EQ(node->get_parameter("jump_confirm_frames").as_int(), 5);

  const std::vector<std::string> expected_names = {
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
  EXPECT_EQ(node->get_parameter("joint_names").as_string_array(),
            expected_names);

  const std::vector<double> expected_home = {
      0.0,  0.0,  0.0,  0.35, 0.18, 0.0, 0.87, 0.0, 0.0, 0.0,
      0.35, -0.18, 0.0, 0.87, 0.0,  0.0, 0.0};
  const std::vector<double> expected_min = {
      -2.094, -0.416, -0.416, -2.471, -1.271, -2.094, -0.838, -1.578, -1.292,
      -1.292, -2.471, -1.801, -2.094, -0.838, -1.578, -1.292, -1.292};
  const std::vector<double> expected_max = {
      2.094, 0.416, 0.416, 2.136, 1.801, 2.094, 1.676, 1.578, 1.292,
      1.292, 2.136, 1.271, 2.094, 1.676, 1.578, 1.292, 1.292};
  const std::vector<double> expected_signs(kNumJoints, 1.0);
  const std::vector<double> expected_gains(kNumJoints, 1.0);
  const std::vector<double> expected_bias(kNumJoints, 0.0);

  EXPECT_EQ(node->get_parameter("q_home").as_double_array(), expected_home);
  EXPECT_EQ(node->get_parameter("q_min").as_double_array(), expected_min);
  EXPECT_EQ(node->get_parameter("q_max").as_double_array(), expected_max);
  EXPECT_EQ(node->get_parameter("signs").as_double_array(), expected_signs);
  EXPECT_EQ(node->get_parameter("gains").as_double_array(), expected_gains);
  EXPECT_EQ(node->get_parameter("bias").as_double_array(), expected_bias);
  EXPECT_EQ(node->get_parameter("input_poses_topic").as_string(),
            "/zed_fusion/body_trk/skeleton_poses");
  EXPECT_DOUBLE_EQ(node->get_parameter("publish_rate_hz").as_double(), 60.0);
  EXPECT_DOUBLE_EQ(node->get_parameter("stale_timeout_sec").as_double(), 1.0);
  EXPECT_DOUBLE_EQ(node->get_parameter("min_confidence").as_double(), 30.0);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("orientation_time_constant_sec").as_double(), 0.035);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("root_position_time_constant_sec").as_double(), 0.08);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("root_velocity_time_constant_sec").as_double(), 0.25);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("relative_position_time_constant_sec").as_double(),
      0.045);
  EXPECT_DOUBLE_EQ(node->get_parameter("angle_min_cutoff_hz").as_double(), 1.8);
  EXPECT_DOUBLE_EQ(node->get_parameter("angle_beta").as_double(), 0.25);
  EXPECT_DOUBLE_EQ(node->get_parameter("angle_max_rate_deg").as_double(),
                   260.0);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("trajectory_natural_freq_rad_s").as_double(), 14.0);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("trajectory_max_velocity_rad_s").as_double(), 3.0);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("trajectory_max_acceleration_rad_s2").as_double(),
      18.0);
  EXPECT_DOUBLE_EQ(node->get_parameter("root_max_speed_mps").as_double(), 3.0);
  EXPECT_DOUBLE_EQ(node->get_parameter("relative_max_speed_mps").as_double(),
                   6.0);
  EXPECT_DOUBLE_EQ(node->get_parameter("root_max_step_m").as_double(), 0.25);
  EXPECT_DOUBLE_EQ(node->get_parameter("relative_max_step_m").as_double(),
                   0.25);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("point_prediction_timeout_sec").as_double(), 0.50);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("point_filter_reset_gap_sec").as_double(), 0.5);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("capsule_max_length_change_fraction").as_double(),
      0.5);
  EXPECT_DOUBLE_EQ(node->get_parameter("capsule_missing_hold_sec").as_double(),
                   0.25);
  EXPECT_FALSE(node->get_parameter("require_body_38").as_bool());
  EXPECT_EQ(node->get_parameter("collider_topic").as_string(),
            "/human/body_colliders");
}

// Runs the node against its own publisher and subscribers on topics no other
// node uses, so a robot or simulation on the same Zenoh router is not touched.
class HumanMappingNodeOutputTest : public HumanMappingNodeDefaultsTest {
protected:
  void SetUp() override {
    startNode({});
    helper_ = std::make_shared<rclcpp::Node>("human_mapping_test_helper");

    rclcpp::QoS qos(rclcpp::KeepLast(1));
    qos.best_effort();
    qos.durability_volatile();
    skeleton_pub_ = helper_->create_publisher<ObjectsStamped>(
        "/human_mapping_test/skeletons", qos);
    poses_pub_ = helper_->create_publisher<PoseArray>(
        "/human_mapping_test/skeleton_poses", qos);
    pose_sub_ = helper_->create_subscription<PoseStamped>(
        "/human_mapping_test/pose", qos,
        [this](const PoseStamped::SharedPtr msg) { poses_.push_back(*msg); });
    joint_sub_ = helper_->create_subscription<JointState>(
        "/human_mapping_test/upper_body_targets", qos,
        [this](const JointState::SharedPtr msg) { joints_.push_back(*msg); });
    collider_sub_ = helper_->create_subscription<CapsuleArray>(
        "/human_mapping_test/body_colliders", qos,
        [this](const CapsuleArray::SharedPtr msg) {
          colliders_.push_back(*msg);
        });
    executor_.add_node(helper_);
  }

  void TearDown() override {
    executor_.remove_node(helper_);
    executor_.remove_node(node_);
  }

  void startNode(const std::vector<rclcpp::Parameter> &parameters) {
    if (node_) {
      executor_.remove_node(node_);
      node_.reset();
    }
    std::vector<rclcpp::Parameter> overrides = {
        {"input_skeleton_topic", "/human_mapping_test/skeletons"},
        {"input_poses_topic", "/human_mapping_test/skeleton_poses"},
        {"joint_command_topic", "/human_mapping_test/upper_body_targets"},
        {"collider_topic", "/human_mapping_test/body_colliders"},
        {"pose_topic", "/human_mapping_test/pose"},
        {"publish_rate_hz", 100.0},
        {"stale_timeout_sec", 0.3},
    };
    overrides.insert(overrides.end(), parameters.begin(), parameters.end());
    node_ = std::make_shared<HumanMappingNode>(
        rclcpp::NodeOptions().parameter_overrides(overrides));
    executor_.add_node(node_);
  }

  static Object body(const BodyPoints &points, int label_id, float confidence) {
    Object object = encodePose(points, 0);
    object.label_id = static_cast<int16_t>(label_id);
    object.confidence = confidence;
    object.tracking_available = true;
    object.tracking_state = 1;
    object.skeleton_available = true;
    return object;
  }

  // Publishes count messages with these BODY_18 bodies, 20 ms apart, with
  // stamps step_ms apart. Returns the first stamp.
  int64_t feed(const std::vector<Object> &bodies, int count,
               int64_t step_ms = 40) {
    int64_t first_stamp_ns = 0;
    for (int index = 0; index < count; ++index) {
      stamp_ns_ += step_ms * 1'000'000LL;
      if (index == 0) {
        first_stamp_ns = stamp_ns_;
      }
      ObjectsStamped msg;
      msg.header.stamp.sec = static_cast<int32_t>(stamp_ns_ / 1'000'000'000LL);
      msg.header.stamp.nanosec =
          static_cast<uint32_t>(stamp_ns_ % 1'000'000'000LL);
      msg.header.frame_id = "test_world";
      msg.objects = bodies;
      skeleton_pub_->publish(msg);
      spin(std::chrono::milliseconds(20), nullptr);
    }
    return first_stamp_ns;
  }

  // The node's timer is running and its subscription has been matched.
  bool waitForNode() {
    return spin(std::chrono::milliseconds(5000), nullptr, [&] {
      return !joints_.empty() && skeleton_pub_->get_subscription_count() > 0;
    });
  }

  static int64_t stampNs(const PoseStamped &pose) {
    return static_cast<int64_t>(pose.header.stamp.sec) * 1'000'000'000LL +
           static_cast<int64_t>(pose.header.stamp.nanosec);
  }

  static double yawOf(const PoseStamped &pose) {
    return 2.0 * std::atan2(pose.pose.orientation.z, pose.pose.orientation.w);
  }

  static double jointPosition(const JointState &msg, const std::string &name) {
    const auto match = std::find(msg.name.begin(), msg.name.end(), name);
    return msg.position.at(static_cast<std::size_t>(match - msg.name.begin()));
  }

  static Vec3 hipMidpoint(const BodyPoints &points) {
    return 0.5 * (*points[kLeftHip] + *points[kRightHip]);
  }

  static int64_t stampNs(const CapsuleArray &colliders) {
    return static_cast<int64_t>(colliders.header.stamp.sec) *
               1'000'000'000LL +
           static_cast<int64_t>(colliders.header.stamp.nanosec);
  }

  // Capsules whose name starts with prefix; with an empty prefix, those of
  // the selected body, whose names have no body prefix.
  static std::vector<Capsule> capsulesOf(const CapsuleArray &colliders,
                                         const std::string &prefix) {
    std::vector<Capsule> out;
    for (const auto &capsule : colliders.capsules) {
      const bool prefixed = capsule.name.find('/') != std::string::npos;
      if (prefix.empty() ? !prefixed : capsule.name.rfind(prefix, 0) == 0) {
        out.push_back(capsule);
      }
    }
    return out;
  }

  // The last collider message with a skeleton stamp in [from_ns, to_ns].
  const CapsuleArray *collidersStamped(int64_t from_ns, int64_t to_ns) const {
    for (auto it = colliders_.rbegin(); it != colliders_.rend(); ++it) {
      if (stampNs(*it) >= from_ns && stampNs(*it) <= to_ns) {
        return &*it;
      }
    }
    return nullptr;
  }

  static ObjectsStamped skeletonMessage(const BodyPoints &points,
                                        int body_format, int32_t stamp_sec) {
    ObjectsStamped msg;
    msg.header.stamp.sec = stamp_sec;
    msg.header.stamp.nanosec = 250'000'000U;
    msg.header.frame_id = "test_world";
    Object object = encodePose(points, body_format);
    object.label_id = 3;
    object.confidence = 90.0F;
    object.tracking_available = true;
    object.tracking_state = 1;
    object.skeleton_available = true;
    msg.objects.push_back(object);
    return msg;
  }

  // Spins for the whole duration, or until done() holds, publishing the
  // skeleton every 20 ms when one is given.
  bool spin(std::chrono::milliseconds duration, const ObjectsStamped *skeleton,
            const std::function<bool()> &done = nullptr) {
    const auto start = std::chrono::steady_clock::now();
    auto next_publish = start;
    while (std::chrono::steady_clock::now() - start < duration) {
      if (skeleton && std::chrono::steady_clock::now() >= next_publish) {
        skeleton_pub_->publish(*skeleton);
        next_publish += std::chrono::milliseconds(20);
      }
      executor_.spin_some();
      if (done && done()) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return !done;
  }

  std::shared_ptr<HumanMappingNode> node_;
  rclcpp::Node::SharedPtr helper_;
  rclcpp::Publisher<ObjectsStamped>::SharedPtr skeleton_pub_;
  rclcpp::Publisher<PoseArray>::SharedPtr poses_pub_;
  rclcpp::Subscription<PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<CapsuleArray>::SharedPtr collider_sub_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::vector<PoseStamped> poses_;
  std::vector<JointState> joints_;
  std::vector<CapsuleArray> colliders_;
  int64_t stamp_ns_ = 100'000'000'000LL;
};

TEST_F(HumanMappingNodeOutputTest, PosePublishedOnlyWithFreshMeasuredHeading) {
  using std::chrono::milliseconds;
  const std::string left_shoulder_pitch = "left_shoulder_pitch_joint";
  auto joint_position = [&](const JointState &msg) {
    const auto name =
        std::find(msg.name.begin(), msg.name.end(), left_shoulder_pitch);
    return msg.position.at(
        static_cast<std::size_t>(name - msg.name.begin()));
  };

  // A BODY_34 skeleton with a pelvis but without a hip or shoulder line: it
  // is tracked (the joint topic carries its stamp) but has no heading.
  BodyPoints no_heading = makePose();
  no_heading[kLeftHip].reset();
  no_heading[kLeftShoulder].reset();
  const ObjectsStamped no_heading_msg = skeletonMessage(no_heading, 1, 10);
  ASSERT_TRUE(spin(milliseconds(5000), &no_heading_msg, [&] {
    return !joints_.empty() && joints_.back().header.stamp.sec == 10;
  })) << "the node never processed a skeleton";
  poses_.clear();
  spin(milliseconds(200), &no_heading_msg);
  EXPECT_TRUE(poses_.empty());

  // A BODY_18 skeleton of a body turned by 35 deg, stamped past the filter
  // reset gap so the filters start from this pose.
  const double rotation = radians(35.0);
  BodyPoints turned = makePose();
  setArmFromG1Shoulder(turned, true, 0.8, 0.1, 0.0, 0.2);
  for (auto &point : turned) {
    if (point) {
      *point = rotateZ(*point, rotation) + Vec3{1.5, -0.4, 0.0};
    }
  }
  const ObjectsStamped turned_msg = skeletonMessage(turned, 0, 20);
  // The joint target leaves q_home at angle_max_rate_deg, so it takes a
  // moment to arrive.
  ASSERT_TRUE(spin(milliseconds(5000), &turned_msg, [&] {
    return !poses_.empty() && !joints_.empty() &&
           joints_.back().header.stamp.sec == 20 &&
           std::abs(joint_position(joints_.back()) - 0.8) < 1e-2;
  })) << "no pose or no settled joint target for a skeleton with both hips";

  const PoseStamped pose = poses_.back();
  EXPECT_EQ(pose.header.stamp.sec, 20);
  EXPECT_EQ(pose.header.stamp.nanosec, 250'000'000U);
  EXPECT_EQ(pose.header.frame_id, "test_world");
  const Vec3 hip_midpoint = 0.5 * (*turned[kLeftHip] + *turned[kRightHip]);
  expectVecNear(toVec3(pose.pose.position), hip_midpoint, 1e-6);
  const double yaw = kPi / 2.0 + rotation;
  EXPECT_DOUBLE_EQ(pose.pose.orientation.x, 0.0);
  EXPECT_DOUBLE_EQ(pose.pose.orientation.y, 0.0);
  EXPECT_NEAR(pose.pose.orientation.z, std::sin(0.5 * yaw), 1e-6);
  EXPECT_NEAR(pose.pose.orientation.w, std::cos(0.5 * yaw), 1e-6);

  // BODY_18 drives direct G1 joint targets via exact-FK IK.
  const JointState joint = joints_.back();
  EXPECT_EQ(joint.header.stamp.nanosec, 250'000'000U);
  EXPECT_NEAR(joint_position(joint), 0.8, 1e-2);

  // Once the skeletons stop, the joint topic glides smoothly back to q_home
  // and the pose topic goes quiet.
  ASSERT_TRUE(spin(milliseconds(2000), nullptr, [&] {
    return !joints_.empty() &&
           std::abs(joint_position(joints_.back()) - 0.35) < 1e-6;
  })) << "joint target never returned to q_home";
  poses_.clear();
  joints_.clear();
  spin(milliseconds(200), nullptr);
  EXPECT_TRUE(poses_.empty());
  ASSERT_FALSE(joints_.empty());
  EXPECT_NEAR(joint_position(joints_.back()), 0.35, 1e-12);
}

TEST_F(HumanMappingNodeOutputTest, PoseRestartsAfterAnOutageWithTheBodyPresent) {
  ASSERT_TRUE(waitForNode());
  const BodyPoints before = makePose();
  feed({body(before, 3, 90.0F)}, 10);
  ASSERT_FALSE(poses_.empty());
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(before), 1e-5);

  // The body stays in the messages, confident and tracked, for 2 s of stamp
  // time, but without a single keypoint.
  feed({body(BodyPoints{}, 3, 90.0F)}, 40, 50);

  // It is seen again 0.4 m away and turned by 50 deg, inside both jump
  // thresholds. The first pose must be that pose, not one on the way there
  // from the pose of before the outage.
  const BodyPoints after = translatePose(
      rotatePoseAroundWorldZ(before, radians(50.0)), {0.4, 0.0, 0.0});
  const int64_t resumed_ns = feed({body(after, 3, 90.0F)}, 5);
  const auto first = std::find_if(
      poses_.begin(), poses_.end(),
      [&](const PoseStamped &pose) { return stampNs(pose) >= resumed_ns; });
  ASSERT_NE(first, poses_.end());
  expectVecNear(toVec3(first->pose.position), hipMidpoint(after), 1e-5);
  expectNear(yawOf(*first), kPi / 2.0 + radians(50.0), 1e-5);
}

TEST_F(HumanMappingNodeOutputTest, HeldBodyWithoutASkeletonGivesWayToAnother) {
  ASSERT_TRUE(waitForNode());
  const BodyPoints held = makePose();
  const BodyPoints other = translatePose(makePose(), {2.0, 1.0, 0.0});
  feed({body(held, 1, 90.0F), body(other, 2, 85.0F)}, 10);
  ASSERT_FALSE(poses_.empty());
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(held), 1e-5);

  // Body 1 stays eligible but empty. Body 2 is not 10 more confident, so
  // only releasing body 1 lets it through.
  feed({body(BodyPoints{}, 1, 80.0F), body(other, 2, 85.0F)}, 40, 50);
  ASSERT_FALSE(poses_.empty());
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(other), 1e-5);
}

TEST_F(HumanMappingNodeOutputTest, EveryBodyGetsCollidersButOnlyOneIsMapped) {
  ASSERT_TRUE(waitForNode());
  BodyPoints mapped = makePose();
  setArmFromG1Shoulder(mapped, true, 0.8, 0.0, 0.0);
  const BodyPoints second = translatePose(makePose(), {2.0, 1.0, 0.0});
  const BodyPoints third = translatePose(makePose(), {-3.0, 2.0, 0.0});
  // Body 4 is the most confident, so it is the one that is mapped. The third
  // body has no tracking id.
  const int64_t first_ns = feed({body(second, 7, 80.0F), body(mapped, 4, 90.0F),
                                 body(third, -1, 75.0F)},
                                10);
  const int64_t last_ns = first_ns + 9 * 40'000'000LL;

  const CapsuleArray *colliders = collidersStamped(last_ns, last_ns);
  ASSERT_NE(colliders, nullptr);
  EXPECT_EQ(colliders->header.frame_id, "test_world");
  const auto of_mapped = capsulesOf(*colliders, "");
  const auto of_second = capsulesOf(*colliders, "body7/");
  const auto of_third = capsulesOf(*colliders, "untracked0/");
  ASSERT_FALSE(of_mapped.empty());
  EXPECT_EQ(of_second.size(), of_mapped.size());
  EXPECT_EQ(of_third.size(), of_mapped.size());
  EXPECT_EQ(colliders->capsules.size(), 3 * of_mapped.size());
  // Each set of capsules is where its body stands.
  auto near = [](const std::vector<Capsule> &capsules, const Vec3 &centre) {
    for (const auto &capsule : capsules) {
      if (std::hypot(capsule.a.x - centre.x, capsule.a.y - centre.y) > 1.0) {
        return false;
      }
    }
    return true;
  };
  EXPECT_TRUE(near(of_mapped, hipMidpoint(mapped)));
  EXPECT_TRUE(near(of_second, hipMidpoint(second)));
  EXPECT_TRUE(near(of_third, hipMidpoint(third)));

  // The pose and the joint targets are those of body 4 alone.
  ASSERT_FALSE(poses_.empty());
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(mapped), 1e-5);
  ASSERT_FALSE(joints_.empty());
  const double right_pitch =
      jointPosition(joints_.back(), "right_shoulder_pitch_joint");
  EXPECT_GT(jointPosition(joints_.back(), "left_shoulder_pitch_joint"),
            right_pitch + 0.01);
}

TEST_F(HumanMappingNodeOutputTest, MissingBodyKeepsItsCollidersForTheHoldTime) {
  ASSERT_TRUE(waitForNode());
  const BodyPoints mapped = makePose();
  const BodyPoints other = translatePose(makePose(), {2.0, 1.0, 0.0});
  feed({body(mapped, 1, 90.0F), body(other, 2, 80.0F)}, 10);

  // Body 2 leaves the messages. Its capsules stay for
  // capsule_missing_hold_sec (0.25 s of stamp time) and are gone after it.
  const int64_t alone_ns = feed({body(mapped, 1, 90.0F)}, 12);
  const CapsuleArray *held =
      collidersStamped(alone_ns, alone_ns + 4 * 40'000'000LL);
  ASSERT_NE(held, nullptr);
  EXPECT_FALSE(capsulesOf(*held, "body2/").empty());
  EXPECT_FALSE(capsulesOf(*held, "").empty());
  const int64_t late_ns = alone_ns + 11 * 40'000'000LL;
  const CapsuleArray *late = collidersStamped(late_ns, late_ns);
  ASSERT_NE(late, nullptr);
  EXPECT_TRUE(capsulesOf(*late, "body2/").empty());
  EXPECT_FALSE(capsulesOf(*late, "").empty());

  // The mapped body leaves and body 2 is back: body 2 is mapped at once,
  // and body 1 keeps its capsules for the hold time under its own name.
  const int64_t switched_ns = feed({body(other, 2, 80.0F)}, 12);
  const CapsuleArray *handed =
      collidersStamped(switched_ns, switched_ns + 4 * 40'000'000LL);
  ASSERT_NE(handed, nullptr);
  EXPECT_FALSE(capsulesOf(*handed, "body1/").empty());
  EXPECT_FALSE(capsulesOf(*handed, "").empty());
  const int64_t gone_ns = switched_ns + 11 * 40'000'000LL;
  const CapsuleArray *gone = collidersStamped(gone_ns, gone_ns);
  ASSERT_NE(gone, nullptr);
  EXPECT_TRUE(capsulesOf(*gone, "body1/").empty());
  EXPECT_EQ(gone->capsules.size(), capsulesOf(*gone, "").size());
  ASSERT_FALSE(poses_.empty());
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(other), 1e-5);
}

TEST_F(HumanMappingNodeOutputTest, CollidersOutliveASelectedBodyThatGivesNothing) {
  ASSERT_TRUE(waitForNode());
  const BodyPoints other = translatePose(makePose(), {2.0, 1.0, 0.0});
  // Body 1 is the most confident but has no keypoints, so no joint target
  // or pose can come from it. Body 2 still has to be avoided.
  const int64_t first_ns =
      feed({body(BodyPoints{}, 1, 90.0F), body(other, 2, 80.0F)}, 1);
  const CapsuleArray *colliders = collidersStamped(first_ns, first_ns);
  ASSERT_NE(colliders, nullptr);
  EXPECT_FALSE(capsulesOf(*colliders, "body2/").empty());
  EXPECT_TRUE(capsulesOf(*colliders, "").empty());
}

TEST_F(HumanMappingNodeOutputTest, PoseStepsOnceWhenAnIdMovesToAnotherPerson) {
  ASSERT_TRUE(waitForNode());
  const BodyPoints first = makePose();
  const BodyPoints second = translatePose(
      rotatePoseAroundWorldZ(makePose(), radians(100.0)), {3.0, 0.0, 0.0});
  feed({body(first, 3, 90.0F)}, 10);
  ASSERT_FALSE(poses_.empty());
  poses_.clear();

  // The same label_id now belongs to a person 3 m away who faces another
  // way, as when the fusion node hands its single logical id to someone
  // else. Every pose is the old one or the new one, never one in between.
  feed({body(second, 3, 90.0F)}, 15);
  ASSERT_FALSE(poses_.empty());
  for (const auto &pose : poses_) {
    const Vec3 position = toVec3(pose.pose.position);
    const bool at_first =
        norm(position - hipMidpoint(first)) < 1e-4 &&
        std::abs(wrapAngle(yawOf(pose) - kPi / 2.0)) < 1e-4;
    const bool at_second =
        norm(position - hipMidpoint(second)) < 1e-4 &&
        std::abs(wrapAngle(yawOf(pose) - kPi / 2.0 - radians(100.0))) < 1e-4;
    EXPECT_TRUE(at_first || at_second)
        << "pose at " << position.x << ", " << position.y << " yaw "
        << yawOf(pose);
  }
  expectVecNear(toVec3(poses_.back().pose.position), hipMidpoint(second),
                1e-4);
}

TEST_F(HumanMappingNodeOutputTest, JointTargetsLeaveHomeGraduallyAfterALoss) {
  const std::string joint = "left_shoulder_pitch_joint";
  const double arm_down = estimateJointAngles(makePose()).values[kLeftShoulderPitch];
  const double arm_raised = 0.8;
  ASSERT_TRUE(waitForNode());
  BodyPoints raised = makePose();
  setArmFromG1Shoulder(raised, true, 0.8, 0.1, 0.0, 0.2);

  // The first target after q_home is near q_home, not the measured pose.
  joints_.clear();
  feed({body(raised, 3, 90.0F)}, 1);
  ASSERT_FALSE(joints_.empty());
  EXPECT_NEAR(jointPosition(joints_.back(), joint), 0.35, 0.15);
  bool arrived = false;
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(raised, 3, 90.0F)}, 1);
    arrived =
        std::abs(jointPosition(joints_.back(), joint) - arm_raised) < 1e-2;
  }
  ASSERT_TRUE(arrived);

  // The person is lost and the targets glide smoothly back to q_home (no
  // single-frame snap).
  joints_.clear();
  ASSERT_TRUE(spin(std::chrono::milliseconds(2000), nullptr, [&] {
    return !joints_.empty() &&
           std::abs(jointPosition(joints_.back(), joint) - 0.35) < 1e-6;
  }));
  double max_return_step = 0.0;
  for (std::size_t i = 1; i < joints_.size(); ++i) {
    max_return_step = std::max(
        max_return_step, std::abs(jointPosition(joints_[i], joint) -
                                  jointPosition(joints_[i - 1], joint)));
  }
  EXPECT_LT(max_return_step, 0.10);
  ASSERT_NEAR(jointPosition(joints_.back(), joint), 0.35, 1e-12);

  // They come back with the arm down. The targets start again from q_home,
  // not from the raised arm of before the loss, and go to the measured arm.
  joints_.clear();
  stamp_ns_ += 1'000'000'000LL;
  feed({body(makePose(), 3, 90.0F)}, 1);
  ASSERT_FALSE(joints_.empty());
  EXPECT_NEAR(jointPosition(joints_.back(), joint), 0.35, 0.15);
  arrived = false;
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(makePose(), 3, 90.0F)}, 1);
    const double position = jointPosition(joints_.back(), joint);
    EXPECT_LT(position, 0.36);
    arrived = std::abs(position - arm_down) < 1e-2;
  }
  EXPECT_TRUE(arrived);
}

TEST_F(HumanMappingNodeOutputTest, TargetsAreTheMeasuredAnglesWithoutAReference) {
  ASSERT_TRUE(waitForNode());

  // Straight hanging arms give the G1 straight-arm elbow angle (~1.385) and
  // neutral shoulder yaw from the first pose on.
  BodyPoints straight = makePose();
  straight[kLeftWrist] = *straight[kLeftElbow] + Vec3{0.0, 0.0, -0.3};
  straight[kRightWrist] = *straight[kRightElbow] + Vec3{0.0, 0.0, -0.3};
  feed({body(straight, 3, 90.0F)}, 60);
  EXPECT_NEAR(jointPosition(joints_.back(), "left_shoulder_yaw_joint"), 0.0,
              0.05);
  EXPECT_NEAR(jointPosition(joints_.back(), "left_elbow_joint"), 1.385, 0.05);

  // Forearm turned to 40 deg shoulder yaw is reached smoothly at the rate limit.
  const std::string joint = "left_shoulder_yaw_joint";
  BodyPoints bent = straight;
  setArmFromG1Shoulder(bent, true, 0.0, 0.1, radians(40.0), 0.1);
  bool arrived = false;
  double largest_step = 0.0;
  double previous = jointPosition(joints_.back(), joint);
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(bent, 3, 90.0F)}, 1);
    const double position = jointPosition(joints_.back(), joint);
    largest_step = std::max(largest_step, std::abs(position - previous));
    previous = position;
    arrived = std::abs(position - radians(40.0)) < 0.02;
  }
  EXPECT_TRUE(arrived);
  EXPECT_LT(largest_step, 0.25);
}

// --- ZED SDK fitted skeleton orientation retargeting & C1 smoother tests ---

struct TestMat3 {
  double m[3][3];
};

TestMat3 testIdentity() {
  return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

TestMat3 testTranspose(const TestMat3 &a) {
  TestMat3 out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.m[r][c] = a.m[c][r];
    }
  }
  return out;
}

TestMat3 testMul(const TestMat3 &a, const TestMat3 &b) {
  TestMat3 out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out.m[r][c] = a.m[r][0] * b.m[0][c] + a.m[r][1] * b.m[1][c] +
                    a.m[r][2] * b.m[2][c];
    }
  }
  return out;
}

Vec3 testMatVec(const TestMat3 &a, const Vec3 &v) {
  return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
          a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
          a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}

TestMat3 testRotX(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{1.0, 0.0, 0.0}, {0.0, c, -s}, {0.0, s, c}}};
}

TestMat3 testRotY(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{c, 0.0, s}, {0.0, 1.0, 0.0}, {-s, 0.0, c}}};
}

TestMat3 testRotZ(double a) {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

Quat matToQuat(const TestMat3 &r) {
  const double tr = r.m[0][0] + r.m[1][1] + r.m[2][2];
  double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
  if (tr > 0.0) {
    const double s = std::sqrt(tr + 1.0) * 2.0;
    w = 0.25 * s;
    x = (r.m[2][1] - r.m[1][2]) / s;
    y = (r.m[0][2] - r.m[2][0]) / s;
    z = (r.m[1][0] - r.m[0][1]) / s;
  } else if (r.m[0][0] > r.m[1][1] && r.m[0][0] > r.m[2][2]) {
    const double s = std::sqrt(1.0 + r.m[0][0] - r.m[1][1] - r.m[2][2]) * 2.0;
    w = (r.m[2][1] - r.m[1][2]) / s;
    x = 0.25 * s;
    y = (r.m[0][1] + r.m[1][0]) / s;
    z = (r.m[0][2] + r.m[2][0]) / s;
  } else if (r.m[1][1] > r.m[2][2]) {
    const double s = std::sqrt(1.0 + r.m[1][1] - r.m[0][0] - r.m[2][2]) * 2.0;
    w = (r.m[0][2] - r.m[2][0]) / s;
    x = (r.m[0][1] + r.m[1][0]) / s;
    y = 0.25 * s;
    z = (r.m[1][2] + r.m[2][1]) / s;
  } else {
    const double s = std::sqrt(1.0 + r.m[2][2] - r.m[0][0] - r.m[1][1]) * 2.0;
    w = (r.m[1][0] - r.m[0][1]) / s;
    x = (r.m[0][2] + r.m[2][0]) / s;
    y = (r.m[1][2] + r.m[2][1]) / s;
    z = 0.25 * s;
  }
  const double n = std::sqrt(x * x + y * y + z * z + w * w);
  return {x / n, y / n, z / n, w / n};
}

// Build a synthetic ZED BODY_38 PoseArray matching an exact G1 upper-body pose
// (including 3-DoF wrists) expressed in a ZED coordinate system with basis b0.
PoseArray makeFittedBody38PoseArray(
    const TestMat3 &b0, double world_yaw, double waist_yaw, double waist_roll,
    double waist_pitch, const std::array<double, 4> &q_left,
    const std::array<double, 4> &q_right, bool include_local_positions = true,
    const std::array<double, 3> &q_lwrist = {0.0, 0.0, 0.0},
    const std::array<double, 3> &q_rwrist = {0.0, 0.0, 0.0}) {
  const TestMat3 b0_t = testTranspose(b0);
  auto to_zed = [&](const TestMat3 &r_anat) -> Quat {
    return matToQuat(testMul(b0, testMul(r_anat, b0_t)));
  };
  auto set_pose = [](geometry_msgs::msg::Pose &p, const Vec3 &pos,
                     const Quat &q) {
    p.position.x = pos.x;
    p.position.y = pos.y;
    p.position.z = pos.z;
    p.orientation.x = q.x;
    p.orientation.y = q.y;
    p.orientation.z = q.z;
    p.orientation.w = q.w;
  };

  PoseArray msg;
  msg.poses.resize(kNumBody38Points);
  for (auto &p : msg.poses) {
    p.orientation.w = 1.0;
  }

  // Root orientation in world frame: R_world_pelvis = rotZ(world_yaw).
  const Quat q_root = matToQuat(testMul(testRotZ(world_yaw), b0_t));
  set_pose(msg.poses[0], {0.0, 0.0, 1.0}, q_root);

  // Waist = intrinsic Z-X-Y.
  const TestMat3 r_waist =
      testMul(testRotZ(waist_yaw),
              testMul(testRotX(waist_roll), testRotY(waist_pitch)));
  set_pose(msg.poses[kSpine2],
           include_local_positions ? testMatVec(b0, {0.0, 0.0, 0.13})
                                   : Vec3{0.0, 0.0, 0.0},
           to_zed(r_waist));

  auto set_arm = [&](bool is_left, int sh_idx, int el_idx, int wr_idx,
                     const std::array<double, 4> &q,
                     const std::array<double, 3> &qw) {
    const double side = is_left ? 1.0 : -1.0;
    const double tilt = side * 0.27931;
    // Exact G1 shoulder_yaw_link and elbow_link orientations from URDF.
    const TestMat3 r_ua_g1 =
        testMul(testRotX(tilt),
                testMul(testRotY(q[0]),
                        testMul(testRotX(q[1] - tilt), testRotZ(q[2]))));
    const TestMat3 r_el_g1 = testMul(r_ua_g1, testRotY(q[3]));
    // Human upper arm relative to ZED T-pose.
    const TestMat3 r_ua_human = testMul(r_ua_g1, testRotX(-side * 0.5 * kPi));
    // Elbow local rotation in ZED matching G1's exact elbow link geometry.
    const auto [u_g1, f_g1] = g1ArmUnitVectors(is_left, q[0], q[1], q[2], q[3]);
    (void)u_g1;
    const Vec3 f_in_ua = testMatVec(testTranspose(r_ua_g1), f_g1);
    const double bend_from_straight = std::atan2(f_in_ua.x, -f_in_ua.z);
    const TestMat3 r_el_human = testRotZ(-side * bend_from_straight);
    const TestMat3 r_fa_human = testMul(r_ua_human, r_el_human);
    // Exact G1 hand orientation = r_el_g1 * rotX(wr) * rotY(wp) * rotZ(wy).
    const TestMat3 r_hand_g1 =
        testMul(r_el_g1,
                testMul(testRotX(qw[0]),
                        testMul(testRotY(qw[1]), testRotZ(qw[2]))));
    const TestMat3 r_hand_rest = {
        {{0.0, 0.0, 1.0}, {side, 0.0, 0.0}, {0.0, side, 0.0}}};
    const TestMat3 r_wr_human =
        testMul(testTranspose(r_fa_human),
                testMul(r_hand_g1, testTranspose(r_hand_rest)));
    set_pose(msg.poses[sh_idx], {0.0, 0.0, 0.0}, to_zed(r_ua_human));
    set_pose(msg.poses[el_idx],
             include_local_positions ? testMatVec(b0, {0.0, side * 0.26, 0.0})
                                     : Vec3{0.0, 0.0, 0.0},
             to_zed(r_el_human));
    set_pose(msg.poses[wr_idx],
             include_local_positions ? testMatVec(b0, {0.0, side * 0.25, 0.0})
                                     : Vec3{0.0, 0.0, 0.0},
             to_zed(r_wr_human));
  };
  set_arm(true, kLeftShoulder, kLeftElbow, kLeftWrist, q_left, q_lwrist);
  set_arm(false, kRightShoulder, kRightElbow, kRightWrist, q_right, q_rwrist);
  return msg;
}

TEST(BodyOrientations, RetargetsCoupledArmsWaistAndStraightArmTwistAcrossFrames) {
  // Test RIGHT_HANDED_Z_UP_X_FWD (B0=I), RIGHT_HANDED_Z_UP -X fwd (B0=Rz(pi)),
  // and RIGHT_HANDED_Y_UP (fwd=-Z, left=-X, up=+Y).
  const TestMat3 b0_yup = {
      {{0.0, -1.0, 0.0}, {0.0, 0.0, 1.0}, {-1.0, 0.0, 0.0}}};
  const std::array<std::pair<const char *, TestMat3>, 3> bases{{
      {"Z_UP_X_FWD", testIdentity()},
      {"Z_UP_NEG_X_FWD", testRotZ(kPi)},
      {"Y_UP", b0_yup},
  }};

  const std::array<double, 4> q_left{-0.9, 0.55, 0.45, 0.15};
  const std::array<double, 3> q_lwrist{0.85, -0.45, 0.35};
  // Right arm is nearly straight (elbow=1.42) with strong humeral yaw (-0.75):
  // keypoint-only IK cannot observe shoulder_yaw here, but SO(3) IK must!
  const std::array<double, 4> q_right{-0.3, -0.4, -0.75, 1.42};
  const std::array<double, 3> q_rwrist{-0.95, 0.50, -0.40};
  const double waist_yaw = 0.35;
  const double waist_roll = -0.15;
  const double waist_pitch = 0.20;

  for (const auto &[name, b0] : bases) {
    const PoseArray poses_msg = makeFittedBody38PoseArray(
        b0, radians(65.0), waist_yaw, waist_roll, waist_pitch, q_left, q_right,
        true, q_lwrist, q_rwrist);
    const BodyOrientations orient =
        canonicalBodyOrientations(poses_msg, 0, 1, 2);
    ASSERT_TRUE(orient.hasAny()) << name;

    const JointAngles out =
        estimateJointAngles(BodyPoints{}, nullptr, &orient);
    for (std::size_t i = 0; i < kNumJoints; ++i) {
      ASSERT_TRUE(out.valid[i]) << name << " joint " << i;
    }
    EXPECT_NEAR(out.values[kWaistYaw], waist_yaw, 0.01) << name;
    EXPECT_NEAR(out.values[kWaistRoll], waist_roll, 0.01) << name;
    EXPECT_NEAR(out.values[kWaistPitch], waist_pitch, 0.01) << name;
    EXPECT_NEAR(out.values[kLeftShoulderPitch], q_left[0], 0.02) << name;
    EXPECT_NEAR(out.values[kLeftShoulderRoll], q_left[1], 0.02) << name;
    EXPECT_NEAR(out.values[kLeftShoulderYaw], q_left[2], 0.02) << name;
    EXPECT_NEAR(out.values[kLeftElbowPitch], q_left[3], 0.08) << name;
    EXPECT_NEAR(out.values[kLeftWristRoll], q_lwrist[0], 0.04) << name;
    EXPECT_NEAR(out.values[kLeftWristPitch], q_lwrist[1], 0.04) << name;
    EXPECT_NEAR(out.values[kLeftWristYaw], q_lwrist[2], 0.04) << name;
    EXPECT_NEAR(out.values[kRightShoulderPitch], q_right[0], 0.02) << name;
    EXPECT_NEAR(out.values[kRightShoulderRoll], q_right[1], 0.02) << name;
    EXPECT_NEAR(out.values[kRightShoulderYaw], q_right[2], 0.04) << name;
    EXPECT_NEAR(out.values[kRightElbowPitch], q_right[3], 0.08) << name;
    EXPECT_NEAR(out.values[kRightWristRoll], q_rwrist[0], 0.04) << name;
    EXPECT_NEAR(out.values[kRightWristPitch], q_rwrist[1], 0.04) << name;
    EXPECT_NEAR(out.values[kRightWristYaw], q_rwrist[2], 0.04) << name;
  }

  // Fallback basis detection without local_position_per_joint using world hips.
  const BodyPoints world_pts = makePose(); // Facing +Y in world frame.
  const PoseArray no_pos_msg = makeFittedBody38PoseArray(
      testRotZ(kPi), kPi / 2.0, 0.0, 0.0, 0.0, q_left, q_right, false);
  const BodyOrientations no_pos_orient =
      canonicalBodyOrientations(no_pos_msg, 0, 1, 2);
  const auto heading =
      estimateHeadingYawFromOrientations(no_pos_orient, &world_pts);
  ASSERT_TRUE(heading);
  expectNear(*heading, kPi / 2.0, 1e-5);
}

TEST(BodyOrientations, WaistYawUsesShoulderBaselineWhenZedSpineDoesNotTwist) {
  // Real ZED BODY_38 often leaves local_orientation_per_joint[SPINE_1..3]
  // untwisted (waist_yaw=0 in orientations) even when the human twists their
  // shoulders 40 deg relative to their hips! Verify waist_yaw tracks the full
  // 40 deg AND arm yaw is compensated so arms do not double-count the twist.
  const double twist = radians(40.0);
  BodyPoints pts = makePose(twist); // Pelvis faces +Y, shoulders turned +40 deg.
  // Place left arm straight down, forearm forward in twisted torso frame
  // (so in world frame the forearm points along +Y rotated by +40 deg).
  // Meanwhile ZED spine orientations stay at waist_yaw = 0, so ZED's shoulder
  // orientation includes the +40 deg rotation relative to the untwisted spine.
  const PoseArray untwisted_spine = makeFittedBody38PoseArray(
      testIdentity(), kPi / 2.0, 0.0, 0.0, 0.0,
      {0.0, 0.0, twist, 0.0}, {0.0, 0.0, twist, 0.0}, true);
  const BodyOrientations orient =
      canonicalBodyOrientations(untwisted_spine, 0, 1, 2);

  const JointAngles out = estimateJointAngles(pts, nullptr, &orient);
  ASSERT_TRUE(out.valid[kWaistYaw]);
  EXPECT_NEAR(out.values[kWaistYaw], twist, 0.02);
  // Because the waist already turned +40 deg, the left shoulder_yaw relative
  // to the twisted torso should be ~0 (not +40 deg!).
  ASSERT_TRUE(out.valid[kLeftShoulderYaw]);
  EXPECT_NEAR(out.values[kLeftShoulderYaw], 0.0, 0.04);
}

TEST(BodyOrientations, WristKeypointsTrackAllThreeDofsWhenWristQuatIsIdentity) {
  // Standing pose facing +Y (world fwd=+Y, left=-X, up=+Z), arms at exact G1
  // zero pose so elbow_link aligns with torso_link (r_el = I).
  BodyPoints pts = makePose();
  setArmFromG1Shoulder(pts, true, 0.0, 0.0, 0.0, 0.0);
  setArmFromG1Shoulder(pts, false, 0.0, 0.0, 0.0, 0.0);
  // Exact G1 hand orientation in world frame for desired wrist angles:
  // torso_world = matFromCols(fwd=(0,1,0), left=(-1,0,0), up=(0,0,1)) = rotZ(+pi/2).
  const std::array<double, 3> q_lw{0.75, -0.35, 0.45};
  const std::array<double, 3> q_rw{-0.80, 0.40, -0.30};
  const TestMat3 r_torso_world = testRotZ(kPi / 2.0);
  auto set_hand_kps = [&](int wr_idx, int idx1, int pinky1,
                          const std::array<double, 3> &qw) {
    const TestMat3 r_w =
        testMul(testRotX(qw[0]), testMul(testRotY(qw[1]), testRotZ(qw[2])));
    const TestMat3 r_hand_world = testMul(r_torso_world, r_w);
    const Vec3 x_dir = {r_hand_world.m[0][0], r_hand_world.m[1][0],
                        r_hand_world.m[2][0]};
    const Vec3 z_dir = {r_hand_world.m[0][2], r_hand_world.m[1][2],
                        r_hand_world.m[2][2]};
    const Vec3 wr = *pts[wr_idx];
    // INDEX_1 at +0.11*x + 0.035*z, PINKY_1 at +0.11*x - 0.035*z (rigid palm).
    pts[idx1] = wr + x_dir * 0.11 + z_dir * 0.035;
    pts[pinky1] = wr + x_dir * 0.11 - z_dir * 0.035;
  };
  set_hand_kps(kLeftWrist, kLeftHandIndex1, kLeftHandPinky1, q_lw);
  set_hand_kps(kRightWrist, kRightHandIndex1, kRightHandPinky1, q_rw);

  // Case 1: Keypoint-only BODY_38 (no orientations at all).
  const JointAngles kp_only = estimateJointAngles(pts);
  EXPECT_NEAR(kp_only.values[kLeftWristRoll], q_lw[0], 0.05);
  EXPECT_NEAR(kp_only.values[kLeftWristPitch], q_lw[1], 0.05);
  EXPECT_NEAR(kp_only.values[kLeftWristYaw], q_lw[2], 0.05);
  EXPECT_NEAR(kp_only.values[kRightWristRoll], q_rw[0], 0.05);
  EXPECT_NEAR(kp_only.values[kRightWristPitch], q_rw[1], 0.05);
  EXPECT_NEAR(kp_only.values[kRightWristYaw], q_rw[2], 0.05);

  // Case 2: Orientations present, but ZED left local[LEFT/RIGHT_WRIST] at
  // identity (0,0,0,1): must automatically use hand keypoints!
  PoseArray id_wrists = makeFittedBody38PoseArray(
      testIdentity(), kPi / 2.0, 0.0, 0.0, 0.0,
      {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, true);
  id_wrists.poses[kLeftWrist].orientation.x = 0.0;
  id_wrists.poses[kLeftWrist].orientation.y = 0.0;
  id_wrists.poses[kLeftWrist].orientation.z = 0.0;
  id_wrists.poses[kLeftWrist].orientation.w = 1.0;
  id_wrists.poses[kRightWrist].orientation.x = 0.0;
  id_wrists.poses[kRightWrist].orientation.y = 0.0;
  id_wrists.poses[kRightWrist].orientation.z = 0.0;
  id_wrists.poses[kRightWrist].orientation.w = 1.0;
  const BodyOrientations orient =
      canonicalBodyOrientations(id_wrists, 0, 1, 2);

  const JointAngles fused = estimateJointAngles(pts, nullptr, &orient);
  EXPECT_NEAR(fused.values[kLeftWristRoll], q_lw[0], 0.05);
  EXPECT_NEAR(fused.values[kLeftWristPitch], q_lw[1], 0.05);
  EXPECT_NEAR(fused.values[kLeftWristYaw], q_lw[2], 0.05);
  EXPECT_NEAR(fused.values[kRightWristRoll], q_rw[0], 0.05);
  EXPECT_NEAR(fused.values[kRightWristPitch], q_rw[1], 0.05);
  EXPECT_NEAR(fused.values[kRightWristYaw], q_rw[2], 0.05);
}

TEST(BodyOrientations, CorruptedOrientationsAutomaticallyFallBackToKeypoints) {
  BodyPoints pose = makePose();
  setArmFromG1Shoulder(pose, true, -1.0, 0.5, 0.3, 0.2);

  // Build orientations with the left arm pointing opposite to keypoints
  // (pitched +1.5 instead of -1.0) while facing the same +Y world heading.
  const PoseArray corrupted = makeFittedBody38PoseArray(
      testIdentity(), kPi / 2.0, 0.0, 0.0, 0.0, {1.5, 0.1, 0.0, 0.2},
      {0.0, 0.0, 0.0, 0.0}, true);
  const BodyOrientations orient =
      canonicalBodyOrientations(corrupted, 0, 1, 2);

  const JointAngles out = estimateJointAngles(pose, nullptr, &orient);
  ASSERT_TRUE(out.valid[kLeftShoulderPitch]);
  ASSERT_TRUE(out.valid[kLeftShoulderRoll]);
  EXPECT_NEAR(out.values[kLeftShoulderPitch], -1.0, 0.03);
  EXPECT_NEAR(out.values[kLeftShoulderRoll], 0.5, 0.03);
}

TEST(OrientationFilter, SmoothsAlongShortestGeodesicAcrossHemisphereFlip) {
  OrientationFilter filter(0.05);
  BodyOrientations first;
  first.global_root = matToQuat(testRotZ(0.2));
  const auto o1 = filter.update(first, 1'000'000'000LL);
  ASSERT_TRUE(o1.global_root);

  // Same rotation rotated by +0.1 rad, represented with negated quaternion -q.
  BodyOrientations second;
  const Quat q2 = matToQuat(testRotZ(0.3));
  second.global_root = Quat{-q2.x, -q2.y, -q2.z, -q2.w};
  const auto o2 = filter.update(second, 1'033'000'000LL);
  ASSERT_TRUE(o2.global_root);
  const double yaw2 =
      2.0 * std::atan2(o2.global_root->z, o2.global_root->w);
  EXPECT_GT(yaw2, 0.2);
  EXPECT_LT(yaw2, 0.3);
}

TEST(TrajectorySmoother, CriticallyDampedC1ZeroOvershootAndWithinLimits) {
  std::array<double, kNumJoints> q_init{};
  std::array<double, kNumJoints> q_min{};
  std::array<double, kNumJoints> q_max{};
  q_min.fill(-2.0);
  q_max.fill(2.0);

  const double max_vel = 3.0;
  const double max_accel = 18.0;
  TrajectorySmoother smoother(14.0, max_vel, max_accel, q_init, q_min, q_max);

  std::array<double, kNumJoints> target{};
  target[kLeftShoulderPitch] = 1.2;
  target[kRightShoulderPitch] = -5.0; // Beyond q_min, must clamp to -2.0.

  double prev_v = 0.0;
  const double dt = 1.0 / 60.0;
  for (int step = 0; step < 120; ++step) {
    smoother.step(target, dt);
    const double q = smoother.positions()[kLeftShoulderPitch];
    const double v = smoother.velocities()[kLeftShoulderPitch];
    EXPECT_LE(q, 1.2 + 1e-4) << "overshoot at step " << step;
    EXPECT_LE(std::abs(v), max_vel + 1e-9);
    EXPECT_LE(std::abs(v - prev_v) / dt, max_accel + 1e-6);
    EXPECT_GE(smoother.positions()[kRightShoulderPitch], -2.0 - 1e-9);
    prev_v = v;
  }
  EXPECT_NEAR(smoother.positions()[kLeftShoulderPitch], 1.2, 1e-3);
  EXPECT_NEAR(smoother.positions()[kRightShoulderPitch], -2.0, 1e-3);
  EXPECT_NEAR(smoother.velocities()[kLeftShoulderPitch], 0.0, 1e-2);
}

TEST_F(HumanMappingNodeOutputTest,
       FittedSkeletonPosesDriveSmoothC1TargetsAndVelocities) {
  ASSERT_TRUE(waitForNode());
  // Standing facing +Y in world frame with a straight right arm rotated by
  // humeral yaw = -0.65 rad (unobservable from keypoints alone).
  const std::array<double, 4> q_left{-0.85, 0.50, 0.35, 0.20};
  const std::array<double, 3> q_lwrist{0.60, -0.30, 0.20};
  const std::array<double, 4> q_right{-0.25, -0.35, -0.65, 1.385};
  const std::array<double, 3> q_rwrist{-0.55, 0.25, -0.30};
  BodyPoints pts = makePose();
  setArmFromG1Shoulder(pts, true, q_left[0], q_left[1], q_left[2], q_left[3]);
  setArmFromG1Shoulder(pts, false, q_right[0], q_right[1], q_right[2],
                       q_right[3]);

  Object obj = encodePose(pts, 2);
  obj.label_id = 3;
  obj.confidence = 92.0F;
  obj.tracking_available = true;
  obj.tracking_state = 1;
  obj.skeleton_available = true;

  PoseArray poses_msg = makeFittedBody38PoseArray(
      testIdentity(), kPi / 2.0, 0.0, 0.0, 0.0, q_left, q_right, true,
      q_lwrist, q_rwrist);
  poses_msg.header.frame_id = "test_world";

  joints_.clear();
  double max_vel_seen = 0.0;
  for (int i = 0; i < 60; ++i) {
    stamp_ns_ += 33'000'000LL;
    ObjectsStamped skel_msg;
    skel_msg.header.stamp.sec = static_cast<int32_t>(stamp_ns_ / 1'000'000'000LL);
    skel_msg.header.stamp.nanosec =
        static_cast<uint32_t>(stamp_ns_ % 1'000'000'000LL);
    skel_msg.header.frame_id = "test_world";
    skel_msg.objects.push_back(obj);
    poses_msg.header.stamp = skel_msg.header.stamp;
    poses_pub_->publish(poses_msg);
    skeleton_pub_->publish(skel_msg);
    spin(std::chrono::milliseconds(20), nullptr);
    if (!joints_.empty() && !joints_.back().velocity.empty()) {
      for (double v : joints_.back().velocity) {
        max_vel_seen = std::max(max_vel_seen, std::abs(v));
      }
    }
  }

  ASSERT_FALSE(joints_.empty());
  const auto &last = joints_.back();
  ASSERT_EQ(last.velocity.size(), kNumJoints);
  EXPECT_GT(max_vel_seen, 0.2); // Published non-zero smooth velocity during glide.
  EXPECT_NEAR(jointPosition(last, "left_shoulder_pitch_joint"), q_left[0], 0.05);
  EXPECT_NEAR(jointPosition(last, "left_shoulder_roll_joint"), q_left[1], 0.05);
  EXPECT_NEAR(jointPosition(last, "left_wrist_roll_joint"), q_lwrist[0], 0.08);
  EXPECT_NEAR(jointPosition(last, "left_wrist_pitch_joint"), q_lwrist[1], 0.08);
  EXPECT_NEAR(jointPosition(last, "right_shoulder_yaw_joint"), q_right[2], 0.08);
  EXPECT_NEAR(jointPosition(last, "right_wrist_roll_joint"), q_rwrist[0], 0.08);
  EXPECT_NEAR(jointPosition(last, "right_wrist_yaw_joint"), q_rwrist[2], 0.08);
}

} // namespace
} // namespace human_mapping
