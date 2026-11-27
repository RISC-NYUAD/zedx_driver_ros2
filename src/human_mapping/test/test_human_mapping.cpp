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
constexpr std::size_t kLeftShoulderPitch =
    jointIndex(JointIndex::LeftShoulderPitch);
constexpr std::size_t kLeftShoulderRoll =
    jointIndex(JointIndex::LeftShoulderRoll);
constexpr std::size_t kLeftShoulderYaw =
    jointIndex(JointIndex::LeftShoulderYaw);
constexpr std::size_t kLeftElbowPitch = jointIndex(JointIndex::LeftElbow);
constexpr std::size_t kRightShoulderPitch =
    jointIndex(JointIndex::RightShoulderPitch);
constexpr std::size_t kRightShoulderRoll =
    jointIndex(JointIndex::RightShoulderRoll);
constexpr std::size_t kRightShoulderYaw =
    jointIndex(JointIndex::RightShoulderYaw);
constexpr std::size_t kRightElbowPitch = jointIndex(JointIndex::RightElbow);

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

void setArmFromG1Shoulder(BodyPoints &points, bool is_left, double pitch,
                          double roll, double yaw) {
  const int shoulder = is_left ? kLeftShoulder : kRightShoulder;
  const int elbow = is_left ? kLeftElbow : kRightElbow;
  const int wrist = is_left ? kLeftWrist : kRightWrist;

  const Vec3 upper{-std::sin(roll), -std::sin(pitch) * std::cos(roll),
                   -std::cos(pitch) * std::cos(roll)};
  const Vec3 zero_bend{0.0, std::cos(pitch), -std::sin(pitch)};
  const Vec3 forearm = rotateAroundAxis(zero_bend, -1.0 * upper, yaw);
  points[elbow] = *points[shoulder] + upper * 0.4;
  points[wrist] = *points[elbow] + forearm * 0.3;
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
  setArmFromG1Shoulder(source, true, 0.8, 0.55, radians(40.0));
  setArmFromG1Shoulder(source, false, -0.65, -0.45, radians(-35.0));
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
  // Keypoints travel as float32.
  expectNear(reference.values[kLeftShoulderPitch], -0.8, 1e-5);
  expectNear(reference.values[kLeftShoulderRoll], 0.55, 1e-5);
  expectNear(reference.values[kLeftShoulderYaw], radians(40.0), 1e-5);
  expectNear(reference.values[kLeftElbowPitch], kPi / 2.0, 1e-5);
  expectNear(reference.values[kRightShoulderPitch], 0.65, 1e-5);
  expectNear(reference.values[kRightShoulderRoll], 0.45, 1e-5);
  expectNear(reference.values[kRightShoulderYaw], radians(-35.0), 1e-5);
  expectNear(reference.values[kRightElbowPitch], kPi / 2.0, 1e-5);

  for (const int body_format : {0, 1}) {
    const JointAngles angles = estimateJointAngles(
        canonicalBodyPoints(encodePose(source, body_format)));
    for (std::size_t index = 0; index < kNumJoints; ++index) {
      EXPECT_EQ(angles.valid[index], reference.valid[index])
          << "body_format=" << body_format << " joint " << index;
      EXPECT_NEAR(angles.values[index], reference.values[index], 1e-6)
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
    expectNear(angles.values[kWaistYaw], expected);
  }
}

TEST(EstimateJointAngles, ShoulderYawTracksBentArmPlane) {
  const double left_expected = radians(45.0);
  const double right_expected = radians(-35.0);
  const JointAngles angles =
      estimateJointAngles(makePose(0.0, left_expected, right_expected));

  ASSERT_TRUE(angles.valid[kLeftShoulderYaw]);
  ASSERT_TRUE(angles.valid[kRightShoulderYaw]);
  expectNear(angles.values[kLeftShoulderYaw], left_expected);
  expectNear(angles.values[kRightShoulderYaw], right_expected);
}

TEST(EstimateJointAngles, ShoulderYawDoesNotLeakCombinedPitchAndRoll) {
  BodyPoints zero_yaw = makePose();
  setArmFromG1Shoulder(zero_yaw, true, 0.8, 0.55, 0.0);
  setArmFromG1Shoulder(zero_yaw, false, -0.65, -0.45, 0.0);
  const JointAngles zero_angles = estimateJointAngles(zero_yaw);
  ASSERT_TRUE(zero_angles.valid[kLeftShoulderYaw]);
  ASSERT_TRUE(zero_angles.valid[kRightShoulderYaw]);
  expectNear(zero_angles.values[kLeftShoulderPitch], -0.8);
  expectNear(zero_angles.values[kLeftShoulderRoll], 0.55);
  expectNear(zero_angles.values[kRightShoulderPitch], 0.65);
  expectNear(zero_angles.values[kRightShoulderRoll], 0.45);
  expectNear(zero_angles.values[kLeftShoulderYaw], 0.0);
  expectNear(zero_angles.values[kRightShoulderYaw], 0.0);

  BodyPoints yawed = makePose();
  setArmFromG1Shoulder(yawed, true, 0.8, 0.55, radians(40.0));
  setArmFromG1Shoulder(yawed, false, -0.65, -0.45, radians(-35.0));
  const JointAngles yawed_angles = estimateJointAngles(yawed);
  ASSERT_TRUE(yawed_angles.valid[kLeftShoulderYaw]);
  ASSERT_TRUE(yawed_angles.valid[kRightShoulderYaw]);
  expectNear(yawed_angles.values[kLeftShoulderYaw], radians(40.0));
  expectNear(yawed_angles.values[kRightShoulderYaw], radians(-35.0));
}

TEST(EstimateJointAngles, RelativeYawsIgnoreRigidWorldHeading) {
  const double waist_expected = radians(30.0);
  const double left_expected = radians(40.0);
  const double right_expected = radians(-25.0);
  const BodyPoints original =
      makePose(waist_expected, left_expected, right_expected);
  const BodyPoints rotated = rotatePoseAroundWorldZ(original, radians(70.0));

  const JointAngles before = estimateJointAngles(original);
  const JointAngles after = estimateJointAngles(rotated);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    ASSERT_TRUE(before.valid[index]);
    ASSERT_TRUE(after.valid[index]);
    expectNear(after.values[index], before.values[index]);
  }
}

TEST(EstimateJointAngles, ShoulderYawIsInvalidAtArmSingularities) {
  auto expect_left_yaw_only_invalid = [](const BodyPoints &points) {
    const JointAngles angles = estimateJointAngles(points);
    EXPECT_FALSE(angles.valid[kLeftShoulderYaw]);
    EXPECT_TRUE(angles.valid[kLeftShoulderPitch]);
    EXPECT_TRUE(angles.valid[kLeftShoulderRoll]);
    EXPECT_TRUE(angles.valid[kLeftElbowPitch]);
    EXPECT_TRUE(angles.valid[kRightShoulderYaw]);
  };

  BodyPoints straight = makePose();
  straight[kLeftWrist] = *straight[kLeftElbow] + Vec3{0.0, 0.0, -0.3};
  expect_left_yaw_only_invalid(straight);

  BodyPoints folded = makePose();
  folded[kLeftWrist] = *folded[kLeftElbow] + Vec3{0.0, 0.0, 0.3};
  expect_left_yaw_only_invalid(folded);

  BodyPoints overhead = makePose();
  overhead[kLeftElbow] = *overhead[kLeftShoulder] + Vec3{0.0, 0.0, 0.4};
  overhead[kLeftWrist] = *overhead[kLeftElbow] + Vec3{0.0, 0.3, 0.0};
  expect_left_yaw_only_invalid(overhead);

  // Sideways, the shoulder pitch has nothing to be measured from either.
  BodyPoints sideways = makePose();
  sideways[kLeftElbow] = *sideways[kLeftShoulder] + Vec3{-0.4, 0.0, 0.0};
  sideways[kLeftWrist] = *sideways[kLeftElbow] + Vec3{0.0, 0.3, 0.0};
  const JointAngles sideways_angles = estimateJointAngles(sideways);
  EXPECT_FALSE(sideways_angles.valid[kLeftShoulderYaw]);
  EXPECT_FALSE(sideways_angles.valid[kLeftShoulderPitch]);
  ASSERT_TRUE(sideways_angles.valid[kLeftShoulderRoll]);
  expectNear(sideways_angles.values[kLeftShoulderRoll], kPi / 2.0);
  EXPECT_TRUE(sideways_angles.valid[kLeftElbowPitch]);
  EXPECT_TRUE(sideways_angles.valid[kRightShoulderPitch]);
  EXPECT_TRUE(sideways_angles.valid[kRightShoulderYaw]);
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
    for (int degrees = 60; degrees <= 120; ++degrees) {
      for (const double fore_aft : {-0.03, 0.03}) {
        const JointAngles angles =
            estimateJointAngles(sidewaysRaise(is_left, degrees, fore_aft));
        ASSERT_TRUE(angles.valid[roll]) << degrees;
        EXPECT_NEAR(angles.values[roll],
                    radians(std::min(degrees, 180 - degrees)), radians(6.0))
            << degrees;

        if (degrees >= 72 && degrees <= 108) {
          EXPECT_FALSE(angles.valid[pitch]) << degrees;
        }
        if (!angles.valid[pitch]) {
          continue;
        }
        // Below the horizontal the arm hangs: pitch near 0. Above it the arm
        // is reached over the top: pitch near 180 deg, on one side of the
        // cut whatever the sign of the noise.
        if (degrees < 90) {
          EXPECT_LT(std::abs(angles.values[pitch]), radians(20.0)) << degrees;
        } else {
          EXPECT_GT(angles.values[pitch], radians(160.0)) << degrees;
          EXPECT_LT(angles.values[pitch], radians(200.0)) << degrees;
        }
      }
    }
  }
}

TEST(EstimateJointAngles, FilteredShoulderPitchHoldsThroughASidewaysRaise) {
  AngleFilter filter(0.25, 100.0);
  int frame = 0;
  auto step = [&](double degrees) {
    const double fore_aft = (frame++ % 2 == 0) ? 0.03 : -0.03;
    return filter
        .update(estimateJointAngles(sidewaysRaise(true, degrees, fore_aft)),
                1.0 / 30.0)
        .values[kLeftShoulderPitch];
  };

  double lowest = 0.0;
  double highest = 0.0;
  for (int degrees = 60; degrees <= 100; ++degrees) {
    const double pitch = step(degrees);
    lowest = std::min(lowest, pitch);
    highest = std::max(highest, pitch);
  }
  // A T pose a little above the horizontal: the pitch target stands still.
  const double held = step(100.0);
  for (int hold = 0; hold < 60; ++hold) {
    EXPECT_DOUBLE_EQ(step(100.0), held);
  }
  EXPECT_GT(lowest, radians(-20.0));
  EXPECT_LT(highest, radians(20.0));

  // Well above the horizontal the pitch goes over the top once and stays.
  double previous = held;
  for (int degrees = 101; degrees <= 120; ++degrees) {
    const double pitch = step(degrees);
    EXPECT_GE(pitch, previous - 1e-12);
    previous = pitch;
  }
  for (int hold = 0; hold < 90; ++hold) {
    const double pitch = step(120.0);
    if (hold >= 70) {
      EXPECT_GT(pitch, radians(160.0));
      EXPECT_LT(pitch, radians(200.0));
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

  const JointAngles angles = estimateJointAngles(twisted);
  EXPECT_FALSE(angles.valid[kLeftShoulderYaw]);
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

TEST(AngleFilter, CircularJointsCrossPiAndInvalidValuesHold) {
  AngleFilter filter(0.5, 1.0e9);
  JointAngles first;
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    first.values[index] = radians(179.0);
    first.valid[index] = true;
  }
  const JointAngles first_output = filter.update(first, 0.1);

  JointAngles second;
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    second.values[index] = radians(-179.0);
    second.valid[index] = true;
  }
  const JointAngles second_output = filter.update(second, 0.1);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    ASSERT_TRUE(first_output.valid[index]);
    ASSERT_TRUE(second_output.valid[index]);
    EXPECT_NEAR(std::abs(second_output.values[index]), kPi, 1e-9);
  }

  JointAngles missing;
  const JointAngles held = filter.update(missing, 0.1);
  for (const std::size_t index :
       {kWaistYaw, kLeftShoulderYaw, kRightShoulderYaw}) {
    EXPECT_FALSE(held.valid[index]);
    expectNear(held.values[index], second_output.values[index]);
  }
}

TEST(AngleFilter, SeededJointContinuesFromTheSeedAndResetForgets) {
  AngleFilter filter(1.0, 100.0);
  filter.seed(kLeftShoulderPitch, 0.2);
  JointAngles angles;
  angles.values[kLeftShoulderPitch] = 2.0;
  angles.valid[kLeftShoulderPitch] = true;
  angles.values[kLeftElbowPitch] = 1.0;
  angles.valid[kLeftElbowPitch] = true;

  JointAngles output = filter.update(angles, 0.05);
  EXPECT_NEAR(output.values[kLeftShoulderPitch], 0.2 + radians(100.0) * 0.05,
              1e-12);
  EXPECT_NEAR(output.values[kLeftElbowPitch], 1.0, 1e-12);

  filter.reset();
  output = filter.update(angles, 0.05);
  EXPECT_NEAR(output.values[kLeftShoulderPitch], 2.0, 1e-12);

  // A shoulder pitch over the top is kept beyond 180 deg.
  filter.reset();
  angles.values[kLeftShoulderPitch] = radians(200.0);
  output = filter.update(angles, 0.05);
  EXPECT_NEAR(output.values[kLeftShoulderPitch], radians(200.0), 1e-12);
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
      "left_elbow_joint",          "right_shoulder_pitch_joint",
      "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
      "right_elbow_joint",
  };
  EXPECT_EQ(node->get_parameter("joint_names").as_string_array(),
            expected_names);

  const std::vector<double> expected_home = {0.0,  0.0,  0.0,   0.35, 0.18, 0.0,
                                             0.87, 0.35, -0.18, 0.0,  0.87};
  const std::vector<double> expected_min = {-2.094, -0.416, -0.416, -2.471,
                                            -1.271, -2.094, -0.838, -2.471,
                                            -1.801, -2.094, -0.838};
  const std::vector<double> expected_max = {2.094, 0.416, 0.416, 2.136,
                                            1.801, 2.094, 1.676, 2.136,
                                            1.271, 2.094, 1.676};
  const std::vector<double> expected_signs = {1.0,  -1.0, 1.0,  -1.0, 1.0, 1.0,
                                              -1.0, -1.0, -1.0, 1.0,  -1.0};
  const std::vector<double> expected_gains(kNumJoints, 1.0);
  // The G1's angles where the measured ones are zero; see the yaml.
  const std::vector<double> expected_bias = {0.0,   0.0,    0.0,   0.086,
                                             -0.034, -0.013, 1.385, 0.086,
                                             0.034, 0.013,  1.385};

  EXPECT_EQ(node->get_parameter("q_home").as_double_array(), expected_home);
  EXPECT_EQ(node->get_parameter("q_min").as_double_array(), expected_min);
  EXPECT_EQ(node->get_parameter("q_max").as_double_array(), expected_max);
  EXPECT_EQ(node->get_parameter("signs").as_double_array(), expected_signs);
  EXPECT_EQ(node->get_parameter("gains").as_double_array(), expected_gains);
  EXPECT_EQ(node->get_parameter("bias").as_double_array(), expected_bias);
  EXPECT_DOUBLE_EQ(node->get_parameter("publish_rate_hz").as_double(), 30.0);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("root_position_time_constant_sec").as_double(), 0.12);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("root_velocity_time_constant_sec").as_double(), 0.30);
  EXPECT_DOUBLE_EQ(
      node->get_parameter("relative_position_time_constant_sec").as_double(),
      0.10);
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
  setArmFromG1Shoulder(turned, true, 0.8, 0.0, 0.0);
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
           std::abs(joint_position(joints_.back()) - 0.886) < 1e-5;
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

  // BODY_18 drives the joint targets: sign -1 times the measured -0.8,
  // plus the 0.086 bias.
  const JointState joint = joints_.back();
  EXPECT_EQ(joint.header.stamp.nanosec, 250'000'000U);
  EXPECT_NEAR(joint_position(joint), 0.886, 1e-5);

  // Once the skeletons stop, the joint topic falls back to q_home and the
  // pose topic goes quiet.
  spin(milliseconds(600), nullptr);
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
  // A measured shoulder pitch of 0 is 0.086 on the G1 (bias).
  const double arm_down = 0.086;
  const double arm_raised = 0.8 + arm_down;
  ASSERT_TRUE(waitForNode());
  BodyPoints raised = makePose();
  setArmFromG1Shoulder(raised, true, 0.8, 0.0, 0.0);

  // The first target after q_home is near q_home, not the measured pose.
  joints_.clear();
  feed({body(raised, 3, 90.0F)}, 1);
  ASSERT_FALSE(joints_.empty());
  EXPECT_NEAR(jointPosition(joints_.back(), joint), 0.35, 0.1);
  bool arrived = false;
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(raised, 3, 90.0F)}, 1);
    arrived =
        std::abs(jointPosition(joints_.back(), joint) - arm_raised) < 1e-3;
  }
  ASSERT_TRUE(arrived);

  // The person is lost and the targets fall back to q_home.
  spin(std::chrono::milliseconds(600), nullptr);
  ASSERT_NEAR(jointPosition(joints_.back(), joint), 0.35, 1e-12);

  // They come back with the arm down. The targets start again from q_home,
  // not from the raised arm of before the loss, and go to the measured arm.
  joints_.clear();
  stamp_ns_ += 1'000'000'000LL;
  feed({body(makePose(), 3, 90.0F)}, 1);
  ASSERT_FALSE(joints_.empty());
  EXPECT_NEAR(jointPosition(joints_.back(), joint), 0.35, 0.1);
  arrived = false;
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(makePose(), 3, 90.0F)}, 1);
    const double position = jointPosition(joints_.back(), joint);
    EXPECT_LT(position, 0.36);
    arrived = std::abs(position - arm_down) < 1e-3;
  }
  EXPECT_TRUE(arrived);
}

TEST_F(HumanMappingNodeOutputTest, TargetsAreTheMeasuredAnglesWithoutAReference) {
  ASSERT_TRUE(waitForNode());

  // Straight arms give no shoulder yaw: that joint stays at q_home. The
  // elbow is the G1's angle for a straight arm from the first pose on,
  // whatever the person was doing when the node started.
  BodyPoints straight = makePose();
  straight[kLeftWrist] = *straight[kLeftElbow] + Vec3{0.0, 0.0, -0.3};
  straight[kRightWrist] = *straight[kRightElbow] + Vec3{0.0, 0.0, -0.3};
  feed({body(straight, 3, 90.0F)}, 60);
  EXPECT_NEAR(jointPosition(joints_.back(), "left_shoulder_yaw_joint"), 0.0,
              1e-12);
  EXPECT_NEAR(jointPosition(joints_.back(), "left_elbow_joint"), 1.385, 1e-3);

  // The forearm turned 40 deg inward is a 40 deg shoulder yaw, reached at
  // the rate limit.
  const std::string joint = "left_shoulder_yaw_joint";
  BodyPoints bent = straight;
  bent[kLeftWrist] =
      *bent[kLeftElbow] + rotateZ({0.0, 0.3, 0.0}, radians(40.0));
  bool arrived = false;
  double largest_step = 0.0;
  double previous = 0.0;
  for (int message = 0; message < 200 && !arrived; ++message) {
    feed({body(bent, 3, 90.0F)}, 1);
    const double position = jointPosition(joints_.back(), joint);
    largest_step = std::max(largest_step, std::abs(position - previous));
    previous = position;
    arrived = std::abs(position - (radians(40.0) - 0.013)) < 1e-3;
  }
  EXPECT_TRUE(arrived);
  EXPECT_LT(largest_step, 0.2);
}

} // namespace
} // namespace human_mapping
