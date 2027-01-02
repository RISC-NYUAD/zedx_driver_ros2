#include "zed_launcher/body_format_utils.hpp"
#include "zed_launcher/body_tracking_utils.hpp"

#include <gtest/gtest.h>

namespace {

TEST(BodyFormatUtils, UsesActualSdkResultFormat) {
  sl::Bodies bodies;

  bodies.body_format = sl::BODY_FORMAT::BODY_18;
  EXPECT_EQ(zed_launcher::rosBodyFormat(bodies),
            static_cast<uint8_t>(sl::BODY_FORMAT::BODY_18));

  // Fusion body fitting turns BODY_18 sender output into BODY_34 output. The
  // ROS message must report that result, irrespective of sender configuration.
  bodies.body_format = sl::BODY_FORMAT::BODY_34;
  EXPECT_EQ(zed_launcher::rosBodyFormat(bodies),
            static_cast<uint8_t>(sl::BODY_FORMAT::BODY_34));

  bodies.body_format = sl::BODY_FORMAT::BODY_38;
  EXPECT_EQ(zed_launcher::rosBodyFormat(bodies),
            static_cast<uint8_t>(sl::BODY_FORMAT::BODY_38));
}

TEST(BodyTrackingUtils, TrackingEnabledAcceptsOnlyCurrentMeasurements) {
  EXPECT_TRUE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::OK, true));
  EXPECT_FALSE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::OFF, true));
  EXPECT_FALSE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::SEARCHING, true));
  EXPECT_FALSE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::TERMINATE, true));
}

TEST(BodyTrackingUtils, TrackingDisabledAlsoAcceptsOffMeasurements) {
  EXPECT_TRUE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::OFF, false));
  EXPECT_TRUE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::OK, false));
  EXPECT_FALSE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::SEARCHING, false));
  EXPECT_FALSE(zed_launcher::isMeasuredBodyTrackingState(
      sl::OBJECT_TRACKING_STATE::TERMINATE, false));
}

TEST(BodyTrackingUtils, RobotExclusionRejectsG1WithoutBlockingCloseHuman) {
  const std::array<double, 3> robot{1.0, 2.0, 0.78};

  // Stereo detection right on the G1 (even with 20 cm noise) is excluded.
  EXPECT_TRUE(zed_launcher::isInsideRobotExclusionCylinder(
      {1.15, 2.10, 0.90}, robot, 0.35));
  // Close human approaching for CBF testing (~0.45 m pelvis-to-pelvis) is kept.
  EXPECT_FALSE(zed_launcher::isInsideRobotExclusionCylinder(
      {1.45, 2.00, 0.95}, robot, 0.35));
  // Disabled (radius == 0) or vertically outside robot height is kept.
  EXPECT_FALSE(zed_launcher::isInsideRobotExclusionCylinder(
      {1.00, 2.00, 0.80}, robot, 0.0));
  EXPECT_FALSE(zed_launcher::isInsideRobotExclusionCylinder(
      {1.00, 2.00, 1.50}, robot, 0.35));
}

} // namespace
