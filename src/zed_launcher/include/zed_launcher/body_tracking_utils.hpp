#pragma once

#include <array>
#include <cmath>

#include <sl/Camera.hpp>

namespace zed_launcher {

// With tracking enabled, OK is the only state backed by a current measured
// body. SEARCHING and TERMINATE are retained SDK tracks, and OFF means
// tracking has not initialized. When tracking is intentionally disabled, OFF
// is the normal measured-detection state.
[[nodiscard]] inline bool
isMeasuredBodyTrackingState(sl::OBJECT_TRACKING_STATE state,
                            bool tracking_available) noexcept {
  if (tracking_available) {
    return state == sl::OBJECT_TRACKING_STATE::OK;
  }
  return state == sl::OBJECT_TRACKING_STATE::OFF ||
         state == sl::OBJECT_TRACKING_STATE::OK;
}

// Rejects stereo detections that land inside the humanoid's own torso cylinder
// (tight enough that humans approaching closely for CBF testing stay tracked).
[[nodiscard]] inline bool
isInsideRobotExclusionCylinder(const std::array<double, 3> &body_pos,
                               const std::array<double, 3> &robot_pelvis,
                               double radius_m,
                               double z_half_extent_m = 0.55) noexcept {
  if (!std::isfinite(radius_m) || radius_m <= 0.0 ||
      !std::isfinite(z_half_extent_m) || z_half_extent_m <= 0.0) {
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(body_pos[i]) || !std::isfinite(robot_pelvis[i])) {
      return false;
    }
  }
  const double dx = body_pos[0] - robot_pelvis[0];
  const double dy = body_pos[1] - robot_pelvis[1];
  const double dz = std::abs(body_pos[2] - robot_pelvis[2]);
  return (dx * dx + dy * dy) <= (radius_m * radius_m) && dz <= z_half_extent_m;
}

} // namespace zed_launcher
