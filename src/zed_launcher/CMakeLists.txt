cmake_minimum_required(VERSION 3.8)
project(zed_launcher)

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS
  core
  imgcodecs
  imgproc
)
find_package(diagnostic_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(zed_msgs REQUIRED)

find_package(ZED REQUIRED)
find_package(CUDAToolkit REQUIRED)

install(
  DIRECTORY config launch calibration rviz
  DESTINATION share/${PROJECT_NAME}
)

install(
  DIRECTORY include/
  DESTINATION include
)

# ZED Body Tracking and Fusion

add_executable(body_tracking_node
  src/body_tracking_node.cpp
  src/zed_body_fusion.cpp
)

target_compile_features(body_tracking_node PRIVATE cxx_std_17)

target_include_directories(body_tracking_node PRIVATE
  include
  ${ZED_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(body_tracking_node
  ${ZED_LIBRARIES}
  opencv_core
  opencv_imgcodecs
  opencv_imgproc
  CUDA::cudart
)

ament_target_dependencies(body_tracking_node
  diagnostic_msgs
  geometry_msgs
  rclcpp
  sensor_msgs
  tf2
  tf2_ros
  zed_msgs
)

# ZED Body Tracking Overlay

add_executable(zed_skeleton_overlay_node
  src/zed_skeleton_overlay_node.cpp
)

target_include_directories(zed_skeleton_overlay_node PRIVATE
  include
  ${ZED_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(zed_skeleton_overlay_node
  ${ZED_LIBRARIES}
  opencv_core
  opencv_imgproc
  CUDA::cudart
)

target_link_directories(zed_skeleton_overlay_node PRIVATE
  ${ZED_LIBRARY_DIR}
  ${OpenCV_LIBRARY_DIR}
)

ament_target_dependencies(zed_skeleton_overlay_node
  rclcpp
  sensor_msgs
  zed_msgs
)

install(
  TARGETS
    body_tracking_node
    zed_skeleton_overlay_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)

  ament_add_gtest(
    body_format_utils_test
    test/test_body_format_utils.cpp
  )
  target_compile_features(body_format_utils_test PRIVATE cxx_std_17)
  target_include_directories(body_format_utils_test PRIVATE
    include
    ${ZED_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(body_format_utils_test
    ${ZED_LIBRARIES}
    CUDA::cudart
  )

  ament_add_gtest(
    single_body_continuity_test
    test/test_single_body_continuity.cpp
  )
  target_compile_features(single_body_continuity_test PRIVATE cxx_std_17)
  target_include_directories(single_body_continuity_test PRIVATE
    include
  )
  ament_target_dependencies(single_body_continuity_test
    zed_msgs
  )

  ament_add_gtest(
    camera_body_consensus_test
    test/test_camera_body_consensus.cpp
  )
  target_compile_features(camera_body_consensus_test PRIVATE cxx_std_17)
  target_include_directories(camera_body_consensus_test PRIVATE
    include
  )
  ament_target_dependencies(camera_body_consensus_test
    zed_msgs
  )

  ament_add_pytest_test(
    body_tracking_launch_contract_test
    test/test_body_tracking_launch_contract.py
    APPEND_ENV PYTHONDONTWRITEBYTECODE=1
    TIMEOUT 60
  )

  ament_add_pytest_test(
    single_camera_launch_test
    test/test_single_camera_launch.py
    APPEND_ENV PYTHONDONTWRITEBYTECODE=1
    TIMEOUT 60
  )
endif()

ament_package()
