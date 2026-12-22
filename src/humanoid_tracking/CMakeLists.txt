cmake_minimum_required(VERSION 3.8)
project(humanoid_tracking)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
