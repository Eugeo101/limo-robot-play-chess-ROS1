cmake_minimum_required(VERSION 3.0.2)
project(chess_perception)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  geometry_msgs
  std_msgs
  std_srvs
  cv_bridge
  tf2_ros
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/board_localizer.py
  scripts/board_classifier.py
  scripts/board_localizer_real_hw.py
  scripts/board_classifier_real_hw.py
  scripts/calibrate_board_real_hw.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
