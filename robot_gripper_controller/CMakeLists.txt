cmake_minimum_required(VERSION 3.0.2)
project(robot_gripper_controller)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS
  scripts/mycobot_driver.py
  scripts/mycobot_driver_real_hw.py
  scripts/controller_check.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
