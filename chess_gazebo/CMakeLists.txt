cmake_minimum_required(VERSION 3.0.2)
project(chess_gazebo)

find_package(catkin REQUIRED)

catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/sim_piece_manager.py
  scripts/generate_world.py
  scripts/human_move.py
  scripts/setup_scenario.py
  scripts/configure_match.py
  scripts/chess_map_publisher.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

install(DIRECTORY launch worlds config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
