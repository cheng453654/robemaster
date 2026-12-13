cmake_minimum_required(VERSION 3.8)
project(rm_robot_mujoco)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY launch config urdf mjcf meshes
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/moveit_grasp_demo.py scripts/fast_place_demo.py
           scripts/fast_place_three.py scripts/fast_place_three_pins.py
           scripts/make_three_scene.py scripts/convert_step_to_stl.sh
           scripts/preview_ore_station.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
