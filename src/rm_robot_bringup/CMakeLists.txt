cmake_minimum_required(VERSION 3.8)
project(rm_robot_bringup)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/grasp_demo.py scripts/arm_task.py scripts/arm_gui.py
           scripts/fixture_pose.py scripts/magnet.py
           scripts/vision_to_moveit.py scripts/recover_to_home.py
           scripts/serial_guard.py
  DESTINATION lib/${PROJECT_NAME}
)

# 运动学公共模块，被 grasp_demo.py / arm_task.py 用 import 直接引用，
# 必须和它们装在同一个目录（脚本目录会自动进 sys.path）
install(
  FILES scripts/arm_kinematics.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
