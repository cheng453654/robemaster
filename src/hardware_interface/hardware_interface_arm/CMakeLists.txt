cmake_minimum_required(VERSION 3.8)
project(hardware_interface_arm)

# -------------------------
# 找到依赖
# -------------------------
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(realtime_tools REQUIRED)  
find_package(control_interfaces REQUIRED)


# -------------------------
# 包含头文件目录
# -------------------------
include_directories(include)

# -------------------------
# 生成共享库
# -------------------------
add_library(arm_hardware SHARED
  src/hardware_interface_arm.cpp
)

# -------------------------
# 链接依赖
# -------------------------
ament_target_dependencies(
  arm_hardware
  rclcpp
  hardware_interface
  pluginlib
  realtime_tools
  control_interfaces
)

# -------------------------
# 安装库
# -------------------------
install(TARGETS arm_hardware
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

# -------------------------
# 安装头文件
# -------------------------
install(DIRECTORY include/
  DESTINATION include
)

# -------------------------
# 安装 plugin.xml
# -------------------------
pluginlib_export_plugin_description_file(
  hardware_interface
  plugin.xml
)

# -------------------------
# ament 包指令
# -------------------------
ament_package()