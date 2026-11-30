cmake_minimum_required(VERSION 3.8)
project(moveit_launcher)

# -------------------------
# 找到依赖
# -------------------------
find_package(ament_cmake REQUIRED)

# -------------------------
# 安装配置文件
# -------------------------
install(
  DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config/
)

# -------------------------
# 安装启动文件
# -------------------------
install(
  DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch/
)

# -------------------------
# 安装 package.xml
# -------------------------
install(
  FILES package.xml
  DESTINATION share/${PROJECT_NAME}/
)

# -------------------------
# ament 包指令
# -------------------------
ament_package()