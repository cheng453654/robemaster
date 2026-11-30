cmake_minimum_required(VERSION 3.10)
project(engineer_serial_driver)

## C++14
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_definitions(-Wall -Werror)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

#######################
## Find dependencies ##
#######################

find_package(ament_cmake_auto REQUIRED)
ament_auto_find_build_dependencies()

###########
## Build ##
###########

# component
# ament_auto_add_library(${PROJECT_NAME} SHARED
#   src/serial_driver.cpp
#   src/crc.cpp
# )

# ⭐ 注册 component（关键）
# rclcpp_components_register_node(${PROJECT_NAME}
#   PLUGIN engineer_serial_driver::RMSerialDriver
#   EXECUTABLE ${PROJECT_NAME}_node
# )

# node
ament_auto_add_library(${PROJECT_NAME} SHARED
  src/crc.cpp
)
ament_auto_add_executable(serial_driver src/serial_driver.cpp)

# virtual receiver
ament_auto_add_executable(virtual_receiver src/virtual_receiver.cpp)

#############
## Install ##
#############

ament_auto_package(
  INSTALL_TO_SHARE
  config
  launch
)