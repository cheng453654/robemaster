cmake_minimum_required(VERSION 3.16)
project(m3t_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)
find_package(Eigen3 3.3.2 REQUIRED)
find_package(GLEW REQUIRED)
set(OpenGL_GL_PREFERENCE LEGACY)
find_package(OpenGL REQUIRED)
find_package(glfw3 3.1.2 REQUIRED)
find_package(OpenCV 4.3.0 REQUIRED
             COMPONENTS core imgproc highgui imgcodecs calib3d features2d videoio)
find_package(realsense2 REQUIRED)

find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)

set(M3T_ROOT "/home/cheng/test/RCIA_Benmao_Vision/third_party/m3t"
    CACHE PATH "M3T include/ 与 build/src/libm3t.a 所在目录")
add_definitions(-DUSE_REALSENSE=TRUE)

add_executable(m3t_ros_node src/m3t_ros_node.cpp)
target_include_directories(m3t_ros_node PRIVATE ${M3T_ROOT}/include)

target_link_libraries(m3t_ros_node PRIVATE
  ${M3T_ROOT}/build/src/libm3t.a
  Eigen3::Eigen
  OpenGL::GL
  GLEW::GLEW
  glfw
  ${OpenCV_LIBRARIES}
  OpenMP::OpenMP_CXX
  ${realsense2_LIBRARY}
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${cv_bridge_TARGETS}
)
