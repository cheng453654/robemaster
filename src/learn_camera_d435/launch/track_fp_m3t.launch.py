#!/usr/bin/env python3
"""一键启动：相机 + YOLO + FoundationPose 注册 + M3T 跟踪。

和 track_pnp_m3t.launch.py 的区别：初始位姿来自 FoundationPose 注册
（mesh 系，M3T 直接使用，不做坐标换算）。

流程：
  相机 → YOLO 检测 pillar → FoundationPose 注册锁定
       → /foundationpose/object_pose → M3T 开始跟踪

用法：
  ros2 launch learn_camera_d435 track_fp_m3t.launch.py
  ros2 launch learn_camera_d435 track_fp_m3t.launch.py use_viewer:=false
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory("learn_camera_d435")
    default_params = os.path.join(pkg_share, "config", "params.yaml")

    params_file = LaunchConfiguration("params_file")
    m3t_bin = LaunchConfiguration("m3t_bin")
    body_yaml = LaunchConfiguration("body_yaml")
    model_dir = LaunchConfiguration("model_dir")
    use_viewer = LaunchConfiguration("use_viewer")
    show_fp_debug = LaunchConfiguration("show_fp_debug")
    depth_n_points_max = LaunchConfiguration("depth_n_points_max")
    depth_stride_length = LaunchConfiguration("depth_stride_length")
    depth_dist = LaunchConfiguration("depth_considered_distances")
    depth_sd = LaunchConfiguration("depth_standard_deviations")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file", default_value=default_params,
            description="相机 / YOLO / FoundationPose 参数文件"),
        DeclareLaunchArgument(
            "m3t_bin", default_value="/home/cheng/m3t_ros/build/m3t_ros_node",
            description="M3T 跟踪节点可执行文件"),
        DeclareLaunchArgument(
            "body_yaml",
            default_value="/home/cheng/models/rm26_exchange/m3t/energy_unit_body.yaml",
            description="M3T Body 配置文件"),
        DeclareLaunchArgument(
            "model_dir",
            default_value="/home/cheng/models/rm26_exchange/m3t",
            description="M3T region/depth 模型目录"),
        DeclareLaunchArgument(
            "use_viewer", default_value="true",
            description="M3T 是否打开 OpenGL 窗口"),
        DeclareLaunchArgument(
            "show_fp_debug", default_value="false",
            description="是否打开 FoundationPose 调试图窗口"),
        DeclareLaunchArgument(
            "fp_auto_start", default_value="true",
            description="FoundationPose 是否启动即注册"),
        DeclareLaunchArgument(
            "depth_n_points_max", default_value="800",
            description="深度模态最多采样点数（越大 z 越稳，越吃 CPU）"),
        DeclareLaunchArgument(
            "depth_stride_length", default_value="0.002",
            description="深度采样点间距（米）"),
        DeclareLaunchArgument(
            "depth_considered_distances", default_value="[0.03,0.015,0.008]",
            description="各迭代的深度对应搜索距离（米）"),
        DeclareLaunchArgument(
            "depth_standard_deviations", default_value="[0.02,0.01,0.006]",
            description="各迭代的深度残差标准差（米）"),

        Node(
            package="learn_camera_d435",
            executable="d435_camera_node.py",
            name="d435_camera",
            parameters=[params_file],
            output="screen",
            on_exit=Shutdown(),
        ),
        Node(
            package="learn_camera_d435",
            executable="yolo_detect_node.py",
            name="yolo_detector",
            parameters=[params_file],
            output="screen",
            on_exit=Shutdown(),
        ),
        Node(
            package="learn_camera_d435",
            executable="foundationpose_node.py",
            name="foundationpose",
            parameters=[params_file,
                        {"auto_start": ParameterValue(
                            LaunchConfiguration("fp_auto_start"),
                            value_type=bool)}],
            output="screen",
            on_exit=Shutdown(),
        ),
        ExecuteProcess(
            cmd=[m3t_bin, "--ros-args",
                 "-p", ["body_yaml:=", body_yaml],
                 "-p", ["model_dir:=", model_dir],
                 "-p", ["use_viewer:=", use_viewer],
                 "-p", "init_pose_topic:=/foundationpose/object_pose",
                 "-p", "init_is_mesh_frame:=true",
                 # 初始位姿来自 FoundationPose 注册，不启用 PnP 偏差重初始化
                 "-p", "divergence_check:=false",
                 "-p", ["depth_n_points_max:=", depth_n_points_max],
                 "-p", ["depth_stride_length:=", depth_stride_length],
                 "-p", ["depth_considered_distances:=", depth_dist],
                 "-p", ["depth_standard_deviations:=", depth_sd]],
            output="screen",
        ),
        Node(
            package="learn_camera_d435",
            executable="image_view_node.py",
            name="fp_viewer",
            parameters=[params_file,
                        {"image_topic": "/foundationpose/debug_image"}],
            output="screen",
            condition=IfCondition(show_fp_debug),
        ),
    ])
