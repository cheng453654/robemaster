#!/usr/bin/env python3
"""D435i + energy_init（深度/ICP + 灯窗 4 分支）+ M3T 跟踪。

energy_init 输出 mesh 系位姿到 /energy_init/object_pose，M3T 用
init_is_mesh_frame:=true 直接接收，不需要 PnP 物体系转换。

用法：
  ros2 launch learn_camera_d435 track_energy_init_m3t.launch.py
  ros2 launch learn_camera_d435 track_energy_init_m3t.launch.py show_window:=false
  ros2 launch learn_camera_d435 track_energy_init_m3t.launch.py light_color:=blue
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
    show_window = LaunchConfiguration("show_window")
    show_debug_viewer = LaunchConfiguration("show_debug_viewer")
    light_color = LaunchConfiguration("light_color")
    force_branch = LaunchConfiguration("force_branch")
    use_viewer = LaunchConfiguration("use_viewer")
    init_stable_frames = LaunchConfiguration("init_stable_frames")
    init_stable_dt = LaunchConfiguration("init_stable_dt_mm")
    init_stable_deg = LaunchConfiguration("init_stable_deg")
    use_texture_modality = LaunchConfiguration("use_texture_modality")
    divergence_check = LaunchConfiguration("divergence_check")
    divergence_rotation_deg = LaunchConfiguration("divergence_rotation_deg")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file", default_value=default_params,
            description="相机 / energy_init / 其他节点的参数文件"),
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
            description="region/depth 模型 .bin 目录"),
        DeclareLaunchArgument(
            "show_window", default_value="true",
            description="energy_init 是否弹调试窗口（false 时只发布话题）"),
        DeclareLaunchArgument(
            "show_debug_viewer", default_value="false",
            description="额外启动 image_view_node 看 /energy_init/debug_image"),
        DeclareLaunchArgument(
            "light_color", default_value="red",
            description="灯窗颜色 red | blue"),
        DeclareLaunchArgument(
            "force_branch", default_value="-1",
            description="仅调试：强制 4 分支 0..3（-1 关闭）"),
        DeclareLaunchArgument(
            "use_viewer", default_value="false",
            description="M3T 是否打开 OpenGL 窗口"),
        DeclareLaunchArgument(
            "init_stable_frames", default_value="5",
            description="M3T 初始位姿稳定帧数"),
        DeclareLaunchArgument(
            "init_stable_dt_mm", default_value="5.0"),
        DeclareLaunchArgument(
            "init_stable_deg", default_value="1.5"),
        DeclareLaunchArgument(
            "use_texture_modality", default_value="true",
            description="M3T 纹理模态（约束柱轴偏航，不能关）"),
        DeclareLaunchArgument(
            "divergence_check", default_value="false",
            description="第一版关闭，避免与 ICP 平移/倾斜误差互相打架"),
        DeclareLaunchArgument(
            "divergence_rotation_deg", default_value="45.0"),

        # 1. 相机（不要把 force_branch 传给相机节点）
        Node(
            package="learn_camera_d435",
            executable="d435_camera_node.py",
            name="d435_camera",
            parameters=[params_file],
            output="screen",
            on_exit=Shutdown(),
        ),
        # 2. 初始位姿：深度/ICP + 灯窗 4 分支
        Node(
            package="learn_camera_d435",
            executable="energy_init_node.py",
            name="energy_init",
            parameters=[params_file,
                        {"show_window": ParameterValue(
                            show_window, value_type=bool),
                         "light_color": ParameterValue(
                            light_color, value_type=str),
                         "force_branch": ParameterValue(
                            force_branch, value_type=int)}],
            output="screen",
            on_exit=Shutdown(),
        ),
        # 3. M3T：mesh 系初始位姿
        ExecuteProcess(
            cmd=[m3t_bin, "--ros-args",
                 "-p", ["body_yaml:=", body_yaml],
                 "-p", ["model_dir:=", model_dir],
                 "-p", ["init_pose_topic:=/energy_init/object_pose"],
                 "-p", ["init_is_mesh_frame:=true"],
                 "-p", ["mesh_yaw_offset_deg:=0.0"],
                 "-p", ["use_texture_modality:=", use_texture_modality],
                 "-p", ["init_stable_frames:=", init_stable_frames],
                 "-p", ["init_stable_dt_mm:=", init_stable_dt],
                 "-p", ["init_stable_deg:=", init_stable_deg],
                 "-p", ["divergence_check:=", divergence_check],
                 "-p", ["divergence_rotation_deg:=", divergence_rotation_deg],
                 "-p", ["use_viewer:=", use_viewer]],
            output="screen",
        ),
        # 4. 可选：无窗口模式下用 rqt_image_view 看调试图
        Node(
            package="learn_camera_d435",
            executable="image_view_node.py",
            name="energy_init_viewer",
            parameters=[params_file,
                        {"image_topic": "/energy_init/debug_image"}],
            output="screen",
            condition=IfCondition(show_debug_viewer),
        ),
    ])
