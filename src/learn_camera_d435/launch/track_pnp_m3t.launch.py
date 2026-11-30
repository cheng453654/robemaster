#!/usr/bin/env python3
"""一键启动：D435i 相机 + YOLO-Pose/PnP + M3T 跟踪。

三个进程按依赖自动就绪：
  相机发布图像 → PnP 检测 pillar 并发布初始位姿 → M3T 收到后开始跟踪

用法：
  ros2 launch learn_camera_d435 track_pnp_m3t.launch.py
  ros2 launch learn_camera_d435 track_pnp_m3t.launch.py mesh_yaw_offset_deg:=90
  ros2 launch learn_camera_d435 track_pnp_m3t.launch.py use_viewer:=false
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
    yaw = LaunchConfiguration("mesh_yaw_offset_deg")
    use_viewer = LaunchConfiguration("use_viewer")
    show_pnp_debug = LaunchConfiguration("show_pnp_debug")
    depth_n_points_max = LaunchConfiguration("depth_n_points_max")
    depth_stride_length = LaunchConfiguration("depth_stride_length")
    depth_dist = LaunchConfiguration("depth_considered_distances")
    depth_sd = LaunchConfiguration("depth_standard_deviations")
    init_stable_frames = LaunchConfiguration("init_stable_frames")
    init_stable_dt = LaunchConfiguration("init_stable_dt_mm")
    init_stable_deg = LaunchConfiguration("init_stable_deg")
    use_texture_modality = LaunchConfiguration("use_texture_modality")
    texture_orb_features = LaunchConfiguration("texture_orb_features")
    divergence_check = LaunchConfiguration("divergence_check")
    divergence_translation_mm = LaunchConfiguration("divergence_translation_mm")
    divergence_rotation_deg = LaunchConfiguration("divergence_rotation_deg")
    divergence_frames = LaunchConfiguration("divergence_frames")
    divergence_cooldown_s = LaunchConfiguration("divergence_cooldown_s")

    return LaunchDescription([
        DeclareLaunchArgument(
            "params_file", default_value=default_params,
            description="相机和 PnP 节点的参数文件"),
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
            description="region/depth 模型 .bin 目录（首次自动生成）"),
        DeclareLaunchArgument(
            "mesh_yaw_offset_deg", default_value="0.0",
            description="物体系 -> mesh 系绕 Z 的旋转（0/90/180/270）"),
        DeclareLaunchArgument(
            "use_viewer", default_value="true",
            description="M3T 是否打开 OpenGL 窗口"),
        DeclareLaunchArgument(
            "show_pnp_debug", default_value="false",
            description="是否额外打开 PnP 调试图窗口"),
        DeclareLaunchArgument(
            "depth_n_points_max", default_value="2000",
            description="深度模态最多采样点数"),
        DeclareLaunchArgument(
            "depth_stride_length", default_value="0.002",
            description="深度采样点间距（米）"),
        DeclareLaunchArgument(
            "depth_considered_distances", default_value="[0.02,0.01,0.005]",
            description="各迭代的深度对应搜索距离（米）"),
        DeclareLaunchArgument(
            "depth_standard_deviations", default_value="[0.015,0.008,0.004]",
            description="各迭代的深度残差标准差（米）"),
        DeclareLaunchArgument(
            "init_stable_frames", default_value="10",
            description="初始位姿连续稳定多少帧后才开始跟踪（<=1 关闭）"),
        DeclareLaunchArgument(
            "init_stable_dt_mm", default_value="5.0",
            description="初始位姿稳定判定的平移阈值（毫米）"),
        DeclareLaunchArgument(
            "init_stable_deg", default_value="1.5",
            description="初始位姿稳定判定的旋转阈值（度）"),
        DeclareLaunchArgument(
            "use_texture_modality", default_value="true",
            description="启用 M3T 纹理模态（ORB 特征，约束柱轴偏航）"),
        DeclareLaunchArgument(
            "texture_orb_features", default_value="500",
            description="纹理模态 ORB 特征数"),
        DeclareLaunchArgument(
            "divergence_check", default_value="true",
            description="跟踪中持续比对 PnP，偏差大时用 PnP 位姿重初始化"),
        DeclareLaunchArgument(
            "divergence_translation_mm", default_value="50.0",
            description="判定 M3T 与 PnP 平移相差过大的阈值（毫米）"),
        DeclareLaunchArgument(
            "divergence_rotation_deg", default_value="20.0",
            description="判定 M3T 与 PnP 旋转相差过大的阈值（度）"),
        DeclareLaunchArgument(
            "divergence_frames", default_value="5",
            description="连续多少帧偏差大才重初始化"),
        DeclareLaunchArgument(
            "divergence_cooldown_s", default_value="2.0",
            description="两次重初始化的最小间隔（秒）"),

        DeclareLaunchArgument(
            "force_branch", default_value="-1",
            description="强制 4 选 1 的分支 0..3（-1 关闭）；1 为本机标定值"),
        # 1. 相机
        Node(
            package="learn_camera_d435",
            executable="d435_camera_node.py",
            name="d435_camera",
            parameters=[params_file,
                        {"force_branch": ParameterValue(
                            LaunchConfiguration("force_branch"),
                            value_type=int)}],
            output="screen",
            on_exit=Shutdown(),
        ),
        # 2. YOLO-Pose + PnP，提供初始位姿
        # mesh_yaw_offset_deg 同时用于：
        #   PnP 的灯窗分支校正（贴图坐标 -> 物体系）
        #   M3T 的物体系 -> mesh 系转换
        # 两者是同一个物理偏置，所以共用一个参数
        Node(
            package="learn_camera_d435",
            executable="pose_pnp_node.py",
            name="pose_pnp",
            parameters=[params_file,
                        {"force_branch": ParameterValue(
                            LaunchConfiguration("force_branch"),
                            value_type=int)}],
            output="screen",
            on_exit=Shutdown(),
        ),
        # 3. M3T 跟踪（等图像和初始位姿就绪后自动开始）
        ExecuteProcess(
            cmd=[m3t_bin, "--ros-args",
                 "-p", ["body_yaml:=", body_yaml],
                 "-p", ["model_dir:=", model_dir],
                 "-p", ["mesh_yaw_offset_deg:=", yaw],
                 "-p", ["use_viewer:=", use_viewer],
                 "-p", ["depth_n_points_max:=", depth_n_points_max],
                 "-p", ["depth_stride_length:=", depth_stride_length],
                 "-p", ["depth_considered_distances:=", depth_dist],
                 "-p", ["depth_standard_deviations:=", depth_sd],
                 "-p", ["init_stable_frames:=", init_stable_frames],
                 "-p", ["init_stable_dt_mm:=", init_stable_dt],
                 "-p", ["init_stable_deg:=", init_stable_deg],
                 "-p", ["use_texture_modality:=", use_texture_modality],
                 "-p", ["texture_orb_features:=", texture_orb_features],
                 "-p", ["divergence_check:=", divergence_check],
                 "-p", ["divergence_translation_mm:=", divergence_translation_mm],
                 "-p", ["divergence_rotation_deg:=", divergence_rotation_deg],
                 "-p", ["divergence_frames:=", divergence_frames],
                 "-p", ["divergence_cooldown_s:=", divergence_cooldown_s]],
            output="screen",
        ),
        # 4. 可选：PnP 调试图窗口
        Node(
            package="learn_camera_d435",
            executable="image_view_node.py",
            name="pnp_viewer",
            parameters=[params_file, {"image_topic": "/pnp/debug_image"}],
            output="screen",
            condition=IfCondition(show_pnp_debug),
        ),
    ])
