#!/usr/bin/env python3
"""视觉位姿 -> MoveIt 规划目标。

启动内容：
  · move_group（使用 moveit_configuration 的模型/规划配置）
  · base_link -> camera_frame 的静态外参 TF
  · vision_to_moveit 桥接节点（视觉稳定后发布 /vision/target_pose，
    并可直接向 /move_action 发目标）
  · 可选：Gazebo bringup、MoveIt RViz

典型用法（真实相机 + Gazebo 机械臂）：
  ros2 launch rm_robot_bringup vision_moveit.launch.py \
    start_gazebo:=true moveit_use_sim_time:=true \
    camera_x:=0.6 camera_y:=0.0 camera_z:=0.9 \
    camera_roll:=0.0 camera_pitch:=0.5 camera_yaw:=0.0 \
    plan_only:=true

注意：camera_* 是 base_link -> camera_color_optical_frame 的外参，
默认全 0 只是占位，必须按你的实际安装/手眼标定填写。
"""

import copy
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    bringup_share = get_package_share_directory("rm_robot_bringup")
    moveit_share = get_package_share_directory("moveit_configuration")
    gazebo_launch = os.path.join(bringup_share, "launch", "gazebo.launch.py")
    rviz_config = os.path.join(moveit_share, "config", "moveit.rviz")

    # ---------------- launch 参数 ----------------
    pose_topic = LaunchConfiguration("pose_topic")
    status_topic = LaunchConfiguration("status_topic")
    status_prefix = LaunchConfiguration("status_prefix")
    base_frame = LaunchConfiguration("base_frame")
    target_topic = LaunchConfiguration("target_topic")
    target_link = LaunchConfiguration("target_link")
    group_name = LaunchConfiguration("group_name")
    camera_frame = LaunchConfiguration("camera_frame")
    camera_x = LaunchConfiguration("camera_x")
    camera_y = LaunchConfiguration("camera_y")
    camera_z = LaunchConfiguration("camera_z")
    camera_roll = LaunchConfiguration("camera_roll")
    camera_pitch = LaunchConfiguration("camera_pitch")
    camera_yaw = LaunchConfiguration("camera_yaw")
    send_moveit = LaunchConfiguration("send_moveit")
    plan_only = LaunchConfiguration("plan_only")
    orientation_mode = LaunchConfiguration("orientation_mode")
    target_mode = LaunchConfiguration("target_mode")
    tcp_offset = LaunchConfiguration("tcp_offset")
    offset_xyz = LaunchConfiguration("offset_xyz")
    offset_rpy = LaunchConfiguration("offset_rpy")
    offset_frame = LaunchConfiguration("offset_frame")
    azimuth_deg = LaunchConfiguration("azimuth_deg")
    stable_samples = LaunchConfiguration("stable_samples")
    stable_pos_tol = LaunchConfiguration("stable_pos_tol")
    stable_rot_tol_deg = LaunchConfiguration("stable_rot_tol_deg")
    max_velocity_scaling = LaunchConfiguration("max_velocity_scaling")
    max_acceleration_scaling = LaunchConfiguration("max_acceleration_scaling")
    allowed_planning_time = LaunchConfiguration("allowed_planning_time")
    use_rviz = LaunchConfiguration("use_rviz")
    start_gazebo = LaunchConfiguration("start_gazebo")
    publish_camera_tf = LaunchConfiguration("publish_camera_tf")
    moveit_use_sim_time = LaunchConfiguration("moveit_use_sim_time")
    bridge_use_sim_time = LaunchConfiguration("bridge_use_sim_time")
    allow_trajectory_execution = LaunchConfiguration(
        "allow_trajectory_execution")

    declared = [
        DeclareLaunchArgument(
            "pose_topic", default_value="/foundationpose/object_pose",
            description="视觉位姿话题（PoseStamped）"),
        DeclareLaunchArgument(
            "status_topic", default_value="/foundationpose/status",
            description="视觉状态话题（std_msgs/String），空字符串表示不检查"),
        DeclareLaunchArgument(
            "status_prefix", default_value="locked",
            description="允许的状态前缀，逗号分隔；如 initializing,tracking"),
        DeclareLaunchArgument(
            "base_frame", default_value="base_link",
            description="MoveIt 规划使用的机器人基座坐标系"),
        DeclareLaunchArgument(
            "target_topic", default_value="/vision/target_pose",
            description="稳定目标位姿输出话题（base_frame 下）"),
        DeclareLaunchArgument(
            "target_link", default_value="gripper_plate",
            description="MoveIt 规划的目标 link（arm 组末端）"),
        DeclareLaunchArgument(
            "group_name", default_value="arm",
            description="MoveIt planning group"),
        DeclareLaunchArgument(
            "camera_frame", default_value="camera_color_optical_frame",
            description="视觉位姿的坐标系"),
        DeclareLaunchArgument("camera_x", default_value="0.0"),
        DeclareLaunchArgument("camera_y", default_value="0.0"),
        DeclareLaunchArgument("camera_z", default_value="0.0"),
        DeclareLaunchArgument("camera_roll", default_value="0.0"),
        DeclareLaunchArgument("camera_pitch", default_value="0.0"),
        DeclareLaunchArgument("camera_yaw", default_value="0.0"),
        DeclareLaunchArgument(
            "send_moveit", default_value="true",
            description="是否直接向 MoveIt /move_action 发目标"),
        DeclareLaunchArgument(
            "plan_only", default_value="true",
            description="true=只规划；false=规划并执行"),
        DeclareLaunchArgument(
            "orientation_mode", default_value="object",
            description="object / tool_down / tool_horizontal / fixed"),
        DeclareLaunchArgument(
            "target_mode", default_value="object",
            description="object=目标 link 到物体位姿；tcp=该位姿是 TCP，需退回 tcp_offset"),
        DeclareLaunchArgument(
            "tcp_offset", default_value="0.105",
            description="TCP 到 gripper_plate 的距离（米）"),
        DeclareLaunchArgument(
            "offset_xyz", default_value="[0.0, 0.0, 0.0]",
            description="目标位置附加偏移（米）"),
        DeclareLaunchArgument(
            "offset_rpy", default_value="[0.0, 0.0, 0.0]",
            description="目标姿态附加旋转（弧度）"),
        DeclareLaunchArgument(
            "offset_frame", default_value="base",
            description="offset_xyz 的参考系：base 或 object"),
        DeclareLaunchArgument(
            "azimuth_deg", default_value="-60.0",
            description="tool_horizontal 模式的水平方位角"),
        DeclareLaunchArgument(
            "stable_samples", default_value="10",
            description="判稳所需的样本数"),
        DeclareLaunchArgument(
            "stable_pos_tol", default_value="0.003",
            description="判稳平移容差（米）"),
        DeclareLaunchArgument(
            "stable_rot_tol_deg", default_value="1.5",
            description="判稳旋转容差（度）"),
        DeclareLaunchArgument(
            "max_velocity_scaling", default_value="0.3"),
        DeclareLaunchArgument(
            "max_acceleration_scaling", default_value="0.3"),
        DeclareLaunchArgument(
            "allowed_planning_time", default_value="5.0"),
        DeclareLaunchArgument("use_rviz", default_value="false"),
        DeclareLaunchArgument(
            "publish_camera_tf", default_value="true",
            description="是否发布 base_link -> camera_frame 的静态外参；"
                        "相机装在末端/已有手眼 TF 时设 false"),
        DeclareLaunchArgument(
            "allow_trajectory_execution", default_value="true",
            description="是否允许 MoveIt 把规划结果发给控制器执行"),
        DeclareLaunchArgument(
            "start_gazebo", default_value="false",
            description="是否同时启动 bringup 的 Gazebo（实机部署保持 false）"),
        DeclareLaunchArgument(
            "moveit_use_sim_time", default_value="false",
            description="move_group 是否用 /clock（Gazebo 仿真时设 true）"),
        DeclareLaunchArgument(
            "bridge_use_sim_time", default_value="false",
            description="桥接节点是否用 /clock；真实相机一般设 false"),
    ]

    # ---------------- MoveIt move_group ----------------
    moveit_config = MoveItConfigsBuilder(
        "my_robot", package_name="moveit_configuration").to_moveit_configs()
    moveit_dict = copy.deepcopy(moveit_config.to_dict())

    # moveit_configs_utils 在 Humble 里解析 moveit_controllers.yaml 时会丢掉
    # action_ns，导致 move_group 报 “No action namespace specified” 并拿到
    # 0 个控制器（能规划、不能执行）。这里直接按 YAML 原样合并回去。
    controllers_file = os.path.join(
        moveit_share, "config", "moveit_controllers.yaml")
    with open(controllers_file, "r") as f:
        controllers_cfg = yaml.safe_load(f) or {}
    moveit_dict.update(
        {k: v for k, v in controllers_cfg.items() if k.startswith("moveit_")})
    # 兼容安装目录里旧版 moveit_controllers.yaml（可能没写 action_ns）
    ctrl_mgr = moveit_dict.get("moveit_simple_controller_manager", {})
    for ctrl_name in ctrl_mgr.get("controller_names", []):
        ctrl = ctrl_mgr.get(ctrl_name)
        if isinstance(ctrl, dict):
            ctrl.setdefault("action_ns", "follow_joint_trajectory")

    move_group_params = [
        moveit_dict,
        {
            "use_sim_time": ParameterValue(
                moveit_use_sim_time, value_type=bool),
            "publish_robot_description_semantic": True,
            "allow_trajectory_execution": ParameterValue(
                allow_trajectory_execution, value_type=bool),
            "capabilities": ParameterValue(
                LaunchConfiguration("capabilities"), value_type=str),
            "disable_capabilities": ParameterValue(
                LaunchConfiguration("disable_capabilities"), value_type=str),
            "publish_planning_scene": True,
            "publish_geometry_updates": True,
            "publish_state_updates": True,
            "publish_transforms_updates": True,
            "monitor_dynamics": False,
        },
    ]
    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=move_group_params,
        additional_env={"DISPLAY": os.environ.get("DISPLAY", "")},
    )

    # move_group 的能力列表来自 moveit 配置
    capabilities = moveit_config.move_group_capabilities.get(
        "capabilities", "")
    disable_capabilities = moveit_config.move_group_capabilities.get(
        "disable_capabilities", "")
    declared += [
        DeclareLaunchArgument("capabilities", default_value=capabilities),
        DeclareLaunchArgument(
            "disable_capabilities", default_value=disable_capabilities),
    ]

    # ---------------- 相机外参静态 TF ----------------
    static_camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="camera_extrinsic_tf",
        output="screen",
        arguments=[
            "--x", camera_x, "--y", camera_y, "--z", camera_z,
            "--roll", camera_roll, "--pitch", camera_pitch,
            "--yaw", camera_yaw,
            "--frame-id", base_frame,
            "--child-frame-id", camera_frame,
        ],
        condition=IfCondition(publish_camera_tf),
    )

    # ---------------- 视觉 -> MoveIt 桥接 ----------------
    bridge = Node(
        package="rm_robot_bringup",
        executable="vision_to_moveit.py",
        name="vision_to_moveit",
        output="screen",
        parameters=[{
            "use_sim_time": ParameterValue(
                bridge_use_sim_time, value_type=bool),
            "pose_topic": ParameterValue(pose_topic, value_type=str),
            "status_topic": ParameterValue(status_topic, value_type=str),
            "status_prefix": ParameterValue(status_prefix, value_type=str),
            "base_frame": ParameterValue(base_frame, value_type=str),
            "target_topic": ParameterValue(target_topic, value_type=str),
            "target_link": ParameterValue(target_link, value_type=str),
            "group_name": ParameterValue(group_name, value_type=str),
            "send_moveit": ParameterValue(send_moveit, value_type=bool),
            "plan_only": ParameterValue(plan_only, value_type=bool),
            "orientation_mode": ParameterValue(
                orientation_mode, value_type=str),
            "target_mode": ParameterValue(target_mode, value_type=str),
            "tcp_offset": ParameterValue(tcp_offset, value_type=float),
            "offset_xyz": ParameterValue(offset_xyz, value_type=str),
            "offset_rpy": ParameterValue(offset_rpy, value_type=str),
            "offset_frame": ParameterValue(offset_frame, value_type=str),
            "azimuth_deg": ParameterValue(azimuth_deg, value_type=float),
            "stable_samples": ParameterValue(stable_samples, value_type=int),
            "stable_pos_tol": ParameterValue(stable_pos_tol, value_type=float),
            "stable_rot_tol_deg": ParameterValue(
                stable_rot_tol_deg, value_type=float),
            "max_velocity_scaling": ParameterValue(
                max_velocity_scaling, value_type=float),
            "max_acceleration_scaling": ParameterValue(
                max_acceleration_scaling, value_type=float),
            "allowed_planning_time": ParameterValue(
                allowed_planning_time, value_type=float),
        }],
    )

    # offset_xyz / offset_rpy 以字符串传入，由节点统一解析
    # （兼容 "1,2,3" 和 "[1,2,3]" 两种写法）。

    # ---------------- 可选 Gazebo / RViz ----------------
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={"rviz": "false"}.items(),
        condition=IfCondition(start_gazebo),
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_config],
        # 同 gazebo_moveit：MotionPlanning 插件需要 kinematics/semantic，
        # 否则能显示模型但交互标记不可拖动。
        parameters=[moveit_dict, {"use_sim_time": ParameterValue(
            moveit_use_sim_time, value_type=bool)}],
        additional_env={"GTK_PATH": ""},
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription(
        declared + [move_group, static_camera_tf, bridge, gazebo, rviz])
