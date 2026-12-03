#!/usr/bin/env python3
"""一键启动 Gazebo 仿真 + MoveIt move_group + RViz。

数据流：
  Gazebo (gz_ros2_control) -> arm_controller / gripper_controller
  MoveIt move_group        -> /move_action -> 上面两个控制器 -> Gazebo

用法：
  ros2 launch rm_robot_bringup gazebo_moveit.launch.py
  # 无 Gazebo 界面：
  ros2 launch rm_robot_bringup gazebo_moveit.launch.py \
    gz_args:='-r -s -v 4 /path/to/rm_robot_world.sdf'
  # 无 RViz：
  ros2 launch rm_robot_bringup gazebo_moveit.launch.py use_rviz:=false

注意：MoveIt 的 planning scene 默认不包含 world 里的台子/物体；
需要碰撞避让时在 RViz 的 Scene Geometry 里添加，或后续加场景同步节点。
"""

import copy
import os

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    bringup_share = get_package_share_directory('rm_robot_bringup')
    desc_share = get_package_share_directory('rm_robot_description')
    moveit_share = get_package_share_directory('moveit_configuration')

    world_file = os.path.join(desc_share, 'worlds', 'rm_robot_world.sdf')
    gazebo_launch = os.path.join(bringup_share, 'launch', 'gazebo.launch.py')
    rviz_config = os.path.join(moveit_share, 'config', 'moveit.rviz')

    gz_args = LaunchConfiguration('gz_args')
    use_rviz = LaunchConfiguration('use_rviz')
    moveit_use_sim_time = LaunchConfiguration('moveit_use_sim_time')

    declared = [
        DeclareLaunchArgument(
            'gz_args', default_value=f'-r -v 4 {world_file}',
            description='传给 Gazebo 的参数；加 -s 可 headless'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='是否启动 MoveIt RViz'),
        DeclareLaunchArgument(
            'moveit_use_sim_time', default_value='true',
            description='move_group/RViz 是否使用 /clock（Gazebo 仿真必须 true）'),
    ]

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={
            'rviz': 'false',          # 避免 Gazebo launch 里的普通 RViz
            'gz_args': gz_args,
        }.items(),
    )

    # ---------------- MoveIt ----------------
    moveit_config = MoveItConfigsBuilder(
        'my_robot', package_name='moveit_configuration').to_moveit_configs()
    moveit_dict = copy.deepcopy(moveit_config.to_dict())

    # Humble 的 moveit_configs_utils 可能丢掉 action_ns，这里按 YAML 补回
    ctrl_file = os.path.join(moveit_share, 'config', 'moveit_controllers.yaml')
    with open(ctrl_file, 'r') as f:
        ctrl_cfg = yaml.safe_load(f) or {}
    moveit_dict.update(
        {k: v for k, v in ctrl_cfg.items() if k.startswith('moveit_')})
    ctrl_mgr = moveit_dict.get('moveit_simple_controller_manager', {})
    for name in ctrl_mgr.get('controller_names', []):
        ctrl = ctrl_mgr.get(name)
        if isinstance(ctrl, dict):
            ctrl.setdefault('action_ns', 'follow_joint_trajectory')

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        name='move_group',
        output='screen',
        parameters=[
            moveit_dict,
            {
                'use_sim_time': ParameterValue(
                    moveit_use_sim_time, value_type=bool),
                'publish_robot_description_semantic': True,
                'allow_trajectory_execution': True,
                'capabilities': moveit_config.move_group_capabilities.get(
                    'capabilities', ''),
                'disable_capabilities': moveit_config.move_group_capabilities.get(
                    'disable_capabilities', ''),
                'publish_monitored_planning_scene': True,
                'publish_planning_scene': True,
                'publish_geometry_updates': True,
                'publish_state_updates': True,
                'publish_transforms_updates': True,
                'monitor_dynamics': False,
            },
        ],
        additional_env={'DISPLAY': os.environ.get('DISPLAY', '')},
    )

    # Gazebo 拉起控制器需要几秒，延后 move_group，避免启动时控制器列表为空
    move_group_delayed = TimerAction(period=5.0, actions=[move_group])

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        # MotionPlanning 插件需要 robot_description / semantic / kinematics
        # 才能生成可拖动的交互标记。只传 use_sim_time 时 RViz 会报
        # "No active joints or end effectors found for group 'arm'"，
        # 模型能显示但不能在 RViz 里拖动机器人。
        parameters=[moveit_dict, {'use_sim_time': ParameterValue(
            moveit_use_sim_time, value_type=bool)}],
        additional_env={'GTK_PATH': ''},
        condition=IfCondition(use_rviz),
    )
    rviz_delayed = TimerAction(period=6.0, actions=[rviz])

    return LaunchDescription(declared + [
        gazebo,
        move_group_delayed,
        rviz_delayed,
    ])
