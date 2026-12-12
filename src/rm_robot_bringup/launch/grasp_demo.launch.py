#!/usr/bin/env python3
"""启动 Gazebo + 控制器 + 固定位姿抓取节点。

headless 用法：
  ros2 launch rm_robot_bringup grasp_demo.launch.py gz_args:='-r -s -v 4 <world>'
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.actions import Node


def generate_launch_description():
    bringup_share = get_package_share_directory('rm_robot_bringup')
    gazebo_launch = os.path.join(bringup_share, 'launch', 'gazebo.launch.py')
    world_file = os.path.join(
        get_package_share_directory('rm_robot_description'), 'worlds', 'rm_robot_world.sdf')

    gz_args = DeclareLaunchArgument(
        'gz_args',
        default_value=f'-r -v 4 {world_file}',
        description='传给 Gazebo Sim 的参数（加 -s 可 headless）')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={'gz_args': LaunchConfiguration('gz_args')}.items(),
    )

    # Gazebo 模型位姿桥接现在在 gazebo.launch.py 里统一启动（抓取节点、
    # manual_control 的任务服务端都要用），这里不再重复建。

    skip_grip = DeclareLaunchArgument(
        'skip_grip', default_value='false',
        description='诊断用：true 时不闭合夹爪，空手做同样的抬升')

    speed_scale = DeclareLaunchArgument(
        'speed_scale', default_value='3.0',
        description='机械臂轨迹速度倍率（0.1~5.0，默认 3.0）')

    grasp_demo = Node(
        package='rm_robot_bringup',
        executable='grasp_demo.py',
        name='grasp_demo',
        output='screen',
        parameters=[
            {'debug_skip_grip': ParameterValue(
                LaunchConfiguration('skip_grip'), value_type=bool)},
            {'speed_scale': ParameterValue(
                LaunchConfiguration('speed_scale'), value_type=float)},
        ],
    )

    # 抓取节点跑完就结束整个 launch：Gazebo / 控制器不会自己退出，
    # 否则每次实验都要等到外层 timeout 才返回。
    shutdown_on_demo_exit = RegisterEventHandler(
        OnProcessExit(target_action=grasp_demo, on_exit=[EmitEvent(event=Shutdown())]))

    return LaunchDescription([
        gz_args,
        skip_grip,
        speed_scale,
        gazebo,
        grasp_demo,
        shutdown_on_demo_exit,
    ])
