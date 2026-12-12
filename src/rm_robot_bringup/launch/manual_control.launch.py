#!/usr/bin/env python3
"""手动控制：Gazebo + 控制器 + 任务服务 + 图形面板（RViz 默认关）。

  ros2 launch rm_robot_bringup manual_control.launch.py
  # 无 Gazebo 界面：
  ros2 launch rm_robot_bringup manual_control.launch.py gz_args:='-r -s -v 4 <world>'

面板上只有两条命令：
  抓取目标    -> /grasp_target  服务，抓台面上的 str3d 目标并竖直抬起
  将目标插入  -> /insert_target 服务，把夹着的目标套到 part4 立柱上
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup_share = get_package_share_directory('rm_robot_bringup')
    gazebo_launch = os.path.join(bringup_share, 'launch', 'gazebo.launch.py')
    world_file = os.path.join(
        get_package_share_directory('rm_robot_description'),
        'worlds', 'rm_robot_world.sdf')

    gz_args = DeclareLaunchArgument(
        'gz_args',
        default_value=f'-r -v 4 {world_file}',
        description='传给 Gazebo Sim 的参数（加 -s 可 headless）')

    # Gazebo GUI 和 RViz 会各渲染一遍高精度机械臂模型，两个都开时 GUI 明显
    # 变卡。手动控制面板本身不依赖 RViz，默认关掉；需要看 TF/模型时传
    # rviz:=true。
    rviz_arg = DeclareLaunchArgument(
        'rviz', default_value='false',
        description='是否同时启动 RViz（默认关，减少渲染卡顿）')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={
            'gz_args': LaunchConfiguration('gz_args'),
            'rviz': LaunchConfiguration('rviz'),
        }.items(),
    )

    # 机械臂速度倍率：1.0 是调好的原始速度，0.5 减半，2.0 加倍。
    # 运行时也可以随时改（下一条轨迹生效）：ros2 param set /arm_task speed_scale 0.5
    speed_scale = DeclareLaunchArgument(
        'speed_scale', default_value='3.0',
        description='机械臂轨迹速度倍率（0.1~5.0，默认 3.0）')

    # 任务服务端：提供服务 + 执行动作序列（起得早于 Gazebo 也没关系，
    # 收到命令后会先等控制器就绪）
    task_server = Node(
        package='rm_robot_bringup',
        executable='arm_task.py',
        name='arm_task',
        output='screen',
        parameters=[{'speed_scale': ParameterValue(
            LaunchConfiguration('speed_scale'), value_type=float)}],
    )

    # 图形面板（需要有 DISPLAY）。GTK_PATH 的坑同 gazebo.launch.py 里的 RViz：
    # snap 版 VS Code 的终端会带一个指向 snap GTK 的 GTK_PATH，Qt 加载它就会
    # 因为 snap 的 libpthread 版本不匹配直接退出。
    gui = Node(
        package='rm_robot_bringup',
        executable='arm_gui.py',
        name='arm_gui',
        output='screen',
        additional_env={'GTK_PATH': ''},
    )

    return LaunchDescription([
        gz_args, speed_scale, rviz_arg, gazebo, task_server, gui])
