#!/usr/bin/env python3
"""实机 MoveIt 手动规划控制：RViz 拖拽末端 -> Plan & Execute -> 串口驱动。

启动内容：
  · robot_state_publisher
  · ros2_control_node（hardware_interface_arm）
  · joint_state_broadcaster / arm_controller / hand_controller
  · engineer_serial_driver（默认 /tmp/ttyUSB0，可在其 config 中改）
  · move_group（description2_2 + arm/hand）
  · MoveIt RViz（默认打开）

不启动 grab_by_moveit 的 /my_control，也不启动视觉节点；只做 MoveIt
规划和执行，执行链路和以前一样：
  MoveIt -> arm_controller -> hardware_interface_arm -> serial_driver -> 实机

用法：
  # 实机
  ros2 launch moveit_launcher real_moveit_control.launch.py

  # 没有实机、用虚拟串口先验证
  ros2 launch moveit_launcher real_moveit_control.launch.py \
    use_virtual_serial:=true

  # 不打开 RViz
  ros2 launch moveit_launcher real_moveit_control.launch.py use_rviz:=false
"""

import os

import yaml

from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
    RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    moveit_share = get_package_share_directory('moveit_launcher')
    engineer_launch = os.path.join(
        moveit_share, 'launch', 'engineer.launch.py')

    declared = [
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='是否打开 MoveIt RViz'),
        DeclareLaunchArgument(
            'rviz_config', default_value='moveit.rviz',
            description='moveit_launcher/config 下的 RViz 配置'),
        DeclareLaunchArgument(
            'use_virtual_serial', default_value='false',
            description='true=用虚拟串口回环；实机设为 false'),
    ]

    def launch_setup(context, *args, **kwargs):
        virtual = LaunchConfiguration('use_virtual_serial').perform(
            context).strip().lower() in ('1', 'true', 'yes', 'on')
        use_rviz = LaunchConfiguration('use_rviz').perform(
            context).strip().lower() in ('1', 'true', 'yes', 'on')
        rviz_name = LaunchConfiguration('rviz_config').perform(context)
        rviz_path = os.path.join(moveit_share, 'config', rviz_name)

        serial_share = get_package_share_directory('engineer_serial_driver')
        serial_config = os.path.join(
            serial_share, 'config',
            'serial_driver_virtual.yaml' if virtual else 'serial_driver.yaml')

        # serial_guard 是普通 Python 节点，不能用 launch 的 parameters 给
        # 它拉起的独立 RViz 传参；先生成一个 RViz 参数文件，否则
        # MotionPlanning 会报 "No planning scene loaded"。
        mc = MoveItConfigsBuilder(
            'description2_2', package_name='moveit_launcher').to_moveit_configs()
        rviz_params = {}
        for part in (
                mc.robot_description,
                mc.robot_description_semantic,
                mc.robot_description_kinematics,
                mc.joint_limits):
            rviz_params.update(part)
        rviz_params['use_sim_time'] = False
        rviz_params_file = '/tmp/rviz_moveit_params.yaml'
        # ros2 的 --params-file 需要 /**/ros__parameters 层级，
        # 不能直接把参数平铺在顶层。
        with open(rviz_params_file, 'w') as f:
            yaml.safe_dump(
                {'/**': {'ros__parameters': rviz_params}},
                f, allow_unicode=True)

        # RViz 不直接由 engineer.launch.py 启动，而是交给 serial_guard：
        # 串口正常才启动；运行中串口异常时先等待恢复，超时才退出并触发
        # 整个 launch Shutdown。
        engineer = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(engineer_launch),
            launch_arguments={
                'use_rviz': 'false',
                'rviz_config': LaunchConfiguration('rviz_config'),
                'use_virtual_serial': LaunchConfiguration('use_virtual_serial'),
                'serial_config_file': serial_config,
                # 纯手动规划不需要 /my_control 和旧自动序列
                'start_task_server': 'false',
                'start_legacy_client': 'false',
            }.items(),
        )

        guard = Node(
            package='rm_robot_bringup',
            executable='serial_guard.py',
            name='serial_guard',
            output='screen',
            parameters=[{
                'use_rviz': use_rviz,
                'rviz_config': rviz_path,
                'rviz_params_file': rviz_params_file,
                # 虚拟串口默认没有 100 Hz 上行帧，测试时不强制健康检查
                'require_serial_ok': not virtual,
                'startup_timeout': 30.0,
                # 运行中串口异常时，先保持整套栈和 RViz 运行，
                # 给串口 30s 恢复时间；超过后才退出。
                'recovery_timeout': 30.0,
            }],
        )
        shutdown_on_guard_exit = RegisterEventHandler(
            OnProcessExit(target_action=guard, on_exit=[EmitEvent(event=Shutdown())]))

        return [engineer, guard, shutdown_on_guard_exit]

    return LaunchDescription(declared + [OpaqueFunction(function=launch_setup)])
