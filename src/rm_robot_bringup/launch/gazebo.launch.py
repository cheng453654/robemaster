#!/usr/bin/env python3
"""在 Gazebo Sim (Fortress) 中启动 rm_robot 并加载 ros2_control 控制器。"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('rm_robot_description')
    xacro_file = os.path.join(pkg_share, 'urdf', 'my_robot.urdf.xacro')
    world_file = os.path.join(pkg_share, 'worlds', 'rm_robot_world.sdf')
    gz_sim_launch = os.path.join(
        get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')

    # gazebo 里的 <include><uri>model://rm_robot_description/...</uri> 和
    # 模型内部的 mesh uri 都要在资源路径里找。把本包的 share 父目录加进去，
    # 否则世界文件里的台子/物体全部报 "Unable to find uri"。
    share_root = os.path.dirname(pkg_share)

    def resource_path_for(var):
        existing = os.environ.get(var, '')
        return share_root + (os.pathsep + existing if existing else '')

    set_gz_resource_path = SetEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', resource_path_for('GZ_SIM_RESOURCE_PATH'))
    set_ign_resource_path = SetEnvironmentVariable(
        'IGN_GAZEBO_RESOURCE_PATH', resource_path_for('IGN_GAZEBO_RESOURCE_PATH'))

    robot_description = ParameterValue(
        Command(['xacro ', xacro_file, ' use_gazebo:=true']), value_type=str)

    # 启动 Gazebo Sim；headless 可传 gz_args:='-r -s -v 4 <world>'
    gz_args = DeclareLaunchArgument(
        'gz_args',
        default_value=f'-r -v 4 {world_file}',
        description='传给 Gazebo Sim 的参数（-r 运行，-s 仅服务端）')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_sim_launch),
        launch_arguments={'gz_args': LaunchConfiguration('gz_args')}.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='rm_robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    # 把 /robot_description 中的模型生成（spawn）到 Gazebo
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_rm_robot',
        output='screen',
        arguments=[
            '-world', 'rm_robot_world',
            '-topic', 'robot_description',
            '-name', 'rm_robot',
        ],
    )

    # Gazebo 时钟 -> ROS 2，供 use_sim_time 使用
    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        output='screen',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
    )

    # Gazebo 模型位姿 -> ROS。抓取/插入节点要读 str3d 目标的世界位姿来
    # 判定"是否真的拿起来了 / 是否落在立柱上"，闭环抬升也会用它做横向跟随。
    # 注意：桥接话题名里的 world 名必须和 world 文件名一致。
    pose_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='pose_info_bridge',
        output='screen',
        arguments=[
            '/world/rm_robot_world/pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
    )

    # 定时把 part4 工装相对机械臂的位姿发出来（/fixture_pose、
    # /fixture_pin_top），插入规划直接订阅它，工装挪位置了也不用改参数。
    fixture_pose = Node(
        package='rm_robot_bringup',
        executable='fixture_pose.py',
        name='fixture_pose',
        output='screen',
    )

    # 磁铁吸力：目标内腔顶部的磁铁 ↔ 插销顶面的磁铁，默认 10 N。
    # 通过 Gazebo 的 ApplyLinkWrench 持续外力实现，目标套到位后即使
    # 插销朝下也能把目标按住。
    magnet = Node(
        package='rm_robot_bringup',
        executable='magnet.py',
        name='magnet',
        output='screen',
    )

    def spawner(controller):
        return Node(
            package='controller_manager',
            executable='spawner',
            name=f'spawner_{controller}',
            output='screen',
            # GUI 模式下 controller_manager 被 Gazebo 启动/加载拖慢，
            # spawner 默认 10 s 的服务调用超时不够；放宽到 30 s。
            arguments=[
                controller, '--controller-manager', '/controller_manager',
                '--controller-manager-timeout', '60.0',
                '--service-call-timeout', '30.0',
            ],
        )

    load_jsb = spawner('joint_state_broadcaster')
    load_arm = spawner('arm_controller')
    load_gripper = spawner('gripper_controller')

    # 模型生成完成后再启动控制器（此时 controller_manager 已就绪）
    after_spawn = RegisterEventHandler(
        OnProcessExit(target_action=spawn_entity, on_exit=[load_jsb]))
    after_jsb = RegisterEventHandler(
        OnProcessExit(target_action=load_jsb, on_exit=[load_arm]))
    # arm_controller 和 gripper_controller 不能同时拉：GUI 模式下 Gazebo/
    # controller_manager 启动慢，两个 spawner 同时调 list_controllers 时
    # 后一个会 10 s 超时，三次后直接退出。等 arm 加载完再拉 gripper。
    after_arm = RegisterEventHandler(
        OnProcessExit(target_action=load_arm, on_exit=[load_gripper]))

    # RViz：默认打开，机器人模型从 /robot_description 话题读，TF 由
    # robot_state_publisher 发布。use_sim_time 必须开，否则 RViz 用系统
    # 时间查 TF，而 TF 时间戳来自 /clock，会一直报外插失败。
    rviz_config = os.path.join(pkg_share, 'rviz', 'urdf_config.rviz')
    rviz_arg = DeclareLaunchArgument(
        'rviz', default_value='true', description='是否同时打开 RViz')
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        # 从 VS Code（snap 版）的集成终端启动时，环境里的 GTK_PATH 指向
        # snap 的 GTK，Qt 一加载主题就会拖进 snap 的 libpthread，报
        # "__libc_pthread_init: undefined symbol" 直接退出。清空它即可。
        additional_env={'GTK_PATH': ''},
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription([
        gz_args,
        rviz_arg,
        set_gz_resource_path,
        set_ign_resource_path,
        gz_sim,
        robot_state_publisher,
        clock_bridge,
        pose_bridge,
        fixture_pose,
        magnet,
        spawn_entity,
        after_spawn,
        after_jsb,
        after_arm,
        rviz,
    ])
