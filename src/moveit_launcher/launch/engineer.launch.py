from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder
import os, time
from launch.actions import TimerAction

pkg_share = get_package_share_directory('grab_by_moveit')

def generate_launch_description():
    # 定义启动参数
    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='false',
        description='是否启用RViz显示'
    )

    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value='moveit.rviz',
        description='RViz配置文件名称'
    )

    use_virtual_serial_arg = DeclareLaunchArgument(
        'use_virtual_serial',
        default_value='true',
        description='是否启用虚拟串口'
    )

    # 旧的 control_client 会监听 /gimbal_state 的 mode 0->1 自动发 STEP0~4。
    # 新流程（GRASP/INSERT）不希望它抢动作，默认关掉；需要旧流程时传 true。
    start_legacy_client_arg = DeclareLaunchArgument(
        'start_legacy_client',
        default_value='false',
        description='是否启动旧的 control_client 自动 STEP 序列'
    )

    # 获取参数值
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config = PathJoinSubstitution([FindPackageShare("moveit_launcher"), "config", LaunchConfiguration("rviz_config")])
    use_virtual_serial = LaunchConfiguration('use_virtual_serial')
    start_legacy_client = LaunchConfiguration('start_legacy_client')
    
    serial_config = os.path.join(
        pkg_share,
        'config',
        'serial_driver.yaml'
    )
    # 启动串口模块
    virtual_serial_node = Node(
        package="engineer_serial_driver",
        executable="virtual_receiver",
        name="virtual_receiver",
        condition=IfCondition(use_virtual_serial),
        output="screen",
    )
    

    serial_ = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('engineer_serial_driver'),
                'launch',
                'serial_driver.launch.py'
            )
        )
    )
    
    # 构建 MoveIt 配置
    moveit_config = MoveItConfigsBuilder(
        "description2_2",
        package_name="moveit_launcher"
    ).to_moveit_configs()

    # 启动 robot_state_publisher - 这是必需的
    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[moveit_config.robot_description],
    )

    # 启动 ros2_control_node（硬件接口）
    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[moveit_config.robot_description, 
                    str(moveit_config.package_path / "config/ros2_controllers.yaml"),
                    ],
        output="screen",
    )

    # 启动控制器
    controller_manager = "/controller_manager"
    
    # 启动关节状态广播器
    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster",
                    "--controller-manager", controller_manager, 
                    "--controller-manager-timeout", "50", 
        ],
        output="screen",
    )

    # 启动机械臂控制器
    arm_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["arm_controller", "--controller-manager", controller_manager],
        output="screen",
    )

    # 启动夹爪控制器（GripperActionController, joint7）
    # 路线 1：joint7 位置 > 0.5 -> 串口 effort=1（夹住），否则 effort=0（松开）
    hand_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["hand_controller", "--controller-manager", controller_manager],
        output="screen",
    )

    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        namespace="/",
        output="screen",
        parameters=[moveit_config.robot_description,
            moveit_config.robot_description_semantic,   # ⚠ 关键参数
            moveit_config.robot_description_kinematics,
            moveit_config.trajectory_execution,   # 👈 关键
            moveit_config.planning_pipelines,     # 👈 推荐
            ],
    )

    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        condition=IfCondition(use_rviz),
        arguments=["-d", rviz_config],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
        ],
    )

    # 启动自动控制节点

    control_param_file = os.path.join(
        pkg_share,
        'config',
        'params.yaml'
    )
    auto_control = Node(
        package='grab_by_moveit',
        executable='control',   # 你的可执行文件名
        # name='control_server',
        output='screen',
        parameters=[control_param_file, 
                    moveit_config.robot_description,
                    moveit_config.robot_description_semantic,
                    moveit_config.robot_description_kinematics,],
        # prefix="xterm -e gdb --args"
        )
    grab_client_node = Node(
        package="grab_by_moveit",
        executable="control_client",
        name="control_client",
        output="screen",
        condition=IfCondition(start_legacy_client),
    )

    TimerAction(
        period=1.0,
        actions=[serial_]
    )


    return LaunchDescription([
        robot_state_publisher_node,
        ros2_control_node,
        joint_state_broadcaster_spawner,
        arm_controller_spawner,
        hand_controller_spawner,
        use_rviz_arg,
        rviz_config_arg,
        use_virtual_serial_arg,
        start_legacy_client_arg,
        virtual_serial_node,
        serial_,
        move_group_node,
        rviz_node,
        auto_control,
        grab_client_node,
    ])