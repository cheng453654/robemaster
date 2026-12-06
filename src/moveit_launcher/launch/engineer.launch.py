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

    # 是否需要 /my_control 任务服务端（grab_by_moveit control）。
    # 纯 MoveIt + RViz 手动规划时设为 false，避免多余节点。
    start_task_server_arg = DeclareLaunchArgument(
        'start_task_server',
        default_value='true',
        description='是否启动 grab_by_moveit 的 /my_control 动作服务端'
    )

    # 获取参数值
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config = PathJoinSubstitution([FindPackageShare("moveit_launcher"), "config", LaunchConfiguration("rviz_config")])
    use_virtual_serial = LaunchConfiguration('use_virtual_serial')
    start_legacy_client = LaunchConfiguration('start_legacy_client')
    start_task_server = LaunchConfiguration('start_task_server')
    
    serial_share = get_package_share_directory('engineer_serial_driver')
    serial_config_file_arg = DeclareLaunchArgument(
        'serial_config_file',
        default_value=os.path.join(serial_share, 'config', 'serial_driver.yaml'),
        description='串口驱动 YAML；虚拟串口请用 serial_driver_virtual.yaml'
    )
    serial_config_file = LaunchConfiguration('serial_config_file')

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
            os.path.join(serial_share, 'launch', 'serial_driver.launch.py')
        ),
        launch_arguments={'config_file': serial_config_file}.items(),
    )
    
    # 构建 MoveIt 配置
    moveit_config = MoveItConfigsBuilder(
        "description2_2",
        package_name="moveit_launcher"
    ).to_moveit_configs()

    # 固件有 joint2 + joint3 ∈ [-4.6, -pi/2] 的联合限位，URDF/SRDF 无法表达。
    # 在每个规划管线的适配器末尾追加自定义校验：规划完成后逐点检查，
    # 越界就把响应标成 FAILURE，RViz 的 Plan 会直接失败。
    for pipeline in ("ompl", "chomp", "pilz_industrial_motion_planner"):
        cfg = moveit_config.planning_pipelines.get(pipeline)
        if cfg is None:
            continue
        adapters = (cfg.get("request_adapters") or "").strip()
        if "moveit_joint_sum_adapter/JointSumAdapter" not in adapters:
            adapters = (adapters + " moveit_joint_sum_adapter/JointSumAdapter").strip()
            cfg["request_adapters"] = adapters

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
        arguments=["arm_controller", "--controller-manager", controller_manager,
                   "--controller-manager-timeout", "60",
                   "--service-call-timeout", "30"],
        output="screen",
    )

    # 启动夹爪控制器（GripperActionController, joint7）
    # 路线 1：joint7 位置 > 0.5 -> 串口 effort=1（夹住），否则 effort=0（松开）
    hand_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["hand_controller", "--controller-manager", controller_manager,
                   "--controller-manager-timeout", "60",
                   "--service-call-timeout", "30"],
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
            moveit_config.joint_limits,           # 以固件软限位覆盖 URDF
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
            moveit_config.joint_limits,
        ],
        # 从 snap 版 VS Code 终端启动时，GTK_PATH 指向 snap GTK，
        # RViz 加载主题会拖进 snap libpthread 直接崩溃；清空即可。
        additional_env={"GTK_PATH": ""},
    )

    # move_group 启动时会读取当前已加载的控制器列表；控制器 spawner 还没
    # 完成时启动会得到 0 个控制器（能规划不能执行）。等几秒再起。
    move_group_delayed = TimerAction(period=5.0, actions=[move_group_node])
    rviz_delayed = TimerAction(period=6.0, actions=[rviz_node])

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
        condition=IfCondition(start_task_server),
        # prefix="xterm -e gdb --args"
        )
    grab_client_node = Node(
        package="grab_by_moveit",
        executable="control_client",
        name="control_client",
        output="screen",
        condition=IfCondition(start_legacy_client),
    )

    # 从越界/任意状态低速回到标准初始位姿（绕过 MoveIt 的起点限位检查）
    recover_node = Node(
        package='rm_robot_bringup',
        executable='recover_to_home.py',
        name='recover_to_home',
        output='screen',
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
        serial_config_file_arg,
        start_legacy_client_arg,
        start_task_server_arg,
        virtual_serial_node,
        serial_,
        move_group_delayed,
        rviz_delayed,
        auto_control,
        grab_client_node,
        recover_node,
    ])