from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_path


def generate_launch_description():
    # 启动 Gazebo 服务端
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(get_package_share_path('gazebo_ros') / 'launch' / 'gzserver.launch.py')
        ),
    )

    # 启动 Gazebo 客户端（GUI）
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(get_package_share_path('gazebo_ros') / 'launch' / 'gzclient.launch.py')
        ),
    )

    # 5秒后生成能量核心模型
    urdf_path = str(get_package_share_path('tech_core_viewer') / 'urdf' / 'tech_core.urdf')
    spawn = TimerAction(
        period=5.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    'ros2', 'run', 'gazebo_ros', 'spawn_entity.py',
                    '-entity', 'tech_core',
                    '-file', urdf_path,
                    '-x', '0', '-y', '0', '-z', '0.05',
                    '-unpause',
                ],
                output='screen',
            ),
        ],
    )

    return LaunchDescription([
        gzserver,
        gzclient,
        spawn,
    ])
