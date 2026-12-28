from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([
        ExecuteProcess(
            cmd=[
                'bash', '-c',
                'ros2 run gazebo_ros spawn_entity.py '
                '-entity tech_core '
                '-file $(ros2 pkg prefix tech_core_viewer)/share/tech_core_viewer/tech_core.urdf '
                '-x 1.0 -y 0.5 -z 0 '
                '-unpause'
            ],
            output='screen',
        ),
    ])
