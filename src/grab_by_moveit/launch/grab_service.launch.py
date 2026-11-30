from launch import LaunchDescription
from launch_ros.actions import Node
import os
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    pkg_share = get_package_share_directory('grab_by_moveit')

    param_file = os.path.join(
        pkg_share,
        'config',
        'params.yaml'
    )
    # srdf_file = os.path.join(get_package_share_directory('description2_2'),
    #     'config',
    #     'description2_2.srdf')

    return LaunchDescription([
        Node(
            package='grab_by_moveit',
            executable='control',   # 你的可执行文件名
            # name='control_server',
            output='screen',
            parameters=[param_file],
            # prefix="xterm -e gdb --args"
        )
    ])