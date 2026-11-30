from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.actions import Node
from launch_ros.descriptions import ComposableNode
from ament_index_python.packages import get_package_share_directory
import os

use_container = False

def generate_launch_description():
    

    config_file = DeclareLaunchArgument(
        'config_file',
        default_value=os.path.join(
            get_package_share_directory('engineer_serial_driver'),
            'config',
            'serial_driver.yaml'
        ),
        description='serial config yaml'
    )

    config = LaunchConfiguration('config_file')

    if use_container:
        container = ComposableNodeContainer(
            name='serial_container',
            namespace='',
            package='rclcpp_components',
            executable='component_container_mt',
            composable_node_descriptions=[
                ComposableNode(
                    package='engineer_serial_driver',
                    plugin='engineer_serial_driver::RMSerialDriver',
                    name='engineer_serial_driver',
                    parameters=[config]
                )
            ],
            output='screen',
        )

        return LaunchDescription([config_file, container])

    else:
        # 直接启动 RMSerialDriver 节点，不使用 ComposableNode
        serial_node = Node(
            package='engineer_serial_driver',
            executable='serial_driver',  # 这里是你的可执行文件名字
            name='engineer_serial_driver',
            output='screen',
            parameters=[config]
        )

        return LaunchDescription([config_file, serial_node])