#!/usr/bin/env python3
"""MuJoCo 仿真 + ros2_control + MoveIt move_group + RViz。

数据流：
  MoveIt move_group -> /move_action -> arm_controller (JTC)
  gripper           -> /gripper_controller/follow_joint_trajectory
  JTC               -> FollowJointTrajectory -> mujoco_ros2_control
  mujoco_ros2_control -> MuJoCo 物理步进 -> /joint_states

用法：
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
  # headless（不开 MuJoCo 窗口，适合无显示器/CI）
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py headless:=true
  # 不开 RViz
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py use_rviz:=false
"""

import copy
import math
import os
import shutil

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, RegisterEventHandler, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue

from moveit_configs_utils import MoveItConfigsBuilder


# 目标杯底部到中心的距离（杯高的一半）。台面高度按它反推，
# 保证台面上表面始终贴着目标底部。
OBJECT_HALF_HEIGHT = 0.075
# 定位销（视觉/碰撞）相对台面上表面的高度，沿用原 MJCF 的 0.128/0.125。
TABLE_PIN_VIS_OFFSET = 0.053
TABLE_PIN_COL_OFFSET = 0.050


def _rpy_to_quat(roll, pitch, yaw):
    """URDF 约定 R = Rz(yaw) * Ry(pitch) * Rx(roll)，返回 MuJoCo 的 w x y z。"""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def _rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _load_object_pose():
    """读取目标杯初始位姿，优先级：

      1. OBJECT_POSE_FILE 指定的 YAML；
      2. 任一 OBJECT_* 环境变量；
      3. ~/learn_ws/object_pose.yaml（默认方便编辑的文件）；
      4. 内置默认值：台面中心 (0, -0.45, 0.225)，杯口朝下（roll=180°）。

    YAML 字段（角度单位 deg）：
      x, y, z, roll_deg, pitch_deg, yaw_deg
    也接受 pos: [x, y, z] 和 rpy_deg: [roll, pitch, yaw]。
    """
    env_keys = ('OBJECT_X', 'OBJECT_Y', 'OBJECT_Z',
                'OBJECT_ROLL_DEG', 'OBJECT_PITCH_DEG', 'OBJECT_YAW_DEG')
    file_path = os.environ.get('OBJECT_POSE_FILE', '')
    if not file_path and not any(k in os.environ for k in env_keys):
        default_file = os.path.expanduser('~/learn_ws/object_pose.yaml')
        if os.path.isfile(default_file):
            file_path = default_file
    if file_path:
        if not os.path.isfile(file_path):
            raise RuntimeError(
                f'OBJECT_POSE_FILE={file_path} 不存在。\n'
                '先复制样例再编辑：\n'
                '  cp /home/cheng/learn_ws/src/rm_robot_mujoco/config/'
                'object_pose.yaml ~/learn_ws/object_pose.yaml\n'
                '或者直接用 OBJECT_X/Y/Z/ROLL_DEG/PITCH_DEG/YAW_DEG 环境变量。')
        with open(file_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        pos = cfg.get('pos')
        rpy = cfg.get('rpy_deg')
        x = float(pos[0]) if pos else float(cfg.get('x', 0.0))
        y = float(pos[1]) if pos else float(cfg.get('y', -0.45))
        z = float(pos[2]) if pos else float(cfg.get('z', 0.225))
        roll = float(rpy[0]) if rpy else float(cfg.get('roll_deg', 180.0))
        pitch = float(rpy[1]) if rpy else float(cfg.get('pitch_deg', 0.0))
        yaw = float(rpy[2]) if rpy else float(cfg.get('yaw_deg', 0.0))
    else:
        x = float(os.environ.get('OBJECT_X', '0.0'))
        y = float(os.environ.get('OBJECT_Y', '-0.45'))
        z = float(os.environ.get('OBJECT_Z', '0.225'))
        roll = float(os.environ.get('OBJECT_ROLL_DEG', '180.0'))
        pitch = float(os.environ.get('OBJECT_PITCH_DEG', '0.0'))
        yaw = float(os.environ.get('OBJECT_YAW_DEG', '0.0'))
    return x, y, z, math.radians(roll), math.radians(pitch), math.radians(yaw)


def _load_fixture_pose():
    """读取 part4 位姿，优先级：

      1. FIXTURE_POSE_FILE 指定的 YAML；
      2. 任一 PART4_* 环境变量；
      3. ~/learn_ws/fixture_pose.yaml（默认方便编辑的文件）；
      4. 内置默认值。

    YAML 字段（角度单位 deg）：
      x, y, z, roll_deg, pitch_deg, yaw_deg
    也接受 pos: [x, y, z] 和 rpy_deg: [roll, pitch, yaw]。
    """
    env_keys = ('PART4_X', 'PART4_Y', 'PART4_Z',
                'PART4_ROLL_DEG', 'PART4_PITCH_DEG', 'PART4_YAW_DEG')
    file_path = os.environ.get('FIXTURE_POSE_FILE', '')
    if not file_path and not any(k in os.environ for k in env_keys):
        default_file = os.path.expanduser('~/learn_ws/fixture_pose.yaml')
        if os.path.isfile(default_file):
            file_path = default_file
    if file_path:
        if not os.path.isfile(file_path):
            raise RuntimeError(
                f'FIXTURE_POSE_FILE={file_path} 不存在。\n'
                '先复制样例再编辑：\n'
                '  cp /home/cheng/learn_ws/src/rm_robot_mujoco/config/'
                'fixture_pose.yaml ~/learn_ws/fixture_pose.yaml\n'
                '或者直接用 PART4_X/Y/Z/ROLL_DEG/PITCH_DEG/YAW_DEG 环境变量。')
        with open(file_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        pos = cfg.get('pos')
        rpy = cfg.get('rpy_deg')
        x = float(pos[0]) if pos else float(cfg.get('x', 0.0))
        y = float(pos[1]) if pos else float(cfg.get('y', 0.30))
        z = float(pos[2]) if pos else float(cfg.get('z', 0.40))
        roll = float(rpy[0]) if rpy else float(cfg.get('roll_deg', 0.0))
        pitch = float(rpy[1]) if rpy else float(cfg.get('pitch_deg', 0.0))
        yaw = float(rpy[2]) if rpy else float(cfg.get('yaw_deg', 0.0))
    else:
        x = float(os.environ.get('PART4_X', '0.0'))
        y = float(os.environ.get('PART4_Y', '0.30'))
        z = float(os.environ.get('PART4_Z', '0.40'))
        roll = float(os.environ.get('PART4_ROLL_DEG', '0.0'))
        pitch = float(os.environ.get('PART4_PITCH_DEG', '0.0'))
        yaw = float(os.environ.get('PART4_YAW_DEG', '0.0'))
    return x, y, z, math.radians(roll), math.radians(pitch), math.radians(yaw)


def _write_scene(desc_share, mujoco_share):
    """把 mjcf/scene.xml 里的占位符换成实际路径和 part4 6-DOF 位姿。

    MuJoCo 的 mesh file 不支持 package://，所以必须在启动前把绝对路径
    写进一个临时 MJCF。场景文件本身仍然留在包里，方便查看/修改。
    """
    part4_x, part4_y, part4_z, roll, pitch, yaw = _load_fixture_pose()
    obj_x, obj_y, obj_z, obj_roll, obj_pitch, obj_yaw = _load_object_pose()
    obj_quat = _rpy_to_quat(obj_roll, obj_pitch, obj_yaw)
    obj_quat_str = ' '.join(f'{v:.9f}' for v in obj_quat)
    obj_pos_str = f'{obj_x:.9f} {obj_y:.9f} {obj_z:.9f}'
    # 台面跟着目标走：上表面贴住目标底部，下表面落在地面 z=0。
    table_h = obj_z - OBJECT_HALF_HEIGHT
    if table_h < 0.005:
        raise RuntimeError(
            f'OBJECT_Z={obj_z:.3f} 太低：台面上表面会在 z={table_h:.3f}，'
            '目标底部会穿过地面。请把 z 设到 0.08 以上。')
    table_pos_str = f'{obj_x:.9f} {obj_y:.9f} {table_h / 2.0:.9f}'
    table_half_h_str = f'{table_h / 2.0:.9f}'
    pin_vis_z_str = f'{table_h / 2.0 + TABLE_PIN_VIS_OFFSET:.9f}'
    pin_col_z_str = f'{table_h / 2.0 + TABLE_PIN_COL_OFFSET:.9f}'
    quat = _rpy_to_quat(roll, pitch, yaw)
    quat_str = ' '.join(f'{v:.9f}' for v in quat)
    R = _rpy_to_matrix(roll, pitch, yaw)
    pin_local = (0.0, 0.0035, 0.0565)
    pin = tuple(
        (part4_x, part4_y, part4_z)[i]
        + sum(R[i][j] * pin_local[j] for j in range(3))
        for i in range(3))
    pin_pos_str = f'{pin[0]:.9f} {pin[1]:.9f} {pin[2]:.9f}'

    template = os.path.join(mujoco_share, 'mjcf', 'scene.xml')
    with open(template, 'r', encoding='utf-8') as f:
        text = f.read()
    if '@RM@' not in text:
        raise RuntimeError(f'{template} 里没有 @RM@ 占位符')
    text = text.replace('@RM@', desc_share).replace('@PKG@', mujoco_share)
    text = text.replace('@PART4_POS@', f'{part4_x} {part4_y} {part4_z}')
    text = text.replace('@PART4_QUAT@', quat_str)
    text = text.replace('@PIN_TOP_POS@', pin_pos_str)
    text = text.replace('@PIN_TOP_QUAT@', quat_str)
    text = text.replace('@PIN_TOP_QPOS@', f'{pin_pos_str} {quat_str}')
    text = text.replace('@OBJECT_POS@', obj_pos_str)
    text = text.replace('@OBJECT_QUAT@', obj_quat_str)
    text = text.replace('@OBJECT_QPOS@', f'{obj_pos_str} {obj_quat_str}')
    text = text.replace('@TABLE_POS@', table_pos_str)
    text = text.replace('@TABLE_HALF_H@', table_half_h_str)
    text = text.replace('@TABLE_PIN_VIS_Z@', pin_vis_z_str)
    text = text.replace('@TABLE_PIN_COL_Z@', pin_col_z_str)
    if ('@PART4' in text or '@PIN_TOP' in text or '@OBJECT' in text
            or '@TABLE' in text):
        raise RuntimeError(
            f'{template} 里还有未替换的 part4/marker/object/table 占位符')

    print('[rm_robot_mujoco] part4 pose: '
          f'pos=({part4_x:.3f}, {part4_y:.3f}, {part4_z:.3f}), '
          f'rpy=({math.degrees(roll):.1f}, {math.degrees(pitch):.1f}, '
          f'{math.degrees(yaw):.1f})°, '
          f'pin_top=({pin[0]:.4f}, {pin[1]:.4f}, {pin[2]:.4f})')
    print('[rm_robot_mujoco] object pose: '
          f'pos=({obj_x:.3f}, {obj_y:.3f}, {obj_z:.3f}), '
          f'rpy=({math.degrees(obj_roll):.1f}, {math.degrees(obj_pitch):.1f}, '
          f'{math.degrees(obj_yaw):.1f})°, '
          f'table_top=({obj_x:.3f}, {obj_y:.3f}, {table_h:.3f})')
    if abs(math.degrees(obj_pitch)) > 5.0 or abs(
            (math.degrees(obj_roll) - 180.0 + 180.0) % 360.0 - 180.0) > 5.0:
        print('[rm_robot_mujoco] 警告：目标不是杯口朝下（roll≈180°，'
              'pitch≈0°）；抓取/立柱插入演示假定杯口朝下，倾斜后可能失败。')
    out = os.path.join('/tmp', 'rm_robot_mujoco_scene.xml')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)
    return out


def generate_launch_description():
    desc_share = get_package_share_directory('rm_robot_description')
    mujoco_share = get_package_share_directory('rm_robot_mujoco')
    moveit_share = get_package_share_directory('moveit_configuration')

    # 三工位真实定位销场景，固定坐标，不再走 _write_scene 的占位符替换。
    scene_path = os.path.join(
        mujoco_share, 'mjcf', 'scene_three_pins.xml')
    # ros2_control 的 MuJoCo 接口实际读取的是这个临时文件；
    # 旧 launch 由 _write_scene 生成，这里直接复制三销场景过去。
    shutil.copyfile(scene_path, '/tmp/rm_robot_mujoco_scene.xml')
    xacro_file = os.path.join(
        mujoco_share, 'urdf', 'rm_robot_mujoco.urdf.xacro')
    controllers_file = os.path.join(
        mujoco_share, 'config', 'mujoco_controllers.yaml')
    plugins_file = os.path.join(
        mujoco_share, 'config', 'mujoco_plugins_three.yaml')
    rviz_config = os.path.join(moveit_share, 'config', 'moveit.rviz')

    headless = LaunchConfiguration('headless')
    use_rviz = LaunchConfiguration('use_rviz')
    sim_speed_factor = LaunchConfiguration('sim_speed_factor')
    moveit_use_sim_time = LaunchConfiguration('moveit_use_sim_time')

    declared = [
        DeclareLaunchArgument(
            'headless', default_value='false',
            description='true 时不启动 MuJoCo Simulate 窗口'),
        DeclareLaunchArgument(
            'use_rviz', default_value='true',
            description='是否启动 MoveIt RViz'),
        DeclareLaunchArgument(
            'sim_speed_factor', default_value='1.0',
            description='MuJoCo 仿真速度倍率（建议先保持 1.0）'),
        DeclareLaunchArgument(
            'moveit_use_sim_time', default_value='true',
            description='move_group/RViz 是否使用 /clock'),
    ]

    robot_description = ParameterValue(
        Command([
            'xacro ', xacro_file,
            ' mujoco_model_path:=', scene_path,
            ' headless:=', headless,
            ' sim_speed_factor:=', sim_speed_factor,
        ]),
        value_type=str)

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='rm_robot_state_publisher',
        output='both',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }],
    )

    # 0.1.4 的 mujoco_ros2_control 用这个专用 ros2_control_node 替代标准
    # ros2_control_node；硬件插件从 URDF 的 <ros2_control> 块里读
    # mujoco_model 路径。
    mujoco_control = Node(
        package='mujoco_ros2_control',
        executable='ros2_control_node',
        # 不要覆盖节点名：ros2_control_node 内部把自己的节点名设为
        # controller_manager，spawner 用 /controller_manager 找它。
        output='both',
        emulate_tty=True,
        parameters=[
            {'use_sim_time': True},
            ParameterFile(controllers_file),
            ParameterFile(plugins_file),
        ],
        # Humble 上节点从 ~/robot_description 话题读 URDF，重映射到
        # robot_state_publisher 发布的 /robot_description。
        remappings=[('~/robot_description', '/robot_description')],
    )

    def spawner(name):
        return Node(
            package='controller_manager',
            executable='spawner',
            name=f'spawner_{name}',
            output='both',
            arguments=[
                name,
                '--controller-manager', '/controller_manager',
                '--param-file', controllers_file,
                '--controller-manager-timeout', '120.0',
                '--service-call-timeout', '60.0',
            ],
        )

    jsb = spawner('joint_state_broadcaster')
    arm = spawner('arm_controller')
    gripper = spawner('gripper_controller')

    # ---------------- MoveIt ----------------
    moveit_config = MoveItConfigsBuilder(
        'my_robot', package_name='moveit_configuration').to_moveit_configs()
    moveit_dict = copy.deepcopy(moveit_config.to_dict())
    # MoveItConfigsBuilder 默认可能选 CHOMP；明确用 OMPL 管 pose 目标。
    moveit_dict['default_planning_pipeline'] = 'ompl'
    moveit_dict['planning_plugin'] = 'ompl_interface/OMPLPlanner'
    # RRTConnect 会随机绕圈；打开 OMPL 的路径捷径简化，并在 demo 里
    # 用会做路径优化的 RRT*。
    if isinstance(moveit_dict.get('ompl'), dict):
        # 新放置点跨过 part4 时，simplify_solutions 的后处理可能把
        # 原来的无碰撞路径变成碰撞路径；先关闭，保证路径有效。
        moveit_dict['ompl']['simplify_solutions'] = False

    # Humble 的 moveit_configs_utils 有时会丢 action_ns，按 YAML 补回。
    ctrl_file = os.path.join(moveit_share, 'config', 'moveit_controllers.yaml')
    with open(ctrl_file, 'r', encoding='utf-8') as f:
        ctrl_cfg = yaml.safe_load(f) or {}
    moveit_dict.update(
        {k: v for k, v in ctrl_cfg.items() if k.startswith('moveit_')})
    ctrl_mgr = moveit_dict.get('moveit_simple_controller_manager', {})
    for name in ctrl_mgr.get('controller_names', []):
        ctrl = ctrl_mgr.get(name)
        if isinstance(ctrl, dict):
            ctrl.setdefault('action_ns', 'follow_joint_trajectory')

    move_group = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        name='move_group',
        output='both',
        parameters=[
            moveit_dict,
            {
                'use_sim_time': ParameterValue(
                    moveit_use_sim_time, value_type=bool),
                'publish_robot_description_semantic': True,
                'allow_trajectory_execution': True,
                # 50 Hz 关节点更新下 0.01 rad 的默认起始容差太紧，
                # 快速 IK 转场后会被判 CONTROL_FAILED(-4)。
                'trajectory_execution.allowed_start_tolerance': 0.05,
                'capabilities': moveit_config.move_group_capabilities.get(
                    'capabilities', ''),
                'disable_capabilities': moveit_config.move_group_capabilities.get(
                    'disable_capabilities', ''),
                'publish_monitored_planning_scene': True,
                'publish_planning_scene': True,
                'publish_geometry_updates': True,
                'publish_state_updates': True,
                'publish_transforms_updates': True,
                'monitor_dynamics': False,
            },
        ],
        additional_env={'DISPLAY': os.environ.get('DISPLAY', '')},
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='both',
        arguments=['-d', rviz_config],
        parameters=[moveit_dict, {'use_sim_time': ParameterValue(
            moveit_use_sim_time, value_type=bool)}],
        additional_env={'GTK_PATH': ''},
        condition=IfCondition(use_rviz),
    )

    # 控制器按顺序拉：JSB -> arm -> gripper。spawner 退出后再拉下一个。
    after_jsb = RegisterEventHandler(
        OnProcessExit(target_action=jsb, on_exit=[arm]))
    after_arm = RegisterEventHandler(
        OnProcessExit(target_action=arm, on_exit=[gripper]))
    # 控制器都就绪后再起 move_group / RViz，避免 MoveIt 启动时
    # controller_manager 里还没有控制器。
    start_moveit = RegisterEventHandler(
        OnProcessExit(target_action=gripper, on_exit=[
            TimerAction(period=2.0, actions=[move_group]),
            TimerAction(period=3.0, actions=[rviz]),
        ]))

    return LaunchDescription(declared + [
        robot_state_publisher,
        mujoco_control,
        jsb,
        after_jsb,
        after_arm,
        start_moveit,
    ])
