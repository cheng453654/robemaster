#!/usr/bin/env python3
"""启动 D435 摄像头 + YOLO 检测 + FoundationPose 三个节点。"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _arg_value(name):
    """从 ros2 launch 的 name:=value 参数里取值（小写）。"""
    for arg in sys.argv:
        if arg.startswith(name + ":="):
            return arg.split(":=", 1)[1].strip().lower()
    return ""


def _resolve_team():
    """我方队伍：--team:= / RM_TEAM / 交互询问，默认检测我方颜色。"""
    team = os.environ.get("RM_TEAM", "").strip().lower() or _arg_value("team")
    if team in ("red", "blue"):
        return team
    if "--show-args" in sys.argv:      # ros2 launch --show-args 不阻塞
        return "red"
    if not sys.stdin.isatty():
        raise RuntimeError(
            "非交互启动必须指定队伍：ros2 launch ... team:=red 或 team:=blue"
            "（也可以设置 RM_TEAM 环境变量）")
    while True:
        try:
            ans = input("我方是红队还是蓝队？(red/blue，也可输入红队/蓝队): ")
        except EOFError:
            raise RuntimeError(
                "没有读到队伍输入；请用 team:=red 或 team:=blue 指定")
        ans = ans.strip().lower()
        ans = {"红": "red", "红队": "red", "蓝": "blue", "蓝队": "blue"}.get(
            ans, ans)
        if ans in ("red", "blue"):
            return ans
        print("请输入 red 或 blue（红队/蓝队）。")


def generate_launch_description():
    pkg_share = get_package_share_directory("learn_camera_d435")
    default_params = os.path.join(pkg_share, "config", "params.yaml")

    # 启动视觉检测前先确定队伍：默认检测“我方颜色”的 MARK，
    # 例如我方红队 → 用红方灯条模型。target_color 可显式覆盖（如检测对面）。
    team = _resolve_team()
    target_override = _arg_value("target_color")
    target_color = (
        target_override if target_override in ("red", "blue")
        else team)
    print(f"[learn_camera_d435] 我方={team}，检测目标颜色={target_color}")

    params_file = LaunchConfiguration("params_file")
    return LaunchDescription([
        DeclareLaunchArgument(
            "team",
            default_value="",
            description="我方队伍 red/blue；留空则启动时询问"),
        DeclareLaunchArgument(
            "target_color",
            default_value="",
            description="检测目标颜色 red/blue；留空则取我方颜色"),
        DeclareLaunchArgument(
            "params_file",
            default_value=default_params,
            description="三个节点的参数文件"),
        DeclareLaunchArgument(
            "use_viewer",
            default_value="true",
            description="是否打开 OpenCV 显示窗口（无显示器时设为 false）"),
        Node(
            package="learn_camera_d435",
            executable="d435_camera_node.py",
            name="d435_camera",
            parameters=[params_file],
            output="screen",
            on_exit=Shutdown(),
        ),
        Node(
            package="learn_camera_d435",
            executable="yolo_detect_node.py",
            name="yolo_detector",
            parameters=[params_file],
            output="screen",
            on_exit=Shutdown(),
        ),
        Node(
            package="learn_camera_d435",
            executable="foundationpose_node.py",
            name="foundationpose",
            parameters=[params_file,
                        {"team": team, "target_color": target_color}],
            output="screen",
            on_exit=Shutdown(),
        ),
        Node(
            package="learn_camera_d435",
            executable="image_view_node.py",
            name="image_viewer",
            parameters=[params_file],
            output="screen",
            condition=IfCondition(LaunchConfiguration("use_viewer")),
        ),
    ])
