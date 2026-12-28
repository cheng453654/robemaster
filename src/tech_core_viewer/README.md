# tech_core_viewer —— 科技核心的完整模型文件

**本目录包含「科技核心」（tech core）的完整三维模型文件**：网格、URDF/SDF
描述、可视化与 Gazebo 仿真启动文件都在一起，可直接在 RViz / Gazebo 中
查看和加载，也可作为检测/抓取任务的几何来源。

## 目录结构

```
tech_core_viewer/
├── meshes/                      完整网格（STL + DAE 各一套）
│   ├── part1.STL / part1.dae
│   ├── part2.STL / part2.dae
│   ├── part3.STL / part3.dae
│   ├── part4.STL / part4.dae
│   └── part4_square_cylinder.STL
├── urdf/
│   └── tech_core.urdf           整体装配的 URDF
├── tech_core.sdf                整体装配的 Gazebo SDF
├── l4_bar.sdf / l_bar_big.sdf / s_bar.sdf   灯条（L / 大 L / S 型）的 SDF
├── launch/
│   ├── display.launch.py / display.launch.xml    RViz 查看
│   ├── tech_core_gazebo.launch.py                Gazebo 启动
│   └── spawn_in_gazebo.launch.py                 在 Gazebo 中生成模型
├── rviz/tech_core.rviz           RViz 配置
├── scripts/
│   ├── light_bar_mover.py        灯条动画/移动脚本
│   └── cut_stl_plane.py          STL 平面切割工具
├── package.xml / CMakeLists.txt   ROS 2 包定义
```

## 使用

```bash
source /opt/ros/humble/setup.bash
source <工作区>/install/setup.bash

ros2 launch tech_core_viewer display.launch.py          # RViz 查看
ros2 launch tech_core_viewer tech_core_gazebo.launch.py # Gazebo 仿真
ros2 launch tech_core_viewer spawn_in_gazebo.launch.py  # 在已有 Gazebo 中生成
```

在仓库根目录编译：

```bash
colcon build --symlink-install --packages-select tech_core_viewer
```
