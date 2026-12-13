# learn_ws：RM 机械臂 MuJoCo 取放项目

本仓库是 ROS 2 Humble 工作区，核心目标是在 MuJoCo 里复现 RM 六轴机械臂 +
夹爪的“从定位销上取目标 → 平放到指定位置”流程，并逐步迁移到实机。
物理后端用 `mujoco_ros2_control`，规划/运动学复用 MoveIt 2 和
`rm_robot_description`，抓取后使用运动学刚性夹持（firm grasp）。

当前已经跑通：

- 单杯快速取放（从台面定位销取下 → 平放到放置台）；
- 三工位真实定位销场景：三个独立杯子、三个托板/销、倾斜 0/60/120°，
  依次取下并放到三个固定位置；
- 取矿站 STEP 的导入、几何分析和六杯径向布置的 MuJoCo 离线预览。

取矿站的实时场景接入（六杯带自由关节、碰撞、稳定性、六目标取放）是
下一步工作，详见 `src/rm_robot_mujoco/docs/ore_station.md`。

---

## 1. 环境与依赖

### 1.1 系统

- Ubuntu 22.04
- ROS 2 Humble
- 已经在 `/home/cheng/learn_ws` 下构建验证；换机器时把命令里的路径
  换掉即可。

### 1.2 ROS 2 / MoveIt / MuJoCo

```bash
sudo apt update
sudo apt install ros-humble-moveit \
                 ros-humble-moveit-configs-utils \
                 ros-humble-mujoco-ros2-control \
                 ros-humble-mujoco-ros2-control-demos \
                 ros-humble-controller-manager \
                 ros-humble-joint-state-broadcaster \
                 ros-humble-joint-trajectory-controller \
                 ros-humble-robot-state-publisher \
                 ros-humble-xacro \
                 ros-humble-kdl-parser \
                 python3-pykdl \
                 python3-colcon-common-extensions \
                 python3-rosdep
```

`ros-humble-mujoco-ros2-control` 会带上 MuJoCo 3.12 和
`mujoco_ros2_control_plugins`，不需要另外装 Python 版 MuJoCo 来跑仿真。

### 1.3 Python（系统 Python）

ROS 节点必须用 `/usr/bin/python3`（3.10）。这台机器上 `python3` 可能被
conda（3.14）覆盖，直接跑会缺 ROS 的 Python 包：

```bash
/usr/bin/python3 --version          # 应为 3.10.x
/usr/bin/python3 -m pip install --user toppra
```

`fast_place_demo.py` / `fast_place_three_pins.py` 直接 `import toppra`。

### 1.4 取矿站 STEP 转换（可选）

仓库里已经带了转换好的 `meshes/station/ore_station.stl`，正常仿真不需要
重新转。只有要改网格精度或重新从 STEP 生成时才需要：

```bash
sudo apt install gmsh python3-gmsh
src/rm_robot_mujoco/scripts/convert_step_to_stl.sh \
    "/path/to/取矿站(1).STEP" \
    src/rm_robot_mujoco/meshes/station/ore_station.stl
```

### 1.5 离线预览用的 Python 环境（可选）

取矿站预览脚本不依赖 ROS，只需要 `mujoco` + `matplotlib`：

```bash
python3 -m venv ~/mujoco_preview
~/mujoco_preview/bin/pip install mujoco matplotlib
```

本机现成的是 `rl_grasp/venv`（mujoco 3.17 + matplotlib）。

### 1.6 工程臂 / 视觉的额外依赖（可选）

工程臂实机/自动兑矿：

```bash
sudo apt install ros-humble-serial-driver ros-humble-realtime-tools \
                 ros-humble-pluginlib
```

视觉（`learn_camera_d435`）用 conda 环境，避免和系统 Python 冲突：

```bash
conda create -n foundationpose_ros python=3.10
conda activate foundationpose_ros
pip install pyrealsense2 ultralytics torch trimesh segment-anything \
            opencv-python numpy scipy
```

节点启动前先 `source /opt/ros/humble/setup.bash` 和
`source <ws>/install/setup.bash`，再激活 conda。

M3T（`m3t_ros`）需要预编译的 `libm3t.a` 和头文件；构建见
`src/m3t_ros/README.md`，关键是清掉 conda 的 `LD_LIBRARY_PATH`、
指定 `-DPython3_EXECUTABLE=/usr/bin/python3`、用 `m3t_bin` 指到二进制。

---

## 2. 移植到新电脑（从零）

```bash
# 1) 克隆
git clone git@github.com:cheng453654/robemaster.git learn_ws
cd learn_ws
# src/franka-color-sorting-robot 是 gitlink 子模块；如果目录为空，
# 需要从它的上游仓库单独拉取（当前 pinned commit 6fe7700），
# 不影响 RM / 工程臂项目。

# 2) 安装依赖（见第 1 节）
# 3) 安装系统 Python 的 toppra（RM 快速取放脚本用）
/usr/bin/python3 -m pip install --user toppra

# 4) 构建 RM 相关包（不用构建整个工作区）
source /opt/ros/humble/setup.bash
colcon build --packages-up-to rm_robot_mujoco rm_robot_bringup
source install/setup.bash

# 4b) 工程臂自动兑矿系统（需要时）
colcon build --packages-select description2_2 moveit_launcher \
    hardware_interface_arm engineer_serial_driver control_interfaces \
    grab_by_moveit moveit_joint_sum_adapter
# 视觉包（需要 conda foundationpose_ros）
colcon build --packages-select learn_camera_d435 --symlink-install

# 5) 验证 MuJoCo + MoveIt 能启动
ros2 launch rm_robot_mujoco mujoco_moveit.launch.py \
    headless:=true use_rviz:=false
```

移植时需要注意：

- 部分脚本里写死了 `/home/cheng/learn_ws`（例如
  `scripts/make_three_scene.py` 里的 `RM` / `MUJOCO` 安装路径、
  `rl_grasp/test_heights.py`）。换机器时改成自己的工作区路径。
- `three_pins.launch.py` 会从**安装目录**取 `scene_three_pins.xml`，
  并复制到 `/tmp/rm_robot_mujoco_scene.xml`（`MujocoSystemInterface`
  实际加载的是这个文件）。所以重新生成场景后必须
  `colcon build --packages-select rm_robot_mujoco`，再重启 launch。
- `python3` 被 conda 覆盖时，ROS 脚本一律用 `/usr/bin/python3`。
- MoveIt 的 `trajectory_execution.allowed_start_tolerance` 在
  `three_pins.launch.py` 里放宽到了 0.05 rad；50 Hz 关节状态下默认
  0.01 rad 会在快速 IK 转场后误报 `CONTROL_FAILED(-4)`。
- 工程臂实机串口默认是 `/tmp/ttyUSB0`（`moveit_launcher/config/serial_driver.yaml`
  和 `engineer_serial_driver/config/serial_driver.yaml`），换机器改成实际
  `/dev/ttyUSB*`；没有实机时先 `use_virtual_serial:=true` 用虚拟串口。
- 视觉节点（`learn_camera_d435`）必须用 conda 环境 `foundationpose_ros`
  （pyrealsense2/ultralytics/torch/trimesh/segment_anything），不能直接用
  `/usr/bin/python3`；`m3t_ros` 是独立 CMake 项目，构建时清
  `LD_LIBRARY_PATH` 并指定 `Python3_EXECUTABLE=/usr/bin/python3`。
- Franka 颜色分拣是独立子模块，和 RM/工程臂的 MuJoCo 流程无关，可单独处理。

---

## 3. 运行现有场景

### 3.1 单杯快速取放（`fast_place_demo.py`）

```bash
# 终端 1：把 part4 移远，避免挡住快速路径
PART4_Y=2.0 ros2 launch rm_robot_mujoco mujoco_moveit.launch.py

# 终端 2
source /opt/ros/humble/setup.bash
source /home/cheng/learn_ws/install/setup.bash
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_demo.py
```

实现要点：IK + JTC 大范围转场、笛卡尔抓取、TOPP-RA 时间最优重定时、
夹爪与机械臂异步重叠、运动学刚性夹持。参数和实测见
`src/rm_robot_mujoco/README.md`。

### 3.2 三工位真实定位销（`fast_place_three_pins.py`）

三个真实托板/定位销，每个杯子里插在销上；工位 y 相同、x 和高度不同：

| 工位 | 目标中心 (m) | 倾斜 | 放置位 (m) |
|---|---|---|---|
| 1 | (-0.30, -0.50, 0.20) | 0° | (0.10, 0.20) |
| 2 | (0.00, -0.50, 0.35) | 60° | (0.30, 0.20) |
| 3 | (0.30, -0.50, 0.45) | 120° | (0.20, 0.40) |

```bash
# 终端 1（默认带 MuJoCo GUI 和 RViz）
ros2 launch rm_robot_mujoco three_pins.launch.py
# 或：headless:=true use_rviz:=false

# 终端 2
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_three_pins.py
```

实测（headless，RTF≈1）：三个杯子约 5.3 s / 5.6 s / 7.8 s，
最终放置误差 3–4 mm，杯轴水平。细节、碰撞简化和已知问题见
`src/rm_robot_mujoco/README.md` 和
`src/rm_robot_mujoco/docs/ore_station.md`（后者也记录了三工位踩过的坑）。

### 3.3 取矿站离线预览（`preview_ore_station.py`）

不需要 ROS launch，直接用带 mujoco 的 Python：

```bash
/home/cheng/learn_ws/rl_grasp/venv/bin/python \
    src/rm_robot_mujoco/scripts/preview_ore_station.py
```

输出到 `src/rm_robot_mujoco/docs/preview/`：工装 + 机器人全景、
六个径向销的正面、俯视。取矿站的几何、坐标变换、六根径向销尺寸和
杯子安装方式见 `src/rm_robot_mujoco/docs/ore_station.md`。

---

## 4. 已实现的功能

- MuJoCo + `ros2_control` + MoveIt 2 + RViz 的完整启动链路；
- 三种场景：
  - 单杯 + 台面定位销 + 放置台（`scene.xml`）；
  - 三工位真实定位销（`scene_three_pins.xml`，由
    `scripts/make_three_scene.py` 生成）；
  - 取矿站 STEP 网格 + 六个径向杯（离线预览，实时接入进行中）；
- 快速取放：
  - 固定场景下用 IK + JTC 跳过大范围 MoveIt 规划；
  - 笛卡尔直线抓取/退出，TOPP-RA 重定时；
  - 夹爪异步开合，减少串行等待；
  - 刚性夹持（`set_free_joint_state` 20 ms 锁定），目标不打滑；
  - 抓取方位角搜索（−90°…90°，含 ±75°），每个候选用当前位姿 +
    固定随机种子做 IK 校验；
  - 放置姿态约束腕部高于台面，避免被台面碰撞挡住；
- 三工位场景的真实工装细节：
  - 120° 杯口朝上的杯子靠杯体最低点的水平托板侧躺支撑；
  - 三个 90 mm 左右的大托板只和杯子碰撞、不和手臂碰撞（避免卡住前臂）；
  - 杯子与手臂/手指的碰撞关闭（刚性夹持不需要真实接触）；
- 取矿站分析：
  - STEP → STL（gmsh）；
  - 六个径向销的轴线/轴肩/细轴尺寸测量；
  - 六杯径向布置的 MuJoCo 渲染验证。

RL 相关的实验代码在 `rl_grasp/`（PPO、环境、IK 搜索等），当前主流程是
上面的确定性快速路径，RL 不是必需依赖。

---

## 5. 工作区里的其它项目

这个工作区不只一个项目；按“机器人 + 视觉 + 实机通信”分成几块。它们共享
`rm_robot_description` / `moveit_configuration` 或 `description2_2`，但启动
入口和 Python 环境不同，移植时不要混用。

### 5.1 RM 机械臂 bringup / Gazebo / 任务服务（`rm_robot_bringup`）

- launch：`gazebo`、`gazebo_moveit`、`grasp_demo`、`manual_control`、
  `vision_moveit`；
- scripts：
  - `arm_kinematics.py` / `arm_task.py` / `grasp_demo.py`：抓取/插入任务、
    固定位姿抓取、/grasp_target 和 /insert_target 服务；
  - `vision_to_moveit.py`：视觉位姿稳定后发布 `/vision/target_pose`，
    也可以直接向 MoveIt `/move_action` 发目标；
  - `serial_guard.py`：等 `/serial_ok=true` 才启动 RViz，串口异常时等待恢复，
    超时才退出整套 launch；
  - `recover_to_home.py`：绕过 MoveIt 起点限位，低速把机械臂拉回初始位姿；
  - `arm_gui.py` / `fixture_pose.py` / `magnet.py`：调试、示教、磁铁保持工具。
- 这套主要服务 RM 机械臂的 Gazebo/实机调试，也是视觉和 MoveIt 之间的中间层。

### 5.2 YQ Robomaster 工程机器人自动兑矿系统

相关包：

- `description2_2`：YQ Robomaster 工程机器人（7 个 link）的 URDF/meshes；
- `moveit_launcher`：完整自动兑矿系统的 MoveIt 启动；
  - `engineer.launch.py`：robot_state_publisher + ros2_control +
    `hardware_interface_arm` + 串口驱动 + move_group + `/my_control`
    任务服务 + joint_sum 适配器 + `recover_to_home`；
  - `real_moveit_control.launch.py`：实机手动规划（RViz 拖拽 → Plan &
    Execute），可 `use_virtual_serial:=true` 用虚拟串口先验证；
- `hardware_interface/hardware_interface_arm`：ros2_control 硬件插件
  （代替 FakeSystem），把关节命令发到 `/cmd_gimbal`、从 `/state_gimbal`
  读回；夹爪 joint7 用串口回传的 effort 位表示；
- `hardware_interface/engineer_serial_driver`：串口驱动节点，
  默认 `/tmp/ttyUSB0`、115200，34 字节帧：
  SOF `0xA5` + data_length + CRC8 + cmd_id + flags + 6×float 关节角 + CRC16；
  发布 `/serial_ok`、`/serial_error`，带 `virtual_receiver` 虚拟串口回环；
- `control_interfaces`：`Control.action`（GRASP=112、INSERT=113、GRIP=110、
  RELEASE=111、CHECK_ORIENTATION=108 等）和 `CommandGimbal.msg`；
- `grab_by_moveit`：`/my_control` 动作服务端（`control.cpp`）；
  GRASP 用 `params.yaml` 的固定位姿 + 夹紧；INSERT 用 `/vision/target_pose`
  的最新视觉位姿，经 `link6_to_spike_pose` 换算后先抬到上方再沿直线插入，
  最后松开夹爪；也保留了旧 `control_client` 的 STEP0~4 流程；
- `moveit_joint_sum_adapter`：MoveIt planning request adapter，按固件
  联合限位 `-4.6 ≤ joint2+joint3 ≤ -π/2` 拒绝越界轨迹。

注意：这套工程臂的串口设备默认 `/tmp/ttyUSB0`，换机器要改
`serial_driver.yaml`；实机调试先 `use_virtual_serial:=true` 跑通，再切
`/dev/ttyUSB*`。`moveit_launcher` 的 MoveIt 模型是 `description2_2`，
不要和 RM 的 `moveit_configuration` 搞混。

### 5.3 视觉识别

- `learn_camera_d435`：D435i + YOLO + SAM + FoundationPose，拆成
  `d435_camera` / `yolo_detector` / `foundationpose` / `image_viewer`
  四个节点；
  - 目标：能量单元（100×109×117 mm），红/蓝 MARK 两套贴图模型；
  - 支持手动框选、PnP 初始化（`pose_pnp_node.py` / `energy_init_node.py`）、
    M3T 跟踪（`track_pnp_m3t` / `track_fp_m3t` / `track_energy_init_m3t`）；
  - 节点用 `#!/usr/bin/env python3`，必须先激活 conda 环境
    `foundationpose_ros`（pyrealsense2 / ultralytics / torch / trimesh /
    segment_anything），再 source ROS；不要用系统 Python 直接跑视觉节点；
  - 文档：`README.md`、`docs/ENERGY_UNIT_DETECTION.md`、
    `docs/DEPLOY_JETSON.md`、`docs/TASK_FOR_JETSON_AI.md`。
- `m3t_ros`：DLR M3T 6D 跟踪的 C++ ROS 2 桥接（不是 colcon 包），
  订阅相机彩色/深度/内参 + 初始位姿，发布 `/m3t/object_pose`；
  需要预编译 `libm3t.a`，构建时清掉 conda 的 `LD_LIBRARY_PATH`，并指定
  `Python3_EXECUTABLE=/usr/bin/python3`；产物路径用 `m3t_bin` 覆盖。
- `tools/yolo_view.py`：YOLO 模型效果可视化/对比（用 foundationpose_ros
  conda 环境）；根目录 `yolo26n.pt` 是 YOLO 权重。
- 视觉→机械臂：`rm_robot_bringup/scripts/vision_to_moveit.py` 把稳定位姿
  发到 `/vision/target_pose`；`grab_by_moveit` 的 INSERT 消费它。

### 5.4 Franka 颜色分拣（子模块）

`src/franka-color-sorting-robot` 是独立的 Git 子模块（gitlink，当前 pinned
commit `6fe7700`），包含 `panda_bringup` / `panda_controller` /
`panda_description` / `panda_moveit` / `panda_vision` 和 `pymoveit2`：
OpenCV HSV 颜色检测 + MoveIt 2 + Gazebo 的红/绿/蓝方块分拣示例，带 Docker。
它和 RM/工程臂的 MuJoCo 流程无关，移植时可以单独处理；如果 clone 后该
目录为空，需要从它的上游仓库单独拉取。

### 5.5 RL 实验（`rl_grasp`）

SAC 端到端抓取/平放实验（mujoco 3.17 + gymnasium + stable-baselines3 +
torch），独立 venv；场景由 `rm_robot_mujoco` 的 MJCF 生成，不经过
ROS/MoveIt。当前主流程是确定性快速路径，RL 不是必需依赖。

---

## 6. 关键目录

| 路径 | 说明 |
|---|---|
| `src/rm_robot_description/` | RM 机械臂 URDF、网格、SRDF/运动学常量 |
| `src/moveit_configuration/` | RM 的 MoveIt 2 配置（arm/gripper、OMPL） |
| `src/rm_robot_mujoco/` | MuJoCo 场景、launch、控制配置、快速取放脚本 |
| `src/rm_robot_mujoco/mjcf/` | `scene.xml`、`scene_three_pins.xml` |
| `src/rm_robot_mujoco/meshes/station/` | 取矿站 STL |
| `src/rm_robot_mujoco/scripts/` | 抓取/取放/场景生成/STEP 转换/预览 |
| `src/rm_robot_mujoco/docs/` | 取矿站说明与预览图 |
| `src/rm_robot_bringup/` | RM Gazebo/实机 bringup、任务服务、视觉桥接 |
| `src/description2_2/` | YQ Robomaster 工程臂 URDF/meshes |
| `src/moveit_launcher/` | 工程臂自动兑矿系统的 MoveIt 启动 |
| `src/hardware_interface/` | 工程臂 ros2_control 插件 + 串口驱动 |
| `src/control_interfaces/` | Control.action / CommandGimbal.msg |
| `src/grab_by_moveit/` | `/my_control` 抓取/插入动作服务端 |
| `src/moveit_joint_sum_adapter/` | joint2+joint3 联合限位规划适配器 |
| `src/learn_camera_d435/` | D435i + YOLO + SAM + FoundationPose 视觉 |
| `src/m3t_ros/` | M3T 6D 跟踪 C++ 桥接（非 colcon） |
| `src/franka-color-sorting-robot/` | Franka 颜色分拣子模块 |
| `tools/`、`yolo26n.pt` | YOLO 可视化工具与权重 |
| `rl_grasp/` | RL/IK/TOPP-RA 分析实验（可选） |

---

## 7. 已知限制与注意事项

1. **没有视觉**：目标初始位姿来自 MuJoCo 自由关节状态或固定配置，
   不是相机识别。
2. **碰撞简化**：手臂/手指不与可抓目标碰撞；动作靠运动学刚性夹持。
   三工位的大托板只和杯子碰撞、不和手臂碰撞。实机上必须用真实碰撞
   模型重新验证路径。
3. **取矿站尚未接入实时场景**：目前只有 STEP → STL 和离线预览；
   六杯的自由关节、碰撞、朝下杯子的防滑脱、六目标取放还没做。
4. **三工位实测数据**：RTF≈1（headless）下的结果；GUI 下 RTF 降低时
   墙钟时间会变长，但轨迹按仿真时间执行。
5. **实机速度/限位**：URDF 速度上限 3 rad/s；`fast_place_demo.py` 里
   的 v=5、a=30 只是仿真测试值。实机还要遵守 `joint2+joint3` 的耦合
   限位（`JOINT_SUM_LIMITS`）。
6. `part4` 工装在快速取放里被移到远处；三工位场景不使用 part4。

---

## 8. 常用命令速查

```bash
# 构建
source /opt/ros/humble/setup.bash
colcon build --packages-up-to rm_robot_mujoco
source install/setup.bash

# 重新生成三工位场景（生成后必须重装）
/usr/bin/python3 src/rm_robot_mujoco/scripts/make_three_scene.py
colcon build --packages-select rm_robot_mujoco

# 三工位取放
ros2 launch rm_robot_mujoco three_pins.launch.py
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_three_pins.py

# 取矿站预览
/home/cheng/learn_ws/rl_grasp/venv/bin/python \
    src/rm_robot_mujoco/scripts/preview_ore_station.py

# 工程臂实机手动规划（先虚拟串口验证）
ros2 launch moveit_launcher real_moveit_control.launch.py \
    use_virtual_serial:=true

# 工程臂自动兑矿任务（抓取/插入）
ros2 action send_goal /my_control control_interfaces/action/Control \
    "{command: 112, hole: 100}" --feedback
ros2 action send_goal /my_control control_interfaces/action/Control \
    "{command: 113, hole: 100}" --feedback

# 视觉（先激活 conda foundationpose_ros）
ros2 launch learn_camera_d435 foundationpose.launch.py

# M3T 跟踪（构建/参数见 src/m3t_ros/README.md）
ros2 launch learn_camera_d435 track_fp_m3t.launch.py
```
