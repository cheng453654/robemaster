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

---

## 2. 移植到新电脑（从零）

```bash
# 1) 克隆（包含子模块）
git clone git@github.com:cheng453654/robemaster.git learn_ws
cd learn_ws
git submodule update --init --recursive

# 2) 安装依赖（见第 1 节）
# 3) 安装系统 Python 的 toppra
/usr/bin/python3 -m pip install --user toppra

# 4) 构建需要的包（不用构建整个工作区）
source /opt/ros/humble/setup.bash
colcon build --packages-up-to rm_robot_mujoco
source install/setup.bash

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

## 5. 关键目录

| 路径 | 说明 |
|---|---|
| `src/rm_robot_description/` | URDF、网格、SRDF/运动学常量 |
| `src/moveit_configuration/` | MoveIt 2 配置（arm/gripper、OMPL） |
| `src/rm_robot_mujoco/` | MuJoCo 场景、launch、控制配置、快速取放脚本 |
| `src/rm_robot_mujoco/mjcf/` | `scene.xml`、`scene_three_pins.xml` |
| `src/rm_robot_mujoco/meshes/station/` | 取矿站 STL |
| `src/rm_robot_mujoco/scripts/` | 抓取/取放/场景生成/STEP 转换/预览 |
| `src/rm_robot_mujoco/docs/` | 取矿站说明与预览图 |
| `rl_grasp/` | RL/IK/TOPP-RA 分析实验（可选） |

---

## 6. 已知限制与注意事项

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

## 7. 常用命令速查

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
```
