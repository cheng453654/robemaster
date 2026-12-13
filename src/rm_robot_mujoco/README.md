# rm_robot_mujoco

用 MuJoCo 替换 Gazebo 作为物理后端，MoveIt 仍然负责机械臂规划。
机械臂/夹爪的 link 和 joint 名称、SRDF、运动学、关节限位全部复用
`moveit_configuration`，所以现有 MoveIt 配置不需要改。

## 依赖

```bash
sudo apt install ros-humble-mujoco-ros2-control \
                 ros-humble-mujoco-ros2-control-demos
```

`ros-humble-mujoco-vendor` 会带上 MuJoCo 3.12，不需要另外装 Python 版。

## 启动

```bash
cd /home/cheng/learn_ws
source install/setup.bash

# MuJoCo 窗口 + MoveIt RViz
ros2 launch rm_robot_mujoco mujoco_moveit.launch.py

# 无窗口
ros2 launch rm_robot_mujoco mujoco_moveit.launch.py headless:=true

# 不开 RViz
ros2 launch rm_robot_mujoco mujoco_moveit.launch.py use_rviz:=false
```

启动过程：
1. `mujoco_ros2_control/ros2_control_node` 加载 `mjcf/scene.xml`（运行时把
   `@RM@`/`@PKG@` 和 part4 位姿占位符替换成实际值，写到
   `/tmp/rm_robot_mujoco_scene.xml`）；
2. 依次拉起 `joint_state_broadcaster`、`arm_controller`、`gripper_controller`；
3. 控制器就绪后启动 `move_group` 和 RViz。

### 改变 part4 立柱位置 / 倾斜

part4 是 static body，运行中不能像目标杯那样直接 teleport；在 launch 前
指定 6-DOF 位姿，MJCF、`part4_pin_marker` 和 MoveIt 规划场景都会跟着走。

**方式 A：YAML 文件（推荐，适合反复调）**

默认会读取工作区根目录的 `~/learn_ws/fixture_pose.yaml`。直接编辑它：

```bash
# 文件已经在 /home/cheng/learn_ws/fixture_pose.yaml
# 字段：x, y, z, roll_deg, pitch_deg, yaw_deg
```

然后正常启动即可，不需要环境变量：

```bash
cd /home/cheng/learn_ws
source install/setup.bash
ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
```

如果文件不存在，可以复制包里的样例：

```bash
cp /home/cheng/learn_ws/src/rm_robot_mujoco/config/fixture_pose.yaml \
   ~/learn_ws/fixture_pose.yaml
```

想用别的文件时再传 `FIXTURE_POSE_FILE=/path/to/xxx.yaml`。
优先级：`FIXTURE_POSE_FILE` > `PART4_*` 环境变量 > 默认文件 > 内置默认值。

**方式 B：环境变量（一次性）**

```bash
PART4_X=0.05 PART4_Y=0.28 PART4_Z=0.40 \
PART4_ROLL_DEG=20 PART4_PITCH_DEG=10 PART4_YAW_DEG=15 \
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
```

说明：

- 坐标是 part4 **底座原点**（不是立柱顶面）；
- RPY 是 URDF 约定 `R = Rz(yaw) * Ry(pitch) * Rx(roll)`，单位度；
- 启动日志会打印实际的立柱顶面坐标和倾斜后的轴线；
- 不用改代码/重编译，每次 launch 重新读；
- demo 里 part4 的 MoveIt 碰撞体从 `part4_pin_marker` 实时反算，
  立柱平移/倾斜后规划场景和插入路径都会跟着走；
- 倾斜不要超过机械臂腕部能到达的范围，否则 MoveIt 规划会失败。

目标杯的初始位姿也用同样的方式单独配置，见下一节；立柱和目标可以分别摆。

### 改变目标杯初始位姿

目标杯同样是 launch 前配置，MJCF 和 keyframe 会跟着走：

**方式 A：YAML 文件（推荐）**

默认读取 `~/learn_ws/object_pose.yaml`，直接编辑：

```yaml
x: 0.0          # x/y 只受机械臂工作空间限制
y: -0.45
z: 0.225        # 目标中心高度；台面高度自动调整
roll_deg: 180   # 180° = 杯口朝下（演示假定）
pitch_deg: 0
yaw_deg: 0      # 一般只改这个，绕竖直轴转杯子
```

**支撑台面会自动跟着目标走**：台面上表面始终在 `z - 0.075`（杯底），
下表面落在地面，定位销也跟着台面。所以 `z` 需要大于约 `0.08`，
否则启动时会直接报错；`x/y` 在机械臂工作空间内即可，不用再迁就
原来固定的台面位置。

文件不存在时复制样例：

```bash
cp /home/cheng/learn_ws/src/rm_robot_mujoco/config/object_pose.yaml \
   ~/learn_ws/object_pose.yaml
```

**方式 B：环境变量（一次性）**

```bash
OBJECT_X=0.06 OBJECT_Y=-0.43 OBJECT_Z=0.225 \
OBJECT_ROLL_DEG=180 OBJECT_YAW_DEG=30 \
  ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
```

优先级：`OBJECT_POSE_FILE` > `OBJECT_*` 环境变量 > 默认文件 > 内置默认值。
启动日志会打印实际的目标位姿；若 roll/pitch 偏离“杯口朝下”会给出警告。

运行中也可以不改 launch，直接用 `set_free_joint_state` teleport 目标
（注意：这种方式只移动目标，**支撑台面不会跟着动**，所以要保证新位置
仍在当前台面范围内，或者直接用上面的 YAML 重新启动）：

```bash
ros2 service call /mujoco_ros2_control_node/set_free_joint_state \
  mujoco_ros2_control_msgs/srv/SetFreeJointState \
  "{free_joints: [{name: str3d_object,
      pose: {header: {frame_id: world},
             pose: {position: {x: 0.06, y: -0.43, z: 0.225},
                    orientation: {x: 1.0, y: 0.0, z: 0.0, w: 0.0}}}}]}"
```

## 跑抓取 / 搬运 / 立柱插入

```bash
# 另开终端
source /home/cheng/learn_ws/install/setup.bash
ros2 run rm_robot_mujoco moveit_grasp_demo.py
```

脚本流程：
- 把台子、part4、Str3D 目标加进 MoveIt planning scene；
- MoveIt 规划到预抓取点上方；
- 移除 planning scene 目标，用 `/compute_cartesian_path` 竖直下降、再水平
  插入 6 cm；到抓取位后用实测关节角正解核对 TCP（当前误差约 1.5 mm）；
- 直接给 `gripper_controller` 发闭合轨迹（MJCF 里两指由 equality 耦合）；
- 用笛卡尔直线竖直抬升 15 cm，再保持夹持横移 10 cm；
- 从 `/free_joint_state_publisher/free_joint_states` 里的 `part4_pin_marker`
  读立柱顶面位姿（free joint + weld 固定在 part4 上，位置由仿真器给出），
  把杯口转朝下、规划到立柱上方、沿轴线下降套入；
- 张开夹爪、退出；
- 夹爪离开后调用 `/external_wrench_plugin/apply_wrench`，给目标施加
  10 N 沿立柱轴线向下的持续吸力（磁铁），再验证它留在立柱上。

自动判定使用 `FreeJointStatePublisherPlugin` 发布的 `str3d_object` 和
`part4_pin_marker` 位姿，不依赖 Gazebo 的 pose/info。

## 刚性夹持（firm grasp）

真实夹爪夹住后目标不会在爪里滚动；纯接触摩擦在 MuJoCo 里会允许杯体绕接触点
滑一点，导致倾斜插入时杯口偶尔偏 10~30°。

现在夹爪闭合后会启用 `firm_grasp`（默认 true）：

- 记录目标相对 `gripper_plate` 的位姿；
- 50 Hz 定时器用实测关节角正解 `gripper_plate` 位姿，把目标 free joint
  通过 `/mujoco_ros2_control_node/set_free_joint_state` 锁到该相对位姿；
- 套到位、张开夹爪之前解除刚性夹持。

这样目标在搬运和转腕时完全跟随夹爪，不再在爪里偏移；和立柱/底座的环境
碰撞仍由 MuJoCo 计算。想回到纯接触夹持可以：

```bash
ros2 run rm_robot_mujoco moveit_grasp_demo.py --ros-args -p firm_grasp:=false
```

注意：刚性夹持期间目标是运动学驱动，杯体和立柱如果错位较大可能穿插；
它主要用于模拟“真实夹爪夹得很牢”，插入前的对准仍然是必要的。

## 磁铁（运动学保持）

插入到位后，脚本把 Str3D 的 free joint 位姿锁在立柱上的落座位姿：
50 Hz 通过 `/mujoco_ros2_control_node/set_free_joint_state` 写回该位姿，
松爪和后退期间目标保持不动，等效于磁铁吸住。

之前尝试用 `ExternalWrenchPlugin` 施加 10 N 持续力，但力和立柱/底座的
接触一起会让 MuJoCo 接触求解发散（目标被弹飞到几十米外），所以改用
运动学位姿锁。`ExternalWrenchPlugin` 仍保留在插件配置里但当前未被使用。

## 碰撞模型

MuJoCo 的 mesh 碰撞只支持凸体，直接拿原始网格会把空心杯腔、夹爪 V 形
凹槽都填成凸包。`meshes/collision/` 里是 CoACD 生成的凸分解件，
`scene.xml` 用它们拼碰撞体：

| 对象 | 碰撞模型 |
|---|---|
| Str3D 空心杯 | 64 片凸分解（保留杯腔和外形） |
| 夹爪手指 | 每块 3~6 片，共 27 片（替换原来的单凸包） |
| 夹爪平板 | part_068/069 各 10 片，共 20 片（替换原来的薄盒子） |
| part4 工装 | 底板 5 片凸分解 + 底座上表面薄盒 + 立柱用 17 mm 圆柱 |
| 台面定位销 | 15 mm 圆柱（视觉仍是 19.5 mm） |

part4 立柱顶面还有一个小 body `part4_pin_marker`：free joint + equality
weld 固定在 part4 上，`FreeJointStatePublisherPlugin` 把它的位姿和 Str3D
一起发布，插入脚本直接读它，不写死工装位置。

摩擦策略：MuJoCo 的接触摩擦取两个 geom 的最大值，所以目标本体设 0.2
（杯腔能在销上滑动），手指设 5.0（夹持仍是大摩擦）；台面 1.0，销 0.05。

重新生成凸分解件（需要 `mujoco_ros2_control` 的转换 venv）：

```bash
source /opt/ros/humble/setup.bash
/opt/ros/humble/lib/mujoco_ros2_control/robot_description_to_mjcf.sh --install-only
source ~/.ros/ros2_control/.venv/bin/activate
python3 src/rm_robot_mujoco/scripts/decompose_collision_meshes.py
```

## 关键文件

| 文件 | 作用 |
|---|---|
| `mjcf/scene.xml` | 机械臂 + 夹爪 + 台子 + Str3D + part4 的 MJCF |
| `config/fixture_pose.yaml` | part4 位姿样例 |
| `config/object_pose.yaml` | 目标杯初始位姿样例 |
| `meshes/collision/` | CoACD 凸分解碰撞件 + `manifest.json` |
| `urdf/rm_robot_mujoco.urdf.xacro` | 复用 `rm_robot_description` 的几何，换 MuJoCo 硬件插件 |
| `launch/mujoco_moveit.launch.py` | MuJoCo + ros2_control + MoveIt + RViz |
| `config/mujoco_controllers.yaml` | `arm_controller` / `gripper_controller`（JTC） |
| `config/mujoco_plugins.yaml` | 自由关节位姿插件（Str3D + 立柱 marker）+ 磁铁 ExternalWrenchPlugin |
| `scripts/moveit_grasp_demo.py` | MoveIt 抓取/搬运/立柱插入演示 |
| `scripts/fast_place_demo.py` | 快速取放：拔销 → 抬起 → 平放到 (0.2, 0.3) 放置台 |
| `scripts/make_three_scene.py` | 生成三工位真实定位销场景（3 个托板/销/独立杯子） |
| `scripts/fast_place_three_pins.py` | 三个杯子依次从各自销上取下，放到三个固定位置 |
| `mjcf/scene_three_pins.xml` | 三工位场景（由 `make_three_scene.py` 生成，不要手改） |
| `launch/three_pins.launch.py` | 三工位 MuJoCo + ros2_control + MoveIt 启动 |
| `config/mujoco_plugins_three.yaml` | 三工位自由关节插件（3 个杯子 + pin marker） |
| `meshes/station/ore_station.stl` | 取矿站 STEP 转换后的二进制 STL（mm，13.8 万面） |
| `scripts/convert_step_to_stl.sh` | 取矿站 STEP → STL（gmsh） |
| `scripts/preview_ore_station.py` | 取矿站 + 六个径向杯子的离线 MuJoCo 预览 |
| `docs/ore_station.md` | 取矿站几何、六销尺寸、坐标变换与进度说明 |
| `scripts/decompose_collision_meshes.py` | 重新生成凸分解碰撞件 |

## 快速取放（fast_place_demo.py）

面向固定工位的快速流程：把杯子从台面定位销上取下、抬升，平放到
机械臂右侧 `(0.2, 0.3)` 的放置台上。放置台是 `scene.xml` 里的
`place_table`，台面高 0.15 m。

这个任务不需要 part4 工装，启动时把 part4 移远：

```bash
PART4_Y=2.0 ros2 launch rm_robot_mujoco mujoco_moveit.launch.py
# 另开终端
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_demo.py
```

也可以 `colcon build` 后：

```bash
ros2 run rm_robot_mujoco fast_place_demo.py
```

依赖（系统 Python，`fast_place_demo.py` 直接使用）：

```bash
/usr/bin/python3 -m pip install --user toppra
```

实现要点：

- 大范围移动用 IK + JTC（`_move_joints_jtc`），跳过 MoveIt 规划；
- 抓取、抬升、下降、退出用笛卡尔直线；
- MoveIt 只生成路径，执行前用 **TOPP-RA** 按速度/加速度约束重新做时间最优参数化；
- 夹爪张开/闭合与机械臂运动重叠，不再串行等待；
- 抓取时根据抓取相对位姿把杯子转到“杯轴水平”的平放姿态；
- 夹住后启用刚性夹持（`firm_grasp`），运动学锁定，不打滑；
- `simplify_solutions` 已关闭，避免后处理把无碰撞路径改成碰撞路径。

可调参数：

```bash
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_demo.py \
  --ros-args -p toppra_vmax:=3.0 -p toppra_amax:=20.0 \
             -p ik_speed:=3.0 -p cycles:=1
```

- `toppra_vmax` / `toppra_amax`：TOPP-RA 的关节速度/加速度上限；
- `ik_speed`：IK 转场的速度估计；
- `cycles`：连续取放轮数，每轮会把杯子放回销上、机械臂回 home。

实测（MuJoCo + MoveIt，当前场景）：

| 设置 | 结果 |
|---|---|
| v=3, a=20, ik=3 | 约 5.2 s（含启动） |
| v=5, a=30, ik=5 | 约 3.4–3.6 s（含启动），杯子误差约 4 mm，杯轴水平 |
| 连续第二轮（含回 home+复位） | 约 5.3 s/轮；单轮运动约 3.1 s |

注意：URDF/固件速度上限是 3 rad/s，v=5、a=30 只是仿真测试值；实机必须按真实速度和加速度上限设置，并重新验证跟踪和力矩。

## 三工位真实定位销（fast_place_three_pins.py）

`scene_three_pins.xml` 是三个真实工位：每个杯子都插在自己的定位销上，
托板/销/立柱都保留，杯子可以独立取下。场景由脚本生成，**生成后必须重装**，
因为 `three_pins.launch.py` 从安装目录取场景：

```bash
/usr/bin/python3 src/rm_robot_mujoco/scripts/make_three_scene.py
colcon build --packages-select rm_robot_mujoco
```

工位布局（y 相同，x 和高度不同，杯轴倾斜 0/60/120°）：

| 工位 | 目标中心 (m) | 倾斜 | 放置位 (m) |
|---|---|---|---|
| 1 | (-0.30, -0.50, 0.20) | 0° | (0.10, 0.20) |
| 2 | (0.00, -0.50, 0.35) | 60° | (0.30, 0.20) |
| 3 | (0.30, -0.50, 0.45) | 120° | (0.20, 0.40) |

三个放置位都在 `(0.2, 0.3)` 的 0.4 m × 0.4 m 放置台上，台面高 0.15 m。

```bash
ros2 launch rm_robot_mujoco three_pins.launch.py       # 带 GUI
# 另开终端
/usr/bin/python3 src/rm_robot_mujoco/scripts/fast_place_three_pins.py
```

实现要点：

- 切换目标后先等该杯子的新自由关节状态，避免拿上一个杯子（已放到台面）
  的旧位姿去抓取，否则杯子会被 `set_free_joint_state` 从销上瞬移过去；
- 抓取方位角在 −90°…90°（含 ±75°）里搜索，每个候选用当前位姿加 8 个固定
  随机种子做 IK 校验；执行时 `move_ik` 也会选离当前关节最近的合法分支；
- 120° 倾斜的第 3 个杯子只有 −75° 方位能同时满足 `joint2+joint3` 的耦合限位；
- 120° 杯口朝上，细销挂不住（会滑脱），所以在杯体最低点下面加了一块
  水平托板，杯子侧躺在托板上，销只做定位；
- MoveIt 的 `trajectory_execution.allowed_start_tolerance` 放宽到 0.05 rad：
  50 Hz 关节点更新下 0.01 rad 的默认值太紧，快速 IK 转场后会被判
  `CONTROL_FAILED(-4)`；
- 放置姿态要求腕部高于台面（plate z ≥ 0.20 m），否则会被台面碰撞挡住，
  杯子会在高处松手；
- 场景碰撞做了简化：手臂/手指不与杯子碰撞（刚性夹持由
  `set_free_joint_state` 完成）；工装托板/销只和杯子碰撞、不和手臂碰撞
  （三个大托板会卡住前臂）。杯子与托板/销/台面/地面的碰撞保持不变。

实测（headless，RTF≈1）：三个杯子分别约 5.3 s / 5.6 s / 7.8 s（含启动等待），
最终放置误差 3–4 mm，杯轴水平。

## 取矿站 STEP 导入（ore_station）

`取矿站(1).STEP` 的真实工装已经转成 `meshes/station/ore_station.stl`，
并完成几何分析和六杯径向布置的离线预览；**尚未接入实时 ros2_control 场景**。

关键测量（STEP 单位 mm）：

- 正面六个插销是**从中心向外辐射的六根径向臂**（不是中央轴向孔），
  每 60° 一根，方向角 28.5°…328.5°；
- 每根臂有直径约 90 mm 的轴肩（径向 72–100 mm）和直径约 32 mm 的细轴
  （伸到径向约 178 mm）；
- str3d 杯杯底凹槽套在轴肩上、杯口朝外，六个杯子呈放射状，互不干涉。

预览（不需要 ROS launch）：

```bash
/home/cheng/learn_ws/rl_grasp/venv/bin/python \
    src/rm_robot_mujoco/scripts/preview_ore_station.py
```

输出在 `docs/preview/`。完整的坐标变换、尺寸表、图片和下一步（实时场景接入、
朝下杯子的防滑脱、六目标取放）见 [`docs/ore_station.md`](docs/ore_station.md)。

移植到新电脑的完整说明（依赖、构建、运行、注意事项）见仓库根目录
[`README.md`](../../README.md)。

## 已知限制

- 立柱位置来自仿真器 marker，**没有视觉选物**：目标初始位置由
  `object_pose.yaml` 指定，动作是“抓 Str3D → 抬升 → 横移 → 套到 part4 立柱”。
- 台面定位销和 part4 立柱的碰撞圆柱比视觉网格略小（台面销 15 mm，
  part4 立柱 17 mm），给凸分解后的杯腔内壁留 1~4 mm 间隙，避免把杯子
  顶起来或在插入时咬死。
- 夹爪本体（gripper_base_link）仍用缩短的圆柱做碰撞占位；真正夹持
  接触的是已经凸分解的手指。夹爪平板已经换成凸分解网格。
- 机械臂视觉网格是 `rm_robot_description` 原始 STL 的减面版本
  （放在 `meshes/arm/`，每块约 3~6 万面）；MuJoCo 单个 mesh 上限 20 万面，
  原始 `link1/link2` 超限。
- MoveIt 的 planning scene 里目标用圆柱近似（半径 4 cm、高 15 cm），
  几何真值仍然由 MuJoCo 决定。

## 和 Gazebo 链路的关系

`rm_robot_bringup` 的 Gazebo 启动、`grasp_demo.py`、实机串口链路都没有改动。
MuJoCo 是并行的一套启动/配置，互不影响。
