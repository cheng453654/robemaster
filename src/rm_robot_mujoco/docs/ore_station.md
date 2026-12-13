# 取矿站 STEP 导入说明

本文记录把 `取矿站(1).STEP` 放进 MuJoCo 的几何分析、坐标变换和当前进度。
原始 STEP 不在仓库里（21 MB，来自 SolidWorks）；仓库里放了转换后的
`meshes/station/ore_station.stl`，没有 STEP 也能直接跑预览。

## 1. 源文件与转换

- 源文件：`取矿站(1).STEP`，STEP AP214，SolidWorks 2026 导出。
- 单位：**mm**；坐标带很大的装配偏移，包围盒约
  `x=10681..14000, y=5896..9118, z=-1838..-633`（3319 × 3223 × 1205 mm）。
- 曲面：4739 个（2105 Plane / 2105 Cylinder / 321 BSpline / 174 Cone / 34 Torus）。
- 转换工具：`gmsh`（4.8，带 OpenCASCADE）。

```bash
sudo apt install gmsh python3-gmsh
./scripts/convert_step_to_stl.sh "取矿站(1).STEP" \
    meshes/station/ore_station.stl
# 实际命令：
# gmsh 取矿站\(1\).STEP -2 -format stl -bin \
#      -o ore_station.stl -clmax 40 -clmin 10 -save_all
```

转换结果：约 **13.8 万三角面**、4.9 MB 二进制 STL。MuJoCo 里用
`scale="0.001 0.001 0.001"` 把 mm 换成 m。

## 2. 六个“插销”的真实几何

取矿站正面是一个六瓣圆盘；六个插销不是中央的轴向孔，而是**从中心向外
辐射的六根径向臂**，轴线都在同一平面（STEP 原生 `x≈13202 mm`）内，
每 60° 一根：

| 项目 | 数值 |
|---|---|
| 径向方向角（STEP 原生 y-z 平面） | 28.5°, 88.5°, 148.5°, 208.5°, 268.5°, 328.5° |
| 轴肩（套杯底的台阶） | 半径 ≈ 45 mm（直径 ≈ 90 mm），径向 72–100 mm |
| 细轴 | 半径 ≈ 16 mm（直径 ≈ 32 mm），径向 72–178 mm |
| 臂所在 STL x | ≈ 13202 mm |
| 中心圆 | 半径由六根轴线共同经过的中心确定 |

杯子的安装方式：

- 杯底（`str3d` 局部 +z）朝向销中心；
- 杯底的 8.5 cm 凹槽套在 90 mm 轴肩上；
- 直径 32 mm 的细轴穿过杯底中央孔，伸到杯腔内部（约到杯心）；
- 杯口（局部 -z）朝外，六个杯子沿各自的径向轴呈放射状。

这样相邻杯子的轴线天然成 60°，杯底在半径 100 mm 处、杯口在半径约
250 mm 处，**六个杯子不会互相干涉**。之前的错误做法是把杯子套在中
央那组轴向孔/环上（中心间距只有 73.6 mm），才会出现重叠。

## 3. 放进 MuJoCo 的变换

预览里用的变换（见 `scripts/preview_ore_station.py`）：

- 把 STEP 绕 z 转 **-90°**，让六个销朝向机器人（世界 +y）；
- 把销中心圆放到世界 `(0, -0.55, 0.45)`；
- 得到 body：

```xml
<body name="ore_station"
      pos="-8.17568 12.701 1.562"
      quat="0.7071068 0 0 -0.7071068">
  <geom type="mesh" mesh="ore_station" class="visual"/>
</body>
```

径向臂平面在机器人前方 `y=-0.5013 m`，销中心在 `z=0.45 m`。
六个杯子的杯心位置：

```text
x = 0.175 * cos(angle)
y = -0.5013
z = 0.45 + 0.175 * sin(angle)
```

杯子的旋转是绕 y 轴、角度 `-(angle + 90°)`，使杯底朝销中心、杯口朝外。

## 4. 预览脚本

不需要 ROS launch，直接用带 `mujoco` 的 Python：

```bash
/home/cheng/learn_ws/rl_grasp/venv/bin/python \
    src/rm_robot_mujoco/scripts/preview_ore_station.py
```

默认输出到 `src/rm_robot_mujoco/docs/preview/`（`overview.png`、
`ring.png`、`top.png`）。脚本会：

1. 读 `mjcf/scene.xml`，替换 `@RM@/@PKG@` 等占位符；
2. 把取矿站 STL 加到 MJCF；
3. 把六个 str3d 杯按上述径向姿态摆到销上；
4. 用 MuJoCo 离屏渲染三张图。

依赖：

```bash
pip install mujoco matplotlib
# EGL 不可用时：
MUJOCO_GL=glfw /path/to/python scripts/preview_ore_station.py
```

需要先构建工作区，让 `install/rm_robot_description/share/...` 存在；
也可以设 `RM_DESCRIPTION_DIR` 指向 `rm_robot_description` 的 share 目录。

预览图：

- `docs/station_overview.png`：取矿站 + 机器人全景（无杯子）
- `docs/station_ring.png`：正面的六销环
- `docs/station_cups_radial.png`：六个杯子按径向插好的最终姿态
- `docs/cup_sections.png`：str3d 杯子底部/杯口截面，用来说明尺寸

## 5. 当前状态与下一步

已完成：

- STEP 已用 gmsh 转成 MuJoCo 可加载的二进制 STL；
- 六个径向销的轴线、轴肩、细轴尺寸已从 STEP 量出；
- 已用离线 MuJoCo 渲染确认六杯按径向插入互不干涉。

**还没做**（下一步）：

1. 把取矿站和六个杯子接进实时 `ros2_control` 场景（不是离线预览）：
   工装网格只做视觉，六根轴肩/细轴用简单圆柱碰撞体；
2. 六个杯子建成带 free joint 的真实目标（碰撞网格可以用现有的
   str3d 凸分解，或按 6 杯数量做简化）；
3. 静置稳定性测试，重点看朝下的那根臂（268.5°）上的杯子会不会滑脱；
   可能需要摩擦/卡扣，或在轴肩处加一个小的限位台阶；
4. 把 `fast_place_three_pins.py` 扩展到六个目标，重新做 IK/方位角搜索
   和放置位规划。

## 6. 关键文件

| 文件 | 作用 |
|---|---|
| `meshes/station/ore_station.stl` | 转换后的取矿站网格（mm，13.8 万面） |
| `scripts/convert_step_to_stl.sh` | STEP → STL（gmsh） |
| `scripts/preview_ore_station.py` | 离线 MuJoCo 预览（工装 + 六杯） |
| `docs/station_*.png` | 预览图 |
