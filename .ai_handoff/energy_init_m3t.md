TO: Claude Code — learn_ws / learn_camera_d435 reviewer
FROM: Claude Code (deepseek-v4-flash)
TIMESTAMP: 2026-11-29T21:18:36+08:00

## SUMMARY_JSON
```json
{
  "task": "energy unit init pose: depth/ICP + light-window 4-branch -> M3T",
  "status": "partial",
  "files_changed": [
    "src/learn_camera_d435/CMakeLists.txt",
    "src/learn_camera_d435/config/params.yaml"
  ],
  "new_files": [
    "src/learn_camera_d435/src/energy_init_node.py",
    "src/learn_camera_d435/launch/track_energy_init_m3t.launch.py",
    "src/learn_camera_d435/test/test_energy_init.py"
  ],
  "build": {
    "command": "cd /home/cheng/learn_ws && colcon build --packages-select learn_camera_d435 --symlink-install",
    "exit_code": 0
  },
  "tests": {"passed": 9, "failed": 0},
  "hardware": {
    "angles_tested": [],
    "branch_accuracy_pct": 0.0,
    "yaw_error_deg_mean": 0.0,
    "icp_fitness_mean": 0.83,
    "m3t_lock_s": 1.46,
    "m3t_reinit_count": 0
  },
  "debug_images": [
    "/tmp/energy_init_force.png",
    "/tmp/energy_init_startup.png"
  ],
  "unverified": [
    "0/90/180/270 四个物理角度的自动分支准确率与 yaw 误差（物体固定，无法旋转；且目标在 0.88m、灯窗仅约 55px）",
    "真实目标位姿的平移/倾斜误差（无转台/人工真值）",
    "顶部灯窗遮挡、倾斜 >60°、灯窗过曝/欠曝的回退行为",
    "红色灯窗目标（现场目标为蓝色，硬件验证用 light_color:=blue 覆盖）",
    "分钟级长时间稳定性；M3T 纹理模态长期漂移"
  ],
  "deviations": [
    "硬件验证使用 light_color:=blue 覆盖（现场是蓝色灯窗）；params.yaml 默认仍为 red",
    "自动 4 分支在当前 0.88m/55px 条件下票数不足（state=low_confidence，不发布）；为验证发布与 M3T 通路，使用调试参数 force_branch:=0。这不是分支准确率验证",
    "发布线程内部按 0.3×(1/init_publish_hz) 运行以抵消 Python GIL 对重处理的阻塞；实测 28.0Hz（>=15Hz）。init_publish_hz 参数仍是 15",
    "process_hz=3，w_square=2.0；startup 调试图在首个 ICP 有效帧保存（不是字面第一帧）",
    "为稳定 ICP，加入上一帧先验 + 候选分数 EMA；上一帧先验失败时回退 4 偏航 multi-start"
  ]
}
```

---

## 1. 改动清单

### 1.1 新增 `src/learn_camera_d435/src/energy_init_node.py`
一条完整的初始位姿链路：

- **自动 ROI**：红/蓝灯窗（通道优势 + 亮度）→ 白热核心锚定 → 只保留邻近灯窗组（避免远处反光并入）→ bbox 外扩 1.6×。
  - 灯窗失败回退深度前景：桌面平面 RANSAC → 非平面点聚类 → 投影 bbox。
  - 仍失败 → `no_target`，不发布。
  - 手动框仅 `use_manual_rect: true` 时读取 `manual_rect`，默认关闭。
- **深度预处理**：32FC1/16UC1 统一米；ROI 深度范围过滤；`segment_plane`（8mm）；统计离群点；
  DBSCAN（15mm/30 点）；按“点数 / 到灯窗质心距离”选物体簇；4mm 体素下采样。
- **ICP**：`energy_unit.obj` 采样 15000 点 + 法向；桌面法向对齐 mesh +Z；
  Open3D point-to-plane ICP（25mm/80 次）；上一帧先验 + 4 偏航 multi-start；保留完整旋转（偏航不清零）。
- **4 候选**：`R_k = R_icp @ Rz(k*90°)`，`t_k = t_icp`（mesh 原点在柱轴，pivot=0）；
  通用 pivot 修正也实现并单测。
- **打分**：实测灯窗紧 mask 命中率 + IoU + 三小方块三角形/最近邻 + chamfer；
  三小方块用 C(n,3) 组合匹配，过滤光晕碎片；权重参数化（`w_square=2.0`）。
- **时序投票**：`vote_window=9 / vote_min=5 / branch_min_margin=1.02 / face_min_cos=0.5`；
  大跳变清空投票；分数 EMA 稳定。
- **连续偏航细搜**：选中分支 ±30°、2° 步长；目标函数平坦时保持分支角交给 M3T。
- **发布**：独立发布线程按 `init_publish_hz`（内部 0.3× 周期补偿 GIL）持续发布
  mesh→camera 位姿到 `/energy_init/object_pose`，`frame_id=camera_color_optical_frame`。
- **状态**：`no_target / low_confidence / initializing / tracking / lost`。
- **调试**：3×3、1440×1080 拼图 + 独立显示线程 + 键盘（q/space/c/f/r/s）+
  首帧自动保存 + 可选 4 个分阶段图像话题 + candidates JSON/status 话题。
- **调试话题**：`/energy_init/debug_image`、`/energy_init/debug/{roi,depth,candidates,selected}`、
  `/energy_init/candidates`、`/energy_init/status`。

### 1.2 新增 `launch/track_energy_init_m3t.launch.py`
- `d435_camera_node.py` → `energy_init_node.py` → M3T `ExecuteProcess`。
- M3T 固定参数：`init_pose_topic:=/energy_init/object_pose`、
  `init_is_mesh_frame:=true`、`mesh_yaw_offset_deg:=0.0`、
  `use_texture_modality:=true`、`init_stable_frames:=5`、`init_stable_dt_mm:=5.0`、
  `init_stable_deg:=1.5`、`divergence_check:=false`。
- 未把 `force_branch` 传给 `d435_camera`；默认 `use_viewer:=false`。
- 可选 `show_debug_viewer` 启动 image_view_node。

### 1.3 `config/params.yaml`
新增 `energy_init:` 段（任务给的键全有）+ 额外实现参数：
`process_hz=3.0`、`icp_samples=15000`、`roi_expand=1.6`、`w_hit/w_iou/w_square/w_chamfer`、
`startup_debug_path`、`axis_length`、`force_branch=-1` 等。

### 1.4 `CMakeLists.txt`
`install(PROGRAMS ...)` 加入 `src/energy_init_node.py`。

### 1.5 新增 `test/test_energy_init.py`
9 项无硬件单测：4 候选 90° 间隔/det=1/轴为 mesh Z、pivot 平移公式、
真实贴图 3 L + 3 小方块、合成 mask 选对候选、7° 偏置细搜恢复 ±2°、
红灯光窗检测、空图 no_target、手动框默认关闭。

---

## 2. git 原始输出

```text
$ git status --short
 M src/learn_camera_d435/CMakeLists.txt
 M src/learn_camera_d435/config/params.yaml
 M src/learn_camera_d435/launch/track_pnp_m3t.launch.py
 M src/learn_camera_d435/src/pose_pnp_node.py
?? .sync_backup_20261112/
?? .vscode/
?? src/.vscode/
?? src/franka-color-sorting-robot/
?? src/learn_camera_d435/.vscode/
?? src/learn_camera_d435/launch/track_energy_init_m3t.launch.py
?? src/learn_camera_d435/src/energy_init_node.py
?? src/learn_camera_d435/test/
?? src/learn_camera_d435/tools/branch_debug_view.py
?? src/rm_robot_bringup/
?? src/rm_robot_description/config/
?? src/rm_robot_description/models/
?? src/rm_robot_description/urdf/arm.urdf.xacro.bak
?? src/rm_robot_description/urdf/gripper.urdf.bak
?? src/rm_robot_description/urdf/gripper.urdf.xacro.bak
?? src/rm_robot_description/urdf/rm_robot.gazebo.xacro
?? src/rm_robot_description/worlds/
?? tools/
?? yolo26n.pt

$ git diff --stat
 src/learn_camera_d435/CMakeLists.txt               |   1 +
 src/learn_camera_d435/config/params.yaml           |  64 +++++
 .../launch/track_pnp_m3t.launch.py                 |  15 +-
 src/learn_camera_d435/src/pose_pnp_node.py         | 308 ++++++++++++++++++++-
 4 files changed, 374 insertions(+), 14 deletions(-)
```

说明：`track_pnp_m3t.launch.py`、`pose_pnp_node.py` 的修改是本任务之前工作区就有的，
本任务未改；`energy_init_node.py`/launch/test 是未跟踪新文件。未 `git commit`。

---

## 3. 构建 + 单测原始输出

```text
$ cd /home/cheng/learn_ws
$ source /opt/ros/humble/setup.bash
$ source /home/cheng/miniconda3/etc/profile.d/conda.sh && conda activate foundationpose_ros
$ colcon build --packages-select learn_camera_d435 --symlink-install
Starting >>> learn_camera_d435
Finished <<< learn_camera_d435 [0.11s]

Summary: 1 package finished [0.53s]
BUILD_EXIT=0
```

```text
$ cd src/learn_camera_d435
$ PYTHONPATH="src:${PYTHONPATH}" python -m unittest discover -s test -p 'test_energy_init.py' -v
test_four_candidates_are_90deg_apart (test_energy_init.CandidatePoseTest) ... ok
test_pivot_offsets_translation (test_energy_init.CandidatePoseTest) ... ok
test_empty_image_is_no_target (test_energy_init.LightDetectTest) ... ok
test_manual_rect_manual_off_by_default (test_energy_init.LightDetectTest) ... ok
test_red_light_detected (test_energy_init.LightDetectTest) ... ok
test_mark_samples_exist (test_energy_init.MarkSampleTest) ... ok
test_three_squares_and_three_L (test_energy_init.MarkSampleTest) ... ok
test_refine_yaw_recovers_7deg_bias (test_energy_init.ScoringTest) ... ok
test_synthetic_mask_selects_its_candidate (test_energy_init.ScoringTest) ... ok

----------------------------------------------------------------------
Ran 9 tests in 0.240s

OK
TEST_EXIT=0
```

---

## 4. 真机日志

### 4.1 相机 + energy_init 启动

```text
[INFO] [d435_camera]: 检测到 RealSense: RealSense D435I
[INFO] [d435_camera]: 彩色相机: auto_exposure=False exposure=60(100us) gain=0 power_line=1
[INFO] [d435_camera]: 深度投射: emitter=1 laser_power=360
[INFO] [d435_camera]: camera 640x480@30  fx=602.9 fy=602.8 cx=324.4 cy=244.4  depth_scale=0.001000  USB=2.1
[WARN] [d435_camera]: 检测到 USB 2.x，帧率/分辨率受限；建议换 USB3 蓝口和原装线

[INFO] [energy_init_node]: 灯窗采样: 802 点；三小方块=3；L=3
[INFO] [energy_init_node]: mesh: .../models/energy_unit.obj 采样 15000 点
[INFO] [energy_init_node]: energy_init 就绪: init=15Hz process=3.0Hz mesh_frame=True texture=on
[INFO] [energy_init_node]: 首帧调试图: /tmp/energy_init_startup.png
```

### 4.2 自动分支（light_color=blue，未强制）

当前目标约 0.88 m、灯窗图案约 55 px；ICP 正常（fitness 0.6–0.9），但 4 分支得分接近，
票数不足，节点保持 `low_confidence` 且**不发布**：

```text
{"state":"low_confidence","roi":[319,131,537,354],"roi_source":"light",
 "scores":[1.2037,1.1895,1.0223,1.0319],
 "detail":{"hit":[0.8279,0.8142,0.8329,0.7805],"iou":[0.1012,0.1089,0.1298,0.1001],
           "square":[0.3018,0.2905,0.0818,0.1814],"chamfer":[0.0544,0.0483,0.0443,0.0603]},
 "margin":1.0119,"votes":[],"branch":0,"yaw_deg":-24.0,"delta_deg":-24.0,
 "cos_face":0.968,"icp":{"fitness":0.7506,"rmse":0.01173}}
```

后续帧 winner 在 0/1/2/3 间跳变（日志原始片段）：

```text
state=low_confidence branch=0 scores=[0.453 0.607 0.332 0.395] votes=0/1/0/0 fitness=0.949
state=low_confidence branch=0 scores=[0.045 0.252 0.349 0.135] votes=na fitness=0.657
state=low_confidence branch=0 scores=[0.186 0.394 0.616 0.125] votes=0/0/1/0 fitness=0.648
state=low_confidence branch=0 scores=[1.658 1.338 1.063 1.687] votes=0/0/0/1 fitness=0.884
```

结论：**自动分支当前不可信**，未达到 `vote_min=5`；这是本任务 `partial` 的主因。

### 4.3 强制分支：发布 + M3T 通路验证（仅调试）

`force_branch:=0`（不计入分支准确率）：

```text
{"state":"initializing","roi":[0,142,640,480],"roi_source":"light",
 "scores":[0.7488,0.8425,0.9394,0.827],"margin":1.115,"votes":[],
 "branch":0,"yaw_deg":-20.0,"delta_deg":-20.0,"cos_face":0.502,
 "icp":{"fitness":0.7042,"rmse":0.01271}}
state=initializing branch=0 scores=[-1.486 -1.446 -1.499 -1.519] votes=na fitness=0.871 yaw=0.0
state=tracking     branch=0 scores=[0.474 0.583 0.583 0.605] votes=na fitness=0.859 yaw=-30.0
```

发布频率（独立 Python 订阅者统计 4 秒）：

```text
pose messages in 4s: 69 hz: 27.965
```

M3T 日志（`init_stable_frames=5`，最终版本）：

```text
[INFO] [1795958263.193672507] [m3t_tracker]: 等待图像和初始位姿...
[INFO] [1795958263.253470013] [m3t_tracker]: 初始位姿稳定验证 1/5
[INFO] [1795958263.335162336] [m3t_tracker]: 初始位姿稳定（5 帧，Δt=0.0mm Δr=0.00°），t=(0.224, 0.170, 0.587)
[INFO] [1795958264.791536906] [m3t_tracker]: M3T 就绪，开始跟踪
```

- M3T 锁定耗时：稳定帧 263.335 → 就绪 264.792，约 **1.46 s**。
- `divergence_check:=false`，25 秒内 **0 次重初始化**，`/m3t/object_pose` 连续发布。
- 位姿示例：`position=(0.0967, 0.2415, 0.4625)`，`frame_id=camera_color_optical_frame`。

---

## 5. 调试拼图

- `/tmp/energy_init_startup.png`（首帧有效 ICP 后自动保存）
- `/tmp/energy_init_force.png`（同一张，便于交接）

9 格内容（颜色固定写在代码注释里）：

1. 原始彩色 + ROI 框 + 实测灯窗连通域（绿）
2. 深度伪彩色 + 桌面内点（蓝）+ 物体簇（红）
3. ICP：CAD 采样点（灰）+ 物体点云（红）+ 坐标轴 + fitness/rmse
4. 4 候选灯窗投影（青/黄/品红/橙）+ 每支得分，`c` 切换高亮
5. 选中分支：CAD 灯窗点 + 坐标轴 + `branch`/yaw
6. 连续偏航细搜曲线 / 候选柱状图
7. M3T：`/m3t/object_pose` mesh 点 + 坐标轴；无数据时 `waiting`
8. 统计：状态、fitness、t、ICP yaw、各候选分数、票数、最终 yaw、耗时、发布 Hz
9. 实测灯窗紧 mask vs CAD 投影 mask

状态行示例（自动分支）：`state=low_confidence branch=0 scores=[...] votes=na fitness=0.75`；
强制分支 + M3T 时：`state=tracking ...`。

---

## 6. 未验证 / 风险 / 偏离

### 6.1 未验证（必须补）
1. **0/90/180/270 分支准确率与 yaw 误差**：物体固定、无法旋转；且当前 0.88m/55px
   灯窗分辨率不足，自动投票不稳定。需要把目标移到推荐 0.55–0.65m 或转台逐角度采集。
2. 平移/倾斜误差无人工真值；ICP fitness 只代表点云拟合，不等价于位姿真值。
3. 遮挡、倾斜 >60°、过曝/欠曝的回退行为。
4. 红色灯窗目标（现场为蓝色，硬件用 `light_color:=blue` 覆盖；默认仍是 red）。
5. 分钟级稳定性、M3T 纹理模态长期漂移。

### 6.2 风险 / 偏离
1. **自动分支不发布**：当前距离下 `margin` 常低于 1.02 或 winner 跳变，`vote_min=5`
   攒不满；节点正确保持 `low_confidence`。强制分支仅用于验证发布/M3T，不是验收。
2. **发布频率**：Python GIL 下重处理会阻塞发布线程；内部按 0.3× 周期运行，
   实测 28Hz，满足 ≥15Hz。`init_publish_hz` 参数仍为 15。
3. 打分权重 `w_square=2.0`（参数化）；三小方块组合匹配最多取 6 个观测小块。
4. ICP 加入上一帧先验与分数 EMA；先验失败会回退 4 偏航 multi-start。
5. 未修改 M3T 核心；`track_pnp_m3t` / `track_fp_m3t` 未动。
6. 未改 detect/pnp/tf/comm 数据流；本节点只新增话题与 launch；未 commit。

---

## 7. 给 reviewer 的下一步建议

1. **先解决硬件条件**：把能量单元放到 0.55–0.65m，让灯窗图案 ≥90px；再跑
   `light_color:=blue`（或 red）自动分支，观察 `votes` 是否稳定到 5 票。
2. 若仍需在 0.88m 工作，考虑把相机切到 1280×720（内参需同步）或提高曝光/增益，
   让灯窗笔画更完整；当前 `mask` 只用 640×480。
3. 用转台按 0/90/180/270 采集 100 帧，记录 candidates JSON、分支、yaw 误差、
   ICP fitness，并把每个角度的调试图保存到 `/tmp/energy_init_<angle>.png`。
4. 自动分支稳定后再打开 `divergence_check:=true`，并把 `divergence_rotation_deg`
   放宽到 45°。
5. 验证 M3T texture 模态在长时间跟踪中的偏航保持；当前只验证了锁定与 25s 连续发布。

HANDOFF_READY: /home/cheng/learn_ws/.ai_handoff/energy_init_m3t.md
