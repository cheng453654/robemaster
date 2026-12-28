# BIT_RM_eng_vision 学习计划

> 面向对象：战队内想做开发的同学（ROS2 会用基本用法、CV/ML 有经验）。
> 目标：能改算法、能调参、能加新功能、能排查链路问题，而不只是看懂。
> 记录时间：2026-09。基于对全仓库源码的函数级精读制定。

## 项目本质（30 秒版）

一条**工程机器人视觉链路**：相机取流 → 共享内存零拷贝传帧 → YOLO-Pose 双目标检测（pillar / exchange）→ PnP 位姿解算 → IMU 融合 + 世界系变换 → UART 发给电控。**长度一律 mm、角度一律 deg**。

它是最好的"战队列学习"范本，不是因为算法前沿，而是因为**工程范式极其规整**，学会后能迁移到队内任何新视觉任务：

| 范式 | 体现在哪 |
|---|---|
| Node / 算法层分离 | `detect_roi.py`、`pnp_solver.py`、`transform.py`、`protocol.py` 是纯算法，零 ROS 依赖可单测；节点只管 I/O 与调度 |
| 配置驱动 | 所有参数外置到各包 `config/*.yaml`，改参数不改代码 |
| 双环境配置解析 | `load_config` 一律"源码树 config 优先 → install share 目录兜底" |
| 零拷贝 + 无锁 | `shared_frame.py` 用共享内存 + seqlock 奇偶序号 |
| 懒加载 / 断线自愈 | 模型首次推理才编译；camera watchdog、UART 重连、reader reconnect |
| 位域协议 | 11 点可见性 + 有效位打包进一个 UInt32 |

依赖关系一句话：`camera/virtual → detect → pnp → tf → comm`（UART 到 MCU），标定是旁路。`_1`=right、`_2`=left。

---

## 学习路线图

```
Phase 0  让系统跑起来           1 天     建立"能跑"的信心 + 熟悉工具
Phase 1  一帧图像的一生（通读）  1–2 天   把 6 个包的代码按数据流串起来
Phase 2  算法深潜(按需深入)      3–5 天   每个模块原理+实现+坑
Phase 3  两套标定链路            2–3 天   内参标定 + SO(3) 安装角标定
Phase 4  战队开发实战(核心)      持续     4 档难度练习，由调参到加功能
Phase 5  排错与工程素养          穿插     学会自己定位"链路断了卡在哪"
附录 A   外部学习资源（相机/标定/打光） 按需    源码里学不到的硬件与成像原理
```

---

## Phase 0 — 让系统先跑起来（半天~1天）

**动手前先补一个资源缺口**：virtual 回放需要视频，而 `src/assets/videos/` 现在只有 README。把演示视频拷过去：

```bash
cp docs/assets/demo_single_arm_lab.mp4 src/assets/videos/3.mp4
```

然后确认运行环境、编译、跑测试：

```bash
# 1) 确认依赖就绪（模型 best.xml/.bin 已在位，无需下载）
colcon build                    # 编译 10 个包
source install/setup.bash
# 2) 一键跑 44 项单测 —— 这是全仓库的"回归基线"，以后每次改代码都跑它
bash scripts/run_tests.sh
```

**把 `config/pipeline.yaml` 改成 virtual + 关掉 comm**，跑起来看数据流：

```yaml
camera_source: virtual   # 无相机也能跑
comm: false              # 无电控可关
foxglove: true
```
```bash
./start.sh
```

**同时开 3 个终端做"观测练习"**（这是建立系统感最快的方式）：
- `ros2 topic list` 看全部话题
- `ros2 topic echo /detect/poses_and_bboxes --once` 看检测 JSON
- `ros2 topic echo /pnp/pose_1 --once`、`/pnp/point_mask --once`、`/world/object_rpy_1 --once` 对比各层输出
- `ros2 run rqt_graph` 或开 Foxglove（`ws://localhost:8765`）看拓扑

**要搞懂的东西**：打开 `start.sh`，回答"脚本怎么解析 pipeline.yaml？按什么顺序启动节点？日志写哪？Ctrl+C 怎么清理？为什么 recorder 不在 PIDS 里？"

**验收**：44 项测试全过；`ros2 topic echo` 能连续看到 `detect → pnp → tf` 每层消息；日志出现在 `log/runtime_virtual/latest/`。

---

## Phase 1 — "一帧图像的一生"（沿数据流通读 6 个包）

这一步不做别的，就是**跟着一帧图像从相机走到串口**，每过一个节点回答三个问题：**输入是什么格式 / 它做了什么 / 输出变成什么**。每个模块同时读 `.py` 和同包 `config/*.yaml`（配置=你理解算法的入口）。

| 顺序 | 读什么 | 这一站的关键理解 | 观测点 |
|---|---|---|---|
| 1 | `shared_frame.py` + `qos.py` | seqlock 奇偶序号无锁读写、`frame_ready` 只发 UInt64 序号、QoS 为什么用 BEST_EFFORT+depth1 | 测试 `test_shared_frame.py` 就是规范 |
| 2 | `virtual_camera_node.py`（真机再读 `camera_node.py`） | 生产者怎么写 shm、CameraInfo、去重与 watchdog | |
| 3 | `detect_roi.py` + `detect_node.py` | letterbox 预处理、模型输出解码、JSON 消息结构、单例懒加载 | `echo /detect/...` 对照 JSON 字段 |
| 4 | pnp 五个算法文件 + `pnp_node.py` | keypoint→3D 映射、配对、滑窗滤波、solvePnPRansac、bit mask | `echo /pnp/point_mask`，用 Python 拆位看含义 |
| 5 | `transform.py` + `tf_node.py` | OpenCV 系→右手系矩阵、`p=R·(p+d)+t`、IMU 融合、hold-last | `echo /world/object_rpy_1`（XYZ mm + RPY deg） |
| 6 | `protocol.py` + `comm_node.py` | 帧格式/校验和、0x02/03 流控、mask→0x04、IMU 0x05 | 对照协议文档 |

**必读配套文档**：`docs/双目标链路与串口协议.md`——整个系统"对外的合同"，也是以后和下位机同学沟通的依据。

**相机硬件知识**：本 Phase 只回答"代码怎么用相机"，不回答"这些参数**为什么**这么设"。后者在 **附录 A.1**（曝光/增益/帧率/白平衡）和 **附录 A.6**（MVS 参数树动手实验）。

**交付**：自己画一张**完整的消息/话题图**（每层话题名、类型、关键字段、频率），并写一段"一帧图像的一生"（从帧序号发布到 UART TX，中间每层的延迟点在哪）。这张图就是你的"系统地图"。

---

## Phase 2 — 算法深潜（有 CV 底子，重点放"代码怎么落地"）

不用每个都通读，按之后要改的方向挑。每块标注了"最值得抠的实现细节"和"已知的坑"（这些坑比正确代码更能教东西）。

### 2.1 检测：YOLO-Pose
- 读 `detect_roi.py` 的 preprocess / detect_all_poses_and_bboxes（约 L98-169）：letterbox 的 scale/pad 计算、逆变换、输出行 `[x1,y1,x2,y2,score,class,12×(x,y,score)]` 解码。
- 12 关键点语义、每类各用哪几个（`CLASS_KEYPOINT_INDICES`）。
- 模型来源：HKUST `yolopose/v11.02`（OpenVINO FP16），`RM26_engineer_exchange_model/yolopose`。
- **坑**：单例懒加载（`_ensure_initialized`）——模型文件在才编译，理解它为什么让单测无需权重。

### 2.2 PnP 解算（队内必会，重点）
- `world_points.yaml`：**11 个 3D 点就是这套系统的"物体模型"**——改目标尺寸只改 yaml 不改代码。
- `pnp_solver.py`（约 L75-152）：`solvePnPRansac`(SQPnP) → `solvePnPRefineLM` 两段式、RANSAC 四个参数含义。
- **两个值得亲手验证的坑**（读懂它=读懂了 OpenCV 语义）：
  1. `inliers` 返回的是 **N×1 的 0/1 mask 不是下标**——`pnp_solver.py:130-136` 用 `len(inliers)` 当内点数、用 `astype(int)` 做 fancy index，都是有语义偏差的写法。改成布尔掩码试试效果。
  2. `useExtrinsicGuess=True` 但没传初值，实际没起"猜测外参"作用（冗余参数）。
- `keypoint_mapping.py`：可见性 mask 的 bit0-3 pillar / bit4-10 exchange 布局。
- `test_keypoint_mapping.py` 把位图规范写死了，改布局必挂测试——这就是"测试当规范"。

### 2.3 双目标配对 + 滑动窗口滤波
- `double_detect.py`：同组判定（灯条横跨柱体 or IoU）、`2p+2e` 等各分支、左右槽位按图像 x 分配、单目标归 right、**不跨帧跟踪**。
- `filter.py`：per-keypoint deque + 陈旧点清理。**改 `pnp.yaml` 的 window_size/min_points 立刻能感受抖动的 trade-off**。

### 2.4 坐标系变换 + IMU（数学最硬的一块）
- `transform.py:14-18`：`R_CV_TO_RH` 矩阵怎么把 `(右,下,前)` 变成 `(前,左,上)`，逐列验证。
- `tf_node.py:209-245`：变换链全展开。**项目最大的理解难点在 `tf_node.py:234` 那句注释"xyz 与 rpy 坐标系不统一"**：位置用 `R_obj_in_world`，姿态输出却多右乘一个绕 Y -90° 的 `R_y`（末端坐标系对齐逆解）。把 5 步拆开重推一遍。
- IMU 融合本质：欧拉角分量相加 → ZYX → 旋转矩阵，无四元数插值；`imu_*_offset` 和 `camera_default_*` 两套参数**不可混用**。
- **hold-last 同步模型**：不是按时间戳对齐，是"共享最新 `_R_cw`，谁到谁用"，IMU 断流保持最后姿态、永不回退（`tf_node.py:157-183`）。
- 四元数/欧拉互转的 gimbal lock 分支（`rotmat_to_euler`）。

### 2.5 串口协议
- `protocol.py`：帧头 `0xA5` 尾 `0x5A`、checksum=payload 求和、小端、`0x01` 双位姿 57B / `0x04` mask 9B / `0x05` IMU 21B。
- **顺序陷阱**：ROS 侧 `_pose_values` 把 `(x,y,z, orientation.z, .y, .x)` 即 **XYZ/Yaw/Pitch/Roll** 顺序填进 payload（`comm_node.py:283-292`）。
- `comm_node.py`：单线程定时器轮询收发、字节流帧同步（找 `0xA5`、等 length）、UART 自动重连、0x02/03 启停 `_should_send`。

---

## Phase 3 — 两套标定（要不要做看你是否碰硬件/精度）

- **内参标定**（`charuco_calibration_pkg`）：在线节点 S 采合格帧 → C/Q 标定；**离线 CLI 是重点**——对已有图片目录重跑标定可复现/调参（`ros2 run charuco_calibration_pkg offline_calibration <目录>`）。值得抠的是 `calibration.py:172-227` 的**中位数+MAD 鲁棒剔异常视图**（比均值±3σ 稳健）。
- **安装角标定**（`camera_mount_calibration_pkg`，理解 SO(3) 的好教材）：A 点定转轴方向(2DOF)、B 点定绕轴角(1DOF)，`calibration_math.py` 纯数学零依赖。核心安全设计是 **Trial 锁存 + fail-closed**（没有真实 UART TX 就不接受）。
- **演示工具**：`ros2 run camera_mount_calibration_pkg so3_visualization --show` 交互看轴角几何，比读公式直观得多。还有它的 README。
- 关键设计：标定节点**不改 tf_node**，而是用 `pose_transform.py` **镜像**正式链路公式——"不污染生产代码"的范本。

**理论补强**：**附录 A.3** 有 Cyrill Stachniss 讲 Zhang's Method 的完整一课——**那正是 OpenCV `calibrateCamera` 背后的算法，而 ChArUco 标定是它的扩展版本**。看完能回答三个现在只能凭感觉的问题：为什么要换多个角度拍、为什么要求标定板覆盖画面各个区域、重投影误差到底在衡量什么。

---

## Phase 4 — 战队开发实战（按目标，这是主线）

每个任务都给了"为什么做"——全部对应 README §9 RoadMap 或真实的战队需求。**每个任务做完都要 `bash scripts/run_tests.sh` 确认没破坏回归基线**。

### L0 — 只改配置，感受参数（0.5 天）
在 `detect.yaml`、`pnp.yaml`、`tf.yaml` 里做实验，观察 `ros2 topic echo` 变化：
- 把 `conf_threshold` 从 0.9 降到 0.5 → 误检 vs 漏检
- 改 `filter_window_size`(3→10) 和 `min_points`(4→2) → 抖动 vs 延迟
- 改 RANSAC `iterations`/`reprojection_error` → 鲁棒性 vs 耗时
- 改 `imu_yaw_offset_deg` → 世界系输出整体偏转

**要悟到**：这套系统的"调参"90% 不需要动代码，是给战队新人的第一课。

### L1 — 小步改代码（1~2 天/题）
1. 给 `visualization.py` 加画"PnP 轴线/重投影点"，直接在检测窗口里看到解算质量。
2. 实现 **跨帧槽位跟踪**（README RoadMap 明确痛点）：现在双目标退化为单目标时剩余目标直接跳回 right，槽位会抖。在 `double_detect.py`/`pnp_node.py` 加轻量 ID 保持。
3. 在 `filter.py` 里把均值改成**带噪声方差加权**或中值，对比 pnp 输出稳定性。
4. 改 `world_points.yaml`：如果车换了新的 exchange 模型，量出 3D 点改进去，验证 PnP 仍稳定（**这就是"换结构不动代码"的实战**）。

### L2 — 加"需求型"功能（2~3 天/题，最接近真实任务）
1. **加一个新协议命令**：比如 `0x06` 上报状态。改 `protocol.py` + `comm_node.py`，并仿照 `test_protocol.py` 补编解码测试。
2. **端到端延迟 profiling 节点**（RoadMap 项）：每层消息带 `header.stamp`（帧 `timestamp_ns`），写个旁路节点订阅 `frame_ready`+`/detect`+`/pnp/pose_1`，算各段延迟并打印——这会让你彻底理解 timestamp 贯穿链路的用法。
3. **换模型 / 双阶段流水线**（RoadMap"模型迭代"）：模型仓里除单阶段 `yolopose/v11.02` 外，还有两阶段方案 `yolo/v10.12`(检框)+`litehr`(热力图关键点)。在 `detect_roi.py` 旁加一条两阶段推理路径，对比精度/速度。这是最接近"明年换新模型"的任务。

### L3 — 性能与稳定性方向（长期）
- OpenVINO `device: AUTO/GPU`，`detect.yaml` 一行切换；GPU/NPU 评测。
- **detect-pnp 多线程流水线**（现在单线程串行）——先做 L2 的 profiling，找到瓶颈再动。

### L4 — 测试是你的"安全网"
- 读任意一个 `test_*.py`，看懂"用标准库 unittest + `python3` 直跑、算法层才测、节点层不测"的哲学。
- 给 L1/L2 的新代码补测试，模仿 `test_double_detect.py` 的风格（构造纯数据→断言行为）。

---

## Phase 5 — 排错与工程素养（贯穿，遇到再查）

链路出问题时按"图"定位是第几层断的：
- **没有帧**：先查 camera/virtual 进程日志；共享内存残留会导致 create 失败（writer 会 unlink 重建，`shared_frame.py:58-74`）；序号回绕时 detect/recorder 靠 `reconnect()` 自愈。
- **跨进程共享内存坑**：Python 3.10 的 `resource_tracker.unregister`（`shared_frame.py:146-148`）——真实验证过的坑。
- **检测不出 / 位姿乱跳**：L0 调参与 Phase 2 的坑排查。
- **TF 方向/坐标错**：回到 `tf_node.py:209-245` 的 5 步，拿一组已知数据手算验证。
- **串口**：对端要用 `minicom`/串口助手看原始字节，对照协议文档逐字节验。
- 日志都在 `log/runtime_*/latest/`；`ros2 topic echo`/`ros2 run rqt_graph` 是你的主工具。

---

## 建议节奏与自检

| 周次 | 内容 | 验收 |
|---|---|---|
| 第 1 周 | Phase 0 + Phase 1 | 画出完整话题图；能口头讲清"一帧的一生" |
| 第 2 周 | Phase 2（2.2 PnP、2.4 变换优先）+ Phase 3 内参标定 | 能在代码里指出每个关键公式对应行；跑通离线标定复现 |
| 第 3 周 | Phase 4 的 L0 + L1 | 调参有体感；完成 1 个 L1 题目并补测试 |
| 第 4 周起 | Phase 4 的 L2/L3 + 按战队任务选做 | 每个任务：单测全过 + virtual 回放验证 + 能讲清改动影响面 |

**贯穿始终的铁律**：每改一次代码 → `bash scripts/run_tests.sh`；每加一个消息 → 先画清楚它对下游的影响；改协议 → 先通知下位机同学（协议不向后兼容）。

---

## 文件定位速查

| 层 | 路径 |
|---|---|
| 共享内存库 | `src/shared_image_pkg/shared_image_pkg/shared_frame.py`、`qos.py` |
| 相机（真机/虚拟） | `src/camera_pkg/camera_pkg/camera_node.py`、`daheng_camera.py`；`src/virtual_camera_pkg/virtual_camera_pkg/virtual_camera_node.py` |
| 检测 | `src/pose_detect_pkg/pose_detect_pkg/detect_roi.py`、`detect_node.py`、`visualization.py` |
| PnP | `src/pnp_solver_pkg/pnp_solver_pkg/`（pnp_solver / keypoint_mapping / double_detect / filter / pnp_node）|
| 变换 | `src/tf_pkg/tf_pkg/transform.py`、`tf_node.py` |
| 通信 | `src/comm_pkg/comm_pkg/protocol.py`、`comm_node.py` |
| 录制 | `src/recorder_pkg/recorder_pkg/` |
| 内参标定 | `src/charuco_calibration_pkg/charuco_calibration_pkg/` |
| 安装角标定 | `src/camera_mount_calibration_pkg/camera_mount_calibration_pkg/` |
| 资源包（模型/视频路径） | `src/assets/` |
| 总配置 / 启动 | `config/pipeline.yaml`、`start.sh`、`start_mount_calibration.sh` |
| 协议文档 | `docs/双目标链路与串口协议.md` |
| 测试入口 | `scripts/run_tests.sh`、`src/*/test/` |

---

# 附录 A — 外部学习资源（相机成像 / 标定 / 打光）

本仓库的 **Phase 1（相机节点）** 和 **Phase 3（标定）** 涉及**相机硬件与成像原理**，而这部分知识在项目源码里**学不到**——代码只体现"用了什么参数"，不解释"参数为什么这么设"。本附录补这一块。

按"先看哪个"排序，每条标注它解决什么具体问题。

## A.1 相机参数到底在干什么 ★先看这块

**《机器视觉开荒计划》B站系列**（搜标题，BV1Zs4y117C2）
硬件篇目录与 `src/camera_pkg/config/camera.yaml` 几乎一一对应：

| 讲次 | 内容 | 对应本项目 |
|---|---|---|
| 第 04 讲 | 卷帘曝光 vs 全局曝光 | 海康相机的快门类型 |
| 第 05 讲 | **相机的亮度要如何调节——曝光和增益是什么** | `exposure_us` / `gain` |
| 第 06 讲 | **帧率和曝光时间的关系** | `fps: 200` 与 `exposure_us: 3000` 的硬约束 |
| 第 07 讲 | **白平衡** | ★ `wb_mode: continuous` 的坑（见 A.5） |
| 第 08 讲 | 分辨率和位深 | `width` / `height` / `binning` |
| 第 09 讲 | 相机和镜头接口 | USB3 / GigE |

**《2D机器视觉选型（相机-镜头-光源）》**（BV1pHW4z4EYd）
含"曝光和曝光方式""相机白平衡""相机 Gamma 矫正""**海康镜头选择**"——最后一项本项目尚未涉及，但换了镜头就会用到。

**The Imaging Source 工业相机摄影指南**（中文，20 分钟能读完）
<https://www.theimagingsource.com/zh-hans-cn/support/knowledge-base/gong-ye-xiang-ji-she-ying/>

厂商视角，短小实用。两条核心结论先记住：

> 增益本质是传感器上的线性模拟放大器，**增益越高噪声越多，应尽量避免使用增益**；建议优先增加曝光时间来提升图像亮度。
>
> 尽量**关闭自动曝光、自动增益、自动白平衡**，改为手动调整，以获得稳定成像。

## A.2 成像原理（理论最正的一套）

**Shree Nayar《First Principles of Computer Vision》**（Columbia，YouTube 官方频道 + Coursera 专项）
看其中的 **"Camera and Imaging"** 模块：

- 针孔相机与透视投影（`x_i = f·x_c/z_c`——本项目标定公式的源头）
- 镜头的引入：焦距、F 数、**散焦模糊**、景深
- 镜头缺陷（对应 `camera_info.yaml` 里的畸变系数 D）
- 广角/鱼眼相机

**为什么值得优先看**：它把相机当**物理器件**讲，而不是当黑盒。看完你会明白为什么畸变是径向的、为什么画面边缘会糊——这些在项目代码里都只是"要填的参数"，它解释这些参数**为什么长这样**。

相关：[Columbia 课程页](https://plus.columbia.edu/content/camera-and-imaging) · [课程笔记](https://github.com/amineboucenna/First-Principles-Computer-Vision-Specilization)

## A.3 标定（直接对应 Phase 3）

**Cyrill Stachniss（波恩大学）Photogrammetry I & II**
课程主页（含课件 PDF）：<https://www.ipb.uni-bonn.de/photo12-2021/>

按顺序看这四集：

1. [Camera Intrinsics and Extrinsics](https://www.youtube.com/watch?v=ND2fa08vxkY)
2. [Mapping the 3D World to an Image](https://www.youtube.com/watch?v=nRVuLFQ_Bng)
3. [Intrinsic Camera Calibration](https://www.youtube.com/watch?v=26nV4oDLiqc)
4. ★[**Camera Calibration using Zhang's Method**](https://www.youtube.com/watch?v=-9He7Nu3u8s)

★ 第 4 集是重点：**Zhang's Method 就是 OpenCV `calibrateCamera` 背后的算法**，而本项目做的 ChArUco 标定是它的扩展版本。看完能回答三个目前只能凭感觉的问题：为什么要换多个角度拍、为什么要求标定板覆盖画面各区域、**重投影误差到底在衡量什么**。

他另有 **"5 Minutes with Cyrill"** 短系列，每个概念 5 分钟讲完，适合碎片时间。

## A.4 打光（本项目完全未覆盖）

**VM 机器视觉工程师初级认证教程**（BV1R1421r7cC，海康 V 社区官方教程转载）
含【光源】基础概念介绍 + 【光源】**打光选型及案例分析**，是中文教程里最系统的一块。

**OPT（奥普特）《机器视觉光源选型手册》**（免费 PDF，国内行业事实标准）
讲透环形光 / 同轴光 / 背光 / 条形光 / 暗场各自适用什么场景。其中**同轴光专门对付高反光平面**。

⚠️ **看的时候要打折——本项目场景与教程案例差异很大**

中文机器视觉教程**绝大多数是工业质检方向**（Halcon + 传送带 + 静止工件），典型任务是"这个瓶盖有没有缺陷"。本项目是**远距离 + 高速运动 + 特定颜色目标 + 实时位姿解算**，更接近**体育转播的追踪拍摄**。

- ✅ 曝光/增益/帧率/白平衡这些**基础概念通用**，放心学
- ⚠️ 打光案例（瓶盖、卡簧、拨码开关）**参考价值有限**——它们都是"近距离 + 静止 + 可控光照"，本项目根本没法布那样的光。真正该找的是"远距离补光"和"抗环境光干扰"，那更接近安防监控与体育摄影的思路

## A.5 给 `camera.yaml` 的三条具体建议

学完 A.1 后可以立刻动手验证：

| 参数 | 现在 | 建议 | 理由 |
|---|---|---|---|
| `wb_mode` | `continuous` | → `once` | 消除输入相关的颜色漂移（见下） |
| `gain` | `16.0` | 先别加，优先**补光** | 16dB ≈ 6.3× 已不小；补光无代价，增益有代价 |
| `exposure_us` | `3000.0` | 姿态抖动大 → 试 `1500` + 把灯加亮 | 3ms 曝光在 3m/s 相对速度下模糊约 6.7% |

★ **为什么 `wb_mode: continuous` 要改掉**

自动白平衡是**输入相关**的——画面里出现大片红（装甲板糊满屏幕、红色队服、红色灯带），算法会判断"整个画面偏红"，于是**把红色压下去**。结果是同一个装甲板，背景不同时红色深浅就不一样。

本项目的检测是 **YOLO + OpenVINO**（不是 HSV 颜色阈值），所以危害不是"阈值飘"，而是**模型的训练分布被喂进没见过的颜色** → 置信度抖动 → 表现为"有时检测到有时检测不到"，而且**换场地、换批灯就复现不出来**。

★ **曝光与增益是耦合的**

缩曝光必然变暗，必须用光补回来。这两个参数要**一起动**——单改一个只会得到一个更暗或更糊的图。

参考量（fx=1281px，小装甲板 135mm）：

| 距离 | 板宽 | 曝光 | v=1m/s | v=3m/s | v=6m/s |
|---|---|---|---|---|---|
| 3m | 58px | 1ms | 0.4px | 1.3px (2.2%) | 2.6px (4.4%) |
| 3m | 58px | **3ms**（当前） | 1.3px | **3.8px (6.7%)** | 7.7px (13.3%) |
| 6m | 29px | 3ms | 0.6px | 1.9px (6.7%) | 3.8px (13.3%) |

## A.6 零成本实验室：MVS 客户端的参数树 ★

**上面所有视频加起来，不如这一件事**：打开海康 MVS 客户端 → 找到设备属性树。

- 把曝光从 1000µs 拖到 10000µs 再拖回来 → 看运动模糊怎么长出来
- 把增益推到 24dB → 看噪点怎么冒出来
- 把白平衡从 `continuous` 切到 `off` → 看颜色怎么被冻住

MVS 里能直接看到每个参数的**取值范围**——这正是 `camera_node.py` 里 `_log_capabilities()` 在程序里打印的东西。

★ **顺序别搞反**：先拖滑块看到现象，再看视频/文档解释为什么。**验证过的经验才是自己的，读来的只是别人的。**

## A.7 建议的观看顺序

```
本周（先解决手头问题）:
  ① 开荒计划 第 05、06、07 讲        ← 半天，覆盖 camera.yaml 里 80% 的疑问
  ② The Imaging Source 那篇指南      ← 20 分钟
  → 然后回去改 wb_mode，重新推一遍曝光/增益的取舍

接下来（补理论）:
  ③ Shree Nayar 的 Camera and Imaging 模块   ← 成像原理，约 10 小时
  ④ Cyrill 的 Zhang's Method 那一课          ← 理解 Phase 3 正在做的标定

有空再补:
  ⑤ VM 认证教程的光源打光部分
  ⑥ 2D 选型里的镜头 / 海康部分
```

①②**当天就能看完并且直接能用**；③④属于"看完之后会发现自己之前的很多操作都是知其然不知其所以然"的那种课。
