# m3t_ros

M3T（DLR 的多模态模型跟踪器）的 ROS 2 桥接节点。订阅相机彩色/深度图和
初始位姿，运行 region + depth + texture 三个模态的 6D 跟踪，发布物体位姿。

由 `learn_camera_d435` 的 `track_pnp_m3t.launch.py` / `track_fp_m3t.launch.py`
启动（用 `ExecuteProcess` 直接跑二进制，不是 colcon 包，colcon 会忽略本目录）。

## 依赖

- ROS 2 Humble（rclcpp / sensor_msgs / geometry_msgs / cv_bridge）
- OpenCV 4、Eigen 3、GLEW、GLFW 3、OpenGL、OpenMP、realsense2
- M3T 预编译库：`<M3T_ROOT>/include` + `<M3T_ROOT>/build/src/libm3t.a`

## 构建

```bash
source /opt/ros/humble/setup.bash
cd src/m3t_ros
mkdir -p build && cd build
env -u LD_LIBRARY_PATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  cmake .. -DM3T_ROOT=/path/to/m3t \
           -DPython3_EXECUTABLE=/usr/bin/python3
make -j$(nproc)
```

两个坑：

- 必须清掉 conda 的 `LD_LIBRARY_PATH`，否则链接会撞上 conda 自带的
  libcurl/netcdf（`curl_easy_strerror@CURL_OPENSSL_4` 之类）
- 必须指定 `Python3_EXECUTABLE`，否则 CMake 会找到 conda 的 python，
  `ament_package` 导入失败（`ModuleNotFoundError`）

产物默认路径是 `src/m3t_ros/build/m3t_ros_node`，launch 的 `m3t_bin`
参数默认指向 `/home/cheng/m3t_ros/build/m3t_ros_node`，换机器时用
`m3t_bin:=...` 覆盖。

## 话题

| 方向 | 话题 |
|---|---|
| 订阅 | `/camera/color/image_raw`、`/camera/depth/image_raw`、`/camera/color/camera_info` |
| 订阅 | `/pnp/object_pose`（或 `/foundationpose/object_pose`）作为初始位姿 |
| 发布 | `/m3t/object_pose` |

## 主要参数

| 参数 | 说明 |
|---|---|
| `body_yaml` | M3T Body 配置（mesh 路径、单位、body_id） |
| `model_dir` | region/depth 模型 `.bin` 目录，首次运行自动生成 |
| `mesh_yaw_offset_deg` | 物体系 → mesh 系的绕 z 偏置（0/90/180/270） |
| `pnp_origin_height_m` | PnP 原点（连接处）在 mesh 里的高度，默认 0.017 |
| `use_texture_modality` / `texture_standard_deviations` | 纹理模态开关与残差标准差（默认 [4,2] px） |
| `region_model_points` | 区域模型表面点数（默认 2000，越大越准、模型文件越大） |
| `depth_n_points_max` / `depth_standard_deviations` | 深度模态点数和残差标准差 |
| `init_stable_frames` / `init_stable_dt_mm` / `init_stable_deg` | 初始位姿稳定门槛 |
| `divergence_*` | 跟踪中与 PnP 偏差过大时自动重初始化 |

## 模型文件

首次运行会在 `model_dir` 生成：

- `energy_unit_region.bin`（默认 2000 点，约 740 MB）
- `energy_unit_depth.bin`（800 点）

换 `region_model_points` 后需要删除旧的 `.bin` 重新生成，生成期间启动会
多花 1–3 分钟。

## 已知限制

- 本物体柱轴方向接近轴对称，region 只看轮廓、depth 轴对称，**绕柱轴的
  偏航主要靠纹理模态和外部初始位姿**；初始位姿的朝向必须由 PnP 的分支
  投票给出（见 `pose_pnp_node.py`）。
- ARM（Jetson）上需要重新编译，并建议 `use_viewer:=false`。
