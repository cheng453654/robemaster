控制调试命令：
```bash
 ros2 action send_goal /my_control control_interfaces/action/Control "{command: 108, hole: 100}" --feedback
```

抓取 / 插入实机流程：
```bash
# 抓取：使用 params.yaml 里人工设定的 target_* 固定位姿，然后夹紧
ros2 action send_goal /my_control control_interfaces/action/Control \
  "{command: 112, hole: 100}" --feedback

# 插入：使用 /target_pose 最新视觉位姿（link6_to_spike_pose 换算），
#       先抬到上方再沿直线插入，最后松开夹爪
ros2 action send_goal /my_control control_interfaces/action/Control \
  "{command: 113, hole: 100}" --feedback
```

`grasp_*` 是人工标定的固定抓取位姿；插入位姿由视觉模块提供。视觉给的
应当是 **FoundationPose 检测到的“插入位置/工装模型”的位姿**，不是被抓物体
的位姿。INSERT=113 用 `target_pose * ~link6_to_spike_pose` 把它换算成 link6
目标，所以 `spike_*` 要设成“夹住目标后，应与 FP 模型位姿重合的那个目标
坐标系相对 link6 的位姿”。如果 FP 模型原点和实际对齐点不重合，把差值补到
`spike_*`，或在视觉桥接里用 `offset_xyz/offset_rpy` 修正。

- 旧检测节点可以直接发 `geometry_msgs/Pose` 到 `/target_pose`；
- 新视觉桥接（FoundationPose/YOLO）用 `vision_to_moveit.py` 只发布稳定位姿：

```bash
ros2 run rm_robot_bringup vision_to_moveit.py --ros-args \
  -p pose_topic:=/foundationpose/object_pose \
  -p status_topic:=/foundationpose/status \
  -p status_prefix:=locked \
  -p base_frame:=base_link \
  -p target_topic:=/vision/target_pose \
  -p send_moveit:=false \
  -p orientation_mode:=object \
  -p target_mode:=object
```

两种来源都超过 `vision_timeout` 没更新时 INSERT 会拒绝执行。夹爪仍通过
`/hand_controller/gripper_cmd` 控制，`GRIP=110` / `RELEASE=111` 可单独测试。