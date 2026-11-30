#!/usr/bin/env bash
# 启动编排：选颜色 -> 起相机/YOLO -> 回车确认目标静止 -> 开始 FoundationPose 注册
#
# 用法：
#   bash src/learn_camera_d435/tools/detect_flow.sh
#
# 流程：
#   1. 询问目标 MARK 颜色（1=红 2=蓝），选对应模型
#   2. 启动相机 + YOLO + 显示窗口，FoundationPose 加载权重后待命
#   3. 你把目标摆到相机前，确认静止后按回车
#   4. 调用 /foundationpose/start，开始搜索/注册
#
# 退出：Ctrl-C 结束整套。

set -u

WS=/home/cheng/learn_ws

# ---------- 1. 选颜色 ----------
echo "目标 MARK 灯条颜色：1=红色，2=蓝色"
read -rp "输入 1 或 2: " ans
case "$ans" in
  1|红|红色|red)  COLOR=red ;;
  2|蓝|蓝色|blue) COLOR=blue ;;
  *) echo "只能输入 1 或 2"; exit 1 ;;
esac
echo "已选择：$COLOR"

# ---------- 2. 环境 ----------
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
source /home/cheng/miniconda3/etc/profile.d/conda.sh
conda activate foundationpose_ros

# ---------- 3. 起节点（FoundationPose 待命）----------
echo
echo "启动相机 + YOLO，FoundationPose 加载权重后待命..."
ros2 launch learn_camera_d435 foundationpose.launch.py \
  team:="$COLOR" auto_start:=false &
LAUNCH_PID=$!
trap 'kill $LAUNCH_PID 2>/dev/null' EXIT

# 等 FoundationPose 的服务出现（权重加载约 5-10 秒）
for _ in $(seq 1 60); do
  if ros2 service list 2>/dev/null | grep -q "/foundationpose/start"; then
    break
  fi
  sleep 1
done

# ---------- 4. 等确认 ----------
echo
echo "=========================================================="
echo "把目标摆在相机前（建议 0.5-0.6 m），确认静止后按回车"
echo "=========================================================="
read -r _

ros2 service call /foundationpose/start std_srvs/srv/Trigger

echo
echo "已开始注册。查看状态："
echo "  ros2 topic echo /foundationpose/status"
echo "如果 YOLO 检不到目标，另开终端运行："
echo "  python3 $WS/src/learn_camera_d435/tools/pick_box.py"
echo "  （手动框选会自动触发注册，不需要再按服务）"
echo "按 Ctrl-C 结束整套。"

wait "$LAUNCH_PID"
