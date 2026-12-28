#!/usr/bin/env bash
# 一键启动：读取 config/pipeline.yaml 决定 real/virtual 及可选节点
# 各节点参数见 src/<包>/config/*.yaml（节点启动时自行读取）
# Ctrl+C 退出并杀掉全部子进程

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash

# ── 定位工作区 install ────────────────────────────────────────────────
# 本仓库是 <ws>/src/<repo>/ 这种"嵌在工作区里"的布局：包在 ${ROOT}/src/<pkg>，
# 但 colcon 的 install 产物在 **工作区根** <ws>/install，不在 ${ROOT}/install。
#
# ⚠️ 曾经踩的坑：${ROOT}/install 里也躺着一套 install 树，是某次在仓库目录里
#    误跑 `colcon build` 生成的（仓库自己就是 src/<pkg> 布局，从这层跑就会就地
#    生成 install/）。它从此再没被更新过，却因为下面 "优先 ${ROOT}/install" 的
#    旧逻辑被 start.sh 一直 source —— 表现为"改了配置/代码却不生效"：
#    参数是几天前的旧值、新加的日志一行不出现，且完全没有任何报错。
#    所以这里必须**优先外层真正的工作区**，${ROOT}/install 只作兜底。
#    那棵树已于 2026-09-20 删除，但兜底链保留：万一以后又在仓库里误跑 colcon，
#    优先顺序仍能保证跑到对的那份。
WORKSPACE_ROOT=""
for candidate in "${ROOT}/../.." "${ROOT}/.." "${ROOT}"; do
  if [[ -f "${candidate}/install/setup.bash" ]]; then
    WORKSPACE_ROOT="$(cd "${candidate}" && pwd)"
    break
  fi
done
if [[ -z "${WORKSPACE_ROOT}" ]]; then
  echo "[error] 未找到工作区 install/setup.bash；请在工作区根目录执行 colcon build" >&2
  exit 1
fi

# 解析 pipeline.yaml 为 PIPELINE_* 变量
# ⚠️ 必须用 /usr/bin/python3，不能用裸 python3：
#   本机装了 miniconda，~/.bashrc 的 conda init 会把 miniconda3/bin 顶到 PATH 最前，
#     python3  →  miniconda3 Python 3.14（没装 PyYAML）→ import yaml 失败
#     /usr/bin/python3 → 3.10（PyYAML 5.4.1）✓  —— 也正是 ROS 节点用的那个
#   各节点 entry point 的 shebang 就是 #!/usr/bin/python3，这里保持一致。
eval "$(/usr/bin/python3 - "${ROOT}/config/pipeline.yaml" <<'PY'
import sys
import yaml

with open(sys.argv[1], "r", encoding="utf-8") as stream:
    config = yaml.safe_load(stream) or {}

def emit(key, value):
    print(f"PIPELINE_{key.upper()}={value}")

source = str(config.get("camera_source", "")).strip().lower()
if source not in ("real", "virtual"):
    raise SystemExit(f"[error] camera_source 必须是 real 或 virtual: {source!r}")
emit("camera_source", source)
for key in ("build", "foxglove", "recorder", "comm"):
    emit(key, 1 if config.get(key, False) else 0)
PY
)"

# ⚠️ 上面解析失败时，$(...) 是空串，eval "" 照样返回 0，`set -eo pipefail` 拦不住。
#    若不在这里显式校验，PIPELINE_CAMERA_SOURCE 为空会静默走进下面的 else 分支
#    启动虚拟相机 —— 真机上表现为"相机没起来却在处理视频"，且不报任何错。
if [[ "${PIPELINE_CAMERA_SOURCE}" != "real" && "${PIPELINE_CAMERA_SOURCE}" != "virtual" ]]; then
  echo "[error] 解析 ${ROOT}/config/pipeline.yaml 失败（camera_source='${PIPELINE_CAMERA_SOURCE}'）" >&2
  echo "        通常是 python3 环境问题，请确认 /usr/bin/python3 -c 'import yaml' 可用" >&2
  exit 1
fi

LOG_DIR="${ROOT}/log/runtime_${PIPELINE_CAMERA_SOURCE}/$(date +%Y%m%d_%H%M%S)"
PIDS=()

# shellcheck disable=SC1091
source "${WORKSPACE_ROOT}/install/setup.bash"
mkdir -p "${LOG_DIR}"
ln -sfn "${LOG_DIR}" "${ROOT}/log/runtime_${PIPELINE_CAMERA_SOURCE}/latest"

kill_pipeline() {
  pkill -f "ros2 run camera_pkg camera_node" 2>/dev/null || true
  pkill -f "ros2 run virtual_camera_pkg virtual_camera_node" 2>/dev/null || true
  pkill -f "ros2 run pose_detect_pkg detect_node" 2>/dev/null || true
  pkill -f "ros2 run pnp_solver_pkg pnp_node" 2>/dev/null || true
  pkill -f "ros2 run tf_pkg tf_node" 2>/dev/null || true
  pkill -f "ros2 run comm_pkg comm_node" 2>/dev/null || true
  pkill -f "ros2 run recorder_pkg recorder_node" 2>/dev/null || true
  pkill -f "camera_pkg.camera_node" 2>/dev/null || true
  pkill -f "virtual_camera_pkg.virtual_camera_node" 2>/dev/null || true
  pkill -f "pose_detect_pkg.detect_node" 2>/dev/null || true
  pkill -f "pnp_solver_pkg.pnp_node" 2>/dev/null || true
  pkill -f "tf_pkg.tf_node" 2>/dev/null || true
  pkill -f "comm_pkg.comm_node" 2>/dev/null || true
  pkill -f "recorder_pkg.recorder_node" 2>/dev/null || true
  if [[ "${PIPELINE_FOXGLOVE}" == "1" ]]; then
    pkill -f "ros2 run foxglove_bridge foxglove_bridge" 2>/dev/null || true
    pkill -f "foxglove_bridge" 2>/dev/null || true
  fi
  sleep 0.3
}

cleanup() {
  echo
  echo "[exit] killing pipeline..."
  for pid in "${PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  kill_pipeline
  wait 2>/dev/null || true
  echo "[exit] done"
}

trap cleanup EXIT INT TERM

echo "[start] killing old processes..."
kill_pipeline

if [[ "${PIPELINE_BUILD}" == "1" ]]; then
  # ⚠️ colcon 必须在**工作区根**执行：产物会落到 <ws>/install。
  #    在仓库目录里跑会就地生成 ${ROOT}/install（就是上面说的那套僵尸 install 树的由来）。
  ( cd "${WORKSPACE_ROOT}" && colcon build )
fi
# shellcheck disable=SC1091
source "${WORKSPACE_ROOT}/install/setup.bash"

if [[ "${PIPELINE_CAMERA_SOURCE}" == "real" ]]; then
  echo "[start] camera_node"
  ros2 run camera_pkg camera_node >"${LOG_DIR}/camera_node.log" 2>&1 &
  PIDS+=($!)
else
  echo "[start] virtual_camera_node"
  ros2 run virtual_camera_pkg virtual_camera_node >"${LOG_DIR}/virtual_camera_node.log" 2>&1 &
  PIDS+=($!)
fi

echo "[start] detect_node"
ros2 run pose_detect_pkg detect_node >"${LOG_DIR}/detect_node.log" 2>&1 &
PIDS+=($!)

echo "[start] pnp_node"
ros2 run pnp_solver_pkg pnp_node >"${LOG_DIR}/pnp_node.log" 2>&1 &
PIDS+=($!)

echo "[start] tf_node"
ros2 run tf_pkg tf_node >"${LOG_DIR}/tf_node.log" 2>&1 &
PIDS+=($!)

if [[ "${PIPELINE_COMM}" == "1" ]]; then
  echo "[start] comm_node"
  ros2 run comm_pkg comm_node >"${LOG_DIR}/comm_node.log" 2>&1 &
  PIDS+=($!)
fi

# recorder 作为旁路录制，崩溃不拖累核心链路，不加入 PIDS
if [[ "${PIPELINE_RECORDER}" == "1" ]]; then
  echo "[start] recorder_node (non-critical, isolated)"
  ros2 run recorder_pkg recorder_node >"${LOG_DIR}/recorder_node.log" 2>&1 &
fi

if [[ "${PIPELINE_FOXGLOVE}" == "1" ]]; then
  echo "[start] foxglove_bridge"
  ros2 run foxglove_bridge foxglove_bridge >"${LOG_DIR}/foxglove_bridge.log" 2>&1 &
  PIDS+=($!)
fi

echo
echo "${PIPELINE_CAMERA_SOURCE} pipeline running (Ctrl+C to stop)"
[[ "${PIPELINE_FOXGLOVE}" == "1" ]] && \
  echo "  foxglove_bridge WebSocket: ws://localhost:8765"
echo "logs: ${LOG_DIR}/"

# 任一核心子进程退出都视为整条链路故障，退出后 cleanup 终止其余节点
set +e
wait -n "${PIDS[@]}"
CHILD_STATUS=$?
set -e
if [[ "${CHILD_STATUS}" -eq 0 ]]; then
  CHILD_STATUS=1
fi
echo "[error] pipeline child exited (status=${CHILD_STATUS}); stopping all nodes" >&2
exit "${CHILD_STATUS}"
