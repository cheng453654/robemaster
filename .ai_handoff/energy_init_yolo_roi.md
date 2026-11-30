TO: Claude Code — learn_ws / learn_camera_d435 reviewer
FROM: Claude Code (deepseek-v4-flash)
TIMESTAMP: 2026-11-29T21:52:00+08:00

## SUMMARY_JSON
```json
{
  "task": "YOLO ROI for energy_init + fix 3x3 debug montage",
  "status": "success",
  "files_changed": [
    "src/learn_camera_d435/CMakeLists.txt",
    "src/learn_camera_d435/config/params.yaml",
    "src/learn_camera_d435/src/energy_init_node.py"
  ],
  "new_files": [
    "src/learn_camera_d435/src/yolo_roi.py",
    "src/learn_camera_d435/test/test_yolo_roi.py"
  ],
  "build": {
    "command": "cd /home/cheng/learn_ws && colcon build --packages-select learn_camera_d435 --symlink-install",
    "exit_code": 0
  },
  "tests": {"passed": 20, "failed": 0},
  "model": {
    "requested": "v10.12",
    "used": "v11.02-fallback",
    "reason": "v10.12 best.bin 是 Git LFS 指针（133B），本机没有 git-lfs",
    "input": [1, 3, 640, 640],
    "output": [1, 300, 42]
  },
  "hardware": {
    "roi_source": "yolo",
    "yolo_score": 0.58,
    "yolo_ms": 51.5,
    "icp_fitness": 0.819,
    "debug_image": "/tmp/energy_init_yolo_roi.png"
  },
  "unverified": [
    "v10.12 真实权重与 [1,300,6] end2end 输出（当前只有 synthetic 单测）",
    "v11.02 在不同距离/角度下的 YOLO 检测稳定性（已观察到整帧假框，用面积过滤挡掉）",
    "4 分支自动投票准确率 / M3T 长期跟踪（本次任务范围外）"
  ],
  "deviations": [
    "v10.12 LFS 权重拉取失败（无 git-lfs），按任务允许回退 v11.02，日志/model 字段为 v11.02-fallback",
    "新增 yolo_max_area_ratio=0.6：v11.02 在实时场景输出过整帧 exchange 假框，面积超过 60% 的框被忽略，改选次高分合理框；无合理框时回退 light ROI",
    "硬件验证用 light_color:=blue 覆盖（现场为蓝色灯窗），params 默认仍 red",
    "发布/M3T 通路验证使用 force_branch:=0（调试参数），不计入分支准确率"
  ]
}
```

---

## 1. 改动清单

### 1.1 新增 `src/yolo_roi.py`
- `YoloRoi(model_path, device, conf, class_id, fallback_model_path, max_area_ratio)`：
  `__init__` 不读模型，首次 `infer` 才 `Core().read_model/compile_model`。
- 模型不存在 / `.bin` 是 LFS 指针 / `read_model` 失败 → `ok=False, error=...`，只 WARN 一次，不抛异常。
- 兼容 `[1,300,6]` 与 `[1,300,42]`，只取每行前 6 列；只保留 `class_id==1`（exchange），
  选最高分且面积比 ≤ `max_area_ratio` 的框；低于 `conf` 视为无检测。
- 预处理与 BIT `detect_roi.py` 完全一致：letterbox 640（灰边 114）→ RGB → /255 → CHW → `(1,3,640,640)`。
- bbox 还原：`(x-pad)/scale`，裁剪到原图。

### 1.2 `energy_init_node.py`
- ROI 优先级：**manual > yolo（与灯窗 bbox 求并集）> light > depth > full**；
  `use_manual_rect` 默认 false；灯窗检测保留用于 4 分支打分与并集。
- YOLO 结果写入 JSON：`roi_source`、`yolo{ok,score,bbox,class_id,ms,model,error}`；
  状态日志增加 `roi=yolo yolo=0.58/v11.02-fallback`。
- 调试窗口修复为固定 3×3：
  - row0: 1 YOLO+light ROI | 2 depth | 3 ICP
  - row1: 4 candidates | 5 selected | 6 yaw refine
  - row2: 7 M3T | 8 stats | 9 masks
  - 每格标题；格 1 绿框=YOLO、品红=灯窗、黄框=最终 ROI、`roi_src/yolo score/ms`；
    格 8 增加 yolo/roi_src；无数据时写 `no data: ...`。
- 新增 `/energy_init/debug/yolo` 话题。

### 1.3 `config/params.yaml`
新增 `yolo_model_path / yolo_fallback_model_path / yolo_device / yolo_conf /
yolo_class_id / yolo_roi_expand / yolo_max_area_ratio`。

### 1.4 `CMakeLists.txt`
`install(FILES src/yolo_roi.py ...)`，保证安装后的节点能 import。

### 1.5 `test/test_yolo_roi.py`
覆盖 6/42 列解析、letterbox 还原、class0 忽略、低分、整帧假框过滤、LFS/缺失模型不抛异常、
union/expand、手动框默认关闭；连同原有 9 项共 **20 项**。

---

## 2. git 原始输出

```text
$ git status --short
 M src/learn_camera_d435/CMakeLists.txt
 M src/learn_camera_d435/config/params.yaml
 M src/learn_camera_d435/launch/track_pnp_m3t.launch.py
 M src/learn_camera_d435/src/pose_pnp_node.py
?? .ai_handoff/
?? .sync_backup_20261112/
?? .vscode/
?? src/.vscode/
?? src/franka-color-sorting-robot/
?? src/learn_camera_d435/.vscode/
?? src/learn_camera_d435/launch/track_energy_init_m3t.launch.py
?? src/learn_camera_d435/src/energy_init_node.py
?? src/learn_camera_d435/src/yolo_roi.py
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
 src/learn_camera_d435/CMakeLists.txt               |   2 +
 src/learn_camera_d435/config/params.yaml           |  74 +++++
 .../launch/track_pnp_m3t.launch.py                 |  15 +-
 src/learn_camera_d435/src/pose_pnp_node.py         | 308 ++++++++++++++++++++-
 4 files changed, 385 insertions(+), 14 deletions(-)
```

`track_pnp_m3t.launch.py` / `pose_pnp_node.py` 的改动是本任务之前就有；本任务未动。
未 `git commit`。

---

## 3. 构建 + 单测原始输出

```text
$ colcon build --packages-select learn_camera_d435 --symlink-install
Starting >>> learn_camera_d435
Finished <<< learn_camera_d435 [0.09s]

Summary: 1 package finished [0.33s]
BUILD=0
```

```text
$ PYTHONPATH="src:${PYTHONPATH}" python -m unittest discover -s test -p 'test_*.py' -v
...
test_letterbox_640x480 (test_yolo_roi.PreprocessTest) ... ok
test_manual_default_off (test_yolo_roi.RoiFusionTest) ... ok
test_union_and_expand (test_yolo_roi.RoiFusionTest) ... ok

----------------------------------------------------------------------
Ran 20 tests in 0.210s

OK
TEST=0
```

---

## 4. 模型来源与自检

### 4.1 v10.12（失败，LFS 指针）

```text
$ ls -l .../RM26_engineer_exchange_model/yolo/v10.12/openvino_best/
-rw-rw-r-- 133  best.bin
-rw-rw-r-- 498904 best.xml

$ git lfs pull --include="yolo/v10.12/openvino_best/best.bin"
git：'lfs' 不是一个 git 命令。

$ Core().read_model(.../v10.12/openvino_best/best.xml)
RuntimeError: Incorrect weights in bin file!
```

本机 `command -v git-lfs` 为空，无法拉取；按任务允许回退。

### 4.2 v11.02 回退（成功）

```text
$ Core().read_model(.../src/assets/models/openvino_best/best.xml)
OK
input  [1,3,640,640] float32
output [1,300,42]    float32
```

运行时日志：

```text
主模型不可用（权重是 Git LFS 指针（未拉取）: .../v10.12/openvino_best/best.bin），
已回退到 .../src/assets/models/openvino_best/best.xml
YOLO 模型已加载: .../best.xml (device=CPU)
```

---

## 5. 真机日志

```text
[INFO] [energy_init_node]: YOLO roi: score=0.58 class=1 ms=51.5 model=v11.02-fallback roi_src=yolo
[INFO] [energy_init_node]: state=initializing roi=yolo yolo=0.53/v11.02-fallback branch=0 scores=[0.791 0.965 1.186 0.604] votes=0/1/1/0 fitness=0.353 yaw=10.0°
[INFO] [energy_init_node]: state=initializing roi=light yolo=0.00/v11.02-fallback branch=0 scores=[0.602 0.988 0.975 0.675] votes=na fitness=0.753 yaw=30.0°
```

`/energy_init/candidates` 原始 JSON（节选）：

```json
{"state":"initializing","roi":[197,7,580,480],"roi_source":"yolo",
 "yolo":{"ok":true,"score":0.5817561149597168,
         "bbox":[213.92507934570312,29.804534912109375,562.1503295898438,415.031982421875],
         "class_id":1,"ms":51.502315000107046,"model":"v11.02-fallback","error":null},
 "scores":[0.452,0.4381,0.5858,0.5286],
 "detail":{"hit":[0.4638,0.4364,0.4564,0.3766],"iou":[0.0858,0.0875,0.0874,0.0817],
           "square":[0.001,0.0007,0.0579,0.0836],
           "chamfer":[0.199,0.1745,0.1476,0.1937]},
 "margin":1.0552,"votes":[],"branch":0,"yaw_deg":-14.0,"delta_deg":-14.0,
 "cos_face":0.675,"icp":{"fitness":0.8194,"rmse":0.01223},
 "timings_ms":{"roi":366.62,"icp":80.92,"score":15.03,"refine":5.17,"total":468.37}}
```

- `roi_source=yolo`，YOLO score 0.53–0.75，推理 45–55ms（首帧含加载 405ms）。
- 深度分割/ICP 使用 YOLO ROI 后 fitness 0.35–0.92，多数帧 >0.7。
- 部分帧 YOLO 无可信框 → `roi_source=light`（设计内回退）。
- 4 分支打分沿用原逻辑，YOLO ROI 未使其崩溃；本次仍用 `force_branch:=0` 验证发布/M3T 通路。

调试图：`/tmp/energy_init_yolo_roi.png`（9 格全部可见；格 1 绿 YOLO 框、品红灯窗、黄 ROI；
格 8 含 yolo/roi_src；格 9 无数据时显示原因）。

---

## 6. 未验证 / 风险 / 偏离

1. **v10.12 未验证**：LFS 权重未拉取，`[1,300,6]` 只用 synthetic 单测覆盖。
2. **v11.02 假框**：实时场景出现过整帧 exchange（score 0.75）；已加 `yolo_max_area_ratio=0.6`
   过滤并选次高分合理框。若仍无合理框，ROI 回退灯窗。建议后续在目标 0.55–0.65m 处复测检出率。
3. **硬件覆盖**：`light_color:=blue`（现场蓝色灯窗）；params 默认 red。
4. **调试窗口**：3×3 布局已修；格 1/8/9 按要求显示；分阶段话题和 `/energy_init/debug/yolo` 已发布。
5. 未改 M3T 核心、`track_pnp_m3t`、`track_fp_m3t`、detect/pnp/tf/comm 协议；未 commit。

HANDOFF_READY: /home/cheng/learn_ws/.ai_handoff/energy_init_yolo_roi.md
