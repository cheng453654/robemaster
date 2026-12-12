# rl_grasp — 端到端抓取/平放 RL 实验

用 SAC 在 MuJoCo 里训练“从定位销取下杯子 → 抬起 → 平放”的端到端策略。
这是研究性实验；当前实际使用的快速确定性流程在
`src/rm_robot_mujoco/scripts/fast_place_demo.py`。

物理和碰撞模型复用 `rm_robot_mujoco` 的 MJCF，不经过 ROS / MoveIt。

## 环境

独立 venv（Python 3.10，不污染 ROS）：

```bash
cd /home/cheng/learn_ws/rl_grasp
./venv/bin/python --version
```

依赖：`mujoco 3.17`、`gymnasium 1.4`、`stable-baselines3 2.9`、`torch`（CPU 或 CUDA）。

`venv/`、`models/`、`tb/`、`frames/` 和 `*.log` 已在 `.gitignore` 里，不提交。

## 文件

| 文件 | 作用 |
|---|---|
| `scene_gen.py` | 从 `rm_robot_mujoco/mjcf/scene.xml` 生成 `scene_rl.xml` |
| `grasp_env.py` | Gymnasium 环境：观测/动作/奖励/成功判定/刚性夹持 |
| `train_sac.py` | SAC 训练（SubprocVecEnv + VecNormalize，支持 CPU/CUDA） |
| `eval_policy.py` | 批量评估成功率（支持确定性/采样动作） |
| `play_policy.py` | 打开 MuJoCo 窗口看策略执行 |
| `record_policy.py` | 离线渲染关键帧 |
| `ik_probe.py` / `ik_search.py` / `place_ik_search.py` | 抓取/平放位姿的 IK 搜索工具 |

## 任务

- 观测 39 维：关节角/速度、夹爪开度、TCP、目标位姿/速度、平放目标；
- 动作 7 维：6 个臂关节 + 夹爪的增量目标，50 Hz；
- 杯子初始在定位销上；夹住后刚性锁定，不打滑；
- 成功：目标抬离定位销，到达平放位姿并松爪、稳定。

平放目标在 `grasp_env.py` 顶部 `PLACE_POS` / `PLACE_QUAT` 修改。

## 命令

```bash
cd /home/cheng/learn_ws/rl_grasp
./venv/bin/python scene_gen.py
./venv/bin/python train_sac.py --steps 500000 --envs 8 --device cuda
./venv/bin/python eval_policy.py --episodes 10 --reset-mode pregrasp
./venv/bin/python play_policy.py --episodes 3 --reset-mode pregrasp
```

训练日志在 `tb/`，用 TensorBoard 查看：

```bash
./venv/bin/tensorboard --logdir tb --port 6006
```

## 说明

- 当前训练脚本支持 `--reset-mode pregrasp|home|mix` 课程学习；
- `--device cuda` 只加速网络更新，MuJoCo 物理仍在 CPU；
- 早期的抓取/抬升模型和日志没有提交，避免仓库膨胀。
