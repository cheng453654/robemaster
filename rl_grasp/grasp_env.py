#!/usr/bin/env python3
"""端到端“取杯 → 离开定位销 → 平放到指定位置”环境。

观测 -> 7 维关节增量动作。物理和碰撞模型复用 rm_robot_mujoco 的 MJCF
（scene_rl.xml），不经过 ROS / MoveIt。
"""
import os

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

SCENE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scene_rl.xml')

ARM_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
GRIPPER_JOINT = 'gripper_joint1'
OBJECT_JOINT = 'str3d_free'
OBJECT_BODY = 'str3d_object'
PLATE_BODY = 'gripper_plate'

TCP_OFFSET = 0.1994          # gripper_plate 原点沿工具 z 到两指中点
FRAME_SKIP = 10              # 50 Hz 控制（MJCF timestep = 2 ms）
MAX_STEPS = 1000             # 20 s
ARM_DELTA = 0.05             # 每步最大关节增量 rad（约 2.5 rad/s）
GRIPPER_DELTA = 0.08
GRIPPER_OPEN = -0.9
OBJECT_INIT_Z = 0.225
TABLE_TOP = 0.15

# 目标杯平放在台面右侧：身体原点 (0, -0.38, 0.195)，
# 杯子局部 z 轴（杯轴）指向世界 +x，即杯口朝 +x 平躺。
# 四元数是 MuJoCo 顺序 w x y z；对应 ROS xyzw = (0.7071, 0, 0.7071, 0)。
PLACE_POS = np.array([0.0, -0.38, 0.195], dtype=np.float64)
PLACE_QUAT = np.array([0.0, 0.70710678, 0.0, 0.70710678], dtype=np.float64)
PLACE_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float64)  # 目标杯轴方向

# 用 ik_probe.py 求出的预抓取关节角（azimuth=-60°，离抓取点 6 cm）。
# 课程学习时从这附近开始，先学会“夹住-拔销-搬运-平放”。
PREGRASP_Q = np.array(
    [1.8602, -0.0096, -2.6006, -0.8865, -1.2150, -2.2078],
    dtype=np.float64)

EXTRACT_LIFT = 0.11          # 抬过这个高度才算离开定位销
SUCCESS_HOLD = 10            # 连续 10 个控制周期
SUCCESS_XY = 0.03            # 最终位置容差 3 cm
SUCCESS_FLAT_Z = 0.25        # 杯轴 z 分量小于 0.25（约 14°）
SUCCESS_AXIS_X = 0.85        # 杯轴与 x 轴对齐


class GraspEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 50}

    def __init__(self, scene_path=SCENE, randomize=True, render_mode=None,
                 reset_mode='pregrasp'):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.randomize = randomize
        self.reset_mode = reset_mode
        self.render_mode = render_mode
        self.viewer = None
        self.renderer = None
        self._rng = np.random.default_rng(0)

        self.key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, 'home')
        if self.key_id < 0:
            raise RuntimeError('MJCF 里没有 home keyframe')
        self.home_qpos = self.model.key_qpos[self.key_id].copy()

        self.arm_jids = [self._joint_id(n) for n in ARM_JOINTS]
        self.arm_qadr = [int(self.model.jnt_qposadr[j]) for j in self.arm_jids]
        self.arm_dadr = [int(self.model.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_act = [self._actuator_id(n) for n in ARM_JOINTS]
        self.arm_low = np.array([self.model.jnt_range[j][0]
                                 for j in self.arm_jids], dtype=np.float64)
        self.arm_high = np.array([self.model.jnt_range[j][1]
                                  for j in self.arm_jids], dtype=np.float64)
        self.home_arm = np.array([self.home_qpos[a] for a in self.arm_qadr])

        self.g1_jid = self._joint_id(GRIPPER_JOINT)
        self.g1_qadr = int(self.model.jnt_qposadr[self.g1_jid])
        self.g1_act = self._actuator_id(GRIPPER_JOINT)
        self.object_jid = self._joint_id(OBJECT_JOINT)
        self.obj_qadr = int(self.model.jnt_qposadr[self.object_jid])
        self.obj_dadr = int(self.model.jnt_dofadr[self.object_jid])
        self.obj_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, OBJECT_BODY)
        self.plate_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, PLATE_BODY)
        self.pin_gid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, 'table_pin_collision')
        self.pin_contype = (int(self.model.geom_contype[self.pin_gid])
                            if self.pin_gid >= 0 else 0)
        self.pin_conaffinity = (int(self.model.geom_conaffinity[self.pin_gid])
                                if self.pin_gid >= 0 else 0)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        # q6 dq6 grip tcp3 objp3 objq4 objv3 objw3 rel3 targetp3 targetq4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(39,), dtype=np.float32)

        self.steps = 0
        self.hold = 0
        self.arm_target = None
        self.grip_target = None
        self.prev_d_tcp = None
        self.prev_lift = None
        self.prev_d_goal = None
        self.prev_align = None
        self.grasp_bonus_given = False
        self.grasped = False
        self.grasp_rel_p = None
        self.grasp_rel_R = None

    # ------------------------------------------------------------- helpers
    def _joint_id(self, name):
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if i < 0:
            raise RuntimeError(f'找不到关节 {name}')
        return i

    def _actuator_id(self, name):
        i = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if i < 0:
            raise RuntimeError(f'找不到 actuator {name}')
        return i

    def _tcp(self):
        p = self.data.xpos[self.plate_body]
        R = self.data.xmat[self.plate_body].reshape(3, 3)
        return p + R @ np.array([0.0, 0.0, TCP_OFFSET])

    def _object_pose(self):
        return (self.data.xpos[self.obj_body].copy(),
                self.data.xquat[self.obj_body].copy())

    def _object_axis(self):
        R = self.data.xmat[self.obj_body].reshape(3, 3)
        return R @ np.array([0.0, 0.0, 1.0])

    def _plate_pose(self):
        p = self.data.xpos[self.plate_body].copy()
        R = self.data.xmat[self.plate_body].reshape(3, 3).copy()
        return p, R

    def _set_pin_collision(self, enabled):
        """夹住后定位销不再和杯子碰撞，避免运动学锁把销挤穿。"""
        if self.pin_gid < 0:
            return
        self.model.geom_contype[self.pin_gid] = (
            self.pin_contype if enabled else 0)
        self.model.geom_conaffinity[self.pin_gid] = (
            self.pin_conaffinity if enabled else 0)

    def _apply_grasp_lock(self):
        """刚性夹持：抓住后目标相对 gripper_plate 的位姿保持不变。

        和之前 MoveIt 项目里的 firm_grasp 一样，用运动学写 free joint，
        目标在夹爪里不会打滑；松爪后恢复自由。
        """
        if not self.grasped:
            return
        p, R = self._plate_pose()
        p_obj = p + R @ self.grasp_rel_p
        R_obj = R @ self.grasp_rel_R
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R_obj.ravel())
        self.data.qpos[self.obj_qadr:self.obj_qadr + 3] = p_obj
        self.data.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = q
        self.data.qvel[self.obj_dadr:self.obj_dadr + 6] = 0.0

    def _obs(self):
        d = self.data
        q = np.array([d.qpos[a] for a in self.arm_qadr], dtype=np.float64)
        dq = np.array([d.qvel[a] for a in self.arm_dadr], dtype=np.float64)
        grip = d.qpos[self.g1_qadr]
        tcp = self._tcp()
        obj_p, obj_q = self._object_pose()
        obj_v = d.qvel[self.obj_dadr:self.obj_dadr + 3].copy()
        obj_w = d.qvel[self.obj_dadr + 3:self.obj_dadr + 6].copy()
        return np.concatenate([
            q, dq, [grip], tcp, obj_p, obj_q, obj_v, obj_w,
            obj_p - tcp, PLACE_POS, PLACE_QUAT,
        ]).astype(np.float32)

    # ------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
        self._set_pin_collision(True)
        d = self.data

        use_pre = (self.reset_mode == 'pregrasp'
                   or (self.reset_mode == 'mix' and rng.random() < 0.7))
        arm = (PREGRASP_Q if use_pre else self.home_arm).copy()
        if self.randomize:
            arm += rng.uniform(-0.03, 0.03, size=6)
        for a, q in zip(self.arm_qadr, arm):
            d.qpos[a] = q
        d.qpos[self.g1_qadr] = GRIPPER_OPEN
        g2 = self._joint_id('gripper_joint2')
        d.qpos[int(self.model.jnt_qposadr[g2])] = -GRIPPER_OPEN

        # 目标固定在定位销正上方；只随机 yaw（销是圆的，不影响配合）。
        yaw = rng.uniform(-0.2, 0.2) if self.randomize else 0.0
        d.qpos[self.obj_qadr:self.obj_qadr + 3] = [0.0, -0.45, OBJECT_INIT_Z]
        d.qpos[self.obj_qadr + 3:self.obj_qadr + 7] = [
            0.0, np.cos(yaw / 2.0), np.sin(yaw / 2.0), 0.0]
        d.qvel[:] = 0.0

        self.arm_target = np.array([d.qpos[a] for a in self.arm_qadr])
        self.grip_target = GRIPPER_OPEN
        for act, target in zip(self.arm_act, self.arm_target):
            d.ctrl[act] = target
        d.ctrl[self.g1_act] = GRIPPER_OPEN
        for _ in range(5):
            mujoco.mj_step(self.model, d)
        mujoco.mj_forward(self.model, d)

        tcp = self._tcp()
        obj_p, _ = self._object_pose()
        self.steps = 0
        self.hold = 0
        self.grasp_bonus_given = False
        self.grasped = False
        self.grasp_rel_p = None
        self.grasp_rel_R = None
        self.prev_d_tcp = float(np.linalg.norm(tcp - obj_p))
        self.prev_lift = float(obj_p[2] - OBJECT_INIT_Z)
        self.prev_d_goal = float(np.linalg.norm(obj_p - PLACE_POS))
        self.prev_align = float(abs(np.dot(self._object_axis(), PLACE_AXIS)))
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d = self.data

        self.arm_target = np.clip(
            self.arm_target + action[:6] * ARM_DELTA,
            self.arm_low + 0.03, self.arm_high - 0.03)
        for act, target in zip(self.arm_act, self.arm_target):
            d.ctrl[act] = target
        self.grip_target = float(np.clip(
            self.grip_target + action[6] * GRIPPER_DELTA, -1.10, 0.09))
        d.ctrl[self.g1_act] = self.grip_target

        # 张开到一定程度就释放刚性夹持。
        if self.grasped and self.grip_target < -0.6:
            self.grasped = False
            self.grasp_rel_p = None
            self.grasp_rel_R = None
            self._set_pin_collision(True)

        if self.grasped:
            self._apply_grasp_lock()
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, d)
        if self.grasped:
            self._apply_grasp_lock()
            mujoco.mj_forward(self.model, d)

        self.steps += 1
        tcp = self._tcp()
        obj_p, _ = self._object_pose()
        obj_v = d.qvel[self.obj_dadr:self.obj_dadr + 3]
        grip = float(d.qpos[self.g1_qadr])
        axis = self._object_axis()
        d_tcp = float(np.linalg.norm(tcp - obj_p))
        lift = float(obj_p[2] - OBJECT_INIT_Z)
        closed = grip > -0.5
        near = d_tcp < 0.12
        extracted = lift > EXTRACT_LIFT

        # 夹爪闭合且 TCP 到杯心足够近：按刚性夹持锁住目标。
        if (not self.grasped and self.grip_target > -0.5
                and closed and d_tcp < 0.08):
            p_plate, R_plate = self._plate_pose()
            R_obj = d.xmat[self.obj_body].reshape(3, 3)
            self.grasp_rel_p = R_plate.T @ (obj_p - p_plate)
            self.grasp_rel_R = R_plate.T @ R_obj
            self.grasped = True
            d.qvel[self.obj_dadr:self.obj_dadr + 6] = 0.0
            self._set_pin_collision(False)

        # 稠密距离项：一直把 TCP 往目标杯拉，避免潜在函数在局部最优停住。
        reward = -1.0 * d_tcp
        if d_tcp > 0.15 and self.grip_target > -0.6:
            reward -= 0.02          # 还没靠近就闭嘴，惩罚
        if d_tcp < 0.08 and closed and not self.grasp_bonus_given:
            reward += 1.0
            self.grasp_bonus_given = True
        # 关注入刚性夹持后，夹爪实际角度可能略低于 -0.5，不能再用
        # closed 作为抬升奖励的门槛，否则策略会夹住后一直不动。
        if self.grasped:
            reward += 8.0 * (lift - self.prev_lift)
            if not extracted:
                reward += 3.0 * max(lift, 0.0)
        elif near and closed:
            reward += 8.0 * (lift - self.prev_lift)

        d_goal = float(np.linalg.norm(obj_p - PLACE_POS))
        align = float(abs(np.dot(axis, PLACE_AXIS)))
        if extracted:
            reward -= 1.0 * d_goal
            reward += 1.0 * align
        reward -= 0.0002 * float(np.sum(action ** 2))
        reward -= 0.005

        goal_xy = float(np.linalg.norm(obj_p[:2] - PLACE_POS[:2]))
        flat = (abs(axis[2]) < SUCCESS_FLAT_Z
                and abs(axis[0]) > SUCCESS_AXIS_X)
        on_table = TABLE_TOP + 0.005 < obj_p[2] < 0.23
        released = self.grip_target < -0.6 and grip < -0.4
        slow = float(np.linalg.norm(obj_v)) < 0.05
        if goal_xy < 0.05 and flat and on_table:
            reward += 0.3
            if released:
                reward += 0.3
        if (goal_xy < SUCCESS_XY and flat and on_table
                and released and slow):
            self.hold += 1
        else:
            self.hold = 0

        terminated = False
        truncated = False
        if self.hold >= SUCCESS_HOLD:
            reward += 50.0
            terminated = True
        elif obj_p[2] < 0.10:
            reward -= 5.0
            terminated = True
        elif self.steps >= MAX_STEPS:
            truncated = True

        self.prev_d_tcp = d_tcp
        self.prev_lift = lift
        self.prev_d_goal = d_goal
        self.prev_align = align
        info = {
            'success': bool(terminated and self.hold >= SUCCESS_HOLD),
            'lift': lift,
            'distance': d_tcp,
            'goal_xy': goal_xy,
            'axis_z': float(axis[2]),
            'axis_x': float(axis[0]),
            'released': bool(released),
            'grasped': bool(self.grasped),
            'gripper': grip,
            'object_speed': float(np.linalg.norm(obj_v)),
        }
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == 'human':
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data)
            self.viewer.sync()
        elif self.render_mode == 'rgb_array':
            if self.renderer is None:  # pragma: no cover
                self.renderer = mujoco.Renderer(self.model, 480, 640)
            self.renderer.update_scene(self.data)
            return self.renderer.render()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


if __name__ == '__main__':
    import time
    env = GraspEnv(randomize=False)
    obs, _ = env.reset(seed=0)
    t0 = time.time()
    n = 2000
    for i in range(n):
        obs, r, term, trunc, info = env.step(
            env.action_space.sample())
        if term or trunc:
            env.reset()
    dt = time.time() - t0
    print(f'{n} steps in {dt:.2f}s = {n / dt:.0f} steps/s (single env)')
