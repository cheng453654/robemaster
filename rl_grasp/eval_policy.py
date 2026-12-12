#!/usr/bin/env python3
"""评估训练好的抓取策略。"""
import argparse
import os

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import (
    DummyVecEnv, VecNormalize)

from grasp_env import GraspEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(
        HERE, 'models', 'sac_grasp_final.zip'))
    ap.add_argument('--vecnormalize', default=os.path.join(
        HERE, 'models', 'vecnormalize.pkl'))
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--randomize', action='store_true')
    ap.add_argument('--stochastic', action='store_true',
                    help='按策略分布采样动作，而不是取均值')
    ap.add_argument('--reset-mode', default='pregrasp',
                    choices=['home', 'pregrasp', 'mix'])
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()

    venv = DummyVecEnv([lambda: GraspEnv(
        randomize=args.randomize, reset_mode=args.reset_mode)])
    if os.path.isfile(args.vecnormalize):
        venv = VecNormalize.load(args.vecnormalize, venv)
        venv.training = False
        venv.norm_reward = False
    model = SAC.load(args.model, env=venv, device='cpu')
    venv.seed(args.seed)

    successes = 0
    finals = []
    obs = venv.reset()
    ep = 0
    max_lift = -1.0
    ever_grasped = False
    min_goal = 1.0
    while ep < args.episodes:
        action, _ = model.predict(obs, deterministic=not args.stochastic)
        obs, _, dones, infos = venv.step(action)
        info = infos[0]
        max_lift = max(max_lift, float(info.get('lift', 0.0)))
        ever_grasped = ever_grasped or bool(info.get('grasped', False))
        min_goal = min(min_goal, float(info.get('goal_xy', 1.0)))
        if dones[0]:
            ok = bool(info.get('success', False))
            successes += int(ok)
            finals.append(float(info.get('lift', 0.0)))
            print(f'ep {ep + 1:02d}: success={ok} '
                  f'final_lift={info.get("lift", 0.0) * 1000:+.1f} mm '
                  f'max_lift={max_lift * 1000:+.1f} mm '
                  f'ever_grasped={ever_grasped} '
                  f'min_goal={min_goal * 1000:.1f} mm '
                  f'final_goal={info.get("goal_xy", 0.0) * 1000:.1f} mm '
                  f'axis_z={info.get("axis_z", 0.0):+.2f} '
                  f'grip={info.get("gripper", 0.0):+.2f}')
            ep += 1
            max_lift = -1.0
            ever_grasped = False
            min_goal = 1.0
            obs = venv.reset()
    print(f'\nsuccess {successes}/{args.episodes} = '
          f'{successes / args.episodes * 100:.0f}%')
    if finals:
        print(f'mean final lift {np.mean(finals) * 1000:+.1f} mm')


if __name__ == '__main__':
    main()
