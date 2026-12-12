#!/usr/bin/env python3
"""打开 MuJoCo 窗口，用训练好的策略实时抓取。"""
import argparse
import os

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
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--randomize', action='store_true')
    ap.add_argument('--reset-mode', default='pregrasp',
                    choices=['home', 'pregrasp', 'mix'])
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    venv = DummyVecEnv([lambda: GraspEnv(
        randomize=args.randomize, reset_mode=args.reset_mode,
        render_mode='human')])
    if os.path.isfile(args.vecnormalize):
        venv = VecNormalize.load(args.vecnormalize, venv)
        venv.training = False
        venv.norm_reward = False
    model = SAC.load(args.model, env=venv, device='cpu')
    venv.seed(args.seed)

    try:
        for ep in range(args.episodes):
            obs = venv.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, dones, infos = venv.step(action)
                venv.envs[0].render()
                done = bool(dones[0])
            info = infos[0]
            print(f'ep {ep + 1}: success={info.get("success")} '
                  f'lift={info.get("lift", 0.0) * 1000:+.1f} mm')
    finally:
        venv.envs[0].close()


if __name__ == '__main__':
    main()
