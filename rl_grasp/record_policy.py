#!/usr/bin/env python3
"""离线渲染策略执行过程，保存关键帧 PNG（无需显示器）。"""
import argparse
import os

import mujoco
import numpy as np
from PIL import Image
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from grasp_env import GraspEnv

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('MUJOCO_GL', 'egl')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(
        HERE, 'models', 'sac_grasp_final.zip'))
    ap.add_argument('--vecnormalize', default=os.path.join(
        HERE, 'models', 'vecnormalize.pkl'))
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--reset-mode', default='pregrasp',
                    choices=['home', 'pregrasp', 'mix'])
    ap.add_argument('--out', default=os.path.join(HERE, 'frames'))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    venv = DummyVecEnv([lambda: GraspEnv(
        randomize=False, reset_mode=args.reset_mode)])
    if os.path.isfile(args.vecnormalize):
        venv = VecNormalize.load(args.vecnormalize, venv)
        venv.training = False
        venv.norm_reward = False
    model = SAC.load(args.model, env=venv, device='cpu')
    env = venv.envs[0]

    renderer = mujoco.Renderer(env.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, -0.30, 0.25]
    cam.distance = 1.15
    cam.azimuth = 130
    cam.elevation = -25

    for ep in range(args.episodes):
        obs = venv.reset()
        done = False
        t = 0
        saved = 0
        while not done and t < 400:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = venv.step(action)
            t += 1
            done = bool(dones[0])
            if t % 20 == 0 or done:
                renderer.update_scene(env.data, camera=cam)
                img = renderer.render()
                path = os.path.join(args.out, f'ep{ep}_t{t:03d}.png')
                Image.fromarray(img).save(path)
                saved += 1
        info = infos[0]
        print(f'ep {ep}: steps={t} success={info.get("success")} '
              f'lift={info.get("lift", 0.0) * 1000:+.1f} mm '
              f'frames={saved}')
    renderer.close()


if __name__ == '__main__':
    main()
