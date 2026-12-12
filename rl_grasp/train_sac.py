#!/usr/bin/env python3
"""用 SAC 训练端到端抓取策略。

用法：
  ./venv/bin/python train_sac.py --steps 300000 --envs 8
  ./venv/bin/python train_sac.py --steps 1000000 --envs 12 --resume models/sac_grasp_final
"""
import argparse
import os

# 8 个 worker + OpenBLAS/OpenMP 默认开 16 线程会互相抢核，实测吞吐掉 10 倍。
# 必须在 import numpy/torch 之前设置。
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import torch  # noqa: E402
torch.set_num_threads(1)

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import (
    SubprocVecEnv, VecMonitor, VecNormalize)

from grasp_env import GraspEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def make_env(rank, seed, reset_mode):
    def _init():
        env = GraspEnv(randomize=True, reset_mode=reset_mode)
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=300_000)
    ap.add_argument('--envs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', type=str, default='')
    ap.add_argument('--run-name', type=str, default='sac_grasp')
    ap.add_argument('--reset-mode', default='pregrasp',
                    choices=['home', 'pregrasp', 'mix'])
    ap.add_argument('--ent-coef', type=float, default=0.02)
    ap.add_argument('--device', default='cpu',
                    choices=['cpu', 'cuda', 'auto'],
                    help='SAC 训练设备；GPU 只加速网络更新，物理仍在 CPU')
    args = ap.parse_args()

    log_dir = os.path.join(HERE, 'tb')
    model_dir = os.path.join(HERE, 'models')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    raw = SubprocVecEnv(
        [make_env(i, args.seed, args.reset_mode)
         for i in range(args.envs)])
    monitored = VecMonitor(raw)      # 记录原始 episode 回报
    vec_path = ''
    if args.resume:
        vec_path = os.path.join(os.path.dirname(args.resume),
                                'vecnormalize.pkl')
    if args.resume and os.path.isfile(vec_path):
        venv = VecNormalize.load(vec_path, monitored)
        venv.training = True
        print(f'loaded VecNormalize: {vec_path}')
    else:
        venv = VecNormalize(
            monitored, norm_obs=True, norm_reward=True,
            clip_obs=10.0, clip_reward=10.0, gamma=0.98)

    if args.resume:
        model = SAC.load(args.resume, env=venv, device=args.device)
        print(f'resumed: {args.resume} on {args.device}')
    else:
        model = SAC(
            'MlpPolicy', venv,
            learning_rate=3e-4,
            buffer_size=200_000,
            learning_starts=2_000,
            batch_size=256,
            tau=0.005,
            gamma=0.98,
            train_freq=(1, 'step'),
            gradient_steps=1,
            ent_coef=args.ent_coef,
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir,
            device=args.device,
            verbose=1,
            seed=args.seed,
        )

    checkpoint = CheckpointCallback(
        save_freq=max(10_000 // args.envs, 1),
        save_path=model_dir,
        name_prefix=args.run_name,
        save_vecnormalize=True,
        verbose=1,
    )
    model.learn(
        total_timesteps=args.steps,
        callback=checkpoint,
        tb_log_name=args.run_name,
        reset_num_timesteps=not bool(args.resume),
        progress_bar=False,
    )
    final_model = os.path.join(model_dir, f'{args.run_name}_final')
    model.save(final_model)
    venv.save(os.path.join(model_dir, 'vecnormalize.pkl'))
    print(f'saved model: {final_model}.zip')
    print(f'saved vecnormalize: {model_dir}/vecnormalize.pkl')


if __name__ == '__main__':
    main()
