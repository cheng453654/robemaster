#!/usr/bin/env python3
"""对 fast_place_demo 记录的轨迹做 TOPP-RA 时间最优分析。"""
import json
import sys

import numpy as np
import toppra as ta
from toppra.algorithm import TOPPRA
from toppra.constraint import JointAccelerationConstraint, JointVelocityConstraint


def dedup(q):
    out = [q[0]]
    for row in q[1:]:
        if np.linalg.norm(row - out[-1]) > 1e-9:
            out.append(row)
    return np.array(out)


def main(path='/tmp/fast_place_trajs.json'):
    recs = json.load(open(path))
    for rec in recs:
        q = np.array(rec['positions'], dtype=float)
        times = np.array(rec['times'], dtype=float)
        if len(q) < 2:
            continue
        q = dedup(q)
        if len(q) < 2:
            continue
        ss = np.concatenate([[0.0], np.cumsum(
            np.linalg.norm(np.diff(q, axis=0), axis=1))])
        if ss[-1] < 1e-6:
            continue
        try:
            p = ta.SplineInterpolator(ss, q)
        except Exception as exc:
            print(f"{rec['tag']}: spline failed {exc}")
            continue
        dof = q.shape[1]
        cur = float(times[-1])
        print(f"\n{rec['tag']}: dof={dof} pts={len(q)} "
              f"current={cur:.3f}s")
        for vmax in (3.0, 5.0):
            for amax in (3.0, 5.0, 10.0, 20.0):
                vlim = np.array([[-vmax, vmax]] * dof)
                alim = np.array([[-amax, amax]] * dof)
                try:
                    algo = TOPPRA(
                        [JointVelocityConstraint(vlim),
                         JointAccelerationConstraint(alim)],
                        p, solver_wrapper='seidel')
                    traj = algo.compute_trajectory(0, 0)
                    dur = traj.duration if traj is not None else float('nan')
                except Exception as exc:
                    dur = float('nan')
                print(f'  v={vmax:.0f} a={amax:4.0f}: {dur:.3f}s '
                      f'({"faster" if dur < cur else "slower"})')


if __name__ == '__main__':
    main(*(sys.argv[1:] or []))
