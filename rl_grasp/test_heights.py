#!/usr/bin/env python3
"""逐个目标高度跑 fast_place_demo，记录完整流程时间。"""
import glob
import os
import re
import signal
import subprocess
import time

HEIGHTS = [0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30]
DEMO = '/home/cheng/learn_ws/src/rm_robot_mujoco/scripts/fast_place_demo.py'
LAUNCH = ('source /opt/ros/humble/setup.bash && '
          'source /home/cheng/learn_ws/install/setup.bash && '
          'ros2 launch rm_robot_mujoco mujoco_moveit.launch.py '
          'headless:=true use_rviz:=false')
DEMO_CMD = ('source /opt/ros/humble/setup.bash && '
            'source /home/cheng/learn_ws/install/setup.bash && '
            f'/usr/bin/python3 {DEMO}')
PATTERNS = ['mujoco_moveit.launch.py',
            '/opt/ros/humble/lib/mujoco_ros2_control/',
            '/opt/ros/humble/lib/moveit_ros_move_group/',
            'robot_state_publisher',
            '/opt/ros/humble/lib/rviz2/',
            'controller_manager/spawner']


def kill_sim():
    me = {os.getpid(), os.getppid()}
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        pid = int(p.split('/')[2])
        if pid in me:
            continue
        try:
            cmd = open(p, 'rb').read().replace(b'\0', b' ').decode(
                errors='ignore')
        except Exception:
            continue
        if any(x in cmd for x in PATTERNS):
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass


def run_height(z):
    yml = f'/tmp/obj_z_{z:.2f}.yaml'
    with open(yml, 'w') as f:
        f.write(f'x: 0.0\ny: -0.3\nz: {z:.2f}\n'
                'roll_deg: 180.0\npitch_deg: 0.0\nyaw_deg: 0.0\n')
    env = dict(os.environ)
    env['OBJECT_POSE_FILE'] = yml
    env['PART4_Y'] = '2.0'
    launch_log = open(f'/tmp/launch_z_{z:.2f}.log', 'w')
    launch = subprocess.Popen(
        ['bash', '-lc', LAUNCH], env=env,
        stdout=launch_log, stderr=subprocess.STDOUT)
    time.sleep(4.0)
    try:
        res = subprocess.run(
            ['bash', '-lc', DEMO_CMD], env=env,
            capture_output=True, text=True, timeout=90)
        out = res.stdout + res.stderr
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or '') + (exc.stderr or '')
        if isinstance(out, bytes):
            out = out.decode(errors='ignore')
        out += '\nTIMEOUT'
    with open(f'/tmp/fast_z_{z:.2f}.log', 'w') as f:
        f.write(out)
    launch.terminate()
    try:
        launch.wait(timeout=3)
    except Exception:
        launch.kill()
    kill_sim()
    launch_log.close()
    time.sleep(1.0)

    m = re.search(r'总节拍 ([0-9.]+) s', out)
    total = float(m.group(1)) if m else None
    success = '✅ 总节拍' in out
    fail = re.search(r'失败原因：(.+)', out)
    err = re.search(r'距目标 ([0-9.]+) mm', out)
    return {
        'z': z,
        'total': total,
        'success': success,
        'error_mm': float(err.group(1)) if err else None,
        'fail': fail.group(1).strip() if fail else '',
    }


def main():
    rows = []
    for z in HEIGHTS:
        print(f'== z={z:.2f} ==', flush=True)
        rows.append(run_height(z))
        r = rows[-1]
        print(r, flush=True)
    print('\nheight  total(s)  success  err(mm)  fail')
    for r in rows:
        total_s = '' if r['total'] is None else f"{r['total']:.2f}"
        err_s = '' if r['error_mm'] is None else f"{r['error_mm']:.1f}"
        print(f"{r['z']:.2f}     {total_s}        {r['success']}      "
              f"{err_s}     {r['fail']}")


if __name__ == '__main__':
    main()
