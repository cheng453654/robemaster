#!/usr/bin/env python3
"""三个目标：不同高度、不同倾斜，依次抓取并放到三个固定放置位。

目标坐标先写死；倾斜目标在抓取前用运动学夹具保持
（set_free_joint_state），抓住后切换为刚性夹持。
"""
import importlib.util
import math
import os

import rclpy

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'fast_place_demo', os.path.join(HERE, 'fast_place_demo.py'))
fpd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fpd)

# (position, 绕世界 x 轴的倾斜角 deg)；0° 是杯口朝下
# x 坐标相同，只有 y 和高度不同；高度差约 15 cm，y 间隔 10 cm。
TARGETS = [
    ((0.00, -0.40, 0.20), 0.0),
    ((0.00, -0.30, 0.35), 60.0),
    ((0.00, -0.20, 0.40), 120.0),
]
# 三个固定放置位（放置台已扩大到 0.4 m × 0.4 m，台面高 0.15）
PLACES = [
    (0.10, 0.20, 0.1974),
    (0.30, 0.20, 0.1974),
    (0.20, 0.40, 0.1974),
]


class FastPlaceThree(fpd.FastPlaceDemo):
    def __init__(self):
        super().__init__()
        self.place_target = fpd.PLACE_POS

    def _start_kinematic_grasp(self):
        ok = super()._start_kinematic_grasp()
        if ok:
            # 抓取前 magnet_pose 是运动学夹具；抓住后必须清掉，
            # 否则定时器会继续把杯子锁在夹具位姿，而不是跟着夹爪。
            self.magnet_pose = None
        return ok

    def place_flat(self, obj0):
        old = fpd.PLACE_POS
        fpd.PLACE_POS = self.place_target
        try:
            return super().place_flat(obj0)
        finally:
            fpd.PLACE_POS = old

    def run_three(self):
        for i, ((pos, tilt_deg), place) in enumerate(zip(TARGETS, PLACES)):
            self.get_logger().info(
                f'=== 目标 {i + 1}/{len(TARGETS)}: '
                f'pos=({pos[0]:+.3f}, {pos[1]:+.3f}, {pos[2]:.3f}), '
                f'tilt={tilt_deg:.0f}°, place={place} ===')
            if i > 0:
                self._detach_target()
                self.spin_for(0.1)
            R = fpd.demo.rpy_to_matrix(
                math.pi + math.radians(tilt_deg), 0.0, 0.0)
            self.magnet_pose = (pos, R)
            self._kinematic_write(pos, R)
            self.spin_for(0.2)
            self.place_target = place
            ok = self.run()
            if not ok:
                self.get_logger().error(f'目标 {i + 1} 失败，停止')
                return False
        return True


def main():
    rclpy.init()
    node = FastPlaceThree()
    try:
        ok = node.run_three()
        node.get_logger().info('三个目标全部完成' if ok else '三个目标失败')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
