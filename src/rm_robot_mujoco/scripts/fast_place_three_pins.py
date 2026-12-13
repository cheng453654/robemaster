#!/usr/bin/env python3
"""三工位真实定位销：三个独立杯子，按顺序抓取并放到三个固定位置。"""
import importlib.util
import math
import os

import rclpy

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'fast_place_demo', os.path.join(HERE, 'fast_place_demo.py'))
fpd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fpd)
CD = fpd.demo

CUP_NAMES = ['str3d_1', 'str3d_2', 'str3d_3']
PLACES = [
    (0.10, 0.20, 0.1974),
    (0.30, 0.20, 0.1974),
    (0.20, 0.40, 0.1974),
]
# 与 make_three_scene.py 的 TARGETS 一致
TARGETS = [
    ((-0.30, -0.50, 0.20), 0.0),
    ((0.00, -0.50, 0.35), 60.0),
    ((0.30, -0.50, 0.45), 120.0),
]
CUP_HALF = 0.075
PLATE_HALF_T = 0.010


def Rx(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


class FastPlaceThreePins(fpd.FastPlaceDemo):
    def __init__(self):
        super().__init__()
        self.cup_poses = {}
        self.current_target = CUP_NAMES[0]
        self.place_target = fpd.PLACE_POS

    # ------------------------------------------------------------- 订阅
    def _free_joint_cb(self, msg):
        for js in msg.free_joints:
            p = js.pose.pose.position
            q = js.pose.pose.orientation
            if js.name in CUP_NAMES:
                self.cup_poses[js.name] = (
                    (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
                if js.name == self.current_target:
                    self.object_position = (p.x, p.y, p.z)
                    self.object_quat = (q.x, q.y, q.z, q.w)
                    tw = js.twist.twist
                    self.object_twist = (
                        (tw.linear.x, tw.linear.y, tw.linear.z),
                        (tw.angular.x, tw.angular.y, tw.angular.z))
            elif js.name == 'part4_pin_marker':
                self.pin_pose = ((p.x, p.y, p.z),
                                 (q.x, q.y, q.z, q.w))

    # ------------------------------------------------------------- MoveIt 对象
    def _kinematic_write(self, p_obj, R_obj):
        q = CD.quat_from_matrix(R_obj)
        fs = fpd.demo.FreeJointState()
        fs.name = self.current_target
        fs.pose.header.frame_id = 'world'
        fs.pose.pose.position = CD.Point(
            x=float(p_obj[0]), y=float(p_obj[1]), z=float(p_obj[2]))
        fs.pose.pose.orientation = CD.Quaternion(
            x=q[1], y=q[2], z=q[3], w=q[0])
        fs.twist.header.frame_id = 'world'
        fs.twist.twist.linear = CD.Vector3(x=0.0, y=0.0, z=0.0)
        fs.twist.twist.angular = CD.Vector3(x=0.0, y=0.0, z=0.0)
        req = CD.SetFreeJointState.Request()
        req.free_joints = [fs]
        self.kinematic_client.call_async(req)

    def _remove_target(self):
        target = CD.CollisionObject()
        target.header.frame_id = 'base_link'
        target.id = self.current_target
        target.operation = CD.CollisionObject.REMOVE
        return self._apply_scene([target])

    def _detach_target(self):
        co = CD.CollisionObject()
        co.header.frame_id = 'gripper_plate'
        co.id = self.current_target
        co.operation = CD.CollisionObject.REMOVE
        att = CD.AttachedCollisionObject()
        att.link_name = 'gripper_plate'
        att.object = co
        scene = CD.PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [att]
        req = CD.ApplyPlanningScene.Request()
        req.scene = scene
        fut = self.scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=5.0)
        res = fut.result()
        return res is not None and res.success

    def _attach_target(self):
        if self.object_position is None or self.object_quat is None:
            return self._fail('没有目标位姿，无法 attach')
        p_tcp, R_tcp = self.tcp_frame_now()
        back = CD.mat_vec(R_tcp, (0.0, 0.0, CD.TCP_OFFSET))
        p_plate = tuple(p_tcp[i] - back[i] for i in range(3))
        d_plate = CD.mat_vec(
            CD.mat_t(R_tcp),
            tuple(self.object_position[i] - p_plate[i] for i in range(3)))
        R_rel = CD.mat_mul(CD.mat_t(R_tcp), CD.quat_to_mat(self.object_quat))
        co = CD.CollisionObject()
        co.header.frame_id = 'gripper_plate'
        co.id = self.current_target
        co.operation = CD.CollisionObject.ADD
        co.primitives = [self._cylinder(0.04, 0.15)]
        co.primitive_poses = [CD.pose_from(d_plate, R_rel)]
        att = CD.AttachedCollisionObject()
        att.link_name = 'gripper_plate'
        att.object = co
        att.touch_links = [
            'link3', 'link4', 'link5', 'gripper_plate',
            'gripper_base_link', 'gripper_link1', 'gripper_link2']
        scene = CD.PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = [att]
        req = CD.ApplyPlanningScene.Request()
        req.scene = scene
        fut = self.scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        res = fut.result()
        if res is None or not res.success:
            return self._fail('attach 目标到 gripper_plate 失败')
        return True

    def _world_objects(self, obj_pose):
        objs = []
        place = CD.CollisionObject()
        place.header.frame_id = 'base_link'
        place.id = 'place_table'
        place.operation = CD.CollisionObject.ADD
        place.primitives = [self._box((0.40, 0.40, 0.15))]
        place.primitive_poses = [self._pose(0.2, 0.3, 0.075)]
        objs.append(place)

        target = CD.CollisionObject()
        target.header.frame_id = 'base_link'
        target.id = self.current_target
        target.operation = CD.CollisionObject.ADD
        target.primitives = [self._cylinder(0.04, 0.15)]
        target.primitive_poses = [
            self._pose(obj_pose[0], obj_pose[1], obj_pose[2])]
        objs.append(target)

        for name in CUP_NAMES:
            if name == self.current_target:
                continue
            pose = self.cup_poses.get(name)
            if pose is None:
                continue
            co = CD.CollisionObject()
            co.header.frame_id = 'base_link'
            co.id = name
            co.operation = CD.CollisionObject.ADD
            co.primitives = [self._cylinder(0.04, 0.15)]
            co.primitive_poses = [self._pose(*pose[0])]
            objs.append(co)

        # 立柱在 MuJoCo 里是纯视觉支撑，不放进 MoveIt 碰撞场景。
        return objs

    # ------------------------------------------------------------- 放置/流程
    def place_flat(self, obj0):
        old = fpd.PLACE_POS
        fpd.PLACE_POS = self.place_target
        try:
            return super().place_flat(obj0)
        finally:
            fpd.PLACE_POS = old

    def run_sequence(self):
        # 杯子沿 -y 排列，从相邻杯子相反的外侧接近
        preferred_az = {
            'str3d_1': -60.0,
            'str3d_2': -60.0,
            'str3d_3': -75.0,
        }
        for name, place in zip(CUP_NAMES, PLACES):
            self.current_target = name
            # 目标切换后必须等这个杯子的新自由关节状态，否则 run() 会
            # 拿上一个杯子（已被放到台面）的旧位姿去抓取，导致杯子
            # 被 set_free_joint_state 从销上瞬移过去。
            self.object_position = None
            self.object_quat = None
            self.object_twist = None
            self.preferred_az = preferred_az.get(name)
            self.place_target = place
            pose = self.cup_poses.get(name)
            self.get_logger().info(
                f'=== 目标 {name}, pose={pose}, place={place} ===')
            if not self.run():
                self.get_logger().error(f'{name} 失败')
                return False
            self._detach_target()
            self.spin_for(0.1)
        return True


def main():
    rclpy.init()
    node = FastPlaceThreePins()
    try:
        ok = node.run_sequence()
        node.get_logger().info('三个杯子全部完成' if ok else '三个杯子失败')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
