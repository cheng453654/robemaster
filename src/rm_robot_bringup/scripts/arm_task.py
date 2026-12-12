#!/usr/bin/python3
"""把"抓取目标 / 插入目标"两条命令做成服务，图形界面只管调用。

服务（std_srvs/Trigger）：
  /grasp_target   抓取台面上的 str3d 目标，竖直抬起来
  /insert_target  把夹着的目标从上往下套到 part4 的立柱上

状态话题：
  /task_status (std_msgs/String)  形如 "抓取：开始 / 完成 / 失败"

为什么不用普通的 executor + 服务回调直接跑：
  动作序列要跑几十秒，里面一边发 action 目标一边 spin 等结果。如果服务
  回调里同步执行，序列内部的 spin_until_future_complete 会和正在 spin
  这个节点的 executor 抢同一个节点（rclpy 会报 executor 冲突、或者干脆
  卡死）。所以这里自己写主循环：spin_once 只负责收请求，回调只记下要跑
  哪个任务；主循环发现有任务时退出来，在"没有 executor 在 spin"的状态下
  把整条序列同步跑完。

序列本身复用 grasp_demo.py 的 GraspDemo（同一套抓取参数和运动原语），
抓取和插入的参数都可以用 --ros-args -p 覆盖。
"""

import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from grasp_demo import GraspDemo

TASK_LABELS = {'grasp': '抓取', 'insert': '插入'}


class ArmTask(GraspDemo):
    def __init__(self):
        super().__init__('arm_task')
        self._pending = None
        self.status_pub = self.create_publisher(String, '/task_status', 10)
        self.create_service(Trigger, '/grasp_target', self._make_service('grasp'))
        self.create_service(Trigger, '/insert_target', self._make_service('insert'))

    def _make_service(self, task):
        # 回调里只登记任务，真正的动作在主循环里跑
        def handler(request, response):
            if self._pending is not None:
                response.success = False
                response.message = '有任务正在执行，等它结束再来'
                return response
            self._pending = task
            response.success = True
            response.message = '已收到，开始执行'
            return response
        return handler

    def publish_status(self, text):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)
        self.get_logger().info(text)

    def dispatch(self, task):
        label = TASK_LABELS[task]
        self.last_failure = None
        self.publish_status(f'{label}：开始')
        try:
            if task == 'grasp':
                # 抓完停在"夹着物体、竖直抬起"的状态，接着就能插入
                ok = self.grasp() and self.check_grasped()
            else:
                ok = self.insert()
        except Exception as exc:          # 序列里出任何异常都别把服务端弄挂
            self.last_failure = f'{type(exc).__name__}: {exc}'
            self.get_logger().error(f'{label}异常：{exc}')
            ok = False
        if ok:
            self.publish_status(f'{label}：完成')
        elif self.last_failure:
            self.publish_status(f'{label}：失败：{self.last_failure}')
        else:
            self.publish_status(f'{label}：失败')
        return ok


def main():
    rclpy.init()
    node = ArmTask()
    try:
        while rclpy.ok():
            # 只在这里 spin：请求进了 pending，再退出 spin 去跑序列
            rclpy.spin_once(node, timeout_sec=0.05)
            task = node._pending
            if task is not None:
                node._pending = None
                node.dispatch(task)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
