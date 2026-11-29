#!/usr/bin/env python3
"""实时查看灯窗/方窗检测与分支判定。

订阅相机彩色图 + PnP 位姿，把检测结果画在画面上并用窗口显示：
  绿框  = 形状判据选中的方窗候选
  红框  = 被判据排除的连通域
  品红圈 = 最终选用的三个方窗（三角形筛选后）
  青圈  = 按发布位姿投影的模型三个方窗位置

用法：
  source /opt/ros/humble/setup.bash && source ~/learn_ws/install/setup.bash
  conda activate foundationpose_ros
  python3 tools/branch_debug_view.py
"""

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int32MultiArray

R_OFW = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
J_W = np.array([99.9, 0.0, 0.0]) * 0.001
J_OBJ = np.array([0.0, 0.0, -99.9]) * 0.001
TEX = "/home/cheng/learn_ws/src/learn_camera_d435/models/part4_mark.png"
UV = 150.0


def square_centers_world():
    """贴图里三个小方窗的中心（世界系）。"""
    img = cv2.imread(TEX, cv2.IMREAD_GRAYSCALE)
    size = img.shape[0]
    mask = (img > 60).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    pts = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 40000:
            continue
        ys, xs = np.nonzero(lab == i)
        if len(xs) < 5:
            continue
        u = (xs.mean() + 0.5) / size
        v = 1.0 - (ys.mean() + 0.5) / size
        p = np.array([(u - 0.5) * UV, (v - 0.5) * UV, 0.0]) * 0.001
        pts.append(R_OFW @ p + J_W)
    return np.array(pts)


class DebugView(Node):
    def __init__(self):
        super().__init__("branch_debug_view")
        self.bridge = CvBridge()
        self.color = self.K = self.D = self.pose = None
        self.sq_model = square_centers_world()
        q = qos_profile_sensor_data
        self.create_subscription(Image, "/camera/color/image_raw",
                                 self._img, q)
        self.create_subscription(CameraInfo, "/camera/color/camera_info",
                                 self._info, q)
        self.create_subscription(PoseStamped, "/pnp/object_pose",
                                 self._pose, q)
        self.bbox = None
        self.create_subscription(Int32MultiArray, "/pnp/bbox",
                                 lambda m: setattr(self, "bbox",
                                                   list(m.data)), q)
        self.get_logger().info("等待图像与位姿...")

    def _img(self, msg):
        self.color = self.bridge.imgmsg_to_cv2(msg, "bgr8")

    def _info(self, msg):
        if len(msg.k) == 9:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.D = np.array(msg.d) if len(msg.d) else np.zeros(5)

    def _pose(self, msg):
        self.pose = msg

    def render(self):
        if self.color is None or self.K is None:
            return None
        vis = self.color.copy()
        gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
        # 与节点一致：只在 YOLO 框（外扩 30%）内检测
        if self.bbox is not None and len(self.bbox) == 4:
            x0, y0, x1, y1 = self.bbox
            mx = int(0.3 * (x1 - x0))
            my = int(0.3 * (y1 - y0))
            ox = max(x0 - mx, 0)
            oy = max(y0 - my, 0)
            ex = min(x1 + mx, gray.shape[1] - 1)
            ey = min(y1 + my, gray.shape[0] - 1)
            g_s = gray[oy:ey, ox:ex]
        else:
            ox = oy = 0
            g_s = gray
        thr, _ = cv2.threshold(g_s, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = (g_s > max(thr, 1)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in cnts]
        amax = max(areas) if areas else 0
        comps = []
        for c, a in zip(cnts, areas):
            if a < 6 or a > 800 or (amax > 0 and a > 0.35 * amax):
                continue
            x, y, w, h = cv2.boundingRect(c)
            ext = a / float(w * h + 1e-6)
            asp = w / float(max(h, 1))
            sol = a / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
            hi = cv2.convexHull(c, returnPoints=False)
            try:
                df = cv2.convexityDefects(c, hi)
            except cv2.error:
                df = None
            mdef = 0.0 if df is None else float(df[:, 0, 3].max()) / 256.0
            ok = (ext > 0.55 and 0.45 < asp < 2.2 and sol > 0.75
                  and mdef < 0.25 * np.sqrt(a + 1e-6))
            col = (0, 255, 0) if ok else (0, 0, 255)
            cv2.rectangle(vis, (x + ox, y + oy), (x + w + ox, y + h + oy),
                          col, 1)
            if ok:
                M = cv2.moments(c)
                comps.append((M["m10"] / M["m00"] + ox,
                              M["m01"] / M["m00"] + oy))
        # 与节点一致：候选多于 3 时按三角形边长比挑出最像模型的三个
        chosen = list(comps)
        if len(comps) > 3 and len(self.sq_model) == 3:
            mp = self.sq_model
            md = np.sort(np.array([
                np.linalg.norm(mp[0] - mp[1]),
                np.linalg.norm(mp[0] - mp[2]),
                np.linalg.norm(mp[1] - mp[2])]) /
                max(np.linalg.norm(mp[0] - mp[1]),
                    np.linalg.norm(mp[0] - mp[2]),
                    np.linalg.norm(mp[1] - mp[2])))
            best_t, best_e = None, 1e9
            for ii in range(len(comps)):
                for jj in range(ii + 1, len(comps)):
                    for kk in range(jj + 1, len(comps)):
                        t3 = [comps[ii], comps[jj], comps[kk]]
                        dd = np.array([
                            np.hypot(t3[0][0] - t3[1][0], t3[0][1] - t3[1][1]),
                            np.hypot(t3[0][0] - t3[2][0], t3[0][1] - t3[2][1]),
                            np.hypot(t3[1][0] - t3[2][0], t3[1][1] - t3[2][1])])
                        dd = np.sort(dd / max(dd.max(), 1e-6))
                        e = float(np.abs(dd - md).sum())
                        if e < best_e:
                            best_e, best_t = e, t3
            if best_t is not None and best_e < 0.12:
                chosen = best_t
            else:
                chosen = []
        for p in chosen:
            cv2.circle(vis, (int(p[0]), int(p[1])), 6, (255, 0, 255), 2)
        for p in comps:
            if all(abs(p[0] - q[0]) > 1 or abs(p[1] - q[1]) > 1
                   for q in chosen):
                cv2.circle(vis, (int(p[0]), int(p[1])), 3, (0, 165, 255), 1)
        if self.pose is not None:
            q = self.pose.pose.orientation
            x, y, z, w = q.x, q.y, q.z, q.w
            Rob = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
                 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w),
                 1 - 2 * (x * x + y * y)]])
            t = np.array([self.pose.pose.position.x,
                          self.pose.pose.position.y,
                          self.pose.pose.position.z])
            Rw = Rob @ R_OFW.T
            tw = t - Rob @ J_OBJ
            rvec, _ = cv2.Rodrigues(Rw)
            # 画物体坐标轴：+X 红、+Y 绿、+Z 蓝（世界系里 x=(0,1,0)、
            # y=(0,0,-1)、z=(-1,0,0)）
            jw = J_W
            axes = [(np.array([0.0, 0.0, -0.04]), (0, 0, 255), "+X"),
                    (np.array([0.0, 0.04, 0.0]), (0, 255, 0), "+Y"),
                    (np.array([-0.04, 0.0, 0.0]), (255, 0, 0), "+Z")]
            p0, _ = cv2.projectPoints(jw.reshape(1, 3), rvec, tw,
                                      self.K, self.D)
            p0 = p0.reshape(2)
            for off, col, name in axes:
                pe, _ = cv2.projectPoints((jw + off).reshape(1, 3), rvec,
                                          tw, self.K, self.D)
                pe = pe.reshape(2).astype(int)
                cv2.arrowedLine(vis, tuple(p0.astype(int)),
                                tuple(pe), col, 2, tipLength=0.2)
                cv2.putText(vis, name, tuple(pe), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1)
        if self.bbox is not None and len(self.bbox) == 4:
            x0, y0, x1, y1 = self.bbox
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
            cv2.putText(vis, "YOLO", (x0, max(y0 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(vis, f"Otsu={thr:.0f} squares={len(comps)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return vis

    def spin_view(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.03)
            vis = self.render()
            if vis is None:
                continue
            cv2.imshow("branch_debug_view", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
        cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = DebugView()
    try:
        node.spin_view()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
