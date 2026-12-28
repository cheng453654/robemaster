#!/usr/bin/env python3
"""YOLO-Pose + PnP 位姿节点（只做 pillar / 装配柱）。

流程：
  彩色图 ──→ OpenVINO YOLO-Pose 检测 ──→ pillar 的 4 个角点 (TL/TR/BL/BR)
        ──→ solvePnPRansac + LM 精修 ──→ 6D 位姿
        ──→ 发布 PoseStamped + TF + 调试图

和 FoundationPose 节点相比：
  · 不需要深度、不需要 SAM、不需要初值
  · 每帧独立解算，不累积漂移
  · 依赖 OpenVINO 模型（pose_detect_pkg 的推理代码）

3D 点来自 BIT_RM_eng_vision 的 world_points.yaml（单位 mm），
这里换算成米后参与解算，输出位姿单位为米。
"""

import os
import sys
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster

_HERE = os.path.dirname(os.path.realpath(__file__))
OV_PKG_PATHS = [
    # 仓库自带的 vendored 副本（换机器也能用）
    os.path.join(_HERE, "..", "..", "BIT_RM_eng_vision", "src",
                 "pose_detect_pkg"),
    # 兼容原来外部项目路径
    "/home/cheng/my_program/ros2_ws/src/BIT_RM_eng_vision/src/pose_detect_pkg",
    "/home/cheng/my_program/ros2_ws/install/pose_detect_pkg/lib/python3.10/site-packages",
]

# pillar 四个角点的 3D 坐标（物体/世界坐标系，单位 mm）。
# 来源：BIT_RM_eng_vision/src/pnp_solver_pkg/config/world_points.yaml
#   TL -> blt, TR -> brt, BL -> blb, BR -> brb
# 4 个角点按 CAD 灯窗外角标定（数据集原值为对称正方形 ±39.35，
# 实测 x=±39.7 吻合，y 上方 +44.0 / 下方 -35.0，整体偏移约 4.4mm）。
# 标签映射按 mesh 角 -> 数据集标签的循环顺序。
PILLAR_WORLD_POINTS_MM = {
    "TL": (99.9, 39.7, 35.0),
    "TR": (99.9, -39.7, 35.2),
    "BL": (99.9, 39.7, -44.0),
    "BR": (99.9, -39.7, -44.0),
    # ring = 柱体顶面圆环中心。实测（5 点重投影扫描）落在世界原点，
    # 与 CAD 一致：L 平面 x=99.9 mm，柱高 100 mm。
    # 它是唯一非共面点，用来消除 4 点平面 PnP 的深度歧义。
    "ring": (0.0, 0.0, 0.0),
}
# 画框顺序：TL -> TR -> BR -> BL -> TL
ORDER = ("TL", "TR", "BR", "BL")
# 参与解算的顺序：先四角，再 ring
SOLVE_ORDER = ORDER + ("ring",)

# 物体系原点 = 圆柱和正方形（L 平面）的连接处，即四个角点的中心。
# 它在世界系里的坐标是 (99.9, 0, 0) mm（ring 在原点，L 平面在 x=99.9）。
# 物体系 Z 朝上，所以该点在物体系里是 (0, 0, -99.9) mm。
JUNCTION_IN_WORLD_M = np.array([99.9, 0.0, 0.0]) * 0.001
JUNCTION_IN_OBJ_M = np.array([0.0, 0.0, -99.9]) * 0.001

# 世界系 -> 物体系（Z 朝上、X 朝前）的旋转矩阵。
# 世界系：x 从柱顶指向底座（沿柱轴），y/z 在 L 平面内
# 物体系：Z = -世界x（朝上），X = 世界y，Y = -世界z
# 列为物体系三个轴在世界系里的坐标
R_OBJ_FROM_WORLD = np.array([
    [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
])


def _import_detect_roi():
    try:
        from pose_detect_pkg import detect_roi
        return detect_roi
    except ImportError:
        for p in OV_PKG_PATHS:
            if p not in sys.path:
                sys.path.insert(0, p)
        from pose_detect_pkg import detect_roi
        return detect_roi


class PosePnpNode(Node):
    def __init__(self):
        super().__init__("pose_pnp")

        self.model_path = str(self.declare_parameter("model_path", "").value)
        self.class_name = str(self.declare_parameter("class_name", "pillar").value)
        self.conf = float(self.declare_parameter("conf", 0.5).value)
        self.ov_device = str(self.declare_parameter("ov_device", "CPU").value)
        self.kpt_score_min = float(self.declare_parameter(
            "kpt_score_min", 0.3).value)
        # 调试图里坐标轴长度（米）
        self.axis_length = float(self.declare_parameter(
            "axis_length", 0.05).value)
        # 用深度锚定 PnP 的尺度（消除平面点 PnP 的尺度歧义）
        self.depth_anchor = bool(self.declare_parameter(
            "depth_anchor", True).value)
        self.depth_min_pixels = int(self.declare_parameter(
            "depth_min_pixels", 20).value)
        # 时序滤波：跳变门限 + 指数平滑
        self.pose_filter = bool(self.declare_parameter(
            "pose_filter", True).value)
        self.max_jump_mm = float(self.declare_parameter(
            "max_jump_mm", 30.0).value)
        self.max_jump_deg = float(self.declare_parameter(
            "max_jump_deg", 15.0).value)
        self.smooth_alpha = float(self.declare_parameter(
            "smooth_alpha", 0.2).value)
        self.filt_R = None
        self.filt_t = None
        self.reject_streak = 0
        self.process_rate = float(self.declare_parameter(
            "process_rate", 30.0).value)

        # ---- 4 重对称分支校正 ----
        # 4 角点 + 环心的构型绕柱轴 4 重对称，PnP 的偏航有 90° 歧义。
        # 用灯窗贴图（part4_mark.png）的亮点位置给 4 个分支打分：
        # 把亮点投影到画面上，哪一个分支让亮点落在真实灯条上就选哪个。
        self.branch_check = bool(self.declare_parameter(
            "branch_check", True).value)
        self.texture_path = str(self.declare_parameter(
            "texture_path",
            "/home/cheng/learn_ws/src/learn_camera_d435/models/"
            "part4_mark.png").value)
        self.texture_span_mm = float(self.declare_parameter(
            "texture_span_mm", 150.0).value)
        # 贴图坐标 -> 物体系 xy 的偏转（用于校准贴图与物体系的朝向关系）
        self.texture_yaw_offset_deg = float(self.declare_parameter(
            "texture_yaw_offset_deg", 0.0).value)
        # 4 个分支里 90°/270° 与正确解差异极大（得分≈0），180° 分支
        # 只差在"三个小方窗"那个角，得分差约 3%，所以阈值设 1.02
        self.branch_min_margin = float(self.declare_parameter(
            "branch_min_margin", 1.02).value)
        # 连续偏航细搜：实测在当前成像条件下目标函数是平的（灯条只占
        # 二十来个像素，还有中央柱体反光），细搜只会引入噪声，所以默认
        # 关闭；连续偏航由 PnP 关键点（重投影 0.6px）给出。
        # 需要时可设成 10（±10°）重新启用。
        self.branch_refine_range_deg = float(self.declare_parameter(
            "branch_refine_range_deg", 0.0).value)
        self._last_branch_log = 0.0
        self.branch_prev_R = None
        # 分支投票：单帧证据弱（180° 只差几个百分点），攒够多数票才切换
        self.branch_vote_window = int(self.declare_parameter(
            "branch_vote_window", 9).value)
        self.branch_vote_min = int(self.declare_parameter(
            "branch_vote_min", 5).value)
        self.branch_votes = deque(maxlen=max(1, self.branch_vote_window))
        # 形状法（方窗 4 选 1）的稳定窗口：连续 3 帧同一分支才生效
        self._shape_hist = deque(maxlen=5)
        # 形状法 4 选 1 是否覆盖贴图投票。CAD 方窗布局与实物不一致，
        # 标定前默认关闭（贴图 L 图案的投票更可靠）
        self.shape_override = bool(self.declare_parameter(
            "shape_override", True).value)
        # 强制分支（0..3，-1=关闭）：用于一次性标定"哪个分支才是对的"
        self.force_branch = int(self.declare_parameter(
            "force_branch", -1).value)
        self._last_vote_time = 0.0
        self.branch_min_face_cos = float(self.declare_parameter(
            "branch_min_face_cos", 0.5).value)
        self.branch_min_samples = int(self.declare_parameter(
            "branch_min_samples", 30).value)
        self.mark_samples_fine = None
        self.mark_weights = None
        self.square_samples_world = None
        self.square_center_world = None
        self.square_centers_world = None
        self.template_world_quad = None
        self.template_img = None
        self.mark_samples_world = self._build_mark_samples()

        image_topic = str(self.declare_parameter(
            "image_topic", "/camera/color/image_raw").value)
        info_topic = str(self.declare_parameter(
            "camera_info_topic", "/camera/color/camera_info").value)
        depth_topic = str(self.declare_parameter(
            "depth_topic", "/camera/depth/image_raw").value)
        self.pose_topic = str(self.declare_parameter(
            "pose_topic", "/pnp/object_pose").value)
        debug_topic = str(self.declare_parameter(
            "debug_image_topic", "/pnp/debug_image").value)
        self.object_frame = str(self.declare_parameter(
            "object_frame", "pillar").value)
        self.publish_tf = bool(self.declare_parameter("publish_tf", True).value)
        self.publish_debug = bool(self.declare_parameter(
            "publish_debug_image", True).value)

        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(f"找不到 OpenVINO 模型: {self.model_path!r}")
        self.detect_roi = _import_detect_roi()
        self.detect_roi.configure(self.model_path, self.ov_device)
        if self.class_name not in self.detect_roi.CLASS_NAMES.values():
            raise ValueError(
                f"类别 {self.class_name!r} 不存在；"
                f"模型类别: {self.detect_roi.CLASS_NAMES}")

        self.bridge = CvBridge()
        self.K = None
        self.D = None
        self.camera_frame = "camera_color_optical_frame"
        self.latest_msg = None
        self.depth = None

        self.create_subscription(Image, image_topic, self._image_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self._info_cb,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self._depth_cb,
                                 qos_profile_sensor_data)
        self.pose_pub = self.create_publisher(
            PoseStamped, self.pose_topic, qos_profile_sensor_data)
        self.debug_pub = self.create_publisher(
            Image, debug_topic, qos_profile_sensor_data)
        from std_msgs.msg import Int32MultiArray
        self.bbox_pub = self.create_publisher(
            Int32MultiArray, "/pnp/bbox", qos_profile_sensor_data)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        self.create_timer(1.0 / max(self.process_rate, 1.0), self._process)
        self.get_logger().info(
            f"PnP 就绪: 模型={os.path.basename(self.model_path)} "
            f"类别={self.class_name} conf={self.conf} device={self.ov_device}")

    # ---------------- 回调 ----------------

    def _image_cb(self, msg):
        self.latest_msg = msg

    def _depth_cb(self, msg):
        try:
            if msg.encoding == "32FC1":
                d = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
            else:
                raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                d = raw.astype(np.float32) * 0.001
        except Exception:  # noqa: BLE001
            return
        d = np.asarray(d, dtype=np.float32)
        d[~np.isfinite(d)] = 0.0
        d[d < 0.05] = 0.0
        self.depth = d

    def _depth_at(self, pts, r=4):
        """在给定像素点周围取小块的深度中值（米），点不足返回 None。"""
        if self.depth is None:
            return None
        h, w = self.depth.shape[:2]
        vals = []
        for x, y in pts:
            x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, w)
            y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, h)
            patch = self.depth[y0:y1, x0:x1]
            v = patch[patch > 0.05]
            if v.size:
                vals.append(v)
        if not vals:
            return None
        allv = np.concatenate(vals)
        if allv.size < self.depth_min_pixels:
            return None
        return float(np.median(allv))

    def _info_cb(self, msg):
        if len(msg.k) == 9:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.D = np.array(msg.d, dtype=np.float64).reshape(-1)
            if msg.header.frame_id:
                self.camera_frame = msg.header.frame_id

    # ---------------- 主流程 ----------------

    def _process(self):
        msg = self.latest_msg
        if msg is None or self.K is None:
            return
        self.latest_msg = None
        self.depth = None

        try:
            color = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"图像转换失败: {exc}")
            return

        t0 = time.perf_counter()
        try:
            dets = self.detect_roi.extract_poses_and_bboxes(
                color, class_name=self.class_name, conf_thres=self.conf)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"检测失败: {exc}")
            return
        t_det = (time.perf_counter() - t0) * 1000

        if not dets:
            self._publish_debug(color, msg, None, None, 0, 0.0, t_det)
            return

        # 取置信度最高的 pillar
        det = max(dets, key=lambda d: float(d.get("score", 0.0)))
        pose_kpts = det.get("pose", {}) or {}

        img_pts, obj_pts, names = [], [], []
        for name in SOLVE_ORDER:
            kp = pose_kpts.get(name)
            if kp is None or float(kp.get("score", 0.0)) < self.kpt_score_min:
                continue
            img_pts.append([float(kp["x"]), float(kp["y"])])
            obj_pts.append(list(PILLAR_WORLD_POINTS_MM[name]))
            names.append(name)

        if len(img_pts) < 4:
            self._publish_debug(color, msg, None, None, len(img_pts), 0.0,
                                t_det, note=f"关键点不足 {len(img_pts)}/4")
            return

        img_pts = np.array(img_pts, dtype=np.float64)
        obj_pts = np.array(obj_pts, dtype=np.float64) * 0.001  # mm -> m

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, self.K, self.D,
            iterationsCount=3000, reprojectionError=3.5, confidence=0.99,
            flags=cv2.SOLVEPNP_SQPNP)
        if not ok or inliers is None or len(inliers) < 4:
            self._publish_debug(color, msg, None, None, len(img_pts), 0.0,
                                t_det, note="PnP 失败")
            return

        idx = inliers.ravel().astype(int)
        rvec, tvec = cv2.solvePnPRefineLM(
            obj_pts[idx], img_pts[idx], self.K, self.D, rvec, tvec,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT,
                      100, 1e-8))
        # 统一压成 (3,)，后面按标量格式化/发布
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3)

        proj, _ = cv2.projectPoints(obj_pts[idx], rvec, tvec, self.K, self.D)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts[idx],
                                   axis=1).mean())

        # ---- 用深度锚定尺度（消除平面点 PnP 的尺度歧义）----
        if self.depth_anchor and tvec[2] > 0.1:
            corner_pts = [p for nm, p in zip(names, img_pts) if nm in ORDER]
            z_meas = self._depth_at(corner_pts)
            if z_meas is not None and z_meas > 0.1:
                scale = z_meas / float(tvec[2])
                if 0.3 < scale < 3.0:
                    tvec = tvec * scale
                    if int(time.time() * 2) % 10 == 0:
                        self.get_logger().info(
                            f"[锚定] PnP z={float(tvec[2] / scale):.3f} "
                            f"深度={z_meas:.3f} 缩放={scale:.3f}")

        # ---- 4 重对称分支校正（灯窗亮点对齐度）----
        R, _ = cv2.Rodrigues(rvec)
        x0 = int(max(img_pts[:, 0].min(), 0))
        y0 = int(max(img_pts[:, 1].min(), 0))
        x1 = int(min(img_pts[:, 0].max(), color.shape[1] - 1))
        y1 = int(min(img_pts[:, 1].max(), color.shape[0] - 1))
        mx = int(0.3 * (x1 - x0))
        my = int(0.3 * (y1 - y0))
        roi = (max(x0 - mx, 0), max(y0 - my, 0),
               min(x1 + mx, color.shape[1] - 1),
               min(y1 + my, color.shape[0] - 1))
        self.bbox_pub.publish(
            __import__("std_msgs.msg", fromlist=["Int32MultiArray"])
            .Int32MultiArray(data=[x0, y0, x1, y1]))
        R, branch = self._fix_branch(R, tvec, color, roi)


        # ---- 时序滤波：跳变门限 + 指数平滑 ----
        Rf, tf, held = self._filter_pose(R, tvec)
        rvec_f, _ = cv2.Rodrigues(Rf)

        self._publish_pose(msg, rvec_f, tf)
        note = f"branch={branch}" + (" HOLD" if held else "")
        self._publish_debug(color, msg, rvec_f, tf, len(img_pts), err, t_det,
                            names=names, note=note)

    # ---------------- 4 重对称分支校正 ----------------

    def _build_mark_samples(self):
        """从贴图里提取灯窗亮点，转成世界系 3D 采样点（米）。

        贴图映射（make_mark_from_cad.py）：
          u = 0.5 + x_mm / UV_SPAN,  v = 0.5 + y_mm / UV_SPAN
        灯窗面是 mesh 的 z=17mm 平面，也就是物体系的 z=0 平面。
        """
        if not self.branch_check:
            return None
        img = cv2.imread(self.texture_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            self.get_logger().warn(f"读不到灯窗贴图: {self.texture_path}")
            return None
        size = img.shape[0]
        ys, xs = np.nonzero(img > 60)
        if len(xs) < self.branch_min_samples:
            self.get_logger().warn("灯窗贴图亮点太少，关闭分支校正")
            return None
        step = max(1, len(xs) // 400)
        xs, ys = xs[::step], ys[::step]
        u = (xs + 0.5) / size
        v = 1.0 - (ys + 0.5) / size
        # 区分度权重：点绕面中心转 180° 后若仍亮，则该点无法区分 180° 分支
        mask = img > 60
        ur = np.clip(1.0 - u, 0, 1)
        vr = np.clip(1.0 - v, 0, 1)
        col = np.clip((ur * size).astype(int), 0, size - 1)
        row = np.clip(((1.0 - vr) * size).astype(int), 0, size - 1)
        weights = (~mask[row, col]).astype(np.float32)
        x_mm = (u - 0.5) * self.texture_span_mm
        y_mm = (v - 0.5) * self.texture_span_mm
        th = np.radians(self.texture_yaw_offset_deg)
        c, s = np.cos(th), np.sin(th)
        # 贴图坐标 -> 物体系（z=0 平面）
        p_obj = np.stack([c * x_mm - s * y_mm,
                          s * x_mm + c * y_mm,
                          np.zeros_like(x_mm)], axis=1) * 0.001
        # 物体系 -> 世界系（R_OBJ_FROM_WORLD 是物体系->世界系；
        # 世界原点在环心，连接处在 (99.9, 0, 0) mm）
        p_world = (R_OBJ_FROM_WORLD @ p_obj.T).T + JUNCTION_IN_WORLD_M
        # 连续偏航细搜用的子集（每帧要投影几十个角度，点数减半）
        self.mark_samples_fine = (p_world[::2] if len(p_world) > 200
                                  else p_world)
        self.mark_weights = weights
        # 三小方窗（区分 180° 的角）单独采样：面积远小于 L 的连通域
        n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), 8)
        small_ids = [i for i in range(1, n_lab)
                     if stats[i, cv2.CC_STAT_AREA] < 40000]
        if small_ids:
            sq_mask = np.isin(lab, small_ids)
            ys2, xs2 = np.nonzero(sq_mask)
            step2 = max(1, len(xs2) // 150)
            xs2, ys2 = xs2[::step2], ys2[::step2]
            u2 = (xs2 + 0.5) / size
            v2 = 1.0 - (ys2 + 0.5) / size
            x2 = (u2 - 0.5) * self.texture_span_mm
            y2 = (v2 - 0.5) * self.texture_span_mm
            p2 = np.stack([c * x2 - s * y2, s * x2 + c * y2,
                           np.zeros_like(x2)], 1) * 0.001
            self.square_samples_world = (
                R_OBJ_FROM_WORLD @ p2.T).T + JUNCTION_IN_WORLD_M
            self.square_center_world = self.square_samples_world.mean(axis=0)
            # 每个方窗的独立中心（判"三点排布"用）
            cen_list = []
            for i in small_ids:
                ys_i, xs_i = np.nonzero(lab == i)
                if len(xs_i) < 5:
                    continue
                ui = (xs_i.mean() + 0.5) / size
                vi = 1.0 - (ys_i.mean() + 0.5) / size
                xi = (ui - 0.5) * self.texture_span_mm
                yi = (vi - 0.5) * self.texture_span_mm
                pi = np.array([c * xi - s * yi, s * xi + c * yi, 0.0]) * 0.001
                cen_list.append(R_OBJ_FROM_WORLD @ pi + JUNCTION_IN_WORLD_M)
            self.square_centers_world = (np.array(cen_list)
                                         if cen_list else None)
            # 小模板 NCC：以三小方窗中心为中心，取 44x44mm 的贴图区域
            cx_mm, cy_mm = float(x2.mean()), float(y2.mean())
            half = 22.0
            corners_mm = np.array([[cx_mm - half, cy_mm - half],
                                   [cx_mm + half, cy_mm - half],
                                   [cx_mm + half, cy_mm + half],
                                   [cx_mm - half, cy_mm + half]])
            pc_obj = np.stack([corners_mm[:, 0], corners_mm[:, 1],
                               np.zeros(4)], 1) * 0.001
            self.template_world_quad = (
                R_OBJ_FROM_WORLD @ pc_obj.T).T + JUNCTION_IN_WORLD_M
            cols = (corners_mm[:, 0] / self.texture_span_mm + 0.5) * size - 0.5
            rows = (0.5 - corners_mm[:, 1] / self.texture_span_mm) * size - 0.5
            Ht = cv2.getPerspectiveTransform(
                np.stack([cols, rows], 1).astype(np.float32),
                np.array([[0, 0], [47, 0], [47, 47], [0, 47]], np.float32))
            self.template_img = cv2.warpPerspective(img, Ht, (48, 48))
        else:
            self.square_samples_world = None
        self.get_logger().info(
            f"灯窗采样点: {len(p_world)} 个（细搜用 "
            f"{len(self.mark_samples_fine)} 个），"
            f"贴图朝向偏置={self.texture_yaw_offset_deg:.1f}°")
        return p_world

    def _fix_branch(self, R, t, color, roi=None):
        """用灯窗亮点对齐度在 4 个 90° 等价位姿里选正确分支。"""
        if self.mark_samples_world is None:
            return R, 0
        R_obj = R @ R_OBJ_FROM_WORLD
        face_n = R_obj[:, 2]                      # 灯窗面法向（物体系 +Z）
        tn = float(np.linalg.norm(t))
        if tn < 1e-6:
            return R, 0
        # 灯窗面要朝向相机（法向指向相机），太斜就不打分
        cos_face = float(np.dot(face_n, -np.asarray(t).reshape(3) / tn))
        # 用"白度"而不是灰度：灯条核心接近白色，本体是队伍色（蓝/红）。
        # 灰度里蓝色本体会被算得和灯条一样亮（B 权重低但 G 高），
        # 白度（三通道取最小）能把灯条单独分出来。
        # 黑白（灰度）通道：灯窗在灰度上就是亮块，与队伍颜色无关
        gray = (cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                if color.ndim == 3 else color)
        h, w = gray.shape[:2]
        scores = None
        sq_scores = None
        if cos_face >= self.branch_min_face_cos:
            scores = []
            sq_scores = []
            # 亮区连通域：L 是一个大块，方窗角是三个小块
            bright = (gray > 100).astype(np.uint8)
            ncc, lab_cc, st_cc, cen_cc = cv2.connectedComponentsWithStats(
                bright, 8)
            areas = [st_cc[i, cv2.CC_STAT_AREA] for i in range(1, ncc)]
            small_cc = []
            if areas:
                amax = max(areas)
                for i in range(1, ncc):
                    a = st_cc[i, cv2.CC_STAT_AREA]
                    if 4 <= a <= 0.35 * amax:
                        small_cc.append(cen_cc[i])
            for k in range(4):
                ang = k * np.pi / 2.0
                Rx = np.array([[1, 0, 0],
                               [0, np.cos(ang), -np.sin(ang)],
                               [0, np.sin(ang), np.cos(ang)]])
                rvec_k, _ = cv2.Rodrigues(R @ Rx)
                pts, _ = cv2.projectPoints(
                    self.mark_samples_world, rvec_k,
                    np.asarray(t, dtype=np.float64).reshape(3),
                    self.K, self.D)
                uv = pts.reshape(-1, 2)
                ok = ((uv[:, 0] >= 1) & (uv[:, 0] < w - 1) &
                      (uv[:, 1] >= 1) & (uv[:, 1] < h - 1))
                if ok.sum() < self.branch_min_samples:
                    scores.append(-1.0)
                    continue
                xs = uv[ok, 0].astype(np.int32)
                ys = uv[ok, 1].astype(np.int32)
                acc = np.zeros(len(xs), np.float32)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        acc = np.maximum(acc, gray[ys + dy, xs + dx])
                scores.append(float(acc.mean()))
                if (self.square_samples_world is not None
                        and self.square_center_world is not None):
                    rv_c, _ = cv2.Rodrigues(R @ Rx)
                    pc, _ = cv2.projectPoints(
                        self.square_centers_world, rv_c,
                        np.asarray(t, dtype=np.float64).reshape(3),
                        self.K, self.D)
                    # 小模板 NCC：把图像按候选位姿透视变换回模板坐标，
                    # 和贴图模板做归一化互相关
                    if (self.template_img is not None
                            and self.template_world_quad is not None):
                        pq, _ = cv2.projectPoints(
                            self.template_world_quad, rv_c,
                            np.asarray(t, dtype=np.float64).reshape(3),
                            self.K, self.D)
                        pq = pq.reshape(-1, 2).astype(np.float32)
                        if (pq[:, 0].min() < 0 or pq[:, 1].min() < 0
                                or pq[:, 0].max() > w - 1
                                or pq[:, 1].max() > h - 1):
                            sq_scores.append(-1.0)
                        else:
                            Hm = cv2.getPerspectiveTransform(
                                pq, np.array([[0, 0], [47, 0], [47, 47],
                                              [0, 47]], np.float32))
                            patch = cv2.warpPerspective(gray, Hm, (48, 48))
                            pv = patch.astype(np.float32)
                            # 两项匹配滤波：模板亮处图像应亮、模板暗处应暗。
                            # NCC 会被"大片暗区"稀释，L 的整块结构反而占便宜。
                            mb = (self.template_img > 60)
                            md = ~mb
                            if mb.sum() < 10 or md.sum() < 10:
                                sq_scores.append(-1.0)
                            else:
                                sq_scores.append(
                                    float(pv[mb].mean() - pv[md].mean()))
                    else:
                        sq_scores.append(-1.0)
                elif self.square_samples_world is not None:
                    rvec_s, _ = cv2.Rodrigues(R @ Rx)
                    pts_s, _ = cv2.projectPoints(
                        self.square_samples_world, rvec_s,
                        np.asarray(t, dtype=np.float64).reshape(3),
                        self.K, self.D)
                    uvs = pts_s.reshape(-1, 2)
                    oks = ((uvs[:, 0] >= 1) & (uvs[:, 0] < w - 1) &
                           (uvs[:, 1] >= 1) & (uvs[:, 1] < h - 1))
                    if oks.sum() >= 10:
                        xss = uvs[oks, 0].astype(np.int32)
                        yss = uvs[oks, 1].astype(np.int32)
                        accs = np.zeros(len(xss), np.float32)
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                accs = np.maximum(
                                    accs, gray[yss + dy, xss + dx])
                        sq_scores.append(float(accs.mean()))
                    else:
                        sq_scores.append(-1.0)
                else:
                    sq_scores.append(-1.0)

        def cand(k):
            a = k * np.pi / 2.0
            Rx = np.array([[1, 0, 0],
                           [0, np.cos(a), -np.sin(a)],
                           [0, np.sin(a), np.cos(a)]])
            return R @ Rx

        # 单帧得分只够投票，不足以直接定案：180° 分支的差距只有几个百分点。
        # 攒够窗口内多数票才切换，短暂遮挡/噪声不会让朝向翻转。
        margin = 0.0
        frame_best = -1
        now = time.time()
        # 目标长时间不可见后，旧票作废
        if self.branch_votes and now - self._last_vote_time > 2.0:
            self.branch_votes.clear()
        if scores is not None:
            base = int(np.argmax(scores))
            comp = (base + 2) % 4
            if (sq_scores is not None and sq_scores[base] >= 0
                    and sq_scores[comp] >= 0):
                frame_best = comp if sq_scores[comp] > sq_scores[base] else base
                hi = max(sq_scores[base], sq_scores[comp])
                lo = min(sq_scores[base], sq_scores[comp])
                margin = 1.0 + max(0.0, hi - lo)
            else:
                frame_best = base
                second = float(np.sort(scores)[-2])
                margin = scores[base] / max(second, 1e-3)
            if scores[frame_best] > 0 and margin >= self.branch_min_margin:
                self.branch_votes.append(frame_best)
                self._last_vote_time = now

        chosen = None
        confident = False
        if self.branch_votes:
            counts = np.bincount(np.asarray(self.branch_votes),
                                 minlength=4)
            top = int(np.argmax(counts))
            if counts[top] >= self.branch_vote_min:
                chosen = top
                confident = True
        if not confident:
            if self.branch_prev_R is not None:
                # 票数不够（遮挡/太斜/票分散）：沿用上一帧朝向，
                # 在 4 个候选里取与上一帧最接近的，避免 180° 翻转抖动
                chosen = min(range(4), key=lambda k: self._rot_deg(
                    cand(k), self.branch_prev_R))
            else:
                chosen = 0

        # 分支只决定 90° 的整数倍；剩下的连续偏航用贴图细搜测出来
        # （PnP 绕灯窗面法线的角度本身很病态，这一步直接替代它）
        delta_deg = 0.0
        if scores is not None and self.branch_refine_range_deg > 0.0:
            delta_deg = self._refine_yaw(R, t, gray, chosen * 90.0,
                                         self.branch_refine_range_deg)

        if now - self._last_branch_log > 2.0:
            self._last_branch_log = now
            votes_str = ("na" if not self.branch_votes else
                         "/".join(str(int(v)) for v in
                                  np.bincount(np.asarray(self.branch_votes),
                                              minlength=4)))
            if scores is None:
                self.get_logger().info(
                    f"灯窗面太斜，不做分支判断 -> 选 {chosen}"
                    f"（{'沿用上一帧' if self.branch_prev_R is not None else 'PnP 原解'}）")
            else:
                self.get_logger().info(
                    f"灯窗分支 单帧打分={np.round(scores, 1)} "
                    f"(margin {margin:.3f}, best={frame_best}) "
                    f"票数={votes_str} -> 选 {chosen}"
                    f"{'（可信）' if confident else '（票数不足，沿用上一帧）'} "
                    f"偏航细搜 δ={delta_deg:+.2f}°")

        # ---- 形状法：找三个小方窗，用三点排布直接定分支 ----
        try:
            # 只在 YOLO 关键点包围盒（外扩 30%）内做形状检测
            if roi is not None:
                ox, oy = roi[0], roi[1]
                g_s = gray[roi[1]:roi[3], roi[0]:roi[2]]
            else:
                ox, oy, g_s = 0, 0, gray
            thr_s, _ = cv2.threshold(g_s, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            m_s = (g_s > max(thr_s, 1)).astype(np.uint8)
            m_s = cv2.morphologyEx(m_s, cv2.MORPH_OPEN,
                                   np.ones((2, 2), np.uint8))
            cnts_s, _ = cv2.findContours(m_s, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
            areas_s = [cv2.contourArea(c_) for c_ in cnts_s]
            amax_s = max(areas_s) if areas_s else 0.0
            cen_sq = []
            for c_ in cnts_s:
                a_ = cv2.contourArea(c_)
                # 相对大小：方窗面积远小于 L（斜视角下 L 可能被压成近似方块）
                if (a_ < 6 or a_ > 800
                        or (amax_s > 0 and a_ > 0.35 * amax_s)):
                    continue
                bb_ = cv2.boundingRect(c_)
                ext_ = a_ / float(bb_[2] * bb_[3] + 1e-6)
                asp_ = bb_[2] / float(max(bb_[3], 1))
                sol_ = a_ / (cv2.contourArea(cv2.convexHull(c_)) + 1e-6)
                hull_i = cv2.convexHull(c_, returnPoints=False)
                try:
                    dft = cv2.convexityDefects(c_, hull_i)
                except cv2.error:
                    dft = None
                max_def = 0.0 if dft is None else \
                    float(dft[:, 0, 3].max()) / 256.0
                if (ext_ > 0.55 and 0.45 < asp_ < 2.2 and sol_ > 0.75
                        and max_def < 0.25 * np.sqrt(a_ + 1e-6)):
                    M_ = cv2.moments(c_)
                    if M_["m00"] > 1e-6:
                        cen_sq.append((M_["m10"] / M_["m00"] + ox,
                                       M_["m01"] / M_["m00"] + oy))
            # 候选多于 3 个时，用"三角形边长比"（与位姿无关）挑出
            # 与模型三小方窗最相似的一组，排除误检
            if (len(cen_sq) > 3
                    and self.square_centers_world is not None):
                mp = self.square_centers_world
                md = np.array([
                    np.linalg.norm(mp[0] - mp[1]),
                    np.linalg.norm(mp[0] - mp[2]),
                    np.linalg.norm(mp[1] - mp[2])])
                md = np.sort(md / md.max())
                best_t, best_e = None, 1e9
                for ii in range(len(cen_sq)):
                    for jj in range(ii + 1, len(cen_sq)):
                        for kk in range(jj + 1, len(cen_sq)):
                            t3 = [cen_sq[ii], cen_sq[jj], cen_sq[kk]]
                            dd = np.array([
                                np.hypot(t3[0][0] - t3[1][0],
                                         t3[0][1] - t3[1][1]),
                                np.hypot(t3[0][0] - t3[2][0],
                                         t3[0][1] - t3[2][1]),
                                np.hypot(t3[1][0] - t3[2][0],
                                         t3[1][1] - t3[2][1])])
                            dd = np.sort(dd / max(dd.max(), 1e-6))
                            e = float(np.abs(dd - md).sum())
                            if e < best_e:
                                best_e, best_t = e, t3
                if best_t is not None and best_e < 0.12:
                    cen_sq = list(best_t)
                elif best_t is not None:
                    cen_sq = []   # 三角形不匹配模型，放弃形状法
                self._sq_tri_err = best_e
            # 规则：方窗角 = 模型 +X/+Y 象限。
            # 物体系里取名义点 (+30mm, +30mm, 0)，4 个候选分别投影，
            # 取与实测方窗质心最近的一支（一次最近邻，无歧义）。
            if len(cen_sq) == 3:
                c_img = np.mean(np.array(cen_sq, dtype=np.float64), axis=0)
                p_nom = (R_OBJ_FROM_WORLD @ np.array([0.03, 0.03, 0.0])
                         + JUNCTION_IN_WORLD_M)
                tv_ = np.asarray(t, dtype=np.float64).reshape(3)
                best_k, best_d = -1, 1e9
                for k_ in range(4):
                    a_ = np.radians(k_ * 90.0)
                    Rx_ = np.array([[1, 0, 0],
                                    [0, np.cos(a_), -np.sin(a_)],
                                    [0, np.sin(a_), np.cos(a_)]])
                    rv_, _ = cv2.Rodrigues(R @ Rx_)
                    pj_, _ = cv2.projectPoints(p_nom.reshape(1, 3), rv_,
                                               tv_, self.K, self.D)
                    pj_ = pj_.reshape(2)
                    d_ = float(np.hypot(pj_[0] - c_img[0],
                                        pj_[1] - c_img[1]))
                    if d_ < best_d:
                        best_d, best_k = d_, k_
                if best_k >= 0:
                    self._shape_hist.append(best_k)
                    if (len(self._shape_hist) >= 3
                            and len(set(self._shape_hist)) == 1):
                        if chosen != best_k:
                            self.get_logger().info(
                                f"形状法覆盖分支: {chosen} -> {best_k} "
                                f"(名义点距 {best_d:.1f}px)")
                        chosen = best_k
                else:
                    self._shape_hist.clear()

        except Exception:  # noqa: BLE001
            pass

        self._sq_detected = (list(cen_sq) if len(cen_sq) == 3 else None)

        if 0 <= self.force_branch <= 3:
            chosen = self.force_branch

        base = chosen * 90.0 + delta_deg
        a = np.radians(base)
        Rx = np.array([[1, 0, 0],
                       [0, np.cos(a), -np.sin(a)],
                       [0, np.sin(a), np.cos(a)]])
        R_out = R @ Rx
        self.branch_prev_R = R_out
        return R_out, chosen

    def _refine_yaw(self, R, t, gray, base_deg, half_range=10.0):
        """绕对称轴做连续偏航搜索，返回相对 base_deg 的修正角（度）。"""
        tvec = np.asarray(t, dtype=np.float64).reshape(3)

        def score(angle_deg):
            a = np.radians(angle_deg)
            Rx = np.array([[1, 0, 0],
                           [0, np.cos(a), -np.sin(a)],
                           [0, np.sin(a), np.cos(a)]])
            rvec, _ = cv2.Rodrigues(R @ Rx)
            pts, _ = cv2.projectPoints(self.mark_samples_fine, rvec, tvec,
                                       self.K, self.D)
            uv = pts.reshape(-1, 2)
            h, w = gray.shape[:2]
            ok = ((uv[:, 0] >= 0) & (uv[:, 0] < w - 1) &
                  (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
            if ok.sum() < 20:
                return 0.0
            return float(self._bilinear(gray, uv[ok]).mean())

        # 粗搜 ±half_range，再细搜 ±5°（0.5° 步长），最后抛物线插值
        step_c = max(half_range / 9.0, 1.0)
        coarse = np.arange(-half_range, half_range + 1e-6, step_c)
        vals = np.array([score(base_deg + a) for a in coarse])
        ic = int(np.argmax(vals))
        center = coarse[ic]
        fine = np.arange(center - 5.0, center + 5.0 + 1e-6, 0.5)
        fvals = np.array([score(base_deg + a) for a in fine])
        i = int(np.argmax(fvals))
        best = float(fine[i])
        if 0 < i < len(fvals) - 1:
            y0, y1, y2 = fvals[i - 1], fvals[i], fvals[i + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                best += 0.5 * 0.5 * (y0 - y2) / denom
        return best

    @staticmethod
    def _bilinear(gray, uv):
        h, w = gray.shape[:2]
        u = np.clip(uv[:, 0], 0, w - 1.001)
        v = np.clip(uv[:, 1], 0, h - 1.001)
        x0 = np.floor(u).astype(np.int32)
        y0 = np.floor(v).astype(np.int32)
        fx = (u - x0).astype(np.float32)
        fy = (v - y0).astype(np.float32)
        g00 = gray[y0, x0].astype(np.float32)
        g10 = gray[y0, x0 + 1].astype(np.float32)
        g01 = gray[y0 + 1, x0].astype(np.float32)
        g11 = gray[y0 + 1, x0 + 1].astype(np.float32)
        return ((1 - fx) * (1 - fy) * g00 + fx * (1 - fy) * g10 +
                (1 - fx) * fy * g01 + fx * fy * g11)

    @staticmethod
    def _rot_deg(Ra, Rb):
        dR = Ra.T @ Rb
        return float(np.degrees(np.arccos(
            np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))

    # ---------------- 时序滤波 ----------------

    def _filter_pose(self, R, t):
        """跳变门限 + 指数平滑。返回 (R, t, held)。"""
        if not self.pose_filter:
            return R, t, False
        if self.filt_R is None:
            self.filt_R, self.filt_t = R.copy(), t.copy()
            self.reject_streak = 0
            return R, t, False

        dt = float(np.linalg.norm(t - self.filt_t)) * 1000.0
        dR = self.filt_R.T @ R
        ang = float(np.degrees(np.arccos(
            np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
        if dt > self.max_jump_mm or ang > self.max_jump_deg:
            self.reject_streak += 1
            if self.reject_streak < 5:
                return self.filt_R, self.filt_t, True
            # 连续多次跳变：认为目标确实换了位置，重新初始化
            self.filt_R, self.filt_t = R.copy(), t.copy()
            self.reject_streak = 0
            return R, t, False

        self.reject_streak = 0
        a = float(np.clip(self.smooth_alpha, 0.0, 1.0))
        self.filt_t = (1.0 - a) * self.filt_t + a * t
        Rm = (1.0 - a) * self.filt_R + a * R
        U, _, Vt = np.linalg.svd(Rm)
        self.filt_R = U @ Vt
        return self.filt_R, self.filt_t, False

    # ---------------- 发布 ----------------

    def _publish_pose(self, img_msg, rvec, tvec):
        R, _ = cv2.Rodrigues(rvec)
        # 转到「Z 朝上、X 朝前」的物体系再发布
        R = R @ R_OBJ_FROM_WORLD
        # 把原点从 ring 平移到圆柱-正方形连接处
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3) + R @ JUNCTION_IN_OBJ_M
        qw = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
        if qw < 1e-8:
            qw = 1e-8
        qx = (R[2, 1] - R[1, 2]) / (4.0 * qw)
        qy = (R[0, 2] - R[2, 0]) / (4.0 * qw)
        qz = (R[1, 0] - R[0, 1]) / (4.0 * qw)

        stamp = img_msg.header.stamp
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.camera_frame
        pose.pose.position.x = float(tvec[0])
        pose.pose.position.y = float(tvec[1])
        pose.pose.position.z = float(tvec[2])
        pose.pose.orientation.x = float(qx)
        pose.pose.orientation.y = float(qy)
        pose.pose.orientation.z = float(qz)
        pose.pose.orientation.w = float(qw)
        self.pose_pub.publish(pose)

        if self.tf_broadcaster is not None:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = self.camera_frame
            tf.child_frame_id = self.object_frame
            tf.transform.translation.x = float(tvec[0])
            tf.transform.translation.y = float(tvec[1])
            tf.transform.translation.z = float(tvec[2])
            tf.transform.rotation = pose.pose.orientation
            self.tf_broadcaster.sendTransform(tf)

    def _publish_debug(self, color, msg, rvec, tvec, n_pts, err, t_det,
                       names=None, note=""):
        if not self.publish_debug:
            return
        vis = color.copy()
        if rvec is not None and tvec is not None:
            obj = np.array([PILLAR_WORLD_POINTS_MM[n] for n in ORDER],
                           dtype=np.float64) * 0.001
            proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.D)
            pts = proj.reshape(-1, 2).astype(int)
            for i in range(4):
                cv2.line(vis, tuple(pts[i]), tuple(pts[(i + 1) % 4]),
                         (0, 255, 0), 2)
                cv2.circle(vis, tuple(pts[i]), 3, (0, 0, 255), -1)

            # ring（柱顶圆环中心）单独画一个品红十字
            ring = np.array([PILLAR_WORLD_POINTS_MM["ring"]], dtype=np.float64) * 0.001
            rp, _ = cv2.projectPoints(ring, rvec, tvec, self.K, self.D)
            rx, ry = rp.reshape(-1, 2)[0].astype(int)
            cv2.drawMarker(vis, (rx, ry), (255, 0, 255),
                           cv2.MARKER_CROSS, 12, 2)
            cv2.putText(vis, "ring", (rx + 6, ry - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

            # 坐标轴：画在物体系原点（圆柱与正方形连接处），方向为物体系 XYZ
            origin = JUNCTION_IN_WORLD_M
            L = self.axis_length
            axes = np.array([
                origin,
                origin + R_OBJ_FROM_WORLD @ np.array([L, 0.0, 0.0]),
                origin + R_OBJ_FROM_WORLD @ np.array([0.0, L, 0.0]),
                origin + R_OBJ_FROM_WORLD @ np.array([0.0, 0.0, L]),
            ])
            ap, _ = cv2.projectPoints(axes, rvec, tvec, self.K, self.D)
            ap = ap.reshape(-1, 2).astype(int)
            o = tuple(ap[0])
            cv2.line(vis, o, tuple(ap[1]), (0, 0, 255), 3)      # X 红
            cv2.line(vis, o, tuple(ap[2]), (0, 255, 0), 3)      # Y 绿
            cv2.line(vis, o, tuple(ap[3]), (255, 0, 0), 3)      # Z 蓝
            cv2.putText(vis, "X", tuple(ap[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)
            cv2.putText(vis, "Y", tuple(ap[2]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
            cv2.putText(vis, "Z", tuple(ap[3]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 0, 0), 2)

            cv2.putText(vis, f"t=({tvec[0]:.3f},{tvec[1]:.3f},{tvec[2]:.3f})m "
                             f"reproj={err:.1f}px",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 2)
        else:
            cv2.putText(vis, note or "no pose", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(vis, f"PnP {self.class_name}: {n_pts} pts  "
                         f"det={t_det:.0f}ms {note}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 255), 2)
        dbg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        dbg.header = msg.header
        self.debug_pub.publish(dbg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = PosePnpNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
