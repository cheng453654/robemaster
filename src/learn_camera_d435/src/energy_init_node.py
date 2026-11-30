#!/usr/bin/env python3
"""energy_init_node —— 能量单元初始位姿（深度/ICP + 灯窗 4 分支）→ M3T。

数据流：
  彩色 + 深度 + CameraInfo
    → 自动 ROI（灯窗；失败回退深度簇；手动框仅 opt-in）
    → 深度平面分割 + 物体点云聚类
    → ICP 得到 t + 完整 R（偏航不清零）
    → 4 个 90° 候选 R_k = R_icp @ Rz(k*90°)
    → 灯窗命中率 / IoU / 三小方块 / chamfer 打分 + 时序投票
    → 选中分支附近连续偏航细搜
    → 以 init_publish_hz 持续发布 mesh→camera 位姿到 /energy_init/object_pose
    → M3T（init_is_mesh_frame:=true）用 texture 模态维持偏航

坐标系：
  header.frame_id = camera_color_optical_frame
  位姿 = mesh → camera；mesh 原点/轴向与 models/energy_unit.obj 一致。
  灯窗平面在 mesh z = mark_plane_z_m（默认 0.017 m）。
  候选旋转轴穿过 mesh 原点 c=0，因此 t_k = t_icp。

调试：
  3×3 拼图发布到 /energy_init/debug_image（默认同时弹窗）。
  固定颜色：实测灯窗=绿；桌面内点=蓝；物体簇=红；CAD/ICP=灰；
  候选 0/1/2/3=青/黄/品红/橙；选中分支=亮绿；M3T=白色。
"""

from __future__ import annotations

import itertools
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d

from yolo_roi import YoloRoi
import rclpy
import trimesh
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

# ============================================================================
# 常量 / 纯函数（无 ROS 依赖，便于无硬件单测）
# ============================================================================

TILE_W, TILE_H = 480, 360
GRID_COLS, GRID_ROWS = 3, 3
CAND_COLORS = [
    (255, 255, 0),   # k=0 青 BGR
    (0, 255, 255),   # k=1 黄
    (255, 0, 255),   # k=2 品红
    (0, 165, 255),   # k=3 橙
]
COLOR_OBS = (0, 255, 0)       # 实测灯窗：绿
COLOR_PLANE = (255, 0, 0)     # 桌面内点：蓝
COLOR_CLUSTER = (0, 0, 255)   # 物体簇：红
COLOR_CAD = (180, 180, 180)   # CAD/ICP：灰
COLOR_SEL = (0, 255, 0)       # 选中：亮绿
COLOR_M3T = (255, 255, 255)   # M3T：白


def rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def candidate_pose(R: np.ndarray, t: np.ndarray, k: int,
                   pivot: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """R_k = R @ Rz(k*90°)；t_k = t + R @ (Rz - I) @ pivot。

    能量单元 mesh 原点在柱轴上，pivot=0，t 不变。
    """
    Rz = rz(90.0 * k)
    Rk = R @ Rz
    tk = np.asarray(t, dtype=np.float64).copy()
    if pivot is not None and np.linalg.norm(pivot) > 0:
        p = np.asarray(pivot, dtype=np.float64)
        tk = tk + R @ ((Rz - np.eye(3)) @ p)
    return Rk, tk


def candidate_poses(R: np.ndarray, t: np.ndarray,
                    pivot: Optional[np.ndarray] = None
                    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [candidate_pose(R, t, k, pivot) for k in range(4)]


@dataclass
class MarkSamples:
    samples: np.ndarray                 # Nx3 mesh 系（米）
    fine: np.ndarray                    # 细搜子集
    weights: np.ndarray                 # 180° 区分度权重
    square_centers: Optional[np.ndarray]  # Mx3 三小方块中心
    l_centers: Optional[np.ndarray]       # Mx3 三个 L 中心
    texture: np.ndarray                   # 灰度贴图


def build_mark_samples(texture_path: str, uv_span_mm: float = 150.0,
                       z_m: float = 0.017, yaw_offset_deg: float = 0.0,
                       min_samples: int = 30) -> Optional[MarkSamples]:
    """从贴图提取灯窗采样点（与 pose_pnp_node._build_mark_samples 同映射）。

    u = 0.5 + x_mm / UV_SPAN, v = 0.5 + y_mm / UV_SPAN
    mesh: x=(u-0.5)*span, y=(v-0.5)*span, z=z_m（灯窗平面）。
    """
    gray = cv2.imread(str(texture_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    size = gray.shape[0]
    mask = gray > 60
    ys, xs = np.nonzero(mask)
    if len(xs) < min_samples:
        return None
    step = max(1, len(xs) // 800)
    xs, ys = xs[::step], ys[::step]
    u = (xs + 0.5) / size
    v = 1.0 - (ys + 0.5) / size
    # 180° 区分度权重：该点绕面中心转 180° 后仍亮则权重 0
    col = np.clip((xs.astype(int)), 0, size - 1)
    row = np.clip((ys.astype(int)), 0, size - 1)
    weights = (~mask[row, col]).astype(np.float32)
    x_mm = (u - 0.5) * uv_span_mm
    y_mm = (v - 0.5) * uv_span_mm
    th = math.radians(yaw_offset_deg)
    c, s = math.cos(th), math.sin(th)
    x_rot = c * x_mm - s * y_mm
    y_rot = s * x_mm + c * y_mm
    pts = np.stack([x_rot * 0.001, y_rot * 0.001,
                    np.full_like(x_rot, z_m, dtype=np.float64)], axis=1)
    fine = pts[::2] if len(pts) > 300 else pts

    n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8)
    small_centers, large_centers = [], []
    for i in range(1, n_lab):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        uc = (cents[i][0] + 0.5) / size
        vc = 1.0 - (cents[i][1] + 0.5) / size
        xc = (uc - 0.5) * uv_span_mm
        yc = (vc - 0.5) * uv_span_mm
        pc = np.array([(c * xc - s * yc) * 0.001,
                       (s * xc + c * yc) * 0.001, z_m])
        if area < 40000:
            small_centers.append(pc)
        else:
            large_centers.append(pc)
    return MarkSamples(
        samples=pts,
        fine=fine,
        weights=weights,
        square_centers=(np.array(small_centers) if small_centers else None),
        l_centers=(np.array(large_centers) if large_centers else None),
        texture=gray,
    )


def detect_lights(color_bgr: np.ndarray, light_color: str = "red",
                  excess_thr: float = 40.0, white_thr: float = 160.0,
                  dilate_px: int = 2) -> Tuple[np.ndarray, Dict]:
    """检测红/蓝灯窗（含白热核心），返回 (mask, component info)。

    颜色约定：目标色 = 通道优势 + 亮度；白热核心只保留紧邻目标色的部分，
    避免把普通白色物体算成灯窗。
    """
    img = color_bgr.astype(np.int16)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    bright = (b + g + r) / 3.0
    if str(light_color).lower() == "blue":
        col = (b - np.maximum(r, g) > excess_thr) & (b > 60)
    else:
        col = (r - np.maximum(g, b) > excess_thr) & (r > 60)
    white = (np.minimum(np.minimum(r, g), b) > white_thr)
    col_u8 = col.astype(np.uint8)
    near = cv2.dilate(col_u8, np.ones((9, 9), np.uint8)) > 0
    mask = (col | (white & near)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    comps_all = []
    for i in range(1, n_lab):
        area = int(stats[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(stats[i, cv2.CC_STAT_LEFT]),
                      int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_WIDTH]),
                      int(stats[i, cv2.CC_STAT_HEIGHT]))
        if area < 20 or w < 2 or h < 2:
            continue
        if w * h > 0.5 * mask.size:
            continue
        white_px = int(np.count_nonzero(white[y:y + h, x:x + w]
                                        & (lab[y:y + h, x:x + w] == i)))
        comps_all.append({
            "id": i, "area": area, "bbox": (x, y, w, h),
            "center": (float(cents[i][0]), float(cents[i][1])),
            "white_px": white_px,
            "white_frac": white_px / max(area, 1),
        })
    # 以白热核心最强的连通域为锚，只保留它附近的灯窗组；
    # 避免把远处屏幕/衣服上的蓝色反光并进 ROI。
    if comps_all:
        anchor = max(comps_all,
                     key=lambda c: (c["white_px"], c["area"]))
        ax, ay, aw, ah = anchor["bbox"]
        diag = math.hypot(aw, ah)
        radius = max(80.0, 1.5 * diag)
        acx, acy = anchor["center"]
        comps = [c for c in comps_all
                 if math.hypot(c["center"][0] - acx,
                               c["center"][1] - acy) <= radius]
    else:
        comps = []
    keep = [c["id"] for c in comps]
    max_area = max([c["area"] for c in comps] or [0])
    for c in comps:
        c["small"] = c["area"] <= 0.35 * max(max_area, 1)
    group_mask = np.isin(lab, keep).astype(np.uint8) * 255
    # ROI 用宽 mask（含光晕）；打分用更紧的“灯窗笔画”mask，
    # 否则光晕会把 L/小方块糊成一团，4 个分支得分全一样。
    target = b if str(light_color).lower() == "blue" else r
    other = np.maximum(r, g) if str(light_color).lower() == "blue" else np.maximum(g, b)
    core = (((target - other) > max(50.0, excess_thr * 0.75))
            & (target > 130)).astype(np.uint8) * 255
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    core = cv2.bitwise_and(core, cv2.dilate(
        group_mask, np.ones((21, 21), np.uint8)))
    out = group_mask.copy()
    if dilate_px > 0:
        out = cv2.dilate(out, np.ones((2 * dilate_px + 1,) * 2, np.uint8))
    info = {
        "components": comps,
        "small_centers": [c["center"] for c in comps if c["small"]],
        "bbox": (min((c["bbox"][0] for c in comps), default=0),
                 min((c["bbox"][1] for c in comps), default=0),
                 max((c["bbox"][0] + c["bbox"][2] for c in comps), default=0),
                 max((c["bbox"][1] + c["bbox"][3] for c in comps), default=0)),
        "pixel_count": int((out > 0).sum()),
        "score_mask": core,
    }
    return out, info


def expand_roi(bbox: Tuple[int, int, int, int], scale: float,
               width: int, height: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    nx0 = int(round(cx - w * scale / 2.0))
    nx1 = int(round(cx + w * scale / 2.0))
    ny0 = int(round(cy - h * scale / 2.0))
    ny1 = int(round(cy + h * scale / 2.0))
    return (max(0, nx0), max(0, ny0), min(width, nx1), min(height, ny1))


def parse_rect(text: str) -> Optional[Tuple[int, int, int, int]]:
    try:
        vals = [int(v) for v in str(text).replace(" ", "").split(",")]
        if len(vals) != 4:
            return None
        x, y, w, h = vals
        if w <= 0 or h <= 0:
            return None
        return x, y, x + w, y + h
    except Exception:
        return None


def project_points(points: np.ndarray, R: np.ndarray, t: np.ndarray,
                   K: np.ndarray, D: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    Dv = np.asarray(D, dtype=np.float64).reshape(-1)
    if Dv.size not in (4, 5, 8, 12, 14):
        Dv = np.zeros(5, dtype=np.float64)
    uv, _ = cv2.projectPoints(
        np.asarray(points, dtype=np.float64).reshape(-1, 1, 3),
        rvec, np.asarray(t, dtype=np.float64).reshape(3, 1),
        np.asarray(K, dtype=np.float64), Dv)
    return uv.reshape(-1, 2)


def draw_axes_on(img: np.ndarray, R: np.ndarray, t: np.ndarray,
                 K: np.ndarray, D: np.ndarray, length: float,
                 scale: float = 1.0, thickness: int = 2) -> None:
    pts = np.array([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]],
                   dtype=np.float64)
    uv = project_points(pts, R, t, K, D) * scale
    o = tuple(np.round(uv[0]).astype(int))
    for j, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.line(img, o, tuple(np.round(uv[j + 1]).astype(int)), col, thickness)


def _obs_square_centers(obs_mask: np.ndarray) -> np.ndarray:
    n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(
        (obs_mask > 0).astype(np.uint8), 8)
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n_lab)]
    if not areas:
        return np.empty((0, 2))
    amax = max(areas)
    out = []
    for i in range(1, n_lab):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if 6 <= a <= 0.35 * amax:
            out.append((a, cents[i]))
    # 光晕碎片可能很多：只保留面积最大的 6 个，避免 3 点组合爆炸
    out.sort(key=lambda t: t[0], reverse=True)
    return (np.array([c for _, c in out[:6]], dtype=np.float64)
            if out else np.empty((0, 2)))


def _projected_mask(uv: np.ndarray, shape: Tuple[int, int], radius: int = 2) -> np.ndarray:
    h, w = shape
    m = np.zeros((h, w), np.uint8)
    for x, y in uv:
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(m, (int(round(x)), int(round(y))), radius, 255, -1)
    return m


def score_candidates(mark: MarkSamples, obs_mask: np.ndarray,
                     K: np.ndarray, D: np.ndarray, R: np.ndarray,
                     t: np.ndarray, weights: Dict[str, float],
                     mask_dilate_px: int = 2) -> Tuple[np.ndarray, Dict]:
    """对 4 个 90° 候选打分；返回 (scores[4], details)。"""
    h, w = obs_mask.shape[:2]
    obs = (obs_mask > 0)
    obs_d = cv2.dilate((obs.astype(np.uint8) * 255),
                       np.ones((2 * mask_dilate_px + 1,) * 2, np.uint8)) > 0
    inv = (~obs).astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    obs_sq = _obs_square_centers(obs_mask)

    scores = np.full(4, -1e9, dtype=np.float64)
    detail = {"hit": [0.0] * 4, "iou": [0.0] * 4,
              "square": [0.0] * 4, "chamfer": [0.0] * 4}
    for k in range(4):
        Rk, tk = candidate_pose(R, t, k)
        uv = project_points(mark.samples, Rk, tk, K, D)
        ok = ((uv[:, 0] >= 0) & (uv[:, 0] < w - 1) &
              (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
        if ok.sum() < 20:
            continue
        uvi = uv[ok].astype(np.int32)
        hit = float(obs_d[uvi[:, 1], uvi[:, 0]].mean())
        pm = _projected_mask(uv[ok], (h, w), radius=2)
        inter = int(((pm > 0) & obs).sum())
        union = int(((pm > 0) | obs).sum())
        iou = inter / union if union else 0.0
        chamfer = float(dt[uvi[:, 1], uvi[:, 0]].mean()) / 30.0

        sq = 0.0
        if mark.square_centers is not None and len(obs_sq) >= 3:
            puv = project_points(mark.square_centers, Rk, tk, K, D)
            okp = ((puv[:, 0] >= 0) & (puv[:, 0] < w - 1) &
                   (puv[:, 1] >= 0) & (puv[:, 1] < h - 1))
            if okp.sum() == 3:
                def ratios(q):
                    d = np.array([np.linalg.norm(q[0] - q[1]),
                                  np.linalg.norm(q[0] - q[2]),
                                  np.linalg.norm(q[1] - q[2])])
                    return np.sort(d / max(d.max(), 1e-6))
                # 观测里可能有 >3 个小块（光晕碎片）：枚举 3 点组合，
                # 用三角形边长比 + 最近邻距离挑最像模型的一组。
                best_sq = 0.0
                for comb in itertools.combinations(range(len(obs_sq)), 3):
                    q = obs_sq[list(comb)]
                    nn = [float(np.min(np.linalg.norm(q - pt, axis=1)))
                          for pt in puv]
                    tri_err = float(np.abs(ratios(puv) - ratios(q)).sum())
                    s_ = (math.exp(-float(np.mean(nn)) / 10.0)
                          * max(0.0, 1.0 - tri_err))
                    best_sq = max(best_sq, s_)
                sq = best_sq
        detail["hit"][k] = hit
        detail["iou"][k] = iou
        detail["square"][k] = sq
        detail["chamfer"][k] = chamfer
        scores[k] = (weights.get("hit", 1.0) * hit
                     + weights.get("iou", 1.0) * iou
                     + weights.get("square", 1.0) * sq
                     - weights.get("chamfer", 0.5) * chamfer)
    return scores, detail


def refine_yaw(mark: MarkSamples, obs_mask: np.ndarray, K: np.ndarray,
               D: np.ndarray, R_base: np.ndarray, t: np.ndarray,
               branch: int, half_range_deg: float, step_deg: float,
               weights: Dict[str, float]) -> Tuple[float, List[Tuple[float, float]]]:
    """在选中分支附近连续偏航细搜，返回 (最佳 δ, 曲线)。"""
    obs = (obs_mask > 0)
    inv = (~obs).astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
    h, w = obs_mask.shape[:2]
    curve = []
    best_d, best_s = 0.0, -1e9
    n = int(round(half_range_deg / max(step_deg, 1e-6)))
    for i in range(-n, n + 1):
        delta = i * step_deg
        R = R_base @ rz(branch * 90.0 + delta)
        uv = project_points(mark.fine, R, t, K, D)
        ok = ((uv[:, 0] >= 0) & (uv[:, 0] < w - 1) &
              (uv[:, 1] >= 0) & (uv[:, 1] < h - 1))
        if ok.sum() < 20:
            curve.append((delta, -1.0))
            continue
        uvi = uv[ok].astype(np.int32)
        hit = float(obs[uvi[:, 1], uvi[:, 0]].mean())
        chamfer = float(dt[uvi[:, 1], uvi[:, 0]].mean()) / 30.0
        s = weights.get("hit", 1.0) * hit - weights.get("chamfer", 0.5) * chamfer
        curve.append((delta, s))
        if s > best_s:
            best_s, best_d = s, delta
    vals = [v for _, v in curve if v > -0.5]
    if len(vals) < 3 or (max(vals) - min(vals)) < 0.02:
        return 0.0, curve          # 平坦/低置信：保持分支角，交给 M3T
    return float(best_d), curve


def depth_to_meters(depth: np.ndarray) -> np.ndarray:
    if depth.dtype == np.uint16:
        return depth.astype(np.float32) * 0.001
    return depth.astype(np.float32)


def cloud_from_depth(depth_m: np.ndarray, K: np.ndarray,
                     roi: Tuple[int, int, int, int],
                     zmin: float, zmax: float) -> np.ndarray:
    x0, y0, x1, y1 = roi
    d = depth_m[y0:y1, x0:x1]
    vs, us = np.nonzero((d >= zmin) & (d <= zmax) & np.isfinite(d))
    if len(vs) == 0:
        return np.empty((0, 3))
    z = d[vs, us]
    x = (us + x0 - K[0, 2]) / K[0, 0] * z
    y = (vs + y0 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], axis=1)


def make_mesh_samples(mesh_path: str, count: int = 15000
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (mesh 表面采样点, mesh 边, mesh 顶点)。"""
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, count)
    edges = np.asarray(mesh.edges, dtype=np.int64)
    if len(edges) > 1200:
        edges = edges[:: max(1, len(edges) // 1200)]
    return np.asarray(pts, dtype=np.float64), edges, np.asarray(mesh.vertices)


def align_z_to(normal: np.ndarray) -> np.ndarray:
    z = np.array([0.0, 0.0, 1.0])
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-9)
    return Rotation.align_vectors(n.reshape(1, 3), z.reshape(1, 3))[0].as_matrix()


def union_bbox(a, b):
    """两个 (x1,y1,x2,y2) 的并集；任一为 None 返回另一个。"""
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]),
            max(a[2], b[2]), max(a[3], b[3]))


def rot_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ============================================================================
# ROS 节点
# ============================================================================
class EnergyInitNode(Node):
    def __init__(self):
        super().__init__("energy_init_node")
        self._declare_all()

        self._bridge = CvBridge()
        self._lock = threading.Lock()
        self._color = None
        self._depth = None
        self._K = None
        self._D = None
        self._stamp = None
        self._m3t_pose = None
        self._m3t_time = 0.0

        self._state = "no_target"
        self._pose = None                 # (R, t) mesh->camera
        self._branch = -1
        self._force_branch = int(self.force_branch)
        self._votes = deque(maxlen=max(1, self.vote_window))
        self._last_vote_time = 0.0
        self._prev_R = None
        self._prev_t = None
        self._last_good_R = None
        self._last_good_t = None
        self._score_ema = None
        self._last_process = 0.0
        self._last_stamp = None
        self._paused = False
        self._candidate_focus = 0
        self._latest_debug = None
        self._debug_stop = threading.Event()
        self._worker_stop = threading.Event()
        self._publish_stop = threading.Event()
        self._startup_saved = False
        self._last_debug_pub = 0.0
        self._last_status_log = 0.0
        self._pub_count = 0
        self._pub_t0 = time.time()

        self._mark = build_mark_samples(
            self._resolve_texture(), self.uv_span_mm, self.mark_plane_z_m,
            self.texture_yaw_offset_deg, self.branch_min_samples)
        if self._mark is None:
            self.get_logger().error(
                f"灯窗贴图采样失败: {self._resolve_texture()}；分支判断不可用")
        else:
            self.get_logger().info(
                f"灯窗采样: {len(self._mark.samples)} 点；三小方块="
                f"{0 if self._mark.square_centers is None else len(self._mark.square_centers)}；"
                f"L={0 if self._mark.l_centers is None else len(self._mark.l_centers)}")
        self._mesh_pts, self._mesh_edges, self._mesh_verts = make_mesh_samples(
            self.mesh_path, self.icp_samples)
        self._mesh_pcd = self._make_mesh_pcd(self._mesh_pts)
        self.get_logger().info(
            f"mesh: {self.mesh_path} 采样 {len(self._mesh_pts)} 点")
        self._yolo = YoloRoi(
            self.yolo_model_path, self.yolo_device, self.yolo_conf,
            self.yolo_class_id, self.yolo_fallback_model_path,
            self.yolo_max_area_ratio)

        self.create_subscription(Image, self.color_topic, self._on_color,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, self.depth_topic, self._on_depth,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.camera_info_topic,
                                 self._on_info, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, self.m3t_pose_topic,
                                 self._on_m3t, qos_profile_sensor_data)

        self._pose_pub = self.create_publisher(
            PoseStamped, "/energy_init/object_pose", 10)
        self._debug_pub = self.create_publisher(
            Image, "/energy_init/debug_image", 10)
        self._roi_pub = self.create_publisher(
            Image, "/energy_init/debug/roi", 10)
        self._depth_pub = self.create_publisher(
            Image, "/energy_init/debug/depth", 10)
        self._cand_pub = self.create_publisher(
            Image, "/energy_init/debug/candidates", 10)
        self._sel_pub = self.create_publisher(
            Image, "/energy_init/debug/selected", 10)
        self._yolo_pub = self.create_publisher(
            Image, "/energy_init/debug/yolo", 10)
        self._cand_json_pub = self.create_publisher(
            String, "/energy_init/candidates", 10)
        self._status_pub = self.create_publisher(
            String, "/energy_init/status", 10)

        # 发布线程固定 init_publish_hz：不依赖 ROS 单线程执行器，
        # 避免图像回调/ICP 把发布拖慢（M3T init_stable 需要稳定频率）。
        self._publisher = threading.Thread(
            target=self._publish_loop, name="energy-init-publisher", daemon=True)
        self._publisher.start()
        # 重处理（ICP/打分）放独立线程。
        self._worker = threading.Thread(
            target=self._process_loop, name="energy-init-worker", daemon=True)
        self._worker.start()
        if bool(self.show_window):
            self._display_thread = threading.Thread(
                target=self._display_loop, name="energy-debug-display",
                daemon=True)
            self._display_thread.start()
        self.get_logger().info(
            f"energy_init 就绪: init={self.init_publish_hz:.0f}Hz "
            f"process={self.process_hz:.1f}Hz mesh_frame=True "
            f"texture={'on' if self._mark is not None else 'OFF'}")

    # ------------------------------------------------------------ 参数
    def _declare_all(self):
        def P(name, default):
            return self.declare_parameter(name, default).value

        self.color_topic = str(P("color_topic", "/camera/color/image_raw"))
        self.depth_topic = str(P("depth_topic", "/camera/depth/image_raw"))
        self.camera_info_topic = str(
            P("camera_info_topic", "/camera/color/camera_info"))
        self.m3t_pose_topic = str(P("m3t_pose_topic", "/m3t/object_pose"))
        self.mesh_path = str(P(
            "mesh_path",
            "/home/cheng/learn_ws/src/learn_camera_d435/models/energy_unit.obj"))
        self.mark_texture_path = str(P(
            "mark_texture_path",
            "/home/cheng/learn_ws/src/learn_camera_d435/models/part4_mark.png"))
        self.uv_span_mm = float(P("uv_span_mm", 150.0))
        self.mark_plane_z_m = float(P("mark_plane_z_m", 0.017))
        self.texture_yaw_offset_deg = float(P("texture_yaw_offset_deg", 0.0))
        self.use_manual_rect = bool(P("use_manual_rect", False))
        self.manual_rect = str(P("manual_rect", ""))

        self.depth_min_m = float(P("depth_min_m", 0.25))
        self.depth_max_m = float(P("depth_max_m", 1.2))
        self.plane_distance_m = float(P("plane_distance_m", 0.008))
        self.cluster_eps_m = float(P("cluster_eps_m", 0.015))
        self.cluster_min_points = int(P("cluster_min_points", 30))
        self.voxel_size_m = float(P("voxel_size_m", 0.004))

        self.icp_max_correspondence_m = float(
            P("icp_max_correspondence_m", 0.025))
        self.icp_max_iteration = int(P("icp_max_iteration", 80))
        self.icp_fitness_min = float(P("icp_fitness_min", 0.25))
        self.icp_multi_start = bool(P("icp_multi_start", True))
        self.icp_samples = int(P("icp_samples", 15000))
        self.process_hz = float(P("process_hz", 3.0))

        self.light_color = str(P("light_color", "red")).lower()
        self.light_excess_threshold = float(
            P("light_excess_threshold", 40.0))
        self.light_white_threshold = float(P("light_white_threshold", 160.0))
        self.mask_dilate_px = int(P("mask_dilate_px", 2))
        self.roi_expand = float(P("roi_expand", 1.6))

        self.vote_window = int(P("vote_window", 9))
        self.vote_min = int(P("vote_min", 5))
        self.branch_min_margin = float(P("branch_min_margin", 1.02))
        self.face_min_cos = float(P("face_min_cos", 0.5))
        self.branch_min_samples = int(P("branch_min_samples", 30))
        self.w_hit = float(P("w_hit", 1.0))
        self.w_iou = float(P("w_iou", 1.0))
        self.w_square = float(P("w_square", 2.0))
        self.w_chamfer = float(P("w_chamfer", 0.5))

        self.yaw_refine_range_deg = float(
            P("yaw_refine_range_deg", 30.0))
        self.yaw_refine_step_deg = float(P("yaw_refine_step_deg", 2.0))

        self.init_publish_hz = float(P("init_publish_hz", 15.0))
        self.show_window = bool(P("show_window", True))
        self.debug_rate = float(P("debug_rate", 15.0))
        self.save_startup_debug = bool(P("save_startup_debug", True))
        self.startup_debug_path = str(
            P("startup_debug_path", "/tmp/energy_init_startup.png"))
        self.force_branch = int(P("force_branch", -1))
        self.axis_length = float(P("axis_length", 0.05))
        self.yolo_model_path = str(P(
            "yolo_model_path",
            "/home/cheng/my_program/ros2_ws/src/BIT_RM_eng_vision/"
            "RM26_engineer_exchange_model/yolo/v10.12/openvino_best/best.xml"))
        self.yolo_fallback_model_path = str(P(
            "yolo_fallback_model_path",
            "/home/cheng/my_program/ros2_ws/src/BIT_RM_eng_vision/"
            "src/assets/models/openvino_best/best.xml"))
        self.yolo_device = str(P("yolo_device", "CPU"))
        self.yolo_conf = float(P("yolo_conf", 0.5))
        self.yolo_class_id = int(P("yolo_class_id", 1))
        self.yolo_roi_expand = float(P("yolo_roi_expand", 1.1))
        self.yolo_max_area_ratio = float(P("yolo_max_area_ratio", 0.6))

    def _resolve_texture(self) -> str:
        p = Path(self.mark_texture_path)
        if self.light_color == "blue":
            cand = p.parent / "blue" / p.name
            if cand.is_file():
                return str(cand)
        return str(p)

    # ------------------------------------------------------------ 回调
    def _on_color(self, msg: Image):
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"彩色图转换失败: {exc}")
            return
        with self._lock:
            self._color = img
            self._stamp = msg.header.stamp

    def _on_depth(self, msg: Image):
        try:
            d = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as exc:
            self.get_logger().warn(f"深度图转换失败: {exc}")
            return
        with self._lock:
            self._depth = depth_to_meters(d)

    def _on_info(self, msg: CameraInfo):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        D = np.array(msg.d, dtype=np.float64)
        with self._lock:
            self._K, self._D = K, D

    def _on_m3t(self, msg: PoseStamped):
        p, q = msg.pose.position, msg.pose.orientation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        with self._lock:
            self._m3t_pose = (R, np.array([p.x, p.y, p.z]))
            self._m3t_time = time.time()

    # ------------------------------------------------------------ 主循环
    def _publish_loop(self):
        """固定频率重复发布同一个选定位姿（M3T init_stable 需要）。"""
        # Python GIL 下重处理会压缩发布线程；内部按 2x 频率跑，
        # 保证实测仍 >= init_publish_hz（15Hz）。
        period = 0.3 / max(float(self.init_publish_hz), 1.0)
        while not self._publish_stop.is_set() and rclpy.ok():
            t0 = time.time()
            pose = self._pose
            if pose is not None and self._state in (
                    "initializing", "tracking", "low_confidence"):
                self._publish_pose(*pose)
            time.sleep(max(0.0, period - (time.time() - t0)))

    def _process_loop(self):
        while not self._worker_stop.is_set() and rclpy.ok():
            if self._paused:
                time.sleep(0.05)
                continue
            now = time.time()
            with self._lock:
                color = None if self._color is None else self._color.copy()
                depth = None if self._depth is None else self._depth.copy()
                K = None if self._K is None else self._K.copy()
                D = None if self._D is None else self._D.copy()
                stamp = self._stamp
                m3t = None if self._m3t_pose is None else (
                    self._m3t_pose[0].copy(), self._m3t_pose[1].copy())
                m3t_age = now - self._m3t_time
            if (color is None or depth is None or K is None
                    or stamp is not None and stamp == self._last_stamp):
                if color is None or depth is None or K is None:
                    self._set_state("no_target")
                time.sleep(0.02)
                continue
            self._last_stamp = stamp
            if m3t is not None and m3t_age < 1.0:
                self._set_state("tracking")
            elif self._state == "tracking":
                self._set_state("lost")
            try:
                self._process(color, depth, K, D, m3t)
            except Exception as exc:
                self.get_logger().error(f"处理异常（跳过本帧）: {exc}")
                time.sleep(0.2)
            dt = time.time() - now
            time.sleep(max(0.0, 1.0 / max(self.process_hz, 0.5) - dt))

    def _process(self, color, depth, K, D, m3t=None):
        timings = {}
        t_all = time.perf_counter()

        # ---- ROI：manual > yolo(exchange) > light > depth > full ----
        t0 = time.perf_counter()
        obs_mask, light_info = detect_lights(
            color, self.light_color, self.light_excess_threshold,
            self.light_white_threshold, self.mask_dilate_px)
        light_bbox = (light_info["bbox"]
                      if light_info["pixel_count"] >= 20 else None)
        yolo = self._yolo.infer(color) if self._yolo is not None else {
            "ok": False, "bbox": None, "score": 0.0, "class_id": -1,
            "ms": 0.0, "error": "YoloRoi 未初始化", "model": ""}
        yolo_bbox = yolo.get("bbox") if yolo.get("ok") else None
        roi, roi_src = None, "auto"
        if self.use_manual_rect:
            roi = parse_rect(self.manual_rect)
            if roi is not None:
                roi_src = "manual"
        if roi is None and yolo_bbox is not None:
            merged = union_bbox(yolo_bbox, light_bbox)
            roi = expand_roi(merged, self.yolo_roi_expand,
                             color.shape[1], color.shape[0])
            roi_src = "yolo"
        if roi is None and light_bbox is not None:
            roi = expand_roi(light_bbox, self.roi_expand,
                             color.shape[1], color.shape[0])
            roi_src = "light"

        # ---- 深度点云/平面/簇 ----
        obj_pts, table_pts, plane_model, labels = np.empty((0, 3)), \
            np.empty((0, 3)), None, None
        work_roi = roi if roi is not None else (
            0, 0, color.shape[1], color.shape[0])
        pts = cloud_from_depth(depth, K, work_roi, self.depth_min_m,
                               self.depth_max_m)
        lc = None
        comps = light_info.get("components") or []
        if comps:
            tot = sum(c["area"] for c in comps)
            lc = (sum(c["center"][0] * c["area"] for c in comps) / max(tot, 1),
                  sum(c["center"][1] * c["area"] for c in comps) / max(tot, 1))
        if len(pts) >= 50:
            obj_pts, table_pts, plane_model, labels = self._segment(pts, lc)
            if roi is None and len(obj_pts) >= 20:
                bb = self._points_bbox(obj_pts, K, work_roi)
                if bb is not None:
                    roi = expand_roi(bb, self.roi_expand,
                                     color.shape[1], color.shape[0])
                    roi_src = "depth"
        if roi is None:
            roi, roi_src = work_roi, "full"
        timings["roi"] = (time.perf_counter() - t0) * 1000.0
        if self._yolo is not None:
            key = (bool(yolo.get("ok")), yolo.get("model"), roi_src)
            if key != getattr(self, "_yolo_log_key", None) or (
                    time.time() - getattr(self, "_yolo_log_t", 0.0) > 5.0):
                self._yolo_log_key, self._yolo_log_t = key, time.time()
                if yolo.get("ok"):
                    self.get_logger().info(
                        f"YOLO roi: score={yolo['score']:.2f} "
                        f"class={yolo['class_id']} ms={yolo['ms']:.1f} "
                        f"model={yolo['model']} roi_src={roi_src}")
                else:
                    self.get_logger().warn(
                        f"YOLO 无可用 ROI（{yolo.get('error')}），"
                        f"回退 roi_src={roi_src}")

        if roi is None:
            self._set_state("no_target")
            self._publish_debug(
                color, depth, roi, obs_mask, light_info, obj_pts, table_pts,
                {"yolo": yolo, "roi_src": roi_src, "m3t": m3t}, timings)
            return

        # ---- ICP ----
        t0 = time.perf_counter()
        R_icp, t_icp, fitness, rmse, icp_ok = self._estimate_pose(
            obj_pts, plane_model, K, color)
        timings["icp"] = (time.perf_counter() - t0) * 1000.0
        if R_icp is None:
            self._set_state("no_target")
            self._publish_debug(
                color, depth, roi, obs_mask, light_info, obj_pts, table_pts,
                {"yolo": yolo, "roi_src": roi_src, "m3t": m3t}, timings)
            return

        # ---- 4 候选打分 ----
        t0 = time.perf_counter()
        obs_score = light_info.get("score_mask", obs_mask)
        scores, detail = score_candidates(
            self._mark, obs_score, K, D, R_icp, t_icp,
            {"hit": self.w_hit, "iou": self.w_iou,
             "square": self.w_square, "chamfer": self.w_chamfer},
            max(1, self.mask_dilate_px - 1)) if self._mark is not None else (
                np.zeros(4), {})
        timings["score"] = (time.perf_counter() - t0) * 1000.0

        # 灯窗面朝向（mesh +Z -> camera）
        face_n = R_icp[:, 2]
        tn = np.linalg.norm(t_icp)
        cos_face = float(np.dot(face_n, -t_icp / max(tn, 1e-9)))
        valid_scores = bool(icp_ok and self._mark is not None
                            and cos_face >= self.face_min_cos
                            and np.max(scores) > -1e8)
        if valid_scores:
            if self._score_ema is None:
                self._score_ema = scores.copy()
            else:
                self._score_ema = 0.7 * self._score_ema + 0.3 * scores
        elif self._score_ema is not None and not self._votes:
            self._score_ema = None      # 长期无有效帧则重新开始
        vote_scores = self._score_ema if self._score_ema is not None else scores
        can_score = bool(valid_scores and np.max(vote_scores) > -1e8)
        margin = 0.0
        frame_best = -1
        if can_score:
            order = np.argsort(vote_scores)[::-1]
            frame_best = int(order[0])
            margin = float(vote_scores[order[0]] /
                           max(vote_scores[order[1]], 1e-3))
            if margin >= self.branch_min_margin and vote_scores[frame_best] > 0:
                self._votes.append(frame_best)
                self._last_vote_time = time.time()
        # 大跳变清空投票
        if self._prev_t is not None and self._prev_R is not None:
            if (np.linalg.norm(t_icp - self._prev_t) > 0.05
                    or rot_deg(R_icp, self._prev_R) > 30.0):
                self._votes.clear()
        self._prev_t, self._prev_R = t_icp.copy(), R_icp.copy()
        if icp_ok:
            self._last_good_R, self._last_good_t = R_icp.copy(), t_icp.copy()

        chosen = None
        confident = False
        if self._votes:
            counts = np.bincount(np.asarray(self._votes), minlength=4)
            top = int(np.argmax(counts))
            if counts[top] >= self.vote_min:
                chosen, confident = top, True
        if chosen is None:
            chosen = 0 if self._prev_R is None else self._branch if self._branch >= 0 else 0
        if 0 <= self._force_branch <= 3:
            chosen, confident = self._force_branch, True

        # ---- 连续偏航细搜 ----
        t0 = time.perf_counter()
        delta, curve = (0.0, [])
        if can_score:
            delta, curve = refine_yaw(
                self._mark, obs_score, K, D, R_icp, t_icp, chosen,
                self.yaw_refine_range_deg, self.yaw_refine_step_deg,
                {"hit": self.w_hit, "chamfer": self.w_chamfer})
        timings["refine"] = (time.perf_counter() - t0) * 1000.0
        R_sel = R_icp @ rz(chosen * 90.0 + delta)
        t_sel = t_icp.copy()
        timings["total"] = (time.perf_counter() - t_all) * 1000.0

        # ---- 发布/状态 ----
        if confident and icp_ok:
            self._pose = (R_sel, t_sel)
            self._branch = chosen
            if self._state not in ("tracking",):
                self._set_state("initializing")
        else:
            self._set_state("low_confidence")

        payload = {
            "stamp": time.time(),
            "state": self._state,
            "roi": list(map(int, roi)),
            "roi_source": roi_src,
            "yolo": {k: yolo.get(k) for k in (
                "ok", "score", "bbox", "class_id", "ms", "model", "error")},
            "scores": [round(float(v), 4) for v in scores],
            "detail": {k: [round(float(x), 4) for x in v]
                       for k, v in detail.items()},
            "margin": round(margin, 4),
            "votes": [int(v) for v in self._votes],
            "branch": int(chosen),
            "yaw_deg": round(chosen * 90.0 + delta, 2),
            "delta_deg": round(delta, 2),
            "cos_face": round(cos_face, 3),
            "icp": {"fitness": round(float(fitness), 4),
                    "rmse": round(float(rmse), 5)},
            "timings_ms": {k: round(v, 2) for k, v in timings.items()},
        }
        self._cand_json_pub.publish(String(data=json.dumps(payload)))
        if time.time() - self._last_status_log > 1.0:
            self._last_status_log = time.time()
            self._status_pub.publish(String(data=self._state))
            if can_score:
                votes = "/".join(str(int(v)) for v in
                                 np.bincount(np.asarray(self._votes),
                                             minlength=4)) if self._votes else "na"
                self.get_logger().info(
                    f"state={self._state} roi={roi_src} "
                    f"yolo={yolo.get('score', 0):.2f}/{yolo.get('model', '')} "
                    f"branch={chosen} "
                    f"scores={np.round(scores, 3)} votes={votes} "
                    f"fitness={fitness:.3f} yaw={chosen * 90.0 + delta:.1f}°")
        self._publish_debug(color, depth, roi, obs_mask, light_info,
                            obj_pts, table_pts,
                            {"R": R_icp, "t": t_icp, "R_sel": R_sel,
                             "t_sel": t_sel, "fitness": fitness,
                             "rmse": rmse, "scores": scores,
                             "detail": detail, "branch": chosen,
                             "delta": delta, "curve": curve,
                             "margin": margin, "votes": list(self._votes),
                             "cos_face": cos_face, "timings": timings,
                             "roi_src": roi_src, "m3t": m3t,
                             "yolo": yolo},
                            timings)

    # ------------------------------------------------------------ 分割
    def _segment(self, pts, light_center=None):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=self.plane_distance_m, ransac_n=3,
            num_iterations=120)
        table = np.asarray(pcd.select_by_index(inliers).points)
        obj = pcd.select_by_index(inliers, invert=True)
        if len(obj.points) < self.cluster_min_points:
            return np.asarray(obj.points), table, plane_model, None
        obj, _ = obj.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0)
        labels = np.asarray(obj.cluster_dbscan(
            eps=self.cluster_eps_m, min_points=self.cluster_min_points,
            print_progress=False))
        if labels.size == 0:
            return np.asarray(obj.points), table, plane_model, labels
        best, best_score = None, -1e9
        K = self._K
        for lb in sorted(set(int(v) for v in labels if v >= 0)):
            idx = np.nonzero(labels == lb)[0]
            if len(idx) < self.cluster_min_points:
                continue
            p = np.asarray(obj.points)[idx]
            c = p.mean(axis=0)
            # 投影到图像，离画面中心越近越好（ROI 已是目标附近）
            uv = project_points(c.reshape(1, 3), np.eye(3), np.zeros(3),
                                K, np.zeros(5)) if K is not None else [[0, 0]]
            h, w = self._color.shape[:2] if self._color is not None else (480, 640)
            cx, cy = light_center if light_center is not None else (w / 2.0, h / 2.0)
            d = math.hypot(uv[0][0] - cx, uv[0][1] - cy)
            s = len(idx) / (1.0 + d / 30.0)
            if s > best_score:
                best_score, best = s, p
        if best is None:
            return np.asarray(obj.points), table, plane_model, labels
        return np.asarray(best), table, plane_model, labels

    @staticmethod
    def _make_mesh_pcd(points):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.01, max_nn=30))
        pcd.normalize_normals()
        return pcd

    @staticmethod
    def _points_bbox(pts, K, roi):
        if len(pts) < 20:
            return None
        uv = project_points(pts, np.eye(3), np.zeros(3), K, np.zeros(5))
        x0 = max(roi[0], int(uv[:, 0].min()))
        y0 = max(roi[1], int(uv[:, 1].min()))
        x1 = min(roi[2], int(uv[:, 0].max()) + 1)
        y1 = min(roi[3], int(uv[:, 1].max()) + 1)
        if x1 - x0 < 5 or y1 - y0 < 5:
            return None
        return (x0, y0, x1, y1)

    def _estimate_pose(self, pts, plane_model, K, color):
        if len(pts) < max(50, self.cluster_min_points):
            return None, None, 0.0, 0.0, False
        centroid = pts.mean(axis=0)
        if plane_model is not None:
            n = np.array(plane_model[:3], dtype=np.float64)
            n /= max(np.linalg.norm(n), 1e-9)
            if np.dot(n, -centroid) < 0:
                n = -n
        else:
            n = -centroid / max(np.linalg.norm(centroid), 1e-9)
        R_align = align_z_to(n)
        target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        target = target.voxel_down_sample(self.voxel_size_m)
        target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.02, max_nn=30))
        target.normalize_normals()
        best = None
        inits = []
        has_prior = (self._last_good_R is not None
                     and self._last_good_t is not None)
        if has_prior:
            Tp = np.eye(4)
            Tp[:3, :3], Tp[:3, 3] = self._last_good_R, self._last_good_t
            inits.append(Tp)
        yaws = (0.0, 90.0, 180.0, 270.0) if self.icp_multi_start else (0.0,)
        if not has_prior:
            for yaw in yaws:
                R0 = R_align @ rz(yaw)
                T0 = np.eye(4)
                T0[:3, :3], T0[:3, 3] = R0, centroid
                inits.append(T0)
        for T0 in inits:
            try:
                reg = o3d.pipelines.registration.registration_icp(
                    self._mesh_pcd, target, self.icp_max_correspondence_m, T0,
                    o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(
                        max_iteration=self.icp_max_iteration))
            except Exception as exc:
                self.get_logger().warn(f"ICP 失败: {exc}")
                continue
            if best is None or reg.fitness > best.fitness:
                best = reg
        # 上一帧先验失败（物体被转动/深度丢失）时，退回到 4 个偏航初值
        if has_prior and (best is None
                          or best.fitness < self.icp_fitness_min):
            for yaw in yaws:
                R0 = R_align @ rz(yaw)
                T0 = np.eye(4)
                T0[:3, :3], T0[:3, 3] = R0, centroid
                try:
                    reg = o3d.pipelines.registration.registration_icp(
                        self._mesh_pcd, target,
                        self.icp_max_correspondence_m, T0,
                        o3d.pipelines.registration
                        .TransformationEstimationPointToPlane(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(
                            max_iteration=self.icp_max_iteration))
                    if best is None or reg.fitness > best.fitness:
                        best = reg
                except Exception:
                    continue
        if best is None:
            return R_align @ rz(0.0), centroid, 0.0, 0.0, False
        T = best.transformation
        R, t = T[:3, :3].copy(), T[:3, 3].copy()
        if best.fitness < self.icp_fitness_min:
            return R, t, float(best.fitness), float(best.inlier_rmse), False
        return R, t, float(best.fitness), float(best.inlier_rmse), True

    # ------------------------------------------------------------ 发布
    def _publish_pose(self, R, t):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_color_optical_frame"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(
            float, t)
        q = Rotation.from_matrix(R).as_quat()
        msg.pose.orientation.x, msg.pose.orientation.y = float(q[0]), float(q[1])
        msg.pose.orientation.z, msg.pose.orientation.w = float(q[2]), float(q[3])
        self._pose_pub.publish(msg)
        self._pub_count += 1

    def _set_state(self, state):
        if state != self._state:
            self._state = state
            self._status_pub.publish(String(data=state))

    # ------------------------------------------------------------ 调试拼图
    def _publish_debug(self, color, depth, roi, obs_mask, light_info,
                       obj_pts, table_pts, extra, timings):
        img = self._build_montage(color, depth, roi, obs_mask, light_info,
                                  obj_pts, table_pts, extra, timings)
        self._latest_debug = img
        if (self.save_startup_debug and not self._startup_saved
                and extra and extra.get("R") is not None
                and extra.get("fitness", 0.0) >= self.icp_fitness_min):
            self._startup_saved = True
            try:
                cv2.imwrite(self.startup_debug_path, img)
                self.get_logger().info(
                    f"首帧调试图: {self.startup_debug_path}")
            except Exception as exc:
                self.get_logger().warn(f"保存首帧调试图失败: {exc}")
        now = time.time()
        if now - self._last_debug_pub < 1.0 / max(self.debug_rate, 1.0):
            return
        self._last_debug_pub = now
        try:
            msg = self._bridge.cv2_to_imgmsg(img, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            self._debug_pub.publish(msg)
            for pub, tile in ((self._roi_pub, img[0:TILE_H, 0:TILE_W]),
                              (self._depth_pub, img[0:TILE_H, TILE_W:2 * TILE_W]),
                              (self._cand_pub, img[TILE_H:2 * TILE_H, 0:TILE_W]),
                              (self._sel_pub, img[TILE_H:2 * TILE_H, TILE_W:2 * TILE_W]),
                              (self._yolo_pub, img[0:TILE_H, 0:TILE_W])):
                m = self._bridge.cv2_to_imgmsg(np.ascontiguousarray(tile),
                                               encoding="bgr8")
                m.header.stamp = msg.header.stamp
                pub.publish(m)
        except Exception as exc:
            self.get_logger().warn(f"发布调试图失败: {exc}")

    def _build_montage(self, color, depth, roi, obs_mask, light_info,
                       obj_pts, table_pts, extra, timings):
        canvas = np.zeros((TILE_H * GRID_ROWS, TILE_W * GRID_COLS, 3),
                          np.uint8)
        h, w = color.shape[:2]
        sx, sy = TILE_W / float(w), TILE_H / float(h)
        ex = extra or {}

        def put(tile, title):
            cv2.putText(tile, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 1, cv2.LINE_AA)

        # 1 YOLO + 灯窗 + 最终 ROI
        t1 = cv2.resize(color, (TILE_W, TILE_H))
        yolo = ex.get("yolo") or {}
        if yolo.get("ok") and yolo.get("bbox") is not None:
            bx0, by0, bx1, by1 = yolo["bbox"]
            cv2.rectangle(t1, (int(bx0 * sx), int(by0 * sy)),
                          (int(bx1 * sx), int(by1 * sy)), (0, 255, 0), 3)
            cv2.putText(t1, f"exchange {yolo['score']:.2f}",
                        (int(bx0 * sx) + 4, min(TILE_H - 8, int(by1 * sy) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        elif yolo.get("error"):
            cv2.putText(t1, f"YOLO: unavailable ({str(yolo['error'])[:40]})",
                        (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 255), 1)
        if roi is not None:
            x0, y0, x1, y1 = roi
            cv2.rectangle(t1, (int(x0 * sx), int(y0 * sy)),
                          (int(x1 * sx), int(y1 * sy)), (0, 255, 255), 2)
        if light_info.get("components"):
            n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(
                (obs_mask > 0).astype(np.uint8), 8)
            for i in range(1, n_lab):
                if stats[i, cv2.CC_STAT_AREA] < 8:
                    continue
                cnts, _ = cv2.findContours(
                    (lab == i).astype(np.uint8), cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    c = (c.astype(np.float32) * [sx, sy]).astype(np.int32)
                    cv2.drawContours(t1, [c], -1, (255, 0, 255), 1)
        put(t1, f"1 ROI src={ex.get('roi_src', '?')} lights={light_info.get('pixel_count', 0)}px "
            f"yolo={yolo.get('score', 0):.2f}/{yolo.get('ms', 0):.0f}ms")
        canvas[0:TILE_H, 0:TILE_W] = t1

        # 2 深度/平面/簇
        t2 = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        d = depth.copy()
        valid = (d >= self.depth_min_m) & (d <= self.depth_max_m)
        dn = np.clip((d - self.depth_min_m) /
                     max(self.depth_max_m - self.depth_min_m, 1e-6), 0, 1)
        dn = (dn * 255).astype(np.uint8)
        cm = cv2.applyColorMap(dn, cv2.COLORMAP_JET)
        cm[~valid] = 0
        t2 = cv2.resize(cm, (TILE_W, TILE_H))
        K = self._K
        if K is not None:
            for pts, col in ((table_pts, COLOR_PLANE), (obj_pts, COLOR_CLUSTER)):
                if pts is None or len(pts) == 0:
                    continue
                uv = project_points(pts[::max(1, len(pts) // 1500)],
                                    np.eye(3), np.zeros(3), K, np.zeros(5))
                for x, y in uv:
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(t2, (int(x * sx), int(y * sy)), 1, col, -1)
        put(t2, f"2 depth plane={len(table_pts)} obj={len(obj_pts)}")
        canvas[0:TILE_H, TILE_W:2 * TILE_W] = t2

        # 3 ICP
        t3 = (cv2.resize(color, (TILE_W, TILE_H)) * 0.45).astype(np.uint8)
        if K is not None and ex.get("R") is not None:
            uv = project_points(self._mesh_pts[::max(1, len(self._mesh_pts) // 1800)],
                                ex["R"], ex["t"], K, self._D)
            for x, y in uv:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(t3, (int(x * sx), int(y * sy)), 1, COLOR_CAD, -1)
            if len(obj_pts):
                uv = project_points(obj_pts[::max(1, len(obj_pts) // 1500)],
                                    np.eye(3), np.zeros(3), K, np.zeros(5))
                for x, y in uv:
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(t3, (int(x * sx), int(y * sy)), 1,
                                   (0, 0, 255), -1)
            draw_axes_on(t3, ex["R"], ex["t"], K, self._D,
                         self.axis_length, scale=sx, thickness=1)
            put(t3, f"3 ICP fit={ex['fitness']:.3f} rmse={ex['rmse']:.4f}")
        else:
            put(t3, "3 ICP: no data")
        canvas[0:TILE_H, 2 * TILE_W:3 * TILE_W] = t3

        # 4 4 候选
        t4 = (cv2.resize(color, (TILE_W, TILE_H)) * 0.45).astype(np.uint8)
        if self._mark is not None and ex.get("R") is not None:
            scores = ex.get("scores", np.zeros(4))
            for k in range(4):
                Rk, tk = candidate_pose(ex["R"], ex["t"], k)
                uv = project_points(self._mark.fine[::2], Rk, tk, K, self._D)
                for x, y in uv:
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(t4, (int(x * sx), int(y * sy)), 1,
                                   CAND_COLORS[k], -1)
                cv2.putText(t4, f"k{k} {scores[k]:.2f}",
                            (8, 45 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            CAND_COLORS[k], 2)
            cv2.rectangle(t4, (2, 165 + 22 * self._candidate_focus),
                          (240, 188 + 22 * self._candidate_focus),
                          (255, 255, 255), 1)
        put(t4, f"4 candidates (c: focus={self._candidate_focus})")
        canvas[TILE_H:2 * TILE_H, 0:TILE_W] = t4

        # 5 选中分支
        t5 = cv2.resize(color, (TILE_W, TILE_H))
        if self._mark is not None and ex.get("R_sel") is not None:
            uv = project_points(self._mark.fine, ex["R_sel"], ex["t_sel"],
                                K, self._D)
            for x, y in uv:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(t5, (int(x * sx), int(y * sy)), 3,
                               COLOR_SEL, -1)
            draw_axes_on(t5, ex["R_sel"], ex["t_sel"], K, self._D,
                         self.axis_length, scale=sx, thickness=2)
            cv2.putText(t5, f"branch={ex['branch']} yaw="
                            f"{ex['branch'] * 90 + ex['delta']:.1f}",
                        (8, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_SEL, 2)
        put(t5, "5 selected (CAD windows + axes)")
        canvas[TILE_H:2 * TILE_H, TILE_W:2 * TILE_W] = t5

        # 6 细搜曲线 / 候选柱状
        t6 = np.full((TILE_H, TILE_W, 3), 25, np.uint8)
        curve = ex.get("curve") or []
        if curve:
            vals = [v for _, v in curve if v > -0.5]
            lo, hi = (min(vals), max(vals)) if vals else (0, 1)
            for i in range(len(curve) - 1):
                d0, v0 = curve[i]
                d1, v1 = curve[i + 1]
                if v0 <= -0.5 or v1 <= -0.5:
                    continue
                p0 = (int((d0 + 30) / 60 * (TILE_W - 40) + 20),
                      int(TILE_H - 30 - (v0 - lo) / max(hi - lo, 1e-6) *
                          (TILE_H - 80)))
                p1 = (int((d1 + 30) / 60 * (TILE_W - 40) + 20),
                      int(TILE_H - 30 - (v1 - lo) / max(hi - lo, 1e-6) *
                          (TILE_H - 80)))
                cv2.line(t6, p0, p1, (0, 255, 255), 2)
            best_d = ex.get("delta", 0.0)
            bx = int((best_d + 30) / 60 * (TILE_W - 40) + 20)
            cv2.line(t6, (bx, 40), (bx, TILE_H - 30), (0, 0, 255), 1)
            cv2.putText(t6, f"refine best d={best_d:+.1f} deg",
                        (10, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 1)
        else:
            scores = ex.get("scores", np.zeros(4))
            for k in range(4):
                x = 60 + k * 95
                y = int(TILE_H - 40 - max(0, scores[k]) * 120)
                cv2.rectangle(t6, (x, y), (x + 50, TILE_H - 40),
                              CAND_COLORS[k], -1)
                cv2.putText(t6, f"{scores[k]:.2f}", (x, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, CAND_COLORS[k], 1)
        put(t6, "6 yaw refine / candidate scores")
        canvas[TILE_H:2 * TILE_H, 2 * TILE_W:3 * TILE_W] = t6

        # 7 M3T
        t7 = (cv2.resize(color, (TILE_W, TILE_H)) * 0.45).astype(np.uint8)
        m3t = ex.get("m3t")
        if m3t is not None:
            Rm, tm = m3t
            uv = project_points(self._mesh_pts[::max(1, len(self._mesh_pts) // 1800)],
                                Rm, tm, K, self._D)
            for x, y in uv:
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(t7, (int(x * sx), int(y * sy)), 1,
                               COLOR_M3T, -1)
            draw_axes_on(t7, Rm, tm, K, self._D, self.axis_length,
                         scale=sx, thickness=1)
            put(t7, "7 M3T tracked")
        else:
            put(t7, "7 M3T: waiting for /m3t/object_pose")
        canvas[2 * TILE_H:3 * TILE_H, 0:TILE_W] = t7

        # 8 统计面板
        t8 = np.full((TILE_H, TILE_W, 3), 18, np.uint8)
        yolo8 = ex.get("yolo") or {}
        lines = [
            f"state: {self._state}   branch: {ex.get('branch', -1)}",
            f"roi_src: {ex.get('roi_src', '?')}",
            f"yolo: ok={yolo8.get('ok')} score={yolo8.get('score', 0):.2f} "
            f"cls={yolo8.get('class_id', -1)} ms={yolo8.get('ms', 0):.1f} "
            f"model={str(yolo8.get('model', '?')).replace('-fallback', '')}",
            f"icp fit: {ex.get('fitness', 0):.3f} rmse: {ex.get('rmse', 0):.4f}",
            f"t: {np.round(ex.get('t', np.zeros(3)), 3).tolist()}",
            f"icp yaw: {math.degrees(math.atan2(ex['R'][1, 0], ex['R'][0, 0])):.1f}"
            if ex.get("R") is not None else "icp yaw: n/a",
            f"final yaw: {ex.get('branch', -1) * 90 + ex.get('delta', 0):.1f} "
            f"(delta {ex.get('delta', 0):+.1f})",
            f"scores: {np.round(ex.get('scores', np.zeros(4)), 3).tolist()}",
            f"votes: {ex.get('votes', [])} margin: {ex.get('margin', 0):.3f}",
            f"face cos: {ex.get('cos_face', 0):.3f}",
            f"ms roi={timings.get('roi', 0):.0f} icp={timings.get('icp', 0):.0f} "
            f"score={timings.get('score', 0):.0f}",
            f"publish: {self._pub_count / max(time.time() - self._pub_t0, 1e-6):.1f} Hz",
        ]
        for i, line in enumerate(lines):
            cv2.putText(t8, line, (8, 48 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        put(t8, "8 stats")
        canvas[2 * TILE_H:3 * TILE_H, TILE_W:2 * TILE_W] = t8

        # 9 masks
        t9 = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        score_mask = light_info.get("score_mask", obs_mask)
        om = cv2.resize(score_mask, (TILE_W // 2 - 4, TILE_H - 48),
                        interpolation=cv2.INTER_NEAREST)
        t9[46:46 + om.shape[0], 2:2 + om.shape[1]] = cv2.cvtColor(
            om, cv2.COLOR_GRAY2BGR)
        if self._mark is not None and ex.get("R_sel") is not None:
            uv = project_points(self._mark.fine, ex["R_sel"], ex["t_sel"],
                                K, self._D)
            pm = _projected_mask(uv * [sx, sy],
                                 (TILE_H - 48, TILE_W // 2 - 4), radius=2)
            t9[46:46 + pm.shape[0], TILE_W // 2 + 2:TILE_W // 2 + 2 + pm.shape[1]] = \
                cv2.cvtColor(pm, cv2.COLOR_GRAY2BGR)
        cv2.putText(t9, "obs mask", (4, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 0), 1)
        cv2.putText(t9, "CAD mask", (TILE_W // 2 + 4, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        if int((score_mask > 0).sum()) == 0:
            cv2.putText(t9, "no data: light mask empty", (8, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        if self._mark is None or ex.get("R_sel") is None:
            cv2.putText(t9, "no data: no selected pose",
                        (TILE_W // 2 + 4, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        put(t9, "9 masks: observed | CAD")
        canvas[3 * TILE_H - TILE_H:3 * TILE_H, 2 * TILE_W:3 * TILE_W] = t9
        return canvas

    # ------------------------------------------------------------ 显示线程
    def _display_loop(self):
        cv2.namedWindow("energy_init debug", cv2.WINDOW_NORMAL)
        try:
            while not self._debug_stop.is_set() and rclpy.ok():
                img = self._latest_debug
                if img is None:
                    time.sleep(0.05)
                    continue
                cv2.imshow("energy_init debug", img)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    self._paused = not self._paused
                    self.get_logger().info(
                        f"调试暂停: {self._paused}")
                elif key == ord("c"):
                    self._candidate_focus = (self._candidate_focus + 1) % 4
                elif key == ord("f"):
                    self._force_branch = (self._force_branch + 2) % 5 - 1
                    self.get_logger().info(
                        f"force_branch={self._force_branch}")
                elif key == ord("r"):
                    self._votes.clear()
                    self.get_logger().info("投票已清空")
                elif key == ord("s"):
                    self._save_debug_manual()
        except Exception as exc:
            self.get_logger().warn(f"显示窗口不可用，改为仅发布话题: {exc}")
        finally:
            try:
                cv2.destroyWindow("energy_init debug")
            except Exception:
                pass

    def _save_debug_manual(self):
        img = self._latest_debug
        if img is None:
            return
        path = f"/tmp/energy_init_{datetime.now():%Y%m%d_%H%M%S}.png"
        try:
            cv2.imwrite(path, img)
            self.get_logger().info(f"已保存调试图: {path}")
        except Exception as exc:
            self.get_logger().warn(f"保存调试图失败: {exc}")

    def destroy_node(self):
        self._publish_stop.set()
        self._worker_stop.set()
        self._debug_stop.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = EnergyInitNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
