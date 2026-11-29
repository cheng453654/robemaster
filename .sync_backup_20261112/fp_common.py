#!/usr/bin/env python3
"""FoundationPose ROS 节点共用的几何 / 分割 / 位姿工具。

这个文件不依赖 ROS，摄像头节点、YOLO 节点和 FoundationPose 节点都可以
直接 import。内容从 learn_foundationpose.py 里抽出来，保持行为一致。
"""

import gc
import os

import cv2
import numpy as np
import torch


# ---------------- SAM 分割 ----------------

def load_sam(checkpoint, model_type="vit_b", device="cuda"):
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"找不到 SAM 权重: {checkpoint}")
    from segment_anything import SamPredictor, sam_model_registry
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device=device)
    return SamPredictor(sam)


_sam_state = {"predictor": None, "checkpoint": None, "model_type": None}


def get_sam(checkpoint, model_type):
    """懒加载 SAM：只在需要分割时加载。"""
    if (_sam_state["predictor"] is None
            or _sam_state["checkpoint"] != checkpoint
            or _sam_state["model_type"] != model_type):
        print(f"[fp] 加载 SAM ({model_type})...")
        release_sam()
        _sam_state["predictor"] = load_sam(checkpoint, model_type)
        _sam_state["checkpoint"] = checkpoint
        _sam_state["model_type"] = model_type
        print("[fp] SAM 就绪")
    return _sam_state["predictor"]


def release_sam():
    """注册前释放 SAM，把显存让给 FoundationPose（6GB 卡必须这么做）。"""
    if _sam_state["predictor"] is not None:
        _sam_state["predictor"] = None
        _sam_state["checkpoint"] = None
        _sam_state["model_type"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_mask(color_bgr, rect, mode, sam_predictor=None, sam_select="score"):
    """在给定矩形内生成物体 mask。

    rect 是 (x, y, w, h)，像素坐标。mode: rect / sam / grabcut。
    """
    x, y, w, h = [int(v) for v in rect]
    H, W = color_bgr.shape[:2]
    x, y = max(x, 0), max(y, 0)
    w, h = min(w, W - x), min(h, H - y)
    mask = np.zeros((H, W), np.uint8)

    if mode == "rect":
        mask[y:y + h, x:x + w] = 255
        return mask

    if mode == "sam":
        if sam_predictor is None:
            raise RuntimeError("mask-mode=sam 但没有加载 SAM")
        rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        sam_predictor.set_image(rgb)
        masks, scores, _ = sam_predictor.predict(
            box=np.array([x, y, x + w, y + h], dtype=np.float32),
            multimask_output=True,
        )
        if sam_select == "area":
            best = int(np.argmax([m.sum() for m in masks]))
        else:
            best = int(np.argmax(scores))
        mask = (masks[best].astype(np.uint8)) * 255
        # SAM 有时会把背景一起框进来，限制在框附近
        pad = 10
        keep = np.zeros((H, W), np.uint8)
        keep[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad] = 255
        mask[keep == 0] = 0
        # 兜底：分割太小就退回矩形
        if mask.sum() < 0.03 * 255 * w * h:
            mask[:] = 0
            mask[y:y + h, x:x + w] = 255
        return mask

    # GrabCut：用矩形初始化，再按颜色收边界
    gc_mask = np.zeros((H, W), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(color_bgr, gc_mask, (x, y, w, h), bgd, fgd, 5,
                cv2.GC_INIT_WITH_RECT)
    mask[np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD))] = 255
    if mask.sum() < 0.2 * 255 * w * h:
        mask[:] = 0
        mask[y:y + h, x:x + w] = 255
    return mask


def make_mask(color_bgr, rect, mode, sam_checkpoint, sam_model_type,
              sam_select="score", keep_loaded=False):
    """生成 mask。

    keep_loaded=False 时 SAM 用完立即释放显存（6GB 桌面卡需要）；
    Jetson 这类统一内存、显存充足或想加快重注册的平台可以设为 True。
    """
    predictor = get_sam(sam_checkpoint, sam_model_type) if mode == "sam" else None
    try:
        return build_mask(color_bgr, rect, mode, predictor, sam_select)
    finally:
        if mode == "sam" and not keep_loaded:
            release_sam()


def mask_overlay(color_bgr, mask):
    """把 mask 半透明绿色叠加到原图上，返回 RGB 图。"""
    vis = color_bgr.copy()
    green = np.zeros_like(vis)
    green[:] = (0, 255, 0)
    sel = mask > 0
    vis[sel] = (0.5 * vis[sel] + 0.5 * green[sel]).astype(np.uint8)
    cv2.putText(vis, f"mask: {int(sel.sum())} px", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


# ---------------- 投影 / 轮廓 ----------------

def project_mesh(mesh, pose, K):
    v = np.asarray(mesh.vertices)
    vh = np.hstack([v, np.ones((v.shape[0], 1))])
    cam = (pose @ vh.T).T[:, :3]
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    return cam, uv


def mesh_silhouette(mesh, pose, K, shape):
    cam, uv = project_mesh(mesh, pose, K)
    sil = np.zeros(shape[:2], np.uint8)
    polys = []
    for f in np.asarray(mesh.faces):
        if np.any(cam[f, 2] <= 0):
            continue
        polys.append(np.round(uv[f]).astype(np.int32))
    if polys:
        cv2.fillPoly(sil, polys, 255)
        # 相邻三角形各自取整后填充，会在公共边上留下 1~2px 裂缝，
        # 不补掉会把 IoU 压低（实测 0.78 -> 0.94）。闭运算只补缝隙。
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return sil


def silhouette_iou(sil, mask):
    inter = np.count_nonzero((sil > 0) & (mask > 0))
    union = np.count_nonzero((sil > 0) | (mask > 0))
    return float(inter) / float(union) if union else 0.0


def silhouette_stats(sil, mask):
    """返回 (IoU, coverage, precision)。"""
    inter = np.count_nonzero((sil > 0) & (mask > 0))
    sil_area = np.count_nonzero(sil > 0)
    mask_area = np.count_nonzero(mask > 0)
    union = sil_area + mask_area - inter
    iou = float(inter) / float(union) if union else 0.0
    cover = float(inter) / float(mask_area) if mask_area else 0.0
    prec = float(inter) / float(sil_area) if sil_area else 0.0
    return iou, cover, prec


def draw_mesh_outline(img_rgb, mesh, pose, K, color=(0, 255, 255), thickness=2):
    """画投影轮廓。网格面数很多，画全部线框会糊成一团，轮廓最直观。"""
    sil = mesh_silhouette(mesh, pose, K, img_rgb.shape)
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img_rgb, contours, -1, color, thickness, cv2.LINE_AA)
    return img_rgb


def draw_axes(img_rgb, pose, K, length=0.05, thickness=2):
    """在 mesh 原点画物体坐标系 X/Y/Z 轴（RGB: 红=X 绿=Y 蓝=Z）。

    length 是轴长（米），默认 5cm，按物体尺寸调整。
    """
    pts = np.array([
        [0.0, 0.0, 0.0],
        [length, 0.0, 0.0],
        [0.0, length, 0.0],
        [0.0, 0.0, length],
    ])
    cam = (pose @ np.hstack([pts, np.ones((4, 1))]).T).T[:, :3]
    if np.any(cam[:, 2] <= 1e-4):
        return img_rgb
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    if not np.all(np.isfinite(uv)):
        return img_rgb

    origin = (int(round(uv[0, 0])), int(round(uv[0, 1])))
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]   # RGB
    labels = ["X", "Y", "Z"]
    for i in range(3):
        tip = (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1])))
        cv2.arrowedLine(img_rgb, origin, tip, colors[i], thickness,
                        cv2.LINE_AA, tipLength=0.2)
        cv2.putText(img_rgb, labels[i], (tip[0] + 3, tip[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 1, cv2.LINE_AA)
    cv2.circle(img_rgb, origin, 3, (255, 255, 255), -1, cv2.LINE_AA)
    return img_rgb


def depth_consistency(mesh, pose, K, depth, n_samples=4000):
    """采样 mesh 正面点，和投影像素处的实测深度比较。"""
    pts, fidx = mesh.sample(n_samples, return_index=True)
    normals = np.asarray(mesh.face_normals)[fidx]
    cam = (pose @ np.hstack([pts, np.ones((len(pts), 1))]).T).T[:, :3]
    n_cam = normals @ pose[:3, :3].T
    front = np.einsum("ij,ij->i", n_cam, -cam) > 0
    valid = front & (cam[:, 2] > 0.01)
    cam = cam[valid]
    if len(cam) < 20:
        return None
    uv = cam @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    H, W = depth.shape[:2]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, cam = u[inside], v[inside], cam[inside]
    d = depth[v, u]
    ok = d > 0.05
    if ok.sum() < 20:
        return None
    err = np.abs(cam[ok, 2] - d[ok])
    return (float(np.median(err)), float(np.percentile(err, 90)),
            float((err < 0.01).mean()), int(ok.sum()))


# ---------------- 位姿平滑 / 预测 ----------------

def pose_delta(T0, T):
    """相对首帧的平移 (m) 和旋转角 (deg)。"""
    Trel = np.linalg.inv(T0) @ T
    t = float(np.linalg.norm(Trel[:3, 3]))
    c = (np.trace(Trel[:3, :3]) - 1.0) / 2.0
    ang = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    return t, ang


def predict_pose(prev3, prev2, prev1, factor=1.0):
    """用最近两段位移的均值外推下一帧，作为跟踪初值。"""
    from scipy.spatial.transform import Rotation

    v1 = prev1[:3, 3] - prev2[:3, 3]
    v0 = prev2[:3, 3] - prev3[:3, 3]
    n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
    dt = 0.5 * (v0 + v1)
    n = float(np.linalg.norm(dt))

    r1 = Rotation.from_matrix(prev1[:3, :3] @ prev2[:3, :3].T).as_rotvec()
    r0 = Rotation.from_matrix(prev2[:3, :3] @ prev3[:3, :3].T).as_rotvec()
    d_rot = 0.5 * (r0 + r1)
    ang = float(np.linalg.norm(d_rot))

    ok_t = True
    if n0 > 1e-6 and n1 > 1e-6:
        cos_t = float(np.dot(v0, v1) / (n0 * n1))
        ratio = n1 / n0
        ok_t = cos_t > 0.5 and 0.5 < ratio < 2.0
    ok_r = True
    a0, a1 = float(np.linalg.norm(r0)), float(np.linalg.norm(r1))
    if a0 > 1e-6 and a1 > 1e-6:
        cos_r = float(np.dot(r0, r1) / (a0 * a1))
        ratio_r = a1 / a0
        ok_r = cos_r > 0.5 and 0.5 < ratio_r < 2.0
    if not (ok_t and ok_r):
        return prev1.copy()

    if n < 0.015 and ang < np.radians(2.5):
        return prev1.copy()

    if n > 0.10:
        dt *= 0.10 / n
    if ang > np.radians(45):
        d_rot *= np.radians(45) / ang

    out = np.eye(4)
    out[:3, 3] = prev1[:3, 3] + factor * dt
    out[:3, :3] = (Rotation.from_rotvec(factor * d_rot).as_matrix()
                   @ prev1[:3, :3])
    return out


def smooth_pose(prev, cur, alpha):
    """平移线性插值 + 旋转四元数插值。alpha 越大越跟随当前帧。"""
    from scipy.spatial.transform import Rotation

    alpha = float(np.clip(alpha, 0.0, 1.0))
    out = np.eye(4)
    out[:3, 3] = (1.0 - alpha) * prev[:3, 3] + alpha * cur[:3, 3]

    q_prev = Rotation.from_matrix(prev[:3, :3]).as_quat()
    q_cur = Rotation.from_matrix(cur[:3, :3]).as_quat()
    if np.dot(q_prev, q_cur) < 0:
        q_cur = -q_cur
    q = (1.0 - alpha) * q_prev + alpha * q_cur
    q /= np.linalg.norm(q)
    out[:3, :3] = Rotation.from_quat(q).as_matrix()
    return out


# ---------------- 检测框工具 ----------------

def xyxy_to_xywh(x1, y1, x2, y2, width, height):
    """裁剪到图像内并转成 (x, y, w, h)；框太小返回 None。"""
    x1 = int(np.clip(round(x1), 0, width - 1))
    y1 = int(np.clip(round(y1), 0, height - 1))
    x2 = int(np.clip(round(x2), 0, width - 1))
    y2 = int(np.clip(round(y2), 0, height - 1))
    rect = (x1, y1, x2 - x1, y2 - y1)
    if rect[2] <= 1 or rect[3] <= 1:
        return None
    return rect


def pick_rect(dets, select="conf"):
    """从 (x, y, w, h, score, class_id) 列表里选一个框。"""
    if not dets:
        return None
    if select == "area":
        key = lambda d: d[2] * d[3]
    else:
        key = lambda d: d[4]
    return max(dets, key=key)


def xywh_iou(a, b):
    ax1, ay1, aw, ah = a[:4]
    bx1, by1, bw, bh = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def max_iou(rect, dets):
    """rect 与所有检测框的最大 IoU；dets 为空返回 (0.0, None)。"""
    best, best_det = 0.0, None
    for d in dets:
        iou = xywh_iou(rect, d)
        if iou > best:
            best, best_det = iou, d
    return best, best_det


def projected_rect(mesh, pose, K, shape):
    """FoundationPose 位姿下 mesh 投影的 2D 包围框 (x,y,w,h)。"""
    cam, uv = project_mesh(mesh, pose, K)
    ok = np.isfinite(uv).all(axis=1) & (cam[:, 2] > 1e-4)
    if np.count_nonzero(ok) < 3:
        return None
    uv = uv[ok]
    h, w = shape[:2]
    x1 = int(np.clip(np.floor(uv[:, 0].min()), 0, w - 1))
    y1 = int(np.clip(np.floor(uv[:, 1].min()), 0, h - 1))
    x2 = int(np.clip(np.ceil(uv[:, 0].max()), 0, w - 1))
    y2 = int(np.clip(np.ceil(uv[:, 1].max()), 0, h - 1))
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return None
    return (x1, y1, x2 - x1, y2 - y1)


def draw_detections_rgb(img_rgb, dets, selected=None, color=(0, 255, 0)):
    """在 RGB 图上画检测框；selected 用另一种颜色高亮。"""
    vis = img_rgb
    for d in dets:
        x, y, w, h = [int(v) for v in d[:4]]
        score = float(d[4]) if len(d) > 4 else 0.0
        col = (0, 255, 255) if selected is not None and d is selected else color
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
        cv2.putText(vis, f"{score:.2f}", (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    return vis
