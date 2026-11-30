"""YOLO OpenVINO ROI 提供者（learn_ws 自包含，不 import pose_detect_pkg）。

接口：
    yolo = YoloRoi(model_path, device="CPU", conf=0.5, class_id=1,
                   fallback_model_path=...)
    res = yolo.infer(color_bgr)
    # {"ok", "bbox": (x1,y1,x2,y2) | None, "score", "class_id", "ms",
    #  "error", "model"}

要点：
  · __init__ 不读模型；首次 infer 才 read_model/compile_model（懒加载）。
  · 模型缺失、.bin 是 Git LFS 指针、read_model 失败：不抛异常，ok=False，
    只 WARN 一次，节点继续用灯窗/深度 ROI。
  · 兼容 [1,300,6]（end2end 纯 bbox）与 [1,300,42]（bbox + 12 关键点），
    只取每行前 6 列：x1,y1,x2,y2,score,class_id。
  · 预处理与 BIT detect_roi.py 完全一致：letterbox 640（灰边 114）→ RGB →
    /255 → CHW → (1,3,640,640) float32。
  · 输出是 640 letterbox 坐标，infer 内还原到原图并裁剪。
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger("YoloRoi")

INPUT_SIZE = 640
LFS_MARKER = b"git-lfs.github.com/spec/v1"


def is_lfs_pointer(path: str) -> bool:
    """判断 .bin 是否只是 Git LFS 指针（133 字节文本）。"""
    try:
        p = Path(path)
        if not p.is_file() or p.stat().st_size > 1024:
            return False
        with p.open("rb") as f:
            return LFS_MARKER in f.read(512)
    except Exception:
        return False


def preprocess_letterbox(image_bgr: np.ndarray, size: int = INPUT_SIZE):
    """与 BIT detect_roi.preprocess 一致，返回 (blob, scale, (pad_x,pad_y))。"""
    h, w = image_bgr.shape[:2]
    scale = min(size / float(w), size / float(h))
    rw, rh = int(round(w * scale)), int(round(h * scale))
    pad_x = int(round((size - rw) / 2.0))
    pad_y = int(round((size - rh) / 2.0))
    resized = cv2.resize(image_bgr, (rw, rh))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + rh, pad_x:pad_x + rw] = resized
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = blob.transpose(2, 0, 1).astype(np.float32) / 255.0
    return blob[np.newaxis], scale, (pad_x, pad_y)


def scale_bbox_back(bbox, scale: float, pad, width: int, height: int):
    """640 坐标 -> 原图坐标（先减 pad 再除 scale），并裁剪到图像内。"""
    b = np.asarray(bbox, dtype=np.float32).copy()
    b[[0, 2]] = (b[[0, 2]] - pad[0]) / max(scale, 1e-9)
    b[[1, 3]] = (b[[1, 3]] - pad[1]) / max(scale, 1e-9)
    b[[0, 2]] = np.clip(b[[0, 2]], 0, width - 1)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, height - 1)
    if b[2] <= b[0] or b[3] <= b[1]:
        return None
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def parse_output_all(output: np.ndarray, scale: float, pad,
                     width: int, height: int, conf: float,
                     class_id: Optional[int] = None,
                     max_area_ratio: float = 0.6):
    """解析 [1,300,6] / [1,300,42] 输出，返回 (检测列表, 错误信息)。

    class_id 为 None 或负数时不按类别过滤；每项字段同 infer() 的返回值。
    只读前 6 列，所以纯 bbox 检测模型（6 列）和 YOLO-Pose 模型（42 列）
    都能用。
    """
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 6:
        return [], f"不支持的输出形状 {arr.shape}"
    want = None if class_id is None else int(class_id)
    dets = []
    for row in arr:
        score = float(row[4])
        if score < conf:
            continue
        cid = int(round(float(row[5])))
        if want is not None and want >= 0 and cid != want:
            continue
        bbox = scale_bbox_back(row[0:4], scale, pad, width, height)
        if bbox is None:
            continue
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if area > max_area_ratio * width * height:
            continue          # 整帧/大半帧的假框：不拿来做 ROI
        dets.append({"ok": True, "bbox": bbox, "score": score,
                     "class_id": cid, "error": None})
    return dets, None


def parse_output(output: np.ndarray, scale: float, pad,
                 width: int, height: int, conf: float,
                 class_id: Optional[int] = 1,
                 max_area_ratio: float = 0.6) -> dict:
    """解析 [1,300,6] / [1,300,42] 输出，返回最高分的检测。"""
    dets, err = parse_output_all(output, scale, pad, width, height, conf,
                                 class_id, max_area_ratio)
    if err is not None:
        return {"ok": False, "bbox": None, "score": 0.0,
                "class_id": -1, "error": err}
    if not dets:
        return {"ok": False, "bbox": None, "score": 0.0,
                "class_id": -1, "error": None}
    return max(dets, key=lambda d: d["score"])


def _model_label(path: str) -> str:
    p = Path(path)
    parts = [x for x in p.parts if x]
    for token in parts:
        low = token.lower()
        if low.startswith("v1"):
            return token
    return p.parent.name


class YoloRoi:
    def __init__(self, model_path: str, device: str = "CPU",
                 conf: float = 0.5, class_id: Optional[int] = 1,
                 fallback_model_path: str = "",
                 max_area_ratio: float = 0.6):
        self.model_path = str(model_path)
        self.fallback_model_path = str(fallback_model_path or "")
        self.device = str(device)
        self.conf = float(conf)
        # None / 负数 = 不按类别过滤
        self.class_id = (None if class_id is None or int(class_id) < 0
                         else int(class_id))
        self.max_area_ratio = float(max_area_ratio)

        self._infer_request = None
        self._input_name = None
        self._compiled = None
        self.model_name = ""
        self.error: Optional[str] = None
        self._warned = False

    # ------------------------------------------------------------ 懒加载
    def _try_load(self, path: str) -> bool:
        xml = Path(path)
        bin_path = xml.with_suffix(".bin")
        if not xml.is_file():
            self.error = f"模型不存在: {xml}"
            return False
        if not bin_path.is_file():
            self.error = f"权重不存在: {bin_path}"
            return False
        if is_lfs_pointer(str(bin_path)):
            self.error = f"权重是 Git LFS 指针（未拉取）: {bin_path}"
            return False
        try:
            from openvino import Core  # 懒加载：没装 openvino 也不影响模块 import

            core = Core()
            model = core.read_model(str(xml))
            compiled = core.compile_model(model, self.device)
            req = compiled.create_infer_request()
            self._compiled = compiled
            self._infer_request = req
            self._input_name = model.input(0).get_any_name()
            self.model_name = _model_label(str(xml))
            self.error = None
            logger.info("YOLO 模型已加载: %s (device=%s)", xml, self.device)
            return True
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    def _ensure_model(self) -> bool:
        if self._infer_request is not None:
            return True
        if self._try_load(self.model_path):
            return True
        primary_error = self.error
        if self.fallback_model_path:
            if self._try_load(self.fallback_model_path):
                self.model_name = "v11.02-fallback"
                self.error = None
                if not self._warned:
                    self._warned = True
                    logger.warning(
                        "主模型不可用（%s），已回退到 %s",
                        primary_error, self.fallback_model_path)
                return True
        if not self._warned:
            self._warned = True
            logger.warning(
                "YOLO 模型不可用，ROI 回退灯窗/深度: %s", self.error)
        return False

    # ------------------------------------------------------------ 推理
    def _infer_raw(self, color_bgr: np.ndarray):
        """返回 (dets, error, ms)。dets 每项：ok/bbox/score/class_id。"""
        t0 = time.perf_counter()
        if not self._ensure_model():
            return [], (self.error or "模型不可用"), \
                (time.perf_counter() - t0) * 1000.0
        try:
            blob, scale, pad = preprocess_letterbox(color_bgr)
            self._infer_request.infer({self._input_name: blob})
            out = self._infer_request.get_output_tensor(0).data
            h, w = color_bgr.shape[:2]
            dets, err = parse_output_all(
                out, scale, pad, w, h, self.conf,
                self.class_id, self.max_area_ratio)
            return dets, err, (time.perf_counter() - t0) * 1000.0
        except Exception as exc:  # noqa: BLE001
            if not self._warned:
                self._warned = True
                logger.warning("YOLO 推理失败，后续回退灯窗/深度: %s", exc)
            return [], f"{type(exc).__name__}: {exc}", \
                (time.perf_counter() - t0) * 1000.0

    def infer(self, color_bgr: np.ndarray) -> dict:
        dets, err, ms = self._infer_raw(color_bgr)
        base = {"ok": False, "bbox": None, "score": 0.0,
                "class_id": -1, "ms": ms, "error": err,
                "model": self.model_name}
        if err is not None or not dets:
            return base
        best = max(dets, key=lambda d: d["score"])
        best.update(ms=ms, model=self.model_name)
        return best

    def infer_all(self, color_bgr: np.ndarray) -> List[dict]:
        """返回所有达到 conf 的检测，供需要多目标的上层使用。"""
        dets, _err, ms = self._infer_raw(color_bgr)
        for det in dets:
            det.update(ms=ms, model=self.model_name)
        return dets
