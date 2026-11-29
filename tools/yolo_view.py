#!/home/cheng/miniconda3/envs/foundationpose_ros/bin/python
"""YOLO 模型效果可视化 / 对比工具.

用法示例
--------
# 1) 看某个模型在一批图上的效果（有标签时自动叠加真值框，绿色）
python tools/yolo_view.py --model runs/pillar_yolo26n_v1/weights/best.pt \\
    --source /home/cheng/datasets/part4_yolo/images/val --out /tmp/yv

# 2) 同一批图对比两个模型（每个模型一列）
python tools/yolo_view.py \\
    --model /home/cheng/runs/pillar_yolo26n_v1/weights/best.pt \\
    --model /home/cheng/datasets/part4_yolo/runs/part4_v2_132/weights/best.pt \\
    --source /home/cheng/datasets/part4_yolo/images/val --out /tmp/yv_cmp

# 3) 单张图
python tools/yolo_view.py --model ... --source /path/to/a.jpg

# 4) 摄像头实时（RealSense 或 UVC）
python tools/yolo_view.py --model ... --source realsense
python tools/yolo_view.py --model ... --source 0

颜色约定: 绿色 = 真值(GT), 红色 = 第 1 个模型, 青色 = 第 2 个, 黄色 = 第 3 个.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_COLORS = [(0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), (0, 165, 255)]
GT_COLOR = (0, 200, 0)


# ---------------------------------------------------------------- 基础 IO
def imread(path: Path) -> np.ndarray | None:
    """支持中文路径的读图."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def imwrite(path: Path, img: np.ndarray) -> bool:
    ext = path.suffix if path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return True


# ---------------------------------------------------------------- 标注读取
def label_path_for(img_path: Path) -> Path | None:
    """按 YOLO 目录约定从 images/ 推断 labels/."""
    parts = list(img_path.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        root = Path(*parts[:i])
        rel = Path(*parts[i + 1:]).with_suffix(".txt")
        cand = root / "labels" / rel
        if cand.exists():
            return cand
    side = img_path.with_suffix(".txt")
    return side if side.exists() else None


def load_gt(img_path: Path, shape) -> list[tuple[int, float, float, float, float]]:
    """返回 [(cls, x1, y1, x2, y2)]，像素坐标."""
    lp = label_path_for(img_path)
    if lp is None:
        return []
    h, w = shape[:2]
    out = []
    for line in lp.read_text(errors="ignore").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        try:
            c = int(float(v[0]))
            cx, cy, bw, bh = (float(x) for x in v[1:5])
        except ValueError:
            continue
        out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


# ---------------------------------------------------------------- 推理
def predict(model: YOLO, img: np.ndarray, imgsz: int, conf: float, device: str):
    r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False,
                      device=device or None)[0]
    b = getattr(r, "boxes", None)
    if b is None or len(b) == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    return (b.xyxy.cpu().numpy().astype(np.float32),
            b.conf.cpu().numpy().astype(np.float32),
            b.cls.cpu().numpy().astype(int))


def draw_box(img, xyxy, color, text, thickness=2):
    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    if text:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - 4, th + 2)
        cv2.rectangle(img, (x1, ty - th - 2), (x1 + tw + 4, ty + base - 1), color, -1)
        cv2.putText(img, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)


def header(img, text, color):
    bar = np.zeros((28, img.shape[1], 3), np.uint8)
    bar[:] = (32, 32, 32)
    cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


# ---------------------------------------------------------------- 匹配统计
def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match_stats(preds, gts, iou_thr=0.5):
    """单图贪心匹配，返回 tp, fp, fn."""
    used = set()
    tp = 0
    for p in preds:
        best_j, best_iou = -1, iou_thr
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(p, g[1:])
            if v >= best_iou:
                best_j, best_iou = j, v
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    return tp, len(preds) - tp, len(gts) - len(used)


# ---------------------------------------------------------------- 摄像头
class RealSenseSource:
    def __init__(self, width=640, height=480, fps=15):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.pipe.start(cfg)

    def read(self):
        frames = self.pipe.wait_for_frames()
        c = frames.get_color_frame()
        return (np.asanyarray(c.get_data()) if c else None), None

    def release(self):
        self.pipe.stop()


class CapSource:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 {index}")

    def read(self):
        ok, frame = self.cap.read()
        return (frame if ok else None), None

    def release(self):
        self.cap.release()


def run_camera(models, names, args):
    src = RealSenseSource() if args.source == "realsense" else CapSource(int(args.source))
    win = "yolo_view (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    sized = False
    t_prev = time.time()
    try:
        while True:
            frame, _ = src.read()
            if frame is None:
                continue
            panels = []
            for mi, (m, name) in enumerate(zip(models, names)):
                vis = frame.copy()
                xyxy, cf, cl = predict(m, frame, args.imgsz, args.conf, args.device)
                for b, c, k in zip(xyxy, cf, cl):
                    draw_box(vis, b, MODEL_COLORS[mi],
                             f"{m.names.get(int(k), k)} {c:.2f}")
                panels.append(header(vis, f"{name}  det={len(xyxy)}",
                                     MODEL_COLORS[mi]))
            out = np.hstack(panels) if len(panels) > 1 else panels[0]
            now = time.time()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now
            cv2.putText(out, f"{fps:5.1f} FPS", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            # 窗口宽度超过 1600 时整体缩放，避免超出屏幕被裁掉
            if out.shape[1] > 1600:
                f = 1600 / out.shape[1]
                out = cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            cv2.imshow(win, out)
            if not sized:
                cv2.resizeWindow(win, out.shape[1], out.shape[0])
                sized = True
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        src.release()
        cv2.destroyAllWindows()


# ---------------------------------------------------------------- 文件批处理
def gather(source: str) -> list[Path]:
    p = Path(source)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
    raise FileNotFoundError(source)


def run_files(models, names, args):
    files = gather(args.source)
    if args.max_images > 0:
        files = files[: args.max_images]
    if not files:
        sys.exit(f"没找到图片: {args.source}")

    out_dir = Path(args.out) if args.out else None
    stats = [{"img": 0, "det": 0, "conf": 0.0, "tp": 0, "fp": 0, "fn": 0,
              "ms": 0.0} for _ in models]
    n_with_gt = 0

    for idx, f in enumerate(files, 1):
        img = imread(f)
        if img is None:
            print(f"[跳过] 读不了: {f}")
            continue
        gts = [] if args.no_gt else load_gt(f, img.shape)
        if gts:
            n_with_gt += 1

        panels = []
        gt_panel = img.copy()
        for cls, x1, y1, x2, y2 in gts:
            draw_box(gt_panel, (x1, y1, x2, y2), GT_COLOR, f"GT cls{cls}", 2)
        panels.append(header(gt_panel, f"GT  n={len(gts)}", GT_COLOR))

        for mi, (m, name) in enumerate(zip(models, names)):
            vis = img.copy()
            t0 = time.perf_counter()
            xyxy, cf, cl = predict(m, img, args.imgsz, args.conf, args.device)
            ms = (time.perf_counter() - t0) * 1000
            for b, c, k in zip(xyxy, cf, cl):
                draw_box(vis, b, MODEL_COLORS[mi],
                         f"{m.names.get(int(k), k)} {c:.2f}")
            s = stats[mi]
            s["img"] += 1
            s["det"] += len(xyxy)
            s["conf"] += float(cf.sum())
            s["ms"] += ms
            if gts:
                tp, fp, fn = match_stats(list(xyxy), gts)
                s["tp"] += tp
                s["fp"] += fp
                s["fn"] += fn
            panels.append(header(vis, f"{name}  det={len(xyxy)}  {ms:.0f}ms",
                                 MODEL_COLORS[mi]))

        canvas = np.hstack(panels)
        if out_dir is not None:
            imwrite(out_dir / f.name, canvas)

        if idx % 20 == 0 or idx == len(files):
            print(f"  {idx}/{len(files)}", flush=True)

    # ---------------- 汇总
    print("\n" + "=" * 74)
    print(f"共处理 {len(files)} 张，其中 {n_with_gt} 张有真值标签")
    print("-" * 74)
    head = f"{'模型':<32}{'框数':>8}{'平均conf':>10}{'推理ms':>9}"
    if n_with_gt:
        head += f"{'P':>8}{'R':>8}"
    print(head)
    for mi, (m, name) in enumerate(zip(models, names)):
        s = stats[mi]
        n = max(s["img"], 1)
        line = (f"{name[:31]:<32}{s['det']:>8}{s['conf'] / max(s['det'], 1):>10.3f}"
                f"{s['ms'] / n:>9.1f}")
        if n_with_gt:
            tp, fp, fn = s["tp"], s["fp"], s["fn"]
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            line += f"{p:>8.3f}{r:>8.3f}"
        print(line)
    print("=" * 74)
    if out_dir is not None:
        print(f"结果图已保存到: {out_dir}")


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser(
        description="YOLO 效果可视化：单模型查看 / 多模型对比 / 真值叠加 / 实时摄像头",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True,
                    help="模型权重路径，可重复传多次做对比")
    ap.add_argument("--source", required=True,
                    help="图片 / 图片目录 / 视频 / 摄像头编号 / realsense")
    ap.add_argument("--out", default="", help="结果图输出目录（摄像头模式忽略）")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="", help="'' 自动 / 0 / cpu")
    ap.add_argument("--max-images", type=int, default=0, help="0 表示全部")
    ap.add_argument("--no-gt", action="store_true",
                    help="不画真值框（默认发现 labels/ 就自动画）")
    args = ap.parse_args()

    models, names = [], []
    for p in args.model:
        path = Path(p)
        if not path.exists():
            sys.exit(f"模型不存在: {p}\n  当前目录: {Path.cwd()}\n  解析为:   {path.resolve()}")
        models.append(YOLO(str(path)))
        parts = path.parts
        names.append(parts[-3] if len(parts) >= 3 and parts[-2] == "weights" else path.stem)

    for m, n in zip(models, names):
        print(f"模型 {n}: task={m.task}, 类别={m.names}")

    # 预热一次，避免把首次推理的 CUDA 初始化计入耗时统计
    dummy = np.zeros((args.imgsz, args.imgsz, 3), np.uint8)
    for m in models:
        try:
            m.predict(dummy, imgsz=args.imgsz, verbose=False, device=args.device or None)
        except Exception:
            pass

    if args.source in ("realsense",) or args.source.isdigit():
        run_camera(models, names, args)
    else:
        run_files(models, names, args)


if __name__ == "__main__":
    main()
