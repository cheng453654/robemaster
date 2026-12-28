#!/usr/bin/python3
"""D435i 防炫光参数试拍工具（红/蓝发光灯条）。

用途：在不启动 ROS 的情况下，直接用 pyrealsense2 试一组曝光/增益/ISP 参数，
      打印高光饱和比例并保存一张样图。把灯条放进画面后，改参数反复跑，挑一组
      "灯条轮廓清楚、背景没被压死" 的值，再写回 camera_pkg/config/camera.yaml。

用法：
  /usr/bin/python3 scripts/glare_tune.py                     # 用 camera.yaml 当前值
  /usr/bin/python3 scripts/glare_tune.py --preset led_dark   # 暗档（红/蓝灯条，当前默认）
  /usr/bin/python3 scripts/glare_tune.py --preset mild       # 更强的高光压制
  /usr/bin/python3 scripts/glare_tune.py --exposure 100 --gamma 250 --out /tmp/led.png

注意：
  · 运行前先停掉 ./start.sh / camera_node，否则设备被占用。
  · D435i 彩色 Exposure 单位是 100µs（UVC 约定）：150 = 15ms。
  · 曝光 >=500 会把帧周期拉长，30fps 会掉；防炫光优先降曝光，其次压对比/gamma。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    import pyrealsense2 as rs
except Exception as exc:  # noqa: BLE001
    print(f"[error] 无法导入 pyrealsense2: {exc}", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "src" / "camera_pkg" / "config" / "camera.yaml"

# 预设：original 是切换前的 D435i 默认；led_dark 是当前固化的用户选定暗档；
#       moderate/mild 是更早的实测防炫光档。
PRESETS = {
    "original": dict(
        exposure=300.0, gain=80.0, brightness=0.0, contrast=50.0,
        gamma=300.0, saturation=64.0, sharpness=50.0,
    ),
    "led_dark": dict(
        exposure=50.0, gain=64.0, brightness=-8.0, contrast=30.0,
        gamma=150.0, saturation=60.0, sharpness=25.0,
    ),
    "moderate": dict(
        exposure=150.0, gain=128.0, brightness=-8.0, contrast=40.0,
        gamma=280.0, saturation=60.0, sharpness=25.0,
    ),
    "mild": dict(
        exposure=150.0, gain=128.0, brightness=-16.0, contrast=30.0,
        gamma=250.0, saturation=56.0, sharpness=25.0,
    ),
    "strong": dict(
        exposure=100.0, gain=128.0, brightness=-24.0, contrast=30.0,
        gamma=200.0, saturation=48.0, sharpness=0.0,
    ),
}


def load_defaults():
    """从 camera.yaml 读当前生效值；读不到就用 moderate 兜底。"""
    cfg = dict(PRESETS["moderate"])
    cfg.update(width=640, height=480, fps=30.0, wb_mode="off",
               white_balance=4600.0, power_line_frequency=1.0,
               frames_queue_size=1.0)
    if CONFIG_PATH.is_file():
        with CONFIG_PATH.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream) or {}
        mapping = {
            "exposure": "exposure_us",
            "gain": "gain",
            "brightness": "brightness",
            "contrast": "contrast",
            "gamma": "gamma",
            "saturation": "saturation",
            "sharpness": "sharpness",
            "width": "width",
            "height": "height",
            "fps": "fps",
            "wb_mode": "wb_mode",
            "white_balance": "white_balance",
            "power_line_frequency": "power_line_frequency",
            "frames_queue_size": "frames_queue_size",
        }
        for key, yaml_key in mapping.items():
            if yaml_key in raw:
                cfg[key] = raw[yaml_key]
    cfg["width"] = int(cfg["width"])
    cfg["height"] = int(cfg["height"])
    cfg["fps"] = int(float(cfg["fps"]))
    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description="D435i 防炫光试拍")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="先套一组预设")
    parser.add_argument("--exposure", type=float, help="曝光，单位 100µs")
    parser.add_argument("--gain", type=float)
    parser.add_argument("--brightness", type=float)
    parser.add_argument("--contrast", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--saturation", type=float)
    parser.add_argument("--sharpness", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--wb-mode", default=None,
                        help="off | once | continuous（off 时用 --white-balance）")
    parser.add_argument("--white-balance", type=float, help="色温 K，2800~6500")
    parser.add_argument("--power-line", type=float, help="1=50Hz, 2=60Hz, 0=off")
    parser.add_argument("--out", default="/tmp/glare_tune.png")
    parser.add_argument("--frames", type=int, default=15, help="统计用帧数")
    parser.add_argument("--warmup", type=float, default=0.8, help="预热秒数")
    return parser.parse_args()


def set_option(sensor, option, value, label):
    try:
        rng = sensor.get_option_range(option)
        clamped = max(float(rng.min), min(float(rng.max), float(value)))
        if clamped != float(value):
            print(f"[warn] {label}={value} 超出 [{rng.min}, {rng.max}]，改用 {clamped}")
        sensor.set_option(option, clamped)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 设置 {label}={value} 失败: {exc}")
        return False


def apply_profile(sensor, cfg):
    """按 camera.yaml 的语义下发参数（与 RealSenseCamera._apply_parameters 对齐）。"""
    set_option(sensor, rs.option.enable_auto_exposure, 0, "自动曝光")
    set_option(sensor, rs.option.exposure, cfg["exposure"], "曝光(100us)")
    set_option(sensor, rs.option.gain, cfg["gain"], "增益")
    for key, option, label in (
        ("brightness", rs.option.brightness, "亮度"),
        ("contrast", rs.option.contrast, "对比度"),
        ("gamma", rs.option.gamma, "Gamma"),
        ("saturation", rs.option.saturation, "饱和度"),
        ("sharpness", rs.option.sharpness, "锐化"),
        ("power_line_frequency", rs.option.power_line_frequency, "工频"),
        ("frames_queue_size", rs.option.frames_queue_size, "帧队列"),
    ):
        if key in cfg and cfg[key] is not None:
            set_option(sensor, option, cfg[key], label)
    set_option(sensor, rs.option.backlight_compensation, 0.0, "背光补偿")
    set_option(sensor, rs.option.auto_exposure_priority, 0.0, "自动曝光优先级")

    if str(cfg.get("wb_mode", "off")).lower() in ("continuous", "once"):
        set_option(sensor, rs.option.enable_auto_white_balance, 1, "自动白平衡")
    else:
        set_option(sensor, rs.option.enable_auto_white_balance, 0, "自动白平衡")
        set_option(sensor, rs.option.white_balance,
                   cfg.get("white_balance", 4600.0), "白平衡色温")


def main():
    args = parse_args()
    cfg = load_defaults()
    if args.preset:
        cfg.update(PRESETS[args.preset])
    for key in (
        "exposure", "gain", "brightness", "contrast", "gamma", "saturation",
        "sharpness", "width", "height", "fps", "white_balance",
    ):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value
    if args.wb_mode is not None:
        cfg["wb_mode"] = args.wb_mode
    if args.power_line is not None:
        cfg["power_line_frequency"] = args.power_line

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, cfg["width"], cfg["height"],
                         rs.format.bgr8, cfg["fps"])
    try:
        profile = pipeline.start(config)
    except RuntimeError as exc:
        print(f"[error] 打开相机失败: {exc}\n"
              f"        是否还有 camera_node / ./start.sh 在跑？", file=sys.stderr)
        return 1

    sensor = None
    for candidate in profile.get_device().query_sensors():
        try:
            if "RGB" in candidate.get_info(rs.camera_info.name):
                sensor = candidate
                break
        except Exception:  # noqa: BLE001
            continue
    if sensor is None:
        print("[error] 找不到 RGB sensor", file=sys.stderr)
        pipeline.stop()
        return 1

    apply_profile(sensor, cfg)
    time.sleep(args.warmup)

    frames = []
    stamps = []
    for _ in range(args.frames):
        frame = pipeline.wait_for_frames(timeout_ms=2000).get_color_frame()
        if not frame:
            continue
        frames.append(np.asanyarray(frame.get_data()).copy())
        stamps.append(time.time())
    pipeline.stop()

    if not frames:
        print("[error] 没取到帧", file=sys.stderr)
        return 1

    stack = np.stack(frames).astype(np.float32)
    image = frames[-1]
    mean = float(stack.mean())
    p99 = float(np.percentile(stack, 99))
    sat = float((stack >= 250).any(axis=3).mean() * 100.0)
    hot = float((stack >= 235).any(axis=3).mean() * 100.0)
    dark = float((stack <= 10).all(axis=3).mean() * 100.0)
    fps = (len(frames) - 1) / max(stamps[-1] - stamps[0], 1e-9)

    cv2.imwrite(args.out, image)
    print("=== applied ===")
    for key in ("exposure", "gain", "brightness", "contrast", "gamma",
                "saturation", "sharpness", "wb_mode", "white_balance",
                "power_line_frequency", "width", "height", "fps"):
        print(f"  {key:22s} = {cfg.get(key)}")
    print("=== stats ===")
    print(f"  mean={mean:.1f}  p99={p99:.1f}  fps={fps:.2f}")
    print(f"  sat>=250={sat:.2f}%  hot>=235={hot:.2f}%  dark<=10={dark:.2f}%")
    print(f"  image: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
