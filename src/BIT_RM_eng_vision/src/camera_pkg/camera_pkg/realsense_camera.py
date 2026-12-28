"""Intel RealSense D435i 相机驱动 —— 与 HikrobotCamera / DahengCamera 公开接口对齐。

camera_node.py 只通过以下成员访问相机（与海康驱动逐条一致）：
  __init__(sn, width, height, offset_x, offset_y, binning, exposure_us, gain,
           bayer_mode, frame_rate, trigger_enable, trigger_source,
           wb_mode, wb_r, wb_g, wb_b)      全部关键字参数
  .width / .height                          构造后、open 前即可读（int）
  .offset_x / .offset_y                     D435i 无硬件 ROI，恒为 0（保留属性）
  .device_sn / .trigger_enable / .trigger_source
  start_streaming() -> bool                 幂等；懒加载 pyrealsense2 → 选设备 → 选 profile
                                            → 开流 → 下发参数 → 起后台取流线程
  get_latest()    -> (frame|None, ts|None)  frame 为 HxWx3 uint8 BGR ndarray（私有拷贝）
  get_capabilities() -> dict                9 个键（读不到就回退本地配置）
  is_connected()  -> bool
  close()         -> None                   幂等、吞异常；pipeline 置 None 以便重启

设计要点：
  · ★顶层 import 不加载 pyrealsense2、不连设备（同 hikrobot_mvs.py 的懒加载思路）。
    无相机 / 没装 SDK 时 import、构造、close()、get_capabilities() 都正常，
    start_streaming() 只返回 False。
  · ★D435i 与工业相机不同：没有 ROI 裁剪、没有硬件触发、分辨率/帧率是离散枚举。
    请求值不被支持时必须显式 WARN 再回退到实际值 —— 分辨率变 = 主点变 =
    camera_info.yaml 里的内参静默失效 = PnP 稳定输出错误位姿且不报错。
  · 取帧用 bgr8（无转换）；若该组合只支持 rgb8 则回退并 WARN，驱动内翻通道。
    pyrealsense 的 get_data() 是零拷贝视图，下一帧会覆写，因此每帧显式 copy。
  · 时间戳用 time.time()，并保证严格单调递增（camera_node 用 == 做新帧去重）。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("RealSenseCamera")

# 可接受的彩色格式，按优先级排列（bgr8 免转换）
_FORMAT_PREFERENCE = ("bgr8", "rgb8")

# pyrealsense2 导入失败只告警一次，避免 camera_node 每 2s 重试时刷屏
_sdk_error_logged = False


def _load_rs():
    """懒加载 pyrealsense2；失败返回 None（绝不抛异常）。

    顶层不 import 它，是为了让"没装 SDK 的机器"也能 import 本模块、
    跑单测、并让 camera_node 正常启动（只会在 start_streaming 里拿到 False）。
    """
    global _sdk_error_logged
    try:
        import pyrealsense2 as rs

        return rs
    except Exception as exc:  # ImportError / 原生库加载失败等
        if not _sdk_error_logged:
            _sdk_error_logged = True
            logger.error(
                "无法导入 pyrealsense2（Intel RealSense 驱动不可用）: %s；"
                "请用 /usr/bin/python3 -m pip install pyrealsense2 安装",
                exc,
            )
        return None


def _pick_color_profile(
    candidates: List[Tuple[int, int, int, str]],
    want_w: int,
    want_h: int,
    want_fps: float,
) -> Tuple[Optional[Tuple[int, int, int, str]], List[Tuple[int, str]]]:
    """在相机支持的彩色 profile 里选一个，返回 (选中项, 告警列表)。

    candidates: [(width, height, fps, fmt), ...]，fmt 属于 _FORMAT_PREFERENCE。
    返回的告警是 (logging 级别, 文案)，由调用方逐条 logger.log —— 纯函数便于单测。

    选择规则（确定性，且绝不静默改分辨率）：
      1) 分辨率：优先精确匹配；否则取"像素面积最接近"的，再按宽高差、较大者打破平局；
      2) 帧率：优先精确匹配；否则取不超过请求值的最大值（没有则取最小值）；
      3) 格式：bgr8 优先，否则 rgb8。
    每次回退都产生一条 WARNING。
    """
    notes: List[Tuple[int, str]] = []
    if not candidates:
        return None, [(logging.ERROR, "D435i 没有可用的彩色视频 profile")]

    resolutions = sorted({(c[0], c[1]) for c in candidates})
    if (want_w, want_h) in resolutions:
        res = (want_w, want_h)
    else:
        want_area = want_w * want_h
        res = min(
            resolutions,
            key=lambda wh: (
                abs(wh[0] * wh[1] - want_area),
                abs(wh[0] - want_w) + abs(wh[1] - want_h),
                -wh[0] * wh[1],
            ),
        )
        notes.append(
            (
                logging.WARNING,
                f"D435i 不支持请求分辨率 {want_w}x{want_h}，回退到 {res[0]}x{res[1]}。"
                f"⚠️ 分辨率变化会改变主点，原内参(camera_info.yaml)不再适用，必须重新标定！",
            )
        )

    pool = [c for c in candidates if (c[0], c[1]) == res]
    fps_set = sorted({c[2] for c in pool})
    fps = int(want_fps)
    if fps in fps_set:
        chosen_fps = fps
    else:
        lower = [f for f in fps_set if f <= want_fps]
        chosen_fps = max(lower) if lower else min(fps_set)
        notes.append(
            (
                logging.WARNING,
                f"D435i 在 {res[0]}x{res[1]} 不支持请求帧率 {want_fps:g}，"
                f"回退到 {chosen_fps}（该分辨率可用 {fps_set}）",
            )
        )

    fmts = {c[3] for c in pool if c[2] == chosen_fps}
    fmt = "bgr8" if "bgr8" in fmts else "rgb8"
    if fmt != "bgr8":
        notes.append(
            (
                logging.WARNING,
                f"D435i 在 {res[0]}x{res[1]}@{chosen_fps} 不支持 bgr8，"
                f"回退到 rgb8（驱动内翻通道为 BGR）",
            )
        )

    return (res[0], res[1], chosen_fps, fmt), notes


class RealSenseCamera:
    def __init__(
        self,
        sn: str = "",
        width: int = 960,
        height: int = 720,
        offset_x: int = 0,
        offset_y: int = 152,
        binning: int = 1,
        exposure_us: float = 3000.0,
        gain: float = 16.0,
        bayer_mode: int = 0,
        frame_rate: float = 200.0,
        trigger_enable: bool = False,
        trigger_source: str = "software",
        wb_mode: str = "continuous",
        wb_r: float = 1.0,
        wb_g: float = 1.0,
        wb_b: float = 1.0,
        # ---- D435i ISP 参数（防高光/炫光；hikrobot 驱动没有这些键）----
        # 注意：RealSense 彩色传感器的 Exposure 单位是 100µs（UVC 约定），
        #       不是本变量名里的 µs。exposure_us=150 实际是 15ms。
        auto_exposure: bool = False,
        brightness: float = 0.0,          # -64..64，负值压暗
        contrast: float = 50.0,           # 0..100，低值压缩高光
        gamma: float = 300.0,             # 100..500，低值压暗中间调/高光
        saturation: float = 64.0,         # 0..100，略降可减少彩色溢出
        sharpness: float = 50.0,          # 0..100，低值减少亮边光晕
        backlight_compensation: float = 0.0,
        power_line_frequency: float = 1.0,  # 1=50Hz（国内），2=60Hz，0=off
        white_balance: float = 4600.0,    # 色温 K；wb_mode=off 时下发
        frames_queue_size: float = 1.0,   # 越小延迟越低，避免积压旧帧
        auto_exposure_priority: float = 0.0,
    ):
        self.device_sn = str(sn or "").strip()
        self.usb_type = "?"  # 连接后从 SDK 回填（如 "2.1"/"3.2"），供 camera_node 日志展示
        # 构造后立即可读（camera_node 在 open 之前就要 width/height 建共享段）
        self.width = int(width)
        self.height = int(height)
        # D435i 无硬件 ROI：恒为 0，但保留属性满足 camera_node 契约。
        # 请求的偏移若不为 0，首次开流时告警一次（内参绑定关系在此不成立）。
        self._requested_offset = (int(offset_x), int(offset_y))
        self.offset_x = 0
        self.offset_y = 0
        self.binning = max(1, int(binning))  # D435i 无 binning，保留兼容键
        self.exposure_us = float(exposure_us)
        self.gain = float(gain)
        self.bayer_mode = int(bayer_mode) % 4  # 兼容键：直接取 bgr8，无需 Bayer 转换
        self.frame_rate = float(frame_rate)
        self.trigger_enable = bool(trigger_enable)
        self.trigger_source = str(trigger_source).strip().lower()
        self.wb_mode = str(wb_mode).strip().lower()
        self.wb_r = float(wb_r)
        self.wb_g = float(wb_g)
        self.wb_b = float(wb_b)
        self.auto_exposure = bool(auto_exposure)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma = float(gamma)
        self.saturation = float(saturation)
        self.sharpness = float(sharpness)
        self.backlight_compensation = float(backlight_compensation)
        self.power_line_frequency = float(power_line_frequency)
        self.white_balance = float(white_balance)
        self.frames_queue_size = float(frames_queue_size)
        self.auto_exposure_priority = float(auto_exposure_priority)
        # camera_node 用它把实际请求的 ISP 参数打进 ROS 日志（驱动的 INFO 日志默认不显示）。
        self.isp_settings = {
            "auto_exposure": self.auto_exposure,
            "exposure_us": self.exposure_us,
            "gain": self.gain,
            "brightness": self.brightness,
            "contrast": self.contrast,
            "gamma": self.gamma,
            "saturation": self.saturation,
            "sharpness": self.sharpness,
            "backlight_compensation": self.backlight_compensation,
            "power_line_frequency": self.power_line_frequency,
            "wb_mode": self.wb_mode,
            "white_balance": self.white_balance,
            "frames_queue_size": self.frames_queue_size,
            "auto_exposure_priority": self.auto_exposure_priority,
        }

        # ---- 运行时状态 ----
        self._rs = None                     # pyrealsense2 模块（懒加载）
        self._pipeline = None               # rs.pipeline；close 后置 None 以便重建
        self._color_sensor = None           # 当前 pipeline 的 RGB sensor（读能力/下参数）
        self._color_fmt: Optional[str] = None
        self._connected = False
        self._stream_thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._lock = threading.Lock()
        self._latest: Optional[Tuple[np.ndarray, float]] = None
        self._drop_count = 0                # 连续取帧异常计数（用于节流告警）

        self._frame_rate_min: Optional[float] = None
        self._frame_rate_max: Optional[float] = None
        self._warned_trigger = False
        self._warned_roi = False

    # ------------------------------------------------------------ 设备/profile
    def _select_device(self, rs):
        """按 SN 选设备：配置了 SN 就精确匹配，空 SN 取第一台。"""
        try:
            devices = rs.context().query_devices()
        except Exception as exc:
            logger.error("枚举 RealSense 设备失败: %s", exc)
            return None
        if len(devices) == 0:
            logger.warning("未发现 RealSense 设备（USB 是否插好 / 权限是否足够）")
            return None

        want = self.device_sn
        for dev in devices:
            try:
                serial = dev.get_info(rs.camera_info.serial_number)
            except Exception:
                serial = ""
            try:
                name = dev.get_info(rs.camera_info.name)
                usb = dev.get_info(rs.camera_info.usb_type_descriptor)
            except Exception:
                name, usb = "(unknown)", "?"
            if want and serial != want:
                logger.info("SN 不匹配: 配置=%s 实际=%s, 继续", want, serial or "?")
                continue
            if serial:
                self.device_sn = serial  # 空 SN 自动选择时回填真实序列号
            self.usb_type = usb or "?"
            logger.info("已选择 RealSense 相机 SN=%s model=%s usb=%s", serial or "?", name, usb)
            return dev

        logger.error("未找到匹配 SN=%s 的 RealSense 设备（发现 %d 台）", want, len(devices))
        return None

    @staticmethod
    def _list_color_profiles(rs, dev) -> List[Tuple[int, int, int, str]]:
        """枚举所有传感器上的彩色视频 profile，返回去重的 (w, h, fps, fmt)。"""
        result = []
        for sensor in dev.query_sensors():
            try:
                profiles = sensor.get_stream_profiles()
            except Exception:
                continue
            for prof in profiles:
                try:
                    if prof.stream_type() != rs.stream.color:
                        continue
                    video = prof.as_video_stream_profile()
                    fmt = str(prof.format()).rsplit(".", 1)[-1]
                    if fmt not in _FORMAT_PREFERENCE:
                        continue
                    result.append(
                        (int(video.width()), int(video.height()), int(prof.fps()), fmt)
                    )
                except Exception:
                    continue
        return sorted(set(result))

    def _find_color_sensor(self, profile):
        """从 pipeline profile 里找到 RGB sensor（用于读写曝光/增益/白平衡）。"""
        rs = self._rs
        try:
            dev = profile.get_device()
            for sensor in dev.query_sensors():
                for prof in sensor.get_stream_profiles():
                    try:
                        if prof.stream_type() == rs.stream.color:
                            return sensor
                    except Exception:
                        continue
        except Exception as exc:
            logger.warning("定位 RGB sensor 失败: %s", exc)
        return None

    # ------------------------------------------------------------- 参数下发
    def _set_option(self, option, value, label: str) -> bool:
        """设置 sensor 选项；越界先 WARN 再钳制，失败只告警不抛。"""
        sensor, rs = self._color_sensor, self._rs
        if sensor is None or rs is None:
            return False
        try:
            rng = sensor.get_option_range(option)
            clamped = max(float(rng.min), min(float(rng.max), float(value)))
            if clamped != float(value):
                logger.warning(
                    "%s 请求值 %s 超出相机范围 [%s, %s]，回退到 %s",
                    label, value, rng.min, rng.max, clamped,
                )
            sensor.set_option(option, clamped)
            return True
        except Exception as exc:
            logger.warning("设置 %s=%s 失败: %s", label, value, exc)
            return False

    def _apply_parameters(self) -> None:
        """下发曝光/增益/白平衡与防炫光 ISP 参数；相机不支持的项只告警（尽力而为）。

        防炫光的关键顺序：
          ① 关自动曝光（否则相机会按暗背景拉长曝光，灯条直接爆掉）
          ② 先短曝光、再补增益（曝光决定光晕/拖影，增益只放大噪声）
          ③ 压对比度/亮度、降 gamma、降锐化，把高光从 255 压回可用范围
          ④ 固定白平衡，避免红/蓝灯条把 AWB 带偏
        """
        sensor, rs = self._color_sensor, self._rs
        if sensor is None or rs is None:
            logger.warning("未找到 RGB sensor，跳过 ISP 参数设置")
            return
        try:
            if self.auto_exposure:
                self._set_option(rs.option.enable_auto_exposure, 1, "自动曝光开关")
            else:
                self._set_option(rs.option.enable_auto_exposure, 0, "自动曝光开关")
                # 注意单位：D435i 彩色 Exposure 是 100µs（UVC 约定）。
                self._set_option(rs.option.exposure, self.exposure_us, "曝光(100us)")
                self._set_option(rs.option.gain, self.gain, "增益(RealSense 单位)")
            self._set_option(
                rs.option.auto_exposure_priority, self.auto_exposure_priority,
                "自动曝光优先级",
            )
            self._set_option(rs.option.brightness, self.brightness, "亮度")
            self._set_option(rs.option.contrast, self.contrast, "对比度")
            self._set_option(rs.option.gamma, self.gamma, "Gamma")
            self._set_option(rs.option.saturation, self.saturation, "饱和度")
            self._set_option(rs.option.sharpness, self.sharpness, "锐化")
            self._set_option(
                rs.option.backlight_compensation, self.backlight_compensation,
                "背光补偿",
            )
            self._set_option(
                rs.option.power_line_frequency, self.power_line_frequency,
                "工频(1=50Hz/2=60Hz)",
            )
            self._set_option(
                rs.option.frames_queue_size, self.frames_queue_size, "帧队列深度",
            )

            # 白平衡：D435i 只支持"自动/关闭 + 色温"，不支持按 RGB 增益手调。
            if self.wb_mode in ("continuous", "once"):
                self._set_option(rs.option.enable_auto_white_balance, 1, "自动白平衡开关")
            else:
                self._set_option(rs.option.enable_auto_white_balance, 0, "自动白平衡开关")
                self._set_option(rs.option.white_balance, self.white_balance, "白平衡色温")
                logger.info(
                    "D435i 不支持 RGB 增益白平衡（wb_r/g/b 被忽略）；"
                    "已关闭 AWB，色温 %.0fK",
                    self.white_balance,
                )
        except Exception:
            logger.exception("下发 D435i 参数时出错（部分参数可能未生效）")

    # ------------------------------------------------------------- 取流线程
    def start_streaming(self) -> bool:
        """幂等启动：已在跑→True；否则选设备/profile、开流、下发参数、起取流线程。

        任何异常都吞掉并返回 False（camera_node 的重试路径依赖这一点）。
        """
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return True

        rs = _load_rs()
        if rs is None:
            return False
        self._rs = rs

        try:
            # 上次的 pipeline 可能半死；先彻底停掉（close 已置 None 的跳过）
            self._stop_pipeline()

            dev = self._select_device(rs)
            if dev is None:
                return False

            candidates = self._list_color_profiles(rs, dev)
            choice, notes = _pick_color_profile(
                candidates, self.width, self.height, self.frame_rate
            )
            for level, message in notes:
                logger.log(level, "%s", message)
            if choice is None:
                return False
            width, height, fps, fmt = choice

            if self.trigger_enable and not self._warned_trigger:
                self._warned_trigger = True
                logger.warning(
                    "D435i 不支持硬件/软件触发，忽略 trigger_enable=%s trigger_source=%s",
                    self.trigger_enable, self.trigger_source,
                )
            if not self._warned_roi:
                self._warned_roi = True
                ox, oy = self._requested_offset
                if (ox, oy) != (0, 0):
                    logger.warning(
                        "D435i 无硬件 ROI，忽略配置的 offset(%d, %d)，实际 offset(0, 0)；"
                        "原内参的 cx/cy 与本路径无关，必须重新标定",
                        ox, oy,
                    )
                else:
                    logger.info("D435i 无硬件 ROI 裁剪，offset 固定 (0, 0)")

            config = rs.config()
            config.enable_stream(rs.stream.color, width, height, getattr(rs.format, fmt), fps)
            pipeline = rs.pipeline()
            profile = pipeline.start(config)

            # 回读实际 profile：即使选型正确也以相机为准，防止静默偏差
            video = profile.get_stream(rs.stream.color).as_video_stream_profile()
            actual = (int(video.width()), int(video.height()), int(video.fps()))
            if actual != (width, height, fps):
                logger.warning(
                    "D435i 实际输出 %dx%d@%d 与请求 %dx%d@%d 不同，"
                    "以实际值为准（分辨率变 = 主点变，必须重新标定）",
                    actual[0], actual[1], actual[2], width, height, fps,
                )
            self.width, self.height, self.frame_rate = actual[0], actual[1], float(actual[2])
            self._color_fmt = fmt

            # 记录该分辨率下相机支持的帧率范围（get_capabilities 用）
            rates = sorted({c[2] for c in candidates if (c[0], c[1]) == (actual[0], actual[1])})
            self._frame_rate_min = float(rates[0]) if rates else None
            self._frame_rate_max = float(rates[-1]) if rates else None

            self._pipeline = pipeline
            self._color_sensor = self._find_color_sensor(profile)
            self._apply_parameters()

            self._stop_event = threading.Event()
            self._stream_thread = threading.Thread(
                target=self._stream_loop, name="realsense-stream", daemon=True
            )
            self._stream_thread.start()
            self._connected = True
            logger.info(
                "RealSense 取流已启动 SN=%s %dx%d@%d fmt=%s",
                self.device_sn or "auto", self.width, self.height, self.frame_rate, fmt,
            )
            return True
        except Exception as exc:
            logger.exception("启动 D435i 取流异常: %s", exc)
            self._stop_pipeline()
            self._connected = False
            return False

    def _stream_loop(self) -> None:
        """后台取流：wait_for_frames → 转私有 BGR 拷贝 → 更新 latest。"""
        rs = self._rs
        pipeline = self._pipeline
        stop_event = self._stop_event   # 本地持有：close() 之后 self._stop_event 会被置 None
        if pipeline is None or rs is None or stop_event is None:
            return
        while not stop_event.is_set():
            try:
                frames = pipeline.wait_for_frames(timeout_ms=1000)
            except Exception as exc:
                if stop_event.is_set():
                    break
                self._drop_count += 1
                # 首帧常因曝光从自动切手动而晚到 ~1s：首次超时只记 debug，
                # 之后每 5 次告警一条，避免每次启动都刷 WARNING。
                if self._drop_count == 1:
                    logger.debug("D435i 首帧尚未到达（预热中）: %s", exc)
                elif self._drop_count % 5 == 0:
                    logger.warning("D435i 取帧失败 %d 次: %s", self._drop_count, exc)
                time.sleep(0.01)
                continue

            color = frames.get_color_frame()
            if not color:
                continue

            try:
                raw = np.asanyarray(color.get_data())
                if self._color_fmt == "rgb8":
                    frame = raw[:, :, ::-1].copy()     # RGB→BGR，copy 后不再依赖 SDK 缓冲
                else:
                    frame = raw.copy()                 # bgr8：直接私有拷贝
            except Exception as exc:
                self._drop_count += 1
                if self._drop_count % 200 == 1:
                    logger.warning("D435i 帧转换失败 %d 次: %s", self._drop_count, exc)
                continue

            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                continue
            self._drop_count = 0

            # 时间戳必须每帧不同（camera_node 用 == 去重）；极端情况下也强制单调递增
            timestamp = time.time()
            with self._lock:
                if self._latest is not None and timestamp <= self._latest[1]:
                    timestamp = self._latest[1] + 1e-6
                self._latest = (frame, timestamp)

    # ------------------------------------------------------------ 读取/清理
    def get_latest(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        with self._lock:
            if self._latest is None:
                return None, None
            return self._latest

    def get_capabilities(self) -> dict:
        """返回相机能力（9 个键，永不抛异常；读不到就回退本地配置值）。"""
        caps = {
            "exposure_min_us": None,
            "exposure_max_us": None,
            "exposure_us": self.exposure_us,
            "gain_min_db": 0.0,
            "gain_max_db": 128.0,
            "gain_db": self.gain,
            "frame_rate_min": self._frame_rate_min,
            "frame_rate_max": self._frame_rate_max,
            "frame_rate": self.frame_rate,
        }
        try:
            sensor, rs = self._color_sensor, self._rs
            if sensor is None or rs is None:
                return caps
            exposure = sensor.get_option_range(rs.option.exposure)
            caps["exposure_min_us"] = float(exposure.min)
            caps["exposure_max_us"] = float(exposure.max)
            caps["exposure_us"] = float(sensor.get_option(rs.option.exposure))
            gain = sensor.get_option_range(rs.option.gain)
            caps["gain_min_db"] = float(gain.min)
            caps["gain_max_db"] = float(gain.max)
            caps["gain_db"] = float(sensor.get_option(rs.option.gain))
        except Exception as exc:
            logger.debug("读取 D435i 能力失败，使用回退值: %s", exc)
        return caps

    def is_connected(self) -> bool:
        return self._connected

    def _stop_pipeline(self) -> None:
        """停 pipeline 并置 None；幂等、吞异常。"""
        pipeline = self._pipeline
        self._pipeline = None
        self._color_sensor = None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    def close(self) -> None:
        """幂等清理：置停止位→join 取流线程→停 pipeline→清 latest。可重复调用。"""
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception:
                pass
        if self._stream_thread is not None:
            try:
                self._stream_thread.join(timeout=2.0)
            except Exception:
                pass
            self._stream_thread = None
        self._stop_event = None
        try:
            self._stop_pipeline()
        except Exception:
            pass
        self._connected = False
        with self._lock:
            self._latest = None
