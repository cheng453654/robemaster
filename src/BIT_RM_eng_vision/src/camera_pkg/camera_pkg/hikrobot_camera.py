"""
海康 (Hikrobot / MVS) 相机驱动 —— 与大恒 DahengCamera 公开接口对齐。

camera_node.py 只通过以下成员访问相机：
  __init__(sn, width, height, ...)        全部关键字参数
  .width / .height                        构造后、open 前即可读（int）
  .device_sn / .trigger_enable / .trigger_source
  start_streaming() -> bool               幂等；内部完成 SDK加载→枚举→选设备→开流→起线程
  get_latest()    -> (frame|None, ts|None) frame 为 HxWx3 uint8 BGR ndarray
  get_capabilities() -> dict              9 个键（读不到就回退本地配置）
  close()         -> None                 幂等、吞异常

与 DahengCamera 的差别：
  · 换像素格式转换思路 —— 不再用 bayer_mode 猜 cv2 常量，而是 open 后读一次
    PixelFormat 节点确定源格式，Bayer/Mono/RGB 按源格式统一转成 BGR。
  · 取帧不解析 SDK 的 MV_FRAME_OUT_INFO_EX 帧结构内部字段：该结构体在各 SDK
    版本间布局会变（实测 yq 头文件与它自己的 .so 就版本不一致），因此用
    MV_CC_GetOneFrameTimeout 把图像拷进自分配 buffer，帧信息参数只当"够大的
    空缓冲"丢弃；宽/高/像素格式全部从节点读取（这几类节点结构跨版本稳定）。
  · 大恒的 bayer_mode / wb_* 配置键仍接受（config 兼容），只是转换不再依赖 bayer_mode。
"""

from __future__ import annotations

import ctypes as C
import logging
import threading
import time
from typing import Optional, Tuple

import numpy as np

from camera_pkg import hikrobot_mvs as mv

logger = logging.getLogger("HikrobotCamera")

# 触发源: camera.yaml 里的写法规格 -> 海康 GenICam 节点取值
TRIGGER_SOURCE_MAP = {
    "software": "Software",
    "line0": "Line0",
    "line1": "Line1",
    "line2": "Line2",
    "line3": "Line3",
}

# 白平衡自动模式: 与 config 的 wb_mode 对应
WB_AUTO_MODE = {
    "off": 0,          # Off
    "once": 1,         # Once
    "continuous": 2,   # Continuous
}

# 8bit Bayer: 相机(GenICam)像素名 -> OpenCV Bayer 常量名。
# 对应关系 = GenICam 名把 R/B 互换（RG→BG, GR→GB, GB→GR, BG→RG），
# 与 Basler/GenICam↔OpenCV 对照表一致，也与大恒驱动 BAYER_MODES 的经验表相符。
_BAYER8_CV = {
    mv.PixelType_Gvsp_BayerRG8: "COLOR_BayerBG2BGR",
    mv.PixelType_Gvsp_BayerGR8: "COLOR_BayerGB2BGR",
    mv.PixelType_Gvsp_BayerGB8: "COLOR_BayerGR2BGR",
    mv.PixelType_Gvsp_BayerBG8: "COLOR_BayerRG2BGR",
}


def _ret_name(code: int) -> str:
    names = {
        mv.MV_OK: "MV_OK",
        mv.MV_E_HANDLE: "MV_E_HANDLE",
        mv.MV_E_SUPPORT: "MV_E_SUPPORT",
        mv.MV_E_BUFOVER: "MV_E_BUFOVER",
        mv.MV_E_CALLORDER: "MV_E_CALLORDER",
        mv.MV_E_PARAMETER: "MV_E_PARAMETER",
        mv.MV_E_NODATA: "MV_E_NODATA",
        mv.MV_E_ABNORMAL_IMAGE: "MV_E_ABNORMAL_IMAGE",
        mv.MV_EXCEPTION_DEV_DISCONNECT: "MV_EXCEPTION_DEV_DISCONNECT",
    }
    return names.get(int(code), hex(int(code)))


class HikrobotCamera:
    def __init__(
        self,
        sn: str,
        width: int = 960,
        height: int = 720,
        # ★ROI 裁剪原点（sensor 上那块 width×height 窗口的左上角）。
        #   必须显式下发：相机内部会掉电保存上次的偏移，不写死就"别人一改、
        #   画面平移、cx/cy 静默失效"。内参(camera_info.yaml)的有效性完全绑定在这个值上。
        offset_x: int = 0,
        offset_y: int = 152,
        binning: int = 1,
        exposure_us: float = 10000.0,
        gain: float = 19.0,
        bayer_mode: int = 0,
        frame_rate: float = 60.0,
        trigger_enable: bool = False,
        trigger_source: str = "software",
        wb_mode: str = "once",
        wb_r: float = 1.0,
        wb_g: float = 1.0,
        wb_b: float = 1.0,
    ):
        self.device_sn = str(sn).strip()
        # 构造后立即可读（camera_node 在 open 之前就要 width/height 建共享段）
        self.width = int(width)
        self.height = int(height)
        self.offset_x = max(0, int(offset_x))
        self.offset_y = max(0, int(offset_y))
        self.binning = max(1, int(binning))
        self.exposure_us = float(exposure_us)
        self.gain = float(gain)
        # 以下按键与 Daheng 对齐以便 config 复用；实际 Bayer 转换由 SDK 按像素格式自动做
        self.bayer_mode = int(bayer_mode) % 4
        self.frame_rate = float(frame_rate)
        self.trigger_enable = bool(trigger_enable)
        self.trigger_source = str(trigger_source).strip().lower()
        self.wb_mode = str(wb_mode).strip().lower()
        self.wb_r = float(wb_r)
        self.wb_g = float(wb_g)
        self.wb_b = float(wb_b)

        # ---- 运行时状态 ----
        self._handle_value: Optional[int] = None   # 设备句柄(裸指针值)，None=未打开
        self._grabbing = False
        self._connected = False
        self._stream_thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._lock = threading.Lock()
        self._latest: Optional[Tuple[np.ndarray, float]] = None
        self._drop_count = 0  # 连续转换失败帧计数(用于节流告警)

        # 取流参数（open 后从节点读取，见 _read_pixel_format）
        self._pixel_kind: Optional[str] = None   # 'mono8'/'bayer8'/'rgb8'/'bgr8'/None(不支持)
        self._pixel_bpp: Optional[int] = None    # 单像素字节数
        self._bayer_cv: Optional[str] = None     # 该 bayer8 相位对应的 cv2 常量名(如'COLOR_BayerGR2BGR')
        self._grab_buf: Optional[np.ndarray] = None
        # GetOneFrameTimeout 的帧信息参数：各 SDK 版本布局不一致，不解析，
        # 传一个足够大的空缓冲让 SDK 往里写即可（_grab_frame 里用）。
        self._frame_info_dump = (C.c_ubyte * 2048)()
        self._unsupported_logged = False

    # ------------------------------------------------------------------ 工具
    def _raw_handle(self) -> Optional[C.c_void_p]:
        if self._handle_value is None:
            return None
        return C.c_void_p(self._handle_value)

    def _get_string(self, lib, handle, key: str) -> str:
        info = mv.MVCC_STRINGVALUE()
        if lib.MV_CC_GetStringValue(handle, key.encode("ascii"), C.byref(info)) != mv.MV_OK:
            return ""
        return info.chCurValue.split(b"\0", 1)[0].decode("utf-8", "replace").strip()

    def _float_range(self, key: str) -> Optional[Tuple[float, float, float]]:
        """读 (min, max, cur)；失败返回 None。"""
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return None
        value = mv.MVCC_FLOATVALUE()
        if lib.MV_CC_GetFloatValue(handle, key.encode("ascii"), C.byref(value)) != mv.MV_OK:
            return None
        return (float(value.fMin), float(value.fMax), float(value.fCurValue))

    def _int_value(self, key: str) -> Optional[int]:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return None
        value = mv.MVCC_INTVALUE()
        if lib.MV_CC_GetIntValue(handle, key.encode("ascii"), C.byref(value)) != mv.MV_OK:
            return None
        return int(value.nCurValue)

    def _set_float(self, key: str, value: float) -> bool:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return False
        return lib.MV_CC_SetFloatValue(handle, key.encode("ascii"), float(value)) == mv.MV_OK

    def _set_float_clamped(self, key: str, value: float) -> bool:
        """先读硬件 range 再 clamp（读不到就直接设），避免设越界被相机拒绝。"""
        rng = self._float_range(key)
        if rng is not None:
            lo, hi, _ = rng
            value = max(lo, min(hi, float(value)))
        return self._set_float(key, value)

    def _set_int(self, key: str, value: int) -> bool:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return False
        return lib.MV_CC_SetIntValue(handle, key.encode("ascii"), int(value)) == mv.MV_OK

    def _set_enum(self, key: str, value: int) -> bool:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return False
        return lib.MV_CC_SetEnumValue(handle, key.encode("ascii"), int(value)) == mv.MV_OK

    def _set_enum_str(self, key: str, value: str) -> bool:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return False
        return (
            lib.MV_CC_SetEnumValueByString(handle, key.encode("ascii"), value.encode("ascii"))
            == mv.MV_OK
        )

    def _set_bool(self, key: str, value: bool) -> bool:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return False
        return lib.MV_CC_SetBoolValue(handle, key.encode("ascii"), bool(value)) == mv.MV_OK

    # -------------------------------------------------------------- 打开流程
    def _connect(self) -> bool:
        """加载 SDK + 枚举 + 打开一台匹配设备；成功则持有句柄。"""
        try:
            lib = mv.load_mvs()
        except mv.HikSDKNotFoundError as exc:
            logger.error("%s", exc)
            self._connected = False
            return False

        self._handle_value = self._scan_and_open(lib)
        if self._handle_value is None:
            self._connected = False
            return False
        self._connected = True
        logger.info("海康 SDK 版本: 0x%08X", lib.MV_CC_GetSDKVersion())
        return True

    def _scan_and_open(self, lib) -> Optional[int]:
        """枚举并挑出要用的设备：配置了 SN 就按 SN 匹配，空 SN 自动取第一台。"""
        dev_list = mv.MV_CC_DEVICE_INFO_LIST()
        ret = lib.MV_CC_EnumDevices(
            mv.MV_GIGE_DEVICE | mv.MV_USB_DEVICE, C.byref(dev_list)
        )
        if ret != mv.MV_OK:
            logger.error("枚举海康设备失败 ret=%s", _ret_name(ret))
            return None
        count = int(dev_list.nDeviceNum)
        logger.info("发现 %d 台海康相机", count)
        if count == 0:
            return None

        want = self.device_sn
        for i in range(count):
            dev_ptr = dev_list.pDeviceInfo[i]
            if not dev_ptr:
                continue
            handle_value = self._open_candidate(lib, dev_ptr, want)
            if handle_value is not None:
                return handle_value
        return None

    def _open_candidate(self, lib, dev_ptr, want: str) -> Optional[int]:
        """对一台设备: 建句柄→独占打开→读 SN；匹配(或未配SN)则留下，否则关掉找下一台。"""
        handle = C.c_void_p()
        if lib.MV_CC_CreateHandle(C.byref(handle), dev_ptr) != mv.MV_OK:
            logger.warning("CreateHandle 失败")
            return None
        if lib.MV_CC_OpenDevice(handle, mv.MV_ACCESS_EXCLUSIVE, 0) != mv.MV_OK:
            logger.warning("OpenDevice 失败（可能被其它程序占用）")
            lib.MV_CC_DestroyHandle(handle)
            return None

        serial = self._get_string(lib, handle, "DeviceSerialNumber")
        model = self._get_string(lib, handle, "DeviceModelName") or "(unknown)"
        if want and serial != want:
            logger.info("SN 不匹配: 配置=%s 实际=%s, 继续", want, serial or "?")
            lib.MV_CC_CloseDevice(handle)
            lib.MV_CC_DestroyHandle(handle)
            return None
        if serial:
            self.device_sn = serial  # 空 SN 自动选择时回填真实序列号
        logger.info("已打开海康相机 SN=%s model=%s", serial or "(unknown)", model)
        return handle.value

    # ------------------------------------------------------------- 参数下发
    def _apply_parameters(self) -> None:
        """按 config 下发参数；相机不支持的特性直接忽略（尽力而为）。"""
        try:
            if self._raw_handle() is None:
                return
            # 手动模式：关自动曝光/自动增益
            self._set_enum("ExposureAuto", 0)
            self._set_enum("GainAuto", 0)
            self._set_float_clamped("ExposureTime", self.exposure_us)
            self._set_float_clamped("Gain", self.gain)

            # binning（相机可能不支持，忽略即可）
            self._set_int("BinningHorizontal", self.binning)
            self._set_int("BinningVertical", self.binning)

            # 分辨率：设后回读实际值覆盖自身（相机可能 clamp 到合法值）
            self._set_int("Width", self.width)
            self._set_int("Height", self.height)
            actual_w = self._int_value("Width")
            actual_h = self._int_value("Height")
            if actual_w:
                self.width = int(actual_w)
            if actual_h:
                self.height = int(actual_h)

            # ★ROI 裁剪原点：必须在 Width/Height 之后设 —— 改尺寸会让相机重新
            #   clamp 偏移(OffsetX 上限 = WidthMax - Width)，反序会被覆盖掉。
            #   不写死的话，相机自己掉电保存的偏移就是唯一真相：它一变，画面平移，
            #   camera_info.yaml 里的 cx/cy 就静默失效(PnP 稳定输出错位姿且不报错)。
            wanted_ox, wanted_oy = self.offset_x, self.offset_y
            self._set_int("OffsetX", wanted_ox)
            self._set_int("OffsetY", wanted_oy)
            actual_ox = self._int_value("OffsetX")
            actual_oy = self._int_value("OffsetY")
            if actual_ox is not None:
                self.offset_x = int(actual_ox)
            if actual_oy is not None:
                self.offset_y = int(actual_oy)
            # 裁剪原点决定主点在画面里的位置，是内参有效性的前提，务必留痕
            if (self.offset_x, self.offset_y) != (wanted_ox, wanted_oy):
                logger.warning(
                    "ROI 偏移未生效: 期望 (%d, %d)，实际 (%d, %d) — "
                    "内参 cx/cy 与此偏移绑定，实际值不同则必须重新标定",
                    wanted_ox, wanted_oy, self.offset_x, self.offset_y,
                )
            else:
                logger.info(
                    "ROI 裁剪: %dx%d @ offset(%d, %d) — 内参 cx/cy 与该偏移绑定，"
                    "改动后必须重新标定",
                    self.width, self.height, self.offset_x, self.offset_y,
                )

            # 触发
            self._set_enum("TriggerMode", 1 if self.trigger_enable else 0)
            if self.trigger_enable:
                src = TRIGGER_SOURCE_MAP.get(self.trigger_source, "Software")
                if not self._set_enum_str("TriggerSource", src):
                    logger.warning("设置 TriggerSource=%s 失败", src)
            else:
                # 连续模式: 开帧率控制并设置目标帧率
                self._set_bool("AcquisitionFrameRateEnable", True)
                self._set_float("AcquisitionFrameRate", self.frame_rate)

            # 白平衡
            auto = WB_AUTO_MODE.get(self.wb_mode, 1)
            self._set_enum("BalanceWhiteAuto", auto)
            if self.wb_mode == "off":
                # 手动白平衡：逐通道设 BalanceRatio
                for selector, value in (
                    ("Red", self.wb_r),
                    ("Green", self.wb_g),
                    ("Blue", self.wb_b),
                ):
                    if self._set_enum_str("BalanceRatioSelector", selector):
                        self._set_float("BalanceRatio", value)
        except Exception:
            logger.exception("下发海康相机参数时出错（部分参数可能未生效）")

    # ------------------------------------------------------------- 取流线程
    def start_streaming(self) -> bool:
        """幂等启动：已在跑→True；否则连接设备、下发参数、开流、起抓帧线程。"""
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return True
        try:
            if not self._connected or self._handle_value is None:
                if not self._connect():
                    return False
            handle = self._raw_handle()
            lib = mv.get_loaded()
            if handle is None or lib is None:
                return False

            self._apply_parameters()
            if lib.MV_CC_StartGrabbing(handle) != mv.MV_OK:
                logger.error("StartGrabbing 失败")
                self._teardown_device()
                self._connected = False
                return False
            self._grabbing = True
            # 加大内部缓冲，减少处理慢时的丢帧（尽力而为）
            lib.MV_CC_SetImageNodeNum(handle, 3)
            self._read_pixel_format()

            self._stop_event = threading.Event()
            self._stream_thread = threading.Thread(
                target=self._stream_loop, name="hikrobot-stream", daemon=True
            )
            self._stream_thread.start()
            return True
        except Exception as exc:
            logger.exception("启动海康取流异常: %s", exc)
            self._teardown_device()
            self._connected = False
            return False

    # -------------------------------------------------------- 像素格式判定
    def _read_pixel_format(self) -> None:
        """open 后读一次 PixelFormat 节点，确定取帧字节数与转 BGR 路径。"""
        self._pixel_kind = None
        self._pixel_bpp = None
        self._bayer_cv = None
        self._unsupported_logged = False
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return
        enum = mv.MVCC_ENUMVALUE()
        if lib.MV_CC_GetEnumValue(handle, b"PixelFormat", C.byref(enum)) != mv.MV_OK:
            logger.error("读取 PixelFormat 节点失败，无法取流")
            return
        pixel = int(enum.nCurValue)
        if pixel == mv.PixelType_Gvsp_Mono8:
            self._pixel_kind, self._pixel_bpp = "mono8", 1
        elif pixel in mv.BAYER8:
            self._pixel_kind, self._pixel_bpp = "bayer8", 1
            # 只存 cv2 常量名；真正 import cv2 放到第一次转换帧时(运行时才有 cv2)
            self._bayer_cv = _BAYER8_CV[pixel]
        elif pixel == mv.PixelType_Gvsp_RGB8_Packed:
            self._pixel_kind, self._pixel_bpp = "rgb8", 3
        elif pixel == mv.PixelType_Gvsp_BGR8_Packed:
            self._pixel_kind, self._pixel_bpp = "bgr8", 3
        else:
            logger.error(
                "相机当前像素格式 0x%08X 不在驱动支持范围(8bit Mono/Bayer/RGB8/BGR8)，"
                "帧将被丢弃。可在相机配置里改回 BayerGB8/Mono8 等 8bit 格式",
                pixel,
            )
            return
        logger.info(
            "取流像素格式 kind=%s pixel=0x%08X, 分辨率 %dx%d",
            self._pixel_kind, pixel, self.width, self.height,
        )

    # ------------------------------------------------------------- 取流线程
    def _stream_loop(self) -> None:
        handle, lib = self._raw_handle(), mv.get_loaded()
        if handle is None or lib is None:
            return
        while not self._stop_event.is_set():
            if self.trigger_enable and self.trigger_source == "software":
                # 软触发：每帧发一次触发命令
                lib.MV_CC_SetCommandValue(handle, b"TriggerSoftware")

            raw = self._grab_frame(lib, handle)
            if raw is None:
                # 无数据/超时/断线：小睡再试，绝不退出循环（退出由 stop_event 控制）
                time.sleep(0.005)
                continue
            frame = self._raw_to_bgr(raw)
            if frame is None:
                self._drop_count += 1
                if self._drop_count % 200 == 1:
                    logger.warning("Bayer→BGR 转换失败 %d 次", self._drop_count)
                continue
            self._drop_count = 0
            with self._lock:
                self._latest = (frame, time.time())

    def _grab_frame(self, lib, handle):
        """等一帧并拷进自分配 buffer。不解析 SDK 帧结构 —— 帧信息参数只当垃圾桶。

        返回 shape=(h,w)（8bit 单通道）或 (h,w,3)；超时/错误返回 None。
        """
        bpp = self._pixel_bpp
        if not bpp:
            # 未识别像素格式：丢帧，只提示一次避免刷屏
            if not self._unsupported_logged:
                logger.error("像素格式未识别，取流被跳过（见上方 PixelFormat 报错）")
                self._unsupported_logged = True
            time.sleep(0.01)
            return None
        size = self.width * self.height * bpp
        if size <= 0:
            return None
        if self._grab_buf is None or self._grab_buf.nbytes != size:
            self._grab_buf = np.empty(size, dtype=np.uint8)
        ret = lib.MV_CC_GetOneFrameTimeout(
            handle,
            C.c_void_p(self._grab_buf.ctypes.data),
            int(size),
            C.c_void_p(C.addressof(self._frame_info_dump)),
            1000,
        )
        if ret != mv.MV_OK:
            return None
        if bpp == 3:
            return self._grab_buf.reshape((self.height, self.width, 3))
        return self._grab_buf.reshape((self.height, self.width))

    # ------------------------------------------------------------ 帧→BGR
    def _raw_to_bgr(self, raw: np.ndarray) -> Optional[np.ndarray]:
        """把抓到的原始帧转成 HxWx3 uint8 BGR ndarray（新数组，可放心持有）。"""
        kind = self._pixel_kind
        if kind == "bgr8":
            return np.ascontiguousarray(raw)
        if kind == "rgb8":
            return np.ascontiguousarray(raw[:, :, ::-1])  # RGB→BGR
        if kind == "mono8":
            return np.repeat(raw[:, :, None], 3, axis=2)
        if kind == "bayer8":
            # cv2 只在真正转换时 import（驱动 import 路径不应强依赖 opencv）
            code_name = self._bayer_cv
            if not code_name:
                return None
            try:
                import cv2
            except Exception:
                logger.exception("Bayer 转换需要 opencv，但 import cv2 失败")
                return None
            return cv2.cvtColor(raw, getattr(cv2, code_name))
        return None

    # ------------------------------------------------------------ 读取/清理
    def get_latest(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        with self._lock:
            if self._latest is None:
                return None, None
            return self._latest

    def get_capabilities(self) -> dict:
        """返回相机能力（min/max/cur）。读不到就回退本地配置值，节点日志能正常打印。"""
        exp = self._float_range("ExposureTime")
        gain = self._float_range("Gain")
        fps = self._float_range("AcquisitionFrameRate")
        return {
            "exposure_min_us": exp[0] if exp else None,
            "exposure_max_us": exp[1] if exp else None,
            "exposure_us": exp[2] if exp else self.exposure_us,
            "gain_min_db": gain[0] if gain else 0.0,
            "gain_max_db": gain[1] if gain else 24.0,
            "gain_db": gain[2] if gain else self.gain,
            "frame_rate_min": fps[0] if fps else None,
            "frame_rate_max": fps[1] if fps else None,
            "frame_rate": fps[2] if fps else self.frame_rate,
        }

    def is_connected(self) -> bool:
        return self._connected

    def _teardown_device(self) -> None:
        """停流→关设备→销毁句柄；幂等、吞异常。"""
        handle = self._raw_handle()
        lib = mv.get_loaded()
        if handle is None or lib is None:
            self._handle_value = None
            self._grabbing = False
            return
        if self._grabbing:
            try:
                lib.MV_CC_StopGrabbing(handle)
            except Exception:
                pass
            self._grabbing = False
        try:
            lib.MV_CC_CloseDevice(handle)
        except Exception:
            pass
        try:
            lib.MV_CC_DestroyHandle(handle)
        except Exception:
            pass
        self._handle_value = None

    def close(self) -> None:
        """幂等清理：置停止位→join 抓帧线程→关设备。可重复调用、不抛异常。"""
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
            self._teardown_device()
        except Exception:
            pass
        self._connected = False
        with self._lock:
            self._latest = None
