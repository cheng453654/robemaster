"""
海康 (Hikrobot / MVS) SDK 最小 ctypes 绑定。

只绑定 camera_pkg 真正用到的 SDK 子集；结构体字段照抄 MVS 头文件
(MvCameraControl.h / CameraParams.h / PixelType.h)。

设计目标：
  · import 本模块永不失败 —— 不在这里加载任何 .so；
  · 真机动态库在首次 open 时才懒加载 (load_mvs())，找不到库抛 HikSDKNotFoundError；
  · 刻意不解析 MV_CC_DEVICE_INFO 的内部联合体 —— 枚举出的设备指针只当"不透明句柄"
    传给 MV_CC_CreateHandle，靠"开一句柄→读序列号"来选设备，省掉一大片结构体转抄；
  · 提供 verify_struct_sizes()：对照头文件里每个结构体的已知字节数做 sizeof 断言，
    没有相机也能抓出结构体转抄错误（见 test/test_hikrobot_camera.py）。

调用约定：Linux 下头文件把 __stdcall 定义为空，全部是普通 C ABI (cdecl)，
ctypes 用默认 CDLL 即可，绝不能用 WINFUNCTYPE。
"""

import ctypes as C
import glob
import os

MV_OK = 0x00000000
# 常见错误码（MvErrorDefine.h），仅用于日志定位
MV_E_HANDLE = 0x80000000
MV_E_SUPPORT = 0x80000001
MV_E_BUFOVER = 0x80000002
MV_E_CALLORDER = 0x80000003
MV_E_PARAMETER = 0x80000004
MV_E_NODATA = 0x80000007
MV_E_ABNORMAL_IMAGE = 0x8000000B
MV_EXCEPTION_DEV_DISCONNECT = 0x00008001

# ---- 设备传输层类型（EnumDevices 第一参，按位或）----
MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000004

# 访问模式：独占（打开失败往往是别的程序已占用）
MV_ACCESS_EXCLUSIVE = 1

# 像素格式（PixelType.h）。帧转换时目标统一用 BGR8/RGB8，源格式取每帧 stFrameInfo.enPixelType
PixelType_Gvsp_Mono8 = 0x01080001
PixelType_Gvsp_BayerGR8 = 0x01080008
PixelType_Gvsp_BayerRG8 = 0x01080009
PixelType_Gvsp_BayerGB8 = 0x0108000A
PixelType_Gvsp_BayerBG8 = 0x0108000B
PixelType_Gvsp_RGB8_Packed = 0x02180014
PixelType_Gvsp_BGR8_Packed = 0x02180015

# 已经是三通道 BGR/RGB 的格式：拿到即用，无需再转换
PACKED_BGR8 = (PixelType_Gvsp_BGR8_Packed,)
PACKED_RGB8 = (PixelType_Gvsp_RGB8_Packed,)
# 8bit Bayer：4 种相位 → SDK 按 enPixelType 自动转
BAYER8 = (
    PixelType_Gvsp_BayerGR8,
    PixelType_Gvsp_BayerRG8,
    PixelType_Gvsp_BayerGB8,
    PixelType_Gvsp_BayerBG8,
)


class HikSDKNotFoundError(RuntimeError):
    """找不到 libMvCameraControl.so 时抛出。"""


# ---------------------------------------------------------------------------
# 参数读取用的"值+范围"结构体（CameraParams.h）
# ---------------------------------------------------------------------------
class MVCC_INTVALUE(C.Structure):
    _fields_ = [
        ("nCurValue", C.c_uint),
        ("nMax", C.c_uint),
        ("nMin", C.c_uint),
        ("nInc", C.c_uint),
        ("nReserved", C.c_uint * 4),
    ]


class MVCC_ENUMVALUE(C.Structure):
    _fields_ = [
        ("nCurValue", C.c_uint),
        ("nSupportedNum", C.c_uint),
        ("nSupportValue", C.c_uint * 64),
        ("nReserved", C.c_uint * 4),
    ]


class MVCC_FLOATVALUE(C.Structure):
    _fields_ = [
        ("fCurValue", C.c_float),
        ("fMax", C.c_float),
        ("fMin", C.c_float),
        ("nReserved", C.c_uint * 4),
    ]


class MVCC_STRINGVALUE(C.Structure):
    _fields_ = [
        ("chCurValue", C.c_char * 256),
        ("nMaxLength", C.c_longlong),
        ("nReserved", C.c_uint * 2),
    ]


# ---------------------------------------------------------------------------
# 设备列表：只需 nDeviceNum + 一堆"指针"。设备信息本体由 SDK 管理，
# 我们不展开其结构，只把 pDeviceInfo[i] 当 c_void_p 用。
# ---------------------------------------------------------------------------
MV_MAX_DEVICE_NUM = 256


class MV_CC_DEVICE_INFO_LIST(C.Structure):
    _fields_ = [
        ("nDeviceNum", C.c_uint),
        ("pDeviceInfo", C.c_void_p * MV_MAX_DEVICE_NUM),
    ]


# ---------------------------------------------------------------------------
# 取帧相关（MvCameraControl.h）
# ---------------------------------------------------------------------------
class MV_FRAME_OUT_INFO_EX(C.Structure):
    _fields_ = [
        ("nWidth", C.c_ushort),            # 图像宽
        ("nHeight", C.c_ushort),           # 图像高
        ("enPixelType", C.c_int),          # 像素格式（enum 在 Linux 下是 4 字节有符号）
        ("nFrameNum", C.c_uint),           # 帧号
        ("nDevTimeStampHigh", C.c_uint),   # 设备时间戳高 32 位
        ("nDevTimeStampLow", C.c_uint),    # 设备时间戳低 32 位
        ("nReserved0", C.c_uint),
        ("nHostTimeStamp", C.c_longlong),  # 主机侧时间戳(ns)
        ("nFrameLen", C.c_uint),           # 帧数据长度(字节)
        ("nSecondCount", C.c_uint),
        ("nCycleCount", C.c_uint),
        ("nCycleOffset", C.c_uint),
        ("fGain", C.c_float),
        ("fExposureTime", C.c_float),
        ("nAverageBrightness", C.c_uint),
        ("nRed", C.c_uint),
        ("nGreen", C.c_uint),
        ("nBlue", C.c_uint),
        ("nFrameCounter", C.c_uint),
        ("nTriggerIndex", C.c_uint),
        ("nInput", C.c_uint),
        ("nOutput", C.c_uint),
        ("nOffsetX", C.c_ushort),
        ("nOffsetY", C.c_ushort),
        ("nChunkWidth", C.c_ushort),
        ("nChunkHeight", C.c_ushort),
        ("nLostPacket", C.c_uint),
        ("nUnparsedChunkNum", C.c_uint),
        # union { MV_CHUNK_DATA_CONTENT* pUnparsedChunkContent; int64_t nAligning; }
        ("UnparsedChunkList", C.c_longlong),
        ("nReserved", C.c_uint * 36),
    ]


class MV_FRAME_OUT(C.Structure):
    _fields_ = [
        ("pBufAddr", C.POINTER(C.c_ubyte)),      # 图像数据指针
        ("stFrameInfo", MV_FRAME_OUT_INFO_EX),   # 帧信息
        ("nRes", C.c_uint * 16),
    ]


class MV_CC_PIXEL_CONVERT_PARAM(C.Structure):
    _fields_ = [
        ("nWidth", C.c_ushort),
        ("nHeight", C.c_ushort),
        ("enSrcPixelType", C.c_int),             # 源格式
        ("pSrcData", C.c_void_p),                # 输入数据指针
        ("nSrcDataLen", C.c_uint),               # 输入数据长度
        ("enDstPixelType", C.c_int),             # 目标格式
        ("pDstBuffer", C.c_void_p),              # 输出 buffer 指针(调用方分配)
        ("nDstLen", C.c_uint),                   # [OUT] 转换后实际长度
        ("nDstBufferSize", C.c_uint),            # 输出 buffer 容量
        ("nRes", C.c_uint * 4),
    ]


# 结构体在 64 位平台下的已知字节数（对照头文件 sizeof，用于无硬件自检）
STRUCT_EXPECTED_SIZES = {
    "MVCC_INTVALUE": 32,
    "MVCC_ENUMVALUE": 280,
    "MVCC_FLOATVALUE": 28,
    "MVCC_STRINGVALUE": 272,
    "MV_FRAME_OUT_INFO_EX": 256,
    "MV_FRAME_OUT": 328,
    "MV_CC_PIXEL_CONVERT_PARAM": 56,
}


def verify_struct_sizes():
    """断言结构体 sizeof 与头文件一致，发现转抄错误立刻抛错。"""
    for name, expected in STRUCT_EXPECTED_SIZES.items():
        cls = globals()[name]
        actual = C.sizeof(cls)
        if actual != expected:
            raise AssertionError(
                f"{name} 结构体大小不符: ctypes={actual}B, 头文件应={expected}B"
            )


# ---------------------------------------------------------------------------
# SDK 懒加载：进程内只加载一次
# ---------------------------------------------------------------------------
_cached_lib = None


def _candidate_lib_paths():
    """返回按优先级排列的候选主库路径。

    - MVS_LIB_DIR：直接指向含 libMvCameraControl.so 的目录（测试/备用 SDK 常用）；
    - MVS_SDK_BASE：SDK 安装根目录，兼容 lib/64（官方）与 lib/amd64（部分拷贝）；
    - /opt/MVS/lib/64：官方标准安装目录（默认兜底）。
    """
    paths = []

    lib_dir = os.environ.get("MVS_LIB_DIR")
    if lib_dir:
        paths.append(os.path.join(lib_dir, "libMvCameraControl.so"))

    env_base = os.environ.get("MVS_SDK_BASE")
    if env_base:
        for rel in ("lib", "lib/64", "lib/amd64"):
            paths.append(os.path.join(env_base, rel, "libMvCameraControl.so"))

    paths.append("/opt/MVS/lib/64/libMvCameraControl.so")
    return paths


def _find_lib():
    for path in _candidate_lib_paths():
        if os.path.isfile(path):
            return path
    return None


def load_mvs():
    """
    加载 libMvCameraControl.so 并绑定函数；进程内只做一次。

    传输层(libMvUsb3vTL.so 等)与格式转换库(libFormatConversion.so)是 SDK 运行时
    按名字 dlopen 的，不直接链接。因此在加载主库前先把同目录其余 .so 用绝对路径、
    RTLD_GLOBAL 预加载进来，让 SDK 内部的按名查找能命中 —— 这样无需改 LD_LIBRARY_PATH。
    """
    global _cached_lib
    if _cached_lib is not None:
        return _cached_lib

    path = _find_lib()
    if path is None:
        raise HikSDKNotFoundError(
            "未找到 libMvCameraControl.so（已查找 "
            + "、".join(_candidate_lib_paths())
            + "）。请安装海康 MVS SDK（默认装到 /opt/MVS），"
            "或 export MVS_SDK_BASE=/opt/MVS / MVS_LIB_DIR=<含 .so 的目录>"
        )

    flags = os.RTLD_NOW | os.RTLD_GLOBAL
    lib_dir = os.path.dirname(path)
    main_name = os.path.basename(path)
    for sibling in sorted(glob.glob(os.path.join(lib_dir, "libMv*.so"))):
        if os.path.basename(sibling) == main_name:
            continue
        try:
            C.CDLL(sibling, mode=flags)
        except Exception:
            # 个别附属库(如渲染库)加载失败不影响取流主流程，忽略
            pass

    lib = C.CDLL(path, mode=flags)
    _bind(lib)
    _cached_lib = lib
    return lib


def get_loaded():
    """返回已加载的 SDK（未加载时返回 None，避免 close 等路径反触发加载）。"""
    return _cached_lib


def _bind(lib):
    """给每个要用的函数声明 argtypes/restype，防止参数类型被 ctypes 猜错。"""
    lib.MV_CC_GetSDKVersion.restype = C.c_uint

    signatures = {
        "MV_CC_EnumDevices": [C.c_uint, C.POINTER(MV_CC_DEVICE_INFO_LIST)],
        "MV_CC_CreateHandle": [C.POINTER(C.c_void_p), C.c_void_p],
        "MV_CC_DestroyHandle": [C.c_void_p],
        "MV_CC_OpenDevice": [C.c_void_p, C.c_uint, C.c_ushort],
        "MV_CC_CloseDevice": [C.c_void_p],
        "MV_CC_StartGrabbing": [C.c_void_p],
        "MV_CC_StopGrabbing": [C.c_void_p],
        "MV_CC_SetImageNodeNum": [C.c_void_p, C.c_uint],
        "MV_CC_GetImageBuffer": [C.c_void_p, C.POINTER(MV_FRAME_OUT), C.c_uint],
        "MV_CC_FreeImageBuffer": [C.c_void_p, C.POINTER(MV_FRAME_OUT)],
        # 取帧方式B：拷进调用方 buffer。帧信息参数这里按 void* 处理：
        # 实参传一个"足够大的空缓冲"，我们不解析其内部字段（各 SDK 版本布局不一致）。
        "MV_CC_GetOneFrameTimeout": [
            C.c_void_p, C.c_void_p, C.c_uint, C.c_void_p, C.c_uint,
        ],
        "MV_CC_ConvertPixelType": [C.c_void_p, C.POINTER(MV_CC_PIXEL_CONVERT_PARAM)],
        "MV_CC_SetCommandValue": [C.c_void_p, C.c_char_p],
        "MV_CC_GetStringValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_STRINGVALUE)],
        "MV_CC_GetFloatValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_FLOATVALUE)],
        "MV_CC_SetFloatValue": [C.c_void_p, C.c_char_p, C.c_float],
        "MV_CC_GetIntValue": [C.c_void_p, C.c_char_p, C.POINTER(MVCC_INTVALUE)],
        "MV_CC_SetIntValue": [C.c_void_p, C.c_char_p, C.c_uint],
        "MV_CC_SetEnumValue": [C.c_void_p, C.c_char_p, C.c_uint],
        "MV_CC_SetEnumValueByString": [C.c_void_p, C.c_char_p, C.c_char_p],
        "MV_CC_SetBoolValue": [C.c_void_p, C.c_char_p, C.c_bool],
    }
    for name, argtypes in signatures.items():
        fn = getattr(lib, name, None)
        if fn is None:
            raise HikSDKNotFoundError(f"SDK 缺少函数 {name}，可能版本过旧")
        fn.restype = C.c_int
        fn.argtypes = argtypes
