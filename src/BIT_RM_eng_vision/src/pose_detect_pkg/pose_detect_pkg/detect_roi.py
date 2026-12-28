"""
OpenVINO 关键点检测推理。
============================================================
本文件 = 项目里唯一"懂 YOLO"的地方。整个模型相关的知识都在这里。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
一、YOLO 是什么
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
YOLO = You Only Look Once。一类"单阶段(one-stage)"目标检测器。

检测器分两大流派：
  · 两阶段(如 Faster R-CNN)：先找"可能有东西的区域"，再逐个分类
      → 准，但慢（一次推理要跑两遍网络）
  · 单阶段(如 YOLO / SSD)：一次前向，直接把所有目标的框和类别都吐出来
      → 快，适合实时

本项目 200fps 的实时位姿解算，只能用单阶段 —— 这就是选 YOLO 的根本原因。

版本演进（了解即可，接口大同小异）：
  v1(2016) → v3(多尺度) → v5(工程化) → v8(anchor-free，去掉锚框)
  → v11(本项目用的代际)
关键分水岭是 **v8 转向 anchor-free**：不再预设一堆"锚框"去匹配，
而是每个网格点直接回归框。这直接决定了输出张量的含义（见下文四）。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
二、YOLO-Pose：本项目的模型不是普通 YOLO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  普通 YOLO     输出: [x1,y1,x2,y2, score, class_id]          —— 只有框
  YOLO-Pose     输出: [x1,y1,x2,y2, score, class_id, 关键点...] —— 框 + 骨架点

本项目要解算位姿，光有框不够（框只有 4 个角，且会随遮挡变化），
必须知道装甲板/柱体的**具体特征点在哪**。所以用 YOLO-Pose。

做关键点的另一条路是"两阶段"：先用 YOLO 检框，再在框里跑热力图模型
（如 HRNet / LiteHRNet）出关键点。项目模型仓里 `yolo/v10.12 + litehr`
就是这条路。单阶段的 YOLO-Pose 更省时间，但精度通常略逊。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
三、模型来源与格式
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  来源: 香港科技大学开源，YOLO-Pose v11.02
  格式: OpenVINO IR (FP16)，即 best.xml(网络结构) + best.bin(权重)
  路径: src/assets/models/openvino_best/

★ 为什么用 OpenVINO 而不是直接跑 PyTorch？
  训练(PyTorch)和部署(推理)是两件事。部署框架专门为"跑得快"优化：
    · 算子融合、常量折叠、INT8/FP16 量化
    · 针对 Intel CPU/GPU/NPU 的指令级优化
    · 去掉训练才需要的部分（反向传播、优化器）
  类比：训练像"设计图纸"，部署像"拿去工厂量产"——用的工具不一样。

★ FP16 是什么：半精度浮点（16 位），比 FP32 省一半内存、快一截，
  代价是数值精度略降。检测任务一般感觉不到差别。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
四、本模型完整的输入输出契约（读懂这四条，本文件就通了）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  输入:  (1, 3, 640, 640)  float32，RGB，归一化到 0~1，CHW 布局
  输出:  (1, N, 42)        float32
         N = 候选目标数（由模型 NMS 决定，每帧不同）
         42 = 6 + 12×3

  每个目标那 42 个字段的布局：
    [0..3]  x1, y1, x2, y2   框的左上/右下角（已是原图像素坐标！）
    [4]     score            置信度 0~1
    [5]     class_id         类别  0=pillar  1=exchange
    [6..41] 12 个关键点 ×(x, y, score)

★ 关于"为什么第 4 列是 score、第 5 列是 class_id"，见 detect_all_poses_and_bboxes 的讲解 ——
  这里藏着一个部署时的关键决策：NMS 放在模型里还是放在外面。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
五、懒加载单例设计
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
模型为懒加载单例：configure() 或首次推理时才读盘编译，
因此仅 import 本模块（如单元测试、recorder 画图）不要求模型文件存在。

★ 实现手段：模块顶层**没有任何一行读模型**，全部塞进 _ensure_initialized()。
  配合"Python 模块只执行一次"的机制（见 detect_node.py 里 import 的讲解），
  就成了进程内全局唯一的一份模型实例。

模型路径由 config/detect.yaml 的 model_path 给出；相对路径相对于
assets 包 share 目录解析（如 models/openvino_best/best.xml）。
"""

# ---------------------------------------------------------------------------
# 导入区
# ---------------------------------------------------------------------------
import os  # 路径拼接/判断：os.path.isabs 判绝对路径、os.path.join 拼路径

import cv2  # OpenCV：这里用它的图像几何操作 resize / cvtColor / 通道转置
import numpy as np  # 数值数组：承载输入张量、输出张量、关键点数组
from ament_index_python.packages import get_package_share_directory  # 按包名查已安装包的 share 目录
from openvino import Core  # OpenVINO 运行时入口：读模型、编译、建推理请求


def _resolve_model_path(model_path):
    """相对路径 → 绝对路径。绝对路径原样返回。"""
    if os.path.isabs(model_path):
        return model_path
    # ★ 为什么相对的是 "assets" 包而不是 "pose_detect_pkg"？
    #   模型文件有几十 MB，放进 assets 这个"资源包"里，让代码包保持轻量。
    #   这是 ROS 里常见的做法：代码一个包，模型/视频/标定图另一个包。
    return os.path.join(get_package_share_directory("assets"), model_path)


# ---------------------------------------------------------------------------
# 类别表：模型能认出的东西
# ---------------------------------------------------------------------------
# 数字 ↔ 名字的映射。模型吐的是数字(0/1)，人要读的是名字("pillar"/"exchange")。
# ★ 这个映射必须和**训练时**的类别顺序完全一致 —— 训练时"0 是 pillar"，
#   这里就必须也是 0→pillar。搞反了模型会把 exchange 叫成 pillar，
#   而且不会报任何错，纯粹"结果不对"。
CLASS_NAMES = {0: "pillar", 1: "exchange"}

# ---------------------------------------------------------------------------
# 关键点表：12 个点的语义
# ---------------------------------------------------------------------------
# ★ 顺序同样是"训练时定死的合同"。模型输出的第 6/7/8 个数字是 0 号关键点的
#   x/y/score，第 9/10/11 个是 1 号关键点……所以这张表的顺序必须和训练标注一致。
#
# 这 12 个点分属两类目标（见下面的 CLASS_KEYPOINT_INDICES），不是每个目标都用全部 12 个：
#   pillar  用前 5 个：4 个角 + 1 个环
#   exchange 用后 7 个：灯条端点 + 外壳点
# 模型仍然为**每个**目标输出全部 12 个点（多出来的那些是训练时学到的"无意义输出"），
# 由下面按类别筛掉。
KEYPOINT_NAMES = (
    "TL",        # 0  左上角
    "TR",        # 1  右上角
    "BL",        # 2  左下角
    "BR",        # 3  右下角
    "ring",      # 4  环心（柱体顶面的圆环中心）
    "light_BR",  # 5  灯条右下
    "light_TR",  # 6  灯条右上
    "shell_R",   # 7  外壳右侧
    "shell_M",   # 8  外壳中点
    "shell_L",   # 9  外壳左侧
    "light_TL",  # 10 灯条左上
    "light_BL",  # 11 灯条左下
)
# 每类目标该用哪几个关键点：
#   range(0,5) = 0,1,2,3,4  → 柱体用「四角 + 环心」
#   range(5,12) = 5..11     → 交换站用「灯条 4 点 + 外壳 3 点」
# 【语法】range(a,b) 是"左闭右开"：含 a 不含 b。所以 range(0,5) 是 5 个数。
#   这是 Python 的普遍约定（切片 [a:b] 同理），记住"含头不含尾"。
CLASS_KEYPOINT_INDICES = {
    0: range(0, 5),
    1: range(5, 12),
}

# ---------------------------------------------------------------------------
# 张量维度常量
# ---------------------------------------------------------------------------
# 模型输入尺寸，加载后从模型读取；读取失败退回该默认值
# ★ 640×640 是 YOLO 系列的经典输入尺寸。为什么是这个数：
#   · 必须是 32 的倍数（网络要下采样 5 次，2^5=32）
#   · 越大越能看清小目标，但算力按面积增长（640→1280 是 4 倍算力）
#   · 640 是速度/精度的一个常用平衡点
# ⚠️ 注意：这里只是"默认值"。真正的尺寸在 _ensure_initialized() 里
#   从模型的 partial_shape 读出来覆盖它 —— 模型说什么就是什么。
DEFAULT_INPUT_W, DEFAULT_INPUT_H = 640, 640
# 每个目标输出行里，框相关字段的个数：[x1, y1, x2, y2, score, class_id] = 6 个
DETECTION_FIELD_COUNT = 6
# 每个关键点用 3 个数表示：[x, y, score]（score = 这个点的可见性置信度，越接近 1 越可信）
KEYPOINT_FIELD_COUNT = 3

# ---------------------------------------------------------------------------
# 模块级全局状态：懒加载单例的载体
# ---------------------------------------------------------------------------
# ★ 这些下划线开头的模块变量就是"单例"本体。整个进程里只有一份
#   （因为 Python 模块只执行一次，详见 detect_node.py 的 import 讲解）。
#   为什么不做成类？因为推理本来就是全局独占的资源（一块模型、一个设备），
#   用模块变量比"传一个对象到处跑"更简单直接。
_core = None            # OpenVINO Core 对象：管理设备、读模型
_infer_request = None   # 推理请求对象：真正执行 infer() 的那个
_model_path = None      # 实际加载的模型路径（解析成绝对路径后的）
_device = None          # 推理设备："CPU" / "GPU" / "AUTO"
INPUT_W, INPUT_H = DEFAULT_INPUT_W, DEFAULT_INPUT_H  # 实际输入尺寸（加载模型后覆盖）


def configure(model_path, device):
    """加载指定模型与推理设备；返回实际使用的模型路径。

    ★ 这是"懒加载"的入口之一。调用它就等于说"现在开始用模型了"——
      此刻会真的读盘、编译模型（可能耗时几百毫秒到几秒）。
    """
    global _core, _infer_request, _model_path, _device
    # 【语法】global 声明：告诉 Python"下面赋值的这几个名字是**模块级**变量，
    #   不是局部变量"。不加 global 的话，赋值就只是在函数里新建了局部变量，
    #   模块级的那些还是 None —— 外面根本看不到，而且不会报错，非常隐蔽。
    _model_path = _resolve_model_path(model_path)
    _device = device
    _core = None            # 先清空，强制 _ensure_initialized 重新编译
    _infer_request = None   #   （否则它看到 _infer_request 不是 None 就直接返回了）
    _ensure_initialized()   # 真正干活的地方
    return _model_path


def current_model_path():
    """返回当前实际加载的模型路径（给日志用）。"""
    return _model_path


def _ensure_initialized():
    """懒加载的守门人：没加载过就加载，加载过就直接返回。

    ★ 这个"先检查、再干活"的结构叫**幂等初始化**：调用多少次效果都一样。
      好处是调用方不用关心"现在到底加载了没有"—— configure() 调它、
      每次推理也调它，谁先来谁负责加载，后来的白跑一趟（几乎零成本）。
    """
    global _core, _infer_request, INPUT_W, INPUT_H
    if _infer_request is not None:
        return  # 已经加载过了 → 直接返回（这就是"单例"的体现）

    if _model_path is None:
        # 从没调过 configure()，不知道用哪个模型 → 报错提示怎么修
        # ★ 这是"fail fast"：与其用默认路径瞎猜，不如立刻报错说清怎么办
        raise RuntimeError(
            "检测模型未配置；请先调用 configure(model_path, device)"
        )
    if not os.path.isfile(_model_path):
        # 路径配了但文件不在 → 给出**可操作**的报错（告诉用户去哪找模型）
        # ★ 报错信息里写清"怎么办"（下面三行），比单纯说 FileNotFoundError 有用得多。
        #   这是工程代码和示例代码的重要区别。
        raise FileNotFoundError(
            f"检测模型不存在: {_model_path}\n"
            f"请按 README 准备 OpenVINO IR 模型（best.xml + best.bin），"
            f"并在 config/detect.yaml 的 model_path 中配置"
        )

    # ---- 以下是真正的加载流程（OpenVINO 的四步走）----
    _core = Core()                          # ① 创建运行时：枚举可用设备
    model = _core.read_model(_model_path)   # ② 读 IR：解析 .xml 结构 + 加载 .bin 权重
    #    └ 注意 read_model 只读进内存，还没针对设备做优化

    # ---- ③ 从模型里问出输入尺寸（不硬编码 640）----
    try:
        shape = model.input(0).partial_shape  # 第 0 个输入的形状（"partial"=可能含动态维度）
        # 【语法】shape[2] / shape[3] 的索引顺序来自 NCHW 布局：
        #   0=batch  1=通道  2=高  3=宽
        #   ★ 别搞反：是 (batch, 通道, 高, 宽)，不是 (batch, 高, 宽, 通道)。
        #     OpenVINO/ONNX/PyTorch 都是 NCHW；而 OpenCV/numpy 图像是 HWC。
        #     本文件 preprocess 里那次 transpose(2,0,1) 就是在做 HWC→CHW 的转换。
        if shape.rank.is_static and len(shape) == 4:
            # is_static = 这个维度有没有写死。若模型支持动态输入，这里会返回 False
            h = shape[2].get_length() if shape[2].is_static else None
            w = shape[3].get_length() if shape[3].is_static else None
            if h and w:
                INPUT_H, INPUT_W = int(h), int(w)
    except Exception:
        # ★ 读形状失败不该让整个程序崩 —— 退回默认 640×640 继续跑。
        #   这是"尽力而为"的取舍：拿不到精确值就用合理的默认值，
        #   而不是让用户因为一个非关键信息就起不来。
        INPUT_W, INPUT_H = DEFAULT_INPUT_W, DEFAULT_INPUT_H

    # ---- ④ 编译 + 建推理请求 ----
    compiled_model = _core.compile_model(model, _device)
    #    └ compile_model 才是"把模型翻译成这台机器能跑的代码"：
    #      算子融合、内存规划、按 CPU/GPU 指令集优化。耗时主要在这一步。
    # ★ 为什么用 compile_model 而不是更老的 load_network？
    #   编译一次、可以 create 多个 infer_request 并行跑。多线程流水线（Phase 4 L3）会用到这个。
    _infer_request = compiled_model.create_infer_request()
    #    └ infer_request = "一次推理的上下文"，真正调 infer() 的对象。
    #      它持有输入/输出张量的内存，所以复用它（而不是每次新建）能省内存分配。


def preprocess(image: np.ndarray):
    """把任意尺寸的图变成模型的输入张量（letterbox 预处理）。

    ★ 这一步叫 **letterbox**（信箱式填充）—— 名字来自老电视放电影时的黑边。

    为什么不能直接 cv2.resize 到 640×640？
      直接拉伸会**改变长宽比**。960×720 硬拉成 640×640，图像被横向压扁：
        圆形的轮胎 → 椭圆  正方形的装甲板 → 长方形
      模型是在"不变形"的图上训练的，见到变形的图，精度必然掉。
      ★ 更糟的是：变形量取决于原图尺寸，等于给模型喂了一个它没见过的分布。

    letterbox 的做法：**等比缩放**到能放进 640×640 的最大尺寸，剩下的用灰色填满。
        960×720  →  缩放 0.667  →  640×480  →  填成 640×640（上下各 80 像素灰边）
      形状保住了，代价是输入里有约 25% 是无效的灰边。

    返回 (blob, scale, pad)：
      blob  = 可以直接喂给模型的张量
      scale = 缩放倍数   ┐ 这两个是"逆变换"的钥匙——
      pad   = 填充偏移   ┘ 模型输出的坐标必须用它们还原回原图（见 scale_*_back）
    """
    _ensure_initialized()  # 懒加载守门人：万一还没加载，这里兜底

    height, width = image.shape[:2]
    # 【语法】frame.shape 是 (高, 宽, 通道)，所以 [0] 是高、[1] 是宽。
    #   ★ shape[:2] 是切片，取前两个 = (高, 宽)。
    #   ⚠️ 顺序陷阱：写惯了 (x,y) 的人很容易把 shape[0] 当宽度 —— 报错难查。
    #     这里变量名直接叫 height/width，就是为了让这个顺序一目了然。
    #   （detect_node.py 里 frame.image.shape[1]/[0] 就是"宽/高"，可以对照看）

    # ---- 第 1 步：算缩放倍数（取较小的那个，保证长边也能塞进去）----
    scale = min(INPUT_W / width, INPUT_H / height)
    # ★ min 是关键：两个方向算出的倍数取小的。
    #   960×720 → min(640/960, 640/720) = min(0.667, 0.889) = 0.667
    #   若取大的(0.889)，宽会变成 853 > 640，装不下。
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))

    # ---- 第 2 步：算填充偏移（居中填充，所以两边各分一半）----
    pad_x = int(round((INPUT_W - resized_width) / 2))
    pad_y = int(round((INPUT_H - resized_height) / 2))
    # ★ 这两个值同时是"填充了多少"和"内容从哪开始" —— 逆变换时要减掉它们。

    resized = cv2.resize(image, (resized_width, resized_height))
    # 【语法】cv2.resize 的尺寸参数是 (宽, 高) —— 又和 numpy 的 (高,宽) 相反！
    #   ★ 这是 OpenCV 最常见的坑之一。记住：**OpenCV 的尺寸一律 (width, height)**，
    #     因为它沿用 C 时代的习惯；而 numpy 数组的形状是 (height, width)。
    #     本行传的 resized_width, resized_height 顺序是对的。

    # ---- 第 3 步：建画布，填成 640×640 ----
    canvas = np.full((INPUT_H, INPUT_W, 3), 114, dtype=np.uint8)
    # 【语法】np.full(形状, 填充值, dtype) 建一个指定形状、全部填同一个值的数组。
    # ★ 为什么填 114 而不是 0（纯黑）？
    #   114 = 灰度中点 (0.447×255)，这是 YOLO 官方实现的惯例
    #   （源于 ImageNet 的均值归一化，YOLOv5 沿用后成为事实标准）。
    #   用灰色而不是黑色，是因为中性灰对模型来说"信息量最低、最不像任何目标"，
    #   而纯黑边缘可能被误认成物体的暗部轮廓。**训练时用什么填，推理时就得用什么填。**
    canvas[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
    # 【语法】这是 numpy 的**切片赋值**：左边框出矩形区域，右边整个数组塞进去。
    #   两个维度都用 [起点 : 起点+长度] 的形式（切片右开，所以终点是 起点+长度）。

    # ---- 第 4 步：BGR → RGB ----
    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    # ★ 为什么必须转：**OpenCV 读图/存图的通道顺序是 BGR，而模型训练用的是 RGB。**
    #   （历史原因：早期相机/显卡的字节序）
    #   不转的话模型的"红色"通道收到的是蓝色 → 颜色全乱 → 精度崩。
    #   ⚠️ 这一处和 camera_node 那边是配套的：那边写进共享内存的 encoding 是 "bgr8"，
    #     所以这里必须转。如果哪天共享内存改存 RGB，这里也要跟着改。

    # ---- 第 5 步：HWC → CHW + 归一化 ----
    blob = blob.transpose(2, 0, 1).astype(np.float32) / 255.0
    # 【语法】transpose(2,0,1) 是"重排维度顺序"：原来的维度是 (H, W, C)，
    #   索引 0=H, 1=W, 2=C。写成 (2,0,1) 就变成 (C, H, W)。
    # ★ 为什么模型要 CHW 而不是 HWC？
    #   因为卷积核在 C 维度上做全通道求和，CHW 布局让同一通道的像素在内存里连续，
    #   CPU 缓存命中率高得多。这是训练框架定下的约定，部署时必须照做。
    # 【语法】/ 255.0 把 0~255 的整数像素缩放到 0~1 的浮点。
    # ★ 归一化的目的：让输入数值集中在 0~1，梯度/激活值的尺度才好控制。
    #   ⚠️ 用什么归一化必须和训练时一致（有的模型用 ImageNet 均值方差而非简单 /255），
    #      不一致会导致精度下降且不报错。
    return blob[np.newaxis], scale, (pad_x, pad_y)
    # 【语法】blob[np.newaxis] 在最前面插一个长度为 1 的新维度：
    #   (3, 640, 640) → (1, 3, 640, 640)
    # ★ 这个 1 是 **batch 维度**：模型一次能处理多张图，这里固定送 1 张。
    #   等价写法还有 blob[None] 或 np.expand_dims(blob, 0)。


def scale_bbox_back(bbox, scale, pad):
    """把 [x1,y1,x2,y2] 从"640×640 输入坐标系"还原到"原图像素坐标系"。

    ★ 这就是 preprocess 的**逆运算**，两步反着做：
        正向: 先乘 scale 缩小  → 再在 (pad_x, pad_y) 处贴上去
        逆向: 先减 (pad_x, pad_y) → 再除以 scale 放大回来

    ⚠️ 顺序不能反：必须先减 pad 再除 scale。
      若先除 scale，等于把"填充偏移"也一起放大了，坐标会整体偏移。
      （可以代入数字验证：原图 x=0 → 缩放后 0 → 加 pad_x=160 → 模型看到 160。
        逆变换 160 必须先减 160 得 0，再除 scale 还是 0 ✓
        若先除：160/0.667 = 240，再减 160 = 80 ✗ 差了 80 像素）
    """
    bbox = bbox.astype(np.float32).copy()
    # 【语法】.astype(np.float32) 转成浮点（后面要做除法，整数除法会丢精度）。
    # 【语法】.copy() 复制一份 —— ★ 必须复制，不能直接改原数组！
    #   传进来的 bbox 是 raw_detection 的**视图(slice)**，直接改会污染原始输出张量。
    #   （numpy 的切片是视图不是拷贝，这是最常见的踩坑点之一）
    bbox[[0, 2]] = (bbox[[0, 2]] - pad[0]) / scale
    # 【语法】bbox[[0,2]] 是**花式索引(fancy indexing)**：用一个列表一次选中第 0 和第 2 个元素。
    #   ★ 和切片 bbox[0:2] 的区别：切片选的是连续的 0、1；花式索引选的是指定的 0、2。
    #   这一行同时处理 x1 和 x2（两个 x 坐标），下一行同时处理 y1 和 y2。
    #   比写两遍 bbox[0]=...; bbox[2]=... 更紧凑。
    bbox[[1, 3]] = (bbox[[1, 3]] - pad[1]) / scale
    return bbox


def scale_pose_back(pose, scale, pad):
    """把关键点数组从输入坐标系还原到原图坐标系。

    和 scale_bbox_back 是同一个道理，只是形状不同：
      bbox 是 1 维 (4,)，关键点是 2 维 (12, 3) —— 12 个点，每点 (x, y, score)

    ⚠️ 注意这里**只处理第 0 列和第 1 列**（x 和 y），第 2 列的 score 不参与坐标变换
      —— score 是置信度不是坐标，缩放它会破坏它的含义。
    """
    pose = pose.astype(np.float32).copy()
    pose[:, 0] = (pose[:, 0] - pad[0]) / scale
    # 【语法】pose[:, 0] 里的逗号是"两个维度的索引"：逗号前是行、逗号后是列。
    #   [:, 0] = "所有行的第 0 列"（即 12 个点的 x）。冒号单独出现表示"这一维全要"。
    pose[:, 1] = (pose[:, 1] - pad[1]) / scale
    return pose


def detect_all_poses_and_bboxes(image: np.ndarray, conf_thres: float = 0.25):
    """Return all bbox, class-specific pose points, and raw model output.

    ★ 本文件的主函数：一次前向 + 后处理，把模型的原始张量翻译成人能用的结构。

    关于参数 conf_thres：
      · 本函数默认 0.25，但 detect_node 从 detect.yaml 读的是 **0.9**
      · 两个默认值不一致是历史遗留；**实际生效的是配置里的 0.9**
      · 阈值的作用：低于它的候选直接丢弃。调高→漏检少误检多，调低→反之
        （Phase 4 的 L0 练习就是用这个参数感受这个 trade-off）
    """
    _ensure_initialized()
    blob, scale, pad = preprocess(image)   # ① 预处理：原图 → (1,3,640,640) + 逆变换参数
    _infer_request.infer(inputs=[blob])    # ② 前向推理：跑模型
    # 【语法】inputs=[blob] 用列表包一层，因为模型可以有多个输入（本模型只有 1 个）。
    # ★ infer() 是**同步**阻塞调用：这行返回时推理已经做完了。
    #   OpenVINO 还有 start_async() 异步接口，可以一边推理一边处理上一帧
    #   （Phase 4 的 L3 多线程流水线会用到）。
    output = _infer_request.get_output_tensor().data   # ③ 取输出张量
    # 【语法】.data 拿到底层 numpy 数组。形状是 (1, N, 42)，见文件头"输入输出契约"。

    detections = []
    for raw_detection in output[0]:
        # 【语法】output[0] 去掉 batch 维度 → (N, 42)。
        #   for 循环遍历它，每次拿到一行 —— 也就是**一个候选目标**的 42 个数。
        # ★ N 是**动态**的，每帧都不同：模型内置的 NMS 会筛掉大部分候选。
        #   可能一帧 0 个（没目标），也可能十几个。

        # ---- ④ 置信度过滤 ----
        score = float(raw_detection[4])
        if score < conf_thres:
            continue
        # 【语法】continue = 跳过本次循环剩下的代码，直接进入下一轮迭代。
        # ★ 这里读第 4 列当 score，是理解本模型输出格式的**关键证据**。

        #   ┌─ 为什么第 4 列是 score、第 5 列才是 class_id？ ─────────────────┐
        #   │ YOLOv8/v11 原始输出的一行是: 4框 + nc个类别分数 + 关键点        │
        #   │ 本模型 nc=2，所以原始行 = 4 + 2 + 36 = 42                       │
        #   │                                                                 │
        #   │ 如果直接拿原始输出，第 4 列是"pillar 的分数"、第 5 列是          │
        #   │ "exchange 的分数" —— 那就该做 argmax 求出真正的类别。           │
        #   │ 但本代码把 [4] 当 score、[5] 当 class_id 用，说明它拿到的       │
        #   │ **不是原始输出**，而是 NMS+argmax 之后的结果：                  │
        #   │     [x1,y1,x2,y2, score, class_id, 12×(x,y,score)] = 6+36 = 42  │
        #   │                                                                 │
        #   │ ★★ 这说明：**NMS 被内置进模型了**（导出 OpenVINO 时带的）★★    │
        #   └─────────────────────────────────────────────────────────────────┘
        #
        # ★★★ 关于 NMS —— 这是 YOLO 部署最核心的概念之一 ★★★
        #
        #   【NMS 是什么】Non-Maximum Suppression，非极大值抑制。
        #   原始 YOLO 会对**同一个目标**吐出好几十个重叠的框（不同网格点都认为自己
        #   框住了它）。NMS 的作用就是把它们合并成一个：按分数排序，保留最高的，
        #   把和它重叠度( IoU )超过阈值的其他框全部删掉。
        #
        #   【关键问题：NMS 放哪？】两条路：
        #     ① 放在 Python 后处理里（传统做法，ultralytics 默认）
        #        → Python 里循环 N 个框两两算 IoU。N 可能是 8400，纯 Python 循环极慢
        #     ② 内置进模型（本项目的做法）
        #        → 导出时加 --nms，NMS 变成模型图里的一层算子，由 OpenVINO 用
        #          优化过的 C++ 实现，快得多；而且输出的 N 已经很小，Python 端轻松
        #
        #   ★ 本项目选 ②，**这就是为什么整个 detect_roi.py 里找不到一行 NMS 代码**。
        #     如果你拿一个普通的 YOLO 权重直接导出、没带 NMS，然后套用本文件，
        #     就会看到满屏重叠框 —— 因为没人做抑制。
        #
        #   ⚠️ 代价：NMS 参数（IoU 阈值、最大检测数）被**烧死在模型里**了，
        #     想在 Python 侧临时调一调是做不到的，必须重新导出模型。

        # ---- ⑤ 类别 + 框的逆变换 ----
        class_id = int(raw_detection[5])
        bbox_array = scale_bbox_back(raw_detection[:4], scale, pad)
        # 【语法】raw_detection[:4] 取前 4 个 = x1,y1,x2,y2（切片省略起点表示"从头开始"）。
        # ★ 框为什么是 [x1,y1,x2,y2] 而不是 [cx,cy,w,h]？
        #   因为这是 NMS 的输出格式 —— NMS 内部本来就要算框的角点来求 IoU，
        #   输出时直接给角点最省事。所以"有 NMS"这件事在这里也留下了痕迹。
        #   （纯原始输出常见的是中心点+宽高，见"输入输出契约"的说明）

        # ---- ⑥ 关键点：切片 + 变形 + 逆变换 ----
        pose_array = raw_detection[DETECTION_FIELD_COUNT:].reshape(
            len(KEYPOINT_NAMES), KEYPOINT_FIELD_COUNT
        )
        # 【语法】raw_detection[6:] = 从第 6 个到结尾 = 剩下 36 个数。
        # 【语法】.reshape(12, 3) 把一维 36 个数重排成 (12,3) 的二维数组：
        #   12 个关键点，每点 3 个数 (x, y, score)。
        #   ★ reshape 只是**改变解读方式**，不移动数据 —— 内存里还是那 36 个数，
        #     只是现在按"每 3 个一组"来看它。所以"第 i 个关键点的 x"就是第 3i 个数。
        #   ⚠️ reshape 的元素总数必须严格匹配：36 个数只能变成 (12,3)。
        #     若模型输出的行不是 42 长，这里会直接抛 ValueError。
        pose_array = scale_pose_back(pose_array, scale, pad)

        # ---- ⑦ 组装成给人用的结构 ----
        bbox = tuple(int(value) for value in bbox_array)
        # 【语法】这是**生成器表达式**配 tuple()：把 float 数组逐个转成 int 再打包成元组。
        #   等价于 tuple([int(v) for v in bbox_array])，但省一次中间列表。
        # ★ 转 int 是因为像素坐标用整数就够了（bbox 最终给人看/画框用）。
        #   注意 pose 那边**没有**转 int —— 关键点要保留小数精度，因为 PnP 解算
        #   对关键点位置的敏感度远高于框（框只用来筛选/配对，点用来算位姿）。

        pose = {}
        for index in CLASS_KEYPOINT_INDICES.get(class_id, ()):
            # 【语法】dict.get(键, 默认值)：键不存在时返回默认值而不是抛 KeyError。
            #   这里默认值是空元组 ()，所以遇到未知 class_id 时循环体一次都不执行
            #   —— 不崩、不报错，只是"这个目标没有关键点"。
            # ★ 这就是"按类别筛关键点"：pillar 只留 5 个，exchange 只留 7 个。
            point = pose_array[index]
            pose[KEYPOINT_NAMES[index]] = {
                "x": float(point[0]),
                "y": float(point[1]),
                "score": float(point[2]),
            }
            # ★ 关键点的 score = **可见性置信度**：这个点在图上到底看不看得见。
            #   为什么关键点需要单独的可信度？因为目标会被遮挡 ——
            #   灯条被挡住一半时，框的置信度可能还是 0.95（目标确实在），
            #   但被挡住的那些关键点会给出低 score。
            #   【下游怎么用】pnp_solver 的 keypoint_mapping 就是靠这个 score
            #   决定哪些点参与解算 —— 低分点的坐标是不准的，用了会把位姿带偏。
            #   这是"用框检测 + 用点解算"这套架构里传递"哪里不可信"的通道。

        detections.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES.get(class_id, str(class_id)),
            # ★ CLASS_NAMES.get 又带了个兜底：模型吐出训练时没有的类别号时，
            #   用字符串形式的数字当名字，而不是崩掉。
            "score": score,
            "bbox": bbox,
            "pose": pose,
            "raw_output": raw_detection.copy(),
            # ★ raw_output 保留整行 42 个数（原样），供调试/可视化用。
            #   注意是 .copy() —— 否则记录的是视图，输出张量被下一帧覆盖后就变了。
            #   ⚠️ detect_node 的 build_detection_message **刻意不发**这个字段：
            #     它体积大（42 个 float），发到网络上纯属浪费带宽。
            #     "留着给人调试，但不出现在网络消息里"是这里的取舍。
        })

    return detections


def extract_poses_and_bboxes(
    image: np.ndarray,
    class_name: str | None = None,
    conf_thres: float = 0.25,
):
    """Extract all results, or only one class by name."""
    # 【语法】`str | None` 是 Python 3.10+ 的**联合类型**写法，等价于 Optional[str]，
    #   意思是"可以是字符串，也可以是 None"。默认值 None = 不过滤，返回全部类别。
    if class_name is not None and class_name not in CLASS_NAMES.values():
        # ★ 先校验参数：传了个不存在的类别名，立刻报错说清楚。
        #   如果不校验，下面过滤出来的会是**空列表** —— 调用方拿到空结果，
        #   既不知道是"这帧真没目标"还是"我把类别名拼错了"。这是很典型的
        #   "fail fast vs 静默失败"的取舍：能让错误早暴露就别让它潜伏。
        raise ValueError(f"unknown class: {class_name}")

    detections = detect_all_poses_and_bboxes(image, conf_thres=conf_thres)
    if class_name is None:
        return detections
    return [item for item in detections if item["class_name"] == class_name]
    # 【语法】这是**列表推导式**：把一个列表按条件过滤成新列表。
    #   等价于：
    #       result = []
    #       for item in detections:
    #           if item["class_name"] == class_name:
    #               result.append(item)
    #   Python 里这种"筛选"场景优先用推导式——更短、更快（C 层循环）。
    # ★ 注意这里过滤的是**类别名**（"pillar"/"exchange"）而不是 class_id，
    #   因为 class_name 用的是 CLASS_NAMES 的**值**（见上面那句校验）。
