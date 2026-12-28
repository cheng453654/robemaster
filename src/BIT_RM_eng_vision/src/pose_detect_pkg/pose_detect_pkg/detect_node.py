# ===========================================================================
# detect_node：检测节点（图传链路里的"读帧 + 推理 + 发布"环节）
#
# 角色定位（上下游都认清）：
#   · 对【上游】相机/虚拟相机进程：本节点是共享帧的"消费者"——
#       订阅 8 字节门铃 /camera/frame_ready(UInt64)，拿到通知后从共享内存
#       roi_camera_frame 里 read_latest() 取出最新稳定的一帧图。
#   · 对【下游】pnp/录制：本节点是检测结果的"生产者"——
#       把 YOLO 关键点检测结果组装成 JSON，发到 /detect/poses_and_bboxes。
#
# 一句话流程：门铃回调 → 判重/断线自愈 → read_latest() 取帧 → YOLO 推理
#             （letterbox→OpenVINO→后处理）→ 组 JSON → publish。
# 本文件代码保持与仓库原版逐字节一致，仅加入逐行讲解注释。
# ---------------------------------------------------------------------------
# 【本文件在整个链路里的位置】
#
#   camera_node ──写──> 共享内存 roi_camera_frame
#        │                    ↑ 读
#        └─门铃 /camera/frame_ready─┘
#                             │
#                     ┌───────┴────────┐
#                     │   detect_node  │  ← 你在这里
#                     └───────┬────────┘
#                             │ /detect/poses_and_bboxes (JSON)
#                     ┌───────┴────────┐
#                     │    pnp_node    │  解算位姿
#                     └────────────────┘
#
# ★ 本文件只做三件事：**取帧、调用推理、发结果**。
#   YOLO 的全部知识（letterbox、张量布局、NMS、关键点解码）都在
#   detect_roi.py 里——本文件对模型是"黑盒调用方"，第 131 行那一行就是分界线。
#
# ★ 这是本项目全局沿用的分层范式（Phase 1-3 每一站都是这个形状）：
#     · 算法模块（detect_roi / pnp_solver / shared_frame）
#         —— 零 ROS 依赖，纯 numpy/OpenCV，可以脱离 ROS 单独跑单测
#     · 节点模块（detect_node / pnp_node / camera_node）
#         —— 只负责 I/O 与调度：从哪读、往哪发、什么时候调
#   好处：换传输方式（共享内存→网络）、换框架（ROS2→别的）时，
#         算法那部分一行都不用改。
#
# 【哪些是"ROS 知识"、哪些是"YOLO 知识"】
#   ROS 侧：rclpy.init/spin、create_publisher/subscription、QoS、Executor 线程模型
#   YOLO 侧：只有 __init__ 里的 configure() 和回调里的 extract_poses_and_bboxes()
#            （其余全是围绕这两件事的接线与搬运）
# ===========================================================================

import json  # JSON 序列化库：把检测结果 dict 压成字符串再发（std_msgs/String 的 payload 格式）

import time  # 时间工具：这里用 perf_counter() 测一次回调耗时（高精度单调时钟，不受改系统时间影响）

from pathlib import Path  # 路径对象：拼源码树 config 路径、读文件（比裸字符串路径更安全）

import cv2  # OpenCV：这里只用于 show_image 调试窗口（imshow / waitKey / destroyAllWindows）

import rclpy  # ROS2 Python 客户端库：init/spin/shutdown 节点生命周期都靠它

import yaml  # YAML 解析库：读 config/detect.yaml（模型路径、阈值等）

from ament_index_python.packages import get_package_share_directory  # 查"安装后"的共享目录(share/<pkg>)，作源码树 config 的兜底

from rclpy.node import Node  # ROS2 节点基类：本类 DetectNode 继承它，获得 create_publisher/subscription 等能力

from std_msgs.msg import String, UInt64  # ROS 标准消息：String=发检测 JSON；UInt64=收相机门铃(8字节帧序号)

from pose_detect_pkg import detect_roi  # 推理封装模块：懒加载模型；本文件用它的 configure()/current_model_path()/extract...

from pose_detect_pkg.detect_roi import CLASS_NAMES, extract_poses_and_bboxes  # 从该模块再直接导入：类别名表(组消息用) + 核心推理函数

from pose_detect_pkg.visualization import draw_detections  # 画框画关键点的可视化函数（仅 show_image 调试用）

from shared_image_pkg import FRAME_TOPIC, SharedFrameReader  # 传输层：门铃话题名 + 共享帧"消费者"（前面那份 shared_frame 文件的导出）

from shared_image_pkg.qos import FRAME_QOS  # 门铃的 QoS 策略(KEEP_LAST/depth1/BEST_EFFORT/VOLATILE)："只留最新提示、可丢旧"的语义

# ---------------------------------------------------------------------------
# 【两种 import 写法的区别】—— 上面连续两行都导入了 detect_roi 相关的东西
#
#   from pose_detect_pkg import detect_roi
#       → 把**模块对象**绑到名字 detect_roi 上，用它得写 detect_roi.configure(...)
#         （所以这种写法下 detect_roi 是"模块"；它内部的全局状态 _infer_request
#          也因此能是进程内唯一的一份 —— 谁都用同一个模块对象）
#
#   from pose_detect_pkg.detect_roi import CLASS_NAMES, extract_poses_and_bboxes
#       → 把模块里的**成员**直接绑到当前命名空间，后面直接写 extract_poses_and_bboxes(...)
#         （少打一层点，但看不出它是从哪来的）
#
# ★ 两种写法同时出现在一个文件里完全正常，按"读起来哪个顺"选即可：
#   需要反复调用的短名（extract_...）用直接导入；模块级状态/配置类调用
#   （configure）保留 detect_roi. 前缀，一眼能看出改的是全局状态。
#
# ★ 两者导入的是**同一个模块对象**（sys.modules 缓存，模块体只执行一次），
#   不会加载两遍模型——这点在 Phase 1 验证过。
# ---------------------------------------------------------------------------

# 检测结果的"输出话题"名：pnp_node 与 recorder_node 都订阅它
DETECTIONS_TOPIC = "/detect/poses_and_bboxes"


def load_config(filename):
    # 源码树优先，其次安装后的 share 目录（开发期直接改源码 config 立即生效；安装部署后则读 share 里的）
    # __file__ = .../pose_detect_pkg/pose_detect_pkg/detect_node.py
    # parents[0] = pose_detect_pkg/pose_detect_pkg；parents[1] = pose_detect_pkg → /config/detect.yaml 即源码树的配置
    source_file = Path(__file__).resolve().parents[1] / "config" / filename  # 优先候选：源码树里的 config/<文件名>
    path = (  # 二选一取最终路径
        source_file  # 若源码树配置存在，就用它（开发模式主力）
        if source_file.is_file()  # 判断该文件是否真的存在（is_file 只认普通文件）
        else Path(get_package_share_directory("pose_detect_pkg")) / "config" / filename  # 否则回落到安装后的 share/pose_detect_pkg/config
    )
    # ★ 这个"源码树优先"的策略叫 **开发模式回退**：
    #   不装包也能改配置立刻生效（省一次 colcon build + source），
    #   装了包又能从标准位置读到。这个函数在 camera_pkg / pnp_solver_pkg
    #   里各有一份几乎相同的拷贝 —— 是复制粘贴，不是共享工具
    #   （小项目里常见；代价是"改一处忘了改另一处"）。
    with path.open("r", encoding="utf-8") as stream:  # 以 utf-8 打开（配置里是中文注释，必须显式指定编码）
        return yaml.safe_load(stream)  # 把 YAML 文本解析成 Python dict/list（safe_load 只解析纯数据，安全）


def build_detection_message(frame, detections):
    """把一帧的结果组装成 JSON 友好的 dict 结构。"""
    # 预先把每个类别都放一个空列表作占位 → 保证发出的 JSON 永远含 "pillar"/"exchange" 两个键，
    # 下游解析时不必担心"这一帧没检测到某类导致键缺失"。
    # ★ 这个做法有个专门的名字：**固定 schema**（结构固定）。
    #   对比另一种设计"没检测到就不发这个键"——下游就得写
    #   `msg.get("pillar", [])`，忘了写就是 KeyError 崩在线上。
    #   宁可多发一个空列表（几个字节），换来下游"字段一定存在"的确定性。
    grouped = {class_name: [] for class_name in CLASS_NAMES.values()}  # 【语法】字典推导式：{键表达式: 值表达式 for 变量 in 可迭代}
    for detection in detections:  # 遍历模型吐出的每条检测
        grouped.setdefault(detection["class_name"], []).append({  # 按类别分桶（setdefault 对未知类别也能兜底）
            # ★ setdefault(键, 默认值) 的语义："键在就返回它的值，键不在就**先插入**这个默认值再返回"。
            #   所以它能同时当"读"和"补"用 —— 一行完成"确保桶存在 + 往桶里放"。
            #   （上面已经预建了两个桶，这里 setdefault 是给**训练集外的未知类别**兜底：
            #     模型若吐出 class_id=7，CLASS_NAMES 里没有，这里会临时建桶而不崩）
            "class_name": detection["class_name"],  # 类别名(占位时已含)
            "score": detection["score"],  # 置信度(0~1)
            "bbox": list(detection["bbox"]),  # 边界框，tuple→list 以兼容 JSON 序列化
            # ★ 为什么要转：json.dumps **认识** list 和 tuple（都会编成 JSON 数组），
            #   严格说 tuple 也能编。但检测结果要从 JSON 一路走到 pnp_node，
            #   tuple 在 JSON 里变成数组、再解回来就是 list —— 类型已经变了。
            #   这里显式转 list，是为了让"发出去的类型"和"对面收到的类型"一致，
            #   避免下游有人写 `detection["bbox"] + [1,2]` 时才发现 tuple 不支持。
            "pose": detection["pose"],  # 关键点 dict：{点名字:{"x","y","score"}}
        })  # ⚠️ 注意这里刻意【没有】带 raw_output——那是最原始的大数组，只留给人眼/调试，不进网络省带宽

    return {  # 组装最终的检测消息体
        "header": {  # ROS 风格的头部（照抄 ROS msg header 结构，方便下游按惯例读取）
            "stamp": {  # 时间戳：用【采集时刻】而非接收时刻，供下游算全链路延迟/时间配准
                "sec": frame.timestamp_ns // 1_000_000_000,  # 纳秒 → 秒部分(整除1e9)
                "nanosec": frame.timestamp_ns % 1_000_000_000,  # 纳秒 → 余下的亚秒部分(取模1e9)，与 sec 拼回完整时刻
                # ★ 这两个操作的数学本质：// 是"取商"、% 是"取余"，两者拼起来无损还原原数
                #   （n = sec×10⁹ + nanosec）。ROS 的时间戳一直这么存，因为
                #   ROS1 时代用 32 位存秒，纳秒单独一个字段；ROS2 沿用成惯例。
                # ★ 为什么不用单个整数纳秒？因为要和下游/工具链（rosbag、rviz、
                #   tf2 的时间运算）对齐——它们都假设 header.stamp 是这个二段结构。
                # ⚠️ timestamp_ns 是**相机曝光/采集那一刻**的时间，不是本节点收到帧的时间。
                #   这个区别决定了它能不能用来做多传感器时间配准：用接收时刻的话，
                #   等于把"检测耗时"也算进了时间戳，和 IMU 对时间就会系统性偏移。
            },
            "frame_id": frame.frame_id,  # 坐标系名（"camera"/"virtual_camera"），一路从共享帧带过来
        },
        "image": {"width": frame.image.shape[1], "height": frame.image.shape[0]},  # 原图像尺寸，方便下游算比例
        # ★ 注意顺序：shape[1] 是宽、shape[0] 是高 —— 又踩一次 (高,宽) 陷阱。
        #   真值：numpy 图像形状是 (height, width, channels)。
        #   下游 pnp 要用这个值把**原图坐标**的检测结果换算成比例/像素焦距，
        #   所以必须给原图尺寸，不能给 640×640 那个模型输入尺寸。
        "frame_sequence": frame.sequence,  # 帧序号(偶数)：下游用它跟某一帧精确关联/判重
        "detections": grouped,  # 按类别分好的检测列表
    }
    # ★ 整体设计是"扁平 + 自描述"：一条消息里既有**图像元信息**（尺寸/时间戳/坐标系）
    #   又有**检测结果**。这样做的好处是下游不用再去关联别的话题就能知道
    #   "这个 bbox 是在多大的一张图上、什么时候拍的"——对位姿解算来说是必需的上下文。


class DetectNode(Node):  # 继承 rclpy 节点基类 → 拥有 ROS 生命周期(init/spin/destroy)
    def __init__(self):  # 构造函数：完成所有"接线"，但推理真正的执行在回调里
        super().__init__("detect_node")  # 先调父类构造，节点名为 "detect_node"（话题名与节点名分离）
        # ★ 为什么第一句必须是 super().__init__()：父类构造里才建好 ROS 上下文相关的内部对象。
        #   在它之前调用 self.create_publisher 之类的会失败（对象还没准备好）。
        #   这是"子类必须在最开头调父类构造"的典型场景。
        config = load_config("detect.yaml")  # 加载配置（model_path/device/conf_threshold/debug/show_image）

        # configure = 指定模型与推理设备；内部此刻就【读盘+编译】模型（见 detect_roi._ensure_initialized），
        # 因此启动即预热，第一帧推理不用再等模型加载。
        # ★ 这一步在上真机跑图时很关键：编译模型要几百毫秒到几秒。
        #   若放在回调里懒触发，**第一帧**的回调会被卡住这么久，
        #   而回调阻塞会顶住后面所有帧 → 表现为"启动后卡一下，然后猛追帧"。
        #   放在构造函数里 = 用启动时间换运行时的稳定性。
        detect_roi.configure(  # 配置推理模块（全局单例状态）
            model_path=str(config["model_path"]).strip(),  # 模型相对路径，去首尾空白后交给模块解析到 assets
            # ★ .strip() 防的是 YAML 里手滑写的尾随空格（"models/best.xml " 会找不到文件）。
            #   和 camera_node 里设备的 sn 那个 .strip() 是同一类防御。
            device=str(config["device"]),  # 推理设备（默认 "CPU"）
            # ★ 这里可填 "CPU" / "GPU" / "AUTO"。
            #   AUTO = 让 OpenVINO 自己挑最合适的设备（有核显就上 GPU）。
            #   默认给 CPU 是稳妥选择：不依赖显卡驱动，且本模型 640×640 在 CPU 上够快。
        )
        self._conf_threshold = float(config["conf_threshold"])  # 检测置信度阈值(默认 0.9)，低于它的目标直接丢弃
        # ★★ 阈值这里有个容易搞混的地方：detect_roi.detect_all_poses_and_bboxes()
        #    的**函数默认值**是 0.25，但本节点每次都显式传 conf_thres=self._conf_threshold，
        #    而 yaml 里配的是 0.9。**实际生效的是 0.9**，那个 0.25 只在
        #    "直接调函数、不传参数"时（比如单测、离线脚本）才用得上。
        #   两个值不一致是历史遗留，读代码时以"谁显式传了参数"为准。
        # ⚠️ 0.9 是相当高的阈值：宁可漏检不要误检。
        #   注意它和"模型内置的 NMS"是**两道独立的闸**（NMS 那道的参数烧在模型里，
        #   见 detect_roi.py 的讲解）：NMS 管"同一个目标的重叠框去重"，
        #   这个阈值管"分数不够的目标直接不要"。
        self._debug = bool(config["debug"])  # 是否打印每帧推理耗时日志
        self._show_image = bool(config["show_image"])  # 是否开 OpenCV 调试窗口（无显示器环境设 false）

        self._frame_reader = SharedFrameReader()  # 创建共享帧读者（懒连接：第一次 read_latest 才真正 attach）
        self._last_sequence = 0  # 记住"已处理到哪一帧"(读帧侧判重用)，0 表示还没处理过任何帧
        self._last_notification = 0  # 记住"最近一次门铃序号"(通知侧判重用)
        # ★★ 注意这是**两个不同的判重状态**，各管一层（下面回调里有详细展开）：
        #     _last_notification 管"这条门铃我是不是已经见过了"  ← 按通知序号
        #     _last_sequence     管"这一帧我是不是已经推理过了"  ← 按帧序号
        #   为什么需要两层？因为两者可能不一致：门铃会丢（BEST_EFFORT），
        #   也可能重复递送；而帧序号在共享内存里是全量递增的。
        #   只做一层的话，要么重复推理（浪费），要么漏帧。
        self.detections_pub = self.create_publisher(String, DETECTIONS_TOPIC, 10)  # 建发布者：检测 JSON → /detect/poses_and_bboxes，队列10
        # 【语法】create_publisher(消息类型, 话题名, 队列深度) —— 第三个参数 10 是简写，
        #   等价于 QoSProfile(depth=10)（默认 RELIABLE + VOLATILE + KEEP_LAST）。
        # ★ 这里的 depth=10 和下面门铃的 FRAME_QOS（depth=1）**故意不同**：
        #     检测结果不能丢（丢了 pnp 就没有这一帧的输入）→ 给 10 帧缓冲
        #     门铃可以丢（丢了下一次通知照样能取到最新帧）→ 只留 1 条
        #   "哪些数据能丢、哪些不能"决定了队列深度，这是 QoS 设计的出发点。
        self.create_subscription(UInt64, FRAME_TOPIC, self.detect_callback, FRAME_QOS)  # 订阅门铃：有帧完成就回调 detect_callback
        # 【语法】create_subscription(消息类型, 话题名, 回调函数, QoS)
        # ★ 注意回调传的是 self.detect_callback —— **方法对象，不带括号**！
        #   带括号写成 self.detect_callback() 会立即执行一次并把返回值(None)
        #   当回调传进去，订阅直接失效（而且报错很晚才暴露）。这是 ROS2 新手头号坑。
        # ⚠️⚠️ QoS 必须和发布端**兼容**，否则订阅会静默地收不到任何消息——
        #   不报错、不警告，就是回调永远不触发。camera_node 那边发布门铃用的是同一个
        #   FRAME_QOS（正是从 shared_image_pkg.qos 导入的这一个常量），
        #   所以两边天然对得上。**改动其中一边而不改另一边 = 整条链路哑掉。**
        #   这也是 shared_image_pkg 要把 QoS 定义成共享常量的原因。
        self.get_logger().info(f"订阅共享图像通知: {FRAME_TOPIC}")  # 日志：汇报订阅了哪个门铃话题
        self.get_logger().info(f"publish detections: {DETECTIONS_TOPIC}")  # 日志：汇报发布到哪个结果话题
        self.get_logger().info(  # 日志：汇报模型/设备/阈值/窗口开关（f-string 允许一行拼多段）
            f"model={detect_roi.current_model_path()} device={config['device']} "  # 实际模型路径(已解析到绝对路径)
            # ★ 用 current_model_path() 而不是 config["model_path"]：前者是**解析后的绝对路径**，
            #   出现"模型没找到"时，日志里直接能看到它实际去找了哪个地方，
            #   一眼判断是路径拼错还是文件真不在。日志要打"实际值"，不是"配置值"。
            f"conf_threshold={self._conf_threshold} "  # 当前阈值
            f"show_image={self._show_image}"  # 窗口开关
            # ★ 三个 f-string 挨着写会被 Python 自动拼成一个字符串（相邻字面量拼接）。
            #   这里是为了排版，不然一行太长。注意末尾的空格是手写的（拼接处不会自动加空格）。
        )

    def detect_callback(self, notification):  # 门铃回调：ROS 每收到一条 UInt64 通知就执行一次（同步执行，勿做重活之外的长阻塞）
        # ★★ 关于线程安全：本回调**不需要加锁**，因为 rclpy 默认的 SingleThreadedExecutor
        #   会把所有回调串行执行 —— 上一帧的 detect_callback 返回了，下一帧才会进。
        #   所以 self._last_sequence 这些实例变量不存在竞态。
        #   （如果哪天换成 MultiThreadedExecutor 或加 callback_group，就必须重新考虑 ——
        #     这是 Phase 4 L3 多线程流水线会碰到的点）
        started_at = time.perf_counter()  # 记开始时刻(高精度单调钟)，用于后面算本帧总耗时
        notified_sequence = int(notification.data)  # 取出门铃携带的帧序号(生产者 write 返回的偶数)
        if self._last_notification and notified_sequence < self._last_notification:  # 序号【回退】= 生产者崩溃重启过
            # 【语法】`self._last_notification and ...` 里那个 `and` 不只是"逻辑与"——
            #   它同时充当"**首次调用保护**"：第一次进来 _last_notification 还是 0，
            #   0 是 falsy，`and` 直接短路成 False，整个条件不成立。
            #   若去掉它，新段序号从头开始（比如 0 < 上个进程的 99998），
            #   启动瞬间就会被误判成"生产者重启"，白白断连重连一次。
            # ★ Python 里 0/""/None/[] 都是 falsy，用"变量本身"当代替 `x != 0` 的
            #   真值判断是很常见的惯用法（但也容易读漏，看到 and 要想想它在防什么）。
            self._frame_reader.reconnect()  # Writer 重启会新建共享段 → 旧句柄失效，断开重连新段
            self._last_sequence = 0  # 同步清零已处理帧号（新段的序号从 0/小值重新开始）
            # ★ 这里不重置 _last_notification —— 紧接着下面那行会把它更新成本次的值，
            #   于是"新段的序号基准"就重新建立起来了。
        if notified_sequence == self._last_notification:  # 同一条通知被 ROS 重复递送
            return  # 直接跳过，不重复处理
        # ★ 为什么会有重复递送：DDS 在某些 QoS/网络条件下可能重复投递同一条消息。
        #   这是"第一层判重"，比较成本极低（一次整数比较），挡在最前面。
        self._last_notification = notified_sequence  # 记住这条已见过的通知序号
        frame = self._frame_reader.read_latest()  # 核心取帧：seqlock 三重校验 + 拷贝出稳定快照；拿不到返回 None
        # ★ read_latest() 的语义是"给我**当前最新**的稳定帧"，它不认序号——
        #   所以有可能你收到 100 次门铃，但读到的还是同一帧（相机没跟上、或者被别的
        #   环节阻塞过）。这就是需要"第二层判重"的原因。
        if frame is None or frame.sequence == self._last_sequence:  # 没取到稳定帧，或取到的是已经处理过的旧帧
            return  # 都视为"本次无新帧"，直接退出（绝不拿半帧/旧帧重复推理）
        # ★ 这个判断把三种情况一次挡住：① 读不到（无帧）② 读到同一帧 ③ 读到更旧的帧
        #   （③ 也被 == 之外的语义隐含了？没有——理论上可能读到更旧的吗？
        #    read_latest 总是取最新的，所以只会出现"相同"或"更新"，不会更旧。
        #    写成 == 是在表达"只要不是新帧就丢"。）
        self._last_sequence = frame.sequence  # 记住本帧序号 → 保证每帧只被处理一次（+2 步进的偶数帧互不相同）
        image = frame.image  # 取出图像(读者私有的一份 numpy 拷贝，可放心改/画/推理)
        # ★ "私有的一份拷贝"很关键：共享内存那块 buffer 会被相机进程随时覆写，
        #   若这里拿到的是内存视图，推理跑到一半图就被改了 → 结果错乱且极难复现。
        #   shared_frame 的 Reader 在返回前已经拷贝了一份，所以这里是安全的。
        #   （代价是每帧一次 memcpy —— 用带宽换正确性，这个交换是值得的）
        detections = extract_poses_and_bboxes(image, conf_thres=self._conf_threshold)  # 【推理入口】letterbox→OpenVINO→后处理
        # ★★★ 这一行就是"ROS 世界"和"YOLO 世界"的分界线 ★★★
        #   左边：话题、QoS、共享内存、时序 —— 全是通信问题
        #   右边：张量、letterbox、关键点 —— 全是模型问题（详见 detect_roi.py）
        #   本文件对模型内部一无所知，只关心"给它一张图，它给我一个列表"。
        # ⚠️ 这是回调里**最耗时**的一步（几十毫秒量级），且是同步阻塞的。
        #   期间不能处理任何别的消息。这就是为什么整个回调要尽量瘦
        #   —— 也是 Phase 4 要把推理挪到独立线程的动因。

        # ---- 组装并发布检测结果（终于把"理解"发出去）----
        payload = build_detection_message(frame, detections)  # 帧元数据 + 检测列表 → JSON 结构
        output_msg = String()  # 新建 String 消息
        output_msg.data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))  # dict → 紧凑 JSON 字符串(保留中文,去掉多余空格)
        # 【语法】json.dumps(对象) 把 Python 对象编成 JSON **字符串**（dumps = dump string）；
        #   对比 json.dump(对象, 文件) 是写进文件对象。差一个 s。
        # ★ 两个参数各自的作用：
        #   · ensure_ascii=False —— 默认 True 时非 ASCII 字符会被转义成 \uXXXX
        #     （中文"柱体"→"柱体"）。关掉它，中文原样输出，
        #     体积更小、人肉看日志时也能直接读懂检测结果。
        #   · separators=(",", ":") —— 去掉默认分隔符里的空格
        #     （默认是 (", ", ": ")）。200fps 下每条消息省下的空格
        #     累积起来是可观的带宽，而且这些空格在解析时本来就无意义。
        # ★ 为什么用 JSON 而不是 pickle / msgpack / 自定义二进制？
        #   · 可读：出问题时 ros2 topic echo 直接能看懂（pickle 是一堆乱码）
        #   · 跨语言：将来 C++ 节点/网页工具也能解析
        #   · 无安全坑：pickle 反序列化会执行任意代码，跨进程传数据绝不能用
        #   代价是体积和速度不如二进制格式 —— 但这是个"文本协议够用"的场景。
        self.detections_pub.publish(output_msg)  # 发布到 /detect/poses_and_bboxes，pnp/录制订阅消费

        if self._debug:  # 调试开关开启时才打印性能
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0  # 用结束时刻-开始时刻算出本次回调总耗时(秒→毫秒)
            self.get_logger().info(f"detect cost {elapsed_ms:.1f} ms: {len(detections)} detections")  # 日志：耗时+检测数量(.1f=保留1位小数)
            # 【语法】`{elapsed_ms:.1f}` 是 f-string 的**格式说明符**：冒号后写格式。
            #   .1f = 定点小数、保留 1 位。常用还有 :.2f(两位)、:d(整数)、:>8(右对齐宽8)。
            # ★ 这条日志要连着看才有意义：耗时的**抖动**比平均值重要。
            #   如果偶尔蹦到几百毫秒，多半是系统调度被打断（或模型在 CPU 上和别的进程抢核），
            #   而不是模型本身慢 —— 排查时优先怀疑这个。
            #   （完整的 200fps 预算只有 5ms/帧，所以这个数字应该远小于 5）

        if self._show_image:  # 调试窗口开关
            cv2.imshow("Pose Detection", draw_detections(image, detections))  # 在拷贝图/原图上画检测框与关键点并显示
            cv2.waitKey(2)  # 给 GUI 事件循环 2ms：让窗口刷新且不阻塞主线程（回调不被卡死）
            # ★ waitKey(n) 是 OpenCV GUI 的"心跳"：不调用它窗口不会刷新（(X) 关不掉）。
            #   参数 2 = 最多等 2 毫秒按键。**它必须有值，不能是 0**：
            #   waitKey(0) 会无限阻塞直到按键 → 整个回调卡死 → 门铃堆积 → 整条流水线停摆。
            # ★ 即便如此，开窗口本身也会拖慢流水线（GUI 渲染 + 每帧一次全图拷贝给显示）。
            #   所以 show_image 只用于调试，跑性能测试时必须关掉
            #   （config/detect.yaml 里 `show_image: true` 是当前默认，测 fps 前记得改）。

    def destroy_node(self):  # 节点销毁钩子：rclpy 关闭节点时自动调用，用来释放外部资源
        # ★ 这是 ROS2 的**生命周期钩子**：基类 Node 在关闭时会调它，
        #   重写（override）它是"我要在节点死亡前清理自己的东西"的标准位置。
        #   对比 __del__：__del__ 触发时机不确定（还要看 GC），不能用来管资源。
        self._frame_reader.close()  # 关闭共享帧读者句柄（Reader 只 close 不 unlink，段归 Writer 管）
        # ★ 只 close 不 unlink —— 呼应"谁 create 谁 unlink"的约定：
        #   共享段是相机进程创建的，本节点只是挂上去用。关掉自己的映射即可，
        #   删掉段会让相机进程那边跟着崩（段还在被别人用）。
        super().destroy_node()  # 再让父类完成剩余销毁动作（清 topic 句柄等）
        # ★ 顺序：先清自己的资源，再调 super()。反过来也没大问题，
        #   但"先自己后父类"更好读——像叠盘子，最上层先收拾。


def main():  # 可执行入口：ros2 run 时调用
    rclpy.init()  # 初始化 rclpy 运行时（必须最先做）
    node = DetectNode()  # 构造节点：加载配置/建读者/建发布订阅（模型在此刻已预热）
    # ⚠️ 已知缺陷（与 camera_node.main 同款）：node 的构造在 try **外面**。
    #   若 DetectNode() 抛异常（比如 detect.yaml 缺失、模型文件找不到），
    #   会直接冒泡出去，跳过下面全部清理流程 —— rclpy 上下文不被 shutdown，
    #   共享内存映射也不关（本进程退出时操作系统会兜底回收，但同进程内的
    #   其他测试/节点会受影响）。
    #   正确写法是把 node = DetectNode() 也放进 try，并加 finally 做清理。
    try:  # 用 try 包住 spin，便于优雅处理 Ctrl+C
        rclpy.spin(node)  # 进入事件循环：阻塞式地不断分发回调(门铃→detect_callback)，直到被关闭
        # 【语法】spin 不带参数会 spin 全局默认 executor 上的所有节点；带参数就只 spin 这一个。
        # ★ 它在**当前线程阻塞**，所以下面这些清理语句只有在 spin 退出后才执行。
    except KeyboardInterrupt:  # 用户按 Ctrl+C 抛出的中断
        # ★ 为什么必须单独抓它：KeyboardInterrupt 继承自 **BaseException**，
        #   而不是 Exception。所以 `except Exception:` **抓不住 Ctrl+C**，
        #   会一路冒泡把栈打出来，清理流程全被跳过。
        #   这是 Python 里一个很隐蔽的分类（同理：SystemExit）。
        pass  # 吞掉中断，走下面的清理流程
        # ★ 这里的 pass 是"我知道这里什么都不用做"的**有意留空**，
        #   不是忘了写。作用是明确告诉读者"吞掉异常继续往下走是有意的"。
    # （spin 退出后：资源清理）
    # ⚠️ 这段清理没有包在 finally 里 → 若 spin 抛了 KeyboardInterrupt 以外的异常
    #   （比如回调里崩了），这三行全被跳过。更稳的写法是 try/except/finally。
    node.destroy_node()  # 手动触发销毁(关 reader 句柄等)
    cv2.destroyAllWindows()  # 关掉所有 OpenCV 窗口（若开过调试窗口）
    if rclpy.ok():  # 若运行时还活着
        # ★ 先判断再 shutdown：若已经因为别的原因 shutdown 过，重复调用会抛异常。
        #   这个"先问状态再操作"的模式在资源清理代码里很常见（对比 camera_node 的 close()）。
        rclpy.shutdown()  # 关闭 rclpy（释放全局资源）


if __name__ == "__main__":  # 脚本被直接运行时才进入(被 import 时不执行)
    # 【语法】__name__ 在脚本直接运行时是 "__main__"，被 import 时是模块名。
    # ★ 为什么需要它：本文件既能 `ros2 run` 启动，也可能被测试文件 import。
    #   没有这层保护的话，一 import 就会自动 rclpy.init() + spin，
    #   单测直接卡死 —— 这是"可导入 vs 可执行"分离的标准做法。
    main()  # 调用入口函数
