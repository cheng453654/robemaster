"""
camera_node —— 视觉链路的【生产者】：整个系统里唯一接触相机的进程。

一帧图像的一生（本节点负责前半段）：
    相机(海康 / RealSense) ──> *Camera(驱动，内含后台取流线程) ──> get_latest() 取最新帧
        │
        ├── 图像本体：写进 POSIX 共享内存 (SharedFrameWriter)，别的进程直接读，零拷贝
        └── 门铃通知：发布 UInt64 帧序号到 /camera/frame_ready
                          │
        下游 detect_node / pnp_node / recorder / 标定节点 订阅门铃后再去共享内存取图

📌 读懂这四条，本文件就通了：
  1) 相机无关：只通过 start_streaming/get_latest/width/height/... 这组方法用相机。
     换相机型号(如海康↔RealSense)只改 camera.yaml 的 driver 分支，下游一行不用动。
  2) 配置驱动：所有可调参数都来自 config/camera.yaml（源码树优先，安装后的 share 目录兜底）。
  3) 生产者-消费者：大图不走 ROS 消息，而是共享内存 + ROS 上只跑 8 字节门铃，
     避免每帧序列化/拷贝 2MB 图像的开销。
  4) 工程韧性：SDK 缺失、没插相机、中途掉线都不崩 —— 启动失败会重试，长时间没新帧会
     看门狗重启相机（拔 USB 再插回来自愈就靠它）。

📌 本文件涉及的知识地图（下面就按这些点逐个展开）：
  Python 语法
    · import 两种写法 / 模块路径含义
    · 函数定义、默认参数、关键字参数、返回值
    · 类、继承、self、方法覆盖、私有命名约定
    · 类型转换 str/int/float/bool、or 短路求值、三元表达式
    · 方法链、属性访问、索引、运算符重载(/)
    · f-string 与相邻字符串字面量自动拼接
    · 解构赋值、is None 与 == 的区别
    · try/except/finally、异常传播、with 上下文管理器
    · if __name__ == "__main__" 的意义
  ROS2
    · 节点生命周期（init → 构造 → spin → destroy → shutdown）
    · 发布者 / 定时器 / Executor（★回调在哪个线程跑）
    · 三种时钟：time.time / time.monotonic / node.get_clock()
    · 消息类型 sensor_msgs/CameraInfo、std_msgs/UInt64
  QoS
    · 可靠性 / 持久性 / 历史 三策略
    · ★不兼容会静默失败（0 条消息、无任何报错）
  并发
    · ★为什么用定时器"拉"，而不是让相机线程直接 publish
    · 共享数据的锁；什么情况下不需要锁
  跨进程通信
    · 共享内存 + 门铃；覆盖式(latest-value)语义
    · seqlock 的"奇数=在写、偶数=写完"；为什么门铃必须在写之后发
  工程韧性
    · 看门狗 / 重试限流 / 优雅退出 / fail-safe 与 fail-fast 的取舍
"""

# ═══════════════════════════════════════════════════════════════════════════
# 导入区：本文件用到的能力清单
# ═══════════════════════════════════════════════════════════════════════════
# 【语法】Python 有两种导入写法，含义不同：
#   import 模块名              → 把整个模块装进来，用的时候写 模块名.东西
#   from 模块名 import 名字    → 只把模块里的某个名字装进来，用的时候直接写 名字
# 前者更"啰嗦但清晰"（一眼看出变量从哪来），后者更短。
# 本文件两种混用：标准库用前者，ROS 的类/消息用后者（因为它们名字长且用得频繁）。

import time                       # 标准库：计时。本文件只用 time.monotonic() 量间隔
from pathlib import Path          # 标准库：路径对象，安全地拼/查配置文件路径

import rclpy                      # ROS2 Python 客户端库：init / spin / shutdown
import yaml                       # 第三方：读 camera.yaml（YAML 文本 → Python dict）
from ament_index_python.packages import get_package_share_directory  # ROS 官方 API：按包名查已安装包的 share 目录
from rclpy.node import Node       # 一切 ROS2 节点的基类（提供 create_publisher / create_timer / get_logger）
from sensor_msgs.msg import CameraInfo   # 标准相机内参消息
from std_msgs.msg import UInt64          # 门铃消息：一个 64 位无符号整数（帧序号）

from camera_pkg.hikrobot_camera import HikrobotCamera   # 相机驱动①：海康 MVS（默认）
from camera_pkg.realsense_camera import RealSenseCamera  # 相机驱动②：Intel RealSense D435i（顶层不加载 SDK）
from shared_image_pkg import FRAME_TOPIC, SharedFrameWriter  # 共享内存写入器 + 门铃话题名（一次导入两个名字）
from shared_image_pkg.qos import FRAME_QOS                    # 门铃专用 QoS（"只关心最新帧"的语义）


# ═══════════════════════════════════════════════════════════════════════════
# load_config：双路径找配置文件
# ═══════════════════════════════════════════════════════════════════════════
def load_config(filename):
    """按"源码树优先、安装后的 share 目录兜底"的顺序找配置文件，返回解析好的 dict。

    【语法】def 定义函数：
        def 函数名(参数表):  ← 冒号结尾
            函数体           ← 必须缩进（Python 靠缩进划分代码块，不用大括号）
        return 值            ← 不写 return 则返回 None
        调用：load_config("camera.yaml")

    为什么要两处找：同一份代码有两种运行方式——
      A. 直接跑源码树 (PYTHONPATH=.../src/camera_pkg)：__file__ 就在 src/ 下 → 命中源码树
      B. `ros2 run camera_pkg camera_node`：跑的是 install/ 里那份拷贝 →
         __file__ 在 install/.../site-packages/ 下，源码树分支落空 → 走 share 兜底
    """
    # ★候选一：从本文件位置往上两级推源码树里的 config/
    source_file = Path(__file__).resolve().parents[1] / "config" / filename
    # 【语法】这一行串了四层语法，逐层拆开看：
    #
    #  ① __file__
    #     不是关键字，是 Python 自动注入的**运行时变量**：当前 .py 文件的路径。
    #     注意它可能是相对路径（取决于你怎么启动的），所以下面必须 .resolve()。
    #
    #  ② Path(...) —— 构造一个 Path 对象（面向对象的路径，比字符串好用好读）
    #
    #  ③ .resolve() —— 方法调用。作用：转成绝对路径 + 消掉 ".." + 跟随软链接。
    #     括号 () 才是"调用"，不加括号只是"拿到这个方法本身"（函数对象）。
    #
    #  ④ .parents[1] —— 属性 + 索引。
    #     Path 对象的 .parents 是一个"所有祖先目录"的序列，parents[0] 是父目录，
    #     parents[1] 是爷爷目录，以此类推。
    #     以源码树运行为例：
    #       <ws>/src/camera_pkg/camera_pkg/camera_node.py   ← __file__
    #                            └ parents[0] ┘             ← Python 包目录
    #            └── parents[1] ──┘                        ← ROS 包根目录(含 config/ setup.py package.xml)
    #
    #  ⑤ / "config" / filename —— ★这不是除法，是 Path 重载的运算符。
    #     Python 允许类自己定义运算符的含义（"运算符重载"）：
    #     字符串 "a" / "b" 会报 TypeError，但 Path("a") / "b" 会拼成 Path("a/b")。
    #     （这个叫 __truediv__ 方法；pathlib 借它让路径拼接看起来像一条路径）
    #
    # 于是 source_file = <ROS 包根>/config/camera.yaml
    #
    # ⚠️ 实测(2026-09-10)：本工作区是 **copy 型安装**(install/ 里是普通文件，不是软链接)。
    #    所以用 `ros2 run` 启动时，__file__ 指向 install/.../site-packages/camera_pkg/，
    #    parents[1] = .../site-packages → source_file = .../site-packages/config/camera.yaml
    #    **不存在** → 实际走的是下面的 share 兜底分支。
    #    结论：现在改 src/camera_pkg/config/camera.yaml 后必须 `colcon build` 才生效。
    #    想要"改源码 yaml 立即生效"，用 `colcon build --symlink-install` 重装：
    #    届时 resolve() 会沿软链接回到 src/，源码树分支就会命中。
    path = (
        source_file
        if source_file.is_file()          # 存在 → 用源码树那份(A 场景)
        else Path(get_package_share_directory("camera_pkg")) / "config" / filename
        # 兜底(B 场景)：install/share/camera_pkg/config/camera.yaml
        # get_package_share_directory 是 ROS 的官方 API：按包名查已安装包的 share 路径，
        # 不依赖 __file__ 推算，因此在"包已安装但源码不在"时也能找到。
    )
    # 【语法】上面整个右边是一个**三元（条件）表达式**：
    #       A if 条件 else B
    #   含义：条件为真取 A，否则取 B。等价于别的语言的 `条件 ? A : B`。
    #   注意它产生的是"一个值"，所以能直接被赋值 —— 不像 if 语句那样是"一个动作"。
    #   .is_file() 是 Path 的方法：文件存在且是普通文件 → True（目录、不存在都返回 False）。
    #   外面那层圆括号只是为了让跨行的表达式读起来清楚，不是元组。
    with path.open("r", encoding="utf-8") as stream:   # with 保证文件用完后关闭
        # 【语法】with ... as ... 是**上下文管理器**语法。
        #   open() 返回的文件对象支持上下文协议，离开 with 块时**无论正常还是抛异常**
        #   都会自动调用 stream.close()。所以这里不需要写 try/finally 去关文件。
        #   encoding="utf-8" 显式指定编码：不写则用系统默认，中文环境下会出乱码。
        return yaml.safe_load(stream)                  # 解析成 dict；safe_load 不构造任意对象(更安全)
        # 【语法】yaml.safe_load 属于"模块名.函数名"用法（因为 import yaml 导入了整个模块）。
        #   safe_load vs load：load 能根据 YAML 里的标签构造任意 Python 对象（可被恶意文件利用），
        #   safe_load 只允许基础类型（dict/list/str/int/float/bool/None），因此更安全。
        #   注意 return 写在 with 块**内部**：with 会在 return 真正生效前完成清理。


# ═══════════════════════════════════════════════════════════════════════════
# CameraNode：本文件的主角
# ═══════════════════════════════════════════════════════════════════════════
class CameraNode(Node):
    # 【语法】class 名字(父类): 定义类并**继承**父类。
    #   继承的含义：CameraNode 自动拥有 Node 的全部方法（create_publisher、
    #   create_timer、get_logger、destroy_node……），只需写自己新增/覆盖的部分。
    #   Python 支持多继承（class A(B, C)），但这里只有一个父类。
    #   ⚠️ 文件名 camera_node.py、类名 CameraNode —— 这是约定，不是语法要求。
    def __init__(self):
        # 【语法】__init__ 是**构造方法**（不是构造函数，对象已由 __new__ 建好）。
        #   创建实例时自动调用：CameraNode() 这行就触发了它。
        #   第一个参数 self = "正在被创建的那个实例"，Python 自动传入，调用时不写。
        #   ⚠️ 所以 __init__ 里做的任何事，都发生在 CameraNode() 这一瞬间 ——
        #   本文件的 __init__ 最后两行就**已经启动相机和定时器**了。
        super().__init__("camera_node")       # 注册节点名 → `ros2 node list` 里能看到 camera_node
        # 【语法】super() 返回父类（Node）的代理对象，用来调用父类的同名方法。
        #   这里必须调用：父类 Node.__init__ 才真正去 ROS 注册这个节点。
        #   忘了调 → 节点没注册，后面 create_publisher 会报错。
        #   "camera_node" 这个字符串就是节点名，全系统内建议唯一。
        config = load_config("camera.yaml")   # 读配置；后面所有参数都从这里取
        # 【知识点】这就是你选中那一行：
        #   等号右边是**函数调用**（load_config 是上面定义的函数，不是关键字）。
        #   等号左边是新变量 config。
        #   函数内部返回 dict，所以此处 config 是 dict，下面用 config["键"] 取值。
        #   ⚠️ 键名写错会在运行时抛 KeyError（Python 是动态类型，拼写错误不被编译器抓）。

        # sn 留空 = 自动使用第一台识别到的相机
        self._sn = str(config["sn"] or "").strip()   # None/空 都归一成 ""；strip 去掉首尾空格
        # 【语法】这一行串了四种语法，值得逐层看：
        #   ① config["sn"]        —— dict 的下标取值，键不存在会抛 KeyError
        #   ② x or ""             —— ★短路求值。Python 里 `A or B`：A 为"假值"时返回 B，
        #                            否则返回 A。None、""、0、[]、{} 都算假值。
        #                            所以无论 sn 是 None 还是 ""，结果都是 ""。这是惯用法。
        #   ③ str(...)            —— 类型转换。把结果统一成字符串（万一是数字也不会炸）。
        #   ④ .strip()            —— 字符串方法：去掉首尾的空白（空格/制表/换行），
        #                            防止 yaml 里写 "  " 被当成"指定了序列号"。
        #                            中间的空格不受影响。
        self._fps = float(config["fps"])                        # 目标帧率（同时决定定时器频率）
        # 【语法】float(x) 把值转成小数。yaml 里写 200 会解析成 int，转成 200.0。
        #   下面 create_timer 要用 1.0/fps，用浮点除法避免整数除法带来的问题。
        self._frame_id = str(config["frame_id"])                 # 坐标系名，写进 CameraInfo/共享内存头
        self._retry_interval_s = float(config["retry_interval_s"])       # 启动失败后的重试间隔(秒)
        self._no_frame_timeout_s = float(config["no_frame_timeout_s"])   # 多久没新帧判为断流(秒)

        self._frame_pub = self.create_publisher(   # 建"门铃"发布者
            UInt64, FRAME_TOPIC, FRAME_QOS         # 类型=UInt64；话题=/camera/frame_ready；QoS=FRAME_QOS
        )
        # 【知识点·ROS2】create_publisher(消息类型, 话题名, QoS) 三个参数缺一不可：
        #   ・消息类型：必须是 ROS 消息类本身（不能是字符串），这里是 std_msgs/UInt64
        #   ・话题名  ：以 / 开头的绝对名。FRAME_TOPIC 在 shared_image_pkg 里定义，
        #              全项目共用同一个常量，避免有人写 "/camera/frame_ready"、
        #              有人写 "camera/frame_ready"（后者是相对名，会拼上命名空间，对不上！）
        #   ・QoS    ：通信策略。★两边 QoS 不兼容 = 静默失败（0 条消息、无任何报错）。
        #              见下面 FRAME_QOS 的说明。
        #   【语法】这是**多行函数调用**：圆括号内可以任意换行（Python 靠括号续行），
        #   末尾的逗号也是允许的（叫"尾随逗号"，加/删参数时 git diff 更干净）。
        self._info_pub = self.create_publisher(    # 建内参发布者
            CameraInfo, config["camera_info_topic"], 1   # 队列深度 1：内参是常量，只要最新的
        )
        # 【知识点·ROS2】CameraInfo 是 sensor_msgs 里的标准相机内参消息，
        #   含 k(3x3 内参矩阵) / d(畸变系数) / r(校正矩阵) / p(投影矩阵)。
        #   ⚠️ 注意：本节点发的是**空壳** —— 只填了宽高和 frame_id，没填 k/d/p。
        #   详见文件末尾 _on_timer 里第 ⑧ 段的说明。
        # 【语法】最后一个参数直接写了字面量 1（不是从 config 读）。
        #   位置参数按顺序对应，所以这里的 1 就是"队列深度"。

        # ★唯一的"按配置选择驱动"分支：新增驱动只在这里加一项，下游一行不用动。
        #   driver 缺省 = hikrobot（旧配置没有这个键时行为不变）。
        self._driver = str(config.get("driver", "hikrobot")).strip().lower()
        if self._driver == "hikrobot":
            camera_cls = HikrobotCamera
        elif self._driver == "realsense":
            camera_cls = RealSenseCamera
        else:
            raise ValueError(
                f"未知 camera driver: {self._driver!r}（支持 hikrobot | realsense）"
            )

        camera_kwargs = dict(                # 先收集两个驱动共有的参数
            sn=self._sn,                     # 空 = 自动选第一台
            width=int(config["width"]),      # 目标宽；驱动 open 后会把相机实际值回读覆盖
            height=int(config["height"]),    # 目标高
            # ★ROI 裁剪原点：必须显式下发。相机自己会掉电保存上次偏移，不写死的话
            #   它一变画面就平移，camera_info.yaml 里的 cx/cy 会静默失效。
            #   ★改这两个值 = 改主点在画面里的位置 → 必须重新标定内参。
            offset_x=int(config["offset_x"]),   # 海康专用；RealSense 恒为 0
            offset_y=int(config["offset_y"]),   # 海康专用；RealSense 恒为 0
            binning=int(config["binning"]),  # 像素合并(1=不合并)
            exposure_us=float(config["exposure_us"]),   # 曝光(海康 µs；RealSense 是 100µs)
            gain=float(config["gain"]),                 # 增益(海康 dB；RealSense 0~128)
            bayer_mode=int(config["bayer_mode"]),       # 兼容键：海康按像素格式自动转，忽略它
            frame_rate=self._fps,                       # 相机侧目标帧率
            trigger_enable=bool(config["trigger_enable"]),  # False=连续采集
            trigger_source=str(config["trigger_source"]),   # "software"/"line0..3"
            wb_mode=str(config["wb_mode"]),             # 白平衡：continuous/once/off
            wb_r=float(config["wb_r"]),                 # 手动白平衡的红增益(wb_mode=off 时用)
            wb_g=float(config["wb_g"]),                 # 绿
            wb_b=float(config["wb_b"]),                 # 蓝
        )
        # ★ISP 参数只在 realsense 驱动上存在；海康驱动没有这些关键字，
        #   所以必须按 driver 条件追加，不能无条件传给 camera_cls。
        if self._driver == "realsense":
            camera_kwargs.update(
                auto_exposure=bool(config.get("auto_exposure", False)),
                brightness=float(config.get("brightness", 0.0)),
                contrast=float(config.get("contrast", 50.0)),
                gamma=float(config.get("gamma", 300.0)),
                saturation=float(config.get("saturation", 64.0)),
                sharpness=float(config.get("sharpness", 50.0)),
                backlight_compensation=float(
                    config.get("backlight_compensation", 0.0)
                ),
                power_line_frequency=float(
                    config.get("power_line_frequency", 1.0)
                ),
                white_balance=float(config.get("white_balance", 4600.0)),
                frames_queue_size=float(config.get("frames_queue_size", 1.0)),
                auto_exposure_priority=float(
                    config.get("auto_exposure_priority", 0.0)
                ),
            )
        self._camera = camera_cls(**camera_kwargs)
        # 【语法】这里全部用**关键字参数**（写 name=值），而不是位置参数。
        #   好处一：13 个参数不用记顺序，读代码时一眼看出每个值是什么。
        #   好处二：驱动那边有默认值，这里能只传想改的（不过本文件全传了，意图更明确）。
        #   ★这是"接口对齐"的落地处：HikrobotCamera / RealSenseCamera 的参数表完全一致，
        #     所以换相机只改上面 driver 分支，这一整块一个字都不用改。
        #
        # 【知识点】类型转换在这里很关键：
        #   yaml 解析出来的数字可能是 int 也可能是 float（"960" 是字符串、"960" 无引号是 int）。
        #   统一显式转换（int/float/bool/str）能把"配置写错类型"这种错误
        #   尽早暴露在启动瞬间，而不是等到运行时某个深层调用才炸。

        self._frame_writer = SharedFrameWriter(   # 建共享内存段（create 者拥有 unlink 权）
            self._camera.width * self._camera.height * 3
            # 容量 = 宽*高*3(BGR)。构造后相机的 width/height 已是 int，这里能直接用
        )
        # 【知识点·跨进程】这是整个"零拷贝传图"的落点：
        #   图像本体（2MB）写进操作系统的共享内存区（/dev/shm/roi_camera_frame），
        #   下游进程用同一个名字 attach 上去，**读写的是同一块物理内存**，谁都不用拷贝。
        #   若改用 sensor_msgs/Image 走 ROS，每帧要序列化+多次拷贝 2MB，
        #   200fps 下 CPU 和延迟都扛不住。
        # 【知识点】★谁 create 谁 unlink：共享内存属于内核，不随进程退出自动消失，
        #   必须显式删。规定只有 Writer 能删，Reader 只连不删（否则"读者把作者的内存删了"）。
        #   本文件在 destroy_node 里负责 unlink。
        # ⚠️ 注意这里读的是 self._camera.width 而不是 config["width"]：
        #   驱动构造后 width/height 已是 int，且 open 后会被回读的**实际分辨率**覆盖。

        self._pub_count = 0                   # 已发布帧计数：用来"每 fps 帧发一次 CameraInfo"
        self._last_camera_timestamp = None    # 上一帧的采集时间戳 → 用于"是不是新帧"去重
        self._streaming_ok = False            # 当前取流是否正常
        self._last_frame_monotonic = time.monotonic()   # 最近一次拿到新帧的时刻 → 看门狗判据
        self._last_retry_monotonic = 0.0      # 上次重试尝试的时刻 → 给重试限流
        self._last_retry_log = 0.0            # 上次打印"启动失败"日志的时刻 → 给日志限流
        # 【知识点·时钟】★这里用了 time.monotonic()，值得单独说：
        #   · time.time()      → "墙上时钟"，会和外部系统对时间，但**会被系统改时间影响**，
        #                        可能倒退（NTP 校时、手动改时间），拿它量间隔会算出负数。
        #   · time.monotonic() → "单调时钟"，只保证**一直往前走**，专用于量间隔/超时。
        #   · node.get_clock() → ROS 时钟，可以是仿真时间（Gazebo/回放时用）。
        #   本文件三种都用，各司其职：
        #     看门狗/限流 → monotonic（量间隔）
        #     消息时间戳  → get_clock()（给下游做延迟统计）
        #     帧的新旧判断 → 相机驱动给的 time.time()（对得上外部系统即可）
        # 【语法】self._xxx 里的下划线是**命名约定**（不是语法强制）：
        #   单个下划线开头 = "内部/私有，别从外面碰"。Python 不会真的阻止你访问，
        #   只是告诉读代码的人（和 IDE）"这是实现细节，我随时可能改"。
        #   （双下划线开头 __x 才会触发名字改写，那是另一回事。）
        # 【语法】None 表示"没有值"，是 NoneType 的唯一实例。判断时要用 `is None`，
        #   不要写 `== None` —— 原因见 _on_timer 里第 ③ 段的说明。

        self._try_start_streaming(initial=True)   # 启动时立即试一次(initial=True 跳过间隔限流)
        # 【知识点】★注意：相机是在**构造阶段**就启动的，不是等 spin 之后。
        #   好处：日志里 status 一目了然；坏处：构造失败/耗时会阻塞 main()。
        #   initial=True 是一个"开关参数"：告诉函数"这是首次启动，不要走 2 秒限流"。
        self._timer = self.create_timer(1.0 / max(self._fps, 1.0), self._on_timer)
        # 起周期性定时器：周期 = 1/fps = 5ms；max(fps,1.0) 防止 fps=0 时除零。
        # ★这个定时器就是"取流心跳"，每 5ms 回调一次 _on_timer
        # 【语法】max(a, b) 是内置函数，返回较大的那个。这里做"兜底"：
        #   若 yaml 里 fps 写成 0，1.0/0 会抛 ZeroDivisionError 让整个节点起不来。
        #   max(0, 1.0) = 1.0 → 周期 1 秒，节点还能跑，只是慢。
        #   这叫"让错误配置降级而不是崩溃"。
        # 【语法】self._on_timer 后面**没有括号** —— 这是关键区别：
        #   写 _on_timer   → 传的是"函数本身"，等定时器到点后由 ROS 来调用它
        #   写 _on_timer() → 会**立刻执行**并把返回值传进去（这里是 None，会报错）
        #   这是个经典错误，看到回调函数参数没括号别奇怪，那是对的。
        # 【知识点·ROS2】create_timer 返回一个 Timer 对象，存到 self._timer 是为了
        #   保住引用（虽然通常不会被回收，但显式持有更清楚）。
        #   ★回调 _on_timer 由 **ROS 的 Executor** 在 spin() 所在的那个线程里调用，
        #    不是在相机线程、也不是在新线程里。详见 _on_timer 的说明。

    def _log_capabilities(self):
        """把相机能力（曝光/增益/帧率的 min/max/cur）打进日志，方便排查"参数为什么设不上去"。

        【知识点】为什么要单独写一个方法？
          因为 __init__ 已经够长了，把"只做一件事"的代码拆出来，可读性和可测性都更好。
          这是"一个方法只干一件事"的体现。
        """
        caps = self._camera.get_capabilities()   # 问相机要 曝光/增益/帧率 的 min/max/cur
        # 【知识点】返回一个 dict（9 个键），如果某项读不到，驱动里会回退成本地配置值，
        #   保证这里格式化日志时不会因为 None 而崩溃。
        self.get_logger().info(                  # INFO 级日志
            f"ready driver={self._driver} SN={self._camera.device_sn or 'auto'} "   # 驱动类型 + 实际序列号
            f"{self._camera.width}x{self._camera.height} "    # 相机回读后的真实分辨率
            f"fps={self._camera.frame_rate:g} "               # ★实际模式帧率(不是定时器目标 self._fps)
            f"usb={getattr(self._camera, 'usb_type', '?')} "   # RealSense 连接速率(海康无此属性显示 ?)
            f"trigger={self._camera.trigger_enable}/"
            f"{self._camera.trigger_source} -> shm + {FRAME_TOPIC}"   # 提示"共享内存+门铃"通路已就绪
        )
        # ★ROI 裁剪原点必须留痕：camera_info.yaml 里的 cx/cy 是相对这块裁剪窗口的，
        #   偏移一变主点就跟着平移，而内参文件是写死的 —— 会静默失效。
        #   （驱动里也有一份同样的日志，但驱动用的是标准 logging，没配 basicConfig 时
        #     info 级别不输出，所以真正的可见性靠这里。）
        self.get_logger().info(
            f"ROI 裁剪: {self._camera.width}x{self._camera.height} "
            f"@ offset({self._camera.offset_x}, {self._camera.offset_y}) — "
            f"内参 cx/cy 与此偏移绑定，改动后必须重新标定"
        )
        # 防炫光 ISP 参数留痕：出问题时第一眼看这行，确认参数真的下发到了相机。
        #   注意 exposure 的单位是 100µs（RealSense 彩色 UVC 约定），不是 1µs。
        isp = getattr(self._camera, "isp_settings", None)
        if isp:
            self.get_logger().info(
                "ISP 防炫光: "
                f"auto_exp={int(isp['auto_exposure'])} "
                f"exp={isp['exposure_us']:g}(100us) gain={isp['gain']:g} "
                f"brightness={isp['brightness']:g} contrast={isp['contrast']:g} "
                f"gamma={isp['gamma']:g} saturation={isp['saturation']:g} "
                f"sharpness={isp['sharpness']:g} "
                f"wb={isp['wb_mode']}/{isp['white_balance']:g}K "
                f"power_line={isp['power_line_frequency']:g}"
            )
        # 【语法】这里连着写了 5 个字符串字面量，中间**没有加号** —— 这是 Python 的
        #   "相邻字符串字面量自动拼接"特性：`"abc" "def"` 等价于 `"abcdef"`。
        #   每个字面量前面都有 f 前缀 → 各自都是 f-string。
        # 【语法】f-string（f"..."）里用 {...} 嵌入表达式，运行时求值后转成字符串。
        #   {...} 里几乎可以写任何 Python 表达式，包括：
        #     {self._camera.device_sn or 'auto'}   ← 连 or 短路求值都能用
        #     {self._camera.width}x{self._camera.height}  ← 中间的 x 是普通文本
        #   注意 f-string 的 {} 里不要用反斜杠、也不要用同种引号（新版本才放宽）。
        # 【知识点】get_logger() 是 Node 基类给的方法，返回 ROS 日志器。
        #   分级：debug < info < warn < error < fatal，终端默认显示 info 及以上。
        #   比 print() 好在：带时间戳、带节点名、可被 ros2 launch 的日志配置统一控制。
        self.get_logger().info(                  # 第二条：能力范围
            f"capabilities: exposure_us=[{caps['exposure_min_us']}, {caps['exposure_max_us']}] "
            f"cur={caps['exposure_us']}; "
            f"gain_db=[{caps['gain_min_db']}, {caps['gain_max_db']}] "
            f"cur={caps['gain_db']}; "
            f"fps=[{caps['frame_rate_min']}, {caps['frame_rate_max']}] "
            f"cur={caps['frame_rate']}"
        )
        # 【语法】f-string 里取值用 **单引号** caps['exposure_min_us'] 是刻意的：
        #   外层是双引号 f"...{'...'}"，若里面也用双引号会提前结束字符串。
        #   内外引号不同是 f-string 嵌套字典取值时的标准写法。

    def _ensure_frame_writer(self, frame):
        """确保共享段装得下这一帧；不够就按新分辨率重建。

        【知识点】什么情况下会不够？——相机**重连之后**。
          _try_start_streaming 会重新 open 设备并回读实际分辨率，
          如果这次回来的是更大的尺寸（相机被别的程序改过、驱动恢复默认值），
          构造时按旧尺寸申请的容量就不够了。
        """
        needed = int(frame.shape[0] * frame.shape[1] * 3)   # 当前帧需要多少字节 = 高*宽*3
        # 【语法】frame 是 numpy 数组，.shape 是一个**元组**（tuple），比如 (720, 960, 3)。
        #   用 [0] [1] [2] 取第几个元素。★顺序是 (高, 宽, 通道)，不是 (宽, 高, 通道)！
        #   这是 OpenCV/numpy 的约定，写反了在正方形图上不会报错，在矩形图上才会炸 —— 很难查。
        # 【语法】int(...) 在这里是"取整"，因为 numpy 的 shape 元素是 numpy 整数类型，
        #   int() 转成普通 Python int，写进共享内存头部时更稳妥。
        if needed <= self._frame_writer.capacity_bytes:     # 装得下 → 直接返回（绝大多数情况）
            return
        # 【语法】`return` 不带值 = 提前结束函数并返回 None。这叫"卫语句(guard clause)"，
        #   把常见情况先挡掉，避免后面的代码再套一层 if 缩进。
        self.get_logger().warn(                            # 装不下 → 说明分辨率被改大了
            f"分辨率变化，重建共享内存: {frame.shape[1]}x{frame.shape[0]}"   # 注意 shape 顺序是 (高,宽,通道)
        )
        self._frame_writer.close()                         # 关旧段（含 unlink，把内核里的段删掉）
        self._frame_writer = SharedFrameWriter(needed)     # 用新容量重开一段
        # ⚠️ 重建瞬间，读者还连着旧段名——旧段已删，读者会读到 None 并靠 reconnect 自愈
        # 【知识点】这就是 SharedFrameReader 里那个 reconnect() 方法存在的理由。

    def _try_start_streaming(self, initial=False):
        """尝试启动取流。成功返回 True，失败返回 False（**绝不抛异常**）。

        【知识点】这个函数体现了常驻进程的三条纪律：
          ① 限流：不能让定时器每 5ms 就试一次开相机
          ② 先关后开：上一次可能是"半死不活"状态，不关干净会撞 device busy
          ③ fail-safe：任何异常都转成"返回 False"，绝不让整个节点崩掉

        【语法】参数 `initial=False` 是**默认参数**：不传时它就是 False。
          调用方可以写 _try_start_streaming() 或者 _try_start_streaming(True)。
          ⚠️ 默认参数在函数**定义时**求值一次（不是每次调用），所以别拿可变对象
          （[]、{}）当默认值 —— 那会变成"所有调用共享同一个对象"的经典坑。
          这里用的是不可变的 False，安全。
        """
        now = time.monotonic()                             # 单调时钟，量间隔可靠
        if not initial and now - self._last_retry_monotonic < self._retry_interval_s:
            return False                                   # 距上次重试不足 2s → 放弃本次（限流）
        # 【语法】and / or / not 的**短路求值**：左边已经能定结果时，右边根本不执行。
        #   这里 A and B 中若 A 为假（即 initial 为真），B 不会求值 —— 省掉一次比较。
        #   更重要的是：短路能用来安全地避免越界/空指针，例如
        #       if obj is not None and obj.x > 0
        #   若左边为假，右边不会执行，就不会出现 AttributeError。
        self._last_retry_monotonic = now                   # 记下本次尝试时刻

        try:
            self._camera.close()                           # 先彻底关干净（上次可能半死不活）
        except Exception:
            pass                                           # 清理失败也绝不抛异常，继续往下走
        # 【语法】try / except 基本形态：
        #       try:    可能抛异常的代码
        #       except 异常类型:  出事了怎么办
        #   `except Exception` 捕获 Exception 及其所有子类（绝大多数错误）。
        #   裸 `except:` 能捕获一切（包括 KeyboardInterrupt 和 SystemExit），
        #   会吞掉 Ctrl-C —— **永远不要写裸 except**。
        #   【语法】pass 是"什么都不做的语句"。Python 的代码块不能为空（不像 C 有 {}），
        #   所以需要占位时用 pass。这里表示"我知道可能出错，但故意不管它"。

        ok = False
        try:
            ok = bool(self._camera.start_streaming())      # 真去连相机：成功返回 True
        except Exception as exc:
            self.get_logger().error(f"相机启动异常 SN={self._sn or 'auto'}: {exc}")
            ok = False                                     # 驱动抛异常也算失败，不让 node 崩掉
        # 【语法】`except Exception as exc:` 里 as exc 把捕获到的**异常对象**绑到局部变量 exc，
        #   从而能在日志里打印出具体原因（不加 as 就只能知道"出错了"，不知道错在哪）。
        # 【语法】bool(x) 把任意值转成真/假。这里做**防御性转换**：
        #   万一驱动返回了 None 或 1 而不是 True/False，归一成真正的布尔值，
        #   这样下面的 if ok 行为可预期。

        if ok:
            self._streaming_ok = True                      # 标记取流正常
            self._last_frame_monotonic = time.monotonic()  # 重置看门狗计时（刚启动，别立刻判超时）
            self._last_camera_timestamp = None             # 清空上一帧时间戳（避免误判成"非新帧"）
            self._log_capabilities()                       # 打印 ready + 能力范围
            return True
        # 【知识点】★为什么必须重置看门狗计时？
        #   看门狗的逻辑是"距上次看到新帧超过 3 秒 → 重启相机"。刚启动时还没有任何帧，
        #   如果 _last_frame_monotonic 是上一次运行留下的旧值，就会**立刻**触发看门狗，
        #   形成"启动→马上被判定断流→再重启"的死循环。这是状态机里很容易漏掉的一步。

        self._streaming_ok = False
        if now - self._last_retry_log >= self._retry_interval_s:   # 日志也限流，别每 5ms 刷一条
            self._last_retry_log = now
            self.get_logger().error(
                f"Failed to start camera SN={self._sn or 'auto'}，"
                f"{self._retry_interval_s:.0f}s 后重试"
            )
        # 【语法】{self._retry_interval_s:.0f} 里的 `:.0f` 是 f-string 的**格式说明符**：
        #   `:` 后面跟格式规则。`.0f` = 定点小数、保留 0 位小数 → 2.0 显示成 "2"。
        #   常见的还有：`:.2f`（两位小数）、`:.3f`、`:,`（千分位）、`:.1%`（百分数）。
        return False

    def _on_timer(self):
        """定时器回调：每 1/fps 秒（默认 5ms）被 ROS 调用一次。**全文件的中心。**

        【知识点·ROS2】★这个回调在哪个线程跑？
          单线程 Executor（默认）下，**所有回调都在同一个线程** —— 也就是 rclpy.spin()
          所在的那个线程。推论有三条，都很重要：
            ① 这里如果阻塞（比如 time.sleep），订阅者回调、服务回调会**一起卡住**
            ② 这里和别的回调之间**不需要加锁**（同一线程天然串行执行）
            ③ 但相机驱动的后台取流线程是**另一个线程**，跟它共享的数据必须加锁
          如果换成 MultiThreadedExecutor，①③ 的结论都会变 —— 那时就需要给回调加锁了。

        【知识点】四次调用之间的状态靠 self 上的成员变量传递（_last_frame_monotonic、
          _last_camera_timestamp 等）。这就是"用实例变量保存跨调用状态"的典型用法。
        """
        now_mono = time.monotonic()                        # 本次回调开始时刻
        # 【知识点】★在回调开头取一次时间，整个回调都用它（而不是每次用时再取）。
        #   好处：逻辑内部看到的时间是**一致的**，不会出现"前半段判断用的是 t1、
        #   后半段时间戳用了 t2"这种微妙的不一致。这是实时/并发代码的常见习惯。

        # ── ① 当前没在取流 → 只做重试，这一拍不取帧 ──────────────────────
        if not self._streaming_ok:                         # ① 当前没在取流
            self._try_start_streaming()                    #    → 去重试（内部自带 2s 限流）
            return                                         #    → 本次结束
        # 【知识点】这里**没有**先试着取帧 —— 因为相机都没连上，取也取不到。
        #   直接 return 是"状态机"的写法：不同状态下，这一次 tick 只做该状态该做的事。

        # ── ② 看门狗：该有帧却没有 → 重启相机 ────────────────────────────
        if now_mono - self._last_frame_monotonic >= self._no_frame_timeout_s:
            # ② 看门狗：距上次拿到新帧已超过 3s
            self.get_logger().warn(
                f"超过 {self._no_frame_timeout_s:.0f}s 无新帧，重启相机"
            )
            self._streaming_ok = False                     #    标记停流
            self._try_start_streaming()                    #    立即重启相机
            return
        # 【知识点】★看门狗为什么必要？
        #   start_streaming() 返回 True 只代表"当时成功打开并开流"，**不代表永远有帧**。
        #   USB 线松了、供电不足、SDK 内部卡死 —— 句柄还在、_streaming_ok 还是 True，
        #   但数据不来了。这时只有"在一段时间内没看到新帧"才能发现异常。
        #
        # ★这叫"检测现象，而不是穷举原因"：
        #   "断线"有一万种表现，但它们的**共同现象只有一个：没有数据**。
        #   检测现象比枚举原因可靠得多 —— 这也是"拔了 USB 再插回去能自愈"的全部秘密：
        #   代码里根本没有"检测到拔线"这种逻辑，它只是发现没数据就重启。

        # ── ③ 取最新帧，并判断"是不是真的新帧" ───────────────────────────
        frame, camera_timestamp = self._camera.get_latest()  # ③ 取最新帧：(ndarray|None, ts|None)
        # 【语法】这是**解构赋值**（解包）：右边返回一个二元组 (frame, timestamp)，
        #   左边一次写出两个变量名，Python 按位置一一对应赋值。
        #   等价于：tmp = self._camera.get_latest(); frame = tmp[0]; camera_timestamp = tmp[1]
        #   这是 Python 很常用的写法，可读性远好于用下标。
        #   ⚠️ 左右元素个数必须一致，否则抛 ValueError。
        if frame is None or camera_timestamp == self._last_camera_timestamp:
            return                                         # ④ 没帧 / 还是同一帧 → 什么都不做
            #    ★关键：get_latest() 在新帧到来前一直返回同一个对象，
            #      必须靠"时间戳变了"判断是不是真新帧，否则会把同一帧重复发很多遍。
        # 【语法】★为什么写 `is None` 而不是 `== None`？
        #   `is` 比较的是"是不是同一个对象"（身份），`==` 比较的是"值是否相等"。
        #   None 在整个 Python 进程里只有一个实例，所以判断"有没有值"应该用 `is`：
        #     ① 语义正确：我们关心的是"它是不是 None 这个对象"
        #     ② 性能更好：is 比 == 快（不用调用 __eq__）
        #     ③ 更安全：有些自定义类型重载了 __eq__，`x == None` 可能返回非布尔值
        #   （numpy 数组 == None 会返回数组而不是布尔，写 == 就埋雷了）
        #
        # 【知识点】★这一行是全文件最容易忽略、但最重要的判断。
        #   为什么要去重？定时器是 5ms 一次，相机大约也是 5ms 一帧 —— 但**两者不同步**。
        #   假设相机实际 4.9ms 一帧、定时器严格 5ms：
        #       相机产出:  t=0    4.9   9.8   14.7  19.6  ...
        #       定时器:    t=0    5     10    15    20    ...
        #                         ↑     ↑     ↑     ↑
        #                 t=5 拿到的还是 4.9ms 那帧 → 同一帧被取到两次
        #   若不去重，同一张图会被发布两遍，后果：
        #     ・下游 YOLO 白算一遍（200fps 下这是最贵的浪费）
        #     ・帧序号前进但内容没变 → 下游的延迟统计错乱
        #
        # ⚠️ 用浮点 `==` 比较是"能用但脆弱"的写法：它成立的前提是相邻帧时间戳差
        #    （~5ms）远大于浮点精度（~1e-7s）。若将来相机返回回放时间戳、或精度到微秒，
        #    就会失效。更稳的做法是让驱动返回一个**自增帧号**而不是时间戳。
        self._last_camera_timestamp = camera_timestamp      #    是新帧：记下它的时间戳
        self._last_frame_monotonic = now_mono               #    刷新看门狗计时（有活干了）

        # ── ④ 发布：先写共享内存，再敲门铃（顺序不可颠倒）───────────────
        self._ensure_frame_writer(frame)                    # ⑤ 容量不够就重建共享段
        now = self.get_clock().now()                        #    ROS 时钟(可用仿真时间；与 time.time 不同)
        # 【知识点·时钟】这里特意换用 ROS 时钟，而不是 time.monotonic()：
        #   这个时间戳会写进共享内存、一路传到下游做**全链路延迟统计**，
        #   所以它必须是"和下游同一个时间基准"。ROS 时钟还能被仿真/回放覆写。
        #   而上面的看门狗用 monotonic，因为它只关心"过了多久"，不需要对外一致。
        sequence = self._frame_writer.write(                # ⑥ 写共享内存：seqlock 协议在内部完成
            frame,                                          #    要写的图（BGR ndarray）
            timestamp_ns=now.nanoseconds,                   #    纳秒时间戳写进共享内存头，供全链路延迟统计
            frame_id=self._frame_id,                        #    坐标系名(如 "camera")
            encoding="bgr8",                                #    编码名，消费者据此 reshape
        )
        # 【知识点·跨进程】★write() 返回的是**偶数序号**（0, 2, 4, 6 ...）。
        #   因为 seqlock 协议约定："奇数 = 正在写，偶数 = 写完了"。
        #   写方内部三步：① 把序号写成奇数（挂"施工中"牌）→ ② 整块拷贝像素
        #   → ③ 把序号改成偶数（换"已完工"牌）。读者只信偶数，所以完工信号必须最后发。
        # 【语法】now.nanoseconds 是**属性访问**（没有括号，不是方法）—— 直接读值。
        #   对比 self.get_clock() 有括号 = 调用方法拿到对象，再 .now() 调用方法，
        #   再 .nanoseconds 读属性。看清有没有括号，就知道是"拿东西"还是"做事"。
        notification = UInt64()                              # ⑦ 造一条门铃消息
        notification.data = sequence                         #    内容=本次完成序号（读者靠它判断"有没有新帧"）
        self._frame_pub.publish(notification)                #    发到 /camera/frame_ready
        #    ★顺序不可颠倒：必须先写共享内存、再敲门铃
        # 【知识点】★为什么顺序不能反？
        #   门铃里**不装图像**，只装"第几帧写好了"。读者收到门铃后，自己去共享内存取图。
        #   如果先敲门铃再写数据：读者被叫醒 → 跑去读共享内存 → 读到的还是**上一帧**
        #   （或者 seqlock 检测到"正在写"而返回 None）。表现就是"门铃响了但取不到图"，
        #   更糟的是可能把**陈旧帧当成新帧**用下去 —— 对位姿解算这种应用是灾难。
        # 【语法】消息对象的用法是：先构造 → 再给字段赋值 → 再 publish。
        #   UInt64() 构造出一个空的 UInt64 消息；.data 是它的字段（64 位无符号整数）。
        #   ROS2 的消息类都是这样"普通对象 + 属性"的风格。

        # ── ⑤ 周期性发布 CameraInfo（每 fps 帧 ≈ 1 秒一次）────────────────
        self._pub_count += 1                                 # ⑧ 发布计数 +1
        # 【语法】`+=` 是**增量赋值**，等价于 self._pub_count = self._pub_count + 1。
        #   同类还有 -= *= /= //= %= 等。
        if self._pub_count % int(max(self._fps, 1.0)) == 0:  #    每 fps 帧(≈1 秒)才发一次内参
            # 【语法】% 是**取模**（求余数）。a % b == 0 表示 a 能被 b 整除。
            #   这里用来做"每 N 次执行一次"的节流 —— 注意方式是"数到 N 就归零重来"，
            #   所以 _pub_count 会一直增长（理论上无限大，Python 整数没有溢出问题）。
            #   更省的写法是 _pub_count %= N，但那样计数就只表示"周期内的位置"了。
            info = CameraInfo()                              #    造 CameraInfo 消息
            info.header.stamp = now.to_msg()                 #    打时间戳
            # 【语法】info.header.stamp 是**嵌套属性**：CameraInfo 有个 header 字段，
            #   header 又有个 stamp 字段（类型是 builtin_interfaces/Time）。
            #   .to_msg() 把 ROS 的 Time 对象转成消息里用的 Time 类型（两者不是同一个类）。
            info.header.frame_id = self._frame_id            #    坐标系名
            info.height = frame.shape[0]                     #    高
            info.width = frame.shape[1]                      #    宽
            self._info_pub.publish(info)                     #    发布内参
            # ⚠️⚠️ 重要：这条 CameraInfo 是**空壳**。
            #   CameraInfo 的四个关键字段 —— k(3x3内参矩阵) / d(畸变系数) /
            #   r(校正矩阵) / p(投影矩阵) / distortion_model —— **一个都没填**，
            #   它们的默认值全是 0。
            #   所以 /camera/camera_info 上跑的是一个 K 全为 0 的占位符。
            #
            #   实际后果（当前整个项目的现状）：
            #     ・这个话题**没有任何订阅者**（全仓库查过，一个都没有）
            #     ・PnP 节点的内参来自**静态文件** src/pnp_solver_pkg/config/camera_info.yaml
            #     ・那个文件里的内容还是**大恒的旧标定**（camera_name: daheng_camera）
            #   → 结论：**相机的内参信息在这条链路上根本没有流动。**
            #     你标定完 charuco 之后结果不会自动生效，必须手动把 camera_info.yaml
            #     拷到 src/pnp_solver_pkg/config/ 再 colcon build。
            #
            #   想修的话有两条路：
            #     小修：本节点启动时读 camera_info.yaml，把 k/d/p/model 填进 CameraInfo 再发
            #     大修：PnP 改成订阅 /camera/camera_info，去掉静态 yaml
            #   现在的状态属于"留了接口但没接线"。

    def destroy_node(self):
        """节点销毁钩子：**覆盖(override)** 了 Node 基类的同名方法。

        【语法】方法覆盖：子类定义了父类已有的方法，父类的版本就被遮住。
          这里覆盖 Node.destroy_node，是为了在 ROS 收拾摊子之前，
          先把自己的硬件和共享内存清理干净。
          ⚠️ 覆盖之后**必须**调用 super().destroy_node()（最后一行），
          否则基类那部分清理不会执行 —— 这是覆盖方法最常见的 bug。
        """
        try:
            self._camera.close()               # 停流、关设备、释放句柄
        except Exception:
            pass                               # 退出路径不抛异常，保证进程干净退出
        self._frame_writer.close()             # ★必须调用：共享段不 unlink 会残留在内核里
        # 【知识点·跨进程】共享内存属于内核，**不随进程退出自动消失**。
        #   不 unlink 就会残留 /dev/shm/roi_camera_frame，占用内存直到重启。
        #   （代码里对残留有自愈逻辑：下次创建遇到 FileExistsError 会先删再建。）
        #   但**依赖自愈不是好习惯**，正常路径必须显式关闭 —— 这也是"谁 create 谁 unlink"纪律。
        super().destroy_node()                 # 交给基类做完剩下的清理


def main(args=None):
    """程序入口。

    【语法】args=None 是默认参数：命令行不传就用 None。
      rclpy.init(args=args) 接受 None 时会自己去读 sys.argv。
    """
    rclpy.init(args=args)                      # 初始化 ROS 上下文
    node = CameraNode()                        # 构造即开始工作(__init__ 里已启动相机 + 定时器)
    # ⚠️ 注意这一行在 try 外面。若构造抛异常，后面的 finally 根本执行不到 ——
    #    共享内存会泄漏、rclpy.shutdown() 也不会被调用。
    #    实践中触发概率低（相机驱动被设计成不抛异常、只返回 False），
    #    但 SharedFrameWriter 的构造是会抛的（容量非法、共享内存创建失败）。
    #    更稳的写法是：node = None; try: node = CameraNode(); ... finally: if node is not None: ...
    try:
        rclpy.spin(node)                       # 事件循环：阻塞，反复触发定时器/回调，直到 Ctrl-C
    except KeyboardInterrupt:
        pass                                   # Ctrl-C 是正常退出，不打堆栈
    # 【语法】KeyboardInterrupt 是**按下 Ctrl-C** 时 Python 抛出的异常（不是 Exception 的子类，
    #   而 Exception 的兄弟 —— 都继承自 BaseException）。
    #   所以上一处 `except Exception` 抓不到它，必须专门捕。
    #   这里的意思：Ctrl-C 属于"预期内的退出方式"，不做错误处理、直接往下走。
    finally:
        node.destroy_node()                    # 无论怎么退出都做清理
        if rclpy.ok():
            rclpy.shutdown()                   # 关闭 ROS 上下文
    # 【语法】try / except / finally 三件套的分工：
    #     try     ：正常流程
    #     except  ：出错时的分支（可以有多个，按类型匹配）
    #     finally ：**无论如何都会执行**（正常结束、抛异常、甚至 return 之前）
    #   finally 是"保证清理"的唯一可靠位置 —— 这就是它存在的意义。
    # 【语法】rclpy.ok() 返回 ROS 上下文是否还活着（没被 shutdown 过）。
    #   为什么要判断？因为如果上层已经 shutdown 了，再调一次会抛异常/报错。
    #   这类"调用前先检查状态"的写法，是处理全局资源的常见防御手段。


if __name__ == "__main__":                     # 直接用 python 跑本文件时也执行 main
    main()
# 【语法】★这个 if 是 Python 最经典的一行，值得彻底搞懂：
#   __name__ 是 Python 自动注入的**模块级变量**：
#     ・当文件被 **直接运行**（python camera_node.py）时，__name__ 是字符串 "__main__"
#     ・当文件被 **import**    （from camera_pkg.camera_node import ...）时，
#       __name__ 是模块名 "camera_pkg.camera_node"
#   于是这行的意思就是："只有我被直接运行时才调 main()"。
#
#   为什么需要它？因为 ROS2 的入口点（setup.py 里的 console_scripts）
#   写的是 `camera_node = camera_pkg.camera_node:main` —— 它是 **import 这个模块**
#   然后调用 main 函数，而不是"运行这个文件"。所以 `ros2 run` 时，
#   __name__ 不是 "__main__"，这个 if 不会触发，main 由 ROS 的启动器调用。
#   而你自己 `python camera_node.py` 调试时，它才会触发。
#   两种启动方式都工作，靠的就是这一行。
