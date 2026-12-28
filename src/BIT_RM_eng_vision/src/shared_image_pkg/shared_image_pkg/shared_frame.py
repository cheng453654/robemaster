"""基于 multiprocessing.shared_memory 的最新帧缓冲区（零拷贝跨进程传图核心）。

📌 为什么有这份文件？
    相机节点（camera_node / virtual_camera_node）要把每帧 960x720x3≈2MB 图像，
    交给检测/录制等【别的进程】处理。若走 ROS 消息(sensor_msgs/Image)传大图，
    每次都要序列化+多次拷贝，延迟和 CPU 都扛不住。于是：
      - 帧本体（像素数据）写进【操作系统共享内存】：谁都不拷，直接读写同一块物理内存；
      - ROS 上只发一个 8 字节的帧序号（/camera/frame_ready, UInt64）当"门铃"通知。

📌 本文件两个主角（角色分离）：
      SharedFrameWriter —— 生产者(相机)专用：唯一负责 create 和 unlink 共享段。
      SharedFrameReader —— 消费者专用：只按名字连接共享段，读取稳定快照。

📌 全文件最难的思想 —— seqlock(序号锁)无锁读写：
    写方和读方是不同进程、没有互斥锁。协议约定"奇数=正在写、偶数=写完了"，
    读方"拷前拷后各读一次序号"，两次一致且为偶数才认为拿到完整一帧，
    从而保证绝不读到"写了一半"的撕裂数据。
"""

# ---------------------------------------------------------------------------
# 导入区：本文件用到的标准库/第三方库（能力清单）
# ---------------------------------------------------------------------------
from __future__ import annotations  # 语法开关：类型注解默认在"定义那一刻立即求值"，会因引用未定义的类而报错；此句改为"惰性化(暂存成字符串，真正需要时才求值)"，从而允许前向引用。注：Python 3.14+ 默认已惰性(PEP 649)，此句多为跨版本统一行为的保险写法

import os  # 操作系统接口库（⚠️ 本文件实际未使用，历史遗留，删掉也不影响运行）
import struct  # 二进制"打包/解包"库：按格式串在 Python 值与内存字节之间互转
import time  # 时间工具：这里只用 time.sleep(0) 在重试时主动让出 CPU
from dataclasses import dataclass  # 自动为类生成 __init__ 等样板代码的装饰器
from multiprocessing import resource_tracker, shared_memory  # 多进程：shared_memory=开共享段；resource_tracker=共享资源回收管理器

import numpy as np  # 数值数组库：用 ndarray 承载图像、与共享段字节互相转换


# ---------------------------------------------------------------------------
# 常量①：共享段的"门牌号"与"门铃话题"
# ---------------------------------------------------------------------------
DEFAULT_SHM_NAME = "roi_camera_frame"  # 共享内存的全局唯一名字：Writer 用它 create，Reader 用同名 create=False 连上（名字=找到同一块内存的钥匙）
FRAME_TOPIC = "/camera/frame_ready"  # 门铃话题：帧写好后，生产者在 ROS 上发 UInt64 序号，消费者订阅它再"来取帧"


# ---------------------------------------------------------------------------
# 常量②：共享段头部（元数据）的格式约定 —— 前 96 字节的"快递单"
# ---------------------------------------------------------------------------
# 共享内存里只有裸字节，进程间不能直接放 Python 对象，所以必须在文件头就约定好
# "前 N 字节存什么、各占几字节"。Writer 按此写、Reader 按此读，谁也不能改规则。
MAGIC = b"ROIFRAME"  # 魔数：固定识别字节，Reader 先核对它，防止读到别的程序/残留数据
VERSION = 1  # 版本号：将来头部布局若改，版本+1，老程序读到 version!=1 就知道格式不兼容
# 固定长度头部，小端(<)。struct 用 '<' 时不自动做对齐填充，偏移就是顺序累加：
#   偏移 0  magic 8s     魔数 "ROIFRAME"
#   偏移 8  sequence Q   帧序号 —— seqlock 关键，8 字节对齐便于一次"原子"读写
#   偏移 16 version I    版本号
#   偏移 20 timestamp_ns Q  采集纳秒时刻
#   偏移 28 width I      图像宽(像素)
#   偏移 32 height I     图像高(像素)
#   偏移 36 channels I   通道数(1=灰度, 3=BGR)
#   偏移 40 step I       每行字节数 = width*channels，用于跨行边界校验
#   偏移 44 encoding 8s  编码名(如 bgr8)，定长字符串 + \0 补齐
#   偏移 52 frame_id 32s 坐标系帧名(如 camera)，定长字符串 + \0 补齐
#   偏移 84 data_size Q  像素总字节数(= height*step)
#   偏移 92 padding 4x   4 个纯占位字节，把头部凑到 96 字节(cache line 对齐)
HEADER = struct.Struct("<8sQIQIIII8s32sQ4x")  # 96 字节头部的"排版模板"；pack_into 按它写入，unpack_from 按它读出
SEQUENCE = struct.Struct("<Q")  # 只打包"序号"这单个 8 字节字段的小模板（便于只翻这一个字段、不重写整头）
SEQUENCE_OFFSET = 8  # 序号在头部里的字节偏移=8（恰是 8 的倍数 → 对齐地址，对齐的 8 字节读写可视为原子操作）
HEADER_SIZE = HEADER.size  # = 96：像素数据从偏移 96 开始，正好也是缓存行对齐（见 test：96 % 32 == 0）

# ---------------------------------------------------------------------------
# SharedFrame：读者手里的一"整帧"结果（不可变快照）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)  # 装饰器：自动生成 __init__；frozen=True 表示实例一旦创建不可再改（安全快照语义）
class SharedFrame:  # 定义"读者取回的一帧"的数据结构
    image: np.ndarray  # 字段①：像素数组（已被拷贝进读者私有内存，可放心用，不会随后被生产者覆盖）
    sequence: int  # 字段②：帧序号（一定是偶数 = 完整写好的一帧）
    timestamp_ns: int  # 字段③：采集时刻(纳秒)，用于全链路延迟统计
    frame_id: str  # 字段④：坐标系名（如 "camera"）
    encoding: str  # 字段⑤：图像编码名（如 "bgr8"）


# ---------------------------------------------------------------------------
# 工具函数：字符串 <-> 定长字节
# ---------------------------------------------------------------------------
def _encode_fixed(value, size):  # 把普通字符串转成"固定长度字节"（头部里用不到变长字符串）
    encoded = value.encode("ascii")  # 先按 ascii 编码成字节序列
    if len(encoded) >= size:  # 若内容本身就不短于 size，说明塞不进（还要留 1 字节给 \0）
        raise ValueError(f"字符串过长: {value!r}, max={size - 1}")  # 尽早报错，防止静默截断数据
    return encoded.ljust(size, b"\0")  # 右侧用 b"\0" 补齐到 size 字节 → 定长存储


def _decode_fixed(value):  # 反向：把头部读出的定长字节还原成字符串
    return value.split(b"\0", 1)[0].decode("ascii")  # 取第一个 \0 之前的部分(去掉填充)再解码成 str


# ---------------------------------------------------------------------------
# SharedFrameWriter：共享内存唯一所有者（负责创建与删除共享段）
# ---------------------------------------------------------------------------
class SharedFrameWriter:  # 生产者侧封装；全系统只允许一个 Writer 存在
    """共享内存唯一所有者；关闭时负责 unlink。

    📌 所有权纪律：共享内存属于内核、不随进程退出自动消失，必须显式 unlink 才会删除。
    因此规定"谁 create 谁负责 unlink"——只有 Writer 能删，Reader 只 create=False 连接、
    绝不 unlink，否则会出现"读者把作者的内存段删了"这类事故。
    """

    def __init__(self, capacity_bytes, name=DEFAULT_SHM_NAME):  # 构造：记录容量与名字，并立刻创建共享段
        self.name = str(name)  # 记住共享段名字（后续 open/close 要用）
        self.capacity_bytes = int(capacity_bytes)  # 记住像素容量上限（字节），用来校验每帧是否超限
        if self.capacity_bytes <= 0:  # 容量必须为正
            raise ValueError("capacity_bytes 必须大于 0")  # 非法容量立刻拒绝
        self._sequence = 0  # 内部序号游标：从 0 开始，偶数表示"写完的一帧"（0 本身代表"还没写过帧"）
        self._shm = self._create_segment()  # 真正向操作系统申请共享段（异常退出残留时先清理重建）

    def _create_segment(self):  # 创建共享段（含"残留段清理"处理）
        try:  # 先尝试正常创建
            return shared_memory.SharedMemory(  # 申请一段共享内存并返回句柄
                name=self.name,  # 用固定名字（全局唯一）
                create=True,  # create=True = 我来创建(并取得删除权)
                size=HEADER_SIZE + self.capacity_bytes,  # 段总大小 = 96 字节头部 + 像素容量
            )
        except FileExistsError:  # 若同名段已存在(上次进程异常退出留下的残留)，不能直接复用
            # 📌 残留段处理：残留的段格式未知/可能脏，稳妥做法是删掉重建
            stale = shared_memory.SharedMemory(name=self.name, create=False)  # 先以只读方式连上残留段
            stale.close()  # 关闭句柄（解除本进程映射）
            stale.unlink()  # unlink 删除该残留段（Writer 有权限，因为是它"接手"清理）
            return shared_memory.SharedMemory(  # 删干净后重新正常创建
                name=self.name,  # 名字不变
                create=True,  # 这次一定创建成功
                size=HEADER_SIZE + self.capacity_bytes,  # 头部 + 像素
            )

    def write(self, image, timestamp_ns, frame_id="camera", encoding="bgr8"):  # 写入一帧，返回本帧完成序号(偶数)
        """写一帧并发布完成序号。

        📌 seqlock 写协议(无锁，核心三步，顺序不可颠倒)：
          1) 先把头部 sequence 写成【奇数】writing_sequence —— 相当于挂上"施工中"牌；
          2) 再整块拷贝像素数据（只在"奇数期"改数据）；
          3) 最后把 sequence 覆写为【偶数】completed_sequence —— 换成"已完工"牌。
        之所以"完工信号必须最后发"，是因为读者只信"偶数=数据完整"：若先发偶数再填数据，
        读者会在数据没填完时误以为已完整。顺序反了协议就失效。
        """
        # ---- 第 0 步：入参校验，坏数据绝不写进共享段 ----
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:  # 必须是 numpy 数组且元素是 uint8
            raise TypeError("image 必须是 uint8 numpy.ndarray")  # 否则报类型错误
        if image.ndim == 2:  # 二维数组 = 单通道(灰度)图
            height, width = image.shape  # 解出高、宽（二维 shape 只有两个值）
            channels = 1  # 灰度通道数记为 1
        elif image.ndim == 3:  # 三维数组 = 多通道(彩色)图
            height, width, channels = image.shape  # 依次解出高、宽、通道数
        else:  # 其它维度(如 4D batch)这里不支持
            raise ValueError(f"不支持的图像维度: {image.shape}")  # 报错并附上实际 shape 便于排查
        if channels not in (1, 3):  # 只允许 1(灰度)或 3(BGR)通道
            raise ValueError(f"不支持的通道数: {channels}")  # 其它通道数(如 RGBA=4)拒绝

        contiguous = np.ascontiguousarray(image)  # 确保数组底层内存连续：只有连续内存才能被整块无缝隙拷贝
        data_size = int(contiguous.nbytes)  # 像素总字节数 = 元素个数 × 每元素字节(=height*width*channels*1)
        if data_size > self.capacity_bytes:  # 若超容量
            raise ValueError(  # 报错，防止越界写坏共享段
                f"图像超过共享内存容量: {data_size} > {self.capacity_bytes}"  # 附上实际与上限，方便调大容量
            )
        step = int(width * channels)  # 每行字节数：写给读者做跨行一致性校验用

        # ---- seqlock 第 1 步：算出本次要用的两个序号 ----
        completed_sequence = self._sequence + 2  # 本次"完成序号"=偶数(每次 +2，保持偶数序列 0,2,4,...)
        writing_sequence = completed_sequence - 1  # 对应的"写中序号"=奇数(偶数-1)

        # ---- seqlock 第 2 步：一次性把整块头部(96 字节)压进共享段开头 ----
        HEADER.pack_into(  # 按 HEADER 模板，把 12 个值写入共享段缓冲的指定位置
            self._shm.buf,  # 第 1 参：目标 = 共享段的字节缓冲(可像 bytearray 一样读写)
            0,  # 第 2 参：从偏移 0 开始写（覆盖整个头部）
            MAGIC,  # 第 3 参：魔数
            writing_sequence,  # 第 4 参：序号此时先落【奇数】，读者看到它就知道"别读"
            VERSION,  # 第 5 参：版本号
            int(timestamp_ns),  # 第 6 参：纳秒时间戳(转 int 保证可打包)
            int(width),  # 第 7 参：宽
            int(height),  # 第 8 参：高
            int(channels),  # 第 9 参：通道数
            step,  # 第 10 参：每行字节数
            _encode_fixed(encoding, 8),  # 第 11 参：编码名 → 8 字节定长
            _encode_fixed(frame_id, 32),  # 第 12 参：帧名 → 32 字节定长
            data_size,  # 第 13 参：像素总字节数
        )
        # ---- seqlock 第 3 步：整块拷贝像素数据（此刻序号仍是奇数，读者不会来读）----
        self._shm.buf[HEADER_SIZE:HEADER_SIZE + data_size] = memoryview(contiguous).cast("B")  # 把 numpy 连续内存整段写入共享段像素区（切片赋值的右侧被转成字节视图；这一步无中间 Python 拷贝）
        # ---- seqlock 第 4 步：把序号改成【偶数】= 宣告"本帧完整可用了" ----
        SEQUENCE.pack_into(self._shm.buf, SEQUENCE_OFFSET, completed_sequence)  # 只更新第 8 字节处的序号字段（不重写整头，最小化写面）
        self._sequence = completed_sequence  # 推进内部游标到本次完成序号，准备下一帧
        return completed_sequence  # 返回该完成序号：调用方会把它作为 UInt64 发到 /camera/frame_ready 当门铃

    def close(self):  # 释放并删除共享段（Writer 专属职责，进程退出前务必调用）
        if self._shm is None:  # 若句柄已被清空(已 close 过)，直接返回
            return  # 幂等：重复 close 不报错
        shm = self._shm  # 先取出句柄引用（避免下面的置 None 影响局部使用）
        self._shm = None  # 把成员置 None，标记"已关闭"
        shm.close()  # 解除本进程对共享段的映射（关闭句柄）
        try:  # 尝试删除共享段
            shm.unlink()  # unlink = 真正从内核删除该段（需要创建权）
        except FileNotFoundError:  # 若段已被别人删掉/不存在
            pass  # 忽略：这属于"清理干净的正常情况"，不需要报错


# ---------------------------------------------------------------------------
# SharedFrameReader：消费者侧（只读，永不 unlink）
# ---------------------------------------------------------------------------
class SharedFrameReader:  # 封装"按名字连接共享段 + 读取稳定快照"
    """按需连接共享段，每次返回一份不会被生产者覆盖的稳定快照。

    📌 隔离来自"读时拷贝"：read_latest 会把像素拷进本进程私有数组再返回，
    所以生产者随后立刻写下一帧，也不会改坏读者手里这一份。
    """

    def __init__(self, name=DEFAULT_SHM_NAME, unregister_tracker=True):  # 构造：只记名字与开关，不立即连接
        self.name = str(name)  # 记住要连的共享段名字
        self._unregister_tracker = bool(unregister_tracker)  # 是否执行 resource_tracker 规避处理(默认开)
        self._shm = None  # 句柄初始为空 → 懒连接：第一次 read_latest 时才真正去连

    def _connect(self):  # 连接共享段；Writer 还没启动时优雅返回 False
        if self._shm is not None:  # 若已经连着，无需重复连接
            return True  # 直接算成功
        try:  # 尝试连接
            shm = shared_memory.SharedMemory(name=self.name, create=False)  # create=False = 只"打开/附加"，不创建不拥有
        except FileNotFoundError:  # 段还不存在(生产者还没启动或已删)
            return False  # 返回 False，调用方按"暂时无帧"处理
        if self._unregister_tracker:  # 若开了规避开关
            # 📌 Python 3.10 的坑：resource_tracker 会追踪本进程创建的所有共享内存，
            # 并在进程退出时把它们全部 unlink；但读者创建的段是别的进程(Wrier)的，
            # 若读者被追踪，进程退出时就会误删作者的段。下面这行把它从追踪名单里除名。
            resource_tracker.unregister(shm._name, "shared_memory")  # 取消对该段的自动回收追踪（规避误删 bug）
        self._shm = shm  # 连接成功，保存句柄供后续读写
        return True  # 返回成功

    def _disconnect(self):  # 断开连接：只关自己句柄，绝不 unlink 共享段
        if self._shm is not None:  # 有句柄才需要关
            self._shm.close()  # 解除本进程映射（读者无删除权，这里没有 unlink）
            self._shm = None  # 清空句柄

    def read_latest(self, max_retries=8):  # 读最新一帧；生产者可能在写，靠 seqlock 乐观重试保证完整
        """读取最新稳定帧（核心：读前序号 + 拷贝 + 读后序号三重校验）。

        📌 seqlock 读协议：
          ① 读头部 sequence_before；
          ② 拷贝像素到私有数组；
          ③ 再读一次 sequence_after。
        若 seq_before 是奇数(正在写) → 重试；若 seq_after 与 seq_before 不一致
        (拷贝期间被生产者完整写过一帧) 或 seq_after 是奇数(拷贝期间写端才开工)
        → 重试。只有前后两次读到同一个【偶数】，才说明拷贝期间写端从未动过数据，
        这一帧才完整可信。返回 None 表示"本次取不到稳定帧"。
        """
        if not self._connect():  # 先确保已连接；连不上(无生产者)
            return None  # 直接返回"无帧"
        # 📌 这里的 for 循环就是"乐观重试"：正常情况下第一次就成功，只有撞上写端才多试几次
        for _ in range(max_retries):  # 最多尝试 max_retries(=8) 次
            try:  # 尝试读头部
                values = HEADER.unpack_from(self._shm.buf, 0)  # 从共享段偏移 0 读出 96 字节头部，解成 12 个值
            except (TypeError, ValueError):  # 若读失败(缓冲不可用/尺寸异常)
                self._disconnect()  # 断开旧句柄(可能失效)
                return None  # 返回无帧，让上层稍后重试
            (  # 把 12 个解出的值按顺序赋值给命名变量
                magic,  # 魔数
                sequence_before,  # 序号①：本次读取开始时头部里的序号
                version,  # 版本号
                timestamp_ns,  # 纳秒时间戳
                width,  # 宽
                height,  # 高
                channels,  # 通道数
                step,  # 每行字节数
                encoding_raw,  # 定长字节形式的编码名
                frame_id_raw,  # 定长字节形式的帧名
                data_size,  # 像素总字节数
            ) = values  # 一次性解包

            # ①a：写中检测 —— 奇数序号 = 生产者正在写，让出 CPU 后重试
            if sequence_before & 1:  # 按位与 1：最低位为 1 即奇数
                time.sleep(0)  # 让出 CPU 一次，给写端机会把帧写完
                continue  # 进入下一轮重试
            # ①b：合法性检测 —— 不是我们写的格式 / 还没写过完整帧(0)
            if magic != MAGIC or version != VERSION or sequence_before == 0:  # 魔数或版本对不上，或序号为 0
                time.sleep(0)  # 也让出 CPU（通常生产者马上会写入）
                continue  # 重试
            # ①c：尺寸一致性校验 —— 防止读到"只写了一半头部"的自相矛盾值
            expected_size = int(height * step)  # 按头部声明的 height*step 反推应有字节数
            if (  # 任一条件异常都说明头部是撕裂/非法的，稳妥地直接放弃本帧
                width <= 0  # 宽必须为正
                or height <= 0  # 高必须为正
                or channels not in (1, 3)  # 通道必须是 1 或 3
                or step != width * channels  # 声明的行字节数必须等于 宽×通道（防串位）
                or data_size != expected_size  # 声明的总字节数必须等于 高×行字节（防半写头）
                or HEADER_SIZE + data_size > self._shm.size  # 像素区不得越过共享段实际大小(防越界)
            ):
                return None  # 头部自相矛盾 → 判断为不可信，本次返回无帧
            # ②：把像素数据【拷贝】进本进程私有数组
            flat = np.empty(data_size, dtype=np.uint8)  # 新建私有数组(大小=像素字节数)——这就是"快照隔离"的载体
            flat[:] = np.frombuffer(  # 从共享段缓冲中读出 data_size 字节填入 flat（这一步是真实拷贝）
                self._shm.buf,  # 数据源 = 共享段字节缓冲
                dtype=np.uint8,  # 以 uint8 解读
                count=data_size,  # 只取 data_size 个字节
                offset=HEADER_SIZE,  # 从偏移 96 起(跳过头部，直奔像素区)
            )
            # ③：回读序号 —— 验证拷贝期间写端是否动过手
            sequence_after = SEQUENCE.unpack_from(  # 只解第 8 字节处的序号字段
                self._shm.buf, SEQUENCE_OFFSET  # 来源共享段、偏移 8
            )[0]  # unpack_from 返回元组，取第 0 个即序号
            if sequence_before != sequence_after or sequence_after & 1:  # 序号变了(被完整写过)或现在是奇数(写端正开工)
                time.sleep(0)  # 拷贝结果可能撕裂，让出 CPU
                continue  # 重试，直到拿到稳定帧或耗尽次数
            # ③后：到这里 = 拷贝期间写端全程没动数据 → 快照一定完整
            if channels == 1:  # 灰度图
                image = flat.reshape(height, width)  # 把一维字节还原成 (高, 宽) 二维数组
            else:  # 彩色图(channels==3)
                image = flat.reshape(height, width, channels)  # 还原成 (高, 宽, 通道) 三维数组
            return SharedFrame(  # 组装并返回一帧稳定快照
                image=image,  # 像素数组(已私有化，安全)
                sequence=int(sequence_after),  # 序号(转 int)
                timestamp_ns=int(timestamp_ns),  # 时间戳
                frame_id=_decode_fixed(frame_id_raw),  # 帧名：定长字节 → 字符串
                encoding=_decode_fixed(encoding_raw),  # 编码名：定长字节 → 字符串
            )
        return None  # 循环耗尽仍没拿到稳定帧 → 本次返回无帧（上层当"没新帧"处理，绝不返回坏图）

    def reconnect(self):  # 断开并重连：生产者也重启/换了新段后由调用方调用，实现"断线自愈"
        self._disconnect()  # 先断开旧句柄
        return self._connect()  # 再用同一名字连新段

    def close(self):  # 释放读者句柄（注意：读者从不 unlink 共享段）
        self._disconnect()  # 只关句柄，把共享段本身留给 Writer 处理
