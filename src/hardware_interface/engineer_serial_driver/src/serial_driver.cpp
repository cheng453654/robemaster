#include "engineer_serial_driver/serial_driver.hpp"

#include <cmath>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

namespace
{
// 启动前清空内核串口收发缓存，避免上一次残留的半帧/旧帧被当成
// 本次数据。打开失败时只返回 false，由后面的 SerialDriver 正常报错。
bool flush_serial_buffers(const std::string& device)
{
    const int fd = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        return false;
    }
    ::tcflush(fd, TCIOFLUSH);
    ::close(fd);
    return true;
}
}  // namespace

/**
 * engineer_serial_driver —— RM 机械臂串口通信节点
 *
 * 作用：ROS 2 话题 <-> 串口二进制协议 的双向桥。
 *
 *   ROS -> 硬件：
 *     /cmd_gimbal (control_interfaces/msg/CommandGimbal)
 *       -> SendData() 组包
 *       -> 串口字节
 *
 *   硬件 -> ROS：
 *     串口字节
 *       -> ReceiveData() / parseBuffer() / parseFrame()
 *       -> /state_gimbal (control_interfaces/msg/CommandGimbal)
 *
 * 串口帧（固定 34 字节，多字节字段小端；CRC16 也是小端）：
 *
 *   偏移  长度  内容
 *   0     1     SOF = 0xA5
 *   1     2     data_length = 26（flags 2B + q[6] 24B）
 *   3     1     CRC8（覆盖字节 0..2；SHT75/poly 0x31/init 0x00）
 *   4     2     cmd_id（下行 0x0401：上位机->机械臂；
 *                      上行 0x0402：机械臂->上位机）
 *   6     2     flags（bit0：夹爪状态 0=张开 1=夹紧；其余位保留 0）
 *   8     24    float q[6]（6 轴 URDF 关节角，单位 rad）
 *   32    2     CRC16（覆盖字节 0..31；poly 0xA001/init 0xFFFF/小端）
 *
 *   payload_length_ = 26（flags 2B + q 24B）
 *   overhead_length_ = 8（SOF 1 + data_length 2 + CRC8 1 + cmd_id 2 + CRC16 2）
 *   合计 34 字节。
 *
 * 参数（见 getParams()）：
 *   device_name     串口设备，配置里当前是 /tmp/ttyUSB0
 *   baudrate        波特率，默认 115200
 *   payload_length  有效载荷长度，默认 26
 *   serial_delay    每轮收发后的延时（ms），默认 5
 *   state_pub_rate  定时发布 /state_gimbal 的频率（Hz），默认 20
 *   debug           打印每一帧原始字节
 *
 * 线程模型：
 *   SendData()    独立线程，按 serial_delay 周期持续发送最新一帧
 *   ReceiveData() 独立线程，阻塞读串口，解析后更新 receive_data_
 *   receive_timer_ ROS 定时器，按 state_pub_rate 发布 /state_gimbal
 *
 * 注意：
 *   - SendData 会不断重发“最后一帧”；上层停止更新时，执行机构会继续
 *     按最后位置运动，当前没有软件 watchdog。
 *   - 两个线程都是 while(true)，析构函数没有 join，进程退出时依赖系统回收。
 *   - receive_msg_ 在两个线程启动之后才初始化，存在极小的启动竞态。
 *   - /state_gimbal 目前实际有两处发布：ReceiveData 每轮一次，以及
 *     receive_timer_ 定时一次；代码保留了重复发布。
 */
namespace engineer_serial_driver
{
RMSerialDriver::RMSerialDriver(const rclcpp::NodeOptions &options)
            : Node("engineer_serial_driver", options),
              owned_ctx_{new IoContext(2)},
              serial_driver_{new drivers::serial_driver::SerialDriver(*owned_ctx_)} {
        RCLCPP_INFO(this->get_logger(), "Start RMSerialDriver!");

        // 读取串口参数并构造 SerialPortConfig
        // （设备名、波特率、payload 长度、发送间隔、调试开关）
        this->getParams();

        // 订阅 ros2_control 硬件接口发来的关节命令。
        // 回调只保存最新命令，真正的串口发送在 SendData() 线程里做。
        // subscriber
        cmd_gimbal_sub_ = this->create_subscription<control_interfaces::msg::CommandGimbal>(
            "cmd_gimbal", 10,
            std::bind(&RMSerialDriver::cmdGimbalCallback, this, std::placeholders::_1));

        // 发布串口回传的关节状态给 ros2_control 硬件接口。
        // ReceiveData() 每轮也会直接发布一次；这里的定时器是另一个发布路径。
        // publisher
        state_gimbal_pub_ = this->create_publisher<control_interfaces::msg::CommandGimbal>(
            "state_gimbal", 10);
        receive_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(state_pub_rate_ > 0 ? static_cast<int>(1000.0 / state_pub_rate_) : 1000),
            [this]() {
                if (this->receive_msg_ && has_received_state_) {
                    state_gimbal_pub_->publish(*this->receive_msg_);
                }
            });

        // 安全门控：默认不发送下行命令。人工确认规划后调用
        //   ros2 service call /engineer_serial_driver/set_send_enable
        //     std_srvs/srv/SetBool "{data: true}"
        // 才会开始向机械臂发 /cmd_gimbal 对应的帧。
        send_enable_service_ = this->create_service<std_srvs::srv::SetBool>(
            "~/set_send_enable",
            [this](
                const std::shared_ptr<std_srvs::srv::SetBool::Request> request,
                std::shared_ptr<std_srvs::srv::SetBool::Response> response) {
                manual_send_enable_ = request->data;
                response->success = true;
                response->message = request->data
                    ? "send enabled" : "send disabled";
                RCLCPP_WARN(this->get_logger(),
                    "串口手动门控已%s",
                    request->data ? "打开" : "关闭");
            });
        RCLCPP_INFO(this->get_logger(),
            "串口下行默认关闭；arm_controller 执行轨迹时自动打开，"
            "也可调用 /engineer_serial_driver/set_send_enable 手动打开");

        // 串口健康状态：/serial_ok (Bool)，/serial_error (String)
        serial_ok_pub_ = this->create_publisher<std_msgs::msg::Bool>(
            "serial_ok", 10);
        serial_error_pub_ = this->create_publisher<std_msgs::msg::String>(
            "serial_error", 10);
        health_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(1000),
            std::bind(&RMSerialDriver::check_health, this));

        // MoveIt 点 Execute 时，move_group 会向 arm_controller 的
        // FollowJointTrajectory action 发目标。监听它的隐藏状态话题，
        // 有 ACCEPTED/EXECUTING 就自动打开串口下行；执行结束后自动关闭。
        arm_status_sub_ = this->create_subscription<action_msgs::msg::GoalStatusArray>(
            "/arm_controller/follow_joint_trajectory/_action/status", 10,
            [this](const action_msgs::msg::GoalStatusArray::SharedPtr msg) {
                bool active = false;
                for (const auto& st : msg->status_list) {
                    if (st.status == action_msgs::msg::GoalStatus::STATUS_ACCEPTED ||
                        st.status == action_msgs::msg::GoalStatus::STATUS_EXECUTING) {
                        active = true;
                        break;
                    }
                }
                action_active_ = active;
            });

        // 夹爪 open/close 走 hand_controller 的 GripperCommand，不经过
        // arm_controller；执行它时也要打开串口下行。
        hand_status_sub_ = this->create_subscription<action_msgs::msg::GoalStatusArray>(
            "/hand_controller/gripper_cmd/_action/status", 10,
            [this](const action_msgs::msg::GoalStatusArray::SharedPtr msg) {
                bool active = false;
                for (const auto& st : msg->status_list) {
                    if (st.status == action_msgs::msg::GoalStatus::STATUS_ACCEPTED ||
                        st.status == action_msgs::msg::GoalStatus::STATUS_EXECUTING) {
                        active = true;
                        break;
                    }
                }
                hand_action_active_ = active;
            });

        // 打开串口并启动发送/接收两个后台线程。
        // 打开失败时节点仍然存在（会打印错误），但不会收发数据；
        // 上层可以继续运行，只是 /state_gimbal 不会更新。
        // open serial
        try {
            if (flush_on_start_) {
                if (flush_serial_buffers(device_name_)) {
                    RCLCPP_INFO(this->get_logger(),
                        "启动前已清空串口缓存: %s", device_name_.c_str());
                } else {
                    RCLCPP_WARN(this->get_logger(),
                        "串口缓存清理失败（设备还不可用？）: %s",
                        device_name_.c_str());
                }
            }
            serial_driver_->init_port(device_name_, *device_config_);
            if (!serial_driver_->port()->is_open()) {
                serial_driver_->port()->open(); // 打开串口
                if(serial_driver_->port()->is_open()){
                    RCLCPP_INFO(this->get_logger(), "\033[1m Serial port %s is open! \033[0m", device_name_.c_str());
                }
                // 发送线程：不断把最新 send_data_ 组包发出去
                send_thread_ = std::thread(&RMSerialDriver::SendData, this);
                // 接收线程：阻塞读串口，解析后更新 receive_data_
                receive_thread_ = std::thread(&RMSerialDriver::ReceiveData, this);
            }
        } catch (const std::exception &ex) {
            RCLCPP_ERROR(this->get_logger(), "Error sending serial data: %s - %s", device_name_.c_str(), ex.what());
        }
        // 初始化收发缓存和状态消息。
        // 注意：两个线程在上面已经启动，所以这里和线程首次访问之间
        // 存在极小的启动竞态；正常运行时会很快被覆盖。
        this->send_data_ = Data();
        this->receive_data_ = Data();
        receive_msg_ = std::make_shared<control_interfaces::msg::CommandGimbal>();

}
void RMSerialDriver::mark_bad(const std::string& reason)
{
    bad_frames_++;
    {
        std::lock_guard<std::mutex> lock(health_mutex_);
        last_error_ = reason;
    }
    RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "串口异常帧：%s（累计 bad=%lu, good=%lu）",
        reason.c_str(),
        static_cast<unsigned long>(bad_frames_.load()),
        static_cast<unsigned long>(good_frames_.load()));
}

void RMSerialDriver::check_health()
{
    const auto now = std::chrono::steady_clock::now();
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        now.time_since_epoch()).count();
    const int64_t last = last_valid_ns_.load();
    const int64_t timeout_ns = static_cast<int64_t>(frame_timeout_ * 1e9);

    const bool ok = last > 0 && (now_ns - last) <= timeout_ns;
    std::string reason;
    {
        std::lock_guard<std::mutex> lock(health_mutex_);
        if (!ok) {
            if (last == 0) {
                reason = "还没有收到任何合法上行帧";
            } else {
                reason = "超过 " + std::to_string(frame_timeout_) +
                         " s 没有合法上行帧";
            }
            reason += "（good=" + std::to_string(good_frames_.load()) +
                      ", bad=" + std::to_string(bad_frames_.load()) + "）";
            last_error_ = reason;
        } else {
            reason = "normal";
        }
    }

    if (!ok) {
        RCLCPP_ERROR_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "串口异常：%s", reason.c_str());
    } else if (!last_health_ok_) {
        RCLCPP_INFO(this->get_logger(), "串口已恢复：合法上行帧正常");
    }
    last_health_ok_ = ok;

    std_msgs::msg::Bool ok_msg;
    ok_msg.data = ok;
    serial_ok_pub_->publish(ok_msg);
    std_msgs::msg::String err_msg;
    err_msg.data = reason;
    serial_error_pub_->publish(err_msg);
}

RMSerialDriver::~RMSerialDriver() {
    // 两个线程目前都是 while(true)，没有退出标志，所以这里不能 join；
    // 进程退出时由操作系统回收线程。
    // if (receive_thread_.joinable()) {
    //     receive_thread_.join();
    // }

    if (serial_driver_->port()->is_open()) {
        serial_driver_->port()->close();
    }

    if (owned_ctx_) {
        owned_ctx_->waitForExit();
    }
}

/**
 * @brief 读取串口相关参数并构造 SerialPortConfig
 *
 * 参数：
 *   device_name     串口设备路径。代码默认 /dev/ttyUSB0；
 *                   实际配置见 config/serial_driver.yaml（当前 /tmp/ttyUSB0）。
 *   baudrate        波特率，默认 115200。
 *   payload_length  有效载荷字节数，默认 26：
 *                     2(flags) + 6×4(q) = 26。
 *                   协议改动时要同步修改这个值。
 *   serial_delay    发送/接收线程每轮结束后的 sleep 时间，单位 ms，默认 5。
 *   state_pub_rate  定时发布 /state_gimbal 的频率，单位 Hz，默认 20。
 *   debug           true 时打印每一帧原始十六进制字节。
 *
 * 串口固定配置：无流控、无校验、1 停止位（8 数据位由 SerialPortConfig 默认）。
 * 帧头/帧尾/CRC 的长度由头文件里的 overhead_length_=6 表示，不在参数里。
 */
void RMSerialDriver::getParams()
{
    using FlowControl = drivers::serial_driver::FlowControl;
    using Parity = drivers::serial_driver::Parity;
    using StopBits = drivers::serial_driver::StopBits;

    // 固定串口电气参数：无流控、无奇偶校验、1 个停止位
    auto fc = FlowControl::NONE;
    auto pt = Parity::NONE;
    auto sb = StopBits::ONE;

    try{
        // 打印收发原始字节
        debug_ = this->declare_parameter("debug", false);
        // 打开串口前清空内核收发缓存
        flush_on_start_ = this->declare_parameter("flush_on_start", true);
        // 串口设备路径
        device_name_ = this->declare_parameter("device_name", "/dev/ttyUSB0");
        // /state_gimbal 定时发布频率（Hz）
        state_pub_rate_ = this->declare_parameter("state_pub_rate", 20.0);
        // 波特率
        baudrate_ = this->declare_parameter("baudrate", 115200);
        // 有效载荷长度（flags 2B + 6 关节 24B）
        payload_length_ = this->declare_parameter("payload_length", 26);
        // 收发线程每轮延时（ms）
        serial_delay_ = this->declare_parameter("serial_delay", 5);
        // 手动门控初始值；自动门控由 arm_controller 的 action 状态控制
        manual_send_enable_ = this->declare_parameter("send_enable", false);
        // 超过这个时间没有合法上行帧，就报串口异常
        frame_timeout_ = this->declare_parameter("frame_timeout", 1.0);
    }
    catch(const std::exception& e){
        RCLCPP_ERROR(this->get_logger(), "Error occurred while declaring parameters: %s", e.what());
    }
    // 串口配置：波特率 + 无流控/无校验/1 停止位
    device_config_ =
                std::make_unique<drivers::serial_driver::SerialPortConfig>(baudrate_, fc, pt, sb);
}
/**
 * @brief /cmd_gimbal 回调：把 ros2_control 发来的最新命令存到 send_data_
 *
 * 这里不做串口发送，只更新共享缓存；SendData() 线程会在下一个周期
 * 读取 send_data_ 并组包。用 send_data_mutex_ 防止回调和发送线程同时
 * 读写同一份 Data。
 */
void RMSerialDriver::cmdGimbalCallback(const control_interfaces::msg::CommandGimbal::SharedPtr msg)
{
    // 调试模式：打印收到的消息（mode/v_x/v_y 仅为 ROS 消息兼容字段）
    if(debug_){
        RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "ROS /cmd_gimbal: mode=%d, effort=%d, joints=[%f, %f, %f, %f, %f, %f], v=[%f, %f]",
                    msg->mode, msg->effort, msg->joint1, msg->joint2, msg->joint3, 
                    msg->joint4, msg->joint5, msg->joint6, msg->v_x, msg->v_y);
    }
    
    // 先拷到局部变量，再在锁内整体替换，减少锁持有时间
    Data temp_send_data;
    temp_send_data.mode = msg->mode;
    temp_send_data.effort = msg->effort;
    temp_send_data.joint1 = msg->joint1;
    temp_send_data.joint2 = msg->joint2;
    temp_send_data.joint3 = msg->joint3;
    temp_send_data.joint4 = msg->joint4;
    temp_send_data.joint5 = msg->joint5;
    temp_send_data.joint6 = msg->joint6;
    temp_send_data.v_x = msg->v_x;
    temp_send_data.v_y = msg->v_y;
    
    // 使用互斥锁保护共享数据访问
    {
    std::lock_guard<std::mutex> lock(send_data_mutex_);
    this->send_data_ = temp_send_data;
    }
}

/**
 * @brief 串口发送线程：把最新 send_data_ 打包并通过串口发出
 *
 * 发送帧固定 34 字节（多字节字段小端，CRC16 小端）：
 *   [0]      0xA5                   SOF
 *   [1..2]   data_length = 26       flags 2B + q[6] 24B
 *   [3]      CRC8                   覆盖字节 0..2
 *   [4..5]   cmd_id = 0x0401        下行：上位机 -> 机械臂
 *   [6..7]   flags                  2 字节，bit0=夹爪(0开/1夹)，其余保留 0
 *   [8..31]  q[6]                   6 × float32，URDF 关节角（rad）
 *   [32..33] CRC16                  覆盖字节 0..31
 *
 * 行为：
 *   - 每个循环先从 send_data_ 复制一份（加锁），然后组包发送；
 *   - 发送后 sleep(serial_delay_)；
 *   - 由于没有“新帧”判断，即使上层没有更新命令，也会持续重发最后一帧；
 *     这意味着执行机构在通信正常时会一直保持最后位置，没有软件 watchdog。
 *
 * 注意：新协议只有 flags.bit0 表示夹爪状态；ROS 消息里的 mode、v_x、v_y
 * 不再进入串口帧（保留字段仅为消息兼容）。
 */
void RMSerialDriver::SendData()
{
    bool flag = true;
    bool was_enabled = false;
    while(true){
        if (!(manual_send_enable_ || action_active_ || hand_action_active_)) {
            if (was_enabled) {
                RCLCPP_WARN(this->get_logger(), "串口下行已暂停，等待 Plan & Execute");
                was_enabled = false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(serial_delay_));
            continue;
        }
        if (!was_enabled) {
            RCLCPP_INFO(this->get_logger(), "串口下行已使能");
            was_enabled = true;
        }
        // 发送串口消息
        try{
            // 在互斥锁保护下读取发送数据（复制一份，减少锁的持有时间）
            Data current_send_data;
            {
                std::lock_guard<std::mutex> lock(send_data_mutex_);
                current_send_data = this->send_data_;
            }

            // 组包：SOF + data_length + CRC8 + cmd_id + payload + CRC16
            // 多字节字段按固件要求使用小端。
            Packet packet;
            packet.push_back(0xA5);                      // [0] SOF
            PacketSerializer::write_u16_le(
                packet, static_cast<uint16_t>(payload_length_)); // [1..2] data_length
            packet.push_back(crc8::Get_CRC8_Check_Sum(
                packet.data(), packet.size(), 0x00));    // [3] CRC8(0..2)
            PacketSerializer::write_u16_le(packet, 0x0401); // [4..5] 下行 cmd_id
            // [6..7] flags：2 字节小端，只有 bit0 表示夹爪状态
            uint16_t flags = current_send_data.effort ? 1 : 0;
            PacketSerializer::write_u16_le(packet, flags);
            // [8..31] 6 个关节角（float32 小端，单位 rad）
            PacketSerializer::write_float_le(packet, current_send_data.joint1);
            PacketSerializer::write_float_le(packet, current_send_data.joint2);
            PacketSerializer::write_float_le(packet, current_send_data.joint3);
            PacketSerializer::write_float_le(packet, current_send_data.joint4);
            PacketSerializer::write_float_le(packet, current_send_data.joint5);
            PacketSerializer::write_float_le(packet, current_send_data.joint6);

            // CRC16：先占两个字节，再有 Append 填充到最后两字节（覆盖 0..31）
            packet.push_back(0);
            packet.push_back(0);
            crc16::Append_CRC16_Check_Sum(packet.data(), packet.size());

            // 发送整帧
            serial_driver_->port()->send(packet);


            // debug：把整帧按十六进制打印出来，方便对协议
            if(debug_){
                char buf[512];
                int offset = 0;

                offset += snprintf(buf + offset, sizeof(buf) - offset, "Sending packet: ");

                for (auto b : packet) {
                    offset += snprintf(buf + offset, sizeof(buf) - offset, "%02X ", b);
                }

                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                    "%s", buf);
            }

            // 发送延时：默认 5 ms，避免占满串口/CPU
            std::this_thread::sleep_for(std::chrono::milliseconds(serial_delay_));
            flag = true;
        }
        catch(const std::exception& e){
            // 只在第一次异常时打印，避免串口断开后刷屏
            if(flag){
            RCLCPP_ERROR(this->get_logger(), "\033[31m Error occurred while sending packet: %s \033[0m", e.what());
            flag = false;
            }
        }
    }
}
/**
 * @brief 串口接收线程：阻塞读取字节流，解析后更新 /state_gimbal
 *
 * 流程：
 *   1. 从串口读一段字节到 buffer；
 *   2. parseBuffer() 负责拼帧、找帧头、CRC 校验、提取一帧；
 *   3. parseFrame() 把帧里的关节/标志写入 receive_data_；
 *   4. BuildMsg() 转成 ROS 消息；
 *   5. 发布到 /state_gimbal。
 *
 * 注意：
 *   - 这里每轮都会发布一次；构造函数里还有一个 receive_timer_ 也发布
 *     receive_msg_，所以当前实现会重复发布 /state_gimbal。
 *   - 没有收到数据时会把 receive_data_ 清零，再发布一次“全 0”状态。
 *   - 解析失败/CRC 错不会在这里报错，parseBuffer() 内部会丢弃坏帧。
 */
void RMSerialDriver::ReceiveData(){
    // 固定帧长：payload 26 + 开销 8（SOF/data_length/CRC8/cmd_id/CRC16）= 34
    Packet buffer(payload_length_ + overhead_length_);
    while(true){
        bool decoded = false;
        // 接收串口消息（阻塞读，读不到会抛异常/返回 0）
        try{
            size_t n = serial_driver_->port()->receive(buffer);
            if(n>0){
                // 可能一次读到半帧，也可能一次读到多帧，parseBuffer 负责拼/拆
                decoded = parseBuffer(buffer.data(), n);
                if(debug_){
                    char buf[512];
                    int offset = 0;

                    offset += snprintf(buf + offset, sizeof(buf) - offset, "UART RX packet: ");

                    for (auto b : buffer) {
                        offset += snprintf(buf + offset, sizeof(buf) - offset, "%02X ", b);
                    }

                    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                        "%s", buf);
                }
            }
            else{
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                    "No data received from serial port.");
            }
        }
        catch(const std::exception& e){
            RCLCPP_ERROR(this->get_logger(), "\033[31m Error occurred while receiving packet: %s \033[0m", e.what());
            mark_bad(std::string("read exception: ") + e.what());
        }
        // 只有真正解出合法帧才更新并发布状态；没数据时保持上一次/初始状态，
        // 不能发布全 0 把 MoveIt 的当前状态冲掉。
        if(decoded){
            has_received_state_ = true;
            good_frames_++;
            last_valid_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            BuildMsg(this->receive_data_, receive_msg_);
            state_gimbal_pub_->publish(*receive_msg_);
            if (debug_) {
                RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                    "检测到关节角: [%.4f, %.4f, %.4f, %.4f, %.4f, %.4f], flags=%d",
                    this->receive_data_.joint1, this->receive_data_.joint2,
                    this->receive_data_.joint3, this->receive_data_.joint4,
                    this->receive_data_.joint5, this->receive_data_.joint6,
                    this->receive_data_.effort ? 1 : 0);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(serial_delay_));
    }
}

/**
 * @brief 把串口字节流拼成完整帧并做 CRC 校验
 *
 * 串口是字节流，一次 read 可能读到半帧，也可能读到多帧。本函数维护
 * rx_buffer_，按固定帧长（overhead_length_ + payload_length_ = 34）
 * 处理：
 *   1. 新字节追加到 rx_buffer_；
 *   2. 在缓冲区里找帧头 0xA5，丢掉帧头之前的垃圾；
 *   3. 长度不足 34 字节就先返回，等下一次 read 继续拼；
 *   4. 校验 data_length（应为 26）、CRC8（字节 0..2）、cmd_id（上行 0x0402）；
 *   5. 校验 CRC16（字节 0..31）；
 *   6. 校验通过后 parseFrame() 解析，并把这一帧从缓冲区移除；
 *   7. 循环处理缓冲区里剩下的完整帧。
 *
 * 任何一步失败都只丢弃当前帧头那个字节，然后继续找下一个 0xA5，
 * 这样半帧/坏帧不会把后面的好帧一起丢掉。
 *
 * @param data 本次从串口读到的数据
 * @param len  本次读到的字节数
 * @return 当前帧是否解析成功（注意：调用方目前没有使用返回值）
 */
bool RMSerialDriver::parseBuffer(const uint8_t* data, size_t len)
{
    // 1. 追加到缓存
    rx_buffer_.insert(rx_buffer_.end(), data, data + len);
    bool parsed = false;

    // 2. 循环解析（一次可能有多帧）
    while (true)
    {
        // 固定帧长 = 有效载荷 + 帧头/data_length/CRC8/cmd_id/CRC16
        const size_t MIN_FRAME_SIZE = overhead_length_ + payload_length_;

        if (rx_buffer_.size() < MIN_FRAME_SIZE)
            return parsed;

        // 3. 找帧头 0xA5
        auto it = std::find(rx_buffer_.begin(), rx_buffer_.end(), 0xA5);

        if (it == rx_buffer_.end())
        {
            // 没找到帧头：整个缓存都是垃圾，清空
            rx_buffer_.clear();
            return parsed;
        }

        // 丢掉帧头之前的垃圾数据
        rx_buffer_.erase(rx_buffer_.begin(), it);

        // 再次检查长度（可能刚好在帧头处截断）
        if (rx_buffer_.size() < MIN_FRAME_SIZE)
            return parsed;

        const uint8_t* frame = rx_buffer_.data();

        // 4. data_length：新协议固定 26（flags 2 + q 24），小端
        uint16_t data_length =
            static_cast<uint16_t>(frame[1] | (frame[2] << 8));
        if (data_length != static_cast<uint16_t>(payload_length_))
        {
            mark_bad("data_length != 26");
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 5. CRC8：覆盖 SOF + data_length 三个字节，CRC8 在第 4 字节
        if (!crc8::Verify_CRC8_Check_Sum(frame, 4))
        {
            mark_bad("CRC8 mismatch");
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 6. cmd_id：状态帧应该是 0x0402（机械臂 -> 上位机），小端
        uint16_t cmd_id = static_cast<uint16_t>(frame[4] | (frame[5] << 8));
        if (cmd_id != 0x0402)
        {
            mark_bad("cmd_id != 0x0402");
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 7. CRC16：覆盖字节 0..31，最后两字节是校验值
        const size_t frame_len = MIN_FRAME_SIZE;
        if (!crc16::Verify_CRC16_Check_Sum(frame, frame_len))
        {
            // CRC 错：丢掉这个帧头，继续在剩余数据里找下一个 0xA5
            mark_bad("CRC16 mismatch");
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 8. 解析数据（小端）。q 必须是有限值且在 ±12.5 rad 内，
        //    和固件 vision_link 的 frame_values_ok() 保持一致。
        if (!parseFrame(frame)) {
            mark_bad("q 非法（NaN/Inf/超范围）");
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 9. 移除已处理数据
        rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + frame_len);
        parsed = true;

    }
}

/**
 * @brief 解析一帧已经通过 CRC8/CRC16 校验的 34 字节数据
 *
 * 帧内偏移：
 *   [0]      0xA5                 SOF（跳过）
 *   [1..2]   data_length = 26     外层已检查（跳过）
 *   [3]      CRC8                 外层已校验（跳过）
 *   [4..5]   cmd_id = 0x0402      外层已检查（跳过）
 *   [6..7]   flags                2 字节，bit0=夹爪状态
 *   [8..31]  q[0..5]              6 × float32，小端，单位 rad
 *   [32..33] CRC16                外层已校验
 *
 * 解析结果写到 receive_data_，用 receive_data_mutex_ 保护，避免和
 * BuildMsg()/发布线程同时读写。
 *
 * 注意：新协议没有 mode 和 v_x/v_y；这里把它们保持为 0。
 */
bool RMSerialDriver::parseFrame(const uint8_t* p){
    Data data;

    // 跳过 SOF(1) + data_length(2) + CRC8(1) + cmd_id(2) = 6 字节
    size_t idx = 6;

    // flags：2 字节小端，只有 bit0 是夹爪状态（0=张开，1=夹紧）
    uint16_t flags = static_cast<uint16_t>(p[idx] | (p[idx + 1] << 8));
    idx += 2;
    data.effort = (flags & 0x0001) != 0;
    // 新协议没有 mode；保持 false
    data.mode = false;

    // 小端 float 解析辅助函数：低字节在前
    auto read_float_le = [](const uint8_t* ptr) -> float {
        uint8_t tmp[4] = {ptr[0], ptr[1], ptr[2], ptr[3]};
        float val;
        memcpy(&val, tmp, 4);
        return val;
    };

    // q[0..5]（小端 float32，单位 rad）
    data.joint1 = read_float_le(&p[idx]); idx += 4;
    data.joint2 = read_float_le(&p[idx]); idx += 4;
    data.joint3 = read_float_le(&p[idx]); idx += 4;
    data.joint4 = read_float_le(&p[idx]); idx += 4;
    data.joint5 = read_float_le(&p[idx]); idx += 4;
    data.joint6 = read_float_le(&p[idx]); idx += 4;

    // 新协议没有 v_x/v_y
    data.v_x = 0.0f;
    data.v_y = 0.0f;

    // 与固件 vision_link 的 frame_values_ok() 一致：NaN/Inf 或 |q|>12.5
    // 都视为坏帧，不能拿去更新 MoveIt 的当前状态。
    const float q[6] = {data.joint1, data.joint2, data.joint3,
                        data.joint4, data.joint5, data.joint6};
    for (int i = 0; i < 6; ++i) {
        if (!std::isfinite(q[i]) || std::fabs(q[i]) > 12.5f) {
            return false;
        }
    }

    // 后面的 CRC16 不需要再解析（已在 parseBuffer 里校验）
    std::lock_guard<std::mutex> lock(receive_data_mutex_);
    this->receive_data_ = data;
    return true;
}

/**
 * @brief 把串口解析出的 Data 转成 ROS 的 CommandGimbal 消息
 *
 * 字段一一对应，时间戳用当前 ROS 时钟。BuildMsg 不负责发布，
 * 发布由 ReceiveData() 或 receive_timer_ 完成。
 */
void RMSerialDriver::BuildMsg(const Data& data, std::shared_ptr<control_interfaces::msg::CommandGimbal> msg){
    msg->header.stamp = rclcpp::Clock().now();
    msg->mode = data.mode;
    msg->effort = data.effort;
    msg->joint1 = data.joint1;
    msg->joint2 = data.joint2;
    msg->joint3 = data.joint3;
    msg->joint4 = data.joint4;
    msg->joint5 = data.joint5;
    msg->joint6 = data.joint6;
    msg->v_x = data.v_x;
    msg->v_y = data.v_y;
}

/**
 * 序列化工具：
 *   _le 系列：新协议使用，小端（低字节在前）；
 *   _be 系列：旧协议/兼容保留，不再使用。
 * float 先按 IEEE754 的位模式 memcpy 成 uint32，再按对应字节序写出 4 字节。
 */
void PacketSerializer::write_u8_be(std::vector<uint8_t>& buf, uint8_t v){
    // 单字节无需考虑字节序
    buf.push_back(v & 0xFF);
}
void PacketSerializer::write_u16_be(std::vector<uint8_t>& buf, uint16_t data) {
    // 高字节在前
    buf.push_back((data >> 8) & 0xFF);
    buf.push_back(data & 0xFF);
}

void PacketSerializer::write_u32_be(std::vector<uint8_t>& buf, uint32_t data) {
    // 从最高字节到最低字节依次写入
    buf.push_back((data >> 24) & 0xFF);
    buf.push_back((data >> 16) & 0xFF);
    buf.push_back((data >> 8) & 0xFF);
    buf.push_back(data & 0xFF);
}

void PacketSerializer::write_float_be(std::vector<uint8_t>& buf, float data) {
    // 按位拷贝成 uint32（不做数值缩放），再按大端写出
    uint32_t as_int;
    std::memcpy(&as_int, &data, sizeof(float));
    write_u32_be(buf, as_int);
}

void PacketSerializer::write_u16_le(std::vector<uint8_t>& buf, uint16_t data) {
    // 小端：低字节在前
    buf.push_back(static_cast<uint8_t>(data & 0xFF));
    buf.push_back(static_cast<uint8_t>((data >> 8) & 0xFF));
}

void PacketSerializer::write_u32_le(std::vector<uint8_t>& buf, uint32_t data) {
    // 小端：从最低字节到最高字节
    buf.push_back(static_cast<uint8_t>(data & 0xFF));
    buf.push_back(static_cast<uint8_t>((data >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((data >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((data >> 24) & 0xFF));
}

void PacketSerializer::write_float_le(std::vector<uint8_t>& buf, float data) {
    // 按位拷贝成 uint32，再按小端写出
    uint32_t as_int;
    std::memcpy(&as_int, &data, sizeof(float));
    write_u32_le(buf, as_int);
}


}

#include "rclcpp_components/register_node_macro.hpp"

// 把这个类注册成 rclcpp component，方便以后放进 composable node 容器；
// 当前 launch 里是直接作为独立可执行文件运行的。
RCLCPP_COMPONENTS_REGISTER_NODE(engineer_serial_driver::RMSerialDriver)

int main(int argc, char **argv)
{
    // 独立进程入口：创建节点并 spin，真正的收发在节点构造时启动的两个线程里
    rclcpp::init(argc, argv);
    auto node = std::make_shared<engineer_serial_driver::RMSerialDriver>(rclcpp::NodeOptions());
    rclcpp::spin(node);
    rclcpp::shutdown();

    return 0;
}