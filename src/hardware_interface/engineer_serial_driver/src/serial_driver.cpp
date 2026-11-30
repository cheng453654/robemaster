#include "engineer_serial_driver/serial_driver.hpp"

namespace engineer_serial_driver
{
RMSerialDriver::RMSerialDriver(const rclcpp::NodeOptions &options)
            : Node("engineer_serial_driver", options),
              owned_ctx_{new IoContext(2)},
              serial_driver_{new drivers::serial_driver::SerialDriver(*owned_ctx_)} {
        RCLCPP_INFO(this->get_logger(), "Start RMSerialDriver!");

        this->getParams();

        // subscriber
        cmd_gimbal_sub_ = this->create_subscription<control_interfaces::msg::CommandGimbal>(
            "cmd_gimbal", 10,
            std::bind(&RMSerialDriver::cmdGimbalCallback, this, std::placeholders::_1));
        
        // publisher
        state_gimbal_pub_ = this->create_publisher<control_interfaces::msg::CommandGimbal>(
            "state_gimbal", 10);
        receive_timer_ = this->create_wall_timer(
            std::chrono::milliseconds(state_pub_rate_ > 0 ? static_cast<int>(1000.0 / state_pub_rate_) : 1000),
            [this]() {
                if (this->receive_msg_) {
                    state_gimbal_pub_->publish(*this->receive_msg_);
                }
            });

        // open serial
        try {
            serial_driver_->init_port(device_name_, *device_config_);
            if (!serial_driver_->port()->is_open()) {
                serial_driver_->port()->open(); // 打开串口
                if(serial_driver_->port()->is_open()){
                    RCLCPP_INFO(this->get_logger(), "\033[1m Serial port %s is open! \033[0m", device_name_.c_str());
                }
                send_thread_ = std::thread(&RMSerialDriver::SendData, this); // 启动发送数据的线程
                receive_thread_ = std::thread(&RMSerialDriver::ReceiveData, this); // 启动接收数据的线程
            }
        } catch (const std::exception &ex) {
            RCLCPP_ERROR(this->get_logger(), "Error sending serial data: %s - %s", device_name_.c_str(), ex.what());
        }
        // 初始化数据
        this->send_data_ = Data();
        this->receive_data_ = Data();
        receive_msg_ = std::make_shared<control_interfaces::msg::CommandGimbal>();
    
}
RMSerialDriver::~RMSerialDriver() {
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
 * @brief 通过参数初始化串口
 * @note 1. 将串口设置结果输出至device_config_
 * @note 2. 可用参数有：port, baudrate, debug_, device_name_, payload_length_, serial_delay_
 * @note 3. 待定参数有：FlowControl, Parity, StopBits
 */
void RMSerialDriver::getParams()
{
    using FlowControl = drivers::serial_driver::FlowControl;
    using Parity = drivers::serial_driver::Parity;
    using StopBits = drivers::serial_driver::StopBits;

    auto fc = FlowControl::NONE;
    auto pt = Parity::NONE;
    auto sb = StopBits::ONE;

    try{
        debug_ = this->declare_parameter("debug", false);
        device_name_ = this->declare_parameter("device_name", "/dev/ttyUSB0");
        state_pub_rate_  = this->declare_parameter("state_pub_rate", 20.0);
        baudrate_ = this->declare_parameter("baudrate", 115200);
        payload_length_ = this->declare_parameter("payload_length", 33);
        serial_delay_ = this->declare_parameter("serial_delay", 5);
    }
    catch(const std::exception& e){
        RCLCPP_ERROR(this->get_logger(), "Error occurred while declaring parameters: %s", e.what());
    }
    device_config_ =
                std::make_unique<drivers::serial_driver::SerialPortConfig>(baudrate_, fc, pt, sb);
}
void RMSerialDriver::cmdGimbalCallback(const control_interfaces::msg::CommandGimbal::SharedPtr msg)
{    
    if(debug_){
        RCLCPP_INFO(this->get_logger(), "Received cmd_gimbal: mode=%d, effort=%d, joints=[%f, %f, %f, %f, %f, %f], v=[%f, %f]",
                    msg->mode, msg->effort, msg->joint1, msg->joint2, msg->joint3, 
                    msg->joint4, msg->joint5, msg->joint6, msg->v_x, msg->v_y);
    }
    
    Data temp_send_data;
    // 更新发送数据（在互斥锁保护下）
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
 * @brief 将订阅到的云台控制数据发送到串口
 * @attention 该函数会在一个独立的线程中运行，持续发送数据
 * @note 如果更改通信协议，需要将overhead_length_改为实际的帧头、校验和帧尾长度
 * @note 如果更改数据长度，需要将payload_length_改为实际的数据长度
 */
void RMSerialDriver::SendData()
{
    bool flag = true;
    while(true){       
        // 发送串口消息
        try{
            // 在互斥锁保护下读取发送数据
            Data current_send_data;
            {
                std::lock_guard<std::mutex> lock(send_data_mutex_);
                current_send_data = this->send_data_;  // 复制数据，减少锁持有时间
            }
            
            // 发送数据
            Packet packet;
            PacketSerializer::write_u8_be(packet, 0xA5); // header
            PacketSerializer::write_u16_be(packet, 0x0302); // cmd_id
            // flag 表示至多8个bool值
            uint8_t flags = 0;
            flags |= (current_send_data.mode   ? 1 << 0 : 0);
            flags |= (current_send_data.effort ? 1 << 1 : 0);
            packet.push_back(flags);
            // joint1-6
            PacketSerializer::write_float_be(packet, current_send_data.joint1);
            PacketSerializer::write_float_be(packet, current_send_data.joint2);
            PacketSerializer::write_float_be(packet, current_send_data.joint3);
            PacketSerializer::write_float_be(packet, current_send_data.joint4);
            PacketSerializer::write_float_be(packet, current_send_data.joint5);
            PacketSerializer::write_float_be(packet, current_send_data.joint6);
            // v_x, v_y
            PacketSerializer::write_float_be(packet, current_send_data.v_x);
            PacketSerializer::write_float_be(packet, current_send_data.v_y); 

            // 帧尾
            packet.push_back(0x00); // frame_tail

            // CRC16
            packet.push_back(0); // CRC16占2字节
            packet.push_back(0);
            crc16::Append_CRC16_Check_Sum(packet.data(), packet.size());

            // 发送
            serial_driver_->port()->send(packet);

            
            // debug: 打印发送的包
            if(debug_){
                char buf[512];
                int offset = 0;

                offset += snprintf(buf + offset, sizeof(buf) - offset, "Sending packet: ");

                for (auto b : packet) {
                    offset += snprintf(buf + offset, sizeof(buf) - offset, "%02X ", b);
                }

                RCLCPP_INFO(this->get_logger(), "%s", buf);
            }

            // 发送延时
            std::this_thread::sleep_for(std::chrono::milliseconds(serial_delay_));
            flag = true;
        }
        catch(const std::exception& e){
            if(flag){
            RCLCPP_ERROR(this->get_logger(), "\033[31m Error occurred while sending packet: %s \033[0m", e.what());
            flag = false;
            }
        }
    }
}
/**
 * @brief 接收串口数据的线程
 * @note 接收到串口数据后，它会调用parseBuffer解析数据，如果合法则发布receive_data_到ROS2主题
 */
void RMSerialDriver::ReceiveData(){
    Packet buffer(payload_length_ + overhead_length_);
    while(true){
        // 接收串口消息
        try{
            size_t n = serial_driver_->port()->receive(buffer);
            if(n>0){
                parseBuffer(buffer.data(), n);
                if(debug_){
                    char buf[512];
                    int offset = 0;

                    offset += snprintf(buf + offset, sizeof(buf) - offset, "Received packet: ");

                    for (auto b : buffer) {
                        offset += snprintf(buf + offset, sizeof(buf) - offset, "%02X ", b);
                    }

                    RCLCPP_INFO(this->get_logger(), "%s", buf);
                }
            }
            else{
                RCLCPP_WARN(this->get_logger(), "No data received from serial port.");
                this->receive_data_ = Data(); // 如果没有接收到数据
            }
        }
        catch(const std::exception& e){
            RCLCPP_ERROR(this->get_logger(), "\033[31m Error occurred while receiving packet: %s \033[0m", e.what());
        }
        BuildMsg(this->receive_data_, receive_msg_);
        state_gimbal_pub_->publish(*receive_msg_);
        std::this_thread::sleep_for(std::chrono::milliseconds(serial_delay_));
    }
}

/**
 * @todo 将函数转为bool以便主函数判断是否解析成功
 * @brief 解析串口数据（带缓冲区） 
 * @param[in] data: 待解析数据指针
 * @param[in] len: 数据长度
 * @note 该函数会将数据追加到rx_buffer_中，然后解析其中的完整帧
 * @note 该函数会根据overhead_length_和payload_length_判断数据总长度
 */
bool RMSerialDriver::parseBuffer(const uint8_t* data, size_t len)
{
    // 1️⃣ 追加到缓存
    rx_buffer_.insert(rx_buffer_.end(), data, data + len);

    // 2️⃣ 循环解析（可能有多帧）
    while (true)
    {
        // 🔍 最小长度判断（你协议自己定）
        const size_t MIN_FRAME_SIZE = overhead_length_ + payload_length_;

        if (rx_buffer_.size() < MIN_FRAME_SIZE)
            return false;

        // 3️⃣ 找帧头（0xA5）
        auto it = std::find(rx_buffer_.begin(), rx_buffer_.end(), 0xA5);

        if (it == rx_buffer_.end())
        {
            // 没找到，全部丢弃
            rx_buffer_.clear();
            return false;
        }

        // 丢掉帧头前的垃圾数据
        rx_buffer_.erase(rx_buffer_.begin(), it);

        // 再次检查长度
        if (rx_buffer_.size() < MIN_FRAME_SIZE)
            return false;

        // 4️⃣ 取出一帧（假设长度固定）
        size_t frame_len = MIN_FRAME_SIZE;

        // 5️⃣ CRC校验
        if (!crc16::Verify_CRC16_Check_Sum(rx_buffer_.data(), frame_len))
        {
            // CRC错 → 丢掉这个帧头，继续找
            rx_buffer_.erase(rx_buffer_.begin());
            continue;
        }

        // 6️⃣ 解析数据（大端！）
        parseFrame(rx_buffer_.data());

        // 7️⃣ 移除已处理数据
        rx_buffer_.erase(rx_buffer_.begin(), rx_buffer_.begin() + frame_len);

    }
}

void RMSerialDriver::parseFrame(const uint8_t* p){
    size_t idx = 0;

    Data data;

    idx += 3;  // 跳过前 3 字节

    // 3️⃣ flags
    uint8_t flags = p[idx++];
    data.mode   = flags & (1 << 0);
    data.effort = flags & (1 << 1);

    // 大端 float 解析辅助函数
    auto read_float_be = [](const uint8_t* ptr) -> float {
        uint8_t tmp[4];
        // 大端，高字节在前
        tmp[0] = ptr[3];
        tmp[1] = ptr[2];
        tmp[2] = ptr[1];
        tmp[3] = ptr[0];
        float val;
        memcpy(&val, tmp, 4);
        return val;
    };

    // 4️⃣ joints（大端）
    data.joint1 = read_float_be(&p[idx]); idx += 4;
    data.joint2 = read_float_be(&p[idx]); idx += 4;
    data.joint3 = read_float_be(&p[idx]); idx += 4;
    data.joint4 = read_float_be(&p[idx]); idx += 4;
    data.joint5 = read_float_be(&p[idx]); idx += 4;
    data.joint6 = read_float_be(&p[idx]); idx += 4;

    // 5️⃣ v_x
    data.v_x = read_float_be(&p[idx]); idx += 4;

    // 6️⃣ v_y
    data.v_y = read_float_be(&p[idx]); idx += 4;

    // （CRC 已在外面校验，这里不用再管）
    std::lock_guard<std::mutex> lock(receive_data_mutex_);
    this->receive_data_ = data;
}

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
void PacketSerializer::write_u8_be(std::vector<uint8_t>& buf, uint8_t v){
    buf.push_back(v & 0xFF);
}
void PacketSerializer::write_u16_be(std::vector<uint8_t>& buf, uint16_t data) {
    buf.push_back((data >> 8) & 0xFF);
    buf.push_back(data & 0xFF);
}

void PacketSerializer::write_u32_be(std::vector<uint8_t>& buf, uint32_t data) {
    buf.push_back((data >> 24) & 0xFF);
    buf.push_back((data >> 16) & 0xFF);
    buf.push_back((data >> 8) & 0xFF);
    buf.push_back(data & 0xFF);
}

void PacketSerializer::write_float_be(std::vector<uint8_t>& buf, float data) {
    uint32_t as_int;
    std::memcpy(&as_int, &data, sizeof(float));
    write_u32_be(buf, as_int);
}


}

#include "rclcpp_components/register_node_macro.hpp"

// Register the component with class_loader.
// This acts as a sort of entry point, allowing the component to be discoverable when its library
// is being loaded into a running process.
RCLCPP_COMPONENTS_REGISTER_NODE(engineer_serial_driver::RMSerialDriver)

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<engineer_serial_driver::RMSerialDriver>(rclcpp::NodeOptions());
    rclcpp::spin(node);
    rclcpp::shutdown();

    return 0;
}