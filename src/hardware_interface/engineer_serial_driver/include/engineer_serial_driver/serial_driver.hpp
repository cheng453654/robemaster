// C++
#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <mutex>

// ROS2
#include "rclcpp/rclcpp.hpp"
#include <action_msgs/msg/goal_status_array.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <serial_driver/serial_driver.hpp>

// rm packages
#include "control_interfaces/msg/command_gimbal.hpp"
#include "engineer_serial_driver/crc.hpp"


/*
engineer_serial_driver：ROS 2 话题与串口二进制协议之间的双向桥。

订阅 /cmd_gimbal，把关节命令打包后发到串口；
接收串口状态帧，解析后发布 /state_gimbal。

当前串口帧格式（固定 34 字节，多字节字段小端）：

  偏移  长度  内容
  0     1     SOF = 0xA5
  1     2     data_length = 26（flags 2B + q[6] 24B）
  3     1     CRC8（覆盖字节 0..2；SHT75/poly 0x31/init 0x00）
  4     2     cmd_id（下行 0x0401：上位机->机械臂；
                      上行 0x0402：机械臂->上位机）
  6     2     flags（bit0：夹爪状态 0=张开 1=夹紧；
                     其余位保留填 0）
  8     24    float q[6]（6 轴 URDF 关节角，单位 rad）
  32    2     CRC16（覆盖字节 0..31；poly 0xA001/init 0xFFFF/小端）

  总长 = 8 字节开销 + 26 字节有效载荷 = 34 字节。
  多字节整数和 float 均为小端；CRC16 也是小端（低字节在前）。
*/


namespace engineer_serial_driver
{

using Packet = std::vector<uint8_t>;

struct Data {
    // 当前串口协议只使用 effort（夹爪状态）和 joint1..6。
    // mode / v_x / v_y 保留给 ROS 消息兼容，不进入新的串口帧。
    bool mode=0;     // 兼容字段，新协议不使用
    bool effort=0;   // 映射到 flags.bit0：0=张开，1=夹紧
    float joint1=0;
    float joint2=0;
    float joint3=0;
    float joint4=0;
    float joint5=0;
    float joint6=0;
    float v_x=0;
    float v_y=0;
};

class RMSerialDriver : public rclcpp::Node
{
public:
    RMSerialDriver(const rclcpp::NodeOptions &options);
    ~RMSerialDriver();
    
private:
    std::unique_ptr<IoContext> owned_ctx_;
    std::unique_ptr<drivers::serial_driver::SerialDriver> serial_driver_;
    std::mutex send_data_mutex_, receive_data_mutex_;  // 保护发送数据的互斥锁
    std::unique_ptr<drivers::serial_driver::SerialPortConfig> device_config_;
    bool debug_;
    bool flush_on_start_{true};
    int payload_length_=26; // 有效载荷：flags 2B + q[6] 24B
    int overhead_length_=8; // SOF 1 + data_length 2 + CRC8 1 + cmd_id 2 + CRC16 2
    int serial_delay_; // 串口发送延时，单位ms
    Data send_data_, receive_data_;
    std::string device_name_; // 参数：串口设备名称
    std::thread receive_thread_, send_thread_; // 定义发送和接收的线程
    float state_pub_rate_; // 参数：状态发布频率，单位Hz
    int baudrate_; // 参数：波特率
    Packet rx_buffer_; // 接收缓存
    rclcpp::Publisher<control_interfaces::msg::CommandGimbal>::SharedPtr state_gimbal_pub_;
    rclcpp::Subscription<control_interfaces::msg::CommandGimbal>::SharedPtr cmd_gimbal_sub_;
    rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr send_enable_service_;
    rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr arm_status_sub_;
    rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr hand_status_sub_;
    // 手动门控（服务），以及 arm_controller / hand_controller 正在执行
    // 动作时的自动门控。任一为 true 才发送下行帧。
    std::atomic<bool> manual_send_enable_{false};
    std::atomic<bool> action_active_{false};
    std::atomic<bool> hand_action_active_{false};
    // 至少收到过一帧合法上行帧后，才允许发布 /state_gimbal。
    std::atomic<bool> has_received_state_{false};
    rclcpp::TimerBase::SharedPtr receive_timer_;
    std::shared_ptr<control_interfaces::msg::CommandGimbal> receive_msg_;

    // 串口健康检查：超过 frame_timeout 没有合法上行帧就报错。
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr serial_ok_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr serial_error_pub_;
    rclcpp::TimerBase::SharedPtr health_timer_;
    std::atomic<int64_t> last_valid_ns_{0};
    std::atomic<uint64_t> good_frames_{0};
    std::atomic<uint64_t> bad_frames_{0};
    std::mutex health_mutex_;
    std::string last_error_{"no valid frame yet"};
    double frame_timeout_{1.0};
    bool last_health_ok_{false};

    void getParams();
    void cmdGimbalCallback(const control_interfaces::msg::CommandGimbal::SharedPtr msg);
    void SendData();
    void ReceiveData();
    void BuildMsg(const Data& data, std::shared_ptr<control_interfaces::msg::CommandGimbal> msg);
    bool parseBuffer(const uint8_t* data, size_t len);
    bool parseFrame(const uint8_t* p);
    void mark_bad(const std::string& reason);
    void check_health();

};

// 串口数据打包工具类。
// 新协议按固件使用小端；_be 系列保留给旧代码/兼容，不再使用。
class PacketSerializer {
public:
    static void write_u8_be(std::vector<uint8_t>& buf, uint8_t v);
    static void write_u16_be(std::vector<uint8_t>& buf, uint16_t v);
    static void write_u32_be(std::vector<uint8_t>& buf, uint32_t v);
    static void write_float_be(std::vector<uint8_t>& buf, float v);

    static void write_u16_le(std::vector<uint8_t>& buf, uint16_t v);
    static void write_u32_le(std::vector<uint8_t>& buf, uint32_t v);
    static void write_float_le(std::vector<uint8_t>& buf, float v);
};


//     void write();
// };

// struct receivePacket { //向电控发送的数据包
//     uint8_t header = 0xA5;
//     uint8_t cmd_id[2] = {0x03, 0x02};
//     bool mode: 1;
//     int16_t joint1: 16;
//     int16_t joint2: 16;
//     int16_t joint3: 16;
//     int16_t joint4: 16;
//     int16_t joint5: 16;
//     int16_t joint6: 16;
//     bool effort: 1;
//     int16_t v_x: 16;
//     int16_t v_y: 16;
// };
inline void toAngle(float& rad){
    rad = rad * 180 / M_PI ;
}
inline void toRad(float& angle){
    angle = angle * M_PI / 180;
}



}