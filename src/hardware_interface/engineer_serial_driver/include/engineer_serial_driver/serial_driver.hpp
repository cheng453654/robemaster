// C++
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <mutex>

// ROS2
#include "rclcpp/rclcpp.hpp"
#include <serial_driver/serial_driver.hpp>

// rm packages
#include "control_interfaces/msg/command_gimbal.hpp"
#include "engineer_serial_driver/crc.hpp"


/*
todo:
创建/serial_driver节点，订阅/cmd_gimbal话题，发布/receive_data话题
/cmd_gimbal话题回调函数中将数据打包为串口数据储存到变量中
使用定时器回调函数定时发送串口数据，延时为5ms
使用定时器回调函数定时接收串口数据，延时为5ms，将接收到的数据发布到/receive_data话题中

话题使用自定义消息，消息格式为：
std_msgs/Header 
bool mode # 0-不使用视觉 1-使用视觉
float32 joint1
float32 joint2
float32 joint3
float32 joint4
float32 joint5
float32 joint6
bool effort # 0-松开 1-夹住
short v_x
short v_y

串口发送和接收使用rm官方通讯协议，发送数据格式为：
uint8_t header = 0x5A -- 1 byte
cmd_id = 0x03 0x02 -- 2 bytes

data -- 

frame_tail: crc16 -- 2 bytes
*/


namespace engineer_serial_driver
{

using Packet = std::vector<uint8_t>;

struct Data { //向电控发送的数据包
    bool mode=0;
    bool effort=0;
    float joint1=-1;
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
    int payload_length_=33; // 信息数据流长度，不包括帧头、校验和帧尾
    int overhead_length_=6; // 帧头、控制符、校验和帧尾长度
    int serial_delay_; // 串口发送延时，单位ms
    Data send_data_, receive_data_;
    std::string device_name_; // 参数：串口设备名称
    std::thread receive_thread_, send_thread_; // 定义发送和接收的线程
    float state_pub_rate_; // 参数：状态发布频率，单位Hz
    int baudrate_; // 参数：波特率
    Packet rx_buffer_; // 接收缓存
    rclcpp::Publisher<control_interfaces::msg::CommandGimbal>::SharedPtr state_gimbal_pub_;
    rclcpp::Subscription<control_interfaces::msg::CommandGimbal>::SharedPtr cmd_gimbal_sub_;
    rclcpp::TimerBase::SharedPtr receive_timer_;
    std::shared_ptr<control_interfaces::msg::CommandGimbal> receive_msg_;
    
    void getParams();
    void cmdGimbalCallback(const control_interfaces::msg::CommandGimbal::SharedPtr msg);
    void SendData();
    void ReceiveData();
    void BuildMsg(const Data& data, std::shared_ptr<control_interfaces::msg::CommandGimbal> msg);
    bool parseBuffer(const uint8_t* data, size_t len);
    void parseFrame(const uint8_t* p);

};

// 串口数据打包工具类--大端字节序
class PacketSerializer {
public:
    static void write_u8_be(std::vector<uint8_t>& buf, uint8_t v);
    static void write_u16_be(std::vector<uint8_t>& buf, uint16_t v);
    static void write_u32_be(std::vector<uint8_t>& buf, uint32_t v);
    static void write_float_be(std::vector<uint8_t>& buf, float v);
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