// C++
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <mutex>
#include <chrono>

// ROS2
#include "rclcpp/rclcpp.hpp"
#include <serial_driver/serial_driver.hpp>

// rm packages
#include "control_interfaces/msg/command_gimbal.hpp"
#include "engineer_serial_driver/crc.hpp"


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

class VirtualSerial : public rclcpp::Node
{
public:
    VirtualSerial();
private:
    int data_length;
    bool debug_ = true;
    int log_period_ms_ = 1000;
    std::unique_ptr<IoContext> owned_ctx_;
    std::unique_ptr<drivers::serial_driver::SerialDriver> serial_driver_;
    std::thread send_thread_;
    Data send_data_;

    void SendData();
   };
}
