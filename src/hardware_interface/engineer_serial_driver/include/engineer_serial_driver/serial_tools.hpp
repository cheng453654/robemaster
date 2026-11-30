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
class SerialTool{
public:

}
// 串口数据打包工具类--大端字节序
class PacketSerializer {
public:
    static void write_u8_be(std::vector<uint8_t>& buf, uint8_t v);
    static void write_u16_be(std::vector<uint8_t>& buf, uint16_t v);
    static void write_u32_be(std::vector<uint8_t>& buf, uint32_t v);
    static void write_float_be(std::vector<uint8_t>& buf, float v);
};

}