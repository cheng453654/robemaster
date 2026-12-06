#include "engineer_serial_driver/virtual_receiver.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "engineer_serial_driver/crc.hpp"

namespace engineer_serial_driver
{

namespace
{
constexpr size_t kFrameLen = 34;      // 1 SOF + 2 len + 1 CRC8 + 2 cmd + 26 payload + 2 CRC16
constexpr size_t kPayloadLen = 26;    // flags 2 + q[6] 24
constexpr uint16_t kDownlinkCmd = 0x0401;
constexpr uint16_t kUplinkCmd = 0x0402;

uint16_t read_u16_le(const uint8_t* p)
{
    return static_cast<uint16_t>(p[0]) |
           (static_cast<uint16_t>(p[1]) << 8);
}

float read_f32_le(const uint8_t* p)
{
    uint32_t u = static_cast<uint32_t>(p[0]) |
                 (static_cast<uint32_t>(p[1]) << 8) |
                 (static_cast<uint32_t>(p[2]) << 16) |
                 (static_cast<uint32_t>(p[3]) << 24);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::string hex(const Packet& p)
{
    std::string s;
    char b[4];
    for (auto v : p) {
        std::snprintf(b, sizeof(b), "%02X ", v);
        s += b;
    }
    return s;
}
}  // namespace

VirtualSerial::VirtualSerial() : Node("virtual_serial")
{
    RCLCPP_INFO(this->get_logger(), "VirtualSerial node created");

    data_length = this->declare_parameter("data_length", 34);
    debug_ = this->declare_parameter("debug", true);
    log_period_ms_ = this->declare_parameter("log_period_ms", 1000);
    std::string device_name = this->declare_parameter("device_name", "/tmp/ttyUSB1");
    int baudrate = this->declare_parameter("baudrate", 115200);

    using FlowControl = drivers::serial_driver::FlowControl;
    using Parity = drivers::serial_driver::Parity;
    using StopBits = drivers::serial_driver::StopBits;

    auto fc = FlowControl::NONE;
    auto pt = Parity::NONE;
    auto sb = StopBits::ONE;
    owned_ctx_ = std::make_unique<IoContext>(2);
    serial_driver_ = std::make_unique<drivers::serial_driver::SerialDriver>(*owned_ctx_);
    std::unique_ptr<drivers::serial_driver::SerialPortConfig> device_config_ =
        std::make_unique<drivers::serial_driver::SerialPortConfig>(baudrate, fc, pt, sb);
    try {
        serial_driver_->init_port(device_name, *device_config_);
        if (!serial_driver_->port()->is_open()) {
            serial_driver_->port()->open();
            if (serial_driver_->port()->is_open()) {
                RCLCPP_INFO(this->get_logger(),
                    "\033[1m Virtual serial %s opened, %d baud, debug=%d\033[0m",
                    device_name.c_str(), baudrate, debug_ ? 1 : 0);
            }
            send_thread_ = std::thread(&VirtualSerial::SendData, this);
        }
    } catch (const std::exception& ex) {
        RCLCPP_ERROR(this->get_logger(),
            "Error opening virtual serial %s: %s", device_name.c_str(), ex.what());
    }
}

void VirtualSerial::SendData()
{
    auto last_no_data_time = std::chrono::steady_clock::now();
    auto last_log_time = std::chrono::steady_clock::now();

    while (rclcpp::ok()) {
        Packet packet(std::max<size_t>(kFrameLen, data_length), 0);
        size_t n = 0;
        try {
            n = serial_driver_->port()->receive(packet);
        } catch (const std::exception& ex) {
            RCLCPP_ERROR(this->get_logger(), "Virtual serial receive error: %s", ex.what());
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        if (n == 0) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - last_no_data_time).count() >= 1) {
                RCLCPP_WARN(this->get_logger(), "虚拟串口未收到下行帧");
                last_no_data_time = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        last_no_data_time = std::chrono::steady_clock::now();

        if (n < kFrameLen) {
            if (debug_) {
                RCLCPP_WARN(this->get_logger(), "收到不完整帧：%zu 字节", n);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }

        // 只处理合法的下行帧：SOF / length / CRC8 / cmd=0x0401 / CRC16
        const bool ok = packet[0] == 0xA5 &&
                        read_u16_le(&packet[1]) == kPayloadLen &&
                        crc8::Verify_CRC8_Check_Sum(packet.data(), 4) &&
                        read_u16_le(&packet[4]) == kDownlinkCmd &&
                        crc16::Verify_CRC16_Check_Sum(packet.data(), kFrameLen);
        if (!ok) {
            if (debug_) {
                RCLCPP_WARN(this->get_logger(), "丢弃非法下行帧：%s", hex(packet).c_str());
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }

        const uint16_t flags = read_u16_le(&packet[6]);
        float q[6];
        for (int i = 0; i < 6; ++i) {
            q[i] = read_f32_le(&packet[8 + 4 * i]);
        }

        // 构造合法的上行帧：cmd 0x0402，payload 原样带回 flags+q+保留字节
        Packet up(kFrameLen, 0);
        up[0] = 0xA5;
        up[1] = static_cast<uint8_t>(kPayloadLen & 0xFF);
        up[2] = static_cast<uint8_t>((kPayloadLen >> 8) & 0xFF);
        up[3] = crc8::Get_CRC8_Check_Sum(up.data(), 3, 0x00);
        up[4] = static_cast<uint8_t>(kUplinkCmd & 0xFF);
        up[5] = static_cast<uint8_t>((kUplinkCmd >> 8) & 0xFF);
        for (size_t i = 0; i < kPayloadLen; ++i) {
            up[6 + i] = packet[6 + i];
        }
        crc16::Append_CRC16_Check_Sum(up.data(), static_cast<uint32_t>(kFrameLen));

        try {
            serial_driver_->port()->send(up);
        } catch (const std::exception& ex) {
            RCLCPP_ERROR(this->get_logger(), "Virtual serial send error: %s", ex.what());
        }

        if (debug_) {
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_log_time).count()
                >= log_period_ms_) {
                last_log_time = now;
                RCLCPP_INFO(this->get_logger(),
                    "RX downlink 34B cmd=0x%04X flags=0x%04X q=[%.4f, %.4f, %.4f, %.4f, %.4f, %.4f]",
                    kDownlinkCmd, flags, q[0], q[1], q[2], q[3], q[4], q[5]);
                RCLCPP_INFO(this->get_logger(),
                    "TX uplink   34B cmd=0x%04X flags=0x%04X\n  RX raw: %s\n  TX raw: %s",
                    kUplinkCmd, flags, hex(packet).c_str(), hex(up).c_str());
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

}  // namespace engineer_serial_driver

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<engineer_serial_driver::VirtualSerial>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
