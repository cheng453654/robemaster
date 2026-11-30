#include "engineer_serial_driver/virtual_receiver.hpp"

namespace engineer_serial_driver
{

VirtualSerial::VirtualSerial() : Node("virtual_serial")
{
    RCLCPP_INFO(this->get_logger(), "VirtualSerial node created");

    // 参数配置
    data_length = this->declare_parameter("data_length", 39);
    std::string device_name_ = "/tmp/ttyUSB1"; 
    using FlowControl = drivers::serial_driver::FlowControl;
    using Parity = drivers::serial_driver::Parity;
    using StopBits = drivers::serial_driver::StopBits;

    auto fc = FlowControl::NONE;
    auto pt = Parity::NONE;
    auto sb = StopBits::ONE;
    owned_ctx_ = std::make_unique<IoContext>(2);
    serial_driver_ = std::make_unique<drivers::serial_driver::SerialDriver>(*owned_ctx_);
    std::unique_ptr<drivers::serial_driver::SerialPortConfig> device_config_ =
                std::make_unique<drivers::serial_driver::SerialPortConfig>(115200, fc, pt, sb);
    try {
            serial_driver_->init_port(device_name_, *device_config_);
            if (!serial_driver_->port()->is_open()) {
                serial_driver_->port()->open(); // 打开串口
                if(serial_driver_->port()->is_open()){
                    RCLCPP_INFO(this->get_logger(), "\033[1m Serial port %s is open! \033[0m", device_name_.c_str());                    
                }
                send_thread_ = std::thread(&VirtualSerial::SendData, this); // 启动发送数据的线程
            }
        } catch (const std::exception &ex) {
            RCLCPP_ERROR(this->get_logger(), "Error sending serial data: %s - %s", device_name_.c_str(), ex.what());
        }
}

void VirtualSerial::SendData(){
    auto last_no_data_time = std::chrono::steady_clock::now();
    while(rclcpp::ok()){
        Packet packet;
        packet.resize(data_length);
        uint8_t n = serial_driver_->port()->receive(packet);
        if(n > 0){
            std::chrono::milliseconds sleep_duration(2);
            char buf[512];
            int offset = 0;

            offset += snprintf(buf + offset, sizeof(buf) - offset, "Received packet: ");

            for (auto b : packet) {
                offset += snprintf(buf + offset, sizeof(buf) - offset, "%02X ", b);
            }

            // RCLCPP_INFO(this->get_logger(), "%s", buf);

            std::this_thread::sleep_for(sleep_duration);
            serial_driver_->port()->send(packet);
            // RCLCPP_INFO(this->get_logger(), "Packet Send");
            last_no_data_time = std::chrono::steady_clock::now();
        }
        else{
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - last_no_data_time).count() >= 1)
            {
                RCLCPP_WARN(this->get_logger(), "未收到消息");
                last_no_data_time = now;
            }
        }
    }
}
}

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<engineer_serial_driver::VirtualSerial>();
    rclcpp::spin(node);
    rclcpp::shutdown();

}
