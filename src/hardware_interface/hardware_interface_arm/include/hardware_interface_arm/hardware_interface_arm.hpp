// hardware_interface_arm.hpp
#ifndef HARDWARE_INTERFACE_ARM_HPP
#define HARDWARE_INTERFACE_ARM_HPP

#include <memory>
#include <thread>
#include <vector>
#include <string>

#include <pluginlib/class_list_macros.hpp>
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "hardware_interface/handle.hpp"

#include <rclcpp/rclcpp.hpp>
#include "rclcpp_lifecycle/state.hpp"
#include <realtime_tools/realtime_buffer.h>

#include "control_interfaces/msg/command_gimbal.hpp"

namespace arm_hardware
{

class YQ_INFO_DELAY{
public:
std::vector<std::string> outputs_;
std::chrono::steady_clock::time_point now_, start_;
std::thread logger_thread_;

YQ_INFO_DELAY(){
    start_ = now_ = std::chrono::steady_clock::now();
    logger_thread_ = std::thread([this](){
        while (rclcpp::ok()){
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if (outputs_.empty()){                
                continue;
            }
            now_ = std::chrono::steady_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(now_ - start_).count();
            if(duration > 1000){
                start_ = now_;
                for(auto output:outputs_)
                {
                    RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "%s", output.c_str());
                }
                outputs_.clear();
            } 
        }
    });
    logger_thread_.detach();  // 加这一行！
}

void add(int index, const std::string ss){
    if(index > outputs_.size()){
        outputs_.resize(index);
        outputs_.insert(outputs_.begin() + index, ss);
    }
    else{
        outputs_[index] = ss;
    }
    
}
};

struct Data{
    bool mode=0;
    bool effort=0;
    float joint1=1;
    float joint2=0;
    float joint3=0;
    float joint4=0;
    float joint5=0;
    float joint6=0;
    float v_x=0;
    float v_y=0;
};
class ArmSystem : public hardware_interface::SystemInterface
{
public:
  hardware_interface::CallbackReturn on_init(
      const hardware_interface::HardwareInfo & info) override;
  
  hardware_interface::CallbackReturn on_configure(
      const rclcpp_lifecycle::State &) override;
  
  hardware_interface::CallbackReturn on_activate(
      const rclcpp_lifecycle::State &) override;
  
  hardware_interface::CallbackReturn on_deactivate(
      const rclcpp_lifecycle::State &) override;
  
  std::vector<hardware_interface::StateInterface>
  export_state_interfaces() override;
  
  std::vector<hardware_interface::CommandInterface>
  export_command_interfaces() override;
  
  hardware_interface::return_type read(
      const rclcpp::Time &,
      const rclcpp::Duration &) override;
  
  hardware_interface::return_type write(
      const rclcpp::Time &,
      const rclcpp::Duration &) override;

private:
  // ROS2
  rclcpp::Node::SharedPtr node_;
  
  
  std::vector<double> hw_positions_;
  std::vector<double> hw_velocities_;
  std::vector<double> hw_commands_;
  size_t joint_count_;
  hardware_interface::HardwareInfo info_;
  // ===== 线程 =====
  std::thread spin_thread_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  // 话题
  rclcpp::Publisher<control_interfaces::msg::CommandGimbal>::SharedPtr cmd_pub_;
  rclcpp::Subscription<control_interfaces::msg::CommandGimbal>::SharedPtr state_sub_;
  // ===== 缓存（关键）=====
  realtime_tools::RealtimeBuffer<std::vector<double>> cmd_buffer_;
  realtime_tools::RealtimeBuffer<std::vector<double>> state_buffer_;
//   std::unordered_map<std::string, double> joint_map_;

  std::shared_ptr<control_interfaces::msg::CommandGimbal> cmd_msg_;
  // 日志发送器
  YQ_INFO_DELAY yq_logger_;
};

}  // namespace arm_hardware

#endif  // HARDWARE_INTERFACE_ARM_HPP