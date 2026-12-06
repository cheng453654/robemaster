#include "hardware_interface_arm/hardware_interface_arm.hpp"
#include <sstream>

namespace arm_hardware
{

  //--------------------------------------------
  // 初始化
  //--------------------------------------------
  hardware_interface::CallbackReturn ArmSystem::on_init(
      const hardware_interface::HardwareInfo & info)
  {
  if (SystemInterface::on_init(info) !=
      hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }

  info_ = info;
  joint_count_ = info.joints.size();

  hw_positions_.resize(joint_count_, 0.0);
  hw_velocities_.resize(joint_count_, 0.0);
  hw_commands_.resize(joint_count_, 0.0);

  // 用 URDF <state_interface name="position"><param name="initial_value">
  // 里的值初始化，而不是一律 0。这样没有串口反馈时（或虚拟串口刚启动时）
  // joint_state_broadcaster / MoveIt 看到的是配置好的正常初始位姿。
  for (size_t i = 0; i < joint_count_; ++i) {
    for (const auto& si : info_.joints[i].state_interfaces) {
      if (si.name != hardware_interface::HW_IF_POSITION) {
        continue;
      }
      if (!si.initial_value.empty()) {
        try {
          const double v = std::stod(si.initial_value);
          hw_positions_[i] = v;
          hw_commands_[i] = v;
        } catch (const std::exception&) {
          // 配置写错时保留 0，不影响启动
        }
      }
    }
  }

  RCLCPP_INFO(
      rclcpp::get_logger("ArmSystem"),
      "Init success, joints=%ld", joint_count_);
  for (size_t i = 0; i < joint_count_; ++i) {
    RCLCPP_INFO(
        rclcpp::get_logger("ArmSystem"), "  %s initial=%.4f",
        info_.joints[i].name.c_str(), hw_positions_[i]);
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn ArmSystem::on_configure(
    const rclcpp_lifecycle::State &)
{
  try
  { 
    node_ = std::make_shared<rclcpp::Node>("arm_system");
    cmd_pub_ = node_->create_publisher<control_interfaces::msg::CommandGimbal>(
        "/cmd_gimbal", rclcpp::QoS(10));
    cmd_msg_ = std::make_shared<control_interfaces::msg::CommandGimbal>();
    state_sub_ = node_->create_subscription<control_interfaces::msg::CommandGimbal>(
        "/state_gimbal", 10,
        [this](const control_interfaces::msg::CommandGimbal::SharedPtr msg) {
            // joint7（夹爪）没有独立的位置反馈，用串口回传的 effort 位表示：
            // effort=1 -> joint7=1.0（夹住），effort=0 -> joint7=0.0（松开）
            std::vector<double> state_vec = {
                msg->joint1, msg->joint2, msg->joint3,
                msg->joint4, msg->joint5, msg->joint6,
                msg->effort ? 1.0 : 0.0
            };
            state_buffer_.writeFromNonRT(state_vec);
            // joint_map_["joint1"] = msg->joint1;
            // joint_map_["joint2"] = msg->joint2;
            // joint_map_["joint3"] = msg->joint3;
            // joint_map_["joint4"] = msg->joint4;
            // joint_map_["joint5"] = msg->joint5;
            // joint_map_["joint6"] = msg->joint6;
            // joint_map_["joint7"] = (msg->effort ? 1 : 0);
            // RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "state_vec: %f, %f, %f, %f, %f, %f", state_vec[0], state_vec[1], state_vec[2], state_vec[3], state_vec[4], state_vec[5]);
            // RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "state_buffer: %f, %f, %f, %f, %f, %f", state_buffer_.readFromRT()->at(0), state_buffer_.readFromRT()->at(1), state_buffer_.readFromRT()->at(2), state_buffer_.readFromRT()->at(3), state_buffer_.readFromRT()->at(4), state_buffer_.readFromRT()->at(5));
            // RCLCPP_ERROR(rclcpp::get_logger("ArmSystem"), "CALLBACK TRIGGERED");
        });

    executor_.add_node(node_);
    RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "publisher and subscriber ready!");
    // yq_logger_ = YQ_INFO_DELAY();
    spin_thread_ = std::thread([this]() {
        executor_.spin();
        // RCLCPP_ERROR(rclcpp::get_logger("ArmSystem"), "SPIN THREAD RUNNING");
    });
  }
  catch (...)
  {
    RCLCPP_ERROR(rclcpp::get_logger("ArmSystem"), "ArmSystem hardware configure exception");
    return hardware_interface::CallbackReturn::ERROR;
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn ArmSystem::on_activate(
    const rclcpp_lifecycle::State &)
{
  RCLCPP_INFO(
      rclcpp::get_logger("ArmSystem"),
      "Hardware activated");

  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn ArmSystem::on_deactivate(
    const rclcpp_lifecycle::State &)
{
  // 原串口关闭，现改为节点停止
  RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "Deactivating...");

  // 1. 停止 executor spin
  executor_.cancel(); // 会让 spin() 立即返回

  // 2. 等待线程结束
  if (spin_thread_.joinable()) {
      spin_thread_.join();
  }

  // 3. 移除节点（可选，尤其在生命周期中重新 activate 时）
  executor_.remove_node(node_);

  RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "Publisher and subscriber stopped.");

  return hardware_interface::CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface>
ArmSystem::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> interfaces;

  for (size_t i = 0; i < joint_count_; i++)
  {
    interfaces.emplace_back(
        hardware_interface::StateInterface(
            info_.joints[i].name,
            hardware_interface::HW_IF_POSITION,
            &hw_positions_[i]));
    // GripperActionController 需要 velocity state interface 才能激活；
    // 串口没有回传关节速度，这里提供 0.0（allow_stalling 默认 false）。
    interfaces.emplace_back(
        hardware_interface::StateInterface(
            info_.joints[i].name,
            hardware_interface::HW_IF_VELOCITY,
            &hw_velocities_[i]));
  }

  return interfaces;
}

std::vector<hardware_interface::CommandInterface>
ArmSystem::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> interfaces;

  for (size_t i = 0; i < joint_count_; i++)
  {
    interfaces.emplace_back(
        hardware_interface::CommandInterface(
            info_.joints[i].name,
            hardware_interface::HW_IF_POSITION,
            &hw_commands_[i]));
  }

  return interfaces;
}

hardware_interface::return_type ArmSystem::read(
    const rclcpp::Time &,
    const rclcpp::Duration &)
{
  // 原解析串口数据，改为读取话题
  auto state_vec = state_buffer_.readFromRT();
  // RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "state_buffer: %f, %f, %f, %f, %f, %f", state_vec->at(0), state_vec->at(1), state_vec->at(2), state_vec->at(3), state_vec->at(4), state_vec->at(5));
  // RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "joint_count_ and vec_size: %zu --- %zu", joint_count_, state_vec->size());
  if(state_vec && state_vec->size() == joint_count_)
  {
    for (size_t i = 0; i < joint_count_; i++)
    {
      hw_positions_[i] = state_vec->at(i);
      hw_velocities_[i] = 0.0;
    }
  }
  else{
    // RCLCPP_INFO(rclcpp::get_logger("ArmSystem"), "read failed");
    // yq_logger_.add(1, "read failed");
  }
  return hardware_interface::return_type::OK;
  
}

hardware_interface::return_type ArmSystem::write(
    const rclcpp::Time &,
    const rclcpp::Duration &)
{
  try{
  // 改为发送话题
  const auto current_state_ = state_buffer_.readFromRT();
  // 路线 1：joint7 位置指令 > 0.5 视为“夹住”，否则“松开”。
  // hand_controller (GripperActionController) 通过 ros2_control 写 joint7，
  // 这里把它映射到串口协议里唯一的夹爪位 effort。
  cmd_msg_->effort = (joint_count_ > 6) && (hw_commands_[6] > 0.5);
  cmd_msg_->header.stamp = rclcpp::Clock().now();
  cmd_msg_->mode = 1;
  cmd_msg_->joint1 = hw_commands_[0];
  cmd_msg_->joint2 = hw_commands_[1];
  cmd_msg_->joint3 = hw_commands_[2];
  cmd_msg_->joint4 = hw_commands_[3];
  cmd_msg_->joint5 = hw_commands_[4];
  cmd_msg_->joint6 = hw_commands_[5];

  cmd_pub_->publish(*cmd_msg_);
  }
  catch(...){
    return hardware_interface::return_type::ERROR;
  }
  return hardware_interface::return_type::OK;
}

}

PLUGINLIB_EXPORT_CLASS(
    arm_hardware::ArmSystem,
    hardware_interface::SystemInterface)