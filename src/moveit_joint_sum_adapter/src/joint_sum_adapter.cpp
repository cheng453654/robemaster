#include "moveit_joint_sum_adapter/joint_sum_adapter.hpp"

#include <exception>
#include <sstream>

#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>

#include <moveit/robot_trajectory/robot_trajectory.h>

namespace moveit_joint_sum_adapter
{

void JointSumAdapter::initialize(const rclcpp::Node::SharedPtr& node,
                                 const std::string& parameter_namespace)
{
  // 参数可选；不配置时使用固件的默认联限 -4.6 <= j2 + j3 <= -pi/2。
  // 只读取已声明的参数，避免 node->get_parameter() 对未声明参数抛异常。
  const auto full_name = [&parameter_namespace](const std::string& name) {
    return parameter_namespace.empty() ? name
                                       : parameter_namespace + "." + name;
  };
  const auto read_string = [&node, &full_name](const std::string& name,
                                               std::string& value) {
    const std::string key = full_name(name);
    if (node->has_parameter(key))
      node->get_parameter(key, value);
  };
  const auto read_double = [&node, &full_name](const std::string& name,
                                               double& value) {
    const std::string key = full_name(name);
    if (node->has_parameter(key))
      node->get_parameter(key, value);
  };

  read_string("joint_a", joint_a_);
  read_string("joint_b", joint_b_);
  read_double("min_sum", min_sum_);
  read_double("max_sum", max_sum_);
  read_double("tolerance", tolerance_);

  RCLCPP_INFO(logger_, "joint_sum adapter: %.6f <= %s + %s <= %.6f",
              min_sum_, joint_a_.c_str(), joint_b_.c_str(), max_sum_);
}

std::string JointSumAdapter::getDescription() const
{
  std::ostringstream out;
  out << "JointSumLimit(" << joint_a_ << " + " << joint_b_ << " in ["
      << min_sum_ << ", " << max_sum_ << "])";
  return out.str();
}

bool JointSumAdapter::adaptAndPlan(
    const PlannerFn& planner,
    const planning_scene::PlanningSceneConstPtr& planning_scene,
    const planning_interface::MotionPlanRequest& req,
    planning_interface::MotionPlanResponse& res,
    std::vector<std::size_t>& added_path_index) const
{
  // 先让后续规划器/适配器正常规划，再校验最终轨迹。
  if (!planner(planning_scene, req, res))
    return false;

  if (!res.trajectory_ || res.trajectory_->getWayPointCount() == 0)
    return true;

  const auto& trajectory = *res.trajectory_;
  const auto robot_model = trajectory.getRobotModel();

  for (std::size_t i = 0; i < trajectory.getWayPointCount(); ++i)
  {
    const auto& waypoint = trajectory.getWayPoint(i);
    double a = 0.0;
    double b = 0.0;
    try
    {
      // getVariablePosition() 在变量不存在时抛异常；hand 组的轨迹也可能
      // 被送到这里，此时直接跳过检查即可。
      a = waypoint.getVariablePosition(joint_a_);
      b = waypoint.getVariablePosition(joint_b_);
    }
    catch (const std::exception&)
    {
      RCLCPP_WARN_ONCE(logger_,
                       "joint_sum adapter: 轨迹中没有变量 '%s' 或 '%s'，跳过检查",
                       joint_a_.c_str(), joint_b_.c_str());
      return true;
    }
    (void)robot_model;

    const double sum = a + b;
    if (sum < min_sum_ - tolerance_ || sum > max_sum_ + tolerance_)
    {
      RCLCPP_ERROR(
          logger_,
          "规划轨迹违反联合限位: waypoint %zu, %s(% .4f) + %s(% .4f) = % .4f, "
          "允许范围 [%.4f, %.4f]",
          i, joint_a_.c_str(), a, joint_b_.c_str(), b, sum,
          min_sum_, max_sum_);
      res.error_code_.val = moveit_msgs::msg::MoveItErrorCodes::FAILURE;
      res.trajectory_.reset();
      return false;
    }
  }

  RCLCPP_DEBUG(logger_, "joint_sum adapter: %zu 个路点全部满足联合限位",
               trajectory.getWayPointCount());
  return true;
}

}  // namespace moveit_joint_sum_adapter

PLUGINLIB_EXPORT_CLASS(moveit_joint_sum_adapter::JointSumAdapter,
                       planning_request_adapter::PlanningRequestAdapter)
