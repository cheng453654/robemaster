#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <moveit/planning_request_adapter/planning_request_adapter.h>
#include <rclcpp/logger.hpp>

namespace moveit_joint_sum_adapter
{

/**
 * 规划结果校验适配器：要求轨迹上每个路点都满足
 *
 *     joint_a + joint_b ∈ [min_sum, max_sum]
 *
 * 实机固件对 joint2 + joint3 有这条联合限位；MoveIt 的 URDF/SRDF
 * 只能表达单关节上下限，无法表达关节角之和。把这个适配器加到
 * ompl.request_adapters 的最后，先在 MoveIt 里规划，再逐点检查；
 * 一旦越界就把响应标成 FAILURE，RViz 的 Plan 会直接失败，而不是
 * 规划成功后被固件悄悄截断。
 */
class JointSumAdapter : public planning_request_adapter::PlanningRequestAdapter
{
public:
  void initialize(const rclcpp::Node::SharedPtr& node,
                  const std::string& parameter_namespace) override;

  std::string getDescription() const override;

  bool adaptAndPlan(const PlannerFn& planner,
                    const planning_scene::PlanningSceneConstPtr& planning_scene,
                    const planning_interface::MotionPlanRequest& req,
                    planning_interface::MotionPlanResponse& res,
                    std::vector<std::size_t>& added_path_index) const override;

private:
  std::string joint_a_{"joint2"};
  std::string joint_b_{"joint3"};
  double min_sum_{-4.6};
  double max_sum_{-1.5707963267948966};
  // 允许 1e-6 rad 的数值误差，避免刚好落在边界上的路点被误判。
  double tolerance_{1e-6};
  rclcpp::Logger logger_{rclcpp::get_logger("joint_sum_adapter")};
};

}  // namespace moveit_joint_sum_adapter
