#include "grab_by_moveit/control.hpp"

#include <future>

#include <control_msgs/action/gripper_command.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp_action/rclcpp_action.hpp>

class Armplanner : public rclcpp::Node {
    public:
    using Control = control_interfaces::action::Control;
    using GoalHandleControl = rclcpp_action::ServerGoalHandle<Control>;
    using Gripper = control_msgs::action::GripperCommand;
    explicit Armplanner() : Node("armplanner", rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true)){
        RCLCPP_INFO(this->get_logger(), "Armplanner Node started...");
        // 声明参数
        this->get_parameter_or<bool>("debug", debug, false);
        this->get_parameter_or<double>("approach_distance", approach_distance, 0.1); // 抓取前的预备距离
        // 视觉插入位姿的保鲜时间：超过这个时间没有新消息就拒绝 INSERT
        this->get_parameter_or<double>("vision_timeout", vision_timeout, 2.0);
        // 目标圆柱的位姿，实际上应该由图像识别的话题订阅得到
        this->get_parameter_or<double>("target_x", target_x, 0.5);
        this->get_parameter_or<double>("target_y", target_y, 0.0);
        this->get_parameter_or<double>("target_z", target_z, 0.5);
        this->get_parameter_or<double>("target_roll", target_roll, 0.0);
        this->get_parameter_or<double>("target_pitch", target_pitch, 0.0);
        this->get_parameter_or<double>("target_yaw", target_yaw, 0.0);
        RCLCPP_INFO(this->get_logger(), "Parameters: target_x=%.2f, target_y=%.2f, target_z=%.2f, target_roll=%.2f, target_pitch=%.2f, target_yaw=%.2f",
                    target_x, target_y, target_z, target_roll, target_pitch, target_yaw);
        // 人工提前标定的固定抓取位姿（GRASP=112 使用）。未配置时兼容旧参数。
        this->get_parameter_or<double>("grasp_x", grasp_x, target_x);
        this->get_parameter_or<double>("grasp_y", grasp_y, target_y);
        this->get_parameter_or<double>("grasp_z", grasp_z, target_z);
        this->get_parameter_or<double>("grasp_roll", grasp_roll, target_roll);
        this->get_parameter_or<double>("grasp_pitch", grasp_pitch, target_pitch);
        this->get_parameter_or<double>("grasp_yaw", grasp_yaw, target_yaw);
        RCLCPP_INFO(this->get_logger(),
            "Grasp pose: x=%.3f y=%.3f z=%.3f rpy=(%.3f, %.3f, %.3f)",
            grasp_x, grasp_y, grasp_z, grasp_roll, grasp_pitch, grasp_yaw);
        // 第一个旋转中心(相对spike)
        this->get_parameter_or<double>("center1_x", center1_x, 0.0);
        this->get_parameter_or<double>("center1_y", center1_y, 0.110);
        this->get_parameter_or<double>("center1_z", center1_z, -0.16425);
        // 第一个旋转轴
        this->get_parameter_or<double>("axis1_x", axis1_x, 1.0);
        this->get_parameter_or<double>("axis1_y", axis1_y, 0.0);
        this->get_parameter_or<double>("axis1_z", axis1_z, 0.0);
        // 第二个旋转轴
        this->get_parameter_or<double>("axis2_x", axis2_x, 0.0);
        this->get_parameter_or<double>("axis2_y", axis2_y, 1.0);
        this->get_parameter_or<double>("axis2_z", axis2_z, 0.0);
        // 两次旋转角度
        this->get_parameter_or<double>("rotation1_angle", rotation1_angle, 1.57);
        this->get_parameter_or<double>("rotation2_angle", rotation2_angle, 0.9);
        // 第二个旋转中心(相对spike)
        this->get_parameter_or<double>("center2_x", center2_x, 0.0);
        this->get_parameter_or<double>("center2_y", center2_y, 0.0);
        this->get_parameter_or<double>("center2_z", center2_z, -0.16425);

        // 能量核心的位姿（相对link6）
        // if (!HoleOnRight){
            this->get_parameter_or<double>("spike_x_1", spike_x_1, 0.0);
            this->get_parameter_or<double>("spike_y_1", spike_y_1, 0.0);
            this->get_parameter_or<double>("spike_z_1", spike_z_1, 0.077);
            this->get_parameter_or<double>("spike_roll_1", spike_roll_1, 0.0);
            this->get_parameter_or<double>("spike_pitch_1", spike_pitch_1, -1.57);
            this->get_parameter_or<double>("spike_yaw_1", spike_yaw_1, -0.912);
        // } else {
            this->get_parameter_or<double>("spike_x_2", spike_x_2, 0.0);
            this->get_parameter_or<double>("spike_y_2", spike_y_2, 0.0);
            this->get_parameter_or<double>("spike_z_2", spike_z_2, 0.077);
            this->get_parameter_or<double>("spike_roll_2", spike_roll_2, 3.14159);
            this->get_parameter_or<double>("spike_pitch_2", spike_pitch_2, -1.57);
            this->get_parameter_or<double>("spike_yaw_2", spike_yaw_2, 0.912);
        // }

        // 组装位姿变量
        target_pose = setpose(target_x, target_y, target_z, target_roll, target_pitch, target_yaw);
        // 人工设定的固定抓取位姿；INSERT 只覆盖 target_pose，不会改这里
        grasp_pose_fixed = setpose(grasp_x, grasp_y, grasp_z,
                                   grasp_roll, grasp_pitch, grasp_yaw);
        link6_to_spike_pose_left = setpose(spike_x_1, spike_y_1, spike_z_1, spike_roll_1, spike_pitch_1, spike_yaw_1);
        link6_to_spike_pose_right = setpose(spike_x_2, spike_y_2, spike_z_2, spike_roll_2, spike_pitch_2, spike_yaw_2);
        spike_to_center1_pose = setpose(center1_x, center1_y, center1_z, 0.0, 0.0, 0.0);
        spike_to_center2_pose = setpose(center2_x, center2_y, center2_z, 0.0, 0.0, 0.0);

        
        // 绑定能量核心位姿声明
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            bind(&Armplanner::check_spike_orientation, this));

        using namespace std::placeholders;

        this->action_server_ = rclcpp_action::create_server<Control>(
        this, "my_control",
        std::bind(&Armplanner::handle_goal, this, _1, _2),
        std::bind(&Armplanner::handle_cancel, this, _1),
        std::bind(&Armplanner::handle_accepted, this, _1));

        // 夹爪：hand_controller (GripperActionController) 的 action
        gripper_client_ = rclcpp_action::create_client<Gripper>(
            this, "/hand_controller/gripper_cmd");

        // 初始化ROS执行器
        marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>("visualization_marker", 50);
        transform_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(*this);
        buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        listener_ = std::make_shared<tf2_ros::TransformListener>(*buffer_);
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            bind(&Armplanner::publish_transform, this));

        // 初始化moveit
        using moveit::planning_interface::MoveGroupInterface;
        // 创建 MoveIt MoveGroup 消息接口
        arm_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(std::shared_ptr<rclcpp::Node>(this, [](auto*){}), "arm");
        // 实机首次调试建议低速；确认动作正确后再逐步提高。
        double max_vel = 0.3, max_acc = 0.3;
        this->get_parameter_or<double>("max_velocity_scaling", max_vel, 0.3);
        this->get_parameter_or<double>("max_acceleration_scaling", max_acc, 0.3);
        arm_->setMaxVelocityScalingFactor(max_vel);
        arm_->setMaxAccelerationScalingFactor(max_acc);
        RCLCPP_INFO(this->get_logger(),
            "MoveIt 速度/加速度缩放：%.2f / %.2f", max_vel, max_acc);

        // 初始化订阅者，订阅图像识别节点发布的pose信息
        pose_subscribe_ = this->create_subscription<geometry_msgs::msg::Pose>("/target_pose", 10,
            [this](geometry_msgs::msg::Pose::SharedPtr msg)
            {
                latest_msg_ = *msg;
                last_target_time_ = this->now();
                have_target_pose_ = true;
            });

        // 新视觉桥接（vision_to_moveit.py）输出的是 base_link 下的
        // PoseStamped，话题 /vision/target_pose；旧检测节点直接发 Pose
        // 到 /target_pose。两个都收，INSERT 用最新一帧。
        std::string vision_pose_topic = "/vision/target_pose";
        this->get_parameter_or<std::string>(
            "vision_pose_topic", vision_pose_topic, vision_pose_topic);
        vision_pose_subscribe_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            vision_pose_topic, 10,
            [this](geometry_msgs::msg::PoseStamped::SharedPtr msg)
            {
                latest_msg_ = msg->pose;
                last_target_time_ = this->now();
                have_target_pose_ = true;
            });

    }

    private:
    rclcpp_action::Server<Control>::SharedPtr action_server_;
    rclcpp_action::Client<Gripper>::SharedPtr gripper_client_;

    // position: 0.0 = 松开，1.0 = 夹住（hardware_interface_arm 会按 >0.5 映射 effort）
    bool set_gripper(double position, double max_effort = 10.0) {
        if (!gripper_client_->wait_for_action_server(std::chrono::seconds(2))) {
            RCLCPP_ERROR(this->get_logger(), "夹爪 action server 不可用");
            return false;
        }
        Gripper::Goal goal;
        goal.command.position = position;
        goal.command.max_effort = max_effort;

        auto goal_future = gripper_client_->async_send_goal(goal);
        if (goal_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            RCLCPP_ERROR(this->get_logger(), "夹爪目标发送超时");
            return false;
        }
        auto goal_handle = goal_future.get();
        if (!goal_handle) {
            RCLCPP_ERROR(this->get_logger(), "夹爪目标被拒绝");
            return false;
        }

        auto result_future = gripper_client_->async_get_result(goal_handle);
        if (result_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            RCLCPP_ERROR(this->get_logger(), "夹爪动作执行超时");
            return false;
        }
        auto result = result_future.get();
        bool ok = (result.code == rclcpp_action::ResultCode::SUCCEEDED);
        RCLCPP_INFO(this->get_logger(), "夹爪 position=%.1f -> %s",
                    position, ok ? "成功" : "失败");
        return ok;
    }
    std::shared_ptr<moveit::planning_interface::MoveGroupInterface> arm_;
    std::mutex moveit_mutex_;
    rclcpp::Subscription<geometry_msgs::msg::Pose>::SharedPtr pose_subscribe_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr vision_pose_subscribe_;
    geometry_msgs::msg::Pose latest_msg_;
    bool have_target_pose_ = false;
    rclcpp::Time last_target_time_;
    double vision_timeout = 2.0;
    // ROS 执行器
    std::shared_ptr<tf2_ros::Buffer> buffer_;
    std::shared_ptr<tf2_ros::TransformListener> listener_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_;
    std::shared_ptr<tf2_ros::TransformBroadcaster> transform_broadcaster_;
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::TimerBase::SharedPtr spike_timer_;
    // 参数声明
    bool debug; // 调试模式
    double approach_distance; // 放置前的预备距离
    double target_x, target_y, target_z, target_roll, target_pitch, target_yaw; // 视觉/旧流程目标
    double grasp_x, grasp_y, grasp_z, grasp_roll, grasp_pitch, grasp_yaw;       // 固定抓取位姿
    bool HoleOnRight = true; // 孔在左侧还是右侧
    double spike_x_1, spike_y_1, spike_z_1, spike_roll_1, spike_pitch_1, spike_yaw_1; // 能量核心相对link6的位姿
    double spike_x_2, spike_y_2, spike_z_2, spike_roll_2, spike_pitch_2, spike_yaw_2; // 能量核心相对link6的位姿
    double center1_x, center1_y, center1_z, axis1_x, axis1_y, axis1_z, rotation1_angle; // 第一次旋转(相对spike)
    double center2_x, center2_y, center2_z, axis2_x, axis2_y, axis2_z, rotation2_angle; // 第二次旋转(相对spike)
    // 参数传入的变量
    geometry_msgs::msg::Pose target_pose,            // 插入目标（视觉或参数）
                             grasp_pose_fixed,       // 人工设定的固定抓取位姿
                             link6_to_spike_pose,    // spike相对link6的位姿
                             link6_to_spike_pose_left,    // spike相对link6的位姿
                             link6_to_spike_pose_right,    // spike相对link6的位姿
                             spike_to_center1_pose,  // 第一个旋转中心相对spike的位姿
                             spike_to_center2_pose;  // 第二个旋转中心相对spike的位姿


    geometry_msgs::msg::Pose searchPose(std::string frame){
        geometry_msgs::msg::TransformStamped link6_pose_stamped;
        try {
            // 核心：调用Buffer的lookupTransform查询变换
            link6_pose_stamped = buffer_->lookupTransform(
                "world",
                frame,
                tf2::TimePointZero,
                tf2::durationFromSec(5.0)
            );
            RCLCPP_INFO(this->get_logger(), "成功查询到 %s → %s 的TF变换", 
                        frame.c_str(), "world");
        } catch (const tf2::TransformException &ex) {
            // 捕获所有TF相关异常，打印错误信息
            RCLCPP_ERROR(this->get_logger(), "TF变换查询失败：%s", ex.what());
        }
        geometry_msgs::msg::Pose pose;
        pose.position.x = link6_pose_stamped.transform.translation.x;
        pose.position.y = link6_pose_stamped.transform.translation.y;
        pose.position.z = link6_pose_stamped.transform.translation.z;
        pose.orientation.w = link6_pose_stamped.transform.rotation.w;
        pose.orientation.x = link6_pose_stamped.transform.rotation.x;
        pose.orientation.y = link6_pose_stamped.transform.rotation.y;
        pose.orientation.z = link6_pose_stamped.transform.rotation.z;
        return pose;
    }
    // moveit函数
    auto make_plan(){
        moveit::planning_interface::MoveGroupInterface::Plan msg;
        bool ok = (arm_->plan(msg) ==
            moveit::core::MoveItErrorCode::SUCCESS);
        return std::make_pair(ok, msg);
    }
    /*
     @brief: 第0步：将物体移动到目标圆柱上方
    */
    bool step0(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);

        arm_->setStartStateToCurrentState();       
        geometry_msgs::msg::Pose pose0;
        pose0 = setpose(0, 0, 0.15, 0, 0, 0);
        pose0 = target_pose * pose0;
        feedback_pose = pose0;

        if(debug){
            createMarker_axe(target_pose, 100, marker_pub_, 0.02);
            createMarker_axe(pose0, 0, marker_pub_, 0.02, 0.0, 1.0, 0);
        }
        arm_->setPoseTarget(pose0*~link6_to_spike_pose);

        auto [success, plan] = make_plan();
        if(success){
            arm_->execute(plan);
            RCLCPP_INFO(this->get_logger(), "Plan 1 successed.");
            return true;
        }
        else {
            RCLCPP_ERROR(this->get_logger(), "Planning failed.");
            return false;
        }
    }
    /*
    @brief: 第一步：将物体插入圆柱
    */
    bool step1(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);
        moveit_msgs::msg::RobotTrajectory trajectory;
        feedback_pose = target_pose;
        const double jump_threshold = 0.0;
        const double eef_step = 0.01;
        double fraction = arm_->computeCartesianPath({target_pose*~link6_to_spike_pose}, eef_step, jump_threshold, trajectory);
        RCLCPP_INFO(this->get_logger(), "\033[0;32m Plan 1 (Cartesian path) (%.2f%% achieved) \033[0m", fraction * 100.0);
        if(fraction < 0.9){
            RCLCPP_WARN(this->get_logger(), "\033[0;33m Cartesian path is not full! Enter fix mode... \033[0m");
            return false;
        }
        arm_->execute(trajectory);
        return true;
    }
    /*
    @brief: 第二步：将物体沿自身y轴平移100mm
    */
    bool step2(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);
        moveit_msgs::msg::RobotTrajectory trajectory;
        geometry_msgs::msg::Pose object_pose, pose, pose2;
        pose2 = setpose(0, 0.1, 0, 0, 0, 0);
        object_pose = target_pose*pose2;
        pose2 = object_pose*~link6_to_spike_pose;
        feedback_pose = object_pose;

        std::vector<geometry_msgs::msg::Pose> waypoints;
        // for (int i=1;i<=10; i++){
        //     pose.position = pose2.position+0.1*i/10;
        //     object_pose = target_pose*pose;
        //     pose2 = object_pose*~link6_to_spike_pose;
        //     waypoints.push_back(pose2);
        // }
        const double jump_threshold = 0.0;
        const double eef_step = 0.002;
        double fraction = arm_->computeCartesianPath({pose2}, eef_step, jump_threshold, trajectory);
        RCLCPP_INFO(this->get_logger(), "\033[0;32m Plan 2 (Cartesian path) (%.2f%% achieved) \033[0m", fraction * 100.0);
        if(debug){
            createMarker_axe(object_pose, 0, marker_pub_, 0.02);
            createMarker_axe(pose2, 1, marker_pub_, 0.02, 0.0, 1.0, 0.0);
        }
        if(fraction < 0.9){
            RCLCPP_WARN(this->get_logger(), "\033[0;33m Cartesian path is not full! Enter fix mode... \033[0m");
            return false;
        }
        arm_->execute(trajectory);

        return true;
    }
    /*
    @brief: 第三步：将物体折上去
    */
    bool step3(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);
        geometry_msgs::msg::Pose object_pose, center_pose_1;
        arm_->setStartStateToCurrentState();   
        moveit_msgs::msg::RobotTrajectory trajectory;

        object_pose = searchPose("spike");
        center_pose_1 = object_pose*spike_to_center1_pose;

        std::vector<geometry_msgs::msg::Pose> waypoints = circleWaypoints(object_pose, center_pose_1, {axis1_x, axis1_y, axis1_z}, rotation1_angle, 15); // spike需要到达的路径点组合

        if (!waypoints.empty())
        {
            feedback_pose = waypoints.back();
        }

        std::vector<geometry_msgs::msg::Pose> normalized_waypoints; // 转换过后link6需要到达的路径点组合
        for(long i=0; i<waypoints.size(); i++){
            normalized_waypoints.push_back(waypoints[i]*~link6_to_spike_pose);
            if(debug){
                createMarker_spere(waypoints[i], i+2, marker_pub_, 0.02, 0.0, 255.0, 0.0, 1.0);
                createMarker_axe(waypoints[i], i+2, marker_pub_, 0.01);
            }
        }

        const double jump_threshold = 0.0;
        const double eef_step = 0.02;
        double fraction = arm_->computeCartesianPath(normalized_waypoints, eef_step, jump_threshold, trajectory);
        RCLCPP_INFO(this->get_logger(), "\033[0;32m Plan 3 (Cartesian path) (%.2f%% achieved) \033[0m", fraction * 100.0);
        if (fraction <= 0.92){
            RCLCPP_WARN(this->get_logger(), "\033[0;33m Cartesian path is not full! Enter fix mode... \033[0m");
            return false;
        }
        arm_->execute(trajectory);

        return true;
    }

    /*
    @brief: 第四步：将物体偏移一定角度
    */
    bool step4(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);

        moveit_msgs::msg::RobotTrajectory trajectory;
        std::vector<geometry_msgs::msg::Pose> waypoints, normalized_waypoints;
        geometry_msgs::msg::Pose object_pose, center_pose_2;
        object_pose = searchPose("spike");
        center_pose_2 = object_pose*spike_to_center2_pose;
        waypoints = circleWaypoints(object_pose, center_pose_2, {axis2_x, axis2_y, axis2_z}, rotation2_angle, 7);

        
        for(long i=0; i<waypoints.size(); i++){
            normalized_waypoints.push_back(waypoints[i]*~link6_to_spike_pose);
            if(debug){
                createMarker_spere(waypoints[i], i+2, marker_pub_, 0.02, 0.0, 255.0, 0.0, 1.0);
                createMarker_axe(waypoints[i], i+2, marker_pub_, 0.01);
            }
        }
        const double jump_threshold = 0.0;
        const double eef_step = 0.02;
        double fraction = arm_->computeCartesianPath(normalized_waypoints, eef_step, jump_threshold, trajectory);
        RCLCPP_INFO(this->get_logger(), "\033[0;32m Plan 4 (Cartesian path) (%.2f%% achieved) \033[0m", fraction * 100.0);
        if (fraction <= 0.92){
            RCLCPP_WARN(this->get_logger(), "\033[0;33m Cartesian path is not full! Enter fix mode... \033[0m");
            return false;
        }
        arm_->execute(trajectory);
        
        return true;
    }
        
    /*
    step4
    */
   /* 旋转中心版
   bool step4(geometry_msgs::msg::Pose& feedback_pose){
        std::lock_guard<std::mutex> lock(moveit_mutex_);
        moveit_msgs::msg::RobotTrajectory trajectory;
        std::vector<geometry_msgs::msg::Pose> waypoints, normalized_waypoints;
        geometry_msgs::msg::Pose object_pose, new_pose;
        object_pose = searchPose("spike");
        int num_points = 5;
        for(int i=1; i<=num_points; i++){
            new_pose = object_pose*setpose(0, 0, 0, 0, 0, 3.14*rotation2_angle*i/num_points/180);
            waypoints.push_back(new_pose*~link6_to_spike_pose);
            if(debug){
                createMarker_axe(new_pose, i+2, marker_pub_, 0.02);
            }
        }
        const double jump_threshold = 0.0;
        const double eef_step = 0.02;
        double fraction = arm_->computeCartesianPath(waypoints, eef_step, jump_threshold, trajectory);
        RCLCPP_INFO(this->get_logger(), "\033[0;32m Plan 4 (Cartesian path) (%.2f%% achieved) \033[0m", fraction * 100.0);
        if (fraction <= 0.98){
            RCLCPP_WARN(this->get_logger(), "\033[0;33m Cartesian path is not full! Enter fix mode... \033[0m");
            return false;
        }

        if(debug){
            visual_tools_->trigger();
            visual_tools_->prompt("Press 'next' in the RvizVisualToolsGui window to continue the demo");
        }
        arm_->execute(trajectory);
        feedback_pose = new_pose;
        return true;

       }  */
    /*
    @brief: 简单地把 arm 规划到给定 link6 位姿；用于固定抓取位姿
    */
    bool move_to_pose(const geometry_msgs::msg::Pose& pose, const std::string& tag){
        std::lock_guard<std::mutex> lock(moveit_mutex_);
        arm_->setStartStateToCurrentState();
        arm_->setPoseTarget(pose);
        auto [success, plan] = make_plan();
        if(!success){
            RCLCPP_ERROR(this->get_logger(), "%s: MoveIt 规划失败", tag.c_str());
            return false;
        }
        arm_->execute(plan);
        RCLCPP_INFO(this->get_logger(), "%s: 已到达目标位姿", tag.c_str());
        return true;
    }

    /*
    @brief: 抓取目标。位姿来自 params.yaml 的 target_*，人工提前设定，运行中不变。
    */
    bool grasp_fixed(geometry_msgs::msg::Pose& feedback_pose){
        feedback_pose = grasp_pose_fixed;
        // 先张开夹爪，再移动到抓取位，避免夹着空气/上次残留物去抓
        if(!set_gripper(0.0)){
            RCLCPP_ERROR(this->get_logger(), "固定抓取：夹爪张开失败");
            return false;
        }
        if(!move_to_pose(grasp_pose_fixed, "固定抓取")){
            return false;
        }
        return set_gripper(1.0);
    }

    /*
    @brief: 插入目标。位姿来自 /target_pose 最新一帧视觉结果；
            用 link6_to_spike_pose 换算成 link6 的规划位姿，先到上方再直插，
            最后松开夹爪。
    */
    bool insert_vision(geometry_msgs::msg::Pose& feedback_pose){
        if(!have_target_pose_){
            RCLCPP_ERROR(this->get_logger(), "插入失败：还没收到 /target_pose 视觉位姿");
            return false;
        }
        double age = (this->now() - last_target_time_).seconds();
        if(age > vision_timeout){
            RCLCPP_ERROR(this->get_logger(),
                "插入失败：/target_pose 已过期 %.2f s（阈值 %.2f s）",
                age, vision_timeout);
            return false;
        }

        target_pose = latest_msg_;
        RCLCPP_INFO(this->get_logger(),
            "使用视觉插入位姿：pos=(%.4f, %.4f, %.4f)，age=%.2f s",
            target_pose.position.x, target_pose.position.y,
            target_pose.position.z, age);

        // step0: 沿 z 抬到目标上方；step1: 沿笛卡尔直线插到目标位姿
        if(!step0(feedback_pose)){
            RCLCPP_ERROR(this->get_logger(), "插入失败：接近目标上方失败");
            return false;
        }
        if(!step1(feedback_pose)){
            RCLCPP_ERROR(this->get_logger(), "插入失败：直线插入轨迹不完整");
            return false;
        }
        return set_gripper(0.0);
    }

    // 服务端函数
    void execute(const std::shared_ptr<GoalHandleControl> goal_handle){
        auto goal = goal_handle->get_goal();
        auto feedback = std::make_shared<Control::Feedback>();
        auto result = std::make_shared<Control::Result>();
        geometry_msgs::msg::Pose feedback_pose;
        switch(goal->command){
            case Control::Goal::STEP0:
                if(step0(feedback_pose)){
                    feedback->local_seccess = true;
                    // goal_handle->publish_feedback(feedback);
                    result->global_success = true;
                    goal_handle->succeed(result);
                }
                break;
            case Control::Goal::STEP1:
                if(step1(feedback_pose)){
                    feedback->local_seccess = true;
                    // goal_handle->publish_feedback(feedback);
                    result->global_success = true;
                    goal_handle->succeed(result);
                }
                break; 
            case Control::Goal::STEP2:
                if(step2(feedback_pose)){
                    feedback->local_seccess = true;
                    // goal_handle->publish_feedback(feedback);
                    result->global_success = true;
                    goal_handle->succeed(result);
                }
                break;
            case Control::Goal::STEP3:
                if(step3(feedback_pose)){
                    feedback->local_seccess = true;
                    // goal_handle->publish_feedback(feedback);
                    result->global_success = true;
                    goal_handle->succeed(result);
                }
                break;
            case Control::Goal::STEP4:
                if(step4(feedback_pose)){
                    feedback->local_seccess = true;
                    // goal_handle->publish_feedback(feedback);
                    result->global_success = true;
                    goal_handle->succeed(result);
                }
                break;
            case Control::Goal::GRIP:
                result->global_success = set_gripper(1.0);
                goal_handle->succeed(result);
                break;
            case Control::Goal::RELEASE:
                result->global_success = set_gripper(0.0);
                goal_handle->succeed(result);
                break;
            case Control::Goal::GRASP:
                result->global_success = grasp_fixed(feedback_pose);
                goal_handle->succeed(result);
                break;
            case Control::Goal::INSERT:
                result->global_success = insert_vision(feedback_pose);
                goal_handle->succeed(result);
                break;
            case 108: // 切换能量单元方向
            {
                check_spike_orientation();
                result->global_success = true;
                goal_handle->succeed(result);
                break;
            }
            case -1:
            {
                RCLCPP_INFO(this->get_logger(), "Got Stop Request, stopping...");
                arm_->stop();
                break;
            }
            default:
                RCLCPP_INFO(this->get_logger(), "未知指令");
                break;
        }
        feedback->pose = feedback_pose;
        goal_handle->publish_feedback(feedback);
    }
    
    // 收到目标后的处理函数
    rclcpp_action::GoalResponse handle_goal(const rclcpp_action::GoalUUID& uuid,
      std::shared_ptr<const Control::Goal> goal){
        RCLCPP_INFO(this->get_logger(), "Recieved goal request with command %d", goal->command);
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
      }

    // 收到取消请求后的处理函数
    rclcpp_action::CancelResponse handle_cancel(const std::shared_ptr<GoalHandleControl> goal_handle){
        RCLCPP_INFO(this->get_logger(), "Received request to cancel goal");
        // execute(goal_handle);
        return rclcpp_action::CancelResponse::ACCEPT;

    }

    // 
    void handle_accepted(const std::shared_ptr<GoalHandleControl> goal_handle) {
        using std::placeholders::_1;
        auto goal = goal_handle->get_goal();
        if(goal->hole==100) HoleOnRight = true;
        else if(goal->hole==101) HoleOnRight = false;
        else RCLCPP_ERROR(this->get_logger(), "\033[0;31m GOT AN UNEXPECTED REQURST: goal->hole is illigal! You delivered: %d \033[0m", goal->hole);
        std::thread{std::bind(&Armplanner::execute, this, goal_handle)}.detach();
  }

    // 发布spike的TF变换
    void publish_transform(){
        geometry_msgs::msg::TransformStamped t;
        t.header.stamp = this->get_clock()->now();
        t.header.frame_id = "link6";
        t.child_frame_id = "spike";
        t.transform.translation.x = link6_to_spike_pose.position.x;
        t.transform.translation.y = link6_to_spike_pose.position.y;
        t.transform.translation.z = link6_to_spike_pose.position.z;
        t.transform.rotation = link6_to_spike_pose.orientation;
        transform_broadcaster_->sendTransform(t);
    }

    void check_spike_orientation(){
        // 能量核心的位姿（相对link6）
        if(HoleOnRight) link6_to_spike_pose = link6_to_spike_pose_right;
        else link6_to_spike_pose = link6_to_spike_pose_left;
    }
    

};


int main(int argc, char ** argv){
    // std::this_thread::sleep_for(std::chrono::seconds(10));
    rclcpp::init(argc, argv);
    auto node = std::make_shared<Armplanner>();
    // rclcpp::executors::SingleThreadedExecutor executor;
    rclcpp::executors::MultiThreadedExecutor executor; // GPT的建议,否则某些回调可能被阻塞。
    executor.add_node(node);
    executor.spin();
    rclcpp::shutdown();
}

