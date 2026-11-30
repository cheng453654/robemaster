#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <control_interfaces/msg/command_gimbal.hpp>
#include <control_interfaces/action/control.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <chrono>

class ControlClient : public rclcpp::Node
{
public:
    ControlClient() 
        : Node("control_client"), 
          previous_mode_(false),
          step_counter_(0),
          is_action_completed_(true),
          last_action_complete_time_(this->now()),
          timeout_seconds_(8.0)
    {
        RCLCPP_INFO(this->get_logger(), "Control Client Node Started");

        gimbal_state_sub_ = this->create_subscription<control_interfaces::msg::CommandGimbal>(
            "/gimbal_state",
            10,
            std::bind(&ControlClient::gimbalStateCallback, this, std::placeholders::_1));

        action_client_ = rclcpp_action::create_client<control_interfaces::action::Control>(
            this,
            "/my_control");

        RCLCPP_INFO(this->get_logger(), "Subscribed to /gimbal_state, waiting for mode change...");
        RCLCPP_INFO(this->get_logger(), "Timeout for reset: %.1f seconds", timeout_seconds_);
    }

private:
    void gimbalStateCallback(const control_interfaces::msg::CommandGimbal::SharedPtr msg)
    {
        bool current_mode = msg->mode;

        if (!previous_mode_ && current_mode)
        {
            RCLCPP_INFO(this->get_logger(), "Mode changed from 0 to 1!");
            
            // 检查是否需要重置计数器（超时检测）
            checkTimeoutAndReset();
            
            // 发送action请求
            sendActionRequest(msg);
        }
        else if (previous_mode_ && !current_mode)
        {
            RCLCPP_INFO(this->get_logger(), "Mode changed from 1 to 0");
        }

        previous_mode_ = current_mode;
    }

    void checkTimeoutAndReset()
    {
        // 如果上次action已经完成，检查是否超时
        if (is_action_completed_)
        {
            auto time_since_last_complete = (this->now() - last_action_complete_time_).seconds();
            
            if (time_since_last_complete > timeout_seconds_)
            {
                RCLCPP_WARN(this->get_logger(), "Timeout! %.1f seconds since last action completion, resetting counter", 
                           time_since_last_complete);
                step_counter_ = 0;
            }
            else
            {
                RCLCPP_INFO(this->get_logger(), "Time since last action: %.1f seconds, counter=%d", 
                           time_since_last_complete, step_counter_);
            }
        }
    }

    void sendActionRequest(const control_interfaces::msg::CommandGimbal::SharedPtr msg)
    {
        // 标记action正在进行
        is_action_completed_ = false;
        
        if (!action_client_->wait_for_action_server(std::chrono::seconds(10)))
        {
            RCLCPP_ERROR(this->get_logger(), "Action server not available!");
            is_action_completed_ = true;
            return;
        }

        // 根据计数器选择要发送的STEP命令
        int command = getCommandForStep(step_counter_);
        
        control_interfaces::action::Control::Goal goal;
        goal.command = command;
        goal.hole = 0;

        RCLCPP_INFO(this->get_logger(), "Sending goal: step_counter=%d, command=%d, hole=%d", 
                   step_counter_, command, goal.hole);

        auto send_goal_options = rclcpp_action::Client<control_interfaces::action::Control>::SendGoalOptions();

        // Result 回调
        send_goal_options.result_callback = [this](const rclcpp_action::ClientGoalHandle<control_interfaces::action::Control>::WrappedResult & result)
        {
            // 标记action完成，并记录完成时间
            is_action_completed_ = true;
            last_action_complete_time_ = this->now();
            
            switch (result.code)
            {
                case rclcpp_action::ResultCode::SUCCEEDED:
                    RCLCPP_INFO(this->get_logger(), "Action succeeded! global_success=%d, now counter=%d", 
                               result.result->global_success, step_counter_);
                    // 只有成功时才增加计数器
                    if (step_counter_ < 4)
                    {
                        step_counter_++;
                    }
                    else
                    {
                        RCLCPP_INFO(this->get_logger(), "Already at max step (STEP4), staying at %d", step_counter_);
                    }
                    break;
                case rclcpp_action::ResultCode::ABORTED:
                    RCLCPP_ERROR(this->get_logger(), "Action was aborted");
                    break;
                case rclcpp_action::ResultCode::CANCELED:
                    RCLCPP_WARN(this->get_logger(), "Action was canceled");
                    break;
                default:
                    RCLCPP_ERROR(this->get_logger(), "Unknown result code");
                    break;
            }
        };

        // Feedback 回调
        send_goal_options.feedback_callback = [this](
            rclcpp_action::ClientGoalHandle<control_interfaces::action::Control>::SharedPtr goal_handle,
            const std::shared_ptr<const control_interfaces::action::Control::Feedback> feedback)
        {
            RCLCPP_INFO(this->get_logger(), "Feedback: local_success=%d", feedback->local_seccess);
        };

        action_client_->async_send_goal(goal, send_goal_options);
    }

    int getCommandForStep(int step)
    {
        switch (step)
        {
            case 0: return control_interfaces::action::Control::Goal::STEP0;
            case 1: return control_interfaces::action::Control::Goal::STEP1;
            case 2: return control_interfaces::action::Control::Goal::STEP2;
            case 3: return control_interfaces::action::Control::Goal::STEP3;
            case 4: return control_interfaces::action::Control::Goal::STEP4;
            default: return control_interfaces::action::Control::Goal::CANCEL;
        }
    }

    rclcpp::Subscription<control_interfaces::msg::CommandGimbal>::SharedPtr gimbal_state_sub_;
    rclcpp_action::Client<control_interfaces::action::Control>::SharedPtr action_client_;
    
    // 状态跟踪变量
    bool previous_mode_;
    int step_counter_;  // STEP计数器：0->STEP0, 1->STEP1, ..., 4->STEP4
    bool is_action_completed_;  // 标记上次action是否完成
    rclcpp::Time last_action_complete_time_;  // 上次action完成的时间
    double timeout_seconds_;  // 超时时间（秒）
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ControlClient>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}