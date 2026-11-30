#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <termios.h>
#include <unistd.h>
#include <thread>
#include <chrono>

#include "control_interfaces/action/control.hpp"

using Control = control_interfaces::action::Control;
using GoalHandleControl = rclcpp_action::ClientGoalHandle<Control>;

class ArmClient : public rclcpp::Node
{
public:
    ArmClient() : Node("arm_client")
    {
        client_ = rclcpp_action::create_client<Control>(this, "move_robot");
        RCLCPP_INFO(get_logger(), "ArmClient node started...");
        current_step_ = 0;
        sequence_running_ = false;
    }

    ~ArmClient() {
        reset_terminal_mode();
    }

    // 开始动作序列
    void start_sequence(int hole)
    {
        if(sequence_running_){
            RCLCPP_WARN(get_logger(), "Sequence already running, wait for it to finish.");
            return;
        }

        hole_ = hole;
        current_step_ = Control::Goal::STEP0;
        sequence_running_ = true;

        send_step(current_step_);
    }

    // 键盘监听循环
    void run_keyboard_loop()
    {
        set_conio_terminal_mode();

        while (rclcpp::ok()) {
            if(kbhit()) {
                char c = getchar();
                if(c == 'i' || c == 'I') {
                    hole_ = 100;
                    RCLCPP_INFO(get_logger(), "Set hole LEFT");
                }
                else if(c == 'o' || c == 'O') {
                    hole_ = 101;
                    RCLCPP_INFO(get_logger(), "Set hole RIGHT");
                }
                else if(c == ' ') {
                    RCLCPP_INFO(get_logger(), "Starting steps sequence...");
                    start_sequence(hole_);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }

private:
    rclcpp_action::Client<Control>::SharedPtr client_;
    int current_step_;
    int hole_;
    bool sequence_running_;

    // 发送某一步 goal
    void send_step(int step)
    {
        if(!client_->wait_for_action_server(std::chrono::seconds(2))){
            RCLCPP_ERROR(get_logger(), "Action server not available");
            sequence_running_ = false;
            return;
        }

        auto goal_msg = Control::Goal();
        goal_msg.command = step;
        goal_msg.hole = hole_;

        auto options = rclcpp_action::Client<Control>::SendGoalOptions();

        // Feedback 回调：服务端每步完成后触发
        options.feedback_callback = [this](GoalHandleControl::SharedPtr,
                                           const std::shared_ptr<const Control::Feedback> feedback){
            if(feedback->local_seccess){
                RCLCPP_INFO(get_logger(), "Step %d completed successfully", current_step_);
                std::this_thread::sleep_for(std::chrono::milliseconds(50));

                if(current_step_ < Control::Goal::STEP4){
                    current_step_++;
                    send_step(current_step_);
                }
            } else {
                RCLCPP_ERROR(get_logger(), "Step %d failed! Aborting sequence.", current_step_);
                sequence_running_ = false;
            }
        };

        // Result 回调：最后一步完成
        options.result_callback = [this](const GoalHandleControl::WrappedResult & result){
            if(result.code == rclcpp_action::ResultCode::SUCCEEDED && result.result->global_success){
                RCLCPP_INFO(get_logger(), "Whole sequence completed successfully!");
            } else {
                RCLCPP_ERROR(get_logger(), "Sequence failed or canceled!");
            }
            sequence_running_ = false;
        };

        client_->async_send_goal(goal_msg, options);
    }

    // ======== 键盘监听工具函数 =========
    struct termios orig_termios;

    void reset_terminal_mode()
    {
        tcsetattr(0, TCSANOW, &orig_termios);
    }

    void set_conio_terminal_mode()
    {
        struct termios new_termios;
        tcgetattr(0, &orig_termios);
        memcpy(&new_termios, &orig_termios, sizeof(new_termios));
        new_termios.c_lflag &= ~(ICANON | ECHO);
        tcsetattr(0, TCSANOW, &new_termios);
    }

    int kbhit()
    {
        struct timeval tv = {0, 0};
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(0, &fds);
        return select(1, &fds, nullptr, nullptr, &tv) > 0;
    }
};

int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ArmClient>();
    node->run_keyboard_loop();
    rclcpp::shutdown();
    return 0;
}