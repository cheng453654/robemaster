#include <memory>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"
#include "tf2_ros/buffer.h"

#include "control_interfaces/action/control.hpp"

/*
   * @brief 创建一个球形Marker用于可视化，默认生成红色半透明球体
   * @param pose 目标球体的位姿
   * @param id Marker的唯一ID
   * @param marker_pub_ Marker的发布者
   * @param scale 球体的缩放比例，默认值为0.05
   * @param r 红色通道值，默认值为1.0
   * @param g 绿色通道值，默认值为0.0
   * @param b 蓝色通道值，默认值为0.0
   * @param a 透明度值，默认值为0.8
   */
  void createMarker_spere(const geometry_msgs::msg::Pose& pose,int id, rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_, float scale=0.05, float r=1.0, float g=0.0, float b=0.0, float a=0.8){
    // --- 可视化部分 --- //
    visualization_msgs::msg::Marker marker;
    // 设置marker的基本属性
    marker.header.frame_id = "world";
    marker.header.stamp = rclcpp::Clock().now();
    marker.ns = "points";
    marker.id = id;
    marker.type = visualization_msgs::msg::Marker::SPHERE;
    marker.action = visualization_msgs::msg::Marker::ADD;
    // 设置点的位姿
    marker.pose.position = pose.position;
    marker.pose.orientation = pose.orientation;
    // 设置点的大小和颜色
    marker.scale.x = scale;
    marker.scale.y = scale;
    marker.scale.z = scale;
    marker.color.a = a; // 不透明度
    marker.color.r = r; // 红色
    marker.color.g = g;
    marker.color.b = b;
    marker_pub_->publish(marker);
    rclcpp::sleep_for(std::chrono::milliseconds(100));
}

  /*
   * @brief: 创建一个箭头形Marker用于可视化
   * @param pose 目标箭头的位姿
   * @param id Marker的唯一ID
   * @param marker_pub_ Marker的发布者
   * @param scale 箭头的缩放比例，默认值为0.1
   * @param r 红色通道值，默认值为1.0
   * @param g 绿色通道值，默认值为0.0
   * @param b 蓝色通道值，默认值为0.0
   * @param a 透明度值，默认值为0.9
   * @note 箭头指向x正方向，宽度方向为y，厚度方向为z
   */
  void createMarker_axe(const geometry_msgs::msg::Pose& pose, int id, rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_, double scale=0.1, double r=1.0, double g=0.0, double b=0.0, double a=0.9){
    // --- 可视化部分 --- //
    visualization_msgs::msg::Marker marker;
    // 设置marker的基本属性
    marker.header.frame_id = "world";
    marker.header.stamp = rclcpp::Clock().now();
    marker.ns = "axes";
    marker.id = id;
    marker.type = visualization_msgs::msg::Marker::ARROW;
    marker.action = visualization_msgs::msg::Marker::ADD;
    // 设置点的位姿
    marker.pose.position = pose.position;
    marker.pose.orientation = pose.orientation;
    // 设置点的大小和颜色
    marker.scale.x = scale * 7; // 箭头长度
    marker.scale.y = scale * 1.5;     // 箭头宽度
    marker.scale.z = scale;     // 箭头高度
    marker.color.a = a;       // 不透明度
    marker.color.r = r;       // 红色
    marker.color.g = g;
    marker.color.b = b;
    marker_pub_->publish(marker);
    rclcpp::sleep_for(std::chrono::milliseconds(100));
  }

  /*
   * @brief 根据给定的平移和欧拉角设置位姿
   * @param x 位置的x坐标
   * @param y 位置的y坐标
   * @param z 位置的z坐标
   * @param roll 绕x轴的旋转角（弧度）
   * @param pitch 绕y轴的旋转角（弧度）
   * @param yaw 绕z轴的旋转角（弧度）
   * @return 返回设置好的geometry_msgs::msg::Pose类型的位姿
   */
  geometry_msgs::msg::Pose setpose(double x, double y, double z, const tf2Scalar roll, const tf2Scalar pitch, const tf2Scalar yaw){
    geometry_msgs::msg::Pose pose;
    tf2::Quaternion quat;
    quat.setRPY(roll, pitch, yaw);
    pose.position.x = x;
    pose.position.y = y;
    pose.position.z = z;
    pose.orientation.w = quat.w();
    pose.orientation.x = quat.x();
    pose.orientation.y = quat.y();
    pose.orientation.z = quat.z();
    return pose;
  }

  /*
   * @brief 将tf2::Transform转换为geometry_msgs::msg::Pose类型
   * @param[in] tf 输入的tf2::Transform对象
   * @param[out] pose 输出的geometry_msgs::msg::Pose对象
   */
  void tf2pose(const tf2::Transform& tf, geometry_msgs::msg::Pose& pose){
      pose.position.x = tf.getOrigin().x();
      pose.position.y = tf.getOrigin().y();
      pose.position.z = tf.getOrigin().z();
      pose.orientation.w = tf.getRotation().getW();
      pose.orientation.x = tf.getRotation().getX();
      pose.orientation.y = tf.getRotation().getY();
      pose.orientation.z = tf.getRotation().getZ();
  }
  /*
   * @brief 将geometry_msgs::msg::Pose转换为tf2::Transform类型
   * @param[in] pose 输入的geometry_msgs::msg::Pose对象
   * @param[out] tf 输出的tf2::Transform对象
   */
  void pose2tf(const geometry_msgs::msg::Pose& pose, tf2::Transform& tf){
    tf.setOrigin({pose.position.x, pose.position.y, pose.position.z});
    tf.setRotation({pose.orientation.x,
        pose.orientation.y,
        pose.orientation.z,
        pose.orientation.w,});
  }
  /*
   * @brief 重载*运算符将Pose类型进行类似tf2::Transform的乘法运算
   */
  geometry_msgs::msg::Pose operator *(const geometry_msgs::msg::Pose& pose, const geometry_msgs::msg::Pose& other){
    geometry_msgs::msg::Pose result;
    tf2::Transform tf1, tf2, tf_result;
    pose2tf(pose, tf1);
    pose2tf(other, tf2);
    tf_result = tf1 * tf2;
    tf2pose(tf_result, result);
    return result;
  }
  /*
   * @brief 重载~运算符实现Pose类型的取逆运算
   */
  geometry_msgs::msg::Pose operator ~(const geometry_msgs::msg::Pose& pose){
      tf2::Transform tf;
      pose2tf(pose, tf);
      tf2::Transform tf_inv = tf.inverse();
      geometry_msgs::msg::Pose result;
      tf2pose(tf_inv, result);
      return result;
  }

/*
 * 第三版圆弧路径计算函数，分开了其中的功能。该函数用来寻找路径点，中间部分原点为spike的参考点
 * @attention 区域坐标系中起始点的位姿是背向圆心朝外的。从此处往圆心看，y轴为上，x轴为右，z轴为外
 * @param start 起始点位姿（相对world）
 * @param center 旋转的中心点（相对world）
 * @param axis_vec 旋转轴向量（spike将相对于它的这个轴旋转）
 * @param angle 旋转角度（弧度制）
 * @param complexity 复杂度（路径点数）
*/
std::vector<geometry_msgs::msg::Pose> circleWaypoints(geometry_msgs::msg::Pose& start, geometry_msgs::msg::Pose& center, const tf2::Vector3& axis_vec, const float angle, int complexity){
    tf2::Transform start_tf, center_tf;
    pose2tf(start, start_tf);
    pose2tf(center, center_tf);
    
    // Prepare
    std::vector<geometry_msgs::msg::Pose> waypoints;
    complexity = std::max(2, complexity);

    // 初始化起始点
    tf2::Transform start_tf_relative;
    start_tf_relative.setOrigin({0, 0, 0});
    start_tf_relative.setRotation({1, 0, 0, 0}); // 单位四元数

    // 确定半径
    tf2::Vector3 center_vec = center_tf.getOrigin() - start_tf.getOrigin(); // 起始点到圆心的向量
    tf2::Vector3 start_vec = center_vec*-1; // 起始点相对圆心的向量
    double radius = center_vec.length(); // 半径

    // 确保半径不为零
    if (radius == 0.0) {
        RCLCPP_WARN(rclcpp::get_logger("node"), "Start point coincides with center, cannot generate arc.");
        return waypoints;
    }
    tf2::Vector3 axis_world =
    tf2::quatRotate(start_tf.getRotation(), axis_vec);

    // 开始旋转
    waypoints.push_back(start); // 起始点
    for(int i=1; i<=complexity; i++){
        double delta_angle = angle / complexity * i;
        geometry_msgs::msg::Pose rotated_pose;
        tf2::Transform rotated_tf;
        tf2::Quaternion quat_pos(axis_world.normalized(), delta_angle);
        tf2::Quaternion quat_rot(axis_world.normalized(), delta_angle);
        tf2::Vector3 rotated_vec = tf2::quatRotate(quat_pos, start_vec) + center_vec; // 旋转后的向量
        tf2::Quaternion rotated_quat = quat_rot; // 旋转后的四元数
        rotated_tf.setOrigin(rotated_vec + start_tf.getOrigin());
        rotated_tf.setRotation(rotated_quat * start_tf.getRotation());
        tf2pose(rotated_tf, rotated_pose);
        waypoints.push_back(rotated_pose);
    }
    return waypoints;
}
