// M3T + ROS 桥接节点
//
// 用 ROS 话题里的彩色/深度图像驱动 M3T（不直接开 RealSense，
// 避免和 d435_camera_node 抢设备），初始位姿来自 /pnp/object_pose。
//
// 话题：
//   订阅 /camera/color/image_raw      bgr8
//        /camera/depth/image_raw      32FC1（米）或 16UC1
//        /camera/color/camera_info
//        /pnp/object_pose             初始位姿；跟踪中持续比对，偏差大时重初始化
//   发布 /m3t/object_pose             PoseStamped（mesh -> camera）
//
// 参数：
//   body_yaml           M3T Body 配置文件
//   model_dir           region/depth 模型 .bin 的存放目录（首次自动生成）
//   mesh_yaw_offset_deg 物体系 -> mesh 系绕 Z 的旋转（0/90/180/270）
//   pnp_origin_height_m PnP 原点（圆柱-正方形连接处）在 mesh 里的高度（默认 0.017）
//   use_viewer          是否开 M3T 的 OpenGL 窗口
//   divergence_check    跟踪中是否持续比对 PnP，偏差大时重新初始化（默认 true）
//   divergence_translation_mm / divergence_rotation_deg
//                       判定"相差很大"的阈值
//   divergence_frames   连续多少帧偏差大才重初始化
//   divergence_cooldown_s 两次重初始化的最小间隔
//   pnp_timeout_s       PnP 位姿超过这么久没更新就不参与判定

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>

#include <Eigen/Geometry>
#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <m3t/basic_depth_renderer.h>
#include <m3t/body.h>
#include <m3t/depth_modality.h>
#include <m3t/depth_model.h>
#include <m3t/link.h>
#include <m3t/normal_viewer.h>
#include <m3t/publisher.h>
#include <m3t/region_modality.h>
#include <m3t/region_model.h>
#include <m3t/renderer_geometry.h>
#include <m3t/silhouette_renderer.h>
#include <m3t/static_detector.h>
#include <m3t/texture_modality.h>
#include <m3t/tracker.h>

namespace {

std::string VecToStr(const std::vector<float> &v) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(v[i]);
  }
  return out;
}

class RosColorCamera : public m3t::ColorCamera {
 public:
  explicit RosColorCamera(const std::string &name) : m3t::ColorCamera{name} {}
  bool SetUp() override { set_up_ = true; return true; }
  bool UpdateImage(bool /*synchronized*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latest_.empty()) return false;
    latest_.copyTo(image_);
    return true;
  }
  void SetLatest(const cv::Mat &img) {
    std::lock_guard<std::mutex> lock(mutex_);
    img.copyTo(latest_);
  }
  void SetIntrinsics(const m3t::Intrinsics &intrinsics) {
    intrinsics_ = intrinsics;
  }

 private:
  std::mutex mutex_;
  cv::Mat latest_;
};

class RosDepthCamera : public m3t::DepthCamera {
 public:
  explicit RosDepthCamera(const std::string &name) : m3t::DepthCamera{name} {}
  bool SetUp() override { set_up_ = true; return true; }
  bool UpdateImage(bool /*synchronized*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (latest_.empty()) return false;
    latest_.copyTo(image_);
    return true;
  }
  void SetLatest(const cv::Mat &img) {
    std::lock_guard<std::mutex> lock(mutex_);
    img.copyTo(latest_);
  }
  void SetIntrinsics(const m3t::Intrinsics &intrinsics) {
    intrinsics_ = intrinsics;
  }
  void SetDepthScale(float scale) { depth_scale_ = scale; }

 private:
  std::mutex mutex_;
  cv::Mat latest_;
};

class RosPublisher : public m3t::Publisher {
 public:
  RosPublisher(const std::string &name, rclcpp::Node::SharedPtr node,
               std::shared_ptr<m3t::Body> body, const std::string &topic)
      : m3t::Publisher{name}, node_(std::move(node)), body_(std::move(body)) {
    pub_ = node_->create_publisher<geometry_msgs::msg::PoseStamped>(topic, 10);
  }
  bool SetUp() override { set_up_ = true; return true; }
  bool UpdatePublisher(int /*iteration*/) override {
    const auto T = body_->body2world_pose().matrix();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      latest_pose_.matrix() = T;
      has_pose_ = true;
    }
    Eigen::Matrix3f R = T.block<3, 3>(0, 0);
    Eigen::Quaternionf q(R);
    q.normalize();
    geometry_msgs::msg::PoseStamped msg;
    msg.header.stamp = node_->now();
    msg.header.frame_id = "camera_color_optical_frame";
    msg.pose.position.x = T(0, 3);
    msg.pose.position.y = T(1, 3);
    msg.pose.position.z = T(2, 3);
    msg.pose.orientation.w = q.w();
    msg.pose.orientation.x = q.x();
    msg.pose.orientation.y = q.y();
    msg.pose.orientation.z = q.z();
    pub_->publish(msg);
    return true;
  }
  // 给监视线程用的最新跟踪位姿（拷贝出来，避免跨线程读 Eigen 对象）
  bool GetLatestPose(m3t::Transform3fA *out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!has_pose_) return false;
    *out = latest_pose_;
    return true;
  }

 private:
  rclcpp::Node::SharedPtr node_;
  std::shared_ptr<m3t::Body> body_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pub_;
  std::mutex mutex_;
  m3t::Transform3fA latest_pose_{m3t::Transform3fA::Identity()};
  bool has_pose_ = false;
};

// PnP 样例。stamp 用来判断 PnP 是否还在更新。
struct PoseSample {
  m3t::Transform3fA pose;
  std::chrono::steady_clock::time_point stamp;
};

double RotationAngleDeg(const Eigen::Matrix3f &a, const Eigen::Matrix3f &b) {
  const Eigen::Matrix3f dR = a.transpose() * b;
  const double c = std::clamp((dR.trace() - 1.0) / 2.0, -1.0, 1.0);
  return std::acos(c) * 180.0 / M_PI;
}

// 以窗口首帧为参考，统计最大平移/旋转偏差和平均平移。
void ComputePoseStats(const std::deque<PoseSample> &buf, double *max_dt_mm,
                      double *max_da_deg, Eigen::Vector3f *mean_t) {
  const auto &ref = buf.front().pose;
  *max_dt_mm = 0.0;
  *max_da_deg = 0.0;
  Eigen::Vector3f sum = Eigen::Vector3f::Zero();
  for (const auto &s : buf) {
    *max_dt_mm = std::max(
        *max_dt_mm,
        (s.pose.translation() - ref.translation()).norm() * 1000.0);
    *max_da_deg =
        std::max(*max_da_deg, RotationAngleDeg(ref.linear(), s.pose.linear()));
    sum += s.pose.translation();
  }
  *mean_t = sum / static_cast<float>(buf.size());
}

}  // namespace

class M3TRosNode : public rclcpp::Node {
 public:
  M3TRosNode() : Node("m3t_tracker") {
    body_yaml_ = declare_parameter<std::string>("body_yaml", "");
    model_dir_ = declare_parameter<std::string>("model_dir", "/tmp/m3t_models");
    yaw_offset_deg_ = GetDoubleParam("mesh_yaw_offset_deg", 0.0);
    pnp_origin_height_m_ = GetDoubleParam("pnp_origin_height_m", 0.017);
    init_is_mesh_frame_ = declare_parameter<bool>("init_is_mesh_frame", false);
    init_stable_frames_ = declare_parameter<int>("init_stable_frames", 10);
    init_stable_dt_mm_ = GetDoubleParam("init_stable_dt_mm", 5.0);
    init_stable_deg_ = GetDoubleParam("init_stable_deg", 1.5);
    use_texture_modality_ = declare_parameter<bool>("use_texture_modality", true);
    texture_orb_features_ = declare_parameter<int>("texture_orb_features", 500);
    texture_focused_image_size_ =
        declare_parameter<int>("texture_focused_image_size", 200);
    texture_n_keyframes_ = declare_parameter<int>("texture_n_keyframes", 3);
    {
      const auto sd = declare_parameter<std::vector<double>>(
          "texture_standard_deviations", {4.0, 2.0});
      texture_standard_deviations_.assign(sd.begin(), sd.end());
    }
    region_model_points_ = declare_parameter<int>("region_model_points", 2000);
    region_model_divides_ = declare_parameter<int>("region_model_divides", 4);
    divergence_check_ = declare_parameter<bool>("divergence_check", true);
    divergence_translation_mm_ =
        GetDoubleParam("divergence_translation_mm", 50.0);
    divergence_rotation_deg_ =
        GetDoubleParam("divergence_rotation_deg", 20.0);
    divergence_frames_ = declare_parameter<int>("divergence_frames", 5);
    divergence_cooldown_s_ = GetDoubleParam("divergence_cooldown_s", 2.0);
    pnp_timeout_s_ = GetDoubleParam("pnp_timeout_s", 0.5);
    tracker_n_corr_iterations_ =
        declare_parameter<int>("tracker_n_corr_iterations", 6);
    tracker_n_update_iterations_ =
        declare_parameter<int>("tracker_n_update_iterations", 3);
    depth_n_points_max_ = declare_parameter<int>("depth_n_points_max", 1200);
    depth_model_points_ = declare_parameter<int>("depth_model_points", 800);
    depth_stride_length_ = static_cast<float>(
        GetDoubleParam("depth_stride_length", 0.005));
    {
      const auto dist = declare_parameter<std::vector<double>>(
          "depth_considered_distances", {0.05, 0.02, 0.01});
      depth_considered_distances_.assign(dist.begin(), dist.end());
      const auto sd = declare_parameter<std::vector<double>>(
          "depth_standard_deviations", {0.05, 0.03, 0.02});
      depth_standard_deviations_.assign(sd.begin(), sd.end());
    }
    use_viewer_ = declare_parameter<bool>("use_viewer", true);
    const auto color_topic = declare_parameter<std::string>(
        "color_topic", "/camera/color/image_raw");
    const auto depth_topic = declare_parameter<std::string>(
        "depth_topic", "/camera/depth/image_raw");
    const auto info_topic = declare_parameter<std::string>(
        "camera_info_topic", "/camera/color/camera_info");
    const auto init_topic = declare_parameter<std::string>(
        "init_pose_topic", "/pnp/object_pose");
    const auto pose_topic = declare_parameter<std::string>(
        "pose_topic", "/m3t/object_pose");

    auto sensor_qos = rclcpp::QoS(1).best_effort();
    color_sub_ = create_subscription<sensor_msgs::msg::Image>(
        color_topic, sensor_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) {
          try {
            auto cv = cv_bridge::toCvCopy(msg, "bgr8");
            color_latest_ = cv->image.clone();
            if (color_cam_) color_cam_->SetLatest(cv->image);
            color_ok_ = true;
          } catch (const std::exception &e) {
            RCLCPP_WARN(get_logger(), "彩色图转换失败: %s", e.what());
          }
        });
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
        depth_topic, sensor_qos,
        [this](const sensor_msgs::msg::Image::SharedPtr msg) {
          try {
            cv::Mat depth;
            if (msg->encoding == "32FC1") {
              auto cv = cv_bridge::toCvCopy(msg, "32FC1");
              cv::Mat mm;
              cv->image.convertTo(mm, CV_32F, 1000.0);
              mm.convertTo(depth, CV_16U, 1.0);
            } else {
              auto cv = cv_bridge::toCvCopy(msg);
              if (cv->image.type() != CV_16U)
                cv->image.convertTo(depth, CV_16U);
              else
                depth = cv->image.clone();
            }
            depth_latest_ = depth.clone();
            if (depth_cam_) depth_cam_->SetLatest(depth);
            depth_ok_ = true;
          } catch (const std::exception &e) {
            RCLCPP_WARN(get_logger(), "深度图转换失败: %s", e.what());
          }
        });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        info_topic, sensor_qos,
        [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
          if (msg->k.size() != 9) return;
          intrinsics_.fu = static_cast<float>(msg->k[0]);
          intrinsics_.fv = static_cast<float>(msg->k[4]);
          intrinsics_.ppu = static_cast<float>(msg->k[2]);
          intrinsics_.ppv = static_cast<float>(msg->k[5]);
          intrinsics_.width = static_cast<int>(msg->width);
          intrinsics_.height = static_cast<int>(msg->height);
          intrinsics_ok_ = true;
        });
    init_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        init_topic, sensor_qos,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
          const m3t::Transform3fA T = ConvertToMeshFrame(*msg);
          std::deque<PoseSample> snapshot;
          {
            std::lock_guard<std::mutex> lock(pnp_mutex_);
            pnp_buffer_.push_back({T, std::chrono::steady_clock::now()});
            const int max_n = std::max(init_stable_frames_, 2);
            while (static_cast<int>(pnp_buffer_.size()) > max_n)
              pnp_buffer_.pop_front();
            if (init_ok_) return;  // 跟踪中的比对交给监视线程
            snapshot = pnp_buffer_;
          }

          if (init_stable_frames_ <= 1) {
            init_pose_ = T;
            init_ok_ = true;
            RCLCPP_INFO(get_logger(),
                        "收到初始位姿（%s），t=(%.3f, %.3f, %.3f)",
                        init_is_mesh_frame_ ? "mesh 系，直接使用"
                                            : "PnP 系，已转 mesh",
                        T.translation().x(), T.translation().y(),
                        T.translation().z());
            return;
          }

          // 稳定性门槛：连续 init_stable_frames_ 帧位姿一致才初始化
          if (static_cast<int>(snapshot.size()) < init_stable_frames_) {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500,
                                 "初始位姿稳定验证 %zu/%d",
                                 snapshot.size(), init_stable_frames_);
            return;
          }
          double max_dt = 0.0, max_da = 0.0;
          Eigen::Vector3f mean_t;
          ComputePoseStats(snapshot, &max_dt, &max_da, &mean_t);
          if (max_dt > init_stable_dt_mm_ || max_da > init_stable_deg_) {
            RCLCPP_INFO_THROTTLE(
                get_logger(), *get_clock(), 500,
                "初始位姿不稳定: Δt=%.1fmm Δr=%.2f° (阈值 %.1fmm/%.2f°)",
                max_dt, max_da, init_stable_dt_mm_, init_stable_deg_);
            return;  // 窗口滑动，继续等
          }
          init_pose_ = m3t::Transform3fA::Identity();
          init_pose_.linear() = snapshot.back().pose.linear();
          init_pose_.translation() = mean_t;
          init_ok_ = true;
          RCLCPP_INFO(get_logger(),
                      "初始位姿稳定（%d 帧，Δt=%.1fmm Δr=%.2f°），"
                      "t=(%.3f, %.3f, %.3f)",
                      init_stable_frames_, max_dt, max_da,
                      init_pose_.translation().x(),
                      init_pose_.translation().y(),
                      init_pose_.translation().z());
        });
    (void)pose_topic;
    pose_topic_ = pose_topic;

    RCLCPP_INFO(get_logger(),
                "等待图像和初始位姿... (body_yaml=%s)", body_yaml_.c_str());
  }

  bool Ready() const {
    return color_ok_ && depth_ok_ && intrinsics_ok_ && init_ok_;
  }

  // PnP 位姿 -> M3T mesh 系位姿
  m3t::Transform3fA ConvertToMeshFrame(
      const geometry_msgs::msg::PoseStamped &msg) const {
    Eigen::Quaternionf q(msg.pose.orientation.w, msg.pose.orientation.x,
                         msg.pose.orientation.y, msg.pose.orientation.z);
    q.normalize();
    const Eigen::Matrix3f Rp = q.toRotationMatrix();
    const Eigen::Vector3f tp(msg.pose.position.x, msg.pose.position.y,
                             msg.pose.position.z);
    Eigen::Matrix3f Rm = Rp;
    Eigen::Vector3f tm = tp;
    if (!init_is_mesh_frame_) {
      // PnP 物体系 -> mesh 系：绕 Z 转 yaw，原点从连接处平移到 mesh 原点
      const float th = static_cast<float>(yaw_offset_deg_ * M_PI / 180.0);
      const Eigen::Matrix3f Rz =
          Eigen::AngleAxisf(th, Eigen::Vector3f::UnitZ()).toRotationMatrix();
      Rm = Rp * Rz;
      // mesh 原点在连接处下方 17mm（mesh 的 z=0 是底板下表面，
      // 灯窗/连接面在 z=+0.017），所以沿物体系 -Z 平移
      const Eigen::Vector3f c(
          0.0f, 0.0f, static_cast<float>(pnp_origin_height_m_));
      tm = tp - Rp * c;
    }
    m3t::Transform3fA T = m3t::Transform3fA::Identity();
    T.linear() = Rm;
    T.translation() = tm;
    return T;
  }

  // PnP 的 5 个关键点（4 角点 + 环心）绕物体的柱轴（object Z）有严格的
  // 4 重对称：4 个角点在 z=0 平面上构成 78.7mm 正方形，环心在该轴上。
  // 所以 PnP 解出的偏航角带 90° 歧义。这里给出绕该轴转 k*90° 后的等价位姿。
  // mesh 系与物体系只差绕 z 的 yaw，所以转轴在 mesh 系里同样是 z。
  m3t::Transform3fA RollAlternative(const m3t::Transform3fA &pose,
                                    int k) const {
    const Eigen::Matrix3f Rroll =
        Eigen::AngleAxisf(static_cast<float>(k) * static_cast<float>(M_PI / 2.0),
                          Eigen::Vector3f::UnitZ()).toRotationMatrix();
    // mesh 原点在物体系里的位置（柱轴上，z 方向 -0.017），绕 z 转时不变
    const Eigen::Vector3f c(
        0.0f, 0.0f, static_cast<float>(-pnp_origin_height_m_));
    const Eigen::Matrix3f Rm = pose.linear();
    m3t::Transform3fA out = pose;
    out.linear() = Rm * Rroll;
    out.translation() =
        pose.translation() + Rm * (Rroll - Eigen::Matrix3f::Identity()) * c;
    return out;
  }

  // 用新位姿重新初始化 M3T 的跟踪（可由其它线程调用，M3T 官方支持的接口）
  void ReInitialize(const m3t::Transform3fA &pose) {
    if (!tracker_ || !detector_ || !tracker_->set_up()) return;
    detector_->set_link2world_pose(pose);
    tracker_->StopTracking();
    tracker_->ExecuteDetection(true);
    RCLCPP_WARN(get_logger(),
                "M3T 与 PnP 偏差过大，已用 PnP 位姿重新初始化跟踪 "
                "t=(%.3f, %.3f, %.3f)",
                pose.translation().x(), pose.translation().y(),
                pose.translation().z());
  }

  void StartMonitor() {
    if (!divergence_check_) return;
    monitor_stop_ = false;
    monitor_thread_ = std::thread([this]() { MonitorLoop(); });
  }

  void StopMonitor() {
    monitor_stop_ = true;
    if (monitor_thread_.joinable()) monitor_thread_.join();
  }


  bool BuildTracker() {
    // 优化迭代：默认 5/2，加深到 6/3 提高收敛精度（每帧成本约 +40%）
    tracker_ = std::make_shared<m3t::Tracker>(
        "tracker", tracker_n_corr_iterations_, tracker_n_update_iterations_);
    renderer_ = std::make_shared<m3t::RendererGeometry>("renderer geometry");

    color_cam_ = std::make_shared<RosColorCamera>("ros_color");
    depth_cam_ = std::make_shared<RosDepthCamera>("ros_depth");
    color_cam_->SetIntrinsics(intrinsics_);
    depth_cam_->SetIntrinsics(intrinsics_);
    depth_cam_->SetDepthScale(0.001f);
    // 把已经收到的第一帧喂给相机对象
    if (!color_latest_.empty()) color_cam_->SetLatest(color_latest_);
    if (!depth_latest_.empty()) depth_cam_->SetLatest(depth_latest_);
    color_cam_->set_camera2world_pose(m3t::Transform3fA::Identity());
    depth_cam_->set_camera2world_pose(m3t::Transform3fA::Identity());

    body_ = std::make_shared<m3t::Body>(body_name_, body_yaml_);
    renderer_->AddBody(body_);

    if (use_viewer_) {
      viewer_ = std::make_shared<m3t::NormalColorViewer>(
          "color_viewer", color_cam_, renderer_, 0.5f);
      tracker_->AddViewer(viewer_);
    }

    auto color_depth_renderer = std::make_shared<m3t::FocusedBasicDepthRenderer>(
        "color_depth_renderer", renderer_, color_cam_);
    auto depth_depth_renderer = std::make_shared<m3t::FocusedBasicDepthRenderer>(
        "depth_depth_renderer", renderer_, depth_cam_);
    auto color_silhouette_renderer =
        std::make_shared<m3t::FocusedSilhouetteRenderer>(
            "color_silhouette_renderer", renderer_, color_cam_);
    // 必须显式告诉聚焦渲染器要渲染哪个 body，否则 SetUp 报
    // "No referenced bodies were assigned"
    color_silhouette_renderer->AddReferencedBody(body_);

    const std::string model_prefix =
        model_dir_ + "/" + body_name_;
    // 区域模型点数从默认 200 提到 2000（视角细分保持默认 4）：
    // 轮廓对应点更密，初始化/收敛的偏差更小（模型文件会重新生成）
    auto region_model = std::make_shared<m3t::RegionModel>(
        body_name_ + "_region_model", body_, model_prefix + "_region.bin",
        0.8f, region_model_divides_, region_model_points_);
    auto depth_model = std::make_shared<m3t::DepthModel>(
        body_name_ + "_depth_model", body_, model_prefix + "_depth.bin",
        0.8f, 4, depth_model_points_);

    auto region_modality = std::make_shared<m3t::RegionModality>(
        body_name_ + "_region_modality", body_, color_cam_, region_model);
    auto depth_modality = std::make_shared<m3t::DepthModality>(
        body_name_ + "_depth_modality", body_, depth_cam_, depth_model);
    // 深度模态参数（提高 z 精度：更多点、更紧的对应阈值）
    depth_modality->set_n_points_max(depth_n_points_max_);
    depth_modality->set_stride_length(depth_stride_length_);
    if (!depth_considered_distances_.empty())
      depth_modality->set_considered_distances(depth_considered_distances_);
    if (!depth_standard_deviations_.empty())
      depth_modality->set_standard_deviations(depth_standard_deviations_);
    RCLCPP_INFO(get_logger(),
                "深度模态: n_points=%d stride=%.4f dist=[%s] sd=[%s]",
                depth_n_points_max_, depth_stride_length_,
                VecToStr(depth_considered_distances_).c_str(),
                VecToStr(depth_standard_deviations_).c_str());
    region_modality->MeasureOcclusions(depth_cam_);
    depth_modality->MeasureOcclusions();

    // 纹理模态：用画面上检测到的特征点约束位姿。
    // 这是唯一能真正"看到"灯条图案的模态，用来约束绕柱轴的旋转
    // （region 只看轮廓、depth 轴对称，对柱轴偏航基本无约束）。
    if (use_texture_modality_) {
      texture_modality_ = std::make_shared<m3t::TextureModality>(
          body_name_ + "_texture_modality", body_, color_cam_,
          color_silhouette_renderer);
      texture_modality_->set_descriptor_type(
          m3t::TextureModality::DescriptorType::ORB);
      texture_modality_->set_orb_n_features(texture_orb_features_);
      texture_modality_->set_focused_image_size(texture_focused_image_size_);
      texture_modality_->set_n_keyframes(texture_n_keyframes_);
      // 默认 [15,5] px 太大，纹理残差几乎不参与优化；收紧后才真正约束位姿
      if (!texture_standard_deviations_.empty())
        texture_modality_->set_standard_deviations(texture_standard_deviations_);
      texture_modality_->MeasureOcclusions(depth_cam_);
      std::string sd_str;
      for (float v : texture_modality_->standard_deviations())
        sd_str += (sd_str.empty() ? "" : ",") + std::to_string(v);
      RCLCPP_INFO(
          get_logger(),
          "纹理模态: descriptor=%d(ORB=4) focused=%d orb(n=%d scale=%.2f "
          "levels=%d) keyframes=%d age=%d rot_diff=%.3frad dist_thr=%.1f "
          "tukey=%.1f sd=[%s] occl=(meas=%d)",
          static_cast<int>(texture_modality_->descriptor_type()),
          texture_modality_->focused_image_size(),
          texture_modality_->orb_n_features(),
          texture_modality_->orb_scale_factor(),
          texture_modality_->orb_n_levels(),
          texture_modality_->n_keyframes(),
          texture_modality_->max_keyframe_age(),
          texture_modality_->max_keyframe_rotation_difference(),
          texture_modality_->descriptor_distance_threshold(),
          texture_modality_->tukey_norm_constant(), sd_str.c_str(),
          texture_modality_->measure_occlusions() ? 1 : 0);
    }

    auto link = std::make_shared<m3t::Link>(body_name_ + "_link", body_);
    link->AddModality(region_modality);
    link->AddModality(depth_modality);
    if (texture_modality_) link->AddModality(texture_modality_);

    auto optimizer = std::make_shared<m3t::Optimizer>(
        body_name_ + "_optimizer", link);
    tracker_->AddOptimizer(optimizer);

    body_->set_body2world_pose(init_pose_);
    link->set_link2world_pose(init_pose_);
    detector_ = std::make_shared<m3t::StaticDetector>(
        body_name_ + "_detector", optimizer, init_pose_, true);
    tracker_->AddDetector(detector_);

    publisher_ = std::make_shared<RosPublisher>(
        "ros_publisher", shared_from_this(), body_, pose_topic_);
    tracker_->AddPublisher(publisher_);

    tracker_->set_viewer_time(30);
    if (!tracker_->SetUp()) {
      RCLCPP_ERROR(get_logger(), "M3T SetUp 失败");
      return false;
    }
    RCLCPP_INFO(get_logger(), "M3T 就绪，开始跟踪");
    return true;
  }

  void Run() {
    if (!tracker_->RunTrackerProcess(false, true)) {
      RCLCPP_ERROR(get_logger(), "M3T 跟踪进程异常退出");
    }
  }

 private:
  // 数值参数：同时接受整数和小数（命令行写 :=50 时 ROS 会解析成整数）
  double GetDoubleParam(const std::string &name, double default_value) {
    rcl_interfaces::msg::ParameterDescriptor desc;
    desc.dynamic_typing = true;
    declare_parameter(name, rclcpp::ParameterValue(default_value), desc);
    const auto p = get_parameter(name);
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER)
      return static_cast<double>(p.as_int());
    if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE)
      return p.as_double();
    return default_value;
  }

  // 跟踪过程中持续比对 PnP 与 M3T：平时以 M3T 位姿为准，
  // 两者差距大且 PnP 自身稳定时，用 PnP 位姿重新初始化 M3T。
  void MonitorLoop() {
    using clock = std::chrono::steady_clock;
    const auto warmup = std::chrono::seconds(2);
    const auto t_start = clock::now();
    auto last_reinit = t_start - std::chrono::seconds(60);
    int diverge_count = 0;
    while (rclcpp::ok() && !monitor_stop_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (monitor_stop_) break;
      if (clock::now() - t_start < warmup) continue;

      m3t::Transform3fA m3t_pose;
      if (!publisher_ || !publisher_->GetLatestPose(&m3t_pose)) continue;

      std::deque<PoseSample> buf;
      {
        std::lock_guard<std::mutex> lock(pnp_mutex_);
        buf = pnp_buffer_;
      }
      const int need = std::max(init_stable_frames_, 2);
      if (static_cast<int>(buf.size()) < need) {
        diverge_count = 0;
        continue;
      }
      // PnP 停更了就不做判定
      if (clock::now() - buf.back().stamp >
          std::chrono::duration_cast<clock::duration>(
              std::chrono::duration<double>(pnp_timeout_s_))) {
        diverge_count = 0;
        continue;
      }

      double max_dt = 0.0, max_da = 0.0;
      Eigen::Vector3f mean_t;
      ComputePoseStats(buf, &max_dt, &max_da, &mean_t);
      // PnP 自身在跳，不足以作为重初始化的依据
      if (max_dt > init_stable_dt_mm_ || max_da > init_stable_deg_) {
        diverge_count = 0;
        continue;
      }

      // PnP 滚转有 90° 歧义：在 4 个等价位姿里取与 M3T 最接近的再比较
      double best_score = std::numeric_limits<double>::max();
      double dt_mm = 0.0, da_deg = 0.0;
      m3t::Transform3fA best = buf.back().pose;
      for (int k = 0; k < 4; ++k) {
        m3t::Transform3fA cand = RollAlternative(buf.back().pose, k);
        const double dt =
            (m3t_pose.translation() - cand.translation()).norm() * 1000.0;
        const double da =
            RotationAngleDeg(m3t_pose.linear(), cand.linear());
        const double score = std::max(
            dt / divergence_translation_mm_,
            da / divergence_rotation_deg_);
        if (score < best_score) {
          best_score = score;
          dt_mm = dt;
          da_deg = da;
          best = cand;
        }
      }
      if (best_score <= 1.0) {
        diverge_count = 0;
        continue;
      }

      ++diverge_count;
      RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "M3T 与 PnP 偏差 %.0fmm / %.1f° (%d/%d)", dt_mm, da_deg,
          diverge_count, divergence_frames_);
      if (diverge_count < divergence_frames_) continue;
      if (clock::now() - last_reinit <
          std::chrono::duration_cast<clock::duration>(
              std::chrono::duration<double>(divergence_cooldown_s_)))
        continue;

      // 用最接近 M3T 当前滚转的那个等价位姿，避免无谓的大幅转动
      ReInitialize(best);
      last_reinit = clock::now();
      diverge_count = 0;
    }
  }

  std::string body_yaml_;
  std::string model_dir_;
  std::string pose_topic_;
  std::string body_name_ = "energy_unit";
  double yaw_offset_deg_ = 0.0;
  double pnp_origin_height_m_ = 0.017;
  bool init_is_mesh_frame_ = false;
  int init_stable_frames_ = 10;
  double init_stable_dt_mm_ = 5.0;
  double init_stable_deg_ = 1.5;
  bool use_texture_modality_ = true;
  int texture_orb_features_ = 500;
  int texture_focused_image_size_ = 200;
  int texture_n_keyframes_ = 3;
  std::vector<float> texture_standard_deviations_{4.0f, 2.0f};
  int region_model_points_ = 2000;
  int region_model_divides_ = 4;
  bool divergence_check_ = true;
  double divergence_translation_mm_ = 50.0;
  double divergence_rotation_deg_ = 20.0;
  int divergence_frames_ = 5;
  double divergence_cooldown_s_ = 2.0;
  double pnp_timeout_s_ = 0.5;
  std::deque<PoseSample> pnp_buffer_;
  std::mutex pnp_mutex_;
  std::thread monitor_thread_;
  std::atomic<bool> monitor_stop_{false};
  int tracker_n_corr_iterations_ = 6;
  int tracker_n_update_iterations_ = 3;
  int depth_n_points_max_ = 1200;
  int depth_model_points_ = 800;
  float depth_stride_length_ = 0.005f;
  std::vector<float> depth_considered_distances_{0.05f, 0.02f, 0.01f};
  std::vector<float> depth_standard_deviations_{0.05f, 0.03f, 0.02f};
  bool use_viewer_ = true;

  std::atomic<bool> color_ok_{false};
  std::atomic<bool> depth_ok_{false};
  std::atomic<bool> intrinsics_ok_{false};
  std::atomic<bool> init_ok_{false};
  std::mutex data_mutex_;
  cv::Mat color_latest_;
  cv::Mat depth_latest_;
  m3t::Intrinsics intrinsics_{};
  m3t::Transform3fA init_pose_{m3t::Transform3fA::Identity()};

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr init_sub_;

  std::shared_ptr<m3t::Tracker> tracker_;
  std::shared_ptr<m3t::RendererGeometry> renderer_;
  std::shared_ptr<m3t::Body> body_;
  std::shared_ptr<RosColorCamera> color_cam_;
  std::shared_ptr<RosDepthCamera> depth_cam_;
  std::shared_ptr<m3t::NormalColorViewer> viewer_;
  std::shared_ptr<RosPublisher> publisher_;
  std::shared_ptr<m3t::StaticDetector> detector_;
  std::shared_ptr<m3t::TextureModality> texture_modality_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<M3TRosNode>();

  std::thread spin_thread([&node]() { rclcpp::spin(node); });

  while (rclcpp::ok() && !node->Ready()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (!rclcpp::ok()) {
    spin_thread.join();
    return 0;
  }
  if (!node->BuildTracker()) {
    rclcpp::shutdown();
    spin_thread.join();
    return 1;
  }
  node->StartMonitor();
  node->Run();
  node->StopMonitor();
  rclcpp::shutdown();
  spin_thread.join();
  return 0;
}
