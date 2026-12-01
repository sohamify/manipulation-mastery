// Module 2 lab — a ros2_control controller that moves joints to a goal along a
// synchronised rest-to-rest quintic (the maths from Step 2, sections 3, 4 and 6).
#ifndef QUINTIC_GOAL_CONTROLLER__QUINTIC_GOAL_CONTROLLER_HPP_
#define QUINTIC_GOAL_CONTROLLER__QUINTIC_GOAL_CONTROLLER_HPP_

#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_thread_safe_box.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace quintic_goal_controller
{
using GoalMsg = std_msgs::msg::Float64MultiArray;

class QuinticGoalController : public controller_interface::ControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // --- parameters (read in on_configure) ---
  std::vector<std::string> joints_;
  double v_max_{1.0};
  double a_max_{1.0};

  // --- goal handover: ROS callback thread -> real-time thread ---
  rclcpp::Subscription<GoalMsg>::SharedPtr goal_sub_;
  realtime_tools::RealtimeThreadSafeBox<GoalMsg> rt_goal_;
  bool goal_pending_{false};

  // --- motion state (sized in on_configure, never resized in update) ---
  std::vector<double> q_start_, q_goal_, q_cmd_;
  double t_{0.0};
  double T_{0.0};
  bool moving_{false};
};

}  // namespace quintic_goal_controller

#endif  // QUINTIC_GOAL_CONTROLLER__QUINTIC_GOAL_CONTROLLER_HPP_
