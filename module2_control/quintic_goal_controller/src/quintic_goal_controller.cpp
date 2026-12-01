// Module 2 lab — QuinticGoalController implementation.
#include "quintic_goal_controller/quintic_goal_controller.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace quintic_goal_controller
{
namespace
{
constexpr double kVPeak = 15.0 / 8.0;            // quintic peak velocity factor
const double kAPeak = 10.0 / std::sqrt(3.0);     // quintic peak acceleration factor

double quintic_min_duration(double delta, double v_max, double a_max)
{
  const double d = std::abs(delta);
  return std::max(kVPeak * d / v_max, std::sqrt(kAPeak * d / a_max));
}
}  // namespace

controller_interface::CallbackReturn QuinticGoalController::on_init()
{
  // Declare parameters only. No allocation of motion buffers yet.
  auto_declare<std::vector<std::string>>("joints", std::vector<std::string>{});
  auto_declare<double>("v_max", 1.0);
  auto_declare<double>("a_max", 1.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn QuinticGoalController::on_configure(
  const rclcpp_lifecycle::State &)
{
  joints_ = get_node()->get_parameter("joints").as_string_array();
  v_max_ = get_node()->get_parameter("v_max").as_double();
  a_max_ = get_node()->get_parameter("a_max").as_double();
  if (joints_.empty() || v_max_ <= 0.0 || a_max_ <= 0.0)
  {
    RCLCPP_ERROR(get_node()->get_logger(), "Need non-empty 'joints' and positive v_max, a_max");
    return controller_interface::CallbackReturn::ERROR;
  }

  // All allocation happens HERE, never in update().
  const size_t n = joints_.size();
  q_start_.assign(n, 0.0);
  q_goal_.assign(n, 0.0);
  q_cmd_.assign(n, 0.0);

  goal_sub_ = get_node()->create_subscription<GoalMsg>(
    "~/goal", rclcpp::SystemDefaultsQoS(),
    [this, n](const GoalMsg::SharedPtr msg)
    {
      // Runs on the normal ROS thread: checking and logging are fine here.
      if (msg->data.size() != n ||
          !std::all_of(msg->data.begin(), msg->data.end(), [](double v) { return std::isfinite(v); }))
      {
        RCLCPP_WARN(get_node()->get_logger(), "Goal rejected: need %zu finite values", n);
        return;
      }
      rt_goal_.set(*msg);
      RCLCPP_INFO(get_node()->get_logger(), "Goal received");
    });

  RCLCPP_INFO(get_node()->get_logger(), "Configured for %zu joints, v_max=%.2f, a_max=%.2f",
              n, v_max_, a_max_);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
QuinticGoalController::command_interface_configuration() const
{
  // CLAIM <joint>/position for every joint. Exclusive: nobody else may hold these.
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joints_)
  {
    cfg.names.push_back(j + "/" + hardware_interface::HW_IF_POSITION);
  }
  return cfg;
}

controller_interface::InterfaceConfiguration
QuinticGoalController::state_interface_configuration() const
{
  // READ <joint>/position. Shared: other controllers may read them too.
  controller_interface::InterfaceConfiguration cfg;
  cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & j : joints_)
  {
    cfg.names.push_back(j + "/" + hardware_interface::HW_IF_POSITION);
  }
  return cfg;
}

controller_interface::CallbackReturn QuinticGoalController::on_activate(
  const rclcpp_lifecycle::State &)
{
  // Interfaces arrive in the order we listed them in *_interface_configuration().
  // Start by HOLDING wherever the joints are now: never jump on activation.
  for (size_t i = 0; i < joints_.size(); ++i)
  {
    const auto q = state_interfaces_[i].get_optional();
    if (!q.has_value())
    {
      RCLCPP_ERROR(get_node()->get_logger(), "Could not read %s", joints_[i].c_str());
      return controller_interface::CallbackReturn::ERROR;
    }
    q_cmd_[i] = q.value();
  }
  moving_ = false;
  rt_goal_.try_set(GoalMsg());  // drop any goal that arrived while inactive
  RCLCPP_INFO(get_node()->get_logger(), "Activated: holding current position");
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn QuinticGoalController::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  moving_ = false;
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type QuinticGoalController::update(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  // REAL-TIME: no allocation, no blocking, no logging from here down.
  const size_t n = joints_.size();

  // 1. New goal? (try_get never blocks; it gives up if the ROS thread holds the lock.)
  auto goal = rt_goal_.try_get();
  if (goal.has_value() && goal->data.size() == n)
  {
    double T = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
      q_start_[i] = q_cmd_[i];               // start from where we're commanding now
      q_goal_[i] = goal->data[i];
      T = std::max(T, quintic_min_duration(q_goal_[i] - q_start_[i], v_max_, a_max_));
    }
    T_ = std::max(T, 1e-3);                  // synchronised: slowest joint sets T (Step 2, §6)
    t_ = 0.0;
    moving_ = true;
    rt_goal_.try_set(GoalMsg());             // consume it (empty data = "no goal")
  }

  // 2. Evaluate the quintic at this cycle's time.
  if (moving_)
  {
    t_ += period.seconds();
    const double s = std::min(t_ / T_, 1.0);
    const double blend = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);  // 10s^3 - 15s^4 + 6s^5
    for (size_t i = 0; i < n; ++i)
    {
      q_cmd_[i] = q_start_[i] + (q_goal_[i] - q_start_[i]) * blend;
    }
    if (s >= 1.0)
    {
      moving_ = false;
    }
  }

  // 3. Write commands (every cycle, also while holding still).
  for (size_t i = 0; i < n; ++i)
  {
    if (!command_interfaces_[i].set_value(q_cmd_[i]))
    {
      return controller_interface::return_type::ERROR;
    }
  }
  return controller_interface::return_type::OK;
}

}  // namespace quintic_goal_controller

PLUGINLIB_EXPORT_CLASS(
  quintic_goal_controller::QuinticGoalController, controller_interface::ControllerInterface)
