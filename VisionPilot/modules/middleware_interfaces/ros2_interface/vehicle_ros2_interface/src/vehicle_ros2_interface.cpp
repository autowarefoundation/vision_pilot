#include <string>
#include <utility>
#include <logging/logger.hpp>
#include <vehicle_ros2_interface/vehicle_ros2_interface.hpp>

// ── VehicleRos2Node ───────────────────────────────────────────────────────────
namespace vehicle_interface
{
    VehicleRos2Interface::VehicleRos2Node::VehicleRos2Node(
        std::string vehicle_speed_topic, std::string vehicle_steering_topic,
        std::string vehicle_acceleration_topic,
        std::function<void(double)> on_speed) : rclcpp::Node("VehicleRos2Node") // misra-21-6-1-startup-alloc
    {
        // Best-effort depth-1 QoS — we only need the freshest value.
        auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();

        sub_ = create_subscription<std_msgs::msg::Float64>(
            vehicle_speed_topic, qos,
            [on_speed_cb = std::move(on_speed)](const std_msgs::msg::Float64::SharedPtr msg) // misra-21-6-1-startup-alloc
            {
                on_speed_cb(msg->data);
            });

        // Reliable depth-1 QoS for commands — must not be silently dropped.
        auto cmd_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();

        steering_pub_ = create_publisher<std_msgs::msg::Float64>(vehicle_steering_topic, cmd_qos);
        throttle_pub_ = create_publisher<std_msgs::msg::Float64>(vehicle_acceleration_topic, cmd_qos);

        logging::info("[VehicleRos2Interface] VehicleRos2Interface ready");
        logging::info("[VehicleRos2Interface]   sub  /vehicle/speed");
        logging::info("[VehicleRos2Interface]   pub  /vehicle/steering_cmd");
        logging::info("[VehicleRos2Interface]   pub  /vehicle/throttle_cmd");
    }

    // ── VehicleRos2Interface ──────────────────────────────────────────────────────

    VehicleRos2Interface::VehicleRos2Interface(std::string vehicle_speed_topic, std::string vehicle_steering_topic,
                                               std::string vehicle_acceleration_topic) : VehicleInterface()
    { // misra-21-6-1-bounded-worker
        node_ = std::make_shared<VehicleRos2Node>(vehicle_speed_topic, // misra-21-6-1-startup-alloc
                                                  vehicle_steering_topic,
                                                  vehicle_acceleration_topic,
                                                  [this](double speed)
                                                  {
                                                      speed_.store(speed, std::memory_order_relaxed);
                                                  });

        executor_.add_node(node_);
        spin_thread_ = std::thread([this]() { executor_.spin(); }); // misra-21-6-1-bounded-worker
    }

    VehicleRos2Interface::~VehicleRos2Interface()
    {
        executor_.cancel();
        if (spin_thread_.joinable()) spin_thread_.join(); // misra-0-0-2-runtime-member-state
    }

    // ── VehicleInterface implementation ──────────────────────────────────────────

    double VehicleRos2Interface::read()
    {
        return speed_.load(std::memory_order_relaxed);
    }

    void VehicleRos2Interface::write(const double steering, const double acceleration)
    {
        // cycle-alloc bound: std_msgs::msg::Float64 holds a single double; no dynamic member
        std_msgs::msg::Float64 steer_msg; // misra-21-6-1-cycle-alloc
        steer_msg.data = steering;
        node_->steering_pub_->publish(steer_msg);

        std_msgs::msg::Float64 throttle_msg; // misra-21-6-1-cycle-alloc
        throttle_msg.data = acceleration;
        node_->throttle_pub_->publish(throttle_msg);
    }
} // namespace vehicle_interface
