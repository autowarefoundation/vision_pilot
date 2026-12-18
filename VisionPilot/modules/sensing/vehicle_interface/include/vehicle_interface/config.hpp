#ifndef VISIONPILOT_VEHICLE_INTERFACE_CONFIG_HPP
#define VISIONPILOT_VEHICLE_INTERFACE_CONFIG_HPP

#include <string>
#include <config/config.hpp>

namespace vehicle_interface
{
    // Vehicle source settings, read once from the configuration at start-up.
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        // source.mode = video
        std::string input_vehicle_speed;
        bool video_loop = false;

        // source.mode = v4l2
        std::string can_interface = "vcan0"; // misra-21-6-1-startup-alloc

        // source.mode = ros2
        std::string speed_topic = "/vehicle/speed"; // misra-21-6-1-startup-alloc
        std::string steering_topic = "/vehicle/steering_cmd"; // misra-21-6-1-startup-alloc
        std::string acceleration_topic = "/vehicle/throttle_cmd"; // misra-21-6-1-startup-alloc

        // Reads the vehicle keys; a missing key keeps the default above.
        // In video mode, input_vehicle_speed must name an existing file.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace vehicle_interface

#endif // VISIONPILOT_VEHICLE_INTERFACE_CONFIG_HPP
