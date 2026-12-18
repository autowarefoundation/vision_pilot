#include <vehicle_interface/config.hpp>

#include <filesystem>
#include <stdexcept>

namespace vehicle_interface
{
    Config Config::init(const visionpilot::config::Config& cfg)
    {
        // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
        // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
        // MISRA Rule 0.1.1: every member of c written below is observed by "return c" (deviation below).
        // codeql::misra_deviation_begin(misra-0-1-1-observed-write)
        Config c; // misra-0-1-1-observed-object
        c.input_vehicle_speed = cfg.get_string("source.input_vehicle_speed", c.input_vehicle_speed);
        c.video_loop = cfg.get_bool("source.video_loop", c.video_loop);
        c.can_interface = cfg.get_string("source.can_interface", c.can_interface);
        c.speed_topic = cfg.get_string("vehicle_speed_topic", c.speed_topic);
        c.steering_topic = cfg.get_string("vehicle_steering_topic", c.steering_topic);
        c.acceleration_topic = cfg.get_string("vehicle_acceleration_topic", c.acceleration_topic);

        if (cfg.source_mode() == visionpilot::config::SourceMode::Video) // misra-0-0-2-runtime-input
        {
            if (c.input_vehicle_speed.empty())
            {
                throw std::runtime_error("source.mode=video requires source.input_vehicle_speed");
            }
            if (!std::filesystem::is_regular_file(c.input_vehicle_speed)) // misra-0-0-2-runtime-io-state
            {
                throw std::runtime_error("source.video_path not found: " + c.input_vehicle_speed);
            }
        }
        // codeql::misra_deviation_end(misra-0-1-1-observed-write)
        // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
        return c;
    }
} // namespace vehicle_interface
