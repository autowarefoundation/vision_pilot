#ifndef VISIONPILOT_PLANNING_CONFIG_HPP
#define VISIONPILOT_PLANNING_CONFIG_HPP

#include <config/config.hpp>

namespace planning
{
    // Planning settings, read once from the configuration at start-up.
    struct Config
    {
        double speed_limit = 0.0; // [m/s]
        double L = 0.0;           // front axle to CoG [m]

        // Reads speed_limit and L; both are required (throws std::runtime_error when missing).
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace planning

#endif // VISIONPILOT_PLANNING_CONFIG_HPP
