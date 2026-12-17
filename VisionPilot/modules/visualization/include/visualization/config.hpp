#ifndef VISIONPILOT_VISUALIZATION_CONFIG_HPP
#define VISIONPILOT_VISUALIZATION_CONFIG_HPP

#include <cstdint>
#include <config/config.hpp>

namespace visualization
{
    // Display settings, read once from the configuration at start-up.
    struct Config
    {
        bool visualization_on = false;
        bool debug_on = false; // DebugDisplay instead of LocalDisplay (BUILD_TESTING builds)
        bool webrtc_on = false;
        std::int32_t webrtc_port = 8080;

        // Reads visualization_on, debug_on, webrtc_on and webrtc_port; a missing key keeps the default above.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace visualization

#endif // VISIONPILOT_VISUALIZATION_CONFIG_HPP
