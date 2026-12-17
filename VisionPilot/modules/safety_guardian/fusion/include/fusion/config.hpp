#ifndef VISIONPILOT_FUSION_CONFIG_HPP
#define VISIONPILOT_FUSION_CONFIG_HPP

#include <config/config.hpp>

namespace visionpilot::fusion
{
    // Fusion settings, read once from the configuration at start-up.
    struct Config
    {
        bool debug = false;      // per-frame fusion debug logs
        float cte_bias_m = 0.0f; // camera mounting offset [m], subtracted from raw CTE before the filter

        // Reads fusion.debug and fusion.cte_bias_m; a missing key keeps the default above.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace visionpilot::fusion

#endif // VISIONPILOT_FUSION_CONFIG_HPP
