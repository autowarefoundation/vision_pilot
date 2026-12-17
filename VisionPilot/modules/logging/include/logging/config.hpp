#ifndef VISIONPILOT_LOGGING_CONFIG_HPP
#define VISIONPILOT_LOGGING_CONFIG_HPP

#include <string>
#include <config/config.hpp>

namespace logging
{
    // Rerun logging settings, read once from the configuration at start-up.
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        // When enabled, per-frame data is streamed to an .rrd recording ready to open in the Rerun viewer.
        bool rrd_on = false;
        std::string rrd_log = "visionpilot.rrd"; // misra-21-6-1-startup-alloc

        // Reads rrd_on and rrd_log; a missing key keeps the default above.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace logging

#endif // VISIONPILOT_LOGGING_CONFIG_HPP
