#include <visualization/config.hpp>

namespace visualization
{
    Config Config::init(const visionpilot::config::Config& cfg)
    {
        // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
        // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
        // MISRA Rule 0.1.1: every member of c written below is observed by "return c" (deviation below).
        // codeql::misra_deviation_begin(misra-0-1-1-observed-write)
        Config c; // misra-0-1-1-observed-object
        c.visualization_on = cfg.get_bool("visualization_on", c.visualization_on);
        c.debug_on = cfg.get_bool("debug_on", c.debug_on);
        c.webrtc_on = cfg.get_bool("webrtc_on", c.webrtc_on);
        c.webrtc_port = cfg.get_int32("webrtc_port", c.webrtc_port);
        // codeql::misra_deviation_end(misra-0-1-1-observed-write)
        // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
        return c;
    }
} // namespace visualization
