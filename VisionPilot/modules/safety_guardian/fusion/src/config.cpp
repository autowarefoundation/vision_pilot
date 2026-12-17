#include <fusion/config.hpp>

namespace visionpilot::fusion
{
    Config Config::init(const visionpilot::config::Config& cfg)
    {
        // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
        // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
        // MISRA Rule 0.1.1: every member of c written below is observed by "return c" (deviation below).
        // codeql::misra_deviation_begin(misra-0-1-1-observed-write)
        Config c; // misra-0-1-1-observed-object
        c.debug = cfg.get_bool("fusion.debug", c.debug);
        c.cte_bias_m = static_cast<float>(cfg.get_double("fusion.cte_bias_m", static_cast<double>(c.cte_bias_m)));
        // codeql::misra_deviation_end(misra-0-1-1-observed-write)
        // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
        return c;
    }
} // namespace visionpilot::fusion
