#ifndef VISIONPILOT_MODELS_CONFIG_HPP
#define VISIONPILOT_MODELS_CONFIG_HPP

#include <string>
#include <config/config.hpp>

namespace visionpilot::models
{
    // Model settings, read once from the configuration at start-up.
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        std::string precision = "fp32"; // "fp32" | "int8"; selects the model files  misra-21-6-1-startup-alloc
        std::string model_mode = "combined";

        // Reads model.precision; a missing key keeps the default above.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace visionpilot::models

#endif // VISIONPILOT_MODELS_CONFIG_HPP
