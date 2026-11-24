#ifndef VISIONPILOT_ENGINE_CONFIG_HPP
#define VISIONPILOT_ENGINE_CONFIG_HPP

#include <cstdint>
#include <string>
#include <config/config.hpp>

namespace visionpilot::engine
{
    // Configuration that governs how the engine creates sessions.
    // One Config instance is typically shared across all models in main().
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        // Execution provider: "cpu" | "cuda" | "tensorrt" | "qnn"
        std::string provider = "cpu"; // misra-21-6-1-startup-alloc

        // Root directory for deployed model artifacts.
        std::string model_dir = "modules/models/weights";

        // Used only when provider == "tensorrt"
        std::string precision = "fp32"; // "fp32" | "fp16"  misra-21-6-1-startup-alloc
        std::string cache_dir = "/tmp/visionpilot_trt_cache"; // misra-21-6-1-startup-alloc
        double workspace_gb = 1.0;

        // GPU device index (cuda and tensorrt)
        std::int32_t device_id = 0;

        // Used only when provider == "qnn".
        std::string qnn_backend_path =
            "/opt/onnxruntime-qnn/libQnnHtp.so";
        std::string qnn_soc_model = "52";
        std::string qnn_htp_performance_mode = "burst";

        // Reads the engine.* keys; a missing key keeps the default above.
        // precision: engine.precision, falling back to model.precision (owned by models).
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace visionpilot::engine

#endif // VISIONPILOT_ENGINE_CONFIG_HPP
