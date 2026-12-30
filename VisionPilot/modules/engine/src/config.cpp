#include <engine/config.hpp>

namespace visionpilot::engine
{
    Config Config::init(const visionpilot::config::Config& cfg)
    {
        // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
        // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
        // MISRA Rule 0.1.1: every member of c written below is observed by "return c" (deviation below).
        // codeql::misra_deviation_begin(misra-0-1-1-observed-write)
        Config c; // misra-0-1-1-observed-object
        c.provider = cfg.get_string("engine.provider", c.provider);
        c.model_dir = cfg.get_path("engine.model_dir", c.model_dir);
        c.precision = cfg.get_string("engine.precision", cfg.get_string("model.precision", c.precision));
        c.device_id = cfg.get_int32("engine.device_id", c.device_id);
        c.cache_dir = cfg.get_path("engine.cache_dir", c.cache_dir);
        c.workspace_gb = cfg.get_double("engine.workspace_gb", c.workspace_gb);
        c.qnn_backend_path = cfg.get_path(
            "engine.qnn_backend_path",
            c.qnn_backend_path);
        c.qnn_soc_model = cfg.get_string(
            "engine.qnn_soc_model",
            c.qnn_soc_model);
        c.qnn_htp_performance_mode = cfg.get_string(
            "engine.qnn_htp_performance_mode",
            c.qnn_htp_performance_mode);
        // codeql::misra_deviation_end(misra-0-1-1-observed-write)
        // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
        return c;
    }
} // namespace visionpilot::engine
