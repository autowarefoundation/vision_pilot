#ifndef VISIONPILOT_ONNX_ENGINE_HPP
#define VISIONPILOT_ONNX_ENGINE_HPP

#include <onnxruntime_cxx_api.h>
#include <cstdint>
#include <memory>
#include <string>
#include <logging/logger.hpp>

namespace visionpilot::engine
{
    // Configuration that governs how the engine creates sessions.
    // One EngineConfig instance is typically shared across all models in main().
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        // Execution provider: "cpu" | "cuda" | "tensorrt" | "tenstorrent"
        std::string provider = "cpu"; // misra-21-6-1-startup-alloc

        // Used only when provider == "tensorrt"
        std::string precision = "fp32"; // "fp32" | "fp16"  misra-21-6-1-startup-alloc
        std::string cache_dir = "/tmp/visionpilot_trt_cache"; // misra-21-6-1-startup-alloc
        double workspace_gb = 1.0;

        // GPU device index (cuda and tensorrt)
        std::int32_t device_id = 0;

        // Used only when provider == "tenstorrent" (tt serve changh95/vision_pilot-p150
        // or VisionPilot/backends/tenstorrent)
        std::string tt_url = "http://127.0.0.1:20000"; // misra-21-6-1-startup-alloc
        std::int32_t tt_timeout_ms = 5000;
        std::string tt_stream_id = "visionpilot"; // misra-21-6-1-startup-alloc
        std::string tt_image_format = "jpeg"; // "jpeg" | "png"  misra-21-6-1-startup-alloc
    };

    // OnnxEngine owns the ORT environment and carries execution-provider config.
    // Models call create_session() once in their constructor and hold the returned
    // session for the lifetime of the model object.
    //
    // Adding TensorRT native (non-ORT) support later means adding a TrtEngine
    // class with the same create_session() signature — models do not change.
    class OnnxEngine
    {
    public:
        explicit OnnxEngine(const Config& cfg);

        // Create an ORT session for the ONNX model at model_path.
        // The cache_prefix distinguishes per-model TRT engine cache files.
        std::unique_ptr<Ort::Session> create_session(
            const std::string& model_path,
            const std::string& cache_prefix = "model_") const; // misra-21-6-1-startup-alloc

        // Read-only access to config (models may inspect provider, etc.)
        const Config& config() const & { return cfg_; }
        const Config& config() const && = delete;

    private:
        std::unique_ptr<Ort::Session> create_cpu_session(
            const std::string& model_path) const;

        std::unique_ptr<Ort::Session> create_cuda_session(
            const std::string& model_path) const;

        std::unique_ptr<Ort::Session> create_tensorrt_session(
            const std::string& model_path,
            const std::string& cache_prefix) const;

        // Env must outlive all sessions created from it.
        // mutable because ORT session creation is logically const on the engine.
        mutable Ort::Env env_;
        Config cfg_;
    };
} // namespace visionpilot::engine

#endif // VISIONPILOT_ONNX_ENGINE_HPP
