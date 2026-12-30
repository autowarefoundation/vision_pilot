#include <engine/onnx_engine.hpp>
#include <logging/logger.hpp>
#include <array>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace visionpilot::engine
{
    OnnxEngine::OnnxEngine(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "VisionPilot")
          , cfg_(cfg)
    {
        if (cfg_.provider == "cuda")
            logging::info("[OnnxEngine] provider={}  device={}", cfg_.provider.c_str(), cfg_.device_id);
        else if (cfg_.provider == "tensorrt")
            logging::info("[OnnxEngine] provider={}  device={}  precision={}  workspace={:.1}GB  cache={}",
                          cfg_.provider.c_str(), cfg_.device_id, cfg_.precision.c_str(),
                          cfg_.workspace_gb, cfg_.cache_dir.c_str());
        else if (cfg_.provider == "qnn")
            logging::info("[OnnxEngine] provider={}  backend={}  soc_model={}  htp_performance_mode={}",
                          cfg_.provider.c_str(), cfg_.qnn_backend_path.c_str(),
                          cfg_.qnn_soc_model.c_str(), cfg_.qnn_htp_performance_mode.c_str());
        else
            logging::info("[OnnxEngine] provider={}", cfg_.provider.c_str());
    }

    // ─── Public entry point ───────────────────────────────────────────────────────

    std::unique_ptr<Ort::Session> OnnxEngine::create_session(
        const std::string& model_path,
        const std::string& cache_prefix) const
    {
        if (cfg_.provider == "cpu")
        {
            return create_cpu_session(model_path);
        }
        if (cfg_.provider == "cuda")
        {
            return create_cuda_session(model_path);
        }
        if (cfg_.provider == "tensorrt")
        {
            return create_tensorrt_session(model_path, cache_prefix);
        }
        if (cfg_.provider == "qnn")
        {
            return create_qnn_session(model_path);
        }
        throw std::runtime_error(
            "[OnnxEngine] Unknown provider '" + cfg_.provider +
            "'. Valid: cpu | cuda | tensorrt | qnn");
    }

    // ─── CPU ─────────────────────────────────────────────────────────────────────

    std::unique_ptr<Ort::Session> OnnxEngine::create_cpu_session(
        const std::string& model_path) const
    {
        Ort::SessionOptions opts;
        static_cast<void>(opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL));

        logging::info("[OnnxEngine] Creating CPU session → {}", model_path.c_str());
        return std::make_unique<Ort::Session>(env_, model_path.c_str(), opts); // misra-21-6-1-startup-alloc
    }

    // ─── CUDA ────────────────────────────────────────────────────────────────────

    std::unique_ptr<Ort::Session> OnnxEngine::create_cuda_session(
        const std::string& model_path) const
    {
        Ort::SessionOptions opts;
        static_cast<void>(opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL));

        OrtCUDAProviderOptions cuda_opts{};
        cuda_opts.device_id = cfg_.device_id;
        static_cast<void>(opts.AppendExecutionProvider_CUDA(cuda_opts));

        logging::info("[OnnxEngine] Creating CUDA session (device {}) → {}",
                      cfg_.device_id, model_path.c_str());
        return std::make_unique<Ort::Session>(env_, model_path.c_str(), opts); // misra-21-6-1-startup-alloc
    }

    // ─── TensorRT ────────────────────────────────────────────────────────────────

    std::unique_ptr<Ort::Session> OnnxEngine::create_tensorrt_session(
        const std::string& model_path,
        const std::string& cache_prefix) const
    {
        std::error_code ec;
        const bool created = std::filesystem::create_directories(cfg_.cache_dir, ec); // misra-21-6-1-startup-alloc
        if (ec)
        {
            logging::error("[OnnxEngine] Cannot create TRT cache directory {}: {}",
                           cfg_.cache_dir.c_str(), ec.message().c_str());
            throw std::filesystem::filesystem_error(
                "create_directories", std::filesystem::path(cfg_.cache_dir), ec); // misra-21-6-1-startup-alloc
        }
        if (created)
        {
            logging::info("[OnnxEngine] Created TRT cache directory: {}", cfg_.cache_dir.c_str());
        }

        Ort::SessionOptions opts;
        static_cast<void>(opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL));

        const auto& api = Ort::GetApi();
        OrtTensorRTProviderOptionsV2* trt_opts = nullptr;
        Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&trt_opts));

        // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
        const std::string fp16_flag = (cfg_.precision == "fp16") ? "1" : "0"; // misra-0-1-1-observed-object
        const std::string device_str = std::to_string(static_cast<int>(cfg_.device_id)); // misra-0-1-1-observed-object
        const std::string ws_str = std::to_string( // misra-0-1-1-observed-object
            static_cast<size_t>(cfg_.workspace_gb * 1024.0 * 1024.0 * 1024.0));
        // Per-model prefix lets each model cache its own TRT engine file
        const std::string full_prefix = cache_prefix + cfg_.precision + "_"; // misra-0-1-1-observed-object

        // codeql::misra_deviation_next_line(misra-0-1-1-observed-object)
        const std::array<const char*, 10U> keys = {
            "device_id",
            "trt_max_workspace_size",
            "trt_fp16_enable",
            "trt_engine_cache_enable",
            "trt_engine_cache_path",
            "trt_engine_cache_prefix",
            "trt_timing_cache_enable",
            "trt_timing_cache_path",
            "trt_builder_optimization_level",
            "trt_min_subgraph_size",
        };
        // codeql::misra_deviation_next_line(misra-0-1-1-observed-object)
        const std::array<const char*, 10U> vals = {
            device_str.c_str(),
            ws_str.c_str(),
            fp16_flag.c_str(),
            "1",
            cfg_.cache_dir.c_str(),
            full_prefix.c_str(),
            "1",
            cfg_.cache_dir.c_str(),
            "5",
            "1",
        };

        Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(
            trt_opts, keys.data(), vals.data(), keys.size()));

        static_cast<void>(opts.AppendExecutionProvider_TensorRT_V2(*trt_opts));

        // CUDA fallback for any subgraph TRT cannot handle
        OrtCUDAProviderOptions cuda_opts{};
        cuda_opts.device_id = cfg_.device_id;
        static_cast<void>(opts.AppendExecutionProvider_CUDA(cuda_opts));

        api.ReleaseTensorRTProviderOptions(trt_opts);

        logging::info("[OnnxEngine] Creating TensorRT session ({}, device {}, prefix={}) → {}",
                      cfg_.precision.c_str(), cfg_.device_id,
                      full_prefix.c_str(), model_path.c_str());

        return std::make_unique<Ort::Session>(env_, model_path.c_str(), opts); // misra-21-6-1-startup-alloc
    }

    // ─── QNN ─────────────────────────────────────────────────────────────────────

    std::unique_ptr<Ort::Session> OnnxEngine::create_qnn_session(
        const std::string& model_path) const
    {
        const std::unordered_map<std::string, std::string> qnn_options = {
            {"backend_path", cfg_.qnn_backend_path},
            {"soc_model", cfg_.qnn_soc_model},
            {"htp_performance_mode", cfg_.qnn_htp_performance_mode},
        };

        Ort::SessionOptions options;
        static_cast<void>(
            options.AppendExecutionProvider("QNN", qnn_options));

        logging::info(
            "[OnnxEngine] Creating QNN session → {}",
            model_path.c_str());

        return std::make_unique<Ort::Session>(
            env_, model_path.c_str(), options);
    }
} // namespace visionpilot::engine
