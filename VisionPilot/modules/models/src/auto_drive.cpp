#include <models/auto_drive.hpp>
#include <logging/logger.hpp>
#include <onnxruntime_run_options_config_keys.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace visionpilot::models
{
    AutoDrive::AutoDrive(const engine::OnnxEngine& engine, const std::string& model_path)
        : session_(engine.create_session(model_path, "autodrive_")) // misra-21-6-1-startup-alloc
          , mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
          , frame_shape_{1, 3, NET_H, NET_W} // misra-21-6-1-startup-alloc
          , arena_shrink_(engine.config().provider == "cpu" ? "cpu:0" : "cpu:0;gpu:0") // misra-21-6-1-startup-alloc
    // Member containers are constructed here, once at start-up.
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    {
        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t n_in = session_->GetInputCount();
        const std::size_t n_out = session_->GetOutputCount();

        in_name_strs_.resize(n_in); // misra-21-6-1-startup-alloc
        in_names_.resize(n_in);
        for (std::size_t i = 0U; i < n_in; ++i) // misra-9-5-1-size-t-counter
        {
            in_name_strs_[i] = session_->GetInputNameAllocated(i, alloc).get(); // misra-21-6-1-startup-alloc
            in_names_[i] = in_name_strs_[i].c_str();
            logging::info("[AutoDrive] input[{}]  = {}", i, in_names_[i]);
        }

        out_name_strs_.resize(n_out); // misra-21-6-1-startup-alloc
        out_names_.resize(n_out);
        for (std::size_t i = 0U; i < n_out; ++i) // misra-9-5-1-size-t-counter
        {
            out_name_strs_[i] = session_->GetOutputNameAllocated(i, alloc).get(); // misra-21-6-1-startup-alloc
            out_names_[i] = out_name_strs_[i].c_str();
            logging::info("[AutoDrive] output[{}] = {}", i, out_names_[i]);
        }

        logging::info("[AutoDrive] Ready — {} inputs, {} outputs | "
               "frame [1, 3, {}, {}]", n_in, n_out, NET_H, NET_W);
    }

    AutoDriveOutput AutoDrive::infer(float* prev_chw, float* curr_chw)
    {
        AutoDriveOutput out;

        std::array<Ort::Value, 2> inputs{
            Ort::Value::CreateTensor<float>(
                mem_info_,
                prev_chw, CHW_SIZE,
                frame_shape_.data(), frame_shape_.size()),
            Ort::Value::CreateTensor<float>(
                mem_info_,
                curr_chw, CHW_SIZE,
                frame_shape_.data(), frame_shape_.size()),
        };

        std::vector<Ort::Value> results;
        try
        {
            Ort::RunOptions run_options;
            static_cast<void>(run_options.AddConfigEntry(kOrtRunOptionsConfigEnableMemoryArenaShrinkage,
                                                         arena_shrink_.c_str()));
            results = session_->Run(
                run_options,
                in_names_.data(), inputs.data(), inputs.size(),
                out_names_.data(), out_names_.size());
        }
        catch (const Ort::Exception& e)
        {
            logging::info("[AutoDrive] Inference error: {}", e.what());
            return out;
        }

        if (results.size() < 3)
        {
            logging::info("[AutoDrive] Expected 3 outputs, got {}", results.size());
            return out;
        }

        out.dist_normalized = results[0].GetTensorData<float>()[0];
        out.curvature_raw = results[1].GetTensorData<float>()[0];
        out.flag_prob = 1.f / (1.f + std::exp(-results[2].GetTensorData<float>()[0]));
        out.valid = true;
        return out;
    }
} // namespace visionpilot::models
