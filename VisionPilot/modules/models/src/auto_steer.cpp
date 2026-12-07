#include "models/auto_steer.hpp"

#include <onnxruntime_run_options_config_keys.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace visionpilot::models
{
    AutoSteer::AutoSteer(const engine::OnnxEngine& engine, const std::string& model_path)
        : session_(engine.create_session(model_path, "autosteer_")) // misra-21-6-1-startup-alloc
          , mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
          , input_shape_{1, 3, NET_H, NET_W} // misra-21-6-1-startup-alloc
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
            logging::info("[AutoSteer] input[{}]  = {}", i, in_names_[i]);
        }

        // Expect two outputs: xp [1, 1, 64, 1] and h_vector [1, 1, 64, 1]
        out_name_strs_.resize(n_out); // misra-21-6-1-startup-alloc
        out_names_.resize(n_out);
        for (std::size_t i = 0U; i < n_out; ++i) // misra-9-5-1-size-t-counter
        {
            out_name_strs_[i] = session_->GetOutputNameAllocated(i, alloc).get(); // misra-21-6-1-startup-alloc
            out_names_[i] = out_name_strs_[i].c_str();
            logging::info("[AutoSteer] output[{}] = {}", i, out_names_[i]);
        }

        logging::info("[AutoSteer] Ready — {} inputs, {} outputs | "
               "frame [1, 3, {}, {}]\n", n_in, n_out, static_cast<int>(NET_H), static_cast<int>(NET_W));
    }

    AutoSteerOutput AutoSteer::infer(float* image_chw)
    {
        AutoSteerOutput out;

        auto input_tensor = Ort::Value::CreateTensor<float>(
            mem_info_,
            image_chw, CHW_SIZE,
            input_shape_.data(), input_shape_.size());

        constexpr std::size_t N_OUTPUTS = 2U;
        if (out_names_.size() < N_OUTPUTS)
        {
            logging::info("[AutoSteer] Expected 2 outputs, got {}", out_names_.size());
            return out;
        }

        // One Ort::Value per output, in a fixed-size array (N_OUTPUTS); ORT allocates the tensors.
        std::array<Ort::Value, N_OUTPUTS> results{Ort::Value{nullptr}, Ort::Value{nullptr}};
        try
        {
            Ort::RunOptions run_options;
            static_cast<void>(run_options.AddConfigEntry(kOrtRunOptionsConfigEnableMemoryArenaShrinkage,
                                                         arena_shrink_.c_str()));
            session_->Run(
                run_options,
                in_names_.data(), &input_tensor, 1,
                out_names_.data(), results.data(), results.size());
        }
        catch (const Ort::Exception& e)
        {
            logging::info("[AutoSteer] Inference error: {}", e.what());
            return out;
        }

        // Output 0 — xp [1, 1, 64, 1] → 64 floats
        static_cast<void>(std::copy_n(results[0].GetTensorData<float>(),
                               out.xp.size(),
                               out.xp.data()));

        // Output 1 — h_vector [1, 1, 64, 1] → 64 floats
        static_cast<void>(std::copy_n(results[1].GetTensorData<float>(),
                                out.h_vector.size(),
                                out.h_vector.data()));

        out.valid = true;
        return out;
    }
} // namespace visionpilot::models
