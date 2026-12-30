#include <models/combined_model.hpp>

#include <logging/logger.hpp>
#include <onnxruntime_run_options_config_keys.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace visionpilot::models
{
    CombinedModel::CombinedModel(const engine::OnnxEngine& engine,
                                 const std::string& model_path)
        : session_(engine.create_session(model_path, "combined_"))
          , mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
          , frame_shape_{1, 3, AutoDrive::NET_H, AutoDrive::NET_W}
          , arena_shrink_(engine.config().provider == "cuda" ||
                          engine.config().provider == "tensorrt" ? "cpu:0;gpu:0" : "cpu:0")
    {
        Ort::AllocatorWithDefaultOptions alloc;
        const size_t input_count = session_->GetInputCount();
        const size_t output_count = session_->GetOutputCount();
        if (input_count != 4 || output_count != 6)
            throw std::runtime_error("[CombinedModel] expected 4 inputs and 6 outputs");

        input_name_strs_.resize(input_count);
        input_names_.resize(input_count);
        for (size_t i = 0; i < input_count; ++i)
        {
            input_name_strs_[i] = session_->GetInputNameAllocated(i, alloc).get();
            input_names_[i] = input_name_strs_[i].c_str();
            logging::info("[CombinedModel] input[{}] = {}", i, input_names_[i]);
        }

        output_name_strs_.resize(output_count);
        output_names_.resize(output_count);
        for (size_t i = 0; i < output_count; ++i)
        {
            output_name_strs_[i] = session_->GetOutputNameAllocated(i, alloc).get();
            output_names_[i] = output_name_strs_[i].c_str();
            logging::info("[CombinedModel] output[{}] = {}", i, output_names_[i]);
        }
        logging::info("[CombinedModel] Ready — one session, 3 model branches");
    }

    CombinedOutput CombinedModel::infer(float* prev_chw, float* curr_chw,
                                        float* unit_chw, float conf_thres,
                                        float iou_thres)
    {
        CombinedOutput out;
        const auto start = std::chrono::steady_clock::now();
        std::array<Ort::Value, 4> inputs{
            Ort::Value::CreateTensor<float>(mem_info_, prev_chw, AutoDrive::CHW_SIZE,
                                            frame_shape_.data(), frame_shape_.size()),
            Ort::Value::CreateTensor<float>(mem_info_, curr_chw, AutoDrive::CHW_SIZE,
                                            frame_shape_.data(), frame_shape_.size()),
            Ort::Value::CreateTensor<float>(mem_info_, unit_chw, AutoSteer::CHW_SIZE,
                                            frame_shape_.data(), frame_shape_.size()),
            Ort::Value::CreateTensor<float>(mem_info_, unit_chw, AutoSpeed::CHW_SIZE,
                                            frame_shape_.data(), frame_shape_.size())};

        std::vector<Ort::Value> results;
        try
        {
            Ort::RunOptions run_options;
            static_cast<void>(run_options.AddConfigEntry(
                kOrtRunOptionsConfigEnableMemoryArenaShrinkage, arena_shrink_.c_str()));
            results = session_->Run(run_options, input_names_.data(), inputs.data(),
                                    inputs.size(), output_names_.data(), output_names_.size());
        }
        catch (const Ort::Exception& e)
        {
            logging::info("[CombinedModel] Inference error: {}", e.what());
            return out;
        }

        if (results.size() != 6)
        {
            logging::info("[CombinedModel] Expected 6 outputs, got {}", results.size());
            return out;
        }

        const float* drive = results[0].GetTensorData<float>();
        out.drive.dist_normalized = drive[0];
        out.drive.curvature_raw = results[1].GetTensorData<float>()[0];
        out.drive.flag_prob = 1.f / (1.f + std::exp(-results[2].GetTensorData<float>()[0]));
        out.drive.valid = true;

        static_cast<void>(std::copy_n(results[3].GetTensorData<float>(), out.steer.xp.size(),
                                      out.steer.xp.data()));
        static_cast<void>(std::copy_n(results[4].GetTensorData<float>(),
                                      out.steer.h_vector.size(), out.steer.h_vector.data()));
        out.steer.valid = true;
        out.speed = decode_speed(results[5], conf_thres, iou_thres);
        out.run_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        return out;
    }

    AutoSpeedOutput CombinedModel::decode_speed(const Ort::Value& tensor,
                                                float conf_thres, float iou_thres)
    {
        AutoSpeedOutput out;
        const auto shape = tensor.GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() < 3 || shape[1] <= 4)
            return out;
        const int64_t channels = shape[1];
        const int64_t count = shape[2];
        const int classes = static_cast<int>(channels - 4);
        const float* data = tensor.GetTensorData<float>();
        std::vector<Detection> candidates;
        for (int64_t n = 0; n < count; ++n)
        {
            const float cx = data[n];
            const float cy = data[count + n];
            const float w = data[(2 * count) + n];
            const float h = data[(3 * count) + n];
            float best = -1.f;
            int best_class = 0;
            for (int c = 0; c < classes; ++c)
            {
                const float probability = 1.f / (1.f + std::exp(
                    -data[((4 + c) * count) + n]));
                if (probability > best)
                {
                    best = probability;
                    best_class = c;
                }
            }
            if (best < conf_thres)
                continue;
            candidates.push_back({cx - (w * 0.5f), cy - (h * 0.5f),
                                  cx + (w * 0.5f), cy + (h * 0.5f), best,
                                  best_class});
        }
        out.detections = nms(std::move(candidates), iou_thres);
        out.valid = true;
        return out;
    }

    float CombinedModel::iou(const Detection& a, const Detection& b)
    {
        const float ix1 = std::max(a.x1, b.x1);
        const float iy1 = std::max(a.y1, b.y1);
        const float ix2 = std::min(a.x2, b.x2);
        const float iy2 = std::min(a.y2, b.y2);
        const float inter = std::max(0.f, ix2 - ix1) * std::max(0.f, iy2 - iy1);
        const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
        const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
        return inter / (area_a + area_b - inter + 1e-6f);
    }

    std::vector<Detection> CombinedModel::nms(std::vector<Detection> dets,
                                              float iou_thres)
    {
        std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
            return a.score > b.score;
        });
        std::vector<bool> suppressed(dets.size());
        std::vector<Detection> keep;
        for (size_t i = 0; i < dets.size(); ++i)
        {
            if (suppressed[i])
                continue;
            keep.push_back(dets[i]);
            for (size_t j = i + 1; j < dets.size(); ++j)
                if (!suppressed[j] && iou(dets[i], dets[j]) > iou_thres)
                    suppressed[j] = true;
        }
        return keep;
    }
} // namespace visionpilot::models
