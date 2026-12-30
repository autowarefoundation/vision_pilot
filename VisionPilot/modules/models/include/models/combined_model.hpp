#ifndef VISIONPILOT_COMBINED_MODEL_HPP
#define VISIONPILOT_COMBINED_MODEL_HPP

#include <models/auto_drive.hpp>
#include <models/auto_steer.hpp>
#include <models/auto_speed.hpp>
#include <onnxruntime_cxx_api.h>

#include <memory>
#include <string>
#include <vector>

namespace visionpilot::engine
{
    class OnnxEngine;
}

namespace visionpilot::models
{
    struct CombinedOutput
    {
        AutoDriveOutput drive;
        AutoSteerOutput steer;
        AutoSpeedOutput speed;
        double run_ms = 0.0;
    };

    // One ORT session containing the AutoDrive, AutoSteer, and AutoSpeed graphs.
    // The model merger gives each branch a distinct input/output namespace; this
    // class supplies all four inputs and maps the six outputs back to the normal
    // per-model result structures.
    class CombinedModel
    {
    public:
        CombinedModel(const engine::OnnxEngine& engine, const std::string& model_path);

        CombinedOutput infer(float* prev_chw, float* curr_chw, float* unit_chw,
                             float conf_thres = 0.6f, float iou_thres = 0.45f);

    private:
        static float iou(const Detection& a, const Detection& b);
        static std::vector<Detection> nms(std::vector<Detection> dets,
                                          float iou_thres);
        static AutoSpeedOutput decode_speed(const Ort::Value& tensor,
                                            float conf_thres, float iou_thres);

        std::unique_ptr<Ort::Session> session_;
        Ort::MemoryInfo mem_info_;
        std::vector<std::string> input_name_strs_;
        std::vector<const char*> input_names_;
        std::vector<std::string> output_name_strs_;
        std::vector<const char*> output_names_;
        std::vector<int64_t> frame_shape_;
        std::string arena_shrink_;
    };
} // namespace visionpilot::models

#endif // VISIONPILOT_COMBINED_MODEL_HPP
