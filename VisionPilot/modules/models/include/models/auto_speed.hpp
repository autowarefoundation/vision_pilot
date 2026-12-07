#ifndef VISIONPILOT_AUTO_SPEED_HPP
#define VISIONPILOT_AUTO_SPEED_HPP

#include <engine/onnx_engine.hpp>
#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace visionpilot::models
{
    // ─── Output ───────────────────────────────────────────────────────────────────
    // Bounding boxes in model-input pixel space (1024 × 512) after NMS.
    // Coordinate mapping back to original image coordinates is the caller's job
    // (reverse the letterbox: subtract pad, divide by scale).
    struct Detection
    {
        float x1 = 0.f, y1 = 0.f; // top-left
        float x2 = 0.f, y2 = 0.f; // bottom-right
        float score = 0.f;
        std::int32_t class_id = 0;
    };

    // detections holds at most AutoSpeed::N_ANCHORS (10752) entries and is refilled every frame.
    struct AutoSpeedOutput // misra-21-6-1-cycle-alloc
    {
        std::vector<Detection> detections;
        bool valid = false;
    };

    // ─── Model ────────────────────────────────────────────────────────────────────
    // YOLO-style object detection model.
    //
    // Preprocessing contract (caller, before infer()):
    //   • Letterbox-resize frame to NET_W × NET_H (1024 × 512),
    //     preserving aspect ratio, padding with (114, 114, 114)
    //   • Convert BGR → RGB
    //   • Scale to [0, 1] — NO ImageNet normalisation
    //   • Layout: CHW float32, CHW_SIZE elements
    //
    // Raw model output shape: [1, C, N]
    //   C = 4 + num_classes   (cx, cy, w, h, prob_0 … prob_{K-1})
    //   The class channels are already probabilities: the model applies sigmoid in its head.
    //   Post-processing (threshold + NMS) is done inside infer().
    class AutoSpeed
    {
    public:
        static constexpr std::int32_t NET_H = 512;
        static constexpr std::int32_t NET_W = 1024;
        static constexpr std::int32_t CHW_SIZE = 3 * NET_H * NET_W;
        // Anchors in the [1, C, N] output for a 1024x512 input: N = 128*64 + 64*32 + 32*16 (strides 8/16/32).
        static constexpr int64_t N_ANCHORS = 10752;

        AutoSpeed(const engine::OnnxEngine& engine, const std::string& model_path);

        // image_chw  : float32 CHW buffer, CHW_SIZE elements, RGB [0, 1]
        // conf_thres : class probability threshold. The default 0.4 matches the earlier
        //              behaviour: sigmoid was applied twice with 0.6, i.e. p >= ln(1.5) ~ 0.405.
        // iou_thres  : IoU threshold for NMS
        AutoSpeedOutput infer(float* image_chw,
                              float conf_thres = 0.4f,
                              float iou_thres = 0.45f);

    private:
        AutoSpeedOutput post_process(const Ort::Value& tensor,
                                     float conf_thres,
                                     float iou_thres) const;

        static float iou(const Detection& a, const Detection& b);
        static std::vector<Detection> nms(std::vector<Detection> dets, float iou_thres);

        std::unique_ptr<Ort::Session> session_;
        Ort::MemoryInfo mem_info_;

        std::vector<std::string> in_name_strs_;
        std::vector<const char*> in_names_;
        std::vector<std::string> out_name_strs_;
        std::vector<const char*> out_names_;

        std::vector<int64_t> input_shape_; // {1, 3, NET_H, NET_W}
        std::string arena_shrink_;
    };
} // namespace visionpilot::models

#endif // VISIONPILOT_AUTO_SPEED_HPP
