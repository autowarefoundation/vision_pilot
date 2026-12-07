#ifndef VISIONPILOT_INFERENCE_HPP
#define VISIONPILOT_INFERENCE_HPP

#include <fusion/lateral_fusion.hpp>
#include <fusion/longitudinal_fusion.hpp>
#include <fusion/config.hpp>
#include <models/auto_drive.hpp>
#include <models/auto_steer.hpp>
#include <models/auto_speed.hpp>
#include <models/config.hpp>
#include <models/combined_model.hpp>
#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <memory>
#include <string>
#include <filesystem>

namespace visionpilot::engine
{
    class OnnxEngine;
}

namespace visionpilot::models
{
    struct LatencyStats
    {
        double pre{0}, ad{0}, as{0}, asp{0}, wall{0};
        bool combined{false};

        void update(double pre_, double ad_, double as_, double asp_, double wall_,
                    bool combined_ = false);
        void print() const;
        void reset();
    };

    struct InferenceFrameResult
    {
        uint64_t frame_id = 0;
        double wall_ms = 0;
        double pre_ms = 0;
        double ad_ms = 0;
        double as_ms = 0;
        double asp_ms = 0;

        AutoDriveOutput auto_drive;
        AutoSteerOutput auto_steer;
        AutoSpeedOutput auto_speed;
        fusion::CIPOFusionEstimate cipo;
        fusion::LateralFusionEstimate lateral;
    };

    // Two-frame buffer → parallel ONNX → longitudinal + lateral fusion.
    class InferencePipeline
    {
    public:
        InferencePipeline(const engine::OnnxEngine& engine, const Config& cfg, const fusion::Config& fusion_cfg);

        // nullopt until two frames collected (AutoDrive needs t-1 and t).
        // warped  : BEV 1024×512 image → AutoDrive only.
        // resized : plain-resized 1024×512 image → AutoSteer + AutoSpeed.
        //           If empty, falls back to warped for all networks (legacy behaviour).
        std::optional<InferenceFrameResult> process(const cv::Mat& warped,
                                                    const cv::Mat& resized = {});

        // Compute and apply H_resized to both fusion modules so that AutoSteer /
        // AutoSpeed outputs are projected correctly when they run on a resized
        // (non-BEV) image.  Call once after the first preprocess() when using
        // the resized routing.
        //   C        : raw-camera → warped-BEV homography (from ImagePreprocessor)
        //   raw_size : original frame dimensions before top-crop + resize
        void set_H_resized(const cv::Mat& H, cv::Size raw_size);

        // H that maps resized-image pixel → world (set after set_H_resized()).
        // Empty until set_H_resized() is called.
        const cv::Mat& H_resized() const& { return H_resized_; }
        const cv::Mat& H_resized() const&& = delete;

        // Inverse of H_resized: world → resized-image pixel.
        // Used by both debug and production visualizers for path projection.
        const cv::Mat& H_world2resized() const& { return H_world2resized_; }
        const cv::Mat& H_world2resized() const&& = delete;

        void reset();
        const LatencyStats& latency() const& { return stats_; }
        const LatencyStats& latency() const&& = delete;

    private:
        cv::Mat H_resized_;
        cv::Mat H_world2resized_;
        std::unique_ptr<AutoDrive> auto_drive_;
        std::unique_ptr<AutoSteer> auto_steer_;
        std::unique_ptr<AutoSpeed> auto_speed_;
        std::unique_ptr<CombinedModel> combined_model_;
        bool combined_mode_ = true;
        fusion::LongitudinalFusion long_fusion_;
        fusion::LateralFusion lat_fusion_;
        LatencyStats stats_;
        uint64_t frame_count_ = 0;

        cv::Mat prev_frame_;
        cv::Mat curr_frame_;
        std::int32_t frame_buf_count_ = 0;
    };
} // namespace visionpilot::models

#endif // VISIONPILOT_INFERENCE_HPP
