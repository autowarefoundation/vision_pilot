#include <models/inference.hpp>

#include <common/utils.hpp>
#include <logging/logger.hpp>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <future>
#include <utility>
#include <vector>
#include <stdexcept>

namespace visionpilot::models
{
    namespace
    {
        constexpr std::int32_t NET_W = AutoDrive::NET_W;
        constexpr std::int32_t NET_H = AutoDrive::NET_H;
        constexpr std::int32_t CHW_SIZE = AutoDrive::CHW_SIZE;
        constexpr std::size_t N_CH = 3U;

        constexpr std::array<float, 3> MEAN = {0.485f, 0.456f, 0.406f};
        constexpr std::array<float, 3> STD = {0.229f, 0.224f, 0.225f};

        // Per-frame buffers below are bounded by the constants 3 (channels) and CHW_SIZE.
        std::vector<float> chw_imagenet(const cv::Mat& bgr)
        {
            cv::Mat rgb;
            cv::Mat f32;
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            // depth only (CV_32F); channels (3) follow rgb — avoids CV_32FC3 macro, MISRA Rule 7.0.4
            rgb.convertTo(f32, CV_32F, 1.0 / 255.0);
            std::vector<cv::Mat> ch(N_CH); // misra-21-6-1-cycle-alloc
            cv::split(f32, ch);
            std::vector<float> out(static_cast<std::size_t>(CHW_SIZE)); // misra-21-6-1-cycle-alloc
            // codeql::misra_deviation_next_line(misra-0-0-2-loop-condition)
            for (std::int32_t c = 0; c < 3; ++c)
            {
                const std::size_t cu = static_cast<std::size_t>(c);
                // MISRA Rule 4.1.3: c in [0, 2], so c * NET_H * NET_W <= 2 * NET_H * NET_W (deviation below).
                // codeql::misra_deviation_next_line(misra-4-1-3-safe-range)
                float* dst = out.data() + (c * NET_H * NET_W);
                const float* src = ch[cu].ptr<float>(0);
                for (std::int32_t i = 0; i < (NET_H * NET_W); ++i)
                {
                    dst[i] = (src[i] - MEAN[cu]) / STD[cu];
                }
            }
            return out;
        }

        std::vector<float> chw_01(const cv::Mat& bgr)
        {
            cv::Mat rgb;
            cv::Mat f32;
            cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            // depth only (CV_32F); channels (3) follow rgb — avoids CV_32FC3 macro, MISRA Rule 7.0.4
            rgb.convertTo(f32, CV_32F, 1.0 / 255.0);
            std::vector<cv::Mat> ch(N_CH); // misra-21-6-1-cycle-alloc
            cv::split(f32, ch);
            std::vector<float> out(static_cast<std::size_t>(CHW_SIZE)); // misra-21-6-1-cycle-alloc
            // codeql::misra_deviation_next_line(misra-0-0-2-loop-condition)
            for (std::int32_t c = 0; c < 3; ++c)
            {
                // MISRA Rule 4.1.3: c in [0, 2], so c * NET_H * NET_W <= 2 * NET_H * NET_W (deviation below).
                // codeql::misra_deviation_begin(misra-4-1-3-safe-range)
                static_cast<void>(std::copy_n(ch[static_cast<std::size_t>(c)].ptr<float>(0),
                                NET_H * NET_W,
                                out.data() + (c * NET_H * NET_W)));
                // codeql::misra_deviation_end(misra-4-1-3-safe-range)
            }

            return out;
        }

        std::string find_model(
            const std::string& filename,
            const std::string& model_dir)
        {
            // Start-up only: called from the InferencePipeline constructor.
            const std::string configured =
                model_dir + "/" + filename; // misra-0-1-1-observed-object
            const std::string system = "/usr/share/visionpilot/modules/models/weights/" + filename; // misra-0-1-1-observed-object

            if (std::filesystem::exists(configured)) // misra-21-6-1-startup-alloc
            {
                return configured;
            }
            if (std::filesystem::exists(system)) // misra-21-6-1-startup-alloc
            {
                return system;
            }
            throw std::runtime_error("Model file not found: " + filename);
        }

        std::string find_combined_model(const std::string& model_dir)
        {
            constexpr char kCombinedModelName[] = "visionpilot_combined_int8.onnx";
            const std::filesystem::path configured =
                std::filesystem::path(model_dir) / kCombinedModelName;
            const std::filesystem::path installed =
                std::filesystem::path(
                    "/usr/share/visionpilot/modules/models/weights") /
                kCombinedModelName;

            if (std::filesystem::exists(configured))
                return configured.string();
            if (std::filesystem::exists(installed))
                return installed.string();

            throw std::runtime_error(
                "Combined model file not found in configured or installed model directories: "
                + configured.string() + "; " + installed.string());
        }

    } // namespace

    void LatencyStats::update(double pre_, double ad_, double as_, double asp_, double wall_,
                              bool combined_)
    {
        pre = pre_;
        ad = ad_;
        as = as_;
        asp = asp_;
        wall = wall_;
        combined = combined_;
    }

    void LatencyStats::print() const
    {
        const double total = pre + wall;
        if (combined)
        {
            logging::info("Latency  pre={:.1} ms  combined={:.1} ms  wall={:.1} ms  "
                    "{:.0} fps",
                    pre, ad, wall, total > 0 ? 1000.0 / total : 0.0);
            return;
        }
        logging::info("Latency  pre={:.1} ms  AD={:.1} ms  AS={:.1} ms  ASp={:.1} ms  "
                "parallel={:.1} ms  wall={:.1} ms  {.0} fps",
                pre, ad, as, asp, wall, total, (total > 0.0) ? (1000.0 / total) : 0.0);
    }

    void LatencyStats::reset() { *this = {}; }

    InferencePipeline::InferencePipeline(
        const engine::OnnxEngine& engine,
        const Config& cfg,
        const fusion::Config& fusion_cfg)
    {
        combined_mode_ = (cfg.model_mode == "combined");

        if (cfg.model_mode == "individual")
        {
            auto_drive_ = std::make_unique<AutoDrive>(
                engine,
                find_model(
                    "autodrive_" + cfg.precision + ".onnx",
                    engine.config().model_dir));

            auto_steer_ = std::make_unique<AutoSteer>(
                engine,
                find_model(
                    "autosteer_" + cfg.precision + ".onnx",
                    engine.config().model_dir));

            auto_speed_ = std::make_unique<AutoSpeed>(
                engine,
                find_model(
                    "autospeed_" + cfg.precision + ".onnx",
                    engine.config().model_dir));
        }
        else if (cfg.model_mode == "combined")
        {
            combined_model_ = std::make_unique<CombinedModel>(
                engine,
                find_combined_model(engine.config().model_dir));
        }
        else
        {
            throw std::runtime_error(
                "Invalid model.mode; use individual or combined");
        }

        fusion::LongitudinalFusion::Config lc;
        lc.debug = fusion_cfg.debug;
        long_fusion_ = fusion::LongitudinalFusion{lc};

        fusion::LateralFusion::Config latc;
        latc.debug = fusion_cfg.debug;
        latc.cte_bias_m = fusion_cfg.cte_bias_m;
        lat_fusion_ = fusion::LateralFusion{latc};
    }

    void InferencePipeline::set_H_resized(const cv::Mat& H, cv::Size raw_size)
    {
        // H_resized: resized_px → world  (AutoSteer / AutoSpeed path)
        // Preprocessor: top-crop to 2:1, then resize → 1024×512.
        //   u_raw = u_r · (raw_w / 1024)
        //   v_raw = v_r · (crop_h / 512) + crop_top
        //   world = H × raw_px  ⟹  H_resized = H × T
        cv::Mat H64;
        H.convertTo(H64, CV_64F);

        const std::int32_t crop_top = visionpilot::common::compute_top_crop_2_1(
            static_cast<std::int32_t>(raw_size.height),
            static_cast<std::int32_t>(raw_size.width));
        const double crop_h = static_cast<double>(raw_size.height) - static_cast<double>(crop_top);
        const double sx = static_cast<double>(raw_size.width) / 1024.0;
        const double sy = crop_h / 512.0;

        const cv::Matx33d T(sx, 0.0, 0.0,
                            0.0, sy, static_cast<double>(crop_top),
                            0.0, 0.0, 1.0);

        const cv::Mat H_resized = H64 * cv::Mat(T); // misra-0-1-1-observed-object

        H_resized_ = H_resized.clone();
        cv::Mat H64_inv = H_resized.inv(); // MatExpr → cv::Mat
        H64_inv.convertTo(H_world2resized_, CV_32F);
        lat_fusion_.set_H(H_resized_);
        long_fusion_.set_H(H_resized_);
        logging::info("[Pipeline] H_resized set — raw={}x{}  top_crop={}  sx={:.4} sy={:.4}",
                raw_size.width, raw_size.height, static_cast<int>(crop_top), sx, sy);
    }

    std::optional<InferenceFrameResult> InferencePipeline::process(const cv::Mat& warped,
                                                                   const cv::Mat& resized)
    {
        using Clock = std::chrono::steady_clock;
        using Ms = std::chrono::duration<double, std::milli>;

        // Two-frame buffer is warped (for AutoDrive only)
        prev_frame_ = curr_frame_.empty() ? warped.clone() : curr_frame_;
        curr_frame_ = warped.clone();
        // Saturating increment: the check is false only at UINT64_MAX, never reached in practice.
        if ((frame_count_ + 1U) > frame_count_)
        {
            frame_count_ += 1U;
        }
        if (frame_buf_count_ < 1)
        {
            frame_buf_count_ = 1;
            return std::nullopt;
        }
        frame_buf_count_ = 2;

        // AutoSteer + AutoSpeed use resized if provided, else fall back to warped
        const cv::Mat& as_input = (!resized.empty()) ? resized : warped;

        auto t0 = Clock::now();
        auto prev_imn = chw_imagenet(prev_frame_);
        auto curr_imn = chw_imagenet(curr_frame_);
        auto curr_01_as = chw_01(as_input);
        auto curr_01_asp = curr_01_as; // shared preprocessing (same image) misra-21-6-1-cycle-alloc
        const double ms_pre = Ms(Clock::now() - t0).count();

        auto t_wall = Clock::now();
        InferenceFrameResult out;
        out.frame_id = frame_count_;
        out.pre_ms = ms_pre;

        if (combined_mode_)
        {
            const CombinedOutput result = combined_model_->infer(
                prev_imn.data(), curr_imn.data(), curr_01_as.data());

            out.ad_ms = result.run_ms;
            out.auto_drive = result.drive;
            out.auto_steer = result.steer;
            out.auto_speed = result.speed;
        }
        else
        {
            // std::async shared state: fixed size per call, released by get() below.
            auto f_drive = std::async(std::launch::async, [&] // misra-21-6-1-cycle-alloc
            {
                auto t = Clock::now();
                auto r = auto_drive_->infer(prev_imn.data(), curr_imn.data());
                return std::make_pair(std::move(r), Ms(Clock::now() - t).count());
            });
            auto f_steer = std::async(std::launch::async, [&] // misra-21-6-1-cycle-alloc
            {
                auto t = Clock::now();
                auto r = auto_steer_->infer(curr_01_as.data());
                return std::make_pair(std::move(r), Ms(Clock::now() - t).count());
            });
            auto f_speed = std::async(std::launch::async, [&] // misra-21-6-1-cycle-alloc
            {
                auto t = Clock::now();
                auto r = auto_speed_->infer(curr_01_asp.data());
                return std::make_pair(std::move(r), Ms(Clock::now() - t).count());
            });

            auto drive = f_drive.get();
            auto steer = f_steer.get();
            auto speed = f_speed.get();
            out.ad_ms = drive.second;
            out.as_ms = steer.second;
            out.asp_ms = speed.second;
            out.auto_drive = drive.first;
            out.auto_steer = steer.first;
            out.auto_speed = speed.first;
        }

        const double ms_wall = Ms(Clock::now() - t_wall).count();
        out.wall_ms = ms_wall;
        out.cipo = long_fusion_.update(out.auto_drive, out.auto_speed, warped);
        out.lateral = lat_fusion_.update(out.auto_steer, out.auto_drive);

        stats_.update(ms_pre, out.ad_ms, out.as_ms, out.asp_ms, ms_wall, combined_mode_);
        return out;
    }

    void InferencePipeline::reset()
    {
        prev_frame_.release();
        curr_frame_.release();
        frame_buf_count_ = 0;
        frame_count_ = 0;
        stats_.reset();
        long_fusion_.reset();
        lat_fusion_.reset();
    }
} // namespace visionpilot::models
