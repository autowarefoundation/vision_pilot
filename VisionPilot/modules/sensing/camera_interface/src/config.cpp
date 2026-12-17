#include <camera_interface/config.hpp>

#include <filesystem>
#include <stdexcept>

namespace camera_interface
{
    Config Config::init(const visionpilot::config::Config& cfg)
    {
        // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
        // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
        // MISRA Rule 0.1.1: every member of c written below is observed by "return c" (deviation below).
        // codeql::misra_deviation_begin(misra-0-1-1-observed-write)
        Config c; // misra-0-1-1-observed-object
        c.input_video = cfg.get_string("source.input_video", c.input_video);
        c.video_loop = cfg.get_bool("source.video_loop", c.video_loop);
        c.video_realtime = cfg.get_bool("source.video_realtime", c.video_realtime);
        c.dataset = cfg.get_string("source.dataset", c.dataset);
        c.v4l2_device = cfg.get_string("source.v4l2_device", c.v4l2_device);
        c.v4l2_fps = cfg.get_int32("source.v4l2_fps", c.v4l2_fps);
        c.input_camera_topic = cfg.get_string("source.input_camera_topic", c.input_camera_topic);

        if (cfg.source_mode() == visionpilot::config::SourceMode::Video) // misra-0-0-2-runtime-input
        {
            if (c.input_video.empty())
            {
                throw std::runtime_error("source.mode=video requires source.input_video");
            }
            if (!std::filesystem::is_regular_file(c.input_video)) // misra-0-0-2-runtime-io-state
            {
                throw std::runtime_error("source.video_path not found: " + c.input_video);
            }
            if (c.dataset.empty()) // misra-0-0-2-runtime-input
            {
                throw std::runtime_error("source.mode=video requires source.dataset");
            }
        }
        // codeql::misra_deviation_end(misra-0-1-1-observed-write)
        // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
        return c;
    }
} // namespace camera_interface
