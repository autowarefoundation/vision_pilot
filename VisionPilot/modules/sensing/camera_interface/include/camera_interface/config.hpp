#ifndef VISIONPILOT_CAMERA_INTERFACE_CONFIG_HPP
#define VISIONPILOT_CAMERA_INTERFACE_CONFIG_HPP

#include <cstdint>
#include <string>
#include <config/config.hpp>

namespace camera_interface
{
    // Camera source settings, read once from the configuration at start-up.
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    struct Config
    {
        // source.mode = video
        std::string input_video;
        bool video_loop = false;
        bool video_realtime = true;
        std::string dataset; // required in video mode; not used by the pipeline yet

        // source.mode = v4l2
        std::string v4l2_device = "/dev/video0"; // misra-21-6-1-startup-alloc
        std::int32_t v4l2_fps = 10;

        // source.mode = ros2
        std::string input_camera_topic = "/camera/image"; // misra-21-6-1-startup-alloc

        // Reads the camera source.* keys; a missing key keeps the default above.
        // In video mode, input_video must name an existing file and dataset must be set.
        static Config init(const visionpilot::config::Config& cfg);
    };
} // namespace camera_interface

#endif // VISIONPILOT_CAMERA_INTERFACE_CONFIG_HPP
