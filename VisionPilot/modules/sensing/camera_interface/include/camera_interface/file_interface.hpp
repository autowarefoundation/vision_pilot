#ifndef VISIONPILOT_VIDEO_FILE_INTERFACE_HPP
#define VISIONPILOT_VIDEO_FILE_INTERFACE_HPP

#include <camera_interface/camera_interface.hpp>
#include <chrono>
#include <opencv2/videoio.hpp>
#include <string>

namespace camera_interface
{
    class FileInterface : public CameraInterface // misra-4-1-2-explicit-copy-ops
    {
    public:
        FileInterface(const std::string& path, bool loop, bool realtime);
        ~FileInterface() override = default;
        FileInterface(const FileInterface& other) = default;
        FileInterface& operator=(const FileInterface& other) & = default;

        bool is_device_open() const override;
        cv::Mat get_latest_frame() override;
        CameraStats get_camera_stats() const override;

    private:
        std::string path_;
        bool loop_;
        bool realtime_;
        cv::VideoCapture cap_;
        CameraStats stats{};
        std::chrono::duration<double> frame_period_{0};
        std::chrono::steady_clock::time_point t0_{};
    };
} // namespace camera_interface

#endif  // VISIONPILOT_VIDEO_FILE_INTERFACE_HPP
