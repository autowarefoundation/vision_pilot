#include "camera_interface/v4l2_camera_interface.hpp"

#include <chrono>
#include <thread>
#include <logging/logger.hpp>


namespace camera_interface
{
    V4L2CameraInterface::V4L2CameraInterface(
        const std::string& device_path,
        const uint32_t fps
    ) : CameraInterface(),
        device_path(device_path), // misra-21-6-1-startup-alloc
        fps_(static_cast<double>(fps))
    {
        logging::info("Initializing V4L2 Reader");
        logging::info("  Device Path: {}", device_path);
        logging::info("  Target FPS: {}", std::to_string(fps));

        stats.current_fps = static_cast<double>(fps);

        // Init display rate throttling
        frame_period_ms = (fps > 0U) ? (1000U / fps) : 33U;
        last_display_time = std::chrono::steady_clock::now();

        // Parse device number from path (for example, "/dev/video0" => 0)
        int32_t device_number = 0;
        try
        {
            size_t last_slash = device_path.find_last_of('/');
            if (last_slash != std::string::npos)
            {
                std::string dev_num_str = device_path.substr(last_slash).substr(1U);
                if (dev_num_str.find("video") != std::string::npos)
                {
                    device_number = std::stoi(dev_num_str.substr(5U));
                }
            }
        }
        catch (const std::exception& e)
        {
            logging::warn("Could not parse device number from path: {}", device_path);
        }

        // Open camera with V4L2 "one-liner" approach (suggested by Zain)
        if (cap_.open(static_cast<int>(device_number), cv::CAP_V4L2))
        {
            // Config stream properties
            // Reference: https://docs.opencv.org/master/d8/dfe/classcv_1_1VideoCapture.html

            try
            {
                // Set codec to MJPEG for better compatibility and efficiency
                auto fourcc_mjpg = static_cast<double>(cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
                if (!cap_.set(cv::CAP_PROP_FOURCC, fourcc_mjpg))
                {
                    cap_.release();
                    throw std::runtime_error("Failed to set CAP_PROP_FOURCC");
                }

                // Set FPS
                if (!cap_.set(cv::CAP_PROP_FPS, fps_))
                {
                    cap_.release();
                    throw std::runtime_error("Failed to set CAP_PROP_FPS");
                }

                // Get actual configs set by driver
                double actual_width = cap_.get(cv::CAP_PROP_FRAME_WIDTH);
                double actual_height = cap_.get(cv::CAP_PROP_FRAME_HEIGHT);
                double actual_fps = cap_.get(cv::CAP_PROP_FPS);

                stats.current_width = static_cast<uint32_t>(actual_width);
                stats.current_height = static_cast<uint32_t>(actual_height);
                stats.current_fps = actual_fps;

                logging::info("V4L2 device configured successfully");
                logging::info("  Received resolution: {} x {}",
                              std::to_string(static_cast<int>(actual_width)),
                              std::to_string(static_cast<int>(actual_height)));
                logging::info("  Received FPS: {}", std::to_string(actual_fps));
            }
            catch (const std::exception& e)
            {
                logging::error("Exception during device configuration: {}", e.what());
            }
        }
        else
        {
            logging::error("Failed to open V4L2 device at: {}", device_path);
        }
    };

    V4L2CameraInterface::~V4L2CameraInterface()
    {
        if (cap_.isOpened()) // misra-0-0-2-runtime-io-state
        {
            cap_.release();
            logging::info("V4L2 device closed and resources released");
        }
    };


    cv::Mat V4L2CameraInterface::get_latest_frame()
    {
        cv::Mat result;

        if (!cap_.isOpened())
        {
            {
                std::lock_guard<std::mutex> stats_lock(stats_mutex);
                stats.capture_errors++; // misra-8-20-1-event-counter
            }
            logging::warn("Cannot capture frame: V4L2 device is not open");
        }
        else
        {
            // Core one-liner frame capture from V4L2 stream
            cv::Mat frame;
            cap_ >> frame;
            is_stream_started = true;

            if (frame.empty())
            {
                {
                    std::lock_guard<std::mutex> stats_lock(stats_mutex);
                    stats.capture_errors++; // misra-8-20-1-event-counter
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            else
            {
                // Update statistics
                {
                    std::lock_guard<std::mutex> stats_lock(stats_mutex);
                    stats.frames_captured++; // misra-8-20-1-event-counter
                }

                // Apply display rate throttling
                {
                    std::lock_guard<std::mutex> lock(display_time_mutex);
                    const auto now = std::chrono::steady_clock::now();
                    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last_display_time).count();
                    const auto period_ms = static_cast<decltype(elapsed_ms)>(frame_period_ms);

                    if (elapsed_ms >= period_ms)
                    {
                        last_display_time = now;
                    }
                    else
                    {
                        // Sleep until it's time to display the next frame
                        // MISRA Rule 4.1.3: period_ms in [1, 1000] (ctor: 1000U / fps or 33U); elapsed_ms in
                        // [0, period_ms) (steady_clock monotonic, else branch), so period_ms - elapsed_ms is in [1, 1000].
                        // codeql::misra_deviation_next_line(misra-4-1-3-safe-range)
                        std::this_thread::sleep_for(std::chrono::milliseconds(period_ms - elapsed_ms));
                        last_display_time = std::chrono::steady_clock::now();
                    }
                    result = frame;
                }
            }
        }

        return result;
    }

    bool V4L2CameraInterface::is_stream_active() const
    {
        return is_stream_started;
    }


    bool V4L2CameraInterface::is_device_open() const
    {
        return cap_.isOpened();
    }

    CameraStats V4L2CameraInterface::get_camera_stats() const
    {
        std::lock_guard<std::mutex> lock(stats_mutex);

        return stats;
    }

    void V4L2CameraInterface::reset_stats()
    {
        std::lock_guard<std::mutex> lock(stats_mutex);
        stats.frames_captured = 0U;
        stats.capture_errors = 0U;
        logging::info("Statistics reset");
    }
}
