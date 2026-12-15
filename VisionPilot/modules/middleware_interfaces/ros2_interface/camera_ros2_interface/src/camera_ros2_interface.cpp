#include <camera_ros2_interface/camera_ros2_interface.hpp>
#include <logging/logger.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <thread>

namespace camera_interface
{
    CameraRos2Interface::CameraRos2Interface(
        const std::string& topic_name,
        const std::string& node_name
    ) : CameraInterface(), topic_name(topic_name) // misra-21-6-1-startup-alloc
    { // misra-21-6-1-bounded-worker
        // Init ROS2 once
        if (!rclcpp::ok())
        {
            const std::array<const char*, 2U> argv{"ros2_image_subscriber", nullptr};
            rclcpp::init(1, argv.data());
        }

        // Create internal node
        node = std::make_shared<rclcpp::Node>(node_name); // misra-21-6-1-startup-alloc

        logging::info("[CameraRos2Interface] Initializing ROS2 Image Subscriber");
        logging::info("[CameraRos2Interface]   Topic: {}", topic_name);
        logging::info("[CameraRos2Interface]   QoS History Depth: {}", static_cast<std::uint32_t>(qos_history_depth));

        // Create subscription to the image topic
        // Using rclcpp::QoS profile for best effort delivery (suitable for camera streams)
        // Reference:
        //      - https://docs.ros.org/en/iron/Concepts/Intermediate/About-Quality-of-Service-Settings.html
        //      - https://docs.ros2.org/foxy/api/rclcpp/classrclcpp_1_1QoS.html

        auto qos_profile = rclcpp::QoS(rclcpp::KeepLast(qos_history_depth))
                           .reliable()
                           .durability_volatile();

        image_subscription = node->create_subscription<sensor_msgs::msg::Image>(
            topic_name,
            qos_profile,
            [this](const sensor_msgs::msg::Image::SharedPtr msg)
            {
                this->image_callback(msg);
            }
        );

        logging::info("[CameraRos2Interface] ROS2 Image Subscriber initialized successfully");

        // Start background spin thread
        spin_thread = std::thread([this]() // misra-21-6-1-bounded-worker
        {
            rclcpp::spin(this->node);
        });
    };


    void CameraRos2Interface::image_callback(
        const sensor_msgs::msg::Image::SharedPtr msg
    )
    {
        // Check incoming msg
        if (!msg)
        {
            logging::warn("[CameraRos2Interface] Received null image message");
            return;
        };
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            stats.frames_received++; // misra-8-20-1-event-counter
        };

        // Convert ROS2 msg => OpenCV img
        cv::Mat cv_image = convert_ros2_image_to_opencv(msg);

        if (cv_image.empty())
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            stats.conversion_errors++; // misra-8-20-1-event-counter
            logging::warn("[CameraRos2Interface] Failed to convert ROS2 image to OpenCV (encoding: {})",
                          msg->encoding);
            return;
        };

        // Store frame in single latest-frame slot with thread safety
        {
            std::lock_guard<std::mutex> lock(frame_mutex);

            // Single-slot buffering: replacing an unread frame counts as dropped.
            if (has_latest_frame)
            {
                std::lock_guard<std::mutex> stats_lock(stats_mutex);
                stats.frames_dropped++; // misra-8-20-1-event-counter
            }

            is_stream_started = true;
            latest_frame = std::move(cv_image); // Clone to ensure independent memory
            has_latest_frame = true;
        }
    };


    cv::Mat CameraRos2Interface::convert_ros2_image_to_opencv(
        const sensor_msgs::msg::Image::SharedPtr& msg
    )
    {
        cv::Mat frame;

        try
        {
            // Use cv_bridge to convert ROS2 image message to OpenCV Mat
            // Ref: https://docs.ros.org/en/diamondback/api/cv_bridge/html/c++/namespacecv__bridge.html
            // For desired output encoding:
            //      - "bgr8"  : commonly used for color images
            //      - "mono8" : for grayscale
            // cycle-alloc bound: std::string of the 4-char literal "bgr8"
            cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8); // misra-21-6-1-cycle-alloc misra-7-11-2-ros-string-constant
            frame = std::move(cv_ptr->image);
        }
        catch (const std::exception& e)
        {
            logging::error("[CameraRos2Interface] Unexpected exception during image conversion: {}",
                           e.what());
        }

        return frame;
    };

    cv::Mat CameraRos2Interface::get_latest_frame()
    {
        std::lock_guard<std::mutex> lock(frame_mutex);
        cv::Mat frame;

        // Check if no frame is currently available
        if (has_latest_frame) // misra-0-0-2-runtime-member-state
        {
            // Fetch and consume latest frame
            frame = frame = std::move(latest_frame);
            has_latest_frame = false;
        }

        // Frame is valid
        return frame;
    };


    // Frame access helpers

    bool CameraRos2Interface::has_frames() const
    {
        std::lock_guard<std::mutex> lock(frame_mutex);
        return has_latest_frame;
    };

    bool CameraRos2Interface::is_stream_active() const
    {
        std::lock_guard<std::mutex> lock(frame_mutex);
        return is_stream_started;
    };

    void CameraRos2Interface::clear_frame_buffer()
    {
        std::lock_guard<std::mutex> lock(frame_mutex);

        latest_frame.release();
        has_latest_frame = false;

        logging::info("[CameraRos2Interface] Frame buffer cleared");
    };

    CameraStats CameraRos2Interface::get_camera_stats() const
    {
        std::lock_guard<std::mutex> lock(stats_mutex);

        return stats;
    }

    void CameraRos2Interface::reset_stats()
    {
        std::lock_guard<std::mutex> lock(stats_mutex);
        stats.frames_received = 0;
        stats.frames_dropped = 0;
        stats.conversion_errors = 0;
        logging::info("[CameraRos2Interface] Statistics reset");
    };


    CameraRos2Interface::~CameraRos2Interface()
    {
        // Request node to shutdown
        if (!rclcpp::shutdown())
        {
            logging::warn("[CameraRos2Interface] ROS2 context was already shut down");
        }

        // Wait for spin thread to finish
        if (spin_thread.joinable()) // misra-0-0-2-runtime-member-state
        {
            spin_thread.join();
        }
    }
} // namespace v4l2_interface
