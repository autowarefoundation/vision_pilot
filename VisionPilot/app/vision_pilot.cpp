// VisionPilot — preprocess → inference → fusion → display
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <cstdlib>

#include <config/vision_pilot_config.hpp>
#include <common/utils.hpp>
#include <engine/onnx_engine.hpp>
#include <vehicle_interface/vehicle_interface.hpp>
#include <vehicle_interface/can_interface.hpp>
#include <visualization/local_display.hpp>
#include <visualization/webrtc_stream.hpp>
#include <image_preprocessing/image_preprocessor.hpp>
#include <logging/logger.hpp>
#include <logging/rerun.hpp>
#include <models/inference.hpp>
#include <planning/planning.hpp>
#include <visualization/debug_display.hpp>

#include <camera_interface/v4l2_camera_interface.hpp>
#include <camera_interface/file_interface.hpp>
#include <vehicle_interface/file_interface.hpp>

#if ENABLE_ROS2_INTERFACE
#include <rclcpp/rclcpp.hpp>
#include <camera_ros2_interface/camera_ros2_interface.hpp>
#include <vehicle_ros2_interface/vehicle_ros2_interface.hpp>
#endif

#if BUILD_TESTING
#include <visualization/debug_display.hpp>
#endif


namespace ve = visionpilot::engine;
namespace vm = visionpilot::models;

#if ENABLE_ROS2_INTERFACE
int main(int argc, char** argv)
#else
int main()
#endif
{
    try
    {
        Config cfg;
        try { cfg = load_vision_pilot_config(); }
        catch (const std::exception& e)
        {
            logging::error("Config: {}", e.what());
            return 1;
        }

        std::unique_ptr<camera_interface::CameraInterface> camera_interface;
        std::unique_ptr<vehicle_interface::VehicleInterface> vehicle_interface;
        std::unique_ptr<VisualInterface> visual_interface;
#if ENABLE_ROS2_INTERFACE
        rclcpp::init(argc, argv);
        camera_interface = std::make_unique<camera_interface::CameraRos2Interface>( // misra-21-6-1-startup-alloc
            cfg.source.input_camera_topic);
        vehicle_interface = std::make_unique<vehicle_interface::VehicleRos2Interface>( // misra-21-6-1-startup-alloc
            cfg.vehicle_speed_topic,
            cfg.vehicle_steering_topic,
            cfg.vehicle_acceleration_topic);
#else
        if (cfg.source.mode == SourceMode::Video)
        {
            camera_interface = std::make_unique<camera_interface::FileInterface>( // misra-21-6-1-startup-alloc
                cfg.source.input_video,
                cfg.source.video_loop, cfg.source.video_realtime); // misra-7-0-1-make-unique-bool-fwd
            vehicle_interface = std::make_unique<vehicle_interface::FileInterface>( // misra-21-6-1-startup-alloc
                cfg.source.input_vehicle_speed, cfg.source.video_loop); // misra-7-0-1-make-unique-bool-fwd
        }
        else
        {
            camera_interface = std::make_unique<camera_interface::V4L2CameraInterface>( // misra-21-6-1-startup-alloc
                cfg.source.v4l2_device, static_cast<uint32_t>(cfg.source.v4l2_fps));
            vehicle_interface = std::make_unique<::vehicle_interface::CanInterface>( // misra-21-6-1-startup-alloc
                std::string{"vcan0"});
        }
#endif
        if (cfg.webrtc_on)
        {
            visual_interface = std::make_unique<visualization::WebRTCStreamer>(); // misra-21-6-1-startup-alloc
            if (!static_cast<visualization::WebRTCStreamer*>(visual_interface.get())->init(
                static_cast<uint16_t>(cfg.webrtc_port)))
            {
                logging::error("WebRTC init failed on port {}", cfg.webrtc_port);
                return 1;
            }
        }
        else
        {
#if BUILD_TESTING
            if (cfg.debug_on)
            {
                visual_interface = std::make_unique<visualization::DebugDisplay>(
                    cfg.visualization_on); // misra-21-6-1-startup-alloc
            }
            else
#endif
            {
                visual_interface = std::make_unique<visualization::LocalDisplay>( // misra-21-6-1-startup-alloc
                    cfg.visualization_on); // misra-7-0-1-make-unique-bool-fwd
            }
        }

        image_preprocessing::ImagePreprocessor preprocessor;
        ve::OnnxEngine engine(cfg.engine);
        vm::InferencePipeline pipeline(engine, cfg.inference);
        planning::Planner planner(cfg.speed_limit, cfg.L);
        if (cfg.rrd_on) logging::Rerun::init(cfg.rrd_log);

        // ── Initialize camera interface ───────────────────────────────────────────

        if (!camera_interface || !camera_interface->is_device_open())
        {
            logging::error("Cannot open frame source");
            return 1;
        }

        // ── Initialize display ────────────────────────────────────────────────────
        cv::Mat frame;
        cv::Mat warped;
        cv::Mat resized;
        bool h_resized_set = false;
        const cv::Size net_size(static_cast<int>(vm::AutoDrive::NET_W), static_cast<int>(vm::AutoDrive::NET_H));
        cv::Mat H = visionpilot::common::load_matrix("H.yaml", "H"); // misra-21-6-1-startup-alloc
        while (true)
        {
            frame = camera_interface->get_latest_frame();
            if (frame.empty())
            {
                if ((cfg.source.mode == SourceMode::Video) && !cfg.source.video_loop) { break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }

            preprocessor.preprocess(frame, warped, resized, net_size);
            cv::Size frame_size = frame.size();
            // One-time: tell the pipeline how to project AutoSteer/AutoSpeed outputs
            // back to world when those networks run on the plain-resized image.
            if (!h_resized_set)
            {
                pipeline.set_H_resized(H, frame_size);
                h_resized_set = true;
            }

            // ── Default frame no inference ────────────────────────────────────────────
            cv::Mat display_frame = resized;

            if (const auto r = pipeline.process(warped, resized); r.has_value())
            {
                const double ego_v = vehicle_interface->read();
                const double cte = static_cast<double>(r->lateral.cte_m);
                const double epsi = static_cast<double>(r->lateral.yaw_rad);
                const double kappa = static_cast<double>(r->lateral.curvature);

                // has_cipo: tracker-based — true only when filter tracks a target
                // closer than D_MAX. cipo_raw_found alone must not gate the planner.
                static constexpr double D_MAX = 150.0;
                const bool has_cipo = r->cipo.valid && (r->cipo.distance_m < D_MAX);
                const double cipo_v = has_cipo ? r->cipo.velocity_ms : cfg.speed_limit;
                const double cipo_dist = static_cast<double>(r->cipo.distance_m);

                const double raw_cte = r->lateral.path_valid
                                           ? static_cast<double>(r->lateral.raw_cte_m)
                                           : cte;
                const Plan plan = planner.compute_plan(
                    cte, epsi, kappa, ego_v, has_cipo, cipo_v, cipo_dist);

                logging::info(
                    "plan: tyre={:.4} rad  accel={:.3} m/s²  |  cte={:.2}m(raw={:.2}m) cte_dot={:+.2}m/s  "
                    "epsi={:.3} epsi_dot={:+.3}rad/s  kappa={:.4}  |  cipo={}  dist={:.1} m  vel={:+.2} m/s",
                    plan.steering.empty() ? 0.0 : plan.steering[1],
                    plan.acceleration,
                    cte,
                    raw_cte,
                    r->lateral.cte_rate_mps,
                    epsi,
                    r->lateral.yaw_rate_rps,
                    kappa,
                    has_cipo ? "true" : "false",
                    cipo_dist,
                    r->cipo.velocity_ms);

                vehicle_interface->write(plan.steering.empty() ? 0.0 : plan.steering[1], plan.acceleration);

                cv::Mat viz; // output visualization image (empty when viz is off)
                if (cfg.visualization_on)
                {
                    if (!visual_interface->visualize(resized, *r, plan, ego_v, pipeline.H_resized(), cfg.speed_limit))
                    {
                        logging::error("Visualization failed!");
                        return 1;
                    }
                    viz = resized;
                }

                // Submit all required logging params to single logger func
                if (cfg.rrd_on)
                {
                    logging::Rerun::log_frame(r->frame_id, frame, warped, resized,
                                              logging::InferenceResult{*r},
                                              logging::Plan{plan.acceleration, plan.steering, plan.warnings},
                                              ego_v, viz);
                }
            }
        }

        if (cfg.rrd_on)
        {
            logging::Rerun::shutdown(); // flush & close .rrd
        }

        // stop() returns true on a clean shutdown; translate that to a 0 exit code
        // so VisionPilot can be supervised as a batch/oneshot job (a successful run
        // must not exit non-zero).
        return visual_interface->stop() ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    catch (const std::exception& e)
    {
        logging::error("Fatal error: {}", e.what());
        return EXIT_FAILURE;
    }
    catch (...)
    {
        logging::error("Fatal error: unknown exception occurred!");
        return EXIT_FAILURE;
    }
}
