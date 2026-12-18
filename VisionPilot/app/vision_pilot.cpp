// VisionPilot — preprocess → inference → fusion → display
#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <cstdlib>

#include <config/config.hpp>
#include <common/utils.hpp>
#include <engine/onnx_engine.hpp>
#include <vehicle_interface/config.hpp>
#include <vehicle_interface/vehicle_interface.hpp>
#include <vehicle_interface/can_interface.hpp>
#include <visualization/config.hpp>
#include <visualization/local_display.hpp>
#include <visualization/webrtc_stream.hpp>
#include <image_preprocessing/image_preprocessor.hpp>
#include <logging/config.hpp>
#include <logging/logger.hpp>
#include <logging/rerun.hpp>
#include <models/inference.hpp>
#include <planning/config.hpp>
#include <planning/planning.hpp>
#include <visualization/debug_display.hpp>

#include <camera_interface/config.hpp>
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
namespace vf = visionpilot::fusion;
namespace vc = visionpilot::config;

#if ENABLE_ROS2_INTERFACE
int main(int argc, char** argv)
#else
int main()
#endif
{
    try
    {
        // Load all settings first, before any device or ONNX session is created.
        const vc::Config cfg = vc::Config::load();
        const vc::SourceMode source_mode = cfg.source_mode();
        const ve::Config engine_cfg = ve::Config::init(cfg);
        const vm::Config models_cfg = vm::Config::init(cfg);
        const vf::Config fusion_cfg = vf::Config::init(cfg);
        const planning::Config planning_cfg = planning::Config::init(cfg);
        const camera_interface::Config camera_cfg = camera_interface::Config::init(cfg);
        const vehicle_interface::Config vehicle_cfg = vehicle_interface::Config::init(cfg);
        const visualization::Config visualization_cfg = visualization::Config::init(cfg);
        const logging::Config logging_cfg = logging::Config::init(cfg);
        for (const std::string& key : cfg.unused_keys())
        {
            logging::warn("Config: unused key '{}' (check spelling)", key);
        }

        std::unique_ptr<camera_interface::CameraInterface> camera_interface;
        std::unique_ptr<vehicle_interface::VehicleInterface> vehicle_interface;
        std::unique_ptr<VisualInterface> visual_interface;
#if ENABLE_ROS2_INTERFACE
        rclcpp::init(argc, argv);
        camera_interface = std::make_unique<camera_interface::CameraRos2Interface>( // misra-21-6-1-startup-alloc
            camera_cfg.input_camera_topic);
        vehicle_interface = std::make_unique<vehicle_interface::VehicleRos2Interface>( // misra-21-6-1-startup-alloc
            vehicle_cfg.speed_topic,
            vehicle_cfg.steering_topic,
            vehicle_cfg.acceleration_topic);
#else
        if (source_mode == vc::SourceMode::Video)
        {
            camera_interface = std::make_unique<camera_interface::FileInterface>( // misra-21-6-1-startup-alloc
                camera_cfg.input_video,
                camera_cfg.video_loop, camera_cfg.video_realtime); // misra-7-0-1-make-unique-bool-fwd
            vehicle_interface = std::make_unique<vehicle_interface::FileInterface>( // misra-21-6-1-startup-alloc
                vehicle_cfg.input_vehicle_speed, vehicle_cfg.video_loop); // misra-7-0-1-make-unique-bool-fwd
        }
        else
        {
            camera_interface = std::make_unique<camera_interface::V4L2CameraInterface>( // misra-21-6-1-startup-alloc
                camera_cfg.v4l2_device, static_cast<uint32_t>(camera_cfg.v4l2_fps));
            vehicle_interface = std::make_unique<::vehicle_interface::CanInterface>( // misra-21-6-1-startup-alloc
                vehicle_cfg.can_interface);
        }
#endif
        if (visualization_cfg.webrtc_on)
        {
            visual_interface = std::make_unique<visualization::WebRTCStreamer>(); // misra-21-6-1-startup-alloc
            if (!static_cast<visualization::WebRTCStreamer*>(visual_interface.get())->init(
                static_cast<uint16_t>(visualization_cfg.webrtc_port)))
            {
                logging::error("WebRTC init failed on port {}", visualization_cfg.webrtc_port);
                return 1;
            }
        }
        else
        {
#if BUILD_TESTING
            if (visualization_cfg.debug_on)
            {
                visual_interface = std::make_unique<visualization::DebugDisplay>(
                    visualization_cfg.visualization_on); // misra-21-6-1-startup-alloc
            }
            else
#endif
            {
                visual_interface = std::make_unique<visualization::LocalDisplay>( // misra-21-6-1-startup-alloc
                    visualization_cfg.visualization_on); // misra-7-0-1-make-unique-bool-fwd
            }
        }

        image_preprocessing::ImagePreprocessor preprocessor;
        ve::OnnxEngine engine(engine_cfg);
        vm::InferencePipeline pipeline(engine, models_cfg, fusion_cfg);
        planning::Planner planner(planning_cfg.speed_limit, planning_cfg.L);
        if (logging_cfg.rrd_on) logging::Rerun::init(logging_cfg.rrd_log);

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
                if ((source_mode == vc::SourceMode::Video) && !camera_cfg.video_loop) { break; }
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
                const double cipo_v = has_cipo ? r->cipo.velocity_ms : planning_cfg.speed_limit;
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
                if (visualization_cfg.visualization_on)
                {
                    if (!visual_interface->visualize(resized, *r, plan, ego_v, pipeline.H_resized(), planning_cfg.speed_limit))
                    {
                        logging::error("Visualization failed!");
                        return 1;
                    }
                    viz = resized;
                }

                // Submit all required logging params to single logger func
                if (logging_cfg.rrd_on)
                {
                    logging::Rerun::log_frame(r->frame_id, frame, warped, resized,
                                              logging::InferenceResult{*r},
                                              logging::Plan{plan.acceleration, plan.steering, plan.warnings},
                                              ego_v, viz);
                }
            }
        }

        if (logging_cfg.rrd_on)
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
