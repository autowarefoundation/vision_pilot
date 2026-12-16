#ifndef VISIONPILOT_VISION_PILOT_CONFIG_HPP
#define VISIONPILOT_VISION_PILOT_CONFIG_HPP

#include <cstdint>
#include <string>
#include <engine/onnx_engine.hpp>
#include <models/inference.hpp>

namespace vpe = visionpilot::engine;
namespace vpm = visionpilot::models;

enum class SourceMode : std::int32_t { Ros2 = 0, V4l2 = 1, Video = 2 }; // misra-6-0-3-legacy-global-api

struct SourceConfig // misra-6-0-3-legacy-global-api misra-21-6-1-startup-alloc
{
    SourceMode  mode         = SourceMode::Video;
    std::string input_video;
    std::string input_vehicle_speed;
    std::string dataset;
    bool        video_realtime = true;
    bool        video_loop     = false;
    std::string input_camera_topic   = "/camera/image"; // misra-21-6-1-startup-alloc
    std::string v4l2_device  = "/dev/video0"; // misra-21-6-1-startup-alloc
    std::int32_t v4l2_fps    = 10;
};

struct Config // misra-6-0-3-legacy-global-api misra-21-6-1-startup-alloc
{
    vpe::Config engine;
    vpm::Config inference;
    SourceConfig      source;
    // PipelineConfig    pipeline;
    // Print per-frame fusion debug logs
    bool              fusion_debug   = false;
    // Directory with wheel_white.png / wheel_green.png for steering HUD
    std::string       wheel_dir;

    std::string vehicle_speed_topic;
    std::string vehicle_steering_topic;
    std::string vehicle_acceleration_topic;

    double speed_limit;
    double L;

    bool visualization_on = false;
    bool debug_on = false;
    bool webrtc_on = false;
    std::int32_t webrtc_port;

    // Rerun logging: when enabled, per-frame data is streamed directly to an
    // .rrd recording ready to open in Rerun viewer.
    bool        rrd_on  = false;
    std::string rrd_log = "visionpilot.rrd"; // misra-21-6-1-startup-alloc
};

inline std::string find_config(const std::string& filename) // misra-6-0-3-legacy-global-api
{
    const std::string local  = "config/" + filename; // misra-0-1-1-observed-object
    const std::string system = "/usr/share/visionpilot/config/" + filename; // misra-0-1-1-observed-object

    if (std::filesystem::exists(local))  return local; // misra-0-0-2-runtime-io-state misra-21-6-1-startup-alloc
    if (std::filesystem::exists(system)) return system; // misra-0-0-2-runtime-io-state misra-21-6-1-startup-alloc

    throw std::runtime_error("Config file not found: " + filename);
}

// Load from key=value .conf file. Expands ~ to $HOME.
// Throws std::runtime_error on missing or invalid config.
Config load_vision_pilot_config(); // misra-6-0-3-legacy-global-api

// Resolve config path from --config <path>, VISIONPILOT_CONFIG env var,
// or default candidates. Returns empty string if nothing found.
// codeql::misra_deviation_next_line(misra-6-0-3-legacy-global-api)
std::string resolve_vision_pilot_config_path(std::int32_t argc, const char* const* argv);

SourceMode parse_source_mode(const std::string& value); // misra-6-0-3-legacy-global-api

// Short label for debug overlay (video / device path / ROS topic).
std::string source_label(const SourceConfig& source); // misra-6-0-3-legacy-global-api

#endif  // VISIONPILOT_VISION_PILOT_CONFIG_HPP
