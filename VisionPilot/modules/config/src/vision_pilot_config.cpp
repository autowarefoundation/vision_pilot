#include <config/vision_pilot_config.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace
{
    std::string trim(const std::string& s)
    {
        const auto a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return ""; // misra-0-0-2-runtime-input
        // MISRA Rule 8.20.1: s[a] is not whitespace, so a <= find_last_not_of() < s.size() (ISO C++ [string.find]).
        return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1); // misra-8-20-1-documented-bound
    }

    std::string expand_home(std::string p)
    {
        if (!p.empty() && std::char_traits<char>::eq(p[0], '~')) // misra-0-0-2-runtime-input
        {
            const char* home = std::getenv("HOME");
            if (home == nullptr) throw std::runtime_error("HOME not set, cannot expand ~");
            if ((p.size() == 1U) || std::char_traits<char>::eq(p[1], '/')) static_cast<void>(p.replace(0UL, 1UL, home));
            else throw std::runtime_error("Only ~ and ~/path are supported");
        }
        return p;
    }

    std::map<std::string, std::string> parse_conf(const std::string& path)
    {
        std::ifstream f(path); // misra-21-6-1-startup-alloc
        if (!f) throw std::runtime_error("Cannot open config: " + path);

        std::map<std::string, std::string> kv; // misra-0-1-1-observed-object misra-21-6-1-startup-alloc
        std::string line; // misra-21-6-1-startup-alloc
        std::uint64_t ln = 0U; // misra-0-1-1-observed-object
        while (std::getline(f, line)) // misra-0-0-2-runtime-io-state
        {
            ++ln; // misra-0-1-1-observed-write misra-8-20-1-event-counter
            line = trim(line);
            if (line.empty() || std::char_traits<char>::eq(line[0], '#')) continue;
            const auto eq = line.find('=');
            if (eq == std::string::npos)
                throw std::runtime_error(path + ":" + std::to_string(ln) + ": expected key=value");
            std::string key = trim(line.substr(0, eq)); // misra-0-1-1-observed-object
            if (key.empty())
                throw std::runtime_error(path + ":" + std::to_string(ln) + ": empty key");
            // MISRA Rule 8.20.1: eq < line.size() because find() != npos (guard above, ISO C++ [string.find]).
            kv[key] = trim(line.substr(eq + 1)); // misra-8-20-1-documented-bound
        }
        return kv;
    }

    std::string optional(const std::map<std::string, std::string>& kv,
                         const std::string& k, const std::string& def)
    {
        const auto it = kv.find(k); // misra-0-1-1-observed-object
        return (it == kv.end() || it->second.empty()) ? def : it->second;
    }

    std::int32_t parse_int(const std::string& s, const std::string& k)
    {
        try { return std::stoi(s); }
        catch (...) { throw std::runtime_error("Invalid int for " + k + ": " + s); }
    }

    double parse_double(const std::string& s, const std::string& k)
    {
        try { return std::stod(s); }
        catch (...) { throw std::runtime_error("Invalid number for " + k + ": " + s); }
    }

    bool parse_bool(const std::string& s, const std::string& k)
    {
        if (s == "1" || s == "true" || s == "True" || s == "yes" || s == "on") return true;
        if (s == "0" || s == "false" || s == "False" || s == "no" || s == "off") return false;
        throw std::runtime_error("Invalid bool for " + k + ": " + s);
    }

    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    bool file_ok(const std::string& p) { return !p.empty() && std::filesystem::is_regular_file(p); }
} // namespace

SourceMode parse_source_mode(const std::string& value) // misra-6-0-3-legacy-global-api
{
    if (value == "0" || value == "ros2") return SourceMode::Ros2;
    if (value == "1" || value == "v4l2") return SourceMode::V4l2;
    if (value == "2" || value == "video") return SourceMode::Video;
    throw std::runtime_error("Invalid source.mode: '" + value + "'. Use video|ros2|v4l2 (or 0/1/2)");
}

std::string source_label(const SourceConfig& source) // misra-6-0-3-legacy-global-api
{
    switch (source.mode)
    {
    case SourceMode::Video: return "video";
    case SourceMode::V4l2: return source.v4l2_device;
    case SourceMode::Ros2: return source.input_camera_topic;
    }
    return {};
}

Config load_vision_pilot_config() // misra-6-0-3-legacy-global-api
{
    // MISRA Rule 21.6.1: start-up only; called once from main() before the processing loop (deviation below).
    // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
    // MISRA Rule 0.1.1: every member of cfg written below is observed by "return cfg" (deviation below).
    // codeql::misra_deviation_begin(misra-0-1-1-observed-write)

    // Load default config
    auto kv = parse_conf(find_config("vision_pilot.conf")); // misra-0-1-1-observed-object
    Config cfg; // misra-0-1-1-observed-object

    cfg.engine.provider = optional(kv, "engine.provider", "cpu");
    cfg.engine.precision = optional(kv, "model.precision", "fp32");
    cfg.engine.device_id = parse_int(optional(kv, "engine.device_id", "0"), "engine.device_id");
    cfg.engine.cache_dir = expand_home(optional(kv, "engine.cache_dir", "/tmp/visionpilot_trt_cache"));
    cfg.engine.workspace_gb = parse_double(optional(kv, "engine.workspace_gb", "1.0"), "engine.workspace_gb");

    cfg.inference.precision = optional(kv, "model.precision", "fp32");
    cfg.inference.fusion_debug = parse_bool(optional(kv, "fusion.debug", "false"), "fusion.debug");
    cfg.inference.cte_bias_m = static_cast<float>(
        parse_double(optional(kv, "fusion.cte_bias_m", "0.0"), "fusion.cte_bias_m"));

    cfg.source.mode = parse_source_mode(optional(kv, "source.mode", "video"));

    cfg.source.v4l2_device = optional(kv, "source.v4l2_device", "/dev/video0");
    cfg.source.v4l2_fps = parse_int(optional(kv, "source.v4l2_fps", "10"), "source.v4l2_fps");
    // cfg.pipeline.initial_inference_check = parse_bool(
    //     optional(kv, "pipeline.initial_inference_check", "true"),
    //     "pipeline.initial_inference_check");

    cfg.fusion_debug = parse_bool(optional(kv, "fusion.debug", "false"), "fusion.debug");

    cfg.speed_limit = parse_double(optional(kv, "speed_limit", ""), "speed_limit");
    cfg.L = parse_double(optional(kv, "L", ""), "L");

    cfg.visualization_on = parse_bool(optional(kv, "visualization_on", "false"), "visualization_on");
    cfg.debug_on = parse_bool(optional(kv, "debug_on", "false"), "debug_on");
    cfg.webrtc_on = parse_bool(optional(kv, "webrtc_on", "false"), "webrtc_on");
    cfg.webrtc_port = parse_int(optional(kv, "webrtc_port", "8080"), "webrtc_port");

    cfg.rrd_on = parse_bool(optional(kv, "rrd_on", "false"), "rrd_on");
    cfg.rrd_log = optional(kv, "rrd_log", "visionpilot.rrd");

    {
        const std::string raw = optional(kv, "debug.wheel_dir", ""); // misra-0-1-1-observed-object
        cfg.wheel_dir = raw.empty() ? "" : expand_home(raw);
    }

    // Load ROS2 config config
#ifdef ENABLE_ROS2_INTERFACE
    kv = parse_conf(find_config("vision_pilot_ros2.conf"));
    cfg.source.input_camera_topic = optional(kv, "source.input_camera_topic", "/camera/image");
    cfg.vehicle_speed_topic = optional(kv, "vehicle_speed_topic", "/vehicle/speed");
    cfg.vehicle_steering_topic = optional(kv, "vehicle_steering_topic", "/vehicle/steering_cmd");
    cfg.vehicle_acceleration_topic = optional(kv, "vehicle_acceleration_topic", "/vehicle/throttle_cmd");
#endif

    // Load test configuration
    if (cfg.source.mode == SourceMode::Video) // misra-0-0-2-runtime-input
    {
        kv = parse_conf(find_config("vision_pilot_test.conf"));

        // Load input video config
        cfg.source.input_video = optional(kv, "source.input_video", "");
        if (cfg.source.input_video.empty())
            throw std::runtime_error("source.mode=video requires source.input_video");
        if (!file_ok(cfg.source.input_video))
            throw std::runtime_error("source.video_path not found: " + cfg.source.input_video);
        // Load input vehicle speed config
        cfg.source.input_vehicle_speed = optional(kv, "source.input_vehicle_speed", "");
        if (cfg.source.input_vehicle_speed.empty())
            throw std::runtime_error("source.mode=video requires source.input_vehicle_speed");
        if (!file_ok(cfg.source.input_vehicle_speed))
            throw std::runtime_error("source.video_path not found: " + cfg.source.input_vehicle_speed);
        // Load dataset config
        cfg.source.dataset = optional(kv, "source.dataset", "");
        if (cfg.source.dataset.empty())
            throw std::runtime_error("source.mode=video requires source.dataset");

        cfg.source.video_realtime = parse_bool(optional(kv, "source.video_realtime", "true"), "source.video_realtime");
        cfg.source.video_loop = parse_bool(optional(kv, "source.video_loop", "false"), "source.video_loop");
    }

    // codeql::misra_deviation_end(misra-0-1-1-observed-write)
    // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
    return cfg;
}

// codeql::misra_deviation_next_line(misra-6-0-3-legacy-global-api)
std::string resolve_vision_pilot_config_path(std::int32_t argc, const char* const* argv)
{
    // MISRA Rule 21.6.1: start-up only; command-line and environment parsing (deviation below).
    // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
    // argc is a 32-bit value, so argc - 1 cannot overflow in 64 bits.
    const std::int64_t last_index = static_cast<std::int64_t>(argc) - 1;
    for (std::int64_t i = 1; i < last_index; ++i)
    {
        const std::string a = argv[i]; // misra-0-1-1-observed-object
        // MISRA Rule 4.1.3: 1 <= i < last_index <= INT32_MAX - 1 (loop condition), so i + 1 <= INT32_MAX.
        // codeql::misra_deviation_next_line(misra-4-1-3-safe-range)
        if (a == "--config" || a == "-c") return argv[i + 1]; // misra-0-0-2-runtime-input
        const std::string pfx = "--config="; // misra-0-1-1-observed-object
        if (a.rfind(pfx, 0) == 0) return a.substr(pfx.size());
    }
    // codeql::misra_deviation_next_line(misra-0-0-2-runtime-input)
    if (const char* e = std::getenv("VISIONPILOT_CONFIG"); (e != nullptr) && file_ok(e)) return e;
    for (const char* c : {"config/vision_pilot.conf", "vision_pilot.conf"})
    {
        if (file_ok(c)) return c; // misra-0-0-2-runtime-input
    }
    // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
    return {};
}
