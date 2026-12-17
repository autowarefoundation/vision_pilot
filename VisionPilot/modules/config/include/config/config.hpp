#ifndef VISIONPILOT_CONFIG_CONFIG_HPP
#define VISIONPILOT_CONFIG_CONFIG_HPP

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace visionpilot::config
{
    enum class SourceMode : std::int32_t
    {
        Ros2 = 0,
        V4l2 = 1,
        Video = 2
    };

    // Configuration loaded once at start-up from key=value files.
    // Owns file loading and the global values. Every module reads its own keys through
    // the typed getters, in its <module>::Config::load(const visionpilot::config::Config&).
    // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
    class Config
    {
    public:
        // Loads file_name (default vision_pilot.conf), then vision_pilot_ros2.conf (ROS 2 builds),
        // then vision_pilot_test.conf (source.mode = video); later files override earlier ones.
        // Throws std::runtime_error on a missing file or invalid content.
        static Config load(const std::string& file_name = "vision_pilot.conf"); // misra-21-6-1-startup-alloc

        // Parses key=value text without overlays. Intended for unit tests.
        static Config from_string(const std::string& text);

        SourceMode source_mode() const;

        bool has(const std::string& key) const;

        // Optional values: return def when the key is missing or its value is empty.
        std::string get_string(const std::string& key, const std::string& def) const;
        std::int32_t get_int32(const std::string& key, std::int32_t def) const;
        double get_double(const std::string& key, double def) const;
        bool get_bool(const std::string& key, bool def) const;
        std::string get_path(const std::string& key, const std::string& def) const; // expands ~

        // Required values: throw std::runtime_error when the key is missing or its value is empty.
        std::string get_string(const std::string& key) const;
        double get_double(const std::string& key) const;

        // Keys present in the loaded files that no getter has read (likely typos).
        std::vector<std::string> unused_keys() const;

    private:
        Config() = default;
        void merge_file(const std::string& filename);
        const std::string* find(const std::string& key) const;

        std::map<std::string, std::string> values_;
        mutable std::set<std::string> read_keys_;
        SourceMode source_mode_ = SourceMode::Video;
    };
} // namespace visionpilot::config

#endif // VISIONPILOT_CONFIG_CONFIG_HPP
