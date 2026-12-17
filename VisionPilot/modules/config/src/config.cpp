#include <config/config.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>

namespace visionpilot::config
{
    // MISRA Rule 21.6.1: start-up only; configuration is loaded and read before the processing loop.
    // codeql::misra_deviation_begin(misra-21-6-1-startup-alloc)
    namespace
    {
        std::string trim(const std::string& s)
        {
            const auto a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) // misra-0-0-2-runtime-input
            {
                return "";
            }
            // MISRA Rule 8.20.1: s[a] is not whitespace, so a <= find_last_not_of() < s.size() (ISO C++ [string.find]).
            return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1); // misra-8-20-1-documented-bound
        }

        std::string expand_home(std::string p)
        {
            if (!p.empty() && std::char_traits<char>::eq(p[0], '~')) // misra-0-0-2-runtime-input
            {
                const char* home = std::getenv("HOME");
                if (home == nullptr)
                {
                    throw std::runtime_error("HOME not set, cannot expand ~");
                }
                if ((p.size() == 1U) || std::char_traits<char>::eq(p[1], '/'))
                {
                    static_cast<void>(p.replace(0UL, 1UL, home));
                }
                else
                {
                    throw std::runtime_error("Only ~ and ~/path are supported");
                }
            }
            return p;
        }

        std::string find_config_file(const std::string& filename)
        {
            const std::string local = "config/" + filename; // misra-0-1-1-observed-object
            const std::string system = "/usr/share/visionpilot/config/" + filename; // misra-0-1-1-observed-object

            if (std::filesystem::exists(local)) // misra-0-0-2-runtime-io-state
            {
                return local;
            }
            if (std::filesystem::exists(system)) // misra-0-0-2-runtime-io-state
            {
                return system;
            }
            throw std::runtime_error("Config file not found: " + filename);
        }

        // Parses key=value lines into values; later keys override earlier ones.
        void parse_stream(std::istream& in, const std::string& origin, std::map<std::string, std::string>& values)
        {
            std::string line;
            std::uint64_t ln = 0U; // misra-0-1-1-observed-object
            while (std::getline(in, line)) // misra-0-0-2-runtime-io-state
            {
                ++ln; // misra-0-1-1-observed-write misra-8-20-1-event-counter
                line = trim(line);
                if (line.empty() || std::char_traits<char>::eq(line[0], '#'))
                {
                    continue;
                }
                const auto eq = line.find('=');
                if (eq == std::string::npos)
                {
                    throw std::runtime_error(origin + ":" + std::to_string(ln) + ": expected key=value");
                }
                std::string key = trim(line.substr(0, eq)); // misra-0-1-1-observed-object
                if (key.empty())
                {
                    throw std::runtime_error(origin + ":" + std::to_string(ln) + ": empty key");
                }
                // MISRA Rule 8.20.1: eq < line.size() because find() != npos (guard above, ISO C++ [string.find]).
                values[key] = trim(line.substr(eq + 1)); // misra-8-20-1-documented-bound
            }
        }

        std::int32_t parse_int32(const std::string& s, const std::string& key)
        {
            try
            {
                return std::stoi(s);
            }
            catch (...)
            {
                throw std::runtime_error("Invalid int for " + key + ": " + s);
            }
        }

        double parse_double(const std::string& s, const std::string& key)
        {
            try
            {
                return std::stod(s);
            }
            catch (...)
            {
                throw std::runtime_error("Invalid number for " + key + ": " + s);
            }
        }

        bool parse_bool(const std::string& s, const std::string& key)
        {
            if (s == "1" || s == "true" || s == "True" || s == "yes" || s == "on")
            {
                return true;
            }
            if (s == "0" || s == "false" || s == "False" || s == "no" || s == "off")
            {
                return false;
            }
            throw std::runtime_error("Invalid bool for " + key + ": " + s);
        }

        SourceMode parse_source_mode(const std::string& value)
        {
            if (value == "0" || value == "ros2")
            {
                return SourceMode::Ros2;
            }
            if (value == "1" || value == "v4l2")
            {
                return SourceMode::V4l2;
            }
            if (value == "2" || value == "video")
            {
                return SourceMode::Video;
            }
            throw std::runtime_error("Invalid source.mode: '" + value + "'. Use video|ros2|v4l2 (or 0/1/2)");
        }
    } // namespace

    Config Config::load(const std::string& file_name)
    {
        Config cfg; // misra-0-1-1-observed-object
        cfg.merge_file(file_name);
        cfg.source_mode_ = parse_source_mode(cfg.get_string("source.mode", "video")); // misra-0-1-1-observed-write
#ifdef ENABLE_ROS2_INTERFACE
        cfg.merge_file("vision_pilot_ros2.conf");
#endif
        if (cfg.source_mode_ == SourceMode::Video) // misra-0-0-2-runtime-input
        {
            cfg.merge_file("vision_pilot_test.conf");
        }
        return cfg;
    }

    Config Config::from_string(const std::string& text)
    {
        Config cfg; // misra-0-1-1-observed-object
        std::istringstream in(text);
        parse_stream(in, "<string>", cfg.values_);
        cfg.source_mode_ = parse_source_mode(cfg.get_string("source.mode", "video")); // misra-0-1-1-observed-write
        return cfg;
    }

    SourceMode Config::source_mode() const
    {
        return source_mode_;
    }

    bool Config::has(const std::string& key) const
    {
        const auto it = values_.find(key); // misra-0-1-1-observed-object
        return (it != values_.end()) && !it->second.empty();
    }

    std::string Config::get_string(const std::string& key, const std::string& def) const
    {
        const std::string* const value = find(key); // misra-0-1-1-observed-object
        return (value == nullptr) ? def : *value;
    }

    std::int32_t Config::get_int32(const std::string& key, std::int32_t def) const
    {
        const std::string* const value = find(key); // misra-0-1-1-observed-object
        return (value == nullptr) ? def : parse_int32(*value, key);
    }

    double Config::get_double(const std::string& key, double def) const
    {
        const std::string* const value = find(key); // misra-0-1-1-observed-object
        return (value == nullptr) ? def : parse_double(*value, key);
    }

    bool Config::get_bool(const std::string& key, bool def) const
    {
        const std::string* const value = find(key); // misra-0-1-1-observed-object
        return (value == nullptr) ? def : parse_bool(*value, key);
    }

    std::string Config::get_path(const std::string& key, const std::string& def) const
    {
        return expand_home(get_string(key, def));
    }

    std::string Config::get_string(const std::string& key) const
    {
        const std::string* const value = find(key); // misra-0-1-1-observed-object
        if (value == nullptr) // misra-0-0-2-runtime-input
        {
            throw std::runtime_error("Missing required config key: " + key);
        }
        return *value;
    }

    double Config::get_double(const std::string& key) const
    {
        return parse_double(get_string(key), key);
    }

    std::vector<std::string> Config::unused_keys() const
    {
        std::vector<std::string> unused; // misra-0-1-1-observed-object
        for (const auto& entry : values_) // misra-0-0-2-runtime-input
        {
            if (read_keys_.find(entry.first) == read_keys_.end())
            {
                unused.push_back(entry.first);
            }
        }
        return unused;
    }

    void Config::merge_file(const std::string& filename)
    {
        const std::string path = find_config_file(filename); // misra-0-1-1-observed-object
        std::ifstream f(path);
        if (!f)
        {
            throw std::runtime_error("Cannot open config: " + path);
        }
        parse_stream(f, path, values_);
    }

    const std::string* Config::find(const std::string& key) const
    {
        static_cast<void>(read_keys_.insert(key));
        const auto it = values_.find(key); // misra-0-1-1-observed-object
        if ((it == values_.end()) || it->second.empty())
        {
            return nullptr;
        }
        return &it->second;
    }
    // codeql::misra_deviation_end(misra-21-6-1-startup-alloc)
} // namespace visionpilot::config
