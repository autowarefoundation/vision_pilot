#include <config/config.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc = visionpilot::config;

namespace
{
    std::int32_t failures = 0;

    void check(bool ok, const char* what)
    {
        if (!ok)
        {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    }

    bool throws(void (*fn)())
    {
        try
        {
            fn();
        }
        catch (const std::runtime_error&)
        {
            return true;
        }
        return false;
    }
} // namespace

int main()
{
    const vc::Config cfg = vc::Config::from_string(
        "# comment\n"
        "source.mode       = v4l2\n"
        "engine.provider   = cuda\n"
        "engine.device_id  = 1\n"
        "engine.cache_dir  = /tmp/cache\n"
        "visualization_on  = true\n"
        "speed_limit       = 33.3\n"
        "empty.value       =\n"
        "unused.key        = 42\n");

    check(cfg.source_mode() == vc::SourceMode::V4l2, "source.mode parsed");
    check(cfg.get_string("engine.provider", "cpu") == "cuda", "string value");
    check(cfg.get_int32("engine.device_id", 0) == 1, "int32 value");
    check(cfg.get_path("engine.cache_dir", "") == "/tmp/cache", "path value");
    check(cfg.get_bool("visualization_on", false), "bool value");
    check(cfg.get_double("speed_limit") > 33.0, "required double value");
    check(cfg.get_string("empty.value", "def") == "def", "empty value uses default");
    check(cfg.get_int32("missing.key", 7) == 7, "missing key uses default");
    check(!cfg.has("missing.key"), "has() on missing key");

    const std::vector<std::string> unused = cfg.unused_keys();
    check((unused.size() == 1U) && (unused[0] == "unused.key"), "unused key reported");

    check(throws([] { static_cast<void>(vc::Config::from_string("no_equals_sign\n")); }), "invalid line throws");
    check(throws([] { static_cast<void>(vc::Config::from_string("= value\n")); }), "empty key throws");
    check(throws([] { static_cast<void>(vc::Config::from_string("source.mode = tape\n")); }), "invalid mode throws");
    check(throws([] { static_cast<void>(vc::Config::from_string("a = x\n").get_int32("a", 0)); }), "invalid int throws");
    check(throws([] { static_cast<void>(vc::Config::from_string("a = maybe\n").get_bool("a", false)); }), "invalid bool throws");
    check(throws([] { static_cast<void>(vc::Config::from_string("").get_string("speed_limit")); }), "missing required throws");

    if (failures == 0)
    {
        std::printf("test_config: all checks passed\n");
    }
    return (failures == 0) ? 0 : 1;
}
