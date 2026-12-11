#include <common/utils.hpp>

namespace visionpilot::common
{
    std::string find_config(const std::string& filename)
    {
        const std::string local = "config/" + filename; // misra-0-1-1-observed-object
        const std::string system = "/usr/share/visionpilot/config/" + filename; // misra-0-1-1-observed-object

        if (std::filesystem::exists(local)) return local; // misra-0-0-2-runtime-io-state misra-21-6-1-startup-alloc
        if (std::filesystem::exists(system)) return system; // misra-0-0-2-runtime-io-state misra-21-6-1-startup-alloc

        throw std::runtime_error("Config file not found: " + filename);
    }

    cv::Mat load_matrix(const std::string& filename, const std::string& matrix)
    {
        const std::string path = find_config(filename); // misra-0-1-1-observed-object
        const cv::FileStorage fs(path, cv::FileStorage::READ);

        if (!fs.isOpened())
        {
            throw std::runtime_error("Failed to open calibration file: ");
        }
        cv::Mat M;
        fs[matrix] >> M;

        return M;
    }
} // namespace visionpilot::common
