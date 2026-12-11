#ifndef VISIONPILOT_UTILS_HPP
#define VISIONPILOT_UTILS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <opencv2/opencv.hpp>

namespace visionpilot::common
{
    std::string find_config(const std::string& filename);

    cv::Mat load_matrix(const std::string& filename, const std::string& matrix);

    // Drop this many rows from the top so the kept band is width × (width/2) → 2:1 aspect.
    // Matches Models/inference/auto_steer_infer.py compute_top_crop_2_1().
    inline std::int32_t compute_top_crop_2_1(std::int32_t height, std::int32_t width)
    {
        constexpr std::int32_t min_crop_rows{0};
        return std::max(min_crop_rows,static_cast<std::int32_t>(std::lround(
            static_cast<double>(height) - (static_cast<double>(width) / 2.0))));
    }
} // namespace visionpilot::common

#endif //VISIONPILOT_UTILS_HPP
