#include <filesystem>
#include <cstdint>
#include <common/utils.hpp>
#include <image_preprocessing/image_preprocessor.hpp>

namespace image_preprocessing
{

ImagePreprocessor::ImagePreprocessor()
{
    C_ = visionpilot::common::load_matrix("homography_C_matrix.yaml", "C"); // misra-21-6-1-startup-alloc
}

void ImagePreprocessor::preprocess(const cv::Mat& image, cv::Mat& warped_image, cv::Mat& resized_image,
                                   const cv::Size& size) const
{
    cv::warpPerspective(image, warped_image, C_, cv::Size(1024, 512), cv::INTER_LINEAR,
                        cv::BORDER_REFLECT_101);

    // AutoSteer / AutoSpeed: top-crop to 2:1 → resize 1024×512
    // (matches Python --preprocess top-crop-2-1 / auto_steer_infer.py).
    const std::int32_t crop_top = visionpilot::common::compute_top_crop_2_1(
        static_cast<std::int32_t>(image.rows),
        static_cast<std::int32_t>(image.cols));
    cv::Mat cropped = image.rowRange(crop_top, image.rows);
    cv::resize(cropped, resized_image, size, 0.0, 0.0, cv::INTER_LINEAR);
}

} // namespace image_preprocessing
