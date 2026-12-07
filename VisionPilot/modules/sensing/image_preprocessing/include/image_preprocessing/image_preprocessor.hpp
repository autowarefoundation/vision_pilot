#ifndef VISIONPILOT_IMAGE_PREPROCESSOR_HPP
#define VISIONPILOT_IMAGE_PREPROCESSOR_HPP
#include <string>
#include <opencv2/opencv.hpp>

namespace image_preprocessing
{
    class ImagePreprocessor
    {
    public:
        ImagePreprocessor();

        void preprocess(const cv::Mat& image, cv::Mat& warped_image, cv::Mat& resized_image,
                        const cv::Size& size) const;

        // C maps raw camera pixel → warped 1024×512 BEV (perspective transform).
        const cv::Mat& C_mat() const & { return C_; }
        const cv::Mat& C_mat() const && = delete;

    private:
        // Homography C matrix, loaded from homography_C_matrix.yaml.
        cv::Mat C_;
    };
} // namespace image_preprocessing

#endif //VISIONPILOT_IMAGE_PREPROCESSOR_HPP
