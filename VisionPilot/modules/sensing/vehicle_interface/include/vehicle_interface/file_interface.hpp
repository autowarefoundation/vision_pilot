#ifndef VISIONPILOT_SPEED_FILE_INTERFACE_HPP
#define VISIONPILOT_SPEED_FILE_INTERFACE_HPP

#include <string>
#include <vector>
#include <vehicle_interface/vehicle_interface.hpp>

namespace vehicle_interface
{
    class FileInterface : public VehicleInterface // misra-4-1-2-explicit-copy-ops
    {
    public:
        FileInterface(const std::string& filename, bool loop);
        ~FileInterface() override = default;
        FileInterface(const FileInterface& other) = default;
        FileInterface& operator=(const FileInterface& other) & = default;

        // Read vehicle speed via CAN frame
        double read() override;

        // Send steering and acceleration via CAN frame
        void write(double steering, double acceleration) override;

    private:
        bool loop_;
        std::vector<double> speeds_;
        std::size_t frame_cnt_ = 0U;
    };
} // namespace vehicle_interface

#endif //VISIONPILOT_SPEED_FILE_INTERFACE_HPP
