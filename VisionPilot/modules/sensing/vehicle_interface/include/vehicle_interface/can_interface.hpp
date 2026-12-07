#ifndef VISIONPILOT_CAN_INTERFACE_HPP
#define VISIONPILOT_CAN_INTERFACE_HPP

#include <vehicle_interface/vehicle_interface.hpp>

namespace vehicle_interface
{
    class CanInterface : public VehicleInterface // misra-4-1-2-explicit-copy-ops
    {
    public:
        CanInterface() = default;
        ~CanInterface() override = default;
        CanInterface(const CanInterface& other) = default;
        CanInterface& operator=(const CanInterface& other) & = default;

        // Read vehicle speed via CAN frame
        double read() override;

        // Send steering and acceleration via CAN frame
        void write(double steering, double acceleration) override;
    };
} // namespace vehicle_interface

#endif //VISIONPILOT_CAN_INTERFACE_HPP
