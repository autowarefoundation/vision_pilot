#ifndef VISIONPILOT_VEHICLE_INTERFACE_HPP
#define VISIONPILOT_VEHICLE_INTERFACE_HPP

namespace vehicle_interface
{
    class VehicleInterface // misra-4-1-2-explicit-copy-ops
    {
    public:
        VehicleInterface() = default;
        virtual ~VehicleInterface() = default;

        // Read vehicle speed via CAN frame
        virtual double read() = 0;

        // Send steering and acceleration via CAN frame
        virtual void write(double steering, double acceleration) = 0;

    protected:
        VehicleInterface(const VehicleInterface& other) = default;
        VehicleInterface(VehicleInterface&& other) noexcept = default;
        VehicleInterface& operator=(const VehicleInterface& other) & = default;
        VehicleInterface& operator=(VehicleInterface&& other) & noexcept = default;
    };
} // namespace vehicle_interface

#endif //VISIONPILOT_VEHICLE_INTERFACE_HPP
