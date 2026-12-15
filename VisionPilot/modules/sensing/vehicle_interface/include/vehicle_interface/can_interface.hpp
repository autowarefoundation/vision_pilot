#ifndef VISIONPILOT_CAN_INTERFACE_HPP
#define VISIONPILOT_CAN_INTERFACE_HPP

#include <cstdint>
#include <string>
#include <vehicle_interface/vehicle_interface.hpp>

namespace vehicle_interface
{
    /// SocketCAN vehicle interface using the Lincoln MKZ drive-by-wire message set
    /// (Dataspeed DBW layout, see config/vehicle.dbc):
    ///   TX  0x060 BrakeCmd, 0x062 ThrottleCmd, 0x064 SteeringCmd
    ///   RX  0x065 SteeringReport (vehicle speed)
    class CanInterface : public VehicleInterface // misra-4-1-2-explicit-copy-ops
    {
    public:
        /// Opens a raw CAN socket bound to ifname (e.g. "vcan0", "can0").
        /// Throws std::runtime_error if the interface cannot be opened.
        explicit CanInterface(const std::string& ifname);
        ~CanInterface() override;

        // Owns a socket descriptor: neither copyable nor movable.
        CanInterface(const CanInterface& other) = delete;
        CanInterface(CanInterface&& other) = delete;
        CanInterface& operator=(const CanInterface& other) & = delete;
        CanInterface& operator=(CanInterface&& other) & = delete;

        // Latest vehicle speed (m/s) from SteeringReport; 0.0 until the first report
        double read() override;

        // Send tyre steering angle (rad) and longitudinal acceleration (m/s²)
        void write(double steering, double acceleration) override;

    private:
        std::int32_t fd_{-1};
        double speed_mps_{0.0};
        std::uint8_t counter_{0U};
    };
} // namespace vehicle_interface

#endif //VISIONPILOT_CAN_INTERFACE_HPP
