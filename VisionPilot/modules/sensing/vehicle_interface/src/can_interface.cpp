#include <vehicle_interface/can_interface.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <system_error>
#include <tuple>

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace vehicle_interface
{
    namespace
    {
        // ── Lincoln MKZ DBW layout (must match config/vehicle.dbc) ───────────────
        constexpr canid_t BRAKE_CMD_ID{0x060U};
        constexpr canid_t THROTTLE_CMD_ID{0x062U};
        constexpr canid_t STEERING_CMD_ID{0x064U};
        constexpr canid_t STEERING_REPORT_ID{0x065U};
        constexpr std::uint8_t FRAME_LEN{8U};

        constexpr double STEERING_CMD_MAX_DEG{470.0}; // SteeringCmd.SCMD range
        constexpr double STEERING_CMD_SCALE{0.1};     // deg per bit
        constexpr double PEDAL_FULL_SCALE{65535.0};   // PCMD raw at fraction 1.0
        constexpr double SPEED_SCALE_KPH{0.01};       // SteeringReport.SPEED km/h per bit
        constexpr double KPH_TO_MPS{1.0 / 3.6};
        constexpr std::uint8_t ENABLE_BIT{0x01U};     // EN (Brake/Throttle byte 3, Steering byte 2)
        constexpr std::uint8_t BOO_BIT{0x01U};        // BrakeCmd.BCMD (byte 2)
        constexpr std::uint8_t BOO_OFF{0x00U};
        constexpr double BOO_THRESHOLD{1.0e-3};
        constexpr std::size_t PEDAL_LO{0U};           // PCMD / SCMD: bytes 0-1
        constexpr std::size_t PEDAL_HI{1U};
        constexpr std::size_t SPEED_LO{4U};           // SteeringReport.SPEED: bytes 4-5
        constexpr std::size_t SPEED_HI{5U};
        constexpr std::int32_t CAN_SOCKET_TYPE{static_cast<std::int32_t>(
            static_cast<std::uint64_t>(SOCK_RAW) | static_cast<std::uint64_t>(SOCK_NONBLOCK))};

        // ── Vehicle model (must match carla_can_bridge.py) ────────────────────────
        constexpr double STEERING_RATIO{14.8};        // steering-wheel angle / tyre angle
        constexpr double ACCEL_FULL_THROTTLE{4.0};    // m/s² at ThrottleCmd.PCMD = 1.0
        constexpr double DECEL_FULL_BRAKE{8.0};       // m/s² at BrakeCmd.PCMD = 1.0
        constexpr double RAD_TO_DEG{57.29577951308232};

        can_frame make_frame(canid_t const id)
        {
            can_frame fr{};
            fr.can_id = id;
            fr.len = FRAME_LEN;
            return fr;
        }

        void put_u16_le(std::uint8_t& lo, std::uint8_t& hi, std::uint16_t const value)
        {
            const auto wide = static_cast<std::uint32_t>(value);
            lo = static_cast<std::uint8_t>(wide & 0xFFU);
            hi = static_cast<std::uint8_t>((wide >> 8U) & 0xFFU);
        }

        std::uint16_t get_u16_le(std::uint8_t const lo, std::uint8_t const hi)
        {
            const auto lo32 = static_cast<std::uint32_t>(lo);
            const auto hi32 = static_cast<std::uint32_t>(hi);
            return static_cast<std::uint16_t>(lo32 | (hi32 << 8U));
        }

        std::uint16_t pedal_raw(double const fraction)
        {
            return static_cast<std::uint16_t>(std::lround(std::clamp(fraction, 0.0, 1.0) * PEDAL_FULL_SCALE));
        }

        std::uint16_t steering_raw(double const wheel_deg)
        {
            const double bounded = std::clamp(wheel_deg, -STEERING_CMD_MAX_DEG, STEERING_CMD_MAX_DEG);
            const auto raw = static_cast<std::int16_t>(std::lround(bounded / STEERING_CMD_SCALE));
            return static_cast<std::uint16_t>(raw); // two's complement on the wire
        }

        double finite_or_zero(double const value)
        {
            return std::isfinite(value) ? value : 0.0;
        }

        void send(std::int32_t const fd, can_frame const& fr)
        {
            // Non-blocking: if the TX queue is full the frame is dropped and the next
            // planning cycle sends a fresh one (the receiver's watchdog covers gaps).
            std::ignore = ::write(static_cast<int>(fd), &fr, sizeof(fr));
        }
    } // namespace

    CanInterface::CanInterface(const std::string& ifname) : VehicleInterface()
    {
        if (ifname.empty() || (ifname.size() >= static_cast<std::size_t>(IFNAMSIZ)))
        {
            throw std::runtime_error("CanInterface: invalid interface name \"" + ifname + "\"");
        }

        fd_ = ::socket(PF_CAN, static_cast<int>(CAN_SOCKET_TYPE), CAN_RAW);
        if (fd_ < 0)
        {
            throw std::runtime_error(std::string{"CanInterface: socket: "} + std::generic_category().message(errno)); // misra-21-6-1-startup-alloc
        }

        ifreq ifr{};
        static_cast<void>(ifname.copy(ifr.ifr_name, ifname.size())); // ifr is zeroed: NUL-terminated

        can_filter filter{};
        filter.can_id = STEERING_REPORT_ID;
        filter.can_mask = CAN_SFF_MASK | CAN_EFF_FLAG | CAN_RTR_FLAG; // standard data frame 0x065 only

        char const* failed{nullptr};
        if (::ioctl(static_cast<int>(fd_), static_cast<unsigned long>(SIOCGIFINDEX), &ifr) != 0)
        {
            failed = "ioctl(SIOCGIFINDEX)";
        }
        else if (::setsockopt(static_cast<int>(fd_), SOL_CAN_RAW, CAN_RAW_FILTER, &filter, static_cast<socklen_t>(sizeof(filter))) != 0)
        {
            failed = "setsockopt(CAN_RAW_FILTER)";
        }
        else
        {
            sockaddr_can addr{};
            addr.can_family = AF_CAN;
            addr.can_ifindex = ifr.ifr_ifindex;
            if (::bind(static_cast<int>(fd_), reinterpret_cast<sockaddr const*>(&addr), static_cast<socklen_t>(sizeof(addr))) != 0) // misra-8-2-5-socket-address
            {
                failed = "bind";
            }
        }

        if (failed != nullptr)
        {
            const std::int32_t err = errno;
            static_cast<void>(::close(static_cast<int>(fd_)));
            fd_ = -1;
            throw std::runtime_error(std::string{"CanInterface: "} + failed + " on " + ifname + ": " + // misra-21-6-1-startup-alloc
                                     std::generic_category().message(err));
        }
    }

    CanInterface::~CanInterface()
    {
        // fd_ is always a valid descriptor here: the constructor throws on every failure path.
        static_cast<void>(::close(static_cast<int>(fd_)));
    }

    double CanInterface::read()
    {
        // Drain the socket without blocking; keep the newest report.
        can_frame fr{};
        while (::read(static_cast<int>(fd_), &fr, sizeof(fr)) == static_cast<ssize_t>(sizeof(fr)))
        {
            if ((fr.can_id == STEERING_REPORT_ID) &&
                (static_cast<std::uint32_t>(fr.len) == static_cast<std::uint32_t>(FRAME_LEN)))
            {
                speed_mps_ = static_cast<double>(get_u16_le(fr.data[SPEED_LO], fr.data[SPEED_HI])) * SPEED_SCALE_KPH * KPH_TO_MPS;
            }
        }
        return speed_mps_;
    }

    void CanInterface::write(double steering, double acceleration)
    {
        // Non-finite planner output is sent as 0 (straight, coast).
        const double wheel_deg = finite_or_zero(steering) * RAD_TO_DEG * STEERING_RATIO;
        const double accel = finite_or_zero(acceleration);
        const double throttle = (accel > 0.0) ? (accel / ACCEL_FULL_THROTTLE) : 0.0;
        const double brake = (accel < 0.0) ? (-accel / DECEL_FULL_BRAKE) : 0.0;

        can_frame brake_fr{make_frame(BRAKE_CMD_ID)};
        put_u16_le(brake_fr.data[PEDAL_LO], brake_fr.data[PEDAL_HI], pedal_raw(brake));
        brake_fr.data[2] = (brake >= BOO_THRESHOLD) ? BOO_BIT : BOO_OFF;
        brake_fr.data[3] = ENABLE_BIT;
        brake_fr.data[7] = counter_;

        can_frame throttle_fr{make_frame(THROTTLE_CMD_ID)};
        put_u16_le(throttle_fr.data[PEDAL_LO], throttle_fr.data[PEDAL_HI], pedal_raw(throttle));
        throttle_fr.data[3] = ENABLE_BIT;
        throttle_fr.data[7] = counter_;

        can_frame steering_fr{make_frame(STEERING_CMD_ID)};
        put_u16_le(steering_fr.data[PEDAL_LO], steering_fr.data[PEDAL_HI], steering_raw(wheel_deg));
        steering_fr.data[2] = ENABLE_BIT;
        steering_fr.data[3] = 0U; // SVEL: DBW default rate
        steering_fr.data[7] = counter_;

        // SteeringCmd goes last: the receiver applies one control per cycle when it arrives.
        send(fd_, brake_fr);
        send(fd_, throttle_fr);
        send(fd_, steering_fr);

        counter_ = static_cast<std::uint8_t>(counter_ + 1U);
    }
} // namespace vehicle_interface
