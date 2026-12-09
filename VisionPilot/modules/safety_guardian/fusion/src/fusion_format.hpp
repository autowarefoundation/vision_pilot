#ifndef VISIONPILOT_FUSION_FORMAT_HPP
#define VISIONPILOT_FUSION_FORMAT_HPP

// Number formatting for the fusion debug messages. The messages are built with
// std::ostringstream and written with logging::info("{}", message).

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace visionpilot::fusion::detail {

// Same text as printf("%.<precision>f", value).
inline std::string fmt_fixed(float value, std::int32_t precision)
{
    // Debug text only. Bounded by the float range: sign + 39 integer digits (FLT_MAX) + '.' + precision.
    std::ostringstream os; // misra-21-6-1-cycle-alloc
    os << std::fixed << std::setprecision(static_cast<int>(precision)) << value;
    return os.str();
}

}  // namespace visionpilot::fusion::detail

#endif // VISIONPILOT_FUSION_FORMAT_HPP
