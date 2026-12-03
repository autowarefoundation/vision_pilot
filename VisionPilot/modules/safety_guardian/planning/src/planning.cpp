#include <cmath>
#include <algorithm>
#include <planning/planning.hpp>
#include <planning/config.hpp>

namespace planning
{
    Planner::Planner(const double speed_limit, const double Lf)
        : L_(Lf)
          , longitudinal_planner([&]
          {
              LongitudinalPlanner::Config c;
              c.speed_limit = speed_limit;
              return c;
          }())
    {
    }

    Plan Planner::compute_plan(
        const double cte,
        const double epsi,
        const double kappa,
        const double ego_v,
        const bool has_cipo,
        const double cipo_v,
        const double cipo_distance)
    {
        // KAPPA_RATE_GAIN : 1.0 = use estimated curvature rate d(kappa)/ds
        //                   0.0 = constant curvature approximation
        constexpr double KAPPA_RATE_GAIN = 1.0;
        constexpr double RATE_ALPHA = 0.6; // EMA smoothing factor for dkappa_ds
        constexpr double RATE_MAX = 0.15; // Clamp on |d(kappa)/ds| (1/m^2)

        const double KAPPA_MAX = std::tan(0.436332) / L_; // Maximum achievable curvature (~0.175 /m)

        // Compute spatial derivative d(kappa)/ds using vehicle displacement between loop cycles
        double dkappa_ds = 0.0;
        if (has_prev_kappa_ && (KAPPA_RATE_GAIN > 0.0))
        {
            // Cycle displacement along path: ds_cycle = v * dt
            const double ds_cycle = std::max(1e-3, ego_v * dt);
            double raw_dkappa_ds = (kappa - prev_kappa_) / ds_cycle;
            raw_dkappa_ds = std::max(-RATE_MAX, std::min(RATE_MAX, raw_dkappa_ds));

            dkappa_filt_ = (RATE_ALPHA * raw_dkappa_ds) + ((1.0 - RATE_ALPHA) * dkappa_filt_);
            dkappa_ds = KAPPA_RATE_GAIN * dkappa_filt_;
        }
        prev_kappa_ = kappa;
        has_prev_kappa_ = true;

        // Longitudinal Planner
        double acceleration = longitudinal_planner.compute_acceleration(kappa, ego_v, has_cipo, cipo_v, cipo_distance); // misra-0-1-1-observed-object

        Eigen::VectorXd v_schedule(N);
        {
            double v_plan = ego_v;
            double cipo_plan = cipo_distance;
            for (std::size_t i = 0U; i < N; i++) // misra-9-5-1-size-t-counter
            {
                v_schedule[static_cast<Eigen::Index>(i)] = v_plan;
                double a_plan = longitudinal_planner.compute_acceleration(kappa, v_plan, has_cipo, cipo_v, cipo_plan);
                if (has_cipo)
                    cipo_plan = std::max(0.5, cipo_plan + ((cipo_v - v_plan) * dt));
                v_plan = std::max(0.0, v_plan + (a_plan * dt));
            }
        }

        // ── Spatial Curvature Schedule (Polynomial Reference Curve) ───────────────
        // Fit y(x) = c0 + c1·x + c2·x² + c3·x³ in the path-tangent spatial frame:
        //   c1 = tan(epsi)     (heading offset)
        //   c2 = kappa / 2     (ego initial curvature)
        //   c3 = dkappa_ds / 6 (spatial rate of change of curvature)
        //
        // Sample signed curvature k = y'' / (1 + y'²)^1.5 at fixed spatial steps (DS).
        Eigen::VectorXd kappa_schedule(N);
        {
            const double c1 = std::tan(epsi);
            const double c2 = 0.5 * kappa;
            const double c3 = dkappa_ds / 6.0;
            double x = 0.0; // Spatial distance along path-tangent (meters)

            for (std::size_t i = 0U; i < N; i++) // misra-9-5-1-size-t-counter
            {
                double yp = c1 + (2.0 * c2 * x) + (3.0 * c3 * x * x); // Spatial slope y'(x)
                double ypp = (2.0 * c2) + (6.0 * c3 * x); // Spatial curvature y''(x)

                double k = ypp / std::pow(1.0 + (yp * yp), 1.5);
                kappa_schedule[static_cast<Eigen::Index>(i)] = std::max(-KAPPA_MAX, std::min(KAPPA_MAX, k));

                x += DS; // Advance by fixed spatial increment DS (meters)
            }
        }

        // Lateral Planner (Spatial MPC Execution)
        Eigen::VectorXd state(3);
        state << cte, epsi, kappa;

        auto steering = lateral_planner.compute_steering(L_, state, v_schedule, kappa_schedule); // misra-0-1-1-observed-object

        // Safety Warnings
        // MISRA Rule 21.6.1: warnings holds at most 2 elements (LLDW/RLDW, FCW/AEB), handed over to Plan each cycle (deviation below).
        std::vector<Warning> warnings; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc

        // LLDW / RLDW
        if (cte < -0.5)
        {
            warnings.push_back(Warning::LLDW);
        }
        else if (cte > 0.5)
        {
            warnings.push_back(Warning::RLDW);
        }
        else
        {
            // No LLDW / RLDW lane departure warning: |cte| <= 0.5
        }

        // FCW / AEB
        // MISRA Dir 0.3.1: NaN source ego_v / speed_limit (0/0) in compute_acceleration() is excluded by (b):
        // LongitudinalPlanner constructor enforces speed_limit > 0, and by (c): mu, g fixed > 0 (deviation below).
        if ((-5.0 <= acceleration) && (acceleration <= -3.0)) // misra-dir-0-3-1-nan
        {
            warnings.push_back(Warning::FCW);
        }
        else if (acceleration < -5.0) // misra-dir-0-3-1-nan
        {
            warnings.push_back(Warning::AEB);
        }
        else
        {
            // No FCW/AEB warning: acceleration > -3.0
        }

        return {acceleration, std::move(steering), std::move(warnings)}; // misra-21-6-1-cycle-alloc
    }
} // namespace visionpilot::models
