#ifndef VISIONPILOT_LATERAL_HPP
#define VISIONPILOT_LATERAL_HPP

#include <vector>
#include <string>
#include <Eigen/Core>

namespace planning
{
    class LateralPlanner
    {
    public:
        // Solve the MPC for the steering sequence.
        //
        //   state          = [cte, epsi, kappa_road]   (initial conditions)
        //   v_schedule     = predicted speed at each horizon step      (N elements)
        //   kappa_schedule = predicted road curvature at each horizon  (N elements)
        //                    step.  Built by the caller from the current curvature
        //                    plus a *clamped* linear preview, so it can never
        //                    exceed the steering-achievable curvature.  This is
        //                    passed in (like v_schedule) rather than reconstructed
        //                    inside the MPC, which keeps the optimiser's
        //                    constraints smooth.
        //
        // Returns [delta_0, delta_0, delta_1, ..., delta_{N-2}]
        std::vector<double> compute_steering(double L,
                                             const Eigen::VectorXd& state,
                                             const Eigen::VectorXd& v_schedule,
                                             const Eigen::VectorXd& kappa_schedule);

    private:
        // Ipopt options for the MPC solve, built once at construction.
        // max_iter bounds the solve. Do not use max_cpu_time for this: Ipopt compares it with the CPU time of the
        // whole process, so busy inference threads use up the budget and the solve stops before it converges.
        // codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
        std::string options_{
            "Integer print_level 0\nSparse true forward\nSparse true reverse\nInteger max_iter 30\n"
        };
    };
} // namespace visionpilot::models

#endif //VISIONPILOT_LATERAL_HPP
