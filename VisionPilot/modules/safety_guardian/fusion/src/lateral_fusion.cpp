#include <fusion/lateral_fusion.hpp>
#include "fusion_format.hpp"
#include <logging/logger.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace visionpilot::fusion {

// ─── Construction / reset ────────────────────────────────────────────────────

LateralFusion::LateralFusion()
    : LateralFusion(Config{})
{}

LateralFusion::LateralFusion(Config cfg)
    : cfg_(cfg)
    , rng_(static_cast<std::mt19937::result_type>(std::random_device{}())) // misra-21-6-1-startup-alloc
// Member containers are constructed here, once at start-up.
// codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
{
    if ((cfg_.n_particles < 10) || (cfg_.n_particles > MAX_PARTICLES))
        throw std::invalid_argument("LateralFusion: n_particles must be in [10, MAX_PARTICLES]");
    cy_.reserve(static_cast<std::size_t>(cfg_.n_particles));
    k_.reserve(static_cast<std::size_t>(cfg_.n_particles));
}

void LateralFusion::reset()
{
    cy_.clear();  cy_init_ = false;
    k_.clear();   k_init_  = false;
}

// ─── Public update ────────────────────────────────────────────────────────────

LateralFusionEstimate LateralFusion::update(
    const models::AutoSteerOutput& steer,
    const models::AutoDriveOutput& drive,
    float dt_s)
{
    LateralFusionEstimate est;
    const float dt = (dt_s > 1e-6f) ? dt_s : cfg_.dt_s;

    // ── Step 2: project AutoSteer waypoints → world points ───────────────────
    PathParams path;
    if (steer.valid) {
        path = fit_path(steer, est.path_points);
    }


        est.path_valid         = path.valid;
        est.raw_cte_m          = path.cte_m;
        est.raw_yaw_rad        = path.yaw_rad;
        est.raw_path_curvature = path.curvature;
        est.path_inliers       = path.inliers;
        est.path_a             = path.a;
        est.path_b             = path.b;
        est.path_c             = path.c;
        est.path_x_min_m       = path.x_min_m;
        est.path_x_max_m       = path.x_max_m;

    // ── Step 3: AutoDrive curvature ───────────────────────────────────────────
    float ad_curv = 0.f;
    bool  ad_curv_valid = false;
    if (drive.valid) {
        ad_curv       = drive.curvature_raw * cfg_.ad_curvature_scale;
        ad_curv_valid = true;
        est.raw_ad_curvature = ad_curv;
    }

    // ── Step 4: CTE / Yaw particle filter ────────────────────────────────────
    if (path.valid) {
        // Apply camera mounting offset correction before feeding the filter.
        const float corrected_cte = path.cte_m - cfg_.cte_bias_m;
        if (!cy_init_) {
            cy_init(corrected_cte, path.yaw_rad);
        } else {
            cy_predict(dt);
            cy_update(corrected_cte, cfg_.meas_noise_cte_m,
                      path.yaw_rad, cfg_.meas_noise_yaw_rad);
            if (cy_eff_n() < (0.5f * static_cast<float>(cfg_.n_particles)))
                cy_resample();
        }
    }

    // ── Step 5: Curvature particle filter ────────────────────────────────────
    // Initialise from whichever source is available first.
    if (!k_init_) {
        if (path.valid) {
            k_init(path.curvature);
        } else if (ad_curv_valid) {
            k_init(ad_curv);
        } else {
            // No curvature source this frame: stay uninitialised.
        }
    } else {
        k_predict(dt);
        if (path.valid)    k_update(path.curvature, cfg_.meas_noise_curv_path);
        if (ad_curv_valid) k_update(ad_curv,        cfg_.meas_noise_curv_ad);
        if (k_eff_n() < (0.5f * static_cast<float>(cfg_.n_particles)))
            k_resample();
    }

    // ── Step 6: Extract posterior means ──────────────────────────────────────
    if (cy_init_ && !cy_.empty()) {
        cy_posterior(est);
    }

    if (k_init_ && !k_.empty()) {
        k_posterior(est);
    }

    // ── Step 7: Debug log ─────────────────────────────────────────────────────
    if (cfg_.debug) {
        using detail::fmt_fixed;
        // Only with cfg_.debug: one line of fixed text and a fixed number of fmt_fixed() fields.
        std::ostringstream os; // misra-21-6-1-cycle-alloc
        os << "[Lateral] Path: ";
        if (path.valid) {
            os << "raw_CTE=" << fmt_fixed(path.cte_m, 2) << "m  bias=" << fmt_fixed(cfg_.cte_bias_m, 2)
               << "m  corr=" << fmt_fixed(path.cte_m - cfg_.cte_bias_m, 2)
               << "m  yaw=" << fmt_fixed(path.yaw_rad, 3) << "rad  κ=" << fmt_fixed(path.curvature, 4)
               << "  (" << static_cast<int>(path.inliers) << " pts, xmin=" << fmt_fixed(path.x_min_m, 1) << "m)";
        } else {
            os << "(no path fit, " << static_cast<int>(est.path_points) << " pts)";
        }

        os << " | AD-κ=";
        if (ad_curv_valid) {
            os << fmt_fixed(ad_curv, 4) << " (raw=" << fmt_fixed(drive.curvature_raw, 4) << ")";
        } else {
            os << "(none)";
        }

        os << " | Fused CTE=" << fmt_fixed(est.cte_m, 2) << "m (" << fmt_fixed(est.cte_rate_mps, 2)
           << "m/s) yaw=" << fmt_fixed(est.yaw_rad, 3) << "rad (" << fmt_fixed(est.yaw_rate_rps, 3)
           << "rad/s) κ=" << fmt_fixed(est.curvature, 4);
        logging::info("{}", os.str());
    }

    return est;
}

// Step 6 of update(): posterior mean and stddev of each particle filter.
void LateralFusion::cy_posterior(LateralFusionEstimate& est) const
{
    const auto w = linear_weights(cy_); // misra-0-1-1-observed-object
    float mean_cte = 0.f;
    float mean_cte_dot = 0.f;
    float mean_yaw = 0.f;
    float mean_yaw_dot = 0.f;
    for (std::size_t i = 0; i < cy_.size(); ++i) { // misra-9-5-1-size-t-counter
        mean_cte     += w[i] * cy_[i].cte;
        mean_cte_dot += w[i] * cy_[i].cte_dot;
        mean_yaw     += w[i] * cy_[i].yaw;
        mean_yaw_dot += w[i] * cy_[i].yaw_dot;
    }
    float var_cte = 0.f;
    float var_yaw = 0.f;
    for (std::size_t i = 0; i < cy_.size(); ++i) { // misra-9-5-1-size-t-counter
        const float dc = cy_[i].cte - mean_cte;
        const float dy = cy_[i].yaw - mean_yaw;
        var_cte += w[i] * dc * dc;
        var_yaw += w[i] * dy * dy;
    }
    est.cte_m          = mean_cte;
    est.cte_rate_mps   = mean_cte_dot;
    est.yaw_rad        = mean_yaw;
    est.yaw_rate_rps   = mean_yaw_dot;
    est.cte_stddev_m   = std::sqrt(std::max(0.f, var_cte));
    est.yaw_stddev_rad = std::sqrt(std::max(0.f, var_yaw));
    est.valid          = true;
}

void LateralFusion::k_posterior(LateralFusionEstimate& est) const
{
    const auto w = linear_weights(k_); // misra-0-1-1-observed-object
    float mean_k = 0.f;
    for (std::size_t i = 0; i < k_.size(); ++i) { // misra-9-5-1-size-t-counter
        mean_k += w[i] * k_[i].curv;
    }
    float var_k = 0.f;
    for (std::size_t i = 0; i < k_.size(); ++i) { // misra-9-5-1-size-t-counter
        const float dk = k_[i].curv - mean_k;
        var_k += w[i] * dk * dk;
    }
    est.curvature   = mean_k;
    est.curv_stddev = std::sqrt(std::max(0.f, var_k));
    est.valid       = true;
}

// Step 2 of update(): project the AutoSteer waypoints and fit the path polynomial.
// n_points receives the number of projected world points.
LateralFusion::PathParams
LateralFusion::fit_path(const models::AutoSteerOutput& steer, std::int32_t& n_points) const
{
    // At most N_WP (64) points (see project_waypoints()).
    const std::vector<WorldPt> pts = project_waypoints(steer); // misra-0-1-1-observed-object
    n_points = static_cast<std::int32_t>(pts.size());
    if (pts.empty()) return {};
    return fit_ransac(pts);
}

// ─── Waypoint projection ──────────────────────────────────────────────────────
//
//  Matches Models/visualizations/AutoSteer/video_visualization.py:
//    yp[i] = linspace(0, NET_H-1, 64)
//    u = xp[i] * NET_W  (masked by h_vector[i] >= 0.5)
//
std::vector<LateralFusion::WorldPt>
LateralFusion::project_waypoints(const models::AutoSteerOutput& steer) const
{
    static constexpr std::size_t N_WP = 64U;
    static constexpr float NET_W = 1024.f;
    static constexpr float NET_H = 512.f;

    // Holds at most N_WP (64) points; released by the caller in the same frame.
    std::vector<WorldPt> out; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    out.reserve(N_WP);

    // codeql::misra_deviation_next_line(misra-0-0-2-loop-condition)
    for (std::size_t i = 0U; i < N_WP; ++i) { // misra-9-5-1-size-t-counter
        // N_WP is a fixed 64, so the row step never divides by zero.
        const float v_px = (static_cast<float>(i) * (NET_H - 1.f)) / static_cast<float>(N_WP - 1U);

        if (steer.h_vector[i] < 0.5f) continue;

        const float u_px = steer.xp[i] * NET_W;
        const std::pair<float, float> world = project_world(H_, u_px, v_px); // misra-0-1-1-observed-object
        const float xw = world.first;
        const float yw = world.second;
        // Keep points in a sensible forward range for the polynomial fit
        if ((xw < 0.5f) || (xw > 120.f)) continue;
        out.push_back({xw, yw});
    }
    return out;
}

// Project image (u,v) → world (x_forward [m], y_lateral [m, +left])
std::pair<float, float>
LateralFusion::project_world(const cv::Mat& H, float u, float v)
{
    // Single-point buffers for cv::perspectiveTransform.
    std::vector<cv::Point2f> src = {cv::Point2f(u, v)}; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    std::vector<cv::Point2f> dst; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    cv::perspectiveTransform(src, dst, H);
    return {dst[0].x, dst[0].y};
}

// ─── Polynomial RANSAC ────────────────────────────────────────────────────────
//
//  Fits: y_lateral = a·x_forward² + b·x_forward + c
//  RANSAC selects the best inlier set, then refits with least squares.
//
LateralFusion::PathParams
LateralFusion::fit_ransac(const std::vector<WorldPt>& pts) const
{
    if (pts.size() < 3U) return {};

    // Inlier set of the best RANSAC model; stays empty if no model has an inlier (then all points are used).
    // Holds at most pts.size() <= N_WP (64) points.
    std::vector<WorldPt> best_inl; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    if (pts.size() > 3U) {
        // Scratch buffers reused by every RANSAC iteration: the 3-point sample and the current inlier set.
        std::vector<WorldPt> sample; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
        std::vector<WorldPt> inl; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
        ransac_search(pts, sample, inl, best_inl);
    }

    // Final refit on inlier set
    const std::vector<WorldPt>& fit_pts = best_inl.empty() ? pts : best_inl;
    if (static_cast<std::int32_t>(fit_pts.size()) >= 3) {
        PathParams final_fit = fit_quadratic(fit_pts, cfg_.curv_x_min_m, cfg_.curv_x_max_m);
        final_fit.inliers    = static_cast<std::int32_t>(fit_pts.size());
        if (final_fit.inliers < cfg_.ransac_min_inliers) return {};
        if (std::abs(final_fit.cte_m) > cfg_.max_abs_cte_m) return {};
        return final_fit;
    }
    return {};
}

// RANSAC over 3-point samples: best_inl receives the inlier set of the first model with the most inliers.
// best_inl is left unchanged if no model has more inliers than best_inl already holds.
// sample and inl are scratch buffers owned by the caller.
void LateralFusion::ransac_search(const std::vector<WorldPt>& pts, std::vector<WorldPt>& sample,
                                  std::vector<WorldPt>& inl, std::vector<WorldPt>& best_inl) const
{
    const std::size_t n_pts = pts.size();
    if (n_pts < 4U) return;

    // At most n_pts <= N_WP (64) points per buffer.
    sample.reserve(3U);
    inl.reserve(n_pts);
    // n_pts >= 4 here, so n_pts - 1U cannot wrap.
    std::uniform_int_distribution<std::size_t> pick(static_cast<std::size_t>(0), n_pts - 1U);

    for (std::int32_t iter = 0; iter < cfg_.ransac_iters; ++iter) {
        // Sample 3 distinct points
        const std::size_t ia = pick(const_cast<std::mt19937&>(rng_));
        std::size_t ib = pick(const_cast<std::mt19937&>(rng_));
        while (ib == ia) { ib = pick(const_cast<std::mt19937&>(rng_)); }
        std::size_t ic = pick(const_cast<std::mt19937&>(rng_));
        while ((ic == ia) || (ic == ib)) { ic = pick(const_cast<std::mt19937&>(rng_)); }

        sample.clear();
        sample.push_back(pts[ia]);
        sample.push_back(pts[ib]);
        sample.push_back(pts[ic]);
        const PathParams model = fit_quadratic(sample, cfg_.curv_x_min_m, cfg_.curv_x_max_m);
        if (!model.valid) continue;

        // Count inliers
        inl.clear();
        for (std::size_t k = 0U; k < n_pts; ++k) { // misra-9-5-1-size-t-counter
            const WorldPt& p = pts[k];
            const float y_pred = eval_quad(model.a, model.b, model.c, p.x);
            if (std::abs(y_pred - p.y) < cfg_.ransac_thresh_m)
                inl.push_back(p);
        }
        if (inl.size() > best_inl.size()) {
            best_inl.swap(inl);
        }
    }
}

// κ(x) for y = a·x² + b·x + c  →  κ = 2a / (1 + (2ax + b)²)^(3/2)
float LateralFusion::curvature_at_x(float a, float b, float x)
{
    const float dydx = (2.f * a * x) + b;
    const float denom = std::pow(1.f + (dydx * dydx), 1.5f);
    if (denom < 1e-6f) return 0.f;
    return (2.f * a) / denom;
}

// Median κ(x) on the fitted curve at each waypoint x inside the lookahead window.
float LateralFusion::sample_path_curvature(const std::vector<WorldPt>& pts,
                                           float a, float b,
                                           float x_min_m, float x_max_m)
{
    if (x_min_m > x_max_m) std::swap(x_min_m, x_max_m);

    // At most pts.size() <= N_WP (64) values.
    std::vector<float> kappas; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    kappas.reserve(pts.size());
    for (const auto& p : pts) {
        if ((p.x < x_min_m) || (p.x > x_max_m)) continue;
        kappas.push_back(curvature_at_x(a, b, p.x));
    }

    if (kappas.empty())
        return curvature_at_x(a, b, x_min_m);

    const auto mid = kappas.begin()
                   + static_cast<std::vector<float>::difference_type>(kappas.size() / 2U); // misra-0-1-1-observed-object
    std::nth_element(kappas.begin(), mid, kappas.end());
    return *mid;
}

// Least-squares quadratic fit: y = a·x² + b·x + c
LateralFusion::PathParams
LateralFusion::fit_quadratic(const std::vector<WorldPt>& pts,
                             float curv_x_min_m, float curv_x_max_m)
{
    const std::int32_t n = static_cast<std::int32_t>(pts.size());
    if (n < 3) return {};

    cv::Mat A(static_cast<int>(n), 3, CV_32F);
    cv::Mat B(static_cast<int>(n), 1, CV_32F);
    for (std::int32_t i = 0; i < n; ++i) {
        const WorldPt& pt = pts[static_cast<std::size_t>(i)];
        A.at<float>(i, 0) = pt.x * pt.x;
        A.at<float>(i, 1) = pt.x;
        A.at<float>(i, 2) = 1.f;
        B.at<float>(i, 0) = pt.y;
    }

    cv::Mat sol;
    if (!cv::solve(A, B, sol, cv::DECOMP_SVD)) return {};

    PathParams p; // misra-0-1-1-observed-object
    p.valid = true;
    p.a = sol.at<float>(0);
    p.b = sol.at<float>(1);
    p.c = sol.at<float>(2);

    // Find x range of actual data first so CTE is evaluated there, not extrapolated to x=0.
    p.x_min_m = pts[0].x;
    p.x_max_m = pts[0].x;
    for (std::size_t i = 0U; i < pts.size(); ++i) { // misra-9-5-1-size-t-counter
        p.x_min_m = std::min(p.x_min_m, pts[i].x);
        p.x_max_m = std::max(p.x_max_m, pts[i].x);
    }

    // Evaluate CTE and yaw at x_min_m (closest observed waypoint) — avoids
    // extrapolating back to x=0 where there is no actual data.
    const float x_ref   = p.x_min_m;
    const float dydx    = (2.f * p.a * x_ref) + p.b;   // polynomial slope at x_ref
    p.cte_m   = eval_quad(p.a, p.b, p.c, x_ref);
    p.yaw_rad = std::atan(dydx);
    p.curvature = sample_path_curvature(pts, p.a, p.b, curv_x_min_m, curv_x_max_m);

    return p;
}

float LateralFusion::eval_quad(float a, float b, float c, float x)
{
    return (a * x * x) + (b * x) + c;
}

// ─── CTE / Yaw particle filter ────────────────────────────────────────────────

void LateralFusion::cy_init(float cte, float yaw)
{
    const std::int32_t N = cfg_.n_particles;
    cy_.resize(static_cast<std::size_t>(N));
    std::normal_distribution<float> nc(cte, cfg_.meas_noise_cte_m); // misra-0-1-1-observed-object
    std::normal_distribution<float> ny(yaw, cfg_.meas_noise_yaw_rad); // misra-0-1-1-observed-object
    std::normal_distribution<float> ncd(0.f, cfg_.proc_noise_cte_rate_mps); // misra-0-1-1-observed-object
    std::normal_distribution<float> nyd(0.f, cfg_.proc_noise_yaw_rate_rps); // misra-0-1-1-observed-object
    for (auto& p : cy_) {
        p.cte = nc(rng_); p.cte_dot = ncd(rng_);
        p.yaw = ny(rng_); p.yaw_dot = nyd(rng_);
        p.log_w = 0.f;
    }
    cy_init_ = true;
}

void LateralFusion::cy_predict(float dt)
{
    const float s = std::sqrt(dt / cfg_.dt_s);
    std::normal_distribution<float> nc(0.f, cfg_.proc_noise_cte_m * s); // misra-0-1-1-observed-object
    std::normal_distribution<float> ncd(0.f, cfg_.proc_noise_cte_rate_mps * s); // misra-0-1-1-observed-object
    std::normal_distribution<float> ny(0.f, cfg_.proc_noise_yaw_rad * s); // misra-0-1-1-observed-object
    std::normal_distribution<float> nyd(0.f, cfg_.proc_noise_yaw_rate_rps * s); // misra-0-1-1-observed-object
    for (auto& p : cy_) {
        p.cte     += (p.cte_dot * dt) + nc(rng_);
        p.cte_dot += ncd(rng_);
        p.yaw     += (p.yaw_dot * dt) + ny(rng_);
        p.yaw_dot += nyd(rng_);
    }
}

void LateralFusion::cy_update(float meas_cte, float noise_cte,
                               float meas_yaw, float noise_yaw)
{
    for (auto& p : cy_) {
        p.log_w += gauss_loglik(meas_cte, p.cte, noise_cte);
        p.log_w += gauss_loglik(meas_yaw, p.yaw, noise_yaw);
    }
}

float LateralFusion::cy_eff_n() const
{
    const auto w = linear_weights(cy_); // misra-0-1-1-observed-object
    float ss = 0.f; // misra-0-1-1-observed-object
    for (auto wi : w) {
        ss += wi * wi;
    }
    return 1.f / (ss + 1e-12f);
}

void LateralFusion::cy_resample() { systematic_resample(cy_); }

// ─── Curvature particle filter ────────────────────────────────────────────────

void LateralFusion::k_init(float curv)
{
    const std::int32_t N = cfg_.n_particles;
    k_.resize(static_cast<std::size_t>(N));
    std::normal_distribution<float> nd(curv, cfg_.meas_noise_curv_path); // misra-0-1-1-observed-object
    for (auto& p : k_) { p.curv = nd(rng_); p.log_w = 0.f; }
    k_init_ = true;
}

void LateralFusion::k_predict(float dt)
{
    std::normal_distribution<float> nd(0.f, cfg_.proc_noise_curv * std::sqrt(dt / cfg_.dt_s)); // misra-0-1-1-observed-object
    for (auto& p : k_) {
        p.curv += nd(rng_);
    }
}

void LateralFusion::k_update(float meas, float noise)
{
    for (auto& p : k_) {
        p.log_w += gauss_loglik(meas, p.curv, noise);
    }
}

float LateralFusion::k_eff_n() const
{
    const auto w = linear_weights(k_); // misra-0-1-1-observed-object
    float ss = 0.f; // misra-0-1-1-observed-object
    for (auto wi : w) {
        ss += wi * wi;
    }
    return 1.f / (ss + 1e-12f);
}

void LateralFusion::k_resample() { systematic_resample(k_); }

// ─── Shared helpers ────────────────────────────────────────────────────────────

float LateralFusion::gauss_loglik(float z, float mean, float sigma)
{
    const float d = z - mean;
    return -0.5f * (d / sigma) * (d / sigma);
}

// Log-sum-exp stable weight normalisation
template<typename P>
std::vector<float> LateralFusion::linear_weights(const std::vector<P>& ps) const
{
    const std::size_t N = ps.size();
    float max_lw = ps[0].log_w;
    for (const auto& p : ps) {
        max_lw = std::max(max_lw, p.log_w);
    }

    // N = particle count <= MAX_PARTICLES (checked in the constructor).
    std::vector<float> w(N); // misra-21-6-1-cycle-alloc
    float sum = 0.f;
    for (std::size_t i = 0; i < N; ++i) { // misra-9-5-1-size-t-counter
        w[i] = std::exp(ps[i].log_w - max_lw);
        sum  += w[i];
    }
    if (sum < 1e-12f) {
        std::fill(w.begin(), w.end(), 1.f / static_cast<float>(N));
    } else {
        static_cast<void>(std::transform(w.begin(), w.end(), w.begin(), [sum](float wi) { return wi / sum; }));
    }
    return w;
}

// Systematic resampling step: from index j, advance while cs[j] < thr, stopping at the last index.
std::size_t LateralFusion::next_resample_index(const std::vector<float>& cs, std::size_t j, float thr)
{
    const std::size_t n = cs.size();
    if (n < 1U) return j;
    const std::size_t last = n - 1U;
    std::size_t k = j;
    while ((k < last) && (cs[k] < thr)) {
        ++k; // misra-8-20-1-size-bounded-increment
    }
    return k;
}

// Systematic resampling — preserves diversity, O(N)
template<typename P>
void LateralFusion::systematic_resample(std::vector<P>& particles)
{
    const std::size_t N = particles.size();
    if (N == 0U) return;

    const auto w = linear_weights(particles); // misra-0-1-1-observed-object
    // Resampling buffers hold N <= MAX_PARTICLES elements (checked in the constructor).
    std::vector<float> cs(N); // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    static_cast<void>(std::partial_sum(w.begin(), w.end(), cs.begin()));

    std::vector<P> np; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    np.reserve(N);
    std::uniform_real_distribution<float> u(0.f, 1.f / static_cast<float>(N));
    const float u0 = u(rng_);
    std::size_t j = 0U;
    for (std::size_t i = 0U; i < N; ++i) { // misra-9-5-1-size-t-counter
        const float thr = u0 + (static_cast<float>(i) / static_cast<float>(N));
        j = next_resample_index(cs, j, thr);
        P pnew = particles[j];
        pnew.log_w = 0.f;
        np.push_back(pnew);
    }
    particles = std::move(np);
}

}  // namespace visionpilot::fusion
