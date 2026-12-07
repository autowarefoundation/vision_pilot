#include <fusion/longitudinal_fusion.hpp>
#include "fusion_format.hpp"
#include <logging/logger.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace visionpilot::fusion {

// ─── Construction ─────────────────────────────────────────────────────────────

LongitudinalFusion::LongitudinalFusion()
    : LongitudinalFusion(Config{})
{}

LongitudinalFusion::LongitudinalFusion(Config cfg)
    : cfg_(cfg)
    , rng_(static_cast<std::mt19937::result_type>(std::random_device{}())) // misra-21-6-1-startup-alloc
// Member containers are constructed here, once at start-up.
// codeql::misra_deviation_next_line(misra-21-6-1-startup-alloc)
{
    if ((cfg_.n_particles < 10) || (cfg_.n_particles > MAX_PARTICLES)) {
        throw std::invalid_argument("LongitudinalFusion: n_particles must be in [10, MAX_PARTICLES]");
    }
    particles_.reserve(static_cast<std::size_t>(cfg_.n_particles));
}

// ─── Public API ───────────────────────────────────────────────────────────────

void LongitudinalFusion::reset()
{
    particles_.clear();
    initialised_ = false;
}

CIPOFusionEstimate LongitudinalFusion::update(
    const models::AutoDriveOutput& autodrive,
    const models::AutoSpeedOutput& autospeed,
    const cv::Mat& /*preprocessed_frame*/,
    float dt_s)
{
    // ── Step 2: AutoSpeed → world distance via homography ────────────────────
    CIPOFusionEstimate est;
    Meas cipo_raw;
    if (autospeed.valid) {
        const auto sel = select_cipo(autospeed.detections); // misra-0-1-1-observed-object
        cipo_raw            = sel.meas;
        est.cut_in_detected = sel.cut_in;
        if (cipo_raw.valid) {
            est.cipo_raw_found  = true;
            est.cipo_raw_dist_m = cipo_raw.distance_m;
        }
    }

    // ── Step 3: AutoDrive distance (gated by CIPO probability) ───────────────
    static constexpr float D_MAX         = 150.f;
    static constexpr float CIPO_PROB_MIN = 0.40f;  // below this → AD doesn't confirm CIPO

    const bool ad_cipo_confirmed = autodrive.valid &&
                                   (autodrive.flag_prob >= CIPO_PROB_MIN);
    const bool autospeed_cipo_confirmed = cipo_raw.valid;

    // If neither network confirms a CIPO target, report max distance and
    // reset the particle filter so we start fresh when a target reappears.
    if (!ad_cipo_confirmed && !autospeed_cipo_confirmed) {
        if (initialised_) {
            logging::info("[Fusion] No CIPO confirmed (AD={:.0}%  AS=none) — reset to {:.0} m",
                    autodrive.valid ? (autodrive.flag_prob * 100.f) : 0.f, D_MAX);
            reset();
        }
        est.valid      = true;
        est.distance_m = D_MAX;
        return est;
    }

    Meas ad_meas;
    if (ad_cipo_confirmed) {
        ad_meas.distance_m = D_MAX * (1.f - autodrive.dist_normalized);
        const float p      = std::clamp(autodrive.flag_prob, 0.f, 1.f);
        ad_meas.stddev_m   = cfg_.autodrive_noise_min_m +
                             ((cfg_.autodrive_noise_m - cfg_.autodrive_noise_min_m) * (1.f - p));
        ad_meas.valid      = true;
    }

    // ── Step 4: Particle filter ───────────────────────────────────────────────
    const float dt = (dt_s > 1e-6f) ? dt_s : cfg_.dt_s;

    if (!initialised_) {
        if (ad_meas.valid) {
            init_from(ad_meas.distance_m, ad_meas.stddev_m);
        } else if (cipo_raw.valid) {
            init_from(cipo_raw.distance_m, cfg_.cipo_noise_m);
        } else {
            return est;
        }
        initialised_ = true;
    } else {
        predict(dt);

        float cloud_mean = 0.f; // misra-0-1-1-observed-object
        for (const auto& p : particles_) {
            cloud_mean += p.distance_m;
        }
        if (!particles_.empty()) {
            cloud_mean /= static_cast<float>(particles_.size());
        }

        const float gate = cfg_.reset_gate_m;

        if (cipo_raw.valid &&
            (std::abs(cipo_raw.distance_m - cloud_mean) > gate)) {
            logging::info("[Fusion] Target change — reinit {:.1}→{:.1} m (CIPO)  gate={:.1}",
                    cloud_mean, cipo_raw.distance_m, gate);
            init_from(cipo_raw.distance_m, cfg_.cipo_noise_m);
        } else if (ad_meas.valid &&
                   ((ad_meas.distance_m - cloud_mean) > gate)) {
            logging::info("[Fusion] Cut-out — reinit {:.1}→{:.1} m (AD)  gate={:.1}",
                    cloud_mean, ad_meas.distance_m, gate);
            init_from(ad_meas.distance_m, ad_meas.stddev_m);
        } else {
            // Same target: the weight update below refines the cloud.
        }
    }

    weight_update(ad_meas, cipo_raw);
    if (effective_n() < (0.5f * static_cast<float>(cfg_.n_particles))) {
        resample();
    }

    // ── Step 5: Posterior mean — weighted particle average (MRPT getMean style) ─
    // Both distance and velocity come directly from the particle ensemble.
    // No EMA, no finite difference, no deadband needed.
    const auto w = linear_weights(); // misra-0-1-1-observed-object
    const auto N = particles_.size();
    float mean_d = 0.f;
    float mean_v = 0.f;
    for (std::size_t i = 0; i < N; ++i) { // misra-9-5-1-size-t-counter
        mean_d += w[i] * particles_[i].distance_m;
        mean_v += w[i] * particles_[i].velocity_ms;
    }
    float var_d = 0.f;
    for (std::size_t i = 0; i < N; ++i) { // misra-9-5-1-size-t-counter
        const float dd = particles_[i].distance_m - mean_d;
        var_d += w[i] * dd * dd;
    }

    est.valid             = true;
    est.distance_m        = mean_d;
    est.velocity_ms       = mean_v;
    est.distance_stddev_m = std::sqrt(std::max(0.f, var_d));

    // ── Step 7: Debug log ─────────────────────────────────────────────────────
    if (cfg_.debug) {
        using detail::fmt_fixed;
        const float ad_pct = autodrive.valid ? (autodrive.flag_prob * 100.f) : 0.f;
        // Only with cfg_.debug: one line of fixed text and a fixed number of fmt_fixed() fields.
        std::ostringstream os; // misra-21-6-1-cycle-alloc
        os << "[Fusion] AD=";
        if (ad_meas.valid) {
            os << fmt_fixed(ad_meas.distance_m, 1) << " m (p=" << fmt_fixed(ad_pct, 0)
               << "% σ=" << fmt_fixed(ad_meas.stddev_m, 1) << "m)";
        } else {
            os << "(p=" << fmt_fixed(ad_pct, 0) << "% < " << fmt_fixed(CIPO_PROB_MIN * 100.f, 0) << "%)";
        }
        os << " | CIPO=";
        if (cipo_raw.valid) {
            os << fmt_fixed(cipo_raw.distance_m, 1) << " m";
        } else {
            os << "(none)";
        }
        os << (est.cut_in_detected ? " [CUT-IN]" : "")
           << " | Fused=" << fmt_fixed(est.distance_m, 1) << " m  v=" << fmt_fixed(est.velocity_ms, 2)
           << " m/s  ±" << fmt_fixed(est.distance_stddev_m, 1) << " m";
        logging::info("{}", os.str());
    }

    return est;
}

// ─── Homography projection ────────────────────────────────────────────────────

float LongitudinalFusion::project_dist(const cv::Mat& H, float ux, float uy)
{
    // Single-point buffers for cv::perspectiveTransform.
    std::vector<cv::Point2f> src = {cv::Point2f(ux, uy)}; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    std::vector<cv::Point2f> dst; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    cv::perspectiveTransform(src, dst, H);
    return std::sqrt((dst[0].x * dst[0].x) + (dst[0].y * dst[0].y));
}

// Find the closest Level 1 and closest Level 2 detection.
// If Level 2 is closer than Level 1 → cut-in: fuse the Level 2 distance.
// Otherwise fuse the closest Level 1.
// class_id == 1: CIPO Level 1 (straight ahead, same lane)
// class_id == 2: CIPO Level 2 (adjacent lane, potential cut-in)
LongitudinalFusion::CIPOSelection
LongitudinalFusion::select_cipo(const std::vector<models::Detection>& dets) const
{
    float best_l1 = std::numeric_limits<float>::max(); // misra-0-1-1-observed-object
    float best_l2 = std::numeric_limits<float>::max(); // misra-0-1-1-observed-object

    for (const auto& d : dets) {
        if ((d.class_id != 1) && (d.class_id != 2)) {
            continue;
        }
        const float cx   = (d.x1 + d.x2) * 0.5f;
        const float dist = project_dist(H_, cx, d.y2);
        if (cfg_.debug) {
            logging::info("[CIPO-DBG] cls={}  bbox=({:.0},{:.0},{:.0},{:.0})  bottom-center=({:.0},{:.0}) → {:.1} m",
                    d.class_id, d.x1, d.y1, d.x2, d.y2, cx, d.y2, dist);
        }
        if ((d.class_id == 1) && (dist < best_l1)) {
            best_l1 = dist;
        }
        if ((d.class_id == 2) && (dist < best_l2)) {
            best_l2 = dist;
        }
    }

    CIPOSelection sel;
    sel.meas.stddev_m = cfg_.cipo_noise_m;

    const bool have_l1 = best_l1 < std::numeric_limits<float>::max();
    const bool have_l2 = best_l2 < std::numeric_limits<float>::max();

    if (have_l2 && have_l1 && (best_l2 < best_l1)) {
        sel.meas.distance_m = best_l2;
        sel.meas.valid      = true;
        sel.cut_in          = true;
    } else if (have_l1) {
        sel.meas.distance_m = best_l1;
        sel.meas.valid      = true;
    } else {
        // No CIPO box: sel.meas stays invalid.
    }
    return sel;
}

// ─── Particle filter internals ────────────────────────────────────────────────

void LongitudinalFusion::init_from(float dist_m, float stddev_m)
{
    particles_.resize(static_cast<std::size_t>(cfg_.n_particles));
    std::normal_distribution<float> nd(dist_m, stddev_m); // misra-0-1-1-observed-object
    std::normal_distribution<float> nv(0.f, 2.f); // misra-0-1-1-observed-object
    for (auto& p : particles_) {
        p.distance_m  = std::clamp(nd(rng_), 0.f, cfg_.d_max_m);
        p.velocity_ms = nv(rng_);
        p.log_w       = 0.f;
    }
}

void LongitudinalFusion::predict(float dt_s)
{
    std::normal_distribution<float> nd(0.f, cfg_.process_noise_dist_m); // misra-0-1-1-observed-object
    std::normal_distribution<float> nv(0.f, cfg_.process_noise_vel_ms); // misra-0-1-1-observed-object
    for (auto& p : particles_) {
        p.distance_m  = std::clamp(p.distance_m + (p.velocity_ms * dt_s) + nd(rng_), 0.f, cfg_.d_max_m);
        p.velocity_ms = p.velocity_ms + nv(rng_);
    }
}

float LongitudinalFusion::gaussian_loglik(float z, float mean, float sigma)
{
    const float d = z - mean;
    return -0.5f * (d / sigma) * (d / sigma);
}

void LongitudinalFusion::weight_update(const Meas& ad, const Meas& cipo_raw)
{
    for (auto& p : particles_) {
        if (ad.valid) {
            p.log_w += gaussian_loglik(ad.distance_m, p.distance_m, ad.stddev_m);
        }
        if (cipo_raw.valid) {
            p.log_w += gaussian_loglik(cipo_raw.distance_m, p.distance_m, cipo_raw.stddev_m);
        }
    }
}

std::vector<float> LongitudinalFusion::linear_weights() const
{
    const std::size_t N = particles_.size();
    float max_lw = particles_[0].log_w;
    for (const auto& p : particles_) {
        max_lw = std::max(max_lw, p.log_w);
    }

    // N = particle count <= MAX_PARTICLES (checked in the constructor).
    std::vector<float> w(N); // misra-21-6-1-cycle-alloc
    float sum = 0.f;
    for (std::size_t i = 0; i < N; ++i) { // misra-9-5-1-size-t-counter
        w[i] = std::exp(particles_[i].log_w - max_lw);
        sum  += w[i];
    }
    if (sum < 1e-12f) {
        std::fill(w.begin(), w.end(), 1.f / static_cast<float>(N));
    } else {
        static_cast<void>(std::transform(w.begin(), w.end(), w.begin(), [sum](float wi) { return wi / sum; }));
    }
    return w;
}

float LongitudinalFusion::effective_n() const
{
    const auto w = linear_weights(); // misra-0-1-1-observed-object
    float ss = 0.f; // misra-0-1-1-observed-object
    for (auto wi : w) {
        ss += wi * wi;
    }
    return 1.f / (ss + 1e-12f);
}

void LongitudinalFusion::resample()
{
    const std::size_t N = particles_.size();
    if (N == 0U) {
        return;
    }

    const auto w = linear_weights(); // misra-0-1-1-observed-object
    // Resampling buffers hold N <= MAX_PARTICLES elements (checked in the constructor).
    std::vector<float> cs(N); // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    static_cast<void>(std::partial_sum(w.begin(), w.end(), cs.begin()));

    std::vector<Particle> np; // misra-0-1-1-observed-object misra-21-6-1-cycle-alloc
    np.reserve(N);
    std::uniform_real_distribution<float> u(0.f, 1.f / static_cast<float>(N));
    const float u0 = u(rng_);
    std::size_t j = 0U;
    for (std::size_t i = 0U; i < N; ++i) { // misra-9-5-1-size-t-counter
        const float thr = u0 + (static_cast<float>(i) / static_cast<float>(N));
        while (((j + 1U) < N) && (cs[j] < thr)) {
            ++j; // misra-8-20-1-size-bounded-increment
        }
        np.push_back({particles_[j].distance_m, particles_[j].velocity_ms, 0.f});
    }
    particles_ = std::move(np);
}

}  // namespace visionpilot::fusion
