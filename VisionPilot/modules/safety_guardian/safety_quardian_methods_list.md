# safety_guardian — Method Inventory #Draft

Sub-modules: `fusion` (namespace `visionpilot::fusion`), `planning` (namespace `planning`).
Source: headers in `include/` plus definitions in `src/`. Constructors are listed as methods.
Plain data structs (no member functions) are listed under "Types" for context.

---

## 1. fusion

### 1.1 `LateralFusion` — `fusion/include/fusion/lateral_fusion.hpp`

**Public**
| Signature | Notes |
|---|---|
| `LateralFusion()` | Delegates to `LateralFusion(Config{})` |
| `explicit LateralFusion(Config cfg)` | Throws `std::invalid_argument` if `n_particles < 10` |
| `LateralFusionEstimate update(const models::AutoSteerOutput& steer, const models::AutoDriveOutput& drive, float dt_s = -1.f)` | Per-frame lateral pipeline |
| `void reset()` | Clears both particle filters |
| `void set_H(const cv::Mat& H)` | Inline; overrides projection homography |

**Protected:** none

**Private**
| Signature | Kind | Group |
|---|---|---|
| `std::vector<WorldPt> project_waypoints(const models::AutoSteerOutput& steer) const` | const | Path processing |
| `PathParams fit_ransac(const std::vector<WorldPt>& pts) const` | const | Path processing |
| `static PathParams fit_quadratic(const std::vector<WorldPt>& pts, float curv_x_min_m, float curv_x_max_m)` | static | Path processing |
| `static float eval_quad(float a, float b, float c, float x)` | static | Path processing |
| `static float curvature_at_x(float a, float b, float x)` | static | Path processing |
| `static float sample_path_curvature(const std::vector<WorldPt>& pts, float a, float b, float x_min_m, float x_max_m)` | static | Path processing |
| `static std::pair<float,float> project_world(const cv::Mat& H, float u, float v)` | static | Path processing |
| `void cy_predict(float dt)` | | CTE/Yaw PF |
| `void cy_update(float meas_cte, float noise_cte, float meas_yaw, float noise_yaw)` | | CTE/Yaw PF |
| `void cy_resample()` | | CTE/Yaw PF |
| `float cy_eff_n() const` | const | CTE/Yaw PF |
| `void cy_init(float cte, float yaw)` | | CTE/Yaw PF |
| `void k_predict(float dt)` | | Curvature PF |
| `void k_update(float meas, float noise)` | | Curvature PF |
| `void k_resample()` | | Curvature PF |
| `float k_eff_n() const` | const | Curvature PF |
| `void k_init(float curv)` | | Curvature PF |
| `static float gauss_loglik(float z, float mean, float sigma)` | static | Shared helper |
| `template<typename P> std::vector<float> linear_weights(const std::vector<P>& ps) const` | template, const | Shared helper |
| `template<typename P> void systematic_resample(std::vector<P>& particles)` | template | Shared helper |

Types: `Config` (public), `WorldPt`, `PathParams`, `CYParticle`, `KParticle` (private); output `LateralFusionEstimate` (namespace scope).

### 1.2 `LongitudinalFusion` — `fusion/include/fusion/longitudinal_fusion.hpp`

**Public**
| Signature | Notes |
|---|---|
| `LongitudinalFusion()` | Delegates to `LongitudinalFusion(Config{})` |
| `explicit LongitudinalFusion(Config cfg)` | Throws `std::invalid_argument` if `n_particles < 10` |
| `CIPOFusionEstimate update(const models::AutoDriveOutput& autodrive, const models::AutoSpeedOutput& autospeed, const cv::Mat& preprocessed_frame, float dt_s = 0.f)` | Per-frame CIPO estimation |
| `void reset()` | Clears particles |
| `const Config& config() const&` | Inline accessor (lvalue only) |
| `const Config& config() const&& = delete` | Deleted; prevents reference into a temporary |
| `void set_H(const cv::Mat& H)` | Inline; overrides projection homography |

**Protected:** none

**Private**
| Signature | Kind |
|---|---|
| `CIPOSelection select_cipo(const std::vector<models::Detection>& dets) const` | const |
| `static float project_dist(const cv::Mat& H, float ux, float uy)` | static |
| `void init_from(float dist_m, float stddev_m)` | |
| `void predict(float dt_s)` | |
| `void weight_update(const Meas& ad, const Meas& cipo_raw)` | |
| `std::vector<float> linear_weights() const` | const |
| `float effective_n() const` | const |
| `void resample()` | |
| `static float gaussian_loglik(float z, float mean, float sigma)` | static |

Types: `Config` (public), `Particle`, `Meas`, `CIPOSelection` (private); output `CIPOFusionEstimate` (namespace scope).

### 1.3 Free functions — `fusion/src/fusion_format.hpp` (internal header)
| Signature | Namespace |
|---|---|
| `inline std::string fmt_fixed(float value, std::int32_t precision)` | `visionpilot::fusion::detail` |

---

## 2. planning

### 2.1 `Planner` — `planning/include/planning/planning.hpp`

**Public**
| Signature | Notes |
|---|---|
| `Planner(double speed_limit, double Lf)` | Not `explicit` (two params) |
| `Plan compute_plan(double cte, double epsi, double kappa, double ego_v, bool has_cipo, double cipo_v, double cipo_distance)` | Returns `{acceleration, steering sequence}` |

**Protected:** none
**Private:** none (data members only: `L_`, `longitudinal_planner`, `lateral_planner`, `prev_kappa_`, `dkappa_filt_`, `has_prev_kappa_`)

### 2.2 `LongitudinalPlanner` — `planning/include/planning/longitudinal_planning.hpp`

**Public**
| Signature | Notes |
|---|---|
| `explicit LongitudinalPlanner(const Config& config)` | Throws if `speed_limit` is not finite and > 0 |
| `double compute_acceleration(double kappa, double ego_v, bool has_cipo, double cipo_v, double cipo_distance)` | |

**Protected:** none
**Private:** none (data member `config_`)
Types: `Config` (public).

### 2.3 `LateralPlanner` — `planning/include/planning/lateral_planning.hpp`

**Public**
| Signature | Notes |
|---|---|
| `std::vector<double> compute_steering(double L, const Eigen::VectorXd& state, const Eigen::VectorXd& v_schedule, const Eigen::VectorXd& kappa_schedule)` | MPC solve (CppAD/Ipopt) |
| *(implicit default constructor)* | |

**Protected:** none
**Private:** none (data member `options_`)

### 2.4 `FG_eval` — `planning/src/lateral_planning.cpp` (anonymous namespace, file-local)

**Public**
| Signature | Notes |
|---|---|
| `FG_eval(double L, double ds, VectorXd v_sched, VectorXd kappa_sched)` | |
| `void operator()(ADvector& fg, const ADvector& vars)` | Cost and constraint evaluation for Ipopt |

**Protected / Private:** none (all data members public: `L_`, `ds_`, `v_schedule`, `kappa_schedule`)

### 2.5 Free functions
None. `config.hpp` holds only constants (`DS`, `dt`, `N`).

---

## Summary
| Sub-module | Class | Public | Protected | Private |
|---|---|---|---|---|
| fusion | LateralFusion | 5 | 0 | 20 |
| fusion | LongitudinalFusion | 7 (1 deleted) | 0 | 9 |
| fusion | (free) `detail::fmt_fixed` | 1 | — | — |
| planning | Planner | 2 | 0 | 0 |
| planning | LongitudinalPlanner | 2 | 0 | 0 |
| planning | LateralPlanner | 1 (+implicit ctor) | 0 | 0 |
| planning | FG_eval (file-local) | 2 | 0 | 0 |

No class in safety_guardian declares protected members.
