#pragma once
// The interior-point method over W lanes. It follows IPOPT's default algorithm (Waechter and Biegler, Math. Program.
// 106, 2006): monotone barrier parameter, filter line search with second-order corrections and a watchdog, inertia
// correction, gradient-based scaling, restoration phase. Comments name the paper's or IPOPT's quantities where the code
// uses them.
//
// Each lane has its own problem and its own iteration. Every round evaluates, assembles and factorizes all lanes at
// once. A lane whose matrix has the wrong inertia keeps its iterate and comes back with a larger perturbation in the
// next round while the others go on. Nothing a lane computes depends on the other lanes.
//
// Inequality rows have a slack, g(x) - s = 0 with s within the row's bounds. Slack steps and their multipliers are
// eliminated (condensed_kkt.hpp). A lane in the restoration phase minimizes rho sum(n + p) + sqrt(mu)/2 |D (x - xr)|^2
// subject to g(x) + n - p = s and n, p >= 0; the steps of n and p are eliminated too, so that its linear system has the
// same pattern with other diagonals.

#include "batch/evaluator.hpp"
#include "batch/lane_ldlt.hpp"
#include "batch/lane_worker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace smf::batch {

/// Sum of the logarithms of many positive numbers, with one logarithm in the end.
template <int W> class LogSum {
public:
    SMF_BATCH_INLINE void add(Vec<W> x) {
        mantissa_ = mantissa_ * mantissa(x);
        exponent_ = exponent_ + exponent(x);
        if (--left_ == 0) {
            exponent_ = exponent_ + exponent(mantissa_);
            mantissa_ = mantissa(mantissa_);
            left_ = kBeforeOverflow;
        }
    }
    Vec<W> get() const { return log(mantissa_) + Vec<W>(0.69314718055994530942) * exponent_; }

private:
    static constexpr int kBeforeOverflow = 1000; // every mantissa is below 2
    Vec<W> mantissa_ = 1.0, exponent_ = 0.0;
    int left_ = kBeforeOverflow;
};

template <int W> class LaneSolver final : public LaneWorker {
public:
    LaneSolver(const Model &model, const CondensedKkt &kkt, const Options &options);
    void run(Work &work) override;

private:
    using T = Vec<W>;
    using M = Mask<W>;
    using Array = AlignedArray;
    using Clock = std::chrono::steady_clock;

    // ---------------------------------------------------------------- constants (IPOPT's defaults unless noted)
    static constexpr double kShift = 1e-8;                              ///< added to the factorized diagonal; own value
    static constexpr double kRefineTarget = 1e-10, kRefineLimit = 1e-5; ///< residual ratios to reach and to accept
    static constexpr int kMaxRefinements = 10;
    static constexpr double kRho = 1000.0;   ///< weight of n and p
    static constexpr double kDamping = 1e-5; ///< kappa_d, for variables with one bound
    static constexpr double kSigma = 1e10;   ///< kappa_sigma, range of z * distance / mu
    static constexpr double kGammaTheta = 1e-5, kGammaPhi = 1e-8, kEta = 1e-8, kThetaPower = 1.1, kPhiPower = 2.3;
    static constexpr double kEpsilon = std::numeric_limits<double>::epsilon(), kTiny = 1e-300;
    static constexpr double kAcceptable = 1e-6;
    static constexpr int kAcceptableCount = 15;

    // ---------------------------------------------------------------- state
    enum class Phase {
        Empty,
        Scale,       ///< new problem at its given start: compute the scaling factors
        Multipliers, ///< at the start within the bounds: compute the first multipliers
        Iterate,
        Refactor, ///< wrong inertia: same iterate, larger perturbation dw
    };
    struct FilterEntry {
        double phi, theta;
    };
    using Filter = std::vector<FilterEntry>;

    /// What the lane's regular problem needs again after its restoration phase.
    struct Outer {
        double mu = 0, tau = 0, dw_last = 0, theta_max = 0, theta_min = 0, theta = 0, phi = 0, violation = 0;
        Filter filter;
        int filter_resets = 0, filter_rejections = 0, acceptable = 0;
        bool last_by_filter = false;
        std::vector<double> data; ///< bound multipliers and distances
    };
    /// Terms of the barrier function at one point, besides f. The last five are those of the restoration phase, where
    /// raw_theta and raw_violation are the sum and the maximum of the violation without n and p.
    struct Terms {
        double logs = 0, single = 0, np_sum = 0, np_logs = 0, prox = 0, raw_theta = 0, raw_violation = 0;
    };
    /// Where the watchdog started.
    struct Watchdog {
        bool on = false;
        int short_steps = 0, trials = 0;
        double alpha = 0, theta = 0, phi = 0, slope = 0, f = 0;
        Terms terms;
        std::vector<double> data;
    };
    /// The last point at the acceptable level.
    struct Kept {
        bool any = false;
        double f = 0;
        std::vector<double> data;
    };
    struct Lane {
        Phase phase = Phase::Empty;
        int problem = -1;
        bool cancelled = false; ///< another lane has solved this problem
        bool fresh = true;      ///< loaded during this round: nothing has been evaluated for it
        Result result;

        double tolerance = 0, mu = 0.1, tau = 0.99;
        double dw = 0, dw_last = 0; ///< perturbation of the Hessian: current, and last one that was needed
        bool relaxed = false;       ///< this step solves J dx - kShift dy = -c (dependent equality rows)
        int relaxed_steps = 0;
        double theta_max = -1, theta_min = -1;
        Filter filter;
        int filter_resets = 0, filter_rejections = 0;
        bool last_by_filter = false; ///< the last rejected point failed on the filter, not on the current point
        int acceptable = 0;          ///< iterations in a row at the acceptable level
        bool tiny_last = false, tiny_twice = false;
        Kept kept;
        Watchdog watchdog;

        // Line search.
        bool accepted = false, tiny = false;
        bool correcting = false;    ///< the trial point uses the second-order direction
        bool restored = false;      ///< the watchdog went back: the Jacobian belongs to another point
        bool new_direction = false; ///< the direction has changed since the start of the line search
        int steps = 0, corrections = 0;
        double alpha = 0, alpha_max = 0, alpha_min = 0, alpha_test = 0, alpha_correction = 0, correction_theta = 0;
        double theta = 0, phi = 0, slope = 0; ///< violation, barrier function and its slope at the reference point

        // Restoration.
        bool restoration = false, first_restoration = false, soft = false;
        int soft_steps = 0;
        Outer outer;
    };

    const Model &m_;
    const CondensedKkt &kkt_;
    const Options options_;
    Evaluator<W> functions_;
    LaneLdlt<W> ldlt_;
    Lane lanes_[W];
    const int nx, nc, nd, nr, nj, nh; ///< free variables, equality rows, inequality rows, all rows, entries of J and H

    // Entry k of lane w is at [k * W + w] in all of these. Names: x variables, s slacks, y row multipliers; for the
    // bounds of x and s: l lower, u upper, with z.. multiplier, b.. bound, d.. distance to it.
    Array x, s, y, zxl, zxu, zsl, zsu, bxl, bxu, bsl, bsu, dxl, dxu, dsl, dsu;
    Array params, f_scale, row_scale, row_unscale, eq_value;
    Array f, g, grad, jac, hess; ///< scaled; g without the value an equality row should have
    Array phi_x, phi_s;          ///< gradient of the barrier function (before: of the Lagrangian)
    Array rhs_x, rhs_s, rhs_y, sigma_x, sigma_s;
    Array row_weight, row_inverse, row_rhs;    ///< condensed inequality rows
    Array matrix, reduced, reduced_next, work; ///< the condensed system
    Array step_x, step_s, step_y, res_x, res_s, res_y;
    Array cor_x, cor_s, cor_y, cor_rhs; ///< second-order direction and its right-hand side
    Array trial_x, trial_s, trial_f, trial_g;
    // Restoration: n and p, multipliers, steps, right-hand sides, reciprocal of their diagonals; elastic: what they add
    // to the diagonal of the rows; row_diag: the factorized one.
    Array n, p, zn, zp, step_n, step_p, cor_n, cor_p, trial_n, trial_p, rhs_n, rhs_p, inv_n, inv_p, elastic, row_diag;
    Array ref_x, ref_weight; ///< xr and D^2
    Array f_weight, test_grad, test_jac, test_weight, test_mult;

    bool in_restoration_[W] = {}, any_restoration_ = false, any_elastic_ = false;
    alignas(64) double mu_[W], alpha_[W], z_ratio_[W];
    alignas(64) double trial_theta_[W];
    Terms terms_[W], trial_terms_[W];

    /// Inequality rows with the same kinds of bounds. lower, upper: place of the first one's bounds, or -1.
    struct Segment {
        int begin, end, lower, upper;
    };
    std::vector<Segment> segments_;
    std::vector<int> xl_only_, xu_only_, sl_only_, su_only_; ///< bounds whose variable has none on the other side
    std::vector<double> saved_, keep_x_, keep_s_, keep_n_, keep_p_, error_x_, error_s_;

    Work *work_ = nullptr;
    std::vector<char> solved_;
    std::vector<int> starts_, tries_, again_;

    // ---------------------------------------------------------------- access
    static SMF_BATCH_INLINE T get(const Array &a, int k) { return T::load(a.data() + static_cast<std::size_t>(k) * W); }
    static SMF_BATCH_INLINE void put(const Array &a, int k, T v) {
        v.store(a.data() + static_cast<std::size_t>(k) * W);
    }
    static SMF_BATCH_INLINE double &at(const Array &a, int k, int w) {
        return a.data()[static_cast<std::size_t>(k) * W + static_cast<std::size_t>(w)];
    }
    static int count(const std::vector<int> &v) { return static_cast<int>(v.size()); }
    static double seconds(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    }
    /// Adds the time since the last call to `sum`.
    struct Lap {
        Clock::time_point last = Clock::now();
        void operator()(double &sum) {
            const auto t = Clock::now();
            sum += seconds(last, t);
            last = t;
        }
    };

    /// fn<has a lower bound, has an upper bound>(row, place of the lower bound, place of the upper bound), for all
    /// inequality rows.
    template <class F> SMF_BATCH_INLINE void each_row(F &&fn) const {
        for (const Segment &q : segments_) {
            const int l = q.lower - q.begin, u = q.upper - q.begin;
            if (q.lower >= 0 && q.upper >= 0)
                for (int i = q.begin; i < q.end; ++i) fn.template operator()<true, true>(i, i + l, i + u);
            else if (q.lower >= 0)
                for (int i = q.begin; i < q.end; ++i) fn.template operator()<true, false>(i, i + l, 0);
            else if (q.upper >= 0)
                for (int i = q.begin; i < q.end; ++i) fn.template operator()<false, true>(i, 0, i + u);
            else
                for (int i = q.begin; i < q.end; ++i) fn.template operator()<false, false>(i, 0, 0);
        }
    }
    /// fn(multiplier, distance, step of the distance, distance at the trial point) for every bound of lane w.
    template <class F> void each_bound(int w, F &&fn);
    /// Copies lane w of the arrays to `to` from position `pos` on, or back. Returns the next position.
    std::size_t copy_lane(int w, bool save, std::vector<double> &to, std::initializer_list<const Array *> arrays,
                          std::size_t pos = 0);

    // ---------------------------------------------------------------- problems (lane_solver_setup.hpp)
    void find_segments();
    void take(int w);
    void race(int w);
    void start(int w, int problem);
    void finish(int w, Status status);
    void write_result(int w, Status status);
    void keep_point(int w, bool save);
    void scale(int w);
    void push_inside(const Array &v, const Array &lower, const Array &upper, const std::vector<int> &il,
                     const std::vector<int> &iu, int w);

    // ---------------------------------------------------------------- one round (lane_solver_round.hpp)
    void round();
    void evaluate(bool starting);
    struct Errors {
        T dual, primal, primal_unscaled, y_sum, z_sum, compl_max, compl_min;
    };
    void optimality(Errors &e);
    void distances_x(T &smallest);
    bool move_bounds(T smallest);
    void check(const Errors &e);
    void build_system();
    template <bool ELASTIC> void build_rows(T mu, T dw);
    void multiplier_system(int w);
    void terms_at_start();
    void regularize(int w);
    void relax_rows(const bool *on, double *ratio);

    // ---------------------------------------------------------------- linear systems (lane_solver_linear.hpp)
    void solve(const bool *on, bool ready, const Array &b, const Array &px, const Array &ps, const Array &py,
               const Array &pn, const Array &pp, double *ratio);
    template <bool ELASTIC>
    void solve_with(const bool *on, bool ready, const Array &b, const Array &px, const Array &ps, const Array &py,
                    const Array &pn, const Array &pp, double *ratio);
    template <bool ELASTIC> SMF_BATCH_INLINE T row_rhs_of(const Array &b, int k) const {
        T q = get(b, k);
        if constexpr (ELASTIC) q = q - get(rhs_n, k) * get(inv_n, k) + get(rhs_p, k) * get(inv_p, k);
        return q;
    }
    template <bool ELASTIC, bool FIRST>
    void refine(const bool *go, const Array &b, const Array &px, const Array &ps, const Array &py, T &largest,
                double *ratio);

    // ---------------------------------------------------------------- line search (lane_solver_search.hpp)
    void line_search(const bool *on);
    void longest_steps(const bool *on, bool *done);
    void try_points(const bool *on, bool *done, bool *correct, bool *first);
    void correct(const bool *want, const bool *first, bool *done);
    template <bool RESTORATION, bool STEP> void trial_values(T alpha, M correcting);
    void max_step(const Array &px, const Array &ps, const Array &pn, const Array &pp, double *alpha) const;
    void commit(const bool *lanes);
    void take_steps(const bool *lanes);
    void accept(const bool *accepted);
    void backtrack(int w, bool *done);
    void go_back(int w, double shorter);
    void snapshot(int w, bool save);
    bool acceptable(Lane &l, double alpha, double theta, double phi);
    double smallest_step(const Lane &l, double slope) const;
    static void add_to_filter(Lane &l) {
        l.filter.push_back({l.phi - kGammaPhi * l.theta, (1.0 - kGammaTheta) * l.theta});
    }
    static bool at_most(double a, double b, double base) { return a - b <= 10.0 * kEpsilon * std::fabs(base); }
    static bool switching(const Lane &l, double alpha) {
        return l.slope < 0.0 && alpha * std::pow(-l.slope, kPhiPower) > std::pow(l.theta, kThetaPower);
    }
    static bool armijo(const Lane &l, double alpha, double phi) {
        return at_most(phi - l.phi, kEta * alpha * l.slope, l.phi);
    }
    static double regular_phi(double mu, double f, const Terms &t) {
        return f - mu * t.logs + kDamping * mu * t.single;
    }
    /// Barrier function of the problem the lane is solving. Not a number where f is not finite, also in the restoration
    /// phase, which does not use f.
    static double phi_of(const Lane &l, double f, const Terms &t) {
        if (!l.restoration) return regular_phi(l.mu, f, t);
        return kRho * t.np_sum + std::sqrt(l.mu) * t.prox - l.mu * (t.logs + t.np_logs) +
               kDamping * l.mu * (t.single + t.np_sum) + 0.0 * f;
    }
    static void set_theta_limits(Lane &l) {
        if (l.theta_max >= 0) return;
        l.theta_max = (l.restoration ? 1e8 : 1e4) * std::max(1.0, l.theta);
        l.theta_min = 1e-4 * std::max(1.0, l.theta);
    }

    // ---------------------------------------------------------------- restoration (lane_solver_restoration.hpp)
    void no_step(int w);
    bool soft_step(int w);
    double primal_dual_error(int w);
    void enter_restoration(int w);
    void leave_restoration(int w);
    void best_np(int w, double mu);
    void reset_np(int w);
    static void clamp_multiplier(double &z, double mu, double distance) {
        const double c = mu / std::max(distance, kTiny);
        z = std::min(std::max(z, c / kSigma), c * kSigma);
    }
};

} // namespace smf::batch

#include "batch/lane_solver_linear.hpp"
#include "batch/lane_solver_restoration.hpp"
#include "batch/lane_solver_round.hpp"
#include "batch/lane_solver_search.hpp"
#include "batch/lane_solver_setup.hpp"

namespace smf::batch {

template <int W>
std::unique_ptr<LaneWorker> make_lane_worker_of(const Model &model, const CondensedKkt &kkt, const Options &options) {
    return std::make_unique<LaneSolver<W>>(model, kkt, options);
}

} // namespace smf::batch
