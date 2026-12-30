#include "smf/refinement.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/solve_pool.hpp"
#include "smf/solver.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace smf {

namespace {

// |v| in long double. std::fabsl is declared by libstdc++ only from GCC 14;
// std::fabs has a long double overload everywhere.
inline long double abs_ld(long double v) noexcept { return std::fabs(v); }

struct NeumaierAcc {
    long double sum = 0.0L;
    long double c = 0.0L;

    void add(long double val) noexcept {
        long double t = sum + val;
        if (abs_ld(sum) >= abs_ld(val)) {
            c += (sum - t) + val;
        } else {
            c += (val - t) + sum;
        }
        sum = t;
    }

    long double result() const noexcept { return sum + c; }
};

using CanonicalSymEntry = RefineEntry;

constexpr double kTargetEtaInf = 1e-10;
constexpr double kTargetOmega = 1e-8;

// r_inf / (a_inf x_inf + b_inf) of finite norms, also where the denominator
// overflows: r / inf = 0 would pass any solution.
double normwise(double r_inf, double a_inf, double x_inf, double b_inf) noexcept {
    const double den = a_inf * x_inf + b_inf;
    if (std::isinf(den)) {
        // Both sides times 2^-1026: no product overflows.
        constexpr double s = 0x1p-512, t = 0x1p-514;
        return r_inf * s * t / ((a_inf * s) * (x_inf * t) + b_inf * s * t);
    }
    if (den > 0.0) return r_inf / den;
    return r_inf == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
}

bool compute_residual_and_backward_error(
    int n,
    int nrhs,
    const std::vector<CanonicalSymEntry> &entries,
    long double norm_A_inf,
    std::span<const double> b,
    std::span<const double> x,
    std::vector<double> &r_out,
    double &eta_inf_out,
    double &omega_out) {
    const double inf = std::numeric_limits<double>::infinity();
    eta_inf_out = 0.0;
    omega_out = 0.0;
    r_out.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs), 0.0);

    for (int rhs = 0; rhs < nrhs; ++rhs) {
        const double *b_col = b.data() + static_cast<std::size_t>(rhs) * n;
        const double *x_col = x.data() + static_cast<std::size_t>(rhs) * n;
        double *r_col = r_out.data() + static_cast<std::size_t>(rhs) * n;

        long double norm_b_inf = 0.0L;
        long double norm_x_inf = 0.0L;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(b_col[i]) || !std::isfinite(x_col[i])) {
                eta_inf_out = inf;
                omega_out = inf;
                return false;
            }
            norm_b_inf = std::max(norm_b_inf, abs_ld(static_cast<long double>(b_col[i])));
            norm_x_inf = std::max(norm_x_inf, abs_ld(static_cast<long double>(x_col[i])));
        }

        std::vector<NeumaierAcc> ax(static_cast<std::size_t>(n));
        std::vector<NeumaierAcc> abs_ax(static_cast<std::size_t>(n));

        for (const auto &e : entries) {
            const std::size_t r = static_cast<std::size_t>(e.row);
            const std::size_t c = static_cast<std::size_t>(e.col);
            const long double v = e.val;
            const long double av = abs_ld(v);
            const long double xc = static_cast<long double>(x_col[c]);
            const long double xr = static_cast<long double>(x_col[r]);
            ax[r].add(v * xc);
            abs_ax[r].add(av * abs_ld(xc));
            if (r != c) {
                ax[c].add(v * xr);
                abs_ax[c].add(av * abs_ld(xr));
            }
        }

        long double col_res_inf = 0.0L;
        long double col_omega = 0.0L;
        for (int i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i);
            const long double bi = static_cast<long double>(b_col[i]);
            const long double res_i = bi - ax[idx].result();
            r_col[i] = static_cast<double>(res_i);
            const long double abs_res = abs_ld(res_i);
            col_res_inf = std::max(col_res_inf, abs_res);

            const long double comp_denom = abs_ax[idx].result() + abs_ld(bi);
            long double om_i = 0.0L;
            if (comp_denom > 0.0L) {
                om_i = abs_res / comp_denom;
            } else if (abs_res == 0.0L) {
                om_i = 0.0L;
            } else {
                eta_inf_out = inf;
                omega_out = inf;
                return false;
            }
            col_omega = std::max(col_omega, om_i);
        }

        const long double eta_denom = norm_A_inf * norm_x_inf + norm_b_inf;
        long double col_eta = 0.0L;
        if (!std::isfinite(eta_denom)) {
            // Only where long double is a double.
            const long double a_inf = std::min<long double>(norm_A_inf, std::numeric_limits<double>::max());
            col_eta = normwise(static_cast<double>(col_res_inf), static_cast<double>(a_inf),
                               static_cast<double>(norm_x_inf), static_cast<double>(norm_b_inf));
        } else if (eta_denom > 0.0L) {
            col_eta = col_res_inf / eta_denom;
        } else if (col_res_inf == 0.0L) {
            col_eta = 0.0L;
        } else {
            eta_inf_out = inf;
            omega_out = inf;
            return false;
        }

        eta_inf_out = std::max(eta_inf_out, static_cast<double>(col_eta));
        omega_out = std::max(omega_out, static_cast<double>(col_omega));
    }

    return std::isfinite(eta_inf_out) && std::isfinite(omega_out);
}

long double norm_inf_of(int n, const std::vector<RefineEntry> &entries) {
    std::vector<NeumaierAcc> row_abs(static_cast<std::size_t>(n));
    for (const auto &e : entries) {
        const long double av = abs_ld(e.val);
        row_abs[static_cast<std::size_t>(e.row)].add(av);
        if (e.row != e.col) {
            row_abs[static_cast<std::size_t>(e.col)].add(av);
        }
    }
    long double norm_A_inf = 0.0L;
    for (int i = 0; i < n; ++i) {
        norm_A_inf = std::max(norm_A_inf, row_abs[static_cast<std::size_t>(i)].result());
    }
    return norm_A_inf;
}

RefinementResult refine_core(int n,
                             const std::vector<RefineEntry> &entries,
                             long double norm_A_inf,
                             const FactorKeep &fkeep,
                             const Control &ctrl,
                             std::span<const double> b,
                             std::span<double> x,
                             int nrhs,
                             SolveWorkspace &ws);

} // namespace

RefinementResult refine(const CscLower &original,
                        const FactorKeep &fkeep,
                        const Control &ctrl,
                        std::span<const double> b,
                        std::span<double> x,
                        int nrhs,
                        SolveWorkspace &ws) {
    const double inf = std::numeric_limits<double>::infinity();
    const int n = static_cast<int>(original.n);
    if (n <= 0 || nrhs <= 0 || original.validate_shape() != ErrorCode::Success) {
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
    }
    const std::size_t total_len = static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs);
    if (b.size() < total_len || x.size() < total_len) {
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
    }

    std::vector<CanonicalSymEntry> raw_entries;
    raw_entries.reserve(original.values.size());
    for (int j = 0; j < n; ++j) {
        for (Int p = original.col_ptr[static_cast<std::size_t>(j)];
             p < original.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const Int i = original.row_idx[static_cast<std::size_t>(p)];
            const double v = original.values[static_cast<std::size_t>(p)];
            if (!std::isfinite(v)) {
                return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
            }
            if (i >= j) {
                raw_entries.push_back({i, j, static_cast<long double>(v)});
            } else {
                raw_entries.push_back({j, i, static_cast<long double>(v)});
            }
        }
    }
    std::sort(raw_entries.begin(), raw_entries.end(), [](const auto &a, const auto &b_e) {
        if (a.col != b_e.col) return a.col < b_e.col;
        return a.row < b_e.row;
    });

    std::vector<CanonicalSymEntry> entries;
    entries.reserve(raw_entries.size());
    for (const auto &e : raw_entries) {
        if (!entries.empty() && entries.back().row == e.row && entries.back().col == e.col) {
            entries.back().val += e.val;
        } else {
            entries.push_back(e);
        }
    }

    return refine_core(n, entries, norm_inf_of(n, entries), fkeep, ctrl, b, x, nrhs, ws);
}

RefinementResult refine(const RefineMatrix &original,
                        const FactorKeep &fkeep,
                        const Control &ctrl,
                        std::span<const double> b,
                        std::span<double> x,
                        int nrhs,
                        SolveWorkspace &ws) {
    const double inf = std::numeric_limits<double>::infinity();
    const int n = static_cast<int>(original.n);
    if (n <= 0 || nrhs <= 0 || !original.finite) {
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
    }
    const std::size_t total_len = static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs);
    if (b.size() < total_len || x.size() < total_len) {
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
    }
    return refine_core(n, original.entries, original.norm_inf, fkeep, ctrl, b, x, nrhs, ws);
}

ErrorCode prepare_refine_matrix(const CscLower &A, RefineMatrix &m) {
    m = RefineMatrix{};
    if (A.n <= 0 || A.validate_shape() != ErrorCode::Success) return ErrorCode::IllegalValue;
    const int n = static_cast<int>(A.n);
    struct Item {
        Int row, col, k;
    };
    std::vector<Item> items;
    items.reserve(A.row_idx.size());
    for (int j = 0; j < n; ++j) {
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)];
             p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const Int i = A.row_idx[static_cast<std::size_t>(p)];
            items.push_back(i >= j ? Item{i, static_cast<Int>(j), p} : Item{static_cast<Int>(j), i, p});
        }
    }
    const auto before = [](const Item &a, const Item &c) {
        return a.col != c.col ? a.col < c.col : a.row < c.row;
    };
    // Clean lower CSC input (rows sorted in every column) is already in this
    // order: the stable sort would leave it as it is, so it is skipped (an
    // O(nnz) check against an O(nnz log nnz) sort of the whole pattern).
    if (!std::is_sorted(items.begin(), items.end(), before))
        std::stable_sort(items.begin(), items.end(), before);
    m.n = A.n;
    m.slot.assign(items.size(), 0);
    m.entries.reserve(items.size());
    for (const Item &it : items) {
        if (m.entries.empty() || m.entries.back().row != it.row || m.entries.back().col != it.col)
            m.entries.push_back({it.row, it.col, 0.0L});
        m.slot[static_cast<std::size_t>(it.k)] = static_cast<Int>(m.entries.size() - 1);
    }
    m.finite = false;  // until set_refine_values
    return ErrorCode::Success;
}

void set_refine_values(std::span<const double> values, RefineMatrix &m) {
    for (auto &e : m.entries) e.val = 0.0L;
    bool finite = values.size() == m.slot.size();
    if (finite) {
        for (std::size_t k = 0; k < values.size(); ++k) {
            const double v = values[k];
            finite = finite && std::isfinite(v);
            m.entries[static_cast<std::size_t>(m.slot[k])].val += static_cast<long double>(v);
        }
    }
    m.finite = finite;
    m.norm_inf = finite ? norm_inf_of(static_cast<int>(m.n), m.entries) : 0.0L;
}

namespace {

double metric_score(double eta, double om) noexcept {
    return std::max(eta / kTargetEtaInf, om / kTargetOmega);
}

bool meets_gate(double eta, double om) noexcept {
    return eta <= kTargetEtaInf && om <= kTargetOmega;
}

// Where refinement stops: the gate, with a static-path factor's omega at
// Control::refine_omega_target instead (FactorKeep::static_path). Whether
// the result qualifies (Success) is always the gate's.
double omega_target(const FactorKeep &fkeep, const Control &ctrl) noexcept {
    return fkeep.static_path && ctrl.refine_omega_target > 0.0
               ? std::min(kTargetOmega, ctrl.refine_omega_target)
               : kTargetOmega;
}

bool reached(double eta, double om, double om_target) noexcept {
    return eta <= kTargetEtaInf && om <= om_target;
}

// Classical refinement x += M^-1 (b - A x) with the factor M. `cap` steps at
// most. Classical mode (escalate == false) is the refinement as it was before
// FGMRES: stop after two steps that contract the score by less than 0.85 or
// on one that does not improve it. Auto mode (escalate == true) instead asks
// for FGMRES (ClassicalOutcome::escalate) when a step contracts by less than
// 0.5, or, on a statically pivoted factor, when the gate is still not met
// after min(3, cap) steps. x is left at the best iterate.
struct ClassicalOutcome {
    RefinementResult result;
    bool escalate = false;
};

ClassicalOutcome classical_refine(int n,
                                  const std::vector<RefineEntry> &entries,
                                  long double norm_A_inf,
                                  const FactorKeep &fkeep,
                                  const Control &solve_ctrl,
                                  std::span<const double> b,
                                  std::span<double> x,
                                  int nrhs,
                                  SolveWorkspace &ws,
                                  double best_eta,
                                  double best_omega,
                                  int cap,
                                  bool escalate) {
    const double inf = std::numeric_limits<double>::infinity();
    const std::size_t total_len = static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs);
    const int static_check = std::min(3, cap);
    ClassicalOutcome out;

    ws.refine_best_x.assign(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(total_len));
    Solver solver;

    int iters_done = 0;
    int stagnated_steps = 0;
    double best_score = metric_score(best_eta, best_omega);

    for (int iter = 1; iter <= cap; ++iter) {
        iters_done = iter;
        ws.refine_dx = ws.refine_r;
        Info step_info;
        // All nrhs corrections in one call: the serial solve takes each
        // front once for every column (BLAS-3, blocked multi-RHS solve).
        const int rc = solver.solve(
            fkeep, solve_ctrl, step_info, ws.refine_dx.data(), n, nrhs, ws, SolveJob::Full);
        if (rc != 0) {
            break;
        }

        for (std::size_t idx = 0; idx < total_len; ++idx) {
            x[idx] = ws.refine_best_x[idx] + ws.refine_dx[idx];
        }

        double cand_eta = inf;
        double cand_omega = inf;
        if (!compute_residual_and_backward_error(
                n, nrhs, entries, norm_A_inf, b, x, ws.refine_r, cand_eta, cand_omega)) {
            std::copy(ws.refine_best_x.begin(), ws.refine_best_x.end(), x.begin());
            break;
        }

        const double cand_score = metric_score(cand_eta, cand_omega);
        if (cand_score < best_score) {
            const double ratio = cand_score / best_score;
            best_eta = cand_eta;
            best_omega = cand_omega;
            best_score = cand_score;
            ws.refine_best_x.assign(
                x.begin(), x.begin() + static_cast<std::ptrdiff_t>(total_len));

            if (reached(best_eta, best_omega, omega_target(fkeep, solve_ctrl))) {
                out.result = RefinementResult{ErrorCode::Success, iters_done, best_eta, best_omega};
                return out;
            }
            if (escalate) {
                if (ratio > 0.5 || (fkeep.static_pivots > 0 && iter >= static_check)) {
                    out.escalate = true;
                    break;
                }
            } else if (ratio > 0.85) {
                ++stagnated_steps;
                if (stagnated_steps >= 2) {
                    break;
                }
            } else {
                stagnated_steps = 0;
            }
        } else {
            // Candidate was worse than best_x: restore best_x and stop on stagnation
            std::copy(ws.refine_best_x.begin(), ws.refine_best_x.end(), x.begin());
            // Auto escalates to FGMRES only when the best iterate still
            // misses the stopping target. It already meets it here only on
            // a static-path factor's forced growth step (refine_core returns
            // before any step otherwise): that step found nothing to improve
            // on an already-good solution, and FGMRES would only spend
            // solves confirming it.
            out.escalate = escalate && !reached(best_eta, best_omega, omega_target(fkeep, solve_ctrl));
            break;
        }
    }

    const bool qualified =
        std::isfinite(best_eta) && std::isfinite(best_omega) && meets_gate(best_eta, best_omega);
    out.result = RefinementResult{
        qualified ? ErrorCode::Success : ErrorCode::MaxIterations,
        iters_done,
        best_eta,
        best_omega};
    return out;
}

double dot(const double *a, const double *b, int n) noexcept {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// y = A z for the symmetric matrix (lower canonical entries), in FP64.
void sym_matvec(int n, const std::vector<RefineEntry> &entries, const double *z, double *y) {
    std::fill(y, y + n, 0.0);
    for (const auto &e : entries) {
        const double v = static_cast<double>(e.val);
        y[e.row] += v * z[e.col];
        if (e.row != e.col) y[e.col] += v * z[e.row];
    }
}

// The matrix as fgmres_column() sees it: here the canonical entries, with
// residuals in extended precision (refine()).
struct ExtendedSystem {
    int n;
    const std::vector<RefineEntry> &entries;
    long double norm_A_inf;
    static constexpr bool kStopOnStall = false;

    // The residual and both backward errors of x; false when not finite.
    bool errors(std::span<const double> b, std::span<const double> x, std::vector<double> &r,
                double &eta, double &omega) const {
        return compute_residual_and_backward_error(n, 1, entries, norm_A_inf, b, x, r, eta, omega);
    }
    double norm_inf() const { return static_cast<double>(norm_A_inf); }
    void matvec(const double *z, double *y) const { sym_matvec(n, entries, z, y); }
};

// Right-preconditioned FGMRES(restart) on one right-hand side, in FP64, with
// the factor as the preconditioner (one solve per iteration) and modified
// Gram-Schmidt. Restarts from the best iterate with its residual as `system`
// computes it. After every iteration the iterate is formed and both backward
// errors of the true residual are checked: it stops as soon as both meet the
// gate, after `budget` iterations, on a breakdown with no improvement, a
// failed solve, or a restart cycle that did not improve the best iterate.
// With System::kStopOnStall also after two successive iterations that reduce
// the least-squares residual by less than kStall each: what is left of the
// residual is out of the factor's reach (a singular system whose right-hand
// side is inconsistent), and more iterations do not change it.
// force_step (refine_core's growth-triggered safeguard): one iteration even
// when the starting iterate already meets the target (counted, kept only if
// it improves on the start).
// An iterate whose ||x||inf exceeds kMaxGrowth times the reference
// max(||x_start||inf, ||b||inf / ||A||inf) is never accepted: on a singular,
// inconsistent system the least-squares iterates run off along the null
// space, where both backward errors can be driven under the gate by an x of
// absurd norm (1e29 on a pressure-null-space Stokes system). A legitimate
// correction of a static-pivoted factor grows x by at most about
// lambda(A + E) / lambda(A), beyond 1e8 only when A is numerically singular.
// x_col is left at the best iterate; returns the iterations used.
constexpr double kMaxGrowth = 1e8;
// kkt_nsct (n 60566) passes through four iterations of 0.1% to 0.4% each and
// then converges, so a slow iteration is no reason to stop.
constexpr double kStall = 1e-4;

template <class System>
int fgmres_column(const System &system,
                  const FactorKeep &fkeep,
                  const Control &solve_ctrl,
                  std::span<const double> b_col,
                  std::span<double> x_col,
                  int budget,
                  int restart,
                  bool force_step,
                  SolveWorkspace &ws,
                  double &eta_out,
                  double &omega_out) {
    const double inf = std::numeric_limits<double>::infinity();
    const int n = system.n;
    const std::size_t un = static_cast<std::size_t>(n);
    std::vector<double> r_best;
    if (!system.errors(b_col, x_col, r_best, eta_out, omega_out)) {
        eta_out = inf;
        omega_out = inf;
        return 0;
    }
    if (budget <= 0) return 0;
    // Forced from an iterate that already meets the target: one iteration,
    // kept only if it improves on the start.
    const bool forced_only = reached(eta_out, omega_out, omega_target(fkeep, solve_ctrl));
    if (forced_only && !force_step) return 0;

    double x_ref = 0.0;
    for (double v : x_col) x_ref = std::max(x_ref, std::abs(v));
    if (const double a_inf = system.norm_inf(); a_inf > 0.0) {
        double b_inf = 0.0;
        for (double v : b_col) b_inf = std::max(b_inf, std::abs(v));
        x_ref = std::max(x_ref, b_inf / a_inf);
    }
    const double x_limit = kMaxGrowth * x_ref;

    // A cycle never runs past the budget: size the basis for what can run.
    const int m_max = std::max(1, std::min(restart, budget));
    const std::size_t mm = static_cast<std::size_t>(m_max);
    std::vector<double> V((mm + 1) * un);  // Krylov basis v_0..v_m
    std::vector<double> Z(mm * un);        // preconditioned directions z_j = M^-1 v_j
    std::vector<double> H((mm + 1) * mm);  // Hessenberg, column-major, rotated to R in place
    std::vector<double> cs(mm), sn(mm), g(mm + 1), y(mm);
    std::vector<double> x0(x_col.begin(), x_col.end());
    std::vector<double> xc(un), r_cand;
    auto h = [&](int i, int j) -> double & {
        return H[static_cast<std::size_t>(j) * (mm + 1) + static_cast<std::size_t>(i)];
    };

    Solver solver;
    double best_score = metric_score(eta_out, omega_out);
    int used = 0;
    bool done = false;
    while (used < budget && !done) {
        // r_best is the true residual of x0 (= the best iterate).
        const double beta = std::sqrt(dot(r_best.data(), r_best.data(), n));
        if (!(beta > 0.0) || !std::isfinite(beta)) break;
        for (std::size_t i = 0; i < un; ++i) V[i] = r_best[i] / beta;
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;
        const int m = std::min(m_max, budget - used);
        bool improved = false;
        bool stop = false;
        int stalled = 0;
        for (int j = 0; j < m; ++j) {
            const double *vj = V.data() + static_cast<std::size_t>(j) * un;
            double *zj = Z.data() + static_cast<std::size_t>(j) * un;
            std::copy(vj, vj + n, zj);
            Info step_info;
            ++used;
            if (solver.solve(fkeep, solve_ctrl, step_info, zj, n, 1, ws, SolveJob::Full) != 0) {
                stop = true;
                break;
            }
            double *w = V.data() + static_cast<std::size_t>(j + 1) * un;
            system.matvec(zj, w);
            for (int i = 0; i <= j; ++i) {
                const double *vi = V.data() + static_cast<std::size_t>(i) * un;
                const double hij = dot(w, vi, n);
                h(i, j) = hij;
                for (int k = 0; k < n; ++k) w[k] -= hij * vi[k];
            }
            const double hnext = std::sqrt(dot(w, w, n));
            if (!std::isfinite(hnext)) {
                stop = true;
                break;
            }
            // Previous rotations on column j, then a new one zeroing h(j+1, j).
            for (int i = 0; i < j; ++i) {
                const double a = h(i, j);
                const double c = h(i + 1, j);
                h(i, j) = cs[static_cast<std::size_t>(i)] * a + sn[static_cast<std::size_t>(i)] * c;
                h(i + 1, j) = -sn[static_cast<std::size_t>(i)] * a + cs[static_cast<std::size_t>(i)] * c;
            }
            const double diag = h(j, j);
            const double rho = std::hypot(diag, hnext);
            const std::size_t sj = static_cast<std::size_t>(j);
            if (rho == 0.0) {
                stop = true;  // A M^-1 singular on this direction
                break;
            }
            cs[sj] = diag / rho;
            sn[sj] = hnext / rho;
            h(j, j) = rho;
            h(j + 1, j) = 0.0;
            const double before = std::fabs(g[sj]);
            g[sj + 1] = -sn[sj] * g[sj];
            stalled = std::fabs(g[sj + 1]) > (1.0 - kStall) * before ? stalled + 1 : 0;
            g[sj] = cs[sj] * g[sj];

            // Least-squares solution of the k = j + 1 column problem and the
            // iterate x0 + Z y; checked against the true residual.
            const int k = j + 1;
            for (int i = k - 1; i >= 0; --i) {
                double s = g[static_cast<std::size_t>(i)];
                for (int l = i + 1; l < k; ++l) s -= h(i, l) * y[static_cast<std::size_t>(l)];
                y[static_cast<std::size_t>(i)] = s / h(i, i);
            }
            std::copy(x0.begin(), x0.end(), xc.begin());
            for (int l = 0; l < k; ++l) {
                const double yl = y[static_cast<std::size_t>(l)];
                const double *zl = Z.data() + static_cast<std::size_t>(l) * un;
                for (std::size_t i = 0; i < un; ++i) xc[i] += yl * zl[i];
            }
            double xc_inf = 0.0;
            for (double v : xc) xc_inf = std::max(xc_inf, std::abs(v));
            double cand_eta = inf;
            double cand_omega = inf;
            if (xc_inf <= x_limit && system.errors(b_col, xc, r_cand, cand_eta, cand_omega)) {
                const double cand_score = metric_score(cand_eta, cand_omega);
                if (cand_score < best_score) {
                    best_score = cand_score;
                    eta_out = cand_eta;
                    omega_out = cand_omega;
                    std::copy(xc.begin(), xc.end(), x_col.begin());
                    r_best.swap(r_cand);
                    improved = true;
                    if (reached(eta_out, omega_out, omega_target(fkeep, solve_ctrl))) {
                        done = true;
                        break;
                    }
                }
            }
            if (forced_only) {
                done = true;
                break;
            }
            if (System::kStopOnStall && stalled == 2) {
                stop = true;
                break;
            }
            if (hnext <= 0.0) break;  // breakdown: the Krylov space is invariant
            for (int i = 0; i < n; ++i) w[i] /= hnext;
        }
        if (stop || !improved) break;
        std::copy(x_col.begin(), x_col.end(), x0.begin());
    }
    return used;
}

// FGMRES on every column of x that does not meet the gate, `budget`
// iterations each. Returns the most iterations any column used. Single-RHS
// solves: each Arnoldi step's preconditioner solve needs the previous one,
// and the columns converge independently, so there is no block of solves to
// batch (classical refinement batches its columns, above).
int fgmres_refine(int n,
                  const std::vector<RefineEntry> &entries,
                  long double norm_A_inf,
                  const FactorKeep &fkeep,
                  const Control &solve_ctrl,
                  std::span<const double> b,
                  std::span<double> x,
                  int nrhs,
                  int budget,
                  bool force_step,
                  SolveWorkspace &ws,
                  double &eta_out,
                  double &omega_out) {
    int most = 0;
    eta_out = 0.0;
    omega_out = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const std::size_t off = static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
        double eta = 0.0;
        double omega = 0.0;
        const int used = fgmres_column(ExtendedSystem{n, entries, norm_A_inf}, fkeep, solve_ctrl,
                                       b.subspan(off, static_cast<std::size_t>(n)),
                                       x.subspan(off, static_cast<std::size_t>(n)), budget,
                                       solve_ctrl.fgmres_restart, force_step, ws, eta, omega);
        most = std::max(most, used);
        eta_out = std::max(eta_out, eta);
        omega_out = std::max(omega_out, omega);
    }
    return most;
}

RefinementResult refine_core(int n,
                             const std::vector<RefineEntry> &entries,
                             long double norm_A_inf,
                             const FactorKeep &fkeep,
                             const Control &ctrl,
                             std::span<const double> b,
                             std::span<double> x,
                             int nrhs,
                             SolveWorkspace &ws) {
    const double inf = std::numeric_limits<double>::infinity();
    double best_eta = inf;
    double best_omega = inf;
    if (!compute_residual_and_backward_error(
            n, nrhs, entries, norm_A_inf, b, x, ws.refine_r, best_eta, best_omega)) {
        return RefinementResult{ErrorCode::IllegalValue, 0, best_eta, best_omega};
    }

    const double omega_start = best_omega;
    // A static-path factor whose pivot growth passed Control::
    // refine_growth_threshold takes at least one step.
    const bool force_step = fkeep.static_path && fkeep.pivot_growth > ctrl.refine_growth_threshold;
    if (reached(best_eta, best_omega, omega_target(fkeep, ctrl)) && !force_step) {
        RefinementResult rr{meets_gate(best_eta, best_omega) ? ErrorCode::Success
                                                             : ErrorCode::MaxIterations,
                            0, best_eta, best_omega};
        rr.omega_start = omega_start;
        return rr;
    }

    const int max_iters = std::max(0, ctrl.refinement_max_iters);
    if (max_iters == 0) {
        RefinementResult rr{meets_gate(best_eta, best_omega) ? ErrorCode::Success
                                                             : ErrorCode::MaxIterations,
                            0, best_eta, best_omega};
        rr.omega_start = omega_start;
        return rr;
    }

    Control solve_ctrl = ctrl;
    solve_ctrl.refinement_max_iters = 0;

    if (ctrl.refine_method == RefineMethod::Classical) {
        RefinementResult rr = classical_refine(n, entries, norm_A_inf, fkeep, solve_ctrl, b, x,
                                               nrhs, ws, best_eta, best_omega, max_iters,
                                               /*escalate=*/false)
                                  .result;
        rr.omega_start = omega_start;
        return rr;
    }

    const int total = std::max(0, ctrl.refine_max_steps);
    int classical_steps = 0;
    if (ctrl.refine_method == RefineMethod::Auto) {
        const ClassicalOutcome co =
            classical_refine(n, entries, norm_A_inf, fkeep, solve_ctrl, b, x, nrhs, ws,
                             best_eta, best_omega, std::min(max_iters, total), /*escalate=*/true);
        if (!co.escalate || co.result.iterations >= total) {
            RefinementResult rr = co.result;
            rr.omega_start = omega_start;
            return rr;
        }
        classical_steps = co.result.iterations;
    }

    double eta = inf;
    double omega = inf;
    // The forced step: Auto's classical phase already took it (an escalation
    // follows at least one step); Fgmres takes it here.
    const int used = fgmres_refine(n, entries, norm_A_inf, fkeep, solve_ctrl, b, x, nrhs,
                                   total - classical_steps, force_step && classical_steps == 0,
                                   ws, eta, omega);
    const bool qualified = std::isfinite(eta) && std::isfinite(omega) && meets_gate(eta, omega);
    RefinementResult rr{qualified ? ErrorCode::Success : ErrorCode::MaxIterations,
                        classical_steps + used, eta, omega};
    rr.method_used = RefineMethod::Fgmres;
    rr.omega_start = omega_start;
    return rr;
}

} // namespace

namespace {

// One pass over the matrix as stored: rd[2i] = (b - A x)_i and rd[2i + 1] =
// (|A||x| + |b|)_i. The two sit side by side because every off-diagonal
// entry updates both of its row. Returns omega; infinite when b, x or a
// product is not finite, or a row's error is not defined.
double residual_pass(int n, const Int *cp, const Int *ri, const double *v, const double *b,
                     const double *x, double *rd) {
    const double inf = std::numeric_limits<double>::infinity();
    constexpr std::uint64_t kExp = 0x7ff0000000000000ull;
    std::uint64_t nonfinite = 0;
    for (int i = 0; i < n; ++i) {
        nonfinite |= static_cast<std::uint64_t>((smf::bit_cast<std::uint64_t>(b[i]) & kExp) == kExp) |
                     static_cast<std::uint64_t>((smf::bit_cast<std::uint64_t>(x[i]) & kExp) == kExp);
    }
    if (nonfinite != 0) return inf;
    for (int i = 0; i < n; ++i) {
        rd[2 * static_cast<std::size_t>(i)] = b[i];
        rd[2 * static_cast<std::size_t>(i) + 1] = std::fabs(b[i]);
    }
    for (int j = 0; j < n; ++j) {
        const double xj = x[j];
        double ax = 0.0;
        double aax = 0.0;
        for (Int p = cp[j]; p < cp[j + 1]; ++p) {
            const Int i = ri[p];
            const double lower = v[p] * xj;
            if (i == j) {
                ax += lower;
                aax += std::fabs(lower);
                continue;
            }
            double *row = rd + 2 * static_cast<std::size_t>(i);
            row[0] -= lower;
            row[1] += std::fabs(lower);
            const double upper = v[p] * x[i];
            ax += upper;
            aax += std::fabs(upper);
        }
        rd[2 * static_cast<std::size_t>(j)] -= ax;
        rd[2 * static_cast<std::size_t>(j) + 1] += aax;
    }
    // max_i r_i / den_i; divides only on a new maximum.
    double omega = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = std::fabs(rd[2 * static_cast<std::size_t>(i)]);
        const double den = rd[2 * static_cast<std::size_t>(i) + 1];
        // Overflow in the row; inf <= omega * inf would hide it.
        if (!(den < inf)) return inf;
        if (!(r <= omega * den)) {
            const double q = r / den;
            if (!(q < inf)) return inf;
            omega = q;
        }
    }
    return omega;
}

double norm_inf_fp64(int n, const Int *cp, const Int *ri, const double *v, std::vector<double> &sum) {
    sum.assign(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j) {
        for (Int p = cp[j]; p < cp[j + 1]; ++p) {
            const double a = std::fabs(v[p]);
            sum[static_cast<std::size_t>(ri[p])] += a;
            if (ri[p] != j) sum[static_cast<std::size_t>(j)] += a;
        }
    }
    // A sum that overflows counts as the largest double, for normwise().
    return std::min(*std::max_element(sum.begin(), sum.end()), std::numeric_limits<double>::max());
}

double max_abs(const double *v, int n) noexcept {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
    return m;
}

// The componentwise error with the safeguard of Arioli, Demmel and Duff
// (1989) for rows whose denominator is itself roundoff: where (|A||x| +
// |b|)_i <= 1000 n eps (||A_i||_1 ||x||inf + |b_i|), it is replaced with
// (|A||x|)_i + ||A_i||_1 ||x||inf. rd from residual_pass (finite), row_sum
// the ||A_i||_1. Never above the plain omega.
double safeguarded_omega(int n, const double *b, double x_inf, const std::vector<double> &rd,
                         const std::vector<double> &row_sum) {
    const double tau = 1000.0 * n * std::numeric_limits<double>::epsilon();
    double omega = 0.0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
        const double r = std::fabs(rd[2 * i]);
        if (r == 0.0) continue;
        double den = rd[2 * i + 1];
        const double b_i = std::fabs(b[i]);
        const double reach = row_sum[i] * x_inf;
        const double wide = (den - b_i) + reach;
        // Halves where the sum overflows (elsewhere they could underflow).
        const double sum = reach + b_i;
        const bool roundoff =
            std::isfinite(sum) ? den <= tau * sum : 0.5 * den <= tau * (0.5 * reach + 0.5 * b_i);
        // Where `wide` overflows the row is not excused.
        if (roundoff && std::isfinite(wide)) den = std::max(den, wide);
        omega = std::max(omega, r / den);
    }
    return omega;
}

// A column whose worst row is off by more than this share of its own terms
// after the plain steps holds rows without a correct digit, and is judged by
// the safeguarded omega; any other by the plain one, which the factor can
// still reach. Excusing roundoff rows in every column would stop kkt_nsct
// with a dense right-hand side at a plain omega of 1.5e-5 (FGMRES reaches
// 1e-10); excusing none, or only the rows above the limit, lets FGMRES use
// its whole budget on that matrix with a unit vector, for nothing.
constexpr double kNoDigits = 1e-2;

// The matrix as stored, with FP64 residuals (check_and_refine()).
struct CscSystem {
    int n;
    const Int *cp;
    const Int *ri;
    const double *v;
    std::vector<double> &rd;
    // ||A_i||_1 of every row and their maximum, from a second pass over the
    // matrix when a column first needs them.
    mutable std::vector<double> row_sum = {};
    mutable double a_inf = -1.0;
    // Which omega errors() reports, and so what FGMRES works towards.
    bool safeguard = false;
    static constexpr bool kStopOnStall = true;

    double norm_inf() const {
        if (a_inf < 0.0) a_inf = norm_inf_fp64(n, cp, ri, v, row_sum);
        return a_inf;
    }

    // The backward errors of one column, for a comparison with the gate:
    // eta_inf <= omega always (|r|_i <= omega (|A||x| + |b|)_i), and it is at
    // most ||r||inf / max_i (|A||x| + |b|)_i. ||A||inf is needed only when
    // neither bound decides.
    BackwardError plain(const double *b, const double *x) const {
        const double omega = residual_pass(n, cp, ri, v, b, x, rd.data());
        if (omega <= kTargetEtaInf || !std::isfinite(omega)) return {omega, omega, omega};
        double r_inf = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; ++i) {
            r_inf = std::max(r_inf, std::fabs(rd[2 * static_cast<std::size_t>(i)]));
            den = std::max(den, rd[2 * static_cast<std::size_t>(i) + 1]);
        }
        const double bound = r_inf / den;  // den > 0: omega > 0
        if (bound <= kTargetEtaInf) return {bound, omega, omega};
        return {normwise(r_inf, norm_inf(), max_abs(x, n), max_abs(b, n)), omega, omega};
    }

    // With the safeguarded omega as well, where the plain one misses.
    BackwardError safeguarded(const double *b, const double *x) const {
        BackwardError e = plain(b, x);
        if (e.omega > kTargetOmega && std::isfinite(e.omega)) {
            norm_inf();
            e.omega_safeguarded = safeguarded_omega(n, b, max_abs(x, n), rd, row_sum);
        }
        return e;
    }

    bool errors(std::span<const double> b, std::span<const double> x, std::vector<double> &r,
                double &eta, double &omega) const {
        const BackwardError e = safeguard ? safeguarded(b.data(), x.data()) : plain(b.data(), x.data());
        eta = e.eta_inf;
        omega = safeguard ? e.omega_safeguarded : e.omega;
        r.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < r.size(); ++i) r[i] = rd[2 * i];
        return std::isfinite(e.omega);
    }
    void matvec(const double *z, double *y) const {
        std::fill(y, y + n, 0.0);
        for (int j = 0; j < n; ++j) {
            const double zj = z[j];
            double sum = 0.0;
            for (Int p = cp[j]; p < cp[j + 1]; ++p) {
                const Int i = ri[p];
                if (i != j) y[i] += v[p] * zj;
                sum += v[p] * z[i];
            }
            y[j] += sum;
        }
    }
};

// What CscSystem::plain() needs of one column.
struct ColumnErrors {
    double omega = 0.0;
    double r_inf = 0.0;
    double den = 0.0;
};

// residual_pass for K columns at once: each entry's row index is loaded once
// and its K products are one or two SIMD operations. Column k is b + cols[k]
// n and x + cols[k] n; xi (n K) and rd (2 n K) are scratch, rd's rows holding
// K residuals and then K denominators. r, when given, receives the residuals
// at r + pos[k] n.
template <int K>
void block_pass(int n, const Int *cp, const Int *ri, const double *v, const double *b, const double *x,
                const int *cols, double *xi, double *rd, ColumnErrors *out, double *r, const int *pos) {
    const double inf = std::numeric_limits<double>::infinity();
    constexpr std::uint64_t kExp = 0x7ff0000000000000ull;
    const std::size_t un = static_cast<std::size_t>(n);
    bool finite[K];
    for (int k = 0; k < K; ++k) {
        const double *bk = b + static_cast<std::size_t>(cols[k]) * un;
        const double *xk = x + static_cast<std::size_t>(cols[k]) * un;
        std::uint64_t nonfinite = 0;
        for (std::size_t i = 0; i < un; ++i) {
            nonfinite |= static_cast<std::uint64_t>((smf::bit_cast<std::uint64_t>(bk[i]) & kExp) == kExp) |
                         static_cast<std::uint64_t>((smf::bit_cast<std::uint64_t>(xk[i]) & kExp) == kExp);
            xi[i * K + static_cast<std::size_t>(k)] = xk[i];
            rd[2 * i * K + static_cast<std::size_t>(k)] = bk[i];
            rd[(2 * i + 1) * K + static_cast<std::size_t>(k)] = std::fabs(bk[i]);
        }
        finite[k] = nonfinite == 0;
    }
    for (int j = 0; j < n; ++j) {
        const double *xj = xi + static_cast<std::size_t>(j) * K;
        double ax[K] = {};
        double aax[K] = {};
        for (Int p = cp[j]; p < cp[j + 1]; ++p) {
            const Int i = ri[p];
            const double a = v[p];
            const double *xr = xi + static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) {
                const double upper = a * xr[k];
                ax[k] += upper;
                aax[k] += std::fabs(upper);
            }
            if (i == j) continue;
            double *row = rd + 2 * static_cast<std::size_t>(i) * K;
            for (int k = 0; k < K; ++k) {
                const double lower = a * xj[k];
                row[k] -= lower;
                row[K + k] += std::fabs(lower);
            }
        }
        double *row = rd + 2 * static_cast<std::size_t>(j) * K;
        for (int k = 0; k < K; ++k) {
            row[k] -= ax[k];
            row[K + k] += aax[k];
        }
    }
    double omega[K] = {};
    double r_inf[K] = {};
    double den[K] = {};
    for (std::size_t i = 0; i < un; ++i) {
        const double *row = rd + 2 * i * K;
        int larger = 0;
        for (int k = 0; k < K; ++k) {
            const double a = std::fabs(row[k]);
            r_inf[k] = a > r_inf[k] ? a : r_inf[k];
            den[k] = row[K + k] > den[k] ? row[K + k] : den[k];
            larger += !(a <= omega[k] * row[K + k]);
        }
        if (larger == 0) continue;
        for (int k = 0; k < K; ++k) {
            const double a = std::fabs(row[k]);
            if (a <= omega[k] * row[K + k]) continue;
            const double q = a / row[K + k];
            if (q < inf) omega[k] = std::max(omega[k], q);
            else finite[k] = false;
        }
    }
    for (int k = 0; k < K; ++k) {
        // A row that overflowed: inf <= omega * inf let it through above.
        if (!(den[k] < inf)) finite[k] = false;
        out[cols[k]] = {finite[k] ? omega[k] : inf, r_inf[k], den[k]};
        if (r == nullptr) continue;
        double *rk = r + static_cast<std::size_t>(pos[k]) * un;
        for (std::size_t i = 0; i < un; ++i) rk[i] = rd[2 * i * K + static_cast<std::size_t>(k)];
    }
}

// Errors of the columns `cols` into out[column], in groups of up to eight on
// ctrl.num_threads threads. The groups do not depend on the thread count.
// r, when given, receives the residuals, in the order of `cols`.
void check_columns(const CscSystem &sys, const Control &ctrl, const double *b, const double *x,
                   const std::vector<int> &cols, std::vector<ColumnErrors> &out, double *r,
                   SolveWorkspace &ws) {
    const int count = static_cast<int>(cols.size());
    std::vector<int> pos(cols.size());
    std::vector<int> start;
    for (int c = 0; c < count; ++c) pos[static_cast<std::size_t>(c)] = c;
    for (int c = 0; c < count;) {
        start.push_back(c);
        const int left = count - c;
        c += left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
    }
    start.push_back(count);
    const int groups = static_cast<int>(start.size()) - 1;
    // The first group is the largest. Its buffers are made here, on the
    // calling thread: an allocation that fails in the pool ends the process.
    const auto reserve = [&](SolveWorkspace &own) {
        const std::size_t need = static_cast<std::size_t>(sys.n) * static_cast<std::size_t>(count > 0 ? start[1] : 0);
        if (own.ilv.size() < need) own.ilv.resize(need);
        if (own.check_rd.size() < 2 * need) own.check_rd.resize(2 * need);
    };
    const auto run_group = [&](int g, SolveWorkspace &own) {
        const int c = start[static_cast<std::size_t>(g)];
        const int k = start[static_cast<std::size_t>(g) + 1] - c;
        const auto pass = k == 8 ? block_pass<8> : k == 4 ? block_pass<4> : k == 2 ? block_pass<2> : block_pass<1>;
        pass(sys.n, sys.cp, sys.ri, sys.v, b, x, cols.data() + c, own.ilv.data(), own.check_rd.data(),
             out.data(), r, pos.data() + c);
    };
    // A group of eight costs a few ns per entry; waking the pool needs about
    // a tenth of a millisecond of work to pay.
    const double work = static_cast<double>(sys.cp[sys.n]) * count;
    if (ctrl.num_threads <= 1 || groups <= 1 || work < 5e5) {
        reserve(ws);
        for (int g = 0; g < groups; ++g) run_group(g, ws);
        return;
    }
    // The solve's own pool when its size fits, as for blocks of columns.
    const bool own_pool = ws.pool && ws.pool->size() != ctrl.num_threads;
    if (own_pool && (!ws.column_pool || ws.column_pool->size() != ctrl.num_threads))
        ws.column_pool = std::make_shared<SolvePool>(ctrl.num_threads);
    SolvePool &pool = own_pool ? *ws.column_pool : ws.ensure_pool(ctrl.num_threads);
    const int workers = std::min(ctrl.num_threads, groups);
    if (ws.column_ws.size() < static_cast<std::size_t>(workers))
        ws.column_ws.resize(static_cast<std::size_t>(workers));
    for (int t = 0; t < workers; ++t) reserve(ws.column_ws[static_cast<std::size_t>(t)]);
    std::atomic<int> next{0};
    BlasIdleScope idle;
    pool.run([&](int tid) {
        if (tid >= workers) return;
        for (int g; (g = next.fetch_add(1, std::memory_order_relaxed)) < groups;)
            run_group(g, ws.column_ws[static_cast<std::size_t>(tid)]);
    }, /*workers_count_blas=*/false);
}

} // namespace

bool cleaned_values(const AnalysisKeep &ak, std::span<const double> values, std::vector<double> &out) {
    if (ak.orig_to_clean_idx.empty()) {
        out.assign(values.begin(), values.end());
    } else {
        if (ak.orig_to_clean_idx.size() != values.size()) return false;
        out.assign(ak.cleaned.row_idx.size(), 0.0);
        for (std::size_t k = 0; k < values.size(); ++k) {
            const Int c = ak.orig_to_clean_idx[k];
            if (c >= 0) out[static_cast<std::size_t>(c)] += values[k];
        }
    }
    return out.size() == ak.cleaned.row_idx.size();
}

namespace {

// CscLower::validate_shape() without its values: columns in order, every row
// in the lower triangle.
bool valid_pattern(const CscLower &A) {
    if (A.n <= 0 || A.col_ptr.size() != static_cast<std::size_t>(A.n) + 1 || A.col_ptr[0] != 0) return false;
    for (Int j = 0; j < A.n; ++j)
        if (A.col_ptr[static_cast<std::size_t>(j) + 1] < A.col_ptr[static_cast<std::size_t>(j)]) return false;
    if (A.row_idx.size() != static_cast<std::size_t>(A.col_ptr.back())) return false;
    for (Int j = 0; j < A.n; ++j)
        for (Int p = A.col_ptr[static_cast<std::size_t>(j)]; p < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
            if (const Int i = A.row_idx[static_cast<std::size_t>(p)]; i < j || i >= A.n) return false;
    return true;
}

} // namespace

BackwardError backward_error(const CscLower &A,
                             std::span<const double> values,
                             std::span<const double> b,
                             std::span<const double> x,
                             SolveWorkspace &ws) {
    const double inf = std::numeric_limits<double>::infinity();
    const int n = static_cast<int>(A.n);
    const std::size_t un = static_cast<std::size_t>(std::max(n, 0));
    if (!valid_pattern(A) || values.size() != A.row_idx.size() ||
        b.size() < un || x.size() < un)
        return {inf, inf, inf};
    ws.check_rd.resize(2 * un);
    const CscSystem system{n, A.col_ptr.data(), A.row_idx.data(), values.data(), ws.check_rd};
    BackwardError e = system.safeguarded(b.data(), x.data());
    if (!std::isfinite(e.omega)) return {inf, inf, inf};
    double r_inf = 0.0;
    for (std::size_t i = 0; i < un; ++i) r_inf = std::max(r_inf, std::fabs(ws.check_rd[2 * i]));
    e.eta_inf = normwise(r_inf, system.norm_inf(), max_abs(x.data(), n), max_abs(b.data(), n));
    return e;
}

namespace {

// check_and_refine() on a pattern known to be valid.
RefinementResult check_and_refine_valid(const CscLower &A,
                                        std::span<const double> values,
                                        const FactorKeep &fkeep,
                                        const Control &ctrl,
                                        std::span<const double> b,
                                        std::span<double> x,
                                        int nrhs,
                                        SolveWorkspace &ws) {
    const double inf = std::numeric_limits<double>::infinity();
    const int n = static_cast<int>(A.n);
    const std::size_t un = static_cast<std::size_t>(std::max(n, 0));
    if (n <= 0 || nrhs <= 0 || A.col_ptr.size() != un + 1 ||
        A.row_idx.size() != static_cast<std::size_t>(A.col_ptr.back()) || values.size() != A.row_idx.size() ||
        b.size() < un * static_cast<std::size_t>(nrhs) || x.size() < un * static_cast<std::size_t>(nrhs))
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};

    const Int *cp = A.col_ptr.data();
    const Int *ri = A.row_idx.data();
    if (ws.check_rd.size() < 2 * un) ws.check_rd.resize(2 * un);
    const int max_iters = std::max(0, ctrl.refinement_max_iters);
    const int budget = max_iters == 0                                      ? 0
                       : ctrl.refine_method == RefineMethod::Classical     ? max_iters
                                                                           : std::max(0, ctrl.refine_max_steps);
    const int cheap_steps = ctrl.refine_method == RefineMethod::Fgmres ? 0 : std::min(max_iters, budget);

    // Without the FGMRES fallback a slow step is followed by another one.
    const double enough = ctrl.refine_method == RefineMethod::Classical ? 1.0 : 0.5;
    CscSystem system{n, cp, ri, values.data(), ws.check_rd};

    RefinementResult out;
    out.omega_start = 0.0;
    Solver solver;

    // Several right-hand sides: checked in groups of columns, and the ones
    // that miss take their classical steps together, so each step is one
    // solve with several right-hand sides. `errors` and `taken` then hold
    // every column's state; a column still short of the gate goes on alone.
    std::vector<BackwardError> errors;
    std::vector<int> taken;
    std::vector<char> slow;
    if (nrhs > 1) {
        const std::size_t cols = static_cast<std::size_t>(nrhs);
        errors.resize(cols);
        taken.assign(cols, 0);
        slow.assign(cols, 0);
        std::vector<ColumnErrors> raw(cols);
        const auto judge = [&](int c) -> BackwardError {
            const ColumnErrors &e = raw[static_cast<std::size_t>(c)];
            if (e.omega <= kTargetEtaInf || !std::isfinite(e.omega)) return {e.omega, e.omega, e.omega};
            if (e.r_inf / e.den <= kTargetEtaInf) return {e.r_inf / e.den, e.omega, e.omega};
            const std::size_t off = static_cast<std::size_t>(c) * un;
            return {normwise(e.r_inf, system.norm_inf(), max_abs(x.data() + off, n), max_abs(b.data() + off, n)),
                    e.omega, e.omega};
        };
        std::vector<int> open(cols);
        for (int c = 0; c < nrhs; ++c) open[static_cast<std::size_t>(c)] = c;
        check_columns(system, ctrl, b.data(), x.data(), open, raw, nullptr, ws);
        for (int c = 0; c < nrhs; ++c) {
            errors[static_cast<std::size_t>(c)] = judge(c);
            out.omega_start = std::max(out.omega_start, errors[static_cast<std::size_t>(c)].omega);
        }
        const auto wants_step = [&](int c) {
            const BackwardError &e = errors[static_cast<std::size_t>(c)];
            return !meets_gate(e.eta_inf, e.omega) && std::isfinite(e.omega) && !slow[static_cast<std::size_t>(c)];
        };
        std::erase_if(open, [&](int c) { return !wants_step(c); });
        if (open.size() > 1 && cheap_steps > 0) {
            ws.refine_dx.resize(open.size() * un);
            check_columns(system, ctrl, b.data(), x.data(), open, raw, ws.refine_dx.data(), ws);
        }
        for (int step = 0; step < cheap_steps && open.size() > 1; ++step) {
            const int m = static_cast<int>(open.size());
            ws.refine_best_x.resize(open.size() * un);
            for (std::size_t k = 0; k < open.size(); ++k)
                std::copy_n(x.data() + static_cast<std::size_t>(open[k]) * un, un, ws.refine_best_x.data() + k * un);
            Info info;
            if (solver.solve(fkeep, ctrl, info, ws.refine_dx.data(), n, m, ws, SolveJob::Full) != 0) break;
            std::vector<int> next;
            next.reserve(open.size());
            for (std::size_t k = 0; k < open.size(); ++k) {
                double *xk = x.data() + static_cast<std::size_t>(open[k]) * un;
                const double *dx = ws.refine_dx.data() + k * un;
                for (std::size_t i = 0; i < un; ++i) xk[i] += dx[i];
            }
            try {
                check_columns(system, ctrl, b.data(), x.data(), open, raw, ws.refine_dx.data(), ws);
                system.norm_inf();  // for judge(), which must not throw below
            } catch (...) {
                // Out of memory: no unchecked step stays in x.
                for (std::size_t k = 0; k < open.size(); ++k)
                    std::copy_n(ws.refine_best_x.data() + k * un, un, x.data() + static_cast<std::size_t>(open[k]) * un);
                throw;
            }
            for (std::size_t k = 0; k < open.size(); ++k) {
                const int c = open[k];
                BackwardError &e = errors[static_cast<std::size_t>(c)];
                ++taken[static_cast<std::size_t>(c)];
                const BackwardError now = judge(c);
                const double before = metric_score(e.eta_inf, e.omega);
                const double after = metric_score(now.eta_inf, now.omega);
                if (after < before)
                    e = now;
                else
                    std::copy_n(ws.refine_best_x.data() + k * un, un, x.data() + static_cast<std::size_t>(c) * un);
                if (!(after <= enough * before) || !(after < before)) slow[static_cast<std::size_t>(c)] = 1;
                if (!wants_step(c)) continue;
                // Its residual moves up to the next step's column.
                if (next.size() != k)
                    std::copy_n(ws.refine_dx.data() + k * un, un, ws.refine_dx.data() + next.size() * un);
                next.push_back(c);
            }
            open.swap(next);
        }
    }

    for (int c = 0; c < nrhs; ++c) {
        const std::size_t off = static_cast<std::size_t>(c) * un;
        const std::span<const double> bc = b.subspan(off, un);
        const std::span<double> xc = x.subspan(off, un);
        const auto check = [&] { return system.plain(bc.data(), xc.data()); };
        BackwardError e;
        int steps = 0;
        bool stalled = false;
        if (nrhs == 1) {
            e = check();
            out.omega_start = e.omega;
        } else {
            e = errors[static_cast<std::size_t>(c)];
            steps = taken[static_cast<std::size_t>(c)];
            stalled = slow[static_cast<std::size_t>(c)] != 0;
            // Goes on alone: its residual, for the steps below.
            if (!meets_gate(e.eta_inf, e.omega) && std::isfinite(e.omega) && steps < cheap_steps && !stalled)
                e = check();
        }
        // A solution that is not finite has no residual to correct with.
        while (!stalled && !meets_gate(e.eta_inf, e.omega) && steps < cheap_steps && std::isfinite(e.omega)) {
            ws.refine_best_x.assign(xc.begin(), xc.end());
            ws.refine_dx.resize(un);
            system.norm_inf();  // allocates now, not between the step and its check
            for (std::size_t i = 0; i < un; ++i) ws.refine_dx[i] = ws.check_rd[2 * i];
            Info info;
            if (solver.solve(fkeep, ctrl, info, ws.refine_dx.data(), n, 1, ws, SolveJob::Full) != 0) break;
            ++steps;
            for (std::size_t i = 0; i < un; ++i) xc[i] += ws.refine_dx[i];
            const BackwardError next = check();
            const double before = metric_score(e.eta_inf, e.omega);
            const double after = metric_score(next.eta_inf, next.omega);
            if (!(after < before)) {
                std::copy(ws.refine_best_x.begin(), ws.refine_best_x.end(), xc.begin());
                break;
            }
            e = next;
            if (after > enough * before) break;
        }
        // The safeguard comes only here: it reads the row sums, and a plain
        // step often repairs rows that it would excuse.
        system.safeguard = ctrl.check_safeguard && e.omega > kNoDigits && std::isfinite(e.omega);
        if (system.safeguard) e = system.safeguarded(bc.data(), xc.data());
        double judged = system.safeguard ? e.omega_safeguarded : e.omega;
        if (!meets_gate(e.eta_inf, judged) && steps < budget && std::isfinite(e.omega) &&
            ctrl.refine_method != RefineMethod::Classical) {
            steps += fgmres_column(system, fkeep, ctrl, bc, xc, budget - steps, ctrl.fgmres_restart,
                                   /*force_step=*/false, ws, e.eta_inf, judged);
            e.omega = system.safeguard ? system.plain(bc.data(), xc.data()).omega : judged;
            out.method_used = RefineMethod::Fgmres;
        }
        out.iterations = std::max(out.iterations, steps);
        out.eta_inf = std::max(out.eta_inf, e.eta_inf);
        out.omega = std::max(out.omega, e.omega);
        if (!meets_gate(e.eta_inf, judged)) out.status = ErrorCode::MaxIterations;
    }
    return out;
}

} // namespace

RefinementResult check_and_refine(const CscLower &A,
                                  std::span<const double> values,
                                  const FactorKeep &fkeep,
                                  const Control &ctrl,
                                  std::span<const double> b,
                                  std::span<double> x,
                                  int nrhs,
                                  SolveWorkspace &ws) {
    if (!valid_pattern(A)) {
        const double inf = std::numeric_limits<double>::infinity();
        return RefinementResult{ErrorCode::IllegalValue, 0, inf, inf};
    }
    return check_and_refine_valid(A, values, fkeep, ctrl, b, x, nrhs, ws);
}

RefinementResult check_and_refine(const AnalysisKeep &ak,
                                  std::span<const double> cleaned,
                                  const FactorKeep &fkeep,
                                  const Control &ctrl,
                                  std::span<const double> b,
                                  std::span<double> x,
                                  int nrhs,
                                  SolveWorkspace &ws) {
    return check_and_refine_valid(ak.cleaned, cleaned, fkeep, ctrl, b, x, nrhs, ws);
}

} // namespace smf
