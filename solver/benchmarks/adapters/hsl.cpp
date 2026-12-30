#include "adapter.hpp"
#include "../common/ipopt_dynamic_scaling.hpp"
#include "smf/slack_elimination.hpp"
#include "smf/factor_indef.hpp"
#include "smf/ipm_session.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/refinement.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <chrono>
#include <cmath>
#include <algorithm>
#include <utility>

#if defined(SMF_HAS_MA27_IMPL) && SMF_HAS_MA27_IMPL
// MA27 double-precision Fortran interface (CoinHSL / libcoinhsl).
// gfortran ABI: all args by address, 32-bit ints, no hidden string lengths.
extern "C" {
void ma27id_(int* icntl, double* cntl);
void ma27ad_(int* n, int* nz, int* irn, int* icn, int* iw, int* liw,
             int* ikeep, int* iw1, int* nsteps, int* iflag, int* icntl,
             double* cntl, int* info, double* ops);
void ma27bd_(int* n, int* nz, int* irn, int* icn, double* a, int* la,
             int* iw, int* liw, int* ikeep, int* nsteps, int* maxfrt,
             int* iw1, int* icntl, double* cntl, int* info);
void ma27cd_(int* n, double* a, int* la, int* iw, int* liw, double* w,
             int* maxfrt, double* rhs, int* iw1, int* nsteps, int* icntl,
             int* info);
}
#endif

namespace smf::bench {

namespace {

// AdapterStats::order_hash: chains the perm of each new analysis a factor()
// used (AnalysisKeep::serial tells a new one from the last).
struct OrderHash {
    std::uint64_t hash = 0;
    std::uint64_t last_serial = 0;
    void add(const AnalysisKeep *ak) {
        if (ak == nullptr || ak->serial == last_serial) return;
        last_serial = ak->serial;
        std::uint64_t h = hash == 0 ? 1469598103934665603ull : hash;
        for (Int v : ak->perm) {
            h ^= static_cast<std::uint32_t>(v);
            h *= 1099511628211ull;
        }
        h ^= 0xffffffffull;  // analysis boundary
        h *= 1099511628211ull;
        hash = h;
    }
};

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

#if defined(SMF_HAS_MA27_IMPL) && SMF_HAS_MA27_IMPL
/// Real CoinHSL MA27 baseline adapter.
///
/// MA27 consumes 1-indexed COO triplets for the lower triangle, runs
/// ma27ad_ once per pattern in analyse() (its symbolic phase fills IKEEP /
/// the IW control array / NSTEPS), then ma27bd_ per numeric factorisation
/// (it overwrites A[] in place, so values are re-scattered into a_fac_
/// from the caller's span each call) and ma27cd_ per right-hand side.
///
/// Numerical qualification remains end-to-end: if the backend reports
/// success but produces a backward-error-failing solution, the harness
/// marks it Inaccurate rather than trusting factor success.
class Ma27Adapter final : public SolverAdapter {
public:
    AdapterIdentity identity() const override {
        AdapterIdentity id;
        id.solver_id = "ma27";
        id.version = "coinhsl-ma27";
        id.library_path = "libcoinhsl.dll";
        id.integer_abi = "int32";
        id.available = true;
        id.supports_spd = true;
        id.supports_indefinite = true;
        id.is_external_memory = false;
        return id;
    }

    void configure(const Control &ctrl, const std::string &track) override {
        ctrl_ = ctrl;
        track_ = track;
    }

    Outcome analyse(const CscLower &A) override {
        stats_ = AdapterStats{};
        analysed_ = false;
        factored_ = false;
        n_ = static_cast<int>(A.n);
        nz_ = static_cast<int>(A.nnz());

        // CSC lower -> 1-indexed COO, recording the CSC index of each COO
        // entry so factor() can scatter updated values in O(nnz).
        irn_.assign(static_cast<std::size_t>(nz_), 0);
        icn_.assign(static_cast<std::size_t>(nz_), 0);
        coo_src_.assign(static_cast<std::size_t>(nz_), 0);
        int p = 0;
        for (int j = 0; j < n_; ++j) {
            for (Int k = A.col_ptr[static_cast<std::size_t>(j)];
                 k < A.col_ptr[static_cast<std::size_t>(j) + 1]; ++k, ++p) {
                irn_[static_cast<std::size_t>(p)] =
                    static_cast<int>(A.row_idx[static_cast<std::size_t>(k)]) + 1;
                icn_[static_cast<std::size_t>(p)] = j + 1;
                coo_src_[static_cast<std::size_t>(p)] = static_cast<int>(k);
            }
        }

        ma27id_(icntl_, cntl_);
        icntl_[0] = 0; // error output unit (0 = suppress)
        icntl_[1] = 0; // warning output unit (0 = suppress)
        // CNTL(1) = pivot threshold; 0 -> pure Cholesky on SPD input.
        cntl_[0] = (ctrl_.matrix_type ==
                    MatrixType::RealSymmetricPositiveDefinite)
                       ? 0.0
                       : ctrl_.pivot_u;

        // Workspace allocation is timed: a real caller (IPOPT's MA27
        // interface) allocates it per symbolic phase, as smf's analyse does.
        const auto t0 = Clock::now();
        liw_ = 2 * nz_ + 3 * n_ + 1;
        iw_.assign(static_cast<std::size_t>(liw_), 0);
        ikeep_.assign(static_cast<std::size_t>(3 * n_), 0);
        std::vector<int> iw1(static_cast<std::size_t>(2 * n_), 0);
        nsteps_ = 0;
        int iflag = 0;
        info_[0] = 0;
        double ops = 0.0;

        ma27ad_(&n_, &nz_, irn_.data(), icn_.data(), iw_.data(), &liw_,
                ikeep_.data(), iw1.data(), &nsteps_, &iflag, icntl_, cntl_,
                info_, &ops);
        const auto t1 = Clock::now();
        stats_.analyse_ms = ms_since(t0, t1);
        stats_.flops = ops;

        if (info_[0] != 0) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "ma27ad_ info(1)=" + std::to_string(info_[0]);
            return stats_.outcome;
        }

        // INFO(5) = NRLNEC and INFO(6) = NIRNEC are the minimum real and
        // integer workspace for the numeric phase. Size them like IPOPT's
        // MA27 interface (5x the minimum); factor() grows and retries on
        // IFLAG -3 / -4 when pivoting needs more.
        la_ = std::max(2 * nz_, 5 * info_[4]) + 2 * n_ + 200;
        liw2_ = std::max(2 * nz_, 5 * info_[5]) + 2 * n_ + 200;
        if (liw2_ > liw_) iw_.resize(static_cast<std::size_t>(liw2_));
        a_fac_.assign(static_cast<std::size_t>(la_), 0.0);
        // MA27BD uses IW1 as a work stack of up to ~2n+nsteps entries.
        iw1_.assign(static_cast<std::size_t>(2 * n_ + nsteps_ + 100), 0);

        analysed_ = true;
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    Outcome factor(std::span<const double> values) override {
        if (!analysed_) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "factor called before analyse";
            return stats_.outcome;
        }
        auto scatter = [&] {
            for (int p = 0; p < nz_; ++p) {
                a_fac_[static_cast<std::size_t>(p)] =
                    values[static_cast<std::size_t>(
                        coo_src_[static_cast<std::size_t>(p)])];
            }
        };
        scatter();

        int maxfrt = 0;
        const auto t0 = Clock::now();
        // Workspace too small (-3: IW, -4: A): grow at least 2x, as IPOPT's
        // MA27 interface does, and refactorize. Retries are timed.
        for (int attempt = 0; attempt < 16; ++attempt) {
            ma27bd_(&n_, &nz_, irn_.data(), icn_.data(), a_fac_.data(), &la_,
                    iw_.data(), &liw2_, ikeep_.data(), &nsteps_, &maxfrt,
                    iw1_.data(), icntl_, cntl_, info_);
            if (info_[0] == -3) {
                liw2_ = std::max(2 * liw2_, info_[1]);
                iw_.resize(static_cast<std::size_t>(liw2_));
            } else if (info_[0] == -4) {
                la_ = std::max(2 * la_, info_[1]);
                a_fac_.resize(static_cast<std::size_t>(la_));
            } else {
                break;
            }
            scatter();
        }
        const auto t1 = Clock::now();
        stats_.factor_ms = ms_since(t0, t1);

        // MA27 info(1): 0 success; negative = argument/workspace errors;
        // positive warnings — notably 3 = matrix found singular. Verified
        // empirically against the CoinHSL 2024.5.15 MinGW build.
        if (info_[0] < 0) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "ma27bd_ info(1)=" + std::to_string(info_[0]);
            return stats_.outcome;
        }
        // INFO(1) = 3 is a warning: the matrix is rank deficient and MA27 has
        // factorized it anyway (INFO(2) = the rank). The solve goes ahead and
        // the harness judges the answer by its backward error, as it does for
        // MA57 and MA97, which do not stop on a singular matrix either.
        if (info_[0] != 0 && info_[0] != 3) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "ma27bd_ info(1)=" + std::to_string(info_[0]);
            return stats_.outcome;
        }
        maxfrt_ = maxfrt;
        factored_ = true;
        // Verified empirically: INFO(15) = #negative eigenvalues. The zero
        // ones are what the rank leaves, INFO(2) when INFO(1) = 3.
        stats_.inertia_neg = info_[14];
        stats_.inertia_zero = info_[0] == 3 ? n_ - info_[1] : 0;
        stats_.inertia_pos = n_ - stats_.inertia_neg - stats_.inertia_zero;
        // INFO(9) = NRLBDU: real storage actually used by the factors.
        stats_.factor_entries = info_[8];
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    Outcome solve(std::span<double> b_and_x, int nrhs) override {
        if (!factored_) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "solve called without valid factor";
            return stats_.outcome;
        }
        if (nrhs <= 0 ||
            b_and_x.size() < static_cast<std::size_t>(n_) *
                             static_cast<std::size_t>(nrhs)) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "solve buffer too small";
            return stats_.outcome;
        }
        std::vector<double> w(
            static_cast<std::size_t>(std::max(maxfrt_, 1)), 0.0);
        const auto t0 = Clock::now();
        for (int r = 0; r < nrhs; ++r) {
            ma27cd_(&n_, a_fac_.data(), &la_, iw_.data(), &liw2_, w.data(),
                    &maxfrt_, b_and_x.data() + static_cast<std::size_t>(r) * n_,
                    iw1_.data(), &nsteps_, icntl_, info_);
            if (info_[0] != 0) break;
        }
        const auto t1 = Clock::now();
        stats_.solve_ms = ms_since(t0, t1);
        if (info_[0] != 0) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "ma27cd_ info(1)=" + std::to_string(info_[0]);
            return stats_.outcome;
        }
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    AdapterStats stats() const override { return stats_; }

private:
    Control ctrl_{};
    std::string track_ = "recommended";
    bool analysed_ = false;
    bool factored_ = false;
    int n_ = 0;
    int nz_ = 0;
    int nsteps_ = 0;
    int la_ = 0;
    int liw_ = 0;
    int liw2_ = 0;
    int maxfrt_ = 0;
    int icntl_[30] = {};
    double cntl_[5] = {};
    int info_[20] = {};
    std::vector<int> irn_, icn_, coo_src_;
    std::vector<int> iw_, ikeep_, iw1_;
    std::vector<double> a_fac_;
    AdapterStats stats_{};
};
#endif // SMF_HAS_MA27_IMPL

class SmfSolverAdapter final : public SolverAdapter {
public:
    AdapterIdentity identity() const override {
        AdapterIdentity id;
        id.solver_id = "smf";
        id.version = "0.2.1";
        id.library_path = "in-tree:libsmf";
        id.integer_abi = "int32_offsets64";
        id.available = true;
        id.supports_spd = true;
        id.supports_indefinite = true;
        id.is_external_memory = false;
        return id;
    }

    void configure(const Control &ctrl, const std::string &track) override {
        ctrl_ = ctrl;
        track_ = track;
        // A singular matrix is factorized to the end and its answer checked
        // by the harness, as for the other solvers (see factor()).
        ctrl_.continue_on_singular = true;
        // With continue_on_singular off, the library's default, a first
        // factor with rounding-error pivots that solves is kept. It is on
        // here only for the harness to get a factor to judge, so it must not
        // add a second factorization that the default would not make.
        // SMF_BENCH_EXACT_ZERO_PIVOTS=1 allows it.
        const char *ez = std::getenv("SMF_BENCH_EXACT_ZERO_PIVOTS");
        ctrl_.exact_zero_pivots = ez != nullptr && ez[0] == '1';
        // SMF_BENCH_REFINE_ALWAYS=1: refine every solve, not only after
        // static pivots (refinement experiments).
        const char *ra = std::getenv("SMF_BENCH_REFINE_ALWAYS");
        refine_always_ = ra != nullptr && ra[0] == '1';
        // smf's automatic ordering is AutoParallel (AMD, plus METIS nested
        // dissection above n = 8192 when AMD's predicted factor is dear per
        // row; the cheaper is kept): it is what the C API's SMF_ORDER_AUTO
        // and the IPOPT plugin run, and what the manifests' track
        // definitions state ("smf default ordering (AutoParallel + Predicted
        // matching, as the plugin)"). The C++ Control still defaults to
        // AutoSerial (AMD only), so the adapter selects it on every track and
        // matrix type. Until 2026-11-23 it did so for SPD on the recommended
        // track only, and every indefinite case ran AMD-only: on the sealed
        // SuiteSparse board's 3D PDE matrices that made the factor 1.3-2.6x
        // larger (SiO 263M -> 115M entries, Lin 215M -> 109M, CurlCurl_1
        // 185M -> 83M). bench_replay --ordering amd pins AMD.
        if (ctrl_.ordering == OrderingMethod::AutoSerial) {
            ctrl_.ordering = OrderingMethod::AutoParallel;
        }
    }

    Outcome analyse(const CscLower &A) override {
        stats_ = AdapterStats{};
        order_ = OrderHash{};
        // The caller keeps A (and each factor()'s values) alive: no copy.
        pattern_ = &A;
        refine_pattern_ready_ = false;
        refine_values_set_ = false;
        Info info;
        const auto t0 = Clock::now();
        ak_ = solver_.analyse(A, ctrl_, info);
        const auto t1 = Clock::now();
        stats_.analyse_ms = ms_since(t0, t1);
        stats_.has_analyse_phases = true;
        stats_.analyse_phases = info.analyse_phases;
        if (!ak_ || info.status != ErrorCode::Success) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "smf::Solver::analyse failed";
            return stats_.outcome;
        }
        stats_.trial_skipped = ak_->matching_trial_skipped ? 1 : 0;
        stats_.gate_flops_per_row = ak_->matching_gate_flops_per_row;
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    Outcome factor(std::span<const double> values) override {
        if (!ak_) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "factor called before analyse";
            return stats_.outcome;
        }
        if (values.size() != pattern_->values.size()) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "values size mismatch";
            return stats_.outcome;
        }
        values_ = values;
        refine_values_set_ = false;
        summed_set_ = false;

        Info info;
        const auto t0 = Clock::now();
        const FactorStatus fs = solver_.factor(*ak_, values, ctrl_, info, fk_, nws_);
        const auto t1 = Clock::now();
        stats_.factor_ms = ms_since(t0, t1);
        stats_.inertia_pos = info.num_positive;
        stats_.inertia_neg = info.num_negative;
        stats_.inertia_zero = info.num_zero;
        stats_.delayed_pivots = info.delayed_pivots;
        stats_.delay_rescales = info.delay_rescales;
        stats_.delay_early_stops = info.delay_early_stops;
        stats_.delay_try_ms = info.delay_try_seconds * 1e3;
        stats_.delay_matching_ms = info.delay_matching_seconds * 1e3;
        stats_.skip_trial_rescues = info.skip_trial_rescues;
        stats_.skip_trial_fallbacks = info.skip_trial_fallbacks;
        const double free_work = fk_.analysis != nullptr ? delay_free_front_work(*fk_.analysis) : 0.0;
        stats_.work_ratio = free_work > 0.0 ? info.front_work / free_work : 0.0;
        stats_.slack_armed = info.slack_pairs > 0 ? 1 : 0;
        stats_.slack_fallbacks = info.slack_fallbacks;
        stats_.threads_used = info.threads_used;
        stats_.parallel_subtrees = info.parallel_subtrees;
        stats_.top_part_fronts = info.top_part_fronts;
        stats_.top_part_queue_pops = info.top_part_queue_pops;
        stats_.subtree_ms = info.subtree_seconds * 1e3;
        stats_.top_ms = info.top_seconds * 1e3;
        stats_.gather_ms = info.gather_seconds * 1e3;
        stats_.solve_threads = fk_.solve_threads;
        static_pivots_ = info.static_pivots;
        stats_.static_pivots = info.static_pivots;
        stats_.static_fallback = info.static_fallback;
        stats_.static_rejects = info.static_rejects;
        stats_.pivot_growth = info.pivot_growth;
        stats_.aptp_failed_columns = info.aptp_failed_columns;
        stats_.posdef_lapack_fronts = info.posdef_lapack_fronts;
        stats_.factor_entries = info.actual_factor_entries;
        stats_.flops = info.actual_flops;
        order_.add(fk_.analysis);
        stats_.order_hash = order_.hash;

        if (fs == FactorStatus::Success) {
            if (ctrl_.matrix_type == MatrixType::RealSymmetricPositiveDefinite) {
                stats_.inertia_pos = static_cast<int>(pattern_->n);
                stats_.inertia_neg = 0;
                stats_.inertia_zero = 0;
            }
            stats_.outcome = Outcome::Success;
            return Outcome::Success;
        }
        if (info.status == ErrorCode::AllocationError) {
            stats_.outcome = Outcome::OutOfMemory;
            stats_.reason = "allocation / storage overflow";
            return stats_.outcome;
        }
        if (info.status == ErrorCode::IllegalValue) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "invalid input values";
            return stats_.outcome;
        }
        // Singular with a factor (Control::continue_on_singular): solve with
        // it. Whether the answer is any good is the harness's backward-error
        // check, the same test every solver's answer goes through.
        if (fs == FactorStatus::Singular && info.status == ErrorCode::SingularMatrix &&
            !fk_.factor_values.empty()) {
            stats_.outcome = Outcome::Success;
            return Outcome::Success;
        }
        stats_.outcome = Outcome::Singular;
        stats_.reason = "singular or not positive definite";
        return stats_.outcome;
    }

    Outcome solve(std::span<double> b_and_x, int nrhs) override {
        if (!ak_ || (fk_.status != FactorStatus::Success && fk_.status != FactorStatus::Singular)) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "solve called without valid factor";
            return stats_.outcome;
        }
        const int n = static_cast<int>(pattern_->n);
        if (nrhs <= 0 || b_and_x.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs)) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "solve buffer too small";
            return stats_.outcome;
        }
        Info info;
        const auto t0 = Clock::now();
        // A statically pivoted factor is of a perturbed matrix, and a
        // static-path one has unbounded growth: refine against the true
        // matrix (refinement_advised), as PARDISO does after perturbations.
        const bool do_refine = refinement_advised(fk_) || refine_always_;
        // Any other solve is checked, and refined on a miss, as the library's
        // own full solves are (Control::check_solution).
        const bool do_check = !do_refine && !correction_ && ctrl_.check_solution;
        if (do_refine || do_check) rhs_copy_.assign(b_and_x.begin(), b_and_x.begin() + static_cast<std::ptrdiff_t>(n) * nrhs);
        int rc = solver_.solve(fk_, ctrl_, info, b_and_x.data(), n, nrhs, sws_);
        stats_.refine_iterations = -1;
        stats_.refine_fgmres = false;
        stats_.refine_omega_start = -1.0;
        if (rc == 0 && do_refine) {
            // The refinement matrix is prepared once per pattern and its
            // values set once per factor (O(nnz)), not rebuilt and sorted
            // on every solve: the same iteration (refinement.hpp).
            if (!refine_pattern_ready_) {
                refine_pattern_ready_ = prepare_refine_matrix(*pattern_, refine_mat_) == ErrorCode::Success;
                refine_values_set_ = false;
            }
            if (refine_pattern_ready_ && !refine_values_set_) {
                set_refine_values(values_, refine_mat_);
                refine_values_set_ = true;
            }
            CscLower current;
            if (!refine_pattern_ready_) {
                current = *pattern_;
                current.values.assign(values_.begin(), values_.end());
            }
            const RefinementResult rr = refine_pattern_ready_
                ? refine(refine_mat_, fk_, ctrl_, rhs_copy_,
                         b_and_x.first(static_cast<std::size_t>(n) * nrhs), nrhs, sws_)
                : refine(current, fk_, ctrl_, rhs_copy_,
                         b_and_x.first(static_cast<std::size_t>(n) * nrhs), nrhs, sws_);
            stats_.refine_iterations = rr.iterations;
            stats_.refine_fgmres = rr.method_used == RefineMethod::Fgmres;
            stats_.refine_omega_start = rr.omega_start;
        } else if (rc == 0 && do_check && (ak_->input_clean || summed_values_ready())) {
            const bool clean = ak_->input_clean;
            const RefinementResult rr = check_and_refine(*ak_,
                                                         clean ? values_ : std::span<const double>(summed_),
                                                         fk_, ctrl_, rhs_copy_,
                                                         b_and_x.first(static_cast<std::size_t>(n) * nrhs), nrhs, sws_);
            stats_.refine_iterations = rr.iterations;
            stats_.refine_fgmres = rr.method_used == RefineMethod::Fgmres;
            stats_.refine_omega_start = rr.omega_start;
            needed_fgmres_ = stats_.refine_fgmres;
        }
        const auto t1 = Clock::now();
        stats_.solve_ms = ms_since(t0, t1);
        if (rc != 0) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "smf::Solver::solve failed";
            return stats_.outcome;
        }
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    // Not checked. The harness' refinement loop computes the backward errors
    // of every iterate itself, as IPOPT does around its linear solver, and a
    // correction only has to reduce them. Checking each correction as well
    // doubled the residual work and refined corrections to an accuracy nobody
    // needs: kineticBatchReactor_6 took 1.5 times as long (8.5 -> 12.9 ms).
    // Exception: when the full solve needed FGMRES, plain steps with this
    // factor do not reduce the error, so the corrections are checked and
    // refined too. Without it the loop undoes the refined solution of
    // kkt_nsct (omega 1e-9 -> 1.5e-5). Without the safeguard for rows of
    // roundoff, for the same reason: the loop adds the correction to x, where
    // those rows are not roundoff.
    Outcome solve_correction(std::span<double> r) override {
        const bool weak_factor = needed_fgmres_;
        correction_ = !weak_factor;
        const bool safeguard = std::exchange(ctrl_.check_safeguard, false);
        const Outcome out = solve(r, 1);
        ctrl_.check_safeguard = safeguard;
        correction_ = false;
        needed_fgmres_ = weak_factor;
        return out;
    }

    AdapterStats stats() const override { return stats_; }

private:
    // values_ on ak_->cleaned's pattern, for input with duplicates or unsorted
    // rows; set once per factor.
    bool summed_values_ready() {
        if (!summed_set_) summed_set_ = cleaned_values(*ak_, values_, summed_);
        return summed_set_;
    }

    std::vector<double> summed_;
    bool summed_set_ = false;
    bool correction_ = false;     // this solve is an unchecked correction
    bool needed_fgmres_ = false;  // the last full solve's check fell back to FGMRES
    Control ctrl_{};
    std::string track_ = "recommended";
    Solver solver_;
    const CscLower *pattern_ = nullptr;
    std::span<const double> values_;
    std::unique_ptr<AnalysisKeep> ak_;
    FactorKeep fk_;
    NumericWorkspace nws_;
    SolveWorkspace sws_;
    AdapterStats stats_{};
    OrderHash order_;
    int static_pivots_ = 0;
    bool refine_always_ = false;
    std::vector<double> rhs_copy_;
    RefineMatrix refine_mat_;           // refine()'s matrix of pattern_ (prepared on first use)
    bool refine_pattern_ready_ = false;
    bool refine_values_set_ = false;    // refine_mat_ holds values_
};

/// smf through IpmSession (make_smf_ipm_adapter): the MA97 plugin's path
/// inside IPOPT with only the static mode on; or with the plugin's own
/// IpmControl (make_smf_ipopt_plugin_adapter).
class SmfIpmSessionAdapter final : public SolverAdapter {
public:
    SmfIpmSessionAdapter(StaticMode mode, bool static_zero) {
        ipm_.learn_inertia = false;
        ipm_.abort_on_wrong_inertia = false;
        ipm_.reanalyse = false;
        ipm_.static_mode = mode;
        ipm_.static_as_zero = static_zero;
    }
    // The ipopt-plugin track: also emulates IPOPT's default dynamic scaling
    // around the plugin's per-call scaling decision (see factor()).
    SmfIpmSessionAdapter(const IpmControl &ipm, std::string label)
        : ipm_(ipm), label_(std::move(label)), ipopt_scaling_(true) {}

    AdapterIdentity identity() const override {
        AdapterIdentity id;
        id.solver_id = "smf";
        id.version = "0.2.1";
        id.library_path = "in-tree:libsmf (" + label_ + ")";
        id.integer_abi = "int32_offsets64";
        id.available = true;
        id.supports_spd = true;
        id.supports_indefinite = true;
        id.is_external_memory = false;
        return id;
    }

    // The plugin's IPOPT settings on top of the caller's Control: a singular
    // factor is still returned (MA97 action = 0) and the pattern is refactored
    // many times.
    void configure(const Control &ctrl, const std::string &) override {
        ctrl_ = ctrl;
        ctrl_.continue_on_singular = true;
        ctrl_.expected_refactors = kIpoptExpectedRefactors;
    }

    Outcome analyse(const CscLower &A) override {
        stats_ = AdapterStats{};
        order_ = OrderHash{};
        pattern_ = &A;
        const auto t0 = Clock::now();
        // Deferred to the first factor(), which has values (as in the plugin).
        const ErrorCode ec = session_.analyse(A, {}, ctrl_, ipm_);
        stats_.analyse_ms = ms_since(t0, Clock::now());
        analysed_ = false;
        ipopt_dyn_.reset();
        cascade_ = Ma97CascadeState{};
        if (ec != ErrorCode::Success) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "smf::IpmSession::analyse failed";
            return stats_.outcome;
        }
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    Outcome factor(std::span<const double> values) override {
        if (!pattern_) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "factor called before analyse";
            return stats_.outcome;
        }
        if (values.size() != pattern_->values.size()) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "values size mismatch";
            return stats_.outcome;
        }
        // ipopt-plugin track: IPOPT 3.14's default dynamic scaling
        // (IpoptDynamicScaling, common/ipopt_dynamic_scaling.hpp): MC64 is
        // requested on the factor after a successful one with num_delay -
        // numdelay_ > 0.05 n (numdelay_: the delays of the last MC64 factor),
        // and the returned scale is passed back on later factors. The plugin
        // answers each call through smf::ma97_scaling_call(), as here.
        Control c = ctrl_;
        Ma97ScalingCall call;
        if (ipopt_scaling_) {
            if (ipopt_dyn_.mc64_requested()) c.scaling = ScalingMethod::Matching;  // MA97 scaling = 1
            const AnalysisKeep *ak = session_.analysis_keep();
            // As the plugin: the full matrix's own analysis decides (slack plan).
            const bool rejected = ak != nullptr && (c.scaling == ScalingMethod::Matching
                                                        ? slack_full_analysis(*ak).matching_rejected
                                                        : ak->matching_rejected);
            call = ma97_scaling_call(c, rejected, ipopt_dyn_.scale(),
                                     static_cast<int>(pattern_->n), cascade_.cascade());
        }
        const bool mc64_request = ipopt_scaling_ && ipopt_dyn_.mc64_requested();
        // A computed scale is passed back (the plugin): not through the slack plan.
        if (call.computed) c.slack_elimination = SlackElimination::Off;
        session_.set_control(c);
        if (call.reuse) session_.set_user_scale(ipopt_dyn_.scale());
        const auto t0 = Clock::now();
        IpmFactorStatus st = session_.factor(values);
        // The plugin's stale-scale retry (smf_ma97_plugin.cpp, ma97_factor_d).
        if (plugin_stale_scale_retry() && call.reuse && st == IpmFactorStatus::Singular) {
            Control fresh = c;
            fresh.scaling = ScalingMethod::Matching;
            fresh.slack_elimination = SlackElimination::Off;
            session_.set_control(fresh);
            const IpmFactorStatus retried = session_.factor(values);
            if (retried == IpmFactorStatus::Ok || retried == IpmFactorStatus::Singular) {
                st = retried;
                call.computed = true;
            } else {
                session_.set_control(c);
                session_.set_user_scale(ipopt_dyn_.scale());
                st = session_.factor(values);
            }
        }
        const double ms = ms_since(t0, Clock::now());
        const Info &info = session_.info();
        if (ipopt_scaling_) {
            ipopt_dyn_.after_factor(st, call, session_.factor_keep().scale, static_cast<int>(info.delayed_pivots),
                                    static_cast<int>(pattern_->n));
            // The plugin's cascade memory (smf_ma97_plugin.cpp, ma97_factor_d).
            if ((st == IpmFactorStatus::Ok || st == IpmFactorStatus::Singular) && session_.analysis_keep() != nullptr) {
                const AnalysisKeep &fak = *session_.analysis_keep();
                const double free_work = cascade_.free_work_of(fak.serial, [&fak] { return delay_free_front_work(fak); });
                cascade_.after_factor(info.front_work, free_work, call.cascade_honoured && call.computed);
            }
            stats_.work_ratio = cascade_.last_work_ratio;
            stats_.mc64_answer = !mc64_request ? 0 : call.unit_scale ? 1 : call.cascade_honoured ? 3 : 2;
        }
        // The first factor() runs the deferred analysis: count it as analysis.
        const double analyse_ms = analysed_ ? 0.0 : 1e3 * info.analyse_seconds;
        analysed_ = analysed_ || session_.analysis_keep() != nullptr;
        stats_.analyse_ms += analyse_ms;
        if (analyse_ms > 0.0) {
            stats_.has_analyse_phases = true;
            stats_.analyse_phases = info.analyse_phases;
        }
        stats_.factor_ms = ms - analyse_ms;
        const InertiaCounts in = session_.inertia();
        stats_.inertia_pos = in.positive;
        stats_.inertia_neg = in.negative;
        stats_.inertia_zero = in.zero;
        stats_.delayed_pivots = info.delayed_pivots;
        stats_.static_pivots = info.static_pivots;
        stats_.static_fallback = info.static_fallback;
        stats_.static_rejects = info.static_rejects;
        stats_.pivot_growth = info.pivot_growth;
        stats_.aptp_failed_columns = info.aptp_failed_columns;
        stats_.posdef_lapack_fronts = info.posdef_lapack_fronts;
        stats_.factor_entries = info.actual_factor_entries;
        stats_.flops = info.actual_flops;
        stats_.skip_trial_rescues = info.skip_trial_rescues;
        stats_.slack_armed = info.slack_pairs > 0 ? 1 : 0;
        stats_.slack_fallbacks = info.slack_fallbacks;
        if (const AnalysisKeep *gk = session_.analysis_keep()) {
            stats_.trial_skipped = gk->matching_trial_skipped ? 1 : 0;
            stats_.gate_flops_per_row = gk->matching_gate_flops_per_row;
        }
        order_.add(session_.factor_keep().analysis);
        stats_.order_hash = order_.hash;
        switch (st) {
        case IpmFactorStatus::Ok:
            stats_.outcome = Outcome::Success;
            stats_.reason.clear();
            break;
        case IpmFactorStatus::Singular:
            stats_.outcome = Outcome::Singular;
            stats_.reason = "singular factor (zero pivots)";
            break;
        default:
            stats_.outcome = info.status == ErrorCode::AllocationError ? Outcome::OutOfMemory : Outcome::Failed;
            stats_.reason = "smf::IpmSession::factor failed";
            break;
        }
        return stats_.outcome;
    }

    Outcome solve(std::span<double> b_and_x, int nrhs) override {
        if (!pattern_) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "solve called without valid factor";
            return stats_.outcome;
        }
        const int n = static_cast<int>(pattern_->n);
        if (nrhs <= 0 || b_and_x.size() < static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs)) {
            stats_.outcome = Outcome::InvalidInput;
            stats_.reason = "solve buffer too small";
            return stats_.outcome;
        }
        const auto t0 = Clock::now();
        const int rc = session_.solve(b_and_x.data(), n, nrhs);
        stats_.solve_ms = ms_since(t0, Clock::now());
        if (rc != 0) {
            stats_.outcome = Outcome::Failed;
            stats_.reason = "smf::IpmSession::solve failed";
            return stats_.outcome;
        }
        stats_.outcome = Outcome::Success;
        return Outcome::Success;
    }

    AdapterStats stats() const override { return stats_; }

private:
    Control ctrl_{};
    IpmControl ipm_{};
    std::string label_ = "IpmSession";
    bool ipopt_scaling_ = false;   // emulate IPOPT's dynamic scaling (ipopt-plugin)
    IpoptDynamicScaling ipopt_dyn_;  // IPOPT's side: MC64 requests and the scale it holds
    Ma97CascadeState cascade_;       // the plugin's side: do unscaled factorizations cascade
    IpmSession session_;
    const CscLower *pattern_ = nullptr;
    bool analysed_ = false;
    OrderHash order_;
    AdapterStats stats_{};
};

class UnavailableOrExternalHslAdapter final : public SolverAdapter {
public:
    explicit UnavailableOrExternalHslAdapter(std::string hsl_id)
        : hsl_id_(std::move(hsl_id)) {}

    AdapterIdentity identity() const override {
        AdapterIdentity id;
        id.solver_id = hsl_id_;
        id.version = "not-linked";
        id.library_path = "unavailable";
        id.integer_abi = "int32";
        id.available = false;
        id.supports_spd = true;
        id.supports_indefinite = (hsl_id_ != "ma87");
        id.is_external_memory = (hsl_id_ == "ma77");
        return id;
    }

    void configure(const Control &, const std::string &) override {}

    Outcome analyse(const CscLower &) override {
        stats_.outcome = Outcome::Unavailable;
        stats_.reason = "Genuine HSL " + hsl_id_ + " library is not installed";
        return Outcome::Unavailable;
    }

    Outcome factor(std::span<const double>) override {
        stats_.outcome = Outcome::Unavailable;
        stats_.reason = "Genuine HSL " + hsl_id_ + " library is not installed";
        return Outcome::Unavailable;
    }

    Outcome solve(std::span<double>, int) override {
        stats_.outcome = Outcome::Unavailable;
        stats_.reason = "Genuine HSL " + hsl_id_ + " library is not installed";
        return Outcome::Unavailable;
    }

    AdapterStats stats() const override { return stats_; }

private:
    std::string hsl_id_;
    AdapterStats stats_{Outcome::Unavailable, "not installed"};
};

} // namespace

std::unique_ptr<SolverAdapter> make_smf_adapter() {
    return std::make_unique<SmfSolverAdapter>();
}

std::unique_ptr<SolverAdapter> make_smf_ipm_adapter(StaticMode mode, bool static_zero) {
    return std::make_unique<SmfIpmSessionAdapter>(mode, static_zero);
}

std::unique_ptr<SolverAdapter> make_smf_ipopt_plugin_adapter(const IpmControl &ipm) {
    return std::make_unique<SmfIpmSessionAdapter>(ipm, "IpmSession, ipopt-plugin");
}

std::optional<StaticMode> parse_ipm_static(const std::string &name) {
    if (name == "off") return StaticMode::Off;
    if (name == "fallback") return StaticMode::Fallback;
    if (name == "regularized") return StaticMode::Regularized;
    return std::nullopt;
}

std::unique_ptr<SolverAdapter> make_hsl_adapter(const std::string &hsl_id) {
#if defined(SMF_HAS_MA27_IMPL) && SMF_HAS_MA27_IMPL
    if (hsl_id == "ma27") return std::make_unique<Ma27Adapter>();
#endif
    if (hsl_id == "ma97") return make_hsl_ma97_adapter();
    if (hsl_id == "ma57") return make_hsl_ma57_adapter();
    return std::make_unique<UnavailableOrExternalHslAdapter>(hsl_id);
}

std::unique_ptr<SolverAdapter> make_solver_adapter(const std::string &solver_id) {
    if (solver_id == "smf") return make_smf_adapter();
    if (solver_id == "ma27" || solver_id == "ma57" || solver_id == "ma77" ||
        solver_id == "ma86" || solver_id == "ma87" || solver_id == "ma97") {
        return make_hsl_adapter(solver_id);
    }
    if (solver_id == "ssids") return make_spral_ssids_adapter();
    if (solver_id == "mumps") return make_mumps_adapter();
    if (solver_id == "mkl_pardiso" || solver_id == "panua_pardiso") {
        return make_pardiso_adapter(solver_id);
    }
    if (solver_id == "cholmod") return make_cholmod_adapter();
    if (solver_id == "cudss") return make_cudss_adapter();
    return nullptr;
}

std::vector<std::string> all_registered_adapter_ids() {
    return {
        "smf",
        "ma27",
        "ma57",
        "ma77",
        "ma86",
        "ma87",
        "ma97",
        "ssids",
        "mumps",
        "mkl_pardiso",
        "panua_pardiso",
        "cholmod",
        "cudss"
    };
}

} // namespace smf::bench
