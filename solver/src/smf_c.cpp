/**
 * @file smf_c.cpp
 * @brief Pure C ABI implementation — wraps smf::Solver and smf::IpmSession.
 *
 * C++ exceptions are caught at every boundary; never let them propagate into C.
 */

#include "smf/smf_c.h"

#include "smf/analysis.hpp"
#include "smf/blas_thread_guard.hpp"
#include "smf/control.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/factor_access.hpp"
#include "smf/info.hpp"
#include "smf/ipm_session.hpp"
#include "smf/ipm_session_cache.hpp"
#include "smf/ipopt_plugin_control.hpp"
#include "smf/refinement.hpp"
#include "smf/slack_elimination.hpp"
#include "smf/solver.hpp"
#include "smf/types.hpp"
#include "smf/workspace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef small
#undef small
#endif
#else
#include <dlfcn.h>
#endif

#ifndef SMF_VERSION_STR
#  define SMF_VERSION_STR "0.3.10"
#endif
#ifndef SMF_BLAS_BACKEND_STR
#  define SMF_BLAS_BACKEND_STR "unknown"
#endif

/* -------------------------------------------------------------------------
 * Version & build introspection
 * ------------------------------------------------------------------------- */

int smf_c_abi_version(void) {
    return SMF_C_ABI_VERSION;
}

const char* smf_version(void) {
    return SMF_VERSION_STR;
}

const char* smf_blas_backend(void) {
    return SMF_BLAS_BACKEND_STR;
}

/* -------------------------------------------------------------------------
 * Internal concrete structs for simple handle API
 * ------------------------------------------------------------------------- */

struct smf_analysis_s {
    std::unique_ptr<smf::AnalysisKeep> keep;   ///< symbolic analysis result
    int                                n;      ///< matrix order (cached)
    std::size_t                        nnz;    ///< entries of the analysed matrix
    smf::Pivoting                      pivoting = smf::Pivoting::Threshold;
    bool                               check = true;  ///< smf_set_solve_check
    int                                num_threads = 1;  ///< of the factorizations and solves
};

struct smf_factor_s {
    std::unique_ptr<smf::FactorKeep>   keep;   ///< numerical factor
    int                                pos;    ///< positive eigenvalue count
    int                                neg;    ///< negative eigenvalue count
    int                                zero;   ///< zero     eigenvalue count
    std::unique_ptr<smf::RefineMatrix> refine; ///< static-path refinement matrix
    /// The factored values in the order of the analysis' cleaned pattern, for
    /// the accuracy check of full solves (empty: no check). Never written
    /// after smf_factor: solves of one factor may run concurrently.
    std::vector<double>                values;
    std::uint64_t                      analysis_serial = 0; ///< AnalysisKeep::serial of that pattern
};

static int map_error(smf::ErrorCode ec) noexcept {
    switch (ec) {
    case smf::ErrorCode::Success:
        return SMF_OK;
    case smf::ErrorCode::SingularMatrix:
    case smf::ErrorCode::NotPositiveDefinite:
        return SMF_ERR_SINGULAR;
    case smf::ErrorCode::IllegalValue:
    case smf::ErrorCode::NotInitialised:
        return SMF_ERR_INVALID_ARG;
    default:
        return SMF_ERR_INTERNAL;
    }
}

/* -------------------------------------------------------------------------
 * Simple C API
 * ------------------------------------------------------------------------- */

static int analyse(const smf_csc_t* csc, int mtype, int num_threads, smf_analysis_t* out) {
    if (!csc || !out) {
        return SMF_ERR_INVALID_ARG;
    }
    if (csc->n < 0 || !csc->col_ptr || !csc->row_idx || !csc->values) {
        return SMF_ERR_INVALID_ARG;
    }

    try {
        smf::CscLower A;
        A.n = static_cast<smf::Int>(csc->n);

        const int nnz = csc->col_ptr[csc->n];
        if (csc->col_ptr[0] != 0 || nnz < 0) {
            return SMF_ERR_INVALID_ARG;
        }
        A.col_ptr.assign(csc->col_ptr, csc->col_ptr + csc->n + 1);
        A.row_idx.assign(csc->row_idx, csc->row_idx + nnz);
        A.values.assign(csc->values, csc->values + nnz);

        smf::Control ctrl;
        ctrl.matrix_type = mtype == SMF_POSDEF ? smf::MatrixType::RealSymmetricPositiveDefinite
                                               : smf::MatrixType::RealSymmetricIndefinite;
        ctrl.num_threads = num_threads;

        smf::Info info;
        smf::Solver solver;

        auto keep = solver.analyse(A, ctrl, info);
        if (!keep) {
            return map_error(info.status);
        }

        auto* h = new smf_analysis_s;
        h->keep = std::move(keep);
        h->n    = csc->n;
        h->nnz  = static_cast<std::size_t>(nnz);
        h->num_threads = num_threads;

        *out = h;
        return SMF_OK;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

int smf_analyse(const smf_csc_t* csc, smf_analysis_t* out) {
    return analyse(csc, SMF_INDEF, 1, out);
}

int smf_analyse_threads(const smf_csc_t* csc, int mtype, int num_threads, smf_analysis_t* out) {
    if ((mtype != SMF_POSDEF && mtype != SMF_INDEF) || num_threads < 0) {
        return SMF_ERR_INVALID_ARG;
    }
    return analyse(csc, mtype, num_threads > 0 ? num_threads : smf::plugin_num_threads(), out);
}

int smf_set_pivoting(smf_analysis_t analysis, int pivoting) {
    if (!analysis) {
        return SMF_ERR_INVALID_ARG;
    }
    switch (pivoting) {
    case SMF_PIVOTING_THRESHOLD:
        analysis->pivoting = smf::Pivoting::Threshold;
        return SMF_OK;
    case SMF_PIVOTING_STATIC:
        analysis->pivoting = smf::Pivoting::Static;
        return SMF_OK;
    default:
        return SMF_ERR_INVALID_ARG;
    }
}

int smf_set_solve_check(smf_analysis_t analysis, int enabled) {
    if (!analysis) {
        return SMF_ERR_INVALID_ARG;
    }
    analysis->check = enabled != 0;
    return SMF_OK;
}

int smf_factor(smf_analysis_t analysis,
               const double*  values,
               int            mtype,
               smf_factor_t*  out) {
    if (!analysis || !values || !out) {
        return SMF_ERR_INVALID_ARG;
    }
    if (mtype != SMF_POSDEF && mtype != SMF_INDEF) {
        return SMF_ERR_INVALID_ARG;
    }

    try {
        smf::Control ctrl;
        if (mtype == SMF_POSDEF) {
            ctrl.matrix_type = smf::MatrixType::RealSymmetricPositiveDefinite;
        } else {
            ctrl.matrix_type = smf::MatrixType::RealSymmetricIndefinite;
            ctrl.pivoting = analysis->pivoting;
        }
        ctrl.num_threads = analysis->num_threads;

        smf::Info info;
        smf::Solver solver;
        smf::NumericWorkspace ws;

        auto fkeep = std::make_unique<smf::FactorKeep>();
        const smf::FactorStatus fs = solver.factor(
            *analysis->keep, std::span<const double>(values, analysis->nnz),
            ctrl, info, *fkeep, ws);

        if (fs != smf::FactorStatus::Success) {
            if (info.status == smf::ErrorCode::IllegalValue) {
                return SMF_ERR_INVALID_ARG;
            }
            if (info.status == smf::ErrorCode::AllocationError) {
                return SMF_ERR_INTERNAL;
            }
            if (fs == smf::FactorStatus::Singular ||
                fs == smf::FactorStatus::NotPositiveDefinite) {
                return SMF_ERR_SINGULAR;
            }
            return SMF_ERR_INTERNAL;
        }

        const smf::AnalysisKeep& ak = *analysis->keep;
        const bool advised = fkeep->static_path && smf::refinement_advised(*fkeep);
        std::vector<double> cv;
        if (advised || analysis->check) {
            bool ok = false;
            try {
                ok = smf::cleaned_values(ak, {values, static_cast<std::size_t>(analysis->nnz)}, cv);
            } catch (const std::bad_alloc&) {
            }
            if (!ok) {
                if (advised) return SMF_ERR_INTERNAL;
                cv = {};  // the factor stands, its solves are not checked
            }
        }
        std::unique_ptr<smf::RefineMatrix> refine;
        if (advised) {
            refine = std::make_unique<smf::RefineMatrix>();
            if (smf::prepare_refine_matrix(ak.cleaned, *refine) != smf::ErrorCode::Success ||
                cv.size() != refine->slot.size()) {
                return SMF_ERR_INTERNAL;
            }
            smf::set_refine_values(cv, *refine);
            cv = {};
        }

        auto* h   = new smf_factor_s;
        h->keep   = std::move(fkeep);
        h->pos    = info.num_positive;
        h->neg    = info.num_negative;
        h->zero   = info.num_zero;
        h->refine = std::move(refine);
        h->values = std::move(cv);
        h->analysis_serial = ak.serial;

        *out = h;
        return SMF_OK;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

int smf_solve(smf_analysis_t analysis,
              smf_factor_t   factor,
              int            nrhs,
              double*        rhs,
              int            job) {
    if (!analysis || !factor || !rhs || nrhs <= 0) {
        return SMF_ERR_INVALID_ARG;
    }

    smf::SolveJob sjob;
    switch (job) {
    case SMF_SOLVE_FULL:
    case SMF_SOLVE_FULL_UNCHECKED: sjob = smf::SolveJob::Full; break;
    case SMF_SOLVE_FORWARD:  sjob = smf::SolveJob::Forward;  break;
    case SMF_SOLVE_DIAGONAL: sjob = smf::SolveJob::DiagOnly; break;
    case SMF_SOLVE_BACKWARD: sjob = smf::SolveJob::Backward; break;
    default: return SMF_ERR_INVALID_ARG;
    }

    try {
        smf::Control ctrl;
        ctrl.num_threads = analysis->num_threads;
        smf::Info    info;
        smf::Solver  solver;

        const bool refine = factor->refine != nullptr && job == SMF_SOLVE_FULL &&
                            factor->refine->n == analysis->n;
        const std::size_t len = static_cast<std::size_t>(analysis->n > 0 ? analysis->n : 0) *
                                static_cast<std::size_t>(nrhs);
        bool check = !refine && !factor->values.empty() && job == SMF_SOLVE_FULL &&
                     factor->analysis_serial == analysis->keep->serial;
        std::vector<double> b;
        try {
            if (refine || check) b.assign(rhs, rhs + len);
        } catch (const std::bad_alloc&) {
            if (refine) return SMF_ERR_INTERNAL;
            check = false;
        }

        smf::SolveWorkspace ws;
        int rc = solver.solve(*factor->keep, ctrl, info,
                              rhs, analysis->n, nrhs, ws, sjob);
        if (rc != 0) {
            return info.status == smf::ErrorCode::IllegalValue
                       ? SMF_ERR_INVALID_ARG
                       : SMF_ERR_INTERNAL;
        }
        if (refine) {
            smf::refine(*factor->refine, *factor->keep, ctrl, b,
                        std::span<double>(rhs, len), nrhs, ws);
        } else if (check) {
            try {
                smf::check_and_refine(*analysis->keep, factor->values, *factor->keep, ctrl, b,
                                      std::span<double>(rhs, len), nrhs, ws);
            } catch (const std::bad_alloc&) {
                // No memory to check with: the solution stands as it is.
            }
        }
        return SMF_OK;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

int smf_inertia(smf_factor_t factor, smf_inertia_t* inertia) {
    if (!factor || !inertia) {
        return SMF_ERR_INVALID_ARG;
    }
    inertia->pos  = factor->pos;
    inertia->neg  = factor->neg;
    inertia->zero = factor->zero;
    return SMF_OK;
}

void smf_free_analysis(smf_analysis_t* handle) {
    if (!handle || !*handle) return;
    delete *handle;
    *handle = nullptr;
}

void smf_free_factor(smf_factor_t* handle) {
    if (!handle || !*handle) return;
    delete *handle;
    *handle = nullptr;
}

/* -------------------------------------------------------------------------
 * Interior-point session C API (smf_ipm_*)
 * ------------------------------------------------------------------------- */

struct smf_ipm_session_s {
    std::unique_ptr<smf::IpmSession> session = std::make_unique<smf::IpmSession>();
    std::shared_ptr<smf::IpmCacheKey> key;  ///< set when the analysis may be cached
    smf::Ma97CascadeState cascade;
    smf::CscLower        mat;
    std::vector<int>     sort_perm;     ///< empty when input was already sorted lower-CSC
    std::vector<smf::Int> user_perm;    ///< smf_ipm_analyse_user_order's order; empty: none
    smf::SparseForwardWork sparse_forward; ///< of the factor numbered sparse_forward_of
    std::uint64_t        sparse_forward_of = 0;
    std::vector<double>  rhs_pack;      ///< scratch when ldx > n
    smf::Control         last_ctrl;
    int                  n = 0;
    std::size_t          input_nnz = 0;
    bool                 analysed = false;
    bool                 factored = false;
    bool                 reused = false;          ///< the analysis came from the cache
    bool                 factored_once = false;   ///< a factorization since the analysis
};

// Analysis cache (smf::IpmSessionCache): a session freed (smf_ipm_free) or
// analysed again goes to the cache, and a later smf_ipm_analyse of the same
// pattern with the same control, without values, takes it instead of
// analysing; its first factorization analyses again when its options or
// its zero-diagonal set differ from the cached analysis'. The kept analysis
// was made from an earlier problem's values (its matching and ordering
// choices are that problem's). SMF_ANALYSIS_CACHE=k keeps at most k sessions
// (default 4, 0: off), SMF_ANALYSIS_CACHE_MB=m at most m MiB (default 256).
// Never destroyed (see the MA97 plugin's cache). An application that loads
// this library per solve (IPOPT's smflib option unloads it after each one)
// would lose the cache, and the sessions in it, with every unload: when the
// cache is on, the library pins itself on its first analysis.
static void pin_this_library() {
#if defined(_WIN32)
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                       reinterpret_cast<LPCWSTR>(&pin_this_library), &self);
#else
    Dl_info di{};
    if (dladdr(reinterpret_cast<void*>(&pin_this_library), &di) != 0 && di.dli_fname != nullptr)
        dlopen(di.dli_fname, RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE);
#endif
}

static smf::IpmSessionCache& make_ipm_cache() {
    auto* cache = new smf::IpmSessionCache(smf::IpmSessionCache::sessions_from_environment(smf::kIpmCacheSessions),
                                           smf::IpmSessionCache::bytes_from_environment(smf::kIpmCacheBytes));
    if (cache->enabled()) pin_this_library();
    return *cache;
}

static smf::IpmSessionCache& ipm_cache() {
    static smf::IpmSessionCache& cache = make_ipm_cache();
    return cache;
}

// The settings of a Control that an analysis depends on, encoded for the
// cache.
static void append_control(std::string& o, const smf::Control& c) {
    smf::append_option(o, c.matrix_type);
    smf::append_option(o, c.pivot_u);
    smf::append_option(o, c.small_pivot);
    smf::append_option(o, c.zero_pivot_tol);
    smf::append_option(o, c.nemin);
    smf::append_option(o, c.factor_memory_multiplier);
    smf::append_option(o, c.continue_on_singular);
    smf::append_option(o, c.deterministic);
    smf::append_option(o, c.num_threads);
    smf::append_option(o, c.ordering);
    smf::append_option(o, c.scaling);
    smf::append_option(o, c.pivoting);
    smf::append_option(o, c.slack_elimination);
}

// Gives the session's analysis to the cache (when it may be cached).
static void release_to_cache(smf_ipm_session_s* s) {
    if (s->key && s->session) ipm_cache().put(std::move(s->key), std::move(s->session));
    s->key.reset();
    s->session.reset();
}

// What a session of this interface does beside its Control.
static smf::IpmControl c_session_control() noexcept {
    smf::IpmControl ipm;
    ipm.dissect_core = true;
    return ipm;
}

static void reset_ipm_info(smf_ipm_info_t* info, int status) noexcept {
    if (!info) return;
    std::memset(info, 0, sizeof(*info));
    info->struct_size = static_cast<int>(sizeof(smf_ipm_info_t));
    info->status = status;
}

void smf_ipm_default_control(smf_ipm_control_t* ctrl) {
    if (!ctrl) return;
    std::memset(ctrl, 0, sizeof(*ctrl));
    ctrl->abi_version          = SMF_C_ABI_VERSION;
    ctrl->struct_size          = static_cast<int>(sizeof(smf_ipm_control_t));
    ctrl->ordering             = SMF_ORDER_AUTO;
    ctrl->scaling              = SMF_SCALE_AUTO;
    ctrl->pivoting             = SMF_PIVOTING_THRESHOLD;
    ctrl->slack_elimination    = SMF_SLACK_OFF;
    ctrl->nemin                = 8;
    ctrl->num_threads          = 0;
    ctrl->deterministic        = 0;
    ctrl->continue_on_singular = 1;
    ctrl->honest_inertia       = 1;
    ctrl->print_level          = -1;
    ctrl->u                    = 1e-8;
    ctrl->small                = 1e-20;
    ctrl->multiplier           = 1.2;
}

static bool validate_and_apply_ipm_control(const smf_ipm_control_t* c,
                                           int mtype,
                                           smf::Control& out) noexcept {
    smf_ipm_control_t def;
    if (!c) {
        smf_ipm_default_control(&def);
        c = &def;
    }
    if (c->abi_version != SMF_C_ABI_VERSION ||
        c->struct_size < static_cast<int>(sizeof(smf_ipm_control_t))) {
        return false;
    }
    if (!std::isfinite(c->u) || c->u < 0.0 || c->u > 0.5) return false;
    if (!std::isfinite(c->small) || c->small <= 0.0) return false;
    if (!std::isfinite(c->multiplier) || c->multiplier <= 0.0) return false;
    if (!(c->zero_pivot_tol >= 0.0) || c->zero_pivot_tol >= 1.0) return false;
    if (c->nemin <= 0 || c->num_threads < 0) return false;

    out = smf::Control{};
    out.matrix_type = (mtype == SMF_POSDEF)
                          ? smf::MatrixType::RealSymmetricPositiveDefinite
                          : smf::MatrixType::RealSymmetricIndefinite;
    out.pivot_u = c->u;
    out.small_pivot = c->small;
    out.zero_pivot_tol = c->zero_pivot_tol;  // 0: `small` alone is the zero threshold
    out.nemin = c->nemin;
    out.expected_refactors = smf::kIpoptExpectedRefactors;  // sessions refactor one pattern, as in IPOPT
    out.weigh_blocked_pivots = true;
    out.factor_memory_multiplier = c->multiplier;
    out.continue_on_singular = (c->continue_on_singular != 0);
    out.matching_required = !out.continue_on_singular;  // such a factor is of no use to the caller
    out.deterministic = (c->deterministic != 0);
    out.print_level = c->print_level;
    out.num_threads = (c->num_threads > 0) ? c->num_threads : smf::plugin_num_threads();

    switch (c->ordering) {
    case SMF_ORDER_AUTO:     out.ordering = smf::OrderingMethod::AutoParallel; break;
    case SMF_ORDER_AMD:      out.ordering = smf::OrderingMethod::AMD;          break;
    case SMF_ORDER_METIS:    out.ordering = smf::OrderingMethod::METIS;        break;
    case SMF_ORDER_MATCHING: out.ordering = smf::OrderingMethod::Matching;     break;
    default: return false;
    }

    switch (c->scaling) {
    case SMF_SCALE_NONE:          out.scaling = smf::ScalingMethod::None;          break;
    case SMF_SCALE_MATCHING:      out.scaling = smf::ScalingMethod::Matching;      break;
    case SMF_SCALE_EQUILIBRATION: out.scaling = smf::ScalingMethod::Equilibration; break;
    case SMF_SCALE_AUTO:          out.scaling = smf::ScalingMethod::Auto;          break;
    default: return false;
    }

    switch (c->pivoting) {
    case SMF_PIVOTING_THRESHOLD: out.pivoting = smf::Pivoting::Threshold; break;
    case SMF_PIVOTING_STATIC:    out.pivoting = smf::Pivoting::Static;    break;
    default: return false;
    }

    switch (c->slack_elimination) {
    case SMF_SLACK_OFF:  out.slack_elimination = smf::SlackElimination::Off;  break;
    case SMF_SLACK_ON:   out.slack_elimination = smf::SlackElimination::On;   break;
    case SMF_SLACK_AUTO: out.slack_elimination = smf::SlackElimination::Auto; break;
    default: return false;
    }

    return true;
}

static bool build_ipm_csc_pattern(smf_ipm_session_s* s,
                                  int n,
                                  const int* col_ptr,
                                  const int* row_idx) {
    if (n <= 0 || !col_ptr || !row_idx) return false;
    if (col_ptr[0] != 0) return false;
    const int nnz = col_ptr[n];
    if (nnz < 0) return false;

    // Fast path check: already valid 0-based lower-triangular CSC with
    // non-decreasing row indices per column (IPOPT CSR_Format_0_Offset).
    bool already_lower_sorted = true;
    for (int j = 0; j < n; ++j) {
        const int start = col_ptr[j];
        const int end   = col_ptr[j + 1];
        if (start < 0 || end < start || end > nnz) return false;
        int prev_r = -1;
        for (int p = start; p < end; ++p) {
            const int r = row_idx[p];
            if (r < 0 || r >= n) return false;
            if (r < j || r < prev_r) {
                already_lower_sorted = false;
            }
            prev_r = r;
        }
    }

    s->n = n;
    s->input_nnz = static_cast<std::size_t>(nnz);
    s->mat.n = static_cast<smf::Int>(n);
    s->sort_perm.clear();

    if (already_lower_sorted) {
        s->mat.col_ptr.assign(col_ptr, col_ptr + n + 1);
        s->mat.row_idx.assign(row_idx, row_idx + nnz);
        s->mat.values.assign(static_cast<std::size_t>(nnz), 0.0);
        return true;
    }

    // Slow path: normalize to the lower triangle and sort rows per column.
    // An entry above the diagonal (row < col) is mirrored, so an upper-
    // triangle input works, unless the lower triangle holds that position
    // too: a matrix passed with both triangles keeps only its lower copy
    // (duplicates are summed, so keeping both would double it).
    struct Entry {
        int r;
        int c;
        int orig;
        bool mirrored;
    };
    std::vector<Entry> entries;
    entries.reserve(static_cast<std::size_t>(nnz));
    for (int j = 0; j < n; ++j) {
        for (int p = col_ptr[j]; p < col_ptr[j + 1]; ++p) {
            const int r = row_idx[p];
            if (r < j) entries.push_back({j, r, p, true});
            else       entries.push_back({r, j, p, false});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) noexcept {
        if (a.c != b.c) return a.c < b.c;
        if (a.r != b.r) return a.r < b.r;
        return a.mirrored < b.mirrored;  // lower copies first
    });
    {
        std::size_t out = 0;
        for (std::size_t k = 0; k < entries.size(); ++k) {
            const Entry& e = entries[k];
            // The group of (r, c) starts with its lower copies, if any.
            if (e.mirrored && out > 0 && !entries[out - 1].mirrored &&
                entries[out - 1].r == e.r && entries[out - 1].c == e.c) {
                continue;
            }
            entries[out++] = e;
        }
        entries.resize(out);
    }

    const std::size_t m = entries.size();
    s->mat.col_ptr.assign(static_cast<std::size_t>(n + 1), 0);
    s->mat.row_idx.resize(m);
    s->mat.values.assign(m, 0.0);
    s->sort_perm.resize(m);
    for (const auto& e : entries) {
        s->mat.col_ptr[static_cast<std::size_t>(e.c + 1)]++;
    }
    for (int j = 0; j < n; ++j) {
        s->mat.col_ptr[static_cast<std::size_t>(j + 1)] +=
            s->mat.col_ptr[static_cast<std::size_t>(j)];
    }
    for (std::size_t k = 0; k < m; ++k) {
        s->mat.row_idx[k] = static_cast<smf::Int>(entries[k].r);
        s->sort_perm[k]   = entries[k].orig;
    }
    return true;
}

// Whether perm is a permutation of 0..n-1.
static bool is_permutation(const int* perm, int n) {
    if (!perm || n <= 0) return false;
    std::vector<char> seen(static_cast<std::size_t>(n), 0);
    for (int k = 0; k < n; ++k) {
        const int i = perm[k];
        if (i < 0 || i >= n || seen[static_cast<std::size_t>(i)]) return false;
        seen[static_cast<std::size_t>(i)] = 1;
    }
    return true;
}

// The session's own order, when it has one, instead of the control's ordering.
// For every control handed to the session: an analysis may run inside factor().
static void apply_user_order(const smf_ipm_session_s* s, smf::Control& c) noexcept {
    if (s->user_perm.empty()) return;
    c.ordering = smf::OrderingMethod::UserSupplied;
    c.user_perm = s->user_perm.data();
}

static void fill_ipm_values(smf_ipm_session_s* s, const double* values) noexcept {
    if (s->sort_perm.empty()) {
        std::copy(values, values + s->mat.values.size(), s->mat.values.begin());
    } else {
        const std::size_t m = s->sort_perm.size();
        for (std::size_t k = 0; k < m; ++k) {
            s->mat.values[k] = values[static_cast<std::size_t>(s->sort_perm[k])];
        }
    }
}

int smf_ipm_create(smf_ipm_session_t* out) {
    if (!out) return SMF_ERR_INVALID_ARG;
    try {
        *out = new smf_ipm_session_s();
        return SMF_OK;
    } catch (...) {
        *out = nullptr;
        return SMF_ERR_INTERNAL;
    }
}

static int ipm_analyse(smf_ipm_session_t        session,
                       int                      n,
                       const int*               col_ptr,
                       const int*               row_idx,
                       const double*            values,
                       bool                     user_order,
                       const int*               perm,
                       const smf_ipm_control_t* ctrl,
                       smf_ipm_info_t*          info) {
    reset_ipm_info(info, SMF_ERR_INVALID_ARG);
    if (!session) return SMF_ERR_INVALID_ARG;

    try {
        smf::Control smf_ctrl;
        if (!validate_and_apply_ipm_control(ctrl, SMF_INDEF, smf_ctrl)) {
            return SMF_ERR_INVALID_ARG;
        }
        if (user_order && !is_permutation(perm, n)) return SMF_ERR_INVALID_ARG;
        // The cache: a session analysed for this same call. It compares no
        // user order, so an analysis with one neither comes from it nor goes
        // to it.
        release_to_cache(session);
        if (user_order) session->user_perm.assign(perm, perm + n);
        else session->user_perm.clear();
        apply_user_order(session, smf_ctrl);
        session->sparse_forward.reset();  // a new session numbers its factors from 1 again
        session->sparse_forward_of = 0;
        const bool cacheable = !user_order && ipm_cache().enabled() && values == nullptr && n > 0 && col_ptr && row_idx &&
                               col_ptr[0] == 0 && col_ptr[n] >= 0;
        std::string options;
        smf::IpmSessionCache::Taken hit;
        if (cacheable) {
            append_control(options, smf_ctrl);
            hit = ipm_cache().take(n, col_ptr, row_idx, options);
        }
        session->reused = hit.session != nullptr;
        session->factored_once = false;
        if (session->reused) {
            session->key = std::move(hit.key);
            session->session = std::move(hit.session);
            session->n = n;
            session->input_nnz = static_cast<std::size_t>(col_ptr[n]);
            session->mat.n = static_cast<smf::Int>(n);
            session->mat.col_ptr = session->key->pattern.col_ptr;
            session->mat.row_idx = session->key->pattern.row_idx;
            session->mat.values.assign(session->mat.row_idx.size(), 0.0);
            session->sort_perm = session->key->entry_map;
        } else {
            session->session = std::make_unique<smf::IpmSession>();
            if (!build_ipm_csc_pattern(session, n, col_ptr, row_idx)) {
                return SMF_ERR_INVALID_ARG;
            }
            if (cacheable) {
                auto key = std::make_shared<smf::IpmCacheKey>();
                key->n = n;
                key->col_ptr.assign(col_ptr, col_ptr + n + 1);
                key->row_idx.assign(row_idx, row_idx + col_ptr[n]);
                key->analyse_options = std::move(options);
                key->pattern.n = session->mat.n;
                key->pattern.col_ptr = session->mat.col_ptr;
                key->pattern.row_idx = session->mat.row_idx;
                key->entry_map = session->sort_perm;
                session->key = std::move(key);
            }
        }
        session->cascade = smf::Ma97CascadeState{};
        session->last_ctrl = smf_ctrl;
        session->analysed = false;
        session->factored = false;

        std::span<const double> val_span;
        if (values) {
            fill_ipm_values(session, values);
            val_span = session->mat.values;
        }

        const smf::BlasThreadGuard blas(smf_ctrl.num_threads);
        const smf::IpmControl ipm_ctrl = c_session_control();
        const smf::ErrorCode ec = session->reused
                                      ? (session->session->restart(smf_ctrl) ? smf::ErrorCode::Success
                                                                             : smf::ErrorCode::NotInitialised)
                                      : session->session->analyse(session->mat, val_span, smf_ctrl, ipm_ctrl);
        if (ec != smf::ErrorCode::Success) {
            const int rc = map_error(ec);
            if (info) info->status = rc;
            return rc;
        }

        session->analysed = true;
        if (info) {
            info->status = SMF_OK;
            info->matrix_rank = n;
            if (const smf::AnalysisKeep* ak = session->session->analysis_keep()) {
                const smf::Info& si = session->session->info();
                info->num_sup         = static_cast<int>(ak->supernodes.size());
                info->maxdepth        = si.max_tree_depth;
                info->maxfront        = si.max_front_size;
                info->maxsupernode    = si.max_supernode_size;
                info->ordering_used   = si.ordering_used;
                info->analyse_seconds = si.analyse_seconds;
                info->predicted_factor = static_cast<double>(si.predicted_factor_entries);
                info->predicted_flops  = si.predicted_flops;
            }
        }
        return SMF_OK;
    } catch (...) {
        reset_ipm_info(info, SMF_ERR_INTERNAL);
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_analyse(smf_ipm_session_t        session,
                    int                      n,
                    const int*               col_ptr,
                    const int*               row_idx,
                    const double*            values,
                    const smf_ipm_control_t* ctrl,
                    smf_ipm_info_t*          info) {
    return ipm_analyse(session, n, col_ptr, row_idx, values, false, nullptr, ctrl, info);
}

int smf_ipm_analyse_user_order(smf_ipm_session_t        session,
                               int                      n,
                               const int*               col_ptr,
                               const int*               row_idx,
                               const double*            values,
                               const int*               perm,
                               const smf_ipm_control_t* ctrl,
                               smf_ipm_info_t*          info) {
    return ipm_analyse(session, n, col_ptr, row_idx, values, true, perm, ctrl, info);
}

int smf_ipm_analyse_64(smf_ipm_session_t        session,
                       int64_t                  n,
                       const int64_t*           col_ptr,
                       const int64_t*           row_idx,
                       const double*            values,
                       const int64_t*           perm,
                       const smf_ipm_control_t* ctrl,
                       smf_ipm_info_t*          info) {
    reset_ipm_info(info, SMF_ERR_INVALID_ARG);
    if (!session || n <= 0 || !col_ptr || !row_idx) return SMF_ERR_INVALID_ARG;
    constexpr int64_t kMaxOrder = std::numeric_limits<int>::max();
    constexpr int64_t kMaxEntries = kMaxOrder / 2;  // the symmetric adjacency holds each twice
    if (n > kMaxOrder || col_ptr[n] > kMaxEntries) {
        reset_ipm_info(info, SMF_ERR_TOO_LARGE);
        return SMF_ERR_TOO_LARGE;
    }
    if (col_ptr[0] != 0 || col_ptr[n] < 0) return SMF_ERR_INVALID_ARG;
    try {
        // Every value in [0, limit], else false; the order of col_ptr is
        // checked with the pattern.
        const auto narrow = [](const int64_t* from, int64_t count, int64_t limit, std::vector<int>& to) {
            to.resize(static_cast<std::size_t>(count));
            for (std::size_t k = 0; k < to.size(); ++k) {
                if (from[k] < 0 || from[k] > limit) return false;
                to[k] = static_cast<int>(from[k]);
            }
            return true;
        };
        std::vector<int> cp, ri, pv;
        if (!narrow(col_ptr, n + 1, col_ptr[n], cp) || !narrow(row_idx, col_ptr[n], n - 1, ri) ||
            (perm && !narrow(perm, n, n - 1, pv)))
            return SMF_ERR_INVALID_ARG;
        return ipm_analyse(session, static_cast<int>(n), cp.data(), ri.data(), values, perm != nullptr, pv.data(),
                           ctrl, info);
    } catch (...) {
        reset_ipm_info(info, SMF_ERR_INTERNAL);
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_factor(smf_ipm_session_t        session,
                   int                      mtype,
                   const double*            values,
                   const smf_ipm_control_t* ctrl,
                   smf_ipm_info_t*          info,
                   double*                  scale) {
    reset_ipm_info(info, SMF_ERR_INVALID_ARG);
    if (!session || !session->analysed || !values) return SMF_ERR_INVALID_ARG;
    if (mtype != SMF_POSDEF && mtype != SMF_INDEF) return SMF_ERR_INVALID_ARG;

    try {
        smf::Control smf_ctrl;
        if (!validate_and_apply_ipm_control(ctrl, mtype, smf_ctrl)) {
            return SMF_ERR_INVALID_ARG;
        }
        apply_user_order(session, smf_ctrl);
        const bool honest_inertia = (!ctrl || ctrl->honest_inertia != 0);

        // Caller-managed scaling (dynamic/reuse strategies) vs native Auto.
        bool unit_scale = false;
        bool computed_scaling = false;
        bool reuse_scaling = false;
        bool cascade_honoured = false;

        // A deferred analysis runs inside the first factorization, which
        // therefore sees none; one from the cache must not change that
        // factorization's scaling decision.
        const bool first_factor = !session->factored_once;
        session->factored_once = true;
        if (scale != nullptr && smf_ctrl.scaling != smf::ScalingMethod::Auto) {
            const smf::AnalysisKeep* analysed =
                (first_factor && session->reused) ? nullptr : session->session->analysis_keep();
            const bool rejected = analysed != nullptr &&
                                  (smf_ctrl.scaling == smf::ScalingMethod::Matching
                                       ? smf::slack_full_analysis(*analysed).matching_rejected
                                       : analysed->matching_rejected);
            const smf::Ma97ScalingCall sc =
                smf::ma97_scaling_call(smf_ctrl, rejected, scale, session->n,
                                       session->cascade.cascade());
            unit_scale       = sc.unit_scale;
            computed_scaling = sc.computed;
            reuse_scaling    = sc.reuse;
            cascade_honoured = sc.cascade_honoured;
        }

        fill_ipm_values(session, values);
        // The cache: the first factorization completes the key (a deferred
        // analysis runs with its Control and reads which diagonal entries are
        // zero). A cached session analysed under another one analyses again.
        if (first_factor && session->key) {
            std::string options;
            append_control(options, smf_ctrl);
            smf::append_option(options, scale != nullptr);
            smf::append_option(options, computed_scaling);
            smf::append_option(options, reuse_scaling);
            smf::append_option(options, unit_scale);
            options += smf::zero_diagonal_signature(session->mat);
            if (!session->key->first_factorization(std::move(options)) && session->reused) {
                const smf::ErrorCode ec =
                    session->session->analyse(session->mat, {}, session->last_ctrl, c_session_control());
                if (ec != smf::ErrorCode::Success) {
                    reset_ipm_info(info, map_error(ec));
                    return map_error(ec);
                }
            }
        }
        smf::Control fc = smf_ctrl;
        if (computed_scaling) fc.slack_elimination = smf::SlackElimination::Off;
        session->session->set_control(fc);
        if (reuse_scaling) {
            session->session->set_user_scale(scale);
        }

        const bool analysed_before = (session->session->analysis_keep() != nullptr);
        const smf::BlasThreadGuard blas(smf_ctrl.num_threads);
        const auto t0 = std::chrono::steady_clock::now();
        smf::IpmFactorStatus status = session->session->factor(session->mat.values);

        // Stale-scale retry: if a reused caller scale causes singularity,
        // recompute a fresh matching scale once and return it in scale[].
        if (reuse_scaling && !(ctrl && ctrl->keep_scale != 0) && status == smf::IpmFactorStatus::Singular) {
            smf::Control fresh = smf_ctrl;
            fresh.scaling = smf::ScalingMethod::Matching;
            smf::Control ffc = fresh;
            ffc.slack_elimination = smf::SlackElimination::Off;
            session->session->set_control(ffc);
            const smf::IpmFactorStatus retried = session->session->factor(session->mat.values);
            if (retried == smf::IpmFactorStatus::Ok || retried == smf::IpmFactorStatus::Singular) {
                status = retried;
                smf_ctrl = fresh;
                computed_scaling = true;
            } else {
                session->session->set_control(smf_ctrl);
                session->session->set_user_scale(scale);
                status = session->session->factor(session->mat.values);
            }
        }
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        const smf::Info& si = session->session->info();
        if (session->session->analysis_keep() == nullptr) {
            reset_ipm_info(info, SMF_ERR_INTERNAL);
            return SMF_ERR_INTERNAL;
        }

        const double analyse_s = analysed_before ? 0.0 : si.analyse_seconds;
        const double factor_s  = std::max(0.0, elapsed_s - analyse_s);

        if (status == smf::IpmFactorStatus::Ok || status == smf::IpmFactorStatus::Singular) {
            const smf::AnalysisKeep& fak = *session->session->analysis_keep();
            const double free_work = session->cascade.free_work_of(
                fak.serial, [&fak] { return smf::delay_free_front_work(fak); });
            session->cascade.after_factor(si.front_work, free_work,
                                          cascade_honoured && computed_scaling);
        }

        session->last_ctrl = smf_ctrl;
        const smf::FactorKeep& fk = session->session->factor_keep();
        if (computed_scaling && scale && !fk.scale.empty()) {
            std::copy(fk.scale.begin(), fk.scale.end(), scale);
        } else if (unit_scale && scale) {
            std::fill(scale, scale + session->n, 1.0);
        }

        const bool pd = (smf_ctrl.matrix_type == smf::MatrixType::RealSymmetricPositiveDefinite) &&
                        (si.factor_status == smf::FactorStatus::Success);
        // Pivots of a positive definite factor raised from rounding level
        // (Control::posdef_pivot_tol) are zero eigenvalues.
        const int num_pos  = pd ? session->n - si.static_pivots : si.num_positive;
        const int num_neg  = pd ? 0          : si.num_negative;
        const int num_zero = pd ? si.static_pivots : si.num_zero;

        int rc = SMF_OK;
        if (status == smf::IpmFactorStatus::WrongInertia) {
            rc = SMF_ERR_WRONG_INERTIA;
        } else if (status == smf::IpmFactorStatus::Error) {
            rc = (si.status == smf::ErrorCode::IllegalValue) ? SMF_ERR_INVALID_ARG : SMF_ERR_INTERNAL;
        } else if (status == smf::IpmFactorStatus::Singular || num_zero > 0) {
            rc = SMF_ERR_SINGULAR;
        } else if (honest_inertia && !si.inertia_exact) {
            rc = SMF_ERR_INEXACT_INERTIA;
        }

        session->factored = (rc == SMF_OK || rc == SMF_ERR_WRONG_INERTIA || rc == SMF_ERR_SINGULAR);

        if (info) {
            info->status          = rc;
            info->num_pos         = num_pos;
            info->num_neg         = num_neg;
            info->num_zero        = num_zero;
            info->matrix_rank     = session->n - num_zero;
            info->num_delay       = si.delayed_pivots;
            info->num_two         = si.two_by_two_pivots;
            info->maxfront        = si.max_front_size;
            info->maxsupernode    = si.max_supernode_size;
            info->maxdepth        = si.max_tree_depth;
            info->num_sup         = static_cast<int>(session->session->analysis_keep()->supernodes.size());
            info->ordering_used   = si.ordering_used;
            info->inertia_exact   = si.inertia_exact ? 1 : 0;
            info->threads_used    = si.threads_used;
            info->static_pivots   = si.static_pivots;
            info->num_factor      = static_cast<int64_t>(si.actual_factor_entries);
            info->num_flops       = static_cast<int64_t>(si.actual_flops);
            info->predicted_factor = static_cast<double>(si.predicted_factor_entries);
            info->predicted_flops  = si.predicted_flops;
            info->analyse_seconds = analyse_s;
            info->factor_seconds  = factor_s;
        }
        return rc;
    } catch (...) {
        reset_ipm_info(info, SMF_ERR_INTERNAL);
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_solve(smf_ipm_session_t        session,
                  int                      job,
                  int                      nrhs,
                  double*                  rhs,
                  int                      ldx,
                  const smf_ipm_control_t* ctrl,
                  smf_ipm_info_t*          info) {
    reset_ipm_info(info, SMF_ERR_INVALID_ARG);
    if (!session || !session->factored || !rhs || nrhs <= 0 || ldx < session->n) {
        return SMF_ERR_INVALID_ARG;
    }

    smf::SolveJob sjob;
    switch (job) {
    case SMF_SOLVE_FULL:     sjob = smf::SolveJob::Full;     break;
    case SMF_SOLVE_FORWARD:  sjob = smf::SolveJob::Forward;  break;
    case SMF_SOLVE_DIAGONAL: sjob = smf::SolveJob::DiagOnly; break;
    case SMF_SOLVE_BACKWARD: sjob = smf::SolveJob::Backward; break;
    case SMF_SOLVE_HALF_FORWARD:  sjob = smf::SolveJob::Forward;  break;
    case SMF_SOLVE_HALF_BACKWARD: sjob = smf::SolveJob::Backward; break;
    default: return SMF_ERR_INVALID_ARG;
    }
    const bool half = job == SMF_SOLVE_HALF_FORWARD || job == SMF_SOLVE_HALF_BACKWARD;

    try {
        if (half) {
            if (!session->session->factor_accessible()) return SMF_ERR_INVALID_ARG;
            // Checked before anything is solved: rhs stays as it is.
            if (!smf::solve_half_diag(session->session->factor_keep(), nullptr, session->n, 0, false)) {
                reset_ipm_info(info, SMF_ERR_WRONG_INERTIA);
                return SMF_ERR_WRONG_INERTIA;
            }
        }
        smf::Control solve_ctrl = session->last_ctrl;
        bool restore_ctrl = false;
        if (ctrl) {
            const int mtype = (solve_ctrl.matrix_type == smf::MatrixType::RealSymmetricPositiveDefinite)
                                  ? SMF_POSDEF
                                  : SMF_INDEF;
            if (!validate_and_apply_ipm_control(ctrl, mtype, solve_ctrl)) {
                return SMF_ERR_INVALID_ARG;
            }
            apply_user_order(session, solve_ctrl);
            session->session->set_control(solve_ctrl);
            restore_ctrl = true;
        }
        struct ControlRestore {
            smf::IpmSession& sess;
            const smf::Control& saved;
            bool active;
            ~ControlRestore() {
                if (active) sess.set_control(saved);
            }
        } ctrl_restore{*session->session, session->last_ctrl, restore_ctrl};

        const smf::BlasThreadGuard blas(solve_ctrl.num_threads);
        const auto t0 = std::chrono::steady_clock::now();
        int rc = 0;
        const int n = session->n;
        const auto run = [&](double* x) {
            if (job == SMF_SOLVE_HALF_BACKWARD)
                smf::solve_half_diag(session->session->factor_keep(), x, n, nrhs, true);
            const int r = session->session->solve(x, n, nrhs, sjob);
            if (r == 0 && job == SMF_SOLVE_HALF_FORWARD)
                smf::solve_half_diag(session->session->factor_keep(), x, n, nrhs, false);
            return r;
        };
        if (ldx == n || nrhs == 1) {
            rc = run(rhs);
        } else {
            session->rhs_pack.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(nrhs));
            for (int r = 0; r < nrhs; ++r) {
                std::copy(rhs + static_cast<std::size_t>(r) * static_cast<std::size_t>(ldx),
                          rhs + static_cast<std::size_t>(r) * static_cast<std::size_t>(ldx) + n,
                          session->rhs_pack.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(n));
            }
            rc = run(session->rhs_pack.data());
            if (rc == 0) {
                for (int r = 0; r < nrhs; ++r) {
                    std::copy(session->rhs_pack.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(n),
                              session->rhs_pack.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(n) + n,
                              rhs + static_cast<std::size_t>(r) * static_cast<std::size_t>(ldx));
                }
            }
        }
        const double solve_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        if (rc != 0) {
            reset_ipm_info(info, SMF_ERR_INTERNAL);
            return SMF_ERR_INTERNAL;
        }
        if (info) {
            info->status        = SMF_OK;
            info->solve_seconds = solve_s;
        }
        return SMF_OK;
    } catch (...) {
        reset_ipm_info(info, SMF_ERR_INTERNAL);
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_get_pivots(smf_ipm_session_t session, int* order, int* slot, int* kind, double* d) {
    if (!session || !session->factored || !session->session->factor_accessible()) return SMF_ERR_INVALID_ARG;
    try {
        const std::size_t n = static_cast<std::size_t>(session->n);
        const auto ints = [n](int* p) { return std::span<smf::Int>(p, p ? n : 0); };
        smf::get_pivots(session->session->factor_keep(), ints(order), ints(slot), ints(kind),
                        std::span<double>(d, d ? 2 * n : 0));
        return SMF_OK;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_set_d(smf_ipm_session_t session, const double* d) {
    if (!session || !session->factored || !d) return SMF_ERR_INVALID_ARG;
    try {
        return session->session->set_factor_pivots({d, 2 * static_cast<std::size_t>(session->n)}) ? SMF_OK
                                                                                                  : SMF_ERR_INVALID_ARG;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_solve_forward_sparse(smf_ipm_session_t session,
                                 int               nb,
                                 const int*        b_row,
                                 const double*     b_val,
                                 int*              nx,
                                 int*              x_slot,
                                 double*           x_val) {
    if (!session || !session->factored || nb < 0 || (nb > 0 && (!b_row || !b_val)) || !nx || !x_slot || !x_val)
        return SMF_ERR_INVALID_ARG;
    if (std::any_of(b_row, b_row + nb, [&](int i) { return i < 0 || i >= session->n; })) return SMF_ERR_INVALID_ARG;
    try {
        smf::IpmSession& s = *session->session;
        if (session->sparse_forward_of != s.factor_generation()) {
            if (!s.factor_accessible()) return SMF_ERR_INVALID_ARG;
            session->sparse_forward.reset();
            session->sparse_forward_of = s.factor_generation();
        }
        const std::size_t n = static_cast<std::size_t>(session->n), m = static_cast<std::size_t>(nb);
        *nx = smf::solve_forward_sparse(s.factor_keep(), session->sparse_forward, {b_row, m}, {b_val, m}, {x_slot, n},
                                        {x_val, n});
        return SMF_OK;
    } catch (...) {
        session->sparse_forward.reset();
        return SMF_ERR_INTERNAL;
    }
}

int smf_ipm_solve_fredholm(smf_ipm_session_t session, double* x, double tol, int* consistent) {
    if (!session || !session->factored || !x || !consistent || !(tol >= 0.0) || !(tol < 1.0))
        return SMF_ERR_INVALID_ARG;
    try {
        smf::IpmSession& s = *session->session;
        if (!s.factor_accessible() || s.factor_keep().is_posdef) return SMF_ERR_INVALID_ARG;
        const int n = session->n;
        const smf::BlasThreadGuard blas(session->last_ctrl.num_threads);
        // With L y = P^T S b, L^T P^T S^{-1} x = z and z nonzero only at zero
        // pivots: A x = S^{-1} P L D z = 0, and b^T x = y^T z.
        std::vector<double> y(x, x + n), z(static_cast<std::size_t>(n), 0.0);
        if (s.solve(y.data(), n, 1, smf::SolveJob::Forward) != 0) return SMF_ERR_INTERNAL;
        // The comparison below says nothing about an infinity or a NaN.
        if (!std::all_of(y.begin(), y.end(), [](double v) { return std::isfinite(v); })) return SMF_ERR_INVALID_ARG;
        double largest = 0.0, at_zero = 0.0;
        for (const double v : y) largest = std::max(largest, std::abs(v));
        for (const smf::DiagSolveEntry& e : s.factor_keep().diag())
            if (e.tag == 1 && e.d00 == 0.0) {
                const std::size_t i = static_cast<std::size_t>(e.row0);
                z[i] = y[i];
                at_zero = std::max(at_zero, std::abs(y[i]));
            }
        const bool solvable = at_zero <= (tol > 0.0 ? tol : 1e-10) * largest;
        if (!solvable) std::copy(z.begin(), z.end(), x);
        if (s.solve(x, n, 1, solvable ? smf::SolveJob::Full : smf::SolveJob::Backward) != 0) return SMF_ERR_INTERNAL;
        *consistent = solvable ? 1 : 0;
        return SMF_OK;
    } catch (...) {
        return SMF_ERR_INTERNAL;
    }
}

void smf_ipm_free(smf_ipm_session_t* session) {
    if (!session || !*session) return;
    try {
        release_to_cache(*session);
    } catch (...) {
    }
    delete *session;
    *session = nullptr;
}
