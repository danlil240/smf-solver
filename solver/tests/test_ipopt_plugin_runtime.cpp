#include <gtest/gtest.h>

#include "optional_libraries.hpp"
#include "smf/csc_matrix.hpp"
#include "smf/matrix_market.hpp"
#include "kkt_test_matrices.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <regex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#ifdef small
#undef small
#endif
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

// The control and info structs follow hsl_ma97d.h, the C header of HSL_MA97:
// Copyright (c) 2011 Science and Technology Facilities Council (STFC), modified
// BSD licence (that header only), solver/third_party/LICENSE-hsl_ma97d.txt.
// No other part of HSL is used here.
struct ma97_control_d {
    int f_arrays;
    int action;
    int nemin;
    double multiplier;
    int ordering;
    int print_level;
    int scaling;
    double small;
    double u;
    int unit_diagnostics;
    int unit_error;
    int unit_warning;
    long factor_min;
    int solve_blas3;
    int solve_min;
    int solve_mf;
    double consist_tol;
    int ispare[5];
    double rspare[10];
};

struct ma97_info_d {
    int flag;
    int flag68;
    int flag77;
    int matrix_dup;
    int matrix_rank;
    int matrix_outrange;
    int matrix_missing_diag;
    int maxdepth;
    int maxfront;
    int num_delay;
    long num_factor;
    long num_flops;
    int num_neg;
    int num_sup;
    int num_two;
    int ordering;
    int stat;
    int maxsupernode;
    int ispare[4];
    double rspare[10];
};

namespace {

struct PluginSymbols {
#ifdef _WIN32
    HMODULE handle = nullptr;
#else
    void *handle = nullptr;
#endif
    void (*default_control)(ma97_control_d *) = nullptr;
    void (*analyse)(int, int, const int *, const int *, double *, void **,
                    const ma97_control_d *, ma97_info_d *, int *) = nullptr;
    void (*factor)(int, const int *, const int *, const double *, void **,
                   void **, const ma97_control_d *, ma97_info_d *, double *) = nullptr;
    void (*factor_solve)(int, const int *, const int *, const double *, int,
                         double *, int, void **, void **, const ma97_control_d *,
                         ma97_info_d *, double *) = nullptr;
    void (*solve)(int, int, double *, int, void **, void **,
                  const ma97_control_d *, ma97_info_d *) = nullptr;
    void (*free_akeep)(void **) = nullptr;
    void (*free_fkeep)(void **) = nullptr;
    void (*finalise)(void **, void **) = nullptr;

    bool load() {
#ifdef SMF_MA97_PLUGIN_PATH
        const char *path = SMF_MA97_PLUGIN_PATH;
#elif defined(_WIN32)
        const char *path = "smf_ma97.dll";
#else
        const char *path = "./libsmf_ma97.so";
#endif
#ifdef _WIN32
        handle = LoadLibraryA(path);
        // A forced plugin unload (SMF_PLUGIN_UNLOAD=1) must not take a threaded
        // BLAS down with it: where OpenBLAS is only a dependency of the plugin
        // (forwarding libcblas / liblapack DLLs), its worker threads would
        // still be running when the DLL is unmapped. Keep it for the process.
        for (const char *blas : {"openblas.dll", "libopenblas.dll"}) {
            HMODULE pinned = nullptr;
            GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_PIN, blas, &pinned);
        }
        if (!handle) return false;
        default_control = reinterpret_cast<decltype(default_control)>(
            GetProcAddress(handle, "ma97_default_control_d"));
        analyse = reinterpret_cast<decltype(analyse)>(
            GetProcAddress(handle, "ma97_analyse_d"));
        factor = reinterpret_cast<decltype(factor)>(
            GetProcAddress(handle, "ma97_factor_d"));
        factor_solve = reinterpret_cast<decltype(factor_solve)>(
            GetProcAddress(handle, "ma97_factor_solve_d"));
        solve = reinterpret_cast<decltype(solve)>(
            GetProcAddress(handle, "ma97_solve_d"));
        free_akeep = reinterpret_cast<decltype(free_akeep)>(
            GetProcAddress(handle, "ma97_free_akeep_d"));
        free_fkeep = reinterpret_cast<decltype(free_fkeep)>(
            GetProcAddress(handle, "ma97_free_fkeep_d"));
        finalise = reinterpret_cast<decltype(finalise)>(
            GetProcAddress(handle, "ma97_finalise_d"));
#else
        handle = dlopen(path, RTLD_NOW);
        if (!handle) return false;
        default_control = reinterpret_cast<decltype(default_control)>(
            dlsym(handle, "ma97_default_control_d"));
        analyse = reinterpret_cast<decltype(analyse)>(
            dlsym(handle, "ma97_analyse_d"));
        factor = reinterpret_cast<decltype(factor)>(
            dlsym(handle, "ma97_factor_d"));
        factor_solve = reinterpret_cast<decltype(factor_solve)>(
            dlsym(handle, "ma97_factor_solve_d"));
        solve = reinterpret_cast<decltype(solve)>(
            dlsym(handle, "ma97_solve_d"));
        free_akeep = reinterpret_cast<decltype(free_akeep)>(
            dlsym(handle, "ma97_free_akeep_d"));
        free_fkeep = reinterpret_cast<decltype(free_fkeep)>(
            dlsym(handle, "ma97_free_fkeep_d"));
        finalise = reinterpret_cast<decltype(finalise)>(
            dlsym(handle, "ma97_finalise_d"));
#endif
        return default_control && analyse && factor && factor_solve &&
               solve && free_akeep && free_fkeep && finalise;
    }

    ~PluginSymbols() {
#ifdef _WIN32
        if (handle) FreeLibrary(handle);
#else
        if (handle) dlclose(handle);
#endif
    }
};

} // namespace

// The analysis cache keeps the SMF_IPM_* settings of an analysis apart: a
// solve with other settings does not get a session made under the old ones.
TEST(Ma97PluginRuntime, CachedAnalysisFollowsTheIpmSettings) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    const auto set_static_mode = [](const char *value) {
#ifdef _WIN32
        _putenv_s("SMF_IPM_STATIC", value);
#else
        setenv("SMF_IPM_STATIC", value, 1);
#endif
    };
    const int ptr[] = {0, 1, 2}, row[] = {0, 1};
    const double singular[] = {1.0, 0.0};
    const auto flag_with = [&](const char *static_mode) {
        set_static_mode(static_mode);
        ma97_control_d ctrl{};
        ma97_info_d info{};
        sym.default_control(&ctrl);
        ctrl.f_arrays = 0;
        ctrl.scaling = 0;
        void *akeep = nullptr;
        void *fkeep = nullptr;
        sym.analyse(1, 2, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
        set_static_mode("");
        EXPECT_EQ(info.flag, 0);
        sym.factor(4, ptr, row, singular, &akeep, &fkeep, &ctrl, &info, nullptr);
        sym.finalise(&akeep, &fkeep);
        return info.flag;
    };
    EXPECT_EQ(flag_with("regularized"), 0); // the zero pivot is shifted
    EXPECT_EQ(flag_with("off"), 7);
    EXPECT_EQ(flag_with("regularized"), 0);
}

// Refined solves (SMF_IPM_REFINE, off by default) through the MA97 interface:
// refinement stalls on this matrix, whose first factor has a wrong inertia, and
// the solve then reports the one of the factor with the raised threshold.
TEST(Ma97PluginRuntime, RefinedSolve) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    const auto set_refine = [](const char *value) {
#ifdef _WIN32
        _putenv_s("SMF_IPM_REFINE", value);
#else
        setenv("SMF_IPM_REFINE", value, 1);
#endif
    };
    const smf::CscLower A = smf::inaccurate_kkt(400, -10.0, 0.0, 1);
    const auto residual_with = [&](const char *mode, bool exact_inertia) {
        set_refine(mode);
        ma97_control_d ctrl{};
        ma97_info_d info{};
        sym.default_control(&ctrl);
        ctrl.f_arrays = 0;
        ctrl.scaling = 0;
        ctrl.ordering = 1; // AMD
        ctrl.small = 1e-20;
        ctrl.u = 1e-15;
        void *akeep = nullptr;
        void *fkeep = nullptr;
        sym.analyse(1, A.n, A.col_ptr.data(), A.row_idx.data(), nullptr, &akeep, &ctrl, &info, nullptr);
        set_refine("");
        EXPECT_EQ(info.flag, 0) << mode;
        sym.factor(4, A.col_ptr.data(), A.row_idx.data(), A.values.data(), &akeep, &fkeep, &ctrl, &info, nullptr);
        EXPECT_EQ(info.flag, 0) << mode;
        EXPECT_NE(info.num_neg, 400) << mode;
        std::vector<double> x(static_cast<std::size_t>(A.n), 1.0), r = x;
        sym.solve(0, 1, x.data(), A.n, &akeep, &fkeep, &ctrl, &info);
        EXPECT_EQ(info.flag, 0) << mode;
        EXPECT_EQ(info.num_neg == 400, exact_inertia) << mode;
        sym.finalise(&akeep, &fkeep);
        double rn = 0.0, xn = 0.0;
        for (std::size_t c = 0; c < x.size(); ++c)
            for (int p = A.col_ptr[c]; p < A.col_ptr[c + 1]; ++p) {
                const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(p)]);
                r[i] -= A.values[static_cast<std::size_t>(p)] * x[c];
                if (i != c) r[c] -= A.values[static_cast<std::size_t>(p)] * x[i];
            }
        for (std::size_t i = 0; i < x.size(); ++i) {
            rn = std::max(rn, std::fabs(r[i]));
            xn = std::max(xn, std::fabs(x[i]));
        }
        return rn / (std::min(xn, 1e6) + 1.0);
    };
    EXPECT_GT(residual_with("off", false), 1e-6);
    EXPECT_GT(residual_with("", false), 1e-6);
    EXPECT_LE(residual_with("auto", true), 1e-10);
    EXPECT_LE(residual_with("on", true), 1e-10);
}

TEST(Ma97PluginRuntime, ChangedValuesAndInertia) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load()) << "Failed to load shared plugin library or symbols (including ma97_free_fkeep_d)";

    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 1; // 1-based Fortran indexing (as IPOPT uses)

    // 3x3 symmetric matrix with duplicate entry in col 1:
    // col 1: (1,1), (1,1 dup), (2,1), (3,1) -> 4 entries
    // col 2: (2,2), (3,2) -> 2 entries
    // col 3: (3,3) -> 1 entry
    const int n = 3;
    const int ptr[4] = {1, 5, 7, 8};
    const int row[7] = {1, 1, 2, 3, 2, 3, 3};

    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};

    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    ASSERT_NE(akeep, nullptr);

    // Update 1: diag = [2+2=4, -3, 5], off-diag = 1 -> 2 positive, 1 negative
    const double val1[7] = {2.0, 2.0, 1.0, 0.5, -3.0, 1.0, 5.0};
    sym.factor(4, ptr, row, val1, &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 1);
    EXPECT_EQ(info.num_two >= 0, true);

    double rhs1[3] = {5.5, -1.0, 6.5}; // x = [1, 1, 1]
    sym.solve(0, 1, rhs1, 3, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    EXPECT_NEAR(rhs1[0], 1.0, 1e-11);
    EXPECT_NEAR(rhs1[1], 1.0, 1e-11);
    EXPECT_NEAR(rhs1[2], 1.0, 1e-11);

    // Update 2: flip sign of (3,3) to -5 -> 1 positive, 2 negative
    const double val2[7] = {2.0, 2.0, 1.0, 0.5, -3.0, 1.0, -5.0};
    sym.factor(4, ptr, row, val2, &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 2);

    sym.finalise(&akeep, &fkeep);
    EXPECT_EQ(akeep, nullptr);
    EXPECT_EQ(fkeep, nullptr);
}

// IPOPT replanning: one analyse / factor / solve / finalise cycle after another
// on one pattern (with a duplicate entry) takes the analysis the previous cycle
// left in the cache; a pattern with the same counts and other rows never does.
// Every cycle must give the right inertia and solution either way.
TEST(Ma97PluginRuntime, RepeatedSolvesOfOnePatternAndAnother) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 1;

    const int n = 3;
    const int ptr[4] = {1, 5, 7, 8};
    const int row_a[7] = {1, 1, 2, 3, 2, 3, 3};  // (1,1) twice
    const int row_b[7] = {1, 1, 3, 2, 2, 3, 3};  // the same counts, (3,1) before (2,1)
    // Diagonal 4, -3, s; couplings 1 and 0.5 (row_a) or 0.5 and 1 (row_b), and 1.
    auto cycle = [&](const int *row, double s, int expect_neg) {
        void *akeep = nullptr, *fkeep = nullptr;
        ma97_info_d info{};
        sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
        ASSERT_EQ(info.flag, 0);
        const double val[7] = {2.0, 2.0, 1.0, 0.5, -3.0, 1.0, s};
        for (int k = 0; k < 2; ++k) {
            sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, nullptr);
            ASSERT_EQ(info.flag, 0);
            EXPECT_EQ(info.num_neg, expect_neg);
            // A x for x = [1, 1, 1]: build it from the entries.
            double rhs[3] = {0.0, 0.0, 0.0};
            for (int j = 0; j < n; ++j)
                for (int p = ptr[j] - 1; p < ptr[j + 1] - 1; ++p) {
                    const int i = row[p] - 1;
                    rhs[i] += val[p];
                    if (i != j) rhs[j] += val[p];
                }
            sym.solve(0, 1, rhs, 3, &akeep, &fkeep, &ctrl, &info);
            ASSERT_EQ(info.flag, 0);
            for (double x : rhs) EXPECT_NEAR(x, 1.0, 1e-11);
        }
        sym.finalise(&akeep, &fkeep);
    };
    for (int k = 0; k < 3; ++k) cycle(row_a, 5.0, 1);
    cycle(row_b, 5.0, 1);
    cycle(row_a, -5.0, 2);
    cycle(row_b, -5.0, 2);
}

TEST(Ma97PluginRuntime, ScalingComputedThenReused) {
    // IPOPT's "reuse" scaling: factor once with scaling = 1 (MC64), which
    // returns the scale vector, then refactor with scaling = 0 passing that
    // vector back, which MA97 applies as user-supplied scaling.
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;

    // [[4e6, 2e3, 0], [2e3, 0, 1e-3], [0, 1e-3, -1e-5]] (det 36), x = [1, 1, 1]
    const int n = 3;
    const int ptr[4] = {0, 2, 4, 5};
    const int row[5] = {0, 1, 1, 2, 2};
    const double val[5] = {4e6, 2e3, 0.0, 1e-3, -1e-5};
    const double rhs[3] = {4e6 + 2e3, 2e3 + 1e-3, 1e-3 - 1e-5};

    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);

    double scale[3] = {0.0, 0.0, 0.0};
    ctrl.scaling = 1;
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, scale);
    ASSERT_EQ(info.flag, 0);
    for (double s : scale) EXPECT_GT(s, 0.0);

    const auto solve_and_check = [&](const char *what) {
        double x[3] = {rhs[0], rhs[1], rhs[2]};
        sym.solve(0, 1, x, n, &akeep, &fkeep, &ctrl, &info);
        ASSERT_EQ(info.flag, 0) << what;
        for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-8) << what;
    };
    solve_and_check("mc64");

    // Reuse a (perturbed) user scale: applied as given, not overwritten (a
    // reused scale is only replaced when it makes the factor singular, see
    // StaleReusedScaleIsRefreshedOnSpuriousSingularity).
    ctrl.scaling = 0;
    scale[1] *= 2.0;
    const double kept = scale[1];
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, scale);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(scale[1], kept);
    solve_and_check("reuse");

    // The reused vector is really read: a zero factor is rejected.
    double zero_scale[3] = {scale[0], 0.0, scale[2]};
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, zero_scale);
    EXPECT_LT(info.flag, 0) << "flag=" << info.flag;

    // scaling = 0 without a vector is unscaled.
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    solve_and_check("none");

    sym.finalise(&akeep, &fkeep);
}

TEST(Ma97PluginRuntime, MultipleRhsLeadingDimension) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());

    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0; // 0-based C indexing

    // 2x2 exchange matrix [[0, 1], [1, 0]]
    const int n = 2;
    const int ptr[3] = {0, 2, 3};
    const int row[3] = {0, 1, 1};
    const double val[3] = {0.0, 1.0, 0.0};

    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};

    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 1);
    EXPECT_EQ(info.num_two, 1);

    // nrhs = 2 with padded leading dimension ldx = 4 > n = 2!
    // Sentinel values at rows 2 and 3 must NOT be overwritten!
    std::vector<double> x = {
        1.0, 2.0, 99.0, 88.0,
        -3.0, 5.0, 77.0, 66.0
    };
    sym.solve(0, 2, x.data(), 4, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    EXPECT_NEAR(x[0], 2.0, 1e-12);
    EXPECT_NEAR(x[1], 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(x[2], 99.0);
    EXPECT_DOUBLE_EQ(x[3], 88.0);
    EXPECT_NEAR(x[4], 5.0, 1e-12);
    EXPECT_NEAR(x[5], -3.0, 1e-12);
    EXPECT_DOUBLE_EQ(x[6], 77.0);
    EXPECT_DOUBLE_EQ(x[7], 66.0);

    // Invalid ldx < n must set negative flag!
    sym.solve(0, 1, x.data(), 1, &akeep, &fkeep, &ctrl, &info);
    EXPECT_LT(info.flag, 0);

    sym.finalise(&akeep, &fkeep);
}

TEST(Ma97PluginRuntime, QualityRetryAndTeardown) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());

    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    ctrl.scaling = 1; // Matching scaling
    ctrl.u = 1e-8;

    // 3x3 matrix where first pivot has tiny diagonal 1e-7 and large coupling 10.0:
    // Retry with larger u = 0.1 triggers pivot delay/2x2 and improves quality!
    const int n = 3;
    const int ptr[4] = {0, 2, 4, 5};
    const int row[5] = {0, 2, 1, 2, 2};
    const double val[5] = {1e-7, 10.0, 4.0, 1.0, 2.0};

    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};

    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);

    ctrl.u = 0.1; // quality retry escalation
    double x[3] = {10.0, 5.0, 13.0};
    sym.factor_solve(4, ptr, row, val, 1, x, 3, &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);

    // Free akeep first while keeping fkeep alive, then solve with fkeep, then free fkeep!
    sym.free_akeep(&akeep);
    EXPECT_EQ(akeep, nullptr);
    double x2[3] = {10.0, 5.0, 13.0};
    sym.solve(0, 1, x2, 3, &akeep, &fkeep, &ctrl, &info);
    EXPECT_EQ(info.flag, 0);
    EXPECT_NEAR(x2[0], x[0], 1e-12);

    sym.free_fkeep(&fkeep);
    EXPECT_EQ(fkeep, nullptr);
}

namespace {

// Lower-CSC KKT of test_ipm_session.cpp: [[H, J^T], [J, 0]], 40 primal and
// 15 constraint rows, H = diag(-1, -1, -1, 2, ...); inertia (37, 18, 0).
// With `bad`, H_jj = -20 for j = 3, 4, 5: inertia (34, 21, 0).
struct SmallKkt {
    int n = 55;
    std::vector<int> ptr, row;
    std::vector<double> val;
    explicit SmallKkt(bool bad) {
        std::vector<std::vector<std::pair<int, double>>> cols(55);
        for (int j = 0; j < 40; ++j)
            cols[j].push_back({j, j < 3 ? -1.0 : (bad && j < 6) ? -20.0 : 2.0 + 0.01 * j});
        for (int i = 0; i < 15; ++i) {
            cols[3 + i].push_back({40 + i, 1.0 + 0.1 * i});
            cols[18 + i].push_back({40 + i, 0.5});
            cols[33 + i % 7].push_back({40 + i, 0.25});
        }
        ptr.push_back(0);
        for (auto &c : cols) {
            std::sort(c.begin(), c.end());
            for (const auto &[i, x] : c) {
                row.push_back(i);
                val.push_back(x);
            }
            ptr.push_back(static_cast<int>(row.size()));
        }
    }
    // A * ones (symmetric, from the lower triangle).
    std::vector<double> rhs_of_ones() const {
        std::vector<double> b(n, 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                b[row[p]] += val[p];
                if (row[p] != j) b[j] += val[p];
            }
        return b;
    }
};

void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1); else unsetenv(name);
#endif
}

} // namespace

// SMF_IPM_ABORT=1: once a factor has been solved with, a later one with more
// negative pivots stops early. MA97 has no status for that: flag 0 and
// num_neg = the partial count (> the learned 18), which IPOPT rejects. A
// scale computed by that factor is still returned, and a solve with its
// fkeep completes the factorization first.
TEST(Ma97PluginRuntime, EarlyAbortOnWrongInertia) {
    // The plugin reads SMF_IPM_ABORT once, at its first analyse after it is
    // loaded (the earlier tests unload it again).
    set_env("SMF_IPM_ABORT", "1");
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());

    const SmallKkt good(false), bad(true);
    const int n = good.n;
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, good.ptr.data(), good.row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
    set_env("SMF_IPM_ABORT", "");
    ASSERT_EQ(info.flag, 0);

    // No expectation yet: the bad matrix factors in full.
    sym.factor(4, bad.ptr.data(), bad.row.data(), bad.val.data(), &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 21);

    // Accepted (solved with): 18 is learned.
    sym.factor(4, good.ptr.data(), good.row.data(), good.val.data(), &akeep, &fkeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    ASSERT_EQ(info.num_neg, 18);
    std::vector<double> x = good.rhs_of_ones();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);

    // Wrong inertia, in a factor that also computes the scaling.
    std::vector<double> scale(n, -1.0);
    ctrl.scaling = 1;
    sym.factor(4, bad.ptr.data(), bad.row.data(), bad.val.data(), &akeep, &fkeep, &ctrl, &info, scale.data());
    ASSERT_EQ(info.flag, 0);
    EXPECT_GT(info.num_neg, 18);
    EXPECT_LE(info.num_neg, 21);
    for (double s : scale) EXPECT_GT(s, 0.0);

    // Solving with the aborted factor completes it: the bad system's answer.
    ctrl.scaling = 0;
    x = bad.rhs_of_ones();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 21);
    for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-9);

    // The returned scale is reusable (IPOPT's next factor passes it back).
    sym.factor(4, good.ptr.data(), good.row.data(), good.val.data(), &akeep, &fkeep, &ctrl, &info, scale.data());
    ASSERT_EQ(info.flag, 0);
    EXPECT_LE(info.num_neg, 21); // expectation is now 21: no abort
    x = good.rhs_of_ones();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-9);

    sym.finalise(&akeep, &fkeep);
}

// SMF_PIVOTING=static (the opt-in fast mode), read once per plugin load: on
// a KKT whose threshold-pivoting delays cascade (u = 0.01, unscaled) the
// plugin factors with no delay, keeps the exact inertia (no perturbed pivot,
// so its honest-inertia guard does not fire: flag 0) and its full solves are
// refined (IpmSession, static_path) to the accuracy gate. Unset: threshold
// pivoting, delays as before.
TEST(Ma97PluginRuntime, FastModeFromSmfPivoting) {
    SMF_NEEDS_AMD();
    const smf::CscLower A = smf::cascade_kkt(90, 300, 2.5, 1.5);
    const int n = static_cast<int>(A.n);
    std::vector<int> ptr(A.col_ptr.begin(), A.col_ptr.end());
    std::vector<int> row(A.row_idx.begin(), A.row_idx.end());
    std::vector<double> b(static_cast<std::size_t>(n), 0.0);  // A * ones
    for (int j = 0; j < n; ++j)
        for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
            b[row[p]] += A.values[p];
            if (row[p] != j) b[j] += A.values[p];
        }
    int threshold_delays = -1, threshold_neg = -1;
    for (const char *mode : {"", "static"}) {
        set_env("SMF_PIVOTING", mode);
        PluginSymbols sym;
        ASSERT_TRUE(sym.load());
        ma97_control_d ctrl{};
        sym.default_control(&ctrl);
        ctrl.f_arrays = 0;
        ctrl.u = 0.01;
        ctrl.scaling = 0;
        void *akeep = nullptr;
        void *fkeep = nullptr;
        ma97_info_d info{};
        sym.analyse(1, n, ptr.data(), row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
        ASSERT_EQ(info.flag, 0);
        sym.factor(4, ptr.data(), row.data(), A.values.data(), &akeep, &fkeep, &ctrl, &info, nullptr);
        set_env("SMF_PIVOTING", "");
        std::printf("[FastMode plugin] SMF_PIVOTING=\"%s\": flag %d, %d delays, %d negative\n", mode, info.flag,
                    info.num_delay, info.num_neg);
        ASSERT_EQ(info.flag, 0);
        if (*mode == '\0') {
            threshold_delays = info.num_delay;
            threshold_neg = info.num_neg;
            EXPECT_GT(info.num_delay, 0);
        } else {
            EXPECT_EQ(info.num_delay, 0);
            EXPECT_EQ(info.num_neg, threshold_neg) << "exact inertia: no perturbed pivot";
        }
        std::vector<double> x = b;
        sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
        ASSERT_EQ(info.flag, 0);
        double err = 0.0;
        for (double xi : x) err = std::max(err, std::abs(xi - 1.0));
        EXPECT_LT(err, 1e-8) << mode;
        sym.finalise(&akeep, &fkeep);
    }
    EXPECT_GT(threshold_delays, 0);
}

// Two fkeeps factored from one akeep share the session's factor: a solve
// with the older fkeep, whose factor has been replaced, fails with MA97's
// "error in the sequence of calls" (flag -1) instead of solving with the
// other matrix. Refactoring into the same fkeep (IPOPT's pattern) is unchanged.
TEST(Ma97PluginRuntime, StaleFkeepFromSameAkeepIsRefused) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 1;

    // The 3x3 matrices of ChangedValuesAndInertia: A1 = [[4,1,.5],[1,-3,1],
    // [.5,1,5]], A2 the same with (3,3) = -5. x = [1, 1, 1] for both.
    const int n = 3;
    const int ptr[4] = {1, 5, 7, 8};
    const int row[7] = {1, 1, 2, 3, 2, 3, 3};
    const double val1[7] = {2.0, 2.0, 1.0, 0.5, -3.0, 1.0, 5.0};
    const double val2[7] = {2.0, 2.0, 1.0, 0.5, -3.0, 1.0, -5.0};
    const auto rhs1 = [] { return std::vector<double>{5.5, -1.0, 6.5}; };
    const auto rhs2 = [] { return std::vector<double>{5.5, -1.0, -3.5}; };

    void *akeep = nullptr;
    void *fkeep1 = nullptr;
    void *fkeep2 = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);

    sym.factor(4, ptr, row, val1, &akeep, &fkeep1, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    ASSERT_EQ(info.num_neg, 1);
    sym.factor(4, ptr, row, val2, &akeep, &fkeep2, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    ASSERT_EQ(info.num_neg, 2);
    ASSERT_NE(fkeep1, fkeep2);

    // fkeep1's factor was replaced by A2's: refused, x untouched.
    std::vector<double> x = rhs1();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep1, &ctrl, &info);
    EXPECT_EQ(info.flag, -1);
    EXPECT_EQ(x, rhs1());

    // fkeep2 holds the current factor.
    x = rhs2();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep2, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 2);
    for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-11);

    // Refactoring into fkeep1 makes it current again and fkeep2 stale.
    sym.factor(4, ptr, row, val1, &akeep, &fkeep1, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    x = rhs1();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep1, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 1);
    for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-11);
    x = rhs2();
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep2, &ctrl, &info);
    EXPECT_EQ(info.flag, -1);

    // IPOPT's pattern: one fkeep, refactored and solved repeatedly.
    for (int k = 0; k < 3; ++k) {
        const bool second = (k % 2) == 1;
        sym.factor(4, ptr, row, second ? val2 : val1, &akeep, &fkeep1, &ctrl, &info, nullptr);
        ASSERT_EQ(info.flag, 0);
        x = second ? rhs2() : rhs1();
        sym.solve(0, 1, x.data(), n, &akeep, &fkeep1, &ctrl, &info);
        ASSERT_EQ(info.flag, 0) << "k=" << k;
        for (double xi : x) EXPECT_NEAR(xi, 1.0, 1e-11);
    }

    sym.free_fkeep(&fkeep2);
    sym.finalise(&akeep, &fkeep1);
    EXPECT_EQ(fkeep2, nullptr);
    EXPECT_EQ(fkeep1, nullptr);
}

TEST(Ma97PluginRuntime, StaleReusedScaleIsRefreshedOnSpuriousSingularity) {
    // IPOPT's reuse strategy passes back a scale computed at an earlier
    // iterate. One computed on a blown-up iterate (cops_chain_800: x-scales
    // 1e-14) shrinks the x-pivots of a later, nonsingular KKT below `small`:
    // the factor reports zero pivots, flag 7, and IPOPT never rescales after
    // a singular factor. The plugin refactors once with a fresh matching
    // scaling and hands that scale back.
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    ctrl.u = 1e-8;
    ctrl.small = 1e-20;
    ctrl.scaling = 0;

    // [delta_w I, J^T; J, -delta_c] with J = [1, -1]: inertia (2, 1, 0).
    const int n = 3;
    const int ptr[4] = {0, 2, 4, 5};
    const int row[5] = {0, 2, 1, 2, 2};
    const double val[5] = {1e7, 1.0, 1e7, -1.0, -2e-7};
    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);

    double scale[3] = {1e-14, 1e-14, 5e4};
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, scale);
    EXPECT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, 1);
    EXPECT_EQ(info.matrix_rank, 3);
    EXPECT_NE(scale[0], 1e-14);
    for (double s : scale) EXPECT_TRUE(std::isfinite(s) && s > 0.0) << s;

    const double b[3] = {1.0, 2.0, 3.0};
    double x[3] = {b[0], b[1], b[2]};
    sym.solve(0, 1, x, n, &akeep, &fkeep, &ctrl, &info);
    ASSERT_EQ(info.flag, 0);
    const double r[3] = {b[0] - (1e7 * x[0] + x[2]), b[1] - (1e7 * x[1] - x[2]),
                         b[2] - (x[0] - x[1] - 2e-7 * x[2])};
    for (double ri : r) EXPECT_LT(std::abs(ri), 1e-12 * 1e7 * (std::abs(x[0]) + std::abs(x[1]) + std::abs(x[2])));

    // The refreshed scale is reused as is: nonsingular again, not replaced.
    const double refreshed[3] = {scale[0], scale[1], scale[2]};
    sym.factor(4, ptr, row, val, &akeep, &fkeep, &ctrl, &info, scale);
    EXPECT_EQ(info.flag, 0);
    for (int i = 0; i < n; ++i) EXPECT_EQ(scale[i], refreshed[i]);

    // A genuinely singular KKT (W = 0, delta_c = 0, rank 2) stays singular.
    const double sing[5] = {0.0, 1.0, 0.0, -1.0, 0.0};
    double stale[3] = {1e-14, 1e-14, 5e4};
    sym.factor(4, ptr, row, sing, &akeep, &fkeep, &ctrl, &info, stale);
    EXPECT_EQ(info.flag, 7);
    EXPECT_EQ(info.matrix_rank, 2);

    sym.finalise(&akeep, &fkeep);
}

namespace {

// A KKT matrix [H J^T; J 0] in 0-based lower CSC: H tridiagonal (diagonal
// 2 + 0.01 (i mod 7), off-diagonal -0.5) on nx primal rows, and m
// constraints, constraint k coupling x[2k] (1), x[2k + 1] (-1) and
// x[(2k + 37) mod nx] (0.25). Constraint rows have no diagonal entry.
struct ChainKkt {
    int n = 0;
    int m = 0;
    std::vector<int> ptr, row;
    std::vector<double> val;
    ChainKkt(int nx, int nc) : n(nx + nc), m(nc) {
        std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
        for (int i = 0; i < nx; ++i) {
            cols[i].push_back({i, 2.0 + 0.01 * (i % 7)});
            if (i + 1 < nx) cols[i].push_back({i + 1, -0.5});
        }
        for (int k = 0; k < nc; ++k) {
            const int c = nx + k;
            cols[2 * k].push_back({c, 1.0});
            cols[2 * k + 1].push_back({c, -1.0});
            const int away = (2 * k + 37) % nx;
            if (away != 2 * k && away != 2 * k + 1) cols[away].push_back({c, 0.25});
        }
        ptr.push_back(0);
        for (auto &col : cols) {
            std::sort(col.begin(), col.end());
            for (const auto &[i, x] : col) {
                row.push_back(i);
                val.push_back(x);
            }
            ptr.push_back(static_cast<int>(row.size()));
        }
    }
    std::vector<double> rhs_of_ones() const {
        std::vector<double> b(static_cast<std::size_t>(n), 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                b[row[p]] += val[p];
                if (row[p] != j) b[j] += val[p];
            }
        return b;
    }
};

// IPOPT's dynamic MA97 scaling on `kkt`: an unscaled factorization (which
// runs the deferred analysis), an MC64 request (scaling = 1, returned in
// `scale`), then the returned scale reused (scaling = 0). Every solve of
// A x = A 1 must give x = 1 and every factor m negative pivots. Returns the
// scale and the analysis' ordering (MA97 info.ordering).
template <class Kkt>
std::vector<double> mc64_request_sequence(PluginSymbols &sym, const Kkt &kkt, int expect_neg,
                                          int &ordering) {
    const int n = kkt.n;
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, kkt.ptr.data(), kkt.row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
    EXPECT_EQ(info.flag, 0);
    const auto solve_ones = [&](const char *what) {
        std::vector<double> x = kkt.rhs_of_ones();
        sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
        EXPECT_EQ(info.flag, 0) << what;
        double err = 0.0;
        for (double xi : x) err = std::max(err, std::abs(xi - 1.0));
        EXPECT_LT(err, 1e-9) << what;
    };
    std::vector<double> scale(static_cast<std::size_t>(n), -3.0);
    for (int call = 0; call < 3; ++call) {
        ctrl.scaling = call == 1 ? 1 : 0;
        sym.factor(4, kkt.ptr.data(), kkt.row.data(), kkt.val.data(), &akeep, &fkeep, &ctrl, &info,
                   call == 0 ? nullptr : scale.data());
        EXPECT_EQ(info.flag, 0) << "call " << call;
        EXPECT_EQ(info.num_neg, expect_neg) << "call " << call;
        ordering = info.ordering;
        ctrl.scaling = 0;
        solve_ones(call == 0 ? "none" : call == 1 ? "mc64 request" : "reuse");
    }
    sym.finalise(&akeep, &fkeep);
    return scale;
}

} // namespace

// IPOPT asks for MC64 scaling (scaling = 1) after the pattern was analysed.
// When the analysis computed the matching ordering and kept AMD (n above the
// auto matching's minimum, zero-diagonal constraint rows), the plugin
// follows ScalingMethod::Auto: the request is answered with the unit scale,
// which IPOPT then passes back for reuse. A pattern the analysis did not try
// the matching on (n below that minimum) still gets the matching scaling.
TEST(Ma97PluginRuntime, Mc64RequestAfterRejectedMatchingReturnsUnitScale) {
    SMF_NEEDS_AMD();
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());

    int ordering = -1;
    const ChainKkt large(9000, 4500);
    const std::vector<double> unit = mc64_request_sequence(sym, large, large.m, ordering);
    ASSERT_NE(ordering, 5) << "the matching ordering was adopted: no rejection to test";
    for (double s : unit) ASSERT_EQ(s, 1.0);

    const SmallKkt small(false);
    const std::vector<double> mc64 = mc64_request_sequence(sym, small, 18, ordering);
    EXPECT_FALSE(std::all_of(mc64.begin(), mc64.end(), [](double s) { return s == 1.0; }));
    for (double s : mc64) EXPECT_GT(s, 0.0);
}

namespace {

// An inequality-constrained KKT in IPOPT's augmented form, 0-based lower CSC,
// unknowns x (nx), slacks s (m), multipliers lambda (m):
//   [ H        .      J^T ]
//   [ .      Sigma    -I  ]
//   [ J       -I       0  ]
// H dense and diagonally dominant, constraint k on four x. The structure of
// Mittelmann's qcqp problems: AMD eliminates each slack and then its
// multiplier (pivot -1/Sigma_k), and the x block is one dense top front.
struct SlackKkt {
    int n = 0;
    int nx = 0;
    int m = 0;
    std::vector<int> ptr, row;
    std::vector<double> val;
    std::vector<int> sigma_at;  // entry of Sigma_k in val
    SlackKkt(int nx_, int m_) : n(nx_ + 2 * m_), nx(nx_), m(m_), sigma_at(static_cast<std::size_t>(m_)) {
        std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
        for (int j = 0; j < nx; ++j) {
            cols[j].push_back({j, 4.0 + 0.01 * (j % 5)});
            for (int i = j + 1; i < nx; ++i) cols[j].push_back({i, ((i + j) % 3 == 0 ? -1.0 : 0.5) / nx});
        }
        for (int k = 0; k < m; ++k) {
            const int s = nx + k, lam = nx + m + k;
            for (int t = 0; t < 4; ++t) cols[(5 * k + 7 * t) % nx].push_back({lam, t % 2 == 0 ? 1.0 : -0.5});
            cols[s].push_back({s, 1.0});
            cols[s].push_back({lam, -1.0});
        }
        ptr.push_back(0);
        for (int j = 0; j < n; ++j) {
            auto &col = cols[static_cast<std::size_t>(j)];
            std::sort(col.begin(), col.end());
            for (const auto &[i, x] : col) {
                if (j >= nx && j < nx + m && i == j)
                    sigma_at[static_cast<std::size_t>(j - nx)] = static_cast<int>(row.size());
                row.push_back(i);
                val.push_back(x);
            }
            ptr.push_back(static_cast<int>(row.size()));
        }
    }
    // Sigma_k = sigma (1 + (k mod 3) / 2) for the first `count` constraints.
    void set_sigma(double sigma, int count) {
        for (int k = 0; k < count; ++k)
            val[static_cast<std::size_t>(sigma_at[static_cast<std::size_t>(k)])] = sigma * (1.0 + 0.5 * (k % 3));
    }
    std::vector<double> rhs_of_ones() const {
        std::vector<double> b(static_cast<std::size_t>(n), 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                b[row[p]] += val[p];
                if (row[p] != j) b[j] += val[p];
            }
        return b;
    }
    // Componentwise backward error of x for A x = b: max_i |b - A x|_i / (|A| |x| + |b|)_i.
    // `residual`: b - A x.
    double omega(const std::vector<double> &x, const std::vector<double> &b, std::vector<double> &residual) const {
        std::vector<double> d(static_cast<std::size_t>(n), 0.0);
        std::vector<double> &r = residual;
        r = b;
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                const int i = row[p];
                r[i] -= val[p] * x[j];
                d[i] += std::abs(val[p] * x[j]);
                if (i != j) {
                    r[j] -= val[p] * x[i];
                    d[j] += std::abs(val[p] * x[i]);
                }
            }
        double w = 0.0;
        for (int i = 0; i < n; ++i) w = std::max(w, std::abs(r[i]) / (d[i] + std::abs(b[i])));
        return w;
    }
};

} // namespace

// A delay cascade makes the plugin honour IPOPT's MC64 request although the
// analysis rejected the matching ordering (Ma97CascadeState). Slack
// diagonals of 1e12 leave their multipliers the pivot -1e-12 against O(1)
// Jacobian entries: these fail the u = 1e-8 test and are delayed into the
// dense top front. IPOPT's next call asks for MC64: the scale handed back is
// the matching's, the delays are gone, and the reused scale keeps them away.
// Before the cascade the same request gets the unit scale.
TEST(Ma97PluginRuntime, Mc64RequestAfterDelayCascadeIsHonoured) {
    SMF_NEEDS_AMD();
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());

    // n = 10020: above the analysis' minimum for the auto matching trial, so
    // the matching is tried (or its trial skipped) and rejected.
    SlackKkt kkt(100, 4960);
    const int hot = 1200;  // constraints whose slack diagonal blows up
    const int n = kkt.n;
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    ctrl.u = 1e-8;  // IPOPT's ma97_u
    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, kkt.ptr.data(), kkt.row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    std::vector<double> scale(static_cast<std::size_t>(n), -3.0);
    // Factors with MA97 scaling = `scaling`, checks the inertia and the
    // backward error of a solve with up to three refinement steps (IPOPT
    // refines every solve). A matching-scaled factor that pivots a
    // multiplier right after its slack forms H + J^T Sigma J: its unrefined
    // backward error is about eps * Sigma (3e-4 to 1e-3 here), where the
    // delayed, unscaled factor reaches 1e-15. Refinement gains a factor of
    // 100 to 300 per step; the bound below is the benchmark's accuracy gate.
    const auto factor = [&](int scaling, double *sc, const char *what) {
        ctrl.scaling = scaling;
        sym.factor(4, kkt.ptr.data(), kkt.row.data(), kkt.val.data(), &akeep, &fkeep, &ctrl, &info, sc);
        ctrl.scaling = 0;
        ASSERT_EQ(info.flag, 0) << what;
        EXPECT_EQ(info.num_neg, kkt.m) << what;
        const std::vector<double> b = kkt.rhs_of_ones();
        std::vector<double> x = b;
        ma97_info_d sinfo{};
        sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &sinfo);
        ASSERT_EQ(sinfo.flag, 0) << what;
        std::vector<double> r;
        const double omega0 = kkt.omega(x, b, r);
        double omega = omega0;
        int steps = 0;
        for (; steps < 3 && omega > 1e-14; ++steps) {
            sym.solve(0, 1, r.data(), n, &akeep, &fkeep, &ctrl, &sinfo);
            ASSERT_EQ(sinfo.flag, 0) << what;
            for (int i = 0; i < n; ++i) x[static_cast<std::size_t>(i)] += r[static_cast<std::size_t>(i)];
            omega = kkt.omega(x, b, r);
        }
        std::printf("[cascade] %-28s delays %5d entries %9ld omega %.2e -> %.2e (%d refinement steps)\n", what,
                    info.num_delay, info.num_factor, omega0, omega, steps);
        EXPECT_LT(omega0, 1e-2) << what;
        EXPECT_LT(omega, 1e-8) << what;
    };
    const auto is_unit = [&] { return std::all_of(scale.begin(), scale.end(), [](double s) { return s == 1.0; }); };

    // Benign values: no delays, and an MC64 request gets the unit scale.
    factor(0, nullptr, "benign, unscaled");
    ASSERT_NE(info.ordering, 5) << "the matching ordering was adopted: no rejection to test";
    EXPECT_EQ(info.num_delay, 0);
    const long benign_entries = info.num_factor;
    factor(1, scale.data(), "benign, MC64 request");
    EXPECT_TRUE(is_unit());

    // Slack diagonals of 1e12: their multipliers are delayed into the top front.
    kkt.set_sigma(1e12, hot);
    factor(0, scale.data(), "cascade, unscaled");
    EXPECT_GE(info.num_delay, hot / 2);
    EXPECT_GT(info.num_factor, 4 * benign_entries);

    // IPOPT's request now is honoured: a matching scale, and no cascade.
    factor(1, scale.data(), "cascade, MC64 request");
    EXPECT_FALSE(is_unit());
    for (double s : scale) EXPECT_GT(s, 0.0);
    EXPECT_LT(info.num_delay, hot / 20);
    EXPECT_LT(info.num_factor, 2 * benign_entries);

    // The scale passed back (reuse), then moved values under it.
    factor(0, scale.data(), "cascade, reused scale");
    EXPECT_LT(info.num_delay, hot / 20);
    kkt.set_sigma(3e12, hot);
    factor(0, scale.data(), "moved values, reused scale");
    EXPECT_LT(info.num_delay, hot / 20);
    // A later request is honoured too (the first one was).
    std::fill(scale.begin(), scale.end(), -3.0);
    factor(1, scale.data(), "second MC64 request");
    EXPECT_FALSE(is_unit());

    sym.finalise(&akeep, &fkeep);
}

namespace {

// IPOPT's augmented KKT of an inequality-constrained problem whose variables
// have no bounds, 0-based lower CSC: unknowns x (a g x g grid), slacks s (m),
// multipliers y (m):
//   [ H        .      J^T ]
//   [ .      Sigma    -I  ]
//   [ J       -I       0  ]
// H has the 5-point grid pattern, each x is in three of the m constraints.
// set_hessian(d, o): every H diagonal entry d, every off-diagonal one o.
struct GridKkt {
    int g = 0, nx = 0, m = 0, n = 0;
    std::vector<int> ptr, row;
    std::vector<double> val;
    std::vector<int> h_diag, h_off;  // entries of H in val
    GridKkt(int g_, int m_) : g(g_), nx(g_ * g_), m(m_), n(g_ * g_ + 2 * m_) {
        ptr.push_back(0);
        for (int j = 0; j < nx; ++j) {
            h_diag.push_back(static_cast<int>(row.size()));
            row.push_back(j);
            val.push_back(0.0);
            if ((j + 1) % g != 0) {
                h_off.push_back(static_cast<int>(row.size()));
                row.push_back(j + 1);
                val.push_back(0.0);
            }
            if (j + g < nx) {
                h_off.push_back(static_cast<int>(row.size()));
                row.push_back(j + g);
                val.push_back(0.0);
            }
            for (int k = 0; k < m; ++k)
                if ((j + 3 * k) % m < 3) {
                    row.push_back(nx + m + k);
                    val.push_back(1.0 + 0.25 * ((j + k) % 4));
                }
            ptr.push_back(static_cast<int>(row.size()));
        }
        for (int k = 0; k < m; ++k) {  // s_k: Sigma_k, and -1 to y_k
            row.push_back(nx + k);
            val.push_back(0.5 + 0.1 * k);
            row.push_back(nx + m + k);
            val.push_back(-1.0);
            ptr.push_back(static_cast<int>(row.size()));
        }
        for (int k = 0; k < m; ++k) {  // y_k: -delta_c = 0
            row.push_back(nx + m + k);
            val.push_back(0.0);
            ptr.push_back(static_cast<int>(row.size()));
        }
    }
    void set_hessian(double d, double o) {
        for (int p : h_diag) val[static_cast<std::size_t>(p)] = d;
        for (int p : h_off) val[static_cast<std::size_t>(p)] = o;
    }
};

} // namespace

// A KKT matrix with a zero Hessian on variables without bounds has a null
// space of dimension about nx - m: no x pivot passes the threshold test, every
// x column is delayed up the tree, and the fronts grow towards one dense
// nx x nx root (Mittelmann dirichlet_120 after IPOPT's restoration phase:
// past 30 GB). The plugin stops such a factorization at its cascade limit
// (Control::cascade_stop_ratio) and reports MA97's singular warning, flag 7,
// without a factor: a solve with it is refused. IPOPT then adds delta_w, and
// that matrix factors as usual. The stop's floor is lowered from 1e11 to 1e9
// front work so that a small matrix reaches it.
TEST(Ma97PluginRuntime, ZeroHessianCascadeStopsAsSingular) {
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    struct MinWork {
        static void set(const char *value) {
#ifdef _WIN32
            _putenv_s("SMF_PLUGIN_CASCADE_STOP_MIN_WORK", value != nullptr ? value : "");
#else
            if (value != nullptr) setenv("SMF_PLUGIN_CASCADE_STOP_MIN_WORK", value, 1);
            else unsetenv("SMF_PLUGIN_CASCADE_STOP_MIN_WORK");
#endif
        }
        MinWork() { set("1e9"); }
        ~MinWork() { set(nullptr); }
    } min_work;

    GridKkt kkt(64, 8);
    const int n = kkt.n;
    ma97_control_d ctrl{};
    sym.default_control(&ctrl);
    ctrl.f_arrays = 0;
    ctrl.u = 1e-8;  // IPOPT's ma97_u
    void *akeep = nullptr;
    void *fkeep = nullptr;
    ma97_info_d info{};
    sym.analyse(1, n, kkt.ptr.data(), kkt.row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
    ASSERT_EQ(info.flag, 0);
    const auto factor = [&](const char *what) {
        sym.factor(4, kkt.ptr.data(), kkt.row.data(), kkt.val.data(), &akeep, &fkeep, &ctrl, &info, nullptr);
        std::printf("[zero-H] %-22s flag %d neg %d delays %d maxfront %d\n", what, info.flag, info.num_neg,
                    info.num_delay, info.maxfront);
    };
    std::vector<double> x(static_cast<std::size_t>(n), 1.0);
    ma97_info_d sinfo{};

    // H = grid Laplacian + I: positive definite, no delays, inertia (nx + m, m).
    kkt.set_hessian(5.0, -1.0);
    factor("Laplacian + I");
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, kkt.m);
    EXPECT_EQ(info.num_delay, 0);
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &sinfo);
    EXPECT_EQ(sinfo.flag, 0);

    // H = 0: the cascade stop, flag 7, no factor to solve with. The stop
    // comes before the root front (nx rows) is built. (Without it: the
    // root front of 4107 rows, rank 622 of 4112, and a factor that solves.)
    kkt.set_hessian(0.0, 0.0);
    factor("zero Hessian");
    EXPECT_EQ(info.flag, 7);
    EXPECT_GT(info.num_delay, kkt.nx / 4);
    EXPECT_LT(info.maxfront, kkt.nx);
    std::fill(x.begin(), x.end(), 1.0);
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &sinfo);
    EXPECT_LT(sinfo.flag, 0);

    // IPOPT's answer, delta_w = 1e-4 on the diagonal: factors as usual.
    kkt.set_hessian(1e-4, 0.0);
    factor("delta_w = 1e-4");
    ASSERT_EQ(info.flag, 0);
    EXPECT_EQ(info.num_neg, kkt.m);
    std::fill(x.begin(), x.end(), 1.0);
    sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &sinfo);
    EXPECT_EQ(sinfo.flag, 0);

    sym.finalise(&akeep, &fkeep);
}

// ---------------------------------------------------------------------------
// PGLib AC-OPF IPOPT captures replayed through the plugin.
// ---------------------------------------------------------------------------

namespace {

// Backward errors of x for A x = b (A symmetric, lower CSC, 0-based), as the
// replay harness gates them: normwise eta = ||r||inf / (||A||inf ||x||inf +
// ||b||inf) and componentwise omega = max_i |r_i| / ((|A||x|)_i + |b_i|).
// r is left holding b - A x.
struct BackwardError {
    double eta = 0.0;
    double omega = 0.0;
};

BackwardError backward_error(const smf::CscLower &A, const std::vector<double> &vals,
                             const std::vector<double> &b, const std::vector<double> &x,
                             std::vector<double> &r) {
    const std::size_t n = static_cast<std::size_t>(A.n);
    std::vector<double> ax(n, 0.0), aax(n, 0.0), rowsum(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        for (smf::Int k = A.col_ptr[j]; k < A.col_ptr[j + 1]; ++k) {
            const std::size_t i = static_cast<std::size_t>(A.row_idx[static_cast<std::size_t>(k)]);
            const double a = vals[static_cast<std::size_t>(k)];
            ax[i] += a * x[j];
            aax[i] += std::abs(a) * std::abs(x[j]);
            rowsum[i] += std::abs(a);
            if (i != j) {
                ax[j] += a * x[i];
                aax[j] += std::abs(a) * std::abs(x[i]);
                rowsum[j] += std::abs(a);
            }
        }
    }
    double anorm = 0.0, rnorm = 0.0, xnorm = 0.0, bnorm = 0.0;
    BackwardError e;
    r.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        r[i] = b[i] - ax[i];
        anorm = std::max(anorm, rowsum[i]);
        rnorm = std::max(rnorm, std::abs(r[i]));
        xnorm = std::max(xnorm, std::abs(x[i]));
        bnorm = std::max(bnorm, std::abs(b[i]));
        const double den = aax[i] + std::abs(b[i]);
        if (den > 0.0) e.omega = std::max(e.omega, std::abs(r[i]) / den);
        else if (r[i] != 0.0) e.omega = HUGE_VAL;
    }
    e.eta = rnorm / (anorm * xnorm + bnorm);
    return e;
}

struct PglibCapture {
    const char *name;
    // MA27's negative-pivot count. It is the same at every stored
    // factorization of these captures, with no zero pivots. Ruling R39: the
    // captures record no inertia, so it was computed once with
    //   bench_replay --solver ma27 --track ipopt --seq-steps all --print-steps
    // on the same fixtures and is kept here.
    int ma27_neg;
};

} // namespace

// The three largest PGLib tuning captures (benchmarks/manifests/ipopt_hard.json)
// replayed factorization by factorization through the plugin, the way IPOPT
// drives it: u = 1e-8, MA97 scaling as IPOPT requests it by default (below),
// every solve wrapped in up to 3 refinement steps.
// Every stored step must factor with MA27's inertia and solve to the replay
// harness's gate (eta <= 1e-10, omega <= 1e-8). Skipped when the fixtures
// (untracked, benchmarks/fixtures/ipopt_hard) are absent.
TEST(IpoptPluginRuntime, PglibReplayAccurate) {
    namespace fs = std::filesystem;
    const fs::path dir =
        fs::path(__FILE__).parent_path() / ".." / ".." / "benchmarks" / "fixtures" / "ipopt_hard";
    const PglibCapture captures[] = {
        {"pglib_opf_case500_goc__api", 9274},
        {"pglib_opf_case2869_pegase", 57173},
        {"pglib_opf_case4661_sdet", 79212},
    };
    PluginSymbols sym;
    ASSERT_TRUE(sym.load());
    int replayed = 0;
    for (const PglibCapture &cap : captures) {
        const fs::path mtx = dir / cap.name / (std::string(cap.name) + ".mtx");
        const fs::path vals_path = dir / cap.name / (std::string(cap.name) + ".mtx.vals");
        if (!fs::exists(mtx) || !fs::exists(vals_path)) {
            std::printf("[ NOTE     ] %s: fixture missing, skipped\n", cap.name);
            continue;
        }
        auto mm = smf::read_matrix_market(mtx.string());
        ASSERT_TRUE(mm.ok) << cap.name << ": " << mm.error_message;
        const smf::CscLower A = std::move(mm.matrix);
        const int n = static_cast<int>(A.n);
        const std::size_t nnz = A.values.size();
        std::ifstream in(vals_path, std::ios::binary | std::ios::ate);
        const std::size_t steps = static_cast<std::size_t>(in.tellg()) / (nnz * sizeof(double));
        ASSERT_GT(steps, 0u) << cap.name;
        in.seekg(0);

        // 1-based CSC (f_arrays = 1), as IPOPT passes it.
        std::vector<int> ptr(static_cast<std::size_t>(n) + 1), row(nnz);
        for (std::size_t j = 0; j <= static_cast<std::size_t>(n); ++j)
            ptr[j] = static_cast<int>(A.col_ptr[j]) + 1;
        for (std::size_t k = 0; k < nnz; ++k) row[k] = static_cast<int>(A.row_idx[k]) + 1;

        ma97_control_d ctrl{};
        sym.default_control(&ctrl);
        ctrl.f_arrays = 1;
        ctrl.u = 1e-8;
        ctrl.scaling = 0;
        void *akeep = nullptr;
        void *fkeep = nullptr;
        ma97_info_d info{};
        sym.analyse(1, n, ptr.data(), row.data(), nullptr, &akeep, &ctrl, &info, nullptr);
        ASSERT_EQ(info.flag, 0) << cap.name;

        std::vector<double> vals(nnz), scale(static_cast<std::size_t>(n), 1.0);
        const std::vector<double> b(static_cast<std::size_t>(n), 1.0);
        std::vector<double> x, r;
        int failing = 0, wrong_inertia = 0;
        for (std::size_t s = 0; s < steps; ++s) {
            in.read(reinterpret_cast<char *>(vals.data()),
                    static_cast<std::streamsize>(nnz * sizeof(double)));
            ASSERT_TRUE(static_cast<bool>(in)) << cap.name << " step " << s;
            // IPOPT's default MA97 scaling ("dynamic", switch od_hd_reuse):
            // none at first, then MC64 scaling computed once (scaling = 1,
            // returned in `scale`) and passed back for reuse (scaling = 0).
            ctrl.scaling = s == 1 ? 1 : 0;
            sym.factor(4, ptr.data(), row.data(), vals.data(), &akeep, &fkeep, &ctrl, &info,
                       s == 0 ? nullptr : scale.data());
            ctrl.scaling = 0;
            ASSERT_EQ(info.flag, 0) << cap.name << " step " << s;
            if (info.num_neg != cap.ma27_neg || info.matrix_rank != n) {
                ++wrong_inertia;
                ADD_FAILURE() << cap.name << " step " << s << ": num_neg " << info.num_neg << " (MA27 "
                              << cap.ma27_neg << "), rank " << info.matrix_rank << " of " << n;
            }
            x = b;
            sym.solve(0, 1, x.data(), n, &akeep, &fkeep, &ctrl, &info);
            ASSERT_EQ(info.flag, 0) << cap.name << " step " << s;
            BackwardError e = backward_error(A, vals, b, x, r);
            for (int it = 0; it < 3 && !(e.eta <= 1e-14 && e.omega <= 1e-10); ++it) {
                sym.solve(0, 1, r.data(), n, &akeep, &fkeep, &ctrl, &info);
                ASSERT_EQ(info.flag, 0) << cap.name << " step " << s;
                for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) x[i] += r[i];
                e = backward_error(A, vals, b, x, r);
            }
            if (!(e.eta <= 1e-10 && e.omega <= 1e-8)) {
                ++failing;
                ADD_FAILURE() << cap.name << " step " << s << ": eta " << e.eta << " omega " << e.omega;
            }
        }
        std::printf("[ PGLIB    ] %s: %zu steps, %d failing, %d with wrong inertia\n", cap.name, steps,
                    failing, wrong_inertia);
        sym.finalise(&akeep, &fkeep);
        ++replayed;
    }
    if (replayed == 0) GTEST_SKIP() << "no PGLib capture under " << dir.string();
}

// --- Per-session plugin state (several MA97 sessions in one process) ---
//
// The plugin's per-factorization trace (SMF_PLUGIN_STATS=2) marks a
// factorization corr=1 when the previous call on its session was also a
// factorization (an IPOPT inertia correction). That state belongs to the
// session: with two sessions in one process (concurrent IPOPT instances, or
// IPOPT's restoration phase next to the main solver) one session's factor must
// not make the other's next factor look like a correction. The process totals
// printed at unload must count every call of every session.

namespace {

#ifndef _WIN32
#ifdef SMF_MA97_PLUGIN_PATH
#define SMF_PLUGIN_PATH_FOR_NOLOAD SMF_MA97_PLUGIN_PATH
#else
#define SMF_PLUGIN_PATH_FOR_NOLOAD "./libsmf_ma97.so"
#endif
#endif

// Loads the plugin with SMF_PLUGIN_STATS=2 and stderr redirected to a file;
// finish() unloads it (which prints the totals) and returns everything the
// plugin wrote to stderr. The plugin reads SMF_PLUGIN_STATS when it is loaded
// and prints its totals when it is unloaded, so this must be the only load of
// the plugin in the process, and unloading must really unload it: where it
// does not (unloaded() false, e.g. a dlclose no-op on glibc), the tests skip.
class TracedPlugin {
public:
    explicit TracedPlugin(const std::string &tag) {
#ifdef _WIN32
        const unsigned long pid = GetCurrentProcessId();
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        path_ = std::filesystem::temp_directory_path() /
                ("smf_plugin_sessions_" + tag + "_" + std::to_string(pid) + ".log");
        if (const char *v = std::getenv("SMF_PLUGIN_STATS")) {
            had_env_ = true;
            old_env_ = v;
        }
        set_env("SMF_PLUGIN_UNLOAD", "1");
        set_env("SMF_PLUGIN_STATS", "2");
        std::fflush(stderr);
        saved_ = smf_dup(smf_fileno(stderr));
        if (saved_ >= 0) {
            if (FILE *f = std::fopen(path_.string().c_str(), "wb")) {
                redirected = smf_dup2(smf_fileno(f), smf_fileno(stderr)) >= 0;
                std::fclose(f);
            }
        }
        sym = std::make_unique<PluginSymbols>();
        loaded = sym->load();
    }
    // Unloads the plugin and returns what it wrote to stderr; sets unloaded.
    std::string finish() {
        sym.reset(); // unload: the plugin prints its totals
#ifndef _WIN32
        if (void *still = dlopen(SMF_PLUGIN_PATH_FOR_NOLOAD, RTLD_NOW | RTLD_NOLOAD)) {
            dlclose(still);
            unloaded = false;
        }
#endif
        restore();
        std::string text;
        {
            std::ifstream in(path_, std::ios::binary);
            text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        remove_log();
        return text;
    }
    ~TracedPlugin() {
        sym.reset();
        restore();
        remove_log();
    }
    TracedPlugin(const TracedPlugin &) = delete;
    TracedPlugin &operator=(const TracedPlugin &) = delete;

    std::unique_ptr<PluginSymbols> sym;
    bool loaded = false;
    bool redirected = false;
    bool unloaded = true;

private:
#ifdef _WIN32
    static int smf_dup(int fd) { return _dup(fd); }
    static int smf_dup2(int a, int b) { return _dup2(a, b); }
    static int smf_close(int fd) { return _close(fd); }
    static int smf_fileno(FILE *f) { return _fileno(f); }
#else
    static int smf_dup(int fd) { return dup(fd); }
    static int smf_dup2(int a, int b) { return dup2(a, b); }
    static int smf_close(int fd) { return close(fd); }
    static int smf_fileno(FILE *f) { return fileno(f); }
#endif
    void restore() {
        if (saved_ >= 0) {
            std::fflush(stderr);
            smf_dup2(saved_, smf_fileno(stderr));
            smf_close(saved_);
            saved_ = -1;
        }
        set_env("SMF_PLUGIN_STATS", had_env_ ? old_env_.c_str() : "");
    }
    void remove_log() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    std::filesystem::path path_;
    int saved_ = -1;
    bool had_env_ = false;
    std::string old_env_;
};

struct TraceFactor {
    long id;
    int corr;
    int neg;
};

std::vector<TraceFactor> trace_factors(const std::string &text) {
    static const std::regex line(R"(\[smf_ma97\] factor (\d+): corr=([01]) .*? neg=(-?\d+) )");
    std::vector<TraceFactor> out;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), line); it != std::sregex_iterator(); ++it)
        out.push_back({std::stol((*it)[1].str()), std::stoi((*it)[2].str()), std::stoi((*it)[3].str())});
    return out;
}

// A total from the unload summary ("factors=7", "sessions=2", ...), -1 if absent.
long trace_total(const std::string &text, const char *key) {
    const std::regex re(std::string(R"(\[smf_ma97\] (threads|ipm:)[^\n]*? )") + key + R"(=(\d+))");
    std::smatch m;
    return std::regex_search(text, m, re) ? std::stol(m[2].str()) : -1;
}

// One 3x3 MA97 session (0-based arrays): the lower triangle of
// [[4,1,.5],[1,-3,1],[.5,1,d]], one negative eigenvalue for d = 5, two for d = -5.
struct Session3 {
    PluginSymbols *sym;
    ma97_control_d ctrl{};
    void *akeep = nullptr;
    void *fkeep = nullptr;
    static constexpr int n = 3;
    static constexpr int ptr[4] = {0, 3, 5, 6};
    static constexpr int row[6] = {0, 1, 2, 1, 2, 2};

    explicit Session3(PluginSymbols *s) : sym(s) {
        sym->default_control(&ctrl);
        ctrl.f_arrays = 0;
    }
    ~Session3() { finalise(); }
    Session3(const Session3 &) = delete;
    Session3 &operator=(const Session3 &) = delete;
    int analyse() {
        ma97_info_d info{};
        sym->analyse(1, n, ptr, row, nullptr, &akeep, &ctrl, &info, nullptr);
        return info.flag;
    }
    ma97_info_d factor(double d) {
        const double v[6] = {4.0, 1.0, 0.5, -3.0, 1.0, d};
        ma97_info_d info{};
        sym->factor(4, ptr, row, v, &akeep, &fkeep, &ctrl, &info, nullptr);
        return info;
    }
    // Solves for x = [1,1,1]; returns the max error of the computed x.
    double solve(double d) {
        double b[3] = {5.5, -1.0, 1.5 + d};
        ma97_info_d info{};
        sym->solve(0, 1, b, 3, &akeep, &fkeep, &ctrl, &info);
        if (info.flag != 0) return 1e300;
        return std::max({std::abs(b[0] - 1.0), std::abs(b[1] - 1.0), std::abs(b[2] - 1.0)});
    }
    void finalise() {
        if (akeep || fkeep) sym->finalise(&akeep, &fkeep);
    }
};

} // namespace

TEST(Ma97PluginSessions, InterleavedSessionsKeepOwnState) {
    TracedPlugin tp("interleaved");
    ASSERT_TRUE(tp.loaded);
    ASSERT_TRUE(tp.redirected);
    const double dA = 5.0, dB = -5.0; // A: one negative eigenvalue, B: two
    Session3 A(tp.sym.get()), B(tp.sym.get());
    ASSERT_EQ(A.analyse(), 0);
    EXPECT_EQ(A.factor(dA).num_neg, 1); // factor 1: A, corr 0
    ASSERT_EQ(B.analyse(), 0);
    EXPECT_EQ(B.factor(dB).num_neg, 2); // factor 2: B, corr 0 (the factor before was A's)
    EXPECT_LT(A.solve(dA), 1e-12);
    EXPECT_LT(B.solve(dB), 1e-12);
    EXPECT_EQ(A.factor(dA).num_neg, 1); // factor 3: A, corr 0
    EXPECT_EQ(B.factor(dB).num_neg, 2); // factor 4: B, corr 0 (the factor before was A's)
    EXPECT_LT(A.solve(dA), 1e-12);
    EXPECT_LT(B.solve(dB), 1e-12);
    EXPECT_EQ(A.factor(dA).num_neg, 1); // factor 5: A, corr 0
    EXPECT_EQ(B.factor(dB).num_neg, 2); // factor 6: B, corr 0
    EXPECT_EQ(A.factor(dA).num_neg, 1); // factor 7: A, corr 1 (A refactored; B's factor in between)
    EXPECT_LT(A.solve(dA), 1e-12);
    EXPECT_LT(B.solve(dB), 1e-12);
    A.finalise();
    B.finalise();
    const std::string text = tp.finish();
    if (!tp.unloaded) GTEST_SKIP() << "the plugin stays loaded after dlclose: no unload totals";

    const std::vector<TraceFactor> f = trace_factors(text);
    ASSERT_EQ(f.size(), 7u) << text;
    const int want_corr[7] = {0, 0, 0, 0, 0, 0, 1};
    const int want_neg[7] = {1, 2, 1, 2, 1, 2, 1};
    for (size_t i = 0; i < f.size(); ++i) {
        const char session = want_neg[i] == 1 ? 'A' : 'B';
        EXPECT_EQ(f[i].id, static_cast<long>(i + 1)) << text;
        EXPECT_EQ(f[i].corr, want_corr[i]) << "factor " << i + 1 << " (session " << session << ")\n" << text;
        EXPECT_EQ(f[i].neg, want_neg[i]) << text;
    }
    EXPECT_EQ(trace_total(text, "factors"), 7) << text;
    EXPECT_EQ(trace_total(text, "solves"), 6) << text;
    EXPECT_EQ(trace_total(text, "rhs"), 6) << text;
    EXPECT_EQ(trace_total(text, "sessions"), 2) << text;
}

TEST(Ma97PluginSessions, ConcurrentSessionsOnTwoThreads) {
    TracedPlugin tp("threads");
    ASSERT_TRUE(tp.loaded);
    ASSERT_TRUE(tp.redirected);
    constexpr int kIters = 200;
    int bad[2] = {0, 0};
    auto worker = [&](int t) {
        const double d0 = t == 0 ? 5.0 : -5.0;
        const int neg = t == 0 ? 1 : 2;
        Session3 s(tp.sym.get());
        if (s.analyse() != 0) {
            bad[t] = kIters;
            return;
        }
        for (int it = 0; it < kIters; ++it) {
            const double d = d0 * (1.0 + 1e-3 * it);
            const ma97_info_d info = s.factor(d);
            if (info.flag != 0 || info.num_neg != neg || !(s.solve(d) < 1e-11)) ++bad[t];
        }
        s.finalise();
    };
    std::thread t0(worker, 0), t1(worker, 1);
    t0.join();
    t1.join();
    const std::string text = tp.finish();
    EXPECT_EQ(bad[0], 0);
    EXPECT_EQ(bad[1], 0);
    if (!tp.unloaded) GTEST_SKIP() << "the plugin stays loaded after dlclose: no unload totals";

    // Every factor follows a solve on its own session, so none is a
    // correction, whatever the other thread did in between; every factor has
    // its own trace id and the totals count both sessions' calls.
    const std::vector<TraceFactor> f = trace_factors(text);
    ASSERT_EQ(f.size(), static_cast<size_t>(2 * kIters));
    int corr = 0;
    std::vector<long> ids;
    for (const TraceFactor &x : f) {
        corr += x.corr;
        ids.push_back(x.id);
    }
    EXPECT_EQ(corr, 0) << "factors marked as inertia corrections because of the other session's calls";
    std::sort(ids.begin(), ids.end());
    for (size_t i = 0; i < ids.size(); ++i) EXPECT_EQ(ids[i], static_cast<long>(i + 1));
    EXPECT_EQ(trace_total(text, "factors"), 2 * kIters);
    EXPECT_EQ(trace_total(text, "solves"), 2 * kIters);
    EXPECT_EQ(trace_total(text, "rhs"), 2 * kIters);
    EXPECT_EQ(trace_total(text, "sessions"), 2);
}
