/**
 * @file test_c_api.cpp
 * @brief GoogleTest suite exercising the smf C ABI (smf_c.h / smf_c.cpp).
 *
 * Compiled only when SMF_BUILD_C_API=1 (gated in CMakeLists.txt).
 */

#include "smf/smf_c.h"

#include "kkt_test_matrices.hpp"
#include "optional_libraries.hpp"
#include "smf/control.hpp"
#include "smf/determinism.hpp"
#include "smf/info.hpp"
#include "smf/refinement.hpp"
#include "smf/solver.hpp"
#include "smf/workspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <string>
#include <vector>

/* =========================================================================
 * Helpers — small test matrices in CSC lower-triangle format (0-based)
 * ========================================================================= */

/**
 * 5×5 tridiagonal SPD matrix  (diag=4, sub-diag=-1).
 *
 * Full symmetric:
 *   [ 4 -1  0  0  0 ]
 *   [-1  4 -1  0  0 ]
 *   [ 0 -1  4 -1  0 ]
 *   [ 0  0 -1  4 -1 ]
 *   [ 0  0  0 -1  4 ]
 *
 * Lower triangle stored column-by-column:
 *   col 0: (0,0)=4, (1,0)=-1
 *   col 1: (1,1)=4, (2,1)=-1
 *   col 2: (2,2)=4, (3,2)=-1
 *   col 3: (3,3)=4, (4,3)=-1
 *   col 4: (4,4)=4
 */
static const int    tridiag5_col_ptr[] = {0, 2, 4, 6, 8, 9};
static const int    tridiag5_row_idx[] = {0,1, 1,2, 2,3, 3,4, 4};
static const double tridiag5_values[]  = {4.,-1., 4.,-1., 4.,-1., 4.,-1., 4.};

static smf_csc_t make_tridiag5() {
    smf_csc_t m;
    m.n       = 5;
    m.col_ptr = tridiag5_col_ptr;
    m.row_idx = tridiag5_row_idx;
    m.values  = tridiag5_values;
    return m;
}

/**
 * Matrix–vector multiply (full symmetric tridiag5):  y = A * x
 */
static void matvec_tridiag5(const double* x, double* y) {
    y[0] =  4.*x[0] - 1.*x[1];
    y[1] = -1.*x[0] + 4.*x[1] - 1.*x[2];
    y[2] =           -1.*x[1] + 4.*x[2] - 1.*x[3];
    y[3] =                      -1.*x[2] + 4.*x[3] - 1.*x[4];
    y[4] =                                 -1.*x[3] + 4.*x[4];
}

/**
 * 3×3 indefinite diagonal matrix: diag = [1, -1, 1].
 * Inertia: pos=2, neg=1, zero=0.
 *
 * Lower CSC:
 *   col 0: (0,0)= 1
 *   col 1: (1,1)=-1
 *   col 2: (2,2)= 1
 */
static const int    indef3_col_ptr[] = {0, 1, 2, 3};
static const int    indef3_row_idx[] = {0, 1, 2};
static const double indef3_values[]  = {1., -1., 1.};

static smf_csc_t make_indef3() {
    smf_csc_t m;
    m.n       = 3;
    m.col_ptr = indef3_col_ptr;
    m.row_idx = indef3_row_idx;
    m.values  = indef3_values;
    return m;
}

/* =========================================================================
 * Test 1 — smf_analyse returns SMF_OK and non-null handle
 * ========================================================================= */

TEST(CApiTest, CApiAnalyse) {
    smf_csc_t csc = make_tridiag5();
    smf_analysis_t h = nullptr;

    int rc = smf_analyse(&csc, &h);
    EXPECT_EQ(rc, SMF_OK);
    EXPECT_NE(h, nullptr);

    smf_free_analysis(&h);
    EXPECT_EQ(h, nullptr);
}

/* smf_analyse_threads: argument checks, and a grid Laplacian (positive
 * definite, and shifted to an indefinite matrix) solved on 1, 4 and the
 * automatic number of threads, from an analysis for its own matrix type and
 * for the other one. One thread and SMF_INDEF is smf_analyse. */
TEST(CApiTest, AnalyseThreads) {
    const int m = 90, n = m * m;
    std::vector<int> col_ptr{0}, row_idx;
    std::vector<double> values[2];
    for (int j = 0; j < n; ++j) {
        row_idx.push_back(j);
        values[SMF_POSDEF].push_back(4.0);
        values[SMF_INDEF].push_back(4.0 - 1.37);
        for (int i : {j + 1, j + m}) {
            if (i >= n || (i == j + 1 && i % m == 0)) continue;
            row_idx.push_back(i);
            for (auto& v : values) v.push_back(-1.0);
        }
        col_ptr.push_back(static_cast<int>(row_idx.size()));
    }
    const auto solve = [&](smf_analysis_t a, int mtype) {
        std::vector<double> x(static_cast<std::size_t>(n), 1.0);
        smf_factor_t f = nullptr;
        EXPECT_EQ(smf_factor(a, values[mtype].data(), mtype, &f), SMF_OK);
        EXPECT_EQ(smf_solve(a, f, 1, x.data(), SMF_SOLVE_FULL), SMF_OK);
        smf_free_factor(&f);
        return x;
    };
    for (int mtype : {SMF_POSDEF, SMF_INDEF}) {
        const smf_csc_t csc{n, col_ptr.data(), row_idx.data(), values[mtype].data()};
        smf_analysis_t a = nullptr;
        ASSERT_EQ(smf_analyse(&csc, &a), SMF_OK);
        const std::vector<double> reference = solve(a, mtype);
        smf_free_analysis(&a);
        for (int analysed_as : {SMF_POSDEF, SMF_INDEF}) {
            for (int threads : {1, 4, 0}) {
                ASSERT_EQ(smf_analyse_threads(&csc, analysed_as, threads, &a), SMF_OK);
                const std::vector<double> x = solve(a, mtype);
                smf_free_analysis(&a);
                if (analysed_as == SMF_INDEF && threads == 1) {
                    EXPECT_EQ(x, reference);
                }
                /* the residual b - A x against the gate of the solve's own check */
                std::vector<double> r(static_cast<std::size_t>(n), 1.0);
                for (int j = 0; j < n; ++j) {
                    for (int k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
                        const int i = row_idx[k];
                        r[i] -= values[mtype][k] * x[j];
                        if (i != j) r[j] -= values[mtype][k] * x[i];
                    }
                }
                double error = 0.0, size = 0.0;
                for (int i = 0; i < n; ++i) {
                    ASSERT_TRUE(std::isfinite(r[i]) && std::isfinite(x[i])) << "entry " << i;
                    error = std::max(error, std::abs(r[i]));
                    size  = std::max(size, std::abs(x[i]));
                }
                EXPECT_LE(error, 1e-10 * (8.0 * size + 1.0));
            }
        }
        EXPECT_EQ(smf_analyse_threads(&csc, mtype, -1, &a), SMF_ERR_INVALID_ARG);
        EXPECT_EQ(smf_analyse_threads(&csc, 7, 1, &a), SMF_ERR_INVALID_ARG);
        EXPECT_EQ(smf_analyse_threads(&csc, mtype, 1, nullptr), SMF_ERR_INVALID_ARG);
        EXPECT_EQ(smf_analyse_threads(nullptr, mtype, 1, &a), SMF_ERR_INVALID_ARG);
    }
}

/* =========================================================================
 * Test 2 — smf_factor returns SMF_OK for SPD matrix
 * ========================================================================= */

TEST(CApiTest, CApiFactor) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;

    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    ASSERT_NE(ah, nullptr);

    smf_factor_t fh = nullptr;
    int rc = smf_factor(ah, tridiag5_values, SMF_POSDEF, &fh);
    EXPECT_EQ(rc, SMF_OK);
    EXPECT_NE(fh, nullptr);

    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* =========================================================================
 * Test 3 — full pipeline: analyse + factor + solve; check residual < 1e-12
 * ========================================================================= */

TEST(CApiTest, CApiSolve) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;
    smf_factor_t   fh  = nullptr;

    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    ASSERT_EQ(smf_factor(ah, tridiag5_values, SMF_POSDEF, &fh), SMF_OK);

    /* RHS: b = [1, 2, 3, 4, 5] */
    const int n = 5;
    double rhs[5] = {1., 2., 3., 4., 5.};
    const double b_orig[5] = {1., 2., 3., 4., 5.};

    int rc = smf_solve(ah, fh, 1, rhs, SMF_SOLVE_FULL);
    EXPECT_EQ(rc, SMF_OK);

    /* Residual: r = A*x - b_orig */
    double Ax[5];
    matvec_tridiag5(rhs, Ax);

    double resid = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = Ax[i] - b_orig[i];
        resid += d * d;
    }
    resid = std::sqrt(resid);

    EXPECT_LT(resid, 1e-12) << "Residual " << resid << " too large";

    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* =========================================================================
 * Test 4 — inertia for 3×3 indefinite diagonal matrix
 * ========================================================================= */

TEST(CApiTest, CApiInertia) {
    smf_csc_t      csc = make_indef3();
    smf_analysis_t ah  = nullptr;
    smf_factor_t   fh  = nullptr;

    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    ASSERT_EQ(smf_factor(ah, indef3_values, SMF_INDEF, &fh), SMF_OK);

    smf_inertia_t iner = {0, 0, 0};
    int rc = smf_inertia(fh, &iner);
    EXPECT_EQ(rc, SMF_OK);

    EXPECT_EQ(iner.pos,  2) << "Expected 2 positive eigenvalues";
    EXPECT_EQ(iner.neg,  1) << "Expected 1 negative eigenvalue";
    EXPECT_EQ(iner.zero, 0) << "Expected 0 zero eigenvalues";

    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* =========================================================================
 * Test 5 — free with null must not crash
 * ========================================================================= */

TEST(CApiTest, CApiFreeNull) {
    /* Passing nullptr directly */
    EXPECT_NO_FATAL_FAILURE(smf_free_analysis(nullptr));
    EXPECT_NO_FATAL_FAILURE(smf_free_factor(nullptr));

    /* Passing pointer-to-null */
    smf_analysis_t ah = nullptr;
    smf_factor_t   fh = nullptr;
    EXPECT_NO_FATAL_FAILURE(smf_free_analysis(&ah));
    EXPECT_NO_FATAL_FAILURE(smf_free_factor(&fh));
}

/* =========================================================================
 * Test 6 — null input pointers must return SMF_ERR_INVALID_ARG
 * ========================================================================= */

TEST(CApiTest, CApiNullInputs) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t h   = nullptr;

    /* Null csc */
    int rc = smf_analyse(nullptr, &h);
    EXPECT_EQ(rc, SMF_ERR_INVALID_ARG);
    EXPECT_EQ(h, nullptr);

    /* Null out-pointer */
    rc = smf_analyse(&csc, nullptr);
    EXPECT_EQ(rc, SMF_ERR_INVALID_ARG);
}

/* =========================================================================
 * Test 7 — smf_factor factors the values it is given, not the analysed ones
 *
 * Regression: smf_factor copied `values` into a local matrix and then called
 * the Solver::factor overload without it, so it factored the values that
 * were passed to smf_analyse.
 * ========================================================================= */

TEST(CApiTest, CApiFactorUsesNewValuesDiagonal) {
    static const int    col_ptr[] = {0, 1, 2};
    static const int    row_idx[] = {0, 1};
    static const double analysed[] = {1., -1.};
    static const double updated[]  = {2., -3.};

    smf_csc_t csc;
    csc.n       = 2;
    csc.col_ptr = col_ptr;
    csc.row_idx = row_idx;
    csc.values  = analysed;

    smf_analysis_t ah = nullptr;
    smf_factor_t   fh = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    ASSERT_EQ(smf_factor(ah, updated, SMF_INDEF, &fh), SMF_OK);

    double x[2] = {2., -3.};
    ASSERT_EQ(smf_solve(ah, fh, 1, x, SMF_SOLVE_FULL), SMF_OK);
    EXPECT_NEAR(x[0], 1., 1e-12);
    EXPECT_NEAR(x[1], 1., 1e-12);

    smf_inertia_t iner = {-1, -1, -1};
    ASSERT_EQ(smf_inertia(fh, &iner), SMF_OK);
    EXPECT_EQ(iner.pos,  1);
    EXPECT_EQ(iner.neg,  1);
    EXPECT_EQ(iner.zero, 0);

    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* Full symmetric y = A x for a 3x3 lower-CSC matrix with pattern
 * (0,0) (1,0) | (1,1) (2,1) | (2,2). */
static void matvec_tri3(const double* v, const double* x, double* y) {
    y[0] = v[0] * x[0] + v[1] * x[1];
    y[1] = v[1] * x[0] + v[2] * x[1] + v[3] * x[2];
    y[2] =               v[3] * x[1] + v[4] * x[2];
}

/*
 * Off-diagonal pattern: analyse an SPD tridiagonal matrix, then factor values
 * that change the off-diagonals' magnitude and the diagonal's sign pattern
 * (inertia 1+, 2-), then refactor the same analysis with a second set.
 * A copy that missed any entry (diagonal or off-diagonal) gives a wrong
 * solution or inertia.
 */
TEST(CApiTest, CApiFactorUsesNewValuesOffDiagonal) {
    static const int    col_ptr[] = {0, 2, 4, 5};
    static const int    row_idx[] = {0, 1, 1, 2, 2};
    static const double analysed[] = {4., 1., 4., 1., 4.};   // SPD, inertia 3+
    // [[1 2 0] [2 -1 3] [0 3 -2]]: leading minors 1, -5, 1 -> inertia 1+, 2-
    static const double updated1[] = {1., 2., -1., 3., -2.};
    // [[-5 0.5 0] [0.5 7 -4] [0 -4 6]]: leading minors -5, -35.25, -131.5
    // -> inertia 2+, 1-
    static const double updated2[] = {-5., 0.5, 7., -4., 6.};

    smf_csc_t csc;
    csc.n       = 3;
    csc.col_ptr = col_ptr;
    csc.row_idx = row_idx;
    csc.values  = analysed;

    smf_analysis_t ah = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);

    struct Case { const double* v; int pos; int neg; };
    const Case cases[] = {{updated1, 1, 2}, {updated2, 2, 1}, {analysed, 3, 0}};
    for (const Case& c : cases) {
        smf_factor_t fh = nullptr;
        ASSERT_EQ(smf_factor(ah, c.v, SMF_INDEF, &fh), SMF_OK);

        const double x_true[3] = {1., 2., 3.};
        double x[3];
        matvec_tri3(c.v, x_true, x);
        ASSERT_EQ(smf_solve(ah, fh, 1, x, SMF_SOLVE_FULL), SMF_OK);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(x[i], x_true[i], 1e-12) << "entry " << i << " for values[0]=" << c.v[0];

        smf_inertia_t iner = {-1, -1, -1};
        ASSERT_EQ(smf_inertia(fh, &iner), SMF_OK);
        EXPECT_EQ(iner.pos,  c.pos) << "values[0]=" << c.v[0];
        EXPECT_EQ(iner.neg,  c.neg) << "values[0]=" << c.v[0];
        EXPECT_EQ(iner.zero, 0);
        smf_free_factor(&fh);
    }

    smf_free_analysis(&ah);
}

/* Positive-definite path: analyse tridiag5, factor different SPD values. */
TEST(CApiTest, CApiFactorUsesNewValuesPosdef) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;
    smf_factor_t   fh  = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);

    // diag 10, sub-diagonal 3: still SPD, different from the analysed 4 / -1.
    const double updated[] = {10., 3., 10., 3., 10., 3., 10., 3., 10.};
    ASSERT_EQ(smf_factor(ah, updated, SMF_POSDEF, &fh), SMF_OK);

    const double x_true[5] = {1., -2., 3., -4., 5.};
    double x[5];
    for (int i = 0; i < 5; ++i) {
        x[i] = 10. * x_true[i];
        if (i > 0) x[i] += 3. * x_true[i - 1];
        if (i < 4) x[i] += 3. * x_true[i + 1];
    }
    ASSERT_EQ(smf_solve(ah, fh, 1, x, SMF_SOLVE_FULL), SMF_OK);
    for (int i = 0; i < 5; ++i)
        EXPECT_NEAR(x[i], x_true[i], 1e-12) << "entry " << i;

    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* Factoring indefinite values as SMF_POSDEF reports SMF_ERR_SINGULAR. */
TEST(CApiTest, CApiFactorPosdefOnIndefiniteValues) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;
    smf_factor_t   fh  = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);

    const double indefinite[] = {4., -1., -4., -1., 4., -1., 4., -1., 4.};
    EXPECT_EQ(smf_factor(ah, indefinite, SMF_POSDEF, &fh), SMF_ERR_SINGULAR);
    EXPECT_EQ(fh, nullptr);

    smf_free_analysis(&ah);
}

/*
 * A pattern that analyse cleans: a duplicate (1,0), an out-of-range row and
 * an upper-triangle entry. smf_factor takes values in the caller's entry
 * order: duplicates are summed, the dropped entries' values are ignored.
 */
TEST(CApiTest, CApiFactorUsesNewValuesUncleanPattern) {
    static const int col_ptr[] = {0, 4, 7, 8};
    //                            col 0: (0,0) (1,0) (1,0) (3,0)=out of range
    //                            col 1: (0,1)=upper (1,1) (2,1)   col 2: (2,2)
    static const int row_idx[] = {0, 1, 1, 3, 0, 1, 2, 2};
    static const double analysed[] = {4., .5, .5, 99., 77., 4., 1., 4.};
    // [[1 2 0] [2 -1 3] [0 3 -2]] -> inertia 1+, 2-
    static const double indef[] = {1., 1.5, .5, 1e6, 1e6, -1., 3., -2.};
    // [[10 3 0] [3 10 3] [0 3 10]] -> SPD
    static const double spd[] = {10., 2., 1., 1e6, 1e6, 10., 3., 10.};

    smf_csc_t csc;
    csc.n       = 3;
    csc.col_ptr = col_ptr;
    csc.row_idx = row_idx;
    csc.values  = analysed;

    smf_analysis_t ah = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);

    struct Case { const double* v; int mtype; double a[5]; int pos; int neg; };
    const Case cases[] = {
        {indef, SMF_INDEF,  {1., 2., -1., 3., -2.}, 1, 2},
        {spd,   SMF_POSDEF, {10., 3., 10., 3., 10.}, 3, 0},
        {spd,   SMF_INDEF,  {10., 3., 10., 3., 10.}, 3, 0},
    };
    for (const Case& c : cases) {
        smf_factor_t fh = nullptr;
        ASSERT_EQ(smf_factor(ah, c.v, c.mtype, &fh), SMF_OK);

        const double x_true[3] = {1., 2., 3.};
        double x[3];
        matvec_tri3(c.a, x_true, x);
        ASSERT_EQ(smf_solve(ah, fh, 1, x, SMF_SOLVE_FULL), SMF_OK);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(x[i], x_true[i], 1e-12) << "entry " << i << " mtype " << c.mtype;

        if (c.mtype == SMF_INDEF) {
            smf_inertia_t iner = {-1, -1, -1};
            ASSERT_EQ(smf_inertia(fh, &iner), SMF_OK);
            EXPECT_EQ(iner.pos, c.pos);
            EXPECT_EQ(iner.neg, c.neg);
        }
        smf_free_factor(&fh);
    }
    smf_free_analysis(&ah);
}

/* Non-finite values are an invalid argument, not a singular matrix. */
TEST(CApiTest, CApiFactorNonFiniteValues) {
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);

    double bad[9];
    for (int i = 0; i < 9; ++i) bad[i] = tridiag5_values[i];
    bad[2] = std::nan("");
    for (int mtype : {SMF_POSDEF, SMF_INDEF}) {
        smf_factor_t fh = nullptr;
        EXPECT_EQ(smf_factor(ah, bad, mtype, &fh), SMF_ERR_INVALID_ARG) << "mtype " << mtype;
        EXPECT_EQ(fh, nullptr);
    }
    smf_free_analysis(&ah);
}

/* =========================================================================
 * Fast mode: smf_set_pivoting (SMF_PIVOTING_STATIC)
 * ========================================================================= */

TEST(CApiFastMode, SetPivotingArguments) {
    EXPECT_EQ(smf_set_pivoting(nullptr, SMF_PIVOTING_STATIC), SMF_ERR_INVALID_ARG);
    smf_csc_t      csc = make_tridiag5();
    smf_analysis_t ah  = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    EXPECT_EQ(smf_set_pivoting(ah, 2), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_set_pivoting(ah, -1), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_set_pivoting(ah, SMF_PIVOTING_STATIC), SMF_OK);
    EXPECT_EQ(smf_set_pivoting(ah, SMF_PIVOTING_THRESHOLD), SMF_OK);
    /* SPD factors ignore the policy. */
    EXPECT_EQ(smf_set_pivoting(ah, SMF_PIVOTING_STATIC), SMF_OK);
    smf_factor_t fh = nullptr;
    ASSERT_EQ(smf_factor(ah, tridiag5_values, SMF_POSDEF, &fh), SMF_OK);
    double rhs[5] = {3, 2, 2, 2, 3};  /* A * ones */
    ASSERT_EQ(smf_solve(ah, fh, 1, rhs, SMF_SOLVE_FULL), SMF_OK);
    for (double v : rhs) EXPECT_NEAR(v, 1.0, 1e-13);
    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* SMF_PIVOTING_STATIC: the factor is the C++ Pivoting::Static factor of the
 * same values, and a full solve is that factor's solve refined by
 * smf::refine() (default Control) against the factored values, bitwise. A
 * forward solve is not refined. SMF_PIVOTING_THRESHOLD (the default) is the
 * plain threshold factor and solve. */
TEST(CApiFastMode, StaticFactorIsRefinedOnFullSolve) {
    /* Badly scaled KKT: unscaled static pivoting perturbs pivots here, so the
     * unrefined solve misses the gate and refinement has work to do. */
    const smf::CscLower A = smf::cascade_kkt(40, 600, 4.1, 3.0);
    const int n = static_cast<int>(A.n);
    std::vector<int> cp(A.col_ptr.begin(), A.col_ptr.end());
    std::vector<int> ri(A.row_idx.begin(), A.row_idx.end());
    smf_csc_t csc;
    csc.n = n;
    csc.col_ptr = cp.data();
    csc.row_idx = ri.data();
    csc.values = A.values.data();
    std::vector<double> b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) b[static_cast<std::size_t>(i)] = 1.0 + 0.01 * (i % 97);

    /* C++ reference with the C API's Control. */
    smf::Control c;
    c.matrix_type = smf::MatrixType::RealSymmetricIndefinite;
    smf::Solver s;
    smf::Info ia;
    auto ak = s.analyse(A, c, ia);
    ASSERT_NE(ak.get(), nullptr);

    for (const int mode : {SMF_PIVOTING_STATIC, SMF_PIVOTING_THRESHOLD}) {
        smf::Control fc = c;
        fc.pivoting = mode == SMF_PIVOTING_STATIC ? smf::Pivoting::Static : smf::Pivoting::Threshold;
        smf::NumericWorkspace nws;
        smf::FactorKeep fk;
        smf::Info fi;
        ASSERT_EQ(s.factor(*ak, std::span<const double>(A.values), fc, fi, fk, nws),
                  smf::FactorStatus::Success);
        EXPECT_EQ(fk.static_path, mode == SMF_PIVOTING_STATIC);
        std::vector<double> x_plain = b;
        smf::Info si;
        ASSERT_EQ(s.solve(fk, smf::Control{}, si, x_plain.data(), n, 1), 0);
        std::vector<double> x_ref = x_plain;
        int steps = 0;
        if (mode == SMF_PIVOTING_STATIC) {
            smf::SolveWorkspace ws;
            const smf::RefinementResult rr = smf::refine(A, fk, smf::Control{}, b, x_ref, 1, ws);
            steps = rr.iterations;
            std::printf("[CApiFastMode] static: %d perturbed, refine omega %.3g -> %.3g in %d steps\n",
                        fi.static_pivots, rr.omega_start, rr.omega, rr.iterations);
            EXPECT_GE(rr.iterations, 1) << "the test needs a factor that refinement improves";
        }

        smf_analysis_t ah = nullptr;
        ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
        ASSERT_EQ(smf_set_pivoting(ah, mode), SMF_OK);
        smf_factor_t fh = nullptr;
        ASSERT_EQ(smf_factor(ah, A.values.data(), SMF_INDEF, &fh), SMF_OK);
        smf_inertia_t in;
        ASSERT_EQ(smf_inertia(fh, &in), SMF_OK);
        EXPECT_EQ(in.pos, fi.num_positive);
        EXPECT_EQ(in.neg, fi.num_negative);
        EXPECT_EQ(in.zero, fi.num_zero);
        std::vector<double> x = b;
        ASSERT_EQ(smf_solve(ah, fh, 1, x.data(), SMF_SOLVE_FULL), SMF_OK);
        EXPECT_EQ(x, x_ref) << "mode " << mode;
        if (mode == SMF_PIVOTING_STATIC && steps > 0) EXPECT_NE(x, x_plain) << "refined";
        /* A forward solve is never refined. */
        std::vector<double> xf = b, xf_ref = b;
        ASSERT_EQ(smf_solve(ah, fh, 1, xf.data(), SMF_SOLVE_FORWARD), SMF_OK);
        ASSERT_EQ(s.solve(fk, smf::Control{}, si, xf_ref.data(), n, 1, smf::SolveJob::Forward), 0);
        EXPECT_EQ(xf, xf_ref) << "mode " << mode;
        smf_free_factor(&fh);
        smf_free_analysis(&ah);
    }
}

/* The accuracy check of full solves (smf_set_solve_check, on by default): a
 * badly scaled KKT system (entries and right-hand sides from 1e-8 to 1e8)
 * whose threshold factor solves it to a small normwise error but misses
 * componentwise 1e-8. With the
 * check the solve is refined to the gate, in every column; without it the
 * plain solve comes back. */
TEST(CApiTest, FullSolveIsCheckedAndRefinedOnAMiss) {
    const auto omega = [](const smf::CscLower& A, const std::vector<double>& b, const std::vector<double>& x,
                          std::size_t col) {
        smf::SolveWorkspace ws;
        const std::size_t n = static_cast<std::size_t>(A.n);
        return smf::backward_error(A, A.values, std::span(b).subspan(col * n, n), std::span(x).subspan(col * n, n), ws)
            .omega;
    };
    int missed = 0;
    for (unsigned seed = 1; seed <= 40; ++seed) {
        SCOPED_TRACE(seed);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        const int nx = 120, m = 60, n = nx + m;
        smf::CscLower A;
        A.n = n;
        A.col_ptr = {0};
        for (int j = 0; j < nx; ++j) {
            A.row_idx.push_back(j);
            A.values.push_back(std::pow(10.0, 8.0 * unit(rng)));
            for (int i = 0; i < m; ++i) {
                if (unit(rng) < 0.88) continue;
                A.row_idx.push_back(nx + i);
                A.values.push_back((unit(rng) > 0 ? 1.0 : -1.0) * std::pow(10.0, 8.0 * unit(rng)));
            }
            A.col_ptr.push_back(static_cast<int>(A.row_idx.size()));
        }
        for (int i = 0; i < m; ++i) {
            A.row_idx.push_back(nx + i);
            A.values.push_back(-1e-8);
            A.col_ptr.push_back(static_cast<int>(A.row_idx.size()));
        }
        std::vector<int> cp(A.col_ptr.begin(), A.col_ptr.end()), ri(A.row_idx.begin(), A.row_idx.end());
        smf_csc_t csc;
        csc.n = n;
        csc.col_ptr = cp.data();
        csc.row_idx = ri.data();
        csc.values = A.values.data();
        const std::size_t sn = static_cast<std::size_t>(n);
        std::vector<double> b(2 * sn);
        for (double& v : b) v = std::pow(10.0, 8.0 * unit(rng));

        smf_analysis_t ah = nullptr;
        ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
        std::vector<double> x[2] = {b, b};
        for (int check : {0, 1}) {
            ASSERT_EQ(smf_set_solve_check(ah, check), SMF_OK);
            smf_factor_t fh = nullptr;
            std::vector<double> values = A.values;
            ASSERT_EQ(smf_factor(ah, values.data(), SMF_INDEF, &fh), SMF_OK);
            std::fill(values.begin(), values.end(), 0.0);  /* the factor keeps its own copy */
            if (check) {  /* one solve without the check: as with it turned off */
                std::vector<double> y = b;
                ASSERT_EQ(smf_solve(ah, fh, 2, y.data(), SMF_SOLVE_FULL_UNCHECKED), SMF_OK);
                EXPECT_EQ(y, x[0]);
            }
            ASSERT_EQ(smf_solve(ah, fh, 2, x[check].data(), SMF_SOLVE_FULL), SMF_OK);
            smf_free_factor(&fh);
        }
        smf_free_analysis(&ah);
        for (std::size_t c = 0; c < 2; ++c) {
            const double plain = omega(A, b, x[0], c);
            if (plain > 1e-8) {
                ++missed;
                EXPECT_LE(omega(A, b, x[1], c), 1e-8) << "plain " << plain;
            } else {
                EXPECT_TRUE(std::equal(x[0].begin() + c * sn, x[0].begin() + (c + 1) * sn, x[1].begin() + c * sn));
            }
        }
    }
    std::printf("[CApi] %d of 80 plain solves missed the gate\n", missed);
    EXPECT_GT(missed, 10) << "the test needs solves that miss";
    EXPECT_EQ(smf_set_solve_check(nullptr, 1), SMF_ERR_INVALID_ARG);
}

/* SMF_PIVOTING_STATIC on an unclean pattern (duplicates, an upper-triangle
 * and an out-of-range entry, as CApiFactorUsesNewValuesUncleanPattern) with
 * a forced pivot: column 0 is exactly zero once its duplicates are summed,
 * so the static path raises it (refinement advised). The refinement matrix
 * is the factored one, the cleaned matrix of the caller's values: the full
 * solve is the C++ factor's solve refined by smf::refine() against it,
 * bitwise (it used to be SMF_ERR_INTERNAL: the refinement matrix was built
 * from the unclean pattern, which validate_shape() rejects). */
TEST(CApiFastMode, StaticForcedPivotOnUncleanPattern) {
    static const int col_ptr[] = {0, 4, 7, 8};
    static const int row_idx[] = {0, 1, 1, 3, 0, 1, 2, 2};
    /* cleaned: [[0 0 0] [0 4 1] [0 1 4]] ((1,0) = .25 - .25) */
    static const double vals[] = {0., .25, -.25, 1e6, 1e6, 4., 1., 4.};
    smf_csc_t csc;
    csc.n = 3;
    csc.col_ptr = col_ptr;
    csc.row_idx = row_idx;
    csc.values = vals;

    /* C++ reference: the same analysis and Pivoting::Static factor, refined
     * against the cleaned matrix. */
    smf::CscLower U;
    U.n = 3;
    U.col_ptr.assign(col_ptr, col_ptr + 4);
    U.row_idx.assign(row_idx, row_idx + 8);
    U.values.assign(vals, vals + 8);
    smf::Control c;
    c.matrix_type = smf::MatrixType::RealSymmetricIndefinite;
    smf::Solver s;
    smf::Info ia;
    auto ak = s.analyse(U, c, ia);
    ASSERT_NE(ak.get(), nullptr);
    smf::Control fc = c;
    fc.pivoting = smf::Pivoting::Static;
    smf::NumericWorkspace nws;
    smf::FactorKeep fk;
    smf::Info fi;
    ASSERT_EQ(s.factor(*ak, std::span<const double>(vals, 8), fc, fi, fk, nws),
              smf::FactorStatus::Success);
    ASSERT_GT(fi.static_pivots, 0) << "premise: a forced, raised pivot";
    ASSERT_TRUE(smf::refinement_advised(fk));
    smf::CscLower C;
    C.n = 3;
    C.col_ptr = {0, 2, 4, 5};
    C.row_idx = {0, 1, 1, 2, 2};
    C.values = {0., 0., 4., 1., 4.};
    const std::vector<double> b = {0., 6., 9.};  /* A * (0, 1, 2) */
    std::vector<double> x_ref = b;
    smf::Info si;
    ASSERT_EQ(s.solve(fk, smf::Control{}, si, x_ref.data(), 3, 1), 0);
    smf::SolveWorkspace ws;
    smf::refine(C, fk, smf::Control{}, b, x_ref, 1, ws);

    smf_analysis_t ah = nullptr;
    ASSERT_EQ(smf_analyse(&csc, &ah), SMF_OK);
    ASSERT_EQ(smf_set_pivoting(ah, SMF_PIVOTING_STATIC), SMF_OK);
    smf_factor_t fh = nullptr;
    ASSERT_EQ(smf_factor(ah, vals, SMF_INDEF, &fh), SMF_OK);
    smf_inertia_t in;
    ASSERT_EQ(smf_inertia(fh, &in), SMF_OK);
    EXPECT_EQ(in.pos, fi.num_positive);
    EXPECT_EQ(in.neg, fi.num_negative);
    EXPECT_EQ(in.zero, fi.num_zero);
    std::vector<double> x = b;
    ASSERT_EQ(smf_solve(ah, fh, 1, x.data(), SMF_SOLVE_FULL), SMF_OK);
    EXPECT_EQ(x, x_ref);
    EXPECT_NEAR(x[1], 1.0, 1e-13);
    EXPECT_NEAR(x[2], 2.0, 1e-13);
    smf_free_factor(&fh);
    smf_free_analysis(&ah);
}

/* =========================================================================
 * Versioned IPM session C API (smf_ipm_*) tests
 * ========================================================================= */

TEST(CApiTest, VersionAndBackendIntrospection) {
    EXPECT_EQ(smf_c_abi_version(), SMF_C_ABI_VERSION);
    ASSERT_NE(smf_version(), nullptr);
    EXPECT_GT(std::strlen(smf_version()), 0u);
    ASSERT_NE(smf_blas_backend(), nullptr);
    EXPECT_GT(std::strlen(smf_blas_backend()), 0u);
}

TEST(CApiTest, IpmSessionDeferredAnalyseRefactorMultiRhsAndInertia) {
    /* 4x4 saddle-point KKT system:
     *   [ 2  0  1  0 ]
     *   [ 0  3  0  1 ]
     *   [ 1  0  0  0 ]
     *   [ 0  1  0  0 ]
     * Lower CSC (0-based == upper CSR 0-based):
     *   col 0: (0,0)=2, (2,0)=1
     *   col 1: (1,1)=3, (3,1)=1
     *   col 2: (2,2)=0
     *   col 3: (3,3)=0
     * Exact inertia: pos=2, neg=2, zero=0.
     */
    static const int    col_ptr[] = {0, 2, 4, 5, 6};
    static const int    row_idx[] = {0, 2, 1, 3, 2, 3};
    static const double vals1[]   = {2.0, 1.0, 3.0, 1.0, 0.0, 0.0};
    static const double vals2[]   = {5.0, 1.0, 7.0, 1.0, -0.5, -0.25};

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    EXPECT_EQ(ctrl.abi_version, SMF_C_ABI_VERSION);
    EXPECT_EQ(ctrl.struct_size, static_cast<int>(sizeof(smf_ipm_control_t)));
    ctrl.num_threads = 2;
    ctrl.deterministic = 1;

    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    ASSERT_NE(sess, nullptr);

    /* Deferred analysis (values == NULL), matching IPOPT's InitializeStructure(). */
    smf_ipm_info_t info;
    ASSERT_EQ(smf_ipm_analyse(sess, 4, col_ptr, row_idx, nullptr, &ctrl, &info), SMF_OK);
    EXPECT_EQ(info.status, SMF_OK);

    /* First factor triggers deferred analysis + numeric factorization. */
    ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals1, &ctrl, &info, nullptr), SMF_OK);
    EXPECT_EQ(info.num_pos, 2);
    EXPECT_EQ(info.num_neg, 2);
    EXPECT_EQ(info.num_zero, 0);
    EXPECT_EQ(info.matrix_rank, 4);
    EXPECT_EQ(info.inertia_exact, 1);

    /* Multi-RHS solve with ldx > n (ldx = 6, nrhs = 2). */
    const int ldx = 6;
    std::vector<double> rhs(ldx * 2, -999.0);
    /* RHS 0: A1 * [1, 2, 3, 4]^T = [5, 10, 1, 2]^T */
    rhs[0] = 5.0; rhs[1] = 10.0; rhs[2] = 1.0; rhs[3] = 2.0;
    /* RHS 1: A1 * [-1, 0, 2, -3]^T = [0, -3, -1, 0]^T */
    rhs[ldx + 0] = 0.0; rhs[ldx + 1] = -3.0; rhs[ldx + 2] = -1.0; rhs[ldx + 3] = 0.0;

    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 2, rhs.data(), ldx, &ctrl, &info), SMF_OK);
    EXPECT_NEAR(rhs[0], 1.0, 1e-12);
    EXPECT_NEAR(rhs[1], 2.0, 1e-12);
    EXPECT_NEAR(rhs[2], 3.0, 1e-12);
    EXPECT_NEAR(rhs[3], 4.0, 1e-12);
    EXPECT_DOUBLE_EQ(rhs[4], -999.0);  /* padding untouched */
    EXPECT_NEAR(rhs[ldx + 0], -1.0, 1e-12);
    EXPECT_NEAR(rhs[ldx + 1],  0.0, 1e-12);
    EXPECT_NEAR(rhs[ldx + 2],  2.0, 1e-12);
    EXPECT_NEAR(rhs[ldx + 3], -3.0, 1e-12);

    /* Refactorize with new values on the same pattern (including caller scale[]). */
    ctrl.scaling = SMF_SCALE_MATCHING;
    std::vector<double> scale(4, 1.0);
    ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals2, &ctrl, &info, scale.data()), SMF_OK);
    EXPECT_EQ(info.num_pos, 2);
    EXPECT_EQ(info.num_neg, 2);
    EXPECT_EQ(info.num_zero, 0);

    /* Reuse scale[] on a subsequent factor (SMF_SCALE_NONE + non-null scale). */
    ctrl.scaling = SMF_SCALE_NONE;
    ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals2, &ctrl, &info, scale.data()), SMF_OK);
    EXPECT_EQ(info.num_pos, 2);
    EXPECT_EQ(info.num_neg, 2);

    /* Solve A2 * [1, 1, 1, 1]^T = [6, 8, 0.5, 0.75]^T */
    double rhs2[4] = {6.0, 8.0, 0.5, 0.75};
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, rhs2, 4, &ctrl, &info), SMF_OK);
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(rhs2[i], 1.0, 1e-12);

    smf_ipm_free(&sess);
    EXPECT_EQ(sess, nullptr);
}

TEST(CApiTest, IpmSessionSingularAndHonestInertiaGuard) {
    /* Singular 3x3: diag = [2, 0, -3] */
    static const int    col_ptr[] = {0, 1, 2, 3};
    static const int    row_idx[] = {0, 1, 2};
    static const double vals[]    = {2.0, 0.0, -3.0};

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;

    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    ASSERT_EQ(smf_ipm_analyse(sess, 3, col_ptr, row_idx, vals, &ctrl, nullptr), SMF_OK);

    smf_ipm_info_t info;
    EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals, &ctrl, &info, nullptr), SMF_ERR_SINGULAR);
    EXPECT_EQ(info.num_zero, 1);
    EXPECT_EQ(info.matrix_rank, 2);

    /* Static pivoting perturbs the zero pivot -> honest_inertia=1 rejects it. */
    ctrl.pivoting = SMF_PIVOTING_STATIC;
    ctrl.honest_inertia = 1;
    EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals, &ctrl, &info, nullptr),
              SMF_ERR_INEXACT_INERTIA);
    EXPECT_EQ(info.inertia_exact, 0);
    EXPECT_GT(info.static_pivots, 0);

    /* Opting out of honest_inertia allows static pivoting to succeed. */
    ctrl.honest_inertia = 0;
    EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals, &ctrl, &info, nullptr), SMF_OK);

    smf_ipm_free(&sess);
}

/* The simple API: a semidefinite matrix gives a factor, and the inertia tells. */
/* SMF_ERR_SINGULAR comes with a factor that has the zero pivots, whatever the
 * scaling: no matching covers every row of these matrices. */
TEST(CApiTest, IpmSessionStructurallySingularInEveryScaling) {
    struct Case {
        const char*         name;
        std::vector<int>    col_ptr, row_idx;
        std::vector<double> vals, x;
        int                 pos, neg, zero;
        double              zero_pivot_tol;
    };
    const std::vector<Case> cases = {
        /* [2 1 0; 1 0 0; 0 0 0]: an empty row. */
        {"empty row", {0, 2, 3, 4}, {0, 1, 1, 2}, {2.0, 1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, 1, 1, 1, 0.0},
        /* Rows 1 and 2 have their only entry in column 0: no empty row. The
         * small diagonal makes a 2x2 pivot, which leaves an exact zero. */
        {"two rows on one column", {0, 3, 3, 3}, {0, 1, 2}, {1e-3, 2.0, 2e-3}, {1.0, 1.0, 1.0}, 1, 1, 1, 0.0},
        /* The same with a 1x1 pivot first: equilibrated, the last pivot is a
         * rounding error, which only the relative tolerance takes as zero. */
        {"rounding error left", {0, 3, 3, 3}, {0, 1, 2}, {1e3, 2.0, 2e-3}, {1.0, 1.0, 1.0}, 1, 1, 1, 1e-13},
    };
    for (const Case& c : cases) {
        const int n = static_cast<int>(c.x.size());
        std::vector<double> b(c.x.size(), 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = c.col_ptr[static_cast<std::size_t>(j)]; p < c.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
                const std::size_t i = static_cast<std::size_t>(c.row_idx[static_cast<std::size_t>(p)]);
                const double v = c.vals[static_cast<std::size_t>(p)];
                b[i] += v * c.x[static_cast<std::size_t>(j)];
                if (i != static_cast<std::size_t>(j)) b[static_cast<std::size_t>(j)] += v * c.x[i];
            }
        for (const int scaling : {SMF_SCALE_NONE, SMF_SCALE_MATCHING, SMF_SCALE_EQUILIBRATION, SMF_SCALE_AUTO}) {
            SCOPED_TRACE(std::string(c.name) + ", scaling " + std::to_string(scaling));
            smf_ipm_control_t ctrl;
            smf_ipm_default_control(&ctrl);
            ctrl.num_threads = 1;
            ctrl.scaling = scaling;
            ctrl.u = 0.01;
            ctrl.zero_pivot_tol = c.zero_pivot_tol;
            smf_ipm_session_t sess = nullptr;
            smf_ipm_info_t info;
            ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
            ASSERT_EQ(smf_ipm_analyse(sess, n, c.col_ptr.data(), c.row_idx.data(), c.vals.data(), &ctrl, &info), SMF_OK);
            EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, c.vals.data(), &ctrl, &info, nullptr), SMF_ERR_SINGULAR);
            EXPECT_EQ(info.num_pos, c.pos);
            EXPECT_EQ(info.num_neg, c.neg);
            EXPECT_EQ(info.num_zero, c.zero);
            EXPECT_EQ(info.matrix_rank, n - c.zero);
            std::vector<double> x = b;
            EXPECT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x.data(), n, &ctrl, nullptr), SMF_OK);
            /* One of many solutions: compare A x with b. */
            std::vector<double> r = b;
            for (int j = 0; j < n; ++j)
                for (int p = c.col_ptr[static_cast<std::size_t>(j)]; p < c.col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
                    const std::size_t i = static_cast<std::size_t>(c.row_idx[static_cast<std::size_t>(p)]);
                    const double v = c.vals[static_cast<std::size_t>(p)];
                    r[i] -= v * x[static_cast<std::size_t>(j)];
                    if (i != static_cast<std::size_t>(j)) r[static_cast<std::size_t>(j)] -= v * x[i];
                }
            for (std::size_t i = 0; i < r.size(); ++i) EXPECT_NEAR(r[i], 0.0, 1e-10);

            /* A caller that wants no singular factor gets none to solve with.
             * (A pivot that is a rounding error can stay one then.) */
            if (c.zero_pivot_tol > 0.0) {
                smf_ipm_free(&sess);
                continue;
            }
            ctrl.continue_on_singular = 0;
            EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, c.vals.data(), &ctrl, &info, nullptr), SMF_ERR_SINGULAR);
            x = b;
            EXPECT_NE(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x.data(), n, &ctrl, nullptr), SMF_OK);
            smf_ipm_free(&sess);
        }
    }
}

/* An arrow matrix (row and column 0 dense): eliminating 0 last gives no fill,
 * eliminating it first fills the factor. */
TEST(CApiTest, IpmSessionUserOrder) {
    const int n = 60;
    std::vector<int> col_ptr{0}, row_idx;
    std::vector<double> vals;
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < (j == 0 ? n : j + 1); ++i) {
            row_idx.push_back(i);
            /* Alternating signs: an indefinite matrix. */
            vals.push_back(i == j ? (j % 2 ? -4.0 - j : 4.0 + j) : 1.0);
        }
        col_ptr.push_back(static_cast<int>(row_idx.size()));
    }
    std::vector<double> b(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j)
        for (int p = col_ptr[static_cast<std::size_t>(j)]; p < col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const std::size_t i = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p)]);
            b[i] += vals[static_cast<std::size_t>(p)];
            if (i != static_cast<std::size_t>(j)) b[static_cast<std::size_t>(j)] += vals[static_cast<std::size_t>(p)];
        }
    std::vector<int> hub_last(static_cast<std::size_t>(n)), hub_first(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        hub_first[static_cast<std::size_t>(k)] = k;
        hub_last[static_cast<std::size_t>(k)] = (k + 1) % n;
    }

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;
    ctrl.nemin = 1;
    ctrl.scaling = SMF_SCALE_NONE;
    const std::vector<double> x1(static_cast<std::size_t>(n), 1.0);
    /* Entries of the factor with the order; deferred: analysis inside factor.
     * The session must keep a copy of the order. */
    const auto entries = [&](std::vector<int> perm, bool deferred, smf_ipm_session_t sess) -> int64_t {
        smf_ipm_info_t info;
        EXPECT_EQ(smf_ipm_analyse_user_order(sess, n, col_ptr.data(), row_idx.data(), deferred ? nullptr : vals.data(),
                                             perm.data(), &ctrl, &info), SMF_OK);
        std::fill(perm.begin(), perm.end(), -1);
        for (int refactor = 0; refactor < 2; ++refactor) {
            EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals.data(), &ctrl, &info, nullptr), SMF_OK);
            EXPECT_EQ(info.ordering_used, static_cast<int>(smf::OrderingMethod::UserSupplied));
            EXPECT_EQ(info.num_pos, n / 2);
            EXPECT_EQ(info.num_neg, n / 2);
            std::vector<double> x = b;
            EXPECT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x.data(), n, &ctrl, nullptr), SMF_OK);
            for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(x[i], x1[i], 1e-10);
        }
        return info.num_factor;
    };
    for (const bool deferred : {false, true}) {
        SCOPED_TRACE(deferred ? "deferred analysis" : "analysis with values");
        /* New sessions of the same pattern: the analysis cache must not mix
         * their orders. */
        int64_t last = 0, first = 0;
        for (const bool hub_is_last : {true, false}) {
            smf_ipm_session_t sess = nullptr;
            ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
            (hub_is_last ? last : first) = entries(hub_is_last ? hub_last : hub_first, deferred, sess);
            smf_ipm_free(&sess);
        }
        EXPECT_LE(last, 3 * n);
        EXPECT_GE(first, n * n / 2);
        /* One session, one order after the other, then a computed one. */
        smf_ipm_session_t sess = nullptr;
        ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
        EXPECT_EQ(entries(hub_first, deferred, sess), first);
        EXPECT_EQ(entries(hub_last, deferred, sess), last);
        smf_ipm_info_t info;
        EXPECT_EQ(entries(hub_first, deferred, sess), first);
        smf_ipm_control_t amd = ctrl; /* AUTO keeps a small matrix in its own order */
        amd.ordering = SMF_ORDER_AMD;
        ASSERT_EQ(smf_ipm_analyse(sess, n, col_ptr.data(), row_idx.data(), deferred ? nullptr : vals.data(), &amd, &info),
                  SMF_OK);
        ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals.data(), &amd, &info, nullptr), SMF_OK);
        EXPECT_EQ(info.ordering_used, static_cast<int>(smf::OrderingMethod::AMD));
        EXPECT_LE(info.num_factor, 3 * n);
        smf_ipm_free(&sess);
    }

    /* Not a permutation: refused at once, also without values. */
    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    std::vector<int> bad = hub_first;
    bad[3] = 4;
    EXPECT_EQ(smf_ipm_analyse_user_order(sess, n, col_ptr.data(), row_idx.data(), nullptr, bad.data(), &ctrl, nullptr),
              SMF_ERR_INVALID_ARG);
    bad[3] = n;
    EXPECT_EQ(smf_ipm_analyse_user_order(sess, n, col_ptr.data(), row_idx.data(), nullptr, bad.data(), &ctrl, nullptr),
              SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_ipm_analyse_user_order(sess, n, col_ptr.data(), row_idx.data(), nullptr, nullptr, &ctrl, nullptr),
              SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals.data(), &ctrl, nullptr, nullptr), SMF_ERR_INVALID_ARG);
    smf_ipm_free(&sess);
}

/* A KKT matrix whose zero-diagonal rows come first in the user's order: every
 * such pivot is delayed or paired, and the solution is still right. */
TEST(CApiTest, IpmSessionUserOrderWithDelayedPivots) {
    const int m = 40, n = 3 * m; /* 2m variables, m constraints */
    std::vector<int> col_ptr{0}, row_idx;
    std::vector<double> vals;
    for (int j = 0; j < n; ++j) {
        row_idx.push_back(j);
        vals.push_back(j < 2 * m ? 1.0 + 0.1 * (j % 7) : 0.0);
        if (j < 2 * m)
            for (int c : {j % m, (j * 7 + 3) % m}) {
                if (c == j % m && (j * 7 + 3) % m == c) { row_idx.push_back(2 * m + c); vals.push_back(1.5); break; }
                row_idx.push_back(2 * m + c);
                vals.push_back((1.0 + 0.01 * j) * (c == j % m ? 1.0 : 0.3)); /* equal ones: singular */
            }
        col_ptr.push_back(static_cast<int>(row_idx.size()));
    }
    std::vector<int> perm;
    for (int k = 0; k < n; ++k) perm.push_back((2 * m + k) % n);
    std::vector<double> b(static_cast<std::size_t>(n), 0.0);
    for (int j = 0; j < n; ++j)
        for (int p = col_ptr[static_cast<std::size_t>(j)]; p < col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
            const std::size_t i = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p)]);
            b[i] += vals[static_cast<std::size_t>(p)];
            if (i != static_cast<std::size_t>(j)) b[static_cast<std::size_t>(j)] += vals[static_cast<std::size_t>(p)];
        }
    for (const int threads : {1, 4}) {
        smf_ipm_control_t ctrl;
        smf_ipm_default_control(&ctrl);
        ctrl.num_threads = threads;
        ctrl.u = 0.01;
        smf_ipm_session_t sess = nullptr;
        smf_ipm_info_t info;
        ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
        ASSERT_EQ(smf_ipm_analyse_user_order(sess, n, col_ptr.data(), row_idx.data(), nullptr, perm.data(), &ctrl, &info),
                  SMF_OK);
        ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals.data(), &ctrl, &info, nullptr), SMF_OK);
        EXPECT_EQ(info.num_neg, m);
        EXPECT_GT(info.num_delay + info.num_two, 0);
        std::vector<double> x = b;
        ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x.data(), n, &ctrl, nullptr), SMF_OK);
        for (const double v : x) EXPECT_NEAR(v, 1.0, 1e-9);
        smf_ipm_free(&sess);
    }
}

/* Rank 2: column 0 holds every entry. Over many value ranges, the relative
 * tolerance finds the rank that `small` alone misses in rounding errors. */
TEST(CApiTest, IpmSessionRankWithZeroPivotTol) {
    int missed_without = 0;
    for (unsigned seed = 0; seed < 200; ++seed) {
        std::mt19937 gen(seed);
        const int n = 3 + static_cast<int>(seed % 8);
        std::vector<int> col_ptr(static_cast<std::size_t>(n) + 1, n), row_idx;
        std::vector<double> vals;
        col_ptr[0] = 0;
        for (int i = 0; i < n; ++i) {
            row_idx.push_back(i);
            vals.push_back(std::pow(10.0, 6.0 * (static_cast<double>(gen()) / 4294967296.0) - 3.0));
        }
        for (const double tol : {0.0, 1e-13}) {
            SCOPED_TRACE("seed " + std::to_string(seed) + ", tolerance " + std::to_string(tol));
            smf_ipm_control_t ctrl;
            smf_ipm_default_control(&ctrl);
            EXPECT_EQ(ctrl.zero_pivot_tol, 0.0);
            ctrl.num_threads = 1;
            ctrl.scaling = SMF_SCALE_MATCHING;
            ctrl.u = 0.01;
            ctrl.zero_pivot_tol = tol;
            smf_ipm_session_t sess = nullptr;
            smf_ipm_info_t info;
            ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
            ASSERT_EQ(smf_ipm_analyse(sess, n, col_ptr.data(), row_idx.data(), vals.data(), &ctrl, &info), SMF_OK);
            smf_ipm_factor(sess, SMF_INDEF, vals.data(), &ctrl, &info, nullptr);
            if (tol == 0.0) missed_without += info.num_zero != n - 2;
            else EXPECT_EQ(info.num_zero, n - 2);
            smf_ipm_free(&sess);
        }
    }
    EXPECT_GT(missed_without, 0);

    smf_ipm_control_t bad;
    smf_ipm_default_control(&bad);
    static const int    col_ptr[] = {0, 1};
    static const int    row_idx[] = {0};
    static const double one[]     = {1.0};
    for (const double tol : {-1e-13, 1.0, std::nan("")}) {
        bad.zero_pivot_tol = tol;
        smf_ipm_session_t sess = nullptr;
        ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
        EXPECT_EQ(smf_ipm_analyse(sess, 1, col_ptr, row_idx, one, &bad, nullptr), SMF_ERR_INVALID_ARG);
        smf_ipm_free(&sess);
    }
}

TEST(CApiTest, CApiSemidefiniteAsPosdef) {
    static const int    col_ptr[] = {0, 2, 3};
    static const int    row_idx[] = {0, 1, 1};
    static const double semi[]    = {1.0, 1.0, 1.0};  /* [1 1; 1 1] */
    static const double posdef[]  = {2.0, 1.0, 2.0};
    static const double indef[]   = {1.0, 2.0, 1.0};
    const smf_csc_t m = {2, col_ptr, row_idx, semi};

    smf_analysis_t ak = nullptr;
    ASSERT_EQ(smf_analyse(&m, &ak), SMF_OK);
    smf_factor_t fk = nullptr;
    smf_inertia_t inertia;
    ASSERT_EQ(smf_factor(ak, semi, SMF_POSDEF, &fk), SMF_OK);
    ASSERT_EQ(smf_inertia(fk, &inertia), SMF_OK);
    EXPECT_EQ(inertia.pos, 1);
    EXPECT_EQ(inertia.neg, 0);
    EXPECT_EQ(inertia.zero, 1);
    smf_free_factor(&fk);

    ASSERT_EQ(smf_factor(ak, posdef, SMF_POSDEF, &fk), SMF_OK);
    ASSERT_EQ(smf_inertia(fk, &inertia), SMF_OK);
    EXPECT_EQ(inertia.pos, 2);
    EXPECT_EQ(inertia.neg, 0);
    EXPECT_EQ(inertia.zero, 0);
    smf_free_factor(&fk);

    EXPECT_EQ(smf_factor(ak, indef, SMF_POSDEF, &fk), SMF_ERR_SINGULAR);
    smf_free_factor(&fk);
    smf_free_analysis(&ak);
}

/* Positive semidefinite [1 1 0; 1 1 0; 0 0 1] as positive definite: the raised
 * zero pivot is a zero eigenvalue, and a consistent system is still solved. */
TEST(CApiTest, IpmSessionSemidefiniteAsPosdef) {
    static const int    col_ptr[] = {0, 2, 3, 4};
    static const int    row_idx[] = {0, 1, 1, 2};
    static const double vals[]    = {1.0, 1.0, 1.0, 1.0};

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;
    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    ASSERT_EQ(smf_ipm_analyse(sess, 3, col_ptr, row_idx, vals, &ctrl, nullptr), SMF_OK);

    smf_ipm_info_t info;
    EXPECT_EQ(smf_ipm_factor(sess, SMF_POSDEF, vals, &ctrl, &info, nullptr), SMF_ERR_SINGULAR);
    EXPECT_EQ(info.num_pos, 2);
    EXPECT_EQ(info.num_neg, 0);
    EXPECT_EQ(info.num_zero, 1);
    EXPECT_EQ(info.matrix_rank, 2);
    EXPECT_EQ(info.inertia_exact, 0);
    double x[3] = {2.0, 2.0, 3.0};
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x, 3, &ctrl, &info), SMF_OK);
    EXPECT_NEAR(x[0] + x[1], 2.0, 1e-12);
    EXPECT_NEAR(x[2], 3.0, 1e-12);

    /* Indefinite [1 2; 2 1]: no factor. */
    static const double indef[] = {1.0, 2.0, 1.0, 1.0};
    EXPECT_EQ(smf_ipm_factor(sess, SMF_POSDEF, indef, &ctrl, &info, nullptr), SMF_ERR_INTERNAL);
    EXPECT_EQ(info.num_zero, 0);
    smf_ipm_free(&sess);
}

/* The lower triangle, the upper triangle or both: the same matrix. With both
 * triangles the upper copies are ignored, not mirrored and summed (which
 * doubled every off-diagonal); an upper-only input is still mirrored. */
TEST(CApiTest, IpmSessionAcceptsEitherOrBothTriangles) {
    /* A = [4 1 0; 1 -3 2; 0 2 5], full CSC (both triangles), unsorted rows
     * in column 2 to take the slow path either way. */
    static const int    full_col_ptr[] = {0, 2, 5, 7};
    static const int    full_row_idx[] = {0, 1, 1, 0, 2, 2, 1};
    static const double full_vals[]    = {4.0, 1.0, -3.0, 1.0, 2.0, 5.0, 2.0};
    static const int    low_col_ptr[]  = {0, 2, 4, 5};
    static const int    low_row_idx[]  = {0, 1, 1, 2, 2};
    static const double low_vals[]     = {4.0, 1.0, -3.0, 2.0, 5.0};
    static const int    up_col_ptr[]   = {0, 1, 3, 5};
    static const int    up_row_idx[]   = {0, 0, 1, 1, 2};
    static const double up_vals[]      = {4.0, 1.0, -3.0, 2.0, 5.0};

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;

    const auto solve = [&](const int* cp, const int* ri, const double* v, double* x,
                           smf_ipm_info_t* info) {
        smf_ipm_session_t sess = nullptr;
        ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
        ASSERT_EQ(smf_ipm_analyse(sess, 3, cp, ri, v, &ctrl, nullptr), SMF_OK);
        ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, v, &ctrl, info, nullptr), SMF_OK);
        ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, x, 3, &ctrl, nullptr), SMF_OK);
        smf_ipm_free(&sess);
    };

    /* b = A * [1, 2, 3]^T = [6, 1, 19]^T */
    double x_full[3] = {6.0, 1.0, 19.0};
    double x_low[3]  = {6.0, 1.0, 19.0};
    double x_up[3]   = {6.0, 1.0, 19.0};
    smf_ipm_info_t info_full, info_low, info_up;
    solve(full_col_ptr, full_row_idx, full_vals, x_full, &info_full);
    solve(low_col_ptr, low_row_idx, low_vals, x_low, &info_low);
    solve(up_col_ptr, up_row_idx, up_vals, x_up, &info_up);

    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(x_full[i], static_cast<double>(i + 1), 1e-12);
        EXPECT_NEAR(x_low[i], static_cast<double>(i + 1), 1e-12);
        EXPECT_NEAR(x_up[i], static_cast<double>(i + 1), 1e-12);
    }
    EXPECT_EQ(info_full.num_pos, info_low.num_pos);
    EXPECT_EQ(info_full.num_neg, info_low.num_neg);
    EXPECT_EQ(info_up.num_neg, info_low.num_neg);
}

/* Passing a per-call control override to smf_ipm_solve must apply only to that
 * call and must not overwrite the session's control for subsequent solves with
 * ctrl == NULL. */
TEST(CApiTest, IpmSolveCtrlOverrideDoesNotResetSessionControl) {
    /* Singular 3x3: diag = [2, 0, -3]. With continue_on_singular=1 the factor
     * is kept and solves succeed; with continue_on_singular=0 solves fail. */
    static const int    col_ptr[] = {0, 1, 2, 3};
    static const int    row_idx[] = {0, 1, 2};
    static const double vals[]    = {2.0, 0.0, -3.0};

    smf_ipm_control_t factor_ctrl;
    smf_ipm_default_control(&factor_ctrl);
    factor_ctrl.num_threads = 1;
    factor_ctrl.continue_on_singular = 1;

    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    ASSERT_EQ(smf_ipm_analyse(sess, 3, col_ptr, row_idx, vals, &factor_ctrl, nullptr), SMF_OK);
    ASSERT_EQ(smf_ipm_factor(sess, SMF_INDEF, vals, &factor_ctrl, nullptr, nullptr),
              SMF_ERR_SINGULAR);

    /* First solve: temporary override with continue_on_singular=0 fails. */
    smf_ipm_control_t strict_ctrl = factor_ctrl;
    strict_ctrl.continue_on_singular = 0;
    double rhs1[3] = {2.0, 0.0, -3.0};
    EXPECT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, rhs1, 3, &strict_ctrl, nullptr),
              SMF_ERR_INTERNAL);

    /* Subsequent solve with ctrl == NULL must still use the factor's session
     * control (continue_on_singular=1), not the earlier solve's override. */
    double rhs2[3] = {2.0, 0.0, -3.0};
    EXPECT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, rhs2, 3, nullptr, nullptr), SMF_OK);
    EXPECT_NEAR(rhs2[0], 1.0, 1e-12);
    EXPECT_NEAR(rhs2[2], 1.0, 1e-12);

    smf_ipm_free(&sess);
}

/* Default C API ordering is SMF_ORDER_AUTO (AutoParallel), which takes the
 * banded dpbtrf path for narrow-band SPD matrices (n >= 100, bw <= 128).
 * Partial solves (FORWARD / DIAGONAL / BACKWARD) must work on that path in
 * both smf_ipm_solve and smf_solve. */
TEST(CApiTest, BandedSpdPartialSolvesWorkUnderDefaultAutoOrdering) {
    const int n = 120;
    std::vector<int> col_ptr(static_cast<std::size_t>(n + 1), 0);
    std::vector<int> row_idx;
    std::vector<double> vals;
    for (int j = 0; j < n; ++j) {
        row_idx.push_back(j);
        vals.push_back(4.0);
        if (j + 1 < n) {
            row_idx.push_back(j + 1);
            vals.push_back(-1.0);
        }
        col_ptr[static_cast<std::size_t>(j + 1)] = static_cast<int>(row_idx.size());
    }

    // Build b = A * x_true for 2 right-hand sides.
    const int nrhs = 2;
    std::vector<double> x_true(static_cast<std::size_t>(n) * nrhs);
    std::vector<double> b(static_cast<std::size_t>(n) * nrhs, 0.0);
    for (int r = 0; r < nrhs; ++r) {
        for (int i = 0; i < n; ++i)
            x_true[static_cast<std::size_t>(r) * n + i] =
                (r == 0 ? 1.0 : -0.5) * static_cast<double>((i % 7) + 1);
        for (int j = 0; j < n; ++j) {
            for (int p = col_ptr[static_cast<std::size_t>(j)];
                 p < col_ptr[static_cast<std::size_t>(j + 1)]; ++p) {
                const int i = row_idx[static_cast<std::size_t>(p)];
                const double v = vals[static_cast<std::size_t>(p)];
                b[static_cast<std::size_t>(r) * n + i] += v * x_true[static_cast<std::size_t>(r) * n + j];
                if (i != j)
                    b[static_cast<std::size_t>(r) * n + j] += v * x_true[static_cast<std::size_t>(r) * n + i];
            }
        }
    }

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ASSERT_EQ(ctrl.ordering, SMF_ORDER_AUTO);
    ctrl.num_threads = 1;

    smf_ipm_session_t sess = nullptr;
    ASSERT_EQ(smf_ipm_create(&sess), SMF_OK);
    ASSERT_EQ(smf_ipm_analyse(sess, n, col_ptr.data(), row_idx.data(), vals.data(), &ctrl, nullptr),
              SMF_OK);
    ASSERT_EQ(smf_ipm_factor(sess, SMF_POSDEF, vals.data(), &ctrl, nullptr, nullptr), SMF_OK);

    std::vector<double> x_full = b;
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, nrhs, x_full.data(), n, &ctrl, nullptr), SMF_OK);

    std::vector<double> x_split = b;
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FORWARD, nrhs, x_split.data(), n, &ctrl, nullptr), SMF_OK);
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_DIAGONAL, nrhs, x_split.data(), n, &ctrl, nullptr), SMF_OK);
    ASSERT_EQ(smf_ipm_solve(sess, SMF_SOLVE_BACKWARD, nrhs, x_split.data(), n, &ctrl, nullptr), SMF_OK);

    for (std::size_t i = 0; i < x_true.size(); ++i) {
        EXPECT_NEAR(x_full[i], x_true[i], 1e-12);
        EXPECT_NEAR(x_split[i], x_true[i], 1e-12);
    }
    smf_ipm_free(&sess);
}

/* The analysis cache: a session freed after a solve keeps its analysis for a
 * later session of the same pattern and control (IPOPT replanning), and a
 * different pattern never takes it. */
namespace {

bool ipm_cache_on() {
    const char* c = std::getenv("SMF_ANALYSIS_CACHE");
    return c == nullptr || std::atoi(c) != 0;
}

/* y = A x for a lower CSC A. */
std::vector<double> lower_times(int n, const int* cp, const int* ri, const double* v, const double* x) {
    std::vector<double> y(n, 0.0);
    for (int j = 0; j < n; ++j)
        for (int p = cp[j]; p < cp[j + 1]; ++p) {
            const int i = ri[p];
            y[i] += v[p] * x[j];
            if (i != j) y[j] += v[p] * x[i];
        }
    return y;
}

/* One IPOPT-like solve: deferred analysis, two factorizations, one solve each;
 * returns the first factorization's analysis time. */
double ipm_solve_twice(int n, const int* cp, const int* ri, const double* v1, const double* v2) {
    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;
    smf_ipm_session_t sess = nullptr;
    EXPECT_EQ(smf_ipm_create(&sess), SMF_OK);
    smf_ipm_info_t info;
    EXPECT_EQ(smf_ipm_analyse(sess, n, cp, ri, nullptr, &ctrl, &info), SMF_OK);
    double first_analyse = -1.0;
    const std::vector<double> x_true = {1.0, -2.0, 0.5, 3.0};
    for (const double* v : {v1, v2}) {
        EXPECT_EQ(smf_ipm_factor(sess, SMF_INDEF, v, &ctrl, &info, nullptr), SMF_OK);
        if (first_analyse < 0.0) first_analyse = info.analyse_seconds;
        EXPECT_EQ(info.num_pos, 2);
        EXPECT_EQ(info.num_neg, 2);
        std::vector<double> b = lower_times(n, cp, ri, v, x_true.data());
        EXPECT_EQ(smf_ipm_solve(sess, SMF_SOLVE_FULL, 1, b.data(), n, &ctrl, &info), SMF_OK);
        for (int i = 0; i < n; ++i) EXPECT_NEAR(b[i], x_true[i], 1e-12);
    }
    smf_ipm_free(&sess);
    return first_analyse;
}

}  // namespace

TEST(CApiTest, IpmSessionReusesTheAnalysisOfAFreedSession) {
    /* The 4x4 saddle point of IpmSessionDeferredAnalyse... and a pattern with
     * the same counts and other couplings. */
    static const int    cp[]  = {0, 2, 4, 5, 6};
    static const int    ri[]  = {0, 2, 1, 3, 2, 3};
    static const int    ri2[] = {0, 3, 1, 2, 2, 3};
    static const double v1[]  = {2.0, 1.0, 3.0, 1.0, 0.0, 0.0};
    static const double v2[]  = {5.0, 1.5, 7.0, 0.5, -1e-8, -1e-8};
    static const double v3[]  = {4.0, 2.0, 1.0, 3.0, 0.0, 0.0};

    EXPECT_GT(ipm_solve_twice(4, cp, ri, v1, v2), 0.0);
    /* Same pattern and control: the freed session's analysis is taken. */
    const double again = ipm_solve_twice(4, cp, ri, v3, v1);
    if (ipm_cache_on()) {
        EXPECT_EQ(again, 0.0);
    } else {
        EXPECT_GT(again, 0.0);
    }
    /* Another pattern with the same counts analyses itself and solves. */
    EXPECT_GT(ipm_solve_twice(4, cp, ri2, v1, v3), 0.0);
    /* Both are cached now; each still solves its own pattern. */
    ipm_solve_twice(4, cp, ri2, v3, v2);
    ipm_solve_twice(4, cp, ri, v2, v3);
}

namespace {

// Lower triangle (CSC, 0-based) built entry by entry.
struct LowerCsc {
    int n = 0;
    std::vector<int> col_ptr, row_idx;
    std::vector<double> values;
    explicit LowerCsc(std::vector<std::vector<std::pair<int, double>>> cols) : n(static_cast<int>(cols.size())), col_ptr(1, 0) {
        for (auto& c : cols) {
            std::sort(c.begin(), c.end());
            for (const auto& [i, v] : c) {
                row_idx.push_back(i);
                values.push_back(v);
            }
            col_ptr.push_back(static_cast<int>(row_idx.size()));
        }
    }
};

// KKT matrix [D A'; A 0] of a discretized PDE with k x ny states (ny 0: k): A
// is a 5-point stencil, D is far too small to pivot on.
LowerCsc pde_kkt(int k, int ny = 0) {
    if (ny == 0) ny = k;
    const int m = k * ny;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(2) * m);
    const auto at = [k](int x, int y) { return x + k * y; };
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < k; ++x) {
            const int s = at(x, y);
            auto& c = cols[static_cast<std::size_t>(s)];
            c.emplace_back(s, 1e-12);
            c.emplace_back(m + s, 4.0);
            if (x > 0) c.emplace_back(m + at(x - 1, y), -1.0);
            if (x + 1 < k) c.emplace_back(m + at(x + 1, y), -1.0);
            if (y > 0) c.emplace_back(m + at(x, y - 1), -1.0);
            if (y + 1 < ny) c.emplace_back(m + at(x, y + 1), -1.0);
            cols[static_cast<std::size_t>(m + s)].emplace_back(m + s, 0.0);
        }
    return LowerCsc(std::move(cols));
}

}  // namespace

// The matching ordering, which needs AMD, keeps the 2x2 pivots of such a
// matrix together: METIS alone delays most of them. And a session refactors
// its pattern many times, so its analysis looks for the cheaper factor.
TEST(CApiTest, IpmSessionOrdersAPdeKktForManyFactorizations) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = pde_kkt(300);
    const auto factor_flops = [&](int refactors) {
        smf::CscLower m;
        m.n = a.n;
        m.col_ptr.assign(a.col_ptr.begin(), a.col_ptr.end());
        m.row_idx.assign(a.row_idx.begin(), a.row_idx.end());
        m.values = a.values;
        smf::Control ctrl;
        ctrl.matrix_type = smf::MatrixType::RealSymmetricIndefinite;
        ctrl.pivot_u = 1e-8;
        ctrl.num_threads = 1;
        ctrl.expected_refactors = refactors;
        smf::Info info;
        smf::Solver solver;
        const auto ak = solver.analyse(m, ctrl, info);
        smf::FactorKeep fk;
        if (!ak || solver.factor(*ak, ctrl, info, fk) != smf::FactorStatus::Success) return 0.0;
        return static_cast<double>(info.actual_flops);
    };
    const double once = factor_flops(1);
    const double many = factor_flops(25);
    ASSERT_GT(many, 0.0);
    ASSERT_LT(many, 0.9 * once) << "the matrix does not tell the two apart";

    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;
    smf_ipm_session_t session = nullptr;
    ASSERT_EQ(smf_ipm_create(&session), SMF_OK);
    smf_ipm_info_t info;
    std::memset(&info, 0, sizeof(info));
    info.struct_size = static_cast<int>(sizeof(info));
    ASSERT_EQ(smf_ipm_analyse(session, a.n, a.col_ptr.data(), a.row_idx.data(), nullptr, &ctrl, &info), SMF_OK);
    ASSERT_EQ(smf_ipm_factor(session, SMF_INDEF, a.values.data(), &ctrl, &info, nullptr), SMF_OK);
    EXPECT_EQ(info.num_neg, a.n / 2);
    EXPECT_LT(info.num_delay, a.n / 100);
    EXPECT_LT(static_cast<double>(info.num_flops), 0.9 * once);
    smf_ipm_free(&session);
}

namespace {

// KKT matrix [D A'; A 0] of a multi-commodity flow on a k x k grid: a variable
// per edge and commodity and a slack per edge, a balance per node and
// commodity, a shared capacity per edge.
LowerCsc flow_kkt(int k, int commodities) {
    std::vector<std::pair<int, int>> edges;
    for (int y = 0; y < k; ++y)
        for (int x = 0; x + 1 < k; ++x) edges.emplace_back(x + k * y, x + 1 + k * y);
    for (int y = 0; y + 1 < k; ++y)
        for (int x = 0; x < k; ++x) edges.emplace_back(x + k * y, x + k * y + k);
    const int ne = static_cast<int>(edges.size());
    const int vars = ne * (commodities + 1);
    const int balances = commodities * (k * k - 1);  // the first node's is redundant
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(vars + balances + ne));
    for (int j = 0; j < vars; ++j) {
        auto& c = cols[static_cast<std::size_t>(j)];
        const int q = j / ne, e = j % ne;
        c.emplace_back(j, 1.0 + 0.1 * (j % 7));
        if (q < commodities) {
            const auto [from, to] = edges[static_cast<std::size_t>(e)];
            const int first = vars + q * (k * k - 1) - 1;
            if (from > 0) c.emplace_back(first + from, 1.0);
            if (to > 0) c.emplace_back(first + to, -1.0);
        }
        c.emplace_back(vars + balances + e, 1.0);
    }
    for (int r = vars; r < vars + balances + ne; ++r) cols[static_cast<std::size_t>(r)].emplace_back(r, 0.0);
    return LowerCsc(std::move(cols));
}

// The same with one commodity and no capacities, on a k x k x k grid.
LowerCsc grid_flow_kkt(int k) {
    std::vector<std::pair<int, int>> edges;
    const auto at = [k](int x, int y, int z) { return x + k * (y + k * z); };
    for (int z = 0; z < k; ++z)
        for (int y = 0; y < k; ++y)
            for (int x = 0; x < k; ++x) {
                if (x + 1 < k) edges.emplace_back(at(x, y, z), at(x + 1, y, z));
                if (y + 1 < k) edges.emplace_back(at(x, y, z), at(x, y + 1, z));
                if (z + 1 < k) edges.emplace_back(at(x, y, z), at(x, y, z + 1));
            }
    const int vars = static_cast<int>(edges.size()), balances = k * k * k - 1;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(vars + balances));
    for (int j = 0; j < vars; ++j) {
        const auto [from, to] = edges[static_cast<std::size_t>(j)];
        auto& c = cols[static_cast<std::size_t>(j)];
        c.emplace_back(j, 1.0 + 0.1 * (j % 7));
        if (from > 0) c.emplace_back(vars + from - 1, 1.0);
        c.emplace_back(vars + to - 1, -1.0);
    }
    for (int r = vars; r < vars + balances; ++r) cols[static_cast<std::size_t>(r)].emplace_back(r, 0.0);
    return LowerCsc(std::move(cols));
}

// KKT matrix of an optimal control problem on `steps` intervals: two states
// and a control per node, two trapezoidal equations per interval. Every
// variable is a usable pivot.
LowerCsc trajectory_kkt(int steps) {
    const int nodes = steps + 1;
    const double h = 1.0 / steps;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(3 * nodes + 2 * steps));
    const auto add = [&cols](int i, int j, double v) { cols[static_cast<std::size_t>(j)].emplace_back(i, v); };
    for (int j = 0; j < 3 * nodes; ++j) add(j, j, j < 2 * nodes ? 1e-2 : 1e-4);
    for (int i = 0; i < steps; ++i) {
        const int angle = 3 * nodes + i, position = angle + steps;
        for (const int end : {0, 1}) {
            add(angle, i + end, end ? 1.0 : -1.0);
            add(angle, 2 * nodes + i + end, -0.5 * h);
            add(position, nodes + i + end, end ? 1.0 : -1.0);
            add(position, i + end, -0.5 * h);
        }
        add(angle, angle, 0.0);
        add(position, position, 0.0);
    }
    return LowerCsc(std::move(cols));
}

// The same with 12 states in a row, each coupled to its neighbours, and 4
// controls per node: larger fronts. free_states: the objective leaves out two
// states of every node but the first, and half of the diagonal is zero.
LowerCsc dynamics_kkt(int steps, bool free_states = false) {
    const int states = 12, width = 16, vars = width * (steps + 1);
    const double h = 1.0 / steps;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(vars + states * steps));
    for (int node = 0; node <= steps; ++node)
        for (int k = 0; k < width; ++k) {
            const int j = node * width + k;
            auto& c = cols[static_cast<std::size_t>(j)];
            c.emplace_back(j, free_states && node > 0 && k < 2 ? 0.0 : k < states ? 1e-2 : 1e-4);
            for (const int i : {node - 1, node}) {
                if (i < 0 || i == steps) continue;
                const double step = i < node ? 1.0 : -1.0;
                for (int e = 0; e < states; ++e) {
                    const int row = vars + i * states + e;
                    if (k >= states) {
                        if (e / 3 == k - states) c.emplace_back(row, -0.5 * h);
                    } else if (std::abs(e - k) <= 1) {
                        c.emplace_back(row, e == k ? step + h : -0.5 * h);
                    }
                }
            }
        }
    for (int r = vars; r < vars + states * steps; ++r) cols[static_cast<std::size_t>(r)].emplace_back(r, 0.0);
    return LowerCsc(std::move(cols));
}

// KKT matrix of a heat equation with a boundary control: implicit Euler, nt
// steps on nx points. The states' diagonal is too small to pivot on.
LowerCsc heat_kkt(int nx, int nt) {
    const int m = nx * nt;
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(2 * m + nt));
    const auto add = [&cols](int i, int j, double v) { cols[static_cast<std::size_t>(j)].emplace_back(i, v); };
    for (int k = 0; k < nt; ++k) {
        for (int i = 0; i < nx; ++i) {
            const int state = k * nx + i, row = m + nt + state;
            add(state, state, k + 1 == nt ? 1.0 : 1e-10);
            add(row, state, 3.0);
            if (i > 0) add(row, state - 1, -1.0);
            if (i + 1 < nx) add(row, state + 1, -1.0);
            if (k > 0) add(row, state - nx, -1.0);
            add(row, row, 0.0);
        }
        add(m + k, m + k, 1e-3);
        add(m + nt + k * nx + nx - 1, m + k, -1.0);
    }
    return LowerCsc(std::move(cols));
}

// The first factorization of a session with the default control.
smf_ipm_info_t ipm_first_factor(const LowerCsc& a, int ordering, int num_threads = 1) {
    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = num_threads;
    ctrl.ordering = ordering;
    smf_ipm_info_t info;
    std::memset(&info, 0, sizeof(info));
    info.struct_size = static_cast<int>(sizeof(info));
    smf_ipm_session_t session = nullptr;
    EXPECT_EQ(smf_ipm_create(&session), SMF_OK);
    EXPECT_EQ(smf_ipm_analyse(session, a.n, a.col_ptr.data(), a.row_idx.data(), nullptr, &ctrl, &info), SMF_OK);
    EXPECT_EQ(smf_ipm_factor(session, SMF_INDEF, a.values.data(), &ctrl, &info, nullptr), SMF_OK);
    smf_ipm_free(&session);
    return info;
}

}  // namespace

// Where the variables can be pivots before the balances, METIS alone delays
// next to nothing, and its factor is cheaper than the matching ordering's.
TEST(CApiTest, IpmSessionOrdersAFlowKktWithMetis) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = flow_kkt(24, 12);
    const smf_ipm_info_t matching = ipm_first_factor(a, SMF_ORDER_MATCHING);
    const smf_ipm_info_t metis = ipm_first_factor(a, SMF_ORDER_METIS);
    ASSERT_LT(metis.num_flops, 0.6 * matching.num_flops) << "the matrix does not tell the two apart";
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO);
    EXPECT_LT(used.num_flops, 1.1 * metis.num_flops);
    EXPECT_EQ(used.ordering_used, metis.ordering_used);
    EXPECT_EQ(used.num_neg, metis.num_neg);
}

// Where AMD puts nearly every variable before the balance it could pivot
// with, the matching ordering is tried at any size.
TEST(CApiTest, IpmSessionOrdersASmallPdeKktWithTheMatching) {
    SMF_NEEDS_AMD();
    for (const int k : {40, 80}) {
        const LowerCsc a = pde_kkt(k);
        const smf_ipm_info_t amd = ipm_first_factor(a, SMF_ORDER_AMD);
        ASSERT_GT(amd.num_delay, a.n / 2);
        const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO);
        EXPECT_LT(used.num_delay, a.n / 100) << "k " << k;
        EXPECT_LT(used.num_flops, amd.num_flops) << "k " << k;
        EXPECT_EQ(used.num_neg, a.n / 2) << "k " << k;
    }
}

// The same with delays that multiply the predicted flops of AMD's ordering:
// the matching ordering is the cheaper one at twice these.
TEST(CApiTest, IpmSessionOrdersAHeatControlKktWithTheMatching) {
    SMF_NEEDS_AMD();
    const LowerCsc a = heat_kkt(40, 160);
    const smf_ipm_info_t amd = ipm_first_factor(a, SMF_ORDER_AMD);
    const smf_ipm_info_t matching = ipm_first_factor(a, SMF_ORDER_MATCHING);
    ASSERT_LT(matching.num_flops, 0.6 * amd.num_flops) << "the matrix does not tell the two apart";
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO);
    EXPECT_LT(used.num_delay, a.n / 100);
    EXPECT_LT(used.num_flops, 0.6 * amd.num_flops);
    EXPECT_EQ(used.num_neg, amd.num_neg);
}

// Where AMD blocks no variable there is no delay to prevent: the matching
// ordering's extra flops buy nothing.
TEST(CApiTest, IpmSessionKeepsAmdWhereEveryVariableIsAPivot) {
    SMF_NEEDS_AMD();
    const LowerCsc a = trajectory_kkt(4000);
    const smf_ipm_info_t amd = ipm_first_factor(a, SMF_ORDER_AMD);
    const smf_ipm_info_t matching = ipm_first_factor(a, SMF_ORDER_MATCHING);
    ASSERT_GT(matching.num_flops, 1.3 * amd.num_flops) << "the matrix does not tell the two apart";
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO);
    EXPECT_EQ(used.ordering_used, amd.ordering_used);
    EXPECT_LE(used.num_flops, amd.num_flops);
}

// AMD eliminates a trajectory from its ends towards the middle: one path of
// fronts, which one thread factors alone. At several threads the ordering is a
// dissection, whose parts are independent; an SMF_DETERMINISTIC build keeps the
// ordering of one thread.
TEST(CApiTest, IpmSessionSplitsATrajectoryForItsThreads) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = dynamics_kkt(3000);
    const smf_ipm_info_t amd = ipm_first_factor(a, SMF_ORDER_AMD);
    const smf_ipm_info_t metis = ipm_first_factor(a, SMF_ORDER_METIS);
    const smf_ipm_info_t serial = ipm_first_factor(a, SMF_ORDER_AUTO);
    EXPECT_EQ(serial.ordering_used, amd.ordering_used);
    EXPECT_EQ(serial.num_flops, amd.num_flops);
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO, 8);
    if (smf::deterministic_mode(smf::Control{})) {
        EXPECT_EQ(used.ordering_used, serial.ordering_used);
        EXPECT_EQ(used.num_flops, serial.num_flops);
    } else {
        EXPECT_EQ(used.ordering_used, metis.ordering_used);
    }
    EXPECT_EQ(used.num_neg, amd.num_neg);
    EXPECT_LT(used.num_delay, a.n / 100);
}

// Not where as many columns lack a usable diagonal as have one: the dissection
// delays too many pivots, and the factors then depend on the threads' timing
// enough to change an interior point method's steps.
TEST(CApiTest, IpmSessionKeepsATrajectoryWithFreeStatesWhole) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = dynamics_kkt(3000, true);
    const smf_ipm_info_t serial = ipm_first_factor(a, SMF_ORDER_AUTO);
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO, 8);
    EXPECT_EQ(used.ordering_used, serial.ordering_used);
    EXPECT_EQ(used.num_flops, serial.num_flops);
}

// Nor where the fronts are so small that 25 factorizations gain little more
// than the dissection costs: most runs are not that long.
TEST(CApiTest, IpmSessionKeepsATrajectoryOfSmallFrontsWhole) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = trajectory_kkt(20000);
    const smf_ipm_info_t serial = ipm_first_factor(a, SMF_ORDER_AUTO);
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO, 8);
    EXPECT_EQ(used.ordering_used, serial.ordering_used);
    EXPECT_EQ(used.num_flops, serial.num_flops);
}

// Not where the states have no usable diagonal either: a dissection, without
// the matching's 2x2 pivots, delays them by the thousand.
TEST(CApiTest, IpmSessionKeepsTheMatchingOnALongPdeStrip) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = pde_kkt(10, 4000);
    const smf_ipm_info_t serial = ipm_first_factor(a, SMF_ORDER_AUTO);
    const smf_ipm_info_t used = ipm_first_factor(a, SMF_ORDER_AUTO, 8);
    EXPECT_EQ(used.ordering_used, serial.ordering_used);
    EXPECT_EQ(used.num_flops, serial.num_flops);
    EXPECT_LT(used.num_delay, a.n / 100);
}

// Beyond twice the factorizations the analysis planned for, a session dissects
// what AMD's cheap columns leave, if its factor shrinks enough.
TEST(CApiTest, ALongIpmSessionFindsACheaperOrdering) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_THREADSAFE_METIS();
    const LowerCsc a = grid_flow_kkt(18);
    smf_ipm_control_t ctrl;
    smf_ipm_default_control(&ctrl);
    ctrl.num_threads = 1;
    smf_ipm_info_t info;
    std::memset(&info, 0, sizeof(info));
    info.struct_size = static_cast<int>(sizeof(info));
    smf_ipm_session_t session = nullptr;
    ASSERT_EQ(smf_ipm_create(&session), SMF_OK);
    ASSERT_EQ(smf_ipm_analyse(session, a.n, a.col_ptr.data(), a.row_idx.data(), nullptr, &ctrl, &info), SMF_OK);
    double first = 0.0;
    int switched = 0;
    for (int k = 1; k <= 80; ++k) {
        ASSERT_EQ(smf_ipm_factor(session, SMF_INDEF, a.values.data(), &ctrl, &info, nullptr), SMF_OK);
        ASSERT_EQ(info.num_neg, 18 * 18 * 18 - 1);
        const double flops = static_cast<double>(info.num_flops);
        if (k == 1) first = flops;
        if (k <= 50) {
            ASSERT_EQ(flops, first) << k;
        }
        if (switched == 0 && flops != first) switched = k;
        if (switched > 0) {
            ASSERT_LT(flops, 0.7 * first) << k;
        }
    }
    EXPECT_GT(switched, 50);
    std::vector<double> x(static_cast<std::size_t>(a.n), 1.0), r(x);
    ASSERT_EQ(smf_ipm_solve(session, 0, 1, x.data(), a.n, &ctrl, &info), SMF_OK);
    for (int j = 0; j < a.n; ++j)
        for (int q = a.col_ptr[static_cast<std::size_t>(j)]; q < a.col_ptr[static_cast<std::size_t>(j) + 1]; ++q) {
            const int i = a.row_idx[static_cast<std::size_t>(q)];
            const double v = a.values[static_cast<std::size_t>(q)];
            r[static_cast<std::size_t>(i)] -= v * x[static_cast<std::size_t>(j)];
            if (i != j) r[static_cast<std::size_t>(j)] -= v * x[static_cast<std::size_t>(i)];
        }
    for (const double v : r) ASSERT_LT(std::abs(v), 1e-8);
    smf_ipm_free(&session);
}

// The same choice in a Solver, and what it depends on: deterministic mode has
// one ordering at every thread count, and a single factorization does not
// repay the dissection.
TEST(CApiTest, ATrajectoryIsSplitOnlyWhereThreadsMayChangeTheOrdering) {
    SMF_NEEDS_AMD();
    SMF_NEEDS_METIS();
    const LowerCsc a = dynamics_kkt(3000);
    smf::CscLower m;
    m.n = a.n;
    m.col_ptr.assign(a.col_ptr.begin(), a.col_ptr.end());
    m.row_idx.assign(a.row_idx.begin(), a.row_idx.end());
    m.values = a.values;
    smf::Control ctrl;
    ctrl.matrix_type = smf::MatrixType::RealSymmetricIndefinite;
    ctrl.ordering = smf::OrderingMethod::AutoParallel;
    ctrl.pivot_u = 1e-8;
    ctrl.expected_refactors = 25;
    const auto order = [&] {
        smf::Info info;
        smf::Solver solver;
        const auto ak = solver.analyse(m, ctrl, info);
        return ak ? std::vector<smf::Int>(ak->perm.begin(), ak->perm.end()) : std::vector<smf::Int>();
    };
    ctrl.num_threads = 1;
    const auto serial = order();
    ASSERT_EQ(static_cast<int>(serial.size()), a.n);
    ctrl.num_threads = 8;
    const auto split = order();
    EXPECT_EQ(split != serial, !smf::deterministic_mode(ctrl));
    EXPECT_EQ(order(), split);
    ctrl.expected_refactors = 1;
    EXPECT_EQ(order(), serial);
    ctrl.expected_refactors = 25;
    ctrl.auto_threads = false;
    EXPECT_EQ(order(), serial);
    ctrl.auto_threads = true;
    ctrl.deterministic = true;
    const auto deterministic = order();
    ctrl.num_threads = 1;
    EXPECT_EQ(order(), deterministic);
}

/* =========================================================================
 * Access to the factors (smf_ipm_get_pivots, smf_ipm_set_d, half solves,
 * smf_ipm_solve_forward_sparse, smf_ipm_solve_fredholm)
 * ========================================================================= */

namespace {

/* A symmetric matrix as its lower triangle, sorted CSC. */
struct Lower {
    int n = 0;
    std::vector<int> col_ptr{0}, row_idx;
    std::vector<double> vals;
    void entry(int row, double v) { row_idx.push_back(row); vals.push_back(v); }
    void end_column() { col_ptr.push_back(static_cast<int>(row_idx.size())); ++n; }
    std::vector<double> times(const std::vector<double>& x) const {
        std::vector<double> y(x.size(), 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = col_ptr[static_cast<std::size_t>(j)]; p < col_ptr[static_cast<std::size_t>(j) + 1]; ++p) {
                const std::size_t i = static_cast<std::size_t>(row_idx[static_cast<std::size_t>(p)]);
                const std::size_t uj = static_cast<std::size_t>(j);
                const double v = vals[static_cast<std::size_t>(p)];
                y[i] += v * x[uj];
                if (i != uj) y[uj] += v * x[i];
            }
        return y;
    }
};

/* [H J^T; J 0]: H a k x k grid with diagonal entries of both signs, one
 * constraint per row of the grid. dependent: the last constraint repeats the
 * first. spread: a badly scaled matrix. */
Lower grid_kkt(int k, bool dependent, bool spread) {
    Lower a;
    const int nv = k * k;
    std::vector<double> s(static_cast<std::size_t>(nv + k), 1.0);
    if (spread)
        for (std::size_t i = 0; i < s.size(); ++i) s[i] = std::pow(10.0, static_cast<double>((i * 7) % 5) - 2.0);
    const auto put = [&](int i, int j, double v) { a.entry(i, v * s[static_cast<std::size_t>(i)] * s[static_cast<std::size_t>(j)]); };
    for (int j = 0; j < nv; ++j) {
        const int r = j / k, c = j % k;
        put(j, j, j % 5 == 0 ? 0.0 : (j % 3 == 0 ? -2.5 : 4.0) + 0.01 * (j % 11));
        if (c + 1 < k) put(j + 1, j, -1.0);
        if (r + 1 < k) put(j + k, j, -1.0 - 0.1 * (j % 4));
        const double v = 1.0 + 0.2 * (j % 3);
        if (!(dependent && r == k - 1)) put(nv + r, j, v);
        if (dependent && r == 0) put(nv + k - 1, j, v);
        a.end_column();
    }
    for (int j = nv; j < nv + k; ++j) {
        a.entry(j, 0.0);
        a.end_column();
    }
    return a;
}

std::vector<double> random_vector(int n, unsigned seed) {
    std::mt19937 gen(seed);
    std::vector<double> x(static_cast<std::size_t>(n));
    for (double& v : x) v = static_cast<double>(gen()) / 2147483648.0 - 1.0;
    return x;
}

double largest(const std::vector<double>& x) {
    double m = 0.0;
    for (const double v : x) {
        EXPECT_TRUE(std::isfinite(v)); /* std::max would drop a NaN */
        m = std::max(m, std::abs(v));
    }
    return m;
}

void expect_close(const std::vector<double>& a, const std::vector<double>& b, double tol) {
    ASSERT_EQ(a.size(), b.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i])) << "entry " << i;
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    EXPECT_LE(worst, tol * std::max(largest(b), 1e-300));
}

struct Pivots {
    std::vector<int> order, slot, kind;
    std::vector<double> d;
};

struct Session {
    smf_ipm_session_t s = nullptr;
    smf_ipm_control_t ctrl;
    smf_ipm_info_t info;
    int n = 0;
    Session() {
        smf_ipm_default_control(&ctrl);
        ctrl.u = 0.01;
        ctrl.num_threads = 1;
        EXPECT_EQ(smf_ipm_create(&s), SMF_OK);
    }
    ~Session() { smf_ipm_free(&s); }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    int factor(const Lower& a, int mtype = SMF_INDEF, double* scale = nullptr) {
        n = a.n;
        EXPECT_EQ(smf_ipm_analyse(s, n, a.col_ptr.data(), a.row_idx.data(), a.vals.data(), &ctrl, &info), SMF_OK);
        return smf_ipm_factor(s, mtype, a.vals.data(), &ctrl, &info, scale);
    }
    std::vector<double> solve(int job, std::vector<double> b) {
        const int nrhs = static_cast<int>(b.size()) / n;
        EXPECT_EQ(smf_ipm_solve(s, job, nrhs, b.data(), n, nullptr, nullptr), SMF_OK);
        return b;
    }
    Pivots pivots() {
        const std::size_t m = static_cast<std::size_t>(n);
        Pivots p{std::vector<int>(m), std::vector<int>(m), std::vector<int>(m), std::vector<double>(2 * m)};
        EXPECT_EQ(smf_ipm_get_pivots(s, p.order.data(), p.slot.data(), p.kind.data(), p.d.data()), SMF_OK);
        return p;
    }
};

/* D^-1 x for x by slots, from the pivot list alone. */
std::vector<double> divide_by(const Pivots& p, std::vector<double> x) {
    for (std::size_t k = 0; k < p.kind.size(); ++k) {
        double& a = x[static_cast<std::size_t>(p.slot[k])];
        if (p.kind[k] == 1) a = p.d[2 * k] == 0.0 ? 0.0 : a / p.d[2 * k];
        if (p.kind[k] != 2) continue;
        double& b = x[static_cast<std::size_t>(p.slot[k + 1])];
        const double d00 = p.d[2 * k], d10 = p.d[2 * k + 1], d11 = p.d[2 * k + 2], det = d00 * d11 - d10 * d10;
        const double y0 = (d11 * a - d10 * b) / det;
        b = (d00 * b - d10 * a) / det;
        a = y0;
    }
    return x;
}

struct AccessCase {
    std::string name;
    Lower a;
    int mtype, scaling, threads;
};

std::vector<AccessCase> access_cases() {
    std::vector<AccessCase> cases;
    for (const int scaling : {SMF_SCALE_NONE, SMF_SCALE_MATCHING, SMF_SCALE_EQUILIBRATION, SMF_SCALE_AUTO})
        for (const int threads : {1, 8}) {
            const std::string how = ", scaling " + std::to_string(scaling) + ", threads " + std::to_string(threads);
            cases.push_back({"KKT" + how, grid_kkt(12, false, false), SMF_INDEF, scaling, threads});
            cases.push_back({"spread KKT" + how, grid_kkt(12, false, true), SMF_INDEF, scaling, threads});
        }
    cases.push_back({"large KKT, threads 1", grid_kkt(110, false, false), SMF_INDEF, SMF_SCALE_MATCHING, 1});
    cases.push_back({"large KKT, threads 8", grid_kkt(110, false, false), SMF_INDEF, SMF_SCALE_MATCHING, 8});
    for (const int reach : {1, 30}) { /* a band, and a matrix that is none */
        Lower a;
        const int n = 300;
        for (int j = 0; j < n; ++j) {
            a.entry(j, 5.0 + 0.01 * j);
            if (j + 1 < n) a.entry(j + 1, -1.0);
            if (reach > 1 && j + 1 < (j * 37) % n) a.entry((j * 37) % n, 0.5);
            a.end_column();
        }
        cases.push_back({"positive definite, reach " + std::to_string(reach), a, SMF_POSDEF, SMF_SCALE_NONE, 1});
    }
    return cases;
}

} // namespace

TEST(CApiFactorAccess, PivotsAreTheFactorsD) {
    int two = 0, delays = 0;
    for (const AccessCase& c : access_cases()) {
        SCOPED_TRACE(c.name);
        Session s;
        s.ctrl.scaling = c.scaling;
        s.ctrl.num_threads = c.threads;
        ASSERT_EQ(s.factor(c.a, c.mtype), SMF_OK);
        const Pivots p = s.pivots();
        two += s.info.num_two;
        delays += s.info.num_delay;
        std::vector<char> row(p.order.size(), 0), slot(p.order.size(), 0);
        int pos = 0, neg = 0, blocks = 0;
        for (std::size_t k = 0; k < p.order.size(); ++k) {
            ASSERT_TRUE(p.order[k] >= 0 && p.order[k] < s.n && p.slot[k] >= 0 && p.slot[k] < s.n);
            row[static_cast<std::size_t>(p.order[k])] = slot[static_cast<std::size_t>(p.slot[k])] = 1;
            if (p.kind[k] == 1) ++(p.d[2 * k] > 0.0 ? pos : neg);
            if (p.kind[k] != 2) {
                EXPECT_EQ(p.d[2 * k + 1], 0.0);
                continue;
            }
            ASSERT_LT(k + 1, p.order.size());
            EXPECT_EQ(p.kind[k + 1], -2);
            const double det = p.d[2 * k] * p.d[2 * k + 2] - p.d[2 * k + 1] * p.d[2 * k + 1];
            pos += det < 0.0 ? 1 : (p.d[2 * k] > 0.0 ? 2 : 0);
            neg += det < 0.0 ? 1 : (p.d[2 * k] > 0.0 ? 0 : 2);
            ++blocks;
        }
        EXPECT_EQ(std::count(row.begin(), row.end(), 1), s.n);
        EXPECT_EQ(std::count(slot.begin(), slot.end(), 1), s.n);
        EXPECT_EQ(pos, s.info.num_pos);
        EXPECT_EQ(neg, s.info.num_neg);
        EXPECT_EQ(blocks, s.info.num_two);
        const std::vector<double> b = random_vector(s.n, 1);
        const std::vector<double> y = s.solve(SMF_SOLVE_FORWARD, b);
        expect_close(s.solve(SMF_SOLVE_DIAGONAL, y), divide_by(p, y), 1e-12);
        expect_close(s.solve(SMF_SOLVE_BACKWARD, divide_by(p, y)), s.solve(SMF_SOLVE_FULL, b), 1e-7);
    }
    EXPECT_GT(two, 0);
    EXPECT_GT(delays, 0);
}

TEST(CApiFactorAccess, SparseForwardMatchesDense) {
    for (const AccessCase& c : access_cases()) {
        SCOPED_TRACE(c.name);
        Session s;
        s.ctrl.scaling = c.scaling;
        s.ctrl.num_threads = c.threads;
        for (int refactor = 0; refactor < 2; ++refactor) {
            ASSERT_EQ(s.factor(c.a, c.mtype), SMF_OK);
            const Pivots p = s.pivots();
            std::vector<int> position(p.order.size());
            for (std::size_t k = 0; k < p.order.size(); ++k)
                position[static_cast<std::size_t>(p.slot[k])] = static_cast<int>(k) - (p.kind[k] == -2 ? 1 : 0);
            std::vector<int> x_slot(p.order.size());
            std::vector<double> x_val(p.order.size());
            for (std::size_t k = 0; k < p.order.size(); k += 1 + p.order.size() / 40) {
                /* A single nonzero, then three with a duplicate. */
                const int i = p.order[k], i2 = (i * 31 + 7) % s.n;
                for (const std::vector<int>& rows : {std::vector<int>{i}, std::vector<int>{i2, i, i2}}) {
                    std::vector<double> val(rows.size()), b(p.order.size(), 0.0), x(p.order.size(), 0.0);
                    for (std::size_t t = 0; t < rows.size(); ++t) {
                        val[t] = 1.0 + static_cast<double>(t);
                        b[static_cast<std::size_t>(rows[t])] += val[t];
                    }
                    int nx = -1;
                    ASSERT_EQ(smf_ipm_solve_forward_sparse(s.s, static_cast<int>(rows.size()), rows.data(), val.data(),
                                                           &nx, x_slot.data(), x_val.data()), SMF_OK);
                    for (int t = 0; t < nx; ++t) {
                        const std::size_t at = static_cast<std::size_t>(x_slot[static_cast<std::size_t>(t)]);
                        EXPECT_EQ(x[at], 0.0);
                        x[at] = x_val[static_cast<std::size_t>(t)];
                        /* L is lower triangular in the pivots' order. */
                        if (rows.size() == 1) {
                            EXPECT_GE(position[at], static_cast<int>(k) - (p.kind[k] == -2 ? 1 : 0));
                        }
                    }
                    expect_close(x, s.solve(SMF_SOLVE_FORWARD, b), 1e-12);
                }
            }
            int nx = -1;
            EXPECT_EQ(smf_ipm_solve_forward_sparse(s.s, 0, nullptr, nullptr, &nx, x_slot.data(), x_val.data()), SMF_OK);
            EXPECT_EQ(nx, 0);
            const int out = s.n;
            const double one = 1.0;
            EXPECT_EQ(smf_ipm_solve_forward_sparse(s.s, 1, &out, &one, &nx, x_slot.data(), x_val.data()),
                      SMF_ERR_INVALID_ARG);
        }
    }
}

TEST(CApiFactorAccess, ReplacedDIsUsedByEverySolve) {
    int nearly_singular = 0;
    for (const AccessCase& c : access_cases()) {
        SCOPED_TRACE(c.name);
        Session s;
        s.ctrl.scaling = c.scaling;
        s.ctrl.num_threads = c.threads;
        ASSERT_EQ(s.factor(c.a, c.mtype), SMF_OK);
        Pivots p = s.pivots();
        if (c.mtype == SMF_POSDEF) {
            EXPECT_EQ(smf_ipm_set_d(s.s, p.d.data()), SMF_ERR_INVALID_ARG);
            const std::vector<double> b = random_vector(s.n, 2);
            expect_close(s.solve(SMF_SOLVE_HALF_BACKWARD, s.solve(SMF_SOLVE_HALF_FORWARD, b)),
                         s.solve(SMF_SOLVE_FULL, b), 1e-12);
            continue;
        }
        std::vector<double> b1 = random_vector(s.n, 2), b5 = random_vector(5 * s.n, 3);
        const std::vector<double> x1 = s.solve(SMF_SOLVE_FULL, b1), x5 = s.solve(SMF_SOLVE_FULL, b5);

        /* Not positive definite yet: the half solves refuse, b unchanged. */
        std::vector<double> kept = b1;
        EXPECT_EQ(smf_ipm_solve(s.s, SMF_SOLVE_HALF_FORWARD, 1, kept.data(), s.n, nullptr, nullptr),
                  SMF_ERR_WRONG_INERTIA);
        EXPECT_EQ(kept, b1);

        /* 4 D: a quarter of the solution. */
        std::vector<double> d4 = p.d;
        for (double& v : d4) v *= 4.0;
        ASSERT_EQ(smf_ipm_set_d(s.s, d4.data()), SMF_OK);
        EXPECT_EQ(s.pivots().d, d4);
        const auto quarter = [](std::vector<double> x) { for (double& v : x) v *= 0.25; return x; };
        expect_close(s.solve(SMF_SOLVE_FULL, b1), quarter(x1), 1e-12);
        expect_close(s.solve(SMF_SOLVE_FULL, b5), quarter(x5), 1e-12);

        /* Another D, positive definite: every solve agrees with it. */
        for (std::size_t k = 0; k < p.kind.size(); ++k) {
            const double off = p.kind[k] == 2 ? std::abs(p.d[2 * k + 1]) : (p.kind[k] == -2 ? std::abs(p.d[2 * k - 1]) : 0.0);
            p.d[2 * k] = std::abs(p.d[2 * k]) + 1.5 * off + 0.5;
        }
        /* A 2x2 pivot one rounding error from singular: [2 2; 2 2 -+ ulp]. */
        for (std::size_t k = 0; k < p.kind.size(); ++k) {
            if (p.kind[k] != 2) continue;
            for (const double last : {std::nextafter(2.0, 0.0), std::nextafter(2.0, 3.0)}) {
                std::vector<double> d = p.d, x = b1;
                d[2 * k] = d[2 * k + 1] = 2.0;
                d[2 * k + 2] = last;
                ASSERT_EQ(smf_ipm_set_d(s.s, d.data()), SMF_OK);
                for (const int job : {SMF_SOLVE_HALF_FORWARD, SMF_SOLVE_HALF_BACKWARD})
                    EXPECT_EQ(smf_ipm_solve(s.s, job, 1, x.data(), s.n, nullptr, nullptr),
                              last < 2.0 ? SMF_ERR_WRONG_INERTIA : SMF_OK);
            }
            ++nearly_singular;
            break;
        }
        ASSERT_EQ(smf_ipm_set_d(s.s, p.d.data()), SMF_OK);
        for (const std::vector<double>& b : {b1, b5}) {
            const std::vector<double> full = s.solve(SMF_SOLVE_FULL, b), y = s.solve(SMF_SOLVE_FORWARD, b);
            expect_close(s.solve(SMF_SOLVE_BACKWARD, s.solve(SMF_SOLVE_DIAGONAL, y)), full, 1e-10);
            expect_close(s.solve(SMF_SOLVE_HALF_BACKWARD, s.solve(SMF_SOLVE_HALF_FORWARD, b)), full, 1e-10);
            if (b.size() == b1.size()) {
                expect_close(s.solve(SMF_SOLVE_BACKWARD, divide_by(p, y)), full, 1e-10);
            }
        }

        /* Refused, and nothing changed. */
        const std::vector<double> before = s.solve(SMF_SOLVE_FULL, b1);
        std::vector<double> bad = p.d;
        bad[0] = std::nan("");
        EXPECT_EQ(smf_ipm_set_d(s.s, bad.data()), SMF_ERR_INVALID_ARG);
        for (std::size_t k = 0; k < p.kind.size(); ++k) {
            bad = p.d;
            if (p.kind[k] == 2) bad[2 * k] = bad[2 * k + 1] = bad[2 * k + 2] = 1.0;
            else bad[2 * k + 1] = 1.0;
            if (k % (1 + p.kind.size() / 50) == 0) {
                EXPECT_EQ(smf_ipm_set_d(s.s, bad.data()), SMF_ERR_INVALID_ARG);
            }
        }
        /* Solves on several threads differ in the last bits between runs. */
        expect_close(s.solve(SMF_SOLVE_FULL, b1), before, c.threads == 1 ? 0.0 : 1e-9);

        /* The next factorization has its own D. */
        ASSERT_EQ(smf_ipm_factor(s.s, c.mtype, c.a.vals.data(), &s.ctrl, &s.info, nullptr), SMF_OK);
        expect_close(s.solve(SMF_SOLVE_FULL, b1), x1, 1e-9);
    }
    EXPECT_GT(nearly_singular, 0);
}

TEST(CApiFactorAccess, FredholmRefusesWhatIsNotFinite) {
    Lower a; /* diag(1, 0) */
    a.entry(0, 1.0);
    a.end_column();
    a.entry(1, 0.0);
    a.end_column();
    Session s;
    s.ctrl.scaling = SMF_SCALE_NONE;
    s.ctrl.keep_scale = 1;
    double scale[] = {1.0, 2.0};
    ASSERT_EQ(s.factor(a, SMF_INDEF, scale), SMF_ERR_SINGULAR);
    int consistent = -1;
    std::vector<double> x = {1.0, 1e307};
    ASSERT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), 0.0, &consistent), SMF_OK);
    EXPECT_EQ(consistent, 0);
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    /* The first is finite, and the scale factor 2 takes it to infinity. */
    for (const std::vector<double>& b : {std::vector<double>{1.0, 1e308}, {1.0, inf}, {1.0, nan}, {nan, 1.0}}) {
        x = b;
        EXPECT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), 0.0, &consistent), SMF_ERR_INVALID_ARG);
        EXPECT_EQ(std::memcmp(x.data(), b.data(), 2 * sizeof(double)), 0);
    }
}

TEST(CApiFactorAccess, FredholmAlternative) {
    for (const int scaling : {SMF_SCALE_NONE, SMF_SCALE_MATCHING, SMF_SCALE_EQUILIBRATION})
        for (const bool singular : {true, false}) {
            SCOPED_TRACE("scaling " + std::to_string(scaling) + (singular ? ", singular" : ", regular"));
            const Lower a = grid_kkt(12, singular, false);
            Session s;
            s.ctrl.scaling = scaling;
            s.ctrl.zero_pivot_tol = 1e-13;
            ASSERT_EQ(s.factor(a), singular ? SMF_ERR_SINGULAR : SMF_OK);
            EXPECT_EQ(s.info.num_zero, singular ? 1 : 0);

            const std::vector<double> in_range = a.times(random_vector(s.n, 4));
            std::vector<double> x = in_range;
            int consistent = -1;
            ASSERT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), 0.0, &consistent), SMF_OK);
            EXPECT_EQ(consistent, 1);
            expect_close(a.times(x), in_range, 1e-9);

            const std::vector<double> b = random_vector(s.n, 5);
            x = b;
            ASSERT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), 0.0, &consistent), SMF_OK);
            EXPECT_EQ(consistent, singular ? 0 : 1);
            if (!singular) {
                expect_close(a.times(x), b, 1e-9);
                continue;
            }
            double btx = 0.0;
            for (std::size_t i = 0; i < x.size(); ++i) btx += b[i] * x[i];
            EXPECT_GT(btx, 1e-6 * largest(x));
            EXPECT_LE(largest(a.times(x)), 1e-10 * largest(x));
        }
}

/* scale[] with SMF_SCALE_NONE: S A S is factorized and solves apply S. */
/* A zero pivot is a pivot like any other: listed, replaceable, and no obstacle
 * to the forward solves. */
TEST(CApiFactorAccess, SingularFactor) {
    for (const int k : {12, 60})
        for (const int threads : {1, 8})
            for (const int scaling : {SMF_SCALE_NONE, SMF_SCALE_MATCHING, SMF_SCALE_EQUILIBRATION}) {
                SCOPED_TRACE("grid " + std::to_string(k) + ", threads " + std::to_string(threads) + ", scaling " +
                             std::to_string(scaling));
                const Lower a = grid_kkt(k, true, false);
                Session s;
                s.ctrl.scaling = scaling;
                s.ctrl.num_threads = threads;
                s.ctrl.zero_pivot_tol = 1e-13;
                ASSERT_EQ(s.factor(a), SMF_ERR_SINGULAR);
                ASSERT_EQ(s.info.num_zero, 1);
                Pivots p = s.pivots();
                std::vector<std::size_t> zero;
                for (std::size_t i = 0; i < p.kind.size(); ++i)
                    if (p.kind[i] == 1 && p.d[2 * i] == 0.0) zero.push_back(i);
                ASSERT_EQ(zero.size(), std::size_t{1});

                for (std::size_t t = 0; t < p.order.size(); t += 1 + p.order.size() / 20) {
                    std::vector<double> b(p.order.size(), 0.0), x(p.order.size(), 0.0), x_val(p.order.size());
                    std::vector<int> x_slot(p.order.size());
                    b[static_cast<std::size_t>(p.order[t])] = 1.0;
                    const double one = 1.0;
                    int nx = -1;
                    ASSERT_EQ(smf_ipm_solve_forward_sparse(s.s, 1, &p.order[t], &one, &nx, x_slot.data(), x_val.data()),
                              SMF_OK);
                    for (int i = 0; i < nx; ++i)
                        x[static_cast<std::size_t>(x_slot[static_cast<std::size_t>(i)])] = x_val[static_cast<std::size_t>(i)];
                    expect_close(x, s.solve(SMF_SOLVE_FORWARD, b), 1e-12);
                }

                /* The same D again changes nothing, the zero included. */
                const std::vector<double> in_range = a.times(random_vector(s.n, 7));
                const std::vector<double> x0 = s.solve(SMF_SOLVE_FULL, in_range);
                expect_close(a.times(x0), in_range, 1e-9);
                ASSERT_EQ(smf_ipm_set_d(s.s, p.d.data()), SMF_OK);
                expect_close(a.times(s.solve(SMF_SOLVE_FULL, in_range)), in_range, 1e-9);

                /* Every block positive definite, the zero one too: all solves use it. */
                for (std::size_t i = 0; i < p.kind.size(); ++i) {
                    const double off = p.kind[i] == 2 ? std::abs(p.d[2 * i + 1])
                                                      : (p.kind[i] == -2 ? std::abs(p.d[2 * i - 1]) : 0.0);
                    p.d[2 * i] = std::abs(p.d[2 * i]) + 1.5 * off + 0.5;
                }
                ASSERT_EQ(smf_ipm_set_d(s.s, p.d.data()), SMF_OK);
                const std::vector<double> b = random_vector(s.n, 8), y = s.solve(SMF_SOLVE_FORWARD, b);
                const std::vector<double> full = s.solve(SMF_SOLVE_FULL, b);
                expect_close(s.solve(SMF_SOLVE_BACKWARD, divide_by(p, y)), full, 1e-9);
                expect_close(s.solve(SMF_SOLVE_HALF_BACKWARD, s.solve(SMF_SOLVE_HALF_FORWARD, b)), full, 1e-9);
            }
}

TEST(CApiFactorAccess, CallerScale) {
    Lower diag;
    for (int j = 0; j < 4; ++j) {
        diag.entry(j, j % 2 ? -3.0 : 5.0);
        diag.end_column();
    }
    std::vector<double> scale{2.0, 0.5, 4.0, 3.0};
    const std::vector<double> given = scale;
    {
        Session s;
        s.ctrl.scaling = SMF_SCALE_NONE;
        ASSERT_EQ(s.factor(diag, SMF_INDEF, scale.data()), SMF_OK);
        EXPECT_EQ(scale, given);
        const Pivots p = s.pivots();
        for (std::size_t k = 0; k < 4; ++k) {
            const std::size_t i = static_cast<std::size_t>(p.order[k]);
            EXPECT_DOUBLE_EQ(p.d[2 * k], given[i] * given[i] * diag.vals[i]);
        }
        expect_close(s.solve(SMF_SOLVE_FULL, {5.0, -3.0, 10.0, 3.0}), {1.0, 1.0, 2.0, -1.0}, 1e-15);
    }
    diag.vals[2] = 0.0;
    for (const int keep : {1, 0}) {
        SCOPED_TRACE(keep);
        scale = given;
        Session s;
        s.ctrl.scaling = SMF_SCALE_NONE;
        s.ctrl.keep_scale = keep;
        EXPECT_EQ(s.factor(diag, SMF_INDEF, scale.data()), SMF_ERR_SINGULAR);
        EXPECT_EQ(s.info.num_zero, 1);
        EXPECT_EQ(scale == given, keep == 1);
    }
}

TEST(CApiFactorAccess, PredictionsAndRefusals) {
    const Lower a = grid_kkt(12, false, false);
    Session s;
    std::vector<double> d(2 * static_cast<std::size_t>(a.n));
    std::vector<double> x(static_cast<std::size_t>(a.n), 1.0);
    int consistent = 0;
    EXPECT_EQ(smf_ipm_get_pivots(s.s, nullptr, nullptr, nullptr, d.data()), SMF_ERR_INVALID_ARG);
    ASSERT_EQ(smf_ipm_analyse(s.s, a.n, a.col_ptr.data(), a.row_idx.data(), nullptr, &s.ctrl, &s.info), SMF_OK);
    EXPECT_EQ(s.info.predicted_factor, 0.0); /* deferred */
    EXPECT_EQ(smf_ipm_get_pivots(s.s, nullptr, nullptr, nullptr, d.data()), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_ipm_set_d(s.s, d.data()), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), 0.0, &consistent), SMF_ERR_INVALID_ARG);
    ASSERT_EQ(s.factor(a), SMF_OK);
    EXPECT_GE(s.info.predicted_factor, static_cast<double>(a.n));
    EXPECT_GT(s.info.predicted_flops, 0.0);
    EXPECT_EQ(smf_ipm_get_pivots(s.s, nullptr, nullptr, nullptr, nullptr), SMF_OK);
    EXPECT_EQ(smf_ipm_solve_fredholm(s.s, x.data(), -1.0, &consistent), SMF_ERR_INVALID_ARG);
}

/* Slack elimination leaves the factor of a smaller matrix: refused. */
TEST(CApiFactorAccess, SlackReducedFactorIsRefused) {
    /* min over (x, s): each constraint row couples one slack. */
    Lower a;
    const int m = 200;
    for (int j = 0; j < m; ++j) { a.entry(j, 2.0); if (j + 1 < m) a.entry(j + 1, -0.5); a.entry(2 * m + j, 1.0); a.end_column(); }
    for (int j = 0; j < m; ++j) { a.entry(m + j, 3.0 + j); a.entry(2 * m + j, -1.0); a.end_column(); }
    for (int j = 0; j < m; ++j) { a.entry(2 * m + j, 0.0); a.end_column(); }
    Session s;
    s.ctrl.slack_elimination = SMF_SLACK_ON;
    s.ctrl.u = 1e-8; /* not used above 1e-6 */
    ASSERT_EQ(s.factor(a), SMF_OK);
    std::vector<int> order(static_cast<std::size_t>(a.n));
    EXPECT_EQ(smf_ipm_get_pivots(s.s, order.data(), nullptr, nullptr, nullptr), SMF_ERR_INVALID_ARG);
    std::vector<double> x(static_cast<std::size_t>(a.n), 1.0);
    EXPECT_EQ(smf_ipm_solve(s.s, SMF_SOLVE_HALF_FORWARD, 1, x.data(), a.n, nullptr, nullptr), SMF_ERR_INVALID_ARG);
}

/* A pattern in 64-bit integers gives the 32-bit call's factor. */
TEST(CApiTest, IpmSessionAnalyse64) {
    const Lower a = grid_kkt(12, false, false);
    const std::vector<int64_t> cp(a.col_ptr.begin(), a.col_ptr.end()), ri(a.row_idx.begin(), a.row_idx.end());
    std::vector<int> perm(static_cast<std::size_t>(a.n));
    for (int k = 0; k < a.n; ++k) perm[static_cast<std::size_t>(k)] = a.n - 1 - k;
    const std::vector<int64_t> perm64(perm.begin(), perm.end());
    const std::vector<double> b = random_vector(a.n, 6);
    for (const bool user_order : {false, true}) {
        SCOPED_TRACE(user_order);
        Session wide, narrow;
        wide.n = narrow.n = a.n;
        ASSERT_EQ(smf_ipm_analyse_64(wide.s, a.n, cp.data(), ri.data(), a.vals.data(),
                                     user_order ? perm64.data() : nullptr, &wide.ctrl, &wide.info), SMF_OK);
        ASSERT_EQ(user_order ? smf_ipm_analyse_user_order(narrow.s, a.n, a.col_ptr.data(), a.row_idx.data(),
                                                          a.vals.data(), perm.data(), &narrow.ctrl, &narrow.info)
                             : smf_ipm_analyse(narrow.s, a.n, a.col_ptr.data(), a.row_idx.data(), a.vals.data(),
                                               &narrow.ctrl, &narrow.info), SMF_OK);
        for (Session* s : {&wide, &narrow})
            ASSERT_EQ(smf_ipm_factor(s->s, SMF_INDEF, a.vals.data(), &s->ctrl, &s->info, nullptr), SMF_OK);
        EXPECT_EQ(wide.info.num_factor, narrow.info.num_factor);
        EXPECT_EQ(wide.pivots().order, narrow.pivots().order);
        EXPECT_EQ(wide.solve(SMF_SOLVE_FULL, b), narrow.solve(SMF_SOLVE_FULL, b));
    }

    Session s;
    const auto analyse = [&](int64_t n, const std::vector<int64_t>& c, const std::vector<int64_t>& r,
                             const int64_t* p = nullptr) {
        const int rc = smf_ipm_analyse_64(s.s, n, c.data(), r.data(), nullptr, p, &s.ctrl, &s.info);
        EXPECT_EQ(s.info.status, rc);
        return rc;
    };
    const int64_t big = int64_t{1} << 31;
    EXPECT_EQ(analyse(big, {0}, {0}), SMF_ERR_TOO_LARGE);
    EXPECT_EQ(analyse(1, {0, big + 1}, {0}), SMF_ERR_TOO_LARGE);
    EXPECT_EQ(analyse(1, {0, big / 2}, {0}), SMF_ERR_TOO_LARGE);
    /* Values that would be valid after losing their upper half. */
    EXPECT_EQ(analyse(2, {0, 1, 2}, {0, 1 + 2 * big}), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(analyse(2, {0, 1 + 2 * big, 2}, {0, 1}), SMF_ERR_INVALID_ARG);
    const std::vector<int64_t> bad_perm{0, 1 + 2 * big};
    EXPECT_EQ(analyse(2, {0, 1, 2}, {0, 1}, bad_perm.data()), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(analyse(0, {0}, {0}), SMF_ERR_INVALID_ARG);
    EXPECT_EQ(analyse(2, {0, 1, 2}, {0, 1}), SMF_OK);
}
