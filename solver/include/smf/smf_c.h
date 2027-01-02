/**
 * @file smf_c.h
 * @brief Pure C ABI for the smf sparse symmetric solver.
 *
 * Provides two layers:
 *  1. Simple handle API (smf_analyse / smf_factor / smf_solve / smf_inertia)
 *     for one-off sparse symmetric solves.
 *  2. Versioned interior-point session API (smf_ipm_*) backed by
 *     smf::IpmSession, designed for direct integration with IPOPT
 *     (linear_solver=smf), MadNLP, CasADi, Julia, and Python bindings.
 *
 * All integer indices are 0-based.  All dense arrays are column-major.
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* -------------------------------------------------------------------------
 * Symbol visibility / DLL export
 * ------------------------------------------------------------------------- */
#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(SMF_C_EXPORTS)
#    define SMF_C_API __declspec(dllexport)
#  elif defined(SMF_C_SHARED)
#    define SMF_C_API __declspec(dllimport)
#  else
#    define SMF_C_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define SMF_C_API __attribute__((visibility("default")))
#else
#  define SMF_C_API
#endif

/**
 * Current C ABI version (bumped only on breaking struct/signature changes).
 *
 * ABI stability policy:
 *  - Patch releases (0.x.y) are strictly binary- and source-compatible with
 *    earlier 0.x.* releases (additive-only, guarded by SOVERSION 1, the
 *    smf_c.map symbol export list, and struct_size fields on control/info
 *    structs).
 *  - Pre-1.0 minor releases (0.x.0) may make ABI changes when necessary and
 *    will bump SMF_C_ABI_VERSION / SOVERSION if any exported symbol or layout
 *    changes incompatibly.
 */
#define SMF_C_ABI_VERSION 1

/* -------------------------------------------------------------------------
 * Version & build introspection
 * ------------------------------------------------------------------------- */

/** Returns SMF_C_ABI_VERSION that this library was compiled with. */
SMF_C_API int smf_c_abi_version(void);

/** Returns a static null-terminated library version string (e.g. "0.2.1"). */
SMF_C_API const char* smf_version(void);

/** Returns a static null-terminated BLAS backend string (e.g. "openblas", "mkl"). */
SMF_C_API const char* smf_blas_backend(void);

/* -------------------------------------------------------------------------
 * Opaque handles
 * ------------------------------------------------------------------------- */

/** Opaque handle returned by smf_analyse(). */
typedef struct smf_analysis_s* smf_analysis_t;

/** Opaque handle returned by smf_factor(). */
typedef struct smf_factor_s*   smf_factor_t;

/** Opaque handle returned by smf_ipm_create() for repeated KKT solves. */
typedef struct smf_ipm_session_s* smf_ipm_session_t;

/* -------------------------------------------------------------------------
 * Error codes  (match smf::ErrorCode integer values where applicable)
 * ------------------------------------------------------------------------- */

#define SMF_OK                   0   /**< Success                                          */
#define SMF_ERR_INVALID_ARG      1   /**< Null pointer or bad argument                     */
#define SMF_ERR_SINGULAR         2   /**< Singular matrix; smf_factor: also not positive definite,
                                          smf_ipm_factor: the factor is usable (see there) */
#define SMF_ERR_INTERNAL         3   /**< Unexpected internal error                        */
#define SMF_ERR_WRONG_INERTIA    4   /**< Factor aborted early after exceeding target negs;
                                          SMF_SOLVE_HALF_*: D is not positive definite     */
#define SMF_ERR_INEXACT_INERTIA  5   /**< Static pivot perturbed inertia; regularize       */
#define SMF_ERR_TOO_LARGE        6   /**< smf_ipm_analyse_64: beyond the limits given there */

/* -------------------------------------------------------------------------
 * Matrix type  (passed to smf_factor / smf_ipm_factor)
 * ------------------------------------------------------------------------- */

#define SMF_POSDEF    0   /**< Real symmetric positive-definite */
#define SMF_INDEF     1   /**< Real symmetric indefinite        */

/* -------------------------------------------------------------------------
 * Solve job  (passed to smf_solve / smf_ipm_solve)
 * ------------------------------------------------------------------------- */

#define SMF_SOLVE_FULL     0   /**< Full AX = B solve                       */
#define SMF_SOLVE_FORWARD  1   /**< Forward sweep only   (PLX = SB)         */
#define SMF_SOLVE_DIAGONAL 2   /**< Diagonal solve only  (DX = B)           */
#define SMF_SOLVE_BACKWARD 3   /**< Backward sweep only  ((PL)^T S^{-1}X=B) */
#define SMF_SOLVE_FULL_UNCHECKED 4   /**< smf_solve() only: SMF_SOLVE_FULL without the
                                          accuracy check and without refinement */
/* smf_ipm_solve() only, for a positive definite D = M M^T (M lower triangular
 * within each pivot block, D^(1/2) for 1x1 pivots): */
#define SMF_SOLVE_HALF_FORWARD  5   /**< P L M X = S B: forward, then M^{-1}        */
#define SMF_SOLVE_HALF_BACKWARD 6   /**< (P L M)^T S^{-1} X = B: M^{-T}, then backward */

/* -------------------------------------------------------------------------
 * Pivoting policy  (passed to smf_set_pivoting / smf_ipm_control_t)
 * ------------------------------------------------------------------------- */

#define SMF_PIVOTING_THRESHOLD 0   /**< Default: accurate threshold pivoting   */
#define SMF_PIVOTING_STATIC    1   /**< Opt-in fast mode: static pivoting      */

/* -------------------------------------------------------------------------
 * Ordering / scaling / slack options (smf_ipm_control_t)
 * ------------------------------------------------------------------------- */

#define SMF_ORDER_AUTO     0   /**< AutoParallel (AMD / METIS / ParallelND / Matching) */
#define SMF_ORDER_AMD      1   /**< Approximate Minimum Degree                         */
#define SMF_ORDER_METIS    2   /**< METIS nested dissection                            */
#define SMF_ORDER_MATCHING 3   /**< Matching-based AMD ordering                        */

#define SMF_SCALE_NONE          0   /**< No scaling (or reuse caller-supplied scale[]) */
#define SMF_SCALE_MATCHING      1   /**< MC64-style max-product matching scaling       */
#define SMF_SCALE_EQUILIBRATION 2   /**< Ruiz equilibration scaling                    */
#define SMF_SCALE_AUTO          3   /**< Native smf scale-on-delay / analysis policy   */

#define SMF_SLACK_OFF   0   /**< Disable slack-pair elimination */
#define SMF_SLACK_ON    1   /**< Always try slack-pair elimination when eligible */
#define SMF_SLACK_AUTO  2   /**< Enable when slack pairs exceed share threshold  */

/* -------------------------------------------------------------------------
 * Inertia descriptor
 * ------------------------------------------------------------------------- */

/** Counts of positive, negative, and zero eigenvalues from the last factor. */
typedef struct {
    int pos;   /**< Number of positive eigenvalues */
    int neg;   /**< Number of negative eigenvalues */
    int zero;  /**< Number of zero     eigenvalues */
} smf_inertia_t;

/* -------------------------------------------------------------------------
 * CSC matrix descriptor  (caller owns all arrays; not copied here)
 * ------------------------------------------------------------------------- */

/**
 * Compressed-sparse-column descriptor for a symmetric matrix stored as the
 * *lower triangle* (row_idx[k] >= column index for every entry).
 * All indices are 0-based.
 *
 * Note: For a symmetric matrix, 0-based lower-triangular CSC is identical to
 * 0-based upper-triangular CSR (IPOPT's CSR_Format_0_Offset).
 */
typedef struct {
    int           n;        /**< Matrix order (number of rows/columns)   */
    const int*    col_ptr;  /**< Column pointers, length n+1             */
    const int*    row_idx;  /**< Row indices,    length col_ptr[n]       */
    const double* values;   /**< Numerical values, length col_ptr[n]     */
} smf_csc_t;

/* -------------------------------------------------------------------------
 * Simple C API functions
 * ------------------------------------------------------------------------- */

/** Symbolic analysis. The analysis, its factorizations and their solves run on one thread. */
SMF_C_API int  smf_analyse(const smf_csc_t* csc, smf_analysis_t* out);
/**
 * smf_analyse() for `num_threads` threads, also in the factorizations and
 * solves made from this analysis (they take fewer where a matrix does not repay
 * them). 0: automatic, from SMF_NUM_THREADS, else OMP_NUM_THREADS, else the
 * number of performance cores, read once per process. `mtype` is the
 * SMF_POSDEF or SMF_INDEF that smf_factor() will get: an analysis for
 * SMF_POSDEF skips the steps that only indefinite matrices need. The other
 * type still factors, but possibly slower.
 *
 * Solves of one factor may run concurrently. Factorizations from one analysis
 * may not.
 */
SMF_C_API int  smf_analyse_threads(const smf_csc_t* csc, int mtype, int num_threads, smf_analysis_t* out);
SMF_C_API int  smf_set_pivoting(smf_analysis_t analysis, int pivoting);
/**
 * Accuracy check of full solves (on by default) for the factors made from
 * `analysis` after this call. With it, smf_factor() keeps a copy of the
 * values, and smf_solve(SMF_SOLVE_FULL) computes the backward errors of every
 * right-hand side's solution from one pass over the matrix; a right-hand side
 * that misses normwise 1e-10 or componentwise 1e-8 is refined, the others
 * keep their solution bit for bit. enabled = 0: neither the copy nor the
 * check; only a factor with forced static pivots is refined.
 *
 * Cost: the values copy per factor (one double per matrix entry), a copy of
 * the right-hand sides per solve (n * nrhs doubles) and one pass over the
 * matrix per right-hand side. A right-hand side that misses takes at most 10
 * further solves, each with another pass, on every smf_solve() that misses
 * again. Refinement ends earlier when it makes no progress, but a factor too
 * poor to correct with can use all 10. smf_solve() returns SMF_OK also when
 * the limits are not reached; the solution is then the best one found. Too
 * little memory for the copies or the check skips the check only.
 *
 * A caller that refines the solutions itself should turn the check off, or
 * pass SMF_SOLVE_FULL_UNCHECKED for its correction solves: otherwise every
 * correction is checked and refined as a solution of its own.
 */
SMF_C_API int  smf_set_solve_check(smf_analysis_t analysis, int enabled);
/**
 * Factorize. SMF_POSDEF: a matrix that is not positive definite gives
 * SMF_ERR_SINGULAR and no factor. A positive semidefinite matrix, singular to
 * working precision, gives SMF_OK: its zero pivots are raised to rounding
 * level, and smf_inertia() reports them as zero eigenvalues. Check
 * smf_inertia_t::zero where a singular matrix matters. SMF_INDEF: a singular
 * matrix gives SMF_ERR_SINGULAR and no factor.
 */
SMF_C_API int  smf_factor(smf_analysis_t analysis,
                          const double*  values,
                          int            mtype,
                          smf_factor_t*  out);
SMF_C_API int  smf_solve(smf_analysis_t analysis,
                         smf_factor_t   factor,
                         int            nrhs,
                         double*        rhs,
                         int            job);
/** Inertia of a factor; zero > 0 only for a semidefinite SMF_POSDEF factor. */
SMF_C_API int  smf_inertia(smf_factor_t factor, smf_inertia_t* inertia);
SMF_C_API void smf_free_analysis(smf_analysis_t* handle);
SMF_C_API void smf_free_factor(smf_factor_t* handle);

/* -------------------------------------------------------------------------
 * Interior-point session C API (smf_ipm_*)
 * ------------------------------------------------------------------------- */

/**
 * Control parameters for smf_ipm_* calls.
 * Always initialize with smf_ipm_default_control() before modifying fields.
 */
typedef struct {
    int    abi_version;          /**< Set to SMF_C_ABI_VERSION by default_control   */
    int    struct_size;          /**< Set to sizeof(smf_ipm_control_t)              */
    int    ordering;             /**< SMF_ORDER_* (default: SMF_ORDER_AUTO)         */
    int    scaling;              /**< SMF_SCALE_* (default: SMF_SCALE_AUTO)         */
    int    pivoting;             /**< SMF_PIVOTING_* (default: THRESHOLD)           */
    int    slack_elimination;    /**< SMF_SLACK_* (default: SMF_SLACK_OFF)          */
    int    nemin;                /**< Supernode amalgamation threshold (default: 8) */
    int    num_threads;          /**< 0 = auto (SMF_NUM_THREADS/OMP/P-cores), >=1   */
    int    deterministic;        /**< 0 = default, 1 = bitwise deterministic        */
    int    continue_on_singular; /**< 1 = continue past zero pivots (default: 1). 0: a singular
                                      matrix needs no factor, and SMF_SCALE_MATCHING ends at once
                                      when no permutation gives a zero-free diagonal */
    int    honest_inertia;       /**< 1 = return SMF_ERR_INEXACT_INERTIA if static  */
    int    print_level;          /**< <= 0 silent                                   */
    double u;                    /**< Pivot threshold in [0, 0.5] (default: 1e-8)   */
    double small;                /**< Zero-pivot threshold (default: 1e-20)         */
    double multiplier;           /**< Factor memory multiplier (default: 1.2)       */
    int    keep_scale;           /**< 1 = a caller's scale[] stays as given also when the
                                      matrix is singular with it (default: 0, see
                                      smf_ipm_factor)                               */
    int    reserved_i[7];        /**< Reserved for future ABI-compatible fields     */
    /**
     * Relative zero-pivot tolerance in [0, 1); 0 (default) = off, `small` alone
     * decides. `small` is absolute, so in a singular matrix a pivot that is only
     * rounding error usually passes it and counts as a nonzero eigenvalue. Set
     * this (1e-13 is a good value) where num_zero and matrix_rank matter: pivots
     * that are rounding errors at this tolerance are then taken as zero, which
     * costs a second factorization when there are any. Use it with a scaling:
     * without one, badly scaled matrices can still hide zero pivots. With
     * continue_on_singular = 0 a factor that solves as it is stays. Ignored
     * for SMF_POSDEF, with SMF_PIVOTING_STATIC and by the tree-parallel
     * factorization of large matrices on several threads.
     */
    double zero_pivot_tol;
    double reserved_d[7];        /**< Reserved for future ABI-compatible fields     */
} smf_ipm_control_t;

/**
 * Diagnostics and inertia populated by smf_ipm_analyse / factor / solve.
 */
typedef struct {
    int     struct_size;     /**< sizeof(smf_ipm_info_t)                           */
    int     status;          /**< SMF_OK or SMF_ERR_*                              */
    int     num_pos;         /**< Positive eigenvalue count                        */
    int     num_neg;         /**< Negative eigenvalue count                        */
    int     num_zero;        /**< Zero eigenvalue count                            */
    int     matrix_rank;     /**< n - num_zero                                     */
    int     num_delay;       /**< Delayed pivots                                   */
    int     num_two;         /**< 2x2 pivots                                       */
    int     maxfront;        /**< Maximum front dimension                          */
    int     maxsupernode;    /**< Maximum supernode width                          */
    int     maxdepth;        /**< Assembly tree depth                              */
    int     num_sup;         /**< Number of supernodes                             */
    int     ordering_used;   /**< Ordering actually chosen                         */
    int     inertia_exact;   /**< 1 if inertia is exact, 0 if static-perturbed     */
    int     threads_used;    /**< Thread count used in the last factorization      */
    int     static_pivots;   /**< Number of static-perturbed pivots                */
    int64_t num_factor;      /**< Actual factor entries                            */
    int64_t num_flops;       /**< Actual factorization flops                       */
    double  analyse_seconds; /**< Wall time of symbolic analysis (seconds)         */
    double  factor_seconds;  /**< Wall time of numeric factorization (seconds)     */
    double  solve_seconds;   /**< Wall time of triangular solve (seconds)          */
    int     reserved_i[8];
    /** The analysis' predictions, before any delayed pivot, in the fronts the
     *  factorization uses; 0 while the analysis is deferred. */
    double  predicted_factor; /**< Predicted factor entries                        */
    double  predicted_flops;  /**< Predicted factorization flops                   */
    double  reserved_d[6];
} smf_ipm_info_t;

/** Fill ctrl with defaults suitable for interior-point KKT systems. */
SMF_C_API void smf_ipm_default_control(smf_ipm_control_t* ctrl);

/** Allocate a new reusable IPM session handle. */
SMF_C_API int smf_ipm_create(smf_ipm_session_t* out);

/**
 * Store a 0-based lower-triangular CSC sparsity pattern (equivalently 0-based
 * upper-triangular CSR) and run symbolic analysis. The analysis expects the
 * pattern to be factored many times, as in an interior-point method: it may
 * take longer to find an ordering with a cheaper factor.
 *
 * If values == NULL, symbolic analysis is deferred to the first
 * smf_ipm_factor() call so saddle-point matching sees real numerical values.
 * Entries within each column do not need to be sorted; upper-triangular
 * entries (row < col) are mirrored into the lower triangle, so the lower
 * triangle, the upper triangle or both may be passed; where both triangles
 * hold a position, the upper copy is ignored (not summed).
 */
SMF_C_API int smf_ipm_analyse(smf_ipm_session_t        session,
                              int                      n,
                              const int*               col_ptr,
                              const int*               row_idx,
                              const double*            values,
                              const smf_ipm_control_t* ctrl,
                              smf_ipm_info_t*          info);

/**
 * smf_ipm_analyse() with the caller's elimination order instead of a computed
 * one: perm[k] is the 0-based row and column eliminated k-th (perm[new] = old),
 * a permutation of 0..n-1. It is copied. Anything else, NULL included, gives
 * SMF_ERR_INVALID_ARG.
 *
 * ctrl->ordering is ignored here and in the session's later calls, until the
 * next smf_ipm_analyse(). The order is used as given up to what leaves the fill
 * unchanged or is asked for by the other options: the assembly tree is put in
 * postorder, small supernodes are merged (ctrl->nemin), and numerical pivoting
 * may take a pivot within its front in another order, or delay it. Rows that
 * should form a 2x2 pivot (a zero diagonal and the variable it is coupled to)
 * are best placed next to each other; this is not required. No matching is run,
 * so SMF_SCALE_AUTO scales only when many pivots are delayed.
 */
SMF_C_API int smf_ipm_analyse_user_order(smf_ipm_session_t        session,
                                         int                      n,
                                         const int*               col_ptr,
                                         const int*               row_idx,
                                         const double*            values,
                                         const int*               perm,
                                         const smf_ipm_control_t* ctrl,
                                         smf_ipm_info_t*          info);

/**
 * smf_ipm_analyse() and smf_ipm_analyse_user_order() for a pattern held in
 * 64-bit integers. perm may be NULL: a computed order (ctrl->ordering). The
 * session's other calls take no pattern and are the same for both.
 *
 * The matrix is stored with 32-bit indices: this saves the caller a conversion,
 * and is no way to larger matrices. n > 2^31 - 1 or col_ptr[n] > 2^30 - 1 gives
 * SMF_ERR_TOO_LARGE, before row_idx is read. The factor is addressed with 64
 * bits and may have more entries than that (smf_ipm_info_t::num_factor).
 */
SMF_C_API int smf_ipm_analyse_64(smf_ipm_session_t        session,
                                 int64_t                  n,
                                 const int64_t*           col_ptr,
                                 const int64_t*           row_idx,
                                 const double*            values,
                                 const int64_t*           perm,
                                 const smf_ipm_control_t* ctrl,
                                 smf_ipm_info_t*          info);

/**
 * Factorize new numerical values (in the same entry order passed to
 * smf_ipm_analyse) reusing the session's analysis and workspaces.
 *
 * @param session  Session handle from smf_ipm_create() + smf_ipm_analyse().
 * @param mtype    SMF_INDEF or SMF_POSDEF.
 * @param values   Length col_ptr[n] array of numerical values.
 * @param ctrl     Control options (may be NULL to use defaults).
 * @param info     Optional diagnostics/inertia output (may be NULL).
 * @param scale    Optional length-n scaling vector for caller-managed dynamic
 *                 scaling (e.g. IPOPT reuse strategies). Pass NULL when using
 *                 SMF_SCALE_AUTO or unscaled factorizations.
 *                 With SMF_SCALE_NONE it is an input: S A S is factorized,
 *                 S = diag(scale), positive and finite, and solves apply S
 *                 themselves (all ones: no scaling). When the matrix is
 *                 singular with it, it is taken for outdated: the matrix is
 *                 factorized again with a matching scaling, which replaces
 *                 scale[]. ctrl->keep_scale = 1 turns that off.
 *                 With SMF_SCALE_MATCHING or SMF_SCALE_EQUILIBRATION it is an
 *                 output: the scaling used.
 * @return SMF_OK, SMF_ERR_SINGULAR, SMF_ERR_INEXACT_INERTIA,
 *         SMF_ERR_WRONG_INERTIA, SMF_ERR_INVALID_ARG, or SMF_ERR_INTERNAL.
 *         SMF_ERR_SINGULAR: a factor with zero pivots (info->num_zero > 0);
 *         smf_ipm_solve() accepts it. Which pivots count as zero depends on
 *         ctrl->small and ctrl->zero_pivot_tol. For SMF_POSDEF it means a positive
 *         semidefinite matrix, singular to working precision; a matrix that
 *         is not positive definite gives SMF_ERR_INTERNAL and no factor
 *         (smf_factor() reports that case as SMF_ERR_SINGULAR).
 */
SMF_C_API int smf_ipm_factor(smf_ipm_session_t        session,
                             int                      mtype,
                             const double*            values,
                             const smf_ipm_control_t* ctrl,
                             smf_ipm_info_t*          info,
                             double*                  scale);

/**
 * Solve A X = B in-place using the session's latest factorization.
 *
 * @param session  Session handle with a completed factorization.
 * The factorization is P^T S A S P = L D L^T. FORWARD, DIAGONAL and BACKWARD
 * one after the other make a FULL solve. The vectors between them are in the
 * analysis' elimination order, not in the rows' (smf_ipm_get_pivots: slot).
 *
 * @param job      SMF_SOLVE_FULL, SMF_SOLVE_FORWARD, SMF_SOLVE_DIAGONAL,
 *                 SMF_SOLVE_BACKWARD, SMF_SOLVE_HALF_FORWARD or
 *                 SMF_SOLVE_HALF_BACKWARD.
 * @param nrhs     Number of right-hand sides (>= 1).
 * @param rhs      Column-major array of leading dimension ldx (at least n).
 * @param ldx      Leading dimension of rhs (>= n).
 * @param ctrl     Optional control block (may be NULL).
 * @param info     Optional diagnostics output (may be NULL).
 */
SMF_C_API int smf_ipm_solve(smf_ipm_session_t        session,
                            int                      job,
                            int                      nrhs,
                            double*                  rhs,
                            int                      ldx,
                            const smf_ipm_control_t* ctrl,
                            smf_ipm_info_t*          info);

/* The four calls below work on the session's latest factorization. Without one
 * that can be solved with, or after slack elimination
 * (ctrl->slack_elimination), they give SMF_ERR_INVALID_ARG. */

/**
 * The pivots in the order they were eliminated, delays included, and D of
 * P^T S A S P = L D L^T (S the scaling used). Each array may be NULL.
 *
 * @param order  Length n: order[k] is the 0-based row of A eliminated k-th.
 * @param slot   Length n: where pivot k is in the vectors between partial solves
 *               (smf_ipm_solve) and in smf_ipm_solve_forward_sparse's x_slot.
 * @param kind   Length n: 1 for a 1x1 pivot, 2 and -2 for the first and second
 *               row of a 2x2 pivot, which are next to each other.
 * @param d      Length 2n: d[2k] = D(k,k) (0 for a zero pivot) and
 *               d[2k+1] = D(k+1,k), nonzero only where kind[k] = 2. D itself, not
 *               its inverse. SMF_POSDEF: the factor is L L^T, D = I.
 */
SMF_C_API int smf_ipm_get_pivots(smf_ipm_session_t session,
                                 int*              order,
                                 int*              slot,
                                 int*              kind,
                                 double*           d);

/**
 * Replace D, in smf_ipm_get_pivots' layout: later solves, until the next
 * smf_ipm_factor(), use L D_new L^T, without refinement. The pivot blocks stay as
 * they are. SMF_ERR_INVALID_ARG, and nothing changed, for a value that is not
 * finite, one off the diagonal outside a 2x2 pivot, a singular 2x2 block, or
 * an SMF_POSDEF factor. A zero 1x1 pivot is allowed: solves give 0 there.
 */
SMF_C_API int smf_ipm_set_d(smf_ipm_session_t session, const double* d);

/**
 * SMF_SOLVE_FORWARD for a sparse right-hand side, in time proportional to the
 * part of the factor it reaches (after a first call per factorization that
 * also takes O(n) and one pass over the pivots).
 *
 * @param nb     Nonzeros of b (>= 0).
 * @param b_row  Length nb: their 0-based rows, in any order; duplicates are summed.
 * @param b_val  Length nb: their values.
 * @param nx     Output: nonzeros of the result.
 * @param x_slot Room for n: their positions in the dense call's result.
 * @param x_val  Room for n: their values.
 */
SMF_C_API int smf_ipm_solve_forward_sparse(smf_ipm_session_t session,
                                           int               nb,
                                           const int*        b_row,
                                           const double*     b_val,
                                           int*              nx,
                                           int*              x_slot,
                                           double*           x_val);

/**
 * Solve A x = b, or show that it has no solution (the Fredholm alternative).
 *
 * *consistent = 1: x solves A x = b. *consistent = 0: A x = 0 and b^T x > 0, so no
 * solution exists. It is decided by the forward solve's entries at the zero
 * pivots, which vanish when b is in the range of A: consistent when none is above
 * tol times the largest entry. tol = 0 takes 1e-10; a small pivot threshold
 * (ctrl->u) or a badly scaled matrix may need more. Zero pivots must have been
 * recognised as such: see zero_pivot_tol in smf_ipm_control_t. SMF_INDEF
 * factors only. SMF_ERR_INVALID_ARG, x unchanged, when b has a NaN or an infinity
 * or its forward solve overflows.
 *
 * @param x  Length n: b on input, the result on output.
 */
SMF_C_API int smf_ipm_solve_fredholm(smf_ipm_session_t session,
                                     double*           x,
                                     double            tol,
                                     int*              consistent);

/** Free an IPM session handle and set *session = NULL. */
SMF_C_API void smf_ipm_free(smf_ipm_session_t* session);

#ifdef __cplusplus
} /* extern "C" */
#endif
