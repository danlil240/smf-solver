/**
 * @file smf_batch_c.h
 * @brief C ABI of smf_batch: many nonlinear programs of one structure, solved at once (libsmf_batch_c).
 *
 *   min f(x; p)   subject to   row_lower <= g(x; p) <= row_upper,   x_lower <= x <= x_upper
 *
 * The same solver as smf/batch/batch_solver.hpp, for callers that are not C++ (the Python module smf_solver.batch is
 * one). f and g are sums of blocks; a block type is a set of compiled functions (tools/batch/casadi_blocks.py writes
 * them) and the index patterns of its derivatives. A structure lists the block types and which variables, rows and
 * parameters each use of a type works on. A solver is made once per structure and solves batches of problems that differ
 * in their numbers.
 *
 * All indices are 0-based. Every function that can fail returns SMF_BATCH_OK or an error code and writes a message to
 * smf_batch_last_error() of the calling thread.
 */
#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(SMF_BATCH_C_EXPORTS)
#    define SMF_BATCH_C_API __declspec(dllexport)
#  elif defined(SMF_BATCH_C_SHARED)
#    define SMF_BATCH_C_API __declspec(dllimport)
#  else
#    define SMF_BATCH_C_API
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define SMF_BATCH_C_API __attribute__((visibility("default")))
#else
#  define SMF_BATCH_C_API
#endif

/** Bumped when a struct or a signature of this header changes. */
#define SMF_BATCH_C_ABI_VERSION 1

#define SMF_BATCH_OK               0
#define SMF_BATCH_ERR_INVALID_ARG  1 /**< a null pointer, a wrong size or index, an inconsistent structure */
#define SMF_BATCH_ERR_INTERNAL     2 /**< out of memory, or smf built without what the solver needs */

/** Status of one problem (smf::batch::Status). */
#define SMF_BATCH_SOLVED              0 /**< to the tolerance */
#define SMF_BATCH_ACCEPTABLE          1 /**< IPOPT's acceptable level (1e-6), and no progress from there */
#define SMF_BATCH_MAX_ITERATIONS      2
#define SMF_BATCH_INFEASIBLE          3 /**< converged to a local minimum of the constraint violation */
#define SMF_BATCH_RESTORATION_FAILED  4
#define SMF_BATCH_STEP_FAILED         5 /**< no usable factorization up to the largest regularization */
#define SMF_BATCH_TINY_STEP           6
#define SMF_BATCH_INVALID_NUMBER      7 /**< a function returned NaN or infinity at an accepted point */
#define SMF_BATCH_INVALID_PROBLEM     8 /**< not solved: see smf_batch_result_t::message */
#define SMF_BATCH_TIME_LIMIT          9 /**< max_seconds passed first; not begun: x the start, violation infinite */

/**
 * A function of 1, 2, 4 or 8 problems at once. Every array holds its numbers lane by lane: entry k of lane w is at
 * [k * lanes + w], and starts at a multiple of 64 bytes. Inputs are never changed, outputs are overwritten completely.
 * Called from several threads at once when threads > 1.
 *
 * values:      arg = variables, parameters; res = objective (one number per lane), rows.
 * derivatives: arg = variables, parameters, objective weight s, row weights l; res = gradient of the objective,
 *              Jacobian entries, entries of the Hessian of s * objective + sum l_i * row_i.
 */
typedef void (*smf_batch_function_t)(const double *const *arg, double *const *res);

/** A kind of block. The arrays only need to live until smf_batch_structure_add_type returns. */
typedef struct {
    int num_vars, num_params, num_rows;
    /** Entry k of the Jacobian is the derivative of row jac_row[k] by variable jac_col[k]. No entry twice. */
    int jac_nnz;
    const int *jac_row, *jac_col;
    /** Lower triangle of the Hessian: hess_row[k] >= hess_col[k]. No entry twice. */
    int hess_nnz;
    const int *hess_row, *hess_col;
    /** For 1, 2, 4 and 8 lanes; null where there are none. The types of a structure need one number of lanes in common. */
    smf_batch_function_t values[4];
    smf_batch_function_t derivatives[4];
} smf_batch_block_type_t;

/**
 * The numbers of one problem. Bounds of 1e19 and beyond (and infinities) are infinite. Arrays are read during the call
 * only. row_mult, x_lower_mult and x_upper_mult are a warm start: the multipliers of a similar problem that was solved,
 * with its solution as `start`; all three or none (null).
 */
typedef struct {
    const double *start;                /**< num_vars */
    const double *x_lower, *x_upper;    /**< num_vars */
    const double *row_lower, *row_upper; /**< num_rows */
    const double *params;               /**< num_params; may be null when there are none */
    const double *row_mult, *x_lower_mult, *x_upper_mult;
} smf_batch_problem_t;

typedef struct {
    int abi_version; /**< SMF_BATCH_C_ABI_VERSION, set by smf_batch_default_options */
    int struct_size; /**< sizeof(smf_batch_options_t), set by smf_batch_default_options */
    double tolerance;   /**< scaled optimality error at which a problem counts as solved (1e-8) */
    int max_iterations; /**< 3000 */
    int threads;        /**< worker threads (1) */
    int lanes;          /**< problems a thread solves at once: 1, 2, 4 or 8; 0 chooses (0) */
    int attempts;       /**< starts of a problem that fails, shifted a little each time (2; 1 suits replanning loops) */
    int race;           /**< restart slow problems in idle lanes; 0 makes results independent of the batch (1) */
    /** Wall time of one smf_batch_solve in seconds; problems still running then stop at their last point with
        SMF_BATCH_TIME_LIMIT (SMF_BATCH_ACCEPTABLE at the last point of the acceptable level). Infinite: none. */
    double max_seconds;
} smf_batch_options_t;

/** Where the solver puts the results of one problem. The caller sets the four arrays (or leaves them null). */
typedef struct {
    double *x;            /**< num_vars, or null */
    double *row_mult;     /**< num_rows, or null; signs of IPOPT */
    double *x_lower_mult; /**< num_vars, or null */
    double *x_upper_mult; /**< num_vars, or null */
    int status;           /**< SMF_BATCH_SOLVED, ... */
    int iterations, restoration_iterations, factorizations;
    int starts;           /**< 1, or more after a failure or a race */
    double objective;
    double violation;     /**< largest violation of a bound or a row */
    char message[128];    /**< what is wrong with an invalid problem; empty otherwise */
} smf_batch_result_t;

/** Where the time of the last solve went, summed over the threads (smf::batch::Stats). */
typedef struct {
    double seconds; /**< wall time */
    double evaluate, assemble, factor, solve, line_search, other;
    long long rounds, restarts, races, warm_retries;
    double lanes_busy;
} smf_batch_stats_t;

typedef struct smf_batch_structure_s *smf_batch_structure_t;
typedef struct smf_batch_solver_s *smf_batch_solver_t;

SMF_BATCH_C_API int smf_batch_c_abi_version(void);
/** Lanes that fill one register of the instruction set the solver uses on this machine: 8 (AVX-512), 4 (AVX2) or 2.
 *  A solver without options.lanes uses at most this many. */
SMF_BATCH_C_API int smf_batch_native_lanes(void);
/** That instruction set: "avx512", "avx2", "sse2", "neon" or "scalar". The environment variable SMF_BATCH_ISA (sse2,
 *  avx2 or avx512) can lower the choice of a library built for several. */
SMF_BATCH_C_API const char *smf_batch_instruction_set(void);
/** The last error of the calling thread; empty after a call that succeeded. */
SMF_BATCH_C_API const char *smf_batch_last_error(void);
/** "solved", "acceptable", ... */
SMF_BATCH_C_API const char *smf_batch_status_string(int status);

SMF_BATCH_C_API smf_batch_structure_t smf_batch_structure_create(int num_vars, int num_rows, int num_params);
SMF_BATCH_C_API void smf_batch_structure_free(smf_batch_structure_t structure);
/** Adds a block type; its index goes to *index. */
SMF_BATCH_C_API int smf_batch_structure_add_type(smf_batch_structure_t structure, const smf_batch_block_type_t *type,
                                                 int *index);
/**
 * Adds `count` uses of a block type. vars holds count rows of num_vars indices, rows count rows of num_rows and params
 * count rows of num_params (each may be null when its size is 0).
 */
SMF_BATCH_C_API int smf_batch_structure_add_blocks(smf_batch_structure_t structure, int type, int count,
                                                   const int *vars, const int *rows, const int *params);

SMF_BATCH_C_API void smf_batch_default_options(smf_batch_options_t *options);
/**
 * Analyses the structure. `pattern` is any problem of the structure: it tells which variables are fixed, which rows are
 * equalities and which bounds are finite. The structure is copied; the functions of its block types must stay loaded
 * while the solver lives. options may be null for the defaults.
 */
SMF_BATCH_C_API int smf_batch_solver_create(smf_batch_structure_t structure, const smf_batch_problem_t *pattern,
                                            const smf_batch_options_t *options, smf_batch_solver_t *solver);
SMF_BATCH_C_API void smf_batch_solver_free(smf_batch_solver_t solver);
/** Solves `count` problems; results[k] belongs to problems[k]. A problem that does not fit is not solved
 * (SMF_BATCH_INVALID_PROBLEM) and does not stop the others. */
SMF_BATCH_C_API int smf_batch_solve(smf_batch_solver_t solver, int count, const smf_batch_problem_t *problems,
                                    smf_batch_result_t *results);
SMF_BATCH_C_API int smf_batch_solver_stats(smf_batch_solver_t solver, smf_batch_stats_t *stats);
/** Problems a thread solves at once, unknowns of the factorized system and entries of its factor (per lane). */
SMF_BATCH_C_API int smf_batch_solver_info(smf_batch_solver_t solver, int *lanes, int *system_size,
                                          long long *factor_entries);

/**
 * Compares a block type's derivatives with central differences of its values at one point, for every number of lanes
 * it has functions for: the largest error of an entry relative to 1 + its size (around 1e-8 to 1e-6 when correct).
 * Negative on an error.
 */
SMF_BATCH_C_API double smf_batch_derivative_error(const smf_batch_block_type_t *type, const double *vars,
                                                  const double *params);

#ifdef __cplusplus
}
#endif
