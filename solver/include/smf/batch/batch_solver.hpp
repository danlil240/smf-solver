#pragma once
// Nonlinear programs of one structure, solved many at a time.
//
//   min f(x; p)   subject to   row_lower <= g(x; p) <= row_upper,   x_lower <= x <= x_upper
//
// Every problem of a batch has the same functions, the same sparsity and the same kinds of bounds; parameters, bound
// values and starting points differ. The solver is a primal-dual interior-point method with IPOPT's default algorithm
// (filter line search, second-order corrections, watchdog, inertia correction, restoration phase). Each problem runs in
// one SIMD lane at its own iteration, all lanes share one evaluation and one factorization pass, and a lane that is
// done takes the next problem.
//
// A problem can start from the solution of a similar one, as when a robot plans again after it has moved: see
// Problem::row_mult.
//
// f and g are given as sums of small blocks (one interval's dynamics, one point's obstacle distances, ...), because the
// same few functions then serve the whole problem. block_function.hpp builds a block from a C++ template and
// differentiates it; tools/batch/casadi_blocks.py generates blocks from CasADi expressions.

#include <array>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace smf::batch {

/// A function of 1, 2, 4 or 8 problems at once, its lanes. Every array holds its numbers lane by lane: entry k of lane
/// w is at [k * lanes + w], and starts at a multiple of 64 bytes. Inputs are never changed, outputs are overwritten
/// completely. Called from several threads at once when Options::threads > 1.
using BlockFunction = void (*)(const double *const *arg, double *const *res);
struct BlockFunctions {
    /// arg: variables, parameters. res: objective (one number per lane), rows.
    BlockFunction values = nullptr;
    /// arg: variables, parameters, objective weight s (one number per lane), row weights l. res: gradient of the
    /// objective, Jacobian entries, entries of the Hessian of s * objective + sum l_i * row_i.
    BlockFunction derivatives = nullptr;
};

/// A kind of block: functions of num_vars variables and num_params parameters that add to the objective and compute
/// num_rows rows.
struct BlockType {
    int num_vars = 0, num_params = 0, num_rows = 0;
    /// Entry k of the Jacobian is the derivative of row jac_row[k] by variable jac_col[k]. No entry twice.
    std::vector<int> jac_row, jac_col;
    /// Entry k of the Hessian, hess_row[k] >= hess_col[k] (lower triangle). No entry twice.
    std::vector<int> hess_row, hess_col;
    /// For 1, 2, 4 and 8 lanes. Null where there are none; the types of a structure need one number of lanes in common.
    std::array<BlockFunctions, 4> functions;

    static constexpr std::size_t place(int lanes) { return lanes == 1 ? 0 : lanes == 2 ? 1 : lanes == 4 ? 2 : 3; }
    const BlockFunctions &with_lanes(int lanes) const { return functions[place(lanes)]; }
    BlockFunctions &with_lanes(int lanes) { return functions[place(lanes)]; }
};

/// One use of a block type: which variables, rows and parameters of the problem it works on.
struct Block {
    int type = 0;
    std::vector<int> vars, rows, params;
};

/// What all problems of a batch share. Every row belongs to exactly one block; the objective is the sum over the
/// blocks.
struct Structure {
    int num_vars = 0, num_rows = 0, num_params = 0;
    std::vector<BlockType> types;
    std::vector<Block> blocks;
};

/// The numbers of one problem. Bounds of 1e19 and beyond are infinite. A variable with equal bounds is fixed, a row
/// with equal bounds is an equality. The arrays are only read during BatchSolver::solve (and the constructor).
struct Problem {
    std::span<const double> start;                ///< num_vars; need not respect the bounds
    std::span<const double> x_lower, x_upper;     ///< num_vars
    std::span<const double> row_lower, row_upper; ///< num_rows
    std::span<const double> params;               ///< num_params
    /// A warm start: the multipliers of a similar problem that was solved (Result::row_mult, x_lower_mult and
    /// x_upper_mult), with its solution as `start`. All three or none. The solver then takes them instead of computing
    /// first multipliers, moves the start only by little to get inside the bounds, and begins with the barrier
    /// parameter 1e-7. If that has not converged after 20 iterations, it begins again from the same point with 1e-4,
    /// and after 40 more with 1e-3; a try that has brought its error below 1e-2 of where it began gets up to 10
    /// more first. The iterations of every try count. If that fails too, the second attempt (Options::attempts) is a
    /// cold start from near `start`.
    std::span<const double> row_mult = {}, x_lower_mult = {}, x_upper_mult = {};
};

struct Options {
    /// Scaled optimality error at which a problem counts as solved.
    double tolerance = 1e-8;
    int max_iterations = 3000;
    /// Wall time in seconds that one call of BatchSolver::solve may take, for loops that must replan in time. When it
    /// has passed, every problem still running stops after its current iteration at its last accepted point, with
    /// Status::TimeLimit (or Status::Acceptable at the last point of the acceptable level, if it got there), and the
    /// problems not begun are given back as they came. The call ends at most one iteration of a thread late.
    /// Infinite: no limit.
    double max_seconds = std::numeric_limits<double>::infinity();
    /// Worker threads. Each solves in its own lanes and takes problems from a common queue.
    int threads = 1;
    /// Problems a thread solves at once: 1, 2, 4 or 8. 0 chooses by the size of the problems and the thread's share of
    /// the last-level cache, because more lanes than fit there make it slower, not faster.
    int lanes = 0;
    /// A problem that fails is started again from a slightly shifted point until it has had this many starts. The second
    /// start of a warm start is a cold start. In a loop that replans, 1 is usually the better choice: a replan that fails
    /// from the last plan seldom succeeds from a cold start, which takes about as long again, and the robot can keep its
    /// last plan (docs/performance/2026-12-18-batch-loop-attempts.md).
    int attempts = 2;
    /// Lanes that run out of problems restart the one that has taken more than twice the mean number of iterations, and
    /// the first copy that solves it counts. Each of the `attempts` gets at most three such copies. The result can then
    /// depend on which problems ran together. Without it, every result is the same bit for bit for any batch and any
    /// number of threads, as long as `lanes` is fixed. (With any number of lanes, too, if the block functions compute the
    /// same in every width; see block_function.hpp.)
    bool race = true;
};

enum class Status {
    Solved,            ///< to the tolerance
    Acceptable,        ///< IPOPT's acceptable level (1e-6), and no progress from there
    MaxIterations,     ///<
    Infeasible,        ///< converged to a point that minimizes the constraint violation locally
    RestorationFailed, ///< no acceptable step, and none in the restoration phase either
    StepFailed,        ///< no usable factorization up to the largest regularization
    TinyStep,          ///< steps too small to change the point
    InvalidNumber,     ///< a function returned NaN or infinity at an accepted point
    InvalidProblem,    ///< not solved: wrong sizes, or bounds of another kind than the structure was built for
    /// Options::max_seconds passed first. A problem not begun has no iterations, its start as x, the multipliers of
    /// its warm start (or zeros), and an infinite violation, as it was not evaluated.
    TimeLimit,
};
const char *to_string(Status status);

struct Result {
    Status status = Status::InvalidProblem;
    std::string message; ///< what is wrong with an invalid problem
    int iterations = 0, restoration_iterations = 0, factorizations = 0;
    int starts = 0; ///< 1, or more after a failure or a race
    double objective = 0.0;
    double violation = 0.0; ///< largest violation of a bound or a row; infinite when one is not a number
    std::vector<double> x;
    /// Multipliers with the signs of IPOPT: gradient f + J' row_mult - x_lower_mult + x_upper_mult = 0 for the
    /// variables that are not fixed. Those of fixed variables are zero.
    std::vector<double> row_mult, x_lower_mult, x_upper_mult;

    bool ok() const { return status == Status::Solved || status == Status::Acceptable; }
};

/// Where the time of the last solve went, summed over the threads.
struct Stats {
    double seconds = 0.0; ///< wall time
    double evaluate = 0.0, assemble = 0.0, factor = 0.0, solve = 0.0, line_search = 0.0, other = 0.0;
    long rounds = 0;         ///< passes over all lanes of a thread
    double lanes_busy = 0.0; ///< mean share of the lanes that held a problem
    long restarts = 0, races = 0;
    long warm_retries = 0; ///< warm starts begun again with a larger barrier parameter
};

/// Solves batches of problems of one structure. The analysis is done once, in the constructor. Not safe for use from
/// several threads at once.
class BatchSolver {
public:
    /// `pattern` is any problem of the structure: it tells which variables are fixed, which rows are equalities and
    /// which bounds are finite. Throws std::invalid_argument for an inconsistent structure or pattern, and
    /// std::runtime_error when smf was built without AMD.
    BatchSolver(const Structure &structure, const Problem &pattern, const Options &options = {});
    ~BatchSolver();
    BatchSolver(BatchSolver &&) noexcept;
    BatchSolver &operator=(BatchSolver &&) noexcept;

    /// Results in the order of the problems.
    std::vector<Result> solve(std::span<const Problem> problems);

    const Stats &stats() const;
    /// Problems each thread solves at once.
    int lanes() const;
    /// Unknowns of the linear system that is factorized, and the entries of its factor (per lane).
    int system_size() const;
    long factor_entries() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/// Lanes that fill one register of the instruction set smf_batch uses on this machine: 8 with AVX-512, 4 with AVX2, 2
/// otherwise. Without Options::lanes, a solver uses at most this many. A library built for several instruction sets
/// (CMake option SMF_BATCH_DISPATCH, the default for packages on x86-64) takes the widest that the processor and the
/// system support; the environment variable SMF_BATCH_ISA (sse2, avx2 or avx512) can lower the choice.
int native_lanes();
/// That instruction set: "avx512", "avx2", "sse2", "neon" or "scalar".
const char *instruction_set();

/// Compares a block's derivatives with central differences of its values at one point (num_vars variables, num_params
/// parameters), for every number of lanes it has functions for: the largest error of an entry, relative to 1 + its
/// size. Also finds entries missing from the patterns. Infinite when one is not a number, otherwise around 1e-8 to 1e-6
/// for correct derivatives.
double derivative_error(const BlockType &type, std::span<const double> vars, std::span<const double> params);

} // namespace smf::batch
