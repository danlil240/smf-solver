// C ABI of smf_batch (smf/smf_batch_c.h) over smf::batch::BatchSolver.
#include "smf/smf_batch_c.h"

#include "smf/batch/batch_solver.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace smf::batch;

struct smf_batch_structure_s {
    Structure structure;
};

struct smf_batch_solver_s {
    BatchSolver solver;
    int num_vars, num_rows, num_params;
    std::vector<Problem> problems; // kept between solves for their memory
};

namespace {

thread_local std::string last_error;

int fail(int code, const char *message) {
    last_error = message;
    return code;
}

/// Runs f; turns exceptions into error codes.
template <class F> int guarded(F &&f) {
    last_error.clear();
    try {
        return f();
    } catch (const std::invalid_argument &e) {
        return fail(SMF_BATCH_ERR_INVALID_ARG, e.what());
    } catch (const std::bad_alloc &) {
        return fail(SMF_BATCH_ERR_INTERNAL, "smf_batch: out of memory");
    } catch (const std::exception &e) {
        return fail(SMF_BATCH_ERR_INTERNAL, e.what());
    } catch (...) {
        return fail(SMF_BATCH_ERR_INTERNAL, "smf_batch: unknown error");
    }
}

std::span<const double> span_of(const double *p, int n) {
    return p ? std::span<const double>(p, static_cast<std::size_t>(n)) : std::span<const double>();
}

/// The C++ problem of a C one; sizes of the structure. Missing required arrays come out empty, so that the solver
/// reports the problem as invalid instead of reading through a null pointer.
Problem problem_of(const smf_batch_problem_t &p, int nv, int nr, int np) {
    Problem q;
    q.start = span_of(p.start, nv);
    q.x_lower = span_of(p.x_lower, nv);
    q.x_upper = span_of(p.x_upper, nv);
    q.row_lower = span_of(p.row_lower, nr);
    q.row_upper = span_of(p.row_upper, nr);
    q.params = np ? span_of(p.params, np) : std::span<const double>();
    if (p.row_mult || p.x_lower_mult || p.x_upper_mult) {
        q.row_mult = span_of(p.row_mult, nr);
        q.x_lower_mult = span_of(p.x_lower_mult, nv);
        q.x_upper_mult = span_of(p.x_upper_mult, nv);
    }
    return q;
}

BlockType type_of(const smf_batch_block_type_t &t) {
    if (t.num_vars < 0 || t.num_params < 0 || t.num_rows < 0 || t.jac_nnz < 0 || t.hess_nnz < 0)
        throw std::invalid_argument("smf_batch: a block type with a negative size");
    if ((t.jac_nnz && (!t.jac_row || !t.jac_col)) || (t.hess_nnz && (!t.hess_row || !t.hess_col)))
        throw std::invalid_argument("smf_batch: a block type without its derivative patterns");
    BlockType b;
    b.num_vars = t.num_vars;
    b.num_params = t.num_params;
    b.num_rows = t.num_rows;
    b.jac_row.assign(t.jac_row, t.jac_row + t.jac_nnz);
    b.jac_col.assign(t.jac_col, t.jac_col + t.jac_nnz);
    b.hess_row.assign(t.hess_row, t.hess_row + t.hess_nnz);
    b.hess_col.assign(t.hess_col, t.hess_col + t.hess_nnz);
    for (std::size_t k = 0; k < 4; ++k) {
        if (!t.values[k] != !t.derivatives[k])
            throw std::invalid_argument("smf_batch: a block type with values but no derivatives, or the other way");
        b.functions[k] = {t.values[k], t.derivatives[k]};
    }
    return b;
}

} // namespace

extern "C" {

int smf_batch_c_abi_version(void) { return SMF_BATCH_C_ABI_VERSION; }
int smf_batch_native_lanes(void) { return native_lanes(); }
const char *smf_batch_instruction_set(void) { return instruction_set(); }
const char *smf_batch_last_error(void) { return last_error.c_str(); }

const char *smf_batch_status_string(int status) {
    if (status < SMF_BATCH_SOLVED || status > SMF_BATCH_TIME_LIMIT) return "unknown";
    return to_string(static_cast<Status>(status));
}

smf_batch_structure_t smf_batch_structure_create(int num_vars, int num_rows, int num_params) {
    smf_batch_structure_t s = nullptr;
    guarded([&] {
        if (num_vars < 0 || num_rows < 0 || num_params < 0)
            return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: negative sizes");
        s = new smf_batch_structure_s;
        s->structure.num_vars = num_vars;
        s->structure.num_rows = num_rows;
        s->structure.num_params = num_params;
        return SMF_BATCH_OK;
    });
    return s;
}

void smf_batch_structure_free(smf_batch_structure_t structure) { delete structure; }

int smf_batch_structure_add_type(smf_batch_structure_t structure, const smf_batch_block_type_t *type, int *index) {
    return guarded([&] {
        if (!structure || !type || !index) return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null argument");
        structure->structure.types.push_back(type_of(*type));
        *index = static_cast<int>(structure->structure.types.size()) - 1;
        return SMF_BATCH_OK;
    });
}

int smf_batch_structure_add_blocks(smf_batch_structure_t structure, int type, int count, const int *vars,
                                   const int *rows, const int *params) {
    return guarded([&] {
        if (!structure || count < 0) return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null structure or count < 0");
        Structure &s = structure->structure;
        if (type < 0 || type >= static_cast<int>(s.types.size()))
            return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: no block type with this index");
        const BlockType &t = s.types[static_cast<std::size_t>(type)];
        if ((t.num_vars && !vars) || (t.num_rows && !rows) || (t.num_params && !params))
            return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: missing indices of the blocks");
        const auto take = [](const int *p, int n, int k) {
            return n ? std::vector<int>(p + static_cast<std::size_t>(k) * n, p + static_cast<std::size_t>(k + 1) * n)
                     : std::vector<int>();
        };
        s.blocks.reserve(s.blocks.size() + static_cast<std::size_t>(count));
        for (int k = 0; k < count; ++k)
            s.blocks.push_back(
                {type, take(vars, t.num_vars, k), take(rows, t.num_rows, k), take(params, t.num_params, k)});
        return SMF_BATCH_OK;
    });
}

void smf_batch_default_options(smf_batch_options_t *options) {
    if (!options) return;
    const Options o;
    options->abi_version = SMF_BATCH_C_ABI_VERSION;
    options->struct_size = static_cast<int>(sizeof(smf_batch_options_t));
    options->tolerance = o.tolerance;
    options->max_iterations = o.max_iterations;
    options->threads = o.threads;
    options->lanes = o.lanes;
    options->attempts = o.attempts;
    options->race = o.race ? 1 : 0;
    options->max_seconds = o.max_seconds;
}

int smf_batch_solver_create(smf_batch_structure_t structure, const smf_batch_problem_t *pattern,
                            const smf_batch_options_t *options, smf_batch_solver_t *solver) {
    return guarded([&] {
        if (!structure || !pattern || !solver) return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null argument");
        *solver = nullptr;
        Options o;
        if (options) {
            if (options->abi_version != SMF_BATCH_C_ABI_VERSION ||
                options->struct_size < static_cast<int>(sizeof(smf_batch_options_t)))
                return fail(SMF_BATCH_ERR_INVALID_ARG,
                            "smf_batch: options from another version; fill them with smf_batch_default_options");
            o.tolerance = options->tolerance;
            o.max_iterations = options->max_iterations;
            o.threads = options->threads;
            o.lanes = options->lanes;
            o.attempts = options->attempts;
            o.race = options->race != 0;
            o.max_seconds = options->max_seconds;
        }
        const Structure &s = structure->structure;
        const Problem p = problem_of(*pattern, s.num_vars, s.num_rows, s.num_params);
        *solver = new smf_batch_solver_s{BatchSolver(s, p, o), s.num_vars, s.num_rows, s.num_params, {}};
        return SMF_BATCH_OK;
    });
}

void smf_batch_solver_free(smf_batch_solver_t solver) { delete solver; }

int smf_batch_solve(smf_batch_solver_t solver, int count, const smf_batch_problem_t *problems,
                    smf_batch_result_t *results) {
    return guarded([&] {
        if (!solver || count < 0 || (count && (!problems || !results)))
            return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null argument or count < 0");
        smf_batch_solver_s &q = *solver;
        q.problems.clear();
        q.problems.reserve(static_cast<std::size_t>(count));
        for (int k = 0; k < count; ++k)
            q.problems.push_back(problem_of(problems[k], q.num_vars, q.num_rows, q.num_params));
        const std::vector<Result> out = q.solver.solve(q.problems);
        const auto copy = [](const std::vector<double> &from, double *to) {
            if (to && !from.empty()) std::memcpy(to, from.data(), from.size() * sizeof(double));
        };
        for (int k = 0; k < count; ++k) {
            const Result &r = out[static_cast<std::size_t>(k)];
            smf_batch_result_t &c = results[k];
            c.status = static_cast<int>(r.status);
            c.iterations = r.iterations;
            c.restoration_iterations = r.restoration_iterations;
            c.factorizations = r.factorizations;
            c.starts = r.starts;
            c.objective = r.objective;
            c.violation = r.violation;
            const std::size_t n = std::min(r.message.size(), sizeof(c.message) - 1);
            std::memcpy(c.message, r.message.data(), n);
            c.message[n] = '\0';
            copy(r.x, c.x);
            copy(r.row_mult, c.row_mult);
            copy(r.x_lower_mult, c.x_lower_mult);
            copy(r.x_upper_mult, c.x_upper_mult);
        }
        return SMF_BATCH_OK;
    });
}

int smf_batch_solver_stats(smf_batch_solver_t solver, smf_batch_stats_t *stats) {
    return guarded([&] {
        if (!solver || !stats) return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null argument");
        const Stats &s = solver->solver.stats();
        stats->seconds = s.seconds;
        stats->evaluate = s.evaluate;
        stats->assemble = s.assemble;
        stats->factor = s.factor;
        stats->solve = s.solve;
        stats->line_search = s.line_search;
        stats->other = s.other;
        stats->rounds = s.rounds;
        stats->restarts = s.restarts;
        stats->races = s.races;
        stats->warm_retries = s.warm_retries;
        stats->lanes_busy = s.lanes_busy;
        return SMF_BATCH_OK;
    });
}

int smf_batch_solver_info(smf_batch_solver_t solver, int *lanes, int *system_size, long long *factor_entries) {
    return guarded([&] {
        if (!solver) return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null solver");
        if (lanes) *lanes = solver->solver.lanes();
        if (system_size) *system_size = solver->solver.system_size();
        if (factor_entries) *factor_entries = solver->solver.factor_entries();
        return SMF_BATCH_OK;
    });
}

double smf_batch_derivative_error(const smf_batch_block_type_t *type, const double *vars, const double *params) {
    double error = -1.0;
    guarded([&] {
        if (!type || (type->num_vars && !vars) || (type->num_params && !params))
            return fail(SMF_BATCH_ERR_INVALID_ARG, "smf_batch: null argument");
        const BlockType t = type_of(*type);
        error = derivative_error(t, span_of(vars, t.num_vars), span_of(params, t.num_params));
        return SMF_BATCH_OK;
    });
    return error;
}

} // extern "C"
