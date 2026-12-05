// The C ABI of smf_batch (smf/smf_batch_c.h) against the C++ solver it wraps.
#include "smf/smf_batch_c.h"

#include "smf/batch/batch_solver.hpp"
#include "smf/batch/block_function.hpp"
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace smf::batch {
namespace {

constexpr double kInf = 1e20;

struct Hs071 {
    static constexpr int num_vars = 4, num_params = 0, num_rows = 2;
    template <class T, class P> static void eval(const T *x, const P *, T &f, T *g) {
        f = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
        g[0] = x[0] * x[1] * x[2] * x[3];
        g[1] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    }
};

/// One link of a chained Rosenbrock function, a * (y - x^2)^2 + (1 - x)^2, with x + y >= b.
struct Link {
    static constexpr int num_vars = 2, num_params = 2, num_rows = 1;
    template <class T, class P> static void eval(const T *x, const P *p, T &f, T *g) {
        const T a = x[1] - x[0] * x[0], b = 1.0 - x[0];
        f = p[0] * a * a + b * b;
        g[0] = x[0] + x[1] - p[1];
    }
};

/// The C description of a C++ block type; points into it.
smf_batch_block_type_t c_type(const BlockType &t) {
    smf_batch_block_type_t c{};
    c.num_vars = t.num_vars;
    c.num_params = t.num_params;
    c.num_rows = t.num_rows;
    c.jac_nnz = static_cast<int>(t.jac_row.size());
    c.jac_row = t.jac_row.data();
    c.jac_col = t.jac_col.data();
    c.hess_nnz = static_cast<int>(t.hess_row.size());
    c.hess_row = t.hess_row.data();
    c.hess_col = t.hess_col.data();
    for (std::size_t k = 0; k < 4; ++k) {
        c.values[k] = t.functions[k].values;
        c.derivatives[k] = t.functions[k].derivatives;
    }
    return c;
}

/// The numbers of one problem, with room for its results.
struct Data {
    std::vector<double> start, x_lower, x_upper, row_lower, row_upper, params;
    std::vector<double> row_mult, x_lower_mult, x_upper_mult; // a warm start, or empty
    std::vector<double> x_out, row_mult_out, x_lower_mult_out, x_upper_mult_out;

    operator Problem() const {
        return {start, x_lower, x_upper, row_lower, row_upper, params, row_mult, x_lower_mult, x_upper_mult};
    }
    smf_batch_problem_t c() const {
        const auto ptr = [](const std::vector<double> &v) { return v.empty() ? nullptr : v.data(); };
        return {ptr(start),  ptr(x_lower),  ptr(x_upper),      ptr(row_lower),   ptr(row_upper),
                ptr(params), ptr(row_mult), ptr(x_lower_mult), ptr(x_upper_mult)};
    }
    smf_batch_result_t room() {
        x_out.assign(start.size(), -1.0);
        row_mult_out.assign(row_lower.size(), -1.0);
        x_lower_mult_out.assign(start.size(), -1.0);
        x_upper_mult_out.assign(start.size(), -1.0);
        smf_batch_result_t r{};
        r.x = x_out.data();
        r.row_mult = row_mult_out.data();
        r.x_lower_mult = x_lower_mult_out.data();
        r.x_upper_mult = x_upper_mult_out.data();
        return r;
    }
    /// The solution of r as a warm start.
    void warm_from(const Data &solved) {
        start = solved.x_out;
        row_mult = solved.row_mult_out;
        x_lower_mult = solved.x_lower_mult_out;
        x_upper_mult = solved.x_upper_mult_out;
    }
};

void expect_same(const smf_batch_result_t &c, const Data &d, const Result &r) { // bit for bit
    EXPECT_EQ(c.status, static_cast<int>(r.status));
    EXPECT_EQ(c.iterations, r.iterations);
    EXPECT_EQ(c.restoration_iterations, r.restoration_iterations);
    EXPECT_EQ(c.factorizations, r.factorizations);
    EXPECT_EQ(c.starts, r.starts);
    EXPECT_EQ(c.objective, r.objective);
    EXPECT_EQ(c.violation, r.violation);
    EXPECT_EQ(std::string(c.message), r.message);
    if (r.x.empty()) return;
    EXPECT_TRUE(d.x_out == r.x);
    EXPECT_TRUE(d.row_mult_out == r.row_mult);
    EXPECT_TRUE(d.x_lower_mult_out == r.x_lower_mult);
    EXPECT_TRUE(d.x_upper_mult_out == r.x_upper_mult);
}

/// A C structure and solver; freed at the end of the scope.
struct CSolver {
    smf_batch_structure_t structure = nullptr;
    smf_batch_solver_t solver = nullptr;
    ~CSolver() {
        smf_batch_solver_free(solver);
        smf_batch_structure_free(structure);
    }
};

TEST(BatchCApi, Hs071ColdAndWarmAsInCpp) {
    const BlockType type = block_type<Hs071, 8>();
    const Structure s{4, 2, 0, {type}, {{0, {0, 1, 2, 3}, {0, 1}, {}}}};
    Data d;
    d.start = {1, 5, 5, 1};
    d.x_lower = {1, 1, 1, 1};
    d.x_upper = {5, 5, 5, 5};
    d.row_lower = {25, 40};
    d.row_upper = {kInf, 40};

    CSolver c;
    c.structure = smf_batch_structure_create(4, 2, 0);
    ASSERT_NE(c.structure, nullptr);
    const smf_batch_block_type_t ct = c_type(type);
    int index = -1;
    ASSERT_EQ(smf_batch_structure_add_type(c.structure, &ct, &index), SMF_BATCH_OK);
    EXPECT_EQ(index, 0);
    const int vars[] = {0, 1, 2, 3}, rows[] = {0, 1};
    ASSERT_EQ(smf_batch_structure_add_blocks(c.structure, 0, 1, vars, rows, nullptr), SMF_BATCH_OK);
    const smf_batch_problem_t pattern = d.c();
    ASSERT_EQ(smf_batch_solver_create(c.structure, &pattern, nullptr, &c.solver), SMF_BATCH_OK)
        << smf_batch_last_error();
    // The structure is copied: the solver does not need it any more.
    smf_batch_structure_free(c.structure);
    c.structure = nullptr;

    BatchSolver cpp(s, d);
    int lanes = 0, size = 0;
    long long entries = 0;
    ASSERT_EQ(smf_batch_solver_info(c.solver, &lanes, &size, &entries), SMF_BATCH_OK);
    EXPECT_EQ(lanes, cpp.lanes());
    EXPECT_EQ(size, cpp.system_size());
    EXPECT_EQ(entries, cpp.factor_entries());

    smf_batch_result_t r = d.room();
    const smf_batch_problem_t p = d.c();
    ASSERT_EQ(smf_batch_solve(c.solver, 1, &p, &r), SMF_BATCH_OK);
    const Problem q = d;
    const std::vector<Result> want = cpp.solve({&q, 1});
    expect_same(r, d, want[0]);
    EXPECT_EQ(r.status, SMF_BATCH_SOLVED);
    EXPECT_EQ(std::string(smf_batch_status_string(r.status)), "solved");
    EXPECT_NEAR(r.objective, 17.0140172891520, 1e-6);

    smf_batch_stats_t stats{};
    ASSERT_EQ(smf_batch_solver_stats(c.solver, &stats), SMF_BATCH_OK);
    EXPECT_GT(stats.rounds, 0);
    EXPECT_GE(stats.seconds, 0.0);

    // From the solution of a problem with a slightly different bound.
    Data w = d;
    w.row_lower[0] = 25.5;
    w.warm_from(d);
    smf_batch_result_t rw = w.room();
    const smf_batch_problem_t pw = w.c();
    ASSERT_EQ(smf_batch_solve(c.solver, 1, &pw, &rw), SMF_BATCH_OK);
    const Problem qw = w;
    const std::vector<Result> want_warm = cpp.solve({&qw, 1});
    expect_same(rw, w, want_warm[0]);
    EXPECT_EQ(rw.status, SMF_BATCH_SOLVED);
    EXPECT_LT(rw.iterations, r.iterations);
}

TEST(BatchCApi, TimeLimit) {
    const BlockType type = block_type<Hs071, 8>();
    const smf_batch_block_type_t ct = c_type(type);
    CSolver c;
    c.structure = smf_batch_structure_create(4, 2, 0);
    int index = -1;
    ASSERT_EQ(smf_batch_structure_add_type(c.structure, &ct, &index), SMF_BATCH_OK);
    const int vars[] = {0, 1, 2, 3}, rows[] = {0, 1};
    ASSERT_EQ(smf_batch_structure_add_blocks(c.structure, 0, 1, vars, rows, nullptr), SMF_BATCH_OK);
    Data d;
    d.start = {1, 5, 5, 1};
    d.x_lower = {1, 1, 1, 1};
    d.x_upper = {5, 5, 5, 5};
    d.row_lower = {25, 40};
    d.row_upper = {kInf, 40};
    const smf_batch_problem_t p = d.c();

    smf_batch_options_t o;
    smf_batch_default_options(&o);
    EXPECT_TRUE(std::isinf(o.max_seconds));
    o.max_seconds = 0.0;
    EXPECT_EQ(smf_batch_solver_create(c.structure, &p, &o, &c.solver), SMF_BATCH_ERR_INVALID_ARG);
    o.max_seconds = 1e-9; // over before the first problem begins
    ASSERT_EQ(smf_batch_solver_create(c.structure, &p, &o, &c.solver), SMF_BATCH_OK) << smf_batch_last_error();
    smf_batch_result_t r = d.room();
    ASSERT_EQ(smf_batch_solve(c.solver, 1, &p, &r), SMF_BATCH_OK);
    EXPECT_EQ(r.status, SMF_BATCH_TIME_LIMIT);
    EXPECT_EQ(std::string(smf_batch_status_string(r.status)), "time limit");
    EXPECT_EQ(r.iterations, 0);
    EXPECT_TRUE(std::isinf(r.violation));
    EXPECT_EQ(d.x_out, d.start);
    EXPECT_EQ(d.row_mult_out, std::vector<double>(2, 0.0));
}

TEST(BatchCApi, ChainWithParametersAndAnInvalidProblem) {
    constexpr int n = 12;
    const BlockType type = block_type<Link, 8>();
    Structure s{n, n - 1, 2 * (n - 1), {type}, {}};
    std::vector<int> vars, rows, params;
    for (int k = 0; k + 1 < n; ++k) {
        s.blocks.push_back({0, {k, k + 1}, {k}, {2 * k, 2 * k + 1}});
        vars.insert(vars.end(), {k, k + 1});
        rows.push_back(k);
        params.insert(params.end(), {2 * k, 2 * k + 1});
    }
    std::vector<Data> data;
    for (int j = 0; j < 9; ++j) {
        Data d;
        d.start.assign(n, -1.0 + 0.1 * j);
        d.x_lower.assign(n, -kInf);
        d.x_upper.assign(n, kInf);
        d.x_upper[0] = 0.9 - 0.01 * j;
        d.row_lower.assign(n - 1, 0.5 + 0.05 * j);
        d.row_upper.assign(n - 1, kInf);
        for (int k = 0; k + 1 < n; ++k) d.params.insert(d.params.end(), {10.0 + j + k, 1.5 + 0.02 * j});
        data.push_back(d);
    }
    data[4].x_upper[3] = 2.0; // another kind of bounds: not solved, the others are

    CSolver c;
    c.structure = smf_batch_structure_create(n, n - 1, 2 * (n - 1));
    const smf_batch_block_type_t ct = c_type(type);
    int index = -1;
    ASSERT_EQ(smf_batch_structure_add_type(c.structure, &ct, &index), SMF_BATCH_OK);
    ASSERT_EQ(smf_batch_structure_add_blocks(c.structure, index, n - 1, vars.data(), rows.data(), params.data()),
              SMF_BATCH_OK);
    smf_batch_options_t o;
    smf_batch_default_options(&o);
    o.lanes = 2;
    o.threads = 2;
    o.race = 0;
    const smf_batch_problem_t pattern = data[0].c();
    ASSERT_EQ(smf_batch_solver_create(c.structure, &pattern, &o, &c.solver), SMF_BATCH_OK) << smf_batch_last_error();

    Options co;
    co.lanes = 2;
    co.threads = 2;
    co.race = false;
    BatchSolver cpp(s, data[0], co);
    std::vector<smf_batch_problem_t> cp;
    std::vector<smf_batch_result_t> cr;
    std::vector<Problem> problems;
    for (Data &d : data) {
        cp.push_back(d.c());
        cr.push_back(d.room());
        problems.push_back(d);
    }
    ASSERT_EQ(smf_batch_solve(c.solver, static_cast<int>(cp.size()), cp.data(), cr.data()), SMF_BATCH_OK);
    const std::vector<Result> want = cpp.solve(problems);
    for (std::size_t j = 0; j < data.size(); ++j) {
        SCOPED_TRACE(j);
        expect_same(cr[j], data[j], want[j]);
        EXPECT_EQ(cr[j].status, j == 4 ? SMF_BATCH_INVALID_PROBLEM : SMF_BATCH_SOLVED);
    }
    EXPECT_NE(std::string(cr[4].message).find("variable 3"), std::string::npos) << cr[4].message;
    EXPECT_EQ(data[4].x_out[0], -1.0); // the arrays of an invalid problem stay as they were

    const double x[] = {0.3, -0.7}, p[] = {7.0, 1.0};
    const double error = smf_batch_derivative_error(&ct, x, p);
    EXPECT_GE(error, 0.0);
    EXPECT_LT(error, 1e-6);
}

TEST(BatchCApi, Errors) {
    const BlockType type = block_type<Hs071, 8>();
    const smf_batch_block_type_t ct = c_type(type);
    CSolver c;
    c.structure = smf_batch_structure_create(4, 3, 0); // row 2 has no block
    int index = -1;
    ASSERT_EQ(smf_batch_structure_add_type(c.structure, &ct, &index), SMF_BATCH_OK);
    EXPECT_EQ(std::string(smf_batch_last_error()), "");

    const int vars[] = {0, 1, 2, 3}, rows[] = {0, 1};
    EXPECT_EQ(smf_batch_structure_add_blocks(c.structure, 1, 1, vars, rows, nullptr), SMF_BATCH_ERR_INVALID_ARG);
    EXPECT_NE(std::string(smf_batch_last_error()).find("block type"), std::string::npos);
    EXPECT_EQ(smf_batch_structure_add_blocks(c.structure, 0, 1, vars, nullptr, nullptr), SMF_BATCH_ERR_INVALID_ARG);
    ASSERT_EQ(smf_batch_structure_add_blocks(c.structure, 0, 1, vars, rows, nullptr), SMF_BATCH_OK);

    const std::vector<double> start{1, 5, 5, 1}, lower(4, 1.0), upper(4, 5.0), rl{25, 40, 0}, ru{kInf, 40, 1};
    const smf_batch_problem_t p{start.data(), lower.data(), upper.data(), rl.data(), ru.data(),
                                nullptr,      nullptr,      nullptr,      nullptr};
    EXPECT_EQ(smf_batch_solver_create(c.structure, &p, nullptr, &c.solver), SMF_BATCH_ERR_INVALID_ARG);
    EXPECT_EQ(c.solver, nullptr);
    EXPECT_NE(std::string(smf_batch_last_error()), "");

    smf_batch_options_t o;
    smf_batch_default_options(&o);
    o.abi_version = SMF_BATCH_C_ABI_VERSION + 1;
    EXPECT_EQ(smf_batch_solver_create(c.structure, &p, &o, &c.solver), SMF_BATCH_ERR_INVALID_ARG);
    EXPECT_EQ(smf_batch_solve(nullptr, 1, &p, nullptr), SMF_BATCH_ERR_INVALID_ARG);

    smf_batch_block_type_t half = ct;
    half.derivatives[0] = nullptr;
    EXPECT_EQ(smf_batch_structure_add_type(c.structure, &half, &index), SMF_BATCH_ERR_INVALID_ARG);
    EXPECT_EQ(smf_batch_structure_create(-1, 0, 0), nullptr);
    EXPECT_EQ(std::string(smf_batch_status_string(99)), "unknown");
    EXPECT_EQ(smf_batch_c_abi_version(), SMF_BATCH_C_ABI_VERSION);
    EXPECT_EQ(smf_batch_native_lanes(), native_lanes());
    EXPECT_EQ(std::string(smf_batch_instruction_set()), instruction_set());
}

} // namespace
} // namespace smf::batch
