// Batches of robot planning problems: smf_batch against IPOPT, with the same compiled functions.
//
//   python benchmarks/robotics/batch_planners.py data car_50.bin car 50 64 100
//   bench_batch_planners car_50.bin [options]
//   bench_batch_planners quad_50.bin --change state --size 0.015 --out quad_50_state.bin    (replans, see change())
//   bench_batch_planners quad_50_state.bin --warm [options]
//
//   --solver batch|ipopt          smf_batch (default) or IPOPT
//   --threads n                   worker threads of smf_batch (1)
//   --lanes n                     problems each of them solves at once: 1, 2, 4 or 8 (0: as many as suit the cache)
//   --single                      smf_batch solves one problem after the other, each timed without the analysis
//   --reps n                      how often to solve everything (1)
//   --count n, --skip n           n problems of the file, without the first n
//   --no-race                     Options::race = false
//   --max-iterations n, --attempts n   Options::max_iterations and attempts
//   --max-seconds s               Options::max_seconds, and IPOPT's max_wall_time (with --mpc: for the replans only)
//   --warm                        start from the solutions in a file of replans
//   --ipopt-mu value              IPOPT's mu_init for warm starts (1e-4); its warm_start_*_push and _frac are 1e-6
//   --csv file                    append one line per problem
//   --linear-solver name          IPOPT's (ma97); --hsllib file: the library it is loaded from
//   --change kind --size s --out file   solve the problems, change them for a replan and write them with their
//   solutions
//   --mpc steps [--size s]        each problem is a robot that plans, follows its plan for one interval and plans
//                                 again from where it is, `steps` times (see run_mpc())
//   --receding                    with --mpc: a horizon of fixed length that moves on (change() with `shift`)
//
// The time of smf_batch includes the analysis, which IPOPT repeats for every problem.
#include "planner_blocks.hpp"

#include "batch/aligned_array.hpp"
#include "batch/evaluator.hpp"
#include "batch/model.hpp"
#include "smf/batch/batch_solver.hpp"

#if defined(SMF_HAS_IPOPT)
#include <IpStdCInterface.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace smf::batch;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

// ---- The data file: named arrays (batch_planners.py) ----

struct DataFile {
    std::map<std::string, std::vector<int>> ints;
    std::map<std::string, std::vector<double>> doubles;
    std::string planner;
    int num_vars = 0, num_rows = 0, num_params = 0, count = 0, first_seed = 0, intervals = 0;

    explicit DataFile(const std::string &file) {
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + file);
        const auto read = [&](auto &v) { in.read(reinterpret_cast<char *>(&v), sizeof v); };
        const auto read_all = [&](auto &v, std::int64_t n) {
            v.resize(static_cast<std::size_t>(n));
            in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof v[0]));
        };
        std::int32_t arrays = 0;
        read(arrays);
        for (int a = 0; a < arrays && in; ++a) {
            std::int32_t length = 0;
            std::string key;
            char type = 0;
            std::int64_t n = 0;
            read(length);
            read_all(key, length);
            read(type);
            read(n);
            if (type == 'i')
                read_all(ints[key], n);
            else
                read_all(doubles[key], n);
        }
        if (!in) throw std::runtime_error("cannot read " + file);
        const std::vector<int> &d = ints.at("dims");
        num_vars = d[0];
        num_rows = d[1];
        num_params = d[2];
        count = d[3];
        first_seed = d[6];
        intervals = d[7];
        const std::size_t name = file.find_last_of("/\\") + 1; // <planner>_...
        planner = file.substr(name, file.find_first_of("_.", name) - name);
    }

    std::span<const double> row(const char *key, int problem, int n) const {
        return std::span(doubles.at(key))
            .subspan(static_cast<std::size_t>(problem) * static_cast<std::size_t>(n), static_cast<std::size_t>(n));
    }
    /// Problem i; warm: with the solution of the problem before the change (written by change()) as its start.
    Problem problem(int i, bool warm = false) const {
        if (!warm)
            return {row("x0", i, num_vars),  row("lbx", i, num_vars), row("ubx", i, num_vars),
                    row("lbg", i, num_rows), row("ubg", i, num_rows), row("p", i, num_params)};
        return {row("old_x", i, num_vars),    row("lbx", i, num_vars),    row("ubx", i, num_vars),
                row("lbg", i, num_rows),      row("ubg", i, num_rows),    row("p", i, num_params),
                row("old_mult", i, num_rows), row("old_zl", i, num_vars), row("old_zu", i, num_vars)};
    }

    void write(const std::string &file) const {
        std::ofstream out(file, std::ios::binary);
        const auto put = [&](auto v) { out.write(reinterpret_cast<const char *>(&v), sizeof v); };
        const auto put_all = [&](const std::string &key, char type, const auto &v) {
            put(static_cast<std::int32_t>(key.size()));
            out << key << type;
            put(static_cast<std::int64_t>(v.size()));
            out.write(reinterpret_cast<const char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof v[0]));
        };
        put(static_cast<std::int32_t>(ints.size() + doubles.size()));
        for (const auto &[key, v] : ints) put_all(key, 'i', v);
        for (const auto &[key, v] : doubles) put_all(key, 'd', v);
        if (!out) throw std::runtime_error("cannot write " + file);
    }
};

// The blocks of each planner, in the order of PLANNERS in batch_planners.py.
std::vector<BlockType> block_types(const std::string &planner) {
    using namespace planners;
    if (planner == "car") return {car_int(), car_obs(), car_loop()};
    if (planner == "quad") return {quad_dyn(), quad_tree()};
    if (planner == "drone") return {drone_dyn(), drone_smooth(), drone_pair()};
    if (planner == "truck") return {truck_dyn(), truck_clear(), truck_end()};
    throw std::runtime_error("unknown planner " + planner);
}

Structure structure(const DataFile &d) {
    Structure s{d.num_vars, d.num_rows, d.num_params, block_types(d.planner), {}};
    const int *var = d.ints.at("inst_var").data(), *row = d.ints.at("inst_row").data(),
              *par = d.ints.at("inst_par").data();
    const auto take = [](const int *&from, int n) {
        from += n;
        return std::vector<int>(from - n, from);
    };
    for (const int t : d.ints.at("inst_type")) {
        const BlockType &b = s.types.at(static_cast<std::size_t>(t));
        s.blocks.push_back({t, take(var, b.num_vars), take(row, b.num_rows), take(par, b.num_params)});
    }
    return s;
}

// ---- Replans ----
//
// A robot that has moved plans again, from the plan it has. change() makes such problems from the problems of a file
// and their solutions, which it keeps for warm starts:
//   state      every component of the initial state moves by up to `size` times its range over the old plan;
//   obstacles  every obstacle coordinate moves by up to `size` metres (car: the side offset of its four
//              obstacles, by up to `size` times the half width of the track, 0.18 m);
//   advance    the robot has followed the old plan for one interval, which is resampled on the time that is left, and
//              then both of the above;
//   shift      the same with a horizon of fixed length that moves on by one interval: the time step stays, the plan
//              and its multipliers move by one stage, and the last stage repeats the old one. Where the final time is
//              a variable (quadrotor, truck), it is fixed at the old plan's, so the goal stays at the end of the
//              horizon and the objective keeps only its effort terms.
// The car has no initial state (a periodic lap), so it has only `obstacles`.

/// Where the stages of a planner are, in the numbering of batch_planners.py.
struct Layout {
    int N = 0, width = 0;             ///< intervals; entries of a stage
    std::function<int(int, int)> var; ///< variable of entry j of stage k, or -1 (the last stage has only the states)
    std::vector<int> states;          ///< the entries of a stage that are states
    bool free_time = false;           ///< variable 0 is the final time; otherwise parameter 0 is the time step
    struct Rows {
        int begin, width, stages, first; ///< rows of `stages` stages, from stage `first` on
    };
    std::vector<Rows> rows;
    int first_obstacle = 1, obstacles = 0; ///< parameters
    double unit = 1.0;                     ///< of an obstacle's move
};

Layout layout(const DataFile &d) {
    Layout q;
    const int N = q.N = d.intervals;
    if (d.planner == "quad" || d.planner == "truck") {
        const bool quad = d.planner == "quad";
        const int width = q.width = quad ? 16 : 8, states = quad ? 12 : 6;
        q.var = [=](int k, int j) { return k < N || j < states ? 1 + width * k + j : -1; };
        for (int j = 0; j < states; ++j) q.states.push_back(j);
        q.free_time = true;
        if (quad) {
            q.rows = {{0, 12, N, 0}, {12 * N, 24, N - 1, 1}}; // dynamics, trees
        } else {
            const int clear = (d.num_rows - 6 - 6 * N) / N;
            q.rows = {{0, 6, N, 0}, {6 * N, clear, N, 1}}; // dynamics, clearance (the last rows: the end, as they are)
        }
        q.obstacles = d.num_params - 1;
    } else if (d.planner == "drone") { // three drones; a stage has their states and inputs, the last one only states
        q.width = 48;
        q.var = [=](int k, int j) { return k < N ? 48 * k + j : j % 16 < 12 ? 48 * N + j / 16 * 12 + j % 16 : -1; };
        for (int j = 0; j < 48; ++j)
            if (j % 16 < 12) q.states.push_back(j);
        q.rows = {{0, 12, N, 0}, {12 * N, 12, N, 0}, {24 * N, 12, N, 0}, {36 * N, 6, N - 1, 1}}; // dynamics, distances
    } else {
        q.obstacles = 4;
        q.unit = 0.18;
    }
    return q;
}

/// The variables v of a plan after the first interval: stage k gets what the old plan had at stage 1 + k keep. With
/// keep = (N - 1) / N the plan is stretched over the time that is left; with keep = 1 it moves by one stage, and the
/// last stage repeats the old plan's last state and input.
void resample(const Layout &q, double *v, int size, double keep) {
    const std::vector<double> old(v, v + size);
    for (int k = 0; k <= q.N; ++k) {
        const double at = k == q.N ? q.N : 1.0 + k * keep;
        const int a = std::min(static_cast<int>(at), q.N - 1);
        const double b = at - a;
        for (int j = 0; j < q.width; ++j) {
            const int to = q.var(k, j), from = q.var(a, j), next = q.var(a + 1, j);
            if (to >= 0)
                v[to] = (1.0 - b) * old[static_cast<std::size_t>(from)] +
                        b * old[static_cast<std::size_t>(next >= 0 ? next : from)];
        }
    }
}

/// The same for the multipliers of rows that belong to stages.
void resample(const Layout::Rows &r, double *y, double keep) {
    const std::vector<double> old(y + r.begin, y + r.begin + r.width * r.stages);
    const int last = r.stages - 1;
    for (int k = 0; k <= last; ++k) {
        const double at = std::min(1.0 + (k + r.first) * keep - r.first, static_cast<double>(last));
        const int a = std::min(static_cast<int>(at), last - 1);
        const double b = at - a;
        for (int j = 0; j < r.width; ++j)
            y[r.begin + r.width * k + j] = (1.0 - b) * old[static_cast<std::size_t>(r.width * a + j)] +
                                           b * old[static_cast<std::size_t>(r.width * (a + 1) + j)];
    }
}

/// Changes the problems of d (see above) and adds the old solutions, as old_x, old_mult, old_zl and old_zu. Problem i
/// draws its random moves from seed + i.
void change(DataFile &d, const std::vector<Result> &old, const std::string &kind, double size,
            std::uint64_t seed = 77777) {
    const Layout q = layout(d);
    if (kind != "obstacles" && (q.states.empty() || (kind != "state" && kind != "advance" && kind != "shift")))
        throw std::runtime_error("no change " + kind + " for " + d.planner);
    const bool moves = kind == "advance" || kind == "shift";
    const auto at = [](int problem, int n) { return static_cast<std::size_t>(problem) * static_cast<std::size_t>(n); };
    std::vector<double> &xs = d.doubles["old_x"], &ys = d.doubles["old_mult"], &zl = d.doubles["old_zl"],
                        &zu = d.doubles["old_zu"], &lbx = d.doubles.at("lbx"), &ubx = d.doubles.at("ubx"),
                        &par = d.doubles.at("p");
    for (const Result &r : old) {
        xs.insert(xs.end(), r.x.begin(), r.x.end());
        ys.insert(ys.end(), r.row_mult.begin(), r.row_mult.end());
        zl.insert(zl.end(), r.x_lower_mult.begin(), r.x_lower_mult.end());
        zu.insert(zu.end(), r.x_upper_mult.begin(), r.x_upper_mult.end());
    }
    for (int i = 0; i < d.count; ++i) {
        std::uint64_t state = seed + static_cast<std::uint64_t>(i);
        const auto uniform = [&]() { // splitmix64, from -1 to 1
            std::uint64_t z = state += 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return static_cast<double>((z ^ (z >> 31)) >> 11) * 0x1.0p-52 - 1.0;
        };
        double *x = &xs[at(i, d.num_vars)];
        if (moves) {
            const double keep = kind == "shift" ? 1.0 : 1.0 - 1.0 / q.N;
            for (double *v : {x, &zl[at(i, d.num_vars)], &zu[at(i, d.num_vars)]}) resample(q, v, d.num_vars, keep);
            for (const Layout::Rows &r : q.rows) resample(r, &ys[at(i, d.num_rows)], keep);
            if (kind == "advance")
                (q.free_time ? x[0] : par[at(i, d.num_params)]) *= 1.0 - 1.0 / q.N;
            else if (q.free_time)
                lbx[at(i, d.num_vars)] = ubx[at(i, d.num_vars)] = x[0];
        }
        if (kind != "obstacles")
            for (const int j : q.states) {
                double low = HUGE_VAL, high = -HUGE_VAL;
                for (int k = 0; k < q.N; ++k) {
                    low = std::min(low, x[q.var(k, j)]);
                    high = std::max(high, x[q.var(k, j)]);
                }
                const std::size_t e = at(i, d.num_vars) + static_cast<std::size_t>(q.var(0, j));
                const double from = moves ? x[q.var(0, j)] : lbx[e];
                lbx[e] = ubx[e] = from + size * (high - low) * uniform();
            }
        if (kind != "state")
            for (int k = 0; k < q.obstacles; ++k)
                par[at(i, d.num_params) + static_cast<std::size_t>(q.first_obstacle + k)] += size * q.unit * uniform();
    }
}

// ---- Results ----

struct Solved {
    int status = 0; ///< 0 solved, 1 acceptable level, 2 failed, 3 out of time (failed too)
    int iterations = 0, restoration = 0, starts = 1;
    int warm_retries = 0; ///< smf_batch: warm starts begun again with a larger barrier parameter (--mpc)
    double seconds = 0.0; ///< of this problem alone (IPOPT, --single, --mpc)
    std::vector<double> x;
    std::vector<double> row_mult, x_lower_mult, x_upper_mult; ///< as in Result
};

/// Objective and largest violation at x, the same way for every solver.
class Checker {
public:
    explicit Checker(const DataFile &d)
        : d_(d), m_(structure(d), d.problem(0)), functions_(m_), x_(static_cast<std::size_t>(m_.num_vars)),
          params_(static_cast<std::size_t>(m_.num_params)), ones_(static_cast<std::size_t>(m_.num_rows)),
          g_(static_cast<std::size_t>(m_.num_rows)) {
        std::fill_n(ones_.data(), ones_.size(), 1.0);
    }
    void operator()(int problem, const std::vector<double> &x, double &objective, double &violation) {
        const Problem p = d_.problem(problem);
        violation = 0.0;
        const auto within = [&](double v, double lower, double upper) {
            violation = std::max({violation, lower - v, v - upper, std::isfinite(v) ? 0.0 : HUGE_VAL});
        };
        for (std::size_t k = 0; k < x_.size(); ++k) {
            const auto v = static_cast<std::size_t>(m_.old_var[k]);
            x_.data()[k] = x[v];
            within(x[v], p.x_lower[v], p.x_upper[v]);
        }
        std::copy(p.params.begin(), p.params.end(), params_.data());
        functions_.values(x_.data(), params_.data(), ones_.data(), &objective, g_.data());
        for (std::size_t k = 0; k < g_.size(); ++k)
            within(g_.data()[k], p.row_lower[static_cast<std::size_t>(m_.old_row[k])],
                   p.row_upper[static_cast<std::size_t>(m_.old_row[k])]);
    }

private:
    const DataFile &d_;
    Model m_;
    Evaluator<1> functions_;
    AlignedArray x_, params_, ones_, g_;
};

#if defined(SMF_HAS_IPOPT)
/// IPOPT through its C interface, on the variables that are not fixed.
class Ipopt {
public:
    Ipopt(const DataFile &d, std::string linear_solver, std::string library, bool warm, double warm_mu,
          double max_seconds = HUGE_VAL)
        : max_seconds_(max_seconds), d_(d), m_(structure(d), d.problem(0)), functions_(m_),
          linear_solver_(std::move(linear_solver)), library_(std::move(library)), warm_(warm), warm_mu_(warm_mu),
          x_(size(m_.num_vars)), params_(size(m_.num_params)), ones_(size(m_.num_rows)), g_(size(m_.num_rows)),
          grad_(size(m_.num_vars)), jac_(size(m_.num_jac) + 1), hess_(size(m_.num_hess) + 1), mult_(size(m_.num_rows)) {
        std::fill_n(ones_.data(), ones_.size(), 1.0);
    }

    Solved solve(int problem) {
        const Problem p = d_.problem(problem, warm_);
        const auto vars = [&](std::span<const double> v) {
            std::vector<double> r;
            for (int k = 0; k < m_.num_free; ++k) r.push_back(v[size(m_.old_var[size(k)])]);
            return r;
        };
        const auto rows = [&](std::span<const double> v) {
            std::vector<double> r;
            for (const int k : m_.old_row) r.push_back(v[size(k)]);
            return r;
        };
        std::vector<double> xl = vars(p.x_lower), xu = vars(p.x_upper), gl = rows(p.row_lower), gu = rows(p.row_upper),
                            x = vars(p.start);
        for (int k = m_.num_free; k < m_.num_vars; ++k) x_.data()[k] = p.x_lower[size(m_.old_var[size(k)])];
        std::copy(p.params.begin(), p.params.end(), params_.data());
        have_values_ = false;
        iterations_ = restoration_ = 0;
        const auto begin = Clock::now();
        const IpoptProblem nlp =
            CreateIpoptProblem(m_.num_free, xl.data(), xu.data(), m_.num_rows, gl.data(), gu.data(), m_.num_jac,
                               m_.num_hess, 0, &objective, &constraints, &gradient, &jacobian, &hessian);
        if (!nlp) throw std::runtime_error("CreateIpoptProblem failed");
        const auto option = [&](std::string name, std::string value) {
            if (!AddIpoptStrOption(nlp, name.data(), value.data()))
                throw std::runtime_error("IPOPT refuses the option " + name);
        };
        option("sb", "yes");
        option("linear_solver", linear_solver_);
        if (!library_.empty()) option("hsllib", library_);
        std::string print = "print_level";
        AddIpoptIntOption(nlp, print.data(), 0);
        SetIntermediateCallback(nlp, &progress);
        if (std::isfinite(max_seconds_)) {
            std::string name = "max_wall_time";
            if (!AddIpoptNumOption(nlp, name.data(), max_seconds_))
                throw std::runtime_error("IPOPT refuses the option " + name);
        }
        // In: the multipliers of a warm start. Out: those of the solution.
        std::vector<double> y(size(m_.num_rows)), zl(size(m_.num_free)), zu(size(m_.num_free));
        if (warm_) {
            y = rows(p.row_mult);
            zl = vars(p.x_lower_mult);
            zu = vars(p.x_upper_mult);
            option("warm_start_init_point", "yes");
            const auto number = [&](std::string name, double value) {
                if (!AddIpoptNumOption(nlp, name.data(), value))
                    throw std::runtime_error("IPOPT refuses the option " + name);
            };
            number("mu_init", warm_mu_);
            for (const char *name : {"warm_start_bound_push", "warm_start_bound_frac", "warm_start_slack_bound_push",
                                     "warm_start_slack_bound_frac", "warm_start_mult_bound_push"})
                number(name, 1e-6);
        }
        double f = 0.0;
        const int status =
            static_cast<int>(IpoptSolve(nlp, x.data(), nullptr, &f, y.data(), zl.data(), zu.data(), this));
        FreeIpoptProblem(nlp);
        Solved r;
        r.seconds = seconds(begin);
        r.status = status == 0 || status == 1 ? status : status == Maximum_WallTime_Exceeded ? 3 : 2;
        r.iterations = iterations_;
        r.restoration = restoration_;
        r.x.resize(size(m_.num_vars));
        for (int k = 0; k < m_.num_vars; ++k)
            r.x[size(m_.old_var[size(k)])] = k < m_.num_free ? x[size(k)] : x_.data()[k];
        r.row_mult.assign(size(d_.num_rows), 0.0);
        for (std::size_t k = 0; k < m_.old_row.size(); ++k) r.row_mult[size(m_.old_row[k])] = y[k];
        r.x_lower_mult.assign(size(d_.num_vars), 0.0);
        r.x_upper_mult.assign(size(d_.num_vars), 0.0);
        for (int k = 0; k < m_.num_free; ++k) {
            r.x_lower_mult[size(m_.old_var[size(k)])] = zl[size(k)];
            r.x_upper_mult[size(m_.old_var[size(k)])] = zu[size(k)];
        }
        return r;
    }

private:
    static std::size_t size(int n) { return static_cast<std::size_t>(n); }
    static Ipopt &self(void *user) { return *static_cast<Ipopt *>(user); }
    void move_to(const double *x, bool is_new) {
        if (!is_new) return;
        std::copy_n(x, m_.num_free, x_.data());
        have_values_ = false;
    }
    void values() {
        if (!have_values_) functions_.values(x_.data(), params_.data(), ones_.data(), &f_, g_.data());
        have_values_ = true;
    }
    void derivatives(double weight, const double *mult, bool second) {
        *weight_.data() = weight;
        functions_.derivatives(x_.data(), params_.data(), ones_.data(), weight_.data(), mult, grad_.data(), jac_.data(),
                               second ? hess_.data() : nullptr);
    }
    static bool objective(ipindex, ipnumber *x, bool is_new, ipnumber *out, UserDataPtr user) {
        Ipopt &s = self(user);
        s.move_to(x, is_new);
        s.values();
        *out = s.f_;
        return std::isfinite(s.f_);
    }
    static bool constraints(ipindex, ipnumber *x, bool is_new, ipindex m, ipnumber *out, UserDataPtr user) {
        Ipopt &s = self(user);
        s.move_to(x, is_new);
        s.values();
        std::copy_n(s.g_.data(), m, out);
        return true;
    }
    static bool gradient(ipindex n, ipnumber *x, bool is_new, ipnumber *out, UserDataPtr user) {
        Ipopt &s = self(user);
        s.move_to(x, is_new);
        s.derivatives(0.0, s.mult_.data(), false);
        std::copy_n(s.grad_.data(), n, out);
        return true;
    }
    static bool jacobian(ipindex, ipnumber *x, bool is_new, ipindex, ipindex n, ipindex *row, ipindex *col,
                         ipnumber *out, UserDataPtr user) {
        Ipopt &s = self(user);
        if (!out) {
            std::copy_n(s.m_.jac_row.data(), n, row);
            std::copy_n(s.m_.jac_col.data(), n, col);
            return true;
        }
        s.move_to(x, is_new);
        s.derivatives(0.0, s.mult_.data(), false);
        std::copy_n(s.jac_.data(), n, out);
        return true;
    }
    static bool hessian(ipindex, ipnumber *x, bool is_new, ipnumber weight, ipindex m, ipnumber *mult, bool, ipindex n,
                        ipindex *row, ipindex *col, ipnumber *out, UserDataPtr user) {
        Ipopt &s = self(user);
        if (!out) {
            std::copy_n(s.m_.hess_row.data(), n, row);
            std::copy_n(s.m_.hess_col.data(), n, col);
            return true;
        }
        s.move_to(x, is_new);
        std::copy_n(mult, m, s.mult_.data());
        s.derivatives(weight, s.mult_.data(), true);
        std::copy_n(s.hess_.data(), n, out);
        return true;
    }
    static bool progress(ipindex mode, ipindex iteration, ipnumber, ipnumber, ipnumber, ipnumber, ipnumber, ipnumber,
                         ipnumber, ipnumber, ipindex, UserDataPtr user) {
        self(user).iterations_ = iteration;
        self(user).restoration_ += mode == 1;
        return true;
    }

    double max_seconds_; ///< IPOPT's max_wall_time, when finite
    const DataFile &d_;
    Model m_;
    Evaluator<1> functions_;
    std::string linear_solver_, library_;
    bool warm_;
    double warm_mu_;
    AlignedArray x_, params_, ones_, g_, grad_, jac_, hess_, mult_, weight_{1};
    double f_ = 0.0;
    bool have_values_ = false;
    int iterations_ = 0, restoration_ = 0;
};
#endif

// ---- Runs ----

struct Arguments {
    std::string file, solver = "batch", csv, linear_solver = "ma97", library, change, out;
    int threads = 1, lanes = 0, reps = 1, count = 1 << 30, skip = 0, max_iterations = 3000, attempts = 2, mpc = 0;
    bool race = true, warm = false, single = false, receding = false;
    double size = 0.015, ipopt_mu = 1e-4, max_seconds = HUGE_VAL;
};

Options options(const Arguments &a) {
    Options o;
    o.threads = a.threads;
    o.lanes = a.lanes;
    o.race = a.race;
    o.max_iterations = a.max_iterations;
    o.attempts = a.attempts;
    o.max_seconds = a.max_seconds;
    return o;
}

Solved to_solved(const Result &r, double seconds) {
    Solved s;
    s.status = r.status == Status::Solved       ? 0
               : r.status == Status::Acceptable ? 1
               : r.status == Status::TimeLimit  ? 3
                                                : 2;
    s.iterations = r.iterations;
    s.restoration = r.restoration_iterations;
    s.starts = r.starts;
    s.seconds = seconds;
    s.x = r.x;
    s.row_mult = r.row_mult;
    s.x_lower_mult = r.x_lower_mult;
    s.x_upper_mult = r.x_upper_mult;
    return s;
}

std::vector<Solved> run_batch(const DataFile &d, const std::vector<int> &which, const Arguments &a, double &time) {
    std::vector<Problem> problems;
    for (const int i : which) problems.push_back(d.problem(i, a.warm));
    const Structure s = structure(d);
    const auto begin = Clock::now();
    BatchSolver solver(s, problems.at(0), options(a));
    const double analysis = seconds(begin);
    std::vector<Result> results;
    std::vector<double> each(problems.size(), 0.0);
    if (a.single) {
        time = 0.0;
        for (std::size_t k = 0; k < problems.size(); ++k) {
            const auto from = Clock::now();
            results.push_back(std::move(solver.solve(std::span(problems).subspan(k, 1)).at(0)));
            time += each[k] = seconds(from);
        }
    } else {
        results = solver.solve(problems);
        time = seconds(begin);
    }
    std::vector<Solved> out;
    for (std::size_t k = 0; k < results.size(); ++k) {
        const Result &r = results[k];
        out.push_back(to_solved(r, each[k]));
    }
    const Stats &t = solver.stats();
    const double total = t.evaluate + t.assemble + t.factor + t.solve + t.line_search + t.other;
    std::printf(
        "  %d lanes, system %d, factor %ld, analysis %.1f ms, lanes busy %.0f%%, restarts %ld, races %ld, warm retries "
        "%ld; evaluation %.0f%%, assembly %.0f%%, factorization %.0f%%, solves %.0f%%, line search %.0f%%, other "
        "%.0f%%\n",
        solver.lanes(), solver.system_size(), solver.factor_entries(), 1e3 * analysis, 100.0 * t.lanes_busy, t.restarts,
        t.races, t.warm_retries, 100.0 * t.evaluate / total, 100.0 * t.assemble / total, 100.0 * t.factor / total,
        100.0 * t.solve / total, 100.0 * t.line_search / total, 100.0 * t.other / total);
    return out;
}

std::vector<Solved> run(const DataFile &d, const std::vector<int> &which, const Arguments &a, double &time) {
    if (a.solver == "batch") return run_batch(d, which, a, time);
#if defined(SMF_HAS_IPOPT)
    if (a.solver == "ipopt") {
        Ipopt ipopt(d, a.linear_solver, a.library, a.warm, a.ipopt_mu, a.max_seconds);
        std::vector<Solved> out;
        time = 0.0;
        for (const int i : which) {
            out.push_back(ipopt.solve(i));
            time += out.back().seconds;
        }
        return out;
    }
#endif
    throw std::runtime_error("no solver " + a.solver + " in this build");
}

void write_csv(const std::string &file, const DataFile &d, const std::vector<int> &which,
               const std::vector<Solved> &solved, const std::string &solver) {
    const bool empty = !std::ifstream(file).good();
    std::ofstream out(file, std::ios::app);
    if (!out) throw std::runtime_error("cannot write " + file);
    if (empty)
        out << "solver,planner,intervals,seed,status,iterations,restoration_iterations,starts,objective,violation,"
               "seconds\n";
    Checker check(d); // the problems as changed; their starts do not matter
    for (std::size_t k = 0; k < which.size(); ++k) {
        const Solved &r = solved[k];
        double objective = 0.0, violation = 0.0;
        check(which[k], r.x, objective, violation);
        char line[256];
        std::snprintf(line, sizeof line, "%d,%d,%d,%d,%d,%d,%.12g,%.2e,%.6f", d.intervals, d.first_seed + which[k],
                      r.status, r.iterations, r.restoration, r.starts, objective, violation, r.seconds);
        out << solver << ',' << d.planner << ',' << line << '\n';
    }
}

/// Keeps the first `count` problems of d.
void keep_first(DataFile &d, int count) {
    d.count = std::min(d.count, count);
    d.ints.at("dims")[3] = d.count;
    for (const auto &[key, n] : {std::pair{"lbx", d.num_vars},
                                 {"ubx", d.num_vars},
                                 {"x0", d.num_vars},
                                 {"lbg", d.num_rows},
                                 {"ubg", d.num_rows},
                                 {"p", d.num_params}})
        d.doubles.at(key).resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(d.count));
}

// ---- A robot in a loop (--mpc) ----
//
// Each problem of the file is a robot. It plans (a cold start), follows the plan for one interval, and plans again
// from where it is: change() with `advance` (the car: `obstacles`) and `size`, with new random moves at every step, so
// that the robot is not quite where the plan said and the obstacles move. Each replan starts warm from the robot's
// last plan and is solved alone and timed alone: with smf_batch in one lane after one analysis, with IPOPT a call of
// its own. A robot whose replan fails keeps its last plan, and its next replan starts again from the same point of that
// plan with new random moves: it does not move along the old plan in between. Every solver follows its own plans, so
// after a few steps the solvers no longer solve the same problems. With --receding the change is `shift`: the horizon
// keeps its length and moves on by one interval, instead of ending at the same time (the goal) at every step.

Result as_result(const Solved &s) {
    Result r;
    r.status = s.status == 0 ? Status::Solved : s.status == 1 ? Status::Acceptable : Status::StepFailed;
    r.iterations = s.iterations;
    r.x = s.x;
    r.row_mult = s.row_mult;
    r.x_lower_mult = s.x_lower_mult;
    r.x_upper_mult = s.x_upper_mult;
    return r;
}

void run_mpc(DataFile &d, const Arguments &a) {
    const std::string kind = d.planner == "car" ? "obstacles" : a.receding ? "shift" : "advance";
    keep_first(d, a.count);
    std::unique_ptr<BatchSolver> batch, first_batch; // the replans', and the first plans' without a time limit
#if defined(SMF_HAS_IPOPT)
    std::unique_ptr<Ipopt> cold, warm;
#endif
    if (a.solver != "batch") {
#if defined(SMF_HAS_IPOPT)
        if (a.solver != "ipopt") throw std::runtime_error("no solver " + a.solver);
#else
        throw std::runtime_error("no solver " + a.solver + " in this build");
#endif
    }
    // The solvers of the replans take the fixed variables from the problems they are made with, and `shift` fixes the
    // final time: with it they are made after the first change.
    const bool later = kind == "shift";
    Options o = options(a);
    o.threads = 1;
    o.lanes = 1; // one robot, one problem
    double analysis = 0.0;
    const auto make_replan_solver = [&]() {
        if (a.solver == "batch") {
            const auto begin = Clock::now();
            batch = std::make_unique<BatchSolver>(structure(d), d.problem(0), o);
            analysis = seconds(begin);
        }
#if defined(SMF_HAS_IPOPT)
        else
            warm = std::make_unique<Ipopt>(d, a.linear_solver, a.library, true, a.ipopt_mu, a.max_seconds);
#endif
    };
    if (!later) make_replan_solver();
    if (a.solver == "batch") {
        Options first = o;
        first.max_seconds = HUGE_VAL;
        if (std::isfinite(a.max_seconds) || later)
            first_batch = std::make_unique<BatchSolver>(structure(d), d.problem(0), first);
    }
#if defined(SMF_HAS_IPOPT)
    else
        cold = std::make_unique<Ipopt>(d, a.linear_solver, a.library, false, a.ipopt_mu);
#endif
    const auto solve = [&](int i, bool is_warm) -> Solved {
        if (a.solver == "batch") {
            const Problem p = d.problem(i, is_warm);
            BatchSolver &solver = is_warm || !first_batch ? *batch : *first_batch;
            const auto begin = Clock::now();
            const Result r = std::move(solver.solve(std::span(&p, 1)).at(0));
            const double t = seconds(begin);
            Solved s = to_solved(r, t);
            s.warm_retries = static_cast<int>(solver.stats().warm_retries);
            return s;
        }
#if defined(SMF_HAS_IPOPT)
        return (is_warm ? *warm : *cold).solve(i);
#else
        return {};
#endif
    };
    std::FILE *csv = nullptr;
    if (!a.csv.empty()) {
        const bool empty = !std::ifstream(a.csv).good();
        csv = std::fopen(a.csv.c_str(), "a");
        if (!csv) throw std::runtime_error("cannot write " + a.csv);
        if (empty)
            std::fputs(
                "solver,planner,intervals,seed,step,status,iterations,objective,violation,seconds,warm_retries\n", csv);
    }
    Checker check(d); // reads the problems of d as they are when it is called
    std::vector<Solved> plans;
    double first = 0.0;
    for (int i = 0; i < d.count; ++i) {
        plans.push_back(solve(i, false));
        first += plans.back().seconds;
        if (plans.back().status >= 2) throw std::runtime_error("the first plan of a robot failed");
    }
    std::vector<double> latency;
    long iterations = 0, retries = 0, warm_retries = 0;
    int failed = 0, late = 0;
    for (int step = 1; step <= a.mpc; ++step) {
        for (const char *key : {"old_x", "old_mult", "old_zl", "old_zu"}) d.doubles.erase(key);
        std::vector<Result> last;
        for (const Solved &s : plans) last.push_back(as_result(s));
        change(d, last, kind, a.size, 77777 + 1000003ull * static_cast<std::uint64_t>(step));
        if (step == 1 && later) make_replan_solver();
        for (int i = 0; i < d.count; ++i) {
            Solved s = solve(i, true);
            latency.push_back(s.seconds);
            iterations += s.iterations;
            retries += s.starts > 1;
            warm_retries += s.warm_retries;
            double objective = 0.0, violation = 0.0;
            check(i, s.x, objective, violation);
            if (csv)
                std::fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%.12g,%.2e,%.6f,%d\n", a.solver.c_str(), d.planner.c_str(),
                             d.intervals, d.first_seed + i, step, s.status, s.iterations, objective, violation,
                             s.seconds, s.warm_retries);
            if (s.status >= 2) {
                ++failed;
                late += s.status == 3;
            } else
                plans[static_cast<std::size_t>(i)] = std::move(s);
        }
    }
    if (csv) std::fclose(csv);
    std::vector<double> sorted = latency;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (const double t : sorted) sum += t;
    const auto quantile = [&](double q) {
        return sorted.empty() ? 0.0 : sorted[std::min(sorted.size() - 1, static_cast<std::size_t>(q * sorted.size()))];
    };
    const double n = static_cast<double>(std::max<std::size_t>(sorted.size(), 1));
    std::printf("%s, mpc: %d robots x %d steps (%s, size %g); analysis %.1f ms, first plans %.2f ms each; replans: "
                "mean %.3f ms, median %.3f ms, 95th %.3f ms, 99th %.3f ms, max %.3f ms; %.2f iterations; %ld second "
                "starts; %ld warm retries; %d failed (%d out of time)\n",
                a.solver.c_str(), d.count, a.mpc, kind.c_str(), a.size, 1e3 * analysis, 1e3 * first / d.count,
                1e3 * sum / n, 1e3 * quantile(0.5), 1e3 * quantile(0.95), 1e3 * quantile(0.99),
                1e3 * (sorted.empty() ? 0.0 : sorted.back()), static_cast<double>(iterations) / n, retries,
                warm_retries, failed, late);
}

Arguments parse(int argc, char **argv) {
    Arguments a;
    for (int i = 1; i < argc; ++i) {
        const std::string name = argv[i];
        const auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("no value after " + name);
            return argv[i];
        };
        if (name == "--solver")
            a.solver = value();
        else if (name == "--threads")
            a.threads = std::stoi(value());
        else if (name == "--lanes")
            a.lanes = std::stoi(value());
        else if (name == "--reps")
            a.reps = std::stoi(value());
        else if (name == "--count")
            a.count = std::stoi(value());
        else if (name == "--skip")
            a.skip = std::stoi(value());
        else if (name == "--no-race")
            a.race = false;
        else if (name == "--max-iterations")
            a.max_iterations = std::stoi(value());
        else if (name == "--max-seconds")
            a.max_seconds = std::stod(value());
        else if (name == "--attempts")
            a.attempts = std::stoi(value());
        else if (name == "--single")
            a.single = true;
        else if (name == "--warm")
            a.warm = true;
        else if (name == "--ipopt-mu")
            a.ipopt_mu = std::stod(value());
        else if (name == "--change")
            a.change = value();
        else if (name == "--mpc")
            a.mpc = std::stoi(value());
        else if (name == "--receding")
            a.receding = true;
        else if (name == "--size")
            a.size = std::stod(value());
        else if (name == "--out")
            a.out = value();
        else if (name == "--csv")
            a.csv = value();
        else if (name == "--linear-solver")
            a.linear_solver = value();
        else if (name == "--hsllib")
            a.library = value();
        else if (a.file.empty() && name[0] != '-')
            a.file = name;
        else
            throw std::runtime_error("unknown option " + name);
    }
    if (a.file.empty())
        throw std::runtime_error(
            "usage: bench_batch_planners <data file> [--solver batch|ipopt] [--threads n] [--reps n] [--csv file] ...");
    return a;
}

} // namespace

int main(int argc, char **argv) try {
    const Arguments a = parse(argc, argv);
    DataFile d(a.file);
    if (a.mpc > 0) {
        run_mpc(d, a);
        return 0;
    }
    if (!a.change.empty()) {
        if (a.out.empty()) throw std::runtime_error("--change needs --out");
        keep_first(d, a.count);
        std::vector<Problem> problems;
        for (int i = 0; i < d.count; ++i) problems.push_back(d.problem(i));
        Options o = options(a);
        o.race = false; // the same files on every run
        const std::vector<Result> old = BatchSolver(structure(d), problems.at(0), o).solve(problems);
        for (const Result &r : old)
            if (!r.ok()) throw std::runtime_error("a problem of the file was not solved");
        change(d, old, a.change, a.size);
        d.write(a.out);
        std::printf("%s: %d problems\n", a.out.c_str(), d.count);
        return 0;
    }
    if (a.warm && !d.doubles.count("old_x")) throw std::runtime_error("--warm needs a file made by --change");
    std::vector<int> which;
    for (int i = a.skip; i < d.count && i - a.skip < a.count; ++i) which.push_back(i);
    if (which.empty()) throw std::runtime_error("no problems");
    std::printf("%s N=%d: %zu problems, %d variables, %d rows\n", d.planner.c_str(), d.intervals, which.size(),
                d.num_vars, d.num_rows);
    for (int rep = 0; rep < a.reps; ++rep) {
        double time = 0.0;
        const std::vector<Solved> solved = run(d, which, a, time);
        long iterations = 0;
        const auto failed = std::count_if(solved.begin(), solved.end(), [](const Solved &r) { return r.status >= 2; });
        for (const Solved &r : solved) iterations += r.iterations;
        std::printf("%s, %d threads: %.4f s, %.2f problems/s, %ld iterations, %d failed\n", a.solver.c_str(),
                    a.solver == "ipopt" ? 1 : a.threads, time, static_cast<double>(which.size()) / time, iterations,
                    static_cast<int>(failed));
        std::fflush(stdout);
        if (rep == 0 && !a.csv.empty()) write_csv(a.csv, d, which, solved, a.solver);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
