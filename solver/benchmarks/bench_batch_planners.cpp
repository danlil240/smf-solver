// Batches of robot planning problems: smf_batch against IPOPT, with the same compiled functions.
//
//   python benchmarks/robotics/batch_planners.py data car_50.bin car 50 64 100
//   bench_batch_planners car_50.bin [options]
//
//   --solver batch|ipopt          smf_batch (default) or IPOPT
//   --threads n                   worker threads of smf_batch (1)
//   --lanes n                     problems each of them solves at once: 1, 2, 4 or 8 (0: as many as suit the cache)
//   --reps n                      how often to solve everything (1)
//   --count n, --skip n           n problems of the file, without the first n
//   --no-race                     Options::race = false
//   --csv file                    append one line per problem
//   --linear-solver name          IPOPT's (ma97); --hsllib file: the library it is loaded from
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
#include <map>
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
    Problem problem(int i) const {
        return {row("x0", i, num_vars),  row("lbx", i, num_vars), row("ubx", i, num_vars),
                row("lbg", i, num_rows), row("ubg", i, num_rows), row("p", i, num_params)};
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

// ---- Results ----

struct Solved {
    int status = 0; ///< 0 solved, 1 acceptable level, 2 failed
    int iterations = 0, restoration = 0, starts = 1;
    double seconds = 0.0; ///< of this problem alone (IPOPT)
    std::vector<double> x;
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
    Ipopt(const DataFile &d, std::string linear_solver, std::string library)
        : d_(d), m_(structure(d), d.problem(0)), functions_(m_), linear_solver_(std::move(linear_solver)),
          library_(std::move(library)), x_(size(m_.num_vars)), params_(size(m_.num_params)), ones_(size(m_.num_rows)),
          g_(size(m_.num_rows)), grad_(size(m_.num_vars)), jac_(size(m_.num_jac) + 1), hess_(size(m_.num_hess) + 1),
          mult_(size(m_.num_rows)) {
        std::fill_n(ones_.data(), ones_.size(), 1.0);
    }

    Solved solve(int problem) {
        const Problem p = d_.problem(problem);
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
        double f = 0.0;
        const int status = static_cast<int>(IpoptSolve(nlp, x.data(), nullptr, &f, nullptr, nullptr, nullptr, this));
        FreeIpoptProblem(nlp);
        Solved r;
        r.seconds = seconds(begin);
        r.status = status == 0 || status == 1 ? status : 2;
        r.iterations = iterations_;
        r.restoration = restoration_;
        r.x.resize(size(m_.num_vars));
        for (int k = 0; k < m_.num_vars; ++k)
            r.x[size(m_.old_var[size(k)])] = k < m_.num_free ? x[size(k)] : x_.data()[k];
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

    const DataFile &d_;
    Model m_;
    Evaluator<1> functions_;
    std::string linear_solver_, library_;
    AlignedArray x_, params_, ones_, g_, grad_, jac_, hess_, mult_, weight_{1};
    double f_ = 0.0;
    bool have_values_ = false;
    int iterations_ = 0, restoration_ = 0;
};
#endif

// ---- Runs ----

struct Arguments {
    std::string file, solver = "batch", csv, linear_solver = "ma97", library;
    int threads = 1, lanes = 0, reps = 1, count = 1 << 30, skip = 0;
    bool race = true;
};

std::vector<Solved> run_batch(const DataFile &d, const std::vector<int> &which, const Arguments &a, double &time) {
    std::vector<Problem> problems;
    for (const int i : which) problems.push_back(d.problem(i));
    const Structure s = structure(d);
    Options o;
    o.threads = a.threads;
    o.lanes = a.lanes;
    o.race = a.race;
    const auto begin = Clock::now();
    BatchSolver solver(s, problems.at(0), o);
    const double analysis = seconds(begin);
    const std::vector<Result> results = solver.solve(problems);
    time = seconds(begin);
    std::vector<Solved> out;
    for (const Result &r : results)
        out.push_back({r.status == Status::Solved       ? 0
                       : r.status == Status::Acceptable ? 1
                                                        : 2,
                       r.iterations, r.restoration_iterations, r.starts, 0.0, r.x});
    const Stats &t = solver.stats();
    const double total = t.evaluate + t.assemble + t.factor + t.solve + t.line_search + t.other;
    std::printf(
        "  %d lanes, system %d, factor %ld, analysis %.1f ms, lanes busy %.0f%%, restarts %ld, races %ld; evaluation "
        "%.0f%%, assembly %.0f%%, factorization %.0f%%, solves %.0f%%, line search %.0f%%, other %.0f%%\n",
        solver.lanes(), solver.system_size(), solver.factor_entries(), 1e3 * analysis, 100.0 * t.lanes_busy, t.restarts,
        t.races, 100.0 * t.evaluate / total, 100.0 * t.assemble / total, 100.0 * t.factor / total,
        100.0 * t.solve / total, 100.0 * t.line_search / total, 100.0 * t.other / total);
    return out;
}

std::vector<Solved> run(const DataFile &d, const std::vector<int> &which, const Arguments &a, double &time) {
    if (a.solver == "batch") return run_batch(d, which, a, time);
#if defined(SMF_HAS_IPOPT)
    if (a.solver == "ipopt") {
        Ipopt ipopt(d, a.linear_solver, a.library);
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
    Checker check(d);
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
    const DataFile d(a.file);
    std::vector<int> which;
    for (int i = a.skip; i < d.count && i - a.skip < a.count; ++i) which.push_back(i);
    if (which.empty()) throw std::runtime_error("no problems");
    std::printf("%s N=%d: %zu problems, %d variables, %d rows\n", d.planner.c_str(), d.intervals, which.size(),
                d.num_vars, d.num_rows);
    for (int rep = 0; rep < a.reps; ++rep) {
        double time = 0.0;
        const std::vector<Solved> solved = run(d, which, a, time);
        long iterations = 0;
        const auto failed = std::count_if(solved.begin(), solved.end(), [](const Solved &r) { return r.status == 2; });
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
