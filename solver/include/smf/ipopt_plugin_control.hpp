#pragma once
// ipopt_plugin_control.hpp — the Control and IpmControl the smf_ma97 plugin
// (src/smf_ma97_plugin.cpp, libsmf_ma97) factorizes IPOPT's KKT systems with.
//
// One source of truth for the plugin and the benchmark harness
// (bench_replay --track ipopt-plugin), header-only so both use it without a
// new library source. The plugin maps every MA97 control block it receives
// through apply_ma97_options(), and the harness builds its Control with
// ipopt_plugin_control() from the same defaults.

#include "smf/control.hpp"
#include "smf/ipm_session.hpp"
#include "smf/threading.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace smf {

/// The HSL MA97 control fields (ma97_control_d) the plugin reads. The member
/// defaults are the plugin's ma97_default_control_d(), which IPOPT calls and
/// then overrides with its own ma97_* options; under IPOPT's defaults
/// (ma97_nemin 8, ma97_small 1e-20, ma97_u 1e-8, ma97_order auto,
/// ma97_scaling dynamic: the first factorizations unscaled) the values IPOPT
/// passes equal these.
struct Ma97Options {
    int    action       = 0;     // 0: continue on singular (Control::continue_on_singular)
    int    nemin        = 8;     // > 0: Control::nemin
    double multiplier   = 1.2;   // > 0: Control::factor_memory_multiplier
    int    ordering     = 5;     // 0/1 AMD, 3 METIS, else AutoParallel
    int    print_level  = -1;
    int    scaling      = 0;     // <= 0 none, 1 matching, 2-4 equilibration, else invalid
    double small        = 1e-20; // > 0: Control::small_pivot
    double u            = 1e-8;  // in [0, 0.5]: Control::pivot_u
    int    solve_blas3  = 1;
    int    solve_mf     = 1;
};

/// Where the plugin's thread count came from (plugin_threads_resolve()).
enum class PluginThreadsSource { SmfNumThreads, OmpNumThreads, PerformanceCores };

struct PluginThreads {
    int threads = 1;
    PluginThreadsSource source = PluginThreadsSource::PerformanceCores;
};

/// The largest thread count the plugin takes from the environment; larger
/// values are clamped to it.
inline constexpr int kPluginMaxThreads = 4096;

/// A positive int at the start of `v` (OMP_NUM_THREADS may be a list per
/// nesting level, "a,b": the first, the outer level's, counts), else 0.
/// Surrounding whitespace (also a trailing \r\n) is ignored; values above
/// kPluginMaxThreads are clamped to it.
inline int plugin_threads_parse(const char *v)
{
    if (v == nullptr)
        return 0;
    const auto space = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    while (space(*v))
        ++v;
    if (*v < '0' || *v > '9')
        return 0;  // no sign, no empty value
    char *end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n <= 0)
        return 0;
    while (space(*end))
        ++end;
    if (*end != '\0' && *end != ',')
        return 0;
    return n > kPluginMaxThreads ? kPluginMaxThreads : static_cast<int>(n);
}

/// The plugin's Control::num_threads from these environment values (null:
/// unset), first match wins:
///  1. SMF_NUM_THREADS, a positive int: smf's own override;
///  2. (no IPOPT option: IPOPT has no ma97 thread option, and the plugin
///     sees only MA97's control block, which has no thread field either);
///  3. OMP_NUM_THREADS, a positive int (a list "a,b": its first entry);
///  4. `performance_cores`.
/// Why OpenMP's setting: real MA97 has no thread knob and factors on
/// OpenMP's default team (omp_get_max_threads(), from OMP_NUM_THREADS), so
/// a drop-in MA97 replacement inside IPOPT takes the same count. Without
/// OMP_NUM_THREADS the OpenMP runtimes default to every logical processor;
/// smf takes the performance cores instead: the physical cores (SMT
/// siblings add nothing to dense front kernels, and auto_threads trims the
/// count to what the tree repays anyway), and on a hybrid CPU only its
/// P-cores (smf::performance_core_count()): on an i9-12900K (8 P + 8
/// E-cores) 16 threads were slower than 8 on 51 of the 72 plugin-track
/// cases (geomean time vs serial 0.832 at 8 threads, 0.844 at 16; cont-300
/// and pde_control_250 1.16x, TSOPF_FS_b39_c30 1.12x, thermal1 1.10x slower
/// at 16; none more than 10% faster). On non-hybrid CPUs that is every
/// physical core. Only cores the process' affinity allows count (cpusets,
/// taskset, job objects; with the P-cores excluded, the allowed E-cores).
/// The explicit variables above are taken as given, also above the
/// performance core count. Invalid values (0, negative, text) are skipped
/// as unset.
/// Note: with num_threads > 1 the analysis changes too, not only the
/// factorization's speed: AutoParallel orders large matrices with parallel
/// nested dissection instead of serial METIS, also where only the threads
/// repay it (Control::auto_threads), and the matching trial runs
/// concurrently, so orderings, delays, fill and hence IPOPT's iterates can
/// differ from the serial plugin and depend on the thread count.
/// SMF_NUM_THREADS=1 restores the serial plugin; Control::deterministic
/// makes the results independent of the thread count.
inline PluginThreads plugin_threads_resolve(const char *smf_num_threads, const char *omp_num_threads,
                                            int performance_cores)
{
    if (const int t = plugin_threads_parse(smf_num_threads))
        return {t, PluginThreadsSource::SmfNumThreads};
    if (const int t = plugin_threads_parse(omp_num_threads))
        return {t, PluginThreadsSource::OmpNumThreads};
    return {std::max(1, performance_cores), PluginThreadsSource::PerformanceCores};
}

/// plugin_threads_resolve() of the current environment and
/// smf::performance_core_count(), read now (tests); the plugin uses
/// plugin_num_threads().
inline PluginThreads plugin_threads_from_env()
{
    return plugin_threads_resolve(std::getenv("SMF_NUM_THREADS"), std::getenv("OMP_NUM_THREADS"),
                                  performance_core_count());
}

/// The plugin's thread count: plugin_threads_from_env(), read once per
/// process, at its first use (as the plugin's other environment knobs):
/// later changes to SMF_NUM_THREADS / OMP_NUM_THREADS, and the host's
/// omp_set_num_threads() calls, have no effect on it.
inline PluginThreads plugin_threads()
{
    static const PluginThreads t = plugin_threads_from_env();
    return t;
}

inline int plugin_num_threads() { return plugin_threads().threads; }

inline const char *plugin_threads_source_name(PluginThreadsSource s)
{
    switch (s)
    {
    case PluginThreadsSource::SmfNumThreads:
        return "SMF_NUM_THREADS";
    case PluginThreadsSource::OmpNumThreads:
        return "OMP_NUM_THREADS";
    case PluginThreadsSource::PerformanceCores:
    default:
        return "performance cores";
    }
}

/// The plugin's pivoting policy (Control::pivoting) from SMF_PIVOTING:
/// unset or empty: Threshold (the default, accurate mode); "threshold" or
/// "static" (parse_pivoting()): that policy. Pivoting::Static is the opt-in
/// fast mode (PARDISO-like static pivoting, see Control::pivoting): not
/// guaranteed accurate on hard indefinite systems. In it the plugin keeps
/// its honest-inertia guard: a factor with a perturbed pivot (inexact
/// inertia) is reported to IPOPT as MA97's singular warning (flag 7), so
/// IPOPT regularizes instead of trusting the perturbed matrix's inertia.
/// Any other value is invalid: Threshold, with `valid` false (the plugin
/// warns once on stderr).
struct PluginPivoting {
    Pivoting pivoting = Pivoting::Threshold;
    bool valid = true;
};

inline PluginPivoting plugin_pivoting_resolve(const char *smf_pivoting)
{
    PluginPivoting r;
    if (smf_pivoting == nullptr || *smf_pivoting == '\0')
        return r;
    r.valid = parse_pivoting(smf_pivoting, r.pivoting);
    if (!r.valid)
        r.pivoting = Pivoting::Threshold;
    return r;
}

/// plugin_pivoting_resolve() of the current environment, read now (tests);
/// the plugin uses plugin_pivoting().
inline PluginPivoting plugin_pivoting_from_env()
{
    return plugin_pivoting_resolve(std::getenv("SMF_PIVOTING"));
}

/// The plugin's pivoting policy: plugin_pivoting_from_env() (SMF_PIVOTING).
inline Pivoting plugin_pivoting()
{
    const PluginPivoting r = plugin_pivoting_from_env();
    if (!r.valid) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "[smf_ma97] SMF_PIVOTING=\"%s\" is not threshold or static: threshold pivoting\n",
                         std::getenv("SMF_PIVOTING"));
        }
    }
    return r.pivoting;
}

/// SMF_PIVOT_SEARCH=off: Control::pivot_search_growth = 0, the first pivot
/// that passes IPOPT's threshold is taken, as up to smf 0.3.5. Otherwise
/// Control's default, which the session uses where it is needed
/// (IpmControl::search_on_demand) and with SMF_PIVOT_SEARCH=always everywhere.
inline double plugin_pivot_search_growth()
{
    const char *v = std::getenv("SMF_PIVOT_SEARCH");
    return v != nullptr && std::strcmp(v, "off") == 0 ? 0.0 : Control{}.pivot_search_growth;
}

/// SMF_SLACK_ELIM: Control::slack_elimination ("on", "auto"; "off" or unset:
/// Off, the default). `valid` is false for another value (then Off).
struct PluginSlackElimination {
    SlackElimination mode = SlackElimination::Off;
    bool valid = true;
};
inline PluginSlackElimination plugin_slack_elimination_resolve(const char *v)
{
    PluginSlackElimination r;
    if (v == nullptr || *v == '\0' || std::strcmp(v, "off") == 0)
        return r;
    if (std::strcmp(v, "on") == 0)
        r.mode = SlackElimination::On;
    else if (std::strcmp(v, "auto") == 0)
        r.mode = SlackElimination::Auto;
    else
        r.valid = false;
    return r;
}

/// The plugin's slack elimination (SMF_SLACK_ELIM), read once per process.
inline SlackElimination plugin_slack_elimination()
{
    static const SlackElimination m = [] {
        const PluginSlackElimination r = plugin_slack_elimination_resolve(std::getenv("SMF_SLACK_ELIM"));
        if (!r.valid)
            std::fprintf(stderr, "[smf_ma97] SMF_SLACK_ELIM=\"%s\" is not on, auto or off: off\n",
                         std::getenv("SMF_SLACK_ELIM"));
        return r.mode;
    }();
    return m;
}

/// The refactorization count the plugin tells the analysis to expect
/// (Control::expected_refactors): IPOPT refactors its KKT pattern at least
/// once per iteration, which pays for a costlier ordering (the compressed
/// METIS trial, the matching resume). 25: about the lower quartile of the
/// Mittelmann AMPL-NLP runs' iteration counts (21; median 55) and the median
/// of the PR #64 probe runs' factorizations (24.5). At 10, acopf_grid_160's
/// analysis kept compressed AMD (4.35 GF); from 12 it takes compressed METIS
/// (2.90 GF, 8T refactorization 34.7 -> 26.0 ms).
inline constexpr int kIpoptExpectedRefactors = 25;

/// Control::cascade_stop_ratio in the plugin: a factorization stops once its
/// front work would pass this many times the delay-free work, and at least
/// Control::cascade_stop_min_work (1e11), and IPOPT gets MA97's singular
/// warning (flag 7), on which it raises its regularization and refactors.
/// Mittelmann dirichlet_120 (linear objective, no variable bounds) with
/// neg_curv_test_tol: IPOPT resets the constraint multipliers to zero when it
/// leaves the restoration phase, so the next KKT has a Hessian of zeros, and
/// nothing on the diagonal of its 53,881 x rows that only 241 constraints
/// couple (rank at most 723 of 54,363). Every x column is delayed towards
/// the root, which heads for a dense 54k x 54k front (23 GB); smf, MA57 and
/// MA97 all passed 10 GB on that matrix. The cascades IPOPT runs into on the
/// Mittelmann and PGLib sets stay below both limits: at most 138 times the
/// delay-free work (qcqp1000-2c), and at most 5e10 front work.
inline constexpr double kPluginCascadeStopRatio = 32.0;

/// The cascade stop in force: kPluginCascadeStopRatio, or
/// SMF_PLUGIN_CASCADE_STOP (a positive ratio; "off": no stop), and the floor
/// SMF_PLUGIN_CASCADE_STOP_MIN_WORK (a positive front work) for experiments
/// and tests. Read with the rest of the control block (apply_ma97_options).
inline void plugin_cascade_stop(Control &out_ctrl)
{
    out_ctrl.cascade_stop_ratio = kPluginCascadeStopRatio;
    if (const char *v = std::getenv("SMF_PLUGIN_CASCADE_STOP"); v != nullptr && *v != '\0')
    {
        const double r = std::atof(v);
        if (std::strcmp(v, "off") == 0)
            out_ctrl.cascade_stop_ratio = -1.0;
        else if (r > 0.0)
            out_ctrl.cascade_stop_ratio = r;
    }
    if (const char *v = std::getenv("SMF_PLUGIN_CASCADE_STOP_MIN_WORK"); v != nullptr && std::atof(v) > 0.0)
        out_ctrl.cascade_stop_min_work = std::atof(v);
}

/// Apply one MA97 control block to `ctrl`, as the plugin does at every
/// analyse, factor and solve call: the mapped fields above plus the plugin's
/// fixed settings (expected_refactors = kIpoptExpectedRefactors, Control::delay_budget =
/// `delay_budget`; the plugin passes -1 except through its test seam;
/// Control::num_threads = `num_threads`, or plugin_num_threads() when it is
/// <= 0, as the plugin passes; Control::pivoting = `pivoting`, or
/// plugin_pivoting() (SMF_PIVOTING) when unset; Control::slack_elimination =
/// plugin_slack_elimination() (SMF_SLACK_ELIM)). The rest of the parallel configuration stays
/// at Control's defaults (auto_threads, top_tiles), as on the board's
/// multi-thread runs.
/// Returns false for an unsupported scaling value (MA97 flag -6); `ctrl` is
/// then partially updated, as before.
inline bool apply_ma97_options(Control &out_ctrl, const Ma97Options &opt, int delay_budget = -1,
                               int num_threads = 0, std::optional<Pivoting> pivoting = std::nullopt)
{
    out_ctrl.num_threads = num_threads > 0 ? num_threads : plugin_num_threads();
    out_ctrl.pivoting = pivoting ? *pivoting : plugin_pivoting();
    out_ctrl.slack_elimination = plugin_slack_elimination();
    out_ctrl.pivot_search_growth = plugin_pivot_search_growth();
    if (opt.nemin > 0)
        out_ctrl.nemin = opt.nemin;
    if (opt.u >= 0.0 && opt.u <= 0.5)
        out_ctrl.pivot_u = opt.u;
    if (opt.small > 0.0)
        out_ctrl.small_pivot = opt.small;
    out_ctrl.zero_pivot_tol = 0.0; // MA97's rule: `small` alone
    if (opt.multiplier > 0.0)
        out_ctrl.factor_memory_multiplier = opt.multiplier;
    out_ctrl.solve_use_blas3_single_rhs = (opt.solve_blas3 != 0);
    out_ctrl.solve_multifrontal_forward = (opt.solve_mf != 0);
    out_ctrl.continue_on_singular = (opt.action == 0);
    out_ctrl.matching_required = true;
    out_ctrl.print_level = opt.print_level;
    out_ctrl.expected_refactors = kIpoptExpectedRefactors;
    // No delay budget: delays are never traded for static pivots (inexact
    // inertia), except through the plugin's test seam.
    out_ctrl.delay_budget = delay_budget;
    plugin_cascade_stop(out_ctrl);

    switch (opt.ordering)
    {
    case 0:
    case 1:
        out_ctrl.ordering = OrderingMethod::AMD;
        break;
    case 3:
        out_ctrl.ordering = OrderingMethod::METIS;
        break;
    case 5:
    default:
        out_ctrl.ordering = OrderingMethod::AutoParallel;
        break;
    }

    // scaling <= 0 is "none", or the caller's own scale vector when factor
    // receives one (applied in the plugin's ma97_factor_d).
    if (opt.scaling <= 0)
    {
        out_ctrl.scaling = ScalingMethod::None;
        return true;
    }
    switch (opt.scaling)
    {
    case 1:
        out_ctrl.scaling = ScalingMethod::Matching;
        break;
    case 2:
    case 3:
    case 4:
        out_ctrl.scaling = ScalingMethod::Equilibration;
        break;
    default:
        return false;
    }
    return true;
}

/// The Control of the plugin's analysis and factorizations for the MA97
/// control block `opt`: a default Control, matrix_type = indefinite (IPOPT's
/// KKT systems), then apply_ma97_options() (num_threads: `num_threads`, or
/// plugin_num_threads() when <= 0; pivoting: `pivoting`, or
/// plugin_pivoting() when unset). std::nullopt for an invalid scaling
/// value. Everything else stays at Control's defaults, as in the plugin.
inline std::optional<Control> ipopt_plugin_control(const Ma97Options &opt = Ma97Options{}, int delay_budget = -1,
                                                   int num_threads = 0,
                                                   std::optional<Pivoting> pivoting = std::nullopt)
{
    Control ctrl;
    ctrl.matrix_type = MatrixType::RealSymmetricIndefinite;
    if (!apply_ma97_options(ctrl, opt, delay_budget, num_threads, pivoting))
        return std::nullopt;
    return ctrl;
}

/// The IpmControl of the plugin's IpmSession: every IPM feature off unless
/// enabled through the environment (read once per process):
/// SMF_IPM_ABORT=1 (inertia learning + early abort), SMF_IPM_REANALYSE=1,
/// SMF_IPM_STATIC=off|fallback|regularized, SMF_IPM_STATIC_ZERO=1,
/// SMF_IPM_SCALAR=1 (IpmControl::scalar_shift 1e-8; a value below 1 is the
/// shift itself). SMF_IPM_REFINE=off|matching|auto|on (IpmControl::refine) is
/// matching unless set: solves under an extreme MC64 scale are refined when
/// IPOPT does not do it (fast_step_computation). Refining all of them (auto)
/// saves iterations there, but costs more time than that on most problems
/// measured. The other exceptions are
/// SMF_IPM_RESCALE (IpmControl::rescue_scaling) and SMF_IPM_REORDER
/// (IpmControl::rescue_ordering), on unless "off": they act only where a
/// factorization breaks down or its delays multiply its work. IpmControl::
/// search_on_demand is on too, unless SMF_PIVOT_SEARCH=always.
inline IpmControl ipopt_plugin_ipm_control()
{
    const auto flag = [](const char *name) {
        const char *v = std::getenv(name);
        return v != nullptr && *v != '\0' && std::atoi(v) != 0;
    };
    const auto read_ipm = [&] {
        const bool abort_on = flag("SMF_IPM_ABORT");
        IpmControl ipm;
        ipm.learn_inertia = abort_on;
        ipm.abort_on_wrong_inertia = abort_on;
        ipm.reanalyse = flag("SMF_IPM_REANALYSE");
        const char *v = std::getenv("SMF_IPM_STATIC");
        if (v != nullptr && std::strcmp(v, "fallback") == 0)
            ipm.static_mode = StaticMode::Fallback;
        else if (v != nullptr && std::strcmp(v, "regularized") == 0)
            ipm.static_mode = StaticMode::Regularized;
        else
            ipm.static_mode = StaticMode::Off;
        ipm.static_as_zero = flag("SMF_IPM_STATIC_ZERO");
        if (const char *sc = std::getenv("SMF_IPM_SCALAR"); sc != nullptr)
            if (const double shift = std::atof(sc); shift > 0.0)
                ipm.scalar_shift = shift < 1.0 ? shift : 1e-8;
        const char *r = std::getenv("SMF_IPM_REFINE");
        if (r != nullptr && std::strcmp(r, "auto") == 0)
            ipm.refine = IpmRefine::Auto;
        else if (r != nullptr && std::strcmp(r, "on") == 0)
            ipm.refine = IpmRefine::On;
        else if (r != nullptr && std::strcmp(r, "off") == 0)
            ipm.refine = IpmRefine::Off;
        else
            ipm.refine = IpmRefine::Matching;
        const char *s = std::getenv("SMF_IPM_RESCALE");
        ipm.rescue_scaling = s == nullptr || std::strcmp(s, "off") != 0;
        const char *p = std::getenv("SMF_PIVOT_SEARCH");
        ipm.search_on_demand = p == nullptr || std::strcmp(p, "always") != 0;
        const char *o = std::getenv("SMF_IPM_REORDER");
        ipm.rescue_ordering = o == nullptr || std::strcmp(o, "off") != 0;
        return ipm;
    };
    return read_ipm();
}

/// SMF_PLUGIN_MC64=always: the plugin answers every MC64 request (scaling =
/// 1) with the matching scaling, also after the analysis rejected the
/// matching ordering (read once per process).
inline bool plugin_mc64_always()
{
    static const bool always = [] {
        const char *v = std::getenv("SMF_PLUGIN_MC64");
        return v != nullptr && std::strcmp(v, "always") == 0;
    }();
    return always;
}

/// An MC64 request that follows a rejected matching ordering is honoured
/// after a delay cascade: a factorization of this analysis whose front work
/// (Info::front_work) reached this many times the delay-free work
/// (delay_free_front_work). 16 is Control::scale_on_delay_ratio's limit (easy
/// cases stay below 9, cascades start at 28). Mittelmann qcqp1500-1c through
/// IPOPT: the slack diagonals grow to 1e8..1e16 from iteration 70, every
/// inequality multiplier's pivot -1/Sigma then fails the u = 1e-8 test and
/// is delayed into the dense top front (498 -> 10494 delays, 4.4M -> 144M
/// factor entries, 0.03 -> 7 s per factorization). IPOPT asks for MC64 four
/// times there; answered with the unit scale the cascade stayed to the end.
inline constexpr double kPluginCascadeWorkRatio = 16.0;

/// The cascade ratio in force: kPluginCascadeWorkRatio, or
/// SMF_PLUGIN_MC64_RATIO (a positive number, for experiments; read once per
/// process). SMF_PLUGIN_MC64=never: infinity, every request after a rejected
/// matching ordering gets the unit scale (the behaviour before the rule).
inline double plugin_mc64_cascade_ratio()
{
    static const double ratio = [] {
        const char *m = std::getenv("SMF_PLUGIN_MC64");
        if (m != nullptr && std::strcmp(m, "never") == 0)
            return HUGE_VAL;
        const char *v = std::getenv("SMF_PLUGIN_MC64_RATIO");
        const double r = (v != nullptr && *v != '\0') ? std::atof(v) : 0.0;
        return r > 0.0 ? r : kPluginCascadeWorkRatio;
    }();
    return ratio;
}

/// What the plugin remembers per analysis (MA97 akeep) to answer MC64
/// requests that follow a rejected matching ordering: whether unscaled
/// factorizations of it cascade. Shared with bench_replay's ipopt-plugin
/// track.
struct Ma97CascadeState {
    /// Front work over delay-free work of the latest factorization that ran
    /// to the end (0 before the first).
    double last_work_ratio = 0.0;
    /// An MC64 request was honoured after a cascade: later requests are
    /// honoured too. The scale IPOPT reuses goes stale as the iterates move,
    /// and a unit answer then would drop the scaling and restart the cascade.
    bool honoured = false;

    /// The delay-free front work of the analysis with serial
    /// `free_work_serial` (AnalysisKeep::serial; 0: none yet).
    std::uint64_t free_work_serial = 0;
    double free_work = 0.0;

    bool cascade() const { return honoured || last_work_ratio >= plugin_mc64_cascade_ratio(); }

    /// The delay-free front work of the analysis with this serial:
    /// `compute()` (delay_free_front_work of it), called once per analysis.
    template <class Compute> double free_work_of(std::uint64_t serial, Compute &&compute)
    {
        if (serial != free_work_serial)
        {
            free_work = compute();
            free_work_serial = serial;
        }
        return free_work;
    }

    /// After a factorization that ran to the end (ok or singular):
    /// `front_work` is its Info::front_work, `free_work` the analysis'
    /// delay_free_front_work(); `request_honoured`: it answered an MC64
    /// request made after a rejected matching ordering with a computed scale.
    void after_factor(double front_work, double free_work, bool request_honoured)
    {
        last_work_ratio = free_work > 0.0 ? front_work / free_work : 0.0;
        honoured = honoured || request_honoured;
    }
};

/// SMF_STALE_SCALE_RETRY (default 1): a factor made singular by a reused
/// scale is refactored once with a fresh matching scaling (read once per
/// process).
inline bool plugin_stale_scale_retry()
{
    static const bool retry = [] {
        const char *v = std::getenv("SMF_STALE_SCALE_RETRY");
        return (v == nullptr || *v == '\0') ? true : std::atoi(v) != 0;
    }();
    return retry;
}

/// The plugin's per-factorization scaling decision (ma97_factor_d), applied
/// to `ctrl` (the Control after apply_ma97_options for this call):
///  - unit_scale: an MC64 request (Matching) after the analysis rejected the
///    matching ordering is answered with no scaling, and the unit scale is
///    handed back (unless plugin_mc64_always(), or `cascade`);
///  - computed: the factorization computes a scaling, handed back in `scale`;
///  - reuse: no scaling requested and the caller passed a non-unit `scale`
///    (IPOPT's "reuse" strategies): ctrl.scaling = UserSupplied, and the
///    caller sets the session's user scale to `scale`;
///  - cascade_honoured: an MC64 request after a rejected matching ordering
///    that is honoured because of `cascade` (computed is set too).
/// `matching_rejected`: an analysis exists and its matching_rejected is set.
/// `cascade`: Ma97CascadeState::cascade() of this analysis: its unscaled
/// factorizations cascade, so IPOPT's request is honoured although the
/// matching ordering was rejected.
struct Ma97ScalingCall {
    bool unit_scale = false;
    bool computed = false;
    bool reuse = false;
    bool cascade_honoured = false;
};

inline Ma97ScalingCall ma97_scaling_call(Control &ctrl, bool matching_rejected, const double *scale, int n,
                                         bool cascade = false)
{
    Ma97ScalingCall r;
    const bool rejected_request = ctrl.scaling == ScalingMethod::Matching && matching_rejected;
    r.unit_scale = rejected_request && !plugin_mc64_always() && !cascade;
    r.cascade_honoured = rejected_request && !plugin_mc64_always() && cascade;
    if (r.unit_scale)
        ctrl.scaling = ScalingMethod::None;
    r.computed = ctrl.scaling != ScalingMethod::None;
    r.reuse = !r.computed && !r.unit_scale && scale != nullptr &&
              !std::all_of(scale, scale + n, [](double s) { return s == 1.0; });
    if (r.reuse)
        ctrl.scaling = ScalingMethod::UserSupplied;
    return r;
}

} // namespace smf
