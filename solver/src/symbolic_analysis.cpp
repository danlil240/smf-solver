#include "smf/analysis.hpp"
#include "smf/slack_elimination.hpp"
#include "smf/assembly_tree.hpp"
#include "smf/check_matrix.hpp"
#include "smf/determinism.hpp"
#include "smf/error.hpp"
#include "smf/etree.hpp"
#include "smf/ldlt_kernel.hpp"
#include "smf/ordering.hpp"
#include "smf/ordering_metis.hpp"
#include "smf/ordering_parallel_nd.hpp"
#include "smf/scalar_ldlt.hpp"
#include "smf/scaling_matching.hpp"
#include "smf/solver.hpp"
#include "smf/supernode.hpp"
#include "smf/sym_graph.hpp"
#include "parallel/thread_plan.hpp"
#include "prefault.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <system_error>
#include <thread>
#include <utility>

namespace smf
{

#if defined(SMF_HAS_METIS) && SMF_HAS_METIS
    static constexpr bool kHaveMetis = true;
#else
    static constexpr bool kHaveMetis = false;
#endif
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
    static constexpr bool kHaveAmd = true;
#else
    static constexpr bool kHaveAmd = false;
#endif

    // Matching ordering: a matched pair is kept together when either scaled
    // diagonal is below this (on the GHS_indef KKT set every pair has a zero
    // diagonal member, so the value barely matters).
    static constexpr double kMatchingPairTol = 0.1;

    // Auto policy: keep the matching ordering while its predicted flops are
    // within this factor of AMD's. Measured on GHS_indef and optim20: it wins
    // at ratios <= ~1.15 (bratu3d, boyd1/2, cont-201/300, kkt_eq_qp), where
    // AMD's factor delays pivots by the thousand, is neutral to slower from
    // ~2.2 (kkt_network_flow, ncvxqp9) and loses from ~3.9 (mario002,
    // aug3dcqp, stokes128).
    static constexpr double kMatchingFlopsRatio = 1.5;

    // Guard band of the budgeted trial (Control::matching_search_budget):
    // the matching ordering of the matching's initial phase rejects the
    // matching ordering outright only past this ratio to the base ordering's
    // flops; up to it the searches resume and the exact matching decides by
    // kMatchingFlopsRatio. The initial phase leaves columns unmatched, so its
    // ratio can sit well above the exact one: over the 50 n >= 10000
    // indefinite corpus matrices (AutoSerial; AutoParallel with 1 and 10
    // expected refactors) adopters reach 2.29 (d_pretok; turon_m: 2.27
    // initial vs 1.35 exact, rejected without the band), while PGLib OPF,
    // the costliest rejecters, start at 2.55 (case1354). 1.6 x 1.5 = 2.4 sits
    // between them. It is a margin, not a bound: on adopters near the rule
    // the initial ratio has exceeded the exact one by up to 1.8x.
    static constexpr double kMatchingInitialRejectRatio = 1.6 * kMatchingFlopsRatio;

    // An initial rejection (MatchingTrial::RejectedInitial) still applies
    // the initial matching's scale (partial: AnalysisKeep::
    // matching_scale_partial, the scale-on-delay rescue stays armed) when
    // that matching left at most this share of the columns free and the
    // pivot threshold is strong (Control::pivot_u >= kWeakPivotRatio): its
    // duals are then close to the full matching's, and with the kept AMD
    // ordering they spare a strong threshold most delays. stokes128 (1.0%
    // free, u = 0.01): 54k -> 17k delays, wall 159 -> 65 ms. PGLib OPF
    // (13.5-15% free) keeps its delays under such a scale and only pays for
    // it (+2-9%); at IPOPT's u = 1e-8 the delays are few and the scale only
    // costs (stokes128 +4%).
    static constexpr double kInitialScaleMaxFree = 0.02;

    // Past the budget, a dear factor resumes the searches without the
    // initial matching's verdict: a base ordering, or the initial matching's
    // compressed AMD ordering, whose predicted flops (times
    // Control::expected_refactors) reach this per row. The initial ordering
    // (AMD, and METIS, which the Auto compressed ordering tries from the
    // same threshold) then costs as much as the rest of the trial, which the
    // factorization dwarfs anyway. It can only turn a rejection into the
    // exact trial's verdict (a resumed trial is bitwise the exact one).
    // Over the 50 n >= 10000 indefinite corpus matrices (1 thread, one
    // refactor) every initial rejection has base flops of at most 7.1e4 per
    // row (turon_m; PGLib OPF <= 820, darcy003 2.2e3) and compressed AMD
    // flops of at most 2.7e5 (turon_m), while TSOPF_FS_b300* (9e6-1.5e7
    // base) and ncvxqp3/5/7 (1.3e6-2.1e6 base) spent 0.3-1.2 s on the
    // initial ordering before resuming, and cvxqp3 (2.8e5 base, 7.8e5
    // compressed) 85 ms. Equal to kMetisFlopsPerRow (ordering.hpp).
    static constexpr double kMatchingResumeFlopsPerRow = kMetisFlopsPerRow;

    // KKT recognition for the auto policy: a diagonal below kSmallDiagonal
    // times its column's largest off-diagonal cannot be a 1x1 pivot; the
    // matrix is treated as a saddle point when such columns are at least
    // kKktSmallDiagonalShare of n (optim20/GHS KKT: 10-87%; GHS indefinite
    // PDE matrices: 0.3-0.9%) or any diagonal is exactly zero.
    static constexpr double kSmallDiagonal = 0.01;
    static constexpr double kKktSmallDiagonalShare = 0.05;
    // AutoParallel tries METIS when AMD's predicted factor flops (times
    // Control::expected_refactors) reach kMetisFlopsPerRow (ordering.hpp)
    // per row.

    // Below this order delays stay cheap (fronts are bounded by n) and the
    // matching's fixed cost would dominate (optim20: n <= 4000).
    static constexpr Int kAutoMatchingMinN = 10000;

    // From this many expected factorizations (Control::expected_refactors) on,
    // the base AMD ordering keeps the library's dense-row threshold on small
    // matrices (AmdDenseRows::BySize). The lower one of WholeMatrix saves
    // ordering time once, but where it costs fill every factorization and
    // solve pays. On 66 runs whose ordering it changes (n < 10000, two pivot
    // thresholds), factor + solve got slower in 26; the ordering time saved
    // pays for fewer than 2 factorizations in 5 of them, 2-4 in 2, 5-10 in 5
    // and more than 10 in 14. Up to 3 factorizations 60 of the 66 gain and
    // the worst loses 5% in total; at 5 the worst loses 16%, at 25 (the IPOPT
    // plugin's value) 20 lose, up to 58%.
    static constexpr int kKeepDenseRowsRefactors = 4;
    // Control::weigh_blocked_pivots: the share of blocked columns in n.
    // Measured with 1 thread on 77 matrices that adopted the matching ordering
    // and whose METIS ordering was factored too. Up to 0.17 (METIS) METIS's
    // factor was the faster one in all 22 whose predicted flops were at most
    // 0.7 of the matching's; from 0.23 on it was slower in 9 of 15, also at
    // 0.25 of the flops (ncvxqp1). AMD's share tells the two groups apart as
    // well, before METIS runs (at most 0.20 and at least 0.25).
    static constexpr double kMetisMaxBlockedShare = 0.2;
    static constexpr double kAmdMaxBlockedShareForMetis = 0.225;
    static constexpr double kMetisOverMatchingFlops = 0.75;
    // METIS on the whole graph is tried after the nested dissection where that
    // one leaves this many flops per row in the expected factorizations. It
    // takes 4 to 6 us per row more and saved up to 22% of the flops, at most
    // 13% on the matrices below.
    static constexpr double kSecondMetisFlopsPerRow = 2.5e6;
    // Below this share of AMD's there are no delays for a matching to prevent.
    static constexpr double kNoTrialBlockedShare = 0.005;
    // From this one on the trial runs in spite of the gate: qp_CONT-050, -100
    // and -101 (0.44-0.48) factor 4 times as fast. At 0.40 and below the
    // matching ordering loses (mario001/002, darcy003, stokes64).
    static constexpr double kForceTrialBlockedShare = 0.42;
    static constexpr Int kForceTrialMinN = 1000;
    // The matching ordering's flops limit (kMatchingFlopsRatio) at these two
    // ends. With no blocked columns the extra flops buy nothing: of 38 such
    // matrices the 3 it speeds up by more than 11% with at least AMD's flops
    // need up to 1.14 of them, and an optimal control problem's (1.39)
    // delays pivots later on. With AMD blocking nearly every second column,
    // the delays multiply its predicted flops: at 2.2 and 2.6 times these the
    // matching ordering was the faster (4 and 2 times), at 4.5 the slower one.
    static constexpr double kUnblockedMatchingFlopsRatio = 1.25;
    static constexpr double kBlockedMatchingFlopsRatio = 3.0;

    // Dissection for the threads (step 6): at more than one thread an
    // AMD or matching tree that is one long path of fronts is compared with
    // nested dissection by tree_costs (thread_plan.hpp), not by flops.
    // Measured at 2, 4, 8 and 16 threads on about 140 matrices, analysis and
    // 25 factorizations with 2 solves each. A tree is such a path when its
    // planned speed-up is below kPathSpeedup: trajectory and collocation
    // problems have 1.0 to 1.31. Of the next four, at 1.44 to 1.56, three get
    // slower (1.21 to 1.36 of the time); from 2 on most do.
    static constexpr double kPathSpeedup = 4.0 / 3.0;
    // No dissection unless perfectly parallel work would halve the cost:
    // at 2 threads the delays and flops it adds eat the gain.
    static constexpr double kPathMinGain = 2.0;
    // The dissection's own cost per row and adjacency entry, in f^2 p: 50 to
    // 120 ns at 4 to 16 threads.
    static constexpr double kDissectionCostPerEntry = 1750.0;
    // expected_refactors steps must be able to save this many times that cost.
    // Many interior point runs are shorter, and at 1.4 to 2.9 times some
    // problems lost (cops_catmix_800 1.16) or took other steps in IPOPT
    // (clnlbeam: about 500 or about 2500 iterations instead of 574).
    static constexpr double kDissectionMinRepay = 3.0;
    // It replaces the ordering at up to this share of its predicted cost.
    static constexpr double kDissectionMaxCost = 0.75;
    // No dissection where more than this share of the columns lacks a usable
    // diagonal. The problems it speeds up have 0 to 0.445. At 0.5 it delayed
    // half of marine_1600's pivots (0.06 before), and IPOPT took 13 to 21
    // iterations on it instead of always 13.
    static constexpr double kDissectionMaxNoPivotShare = 0.47;
    // One factorization comes with about two solves, and an entry of a solve
    // (p f) takes about 25 times as long as a unit of f^2 p.
    static constexpr double kSolvesInFrontWork = 50.0;
    // Widest band the identity ordering is considered for (step 2).
    static constexpr Int kIdentityMaxBandwidth = 64;

    // The auto matching trial's searches and exact matching ordering on a
    // worker thread (Control::num_threads > 1), overlapping the base
    // ordering, its counts and the initial matching's ordering on the
    // calling thread. It computes what the serial trial computes, in the
    // same order: the budgeted searches, then (within the budget) the exact
    // matching's ordering, or (past it) a snapshot of the initial matching
    // and the remaining searches and the exact ordering, which the calling
    // thread stops once the initial matching rejects (both would be
    // discarded). Stopping is checked between search slices and before the
    // ordering, never inside them, so it changes no result.
    // Gated (Control::skip_trial_gate armed): the budgeted searches run in
    // slices too, so that the gate's skip (stop()) ends the worker without
    // waiting for them, and wait_initial_phase() reports the matcher's
    // diagonal verdict as soon as its constructor is done. The budget is
    // checked between searches, so the slices change no result.
    // A step that cannot be interrupted (a search slice, AMD) does not hold
    // up a stop either: such steps touch only the trial's own memory (own_),
    // and give_up() then leaves the trial, its thread still running, to the
    // caller to keep until it ends.
    // Stop-check slices per pass of the concurrent trial's gated searches.
    constexpr long long kTrialSlicesPerPass = 16;

    // From this many threads and this many entries on, the
    // copy of a clean input and the permuted pattern's memory are made on a
    // second thread while the ordering runs (AnalysisCopies).
    constexpr int kCopyThreadMinThreads = 3;
    constexpr std::size_t kCopyThreadMinEntries = 32768;

    // Work of the analysis that nothing reads before its last steps: the
    // keep's copy of a clean input, and the memory of the permuted pattern
    // (entries zeroed). start() runs it on a thread of its own, or inline
    // when no thread can be had; finish() waits for it and passes on what
    // it threw. A must outlive the object, and so must the outputs.
    class AnalysisCopies
    {
    public:
        AnalysisCopies() = default;
        AnalysisCopies(const AnalysisCopies &) = delete;
        AnalysisCopies &operator=(const AnalysisCopies &) = delete;
        ~AnalysisCopies()
        {
            if (thread_.joinable())
                thread_.join();
        }
        void start(const CscLower &A, CscLower &clean, std::vector<Int> *perm_rows, std::vector<Int> *slots)
        {
            const auto work = [this, &A, &clean, perm_rows, slots] {
                try
                {
                    copy_clean_input(A, clean);
                    for (std::vector<Int> *v : {perm_rows, slots})
                        if (v != nullptr)
                        {
                            reserve_prefaulted(*v, A.row_idx.size());
                            v->resize(A.row_idx.size());
                        }
                }
                catch (...)
                {
                    error_ = std::current_exception();
                }
            };
            try
            {
                thread_ = std::thread(work);
            }
            catch (const std::system_error &)
            {
                work();
            }
        }
        void finish()
        {
            if (thread_.joinable())
                thread_.join();
            if (error_)
                std::rethrow_exception(std::exchange(error_, nullptr));
        }

    private:
        std::thread thread_;
        std::exception_ptr error_;
    };

    class ConcurrentTrial
    {
    public:
        ConcurrentTrial(const CscLower &C, long long budget, int expected_refactors, MatchingAlgorithm alg,
                        const Int *xadj, const Int *adj, std::vector<Int> &&amd_work, int nd_threads,
                        bool gated = false)
            : C_(C), budget_(budget), refactors_(expected_refactors), alg_(alg), xadj_(xadj), adj_(adj),
              amd_work_(std::move(amd_work)), nd_threads_(nd_threads), gated_(gated)
        {
            try
            {
                thread_ = std::thread([this] { run(); });
            }
            catch (const std::system_error &)
            {
                run(); // no thread: the trial runs here, unstoppable
            }
        }
        ~ConcurrentTrial()
        {
            stop();
            if (thread_.joinable())
                thread_.join();
        }
        ConcurrentTrial(const ConcurrentTrial &) = delete;
        ConcurrentTrial &operator=(const ConcurrentTrial &) = delete;

        // Waits for the budgeted searches: true when they finished (the
        // exact ordering follows), false when the budget stopped them
        // (initial() is then the matching's initial phase).
        bool within_budget()
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_cv_.wait(lock, [this] { return phase1_ready_; });
            if (error_)
            {
                lock.unlock();
                finish();
            }
            return within_;
        }
        const MatchingResult &initial() const { return initial_; }
        // Gated: waits for the matcher's constructor (its initial phase) and
        // returns whether it was diagonal (false after an error, which
        // finish() rethrows).
        bool wait_initial_phase()
        {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_cv_.wait(lock, [this] { return ctor_ready_ || phase1_ready_; });
            return ctor_diagonal_;
        }
        // After within_budget(): the matcher's initial phase was diagonal
        // (SymmetricMatcher::diagonal()), no search ran, and
        // diagonal_scale holds its scaling.
        bool diagonal() const { return diagonal_; }
        void stop()
        {
            stop_.store(true, std::memory_order_relaxed);
            cancel_ = 1;
        }
        // Stops the trial, whose result is not wanted. True: the worker has
        // ended. False: it is in a step on the trial's own memory and ends
        // after it; the trial must be kept, its other inputs (C, xadj, adj)
        // may go.
        bool give_up()
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stop();
                if (own_)
                    return false;
            }
            finish();
            return true;
        }
        // The AMD workspace, for the next trial. After finish().
        std::vector<Int> take_amd_work() { return std::move(amd_work_); }
        // The calling thread has finished the base ordering (its parallel
        // ND included); dear: its AMD flops pass the AutoParallel METIS rule
        // (kMetisFlopsPerRow), so the candidate's compressed AMD most likely
        // does too and its METIS is worth starting before AMD's verdict.
        // Read once, when the candidate ordering starts: it only sets the
        // schedule (threads, overlap), never the result.
        void base_ordered(bool dear) { base_state_.store(dear ? 1 : 0, std::memory_order_release); }
        // Waits for the worker and rethrows what it threw. Afterwards
        // ordered() says whether the exact matching was perfect and its
        // ordering built (perm, stats).
        void finish()
        {
            if (thread_.joinable())
                thread_.join();
            if (error_)
                std::rethrow_exception(error_);
        }
        bool ordered() const { return ordered_; }
        std::vector<Int> perm;
        MatchingOrderStats stats;
        std::vector<double> diagonal_scale;

    private:
        void run()
        {
            try
            {
                SymmetricMatcher matcher(C_, MatchingSearchOrder::Degree, alg_);
                if (gated_)
                {
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        ctor_ready_ = true;
                        ctor_diagonal_ = matcher.diagonal();
                    }
                    ready_cv_.notify_all();
                }
                if (matcher.diagonal())
                {
                    MatchingResult mr = matcher.diagonal_result();
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        diagonal_ = mr.status == ErrorCode::Success;
                        if (diagonal_)
                            diagonal_scale = std::move(mr.scale);
                        phase1_ready_ = true;
                    }
                    ready_cv_.notify_all();
                    return;
                }
                // A slice of about 1/16 pass over the cost graph between
                // stop checks: a stop waits for the rest of the slice it
                // lands in. A whole pass took ~5 ms on pglib2000 ipopt, so
                // the gate's skip waited 0-5 ms by chance (the analyse
                // matching phase bimodal trial by trial, ~1.5 or ~8 ms at
                // 8T). advance() stops between searches only, so the slice
                // size changes no result.
                const long long slice =
                    std::max<long long>(2 * static_cast<long long>(C_.row_idx.size()) / kTrialSlicesPerPass, 1);
                // The matcher holds a copy of C's values and pattern.
                if (!own_memory(true))
                {
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        phase1_ready_ = true;
                    }
                    ready_cv_.notify_all();
                    return;
                }
                bool within = false;
                if (!gated_)
                {
                    within = matcher.advance(budget_);
                }
                else
                {
                    for (;;)
                    {
                        if (stopped())
                        {
                            {
                                std::lock_guard<std::mutex> lock(mutex_);
                                phase1_ready_ = true;
                            }
                            ready_cv_.notify_all();
                            return;
                        }
                        const long long target = budget_ < 0 ? matcher.work() + slice
                                                             : std::min(budget_, matcher.work() + slice);
                        if (matcher.advance(target))
                        {
                            within = true;
                            break;
                        }
                        if (budget_ >= 0 && matcher.work() >= budget_)
                            break;
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    within_ = within;
                    if (!within)
                        initial_ = matcher.initial();
                    phase1_ready_ = true;
                }
                ready_cv_.notify_all();
                while (!stopped() && !matcher.advance(matcher.work() + slice))
                {
                }
                const MatchingResult mr = stopped() ? MatchingResult{} : matcher.current();
                if (!own_memory(false))
                    return;
                // Candidate METIS as parallel ND (Control::candidate_parallel_nd):
                // half the threads while the base ordering may still run its
                // own parallel ND, all of them once it is done (one fewer when
                // the speculative METIS overlaps AMD on this thread).
                CandidateNd nd;
                nd.cancel = &cancel_;
                nd.own_memory = [this](bool enter) { return own_memory(enter); };
                if (nd_threads_ > 0)
                {
                    const int base = base_state_.load(std::memory_order_acquire);
                    nd.speculate = base == 1 && nd_threads_ > 1;
                    nd.threads = base < 0 ? std::max(1, nd_threads_ / 2)
                                          : std::max(1, nd.speculate ? nd_threads_ - 1 : nd_threads_);
                }
                ordered_ = mr.status == ErrorCode::Success &&
                           matching_order_from(C_, mr, kMatchingPairTol, perm, amd_work_, &stats,
                                               CompressedOrder::Auto, refactors_, xadj_, adj_, nd);
            }
            catch (...)
            {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    error_ = std::current_exception();
                    phase1_ready_ = true;
                }
                ready_cv_.notify_all();
            }
        }
        bool stopped() const { return stop_.load(std::memory_order_relaxed); }
        // Enters or leaves a step on the trial's own memory; false: stopped,
        // and C, xadj and adj may be gone.
        bool own_memory(bool enter)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped())
                return false;
            own_ = enter;
            return true;
        }

        const CscLower &C_;
        const long long budget_;
        const int refactors_;
        const MatchingAlgorithm alg_;
        const Int *const xadj_;
        const Int *const adj_;
        std::vector<Int> amd_work_;
        const int nd_threads_; // 0: serial METIS for the candidate
        const bool gated_;
        bool ctor_ready_ = false;
        bool ctor_diagonal_ = false;
        std::atomic<int> base_state_{-1}; // -1 running, 0 done, 1 done and dear
        std::thread thread_;
        std::mutex mutex_;
        std::condition_variable ready_cv_;
        bool phase1_ready_ = false;
        bool within_ = false;
        bool diagonal_ = false;
        MatchingResult initial_;
        std::atomic<bool> stop_{false};
        volatile int cancel_ = 0; // the same for METIS
        bool own_ = false;        // in a step on the trial's own memory
        bool ordered_ = false;
        std::exception_ptr error_;
    };

    static bool is_auto_ordering(OrderingMethod m)
    {
        return (m == OrderingMethod::AutoSerial ||
                m == OrderingMethod::AutoParallel);
    }

    // Rows are sorted within each cleaned column, so the last one is the
    // farthest from the diagonal. Stops at the first column past `limit`
    // (the result is then only known to exceed it).
    static Int max_lower_bandwidth(const CscLower &A, Int limit)
    {
        Int bw = 0;
        for (Int j = 0; j < A.n && bw <= limit; ++j)
        {
            const Int p1 = A.col_ptr[static_cast<std::size_t>(j) + 1];
            if (p1 > A.col_ptr[static_cast<std::size_t>(j)])
                bw = std::max(bw, A.row_idx[static_cast<std::size_t>(p1) - 1] - j);
        }
        return bw;
    }

    // Steps 7-8: a column of the final numbering (its next free slot in the
    // permuted pattern and its supernode), an entry of a row of the permuted
    // strict lower triangle (its column and the cleaned entry it came from),
    // and a supernode's front (the last row added, the next free slot in
    // front_row_idx, the parent supernode).
    struct ColumnSlot
    {
        Int next;
        Int snode;
    };
    struct RowEntry
    {
        Int col;
        Int src;
    };
    struct FrontFill
    {
        Int last_row;
        Int next;
        Int parent;
        Int depth;
    };

    // Lays out every front in front_row_idx: a front holds its columns plus
    // the rows below its last column, whose count that column's exact column
    // count gives (last_count(s)). Writes the columns, leaves the rows below
    // to add_front_row, and sets the prediction fields of info.
    template <class LastCount>
    static void lay_out_fronts(const std::vector<Supernode> &snodes, LastCount &&last_count,
                               std::vector<Int> &front_row_ptr, std::vector<Int> &front_row_idx,
                               ColumnSlot *cols, FrontFill *fronts, Info &info)
    {
        const std::size_t nsn = snodes.size();
        front_row_ptr.resize(nsn + 1);
        front_row_ptr[0] = 0;
        LongInt total_entries = 0;
        double total_flops = 0.0;
        Int max_front = 0;
        Int max_width = 0;
        Int max_depth = 0;
        for (std::size_t s = 0; s < nsn; ++s)
            fronts[s].depth = 0;
        for (std::size_t s = 0; s < nsn; ++s)
        {
            const Supernode &sn = snodes[s];
            const Int width = sn.width();
            const Int rows = width + last_count(s) - 1;
            fronts[s].last_row = -1;
            fronts[s].next = front_row_ptr[s] + width;
            fronts[s].parent = sn.parent;
            const Int depth = fronts[s].depth; // children have smaller indices
            if (sn.parent >= 0)
                fronts[sn.parent].depth = std::max(fronts[sn.parent].depth, depth + 1);
            front_row_ptr[s + 1] = front_row_ptr[s] + rows;
            total_entries += rows;
            total_flops += static_cast<double>(width) * static_cast<double>(rows) * static_cast<double>(rows);
            max_front = std::max(max_front, rows);
            max_width = std::max(max_width, width);
            max_depth = std::max(max_depth, depth);
        }
        reserve_prefaulted(front_row_idx, static_cast<std::size_t>(front_row_ptr[nsn]));
        front_row_idx.resize(static_cast<std::size_t>(front_row_ptr[nsn]));
        for (std::size_t s = 0; s < nsn; ++s)
        {
            Int *out = front_row_idx.data() + front_row_ptr[s];
            for (Int j = snodes[s].col_start; j < snodes[s].col_end; ++j)
            {
                *out++ = j;
                cols[j].snode = static_cast<Int>(s);
            }
        }
        info.predicted_factor_entries = total_entries;
        info.predicted_flops = total_flops;
        info.max_front_size = max_front;
        info.max_supernode_size = max_width;
        info.max_tree_depth = max_depth;
    }

    // Row r has an entry in a column of supernode s: r belongs to the front
    // of s and of every ancestor up to the one that owns column r (marked
    // with last_row = r beforehand) or one that has it already. With the
    // rows taken in increasing order every front comes out sorted.
    static inline void add_front_row(FrontFill *fronts, Int *rows, Int s, Int r)
    {
        while (fronts[s].last_row != r)
        {
            fronts[s].last_row = r;
            rows[fronts[s].next++] = r;
            s = fronts[s].parent;
        }
    }

    std::unique_ptr<AnalysisKeep> Solver::analyse(const CscLower &A, const Control &control, Info &info)
    {
        // Control::slack_elimination: the reduced matrix's analysis, and the
        // full matrix's in its order, when the plan applies.
        if (auto keep = analyse_with_slack_plan(*this, A, control, info))
            return keep;
        const auto t0 = std::chrono::steady_clock::now();
        // Phase timing: lap(slot) charges the time since the previous lap.
        AnalysePhaseSeconds phases;
        auto t_lap = t0;
        std::shared_ptr<void> abandoned_trial;
        // Ends a concurrent trial whose result is not wanted, without
        // waiting for a step that cannot be interrupted.
        const auto drop_trial = [&](std::unique_ptr<ConcurrentTrial> &t) {
            if (t->give_up())
                analyse_scratch_worker_ = t->take_amd_work();
            else
                abandoned_trial = std::shared_ptr<ConcurrentTrial>(std::move(t));
            t.reset();
        };
        const auto lap = [&](double &slot) {
            const auto now = std::chrono::steady_clock::now();
            slot += std::chrono::duration<double>(now - t_lap).count();
            t_lap = now;
        };

        info = Info{}; // zero-initialise
        info.status = ErrorCode::Success;
        if (deterministic_mode(control)) enable_blas_reproducibility();

        // Step 1: clean the input matrix
        const bool copy_on_thread =
            control.num_threads >= kCopyThreadMinThreads && A.row_idx.size() >= kCopyThreadMinEntries;
        auto cleaned = clean_lower_csc(A, info, control.check_input, !copy_on_thread);
        // The cleaned pattern: a clean input itself while its copy is made.
        const bool copy_pending = copy_on_thread && cleaned.was_clean;
        const CscLower &C = copy_pending ? A : cleaned.clean;
        const Int n = cleaned.clean.n;

        // UserSupplied: user_perm must be a permutation of 0..n-1 and each
        // pair's two columns adjacent in it. user_iperm[old] = position.
        const bool user_order = control.ordering == OrderingMethod::UserSupplied;
        std::vector<Int> user_iperm;
        if (user_order)
        {
            const Int np = control.user_num_pairs;
            const Int *pf = control.user_pair_first;
            bool ok = control.user_perm != nullptr && np >= 0 && (np == 0 || pf != nullptr);
            if (ok)
            {
                user_iperm.assign(static_cast<std::size_t>(n), -1);
                for (Int k = 0; ok && k < n; ++k)
                {
                    const Int old = control.user_perm[k];
                    ok = old >= 0 && old < n && user_iperm[static_cast<std::size_t>(old)] < 0;
                    if (ok)
                        user_iperm[static_cast<std::size_t>(old)] = k;
                }
            }
            for (Int k = 0; ok && k < np; ++k)
            {
                const Int a = pf[2 * static_cast<std::size_t>(k)];
                const Int b = pf[2 * static_cast<std::size_t>(k) + 1];
                ok = a >= 0 && a < n && b >= 0 && b < n &&
                     std::abs(user_iperm[static_cast<std::size_t>(a)] -
                              user_iperm[static_cast<std::size_t>(b)]) == 1;
            }
            if (!ok)
            {
                info.status = ErrorCode::IllegalValue;
                return nullptr;
            }
        }

        if (n == 0)
        {
            // Trivially empty analysis
            auto keep = std::make_unique<AnalysisKeep>();
            keep->n = 0;
            keep->child_ptr.assign(1, 0);
            keep->front_row_ptr.assign(1, 0);
            keep->orig_col_ptr = A.col_ptr;
            keep->orig_row_idx = A.row_idx;
            keep->input_clean = cleaned.was_clean;
            keep->cleaned = std::move(cleaned.clean);
            lap(phases.check);
            const auto t1 = t_lap;
            info.analyse_seconds = std::chrono::duration<double>(t1 - t0).count();
            info.analyse_phases = phases;
            return keep;
        }

        lap(phases.check);

        // Step 2: choose ordering strategy.
        // Identity ordering is optimal for genuinely banded matrices (the
        // band is densely occupied, e.g. tridiagonal / block-banded KKT), and
        // ordering overhead does not amortise on small problems.  A matrix
        // like 2D Poisson has a *sparse* band (bw~63 but only ~5 nnz/col), so
        // it falls through to the fill-reducing backend on large n.
        const bool auto_order = is_auto_ordering(control.ordering);
        const Int half_bw = max_lower_bandwidth(C, kIdentityMaxBandwidth);
        const LongInt nnz_lower = C.col_ptr[static_cast<std::size_t>(n)];
        const bool dense_band =
            static_cast<LongInt>(half_bw + 1) * static_cast<LongInt>(n) <=
            2 * nnz_lower;
        const bool use_identity_ordering =
            auto_order && (half_bw <= kIdentityMaxBandwidth) && (dense_band || n <= 2048);

        // The permuted row indices and each cleaned entry's slot in them
        // (step 7; unused when the final order is the identity).
        std::vector<Int> perm_row_idx, otp;
        AnalysisCopies copies;
        if (copy_pending)
            copies.start(A, cleaned.clean, use_identity_ordering ? nullptr : &perm_row_idx,
                         use_identity_ordering ? nullptr : &otp);

        std::vector<Int> perm(static_cast<std::size_t>(n));
        bool amd_ordered = false;
        MatchingOrderStats matching_stats;

        // Saddle-point / KKT matrices in auto mode get the maximum-product
        // matching: its scaling (applied by ScalingMethod::Auto) rescues badly
        // scaled systems, and its compressed ordering replaces AMD unless it
        // costs more flops (decided in step 5). They are recognised by
        // diagonals that cannot carry a 1x1 pivot: any exact zero, or many
        // (regularised constraint blocks) below 1% of their column's largest
        // off-diagonal. Indefinite PDE matrices have under 1% such columns.

        // Temporaries live in a solver-owned buffer reused across analyses
        // (fresh allocations are dominated by page faults at these sizes).
        // The symmetric adjacency of C is built once: AMD consumes a copy and
        // the etree and column counts of every candidate ordering read it
        // directly, so no permuted copy of A is formed for them.
        const auto sn_sz = static_cast<std::size_t>(n);
        const std::size_t nnz_c = C.row_idx.size();
        const std::size_t nz_adj =
            2 * (nnz_c - (sn_sz - static_cast<std::size_t>(cleaned.missing_diag))); // lower_csc_adjacency_size
        // Layout: a fixed head (adjacency, iperm, two etree/count blocks),
        // then a region that holds AMD's arrays during the ordering and the
        // later temporaries afterwards, so the pages AMD touched are reused:
        // the relabelling arrays (live from step 6 to 8) followed by one
        // scratch area for, in turn, the counts workspace (step 5), the
        // amalgamation workspace (step 6) and the row form plus the assembly
        // tree's mark/depth arrays (steps 7-8).
        const std::size_t head_need = 10 * sn_sz + 1 + nz_adj;
        const std::size_t amd_need = amd_adjacency_work_size(n, nz_adj);
        const std::size_t scratch_need =
            std::max({symbolic_tree_counts_work_size(n, nz_adj), amalgamate_relaxed_work_size(n),
                      7 * sn_sz + 1 + 2 * nnz_c});
        const std::size_t late_need = 4 * sn_sz + scratch_need;
        const std::size_t work_need = head_need + std::max(amd_need, late_need);
        if (analyse_arena_size_ < work_need)
        {
            analyse_arena_.reset(new Int[work_need]);
            analyse_arena_size_ = work_need;
            prefault(analyse_arena_.get(), work_need * sizeof(Int));
        }
        Int *xadj = analyse_arena_.get();        // n + 1
        Int *adj = xadj + sn_sz + 1;             // nz_adj
        Int *iperm_w = adj + nz_adj;             // n
        Int *sym_a = iperm_w + sn_sz;            // 4n: parent, postorder, counts, above
        Int *sym_b = sym_a + 4 * sn_sz;          // 4n: a candidate ordering's
        Int *region = sym_b + 4 * sn_sz;         // max(amd_need, late_need)
        Int *amd_work = region;
        Int *inv_po = region;                    // n
        Int *parent1 = inv_po + sn_sz;           // n
        Int *colcount1 = parent1 + sn_sz;        // n
        Int *inv_order = colcount1 + sn_sz;      // n
        Int *scratch = inv_order + sn_sz;        // scratch_need
        Int *sym_work = scratch;                 // step 5
        Int *amal_work = scratch;                // step 6
        Int *row_ptr = scratch;                  // n + 1 (steps 6-8)
        auto *cols = reinterpret_cast<ColumnSlot *>(row_ptr + sn_sz + 1);  // n
        auto *fronts = reinterpret_cast<FrontFill *>(cols + sn_sz);        // nsn
        auto *row_entry = reinterpret_cast<RowEntry *>(fronts + sn_sz);    // nnz
        lower_csc_adjacency(n, C.col_ptr.data(), C.row_idx.data(), xadj, adj);

        bool auto_matching = false;
        lap(phases.ordering);
        // RealizedDelays keeps plain AMD here (matching only when needed,
        // Hogg-Scott-Thorne): factor() re-analyses when AMD's factor delays.
        if (auto_order && !use_identity_ordering && n >= kAutoMatchingMinN &&
            control.matching_trigger == MatchingTrigger::Predicted &&
            control.matrix_type == MatrixType::RealSymmetricIndefinite &&
            C.values.size() == C.row_idx.size())
        {
            // An exact zero decides alone, and most KKT matrices have one: a
            // sorted column's diagonal is its first entry.
            bool zero = cleaned.missing_diag != 0;
            for (Int j = 0; j < n && !zero; ++j)
                zero = C.values[static_cast<std::size_t>(C.col_ptr[static_cast<std::size_t>(j)])] == 0.0;
            bool weak = zero;
            if (!zero)
            {
                // Two doubles per column at the (still unused) region.
                auto *col_max = reinterpret_cast<double *>(
                    region + (reinterpret_cast<std::uintptr_t>(region) % alignof(double) != 0 ? 1 : 0));
                double *diag = col_max + sn_sz;
                std::fill(col_max, col_max + n, 0.0);
                for (Int j = 0; j < n; ++j)
                {
                    Int p = C.col_ptr[static_cast<std::size_t>(j)];
                    diag[j] = std::abs(C.values[static_cast<std::size_t>(p)]);
                    double m = col_max[j]; // rows > j only from here on
                    for (++p; p < C.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
                    {
                        const Int i = C.row_idx[static_cast<std::size_t>(p)];
                        const double a = std::abs(C.values[static_cast<std::size_t>(p)]);
                        col_max[i] = std::max(col_max[i], a);
                        m = std::max(m, a);
                    }
                    col_max[j] = m;
                }
                Int small = 0;
                for (Int j = 0; j < n; ++j)
                    small += (diag[j] < kSmallDiagonal * col_max[j]) ? 1 : 0;
                weak = static_cast<double>(small) >= kKktSmallDiagonalShare * static_cast<double>(n);
            }
            auto_matching = weak;
        }
        // The matching's shortest-path searches run under
        // Control::matching_search_budget. Past it (they dominate the trial
        // on PGLib OPF and ncvxqp, where the matching ordering loses), the
        // matching ordering of the matching's initial phase decides first,
        // in step 5 once the base ordering's flops are known: a clear loss
        // (past kMatchingInitialRejectRatio) ends the trial there; otherwise
        // the paused searches resume and the exact matching decides as
        // usual. The initial ordering is built there too (compressed AMD
        // only), once the base flops are known, or skipped when the base
        // factor is dear (kMatchingResumeFlopsPerRow).
        // With threads, the trial runs concurrently (ConcurrentTrial) and is
        // decided at the same point, with the same results.
        std::vector<Int> matching_perm;
        std::vector<double> diagonal_scale;  // MatchingTrial::Diagonal's
        std::unique_ptr<SymmetricMatcher> paused_matcher;
        std::unique_ptr<ConcurrentTrial> concurrent;
        // Control::skip_trial_gate: armed at IPOPT-style pivot thresholds.
        // The trial is then decided after the base ordering's counts (its
        // AMD flops per row): serially its matcher waits constructed (the
        // diagonal verdict known) in gated_matcher; with threads the
        // concurrent trial runs as usual, stoppable in its budgeted phase.
        // With Control::skip_trial_fallback also at every other threshold,
        // and with no lower limit of the band.
        const bool gate_fallback = control.skip_trial_gate && skip_trial_fallback_possible(control);
        const bool gate_armed =
            control.skip_trial_gate && (control.pivot_u <= control.skip_trial_max_pivot_u || gate_fallback);
        const double gate_min = gate_fallback ? 0.0 : control.skip_trial_min_flops_per_row;
        std::unique_ptr<SymmetricMatcher> gated_matcher;
        // Serial and gated, and provably not diagonal: the gated matcher is
        // built after the gate, only when the trial runs.
        bool deferred_gated = false;
        // In edges scanned: budget x 2 x C's lower entries (diagonal
        // included), about `budget` passes over the matcher's symmetric
        // cost graph. Negative, NaN or beyond 1e18 edges: none.
        const double budget_passes = control.matching_search_budget;
        const double budget_edges = budget_passes * 2.0 * static_cast<double>(C.row_idx.size());
        const long long budget =
            (budget_passes >= 0.0 && budget_edges < 1e18) ? static_cast<long long>(budget_edges) : -1;
        // The candidate's METIS: parallel ND where the base ordering's is
        // (more than one thread, or deterministic mode at any count), on
        // Control::candidate_parallel_nd; serial METIS_NodeND otherwise.
        const CandidateNd candidate_nd{
            control.candidate_parallel_nd && (control.num_threads > 1 || deterministic_mode(control))
                ? std::max(1, control.num_threads)
                : 0,
            false};
        if (auto_matching && control.num_threads > 1)
        {
            concurrent = std::make_unique<ConcurrentTrial>(C, budget, control.expected_refactors,
                                                           control.matching_algorithm, xadj, adj,
                                                           std::move(analyse_scratch_worker_), candidate_nd.threads,
                                                           gate_armed);
        }
        else if (auto_matching && gate_armed && provably_not_diagonal(C))
        {
            // The gate decides below; its matcher (the cost graph and the
            // initial phase, most of a skipped trial's cost) is built only
            // if the trial runs, then exactly as it would be here.
            deferred_gated = true;
        }
        else if (auto_matching)
        {
            auto matcher =
                std::make_unique<SymmetricMatcher>(C, MatchingSearchOrder::Degree, control.matching_algorithm);
            if (matcher->diagonal())
            {
                MatchingResult mr = matcher->diagonal_result();
                auto_matching = false;
                if (mr.status == ErrorCode::Success)
                {
                    diagonal_scale = std::move(mr.scale);
                    info.matching_trial = MatchingTrial::Diagonal;
                }
            }
            else if (gate_armed)
            {
                gated_matcher = std::move(matcher);
            }
            else if (matcher->advance(budget))
            {
                const MatchingResult mr = matcher->current();
                auto_matching = mr.status == ErrorCode::Success &&
                                matching_order_from(C, mr, kMatchingPairTol, matching_perm, analyse_scratch_,
                                                    &matching_stats, CompressedOrder::Auto,
                                                    control.expected_refactors, xadj, adj, candidate_nd);
                if (auto_matching)
                    info.matching_trial = MatchingTrial::Exact;
            }
            else
            {
                paused_matcher = std::move(matcher);
            }
        }
        lap(phases.matching);

        struct SpecNd {
            std::vector<Int> perm;
            volatile int cancel = 0;
            bool ok = false;
            std::thread th;
            ~SpecNd()
            {
                cancel = 1;
                if (th.joinable()) th.join();
            }
        };
        std::unique_ptr<SpecNd> spec_nd;

        if (user_order)
        {
            // Used as given (validated above). Not an auto ordering, so the
            // identity-band test, auto matching (and its scaling) and the
            // METIS trial below are all skipped.
            perm.assign(control.user_perm, control.user_perm + n);
            info.ordering_used = static_cast<int>(OrderingMethod::UserSupplied);
        }
        else if (use_identity_ordering)
        {
            std::iota(perm.begin(), perm.end(), 0);
            info.ordering_used = static_cast<int>(OrderingMethod::UserSupplied);
        }
        else
        {
            // AutoSerial / AMD resolve to AMD: run it straight off the
            // cleaned pattern with the solver-owned workspace. AutoParallel
            // starts from AMD too; step 5 tries METIS only when AMD's factor
            // looks expensive.
            // Matching falls back to plain AMD when it cannot run (no values,
            // structurally singular).
            lap(phases.ordering);
            const bool matching_ordered =
                control.ordering == OrderingMethod::Matching &&
                matching_order_lower_csc(C, kMatchingPairTol, perm,
                                         analyse_scratch_, &matching_stats,
                                         CompressedOrder::Auto, control.expected_refactors);
            lap(phases.matching);
            const bool amd_backend =
                control.ordering == OrderingMethod::AutoSerial ||
                control.ordering == OrderingMethod::AMD ||
                control.ordering == OrderingMethod::AutoParallel ||
                control.ordering == OrderingMethod::Matching;
            // On multi-threaded AutoParallel runs for dense-enough 3D/FEM
            // graphs (avg symmetric degree >= 12) with no concurrent matching
            // trial, overlap parallel_nd_order on worker threads with serial
            // AMD + etree1. If AMD's predicted flops fall below the METIS
            // threshold, cancel aborts the speculative ordering immediately.
            if (kHaveMetis && kHaveAmd && !matching_ordered && amd_backend &&
                control.ordering == OrderingMethod::AutoParallel && n > 8192 &&
                control.num_threads > 1 && !auto_matching &&
                static_cast<std::size_t>(xadj[n]) >= 12 * sn_sz)
            {
                spec_nd = std::make_unique<SpecNd>();
                spec_nd->perm.resize(sn_sz);
                ParallelNdOptions nd_opts{};
                nd_opts.reserve_caller_core = true;
                const int nd_threads = std::max(1, control.num_threads);
                spec_nd->th = std::thread([&, nd_threads, nd_opts] {
                    spec_nd->ok = parallel_nd_order(
                        n, xadj, adj, nullptr, nd_threads, spec_nd->perm.data(),
                        nd_opts, &spec_nd->cancel);
                });
            }
            if (!matching_ordered && amd_backend)
                amd_ordered = amd_order_adjacency(n, xadj, adj, perm.data(), amd_work,
                                                  control.expected_refactors < kKeepDenseRowsRefactors ||
                                                          control.weigh_blocked_pivots
                                                      ? AmdDenseRows::WholeMatrix
                                                      : AmdDenseRows::BySize);
            if (!matching_ordered && !amd_ordered)
            {
                auto backend = make_ordering_backend(control.ordering, n, info);

                // Step 3: build symmetric adjacency graph for the cleaned pattern.
                auto [xadj_g, adjncy_g] = build_symmetric_adjacency(C);

                // Step 4: compute fill-reducing permutation.
                perm = backend->compute_ordering(n, xadj_g, adjncy_g);
            }
            if (perm.empty())
            {
                // Ordering failed — fall back to identity permutation.
                info.status = ErrorCode::Success;
                perm.resize(static_cast<std::size_t>(n));
                std::iota(perm.begin(), perm.end(), 0);
                info.ordering_used = static_cast<int>(OrderingMethod::UserSupplied);
            }
            else
            {
                OrderingMethod used = control.ordering;
                if (matching_ordered)
                    used = OrderingMethod::Matching;
                else if (amd_ordered || control.ordering == OrderingMethod::AutoSerial ||
                         control.ordering == OrderingMethod::Matching)
                    used = OrderingMethod::AMD;
                else if (control.ordering == OrderingMethod::AutoParallel)
                    used = (kHaveMetis && n > 8192) ? OrderingMethod::METIS : OrderingMethod::AMD;
                info.ordering_used = static_cast<int>(used);
            }
        }

        lap(phases.ordering);

        std::vector<Int> iperm(sn_sz);
        // Etree (parent, postorder) and exact column counts of an ordering,
        // into one of the blocks sym_a / sym_b. The postordered relabelling
        // that step 6 starts from comes with them; relabelled_for is the
        // block it belongs to.
        const Int *relabelled_for = nullptr;
        const auto symbolic_counts = [&](const Int *p, Int *sym) {
            for (Int i = 0; i < n; ++i)
                iperm_w[p[i]] = i;
            relabelled_for = sym;
            return symbolic_tree_counts(n, xadj, adj, p, iperm_w,
                                        {sym, sym + sn_sz, sym + 2 * sn_sz, sym + 3 * sn_sz, inv_po,
                                         parent1, colcount1},
                                        sym_work);
        };
        const auto factor_flops = [&](const Int *sym) {
            double fl = 0.0;
            for (Int j = 0; j < n; ++j)
            {
                const double c = static_cast<double>(sym[2 * sn_sz + static_cast<std::size_t>(j)]);
                fl += c * c;
            }
            return fl;
        };

        std::vector<Int> order;
        std::vector<Supernode> snodes;
        std::vector<Int> parentf(sn_sz);
        // Step 5: elimination tree and exact column counts of the ordering.
        Int *sym0 = sym_a;
        Int *sym1 = sym_b;
        Int depth0 = symbolic_counts(perm.data(), sym0);
        lap(phases.etree_counts);

        // Control::weigh_blocked_pivots: columns without a usable diagonal,
        // and the share of n that an ordering puts before all their
        // neighbours (of the ordering last given to symbolic_counts: iperm_w).
        const bool weigh_blocked =
            control.weigh_blocked_pivots && amd_ordered && auto_order && n >= kForceTrialMinN &&
            control.ordering == OrderingMethod::AutoParallel &&
            control.matching_trigger == MatchingTrigger::Predicted &&
            control.matrix_type == MatrixType::RealSymmetricIndefinite &&
            C.values.size() == C.row_idx.size();
        std::vector<std::uint8_t> no_pivot;
        const auto find_no_pivot = [&] {
            std::vector<double> col_max(sn_sz, 0.0), diag(sn_sz, 0.0);
            for (Int j = 0; j < n; ++j)
                for (Int p = C.col_ptr[static_cast<std::size_t>(j)]; p < C.col_ptr[static_cast<std::size_t>(j) + 1]; ++p)
                {
                    const auto i = static_cast<std::size_t>(C.row_idx[static_cast<std::size_t>(p)]);
                    const auto js = static_cast<std::size_t>(j);
                    const double a = std::abs(C.values[static_cast<std::size_t>(p)]);
                    if (i == js)
                    {
                        diag[js] = a;
                        continue;
                    }
                    col_max[i] = std::max(col_max[i], a);
                    col_max[js] = std::max(col_max[js], a);
                }
            no_pivot.resize(sn_sz);
            for (std::size_t j = 0; j < sn_sz; ++j)
                no_pivot[j] = !(diag[j] > control.pivot_u * col_max[j]);
        };
        if (weigh_blocked)
            find_no_pivot();
        const auto blocked_share = [&] {
            Int blocked = 0;
            for (Int j = 0; j < n; ++j)
            {
                if (!no_pivot[static_cast<std::size_t>(j)] || xadj[j] == xadj[j + 1])
                    continue;
                bool first = true;
                for (Int k = xadj[j]; k < xadj[j + 1] && first; ++k)
                    first = iperm_w[adj[k]] > iperm_w[j];
                blocked += first ? 1 : 0;
            }
            return static_cast<double>(blocked) / static_cast<double>(n);
        };
        const double amd_blocked = weigh_blocked ? blocked_share() : 0.0;
        // METIS is worth its time for a factor of these predicted flops.
        const auto pays_for_metis = [&](double flops) {
            return kHaveMetis && n > 8192 &&
                   flops * std::max(1, control.expected_refactors) >= kMetisFlopsPerRow * static_cast<double>(n);
        };
        const bool force_trial = weigh_blocked && amd_blocked >= kForceTrialBlockedShare;
        // Both only where the gate is armed: without it the trial has already
        // run at one thread.
        const bool pointless_trial = gate_armed && weigh_blocked && amd_blocked < kNoTrialBlockedShare &&
                                     pays_for_metis(factor_flops(sym0));
        const bool metis_may_win = gate_armed && weigh_blocked && amd_blocked <= kAmdMaxBlockedShareForMetis &&
                                   pays_for_metis(factor_flops(sym0));
        const double matching_ratio = !weigh_blocked                       ? kMatchingFlopsRatio
                                      : force_trial                        ? kBlockedMatchingFlopsRatio
                                      : amd_blocked < kNoTrialBlockedShare ? kUnblockedMatchingFlopsRatio
                                                                           : kMatchingFlopsRatio;
        const double initial_reject_ratio =
            std::max(kMatchingInitialRejectRatio, kMatchingInitialRejectRatio / kMatchingFlopsRatio * matching_ratio);
        if (force_trial && !auto_matching && n < kAutoMatchingMinN && !use_identity_ordering &&
            provably_not_diagonal(C))
        {
            auto_matching = true;
            deferred_gated = true;
        }

        // Control::weigh_blocked_pivots: nested dissection where its time is
        // paid for and AMD blocks few columns. It goes before the matching
        // trial, which it spares where its factor is cheaper than AMD's: on
        // such matrices the matching ordering lost to it in the end, after a
        // trial of up to 3.9 s (kkt_nug08-3rd). Where it is not, the trial runs
        // and the dissection is compared with an adopted matching ordering.
        //
        // parallel_nd_order comes first: half the time of METIS on the whole
        // graph at one thread, and it scales. METIS follows where the first is
        // no use (kkt_fome21: 1.24 and 0.62 of AMD's flops) or the
        // factorizations to come are dear enough for a better one
        // (kkt_pds-40: 0.41 and 0.32).
        std::vector<Int> nd_perm, metis_perm;  // empty: not tried yet, or failed
        bool nd_tried = false, metis_tried = false;
        const auto adopt_dissection = [&](double max_flops) {
            Int depth_c = 0;
            // The candidate's flops, in sym1; infinite where it is no use.
            const auto flops_of = [&](const std::vector<Int> &candidate) {
                if (candidate.empty())
                    return std::numeric_limits<double>::infinity();
                depth_c = symbolic_counts(candidate.data(), sym1);
                const double f = factor_flops(sym1);
                return f <= max_flops && blocked_share() <= kMetisMaxBlockedShare
                           ? f
                           : std::numeric_limits<double>::infinity();
            };
            if (!std::exchange(nd_tried, true))
            {
                nd_perm.resize(sn_sz);
                if (!parallel_nd_order(n, xadj, adj, nullptr, std::max(1, control.num_threads), nd_perm.data()))
                    nd_perm.clear();
            }
            const double nd_flops = flops_of(nd_perm);
            std::vector<Int> *best = std::isfinite(nd_flops) ? &nd_perm : nullptr;
            if (nd_flops * std::max(1, control.expected_refactors) >= kSecondMetisFlopsPerRow * static_cast<double>(n))
            {
                if (!std::exchange(metis_tried, true))
                {
                    std::vector<Int> miperm(sn_sz);
                    std::vector<Int> mxadj(xadj, xadj + sn_sz + 1), madj(adj, adj + nz_adj);  // METIS takes mutable arrays
                    metis_perm.resize(sn_sz);
                    if (!metis_node_nd(n, mxadj.data(), madj.data(), nullptr, metis_perm.data(), miperm.data()))
                        metis_perm.clear();
                }
                if (flops_of(metis_perm) < nd_flops)
                    best = &metis_perm;
                else if (best)
                    flops_of(nd_perm);  // back into sym1
            }
            if (!best)
                return false;
            perm = std::move(*best);
            best->clear();
            std::swap(sym0, sym1);
            depth0 = depth_c;
            info.ordering_used = static_cast<int>(OrderingMethod::METIS);
            return true;
        };

        // Control::skip_trial_gate: decide on the base AMD ordering's flops
        // per row (AMD: the same at every num_threads). A diagonal trial is
        // kept (its partial scale); otherwise, inside the band the trial is
        // skipped (the concurrent one stopped), else it runs as it would
        // have: serially from here (the same results as before the base
        // ordering), concurrently as already started.
        if (auto_matching && gate_armed && amd_ordered &&
            (gated_matcher || deferred_gated || concurrent))
        {
            const bool diagonal = (gated_matcher || deferred_gated) ? false : concurrent->wait_initial_phase();
            if (!diagonal)
            {
                const double flr = factor_flops(sym0) / static_cast<double>(n);
                info.matching_gate_flops_per_row = flr;
                const bool in_band = flr >= gate_min && flr <= control.skip_trial_max_flops_per_row;
                bool skip = (in_band && !force_trial) || pointless_trial;
                if (!skip && metis_may_win)
                {
                    lap(phases.matching);
                    skip = adopt_dissection(factor_flops(sym0));
                    lap(phases.ordering);
                }
                if (skip)
                {
                    info.matching_trial_skipped = true;
                    auto_matching = false;
                    gated_matcher.reset();
                    if (concurrent)
                        drop_trial(concurrent);
                }
            }
        }
        if (deferred_gated && auto_matching)
            gated_matcher =
                std::make_unique<SymmetricMatcher>(C, MatchingSearchOrder::Degree, control.matching_algorithm);
        if (gated_matcher)
        {
            if (gated_matcher->advance(budget))
            {
                const MatchingResult mr = gated_matcher->current();
                gated_matcher.reset();
                auto_matching = mr.status == ErrorCode::Success &&
                                matching_order_from(C, mr, kMatchingPairTol, matching_perm, analyse_scratch_,
                                                    &matching_stats, CompressedOrder::Auto,
                                                    control.expected_refactors, xadj, adj, candidate_nd);
                if (auto_matching)
                    info.matching_trial = MatchingTrial::Exact;
            }
            else
            {
                paused_matcher = std::move(gated_matcher);
            }
        }
        if (gate_armed)
            lap(phases.matching);
        const bool base_dear = concurrent && factor_flops(sym0) * std::max(1, control.expected_refactors) >=
                                                 kMetisFlopsPerRow * static_cast<double>(n);

        lap(phases.ordering);
        if (concurrent)
            concurrent->base_ordered(base_dear);

        // Auto matching: the compressed ordering keeps 2x2 pivot pairs
        // together, which AMD's lower predicted fill ignores (AMD's factor
        // then delays pivots by the thousand). Prefer it unless its exact
        // flops exceed AMD's by more than a constant factor.
        // A paused trial decides on its initial matching first (see above).
        // matching_stats.flops is the candidate ordering's predicted flops,
        // the same sum of squared exact column counts as factor_flops()
        // (bitwise: same adjacency, same counts), and an adopted candidate
        // takes its etree and counts from matching_stats.etree.
        bool rejected_initial = false;
        double initial_free_share = 1.0;  // a rejecting initial matching's free columns
        // The initial matching's verdict: returns whether the paused
        // searches resume (false with auto_matching false: no ordering).
        // A dear factor resumes them outright (kMatchingResumeFlopsPerRow):
        // the base ordering's, before any initial ordering is built, or the
        // initial matching's compressed AMD ordering's, which is dear
        // exactly when the Auto compressed ordering would try METIS too.
        // Otherwise AMD's ordering decides alone, as Auto would. The verdict
        // only resumes or rejects (the ordering itself is discarded), and
        // skipping METIS can only turn a rejection into a resumed, i.e.
        // exact, trial.
        const auto initial_passes = [&](const MatchingResult &initial) {
            const double fl0 = factor_flops(sym0);
            const double dear_flops = kMatchingResumeFlopsPerRow * static_cast<double>(n) /
                                      static_cast<double>(std::max(1, control.expected_refactors));
            if (fl0 >= dear_flops)
                return true;
            auto_matching = matching_order_from(C, initial, kMatchingPairTol, matching_perm, analyse_scratch_,
                                                &matching_stats, CompressedOrder::Amd,
                                                control.expected_refactors, xadj, adj);
            if (!auto_matching)
                return false;
            info.matching_initial_ratio = matching_stats.flops / fl0;
            if (matching_stats.flops <= initial_reject_ratio * fl0 || matching_stats.flops >= dear_flops)
                return true;
            rejected_initial = true;
            info.matching_trial = MatchingTrial::RejectedInitial;
            initial_free_share = static_cast<double>(n - initial.matched_rank) / static_cast<double>(n);
            return false;
        };
        if (concurrent)
        {
            const bool within = concurrent->within_budget();
            if (concurrent->diagonal())
            {
                auto_matching = false;
                diagonal_scale = std::move(concurrent->diagonal_scale);
                info.matching_trial = MatchingTrial::Diagonal;
            }
            const bool resume = !within && !concurrent->diagonal() && initial_passes(concurrent->initial());
            if (within || resume)
            {
                concurrent->finish();
                auto_matching = concurrent->ordered();
                if (auto_matching)
                {
                    matching_perm = std::move(concurrent->perm);
                    matching_stats = std::move(concurrent->stats);
                    info.matching_trial = within ? MatchingTrial::Exact : MatchingTrial::ResumedExact;
                }
            }
            if (within || resume || concurrent->diagonal())
            {
                concurrent->finish();
                analyse_scratch_worker_ = concurrent->take_amd_work();
                concurrent.reset();
            }
            else
            {
                drop_trial(concurrent);
            }
        }
        if (paused_matcher)
        {
            if (initial_passes(paused_matcher->initial()))
            {
                paused_matcher->advance(-1);
                const MatchingResult mr = paused_matcher->current();
                paused_matcher.reset();
                auto_matching = mr.status == ErrorCode::Success &&
                                matching_order_from(C, mr, kMatchingPairTol, matching_perm, analyse_scratch_,
                                                    &matching_stats, CompressedOrder::Auto,
                                                    control.expected_refactors, xadj, adj, candidate_nd);
                if (auto_matching)
                    info.matching_trial = MatchingTrial::ResumedExact;
            }
            paused_matcher.reset();
        }
        if (auto_matching && !rejected_initial &&
            info.ordering_used != static_cast<int>(OrderingMethod::Matching))
        {
            const double fl0 = factor_flops(sym0);
            info.matching_exact_ratio = matching_stats.flops / fl0;
            if (matching_stats.flops <= matching_ratio * fl0)
            {
                // The candidate's etree and counts, as its flop prediction
                // computed them (same adjacency, same routines).
                Int depth_m;
                if (matching_stats.etree.size() == 3 * sn_sz)
                {
                    std::copy(matching_stats.etree.begin(), matching_stats.etree.end(), sym1);
                    sym1[3 * sn_sz] = -1; // no `above` counts, no relabelling (step 6)
                    relabelled_for = nullptr;
                    depth_m = matching_stats.etree_depth;
                }
                else
                {
                    depth_m = symbolic_counts(matching_perm.data(), sym1);
                }
                std::swap(perm, matching_perm); // AMD's is used once more in step 6
                std::swap(sym0, sym1);
                depth0 = depth_m;
                info.ordering_used = static_cast<int>(OrderingMethod::Matching);
            }
        }
        lap(phases.matching);

        // Control::weigh_blocked_pivots: nested dissection against the adopted
        // matching ordering. Its predicted flops alone mislead (see the next
        // comment); with few blocked columns they hold.
        if (weigh_blocked && info.ordering_used == static_cast<int>(OrderingMethod::Matching) &&
            amd_blocked <= kAmdMaxBlockedShareForMetis && pays_for_metis(matching_stats.flops))
        {
            adopt_dissection(kMetisOverMatchingFlops * matching_stats.flops);
            lap(phases.ordering);
        }

        // AutoParallel on large matrices: METIS costs several us per vertex
        // (up to ~85% of analysis) and only pays off when AMD's factor is
        // expensive per row; then it is tried and the cheaper one kept.
        // It runs after the matching trial, and only when the trial did not
        // adopt the matching ordering: the trial is judged against AMD's
        // predicted flops in every ordering mode. Predicted flops count no
        // delays, and an ordering without the matching's 2x2 pairs delays the
        // columns the matching pairs up. Judged against METIS's (lower)
        // prediction, as it was while METIS ran first, the matching ordering
        // was rejected where AutoSerial adopts it: TSOPF_FS_b300 / _c1 / _c2 /
        // _c3 (ratio 1.85-2.2 to METIS, 0.014-0.028 to AMD) then factored
        // with 16k-39k delays instead of 3.6k-7.1k, and TSOPF_FS_b300 / _c1
        // at u = 1e-8 came out at omega 0.3-0.9. An adopted matching ordering
        // also spares the METIS call (it doubled those analyses).
        std::vector<Int> rejected_nd; // more flops than AMD
        if (kHaveMetis && amd_ordered &&
            info.ordering_used == static_cast<int>(OrderingMethod::AMD) &&
            control.ordering == OrderingMethod::AutoParallel && n > 8192)
        {
            const double fl = factor_flops(sym0);
            const double refactors = std::max(1, control.expected_refactors);
            if (fl * refactors >= kMetisFlopsPerRow * static_cast<double>(n))
            {
                std::vector<Int> mperm;
                if (spec_nd)
                {
                    if (spec_nd->th.joinable()) spec_nd->th.join();
                    if (spec_nd->ok) mperm = std::move(spec_nd->perm);
                    spec_nd.reset();
                }
                else if (!nd_perm.empty())
                {
                    mperm = std::move(nd_perm);
                }
                else
                {
                    // Parallel nested dissection straight off the arena's
                    // adjacency (compressed, depth-graded separators, AMD/fast
                    // METIS leaves) at both 1T and multi-thread: identical
                    // permutation across thread counts and no redundant copies.
                    mperm.resize(sn_sz);
                    if (!parallel_nd_order(n, xadj, adj, nullptr, std::max(1, control.num_threads),
                                           mperm.data()))
                        mperm.clear();
                }
                if (mperm.size() == sn_sz)
                {
                    const Int depth_m = symbolic_counts(mperm.data(), sym1);
                    if (factor_flops(sym1) < fl)
                    {
                        perm = std::move(mperm);
                        std::swap(sym0, sym1);
                        depth0 = depth_m;
                        info.ordering_used = static_cast<int>(OrderingMethod::METIS);
                    }
                    else
                    {
                        rejected_nd = std::move(mperm);
                    }
                }
            }
            else if (spec_nd)
            {
                spec_nd->cancel = 1;
                if (spec_nd->th.joinable()) spec_nd->th.join();
                spec_nd.reset();
            }
        }
        else if (spec_nd)
        {
            spec_nd->cancel = 1;
            if (spec_nd->th.joinable()) spec_nd->th.join();
            spec_nd.reset();
        }

        lap(phases.ordering);

        const Int *parent0 = sym0;
        const Int *post0 = sym0 + sn_sz;
        const Int *colcount0 = sym0 + 2 * sn_sz;

        lap(phases.matching);

        // Step 6: relabel by the etree postorder (fundamental supernodes
        // become contiguous), then relaxed amalgamation, which returns a
        // further topological reordering making merged groups contiguous.
        // Step 5 left that relabelling unless the kept ordering is not the
        // last one it evaluated.
        const auto relabel = [&] {
            if (relabelled_for == sym0)
                return;
            for (Int k = 0; k < n; ++k)
                inv_po[post0[k]] = k;
            for (Int k = 0; k < n; ++k)
            {
                const Int old = post0[k];
                const Int par = parent0[old];
                parent1[k] = (par >= 0) ? inv_po[par] : -1;
                colcount1[k] = colcount0[old];
            }
            relabelled_for = sym0;
        };
        relabel();
        // User 2x2 pairs: perm is still user_perm here, so a pair's
        // positions in the permuted numbering are user_iperm; the earlier
        // one is flagged (in the postordered numbering, via inv_po) when the
        // later one is its etree parent, i.e. L(later, earlier) != 0.
        std::vector<std::uint8_t> keep_with_parent;
        if (user_order && control.user_num_pairs > 0)
        {
            keep_with_parent.assign(sn_sz, 0);
            const Int *pf = control.user_pair_first;
            for (Int k = 0; k < control.user_num_pairs; ++k)
            {
                Int pa = user_iperm[static_cast<std::size_t>(pf[2 * static_cast<std::size_t>(k)])];
                Int pb = user_iperm[static_cast<std::size_t>(pf[2 * static_cast<std::size_t>(k) + 1])];
                if (pa > pb)
                    std::swap(pa, pb);
                if (parent0[pa] == pb)
                    keep_with_parent[static_cast<std::size_t>(inv_po[pa])] = 1;
                else
                    ++info.pairs_split;
            }
        }
        amalgamate_relaxed(n, parent1, colcount1, static_cast<Int>(control.nemin),
                           order, snodes,
                           keep_with_parent.empty() ? nullptr : keep_with_parent.data(),
                           amal_work, control.amalgamation);

        // Control::num_threads: an ordering whose tree is one path of fronts
        // gives the threads nothing to share. Nested dissection, whose parts
        // are independent, then takes its place when it is cheaper on them.
        const bool may_dissect =
            kHaveMetis && control.num_threads > 1 && control.auto_threads && !deterministic_mode(control) &&
            control.ordering == OrderingMethod::AutoParallel && amd_ordered && n > 8192 &&
            (info.ordering_used == static_cast<int>(OrderingMethod::AMD) ||
             info.ordering_used == static_cast<int>(OrderingMethod::Matching));
        if (may_dissect)
        {
            lap(phases.amalgamate);
            std::vector<Int> tree_parent, tree_rows, tree_pivots;
            const auto costs_of = [&](const std::vector<Int> &ord, const std::vector<Supernode> &tree) {
                tree_parent.clear();
                tree_rows.clear();
                tree_pivots.clear();
                for (const Supernode &sn : tree)
                {
                    tree_parent.push_back(sn.parent);
                    tree_pivots.push_back(sn.width());
                    tree_rows.push_back(sn.width() +
                                        colcount1[ord[static_cast<std::size_t>(sn.col_end) - 1]] - 1);
                }
                return tree_costs(tree_parent, tree_rows, tree_pivots, control);
            };
            // A factorization and its solves.
            const auto step = [](double factor, double solve) { return factor + kSolvesInFrontWork * solve; };
            const double refactors = std::max(1, control.expected_refactors);
            const double dissection_cost =
                rejected_nd.empty() ? kDissectionCostPerEntry * static_cast<double>(sn_sz + nz_adj) : 0.0;
            // Whether a step of this cost leaves enough to gain, if all of its
            // work on one thread were parallel.
            const auto repays = [&](double cost, double serial) {
                double best = serial;
                for (const int t : candidate_threads(control.num_threads))
                    if (t > 1)
                        best = std::min(best, serial / t + t * step(control.thread_cost_per_thread,
                                                                    control.solve_cost_per_thread));
                return cost >= kPathMinGain * best &&
                       refactors * (cost - best) >= kDissectionMinRepay * dissection_cost;
            };
            // The sum over the fronts first: it settles most matrices.
            double serial = 0.0;
            for (const Supernode &sn : snodes)
            {
                const double p = static_cast<double>(sn.width());
                const double f =
                    p + static_cast<double>(colcount1[order[static_cast<std::size_t>(sn.col_end) - 1]]) - 1.0;
                serial += step(f * f * (p + control.thread_cost_per_front_entry) + control.thread_cost_per_front,
                               p * f);
            }
            TreeCosts base;
            bool dissect = repays(serial, serial);
            if (dissect)
            {
                base = costs_of(order, snodes);
                dissect = base.serial < kPathSpeedup * base.factor && repays(step(base.factor, base.solve), serial);
            }
            if (dissect && control.matrix_type == MatrixType::RealSymmetricIndefinite)
            {
                // Not where the pivots need the matching's 2x2 pairs, which a
                // dissection separates: its delays multiply the predicted
                // cost. That is where about half of the columns or more lack a
                // usable diagonal, or AMD blocks nearly every column it can.
                dissect = C.values.size() == C.row_idx.size();
                if (dissect)
                {
                    if (no_pivot.empty())
                        find_no_pivot();
                    dissect = static_cast<double>(std::count(no_pivot.begin(), no_pivot.end(), std::uint8_t{1})) <=
                              kDissectionMaxNoPivotShare * static_cast<double>(n);
                }
                if (dissect)
                {
                    const std::vector<Int> &amd_perm =
                        info.ordering_used == static_cast<int>(OrderingMethod::AMD) ? perm : matching_perm;
                    for (Int i = 0; i < n; ++i)
                        iperm_w[amd_perm[static_cast<std::size_t>(i)]] = i;
                    dissect = blocked_share() < kForceTrialBlockedShare;
                }
            }
            std::vector<Int> nd_perm = std::move(rejected_nd);
            if (dissect && nd_perm.empty())
            {
                nd_perm.resize(sn_sz);
                dissect = parallel_nd_order(n, xadj, adj, nullptr, control.num_threads, nd_perm.data());
            }
            if (dissect)
            {
                const Int depth_nd = symbolic_counts(nd_perm.data(), sym1);
                std::vector<Int> nd_order;
                std::vector<Supernode> nd_snodes;
                amalgamate_relaxed(n, parent1, colcount1, static_cast<Int>(control.nemin), nd_order, nd_snodes,
                                   nullptr, amal_work, control.amalgamation);
                const TreeCosts nd = costs_of(nd_order, nd_snodes);
                if (step(nd.factor, nd.solve) <= kDissectionMaxCost * step(base.factor, base.solve))
                {
                    perm = std::move(nd_perm);
                    std::swap(sym0, sym1);
                    parent0 = sym0;
                    post0 = sym0 + sn_sz;
                    colcount0 = sym0 + 2 * sn_sz;
                    depth0 = depth_nd;
                    order = std::move(nd_order);
                    snodes = std::move(nd_snodes);
                    info.ordering_used = static_cast<int>(OrderingMethod::METIS);
                }
                else
                {
                    relabel();
                }
            }
            lap(phases.ordering);
        }

        // A factor over the storage limit (factor_indefinite's check; the
        // positive definite path has none): try the stricter merge rules.
        // If none fits, the requested one stays and factor() reports it.
        info.amalgamation_reduced = 0;
        const LongInt max_entries = std::min(control.max_factor_entries, kMaxFactorStorageEntries);
        const auto stored_entries = [&](const std::vector<Int> &ord, const std::vector<Supernode> &tree) {
            LongInt total = 0;
            for (const Supernode &sn : tree)
            {
                const auto p = static_cast<LongInt>(sn.width());
                total += p * (p + colcount1[ord[static_cast<std::size_t>(sn.col_end) - 1]] - 1);
            }
            return total;
        };
        if (control.matrix_type == MatrixType::RealSymmetricIndefinite &&
            stored_entries(order, snodes) > max_entries)
        {
            std::vector<Int> order2;
            std::vector<Supernode> snodes2;
            for (int step = control.amalgamation == Amalgamation::Smf ? 2 : 1; step <= 2; ++step)
            {
                amalgamate_relaxed(n, parent1, colcount1,
                                   step == 1 ? static_cast<Int>(control.nemin) : 1, order2, snodes2,
                                   keep_with_parent.empty() ? nullptr : keep_with_parent.data(),
                                   amal_work, Amalgamation::Smf);
                if (stored_entries(order2, snodes2) <= max_entries)
                {
                    order.swap(order2);
                    snodes.swap(snodes2);
                    info.amalgamation_reduced = step;
                    break;
                }
            }
        }

        // Entries below the diagonal per column of the ordering: step 5
        // counted them, unless the matching ordering brought its own etree.
        Int *above0 = sym0 + 3 * sn_sz;
        if (above0[0] < 0)
        {
            for (Int i = 0; i < n; ++i)
                iperm_w[perm[static_cast<std::size_t>(i)]] = i;
            std::fill(above0, above0 + n, 0);
            for (Int j = 0; j < n; ++j)
            {
                const Int pj = iperm_w[j];
                for (Int k = C.col_ptr[static_cast<std::size_t>(j)]; k < C.col_ptr[static_cast<std::size_t>(j) + 1]; ++k)
                {
                    const Int i = C.row_idx[static_cast<std::size_t>(k)];
                    if (i != j)
                        ++above0[std::min(iperm_w[i], pj)];
                }
            }
        }

        // Final permutation and its elimination tree (relabelled, not
        // rebuilt), from the last column down, so that a column's parent has
        // its final label already. Relabelling keeps every entry on its side
        // of the diagonal (ancestors stay behind their descendants), so the
        // counts of the ordering's columns and rows also give the final
        // column pointers and row starts here.
        bool identity_final = true;
        std::vector<Int> perm_col_ptr(sn_sz + 1);
        {
            std::vector<Int> perm_final(sn_sz);
            Int col_end = static_cast<Int>(nnz_c);
            Int row_end = static_cast<Int>(nz_adj / 2);
            perm_col_ptr[sn_sz] = col_end;
            for (Int k = n - 1; k >= 0; --k)
            {
                const auto ks = static_cast<std::size_t>(k);
                const Int k1 = order[ks];
                inv_order[k1] = k;
                const Int p1 = parent1[k1];
                parentf[ks] = (p1 >= 0) ? inv_order[p1] : -1;
                const Int k0 = post0[k1];
                const Int old = perm[static_cast<std::size_t>(k0)];
                perm_final[ks] = old;
                iperm[static_cast<std::size_t>(old)] = k;
                identity_final = identity_final && (old == k);
                Int diag = 1;
                if (cleaned.missing_diag != 0)
                {
                    const Int c0 = C.col_ptr[static_cast<std::size_t>(old)];
                    diag = (C.col_ptr[static_cast<std::size_t>(old) + 1] > c0 &&
                            C.row_idx[static_cast<std::size_t>(c0)] == old) ? 1 : 0;
                }
                const Int above = above0[k0];
                col_end -= above + diag;
                perm_col_ptr[ks] = col_end;
                cols[k].next = col_end;
                row_end -= xadj[old + 1] - xadj[old] - above;
                row_ptr[k] = row_end;
            }
            perm = std::move(perm_final);
        }

        // Relabelling preserves the tree: numbering 1 *is* the postorder of
        // the ordering's etree, so k -> inv_order[k] lists the final labels in postorder.
        EliminationTree etree;
        etree.parent = std::move(parentf);
        etree.postorder.assign(inv_order, inv_order + n);
        etree.max_depth = depth0;

        lap(phases.amalgamate);

        // Steps 7-8: supernode tree, permuted pattern and front rows. Children
        // come out in descending postorder (the factor's LIFO contribution
        // stack consumes them that way).
        const Int nsn = static_cast<Int>(snodes.size());
        std::vector<Int> child_ptr, child_idx, front_row_ptr, front_row_idx;
        build_children_csr(snodes, child_ptr, child_idx);
        lay_out_fronts(
            snodes,
            [&](std::size_t s) {
                return colcount1[order[static_cast<std::size_t>(snodes[s].col_end) - 1]];
            },
            front_row_ptr, front_row_idx, cols, fronts, info);
        Int *front_rows = front_row_idx.data();

        // The permuted pattern by double transpose: the entries are gathered
        // by final row, then the rows taken in increasing order, which emits
        // every permuted column (and every front, add_front_row) already
        // sorted and records where each cleaned entry lands (otp). A
        // diagonal entry is its column's first. When the final order is the
        // identity the cleaned matrix is used, and its rows are the
        // adjacency lists up to the diagonal.
        copies.finish();
        if (!identity_final)
        {
            reserve_prefaulted(perm_row_idx, nnz_c);
            reserve_prefaulted(otp, nnz_c);
            perm_row_idx.resize(nnz_c);
            otp.resize(nnz_c);
            const Int *cp = C.col_ptr.data();
            const Int *ri = C.row_idx.data();
            Int *out_row = perm_row_idx.data();
            Int *out_slot = otp.data();
            for (Int j = 0; j < n; ++j)
            {
                const Int pj = iperm[static_cast<std::size_t>(j)];
                Int k = cp[j];
                const Int k_end = cp[j + 1];
                if (k < k_end && ri[k] == j)
                {
                    const Int slot = cols[pj].next++;
                    out_row[slot] = pj;
                    out_slot[k] = slot;
                    ++k;
                }
                for (; k < k_end; ++k)
                {
                    const Int pi = iperm[static_cast<std::size_t>(ri[k])];
                    row_entry[row_ptr[std::max(pi, pj)]++] = {std::min(pi, pj), k};
                }
            }
            // Each row's cursor now stands at its end, the next row's start.
            Int t = 0;
            for (Int r = 0; r < n; ++r)
            {
                const Int t_end = row_ptr[r];
                fronts[cols[r].snode].last_row = r;
                for (; t < t_end; ++t)
                {
                    const RowEntry e = row_entry[t];
                    ColumnSlot &c = cols[e.col];
                    const Int slot = c.next++;
                    out_row[slot] = r;
                    out_slot[e.src] = slot;
                    add_front_row(fronts, front_rows, c.snode, r);
                }
            }
        }
        else
        {
            for (Int r = 0; r < n; ++r)
            {
                fronts[cols[r].snode].last_row = r;
                for (Int p = xadj[r]; p < xadj[r + 1] && adj[p] < r; ++p)
                    add_front_row(fronts, front_rows, cols[adj[p]].snode, r);
            }
        }

        std::vector<Int> sn_postorder(static_cast<std::size_t>(nsn));
        std::iota(sn_postorder.begin(), sn_postorder.end(), 0);

        lap(phases.assembly_tree);

        // Step 10: assemble AnalysisKeep
        auto keep = std::make_unique<AnalysisKeep>();
        keep->n = n;
        keep->input_clean = cleaned.was_clean;
        // A clean input has the cleaned pattern's layout: its orig_* arrays
        // would repeat cleaned and orig_to_perm_idx, at the price of fresh
        // memory, and stay empty.
        if (!cleaned.was_clean) {
            keep->orig_col_ptr = A.col_ptr;
            keep->orig_row_idx = A.row_idx;
            keep->orig_to_clean_idx = std::move(cleaned.original_to_clean);
            keep->orig_to_perm_direct = keep->orig_to_clean_idx;
            if (!identity_final)
                for (Int &slot : keep->orig_to_perm_direct)
                    if (slot >= 0)
                        slot = otp[static_cast<std::size_t>(slot)];
        }
        keep->cleaned = std::move(cleaned.clean);
        // Store permuted pattern for fast value-only permutation in factor.
        // For identity ordering we keep these empty and factor reuses cleaned pattern.
        if (!identity_final) {
            keep->perm_col_ptr = std::move(perm_col_ptr);
            keep->perm_row_idx = std::move(perm_row_idx);
            keep->orig_to_perm_idx = std::move(otp);
        }
        keep->perm = std::move(perm);
        keep->iperm = std::move(iperm);
        keep->etree = std::move(etree);
        keep->abandoned_trial = std::move(abandoned_trial);
        keep->supernodes = std::move(snodes);
        keep->child_ptr = std::move(child_ptr);
        keep->child_idx = std::move(child_idx);
        keep->front_row_ptr = std::move(front_row_ptr);
        keep->front_row_idx = std::move(front_row_idx);
        keep->postorder = sn_postorder;
        keep->solve_postorder = std::move(sn_postorder);
        // The matching's scaling only pays off with the matching ordering
        // (its 2x2 pairs kept adjacent); with AMD or METIS kept it makes the
        // factor less accurate, so ScalingMethod::Auto then applies none.
        // A diagonal trial's ordering differs from the matching's in at most
        // one pair per dense column: its partial scale is kept.
        if (info.ordering_used == static_cast<int>(OrderingMethod::Matching))
            keep->matching_scale = std::move(matching_stats.scale);
        // A diagonal trial keeps the base ordering with the matching's
        // scaling (MatchingTrial::Diagonal).
        if (info.matching_trial == MatchingTrial::Diagonal)
        {
            keep->matching_scale = std::move(diagonal_scale);
            keep->matching_scale_partial = true;
        }
        // A nearly complete rejecting initial matching keeps its scale
        // (kInitialScaleMaxFree); matching_stats holds it (initial_passes).
        if (info.matching_trial == MatchingTrial::RejectedInitial &&
            initial_free_share <= kInitialScaleMaxFree && control.pivot_u >= kWeakPivotRatio &&
            matching_stats.scale.size() == sn_sz)
        {
            keep->matching_scale = matching_stats.scale;
            keep->matching_scale_partial = true;
        }
        // Evaluated after the final ordering decision (the METIS trial and
        // the auto matching comparison above), so it reflects the ordering
        // the analysis actually kept.
        keep->matching_rejected =
            auto_matching && info.ordering_used != static_cast<int>(OrderingMethod::Matching);
        // A skipped trial (Control::skip_trial_gate) keeps AMD as a rejected
        // one does: no matching scale with it (an MC64 request through the
        // IPOPT plugin is answered with the unit scale, as after a rejection).
        keep->matching_trial_skipped = info.matching_trial_skipped;
        if (info.matching_trial_skipped && gate_fallback)
        {
            keep->skip_fallback = std::make_shared<SkipTrialFallback>();
            keep->skip_fallback->owed = control.pivot_u > control.skip_trial_max_pivot_u ||
                                        info.matching_gate_flops_per_row < control.skip_trial_min_flops_per_row;
            keep->skip_fallback->control = control;
            keep->skip_fallback->control.user_scale = nullptr;  // the caller's, not read under Auto
        }
        keep->matching_gate_flops_per_row = info.matching_gate_flops_per_row;
        if (info.matching_trial_skipped)
            keep->matching_rejected = true;
        if (keep->matching_rejected && (info.matching_trial == MatchingTrial::Exact ||
                                        info.matching_trial == MatchingTrial::ResumedExact))
            keep->rejected_matching_scale = std::move(matching_stats.scale);
        keep->matching_trigger_eligible =
            auto_order && !use_identity_ordering &&
            control.matrix_type == MatrixType::RealSymmetricIndefinite &&
            keep->cleaned.values.size() == keep->cleaned.row_idx.size() &&
            info.ordering_used != static_cast<int>(OrderingMethod::Matching);

        if (control.scalar_ldlt && keep->perm.size() == static_cast<std::size_t>(keep->n)) {
            auto scalar = std::make_shared<ScalarLdlt>();
            if (scalar->analyse(keep->cleaned, keep->perm) == ErrorCode::Success)
                keep->scalar = std::move(scalar);
        }

        // Step 9: record timing (after the keep is assembled, so the phases
        // partition analyse_seconds).
        lap(phases.keep_build);
        info.analyse_seconds = std::chrono::duration<double>(t_lap - t0).count();
        info.analyse_phases = phases;

        return keep;
    }

} // namespace smf
