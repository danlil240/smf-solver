// bench_analyse: time and hash of Solver::analyse() alone.
//
// For each matrix of a list, analyses it repeatedly with one Solver (one
// warm-up, so its workspace is allocated) and prints the median time of each
// phase and a hash over the whole output: every field of the AnalysisKeep
// and the symbolic part of Info. Two builds whose hash columns agree
// produce the same analysis, bit for bit.
//
// Usage: bench_analyse --list file [--trials T] [--min-ms M] [--threads N]
//                      [--ipopt] [--case substring] [--ordering K]
//                      [--amalgamation K] [--nemin K]
//   file: one "<id> <path.mtx> [spd]" per line (indefinite without "spd").
//   --trials T: at least T analyses per matrix (default 5; 1 = hash only,
//   no warm-up); --min-ms M: more until M ms are spent (default 0, at most
//   2000 analyses).
//   --ipopt: pivot threshold 1e-8 (the "ipopt" track of bench_replay).
//   --ordering, --amalgamation, --nemin: the Control fields (enum values).
// Output, tab-separated: id n nnz hash trials total check ordering matching
// etree_counts amalgamate assembly_tree keep_build (ms).

#include "smf/analysis.hpp"
#include "smf/control.hpp"
#include "smf/info.hpp"
#include "smf/matrix_market.hpp"
#include "smf/solver.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

// FNV-1a over 8-byte words (the tail by bytes): order sensitive.
struct Hasher {
    std::uint64_t h = 1469598103934665603ull;
    void bytes(const void *p, std::size_t n) {
        const auto *b = static_cast<const unsigned char *>(p);
        for (; n >= 8; n -= 8, b += 8) {
            std::uint64_t w = 0;
            for (int i = 0; i < 8; ++i) w |= static_cast<std::uint64_t>(b[i]) << (8 * i);
            h = (h ^ w) * 1099511628211ull;
            h ^= h >> 29;
        }
        for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    }
    template <class T> void pod(const T &x) { bytes(&x, sizeof(T)); }
    template <class T> void vec(const std::vector<T> &v) {
        pod(v.size());
        bytes(v.data(), v.size() * sizeof(T));
    }
    void csc(const smf::CscLower &A) {
        pod(A.n);
        vec(A.col_ptr);
        vec(A.row_idx);
        vec(A.values);
    }
};

// Every field but the serial number (unique by construction).
std::uint64_t hash_analysis(const smf::AnalysisKeep &k, const smf::Info &i) {
    Hasher h;
    h.csc(k.cleaned);
    // The orig_* arrays may be left empty for a clean input: what they stand
    // for is hashed, so that builds that fill them compare equal.
    std::vector<smf::Int> identity;
    if (k.input_clean) {
        identity.resize(k.cleaned.row_idx.size());
        std::iota(identity.begin(), identity.end(), 0);
    }
    const auto either = [](const auto &v, const auto &meant) -> const auto & {
        return v.empty() ? meant : v;
    };
    const bool c = k.input_clean;
    const std::vector<smf::Int> none;
    h.vec(either(k.orig_col_ptr, c ? k.cleaned.col_ptr : none));
    h.vec(either(k.orig_row_idx, c ? k.cleaned.row_idx : none));
    h.vec(either(k.orig_to_clean_idx, c ? identity : none));
    h.vec(either(k.orig_to_perm_direct, !c ? none : k.perm_col_ptr.empty() ? identity : k.orig_to_perm_idx));
    h.pod(k.input_clean);
    h.vec(k.perm_col_ptr);
    h.vec(k.perm_row_idx);
    h.vec(k.orig_to_perm_idx);
    h.vec(k.perm);
    h.vec(k.iperm);
    h.vec(k.etree.parent);
    h.vec(k.etree.postorder);
    h.pod(k.etree.max_depth);
    h.vec(k.supernodes);
    h.vec(k.child_ptr);
    h.vec(k.child_idx);
    h.vec(k.front_row_ptr);
    h.vec(k.front_row_idx);
    h.vec(k.cpr_ptr);
    h.vec(k.cpr_idx);
    h.vec(k.postorder);
    h.vec(k.solve_postorder);
    h.vec(k.matching_scale);
    h.pod(k.matching_scale_partial);
    h.pod(k.matching_rejected);
    h.vec(k.rejected_matching_scale);
    h.pod(k.matching_trigger_eligible);
    h.pod(k.matching_trial_skipped);
    h.pod(k.matching_gate_flops_per_row);
    h.pod(i.status);
    h.pod(i.matrix_duplicates);
    h.pod(i.matrix_missing_diag);
    h.pod(i.matrix_out_of_range);
    h.pod(i.ordering_used);
    h.pod(i.pairs_split);
    h.pod(i.matching_trial);
    h.pod(i.matching_initial_ratio);
    h.pod(i.matching_exact_ratio);
    h.pod(i.matching_trial_skipped);
    h.pod(i.matching_gate_flops_per_row);
    h.pod(i.predicted_factor_entries);
    h.pod(i.predicted_flops);
    h.pod(i.max_front_size);
    h.pod(i.max_supernode_size);
    h.pod(i.max_tree_depth);
    return h.h;
}

// The binary cache bench_replay keeps next to a .mtx (<path>.smfbin).
bool load_bin_cache(const std::string &mtx_path, smf::CscLower &A) {
    std::ifstream in(mtx_path + ".smfbin", std::ios::binary);
    char magic[8] = {};
    std::int64_t n = 0, nnz = 0;
    in.read(magic, 8);
    in.read(reinterpret_cast<char *>(&n), sizeof n);
    in.read(reinterpret_cast<char *>(&nnz), sizeof nnz);
    if (!in || std::string(magic, 8) != "SMFBIN01" || n < 0 || nnz < 0) return false;
    A.n = static_cast<smf::Int>(n);
    A.col_ptr.resize(static_cast<std::size_t>(n) + 1);
    A.row_idx.resize(static_cast<std::size_t>(nnz));
    A.values.resize(static_cast<std::size_t>(nnz));
    const auto get = [&](auto &v) {
        in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    };
    get(A.col_ptr);
    get(A.row_idx);
    get(A.values);
    return static_cast<bool>(in);
}

double median(std::vector<double> &v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
    std::string list, filter;
    int trials = 5, threads = 1;
    int ordering = -1, amalgamation = -1, nemin = -1;  // -1: Control's default
    double min_ms = 0.0;
    bool ipopt = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--list" && i + 1 < argc) list = argv[++i];
        else if (a == "--trials" && i + 1 < argc) trials = std::max(1, std::atoi(argv[++i]));
        else if (a == "--min-ms" && i + 1 < argc) min_ms = std::atof(argv[++i]);
        else if (a == "--ordering" && i + 1 < argc) ordering = std::atoi(argv[++i]);
        else if (a == "--amalgamation" && i + 1 < argc) amalgamation = std::atoi(argv[++i]);
        else if (a == "--nemin" && i + 1 < argc) nemin = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--case" && i + 1 < argc) filter = argv[++i];
        else if (a == "--ipopt") ipopt = true;
    }
    std::ifstream in(list);
    if (!in) {
        std::fprintf(stderr, "usage: bench_analyse --list file [--trials T] [--min-ms M] "
                             "[--threads N] [--ipopt] [--case s] "
                             "[--ordering K] [--amalgamation K] [--nemin K]\n");
        return 2;
    }
    int bad = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string id, path, type;
        if (!(ls >> id >> path)) continue;
        ls >> type;
        if (!filter.empty() && id.find(filter) == std::string::npos) continue;
        smf::CscLower A;
        if (!load_bin_cache(path, A)) {
            auto mm = smf::read_matrix_market(path);
            if (!mm.ok) {
                std::fprintf(stderr, "%s: %s\n", id.c_str(), mm.error_message.c_str());
                ++bad;
                continue;
            }
            A = std::move(mm.matrix);
        }
        smf::Control ctrl;
        ctrl.matrix_type = type == "spd" ? smf::MatrixType::RealSymmetricPositiveDefinite
                                         : smf::MatrixType::RealSymmetricIndefinite;
        ctrl.num_threads = threads;
        if (ipopt) ctrl.pivot_u = 1e-8;
        if (ordering >= 0) ctrl.ordering = static_cast<smf::OrderingMethod>(ordering);
        if (amalgamation >= 0) ctrl.amalgamation = static_cast<smf::Amalgamation>(amalgamation);
        if (nemin >= 0) ctrl.nemin = nemin;
        smf::Solver solver;
        std::array<std::vector<double>, 8> ms;
        std::uint64_t hash = 0;
        double spent = 0.0;
        const int warmup = trials > 1 ? 1 : 0;
        for (int t = -warmup; t < trials || (spent < min_ms && t < 2000); ++t) {
            smf::Info info;
            const auto t0 = std::chrono::steady_clock::now();
            const std::unique_ptr<smf::AnalysisKeep> keep = solver.analyse(A, ctrl, info);
            const auto t1 = std::chrono::steady_clock::now();
            if (!keep || info.status != smf::ErrorCode::Success) {
                ++bad;
                break;
            }
            if (t <= 0) {
                const std::uint64_t h = hash_analysis(*keep, info);
                if (t == 0 && warmup && h != hash) {
                    std::fprintf(stderr, "%s: a second analysis differs\n", id.c_str());
                    ++bad;
                }
                hash = h;
            }
            if (t < 0) continue;
            const double total = std::chrono::duration<double, std::milli>(t1 - t0).count();
            spent += total;
            const smf::AnalysePhaseSeconds &p = info.analyse_phases;
            const double v[8] = {total, 1e3 * p.check, 1e3 * p.ordering, 1e3 * p.matching,
                                 1e3 * p.etree_counts, 1e3 * p.amalgamate, 1e3 * p.assembly_tree,
                                 1e3 * p.keep_build};
            for (std::size_t c = 0; c < ms.size(); ++c) ms[c].push_back(v[c]);
        }
        if (ms[0].empty()) {
            std::fprintf(stderr, "%s: analysis failed\n", id.c_str());
            continue;
        }
        std::printf("%s\t%d\t%zu\t%016llx\t%zu", id.c_str(), static_cast<int>(A.n),
                    A.row_idx.size(), static_cast<unsigned long long>(hash), ms[0].size());
        for (auto &m : ms) std::printf("\t%.5f", median(m));
        std::printf("\n");
        std::fflush(stdout);
    }
    return bad == 0 ? 0 : 1;
}
