// session_replay MATRIX posdef|indefinite THREADS STEPS LIMIT_S
// One session of smf's C interface, as an interior-point code uses it: an analysis without values, then STEPS factorizations (the
// diagonal changes a little each time) with one solve each, refined by the caller. Prints one JSON line. Links to libsmf_c only.
#include "smf/smf_c.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using Vec = std::vector<double>;

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Matrix {  // lower triangle by columns, rows sorted
    int n = 0;
    std::vector<int> ptr, row;
    Vec val;
};

// The binary file that bench_replay keeps next to a .mtx: magic, n, nnz (int64), ptr and row (int32), values.
static bool read_binary(const std::string &path, Matrix &a) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    int64_t size[2];
    bool ok = std::fread(magic, 1, 8, f) == 8 && !std::memcmp(magic, "SMFBIN01", 8) && std::fread(size, 8, 2, f) == 2;
    if (ok) {
        a.n = static_cast<int>(size[0]);
        a.ptr.resize(a.n + 1);
        a.row.resize(size[1]);
        a.val.resize(size[1]);
        ok = std::fread(a.ptr.data(), 4, a.ptr.size(), f) == a.ptr.size() && std::fread(a.row.data(), 4, a.row.size(), f) == a.row.size() &&
             std::fread(a.val.data(), 8, a.val.size(), f) == a.val.size();
    }
    std::fclose(f);
    if (!ok) std::exit(5);
    return true;
}

static bool read_text(const std::string &path, Matrix &a) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string text;
    char buffer[1 << 16];
    for (size_t k; (k = std::fread(buffer, 1, sizeof buffer, f)) > 0;) text.append(buffer, k);
    std::fclose(f);
    const bool pattern = text.substr(0, 200).find("pattern") != std::string::npos;
    const char *p = text.c_str();
    while (*p == '%') p = std::strchr(p, '\n') + 1;
    char *e;
    a.n = static_cast<int>(std::strtol(p, &e, 10));
    std::strtol(e, &e, 10);
    const long entries = std::strtol(e, &e, 10);
    struct Entry { int col, row; double val; };
    std::vector<Entry> t;
    for (long k = 0; k < entries; ++k) {
        int i = static_cast<int>(std::strtol(e, &e, 10)) - 1, j = static_cast<int>(std::strtol(e, &e, 10)) - 1;
        t.push_back({std::min(i, j), std::max(i, j), pattern ? 1.0 : std::strtod(e, &e)});
    }
    std::sort(t.begin(), t.end(), [](const Entry &x, const Entry &y) { return x.col != y.col ? x.col < y.col : x.row < y.row; });
    a.ptr.assign(a.n + 1, 0);
    for (size_t k = 0; k < t.size(); ++k) {
        if (k && t[k].col == t[k - 1].col && t[k].row == t[k - 1].row) { a.val.back() += t[k].val; continue; }
        a.row.push_back(t[k].row);
        a.val.push_back(t[k].val);
        ++a.ptr[t[k].col + 1];
    }
    for (int j = 0; j < a.n; ++j) a.ptr[j + 1] += a.ptr[j];
    return true;
}

static const double USELESS = 1e300;  // the error of a solution with NaN or infinite entries; still a number in the JSON

static double max_abs(const Vec &v) {
    double m = 0;
    for (double x : v) m = std::max(m, std::isfinite(x) ? std::fabs(x) : USELESS);
    return m;
}

static bool all_finite(const Vec &v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

static void multiply(const Matrix &a, const Vec &val, const Vec &x, Vec &y) {
    std::fill(y.begin(), y.end(), 0.0);
    for (int j = 0; j < a.n; ++j)
        for (int q = a.ptr[j]; q < a.ptr[j + 1]; ++q) {
            const int i = a.row[q];
            y[i] += val[q] * x[j];
            if (i != j) y[j] += val[q] * x[i];
        }
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    Matrix a;
    if (!read_binary(std::string(argv[1]) + ".smfbin", a) && !read_text(argv[1], a)) return 3;
    const int type = std::strcmp(argv[2], "indefinite") ? SMF_POSDEF : SMF_INDEF, steps = std::atoi(argv[4]);
    const double limit = std::atof(argv[5]);

    smf_ipm_control_t control;
    smf_ipm_default_control(&control);
    control.num_threads = std::atoi(argv[3]);
    smf_ipm_info_t info{};
    info.struct_size = sizeof info;
    smf_ipm_session_t session = nullptr;
    if (smf_ipm_create(&session)) return 4;

    const double start = now();
    const int analysed = smf_ipm_analyse(session, a.n, a.ptr.data(), a.row.data(), nullptr, &control, &info);
    std::printf("{\"n\": %d, \"analyse_rc\": %d, \"analyse_s\": %.6g, \"steps\": [", a.n, analysed, now() - start);

    Vec x(a.n), best, ones(a.n), b(a.n), r(a.n), sums(a.n);
    for (int i = 0; i < a.n; ++i) ones[i] = 1 + 0.5 * std::sin(i + 1.0);
    for (int k = 0; k < steps && !analysed && (k == 0 || now() - start < limit); ++k) {
        Vec val = a.val;
        for (int j = 0; j < a.n; ++j)
            if (a.ptr[j] < a.ptr[j + 1] && a.row[a.ptr[j]] == j) val[a.ptr[j]] *= 1 + 0.05 * k;
        double t0 = now();
        const int factored = smf_ipm_factor(session, type, val.data(), &control, &info, nullptr);
        const double factor_s = now() - t0;
        double solve_s = 0, error = -1;
        int refinements = 0;
        if (factored == SMF_OK || factored == SMF_ERR_SINGULAR) {
            multiply(a, val, ones, b);
            std::fill(sums.begin(), sums.end(), 0.0);
            for (int j = 0; j < a.n; ++j)
                for (int q = a.ptr[j]; q < a.ptr[j + 1]; ++q) {
                    sums[a.row[q]] += std::fabs(val[q]);
                    if (a.row[q] != j) sums[j] += std::fabs(val[q]);
                }
            const double norm = max_abs(sums);
            const auto backward_error = [&] {  // leaves the residual in r
                multiply(a, val, x, r);
                for (int i = 0; i < a.n; ++i) r[i] = b[i] - r[i];
                const double scale = norm * max_abs(x) + max_abs(b), e = max_abs(r) / scale;
                return all_finite(x) && all_finite(r) && std::isfinite(scale) && std::isfinite(e) ? e : USELESS;
            };
            const auto solve = [&](Vec &v) {
                t0 = now();
                const int rc = smf_ipm_solve(session, SMF_SOLVE_FULL, 1, v.data(), a.n, nullptr, nullptr);
                solve_s += now() - t0;
                return rc;
            };
            x = b;
            if (!solve(x)) {
                error = backward_error();
                while (error > 1e-14 && error < USELESS && refinements < 5) {
                    best = x;
                    Vec d = r;
                    if (solve(d)) break;
                    ++refinements;
                    for (int i = 0; i < a.n; ++i) x[i] += d[i];
                    const double next = backward_error();
                    if (!(next < error)) { x = best; break; }
                    error = next;
                }
            }
        }
        std::printf("%s{\"rc\": %d, \"factor_s\": %.6g, \"solve_s\": %.6g, \"error\": %.3g, \"refinements\": %d, \"delays\": %d, \"flops\": %lld}",
                    k ? ", " : "", factored, factor_s, solve_s, error, refinements, info.num_delay, static_cast<long long>(info.num_flops));
        std::fflush(stdout);
    }
    std::printf("]}\n");
    smf_ipm_free(&session);
}
