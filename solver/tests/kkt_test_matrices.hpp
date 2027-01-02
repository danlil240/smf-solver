#pragma once
// Synthetic KKT matrices shared by the analysis tests.

#include "smf/csc_matrix.hpp"
#include "smf/factor_posdef.hpp"
#include "smf/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace smf {

// KKT of a flow of several commodities on a k x k grid with joint capacities
// and their slacks: every variable is a usable pivot, no balance or capacity is.
inline CscLower multicommodity_kkt(Int k, Int commodities) {
    std::vector<std::pair<Int, Int>> edges;
    for (Int y = 0; y < k; ++y)
        for (Int x = 0; x < k; ++x) {
            if (x + 1 < k) edges.emplace_back(x + k * y, x + 1 + k * y);
            if (y + 1 < k) edges.emplace_back(x + k * y, x + k * y + k);
        }
    const Int ne = static_cast<Int>(edges.size());
    const Int vars = ne * (commodities + 1), balances = commodities * (k * k - 1);
    CscLower A;
    A.n = vars + balances + ne;
    A.col_ptr.assign(1, 0);
    for (Int j = 0; j < A.n; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(j < vars ? 1.0 + 0.1 * (j % 7) : 0.0);
        const Int q = j / ne, e = j % ne;
        if (q < commodities) {
            const auto [from, to] = edges[static_cast<std::size_t>(e)];
            const Int first = vars + q * (k * k - 1) - 1;
            if (from > 0) {
                A.row_idx.push_back(first + from);
                A.values.push_back(1.0);
            }
            A.row_idx.push_back(first + to);
            A.values.push_back(-1.0);
        }
        if (j < vars) {
            A.row_idx.push_back(vars + balances + e);
            A.values.push_back(1.0);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// OPF-like saddle-point KKT: n_x primal variables (5% with tiny curvature),
// m constraints with zero diagonal and 2-4 random Jacobian entries each.
inline CscLower opf_like_kkt(int n_x, int m, unsigned seed) {
    std::uint64_t state = seed;
    auto next = [&]() { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return state >> 11; };
    auto unit = [&]() { return static_cast<double>(next()) / 9007199254740992.0; };
    const int n = n_x + m;
    std::vector<std::vector<std::pair<Int, double>>> cols(static_cast<std::size_t>(n));
    for (int j = 0; j < n_x; ++j)
        cols[static_cast<std::size_t>(j)].push_back({j, unit() < 0.05 ? 1e-5 : 1.0 + unit()});
    for (int r = 0; r < m; ++r) {
        const int row = n_x + r;
        const int k = 2 + static_cast<int>(next() % 3);
        std::vector<int> used;
        for (int t = 0; t < k; ++t) {
            const int j = static_cast<int>(next() % static_cast<std::uint64_t>(n_x));
            if (std::find(used.begin(), used.end(), j) != used.end()) continue;
            used.push_back(j);
            cols[static_cast<std::size_t>(j)].push_back({row, 0.5 + unit()});
        }
        cols[static_cast<std::size_t>(row)].push_back({row, 0.0});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.assign(static_cast<std::size_t>(n) + 1, 0);
    for (int j = 0; j < n; ++j) {
        auto &c = cols[static_cast<std::size_t>(j)];
        std::sort(c.begin(), c.end());
        A.col_ptr[static_cast<std::size_t>(j) + 1] = A.col_ptr[static_cast<std::size_t>(j)] + static_cast<Int>(c.size());
        for (const auto &e : c) {
            A.row_idx.push_back(e.first);
            A.values.push_back(e.second);
        }
    }
    return A;
}

// opf_like_kkt with every Jacobian entry (an off-diagonal) scaled by
// 10^(spread * (u - 1/2)), u uniform in [0, 1) from a seeded LCG. The spread
// of magnitudes makes the matching's greedy initial phase pair columns
// worse than the full searches do.
inline CscLower scaled_opf_kkt(int n_x, int m, unsigned seed, double spread) {
    CscLower A = opf_like_kkt(n_x, m, seed);
    std::uint64_t st = seed * 7919u + 13u;
    for (Int j = 0; j < A.n; ++j) {
        for (Int q = A.col_ptr[j]; q < A.col_ptr[j + 1]; ++q) {
            if (A.row_idx[q] == j) continue;
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            const double u = static_cast<double>(st >> 11) / 9007199254740992.0;
            A.values[q] *= std::pow(10.0, spread * (u - 0.5));
        }
    }
    return A;
}

// Regularized KKT [H B^T; B creg I] (H: 5-point Laplacian of a g x g grid,
// diagonal hdiag; m constraint rows, row k coupling three pseudo-random
// variables; the pattern is fixed) as D A D, D_i = 10^U(-spread, spread)
// drawn from `seed` (spread 0: A itself). With creg < 0 its inertia is exact
// whatever D when H is positive definite (hdiag > 4): g^2 positive, m
// negative. With a large spread unscaled threshold pivoting delays most
// columns, many repeatedly (a cascade, as on pde_control). The generator of
// test_scale_on_delay.cpp's kkt(), but drawn from raw std::mt19937 output
// (fully specified) instead of the implementation-defined std::uniform_*
// distributions: the same matrix with MSVC, libstdc++ and libc++.
inline CscLower cascade_kkt(int g, int m, double hdiag, double spread, double creg = -0.1,
                           unsigned seed = 7) {
    const int nx = g * g, n = nx + m;
    std::mt19937 rng(7);
    std::mt19937 drng(seed);
    const auto var = [&rng, nx] { return static_cast<int>(rng() % static_cast<std::uint32_t>(nx)); };
    // u in [0, 1) from the top 27 bits of one draw: exact in binary64.
    const auto expo = [&drng, spread] {
        const double u = std::ldexp(static_cast<double>(drng() >> 5), -27);
        return spread * (2.0 * u - 1.0);
    };
    std::vector<double> d(static_cast<std::size_t>(n));
    for (double &v : d) v = std::pow(10.0, expo());
    std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
    for (int y = 0; y < g; ++y)
        for (int x = 0; x < g; ++x) {
            const int j = y * g + x;
            auto &c = cols[static_cast<std::size_t>(j)];
            c.push_back({j, hdiag});
            if (x + 1 < g) c.push_back({j + 1, -1.0});
            if (y + 1 < g) c.push_back({j + g, -1.0});
        }
    const double coef[3] = {1.0, -0.5, 0.25};
    for (int k = 0; k < m; ++k) {
        const int row = nx + k;
        int v[3];
        v[0] = var();
        v[1] = var();
        v[2] = var();
        while (v[1] == v[0]) v[1] = var();
        while (v[2] == v[0] || v[2] == v[1]) v[2] = var();
        for (int t = 0; t < 3; ++t) cols[static_cast<std::size_t>(v[t])].push_back({row, coef[t]});
        cols[static_cast<std::size_t>(row)].push_back({row, creg});
    }
    CscLower A;
    A.n = n;
    A.col_ptr.assign(1, 0);
    for (int j = 0; j < n; ++j) {
        auto &c = cols[static_cast<std::size_t>(j)];
        std::sort(c.begin(), c.end());
        for (auto [i, v] : c) {
            A.row_idx.push_back(i);
            A.values.push_back(d[static_cast<std::size_t>(i)] * v * d[static_cast<std::size_t>(j)]);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// The factor's values front by front, in solve-step order (postorder in
// deterministic mode): independent of where each thread's slice of the
// FactorStore landed (Control::factor_in_place), which follows the dynamic
// task assignment.
inline std::vector<double> factor_in_step_order(const FactorKeep &fk) {
    std::vector<double> v;
    for (const SolveStep &st : fk.solve_steps) {
        const double *p = fk.factor_values.data() + st.factor_offset;
        v.insert(v.end(), p, p + static_cast<std::ptrdiff_t>(st.p) * st.f);
    }
    return v;
}

/// A KKT matrix [H J'; J 0] with m constraints on 3m/2 variables: H diagonal,
/// 10^e with e uniform in [lo, hi], J with up to three entries of size 0.5 to
/// 1.5 per variable. A factor that takes the small diagonal entries as pivots
/// loses many digits. (The generator's raw output, the same everywhere: the
/// standard distributions differ between libraries.)
inline CscLower inaccurate_kkt(Int m, double lo, double hi, unsigned seed) {
    std::mt19937 gen(seed);
    const auto uniform = [&](double a, double b) { return a + (b - a) * (static_cast<double>(gen()) / 4294967296.0); };
    const Int nx = m + m / 2;
    CscLower A;
    A.n = nx + m;
    A.col_ptr.push_back(0);
    for (Int j = 0; j < nx; ++j) {
        A.row_idx.push_back(j);
        A.values.push_back(std::pow(10.0, uniform(lo, hi)));
        if (j + 1 < nx) { // structural only: the variables are coupled in H
            A.row_idx.push_back(j + 1);
            A.values.push_back(0.0);
        }
        std::vector<Int> rows{j % m, (j + 1) % m, (7 * j + 3) % m};
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        for (const Int i : rows) {
            const double v = uniform(0.5, 1.5);
            A.row_idx.push_back(nx + i);
            A.values.push_back((gen() & 1u) != 0 ? v : -v);
        }
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    for (Int i = 0; i < m; ++i) {
        A.row_idx.push_back(nx + i);
        A.values.push_back(0.0);
        A.col_ptr.push_back(static_cast<Int>(A.row_idx.size()));
    }
    return A;
}

// An inequality-constrained KKT in IPOPT's augmented form, 0-based lower CSC,
// unknowns x (nx), slacks s (m), multipliers lambda (m):
//   [ H        .      J^T ]
//   [ .      Sigma    -I  ]
//   [ J       -I       0  ]
// H dense and diagonally dominant, constraint k on four x. The structure of
// Mittelmann's qcqp problems: AMD eliminates each slack and then its
// multiplier (pivot -1/Sigma_k), and the x block is one dense top front.
struct SlackKkt {
    int n = 0;
    int nx = 0;
    int m = 0;
    std::vector<int> ptr, row;
    std::vector<double> val;
    std::vector<int> sigma_at;  // entry of Sigma_k in val
    SlackKkt(int nx_, int m_) : n(nx_ + 2 * m_), nx(nx_), m(m_), sigma_at(static_cast<std::size_t>(m_)) {
        std::vector<std::vector<std::pair<int, double>>> cols(static_cast<std::size_t>(n));
        for (int j = 0; j < nx; ++j) {
            cols[j].push_back({j, 4.0 + 0.01 * (j % 5)});
            for (int i = j + 1; i < nx; ++i) cols[j].push_back({i, ((i + j) % 3 == 0 ? -1.0 : 0.5) / nx});
        }
        for (int k = 0; k < m; ++k) {
            const int s = nx + k, lam = nx + m + k;
            for (int t = 0; t < 4; ++t) cols[(5 * k + 7 * t) % nx].push_back({lam, t % 2 == 0 ? 1.0 : -0.5});
            cols[s].push_back({s, 1.0});
            cols[s].push_back({lam, -1.0});
        }
        ptr.push_back(0);
        for (int j = 0; j < n; ++j) {
            auto &col = cols[static_cast<std::size_t>(j)];
            std::sort(col.begin(), col.end());
            for (const auto &[i, x] : col) {
                if (j >= nx && j < nx + m && i == j)
                    sigma_at[static_cast<std::size_t>(j - nx)] = static_cast<int>(row.size());
                row.push_back(i);
                val.push_back(x);
            }
            ptr.push_back(static_cast<int>(row.size()));
        }
    }
    // Sigma_k = sigma (1 + (k mod 3) / 2) for the first `count` constraints.
    void set_sigma(double sigma, int count) {
        for (int k = 0; k < count; ++k)
            val[static_cast<std::size_t>(sigma_at[static_cast<std::size_t>(k)])] = sigma * (1.0 + 0.5 * (k % 3));
    }
    std::vector<double> rhs_of_ones() const {
        std::vector<double> b(static_cast<std::size_t>(n), 0.0);
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                b[row[p]] += val[p];
                if (row[p] != j) b[j] += val[p];
            }
        return b;
    }
    // Componentwise backward error of x for A x = b: max_i |b - A x|_i / (|A| |x| + |b|)_i.
    // `residual`: b - A x.
    double omega(const std::vector<double> &x, const std::vector<double> &b, std::vector<double> &residual) const {
        std::vector<double> d(static_cast<std::size_t>(n), 0.0);
        std::vector<double> &r = residual;
        r = b;
        for (int j = 0; j < n; ++j)
            for (int p = ptr[j]; p < ptr[j + 1]; ++p) {
                const int i = row[p];
                r[i] -= val[p] * x[j];
                d[i] += std::abs(val[p] * x[j]);
                if (i != j) {
                    r[j] -= val[p] * x[i];
                    d[j] += std::abs(val[p] * x[i]);
                }
            }
        double w = 0.0;
        for (int i = 0; i < n; ++i) w = std::max(w, std::abs(r[i]) / (d[i] + std::abs(b[i])));
        return w;
    }
};

} // namespace smf
