// The solve kernels of one front (solve_kernels.hpp) against plain loops.
// They need AVX2 and FMA: a library that chooses at run time has them on every
// processor, but this test runs them only on one that has both.

#include "solve_kernels.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace smf;

namespace {

// A front of p pivots and f rows, its entries and rows in arrays that end
// where the front ends, so that a kernel reading past it leaves them.
struct Front {
  int p, f, n;
  std::unique_ptr<double[]> L;
  std::unique_ptr<Int[]> rows;
  std::vector<double> dinv;
  std::vector<std::vector<double>> D;  // D^-1, dense
};

Front random_front(int p, int q, std::mt19937 &rng) {
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  Front F{p, p + q, 3 * (p + q) + 5, nullptr, nullptr, {}, {}};
  const auto f = static_cast<std::size_t>(F.f);
  F.L = std::make_unique<double[]>(f * static_cast<std::size_t>(p));
  for (std::size_t i = 0; i < f * static_cast<std::size_t>(p); ++i) F.L[i] = u(rng);  // the unused upper part too
  std::vector<Int> all(static_cast<std::size_t>(F.n));
  for (std::size_t i = 0; i < all.size(); ++i) all[i] = static_cast<Int>(i);
  std::shuffle(all.begin(), all.end(), rng);
  F.rows = std::make_unique<Int[]>(f);
  std::copy_n(all.begin(), f, F.rows.get());
  // D^-1 as build_inverse_diag leaves it: 1x1 pivots [e, 0, 0]; a 2x2 block's
  // first pivot [e00, e10, e11], its second [e11, 0, 0].
  F.D.assign(static_cast<std::size_t>(p), std::vector<double>(static_cast<std::size_t>(p), 0.0));
  for (int c = 0; c < p;) {
    const auto i = static_cast<std::size_t>(c);
    if (c + 1 < p && u(rng) > 0.0) {
      const double a = u(rng), b = 1.0 + u(rng), d = u(rng);
      F.dinv.insert(F.dinv.end(), {a, b, d, d, 0.0, 0.0});
      F.D[i][i] = a, F.D[i + 1][i] = F.D[i][i + 1] = b, F.D[i + 1][i + 1] = d;
      c += 2;
    } else {
      const double a = 1.0 + u(rng);
      F.dinv.insert(F.dinv.end(), {a, 0.0, 0.0});
      F.D[i][i] = a;
      ++c;
    }
  }
  return F;
}

[[maybe_unused]] double entry(const Front &F, int i, int j) { return F.L[static_cast<std::size_t>(j) * static_cast<std::size_t>(F.f) + static_cast<std::size_t>(i)]; }

// Sizes on both sides of every branch: 1 to 4 pivots in registers, wider
// fronts four columns at a time with 0 to 3 left, rows modulo 8.
template <class Check> void for_sizes(Check check) {
  std::mt19937 rng(11);
  for (int p = 1; p <= 14; ++p)
    for (int q = 0; q <= 19; ++q) check(random_front(p, q, rng), rng);
  check(random_front(37, 90, rng), rng);
  check(random_front(130, 0, rng), rng);
}

} // namespace

#if SMF_SOLVE_KERNELS

namespace {
bool avx2_available() {
  const bool yes = use_kernel_isa("avx2");
  use_kernel_isa("");
  return yes;
}
} // namespace

TEST(SolveKernels, ForwardMatchesPlainLoops) {
  if (!avx2_available()) GTEST_SKIP() << "a processor without AVX2 and FMA";
  for_sizes([](const Front &F, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(static_cast<std::size_t>(F.n));
    for (double &v : x) v = u(rng);
    std::vector<long double> want(x.begin(), x.end()), size(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) size[i] = std::abs(want[i]);
    for (int j = 0; j < F.p; ++j)
      for (int i = j + 1; i < F.f; ++i) {
        const auto r = static_cast<std::size_t>(F.rows[static_cast<std::size_t>(i)]), c = static_cast<std::size_t>(F.rows[static_cast<std::size_t>(j)]);
        want[r] -= static_cast<long double>(entry(F, i, j)) * want[c];
        size[r] += std::abs(entry(F, i, j)) * size[c];
      }
    // What an earlier solve left in the scratch does not matter.
    std::vector<double> w(static_cast<std::size_t>(F.f) + solve_kernels::kPad, std::nan(""));
    const std::vector<double> before = x;
    solve_kernels::forward(F.L.get(), F.p, F.f, F.rows.get(), x.data(), w.data(), solve_kernels::InPlace{x.data()});
    const std::set<Int> own(F.rows.get(), F.rows.get() + F.f);
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (own.count(static_cast<Int>(i)) == 0)
        ASSERT_EQ(x[i], before[i]) << "a row of no concern to the front, p " << F.p << " f " << F.f;
      else
        ASSERT_LE(std::abs(static_cast<double>(x[i] - want[i])), 1e-15 * F.f * static_cast<double>(size[i])) << "p " << F.p << " f " << F.f;
    }
  });
}

TEST(SolveKernels, BackwardMatchesPlainLoops) {
  if (!avx2_available()) GTEST_SKIP() << "a processor without AVX2 and FMA";
  for_sizes([](const Front &F, std::mt19937 &rng) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> x(static_cast<std::size_t>(F.n));
    for (double &v : x) v = u(rng);
    const auto row = [&](int i) { return static_cast<std::size_t>(F.rows[static_cast<std::size_t>(i)]); };
    std::vector<long double> want(x.begin(), x.end()), size(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) size[i] = std::abs(want[i]);
    for (int i = 0; i < F.p; ++i) {
      long double s = 0.0, a = 0.0;
      for (int j = 0; j < F.p; ++j) {
        const double d = F.D[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        s += static_cast<long double>(d) * x[row(j)];
        a += std::abs(d * x[row(j)]);
      }
      want[row(i)] = s, size[row(i)] = a;
    }
    for (int j = F.p - 1; j >= 0; --j)
      for (int i = j + 1; i < F.f; ++i) {
        want[row(j)] -= static_cast<long double>(entry(F, i, j)) * want[row(i)];
        size[row(j)] += std::abs(entry(F, i, j)) * size[row(i)];
      }
    // What an earlier solve left in the scratch does not matter.
    std::vector<double> w(static_cast<std::size_t>(F.f) + solve_kernels::kPad, std::nan(""));
    const std::vector<double> before = x;
    solve_kernels::backward(F.L.get(), F.p, F.f, F.rows.get(), F.dinv.data(), x.data(), w.data(), solve_kernels::InPlace{x.data()});
    const std::set<Int> pivots(F.rows.get(), F.rows.get() + F.p);
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (pivots.count(static_cast<Int>(i)) == 0)
        ASSERT_EQ(x[i], before[i]) << "a row that is no pivot of the front, p " << F.p << " f " << F.f;
      else
        ASSERT_LE(std::abs(static_cast<double>(x[i] - want[i])), 1e-15 * F.f * static_cast<double>(size[i])) << "p " << F.p << " f " << F.f;
    }
  });
}

#endif  // SMF_SOLVE_KERNELS
