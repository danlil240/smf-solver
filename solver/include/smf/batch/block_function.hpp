#pragma once
// Blocks from C++ templates. Write the functions once,
//
//   struct Circle {                                   // x^2 + y^2 in row 0, x + y in the objective
//       static constexpr int num_vars = 2, num_params = 1, num_rows = 1;
//       template <class T, class P> static void eval(const T *x, const P *p, T &objective, T *row) {
//           objective = x[0] + p[0] * x[1];
//           row[0] = x[0] * x[0] + x[1] * x[1];
//       }
//   };
//   BlockType t = block_type<Circle>();
//
// and block_type() finds the sparsity and differentiates them twice, in all lanes at once (forward mode, dense in the
// block's variables). T and P support + - * /, sqrt, exp, log, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh,
// tanh, pow with a constant exponent, and mixing with double; the code must not branch on their values. The objective
// and the rows are zero unless eval sets them. The cost grows with the square of num_vars: good for blocks of up to
// about ten variables; larger ones are several times faster as generated code (tools/batch/casadi_blocks.py).
//
// GCC and Clang fuse multiplications and additions on their own where the target has FMA. Compile the functions with
// -ffp-contract=off if the results should be the same bit for bit for every number of lanes.

#include "smf/batch/batch_solver.hpp"
#include "smf/batch/vec.hpp"

#include <array>
#include <cstdint>

namespace smf::batch {

/// A value with its first and second derivatives by N variables.
template <class T, int N> struct Dual2 {
    static constexpr int kPairs = N * (N + 1) / 2;
    T v;
    T g[N];      ///< gradient
    T h[kPairs]; ///< lower triangle of the Hessian by rows

    Dual2() = default;
    SMF_BATCH_INLINE Dual2(T x) : v(x) { clear(); }
    SMF_BATCH_INLINE Dual2(double x) : v(x) { clear(); }
    SMF_BATCH_INLINE void clear() {
        for (T &x : g) x = T(0.0);
        for (T &x : h) x = T(0.0);
    }

    /// f(a) with f' and f'' at a.v.
    static Dual2 chain(const Dual2 &a, T f, T d1, T d2) {
        Dual2 r;
        r.v = f;
        for (int i = 0, k = 0; i < N; ++i) {
            const T t = d2 * a.g[i];
            for (int j = 0; j <= i; ++j, ++k) r.h[k] = fma(t, a.g[j], d1 * a.h[k]);
            r.g[i] = d1 * a.g[i];
        }
        return r;
    }
    friend Dual2 operator+(const Dual2 &a, const Dual2 &b) {
        return sum(a, b, [](T x, T y) { return x + y; });
    }
    friend Dual2 operator-(const Dual2 &a, const Dual2 &b) {
        return sum(a, b, [](T x, T y) { return x - y; });
    }
    friend Dual2 operator*(const Dual2 &a, const Dual2 &b) {
        Dual2 r;
        r.v = a.v * b.v;
        for (int i = 0, k = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j, ++k)
                r.h[k] = fma(a.g[i], b.g[j], fma(a.g[j], b.g[i], fma(a.v, b.h[k], b.v * a.h[k])));
            r.g[i] = fma(a.v, b.g[i], b.v * a.g[i]);
        }
        return r;
    }
    friend Dual2 operator/(const Dual2 &a, const Dual2 &b) {
        const T i = T(1.0) / b.v;
        return a * chain(b, i, -i * i, T(2.0) * i * i * i);
    }
    friend Dual2 operator-(const Dual2 &a) { return a * T(-1.0); }
    friend Dual2 operator+(const Dual2 &a, T b) {
        Dual2 r = a;
        r.v = a.v + b;
        return r;
    }
    friend Dual2 operator+(T b, const Dual2 &a) { return a + b; }
    friend Dual2 operator-(const Dual2 &a, T b) { return a + (-b); }
    friend Dual2 operator-(T b, const Dual2 &a) { return -a + b; }
    friend Dual2 operator*(const Dual2 &a, T b) {
        Dual2 r;
        r.v = a.v * b;
        for (int i = 0; i < N; ++i) r.g[i] = a.g[i] * b;
        for (int k = 0; k < kPairs; ++k) r.h[k] = a.h[k] * b;
        return r;
    }
    friend Dual2 operator*(T b, const Dual2 &a) { return a * b; }
    friend Dual2 operator/(const Dual2 &a, T b) { return a * (T(1.0) / b); }
    friend Dual2 operator/(T b, const Dual2 &a) { return b * chain_inverse(a); }
    friend Dual2 operator+(const Dual2 &a, double b) { return a + T(b); }
    friend Dual2 operator+(double b, const Dual2 &a) { return a + T(b); }
    friend Dual2 operator-(const Dual2 &a, double b) { return a + T(-b); }
    friend Dual2 operator-(double b, const Dual2 &a) { return T(b) - a; }
    friend Dual2 operator*(const Dual2 &a, double b) { return a * T(b); }
    friend Dual2 operator*(double b, const Dual2 &a) { return a * T(b); }
    friend Dual2 operator/(const Dual2 &a, double b) { return a * T(1.0 / b); }
    friend Dual2 operator/(double b, const Dual2 &a) { return T(b) / a; }
    template <class B> Dual2 &operator+=(const B &b) { return *this = *this + b; }
    template <class B> Dual2 &operator-=(const B &b) { return *this = *this - b; }
    template <class B> Dual2 &operator*=(const B &b) { return *this = *this * b; }
    template <class B> Dual2 &operator/=(const B &b) { return *this = *this / b; }

    friend Dual2 sqrt(const Dual2 &a) {
        const T s = sqrt(a.v), d = T(0.5) / s;
        return chain(a, s, d, T(-0.5) * d / a.v);
    }
    friend Dual2 sin(const Dual2 &a) {
        T s, c;
        sincos(a.v, s, c);
        return chain(a, s, c, -s);
    }
    friend Dual2 cos(const Dual2 &a) {
        T s, c;
        sincos(a.v, s, c);
        return chain(a, c, -s, -c);
    }
    friend Dual2 tan(const Dual2 &a) {
        const T t = tan(a.v), d = fma(t, t, T(1.0));
        return chain(a, t, d, T(2.0) * t * d);
    }
    friend Dual2 asin(const Dual2 &a) {
        const T q = T(1.0) / fnma(a.v, a.v, T(1.0)), d = sqrt(q);
        return chain(a, asin(a.v), d, a.v * d * q);
    }
    friend Dual2 acos(const Dual2 &a) {
        const T q = T(1.0) / fnma(a.v, a.v, T(1.0)), d = -sqrt(q);
        return chain(a, acos(a.v), d, a.v * d * q);
    }
    friend Dual2 atan(const Dual2 &a) {
        const T d = T(1.0) / fma(a.v, a.v, T(1.0));
        return chain(a, atan(a.v), d, T(-2.0) * a.v * d * d);
    }
    friend Dual2 atan2(const Dual2 &y, const Dual2 &x) {
        // The derivatives are those of atan(y / x), written without dividing by x.
        const T q = T(1.0) / fma(x.v, x.v, y.v * y.v), fy = x.v * q, fx = -y.v * q;
        const T fxy = (y.v * y.v - x.v * x.v) * q * q, fyy = T(-2.0) * x.v * y.v * q * q;
        Dual2 r;
        r.v = atan2(y.v, x.v);
        for (int i = 0, k = 0; i < N; ++i) {
            const T a = fma(fyy, y.g[i], fxy * x.g[i]), b = fnma(fyy, x.g[i], fxy * y.g[i]);
            for (int j = 0; j <= i; ++j, ++k) r.h[k] = fma(a, y.g[j], fma(b, x.g[j], fma(fy, y.h[k], fx * x.h[k])));
            r.g[i] = fma(fy, y.g[i], fx * x.g[i]);
        }
        return r;
    }
    friend Dual2 exp(const Dual2 &a) {
        const T e = exp(a.v);
        return chain(a, e, e, e);
    }
    friend Dual2 log(const Dual2 &a) {
        const T i = T(1.0) / a.v;
        return chain(a, log(a.v), i, -i * i);
    }
    friend Dual2 sinh(const Dual2 &a) {
        const T s = sinh(a.v);
        return chain(a, s, cosh(a.v), s);
    }
    friend Dual2 cosh(const Dual2 &a) {
        const T c = cosh(a.v);
        return chain(a, c, sinh(a.v), c);
    }
    friend Dual2 tanh(const Dual2 &a) {
        const T t = tanh(a.v), d = fnma(t, t, T(1.0));
        return chain(a, t, d, T(-2.0) * t * d);
    }
    friend Dual2 pow(const Dual2 &a, double e) {
        // At zero the general rule multiplies zero by an infinite power.
        if (e == 0.0) return Dual2(T(1.0));
        if (e == 1.0) return a;
        return chain(a, pow(a.v, e), T(e) * pow(a.v, e - 1.0), T(e * (e - 1.0)) * pow(a.v, e - 2.0));
    }

private:
    template <class F> static SMF_BATCH_INLINE Dual2 sum(const Dual2 &a, const Dual2 &b, F f) {
        Dual2 r;
        r.v = f(a.v, b.v);
        for (int i = 0; i < N; ++i) r.g[i] = f(a.g[i], b.g[i]);
        for (int k = 0; k < kPairs; ++k) r.h[k] = f(a.h[k], b.h[k]);
        return r;
    }
    static Dual2 chain_inverse(const Dual2 &a) {
        const T i = T(1.0) / a.v;
        return chain(a, i, -i * i, T(2.0) * i * i * i);
    }
};

/// Which of up to 64 variables a value depends on, and which pairs of them nonlinearly.
struct Dependence {
    std::uint64_t vars = 0;
    std::array<std::uint64_t, 64> pairs{};

    Dependence() = default;
    Dependence(double) {}
    Dependence(Vec<1>) {}
    static Dependence both(const Dependence &a, const Dependence &b) {
        Dependence r;
        r.vars = a.vars | b.vars;
        for (std::size_t i = 0; i < 64; ++i) r.pairs[i] = a.pairs[i] | b.pairs[i];
        return r;
    }
    void couple(std::uint64_t a, std::uint64_t b) {
        for (std::size_t i = 0; i < 64; ++i) {
            if (a >> i & 1) pairs[i] |= b;
            if (b >> i & 1) pairs[i] |= a;
        }
    }
    static Dependence nonlinear(const Dependence &a) {
        Dependence r = a;
        r.couple(a.vars, a.vars);
        return r;
    }

    friend Dependence operator+(const Dependence &a, const Dependence &b) { return both(a, b); }
    friend Dependence operator-(const Dependence &a, const Dependence &b) { return both(a, b); }
    friend Dependence operator-(const Dependence &a) { return a; }
    friend Dependence operator*(const Dependence &a, const Dependence &b) {
        Dependence r = both(a, b);
        r.couple(a.vars, b.vars);
        return r;
    }
    friend Dependence operator/(const Dependence &a, const Dependence &b) {
        Dependence r = both(a, b);
        r.couple(a.vars, b.vars);
        r.couple(b.vars, b.vars);
        return r;
    }
    template <class B> Dependence &operator+=(const B &b) { return *this = *this + b; }
    template <class B> Dependence &operator-=(const B &b) { return *this = *this - b; }
    template <class B> Dependence &operator*=(const B &b) { return *this = *this * b; }
    template <class B> Dependence &operator/=(const B &b) { return *this = *this / b; }
    friend Dependence sqrt(const Dependence &a) { return nonlinear(a); }
    friend Dependence sin(const Dependence &a) { return nonlinear(a); }
    friend Dependence cos(const Dependence &a) { return nonlinear(a); }
    friend Dependence tan(const Dependence &a) { return nonlinear(a); }
    friend Dependence asin(const Dependence &a) { return nonlinear(a); }
    friend Dependence acos(const Dependence &a) { return nonlinear(a); }
    friend Dependence atan(const Dependence &a) { return nonlinear(a); }
    friend Dependence atan2(const Dependence &a, const Dependence &b) { return nonlinear(both(a, b)); }
    friend Dependence exp(const Dependence &a) { return nonlinear(a); }
    friend Dependence log(const Dependence &a) { return nonlinear(a); }
    friend Dependence sinh(const Dependence &a) { return nonlinear(a); }
    friend Dependence cosh(const Dependence &a) { return nonlinear(a); }
    friend Dependence tanh(const Dependence &a) { return nonlinear(a); }
    friend Dependence pow(const Dependence &a, double) { return nonlinear(a); }
};

namespace detail {

template <class F> struct BlockPattern {
    std::vector<int> jac_row, jac_col, hess_row, hess_col;
    BlockPattern() {
        static_assert(F::num_vars >= 1 && F::num_vars <= 64, "a templated block has 1 to 64 variables");
        Dependence x[F::num_vars], f, g[F::num_rows > 0 ? F::num_rows : 1];
        Vec<1> p[F::num_params > 0 ? F::num_params : 1];
        for (Vec<1> &v : p) v = 1.0;
        for (int i = 0; i < F::num_vars; ++i) x[i].vars = std::uint64_t{1} << i;
        F::eval(static_cast<const Dependence *>(x), static_cast<const Vec<1> *>(p), f, g);
        Dependence h = f;
        for (int r = 0; r < F::num_rows; ++r) {
            h = Dependence::both(h, g[r]);
            for (int c = 0; c < F::num_vars; ++c)
                if (g[r].vars >> c & 1) {
                    jac_row.push_back(r);
                    jac_col.push_back(c);
                }
        }
        for (int r = 0; r < F::num_vars; ++r)
            for (int c = 0; c <= r; ++c)
                if (h.pairs[static_cast<std::size_t>(r)] >> c & 1) {
                    hess_row.push_back(r);
                    hess_col.push_back(c);
                }
    }
    static const BlockPattern &get() {
        static const BlockPattern p;
        return p;
    }
};

template <class F, int W> void block_values(const double *const *arg, double *const *res) {
    using T = Vec<W>;
    T x[F::num_vars], p[F::num_params > 0 ? F::num_params : 1], f = 0.0, g[F::num_rows > 0 ? F::num_rows : 1];
    for (T &v : g) v = 0.0;
    for (int i = 0; i < F::num_vars; ++i) x[i] = T::load(arg[0] + i * W);
    for (int i = 0; i < F::num_params; ++i) p[i] = T::load(arg[1] + i * W);
    F::eval(static_cast<const T *>(x), static_cast<const T *>(p), f, g);
    f.store(res[0]);
    for (int i = 0; i < F::num_rows; ++i) g[i].store(res[1] + i * W);
}

template <class F, int W> void block_derivatives(const double *const *arg, double *const *res) {
    using T = Vec<W>;
    using D = Dual2<T, F::num_vars>;
    const BlockPattern<F> &pat = BlockPattern<F>::get();
    D x[F::num_vars], f(0.0), g[F::num_rows > 0 ? F::num_rows : 1];
    T p[F::num_params > 0 ? F::num_params : 1];
    for (D &v : g) v = D(0.0);
    for (int i = 0; i < F::num_vars; ++i) {
        x[i] = D(T::load(arg[0] + i * W));
        x[i].g[i] = T(1.0);
    }
    for (int i = 0; i < F::num_params; ++i) p[i] = T::load(arg[1] + i * W);
    F::eval(static_cast<const D *>(x), static_cast<const T *>(p), f, g);
    for (int i = 0; i < F::num_vars; ++i) f.g[i].store(res[0] + i * W);
    for (std::size_t e = 0; e < pat.jac_row.size(); ++e) g[pat.jac_row[e]].g[pat.jac_col[e]].store(res[1] + e * W);
    const T s = T::load(arg[2]);
    for (std::size_t e = 0; e < pat.hess_row.size(); ++e) {
        const int k = pat.hess_row[e] * (pat.hess_row[e] + 1) / 2 + pat.hess_col[e];
        T v = s * f.h[k];
        for (int r = 0; r < F::num_rows; ++r) v = fma(T::load(arg[3] + r * W), g[r].h[k], v);
        v.store(res[2] + e * W);
    }
}

} // namespace detail

/// The block type of a functor like Circle above, with functions for up to W lanes. More than kNativeLanes are possible,
/// but take several registers per number.
template <class F, int W = kNativeLanes> BlockType block_type() {
    static_assert(W == 1 || W == 2 || W == 4 || W == 8);
    const detail::BlockPattern<F> &p = detail::BlockPattern<F>::get();
    BlockType t;
    t.num_vars = F::num_vars;
    t.num_params = F::num_params;
    t.num_rows = F::num_rows;
    t.jac_row = p.jac_row;
    t.jac_col = p.jac_col;
    t.hess_row = p.hess_row;
    t.hess_col = p.hess_col;
    t.functions[0] = {&detail::block_values<F, 1>, &detail::block_derivatives<F, 1>};
    if constexpr (W >= 2) t.functions[1] = {&detail::block_values<F, 2>, &detail::block_derivatives<F, 2>};
    if constexpr (W >= 4) t.functions[2] = {&detail::block_values<F, 4>, &detail::block_derivatives<F, 4>};
    if constexpr (W >= 8) t.functions[3] = {&detail::block_values<F, 8>, &detail::block_derivatives<F, 8>};
    return t;
}

} // namespace smf::batch
