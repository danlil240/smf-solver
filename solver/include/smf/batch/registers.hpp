#pragma once
// The number type of generated block functions: a double or a bare register where there is one for W of them, a Vec<W>
// otherwise.
// Functions of thousands of statements, as tools/batch/casadi_blocks.py writes them, then consist of plain intrinsics,
// which compilers optimize better than operators of a class.

#include "smf/batch/vec.hpp"

#include <type_traits>

namespace smf::batch::registers {

template <int W> struct RegisterOf {
    using type = Vec<W>;
};
template <int W> using Register = typename RegisterOf<W>::type;

template <> struct RegisterOf<1> {
    using type = double;
};
SMF_BATCH_INLINE Vec<1> vec(double a) { return a; }
SMF_BATCH_INLINE double add(double a, double b) { return a + b; }
SMF_BATCH_INLINE double sub(double a, double b) { return a - b; }
SMF_BATCH_INLINE double mul(double a, double b) { return a * b; }
SMF_BATCH_INLINE double div(double a, double b) { return a / b; }
SMF_BATCH_INLINE double neg(double a) { return -a; }
SMF_BATCH_INLINE void store(double *p, double a) { *p = a; }

#if defined(SMF_BATCH_SSE2)
#define SMF_BATCH_REGISTER(W, R, MM)                               \
    template <> struct RegisterOf<W> {                             \
        using type = R;                                            \
    };                                                             \
    SMF_BATCH_INLINE Vec<W> vec(R a) { return a; }                 \
    SMF_BATCH_INLINE R add(R a, R b) { return MM##_add_pd(a, b); } \
    SMF_BATCH_INLINE R sub(R a, R b) { return MM##_sub_pd(a, b); } \
    SMF_BATCH_INLINE R mul(R a, R b) { return MM##_mul_pd(a, b); } \
    SMF_BATCH_INLINE R div(R a, R b) { return MM##_div_pd(a, b); } \
    SMF_BATCH_INLINE R neg(R a) { return (-Vec<W>(a)).a; }         \
    SMF_BATCH_INLINE void store(double *p, R a) { MM##_store_pd(p, a); }
SMF_BATCH_REGISTER(2, __m128d, _mm)
#if defined(SMF_BATCH_AVX2)
SMF_BATCH_REGISTER(4, __m256d, _mm256)
#endif
#if defined(SMF_BATCH_AVX512)
SMF_BATCH_REGISTER(8, __m512d, _mm512)
#endif
#undef SMF_BATCH_REGISTER
#endif

template <int W> SMF_BATCH_INLINE Vec<W> vec(Vec<W> a) { return a; }
template <int W> SMF_BATCH_INLINE Vec<W> add(Vec<W> a, Vec<W> b) { return a + b; }
template <int W> SMF_BATCH_INLINE Vec<W> sub(Vec<W> a, Vec<W> b) { return a - b; }
template <int W> SMF_BATCH_INLINE Vec<W> mul(Vec<W> a, Vec<W> b) { return a * b; }
template <int W> SMF_BATCH_INLINE Vec<W> div(Vec<W> a, Vec<W> b) { return a / b; }
template <int W> SMF_BATCH_INLINE Vec<W> neg(Vec<W> a) { return -a; }
template <int W> SMF_BATCH_INLINE void store(double *p, Vec<W> a) { a.store(p); }

namespace detail {
template <class R, int W> SMF_BATCH_INLINE R bare(Vec<W> v) {
    if constexpr (std::is_same_v<R, Vec<W>>)
        return v;
    else
        return v.a;
}
} // namespace detail

template <int W> SMF_BATCH_INLINE Register<W> load(const double *p) {
    return detail::bare<Register<W>>(Vec<W>::load(p));
}
template <int W> SMF_BATCH_INLINE Register<W> set(double x) { return detail::bare<Register<W>>(Vec<W>(x)); }

template <class R> SMF_BATCH_INLINE R sqrt(R a) { return detail::bare<R>(sqrt(vec(a))); }
template <class R> SMF_BATCH_INLINE R abs(R a) { return detail::bare<R>(abs(vec(a))); }
template <class R> SMF_BATCH_INLINE R min(R a, R b) { return detail::bare<R>(min(vec(a), vec(b))); }
template <class R> SMF_BATCH_INLINE R max(R a, R b) { return detail::bare<R>(max(vec(a), vec(b))); }
/// -1, 0 or 1.
template <class R> SMF_BATCH_INLINE R sign(R a) {
    using T = decltype(vec(a));
    const T x = vec(a), zero = 0.0;
    return detail::bare<R>(select(zero < x, T(1.0), select(x < zero, T(-1.0), zero)));
}

// Comparisons and logic, true = 1 and false = 0, as CasADi writes the derivatives of min, max and abs. As in C++, an
// operand that is not a number makes ne true and the others false.
template <class R> SMF_BATCH_INLINE R lt(R a, R b) {
    using T = decltype(vec(a));
    return detail::bare<R>(select(vec(a) < vec(b), T(1.0), T(0.0)));
}
template <class R> SMF_BATCH_INLINE R le(R a, R b) {
    using T = decltype(vec(a));
    const T x = vec(a), y = vec(b);
    return detail::bare<R>(select((x < y) | (x == y), T(1.0), T(0.0)));
}
template <class R> SMF_BATCH_INLINE R eq(R a, R b) {
    using T = decltype(vec(a));
    return detail::bare<R>(select(vec(a) == vec(b), T(1.0), T(0.0)));
}
template <class R> SMF_BATCH_INLINE R ne(R a, R b) {
    using T = decltype(vec(a));
    return detail::bare<R>(select(vec(a) == vec(b), T(0.0), T(1.0)));
}
template <class R> SMF_BATCH_INLINE R logic_not(R a) { return eq(a, detail::bare<R>(decltype(vec(a))(0.0))); }
template <class R> SMF_BATCH_INLINE R logic_and(R a, R b) { return logic_not(max(logic_not(a), logic_not(b))); }
template <class R> SMF_BATCH_INLINE R logic_or(R a, R b) { return logic_not(mul(logic_not(a), logic_not(b))); }
/// a ? b : 0
template <class R> SMF_BATCH_INLINE R if_else_zero(R a, R b) {
    using T = decltype(vec(a));
    const T c = vec(a), zero = 0.0;
    return detail::bare<R>(select((c < zero) | (zero < c), vec(b), zero));
}

// Calls, so that they do not make the generated functions larger.
template <class R> SMF_BATCH_NOINLINE void SMF_BATCH_REGCALL sincos(R a, R &s, R &c) {
    decltype(vec(a)) vs, vc;
    sincos(vec(a), vs, vc);
    s = detail::bare<R>(vs);
    c = detail::bare<R>(vc);
}
#define SMF_BATCH_CALL(fn) \
    template <class R> SMF_BATCH_NOINLINE R SMF_BATCH_REGCALL fn(R a) { return detail::bare<R>(fn(vec(a))); }
SMF_BATCH_CALL(sin)
SMF_BATCH_CALL(cos)
SMF_BATCH_CALL(tan)
SMF_BATCH_CALL(asin)
SMF_BATCH_CALL(acos)
SMF_BATCH_CALL(atan)
SMF_BATCH_CALL(sinh)
SMF_BATCH_CALL(cosh)
SMF_BATCH_CALL(tanh)
SMF_BATCH_CALL(asinh)
SMF_BATCH_CALL(acosh)
SMF_BATCH_CALL(atanh)
SMF_BATCH_CALL(exp)
SMF_BATCH_CALL(expm1)
SMF_BATCH_CALL(log)
SMF_BATCH_CALL(log1p)
#undef SMF_BATCH_CALL
#define SMF_BATCH_CALL(fn)                                                   \
    template <class R> SMF_BATCH_NOINLINE R SMF_BATCH_REGCALL fn(R a, R b) { \
        return detail::bare<R>(fn(vec(a), vec(b)));                          \
    }
SMF_BATCH_CALL(atan2)
SMF_BATCH_CALL(pow)
SMF_BATCH_CALL(hypot)
#undef SMF_BATCH_CALL

} // namespace smf::batch::registers
