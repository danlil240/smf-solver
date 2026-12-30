#pragma once

#include <gtest/gtest.h>

// Skips for builds without an optional library.

// What exists only with SuiteSparse AMD (its own orderings, the matching
// ordering and its trial, ScalarLdlt's analysis), and matrices whose
// expected delays or fill hold for AMD's order.
#if defined(SMF_HAS_AMD) && SMF_HAS_AMD
#define SMF_NEEDS_AMD() static_cast<void>(0)
#else
#define SMF_NEEDS_AMD() GTEST_SKIP() << "built without AMD"
#endif

#if defined(SMF_HAS_METIS) && SMF_HAS_METIS
#define SMF_NEEDS_METIS() static_cast<void>(0)
#else
#define SMF_NEEDS_METIS() GTEST_SKIP() << "built without METIS"
#endif

// parallel_nd_order() runs on the vendored METIS only.
#if defined(SMF_METIS_THREADSAFE) && SMF_METIS_THREADSAFE
#define SMF_NEEDS_THREADSAFE_METIS() static_cast<void>(0)
#else
#define SMF_NEEDS_THREADSAFE_METIS() GTEST_SKIP() << "built without the vendored METIS"
#endif
