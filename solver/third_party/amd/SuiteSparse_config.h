// smf's own replacement for SuiteSparse_config.h: the few things AMD takes from
// it, and smf_ names for AMD's functions, so that a program can also link
// SuiteSparse's libamd. amd.h includes this file first.
#ifndef SUITESPARSE_CONFIG_H
#define SUITESPARSE_CONFIG_H

#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define SUITESPARSE_VER_CODE(main, sub) ((main) * 1000 + (sub))
#define SUITESPARSE__VERCODE(main, sub, patch) (((main) * 1000ULL + (sub)) * 1000ULL + (patch))
#define SUITESPARSE__VERSION SUITESPARSE__VERCODE(7, 10, 1)

#define amd_order smf_amd_order
#define amd_defaults smf_amd_defaults
#define amd_valid smf_amd_valid
#define amd_1 smf_amd_1
#define amd_2 smf_amd_2
#define amd_aat smf_amd_aat
#define amd_postorder smf_amd_postorder
#define amd_post_tree smf_amd_post_tree
#define amd_preprocess smf_amd_preprocess

// As SuiteSparse's: at least one item of at least one byte, NULL on overflow.
static inline void *SuiteSparse_malloc(size_t nitems, size_t size_of_item)
{
    if (nitems < 1) nitems = 1;
    if (size_of_item < 1) size_of_item = 1;
    if (nitems > SIZE_MAX / size_of_item) return NULL;
    return malloc(nitems * size_of_item);
}

static inline void *SuiteSparse_free(void *p)
{
    free(p);
    return NULL;
}

#endif
