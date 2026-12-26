/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "slp.h"
#include "../jit.h"

/* Features this file was compiled for are on the machine running it. */
static uint64_t
_target_compiled(void)
{
    uint64_t f = 0;

#if defined(__x86_64__) || defined(_M_X64)
# ifdef __POPCNT__
    f |= SLP_X86_POPCNT;
# endif
# ifdef __LZCNT__
    f |= SLP_X86_LZCNT;
# endif
# ifdef __BMI__
    f |= SLP_X86_BMI1;
# endif
# ifdef __BMI2__
    f |= SLP_X86_BMI2;
# endif
# ifdef __ADX__
    f |= SLP_X86_ADX;
# endif
# ifdef __AVX__
    f |= SLP_X86_AVX;
# endif
# ifdef __AVX2__
    f |= SLP_X86_AVX2;
# endif
# ifdef __FMA__
    f |= SLP_X86_FMA;
# endif
# ifdef __AVX512F__
    f |= SLP_X86_AVX512F;
# endif
# ifdef __AVX512DQ__
    f |= SLP_X86_AVX512DQ;
# endif
# ifdef __AVX512BW__
    f |= SLP_X86_AVX512BW;
# endif
# ifdef __AVX512VL__
    f |= SLP_X86_AVX512VL;
# endif
# ifdef __AVX512IFMA__
    f |= SLP_X86_AVX512IFMA;
# endif
#elif defined(__aarch64__) || defined(_M_ARM64)
# ifdef __ARM_FEATURE_ATOMICS
    f |= SLP_ARM64_LSE;
# endif
# if defined(__ARM_FEATURE_SVE) && !defined(__APPLE__)
    f |= SLP_ARM64_SVE;
# endif
# ifdef __ARM_FEATURE_SVE2
    f |= SLP_ARM64_SVE2;
# endif
#endif

    return f;
}

TEST_FUNCTION_START(slp_target, state)
{
    slp_target_t t, u;
    uint64_t f;

    slp_target_host(t);
    slp_target_host(u);
    f = t->features;

    if (t->arch != u->arch || t->features != u->features || t->model != u->model
            || t->vector_bits != u->vector_bits)
        TEST_FUNCTION_FAIL("detection differs between calls\n");

    /* the caches, if known: the third not smaller than the second, or not there */
    {
        double x[2], y[2];
        int known = _slp_host_caches(x);

        if (known != _slp_host_caches(y) || x[0] != y[0] || x[1] != y[1])
            TEST_FUNCTION_FAIL("caches differ between calls\n");
        if (known ? (x[0] < 65536 || x[0] > 1e9 || x[1] > 1e11 || (x[1] != 0 && x[1] < x[0]))
                  : (x[0] != 0 || x[1] != 0))
            TEST_FUNCTION_FAIL("caches of %f and %f bytes\n", x[0], x[1]);
#if defined(__APPLE__) && defined(__aarch64__)
        if (!known)
            TEST_FUNCTION_FAIL("caches not known on Apple\n");
#endif
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (t->arch != SLP_ARCH_X86_64)
        TEST_FUNCTION_FAIL("arch %d on x86-64\n", (int) t->arch);
    if (f >> 13)
        TEST_FUNCTION_FAIL("unknown feature bits\n");

    /* each feature implies those it extends */
    if (((f & SLP_X86_AVX2) && !(f & SLP_X86_AVX))
            || ((f & SLP_X86_FMA) && !(f & SLP_X86_AVX))
            || ((f & SLP_X86_AVX512F) && !(f & SLP_X86_AVX2))
            || ((f & (SLP_X86_AVX512DQ | SLP_X86_AVX512BW | SLP_X86_AVX512VL
                      | SLP_X86_AVX512IFMA)) && !(f & SLP_X86_AVX512F)))
        TEST_FUNCTION_FAIL("features inconsistent\n");
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (t->arch != SLP_ARCH_ARM64)
        TEST_FUNCTION_FAIL("arch %d on arm64\n", (int) t->arch);
    if (f >> 4)
        TEST_FUNCTION_FAIL("unknown feature bits\n");

    if (((f & SLP_ARM64_SVE2) && !(f & SLP_ARM64_SVE))
            || (!(f & SLP_ARM64_SVE) != (t->vector_bits == 0))
            || t->vector_bits % 128 != 0 || t->vector_bits > 2048)
        TEST_FUNCTION_FAIL("features inconsistent (%d-bit vectors)\n", t->vector_bits);

# ifdef __APPLE__
    /* every Apple core has the atomics of armv8.1 */
    if (!(f & SLP_ARM64_LSE))
        TEST_FUNCTION_FAIL("no lse on an Apple core\n");
# endif
#else
    if (t->arch != SLP_ARCH_UNKNOWN || f != 0)
        TEST_FUNCTION_FAIL("arch %d on an unsupported host\n", (int) t->arch);
#endif

    if ((_target_compiled() & ~f) != 0)
    {
        slp_target_print(t);
        TEST_FUNCTION_FAIL("\ncompiled for features not detected: %wx\n",
                (ulong) (_target_compiled() & ~f));
    }

    if (t->model != SLP_MODEL_GENERIC && !((t->model == SLP_MODEL_ZEN4 || t->model == SLP_MODEL_GOLDEN_COVE
                    || t->model == SLP_MODEL_INTEL) && t->arch == SLP_ARCH_X86_64))
        TEST_FUNCTION_FAIL("model %d\n", (int) t->model);

    TEST_FUNCTION_END(state);
}
