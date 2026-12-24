/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include "slp.h"
#include "jit.h"

#if defined(__x86_64__) || defined(_M_X64)
# define SLP_HOST_X86_64 1
# if defined(_MSC_VER)
#  include <intrin.h>
# else
#  include <cpuid.h>
# endif
#elif defined(__aarch64__) || defined(_M_ARM64)
# define SLP_HOST_ARM64 1
# if defined(__APPLE__)
#  include <sys/sysctl.h>
# elif defined(__linux__)
#  include <sys/auxv.h>
#  include <sys/prctl.h>
# endif
#endif

/* x86-64 ********************************************************************/

#ifdef SLP_HOST_X86_64

/* r = eax, ebx, ecx, edx of cpuid leaf and subleaf; zero if the leaf is not
 * there. */
static void
_cpuid(uint32_t r[4], uint32_t leaf, uint32_t sub)
{
#if defined(_MSC_VER)
    int x[4], max;

    __cpuid(x, leaf & 0x80000000);
    max = x[0];
    if ((uint32_t) max < leaf)
    {
        r[0] = r[1] = r[2] = r[3] = 0;
        return;
    }
    __cpuidex(x, leaf, sub);
    r[0] = x[0]; r[1] = x[1]; r[2] = x[2]; r[3] = x[3];
#else
    unsigned int a, b, c, d;

    if (__get_cpuid_max(leaf & 0x80000000, NULL) < leaf)
    {
        r[0] = r[1] = r[2] = r[3] = 0;
        return;
    }
    __cpuid_count(leaf, sub, a, b, c, d);
    r[0] = a; r[1] = b; r[2] = c; r[3] = d;
#endif
}

/* The register state the OS saves (XCR0); only valid with OSXSAVE. */
static uint64_t
_xcr0(void)
{
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t lo, hi;

    __asm__ volatile ("xgetbv" : "=a" (lo), "=d" (hi) : "c" (0));
    return ((uint64_t) hi << 32) | lo;
#endif
}

static uint64_t
_features(void)
{
    uint32_t r1[4], r7[4], rx[4];
    uint64_t f = 0, xcr0 = 0;
    int ymm, zmm;

    _cpuid(r1, 1, 0);
    _cpuid(r7, 7, 0);
    _cpuid(rx, 0x80000001, 0);

#define HAS(r, i, bit) (((r)[i] >> (bit)) & 1)

    if (HAS(r1, 2, 23)) f |= SLP_X86_POPCNT;
    if (HAS(rx, 2, 5))  f |= SLP_X86_LZCNT;
    if (HAS(r7, 1, 3))  f |= SLP_X86_BMI1;
    if (HAS(r7, 1, 8))  f |= SLP_X86_BMI2;
    if (HAS(r7, 1, 19)) f |= SLP_X86_ADX;

    /* vector registers need saving by the OS: ymm needs the SSE and AVX
       state, zmm also the opmask and upper zmm states */
    if (HAS(r1, 2, 27))
        xcr0 = _xcr0();
    ymm = (xcr0 & 0x06) == 0x06;
    zmm = ymm && (xcr0 & 0xe0) == 0xe0;

    if (ymm && HAS(r1, 2, 28))
    {
        f |= SLP_X86_AVX;
        if (HAS(r7, 1, 5))  f |= SLP_X86_AVX2;
        if (HAS(r1, 2, 12)) f |= SLP_X86_FMA;
    }

    if (zmm && (f & SLP_X86_AVX2) && HAS(r7, 1, 16))
    {
        f |= SLP_X86_AVX512F;
        if (HAS(r7, 1, 17)) f |= SLP_X86_AVX512DQ;
        if (HAS(r7, 1, 30)) f |= SLP_X86_AVX512BW;
        if (HAS(r7, 1, 31)) f |= SLP_X86_AVX512VL;
        if (HAS(r7, 1, 21)) f |= SLP_X86_AVX512IFMA;
    }

#undef HAS

    return f;
}

#endif

/* arm64 *********************************************************************/

#ifdef SLP_HOST_ARM64

#if defined(__APPLE__)

static int
_sysctl_flag(const char * name)
{
    int x = 0;
    size_t len = sizeof(x);

    return sysctlbyname(name, &x, &len, NULL, 0) == 0 && x != 0;
}

#endif

static uint64_t
_features(int * vector_bits)
{
    uint64_t f = 0;

    *vector_bits = 0;

#if defined(__APPLE__)
    if (_sysctl_flag("hw.optional.arm.FEAT_LSE"))  f |= SLP_ARM64_LSE;
    if (_sysctl_flag("hw.optional.arm.FEAT_CSSC")) f |= SLP_ARM64_CSSC;
    /* (SVE outside streaming mode is not available on Apple cores) */
#elif defined(__linux__)
    {
        unsigned long h1 = getauxval(AT_HWCAP), h2 = getauxval(AT_HWCAP2);

        /* the HWCAP bits, from the kernel's uapi/asm/hwcap.h */
        if ((h1 >> 8) & 1) f |= SLP_ARM64_LSE;
        if ((h1 >> 22) & 1)
        {
            int vl = prctl(51 /* PR_SVE_GET_VL */);

            if (vl > 0)
            {
                f |= SLP_ARM64_SVE;
                *vector_bits = 8 * (vl & 0xffff);
                if ((h2 >> 1) & 1) f |= SLP_ARM64_SVE2;
            }
        }
        if (sizeof(unsigned long) == 8 && ((h2 >> 34) & 1)) f |= SLP_ARM64_CSSC;
    }
#endif

    return f;
}

#endif

#ifdef SLP_HOST_X86_64

/* The microarchitecture, for the ones the JIT tunes for. */
static slp_model_t
_model(void)
{
    uint32_t r0[4], r1[4], family, model;

    _cpuid(r0, 0, 0);
    _cpuid(r1, 1, 0);

    family = (r1[0] >> 8) & 15;
    model = (r1[0] >> 4) & 15;
    if (family == 6 || family == 15)
        model |= ((r1[0] >> 16) & 15) << 4;
    if (family == 15)
        family += (r1[0] >> 20) & 255;

    /* "AuthenticAMD", in ebx, edx, ecx: family 19h is Zen 3 and Zen 4, by
       model */
    if (r0[1] == 0x68747541 && r0[3] == 0x69746e65 && r0[2] == 0x444d4163
            && family == 0x19 && ((model >= 0x10 && model <= 0x1f) || (model >= 0x60 && model <= 0x7f)
                                  || (model >= 0xa0 && model <= 0xaf)))
        return SLP_MODEL_ZEN4;

    /* "GenuineIntel": Sapphire Rapids and Emerald Rapids (not those with slow
       cores besides, which look the same on both) */
    if (r0[1] == 0x756e6547 && r0[3] == 0x49656e69 && r0[2] == 0x6c65746e
            && family == 6 && (model == 0x8f || model == 0xcf))
        return SLP_MODEL_GOLDEN_COVE;

    return SLP_MODEL_GENERIC;
}

#endif

/* Host **********************************************************************/

int
_slp_cpu_id(char s[SLP_CPU_ID])
{
#if defined(SLP_HOST_X86_64)
    uint32_t r0[4], r1[4];
    int k;

    /* the vendor, and the family, model and stepping as cpuid has them */
    _cpuid(r0, 0, 0);
    _cpuid(r1, 1, 0);
    for (k = 0; k < 12; k++)
    {
        char x = (char) (r0[(k < 4) ? 1 : (k < 8) ? 3 : 2] >> (8 * (k % 4)));

        s[k] = (x > ' ' && x < 127) ? x : '_';
    }
    flint_sprintf(s + 12, "-%wx", (ulong) r1[0]);
    return 1;
#elif defined(SLP_HOST_ARM64) && defined(__APPLE__)
    uint32_t x = 0;
    size_t len = sizeof(x);

    if (sysctlbyname("hw.cpufamily", &x, &len, NULL, 0) != 0 || x == 0)
        return 0;
    flint_sprintf(s, "Apple-%wx", (ulong) x);
    return 1;
#elif defined(SLP_HOST_ARM64) && defined(__linux__)
    FILE * fp = fopen("/sys/devices/system/cpu/cpu0/regs/identification/midr_el1", "r");
    unsigned long x = 0;
    int ok;

    if (fp == NULL)
        return 0;
    ok = (fscanf(fp, "%lx", &x) == 1 && x != 0);
    fclose(fp);
    if (ok)
        flint_sprintf(s, "arm64-%wx", (ulong) x);
    return ok;
#else
    s[0] = '\0';
    return 0;
#endif
}

/* (where nothing is known of the model, a wait is taken to be there: not to
   wait costs an instruction at most) */
unsigned
_slp_tune(slp_model_t model)
{
    switch (model)
    {
        case SLP_MODEL_ZEN4:
            return SLP_TUNE_ONES_WAIT | SLP_TUNE_ADCX_BY_MULX;
        case SLP_MODEL_GOLDEN_COVE:
            return SLP_TUNE_ONES_WAIT | SLP_TUNE_MASK_WAITS | SLP_TUNE_SHIFT_OF_ADD;
        default:
            return SLP_TUNE_ONES_WAIT | SLP_TUNE_MASK_WAITS | SLP_TUNE_SHIFT_OF_ADD;
    }
}

void
slp_target_host(slp_target_t t)
{
    t->model = SLP_MODEL_GENERIC;
    t->vector_bits = 0;

#ifdef SLP_HOST_X86_64
    t->arch = SLP_ARCH_X86_64;
    t->features = _features();
    t->model = _model();
#elif defined(SLP_HOST_ARM64)
    t->arch = SLP_ARCH_ARM64;
    t->features = _features(&t->vector_bits);
#else
    t->arch = SLP_ARCH_UNKNOWN;
    t->features = 0;
#endif
}

void
slp_target_print(const slp_target_t t)
{
    static const char * x86[] = { "popcnt", "lzcnt", "bmi1", "bmi2", "adx", "avx",
        "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512ifma" };
    static const char * arm64[] = { "lse", "cssc", "sve", "sve2" };
    const char ** names = NULL;
    slong k, nr = 0;

    switch (t->arch)
    {
        case SLP_ARCH_ARM64:
            flint_printf("arm64");
            names = arm64;
            nr = sizeof(arm64) / sizeof(arm64[0]);
            break;
        case SLP_ARCH_X86_64:
            flint_printf("x86-64");
            names = x86;
            nr = sizeof(x86) / sizeof(x86[0]);
            break;
        default:
            flint_printf("unknown");
    }

    for (k = 0; k < nr; k++)
        if ((t->features >> k) & 1)
            flint_printf(" %s", names[k]);

    if (t->vector_bits != 0)
        flint_printf(" (%d-bit vectors)", t->vector_bits);

    if (t->model == SLP_MODEL_ZEN4)
        flint_printf(", zen4");
    else if (t->model == SLP_MODEL_GOLDEN_COVE)
        flint_printf(", golden cove");
}
