/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* The code of the JIT against C compilers and hand-written assembly.
 *
 * (mul_1 carries its carry limb from one limb to the next; mul_1c chains
 * the carry flag across the limbs, as GMP does.)
 *
 * Each kernel is an slp program, run as compiled by slp_compile, as printed
 * as C (emit_c.h) and compiled by each C compiler, and as a reference
 * (GMP, or FLINT's hand-written assembly) where there is one.  All are
 * first checked against slp_run, then timed in cycles per limb (loops) or
 * per call (fixed sizes): after spinning a while (the system may have
 * moved this thread to a slow core while it waited for a compiler), a low
 * quartile of several runs of many calls, the versions taking turns; the calls
 * are independent but for what they store and load, so that this is their
 * throughput.  Each function is called with its own arguments alone (a
 * reference with n after them), all in registers: called with more, as
 * eight, the two beyond six would be pushed and popped around each call,
 * which for the kernels of a few limbs costs, and moves, more than the
 * differences between versions.  For the fixed sizes, the latency of the
 * JIT's code and the reference's too: each call made to wait for the one
 * before, its first input limb made to depend (with its value unchanged)
 * on the last word of its output, so that it includes forwarding that
 * word from the store to the load, a few cycles (for kernels without
 * these, the first scalar limb, on the word returned).  Cycles are calibrated, before and after each run, by
 * a chain of dependent adds of a register to itself (adds of an immediate
 * may be folded, as Intel's Golden Cove does, and seem faster than a
 * cycle).  Then the time to compile: the JIT's in microseconds, each C
 * compiler's (the whole process) in milliseconds.
 *
 * Kernels over floats (doubles or floats) take no float scalars and
 * return none, the harness passing words in general registers: they read
 * and write arrays, and report per element of their output.
 *
 * Kernels over Z/nZ are compiled for one n, a prime of the bits in their
 * name; their C is printed from the program lowered to limbs.
 *
 * The C compilers are taken from SLP_BENCH_CC, as "label=command;...",
 * by default "clang=clang;gcc=gcc"; they get -O3, the host's CPU and
 * -ffp-contract=off (slp's floats round each op).
 * The vectors of the JIT's code for batches are of SLP_BENCH_BITS bits, if set
 * (256, or 512 where the host has AVX-512), else of the default of the host.
 * With SLP_BENCH_AVX2 set, the JIT's code, of loops and batches, is for the host
 * as if it had no AVX-512 (the C compilers' and references are as ever).
 * With SLP_BENCH_COSTS set, it goes by the costs in that file, as p-cost save
 * writes it (only without SLP_BENCH_AVX2), else by the tables of the target.
 * References outside FLINT are loaded where given: blst's field
 * multiplications from the shared library at SLP_BENCH_BLST (see _blst).
 *
 * After these, kernels over Z/nZ with n of several limbs, and with functions
 * (see _bench_mm), and kernels done for batches of instances (see
 * _bench_batches).
 *
 *     p-bench            all kernels, and the batches
 *     p-bench NAME...    the kernels and batches named
 *     p-bench mm         the kernels over n of several limbs, and with functions
 *     p-bench batch      the batches
 *     p-bench lanes [NAME...]
 *                        batches, for each number of lanes: the estimate of
 *                        cost.c that slp_plan goes by, and the time
 *     p-bench check N    checks the C emitter: N random programs of each
 *                        preset, compiled by the first compiler, against
 *                        slp_run
 *
 * The kernels to add, by domain, with their bounds and what to compare
 * with, are listed in applications.md. */

/* mkdtemp (on macOS, such a macro would hide the QoS of threads) */
#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
# define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <unistd.h>
#if defined(__APPLE__)
# include <pthread.h>
# include <sys/qos.h>
#endif
#include "profiler.h"
#include "ulong_extras.h"
#include "mpn_extras.h"
#include "mpn_mod.h"
#include "nmod_vec.h"
#include "nmod_poly.h"
#include "nmod_mat.h"
#include "fq_nmod.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"
#include "emit_c.h"

#if defined(__aarch64__) || defined(_M_ARM64)
# define BENCH_CPU "-mcpu=native"
#else
# define BENCH_CPU "-march=native"
#endif

/* The returned words, as slp_c_ret, in registers on arm64 and x86-64. */
typedef struct { uint64_t r0, r1; } bench_ret;

/* A function to call, and the number k of words it takes: a kernel's
 * arguments, as words, and a reference's, n after them.  It is called as
 * one with k integer arguments returning two words, those of its own being
 * in the same registers on arm64 and x86-64 whatever its prototype, and a
 * return of its own ignored.  (Not C, but what both ABIs do.) */
typedef struct
{
    void * f;
    int k;
}
bench_fn;

typedef uint64_t w64;
typedef bench_ret (* fn0_t)(void);
typedef bench_ret (* fn1_t)(w64);
typedef bench_ret (* fn2_t)(w64, w64);
typedef bench_ret (* fn3_t)(w64, w64, w64);
typedef bench_ret (* fn4_t)(w64, w64, w64, w64);
typedef bench_ret (* fn5_t)(w64, w64, w64, w64, w64);
typedef bench_ret (* fn6_t)(w64, w64, w64, w64, w64, w64);
typedef bench_ret (* fn7_t)(w64, w64, w64, w64, w64, w64, w64);

/* The cases of a switch on F->k: BODY(g, (args)) with g the function as
 * one of F->k arguments, w the words. */
#define BENCH_ARITIES(F, w, BODY) \
    case 0: { fn0_t g = (fn0_t) (F)->f; BODY(g, ()); } break; \
    case 1: { fn1_t g = (fn1_t) (F)->f; BODY(g, (w[0])); } break; \
    case 2: { fn2_t g = (fn2_t) (F)->f; BODY(g, (w[0], w[1])); } break; \
    case 3: { fn3_t g = (fn3_t) (F)->f; BODY(g, (w[0], w[1], w[2])); } break; \
    case 4: { fn4_t g = (fn4_t) (F)->f; BODY(g, (w[0], w[1], w[2], w[3])); } break; \
    case 5: { fn5_t g = (fn5_t) (F)->f; BODY(g, (w[0], w[1], w[2], w[3], w[4])); } break; \
    case 6: { fn6_t g = (fn6_t) (F)->f; BODY(g, (w[0], w[1], w[2], w[3], w[4], w[5])); } break; \
    default: { fn7_t g = (fn7_t) (F)->f; BODY(g, (w[0], w[1], w[2], w[3], w[4], w[5], w[6])); } break;

/* x, with no change of value, as a value the CPU cannot know: x & z, with
 * z a zero it does not see (so that a word made to depend on x waits for
 * it, as and with an immediate zero, or x - x, might not). */
static uint64_t _bench_zero = 0;

static inline uint64_t
_opaque_zero(uint64_t x)
{
    uint64_t z = *(volatile uint64_t *) &_bench_zero;
#if defined(__x86_64__)
    __asm__ volatile("and %1, %0" : "+r" (x) : "r" (z) : "cc");
#elif defined(__aarch64__)
    __asm__ volatile("and %0, %0, %1" : "+r" (x) : "r" (z));
#else
    x &= z;
#endif
    return x;
}

static double
_now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9 * (double) t.tv_sec + (double) t.tv_nsec;
}

static void _warm_up(double ms);

/* Cycles per nanosecond, by a chain of 8 n dependent adds of a register to
 * itself (see above), or 0 if not known. */
static double
_ghz_now(uint64_t n)
{
#if defined(__aarch64__) || defined(__x86_64__)
    uint64_t x = 1, m = n;
    double t0 = _now();

#if defined(__aarch64__)
    __asm__ volatile(
        "1:\n"
        "add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n"
        "add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n"
        "subs %1, %1, #1\n"
        "b.ne 1b\n" : "+r" (x), "+r" (m) : : "cc");
#else
    __asm__ volatile(
        "1:\n"
        "add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n"
        "add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n"
        "sub $1, %1\n"
        "jnz 1b\n" : "+r" (x), "+r" (m) : : "cc");
#endif
    return 8 * (double) n / (_now() - t0);
#else
    (void) n;
    return 0;
#endif
}

/* The same, the best of some after warming up. */
static double
_ghz(void)
{
    double best = 0;
    int r;

    _warm_up(200);
    for (r = 0; r < 5; r++)
        best = FLINT_MAX(best, _ghz_now(10000000));
    return best;
}

/* Kernels *******************************************************************/

/* How the harness makes an argument. */
typedef enum
{
    /* (arrays of limbs: of -len limbs, if len < 0) */
    ARG_IN,         /* array of len limbs, random */
    ARG_OUT,        /* array of len limbs, written */
    ARG_INOUT,      /* array of len limbs, random, written */
    ARG_ZIN,        /* array of len Z64, random in [-1000, 1000] */
    ARG_N,          /* the size n, times len if not 0 */
    ARG_LIMB,       /* a random limb */
    ARG_Z64,        /* the Z64 value len (as a bound) */
    ARG_FIELD,      /* array of len elements of n limbs, each below the
                           kernel's modulus */
    ARG_RED,        /* array of len limbs, each below the kernel's modulus
                           (mod[0]) */
    ARG_RINOUT,     /* the same, written */
    ARG_SHOUP,      /* array of len pairs: w below the kernel's modulus p,
                           then floor(w 2^64 / p) */
    ARG_RLIMB,      /* a random limb below the kernel's modulus */
    ARG_MULT,       /* array of len limbs, a random multiple of the
                           kernel's modulus as a number */
    ARG_MOD,        /* the word mod[len] of the kernel */
    ARG_FIN,        /* array of len floats of the kernel's, random in [-1, 1) */
    ARG_FOUT        /* array of len floats (or one, if len is 0), written */
}
arg_kind;

typedef struct
{
    arg_kind kind;
    int len;        /* in units of n (arrays), or the value (ARG_Z64) */
}
arg_spec;

typedef struct
{
    const char * name;
    void (* build)(slp_t p, gr_ctx_t ctx, slong n);
    int fixed;              /* a size of its own: report per call */
    int nr_args;
    arg_spec args[6];
    int nr_ret;             /* words returned */
    const char * ref_name;
    void * (* ref)(slong n);    /* the reference for size n, or NULL */
    int ref_ret;            /* of its words, those to compare */
    const slong * sizes;    /* the sizes, ending in 0; NULL for 2, 4 and 8
                               (fixed kernels) or 16 and 256 (loops) */
    int flt;                /* MAIN values: limbs (0), doubles (64) or floats (32) */
    uint32_t fp;            /* SLP_FP_* allowed (and the C compilers' like
                               options): then results are compared to slp_run
                               to within a tolerance, not bitwise */
    const ulong * mod;      /* the modulus of the elements ARG_FIELD (of n
                               limbs) are below */
    int bits;               /* limbs of 8, 16 or 32 bits (gr_ctx_init_uint),
                               or 0 for 64: arrays ARG_IN, ARG_OUT and
                               ARG_INOUT of such limbs, ARG_LIMB below 2^bits */
    int zn;                 /* a program over Z/nZ for n = mod[0], which the
                               compiler lowers to limbs (the C printed from
                               the program so lowered) */
}
kernel;

/* (s, c) = a + b + c over arrays: rp, ap, bp, n -> carry */
static void
_build_add_n(slp_t p, gr_ctx_t ctx, slong n, int sub)
{
    slp_arr rp, ap, bp;
    slp_val nv, zero, cy, a, b, s, c, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    zero = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zero);
    cy = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    b = slp_load(p, bp, l.index, 0);
    if (sub)
        slp_sbb(p, &s, &c, a, b, cy);
    else
        slp_adc(p, &s, &c, a, b, cy);
    slp_store(p, rp, l.index, 0, s);
    slp_loop_end(p, l, &c, &res);
    slp_return(p, res);
}

static void _build_add(slp_t p, gr_ctx_t ctx, slong n) { _build_add_n(p, ctx, n, 0); }
static void _build_sub(slp_t p, gr_ctx_t ctx, slong n) { _build_add_n(p, ctx, n, 1); }

/* rp, ap, n, b -> carry limb, rp = ap * b (+ rp, if add) */
static void
_build_mul_1(slp_t p, gr_ctx_t ctx, slong n, int add)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, zc, cy, a, lo, hi, s, c, c2, t, u, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = add ? slp_inplace(p, SLP_MAIN) : slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    cy = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &c, lo, cy, zc);
    slp_adc(p, &t, &u, hi, zl, c);
    if (add)
    {
        slp_val r = slp_load(p, rp, l.index, 0);

        slp_adc(p, &s, &c2, s, r, zc);
        slp_adc(p, &t, &u, t, zl, c2);
    }
    slp_store(p, rp, l.index, 0, s);
    slp_loop_end(p, l, &t, &res);
    slp_return(p, res);
}

static void _build_mul1(slp_t p, gr_ctx_t ctx, slong n) { _build_mul_1(p, ctx, n, 0); }

/* rp, ap, n, b -> carry limb, rp = ap * b, with the carry chained across
 * the limbs (as GMP's assembly does): rp[i] = lo_i + hi_(i-1) + c, the
 * loop carrying hi and the carry c, which is added to the last hi after */
static void
_build_mul1c(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, init[2], c, h, a, lo, hi, s, next[2], res[2], t, u;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    init[0] = slp_const_carry(p, 0);
    init[1] = zl;

    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    c = slp_loop_carried(l, 0);
    h = slp_loop_carried(l, 1);
    a = slp_load(p, ap, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &next[0], lo, h, c);
    slp_store(p, rp, l.index, 0, s);
    next[1] = hi;
    slp_loop_end(p, l, next, res);
    slp_adc(p, &t, &u, res[1], zl, res[0]);
    slp_return(p, t);
}
static void _build_addmul1(slp_t p, gr_ctx_t ctx, slong n) { _build_mul_1(p, ctx, n, 1); }

/* rp, ap, n, b -> borrow limb, rp = rp - ap * b: s = lo_i + h, rp[i] -
 * s, the carry and the borrow added to hi_i for the next h */
static void
_build_submul1(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, zc, cy, a, r, lo, hi, s, c, t, u, d, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    cy = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &c, lo, cy, zc);
    slp_adc(p, &t, &u, hi, zl, c);
    slp_sbb(p, &d, &c, r, s, zc);
    slp_adc(p, &t, &u, t, zl, c);
    slp_store(p, rp, l.index, 0, d);
    slp_loop_end(p, l, &t, &res);
    slp_return(p, res);
}

/* rp, ap, n, b -> borrow limb, rp = rp - ap * b, both chains across the
 * limbs: s = lo_i + hi_(i-1) + c, rp[i] - s - b, the loop carrying the
 * carry c, the borrow b and hi */
static void
_build_submul1c(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, init[3], c, b, h, a, r, lo, hi, s, d, next[3], res[3], t, u;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    init[0] = init[1] = slp_const_carry(p, 0);
    init[2] = zl;

    l = slp_loop_begin(p, nv, 1, 1, 3, init);
    c = slp_loop_carried(l, 0);
    b = slp_loop_carried(l, 1);
    h = slp_loop_carried(l, 2);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &next[0], lo, h, c);
    slp_sbb(p, &d, &next[1], r, s, b);
    slp_store(p, rp, l.index, 0, d);
    next[2] = hi;
    slp_loop_end(p, l, next, res);
    slp_adc(p, &t, &u, res[2], zl, res[0]);
    slp_adc(p, &t, &u, t, zl, res[1]);
    slp_return(p, t);
}

/* rp, ap, 2n, n, v0, v1 -> the limb above rp[n], rp[0..n] = rp[0..n-1] +
 * ap (v0 + 2^64 v1) (as GMP's mpn_addmul_2, rp of 2n limbs): the loop
 * carries the two limbs above column i, a0 and a1 */
static void
_build_addmul2(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, v0, v1, zl, zc, init[2], a0, a1, u, r, lo0, hi0, lo1, hi1, s, t, c1, c2, c3, c4, w,
        next[2], res[2];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 48, 96, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_scalar(p, SLP_Z64));
    nv = slp_scalar(p, SLP_Z64);
    v0 = slp_scalar(p, SLP_MAIN);
    v1 = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    init[0] = init[1] = zl;

    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    a0 = slp_loop_carried(l, 0);
    a1 = slp_loop_carried(l, 1);
    u = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo0, &hi0, u, v0);
    slp_mulfull(p, &lo1, &hi1, u, v1);
    /* column i: r + lo0 + a0 */
    slp_adc(p, &s, &c1, r, lo0, zc);
    slp_adc(p, &s, &c2, s, a0, zc);
    slp_store(p, rp, l.index, 0, s);
    /* column i + 1: a1 + hi0 + lo1 and the carries; column i + 2: hi1 */
    slp_adc(p, &t, &c3, a1, hi0, c1);
    slp_adc(p, &next[0], &c4, t, lo1, c2);
    slp_adc(p, &w, &c1, hi1, zl, c3);
    slp_adc(p, &next[1], &c1, w, zl, c4);
    slp_loop_end(p, l, next, res);
    slp_store(p, rp, nv, 0, res[0]);
    slp_return(p, res[1]);
}

/* rp, ap, n, k -> the bits shifted out, rp = ap * 2^k for 0 < k < 64, from
 * the bottom limb up (the loop carrying the limb before) */
static void
_build_lshift(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, kv, rk, zl, prev, a, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    kv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    rk = slp_sub(p, slp_const_z64(p, FLINT_BITS), kv);
    zl = slp_const_main(p, (ulong []) { 0 });

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    prev = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    slp_store(p, rp, l.index, 0, slp_or(p, slp_mul_2exp(p, a, kv), slp_div_2exp(p, prev, rk)));
    slp_loop_end(p, l, &a, &res);
    slp_return(p, slp_div_2exp(p, res, rk));
}


/* rp, ap, n, b -> carry limb, rp = rp + ap * b, with both carries chained
 * across the limbs: s = lo_i + hi_(i-1) + c1, rp[i] = rp[i] + s + c2, the
 * loop carrying hi, c1 and c2, which are added to the last hi after */
static void
_build_addmul1c(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, init[3], c1, c2, h, a, r, lo, hi, s, t, next[3], res[3], u, v, w;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    init[0] = slp_const_carry(p, 0);
    init[1] = init[0];
    init[2] = zl;

    l = slp_loop_begin(p, nv, 1, 1, 3, init);
    c1 = slp_loop_carried(l, 0);
    c2 = slp_loop_carried(l, 1);
    h = slp_loop_carried(l, 2);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &next[0], lo, h, c1);
    slp_adc(p, &t, &next[1], r, s, c2);
    slp_store(p, rp, l.index, 0, t);
    next[2] = hi;
    slp_loop_end(p, l, next, res);
    slp_adc(p, &u, &v, res[2], zl, res[0]);
    slp_adc(p, &w, &v, u, zl, res[1]);
    slp_return(p, w);
}

/* rp, ap, n, b -> carry limb, rp = rp + ap * b, carrying only the high
 * limb: s = lo_i + h, rp[i] = rp[i] + s, and the two carries are added to
 * hi_i for the next h, which assumes say do not overflow */
static void
_build_addmul1a(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, bv, zl, zc, h, a, r, lo, hi, s, c1, t, c2, h1, z1, h2, z2, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    bv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    h = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, bv);
    slp_adc(p, &s, &c1, lo, h, zc);
    slp_adc(p, &t, &c2, r, s, zc);
    slp_store(p, rp, l.index, 0, t);
    slp_adc(p, &h1, &z1, hi, zl, c1);
    slp_assume(p, slp_not(p, z1));
    slp_adc(p, &h2, &z2, h1, zl, c2);
    slp_assume(p, slp_not(p, z2));
    slp_loop_end(p, l, &h2, &res);
    slp_return(p, res);
}

/* rp, ap, bp: the 2n limbs of ap * bp, n limbs each, by schoolbook, as
 * straight-line code */
static void
_build_mul_fixed(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val len, len2, i0, zl, zc, a[16], b[16], r[32];
    slong i, j;

    slp_init(p, ctx);
    slp_fit_length(p, 16 * n * n + 64, 32 * n * n + 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n);
    len2 = slp_const_z64(p, 2 * n);
    slp_arr_len(p, rp, len2);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    for (i = 0; i < n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }

    /* r = a * b[0] */
    {
        slp_val cy = zl;

        for (i = 0; i < n; i++)
        {
            slp_val lo, hi, c, u;

            slp_mulfull(p, &lo, &hi, a[i], b[0]);
            slp_adc(p, &r[i], &c, lo, cy, zc);
            slp_adc(p, &cy, &u, hi, zl, c);
        }
        r[n] = cy;
    }

    /* r += a * b[j] 2^(64 j) */
    for (j = 1; j < n; j++)
    {
        slp_val cy = zl;

        for (i = 0; i < n; i++)
        {
            slp_val lo, hi, c, c2, u, s;

            slp_mulfull(p, &lo, &hi, a[i], b[j]);
            slp_adc(p, &s, &c, lo, cy, zc);
            slp_adc(p, &hi, &u, hi, zl, c);
            slp_adc(p, &r[i + j], &c2, r[i + j], s, zc);
            slp_adc(p, &cy, &u, hi, zl, c2);
        }
        r[n + j] = cy;
    }

    for (i = 0; i < 2 * n; i++)
        slp_store(p, rp, i0, (int32_t) i, r[i]);
}

/* r[i + j] += a[i] b for i0 <= i < i1 (with j the column of b), as in
 * mul: the carry a word, the sum of each column set if it has none (r[c]
 * is SLP_NONE); the high half of product i0 alone if hi_first (it is
 * a word in the column of product i0 + 1), the low half of product
 * i1 - 1 alone if lo_last (it is in the top column).  Writes the carry
 * out to r[i1 + j] unless lo_last. */
static void
_mul_row(slp_t p, slp_val * r, const slp_val * a, slp_val b, slong j,
        slong i0, slong i1, int hi_first, int lo_last)
{
    slp_val zl = slp_const_main(p, (ulong []) { 0 }), zc = slp_const_carry(p, 0), cy = zl;
    slong i;

    if (hi_first)
        cy = slp_mulhi(p, a[i0++], b);
    for (i = i0; i < i1; i++)
    {
        slp_val lo, hi, c, c2, u, s;
        slong k = i + j;

        if (lo_last && i == i1 - 1)
        {
            slp_adc(p, &s, &u, slp_mul(p, a[i], b), cy, zc);
            if (r[k] == SLP_NONE)
                r[k] = s;
            else
                slp_adc(p, &r[k], &u, r[k], s, zc);
            return;
        }
        slp_mulfull(p, &lo, &hi, a[i], b);
        slp_adc(p, &s, &c, lo, cy, zc);
        slp_adc(p, &cy, &u, hi, zl, c);
        if (r[k] == SLP_NONE)
            r[k] = s;
        else
        {
            slp_adc(p, &r[k], &c2, r[k], s, zc);
            slp_adc(p, &cy, &u, cy, zl, c2);
        }
    }
    r[i1 + j] = cy;
}

/* a^2 in columns c0, ..., c1 (part 0: 0, ..., 2n - 1; 1, the low half:
 * 0, ..., n - 1; 2, the high half: n - 1, ..., 2n - 1, with the products
 * in columns n - 1 and up, and the high halves of those in column n - 2):
 * the products a[i] a[j] (i > j) row by row as mul, doubled, and the
 * squares a[i]^2 added.  Of a product, the halves in those columns. */
static void
_build_sqr_part(slp_t p, gr_ctx_t ctx, slong n, int part)
{
    slp_arr rp, ap;
    slp_val i0, zl, zc, a[16], t[32], d[32], r[32], c, u;
    slong c0 = (part == 2) ? n - 1 : 0, c1 = (part == 1) ? n - 1 : 2 * n - 1, i, j;

    slp_init(p, ctx);
    slp_fit_length(p, 16 * n * n + 64, 32 * n * n + 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, (part == 0) ? 2 * n : n));
    slp_arr_len(p, ap, slp_const_z64(p, n));
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    for (i = 0; i < n; i++)
        a[i] = slp_load(p, ap, i0, (int32_t) i);
    for (i = 0; i < 2 * n; i++)
        t[i] = d[i] = SLP_NONE;

    /* t = sum of a[i] a[j] 2^(64 (i + j)), i > j */
    for (j = 0; j + 1 < n; j++)
    {
        if (part == 0)
            _mul_row(p, t, a, a[j], j, j + 1, n, 0, 0);
        else if (part == 1 && j + 1 <= n - 1 - j)
            _mul_row(p, t, a, a[j], j, j + 1, n - j, 0, 1);
        else if (part == 2)
        {
            int h = (n - 2 - j >= j + 1);

            _mul_row(p, t, a, a[j], j, h ? n - 2 - j : FLINT_MAX(j + 1, n - 1 - j), n, h, 0);
        }
    }

    /* t = 2 t */
    c = zc;
    for (i = c0; i <= c1; i++)
        if (t[i] != SLP_NONE)
            slp_adc(p, &t[i], &c, t[i], t[i], c);
    if (n > 1 && t[c1] == SLP_NONE)
        slp_adc(p, &t[c1], &u, zl, zl, c);

    /* the squares: a word in each column */
    for (i = 0; i < n; i++)
    {
        int lo = (2 * i >= c0 && 2 * i <= c1), hi = (2 * i + 1 >= c0 && 2 * i + 1 <= c1);

        if (lo && hi)
            slp_mulfull(p, &d[2 * i], &d[2 * i + 1], a[i], a[i]);
        else if (lo)
            d[2 * i] = slp_mul(p, a[i], a[i]);
        else if (hi)
            d[2 * i + 1] = slp_mulhi(p, a[i], a[i]);
    }

    /* r = t + the squares */
    c = SLP_NONE;
    for (i = c0; i <= c1; i++)
    {
        if (t[i] == SLP_NONE && c == SLP_NONE)
            r[i] = d[i];
        else
            slp_adc(p, &r[i], &c, d[i], (t[i] == SLP_NONE) ? zl : t[i], (c == SLP_NONE) ? zc : c);
    }

    if (part == 2)
    {
        for (i = 0; i < n; i++)
            slp_store(p, rp, i0, (int32_t) i, r[n + i]);
        slp_return(p, r[n - 1]);
    }
    else
        for (i = c0; i <= c1; i++)
            slp_store(p, rp, i0, (int32_t) i, r[i]);
}

static void _build_sqr_fixed(slp_t p, gr_ctx_t ctx, slong n) { _build_sqr_part(p, ctx, n, 0); }
static void _build_sqrlo_fixed(slp_t p, gr_ctx_t ctx, slong n) { _build_sqr_part(p, ctx, n, 1); }
static void _build_sqrhi_fixed(slp_t p, gr_ctx_t ctx, slong n) { _build_sqr_part(p, ctx, n, 2); }

/* rp, ap, bp -> rp[0, n) = a b mod B^n, row by row as mul, a row less a
 * product each time, the last a low half alone */
static void
_build_mullo_fixed(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val len, i0, a[16], b[16], r[32];
    slong i, j;

    slp_init(p, ctx);
    slp_fit_length(p, 16 * n * n + 64, 32 * n * n + 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < 2 * n; i++)
        r[i] = SLP_NONE;
    for (j = 0; j < n; j++)
        _mul_row(p, r, a, b[j], j, 0, n - j, 0, 1);

    for (i = 0; i < n; i++)
        slp_store(p, rp, i0, (int32_t) i, r[i]);
}

/* rp, ap, bp -> rp[0, n) = the high half of a b, returning the word
 * below: the products in columns n - 1 and up, and the high halves of
 * those in column n - 2 (row by row as mul; as flint_mpn_mulhigh_n but
 * for n <= 2, which it makes exact) */
static void
_build_mulhi_fixed(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val len, i0, a[16], b[16], r[32];
    slong i, j;

    slp_init(p, ctx);
    slp_fit_length(p, 16 * n * n + 64, 32 * n * n + 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < 2 * n; i++)
        r[i] = SLP_NONE;
    for (j = 0; j < n; j++)
    {
        slong lo = n - 2 - j;

        _mul_row(p, r, a, b[j], j, FLINT_MAX(lo, 0), n, lo >= 0, 0);
    }

    for (i = 0; i < n; i++)
        slp_store(p, rp, i0, (int32_t) i, r[n + i]);
    slp_return(p, r[n - 1]);
}

/* cp, n, x -> sum of cp[i] x^(n - 1 - i), by Horner */
static void
_build_horner(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr cp;
    slp_val nv, x, zl, acc, c, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    cp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    x = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, cp, nv);
    zl = slp_const_main(p, (ulong []) { 0 });

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    acc = slp_loop_carried(l, 0);
    c = slp_load(p, cp, l.index, 0);
    acc = slp_fma(p, acc, x, c);
    slp_loop_end(p, l, &acc, &res);
    slp_return(p, res);
}

/* cp, x -> sum of cp[i] x^(n - 1 - i), by Horner, as straight-line code */
static void
_build_horner_fixed(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr cp;
    slp_val x, i0, acc;
    slong i;

    slp_init(p, ctx);
    slp_fit_length(p, 2 * n + 16, 2 * n + 32, 8);
    cp = slp_input(p, SLP_MAIN);
    x = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, cp, slp_const_z64(p, n));
    i0 = slp_const_z64(p, 0);

    acc = slp_load(p, cp, i0, 0);
    for (i = 1; i < n; i++)
        acc = slp_fma(p, acc, x, slp_load(p, cp, i0, (int32_t) i));
    slp_return(p, acc);
}

/* ap, bp, n -> the sum of ap[i] bp[i], modulo 2^128 */
static void
_build_dot(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp;
    slp_val nv, zl, zc, init[2], s0, s1, a, b, lo, hi, c, u, next[2], res[2];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    init[0] = init[1] = zl;

    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    s0 = slp_loop_carried(l, 0);
    s1 = slp_loop_carried(l, 1);
    a = slp_load(p, ap, l.index, 0);
    b = slp_load(p, bp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, b);
    slp_adc(p, &next[0], &c, s0, lo, zc);
    slp_adc(p, &next[1], &u, s1, hi, c);
    slp_loop_end(p, l, next, res);
    slp_return2(p, res[0], res[1]);
}

/* ap (Z64), n, lo, hi -> the sum of ap[i] clamped to [lo, hi] */
static void
_build_clamp(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap;
    slp_val nv, lo, hi, z, s, a, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_Z64);
    nv = slp_scalar(p, SLP_Z64);
    lo = slp_scalar(p, SLP_Z64);
    hi = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    z = slp_const_z64(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &z);
    s = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    a = slp_min(p, slp_max(p, a, lo), hi);
    s = slp_add(p, s, a);
    slp_loop_end(p, l, &s, &res);
    slp_return(p, res);
}

/* Fields of cryptography ****************************************************/

/* The moduli of the scalar field (4 limbs) and the base field (6) of
 * BLS12-381, from the least significant limb. */
static const ulong _bls381_r[4] = {
    UWORD(0xffffffff00000001), UWORD(0x53bda402fffe5bfe),
    UWORD(0x3339d80809a1d805), UWORD(0x73eda753299d7d48) };
static const ulong _bls381_p[6] = {
    UWORD(0xb9feffffffffaaab), UWORD(0x1eabfffeb153ffff),
    UWORD(0x6730d2a0f6b0f624), UWORD(0x64774b84f38512bf),
    UWORD(0x4b1ba7b6434bacd7), UWORD(0x1a0111ea397fe69a) };

/* (hi, lo) = x y + t + c, which fits in two words */
static void
_madd(slp_t p, slp_val * hi, slp_val * lo, slp_val x, slp_val y, slp_val t, slp_val c)
{
    slp_val zl = slp_const_main(p, (ulong []) { 0 }), zc = slp_const_carry(p, 0), l, h, c1, c2, u;

    slp_mulfull(p, &l, &h, x, y);
    slp_adc(p, &l, &c1, l, t, zc);
    slp_adc(p, &h, &u, h, zl, c1);
    slp_adc(p, lo, &c2, l, c, zc);
    slp_adc(p, hi, &u, h, zl, c2);
}

/* The field of a modulus q of n limbs (BLS12-381's), its elements below q
 * in Montgomery's form: q's limbs, -1/q mod 2^64 and 0 as values */
typedef struct
{
    slong n;
    slp_val q[8], mv, zl, zc;
}
fp_args;

static void
_fp_init(slp_t p, fp_args * F, const ulong * q, slong n)
{
    ulong inv = q[0];
    slong i;

    /* -1/q mod 2^64, by Newton's iteration */
    for (i = 0; i < 6; i++)
        inv *= 2 - q[0] * inv;
    inv = -inv;

    F->n = n;
    for (i = 0; i < n; i++)
        F->q[i] = slp_const_main(p, q + i);
    F->mv = slp_const_main(p, &inv);
    F->zl = slp_const_main(p, (ulong []) { 0 });
    F->zc = slp_const_carry(p, 0);
}

/* r = a b / 2^(64 n) mod q: CIOS without the carry word (gnark's; q's top
 * limb is below 2^63 - 1), then q subtracted if that leaves no borrow */
static void
_fp_mul(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slong n = F->n, i, j;
    slp_val t[8], d[8], A, C, m, t0, bw, u, zl = F->zl;

    for (i = 0; i < n; i++)
        t[i] = zl;
    for (i = 0; i < n; i++)
    {
        _madd(p, &A, &t0, a[0], b[i], t[0], zl);
        m = slp_mul(p, t0, F->mv);
        _madd(p, &C, &u, m, F->q[0], t0, zl);
        for (j = 1; j < n; j++)
        {
            _madd(p, &A, &t[j], a[j], b[i], t[j], A);
            _madd(p, &C, &t[j - 1], m, F->q[j], t[j], C);
        }
        t[n - 1] = slp_add(p, C, A);
    }

    /* t - q, unless it borrows */
    bw = F->zc;
    for (i = 0; i < n; i++)
        slp_sbb(p, &d[i], &bw, t[i], F->q[i], bw);
    for (i = 0; i < n; i++)
        r[i] = slp_sel(p, bw, t[i], d[i]);
}

/* r = a + b mod q (q below 2^(64 n - 1)) */
static void
_fp_add(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val s[8], d[8], c = F->zc, bw = F->zc;
    slong i;

    for (i = 0; i < F->n; i++)
        slp_adc(p, &s[i], &c, a[i], b[i], c);
    for (i = 0; i < F->n; i++)
        slp_sbb(p, &d[i], &bw, s[i], F->q[i], bw);
    for (i = 0; i < F->n; i++)
        r[i] = slp_sel(p, bw, s[i], d[i]);
}

/* r = a - b mod q */
static void
_fp_sub(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val d[8], c = F->zc, bw = F->zc;
    slong i;

    for (i = 0; i < F->n; i++)
        slp_sbb(p, &d[i], &bw, a[i], b[i], bw);
    for (i = 0; i < F->n; i++)
        slp_adc(p, &r[i], &c, d[i], slp_sel(p, bw, F->q[i], F->zl), c);
}

/* rp, ap, bp -> rp = a b / 2^(64 n) mod q, for a, b < q, the modulus of n
 * limbs q (of BLS12-381) */
static void
_build_montmul(slp_t p, gr_ctx_t ctx, slong n, const ulong * q)
{
    slp_arr rp, ap, bp;
    slp_val i0, a[8], b[8], r[8];
    fp_args F[1];
    slong i;

    slp_init(p, ctx);
    slp_fit_length(p, 32 * n * n + 64, 64 * n * n + 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, n));
    slp_arr_len(p, ap, slp_const_z64(p, n));
    slp_arr_len(p, bp, slp_const_z64(p, n));
    i0 = slp_const_z64(p, 0);
    _fp_init(p, F, q, n);

    for (i = 0; i < n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    _fp_mul(p, F, r, a, b);
    for (i = 0; i < n; i++)
        slp_store(p, rp, i0, (int32_t) i, r[i]);
}

static void _build_mont_fr(slp_t p, gr_ctx_t ctx, slong n) { _build_montmul(p, ctx, n, _bls381_r); }
static void _build_mont_fp(slp_t p, gr_ctx_t ctx, slong n) { _build_montmul(p, ctx, n, _bls381_p); }

/* BLS12-381's tower, as blst's: F_p^2 = F_p[u] / (u^2 + 1), F_p^6 =
 * F_p^2[v] / (v^3 - (u + 1)), F_p^12 = F_p^6[w] / (w^2 - v), elements as
 * their coefficients from the lowest, of 6 limbs each (FP = 6) */
#define FP 6

/* r = a b in F_p^2, by Karatsuba: (a0 b0 - a1 b1, (a0 + a1)(b0 + b1) -
 * a0 b0 - a1 b1) */
static void
_fp2_mul(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val t0[FP], t1[FP], sa[FP], sb[FP], t2[FP];

    _fp_mul(p, F, t0, a, b);
    _fp_mul(p, F, t1, a + FP, b + FP);
    _fp_add(p, F, sa, a, a + FP);
    _fp_add(p, F, sb, b, b + FP);
    _fp_mul(p, F, t2, sa, sb);
    _fp_sub(p, F, r, t0, t1);
    _fp_sub(p, F, t2, t2, t0);
    _fp_sub(p, F, r + FP, t2, t1);
}

static void
_fp2_add(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    _fp_add(p, F, r, a, b);
    _fp_add(p, F, r + FP, a + FP, b + FP);
}

static void
_fp2_sub(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    _fp_sub(p, F, r, a, b);
    _fp_sub(p, F, r + FP, a + FP, b + FP);
}

/* r = (u + 1) a = (a0 - a1, a0 + a1) */
static void
_fp2_mul_xi(slp_t p, const fp_args * F, slp_val * r, const slp_val * a)
{
    slp_val t[FP];

    _fp_sub(p, F, t, a, a + FP);
    _fp_add(p, F, r + FP, a, a + FP);
    memcpy(r, t, sizeof(t));
}

/* r = a b in F_p^6, by Karatsuba (6 products in F_p^2) */
static void
_fp6_mul(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val t0[2 * FP], t1[2 * FP], t2[2 * FP], x[2 * FP], y[2 * FP], z[2 * FP];
    const slp_val * a0 = a, * a1 = a + 2 * FP, * a2 = a + 4 * FP;
    const slp_val * b0 = b, * b1 = b + 2 * FP, * b2 = b + 4 * FP;

    _fp2_mul(p, F, t0, a0, b0);
    _fp2_mul(p, F, t1, a1, b1);
    _fp2_mul(p, F, t2, a2, b2);

    /* r0 = t0 + xi ((a1 + a2)(b1 + b2) - t1 - t2) */
    _fp2_add(p, F, x, a1, a2);
    _fp2_add(p, F, y, b1, b2);
    _fp2_mul(p, F, z, x, y);
    _fp2_sub(p, F, z, z, t1);
    _fp2_sub(p, F, z, z, t2);
    _fp2_mul_xi(p, F, z, z);
    _fp2_add(p, F, r, t0, z);

    /* r1 = (a0 + a1)(b0 + b1) - t0 - t1 + xi t2 */
    _fp2_add(p, F, x, a0, a1);
    _fp2_add(p, F, y, b0, b1);
    _fp2_mul(p, F, z, x, y);
    _fp2_sub(p, F, z, z, t0);
    _fp2_sub(p, F, z, z, t1);
    _fp2_mul_xi(p, F, x, t2);
    _fp2_add(p, F, r + 2 * FP, z, x);

    /* r2 = (a0 + a2)(b0 + b2) - t0 - t2 + t1 */
    _fp2_add(p, F, x, a0, a2);
    _fp2_add(p, F, y, b0, b2);
    _fp2_mul(p, F, z, x, y);
    _fp2_sub(p, F, z, z, t0);
    _fp2_sub(p, F, z, z, t2);
    _fp2_add(p, F, r + 4 * FP, z, t1);
}

/* r = a b in F_p^12, by Karatsuba: (a0 b0 + v a1 b1, (a0 + a1)(b0 + b1) -
 * a0 b0 - a1 b1), with v (c0, c1, c2) = (xi c2, c0, c1) */
static void
_fp12_mul(slp_t p, const fp_args * F, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val t0[6 * FP], t1[6 * FP], x[6 * FP], y[6 * FP], z[6 * FP], vt[6 * FP];
    slong k;

    _fp6_mul(p, F, t0, a, b);
    _fp6_mul(p, F, t1, a + 6 * FP, b + 6 * FP);
    for (k = 0; k < 3; k++)
    {
        _fp2_add(p, F, x + 2 * FP * k, a + 2 * FP * k, a + 6 * FP + 2 * FP * k);
        _fp2_add(p, F, y + 2 * FP * k, b + 2 * FP * k, b + 6 * FP + 2 * FP * k);
    }
    _fp6_mul(p, F, z, x, y);
    for (k = 0; k < 3; k++)
    {
        _fp2_sub(p, F, z + 2 * FP * k, z + 2 * FP * k, t0 + 2 * FP * k);
        _fp2_sub(p, F, r + 6 * FP + 2 * FP * k, z + 2 * FP * k, t1 + 2 * FP * k);
    }
    _fp2_mul_xi(p, F, vt, t1 + 4 * FP);
    memcpy(vt + 2 * FP, t1, 4 * FP * sizeof(slp_val));
    for (k = 0; k < 3; k++)
        _fp2_add(p, F, r + 2 * FP * k, t0 + 2 * FP * k, vt + 2 * FP * k);
}

/* rp, ap, bp -> rp = a b in F_p^d of BLS12-381, d = 2 or 12 (deg); arrays of
 * 6 d limbs */
static void
_build_fpk_mul(slp_t p, gr_ctx_t ctx, slong deg)
{
    slp_arr rp, ap, bp;
    slp_val i0, len, a[12 * FP], b[12 * FP], r[12 * FP];
    fp_args F[1];
    slong i, nl = FP * deg;

    slp_init(p, ctx);
    slp_fit_length(p, 1200 * deg * deg + 4000, 2400 * deg * deg + 8000, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, nl);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);
    _fp_init(p, F, _bls381_p, FP);

    for (i = 0; i < nl; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    if (deg == 2)
        _fp2_mul(p, F, r, a, b);
    else
        _fp12_mul(p, F, r, a, b);
    for (i = 0; i < nl; i++)
        slp_store(p, rp, i0, (int32_t) i, r[i]);
}

static void _build_fp2_mul(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_fpk_mul(p, ctx, 2); }
static void _build_fp12_mul(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_fpk_mul(p, ctx, 12); }

/* rp, ap -> rp = 2 a for a point a of BLS12-381's G1 in Jacobian
 * coordinates (X, Y, Z), by dbl-2009-l (y^2 = x^3 + b), as blst's
 * POINTonE1_double: 2 products and 5 squares */
static void
_build_g1_dbl(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val i0, len, x[FP], y[FP], z[FP], A[FP], B[FP], C[FP], E[FP], X3[FP], Y3[FP], Z3[FP], t[FP];
    fp_args F[1];
    slong i;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 12000, 24000, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, 3 * FP);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    i0 = slp_const_z64(p, 0);
    _fp_init(p, F, _bls381_p, FP);
    for (i = 0; i < FP; i++)
    {
        x[i] = slp_load(p, ap, i0, (int32_t) i);
        y[i] = slp_load(p, ap, i0, (int32_t) (FP + i));
        z[i] = slp_load(p, ap, i0, (int32_t) (2 * FP + i));
    }

    _fp_mul(p, F, A, x, x);             /* A = X^2 */
    _fp_mul(p, F, B, y, y);             /* B = Y^2 */
    _fp_mul(p, F, C, B, B);             /* C = B^2 */
    _fp_add(p, F, B, B, x);
    _fp_mul(p, F, B, B, B);
    _fp_sub(p, F, B, B, A);
    _fp_sub(p, F, B, B, C);
    _fp_add(p, F, B, B, B);             /* D = 2 ((X + B)^2 - A - C) */
    _fp_add(p, F, E, A, A);
    _fp_add(p, F, E, E, A);             /* E = 3 A */
    _fp_mul(p, F, X3, E, E);
    _fp_sub(p, F, X3, X3, B);
    _fp_sub(p, F, X3, X3, B);           /* X3 = E^2 - 2 D */
    _fp_add(p, F, Z3, z, z);
    _fp_mul(p, F, Z3, Z3, y);           /* Z3 = 2 Z Y */
    _fp_add(p, F, C, C, C);
    _fp_add(p, F, C, C, C);
    _fp_add(p, F, C, C, C);             /* 8 C */
    _fp_sub(p, F, t, B, X3);
    _fp_mul(p, F, Y3, t, E);
    _fp_sub(p, F, Y3, Y3, C);           /* Y3 = E (D - X3) - 8 C */

    for (i = 0; i < FP; i++)
    {
        slp_store(p, rp, i0, (int32_t) i, X3[i]);
        slp_store(p, rp, i0, (int32_t) (FP + i), Y3[i]);
        slp_store(p, rp, i0, (int32_t) (2 * FP + i), Z3[i]);
    }
}

/* rp, ap, bp -> rp = a b mod 2^255 - 19, below 2^256 (not reduced
 * further, as in the 4-limb code of curve25519 libraries): the product of
 * 8 limbs row by row, then its high half times 38 added to its low half,
 * and the word carried out times 38 again */
static void
_build_fe25519_mul(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val i0, zl, k38, a[4], b[4], r[16], s[4], c, hi, u;
    slong i, j;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 512, 1024, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 4));
    slp_arr_len(p, ap, slp_const_z64(p, 4));
    slp_arr_len(p, bp, slp_const_z64(p, 4));
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    k38 = slp_const_main(p, (ulong []) { 38 });

    for (i = 0; i < 4; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < 8; i++)
        r[i] = SLP_NONE;
    for (j = 0; j < 4; j++)
        _mul_row(p, r, a, b[j], j, 0, 4, 0, 0);

    /* r[0..3] + 38 r[4..7] */
    c = zl;
    for (i = 0; i < 4; i++)
        _madd(p, &c, &s[i], r[4 + i], k38, r[i], c);

    /* + 38 c (c < 39), and 38 once more if that carries out */
    _madd(p, &hi, &s[0], c, k38, s[0], zl);
    slp_adc(p, &s[1], &u, s[1], zl, slp_ne(p, hi, zl));
    slp_adc(p, &s[2], &u, s[2], zl, u);
    slp_adc(p, &s[3], &u, s[3], zl, u);
    s[0] = slp_add(p, s[0], slp_sel(p, u, k38, zl));

    for (i = 0; i < 4; i++)
        slp_store(p, rp, i0, (int32_t) i, s[i]);
}

/* hp, mp, n, r0, r1 -> h = (h + m_i + 2^128) r mod 2^130 - 5 for the n
 * blocks m_i (two limbs each) in turn, partly reduced, for r clamped
 * (Poly1305's blocks, as OpenSSL's 64-bit C); h has three limbs, its top
 * one (below 4 on entry, here masked so) the bits above 2^128 */
static void
_build_poly1305(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr hp, mp;
    slp_val nv, len, r0, r1, s1, i0, zl, zc, one, three, k2, init[3], h0, h1, h2, i,
        m0, m1, c, u, d0l, d0h, d1l, d1h, t, next[3], res[3];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 256, 512, 8);
    hp = slp_inplace(p, SLP_MAIN);
    mp = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    nv = slp_scalar(p, SLP_Z64);
    r0 = slp_scalar(p, SLP_MAIN);
    r1 = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, hp, slp_const_z64(p, 3));
    slp_arr_len(p, mp, len);
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    one = slp_const_main(p, (ulong []) { 1 });
    three = slp_const_main(p, (ulong []) { 3 });
    k2 = slp_const_z64(p, 2);

    r0 = slp_and(p, r0, slp_const_main(p, (ulong []) { UWORD(0x0ffffffc0fffffff) }));
    r1 = slp_and(p, r1, slp_const_main(p, (ulong []) { UWORD(0x0ffffffc0ffffffc) }));
    s1 = slp_add(p, r1, slp_div_2exp(p, r1, k2));
    init[0] = slp_load(p, hp, i0, 0);
    init[1] = slp_load(p, hp, i0, 1);
    init[2] = slp_and(p, slp_load(p, hp, i0, 2), three);

    l = slp_loop_begin(p, nv, 1, 1, 3, init);
    h0 = slp_loop_carried(l, 0);
    h1 = slp_loop_carried(l, 1);
    h2 = slp_loop_carried(l, 2);
    i = slp_add(p, l.index, l.index);
    m0 = slp_load(p, mp, i, 0);
    m1 = slp_load(p, mp, i, 1);

    /* h += m + 2^128 */
    slp_adc(p, &h0, &c, h0, m0, zc);
    slp_adc(p, &h1, &c, h1, m1, c);
    slp_adc(p, &h2, &u, h2, one, c);

    /* h r, with 2^130 = 5: d0 = h0 r0 + h1 s1, d1 = h0 r1 + h1 r0 + h2 s1
       + d0 / 2^64, h2 = h2 r0 + d1 / 2^64 */
    _madd(p, &d0h, &d0l, h0, r0, zl, zl);
    {
        slp_val l2, h2_, c1, c2;

        slp_mulfull(p, &l2, &h2_, h1, s1);
        slp_adc(p, &d0l, &c1, d0l, l2, zc);
        slp_adc(p, &d0h, &u, d0h, h2_, c1);
        _madd(p, &d1h, &d1l, h0, r1, d0h, zl);
        slp_mulfull(p, &l2, &h2_, h1, r0);
        slp_adc(p, &d1l, &c2, d1l, l2, zc);
        slp_adc(p, &d1h, &u, d1h, h2_, c2);
        slp_adc(p, &d1l, &c2, d1l, slp_mul(p, h2, s1), zc);
        slp_adc(p, &d1h, &u, d1h, zl, c2);
    }
    h2 = slp_add(p, slp_mul(p, h2, r0), d1h);

    /* the bits from 2^130 on, times 5, added to the bottom */
    t = slp_add(p, slp_div_2exp(p, h2, k2), slp_and(p, h2, slp_not(p, three)));
    h2 = slp_and(p, h2, three);
    slp_adc(p, &next[0], &c, d0l, t, zc);
    slp_adc(p, &next[1], &c, d1l, zl, c);
    slp_adc(p, &next[2], &u, h2, zl, c);
    slp_loop_end(p, l, next, res);

    slp_store(p, hp, i0, 0, res[0]);
    slp_store(p, hp, i0, 1, res[1]);
    slp_store(p, hp, i0, 2, res[2]);
}

/* Word-size moduli ***********************************************************/

/* The moduli of the nmod kernels, with what they precompute: p, FLINT's
 * ninv and norm (nmod_t's), a multiplier c < p and its Shoup quotient
 * floor(c 2^64 / p), p - 2 (an exponent: of inverses by
 * Fermat) and 1 / p mod 2^64; filled by _nmod_tables_init. */
enum { NM_P, NM_NINV, NM_NORM, NM_C, NM_CPRE, NM_PM2, NM_BINV, NM_LEN };
static ulong _nm16[NM_LEN], _nm30[NM_LEN], _nm21[NM_LEN], _nm32[NM_LEN], _nm50[NM_LEN],
    _nm60[NM_LEN], _nm62[NM_LEN], _nm63[NM_LEN], _nm64[NM_LEN];

static void
_nmod_table(ulong * t, ulong p)
{
    int k;

    t[NM_P] = p;
    t[NM_NINV] = n_preinvert_limb(p);
    t[NM_NORM] = flint_clz(p);
    t[NM_C] = p / 3 + 12345;
    t[NM_CPRE] = n_mulmod_precomp_shoup(t[NM_C], p);
    t[NM_PM2] = p - 2;
    t[NM_BINV] = p;
    for (k = 0; k < 5; k++)
        t[NM_BINV] *= 2 - p * t[NM_BINV];
}

static void
_nmod_tables_init(void)
{
    _nmod_table(_nm21, n_nextprime(UWORD(1) << 20, 1));
    _nmod_table(_nm16, 65521);
    _nmod_table(_nm30, 998244353);
    _nmod_table(_nm32, n_nextprime(UWORD(1) << 31, 1));
    _nmod_table(_nm50, n_nextprime(UWORD(1) << 49, 1));
    _nmod_table(_nm60, (UWORD(1) << 60) - 93);
    _nmod_table(_nm62, n_nextprime(UWORD(1) << 61, 1));
    _nmod_table(_nm63, (UWORD(1) << 63) - 25);
    _nmod_table(_nm64, n_nextprime(UWORD(1) << 63, 1));
}

/* the arguments p, ninv and norm of the nmod kernels, and p << norm, 64 -
 * norm and 0 */
typedef struct
{
    slp_val p, ninv, norm, d, rnorm, zl, zc;
}
nm_args;

static void
_nm_args(slp_t p, nm_args * m)
{
    m->p = slp_scalar(p, SLP_MAIN);
    m->ninv = slp_scalar(p, SLP_MAIN);
    m->norm = slp_scalar(p, SLP_Z64);
    m->d = slp_mul_2exp(p, m->p, m->norm);
    m->rnorm = slp_sub(p, slp_const_z64(p, FLINT_BITS), m->norm);
    m->zl = slp_const_main(p, (ulong []) { 0 });
    m->zc = slp_const_carry(p, 0);
}

/* (u1, u0) mod d = p << norm, for u1 < d: Moller and Granlund's division
 * by the normalised d, as in n_ll_mod_preinv */
static slp_val
_rem_norm(slp_t p, const nm_args * m, slp_val u1, slp_val u0)
{
    slp_val q1, q0, c, u, r;

    slp_mulfull(p, &q0, &q1, m->ninv, u1);
    slp_adc(p, &q0, &c, q0, u0, m->zc);
    slp_adc(p, &q1, &u, q1, u1, c);
    r = slp_sub(p, slp_sub(p, u0, slp_mul(p, q1, m->d)), m->d);
    r = slp_sel(p, slp_lt(p, q0, r), slp_add(p, r, m->d), r);
    return slp_sel(p, slp_le(p, m->d, r), slp_sub(p, r, m->d), r);
}

/* (h, l) mod p, for h < p: n_ll_mod_preinv past its first step */
static slp_val
_mod2(slp_t p, const nm_args * m, slp_val h, slp_val l)
{
    slp_val u1, u0;

    u1 = slp_or(p, slp_mul_2exp(p, h, m->norm), slp_div_2exp(p, l, m->rnorm));
    u0 = slp_mul_2exp(p, l, m->norm);
    return slp_div_2exp(p, _rem_norm(p, m, u1, u0), m->norm);
}

/* a b mod d, for a, b < d = p << norm multiples of 2^norm: n_mulmod_preinv
 * (the product of a / 2^norm and b, a multiple of 2^norm, reduced) */
static slp_val
_mulmod_norm(slp_t p, const nm_args * m, slp_val a, slp_val b)
{
    slp_val h, l;

    slp_mulfull(p, &l, &h, slp_div_2exp(p, a, m->norm), b);
    return _rem_norm(p, m, h, l);
}

/* rp, ap, n, p, c, c' -> rp = c ap mod p, by Shoup's product (c' =
 * floor(c 2^64 / p), p < 2^63), as _nmod_vec_scalar_mul_nmod_shoup */
static void
_build_nmod_shoup(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, pv, cv, cpre, a, q, r;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 32, 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    pv = slp_scalar(p, SLP_MAIN);
    cv = slp_scalar(p, SLP_MAIN);
    cpre = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    a = slp_load(p, ap, l.index, 0);
    q = slp_mulhi(p, cpre, a);
    r = slp_sub(p, slp_mul(p, a, cv), slp_mul(p, q, pv));
    r = slp_sel(p, slp_le(p, pv, r), slp_sub(p, r, pv), r);
    slp_store(p, rp, l.index, 0, r);
    slp_loop_end(p, l, NULL, NULL);
}

/* ap, bp, n, p, ninv, norm -> the sum of ap[i] bp[i] mod p, for ap[i],
 * bp[i] < p, reduced once at the end: summed in two limbs (limbs = 2, for p
 * of 50 bits and n < 2^13) or three (limbs = 3) */
static void
_build_nmod_dot(slp_t p, gr_ctx_t ctx, int limbs)
{
    slp_arr ap, bp;
    slp_val nv, init[3], s[3], a, b, lo, hi, c, u, next[3], res[3], r;
    nm_args m[1];
    slp_loop l;
    int k;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    _nm_args(p, m);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    for (k = 0; k < limbs; k++)
        init[k] = m->zl;

    l = slp_loop_begin(p, nv, 1, 1, limbs, init);
    for (k = 0; k < limbs; k++)
        s[k] = slp_loop_carried(l, k);
    a = slp_load(p, ap, l.index, 0);
    b = slp_load(p, bp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, b);
    slp_adc(p, &next[0], &c, s[0], lo, m->zc);
    slp_adc(p, &next[1], &c, s[1], hi, c);
    if (limbs == 3)
        slp_adc(p, &next[2], &u, s[2], m->zl, c);
    else
        slp_assume(p, slp_not(p, c));
    slp_loop_end(p, l, next, res);

    if (limbs == 2)
        r = _mod2(p, m, res[1], res[0]);
    else
        r = _mod2(p, m, _mod2(p, m, res[2], res[1]), res[0]);
    slp_return(p, r);
}

static void _build_nmod_dot2(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_nmod_dot(p, ctx, 2); }
static void _build_nmod_dot3(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_nmod_dot(p, ctx, 3); }

/* ap, bp, wp, 2n, n, p -> (ap[i], bp[i]) = (x + w y, x - w y + 2p), for x =
 * ap[i] less 2p if not below it, y = bp[i] and w = wp[2i] (its Shoup
 * quotient wp[2i + 1]), w y in [0, 2p): the forward butterflies of an NTT
 * layer, Harvey's lazy ones (inputs and outputs below 4p, p < 2^62) */
static void
_build_ntt_bfly(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp, wp;
    slp_val nv, pv, p2, x, y, w, wpre, q, t, i2;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 48, 96, 8);
    ap = slp_inplace(p, SLP_MAIN);
    bp = slp_inplace(p, SLP_MAIN);
    wp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, wp, slp_scalar(p, SLP_Z64));
    nv = slp_scalar(p, SLP_Z64);
    pv = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    p2 = slp_add(p, pv, pv);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    i2 = slp_add(p, l.index, l.index);
    x = slp_load(p, ap, l.index, 0);
    y = slp_load(p, bp, l.index, 0);
    w = slp_load(p, wp, i2, 0);
    wpre = slp_load(p, wp, i2, 1);
    x = slp_sel(p, slp_le(p, p2, x), slp_sub(p, x, p2), x);
    q = slp_mulhi(p, wpre, y);
    t = slp_sub(p, slp_mul(p, w, y), slp_mul(p, q, pv));
    slp_store(p, ap, l.index, 0, slp_add(p, x, t));
    slp_store(p, bp, l.index, 0, slp_add(p, slp_sub(p, x, t), p2));
    slp_loop_end(p, l, NULL, NULL);
}

/* rp, ap, bp, n -> rp = ap bp mod 2^64 - 2^32 + 1 (Goldilocks), below 2^64
 * but not reduced further, as plonky2's reduce128 */
static void
_build_goldilocks(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val nv, zl, zc, eps, k32, lo, hi, hh, hl, t0, t1, t2, c;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 48, 96, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);
    eps = slp_const_main(p, (ulong []) { UWORD(0xffffffff) });
    k32 = slp_const_z64(p, 32);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    slp_mulfull(p, &lo, &hi, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0));
    hh = slp_div_2exp(p, hi, k32);
    hl = slp_and(p, hi, eps);
    /* lo - hh, and 2^64 = 2^32 - 1 if it borrows */
    slp_sbb(p, &t0, &c, lo, hh, zc);
    t0 = slp_sub(p, t0, slp_sel(p, c, eps, zl));
    /* + hl (2^32 - 1), likewise */
    t1 = slp_sub(p, slp_mul_2exp(p, hl, k32), hl);
    slp_adc(p, &t2, &c, t0, t1, zc);
    t2 = slp_add(p, t2, slp_sel(p, c, eps, zl));
    slp_store(p, rp, l.index, 0, t2);
    slp_loop_end(p, l, NULL, NULL);
}

/* a, e, n, p, ninv, norm -> a^(e mod 2^n) mod p, for a < p and n <= 64:
 * right to left, b running through the a^(2^i), r multiplied by b where e
 * has a bit (without a branch), both kept times 2^norm (as
 * n_powmod_ui_preinv) */
static void
_build_nmod_powmod(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_val av, ev, nv, one, init[2], r, b, bit, next[2], res[2];
    nm_args m[1];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 8);
    av = slp_scalar(p, SLP_MAIN);
    ev = slp_scalar(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    _nm_args(p, m);
    one = slp_const_main(p, (ulong []) { 1 });
    init[0] = slp_mul_2exp(p, one, m->norm);
    init[1] = slp_mul_2exp(p, av, m->norm);

    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    r = slp_loop_carried(l, 0);
    b = slp_loop_carried(l, 1);
    bit = slp_and(p, slp_div_2exp(p, ev, l.index), one);
    next[0] = slp_sel(p, slp_ne(p, bit, m->zl), _mulmod_norm(p, m, r, b), r);
    next[1] = _mulmod_norm(p, m, b, b);
    slp_loop_end(p, l, next, res);
    slp_return(p, slp_div_2exp(p, res[0], m->norm));
}

/* p, ninv and norm of a table as constants (else as _nm_args) */
static void
_nm_consts(slp_t p, nm_args * m, const ulong * t)
{
    ulong d = t[NM_P] << t[NM_NORM];

    m->p = slp_const_main(p, t + NM_P);
    m->ninv = slp_const_main(p, t + NM_NINV);
    m->norm = slp_const_z64(p, (int64_t) t[NM_NORM]);
    m->d = slp_const_main(p, &d);
    m->rnorm = slp_const_z64(p, FLINT_BITS - (int64_t) t[NM_NORM]);
    m->zl = slp_const_main(p, (ulong []) { 0 });
    m->zc = slp_const_carry(p, 0);
}

/* (h, l) += x y */
static void
_acc2(slp_t p, const nm_args * m, slp_val * h, slp_val * l, slp_val x, slp_val y)
{
    slp_val lo, hi, c, u;

    slp_mulfull(p, &lo, &hi, x, y);
    if (*l == SLP_NONE)
    {
        *l = lo;
        *h = hi;
        return;
    }
    slp_adc(p, l, &c, *l, lo, m->zc);
    slp_adc(p, h, &u, *h, hi, c);
}

/* F_p^d for p = _nm50's, as FLINT's fq_nmod_ctx_init_ui makes it (its
 * modulus sparse, x^d + sum a_k x^(j_k)), for d = 4 and 8 */
static fq_nmod_ctx_t _fq_ctx[2];
static int _fq_ready[2];

static fq_nmod_ctx_struct *
_fq(slong d)
{
    int k = (d == 8);

    if (!_fq_ready[k])
    {
        fq_nmod_ctx_init_ui(_fq_ctx[k], _nm50[NM_P], d, "x");
        _fq_ready[k] = 1;
    }
    return _fq_ctx[k];
}

/* rp, ap, bp -> rp = a b in F_p^d (arrays of d coefficients, d = n): the
 * product's 2d - 1 coefficients summed in two limbs; from the top, each
 * of those of degree d and above reduced and its multiples by the modulus
 * added (as sums of two limbs) to those below; the d lowest reduced */
static void
_build_fq_mul(slp_t p, gr_ctx_t ctx, slong d)
{
    const fq_nmod_ctx_struct * Q = _fq(d);
    slp_arr rp, ap, bp;
    slp_val i0, len, a[8], b[8], h[16], l[16], c, ak;
    nm_args m[1];
    slong i, j, k;

    slp_init(p, ctx);
    slp_fit_length(p, 200 * d * d + 400, 400 * d * d + 800, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, d);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);
    _nm_consts(p, m, _nm50);

    for (i = 0; i < d; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (k = 0; k < 2 * d - 1; k++)
        h[k] = l[k] = SLP_NONE;
    for (i = 0; i < d; i++)
        for (j = 0; j < d; j++)
            _acc2(p, m, &h[i + j], &l[i + j], a[i], b[j]);

    for (i = 2 * d - 2; i >= d; i--)
    {
        c = _mod2(p, m, h[i], l[i]);
        for (k = Q->len - 2; k >= 0; k--)
        {
            ulong w = (Q->a[k] == 0) ? 0 : Q->mod.n - Q->a[k];

            if (w == 0)
                continue;
            ak = slp_const_main(p, &w);
            _acc2(p, m, &h[Q->j[k] + i - d], &l[Q->j[k] + i - d], c, ak);
        }
    }
    for (i = 0; i < d; i++)
        slp_store(p, rp, i0, (int32_t) i, _mod2(p, m, h[i], l[i]));
}

/* rp, ap, bp -> rp = a b for n x n matrices (n = 4) over Z/p (p =
 * _nm50's), row by row: each entry summed in two limbs, reduced once */
static void
_build_mat_nmod(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val i0, len, a[64], b[64], h, l;
    nm_args m[1];
    slong i, j, k;

    FLINT_ASSERT(n <= 8);
    slp_init(p, ctx);
    slp_fit_length(p, 40 * n * n * n + 400, 80 * n * n * n + 800, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n * n);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);
    _nm_consts(p, m, _nm50);

    for (i = 0; i < n * n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            h = l = SLP_NONE;
            for (k = 0; k < n; k++)
                _acc2(p, m, &h, &l, a[n * i + k], b[n * k + j]);
            slp_store(p, rp, i0, (int32_t) (n * i + j), _mod2(p, m, h, l));
        }
}

/* Programs over Z/nZ *********************************************************/

/* The same and others as programs over gr_ctx_init_nmod, n (and c, for
 * products by a constant) known when compiling: the reductions, and where
 * to make them, are the compiler's choice. */

/* rp, ap, bp, n -> rp = ap bp, element by element */
static void
_build_zn_mul(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val nv;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    slp_store(p, rp, l.index, 0, slp_mul(p, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0)));
    slp_loop_end(p, l, NULL, NULL);
}

/* rp, ap, n -> rp = c ap (or rp += c ap), c = _zn_c(the modulus) */
static ulong _zn_c(ulong n) { return n / 3 + 12345; }

/* c as a constant of p, whose elements are of 64 or 32 bits */
static slp_val
_zn_const(slp_t p, ulong c)
{
    uint64_t x;

    _slp_word_set(&x, c, p->ctx->sizeof_elem);
    return slp_const_main(p, &x);
}

static void
_build_zn_scalar(slp_t p, gr_ctx_t ctx, int add)
{
    slp_arr rp, ap;
    slp_val nv, cv, x;
    slp_loop l;
    ulong c = _zn_c(NMOD_CTX(ctx).n);

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    rp = add ? slp_inplace(p, SLP_MAIN) : slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    cv = slp_const_main(p, &c);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    x = slp_mul(p, slp_load(p, ap, l.index, 0), cv);
    if (add)
        x = slp_add(p, slp_load(p, rp, l.index, 0), x);
    slp_store(p, rp, l.index, 0, x);
    slp_loop_end(p, l, NULL, NULL);
}

static void _build_zn_scal(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_scalar(p, ctx, 0); }
static void _build_zn_axpy(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_scalar(p, ctx, 1); }

/* ap, bp, n -> the sum of ap[i] bp[i], for n at most max (if not 0), the iterations
 * marked as independent or not */
static void
_build_zn_dot_max(slp_t p, gr_ctx_t ctx, int64_t max, int independent)
{
    slp_arr ap, bp;
    slp_val nv, s;
    slp_loop l;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    s = slp_const_main(p, (ulong []) { 0 });
    if (max != 0)
        slp_assume(p, slp_le(p, nv, slp_const_z64(p, max)));

    l = slp_loop_begin(p, nv, 1, 1, 1, &s);
    if (independent)
        slp_loop_independent(p, l);
    s = slp_mul(p, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0));
    s = slp_add(p, slp_loop_carried(l, 0), s);
    slp_loop_end(p, l, &s, &s);
    slp_return(p, s);
}

static void _build_zn_dot(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_dot_max(p, ctx, 0, 0); }
static void _build_zn_dot_m(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_dot_max(p, ctx, INT64_C(1) << 20, 0); }
static void _build_zn_dot_v(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_dot_max(p, ctx, 0, 1); }

/* ap, n -> the sum of ap, its loop marked independent */
static void
_build_zn_sum_v(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap;
    slp_val nv, s;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    s = slp_const_main(p, (ulong []) { 0 });

    l = slp_loop_begin(p, nv, 1, 1, 1, &s);
    slp_loop_independent(p, l);
    s = slp_add(p, slp_loop_carried(l, 0), slp_load(p, ap, l.index, 0));
    slp_loop_end(p, l, &s, &s);
    slp_return(p, s);
}

/* cp, n, x -> the sum of cp[i] x^i, by Horner */
static void
_build_zn_horner(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr cp;
    slp_val nv, x, s;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    cp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    x = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, cp, nv);
    s = slp_const_main(p, (ulong []) { 0 });

    l = slp_loop_begin(p, nv, 1, 1, 1, &s);
    s = slp_load(p, cp, slp_sub(p, nv, l.index), -1);
    s = slp_fma(p, slp_loop_carried(l, 0), x, s);
    slp_loop_end(p, l, &s, &s);
    slp_return(p, s);
}

/* rp, ap, bp -> rp = ap bp, or (axpy) rp, ap -> rp += c ap, for one element:
 * the loop is that over a batch */
static void
_build_zn_one(slp_t p, gr_ctx_t ctx, int axpy)
{
    slp_arr rp, ap, bp;
    slp_val i0, one, x;
    ulong c = _zn_c(NMOD_CTX(ctx).n);

    slp_init(p, ctx);
    slp_fit_length(p, 16, 16, 0);
    rp = axpy ? slp_inplace(p, SLP_MAIN) : slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    one = slp_const_z64(p, 1);
    i0 = slp_const_z64(p, 0);
    slp_arr_len(p, rp, one);
    slp_arr_len(p, ap, one);
    x = slp_load(p, ap, i0, 0);
    if (axpy)
        x = slp_fma(p, x, _zn_const(p, c), slp_load(p, rp, i0, 0));
    else
    {
        bp = slp_input(p, SLP_MAIN);
        slp_arr_len(p, bp, one);
        x = slp_mul(p, x, slp_load(p, bp, i0, 0));
    }
    slp_store(p, rp, i0, 0, x);
}

static void _build_zn_one_mul(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_one(p, ctx, 0); }
static void _build_zn_one_axpy(slp_t p, gr_ctx_t ctx, slong n) { (void) n; _build_zn_one(p, ctx, 1); }

/* ap, bp, n -> the sum of (ap[i] - bp[i])^2 */
static void
_build_zn_dist(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp;
    slp_val nv, s;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    s = slp_const_main(p, (ulong []) { 0 });
    l = slp_loop_begin(p, nv, 1, 1, 1, &s);
    s = slp_sub(p, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0));
    s = slp_add(p, slp_loop_carried(l, 0), slp_sqr(p, s));
    slp_loop_end(p, l, &s, &s);
    slp_return(p, s);
}

/* A few operations written out, for batches: of ap and bp of n elements, and rp,
 * rp = ap + bp, ap bp or rp + ap bp by elements; or returned, the sum of the products,
 * the value at bp[0] of the polynomial of coefficients ap, or ap[0] times the sum of
 * bp - ap. */
enum { ZN_FEW_ADD, ZN_FEW_MUL, ZN_FEW_AXPY, ZN_FEW_DOT, ZN_FEW_EVAL, ZN_FEW_SUMS };

static void
_build_zn_few(slp_t p, gr_ctx_t ctx, slong n, int what)
{
    slp_arr rp, ap, bp;
    slp_val i0, len, x = SLP_NONE, y;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 8 * n + 16, 8 * n + 16, 0);
    len = slp_const_z64(p, n);
    i0 = slp_const_z64(p, 0);
    if (what <= ZN_FEW_AXPY)
    {
        rp = (what == ZN_FEW_AXPY) ? slp_inplace(p, SLP_MAIN) : slp_output(p, SLP_MAIN);
        slp_arr_len(p, rp, len);
    }
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, (what == ZN_FEW_EVAL) ? slp_const_z64(p, 1) : len);

    if (what == ZN_FEW_EVAL)
    {
        y = slp_load(p, bp, i0, 0);
        x = slp_load(p, ap, i0, (int32_t) n - 1);
        for (k = n - 2; k >= 0; k--)
            x = slp_fma(p, x, y, slp_load(p, ap, i0, (int32_t) k));
        slp_return(p, x);
        return;
    }
    for (k = 0; k < n; k++)
    {
        slp_val a = slp_load(p, ap, i0, (int32_t) k), b = slp_load(p, bp, i0, (int32_t) k);

        if (what == ZN_FEW_DOT)
            x = (k == 0) ? slp_mul(p, a, b) : slp_fma(p, a, b, x);
        else if (what == ZN_FEW_SUMS)
            x = (k == 0) ? slp_sub(p, b, a) : slp_add(p, slp_sub(p, x, a), b);
        else
        {
            y = (what == ZN_FEW_ADD) ? slp_add(p, a, b) : (what == ZN_FEW_MUL) ? slp_mul(p, a, b)
                : slp_fma(p, a, b, slp_load(p, rp, i0, (int32_t) k));
            slp_store(p, rp, i0, (int32_t) k, y);
        }
    }
    if (what == ZN_FEW_SUMS)
        x = slp_mul(p, x, slp_load(p, ap, i0, 0));
    if (what > ZN_FEW_AXPY)
        slp_return(p, x);
}

static void _build_zn_add_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_ADD); }
static void _build_zn_mul_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_MUL); }
static void _build_zn_axpy_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_AXPY); }
static void _build_zn_dot_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_DOT); }
static void _build_zn_eval_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_EVAL); }
static void _build_zn_sums_few(slp_t p, gr_ctx_t ctx, slong n) { _build_zn_few(p, ctx, n, ZN_FEW_SUMS); }

/* ap -> the transform of length n = 2^k <= 32 of ap, in bit-reversed order: the
 * values of the polynomial at the powers of a root of unity, for a modulus
 * whose units 3 generates (as 998244353) */
static void
_build_zn_ntt(slp_t p, gr_ctx_t ctx, slong n)
{
    nmod_t mod = NMOD_CTX(ctx);
    ulong root = nmod_pow_ui(3, (mod.n - 1) / n, mod);
    slp_val i0, a[32], x, y;
    slp_arr ap;
    slong i, j, h;

    slp_init(p, ctx);
    slp_fit_length(p, 40 * n, 40 * n, 0);
    ap = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, ap, slp_const_z64(p, n));
    i0 = slp_const_z64(p, 0);
    for (i = 0; i < n; i++)
        a[i] = slp_load(p, ap, i0, (int32_t) i);

    for (h = n / 2; h != 0; h /= 2, root = nmod_mul(root, root, mod))
        for (i = 0; i < n; i += 2 * h)
            for (j = 0; j < h; j++)
            {
                x = a[i + j];
                y = a[i + j + h];
                a[i + j] = slp_add(p, x, y);
                y = slp_sub(p, x, y);
                a[i + j + h] = (j == 0) ? y : slp_mul(p, y, _zn_const(p, nmod_pow_ui(root, j, mod)));
            }

    for (i = 0; i < n; i++)
        slp_store(p, ap, i0, (int32_t) i, a[i]);
}

/* s + x y, or x y if there is no s yet */
static slp_val
_zn_acc(slp_t p, slp_val s, slp_val x, slp_val y)
{
    return (s == SLP_NONE) ? slp_mul(p, x, y) : slp_fma(p, x, y, s);
}

/* rp, ap, bp -> rp = a b for n x n matrices, as _build_mat_nmod */
static void
_build_zn_mat(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val i0, len, a[64], b[64], s;
    slong i, j, k;

    FLINT_ASSERT(n <= 8);
    slp_init(p, ctx);
    slp_fit_length(p, n * n * n + 3 * n * n + 16, n * n * n + 3 * n * n + 32, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n * n);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < n * n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            s = SLP_NONE;
            for (k = 0; k < n; k++)
                s = _zn_acc(p, s, a[n * i + k], b[n * k + j]);
            slp_store(p, rp, i0, (int32_t) (n * i + j), s);
        }
}

/* The same for n = 2 m, by one step of Strassen's algorithm: seven products of matrices of
 * m x m, of sums of blocks. */
static void
_build_zn_strassen(slp_t p, gr_ctx_t ctx, slong n)
{
    /* of the products: the blocks (11, 12, 21, 22) of a and b in each, and it in those of r */
    static const signed char in[7][2][4] = {
        { { 1, 0, 0, 1 }, { 1, 0, 0, 1 } }, { { 0, 0, 1, 1 }, { 1, 0, 0, 0 } },
        { { 1, 0, 0, 0 }, { 0, 1, 0, -1 } }, { { 0, 0, 0, 1 }, { -1, 0, 1, 0 } },
        { { 1, 1, 0, 0 }, { 0, 0, 0, 1 } }, { { -1, 0, 1, 0 }, { 1, 1, 0, 0 } },
        { { 0, 1, 0, -1 }, { 0, 0, 1, 1 } }
    };
    static const signed char out[7][4] = {
        { 1, 0, 0, 1 }, { 0, 0, 1, -1 }, { 0, 1, 0, 1 }, { 1, 0, 1, 0 }, { -1, 1, 0, 0 }, { 0, 0, 0, 1 }, { 1, 0, 0, 0 }
    };
    slong m = n / 2, i, j, k, t, h;
    slp_arr arr[3];
    slp_val i0, len, x[2][16], y[4][4], s;

    FLINT_ASSERT(n <= 4 && n % 2 == 0);
    slp_init(p, ctx);
    slp_fit_length(p, 400, 420, 8);
    arr[2] = slp_output(p, SLP_MAIN);
    arr[0] = slp_input(p, SLP_MAIN);
    arr[1] = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, n * n);
    for (k = 0; k < 3; k++)
        slp_arr_len(p, arr[k], len);
    i0 = slp_const_z64(p, 0);
    for (i = 0; i < 4; i++)
        for (j = 0; j < 4; j++)
            y[i][j] = SLP_NONE;

    for (t = 0; t < 7; t++)
    {
        for (k = 0; k < 2; k++)
            for (i = 0; i < m * m; i++)
            {
                s = SLP_NONE;
                for (h = 3; h >= 0; h--)
                {
                    slp_val v;

                    if (in[t][k][h] == 0)
                        continue;
                    v = slp_load(p, arr[k], i0, (int32_t) (n * (h / 2 * m + i / m) + h % 2 * m + i % m));
                    /* (what is subtracted is not alone, nor two) */
                    s = (s == SLP_NONE) ? v : (in[t][k][h] == 1) ? slp_add(p, v, s) : slp_sub(p, s, v);
                    if (h == 3 && in[t][k][3] == -1)
                        s = slp_neg(p, s);
                }
                x[k][i] = s;
            }
        for (i = 0; i < m; i++)
            for (j = 0; j < m; j++)
            {
                s = SLP_NONE;
                for (k = 0; k < m; k++)
                    s = _zn_acc(p, s, x[0][m * i + k], x[1][m * k + j]);
                for (h = 0; h < 4; h++)
                    if (out[t][h] != 0)
                        y[h][m * i + j] = (y[h][m * i + j] == SLP_NONE) ? ((out[t][h] == 1) ? s : slp_neg(p, s))
                            : (out[t][h] == 1) ? slp_add(p, y[h][m * i + j], s) : slp_sub(p, y[h][m * i + j], s);
            }
    }
    for (h = 0; h < 4; h++)
        for (i = 0; i < m * m; i++)
            slp_store(p, arr[2], i0, (int32_t) (n * (h / 2 * m + i / m) + h % 2 * m + i % m), y[h][i]);
}

/* rp, ap, bp -> rp = a b in F_p^d, d = n, as _build_fq_mul */
static void
_build_zn_fq_mul(slp_t p, gr_ctx_t ctx, slong d)
{
    const fq_nmod_ctx_struct * Q = _fq(d);
    slp_arr rp, ap, bp;
    slp_val i0, len, a[8], b[8], r[16];
    slong i, j, k;

    slp_init(p, ctx);
    slp_fit_length(p, d * d + d * Q->len + 3 * d + 16, d * d + d * Q->len + 3 * d + 32, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_const_z64(p, d);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < d; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (k = 0; k < 2 * d - 1; k++)
        r[k] = SLP_NONE;
    for (i = 0; i < d; i++)
        for (j = 0; j < d; j++)
            r[i + j] = _zn_acc(p, r[i + j], a[i], b[j]);
    for (i = 2 * d - 2; i >= d; i--)
        for (k = Q->len - 2; k >= 0; k--)
        {
            ulong w = nmod_neg(Q->a[k], Q->mod);
            slong at = Q->j[k] + i - d;

            r[at] = _zn_acc(p, r[at], r[i], slp_const_main(p, &w));
        }
    for (i = 0; i < d; i++)
        slp_store(p, rp, i0, (int32_t) i, r[i]);
}

/* Division by a limb ********************************************************/

/* (q, r) = (nh 2^64 + nl) / d, for d normalised, nh < d and di its
 * inverse: udiv_qrnnd_preinv (Moller and Granlund), without a branch */
static void
_udiv_preinv(slp_t p, slp_val * q, slp_val * r, slp_val nh, slp_val nl, slp_val d, slp_val di)
{
    slp_val zc = slp_const_carry(p, 0), one = slp_const_main(p, (ulong []) { 1 });
    slp_val qh, ql, c, u, rr, m;

    slp_mulfull(p, &ql, &qh, nh, di);
    slp_adc(p, &ql, &c, ql, nl, zc);
    slp_adc(p, &qh, &u, qh, slp_add(p, nh, one), c);
    rr = slp_sub(p, nl, slp_mul(p, qh, d));
    m = slp_lt(p, ql, rr);
    qh = slp_sel(p, m, slp_sub(p, qh, one), qh);
    rr = slp_sel(p, m, slp_add(p, rr, d), rr);
    m = slp_le(p, d, rr);
    *q = slp_sel(p, m, slp_add(p, qh, one), qh);
    *r = slp_sel(p, m, slp_sub(p, rr, d), rr);
}

/* qp, up, n, d, dinv, norm -> up mod d, qp = up / d, for d of norm leading
 * zeros and dinv the inverse of d 2^norm (as flint_mpn_divrem_1_preinv):
 * from the top limb down, through up shifted by norm, the loop carrying the
 * remainder and the limb above the one it loads */
static void
_build_divrem1(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr qp, up;
    slp_val nv, i, nm2, init[2], r, cur, next, u, q, next2[2], res[2];
    nm_args m[1];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 8);
    qp = slp_output(p, SLP_MAIN);
    up = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    _nm_args(p, m);
    slp_arr_len(p, qp, nv);
    slp_arr_len(p, up, nv);
    nm2 = slp_sub(p, nv, slp_const_z64(p, 2));
    init[1] = slp_load(p, up, nv, -1);
    init[0] = slp_div_2exp(p, init[1], m->rnorm);

    /* the limbs n - 1 down to 1 of the quotient */
    l = slp_loop_begin(p, slp_sub(p, nv, slp_const_z64(p, 1)), 0, 1, 2, init);
    r = slp_loop_carried(l, 0);
    cur = slp_loop_carried(l, 1);
    i = slp_sub(p, nm2, l.index);
    next = slp_load(p, up, i, 0);
    u = slp_or(p, slp_mul_2exp(p, cur, m->norm), slp_div_2exp(p, next, m->rnorm));
    _udiv_preinv(p, &q, &next2[0], r, u, m->d, m->ninv);
    slp_store(p, qp, i, 1, q);
    next2[1] = next;
    slp_loop_end(p, l, next2, res);

    _udiv_preinv(p, &q, &r, res[0], slp_mul_2exp(p, res[1], m->norm), m->d, m->ninv);
    slp_store(p, qp, slp_const_z64(p, 0), 0, q);
    slp_return(p, slp_div_2exp(p, r, m->norm));
}

/* rp, up, n, d, dinv -> rp = up / d, for d odd dividing up and dinv its
 * inverse modulo 2^64: Hensel's division from the bottom limb up (as
 * GMP's mpn_divexact_1 for odd d), the loop carrying c, which is subtracted
 * from the next limb */
static void
_build_divexact1(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, up;
    slp_val nv, dv, di, zl, zc, c, a, s, b, q, u, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 24, 48, 8);
    rp = slp_output(p, SLP_MAIN);
    up = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    dv = slp_scalar(p, SLP_MAIN);
    di = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, up, nv);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &zl);
    c = slp_loop_carried(l, 0);
    a = slp_load(p, up, l.index, 0);
    slp_sbb(p, &s, &b, a, c, zc);
    q = slp_mul(p, s, di);
    slp_store(p, rp, l.index, 0, q);
    slp_adc(p, &c, &u, slp_mulhi(p, q, dv), zl, b);
    slp_loop_end(p, l, &c, &res);
}

/* Integers and bits *********************************************************/

/* The constant c of p's limbs (of p->ctx's width). */
static slp_val
_cu(slp_t p, ulong c)
{
    uint8_t u8 = (uint8_t) c;
    uint16_t u16 = (uint16_t) c;
    uint32_t u32 = (uint32_t) c;

    switch (p->ctx->sizeof_elem)
    {
        case 1: return slp_const_main(p, &u8);
        case 2: return slp_const_main(p, &u16);
        case 4: return slp_const_main(p, &u32);
        default: return slp_const_main(p, &c);
    }
}

/* out, in -> out = the ChaCha block of the state in (16 words of 32 bits),
 * of n rounds (RFC 7539: 20) */
#define CHACHA_QR(a, b, c, d) \
    do { \
        slp_fit_length(p, 16, 16, 0); \
        x[a] = slp_add(p, x[a], x[b]); x[d] = slp_rotl(p, slp_xor(p, x[d], x[a]), k16); \
        x[c] = slp_add(p, x[c], x[d]); x[b] = slp_rotl(p, slp_xor(p, x[b], x[c]), k12); \
        x[a] = slp_add(p, x[a], x[b]); x[d] = slp_rotl(p, slp_xor(p, x[d], x[a]), k8); \
        x[c] = slp_add(p, x[c], x[d]); x[b] = slp_rotl(p, slp_xor(p, x[b], x[c]), k7); \
    } while (0)

static void
_build_chacha(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr op, ip;
    slp_val i0, k16, k12, k8, k7, in[16], x[16];
    slong i, r;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    op = slp_output(p, SLP_MAIN);
    ip = slp_input(p, SLP_MAIN);
    slp_arr_len(p, op, slp_const_z64(p, 16));
    slp_arr_len(p, ip, slp_const_z64(p, 16));
    i0 = slp_const_z64(p, 0);
    k16 = slp_const_z64(p, 16);
    k12 = slp_const_z64(p, 12);
    k8 = slp_const_z64(p, 8);
    k7 = slp_const_z64(p, 7);
    for (i = 0; i < 16; i++)
    {
        slp_fit_length(p, 1, 1, 0);
        x[i] = in[i] = slp_load(p, ip, i0, (int32_t) i);
    }
    for (r = 0; r < n; r += 2)
    {
        CHACHA_QR(0, 4, 8, 12); CHACHA_QR(1, 5, 9, 13); CHACHA_QR(2, 6, 10, 14); CHACHA_QR(3, 7, 11, 15);
        CHACHA_QR(0, 5, 10, 15); CHACHA_QR(1, 6, 11, 12); CHACHA_QR(2, 7, 8, 13); CHACHA_QR(3, 4, 9, 14);
    }
    for (i = 0; i < 16; i++)
    {
        slp_fit_length(p, 2, 2, 0);
        slp_store(p, op, i0, (int32_t) i, slp_add(p, x[i], in[i]));
    }
}
#undef CHACHA_QR

/* floor(cbrt(x)) and floor(sqrt(x)) of x < 2^128 */
static unsigned __int128
_icbrt128(unsigned __int128 x)
{
    unsigned __int128 r = (unsigned __int128) cbrt((double) x);

    while (r * r * r > x)
        r--;
    while ((r + 1) * (r + 1) * (r + 1) <= x)
        r++;
    return r;
}

static unsigned __int128
_isqrt128(unsigned __int128 x)
{
    unsigned __int128 r = (unsigned __int128) sqrt((double) x);

    while (r * r > x)
        r--;
    while ((r + 1) * (r + 1) <= x)
        r++;
    return r;
}

/* SHA-256's constants: the fractional parts of the cube roots of the first
 * 64 primes, and (its initial state) of the square roots of the first 8,
 * to 32 bits */
static uint32_t _sha256_k[64], _sha256_h[8];

static void
_sha256_init(void)
{
    ulong q = 2;
    slong i;

    for (i = 0; i < 64; i++, q = n_nextprime(q, 1))
    {
        _sha256_k[i] = (uint32_t) _icbrt128((unsigned __int128) q << 96);
        if (i < 8)
            _sha256_h[i] = (uint32_t) _isqrt128((unsigned __int128) q << 64);
    }
}

/* st, blk -> st = SHA-256's compression of the block blk (16 words of 32
 * bits, as read big-endian) into the state st (8 words) */
static void
_build_sha256(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr sp, bp;
    slp_val i0, w[64], h[8], v[8], t1, t2, e, a;
    slong i;

    (void) n;
    if (_sha256_k[0] == 0)
        _sha256_init();
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    sp = slp_inplace(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, sp, slp_const_z64(p, 8));
    slp_arr_len(p, bp, slp_const_z64(p, 16));
    i0 = slp_const_z64(p, 0);

#define ROR(x, k) slp_rotr(p, x, slp_const_z64(p, k))
#define SHR(x, k) slp_div_2exp(p, x, slp_const_z64(p, k))
    for (i = 0; i < 16; i++)
    {
        slp_fit_length(p, 1, 1, 0);
        w[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 16; i < 64; i++)
    {
        slp_val s0, s1;

        slp_fit_length(p, 16, 32, 0);
        s0 = slp_xor(p, slp_xor(p, ROR(w[i - 15], 7), ROR(w[i - 15], 18)), SHR(w[i - 15], 3));
        s1 = slp_xor(p, slp_xor(p, ROR(w[i - 2], 17), ROR(w[i - 2], 19)), SHR(w[i - 2], 10));
        w[i] = slp_add(p, slp_add(p, s1, w[i - 7]), slp_add(p, s0, w[i - 16]));
    }
    for (i = 0; i < 8; i++)
    {
        slp_fit_length(p, 1, 1, 0);
        h[i] = v[i] = slp_load(p, sp, i0, (int32_t) i);
    }
    for (i = 0; i < 64; i++)
    {
        slp_val S1, ch, S0, maj;

        slp_fit_length(p, 32, 48, 0);
        e = v[4];
        a = v[0];
        S1 = slp_xor(p, slp_xor(p, ROR(e, 6), ROR(e, 11)), ROR(e, 25));
        ch = slp_xor(p, slp_and(p, e, v[5]), slp_and(p, slp_not(p, e), v[6]));
        t1 = slp_add(p, slp_add(p, v[7], S1), slp_add(p, ch, slp_add(p, _cu(p, _sha256_k[i]), w[i])));
        S0 = slp_xor(p, slp_xor(p, ROR(a, 2), ROR(a, 13)), ROR(a, 22));
        maj = slp_xor(p, slp_xor(p, slp_and(p, a, v[1]), slp_and(p, a, v[2])), slp_and(p, v[1], v[2]));
        t2 = slp_add(p, S0, maj);
        v[7] = v[6]; v[6] = v[5]; v[5] = v[4];
        v[4] = slp_add(p, v[3], t1);
        v[3] = v[2]; v[2] = v[1]; v[1] = v[0];
        v[0] = slp_add(p, t1, t2);
    }
#undef ROR
#undef SHR
    for (i = 0; i < 8; i++)
    {
        slp_fit_length(p, 2, 2, 0);
        slp_store(p, sp, i0, (int32_t) i, slp_add(p, h[i], v[i]));
    }
}

/* SipHash's round on v (as the reference implementation) */
static void
_sipround(slp_t p, slp_val * v, const slp_val * k)
{
    slp_fit_length(p, 16, 16, 0);
    v[0] = slp_add(p, v[0], v[1]); v[1] = slp_rotl(p, v[1], k[13]); v[1] = slp_xor(p, v[1], v[0]);
    v[0] = slp_rotl(p, v[0], k[32]);
    v[2] = slp_add(p, v[2], v[3]); v[3] = slp_rotl(p, v[3], k[16]); v[3] = slp_xor(p, v[3], v[2]);
    v[0] = slp_add(p, v[0], v[3]); v[3] = slp_rotl(p, v[3], k[21]); v[3] = slp_xor(p, v[3], v[0]);
    v[2] = slp_add(p, v[2], v[1]); v[1] = slp_rotl(p, v[1], k[17]); v[1] = slp_xor(p, v[1], v[2]);
    v[2] = slp_rotl(p, v[2], k[32]);
}

/* ap, n, k0, k1 -> SipHash-2-4 with the key (k0, k1) of the 8n bytes of
 * ap[0, n) (little-endian) */
static void
_build_siphash(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap;
    slp_val nv, k0, k1, kr[33], init[4], v[4], m, b;
    slp_loop l;
    slong i;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 16);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    k0 = slp_scalar(p, SLP_MAIN);
    k1 = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, ap, nv);
    for (i = 13; i <= 32; i++)
        kr[i] = (i == 13 || i == 16 || i == 17 || i == 21 || i == 32) ? slp_const_z64(p, i) : SLP_NONE;
    init[0] = slp_xor(p, k0, _cu(p, UWORD(0x736f6d6570736575)));
    init[1] = slp_xor(p, k1, _cu(p, UWORD(0x646f72616e646f6d)));
    init[2] = slp_xor(p, k0, _cu(p, UWORD(0x6c7967656e657261)));
    init[3] = slp_xor(p, k1, _cu(p, UWORD(0x7465646279746573)));

    l = slp_loop_begin(p, nv, 1, 1, 4, init);
    for (i = 0; i < 4; i++)
        v[i] = slp_loop_carried(l, i);
    m = slp_load(p, ap, l.index, 0);
    v[3] = slp_xor(p, v[3], m);
    _sipround(p, v, kr);
    _sipround(p, v, kr);
    v[0] = slp_xor(p, v[0], m);
    slp_fit_length(p, 8, 8, 8);
    slp_loop_end(p, l, v, v);

    slp_fit_length(p, 16, 16, 0);
    /* (8n mod 256) 2^56 */
    b = slp_mul_2exp(p, slp_set_z64(p, slp_mul_2exp(p, nv, slp_const_z64(p, 3))), slp_const_z64(p, 56));
    v[3] = slp_xor(p, v[3], b);
    _sipround(p, v, kr);
    _sipround(p, v, kr);
    v[0] = slp_xor(p, v[0], b);
    v[2] = slp_xor(p, v[2], _cu(p, 0xff));
    for (i = 0; i < 4; i++)
        _sipround(p, v, kr);
    slp_fit_length(p, 8, 8, 0);
    slp_return(p, slp_xor(p, slp_xor(p, v[0], v[1]), slp_xor(p, v[2], v[3])));
}

/* rp, st, n -> rp[i] for i < n the outputs of xoshiro256** from the state
 * st (4 limbs), which is left as it is after them */
static void
_build_xoshiro(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, sp;
    slp_val nv, i0, k17, k45, k7, c5, c9, init[4], s[4], t, next[4], res[4];
    slp_loop l;
    slong i;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 16);
    rp = slp_output(p, SLP_MAIN);
    sp = slp_inplace(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, sp, slp_const_z64(p, 4));
    i0 = slp_const_z64(p, 0);
    k17 = slp_const_z64(p, 17);
    k45 = slp_const_z64(p, 45);
    k7 = slp_const_z64(p, 7);
    c5 = _cu(p, 5);
    c9 = _cu(p, 9);
    for (i = 0; i < 4; i++)
        init[i] = slp_load(p, sp, i0, (int32_t) i);

    l = slp_loop_begin(p, nv, 1, 1, 4, init);
    for (i = 0; i < 4; i++)
        s[i] = slp_loop_carried(l, i);
    slp_store(p, rp, l.index, 0, slp_mul(p, slp_rotl(p, slp_mul(p, s[1], c5), k7), c9));
    t = slp_mul_2exp(p, s[1], k17);
    next[2] = slp_xor(p, s[2], s[0]);
    next[3] = slp_xor(p, s[3], s[1]);
    next[1] = slp_xor(p, s[1], next[2]);
    next[0] = slp_xor(p, s[0], next[3]);
    next[2] = slp_xor(p, next[2], t);
    next[3] = slp_rotl(p, next[3], k45);
    slp_loop_end(p, l, next, res);
    for (i = 0; i < 4; i++)
        slp_store(p, sp, i0, (int32_t) i, res[i]);
}

/* PCG64's multiplier (PCG_DEFAULT_MULTIPLIER_128), low and high */
#define PCG_MUL_LO UWORD(0x4385df649fccf645)
#define PCG_MUL_HI UWORD(0x2360ed051fc65da4)

/* rp, st, n -> rp[i] for i < n the outputs of PCG64 (XSL RR 128/64, as
 * numpy's: the state stepped, then output) of the state st = (lo, hi) and
 * increment (st[2], st[3]), the state left as it is after them */
static void
_build_pcg64(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, sp;
    slp_val nv, i0, ml, mh, il, ih, k58, zc, init[2], lo, hi, p0, p1, t, c, next[2], res[2];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 128, 16);
    rp = slp_output(p, SLP_MAIN);
    sp = slp_inplace(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, sp, slp_const_z64(p, 4));
    i0 = slp_const_z64(p, 0);
    ml = _cu(p, PCG_MUL_LO);
    mh = _cu(p, PCG_MUL_HI);
    k58 = slp_const_z64(p, 58);
    zc = slp_const_carry(p, 0);
    init[0] = slp_load(p, sp, i0, 0);
    init[1] = slp_load(p, sp, i0, 1);
    il = slp_load(p, sp, i0, 2);
    ih = slp_load(p, sp, i0, 3);

    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    lo = slp_loop_carried(l, 0);
    hi = slp_loop_carried(l, 1);
    /* the state times the multiplier, plus the increment, mod 2^128 */
    slp_mulfull(p, &p0, &p1, lo, ml);
    t = slp_add(p, p1, slp_add(p, slp_mul(p, lo, mh), slp_mul(p, hi, ml)));
    slp_adc(p, &next[0], &c, p0, il, zc);
    slp_adc(p, &next[1], &c, t, ih, c);
    /* hi ^ lo rotated right by the top 6 bits of hi */
    slp_store(p, rp, l.index, 0, slp_rotr(p, slp_xor(p, next[1], next[0]),
                slp_get_z64(p, slp_div_2exp(p, next[1], k58))));
    slp_loop_end(p, l, next, res);
    slp_store(p, sp, i0, 0, res[0]);
    slp_store(p, sp, i0, 1, res[1]);
}

/* Keccak-f[1600]'s round constants and rotations, of lane x + 5 y */
static ulong _keccak_rc[24];
static int _keccak_rot[25];

static void
_keccak_init(void)
{
    unsigned lfsr = 1;
    int r, j, x = 1, y = 0, t;

    /* (FIPS 202's rc, as XKCP's LFSR86540) */
    for (r = 0; r < 24; r++)
    {
        _keccak_rc[r] = 0;
        for (j = 0; j < 7; j++)
        {
            if (lfsr & 1)
                _keccak_rc[r] |= UWORD(1) << ((1 << j) - 1);
            lfsr = (lfsr & 0x80) ? ((lfsr << 1) ^ 0x71) & 0xff : lfsr << 1;
        }
    }
    _keccak_rot[0] = 0;
    for (t = 0; t < 24; t++)
    {
        int nx = y, ny = (2 * x + 3 * y) % 5;

        _keccak_rot[x + 5 * y] = ((t + 1) * (t + 2) / 2) % 64;
        x = nx;
        y = ny;
    }
}

/* st, n -> st = Keccak-f[1600] of the 25 lanes st, of its first n rounds
 * (all: 24) */
static void
_build_keccak(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr sp;
    slp_val i0, k1, a[25], b[25], c[5], d[5];
    slong r, x, y;

    if (_keccak_rc[0] == 0)
        _keccak_init();
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    sp = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, sp, slp_const_z64(p, 25));
    i0 = slp_const_z64(p, 0);
    k1 = slp_const_z64(p, 1);
    for (x = 0; x < 25; x++)
        a[x] = slp_load(p, sp, i0, (int32_t) x);

    for (r = 0; r < n; r++)
    {
        slp_fit_length(p, 256, 256, 0);
        /* theta */
        for (x = 0; x < 5; x++)
            c[x] = slp_xor(p, slp_xor(p, slp_xor(p, a[x], a[x + 5]), slp_xor(p, a[x + 10], a[x + 15])), a[x + 20]);
        for (x = 0; x < 5; x++)
            d[x] = slp_xor(p, c[(x + 4) % 5], slp_rotl(p, c[(x + 1) % 5], k1));
        for (x = 0; x < 25; x++)
            a[x] = slp_xor(p, a[x], d[x % 5]);
        /* rho and pi: B[y, 2x + 3y] = A[x, y] rotated */
        for (x = 0; x < 5; x++)
            for (y = 0; y < 5; y++)
            {
                slp_val v = a[x + 5 * y];
                int k = _keccak_rot[x + 5 * y];

                b[y + 5 * ((2 * x + 3 * y) % 5)] = (k == 0) ? v : slp_rotl(p, v, slp_const_z64(p, k));
            }
        /* chi */
        for (y = 0; y < 5; y++)
            for (x = 0; x < 5; x++)
                a[x + 5 * y] = slp_xor(p, b[x + 5 * y],
                        slp_and(p, slp_not(p, b[(x + 1) % 5 + 5 * y]), b[(x + 2) % 5 + 5 * y]));
        /* iota */
        a[0] = slp_xor(p, a[0], _cu(p, _keccak_rc[r]));
    }
    for (x = 0; x < 25; x++)
        slp_store(p, sp, i0, (int32_t) x, a[x]);
}

/* rp, ap -> rp = the 16 limbs ap sorted, by Batcher's odd-even merge sort
 * (63 comparators of a min and a max, 10 deep) */
static void
_build_sort16(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val i0, x[16];
    slong q, k, j, i;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 256, 256, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 16));
    slp_arr_len(p, ap, slp_const_z64(p, 16));
    i0 = slp_const_z64(p, 0);
    for (i = 0; i < 16; i++)
        x[i] = slp_load(p, ap, i0, (int32_t) i);
    for (q = 1; q < 16; q *= 2)
        for (k = q; k >= 1; k /= 2)
            for (j = k % q; j + k < 16; j += 2 * k)
                for (i = 0; i < k && i + j + k < 16; i++)
                    if ((i + j) / (2 * q) == (i + j + k) / (2 * q))
                    {
                        slp_val lo = slp_min(p, x[i + j], x[i + j + k]);

                        x[i + j + k] = slp_max(p, x[i + j], x[i + j + k]);
                        x[i + j] = lo;
                    }
    for (i = 0; i < 16; i++)
        slp_store(p, rp, i0, (int32_t) i, x[i]);
}

/* rp, ap, n -> rp[i] = ap[i] / 7, by the high product with the magic number
 * of 7 (of 65 bits: an add and shifts to finish, as compilers and libdivide
 * do) */
static void
_build_udiv7(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap;
    slp_val nv, mg, k1, k2, a, t;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 32, 64, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, nv);
    slp_arr_len(p, ap, nv);
    mg = _cu(p, UWORD(0x2492492492492493));
    k1 = slp_const_z64(p, 1);
    k2 = slp_const_z64(p, 2);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    a = slp_load(p, ap, l.index, 0);
    t = slp_mulhi(p, a, mg);
    slp_store(p, rp, l.index, 0,
            slp_div_2exp(p, slp_add(p, t, slp_div_2exp(p, slp_sub(p, a, t), k1)), k2));
    slp_loop_end(p, l, NULL, NULL);
}

/* Floats ********************************************************************/

/* ap, bp, rp -> rp = a b for n x n matrices of floats (n = 4), each entry
 * summed from k = 0 up */
static void
_build_mat_flt(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr rp, ap, bp;
    slp_val i0, len, a[64], b[64], s;
    slong i, j, k;

    FLINT_ASSERT(n <= 8);
    slp_init(p, ctx);
    slp_fit_length(p, 4 * n * n * n + 400, 8 * n * n * n + 800, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    rp = slp_output(p, SLP_MAIN);
    len = slp_const_z64(p, n * n);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < n * n; i++)
    {
        a[i] = slp_load(p, ap, i0, (int32_t) i);
        b[i] = slp_load(p, bp, i0, (int32_t) i);
    }
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
        {
            s = slp_mul(p, a[n * i], b[j]);
            for (k = 1; k < n; k++)
                s = slp_add(p, s, slp_mul(p, a[n * i + k], b[n * k + j]));
            slp_store(p, rp, i0, (int32_t) (n * i + j), s);
        }
}

/* The float of p's ring (double or float) nearest to v, as a constant. */
static slp_val
_cf(slp_t p, double v)
{
    float x = (float) v;

    return (_slp_ctx_float(p->ctx) == 64) ? slp_const_main(p, &v) : slp_const_main(p, &x);
}

/* ap, bp, rp, n -> rp[0] = the sum of ap[i] bp[i], left to right (as C,
 * by mul and add); rp has one element */
static void
_build_fdot(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp, rp;
    slp_val nv, z, s, res;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    rp = slp_output(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    z = _cf(p, 0);

    l = slp_loop_begin(p, nv, 1, 1, 1, &z);
    s = slp_loop_carried(l, 0);
    s = slp_add(p, s, slp_mul(p, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0)));
    slp_loop_end(p, l, &s, &res);
    slp_store(p, rp, slp_const_z64(p, 0), 0, res);
}

/* The coefficients of the polynomials: c_k = (-1)^k / (k + 1) */
#define POLY_DEG 15
static double _poly_c(slong k) { return ((k & 1) ? -1.0 : 1.0) / (double) (k + 1); }

/* The polynomial at x, of degree POLY_DEG: by Horner's rule (estrin 0) or
 * Estrin's scheme, by mul and add (as C). */
static slp_val
_poly(slp_t p, slp_val x, int estrin)
{
    slp_val c[POLY_DEG + 1], y;
    slong k, m;

    for (k = 0; k <= POLY_DEG; k++)
        c[k] = _cf(p, _poly_c(k));
    if (!estrin)
    {
        y = c[POLY_DEG];
        for (k = POLY_DEG - 1; k >= 0; k--)
            y = slp_add(p, slp_mul(p, y, x), c[k]);
        return y;
    }
    /* pairs, by x, x^2, x^4, ... */
    for (m = POLY_DEG + 1; m > 1; m /= 2)
    {
        for (k = 0; k < m / 2; k++)
            c[k] = slp_add(p, c[2 * k], slp_mul(p, c[2 * k + 1], x));
        if (m > 2)
            x = slp_mul(p, x, x);
    }
    return c[0];
}

/* xp, yp, n -> yp[i] = the polynomial at xp[i] */
static void
_build_poly_n(slp_t p, gr_ctx_t ctx, slong n, int estrin)
{
    slp_arr xp, yp;
    slp_val nv;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 128, 128, 8);
    xp = slp_input(p, SLP_MAIN);
    yp = slp_output(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, xp, nv);
    slp_arr_len(p, yp, nv);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    slp_store(p, yp, l.index, 0, _poly(p, slp_load(p, xp, l.index, 0), estrin));
    slp_loop_end(p, l, NULL, NULL);
}

static void _build_horner_n(slp_t p, gr_ctx_t ctx, slong n) { _build_poly_n(p, ctx, n, 0); }
static void _build_estrin_n(slp_t p, gr_ctx_t ctx, slong n) { _build_poly_n(p, ctx, n, 1); }

/* (s, e) with s + e = a + b exactly, s = a + b rounded (TwoSum) */
static void
_two_sum(slp_t p, slp_val * s, slp_val * e, slp_val a, slp_val b)
{
    slp_val z;

    *s = slp_add(p, a, b);
    z = slp_sub(p, *s, a);
    *e = slp_add(p, slp_sub(p, a, slp_sub(p, *s, z)), slp_sub(p, b, z));
}

/* (h, e) with h + e = a b exactly, h = a b rounded (TwoProd, by FMA) */
static void
_two_prod(slp_t p, slp_val * h, slp_val * e, slp_val a, slp_val b)
{
    *h = slp_mul(p, a, b);
    *e = slp_fma(p, a, b, slp_neg(p, *h));
}

/* ap, bp, rp, n -> rp[0] = the sum of ap[i] bp[i] as if computed in twice
 * the precision (Ogita, Rump and Oishi's Dot2); rp has one element */
static void
_build_dot2(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp, rp;
    slp_val nv, init[2], s, c, h, e, t, u, next[2], res[2];
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    rp = slp_output(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, nv);
    slp_arr_len(p, bp, nv);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    init[0] = init[1] = _cf(p, 0);

    slp_exact_begin(p);
    l = slp_loop_begin(p, nv, 1, 1, 2, init);
    s = slp_loop_carried(l, 0);
    c = slp_loop_carried(l, 1);
    _two_prod(p, &h, &e, slp_load(p, ap, l.index, 0), slp_load(p, bp, l.index, 0));
    _two_sum(p, &t, &u, s, h);
    next[0] = t;
    next[1] = slp_add(p, c, slp_add(p, u, e));
    slp_loop_end(p, l, next, res);
    slp_store(p, rp, slp_const_z64(p, 0), 0, slp_add(p, res[0], res[1]));
    slp_exact_end(p);
}

/* xp, yp, n -> yp[i] = the polynomial at xp[i], by Horner's rule
 * compensated (Graillat, Langlois and Louvet): as if in twice the
 * precision */
static void
_build_comphorner(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr xp, yp;
    slp_val nv, x, r, cr, h, e, t, u;
    slp_loop l;
    slong k;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 256, 256, 8);
    xp = slp_input(p, SLP_MAIN);
    yp = slp_output(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, xp, nv);
    slp_arr_len(p, yp, nv);

    slp_exact_begin(p);
    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    x = slp_load(p, xp, l.index, 0);
    r = _cf(p, _poly_c(POLY_DEG));
    cr = _cf(p, 0);
    for (k = POLY_DEG - 1; k >= 0; k--)
    {
        _two_prod(p, &h, &e, r, x);
        _two_sum(p, &t, &u, h, _cf(p, _poly_c(k)));
        r = t;
        cr = slp_fma(p, cr, x, slp_add(p, e, u));
    }
    slp_store(p, yp, l.index, 0, slp_add(p, r, cr));
    slp_loop_end(p, l, NULL, NULL);
    slp_exact_end(p);
}

/* ap, bp, rp, 2 n, n -> rp[i] = ap[i] bp[i] for i < n, of double-doubles
 * (hi, lo) in pairs of words: the product of the his by TwoProd, the cross
 * products added to its error, and renormalised (as QD's sloppy mul) */
static void
_build_ddmul(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp, rp;
    slp_val nv, len, i, ah, al, bh, bl, h, e, rh, rl;
    slp_loop l;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    rp = slp_output(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    slp_arr_len(p, rp, len);

    l = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    i = slp_add(p, l.index, l.index);
    ah = slp_load(p, ap, i, 0);
    al = slp_load(p, ap, i, 1);
    bh = slp_load(p, bp, i, 0);
    bl = slp_load(p, bp, i, 1);
    _two_prod(p, &h, &e, ah, bh);
    e = slp_fma(p, ah, bl, e);
    e = slp_fma(p, al, bh, e);
    rh = slp_add(p, h, e);
    rl = slp_sub(p, e, slp_sub(p, rh, h));
    slp_store(p, rp, i, 0, rh);
    slp_store(p, rp, i, 1, rl);
    slp_loop_end(p, l, NULL, NULL);
}

/* The DFT of the n complex values x (re, im) into y, as x_k sum w^(jk) for
 * w = e^(-2 pi i / n), by radix 2 (decimation in time), straight-line:
 * twiddles of 1 and -i taken as no product, others as 4 mul and 2 add */
#define PI 3.14159265358979323846

static void
_fft_rec(slp_t p, slp_val * y, const slp_val * x, slong n, slong stride)
{
    slp_val e[128], o[128];
    slong k;

    if (n == 1)
    {
        y[0] = x[0];
        y[1] = x[1];
        return;
    }
    _fft_rec(p, e, x, n / 2, 2 * stride);
    _fft_rec(p, o, x + 2 * stride, n / 2, 2 * stride);
    for (k = 0; k < n / 2; k++)
    {
        slp_val tr, ti, ar = o[2 * k], ai = o[2 * k + 1];

        if (k == 0)
        {
            tr = ar;
            ti = ai;
        }
        else if (4 * k == n)
        {
            /* (-i) (ar + i ai) = ai - i ar */
            tr = ai;
            ti = slp_neg(p, ar);
        }
        else
        {
            double c = cos(2 * PI * k / n), sn = -sin(2 * PI * k / n);
            slp_val wc = _cf(p, c), ws = _cf(p, sn);

            tr = slp_sub(p, slp_mul(p, ar, wc), slp_mul(p, ai, ws));
            ti = slp_add(p, slp_mul(p, ar, ws), slp_mul(p, ai, wc));
        }
        y[2 * k] = slp_add(p, e[2 * k], tr);
        y[2 * k + 1] = slp_add(p, e[2 * k + 1], ti);
        y[2 * (k + n / 2)] = slp_sub(p, e[2 * k], tr);
        y[2 * (k + n / 2) + 1] = slp_sub(p, e[2 * k + 1], ti);
    }
}

/* xp, yp -> yp = the DFT of the n complex values of xp (see _fft_rec) */
static void
_build_fft(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr xp, yp;
    slp_val len, i0, x[128], y[128];
    slong k;

    FLINT_ASSERT(n <= 64);
    slp_init(p, ctx);
    slp_fit_length(p, 64 * n + 64, 64 * n + 64, 8);
    xp = slp_input(p, SLP_MAIN);
    yp = slp_output(p, SLP_MAIN);
    len = slp_const_z64(p, 2 * n);
    slp_arr_len(p, xp, len);
    slp_arr_len(p, yp, len);
    i0 = slp_const_z64(p, 0);
    for (k = 0; k < 2 * n; k++)
        x[k] = slp_load(p, xp, i0, (int32_t) k);
    _fft_rec(p, y, x, n, 1);
    for (k = 0; k < 2 * n; k++)
        slp_store(p, yp, i0, (int32_t) k, y[k]);
}

/* tp, 6 n, rp, n -> rp[i] = the orientation of the points a, b, c (tp[6 i] on:
 * ax, ay, bx, by, cx, cy), as det = (ax - cx)(by - cy) - (ay - cy)(bx - cx),
 * if its sign is certain by the error bound of Shewchuk's orient2d (its
 * fast stage), else 0 (for the exact stages) */
static void
_build_orient2d(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr tp, rp;
    slp_val nv, len, i, c[6], l, r, det, bound;
    slp_loop lp;
    slong k;
    double eps = 0x1p-53;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 8);
    tp = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    rp = slp_output(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, tp, len);
    slp_arr_len(p, rp, nv);

    lp = slp_loop_begin(p, nv, 1, 1, 0, NULL);
    i = slp_mul(p, lp.index, slp_const_z64(p, 6));
    for (k = 0; k < 6; k++)
        c[k] = slp_load(p, tp, i, (int32_t) k);
    l = slp_mul(p, slp_sub(p, c[0], c[4]), slp_sub(p, c[3], c[5]));
    r = slp_mul(p, slp_sub(p, c[1], c[5]), slp_sub(p, c[2], c[4]));
    det = slp_sub(p, l, r);
    bound = slp_mul(p, _cf(p, (3 + 16 * eps) * eps), slp_add(p, slp_abs(p, l), slp_abs(p, r)));
    slp_store(p, rp, lp.index, 0, slp_sel(p, slp_le(p, bound, slp_abs(p, det)), det, _cf(p, 0)));
    slp_loop_end(p, lp, NULL, NULL);
}

/* Programs for batches *******************************************************************/

/* Programs of one instance, for _bench_batches to make batches of. */

/* ap, bp, xp -> xp = A^(-1) b, for A symmetric positive definite, n x n,
 * its lower triangle by rows in ap: by Cholesky's A = L L^T and two
 * triangular solves (n square roots and divisions) */
#define CHOL_MAX 8

static void
_build_cholsolve(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, bp, xp;
    slp_val i0, a[CHOL_MAX][CHOL_MAX], d[CHOL_MAX], x[CHOL_MAX], len;
    slong i, j, k;

    FLINT_ASSERT(n <= CHOL_MAX);
    slp_init(p, ctx);
    slp_fit_length(p, n * n * n + 8 * n * n, n * n * n + 8 * n * n, 8);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    xp = slp_output(p, SLP_MAIN);
    len = slp_const_z64(p, n);
    slp_arr_len(p, ap, slp_const_z64(p, n * (n + 1) / 2));
    slp_arr_len(p, bp, len);
    slp_arr_len(p, xp, len);
    i0 = slp_const_z64(p, 0);

    /* L below the diagonal of a, and d = the inverses of its diagonal */
    for (i = 0; i < n; i++)
        for (j = 0; j <= i; j++)
        {
            a[i][j] = slp_load(p, ap, i0, (int32_t) (i * (i + 1) / 2 + j));
            for (k = 0; k < j; k++)
                a[i][j] = slp_sub(p, a[i][j], slp_mul(p, a[i][k], a[j][k]));
            if (j < i)
                a[i][j] = slp_mul(p, a[i][j], d[j]);
            else
                d[i] = slp_inv(p, slp_sqrt(p, a[i][i]));
        }

    for (i = 0; i < n; i++)
    {
        x[i] = slp_load(p, bp, i0, (int32_t) i);
        for (k = 0; k < i; k++)
            x[i] = slp_sub(p, x[i], slp_mul(p, a[i][k], x[k]));
        x[i] = slp_mul(p, x[i], d[i]);
    }
    for (i = n - 1; i >= 0; i--)
    {
        for (k = i + 1; k < n; k++)
            x[i] = slp_sub(p, x[i], slp_mul(p, a[k][i], x[k]));
        x[i] = slp_mul(p, x[i], d[i]);
        slp_store(p, xp, i0, (int32_t) i, x[i]);
    }
}

/* Lorenz's system, with its usual sigma and beta */
#define LORENZ_SIGMA 10.0
#define LORENZ_BETA (8.0 / 3.0)
#define LORENZ_H 0.01

static void
_lorenz(slp_t p, slp_val * f, const slp_val * y, slp_val rho)
{
    f[0] = slp_mul(p, _cf(p, LORENZ_SIGMA), slp_sub(p, y[1], y[0]));
    f[1] = slp_sub(p, slp_mul(p, y[0], slp_sub(p, rho, y[2])), y[1]);
    f[2] = slp_sub(p, slp_mul(p, y[0], y[1]), slp_mul(p, _cf(p, LORENZ_BETA), y[2]));
}

/* yp, rho, n -> yp = the state yp (x, y, z) after n steps of length
 * LORENZ_H of the classical Runge-Kutta method */
static void
_build_lorenz(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr yp;
    slp_val rho, nv, i0, y[3], t[3], k[4][3], s, res[3];
    slp_loop l;
    slong i, j;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 128, 128, 16);
    yp = slp_inplace(p, SLP_MAIN);
    rho = slp_scalar(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, yp, slp_const_z64(p, 3));
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < 3; i++)
        y[i] = slp_load(p, yp, i0, (int32_t) i);
    l = slp_loop_begin(p, nv, 1, 1, 3, y);
    for (i = 0; i < 3; i++)
        t[i] = y[i] = slp_loop_carried(l, i);
    for (j = 0; j < 4; j++)
    {
        _lorenz(p, k[j], t, rho);
        for (i = 0; i < 3 && j < 3; i++)
            t[i] = slp_add(p, y[i], slp_mul(p, _cf(p, (j == 2) ? LORENZ_H : LORENZ_H / 2), k[j][i]));
    }
    for (i = 0; i < 3; i++)
    {
        s = slp_add(p, k[1][i], k[2][i]);
        s = slp_add(p, slp_add(p, k[0][i], k[3][i]), slp_add(p, s, s));
        t[i] = slp_add(p, y[i], slp_mul(p, _cf(p, LORENZ_H / 6), s));
    }
    slp_loop_end(p, l, t, res);
    for (i = 0; i < 3; i++)
        slp_store(p, yp, i0, (int32_t) i, res[i]);
}

/* xp, yp, cp, sp, n -> yp = the n samples xp after BIQUADS second-order
 * sections, one after the other, with coefficients b0, b1, b2, a1, a2 each
 * in cp, and two words of state each in sp, updated (transposed direct form
 * II) */
#define BIQUADS 2

static void
_build_biquad(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr xp, yp, cp, sp;
    slp_val nv, i0, c[5 * BIQUADS], s[2 * BIQUADS], next[2 * BIQUADS], res[2 * BIQUADS], x, y;
    slp_loop l;
    slong k;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 16);
    xp = slp_input(p, SLP_MAIN);
    yp = slp_output(p, SLP_MAIN);
    cp = slp_input(p, SLP_MAIN);
    sp = slp_inplace(p, SLP_MAIN);
    nv = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, xp, nv);
    slp_arr_len(p, yp, nv);
    slp_arr_len(p, cp, slp_const_z64(p, 5 * BIQUADS));
    slp_arr_len(p, sp, slp_const_z64(p, 2 * BIQUADS));
    i0 = slp_const_z64(p, 0);

    for (k = 0; k < 5 * BIQUADS; k++)
        c[k] = slp_load(p, cp, i0, (int32_t) k);
    for (k = 0; k < 2 * BIQUADS; k++)
        s[k] = slp_load(p, sp, i0, (int32_t) k);
    l = slp_loop_begin(p, nv, 1, 1, 2 * BIQUADS, s);
    x = slp_load(p, xp, l.index, 0);
    for (k = 0; k < BIQUADS; k++)
    {
        const slp_val * b = c + 5 * k;
        slp_val s0 = slp_loop_carried(l, 2 * k), s1 = slp_loop_carried(l, 2 * k + 1);

        y = slp_add(p, slp_mul(p, b[0], x), s0);
        next[2 * k] = slp_add(p, slp_sub(p, slp_mul(p, b[1], x), slp_mul(p, b[3], y)), s1);
        next[2 * k + 1] = slp_sub(p, slp_mul(p, b[2], x), slp_mul(p, b[4], y));
        x = y;
    }
    slp_store(p, yp, l.index, 0, x);
    slp_loop_end(p, l, next, res);
    for (k = 0; k < 2 * BIQUADS; k++)
        slp_store(p, sp, i0, (int32_t) k, res[k]);
}

static void
_cross(slp_t p, slp_val * r, const slp_val * a, const slp_val * b)
{
    slong i;

    for (i = 0; i < 3; i++)
    {
        slong j = (i + 1) % 3, k = (i + 2) % 3;

        r[i] = slp_sub(p, slp_mul(p, a[j], b[k]), slp_mul(p, a[k], b[j]));
    }
}

static slp_val
_dot3(slp_t p, const slp_val * a, const slp_val * b)
{
    slp_val s = slp_mul(p, a[0], b[0]);

    s = slp_add(p, s, slp_mul(p, a[1], b[1]));
    return slp_add(p, s, slp_mul(p, a[2], b[2]));
}

/* tp, rp -> the t > 0 for which the ray o + t d (o, d in rp) meets the
 * triangle tp (three points), or -1 if it does not: Moller and Trumbore's
 * test, given up as soon as a barycentric coordinate is out of range */
static void
_build_raytri(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr tp, rp;
    slp_val i0, a[9], r[6], e1[3], e2[3], pv[3], tv[3], qv[3], inv, u, v, t, zero, one, miss;
    slp_cond h, g;
    slong k;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 128, 128, 16);
    tp = slp_input(p, SLP_MAIN);
    rp = slp_input(p, SLP_MAIN);
    slp_arr_len(p, tp, slp_const_z64(p, 9));
    slp_arr_len(p, rp, slp_const_z64(p, 6));
    i0 = slp_const_z64(p, 0);
    zero = _cf(p, 0);
    one = _cf(p, 1);
    miss = _cf(p, -1);

    for (k = 0; k < 9; k++)
        a[k] = slp_load(p, tp, i0, (int32_t) k);
    for (k = 0; k < 6; k++)
        r[k] = slp_load(p, rp, i0, (int32_t) k);
    for (k = 0; k < 3; k++)
    {
        e1[k] = slp_sub(p, a[3 + k], a[k]);
        e2[k] = slp_sub(p, a[6 + k], a[k]);
        tv[k] = slp_sub(p, r[k], a[k]);
    }
    _cross(p, pv, r + 3, e2);
    /* (infinite if the ray is parallel to the triangle: then u is infinite
       or NaN, and this is a miss) */
    inv = slp_inv(p, _dot3(p, e1, pv));
    u = slp_mul(p, _dot3(p, tv, pv), inv);

    h = slp_if(p, slp_and(p, slp_le(p, zero, u), slp_le(p, u, one)), 1);
    _cross(p, qv, tv, e1);
    v = slp_mul(p, _dot3(p, r + 3, qv), inv);
    g = slp_if(p, slp_and(p, slp_le(p, zero, v), slp_le(p, slp_add(p, u, v), one)), 1);
    t = slp_mul(p, _dot3(p, e2, qv), inv);
    t = slp_sel(p, slp_lt(p, zero, t), t, miss);
    slp_else(p, g, &t);
    slp_fi(p, g, &miss, &t);
    slp_else(p, h, &t);
    slp_fi(p, h, &miss, &t);
    slp_return(p, t);
}

/* e^x for doubles |x| < 700: x = k log(2) + r, a Taylor polynomial of
 * e^r, and 2^k by its bits (k from those of x / log(2) + 1.5 2^52) */
static slp_val
_exp(slp_t p, slp_val x)
{
    double shift = 0x1.8p52, f = 1;
    slp_val t, k, r, y;
    int64_t w;
    slong i;

    memcpy(&w, &shift, 8);
    t = slp_add(p, slp_mul(p, x, _cf(p, 1.4426950408889634)), _cf(p, shift));
    k = slp_sub(p, slp_get_bits(p, t), slp_const_z64(p, w));
    t = slp_neg(p, slp_sub(p, t, _cf(p, shift)));
    r = slp_fma(p, t, _cf(p, 0x1.62e42fefa39efp-1), x);
    r = slp_fma(p, t, _cf(p, 0x1.abc9e3b39803fp-56), r);
    for (i = 2; i <= 13; i++)
        f *= (double) i;
    y = _cf(p, 1 / f);
    for (i = 13; i >= 1; i--)
    {
        f /= (double) i;
        y = slp_add(p, slp_mul(p, y, r), _cf(p, 1 / f));
    }
    k = slp_mul_2exp(p, slp_add(p, k, slp_const_z64(p, 1023)), slp_const_z64(p, 52));
    return slp_mul(p, y, slp_set_bits(p, k));
}

/* log(x) for normal doubles x > 0: x = 2^e m by its bits, m from sqrt(1/2)
 * to sqrt(2), and the series of 2 atanh((m - 1) / (m + 1)) */
static slp_val
_log(slp_t p, slp_val x)
{
    slp_val w = slp_get_bits(p, x), e, m, c, one = _cf(p, 1), z, z2, y;
    slong i;

    e = slp_sub(p, slp_div_2exp(p, w, slp_const_z64(p, 52)), slp_const_z64(p, 1023));
    m = slp_and(p, w, slp_const_z64(p, (INT64_C(1) << 52) - 1));
    m = slp_set_bits(p, slp_or(p, m, slp_const_z64(p, INT64_C(1023) << 52)));
    e = slp_set_z64(p, e);
    c = slp_lt(p, _cf(p, 1.4142135623730951), m);
    m = slp_sel(p, c, slp_mul(p, m, _cf(p, 0.5)), m);
    e = slp_sel(p, c, slp_add(p, e, one), e);
    z = slp_div(p, slp_sub(p, m, one), slp_add(p, m, one));
    z2 = slp_mul(p, z, z);
    y = _cf(p, 2.0 / 21);
    for (i = 19; i >= 1; i -= 2)
        y = slp_add(p, slp_mul(p, y, z2), _cf(p, 2.0 / (double) i));
    return slp_add(p, slp_mul(p, y, z), slp_mul(p, e, _cf(p, 0.6931471805599453)));
}

/* The normal distribution function by Abramowitz and Stegun's 26.2.17 (to
 * 7.5e-8), as PARSEC's blackscholes: with q its value at -|x|. */
static const double _cndf_c[5] = { 0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429 };
#define CNDF_K 0.2316419
#define CNDF_S 0.3989422804014327      /* 1 / sqrt(2 pi) */

static slp_val
_cndf(slp_t p, slp_val x)
{
    slp_val one = _cf(p, 1), k, q, d;
    slong i;

    k = slp_inv(p, slp_add(p, one, slp_mul(p, _cf(p, CNDF_K), slp_abs(p, x))));
    q = _cf(p, _cndf_c[4]);
    for (i = 3; i >= 0; i--)
        q = slp_add(p, slp_mul(p, q, k), _cf(p, _cndf_c[i]));
    d = slp_mul(p, _cf(p, CNDF_S), _exp(p, slp_mul(p, _cf(p, -0.5), slp_mul(p, x, x))));
    q = slp_mul(p, slp_mul(p, q, k), d);
    return slp_sel(p, slp_lt(p, x, _cf(p, 0)), q, slp_sub(p, one, q));
}

/* ap, rp -> rp = the prices of a call and a put by Black and Scholes, for
 * the price, the strike, the years left, the rate and the volatility ap */
static void
_build_bscholes(slp_t p, gr_ctx_t ctx, slong n)
{
    slp_arr ap, rp;
    slp_val i0, a[5], s, d1, d2, k, call;
    slong i;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 512, 512, 16);
    ap = slp_input(p, SLP_MAIN);
    rp = slp_output(p, SLP_MAIN);
    slp_arr_len(p, ap, slp_const_z64(p, 5));
    slp_arr_len(p, rp, slp_const_z64(p, 2));
    i0 = slp_const_z64(p, 0);

    for (i = 0; i < 5; i++)
        a[i] = slp_load(p, ap, i0, (int32_t) i);
    s = slp_mul(p, a[4], slp_sqrt(p, a[2]));
    d1 = slp_add(p, a[3], slp_mul(p, _cf(p, 0.5), slp_mul(p, a[4], a[4])));
    d1 = slp_add(p, _log(p, slp_div(p, a[0], a[1])), slp_mul(p, d1, a[2]));
    d1 = slp_div(p, d1, s);
    d2 = slp_sub(p, d1, s);
    k = slp_mul(p, a[1], _exp(p, slp_neg(p, slp_mul(p, a[3], a[2]))));
    call = slp_sub(p, slp_mul(p, a[0], _cndf(p, d1)), slp_mul(p, k, _cndf(p, d2)));
    slp_store(p, rp, i0, 0, call);
    /* (by the parity of calls and puts) */
    slp_store(p, rp, i0, 1, slp_add(p, slp_sub(p, call, a[0]), k));
}

/* A function of blst (github.com/supranational/blst), from the shared
 * library at SLP_BENCH_BLST (built as cc -O2 -fno-builtin -fPIC -shared
 * src/server.c build/assembly.S, with -D__ADX__ on x86-64 with ADX), or
 * NULL */
static void *
_blst(const char * name)
{
    static void * lib = NULL;
    static int tried = 0;

    if (!tried)
    {
        const char * path = getenv("SLP_BENCH_BLST");

        tried = 1;
        if (path != NULL)
            lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    return (lib != NULL) ? dlsym(lib, name) : NULL;
}

static void * _ref_blst_fr(slong n) { (void) n; return _blst("blst_fr_mul"); }
static void * _ref_blst_fp2(slong n) { (void) n; return _blst("blst_fp2_mul"); }
static void * _ref_blst_fp12(slong n) { (void) n; return _blst("blst_fp12_mul"); }
static void * _ref_blst_dbl(slong n) { (void) n; return _blst("blst_p1_double"); }
static void * _ref_blst_fp(slong n) { (void) n; return _blst("blst_fp_mul"); }

/* FLINT's nmod functions, called as the kernels (n after their arguments) */
static nmod_t _nm_mod;
static dot_params_t _nm_params;

static void
_nm_shoup(nn_ptr r, nn_srcptr a, slong len, ulong p, ulong c, ulong cpre)
{
    (void) p; (void) cpre;
    _nmod_vec_scalar_mul_nmod_shoup(r, a, len, c, _nm_mod);
}

static ulong
_nm_dot(nn_srcptr a, nn_srcptr b, slong len, ulong p, ulong ninv, ulong norm)
{
    (void) p; (void) ninv; (void) norm;
    return _nmod_vec_dot(a, b, len, _nm_mod, _nm_params);
}

static ulong
_nm_powmod(ulong a, ulong e, slong bits, ulong p, ulong ninv)
{
    return n_powmod2_preinv(a, (bits < FLINT_BITS) ? e & ((UWORD(1) << bits) - 1) : e, p, ninv);
}

static void * _ref_nm_shoup(slong n) { (void) n; nmod_init(&_nm_mod, _nm62[NM_P]); return (void *) _nm_shoup; }
static void * _ref_nm_dot2(slong n)
{
    nmod_init(&_nm_mod, _nm50[NM_P]);
    _nm_params = _nmod_vec_dot_params(n, _nm_mod);
    return (void *) _nm_dot;
}
static void * _ref_nm_dot3(slong n)
{
    nmod_init(&_nm_mod, _nm62[NM_P]);
    _nm_params = _nmod_vec_dot_params(n, _nm_mod);
    return (void *) _nm_dot;
}
static void * _ref_nm_powmod(slong n) { (void) n; return (void *) _nm_powmod; }

/* fq_nmod_mul without its allocations: _nmod_poly_mul and _fq_nmod_reduce
 * (the degree n of the field asked for last) */
static slong _fq_d;
static void
_fq_mul(nn_ptr r, nn_srcptr a, nn_srcptr b)
{
    const fq_nmod_ctx_struct * Q = _fq(_fq_d);
    ulong t[16];

    _nmod_poly_mul(t, a, _fq_d, b, _fq_d, Q->mod);
    _fq_nmod_reduce(t, 2 * _fq_d - 1, Q);
    _nmod_vec_set(r, t, _fq_d);
}
static void * _ref_fq_mul(slong n) { _fq_d = n; return (void *) _fq_mul; }

/* FLINT's functions for the programs over Z/nZ, n that of _nm_mod */
static ulong _zn_dot(nn_srcptr a, nn_srcptr b, slong len) { return _nmod_vec_dot(a, b, len, _nm_mod, _nm_params); }
static void _zn_mul(nn_ptr r, nn_srcptr a, nn_srcptr b, slong len) { _nmod_vec_mul(r, a, b, len, _nm_mod); }
static void _zn_scal(nn_ptr r, nn_srcptr a, slong len) { _nmod_vec_scalar_mul_nmod(r, a, len, _zn_c(_nm_mod.n), _nm_mod); }
static void _zn_axpy(nn_ptr r, nn_srcptr a, slong len) { _nmod_vec_scalar_addmul_nmod(r, a, len, _zn_c(_nm_mod.n), _nm_mod); }
static ulong _zn_eval(nn_srcptr c, slong len, ulong x) { return _nmod_poly_evaluate_nmod(c, len, x, _nm_mod); }

static slong _zn_mat_n;
static void
_zn_mat(nn_ptr r, nn_srcptr a, nn_srcptr b)
{
    nmod_mat_t m[3];
    slong k;

    for (k = 0; k < 3; k++)
    {
        m[k]->entries = (k == 0) ? r : (nn_ptr) ((k == 1) ? a : b);
        m[k]->r = m[k]->c = m[k]->stride = _zn_mat_n;
        m[k]->mod = _nm_mod;
    }
    nmod_mat_mul(m[0], m[1], m[2]);
}

/* _ref_zn_NAME_BITS: f, called with the modulus of _nmBITS */
#define ZN_REF(name, bits, f) \
static void * \
_ref_zn_##name##_##bits(slong n) \
{ \
    nmod_init(&_nm_mod, _nm##bits[NM_P]); \
    _nm_params = _nmod_vec_dot_params(n, _nm_mod); \
    _zn_mat_n = n; \
    return (void *) f; \
}
ZN_REF(mul, 32, _zn_mul)
ZN_REF(mul, 62, _zn_mul)
ZN_REF(mul, 63, _zn_mul)
ZN_REF(mul, 64, _zn_mul)
ZN_REF(scal, 32, _zn_scal)
ZN_REF(scal, 62, _zn_scal)
ZN_REF(scal, 63, _zn_scal)
ZN_REF(scal, 64, _zn_scal)
ZN_REF(axpy, 32, _zn_axpy)
ZN_REF(axpy, 62, _zn_axpy)
ZN_REF(axpy, 63, _zn_axpy)
ZN_REF(axpy, 64, _zn_axpy)
ZN_REF(dot, 21, _zn_dot)
ZN_REF(dot, 32, _zn_dot)
ZN_REF(dot, 50, _zn_dot)
ZN_REF(dot, 62, _zn_dot)
ZN_REF(dot, 63, _zn_dot)
ZN_REF(dot, 64, _zn_dot)
ZN_REF(eval, 32, _zn_eval)
ZN_REF(eval, 50, _zn_eval)
ZN_REF(eval, 60, _zn_eval)
ZN_REF(eval, 62, _zn_eval)
ZN_REF(eval, 63, _zn_eval)
ZN_REF(eval, 64, _zn_eval)
ZN_REF(mat, 50, _zn_mat)
ZN_REF(mat, 60, _zn_mat)
#undef ZN_REF

/* mpn_addmul_2, which GMP does not export, as two mpn_addmul_1 */
static ulong
_addmul_2(nn_ptr rp, nn_srcptr up, slong rlen, slong n, ulong v0, ulong v1)
{
    (void) rlen;
    rp[n] = mpn_addmul_1(rp, up, n, v0);
    return mpn_addmul_1(rp + 1, up, n, v1);
}

static void * _ref_submul_1(slong n) { (void) n; return (void *) mpn_submul_1; }
static void * _ref_addmul_2(slong n) { (void) n; return (void *) _addmul_2; }
static void * _ref_lshift(slong n) { (void) n; return (void *) mpn_lshift; }
static void * _ref_divrem_1(slong n) { (void) n; return (void *) flint_mpn_divrem_1_preinv; }
static void * _ref_divexact_1(slong n) { (void) n; return (void *) mpn_divexact_1; }

static void * _ref_add_n(slong n) { (void) n; return (void *) mpn_add_n; }
static void * _ref_sub_n(slong n) { (void) n; return (void *) mpn_sub_n; }
static void * _ref_mul_1(slong n) { (void) n; return (void *) mpn_mul_1; }
static void * _ref_addmul_1(slong n) { (void) n; return (void *) mpn_addmul_1; }
/* (called with n after its three arguments, which the tables of arm64 take) */
static void * _ref_mul_n(slong n)
{
    if (!FLINT_HAVE_MUL_N_FUNC(n))
        return NULL;
#ifdef FLINT_MPN_MUL_FUNC_N_TAB_WIDTH
    return (void *) flint_mpn_mul_func_n_tab[n];
#else
    return (void *) flint_mpn_mul_n_func_tab[n];
#endif
}

static void * _ref_sqr_n(slong n)
{
    return FLINT_HAVE_SQR_FUNC(n) ? (void *) flint_mpn_sqr_func_tab[n] : NULL;
}

/* (FLINT's are exact for n <= 2) */
static void * _ref_mulhi_n(slong n)
{
    return (n > 2 && FLINT_HAVE_MULHIGH_FUNC(n)) ? (void *) flint_mpn_mulhigh_func_tab[n] : NULL;
}

static void * _ref_sqrhi_n(slong n)
{
    return (n > 2 && FLINT_HAVE_SQRHIGH_FUNC(n)) ? (void *) flint_mpn_sqrhigh_func_tab[n] : NULL;
}

/* (flint_mpn_mullow_n, of the size last asked for) */
static slong _mullo_n;
static mp_limb_t _mullo(mp_ptr r, mp_srcptr a, mp_srcptr b)
{
    return flint_mpn_mullow_n(r, a, b, _mullo_n);
}
static void * _ref_mullo_n(slong n)
{
    _mullo_n = n;
    return (void *) _mullo;
}

/* References of the integer kernels: the same in plain C (each checked first
 * on a known answer, see _known_answers) */
static uint32_t _rotl32(uint32_t a, int k) { return (a << k) | (a >> (32 - k)); }
static uint32_t _rotr32(uint32_t a, int k) { return (a >> k) | (a << (32 - k)); }
static uint64_t _rotl64(uint64_t a, int k) { return (k == 0) ? a : (a << k) | (a >> (64 - k)); }

#define QR32(a, b, c, d) \
    (x[a] += x[b], x[d] = _rotl32(x[d] ^ x[a], 16), x[c] += x[d], x[b] = _rotl32(x[b] ^ x[c], 12), \
     x[a] += x[b], x[d] = _rotl32(x[d] ^ x[a], 8), x[c] += x[d], x[b] = _rotl32(x[b] ^ x[c], 7))
static void
_chacha20(uint32_t * out, const uint32_t * in)
{
    uint32_t x[16];
    int i;

    memcpy(x, in, sizeof(x));
    for (i = 0; i < 10; i++)
    {
        QR32(0, 4, 8, 12); QR32(1, 5, 9, 13); QR32(2, 6, 10, 14); QR32(3, 7, 11, 15);
        QR32(0, 5, 10, 15); QR32(1, 6, 11, 12); QR32(2, 7, 8, 13); QR32(3, 4, 9, 14);
    }
    for (i = 0; i < 16; i++)
        out[i] = x[i] + in[i];
}
#undef QR32

static void
_sha256(uint32_t * st, const uint32_t * blk)
{
    uint32_t w[64], v[8];
    int i;

    for (i = 0; i < 16; i++)
        w[i] = blk[i];
    for (i = 16; i < 64; i++)
        w[i] = (_rotr32(w[i - 2], 17) ^ _rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10)) + w[i - 7]
             + (_rotr32(w[i - 15], 7) ^ _rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 16];
    memcpy(v, st, sizeof(v));
    for (i = 0; i < 64; i++)
    {
        uint32_t e = v[4], a = v[0];
        uint32_t t1 = v[7] + (_rotr32(e, 6) ^ _rotr32(e, 11) ^ _rotr32(e, 25)) + ((e & v[5]) ^ (~e & v[6]))
                    + _sha256_k[i] + w[i];
        uint32_t t2 = (_rotr32(a, 2) ^ _rotr32(a, 13) ^ _rotr32(a, 22)) + ((a & v[1]) ^ (a & v[2]) ^ (v[1] & v[2]));

        memmove(v + 1, v, 7 * sizeof(uint32_t));
        v[4] += t1;
        v[0] = t1 + t2;
    }
    for (i = 0; i < 8; i++)
        st[i] += v[i];
}

#define SIPROUND \
    (v0 += v1, v1 = _rotl64(v1, 13), v1 ^= v0, v0 = _rotl64(v0, 32), v2 += v3, v3 = _rotl64(v3, 16), \
     v3 ^= v2, v0 += v3, v3 = _rotl64(v3, 21), v3 ^= v0, v2 += v1, v1 = _rotl64(v1, 17), v1 ^= v2, \
     v2 = _rotl64(v2, 32))
static uint64_t
_siphash(const uint64_t * ap, slong n, uint64_t k0, uint64_t k1)
{
    uint64_t v0 = k0 ^ UWORD(0x736f6d6570736575), v1 = k1 ^ UWORD(0x646f72616e646f6d);
    uint64_t v2 = k0 ^ UWORD(0x6c7967656e657261), v3 = k1 ^ UWORD(0x7465646279746573);
    uint64_t b = (uint64_t) (8 * n) << 56;
    slong i;

    for (i = 0; i < n; i++)
    {
        v3 ^= ap[i];
        SIPROUND;
        SIPROUND;
        v0 ^= ap[i];
    }
    v3 ^= b;
    SIPROUND;
    SIPROUND;
    v0 ^= b;
    v2 ^= 0xff;
    SIPROUND;
    SIPROUND;
    SIPROUND;
    SIPROUND;
    return v0 ^ v1 ^ v2 ^ v3;
}
#undef SIPROUND

static void
_xoshiro(uint64_t * rp, uint64_t * s, slong n)
{
    slong i;

    for (i = 0; i < n; i++)
    {
        uint64_t t = s[1] << 17;

        rp[i] = _rotl64(s[1] * 5, 7) * 9;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = _rotl64(s[3], 45);
    }
}

static void
_pcg64(uint64_t * rp, uint64_t * s, slong n)
{
    slong i;

    for (i = 0; i < n; i++)
    {
        unsigned __int128 st = ((unsigned __int128) s[1] << 64) | s[0];
        uint64_t x;
        int k;

        st = st * (((unsigned __int128) PCG_MUL_HI << 64) | PCG_MUL_LO) + (((unsigned __int128) s[3] << 64) | s[2]);
        s[0] = (uint64_t) st;
        s[1] = (uint64_t) (st >> 64);
        x = s[1] ^ s[0];
        k = (int) (s[1] >> 58);
        rp[i] = (k == 0) ? x : (x >> k) | (x << (64 - k));
    }
}

static slong _keccak_n;
static void
_keccak(uint64_t * a)
{
    uint64_t b[25], c[5], d[5];
    int r, x, y;

    for (r = 0; r < _keccak_n; r++)
    {
        for (x = 0; x < 5; x++)
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        for (x = 0; x < 5; x++)
            d[x] = c[(x + 4) % 5] ^ _rotl64(c[(x + 1) % 5], 1);
        for (x = 0; x < 25; x++)
            a[x] ^= d[x % 5];
        for (x = 0; x < 5; x++)
            for (y = 0; y < 5; y++)
                b[y + 5 * ((2 * x + 3 * y) % 5)] = _rotl64(a[x + 5 * y], _keccak_rot[x + 5 * y]);
        for (y = 0; y < 5; y++)
            for (x = 0; x < 5; x++)
                a[x + 5 * y] = b[x + 5 * y] ^ (~b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
        a[0] ^= _keccak_rc[r];
    }
}

/* (insertion sort, with branches) */
static void
_sort16(uint64_t * rp, const uint64_t * ap)
{
    int i, j;

    for (i = 0; i < 16; i++)
    {
        uint64_t v = ap[i];

        for (j = i; j > 0 && rp[j - 1] > v; j--)
            rp[j] = rp[j - 1];
        rp[j] = v;
    }
}

static void
_udiv7(uint64_t * rp, const uint64_t * ap, slong n)
{
    slong i;

    for (i = 0; i < n; i++)
        rp[i] = ap[i] / 7;
}

static void * _ref_chacha(slong n) { return (n == 20) ? (void *) _chacha20 : NULL; }
static void * _ref_sha256(slong n) { (void) n; return (void *) _sha256; }
static void * _ref_siphash(slong n) { (void) n; return (void *) _siphash; }
static void * _ref_xoshiro(slong n) { (void) n; return (void *) _xoshiro; }
static void * _ref_pcg64(slong n) { (void) n; return (void *) _pcg64; }
static void * _ref_keccak(slong n) { _keccak_n = n; return (void *) _keccak; }
static void * _ref_sort16(slong n) { (void) n; return (void *) _sort16; }
static void * _ref_udiv7(slong n) { (void) n; return (void *) _udiv7; }

/* Checks the references of the integer kernels on known answers: RFC 7539's
 * block (2.3.2), SHA-256 of "abc", SipHash-2-4 of 0 and 8 bytes with the
 * key 0, 1, ..., 15 (the reference's vectors), Keccak-f[1600] of 0. */
static void
_known_answers(void)
{
    static const uint32_t cc_in[16] = {
        0x61707865, 0x3320646e, 0x79622d32, 0x6b206574, 0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
        0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c, 0x00000001, 0x09000000, 0x4a000000, 0x00000000 };
    static const uint32_t sha_abc[8] = {
        0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad };
    uint32_t cc_out[16], st[8], blk[16];
    uint64_t m = UWORD(0x0706050403020100), k[25];
    int ok = 1;

    if (_sha256_k[0] == 0)
        _sha256_init();
    if (_keccak_rc[0] == 0)
        _keccak_init();

    _chacha20(cc_out, cc_in);
    ok &= (cc_out[0] == 0xe4e7f110 && cc_out[15] == 0x4e3c50a2);

    memcpy(st, _sha256_h, sizeof(st));
    memset(blk, 0, sizeof(blk));
    blk[0] = 0x61626380;
    blk[15] = 0x18;
    _sha256(st, blk);
    ok &= (memcmp(st, sha_abc, sizeof(st)) == 0);

    ok &= (_siphash(NULL, 0, UWORD(0x0706050403020100), UWORD(0x0f0e0d0c0b0a0908)) == UWORD(0x726fdb47dd0e0e31));
    ok &= (_siphash(&m, 1, UWORD(0x0706050403020100), UWORD(0x0f0e0d0c0b0a0908)) == UWORD(0x93f5f5799a932462));

    memset(k, 0, sizeof(k));
    _keccak_n = 24;
    _keccak(k);
    ok &= (k[0] == UWORD(0xf1258f7940e1dde7));

    if (!ok)
    {
        flint_printf("the references of the integer kernels fail their known answers\n");
        flint_abort();
    }
}

static const slong horner_sizes[] = { 16, 0 };
static const slong fft_sizes[] = { 8, 16, 0 };
static const slong four[] = { 4, 0 };
static const slong six[] = { 6, 0 };
static const slong bits62[] = { 62, 0 };
static const slong fq_sizes[] = { 4, 8, 0 };
static const slong chacha_sizes[] = { 8, 20, 0 };
static const slong keccak_sizes[] = { 24, 0 };
static const slong one[] = { 1, 0 };

/* the relaxations of the relaxed float kernels: all */
#define FP_RELAX (SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS | SLP_FP_REASSOC | SLP_FP_RECIP | SLP_FP_CONTRACT)

static const kernel kernels[] = {
    { "add_n", _build_add, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 }, { ARG_N, 0 } },
        1, "mpn_add_n", _ref_add_n, 1 },
    { "sub_n", _build_sub, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 }, { ARG_N, 0 } },
        1, "mpn_sub_n", _ref_sub_n, 1 },
    { "mul_1", _build_mul1, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_mul_1", _ref_mul_1, 1 },
    { "mul_1c", _build_mul1c, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_mul_1", _ref_mul_1, 1 },
    { "addmul_1", _build_addmul1, 0, 4, { { ARG_INOUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_addmul_1", _ref_addmul_1, 1 },
    { "addmul_1c", _build_addmul1c, 0, 4, { { ARG_INOUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_addmul_1", _ref_addmul_1, 1 },
    { "addmul_1a", _build_addmul1a, 0, 4, { { ARG_INOUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_addmul_1", _ref_addmul_1, 1 },
    { "submul_1", _build_submul1, 0, 4, { { ARG_INOUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_submul_1", _ref_submul_1, 1 },
    { "submul_1c", _build_submul1c, 0, 4, { { ARG_INOUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, "mpn_submul_1", _ref_submul_1, 1 },
    { "addmul_2", _build_addmul2, 0, 6, { { ARG_INOUT, 2 }, { ARG_IN, 1 }, { ARG_N, 2 }, { ARG_N, 0 },
        { ARG_LIMB, 0 }, { ARG_LIMB, 0 } }, 1, "mpn_addmul_1 x2", _ref_addmul_2, 1 },
    { "lshift", _build_lshift, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_Z64, 13 } },
        1, "mpn_lshift", _ref_lshift, 1 },
    { "divrem_1", _build_divrem1, 0, 6, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_NINV }, { ARG_MOD, NM_NORM } },
        1, "flint_mpn_divrem_1_", _ref_divrem_1, 1, NULL, 0, 0, _nm62 },
    { "divexact_1", _build_divexact1, 0, 5, { { ARG_OUT, 1 }, { ARG_MULT, 1 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_BINV } },
        0, "mpn_divexact_1", _ref_divexact_1, 0, NULL, 0, 0, _nm62 },
    { "mul", _build_mul_fixed, 1, 3, { { ARG_OUT, 2 }, { ARG_IN, 1 }, { ARG_IN, 1 } },
        0, "flint_mpn_mul", _ref_mul_n, 0 },
    { "sqr", _build_sqr_fixed, 1, 2, { { ARG_OUT, 2 }, { ARG_IN, 1 } },
        0, "flint_mpn_sqr", _ref_sqr_n, 0 },
    { "mullo", _build_mullo_fixed, 1, 3, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 } },
        0, "flint_mpn_mullow_n", _ref_mullo_n, 0 },
    { "mulhi", _build_mulhi_fixed, 1, 3, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 } },
        1, "flint_mpn_mulhigh_n", _ref_mulhi_n, 1 },
    { "sqrlo", _build_sqrlo_fixed, 1, 2, { { ARG_OUT, 1 }, { ARG_IN, 1 } },
        0, NULL, NULL, 0 },
    { "sqrhi", _build_sqrhi_fixed, 1, 2, { { ARG_OUT, 1 }, { ARG_IN, 1 } },
        1, "flint_mpn_sqrhigh_n", _ref_sqrhi_n, 1 },
    { "horner", _build_horner, 0, 3, { { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 } },
        1, NULL, NULL, 0 },
    { "horner_s", _build_horner_fixed, 1, 2, { { ARG_IN, 1 }, { ARG_LIMB, 0 } },
        1, NULL, NULL, 0, horner_sizes },
    { "dot", _build_dot, 0, 3, { { ARG_IN, 1 }, { ARG_IN, 1 }, { ARG_N, 0 } },
        2, NULL, NULL, 0 },
    { "clamp", _build_clamp, 0, 4, { { ARG_ZIN, 1 }, { ARG_N, 0 }, { ARG_Z64, -300 }, { ARG_Z64, 300 } },
        1, NULL, NULL, 0 },

    /* fields of cryptography */
    { "mont_fr", _build_mont_fr, 1, 3, { { ARG_OUT, 1 }, { ARG_FIELD, 1 }, { ARG_FIELD, 1 } },
        0, "blst_fr_mul", _ref_blst_fr, 0, four, 0, 0, _bls381_r },
    { "mont_fp", _build_mont_fp, 1, 3, { { ARG_OUT, 1 }, { ARG_FIELD, 1 }, { ARG_FIELD, 1 } },
        0, "blst_fp_mul", _ref_blst_fp, 0, six, 0, 0, _bls381_p },
    { "fe25519", _build_fe25519_mul, 1, 3, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 } },
        0, NULL, NULL, 0, four, 0, 0, NULL },
    { "poly1305", _build_poly1305, 0, 6, { { ARG_INOUT, -3 }, { ARG_IN, 2 }, { ARG_N, 2 }, { ARG_N, 1 },
        { ARG_LIMB, 0 }, { ARG_LIMB, 0 } }, 0, NULL, NULL, 0, NULL, 0, 0, NULL },

    /* extensions */
    { "fp2_mul", _build_fp2_mul, 1, 3, { { ARG_OUT, 2 }, { ARG_FIELD, 2 }, { ARG_FIELD, 2 } },
        0, "blst_fp2_mul", _ref_blst_fp2, 0, six, 0, 0, _bls381_p },
    { "fp12_mul", _build_fp12_mul, 1, 3, { { ARG_OUT, 12 }, { ARG_FIELD, 12 }, { ARG_FIELD, 12 } },
        0, "blst_fp12_mul", _ref_blst_fp12, 0, six, 0, 0, _bls381_p },
    { "g1_dbl", _build_g1_dbl, 1, 2, { { ARG_OUT, 3 }, { ARG_FIELD, 3 } },
        0, "blst_p1_double", _ref_blst_dbl, 0, six, 0, 0, _bls381_p },
    { "fq_mul", _build_fq_mul, 1, 3, { { ARG_OUT, 1 }, { ARG_RED, 1 }, { ARG_RED, 1 } },
        0, "fq_nmod_mul", _ref_fq_mul, 0, fq_sizes, 0, 0, _nm50 },
    { "mat_nmod", _build_mat_nmod, 1, 3, { { ARG_OUT, 4 }, { ARG_RED, 4 }, { ARG_RED, 4 } },
        0, NULL, NULL, 0, four, 0, 0, _nm50 },

    /* word-size moduli */
    { "nm_shoup", _build_nmod_shoup, 0, 6, { { ARG_OUT, 1 }, { ARG_RED, 1 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_C }, { ARG_MOD, NM_CPRE } },
        0, "nmod_vec_scalar_mul", _ref_nm_shoup, 0, NULL, 0, 0, _nm62 },
    { "nm_dot2", _build_nmod_dot2, 0, 6, { { ARG_RED, 1 }, { ARG_RED, 1 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_NINV }, { ARG_MOD, NM_NORM } },
        1, "_nmod_vec_dot", _ref_nm_dot2, 1, NULL, 0, 0, _nm50 },
    { "nm_dot3", _build_nmod_dot3, 0, 6, { { ARG_RED, 1 }, { ARG_RED, 1 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_NINV }, { ARG_MOD, NM_NORM } },
        1, "_nmod_vec_dot", _ref_nm_dot3, 1, NULL, 0, 0, _nm62 },
    { "ntt_bfly", _build_ntt_bfly, 0, 6, { { ARG_INOUT, 1 }, { ARG_INOUT, 1 }, { ARG_SHOUP, 1 }, { ARG_N, 2 },
        { ARG_N, 0 }, { ARG_MOD, NM_P } }, 0, NULL, NULL, 0, NULL, 0, 0, _nm62 },
    { "goldilocks", _build_goldilocks, 0, 4, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_IN, 1 }, { ARG_N, 0 } },
        0, NULL, NULL, 0 },
    { "nm_powmod", _build_nmod_powmod, 0, 6, { { ARG_RLIMB, 0 }, { ARG_MOD, NM_PM2 }, { ARG_N, 0 },
        { ARG_MOD, NM_P }, { ARG_MOD, NM_NINV }, { ARG_MOD, NM_NORM } },
        1, "n_powmod2_preinv", _ref_nm_powmod, 1, bits62, 0, 0, _nm62 },

    /* programs over Z/nZ, by the bits of n (_m: at most 2^20 terms; _v: iterations
     * marked as independent) */
#define ZN_VEC3(b) { "zmul" #b, _build_zn_mul, 0, 4, { { ARG_OUT, 1 }, { ARG_RED, 1 }, { ARG_RED, 1 }, { ARG_N, 0 } }, \
        0, "_nmod_vec_mul", _ref_zn_mul_##b, 0, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_SCAL(b) { "zscal" #b, _build_zn_scal, 0, 3, { { ARG_OUT, 1 }, { ARG_RED, 1 }, { ARG_N, 0 } }, \
        0, "nmod_vec_scalar_mul", _ref_zn_scal_##b, 0, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_AXPY(b) { "zaxpy" #b, _build_zn_axpy, 0, 3, { { ARG_RINOUT, 1 }, { ARG_RED, 1 }, { ARG_N, 0 } }, \
        0, "nmod_vec_addmul", _ref_zn_axpy_##b, 0, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_DOT(b, m) { "zdot" #b #m, _build_zn_dot##m, 0, 3, { { ARG_RED, 1 }, { ARG_RED, 1 }, { ARG_N, 0 } }, \
        1, "_nmod_vec_dot", _ref_zn_dot_##b, 1, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_SUM(b) { "zsum" #b "_v", _build_zn_sum_v, 0, 2, { { ARG_RED, 1 }, { ARG_N, 0 } }, \
        1, NULL, NULL, 0, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_EVAL(b) { "zeval" #b, _build_zn_horner, 0, 3, { { ARG_RED, 1 }, { ARG_N, 0 }, { ARG_RLIMB, 0 } }, \
        1, "nmod_poly_evaluate", _ref_zn_eval_##b, 1, NULL, 0, 0, _nm##b, 0, 1 }
    ZN_VEC3(32), ZN_VEC3(62), ZN_VEC3(63), ZN_VEC3(64),
    ZN_SCAL(32), ZN_SCAL(62), ZN_SCAL(63), ZN_SCAL(64),
    ZN_AXPY(32), ZN_AXPY(62), ZN_AXPY(63), ZN_AXPY(64),
    ZN_DOT(21, ), ZN_DOT(21, _m), ZN_DOT(32, ), ZN_DOT(50, ), ZN_DOT(50, _m), ZN_DOT(62, ), ZN_DOT(63, ), ZN_DOT(64, ),
    ZN_DOT(50, _v), ZN_DOT(62, _v), ZN_DOT(63, _v), ZN_DOT(64, _v),
    ZN_SUM(50), ZN_SUM(62), ZN_SUM(64),
    ZN_EVAL(32), ZN_EVAL(50), ZN_EVAL(60), ZN_EVAL(62), ZN_EVAL(63), ZN_EVAL(64),
    { "zmat50", _build_zn_mat, 1, 3, { { ARG_OUT, 4 }, { ARG_RED, 4 }, { ARG_RED, 4 } },
        0, "nmod_mat_mul", _ref_zn_mat_50, 0, four, 0, 0, _nm50, 0, 1 },
#define ZN_DIST(b) { "zdist" #b, _build_zn_dist, 0, 3, { { ARG_RED, 1 }, { ARG_RED, 1 }, { ARG_N, 0 } }, \
        1, NULL, NULL, 0, NULL, 0, 0, _nm##b, 0, 1 }
#define ZN_STRASSEN(b) { "zstr" #b, _build_zn_strassen, 1, 3, { { ARG_OUT, 4 }, { ARG_RED, 4 }, { ARG_RED, 4 } }, \
        0, "nmod_mat_mul", _ref_zn_mat_##b, 0, four, 0, 0, _nm##b, 0, 1 }
    ZN_DIST(32), ZN_DIST(50), ZN_DIST(60), ZN_STRASSEN(50), ZN_STRASSEN(60),
    { "zfq50", _build_zn_fq_mul, 1, 3, { { ARG_OUT, 1 }, { ARG_RED, 1 }, { ARG_RED, 1 } },
        0, "fq_nmod_mul", _ref_fq_mul, 0, fq_sizes, 0, 0, _nm50, 0, 1 },
#undef ZN_VEC3
#undef ZN_SCAL
#undef ZN_AXPY
#undef ZN_DOT
#undef ZN_EVAL
#undef ZN_DIST
#undef ZN_STRASSEN

    /* integers and bits */
    { "chacha", _build_chacha, 1, 2, { { ARG_OUT, -16 }, { ARG_IN, -16 } },
        0, "chacha20 (C)", _ref_chacha, 0, chacha_sizes, 0, 0, NULL, 32 },
    { "sha256", _build_sha256, 1, 2, { { ARG_INOUT, -8 }, { ARG_IN, -16 } },
        0, "sha256 (C)", _ref_sha256, 0, one, 0, 0, NULL, 32 },
    { "siphash", _build_siphash, 0, 4, { { ARG_IN, 1 }, { ARG_N, 0 }, { ARG_LIMB, 0 }, { ARG_LIMB, 0 } },
        1, "siphash (C)", _ref_siphash, 1 },
    { "pcg64", _build_pcg64, 0, 3, { { ARG_OUT, 1 }, { ARG_INOUT, -4 }, { ARG_N, 0 } },
        0, "pcg64 (C)", _ref_pcg64, 0 },
    { "xoshiro", _build_xoshiro, 0, 3, { { ARG_OUT, 1 }, { ARG_INOUT, -4 }, { ARG_N, 0 } },
        0, "xoshiro256** (C)", _ref_xoshiro, 0 },
    { "keccak", _build_keccak, 1, 1, { { ARG_INOUT, -25 } },
        0, "keccak-f (C)", _ref_keccak, 0, keccak_sizes },
    { "sort16", _build_sort16, 1, 2, { { ARG_OUT, -16 }, { ARG_IN, -16 } },
        0, "insertion (C)", _ref_sort16, 0, one },
    { "udiv7", _build_udiv7, 0, 3, { { ARG_OUT, 1 }, { ARG_IN, 1 }, { ARG_N, 0 } },
        0, "a / 7 (C)", _ref_udiv7, 0 },

    /* floats: d doubles, s floats; _r relaxed */
#define FK_DOT(name, build, flt, fp) { name, build, 0, 4, \
        { { ARG_FIN, 1 }, { ARG_FIN, 1 }, { ARG_FOUT, 0 }, { ARG_N, 0 } }, 0, NULL, NULL, 0, NULL, flt, fp }
#define FK_POLY(name, build, flt, fp) { name, build, 0, 3, \
        { { ARG_FIN, 1 }, { ARG_FOUT, 1 }, { ARG_N, 0 } }, 0, NULL, NULL, 0, NULL, flt, fp }
    FK_DOT("ddot", _build_fdot, 64, 0),
    FK_DOT("ddot_r", _build_fdot, 64, FP_RELAX),
    FK_DOT("sdot", _build_fdot, 32, 0),
    FK_DOT("sdot_r", _build_fdot, 32, FP_RELAX),
    FK_POLY("dhorner", _build_horner_n, 64, 0),
    FK_POLY("dhorner_r", _build_horner_n, 64, FP_RELAX),
    FK_POLY("destrin", _build_estrin_n, 64, 0),
    FK_POLY("destrin_r", _build_estrin_n, 64, FP_RELAX),
    FK_POLY("sestrin_r", _build_estrin_n, 32, FP_RELAX),
    FK_DOT("dot2", _build_dot2, 64, 0),
    FK_POLY("comphorn", _build_comphorner, 64, 0),
    { "ddmul", _build_ddmul, 0, 5, { { ARG_FIN, 2 }, { ARG_FIN, 2 }, { ARG_FOUT, 2 }, { ARG_N, 2 }, { ARG_N, 1 } },
        0, NULL, NULL, 0, NULL, 64, 0 },
    { "dmat", _build_mat_flt, 1, 3, { { ARG_FIN, 4 }, { ARG_FIN, 4 }, { ARG_FOUT, 4 } },
        0, NULL, NULL, 0, four, 64, 0 },
    { "dmat_r", _build_mat_flt, 1, 3, { { ARG_FIN, 4 }, { ARG_FIN, 4 }, { ARG_FOUT, 4 } },
        0, NULL, NULL, 0, four, 64, FP_RELAX },
    { "dfft", _build_fft, 1, 2, { { ARG_FIN, 2 }, { ARG_FOUT, 2 } }, 0, NULL, NULL, 0, fft_sizes, 64, 0 },
    { "sfft", _build_fft, 1, 2, { { ARG_FIN, 2 }, { ARG_FOUT, 2 } }, 0, NULL, NULL, 0, fft_sizes, 32, 0 },
    { "orient2d", _build_orient2d, 0, 4, { { ARG_FIN, 6 }, { ARG_N, 6 }, { ARG_FOUT, 1 }, { ARG_N, 1 } },
        0, NULL, NULL, 0, NULL, 64, 0 },
#undef FK_DOT
#undef FK_POLY
};

#define NR_KERNELS ((slong) (sizeof(kernels) / sizeof(kernels[0])))

/* C compilers ***************************************************************/

typedef struct
{
    char label[32];
    char cmd[256];
}
compiler;

static int
_compilers(compiler * cc, int max)
{
    const char * s = getenv("SLP_BENCH_CC");
    char buf[1024], * tok, * save;
    int n = 0;

    snprintf(buf, sizeof(buf), "%s", (s != NULL) ? s : "clang=clang;gcc=gcc");
    for (tok = strtok_r(buf, ";", &save); tok != NULL && n < max; tok = strtok_r(NULL, ";", &save))
    {
        char * eq = strchr(tok, '=');

        if (eq == NULL)
            continue;
        *eq = '\0';
        snprintf(cc[n].label, sizeof(cc[n].label), "%s", tok);
        snprintf(cc[n].cmd, sizeof(cc[n].cmd), "%s", eq + 1);
        n++;
    }
    return n;
}

/* The C compilers' options for the relaxations fp (SLP_FP_*). */
static void
_fp_flags(char * s, size_t n, uint32_t fp)
{
    snprintf(s, n, "-fno-math-errno%s%s%s%s%s",
            (fp & SLP_FP_FINITE) ? " -ffinite-math-only" : "",
            (fp & SLP_FP_NO_SIGNED_ZEROS) ? " -fno-signed-zeros" : "",
            /* (GCC reassociates only with these) */
            (fp & SLP_FP_REASSOC) ? " -fassociative-math -fno-trapping-math" : "",
            (fp & SLP_FP_RECIP) ? " -freciprocal-math" : "",
            (fp & SLP_FP_CONTRACT) ? " -ffp-contract=fast" : " -ffp-contract=off");
}

/* Compiles the C file src to a shared library lib with c, allowing the
 * relaxations fp; returns the time it took in milliseconds, or -1. */
static double
_cc(const compiler * c, const char * src, const char * lib, uint32_t fp)
{
    char cmd[1024], flags[256];
    double t0 = _now();

    _fp_flags(flags, sizeof(flags), fp);
    snprintf(cmd, sizeof(cmd), "%s -O3 " BENCH_CPU " %s -w -shared -fPIC -o %s %s",
            c->cmd, flags, lib, src);
    if (system(cmd) != 0)
        return -1;
    return (_now() - t0) / 1e6;
}

/* Running and timing ********************************************************/

typedef struct
{
    slong n;
    slong nr;                   /* arguments */
    int nr_ret;                 /* words returned */
    arg_spec spec[6];
    uint64_t * arr[6];          /* the arrays */
    uint64_t * init[6];         /* their first contents */
    slong len[6];               /* in elements */
    slong bytes[6];
    uint64_t scalar[6];
    uint64_t word[8];           /* the arguments, as words */
    void * ptr[6];              /* as for slp_run */
}
bench_args;

/* A random float of flt bits in [-1, 1), as its bits. */
static uint64_t
_rand_float(flint_rand_t state, int flt)
{
    double d = (double) (n_randlimb(state) >> 11) * 0x1p-52 - 1.0;
    uint64_t w;

    if (flt == 32)
    {
        float x = (float) d;
        uint32_t u;

        memcpy(&u, &x, 4);
        return u;
    }
    memcpy(&w, &d, 8);
    return w;
}

static void
_args_init(bench_args * A, const kernel * K, slong n, flint_rand_t state)
{
    slong k, i;

    A->n = n;
    A->nr = K->nr_args;
    A->nr_ret = K->nr_ret;
    for (k = 0; k < 8; k++)
        A->word[k] = 0;
    for (k = 0; k < K->nr_args; k++)
    {
        const arg_spec * s = K->args + k;

        A->spec[k] = *s;
        A->arr[k] = A->init[k] = NULL;
        switch (s->kind)
        {
            case ARG_IN: case ARG_OUT: case ARG_INOUT: case ARG_ZIN: case ARG_FIELD:
            case ARG_RED: case ARG_RINOUT: case ARG_SHOUP: case ARG_MULT:
                if (K->bits != 0)
                {
                    /* (narrow limbs, in words, the last one padded) */
                    A->len[k] = (s->len < 0) ? -s->len : s->len * n;
                    A->bytes[k] = A->len[k] * (K->bits / 8);
                    A->arr[k] = flint_calloc((A->bytes[k] + 7) / 8, sizeof(uint64_t));
                    A->init[k] = flint_calloc((A->bytes[k] + 7) / 8, sizeof(uint64_t));
                    for (i = 0; i < A->bytes[k]; i++)
                        ((unsigned char *) A->init[k])[i] = (unsigned char) n_randlimb(state);
                    A->word[k] = (uint64_t) (uintptr_t) A->arr[k];
                    A->ptr[k] = A->arr[k];
                    break;
                }
                A->len[k] = (s->len < 0) ? -s->len : s->len * n * ((s->kind == ARG_SHOUP) ? 2 : 1);
                A->bytes[k] = A->len[k] * sizeof(uint64_t);
                A->arr[k] = flint_malloc(A->bytes[k]);
                A->init[k] = flint_malloc(A->bytes[k]);
                for (i = 0; i < A->len[k]; i++)
                    A->init[k][i] = (s->kind == ARG_ZIN) ? (uint64_t) ((int64_t) n_randint(state, 2001) - 1000)
                                                         : n_randtest(state);
                /* (below the modulus by its top limb) */
                for (i = n - 1; s->kind == ARG_FIELD && i < A->len[k]; i += n)
                    A->init[k][i] = n_randint(state, K->mod[n - 1]);
                for (i = 0; (s->kind == ARG_RED || s->kind == ARG_RINOUT) && i < A->len[k]; i++)
                    A->init[k][i] = n_randint(state, K->mod[0]);
                if (s->kind == ARG_MULT)
                    A->init[k][A->len[k] - 1] = mpn_mul_1((nn_ptr) A->init[k], (nn_srcptr) A->init[k],
                                                                    A->len[k] - 1, K->mod[0]);
                for (i = 0; s->kind == ARG_SHOUP && i < A->len[k]; i += 2)
                {
                    A->init[k][i] = n_randint(state, K->mod[0]);
                    A->init[k][i + 1] = n_mulmod_precomp_shoup(A->init[k][i], K->mod[0]);
                }
                A->word[k] = (uint64_t) (uintptr_t) A->arr[k];
                A->ptr[k] = A->arr[k];
                break;
            case ARG_FIN: case ARG_FOUT:
                /* (in words, the last one padded) */
                A->len[k] = (s->len == 0) ? 1 : s->len * n;
                A->bytes[k] = A->len[k] * (K->flt / 8);
                A->arr[k] = flint_calloc((A->bytes[k] + 7) / 8, sizeof(uint64_t));
                A->init[k] = flint_calloc((A->bytes[k] + 7) / 8, sizeof(uint64_t));
                for (i = 0; i < A->len[k]; i++)
                {
                    uint64_t w = (s->kind == ARG_FIN) ? _rand_float(state, K->flt) : 0;

                    memcpy((char *) A->init[k] + i * (K->flt / 8), &w, K->flt / 8);
                }
                A->word[k] = (uint64_t) (uintptr_t) A->arr[k];
                A->ptr[k] = A->arr[k];
                break;
            case ARG_N:
                A->scalar[k] = (uint64_t) (n * FLINT_MAX(s->len, 1));
                break;
            case ARG_LIMB:
                A->scalar[k] = n_randtest(state);
                if (K->bits != 0)
                    A->scalar[k] &= (UWORD(1) << K->bits) - 1;
                break;
            case ARG_RLIMB:
                A->scalar[k] = n_randint(state, K->mod[0]);
                break;
            case ARG_MOD:
                A->scalar[k] = K->mod[s->len];
                break;
            case ARG_Z64:
                A->scalar[k] = (uint64_t) (int64_t) s->len;
                break;
        }
        if (A->arr[k] == NULL)
        {
            A->word[k] = A->scalar[k];
            A->ptr[k] = A->scalar + k;
        }
    }

    /* n after the arguments (for references taking it) */
    A->word[K->nr_args] = (uint64_t) n;
}

static void
_args_reset(bench_args * A)
{
    slong k;

    for (k = 0; k < A->nr; k++)
        if (A->arr[k] != NULL)
            memcpy(A->arr[k], A->init[k], A->bytes[k]);
}

static void
_args_clear(bench_args * A)
{
    slong k;

    for (k = 0; k < A->nr; k++)
    {
        flint_free(A->arr[k]);
        flint_free(A->init[k]);
    }
}

/* The written arrays and nr returned words, for comparing, as bytes. */
typedef struct
{
    char * w;
    slong len;
}
bench_result;

static int
_written(arg_kind kind)
{
    return kind == ARG_OUT || kind == ARG_INOUT || kind == ARG_RINOUT || kind == ARG_FOUT;
}

static void
_result(bench_result * R, const bench_args * A, const uint64_t * ret, int nr_ret)
{
    slong k, len = 8 * nr_ret;

    for (k = 0; k < A->nr; k++)
        if (A->arr[k] != NULL && _written(A->spec[k].kind))
            len += A->bytes[k];
    R->w = flint_malloc(FLINT_MAX(len, 1));
    R->len = 0;
    for (k = 0; k < A->nr; k++)
        if (A->arr[k] != NULL && _written(A->spec[k].kind))
        {
            memcpy(R->w + R->len, A->arr[k], A->bytes[k]);
            R->len += A->bytes[k];
        }
    memcpy(R->w + R->len, ret, 8 * nr_ret);
    R->len += 8 * nr_ret;
}

static int
_result_equal(const bench_result * a, const bench_result * b)
{
    return a->len == b->len && memcmp(a->w, b->w, a->len) == 0;
}

/* Whether the floats of flt bits a and b (results of relaxed code) agree
 * to within 2^-(precision - 12) relative to 1 + |b|, the kernels' values
 * being small sums of products of numbers in [-1, 1). */
static int
_result_close(const bench_result * a, const bench_result * b, int flt)
{
    slong i, sz = flt / 8;
    double tol = (flt == 64) ? 0x1p-41 : 0x1p-12;

    if (a->len != b->len)
        return 0;
    for (i = 0; i + sz <= a->len; i += sz)
    {
        double x, y;

        if (flt == 64)
        {
            memcpy(&x, a->w + i, 8);
            memcpy(&y, b->w + i, 8);
        }
        else
        {
            float u, v;

            memcpy(&u, a->w + i, 4);
            memcpy(&v, b->w + i, 4);
            x = u;
            y = v;
        }
        if (!(fabs(x - y) <= tol * (1 + fabs(y))))
            return 0;
    }
    return 1;
}

/* Whether the result got of K agrees with want, that of slp_run. */
static int
_result_agrees(const kernel * K, const bench_result * got, const bench_result * want)
{
    return (K->fp != 0) ? _result_close(got, want, K->flt) : _result_equal(got, want);
}

static void
_call(const bench_fn * F, const bench_args * A, uint64_t * ret)
{
    const uint64_t * w = A->word;
    bench_ret r = { 0, 0 };

#define BENCH_ONCE(g, args) r = g args;
    switch (F->k)
    {
        BENCH_ARITIES(F, w, BENCH_ONCE)
    }
#undef BENCH_ONCE
    ret[0] = r.r0;
    ret[1] = r.r1;
}

/* reps calls of F, independent. */
static void
_run(const bench_fn * F, const uint64_t * w, slong reps)
{
    slong i;

#define BENCH_LOOP(g, args) for (i = 0; i < reps; i++) g args;
    switch (F->k)
    {
        BENCH_ARITIES(F, w, BENCH_LOOP)
    }
#undef BENCH_LOOP
}

/* reps calls of F, each waiting for the one before: an input limb, *dst
 * (if not NULL) or else the argument word dk, made to depend on *src, the
 * last word of an output, or (if NULL) the first word returned (see
 * above). */
static void
_run_chained(const bench_fn * F, const uint64_t * w, slong reps, uint64_t * dst, slong dk,
             const uint64_t * src)
{
    uint64_t ww[8], keep;
    bench_ret r;
    slong i;

    memcpy(ww, w, sizeof(ww));
    if (dst == NULL)
        dst = ww + dk;
    keep = *dst;

#define BENCH_CHAIN(g, args) for (i = 0; i < reps; i++) \
    { r = g args; *dst = keep + _opaque_zero((src != NULL) ? *(volatile const uint64_t *) src : r.r0); }
    switch (F->k)
    {
        BENCH_ARITIES(F, ww, BENCH_CHAIN)
    }
#undef BENCH_CHAIN
    *dst = keep;
}

/* The words of A through which calls are chained for their latency: into
 * the first word of its first input array, or else (dst NULL) its first
 * scalar input of a random limb, argument dk; from the last word of its
 * first output array, or else (src NULL) the first word returned.  0 if
 * it has none such. */
static int
_chain_words(uint64_t ** dst, slong * dk, const uint64_t ** src, const bench_args * A)
{
    slong k;

    *dst = NULL;
    *dk = -1;
    *src = NULL;
    for (k = 0; k < A->nr; k++)
    {
        arg_kind kind = A->spec[k].kind;

        if (*dst == NULL && (kind == ARG_IN || kind == ARG_FIELD || kind == ARG_RED || kind == ARG_FIN
                    || kind == ARG_MULT)
                && A->len[k] > 0)
            *dst = A->arr[k];
        if (*dk < 0 && (kind == ARG_LIMB || kind == ARG_RLIMB))
            *dk = k;
        if (*src == NULL && _written(kind) && A->len[k] > 0)
            *src = A->arr[k] + (A->bytes[k] - 1) / 8;
    }
    return (*dst != NULL || *dk >= 0) && (*src != NULL || A->nr_ret > 0);
}

/* Spins for about ms milliseconds, for the system to give this thread a
 * fast core at full clock (it may have moved it while waiting for a
 * compiler). */
static void
_warm_up(double ms)
{
    double t0 = _now();
    volatile uint64_t x = 0;

    while (_now() - t0 < 1e6 * ms)
    {
        int k;

        for (k = 0; k < 10000; k++)
            x = x + 1;
    }
}

/* The functions that _time_all takes, at most, and how often each is run. */
#define MAX_TIMED 16
#define TIMED_RUNS 9

/* The cycles that reps calls of F take each, chained or not (see _run_chained), or the nanoseconds if the
 * clock is not known: by the clock just before and after, as it may change at any time (the M4's does,
 * between 3.3 and 4.5 GHz).  Sets steady to whether those agree. */
static double
_time_one(int * steady, const bench_fn * F, const uint64_t * w, slong reps, int chained, uint64_t * dst,
        slong dk, const uint64_t * src)
{
    double g0 = _ghz_now(100000), g1, t0 = _now(), t;

    if (chained)
        _run_chained(F, w, reps, dst, dk, src);
    else
        _run(F, w, reps);
    t = (_now() - t0) / (double) reps;
    g1 = _ghz_now(100000);
    *steady = (fabs(g0 - g1) <= 0.02 * g0);
    return (g0 > 0) ? t * (g0 + g1) / 2 : t;
}

/* The lower quartile of the nr times x (sorted here) of which steady is 1, or of all if none is. */
static double
_time_of(double * x, const int * steady, int nr)
{
    int i, k, n = 0;

    for (i = 0; i < nr; i++)
        n += steady[i];
    for (i = k = 0; i < nr; i++)
        if (n == 0 || steady[i])
        {
            double v = x[i];
            int l;

            for (l = k++; l > 0 && x[l - 1] > v; l--)
                x[l] = x[l - 1];
            x[l] = v;
        }
    return x[k / 4];
}

/* t[i] = the cycles (or nanoseconds, see _time_one) a call to f[i] takes, and, if lat is not NULL
 * (and A[i], its arguments, has words to chain them by), lat[i] = those of a
 * call waiting for the one before (else -1): after warming up, of some runs of reps
 * calls (about 2 ms a run), the functions taking turns so that changes of
 * the machine's state hit all alike. */
static void
_time_all(double * t, double * lat, const bench_fn * f, int nf, bench_args * const * A)
{
    const uint64_t * src[MAX_TIMED];
    uint64_t * dst[MAX_TIMED];
    slong reps[MAX_TIMED], dk[MAX_TIMED];
    double x[2][MAX_TIMED][TIMED_RUNS];
    int j, r, c, chain[MAX_TIMED], steady[2][MAX_TIMED][TIMED_RUNS];

    FLINT_ASSERT(nf <= MAX_TIMED);
    for (j = 0; j < nf; j++)
        chain[j] = (lat != NULL) && _chain_words(dst + j, dk + j, src + j, A[j]);

    _warm_up(200);

    for (j = 0; j < nf; j++)
    {
        reps[j] = 1;
        for (;;)
        {
            double t0 = _now();

            _run(f + j, A[j]->word, reps[j]);
            if (_now() - t0 > 2e6 || reps[j] > (WORD(1) << 30))
                break;
            reps[j] *= 2;
        }
    }

    for (r = 0; r < TIMED_RUNS; r++)
        for (j = 0; j < nf; j++)
            for (c = 0; c <= chain[j]; c++)
                x[c][j][r] = _time_one(&steady[c][j][r], f + j, A[j]->word, reps[j], c,
                                       c ? dst[j] : NULL, c ? dk[j] : 0, c ? src[j] : NULL);

    for (j = 0; j < nf; j++)
    {
        t[j] = _time_of(x[0][j], steady[0][j], TIMED_RUNS);
        if (lat != NULL)
            lat[j] = chain[j] ? _time_of(x[1][j], steady[1][j], TIMED_RUNS) : -1;
    }
}

/* The kernels ***************************************************************/

#define MAX_CC 4

/* What the JIT compiles for: the host, or the host without AVX-512. */
static void
_bench_target(slp_target_struct * t, const slp_compiler_struct * comp)
{
    *t = comp->host;
    if (t->arch == SLP_ARCH_X86_64 && getenv("SLP_BENCH_AVX2") != NULL)
    {
        t->features &= ~SLP_X86_EVEX;
        t->vector_bits = 256;
    }
}

/* The costs in the file SLP_BENCH_COSTS, if set, for comp. */
static void
_read_costs(slp_compiler_t comp)
{
    const char * name = getenv("SLP_BENCH_COSTS");
    FILE * fp;

    if (name == NULL)
        return;
    fp = fopen(name, "r");
    if (fp == NULL || slp_compiler_fread_costs(comp, fp) != SLP_SUCCESS)
    {
        flint_printf("SLP_BENCH_COSTS: no costs of this machine\n");
        flint_abort();
    }
    fclose(fp);
}

static void
_bench(const char * dir, flint_rand_t state, int nr_only, char * const * only)
{
    static const slong loop_sizes[] = { 16, 256 };
    static const slong fixed_sizes[] = { 2, 4, 8 };
    compiler cc[MAX_CC];
    int nr_cc = _compilers(cc, MAX_CC), j;
    double ghz = _ghz();
    gr_ctx_t limb, dbl, flt, uint[3], zn;
    slp_compiler_t comp;
    slong ki, si;

    gr_ctx_init_limb(limb);
    gr_ctx_init_uint(uint[0], 8);
    gr_ctx_init_uint(uint[1], 16);
    gr_ctx_init_uint(uint[2], 32);
    _known_answers();
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
    gr_ctx_init_ffloat(flt);
    slp_compiler_init(comp);
    _read_costs(comp);

    if (ghz > 0)
        flint_printf("cycles per limb or element (loops, by n) or per call (fixed sizes), at %.2f GHz;\n", ghz);
    else
        flint_printf("nanoseconds per limb or element (loops, by n) or per call (fixed sizes);\n");
    flint_printf("lat: of a call waiting for the one before (by its first input word, on the last\n"
                 "word of its first output), per limb or element or per call as above: what a\n"
                 "reduction takes, while the columns before (of calls independent, which the\n"
                 "processor overlaps) are throughput\n");
    flint_printf("compile times: the JIT's in us, the C compilers' (whole process) in ms\n\n");

    flint_printf("%-9s %5s %9s", "kernel", "n", "jit");
    for (j = 0; j < nr_cc; j++)
        flint_printf(" %9s", cc[j].label);
    flint_printf(" %9s  %-19s %9s", "ref", "", "jit lat");
    for (j = 0; j < nr_cc; j++)
        flint_printf(" %5s lat", cc[j].label);
    flint_printf(" %9s %9s", "ref lat", "jit us");
    for (j = 0; j < nr_cc; j++)
        flint_printf(" %6s ms", cc[j].label);
    flint_printf("\n");

    for (ki = 0; ki < NR_KERNELS; ki++)
    {
        const kernel * K = kernels + ki;
        const slong * sizes = (K->sizes != NULL) ? K->sizes : !K->fixed ? loop_sizes : fixed_sizes;
        slong nr_sizes = (K->sizes != NULL) ? 0 : !K->fixed ? (slong) (sizeof(loop_sizes) / sizeof(loop_sizes[0]))
                       : (slong) (sizeof(fixed_sizes) / sizeof(fixed_sizes[0]));

        for (j = 0; j < nr_only && strcmp(only[j], K->name) != 0; j++)
            ;
        if (nr_only > 0 && j == nr_only)
            continue;

        if (K->sizes != NULL)
            while (K->sizes[nr_sizes] != 0)
                nr_sizes++;

        for (si = 0; si < nr_sizes; si++)
        {
            slong n = sizes[si];
            slp_t p;
            slp_code_t f;
            bench_args A;
            bench_result want, got;
            uint64_t ret[2];
            void * lib[MAX_CC];
            bench_fn fn[MAX_CC], jit;
            double tcc[MAX_CC], tjit, scale = K->fixed ? 1.0 : (double) n;
            char src[512], so[512];
            FILE * out;
            bench_fn ref = { (K->ref != NULL) ? K->ref(n) : NULL, K->nr_args + 1 };
            slp_opts_struct opts[1];
            slp_target_struct target;
            slong r;

            if (K->zn)
                GR_MUST_SUCCEED(gr_ctx_init_nmod(zn, K->mod[0]));
            K->build(p, K->zn ? zn : (K->flt == 64) ? dbl : (K->flt == 32) ? flt
                      : (K->bits == 8) ? uint[0] : (K->bits == 16) ? uint[1] : (K->bits == 32) ? uint[2] : limb, n);
            slp_code_init(f);
            _args_init(&A, K, n, state);

            /* what it should do */
            _args_reset(&A);
            ret[0] = ret[1] = 0;
            if (slp_run(ret, p, A.ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_abort();
            _result(&want, &A, ret, K->nr_ret);

            /* the JIT */
            _bench_target(&target, comp);
            opts->target = &target;
            opts->fp = K->fp;
            opts->objective = SLP_OBJECTIVE_DEFAULT;
            if (slp_compile(f, comp, p, opts) != SLP_SUCCESS)
            {
                flint_printf("%s: not compiled\n", K->name);
                flint_abort();
            }
            {
                double t0 = _now();

                for (r = 0; r < 100; r++)
                    slp_compile(f, comp, p, opts);
                tjit = (_now() - t0) / 100 / 1e3;
            }
            _args_reset(&A);
            jit.f = f->entry;
            jit.k = K->nr_args;
            _call(&jit, &A, ret);
            _result(&got, &A, ret, K->nr_ret);
            if (!_result_agrees(K, &got, &want))
            {
                flint_printf("%s %wd: the JIT's code disagrees\n", K->name, n);
                flint_abort();
            }
            flint_free(got.w);

            /* the C compilers */
            snprintf(src, sizeof(src), "%s/%s_%ld.c", dir, K->name, (long) n);
            out = fopen(src, "w");
            slp_emit_c_prelude(out);
            if (K->zn)
            {
                slp_arena_struct ar;
                slp_t q;

                _slp_arena_init(&ar);
                slp_init(q, limb);
                if (_slp_lower_nmod(q, p, 0, &ar) != SLP_SUCCESS)
                    flint_abort();
                slp_emit_c(out, q, "kernel");
                slp_clear(q);
                _slp_arena_clear(&ar);
            }
            else
                slp_emit_c(out, p, "kernel");
            fclose(out);
            for (j = 0; j < nr_cc; j++)
            {
                snprintf(so, sizeof(so), "%s/%s_%ld_%s.so", dir, K->name, (long) n, cc[j].label);
                tcc[j] = _cc(cc + j, src, so, K->fp);
                lib[j] = NULL;
                fn[j].f = NULL;
                fn[j].k = K->nr_args;
                if (tcc[j] < 0 || (lib[j] = dlopen(so, RTLD_NOW | RTLD_LOCAL)) == NULL
                        || (fn[j].f = dlsym(lib[j], "kernel")) == NULL)
                    continue;

                _args_reset(&A);
                _call(fn + j, &A, ret);
                _result(&got, &A, ret, K->nr_ret);
                if (!_result_agrees(K, &got, &want))
                {
                    flint_printf("%s %wd: %s's code disagrees\n", K->name, n, cc[j].label);
                    flint_abort();
                }
                flint_free(got.w);
            }

            /* the reference: the arrays, and its words that mean the same */
            if (ref.f != NULL)
            {
                bench_result w2;

                _args_reset(&A);
                _call(&ref, &A, ret);
                _result(&got, &A, ret, K->ref_ret);
                w2 = want;
                w2.len = want.len - 8 * (K->nr_ret - K->ref_ret);
                if (!_result_equal(&w2, &got))
                {
                    flint_printf("%s %wd: %s disagrees\n", K->name, n, K->ref_name);
                    flint_abort();
                }
                flint_free(got.w);
            }
            flint_free(want.w);

            /* the times: the JIT, the compilers', the reference */
            {
                bench_fn all[2 + MAX_CC];
                bench_args * As[2 + MAX_CC];
                double t[2 + MAX_CC], lat[2 + MAX_CC];
                int nf = 0, at[MAX_CC];

                all[nf++] = jit;
                for (j = 0; j < nr_cc; j++)
                    if (fn[j].f != NULL)
                    {
                        at[j] = nf;
                        all[nf++] = fn[j];
                    }
                if (ref.f != NULL)
                    all[nf++] = ref;

                _args_reset(&A);
                for (j = 0; j < nf; j++)
                    As[j] = &A;
                _time_all(t, lat, all, nf, As);

                flint_printf("%-9s %5wd %9.2f", K->name, n, t[0] / scale);
                for (j = 0; j < nr_cc; j++)
                {
                    if (fn[j].f != NULL)
                        flint_printf(" %9.2f", t[at[j]] / scale);
                    else
                        flint_printf(" %9s", "-");
                }
                if (ref.f != NULL)
                    flint_printf(" %9.2f  %-19s", t[nf - 1] / scale, K->ref_name);
                else
                    flint_printf(" %9s  %-19s", "-", "");
                if (lat[0] >= 0)
                    flint_printf(" %9.2f", lat[0] / scale);
                else
                    flint_printf(" %9s", "-");
                for (j = 0; j < nr_cc; j++)
                {
                    if (fn[j].f != NULL && lat[at[j]] >= 0)
                        flint_printf(" %9.2f", lat[at[j]] / scale);
                    else
                        flint_printf(" %9s", "-");
                }
                if (ref.f != NULL && lat[nf - 1] >= 0)
                    flint_printf(" %9.2f", lat[nf - 1] / scale);
                else
                    flint_printf(" %9s", "-");
            }
            flint_printf(" %9.1f", tjit);
            for (j = 0; j < nr_cc; j++)
                flint_printf(" %9.0f", tcc[j]);
            flint_printf("\n");

            for (j = 0; j < nr_cc; j++)
                if (lib[j] != NULL)
                    dlclose(lib[j]);
            _args_clear(&A);
            slp_code_clear(f);
            slp_clear(p);
            if (K->zn)
                gr_ctx_clear(zn);
        }
    }

    slp_compiler_clear(comp);
    gr_ctx_clear(limb);
    gr_ctx_clear(uint[0]);
    gr_ctx_clear(uint[1]);
    gr_ctx_clear(uint[2]);
    gr_ctx_clear(dbl);
    gr_ctx_clear(flt);
}

/* Batches *******************************************************************/

/* Each kernel here is the program of one instance, done for m of them, in
 * cycles per instance: by the JIT's code for the plan that slp_plan makes
 * and for each other number W of lanes, and by the C compilers' for the
 * programs that slp_batch makes, for the instances one after the other
 * (W = 1) and interleaved for the W of the plan (or that of 512 bits if it is
 * 1, for what the JIT leaves to scalars).  The arrays are said to be distinct
 * (restrict).
 *
 * What is timed is some calls (about 20 us) on the same data, which fits in
 * L1 or nearly; of a kernel with ifs, one call on more instances, whose data
 * is new each time and was just laid out, so that its branches are not
 * learned. */

typedef enum
{
    BATCH_IN,           /* array of len elements an instance */
    BATCH_OUT,
    BATCH_INOUT,
    BATCH_SHARED,       /* the same array for all instances */
    BATCH_SCALAR,       /* a MAIN scalar for each instance */
    BATCH_N             /* the size n */
}
batch_kind;

typedef struct
{
    batch_kind kind;
    int len;            /* of an array: times n, or -len, if len < 0 */
}
batch_arg;

/* the W tried: 1, 2, 4, ..., 64 */
#define BATCH_WS 7
#define BATCH_ARGS 6
/* the sets of data */
#define BATCH_SETS 16

typedef struct
{
    const char * name;
    void (* build)(slp_t p, gr_ctx_t ctx, slong n);
    slong n;
    slong m;            /* a last block that is not full is padded, and its time counted */
    int nr_args;
    batch_arg args[BATCH_ARGS];
    int nr_ret;         /* 0 or 1, a MAIN value */
    int flt;            /* as of kernel, */
    uint32_t fp;
    int bits;
    const ulong * mod;  /* and over Z/nZ for n = mod[0] if not NULL */
    int fresh;          /* whether to time one call for each set of data */
    /* Makes the inputs of an instance, x[k] being argument k, out of random
       numbers in [0, 1) (floats), below n or below 2^bits, or NULL. */
    void (* make)(double ** x, slong n);
    /* The same in C (of doubles), for checking the program: sets the outputs
       in x, and the value returned, to within tol (1 + |y|), or NULL. */
    void (* ref)(double ** x, double * ret, slong n);
    double tol;
}
batch_kernel;

static void
_make_sym(double ** x, slong n)
{
    slong k;

    (void) n;
    for (k = 0; k < 32; k++)
        x[0][k] = 2 * x[0][k] - 1;
}

/* A = L L^T + 1, for a random L */
static void
_make_cholsolve(double ** x, slong n)
{
    double l[CHOL_MAX][CHOL_MAX];
    slong i, j, k;

    for (i = 0; i < n; i++)
        for (j = 0; j <= i; j++)
            l[i][j] = 2 * x[0][i * (i + 1) / 2 + j] - 1;
    for (i = 0; i < n; i++)
        for (j = 0; j <= i; j++)
        {
            double s = (i == j);

            for (k = 0; k <= j; k++)
                s += l[i][k] * l[j][k];
            x[0][i * (i + 1) / 2 + j] = s;
        }
}

/* (by Gauss and Jordan's elimination) */
static void
_ref_cholsolve(double ** x, double * ret, slong n)
{
    double a[CHOL_MAX][CHOL_MAX + 1];
    slong i, j, k;

    (void) ret;
    for (i = 0; i < n; i++)
    {
        for (j = 0; j <= i; j++)
            a[i][j] = a[j][i] = x[0][i * (i + 1) / 2 + j];
        a[i][n] = x[1][i];
    }
    for (k = 0; k < n; k++)
        for (i = 0; i < n; i++)
        {
            double f = a[i][k] / a[k][k];

            for (j = k; j <= n && i != k; j++)
                a[i][j] -= f * a[k][j];
        }
    for (i = 0; i < n; i++)
        x[2][i] = a[i][n] / a[i][i];
}

static void
_make_lorenz(double ** x, slong n)
{
    (void) n;
    x[0][0] = 20 * x[0][0] - 10;
    x[0][1] = 20 * x[0][1] - 10;
    x[0][2] = 20 + 10 * x[0][2];
    x[1][0] = 20 + 10 * x[1][0];
}

static void
_ref_lorenz(double ** x, double * ret, slong n)
{
    static const double c[4] = { 0, 0.5, 0.5, 1 }, w[4] = { 1, 2, 2, 1 };
    double * y = x[0], rho = x[1][0], k[3], t[3], s[3];
    slong i, j;

    (void) ret;
    while (n-- > 0)
    {
        k[0] = k[1] = k[2] = 0;
        s[0] = s[1] = s[2] = 0;
        for (j = 0; j < 4; j++)
        {
            for (i = 0; i < 3; i++)
                t[i] = y[i] + LORENZ_H * c[j] * k[i];
            k[0] = LORENZ_SIGMA * (t[1] - t[0]);
            k[1] = t[0] * (rho - t[2]) - t[1];
            k[2] = t[0] * t[1] - LORENZ_BETA * t[2];
            for (i = 0; i < 3; i++)
                s[i] += w[j] * k[i];
        }
        for (i = 0; i < 3; i++)
            y[i] += LORENZ_H / 6 * s[i];
    }
}

/* Samples in [-1, 1), and Butterworth's low pass of order 4, at a tenth of
 * the rate of the samples */
static void
_make_biquad(double ** x, slong n)
{
    static const double q[BIQUADS] = { 0.5411961001461969, 1.3065629648763766 };
    double w = 2 * PI / 10, a, b;
    slong k;

    for (k = 0; k < n; k++)
        x[0][k] = 2 * x[0][k] - 1;
    for (k = 0; k < BIQUADS; k++)
    {
        a = sin(w) / (2 * q[k]);
        b = (1 - cos(w)) / 2 / (1 + a);
        x[2][5 * k] = b;
        x[2][5 * k + 1] = 2 * b;
        x[2][5 * k + 2] = b;
        x[2][5 * k + 3] = -2 * cos(w) / (1 + a);
        x[2][5 * k + 4] = (1 - a) / (1 + a);
    }
}

/* (section by section) */
static void
_ref_biquad(double ** x, double * ret, slong n)
{
    slong i, k;

    (void) ret;
    for (i = 0; i < n; i++)
        x[1][i] = x[0][i];
    for (k = 0; k < BIQUADS; k++)
    {
        const double * c = x[2] + 5 * k;
        double * s = x[3] + 2 * k;

        for (i = 0; i < n; i++)
        {
            double u = x[1][i], y = c[0] * u + s[0];

            s[0] = c[1] * u - c[3] * y + s[1];
            s[1] = c[2] * u - c[4] * y;
            x[1][i] = y;
        }
    }
}

/* Triangles in [-1, 1)^3, and a ray from below, nearly along the z axis */
static void
_make_raytri(double ** x, slong n)
{
    static const double ray[6] = { 0.1, -0.05, -2, -0.02, 0.03, 1 };
    slong k;

    (void) n;
    for (k = 0; k < 9; k++)
        x[0][k] = 2 * x[0][k] - 1;
    for (k = 0; k < 6; k++)
        x[1][k] = ray[k];
}

/* (by the sides of the edges that the ray passes on, in the plane z = 0 of
 * coordinates with the ray as the z axis) */
static void
_ref_raytri(double ** x, double * ret, slong n)
{
    const double * o = x[1], * d = x[1] + 3;
    double px[3], py[3], w[3], s;
    slong k;

    (void) n;
    /* the ray is where z = o_z + t (d_z = 1): x and y less those of it */
    for (k = 0; k < 3; k++)
    {
        const double * v = x[0] + 3 * k;

        px[k] = v[0] - o[0] - (v[2] - o[2]) * d[0];
        py[k] = v[1] - o[1] - (v[2] - o[2]) * d[1];
    }
    for (k = 0; k < 3; k++)
    {
        slong i = (k + 1) % 3, j = (k + 2) % 3;

        w[k] = px[i] * py[j] - px[j] * py[i];
    }
    s = w[0] + w[1] + w[2];
    ret[0] = -1;
    if ((w[0] >= 0 && w[1] >= 0 && w[2] >= 0) || (w[0] <= 0 && w[1] <= 0 && w[2] <= 0))
        ret[0] = (w[0] * x[0][2] + w[1] * x[0][5] + w[2] * x[0][8]) / s - o[2];
}

static void
_make_bscholes(double ** x, slong n)
{
    static const double lo[5] = { 50, 50, 0.1, 0.01, 0.1 }, hi[5] = { 150, 150, 2, 0.1, 0.6 };
    slong k;

    (void) n;
    for (k = 0; k < 5; k++)
        x[0][k] = lo[k] + (hi[k] - lo[k]) * x[0][k];
}

static double
_ref_cndf(double x)
{
    double k = 1 / (1 + CNDF_K * fabs(x)), q = 0;
    int i;

    for (i = 4; i >= 0; i--)
        q = (q + _cndf_c[i]) * k;
    q *= CNDF_S * exp(-0.5 * x * x);
    return (x < 0) ? q : 1 - q;
}

static void
_ref_bscholes(double ** x, double * ret, slong n)
{
    const double * a = x[0];
    double s = a[4] * sqrt(a[2]), d1 = (log(a[0] / a[1]) + (a[3] + a[4] * a[4] / 2) * a[2]) / s, d2 = d1 - s;
    double k = a[1] * exp(-a[3] * a[2]);

    (void) ret;
    (void) n;
    x[1][0] = a[0] * _ref_cndf(d1) - k * _ref_cndf(d2);
    x[1][1] = x[1][0] - a[0] + k;
}

static const batch_kernel batch_kernels[] = {
    { "b_mat4", _build_mat_flt, 4, 64, 3, { { BATCH_IN, -16 }, { BATCH_IN, -16 }, { BATCH_OUT, -16 } },
        0, 64, SLP_FP_CONTRACT, 0, NULL, 0, NULL, NULL, 0 },
    { "b_fft", _build_fft, 16, 64, 2, { { BATCH_IN, 2 }, { BATCH_OUT, 2 } },
        0, 32, SLP_FP_CONTRACT, 0, NULL, 0, _make_sym, NULL, 0 },
    { "b_chol", _build_cholsolve, 6, 64, 3, { { BATCH_IN, -21 }, { BATCH_IN, 1 }, { BATCH_OUT, 1 } },
        0, 64, SLP_FP_CONTRACT, 0, NULL, 0, _make_cholsolve, _ref_cholsolve, 1e-10 },
    { "b_lorenz", _build_lorenz, 32, 64, 3, { { BATCH_INOUT, -3 }, { BATCH_SCALAR, 0 }, { BATCH_N, 0 } },
        0, 64, SLP_FP_CONTRACT, 0, NULL, 0, _make_lorenz, _ref_lorenz, 1e-10 },
    { "b_biquad", _build_biquad, 32, 64, 5, { { BATCH_IN, 1 }, { BATCH_OUT, 1 }, { BATCH_SHARED, -5 * BIQUADS },
        { BATCH_INOUT, -2 * BIQUADS }, { BATCH_N, 0 } },
        0, 32, SLP_FP_CONTRACT, 0, NULL, 0, _make_biquad, _ref_biquad, 1e-5 },
    { "b_raytri", _build_raytri, 1, 2048, 2, { { BATCH_IN, -9 }, { BATCH_SHARED, -6 } },
        1, 32, 0, 0, NULL, 1, _make_raytri, _ref_raytri, 1e-3 },
    { "b_bschol", _build_bscholes, 1, 512, 2, { { BATCH_IN, -5 }, { BATCH_OUT, -2 } },
        0, 64, SLP_FP_CONTRACT, 0, NULL, 0, _make_bscholes, _ref_bscholes, 1e-11 },
    { "b_chacha", _build_chacha, 20, 64, 2, { { BATCH_OUT, -16 }, { BATCH_IN, -16 } },
        0, 0, 0, 32, NULL, 0, NULL, NULL, 0 },
    { "b_sha256", _build_sha256, 1, 64, 2, { { BATCH_INOUT, -8 }, { BATCH_IN, -16 } },
        0, 0, 0, 32, NULL, 0, NULL, NULL, 0 },
    { "b_zeval", _build_zn_horner, 16, 256, 3, { { BATCH_SHARED, 1 }, { BATCH_N, 0 }, { BATCH_SCALAR, 0 } },
        1, 0, 0, 0, _nm32, 0, NULL, NULL, 0 },
    /* (elements of 32 bits) */
    { "b_zmul30", _build_zn_one_mul, 1, 1024, 3, { { BATCH_OUT, -1 }, { BATCH_IN, -1 }, { BATCH_IN, -1 } },
        0, 0, 0, 32, _nm30, 0, NULL, NULL, 0 },
    { "b_zaxpy30", _build_zn_one_axpy, 1, 1024, 2, { { BATCH_INOUT, -1 }, { BATCH_IN, -1 } },
        0, 0, 0, 32, _nm30, 0, NULL, NULL, 0 },
    { "b_zdot30", _build_zn_dot, 32, 128, 3, { { BATCH_IN, 1 }, { BATCH_IN, 1 }, { BATCH_N, 0 } },
        1, 0, 0, 32, _nm30, 0, NULL, NULL, 0 },
    { "b_zdot16", _build_zn_dot, 32, 128, 3, { { BATCH_IN, 1 }, { BATCH_IN, 1 }, { BATCH_N, 0 } },
        1, 0, 0, 32, _nm16, 0, NULL, NULL, 0 },
    { "b_zeval30", _build_zn_horner, 16, 256, 3, { { BATCH_SHARED, 1 }, { BATCH_N, 0 }, { BATCH_SCALAR, 0 } },
        1, 0, 0, 32, _nm30, 0, NULL, NULL, 0 },
    { "b_zntt30", _build_zn_ntt, 16, 64, 1, { { BATCH_INOUT, -16 } },
        0, 0, 0, 32, _nm30, 0, NULL, NULL, 0 },
    /* (elements of 64 bits, n on each side of the bounds of the reductions) */
#define ZN_FEW(b) \
    { "b_zadd" #b, _build_zn_add_few, 4, 256, 3, { { BATCH_OUT, 1 }, { BATCH_IN, 1 }, { BATCH_IN, 1 } }, \
        0, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zmul" #b, _build_zn_mul_few, 4, 256, 3, { { BATCH_OUT, 1 }, { BATCH_IN, 1 }, { BATCH_IN, 1 } }, \
        0, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zaxpy" #b, _build_zn_axpy_few, 4, 256, 3, { { BATCH_INOUT, 1 }, { BATCH_IN, 1 }, { BATCH_IN, 1 } }, \
        0, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zdot" #b, _build_zn_dot_few, 4, 256, 2, { { BATCH_IN, 1 }, { BATCH_IN, 1 } }, \
        1, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zdotn" #b, _build_zn_dot, 32, 128, 3, { { BATCH_IN, 1 }, { BATCH_IN, 1 }, { BATCH_N, 0 } }, \
        1, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zeval" #b, _build_zn_eval_few, 4, 256, 2, { { BATCH_IN, 1 }, { BATCH_IN, -1 } }, \
        1, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zsum" #b, _build_zn_sums_few, 4, 256, 2, { { BATCH_IN, 1 }, { BATCH_IN, 1 } }, \
        1, 0, 0, 0, _nm##b, 0, NULL, NULL, 0 }
    ZN_FEW(50), ZN_FEW(60), ZN_FEW(63), ZN_FEW(64),
#undef ZN_FEW
#define ZN_SUMMED(b, limb) \
    { "b_zdist" #b, _build_zn_dist, 32, 128, 3, { { BATCH_IN, 1 }, { BATCH_IN, 1 }, { BATCH_N, 0 } }, \
        1, 0, 0, limb, _nm##b, 0, NULL, NULL, 0 }, \
    { "b_zstr" #b, _build_zn_strassen, 4, 64, 3, { { BATCH_OUT, -16 }, { BATCH_IN, -16 }, { BATCH_IN, -16 } }, \
        0, 0, 0, limb, _nm##b, 0, NULL, NULL, 0 }
    ZN_SUMMED(30, 32), ZN_SUMMED(50, 0), ZN_SUMMED(60, 0)
#undef ZN_SUMMED
};

#define NR_BATCH_KERNELS ((slong) (sizeof(batch_kernels) / sizeof(batch_kernels[0])))

/* The data of a kernel, of words of sz bytes, the instances one after the
 * other: argument k, of len[k] elements an instance, and the value returned
 * after the arguments. */
typedef struct
{
    const batch_kernel * K;
    slong sz;
    slong len[BATCH_ARGS + 1];
    char * in[BATCH_SETS][BATCH_ARGS + 1];
    char * want[BATCH_ARGS + 1];        /* what set 0 gives */
}
batch_data;

/* Code for the layouts of plan, its data, and arguments as words. */
typedef struct
{
    const slp_plan_struct * plan;
    bench_fn fn;
    void * buf[BATCH_ARGS + 1];
    uint64_t word[8];
    double t;
}
batch_version;

static int
_batch_written(const batch_kernel * K, slong k)
{
    return k == K->nr_args || K->args[k].kind == BATCH_OUT || K->args[k].kind == BATCH_INOUT;
}

/* Whether there is anything at k: an array, or a scalar that varies. */
static int
_batch_is_data(const batch_kernel * K, slong k)
{
    return (k == K->nr_args) ? K->nr_ret != 0 : K->args[k].kind != BATCH_N;
}

static void
_put(char * x, double v, const batch_kernel * K)
{
    if (K->flt == 64)
        memcpy(x, &v, 8);
    else if (K->flt == 32)
    {
        float f = (float) v;

        memcpy(x, &f, 4);
    }
    else
        _slp_word_set(x, (uint64_t) v, (K->bits != 0) ? K->bits / 8 : 8);
}

static double
_get_flt(const char * x, int flt)
{
    double d;
    float f;

    if (flt == 32)
    {
        memcpy(&f, x, 4);
        return f;
    }
    memcpy(&d, x, 8);
    return d;
}

static void
_batch_data_init(batch_data * D, const batch_kernel * K, const slp_t p, flint_rand_t state)
{
    double * x[BATCH_ARGS], * y[BATCH_ARGS];
    slong s, j, k, i;

    FLINT_ASSERT(K->bits == 0 || K->bits == 32);
    D->K = K;
    D->sz = p->ctx->sizeof_elem;
    for (k = 0; k <= K->nr_args; k++)
    {
        int len = (k == K->nr_args) ? 0 : K->args[k].len;

        D->len[k] = !_batch_is_data(K, k) ? 0 : (len == 0) ? 1 : (len < 0) ? -len : len * K->n;
        D->want[k] = flint_calloc(D->len[k] * K->m + 1, D->sz);
        for (s = 0; s < BATCH_SETS; s++)
            D->in[s][k] = flint_calloc(D->len[k] * K->m + 1, D->sz);
        if (k < K->nr_args)
        {
            x[k] = flint_calloc(D->len[k] + 32, sizeof(double));
            y[k] = flint_calloc(D->len[k] + 32, sizeof(double));
        }
    }

    for (s = 0; s < BATCH_SETS; s++)
        for (j = 0; j < K->m; j++)
        {
            void * ptr[BATCH_ARGS];
            int64_t n = K->n;
            uint64_t ret[2] = { 0, 0 };
            double r = 0;

            for (k = 0; k < K->nr_args; k++)
                for (i = 0; i < D->len[k] && (K->args[k].kind != BATCH_SHARED || j == 0); i++)
                {
                    ulong top = (K->mod != NULL) ? K->mod[0] : UWORD(1) << 32;

                    x[k][i] = (K->args[k].kind == BATCH_OUT) ? 0
                            : (K->flt != 0) ? (double) (n_randlimb(state) >> 11) * 0x1p-53
                            : (double) n_randint(state, top);
                }
            if (K->make != NULL)
                K->make(x, K->n);
            for (k = 0; k < K->nr_args; k++)
                for (i = 0; i < D->len[k]; i++)
                {
                    char * e = D->in[s][k] + ((K->args[k].kind == BATCH_SHARED ? 0 : j * D->len[k]) + i) * D->sz;

                    _put(e, x[k][i], K);
                    y[k][i] = (K->flt != 0) ? _get_flt(e, K->flt) : 0;
                }
            if (s != 0)
                continue;

            /* what it should do */
            for (k = 0; k < K->nr_args; k++)
            {
                slong at = (K->args[k].kind == BATCH_SHARED) ? 0 : j * D->len[k] * D->sz;

                ptr[k] = (K->args[k].kind == BATCH_N) ? (void *) &n : D->want[k] + at;
                memcpy(D->want[k] + at, D->in[0][k] + at, D->len[k] * D->sz);
            }
            if (slp_run(ret, p, ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
            {
                flint_printf("%s: slp_run failed\n", K->name);
                flint_abort();
            }
            if (K->nr_ret != 0)
                _slp_word_set(D->want[K->nr_args] + j * D->sz, ret[0], D->sz);

            if (K->ref == NULL)
                continue;
            K->ref(y, &r, K->n);
            for (k = 0; k <= K->nr_args; k++)
                for (i = 0; i < D->len[k] && _batch_written(K, k); i++)
                {
                    double u = _get_flt(D->want[k] + (j * D->len[k] + i) * D->sz, K->flt);
                    double v = (k == K->nr_args) ? r : y[k][i];

                    if (!(fabs(u - v) <= K->tol * (1 + fabs(v))))
                    {
                        flint_printf("%s: the program disagrees with its reference: %.17g, not %.17g "
                                "(instance %wd, argument %wd, element %wd)\n", K->name, u, v, j, k, i);
                        flint_abort();
                    }
                }
        }

    for (k = 0; k < K->nr_args; k++)
    {
        flint_free(x[k]);
        flint_free(y[k]);
    }
}

static void
_batch_data_clear(batch_data * D)
{
    slong s, k;

    for (k = 0; k <= D->K->nr_args; k++)
    {
        flint_free(D->want[k]);
        for (s = 0; s < BATCH_SETS; s++)
            flint_free(D->in[s][k]);
    }
}

static slp_layout_srcptr
_batch_layout(const batch_version * V, slong k)
{
    return (k == V->plan->nr_args) ? V->plan->ret : V->plan->args + k;
}

/* Sets V to the code f, for the layouts of plan. */
static void
_batch_version_init(batch_version * V, const slp_plan_t plan, void * f, const batch_data * D)
{
    const batch_kernel * K = D->K;
    slong k, nr = 0;

    memset(V, 0, sizeof(*V));
    V->plan = plan;
    V->t = 1e300;
    for (k = 0; k <= K->nr_args; k++)
    {
        if (_batch_is_data(K, k))
        {
            size_t size = slp_layout_size(_batch_layout(V, k), D->len[k], K->m);

            /* (in whole lines of cache) */
            V->buf[k] = flint_aligned_alloc(64, (size + 63) / 64 * 64);
            memset(V->buf[k], 0, size);
            V->word[nr++] = (uint64_t) (uintptr_t) V->buf[k];
        }
        else if (k < K->nr_args)
            V->word[nr++] = (uint64_t) K->n;
    }
    /* (the lanes are to divide it: the last block is whole, as in the arrays) */
    V->word[nr++] = (uint64_t) ((K->m + plan->lanes - 1) / plan->lanes * plan->lanes);
    V->fn.f = f;
    V->fn.k = (int) nr;
}

static void
_batch_version_clear(batch_version * V)
{
    slong k;

    for (k = 0; k <= BATCH_ARGS; k++)
        if (V->buf[k] != NULL)
            flint_aligned_free(V->buf[k]);
}

static void
_batch_set(batch_version * V, const batch_data * D, slong s, gr_ctx_struct * ctx)
{
    slong k;

    for (k = 0; k <= D->K->nr_args; k++)
        if (V->buf[k] != NULL)
            slp_pack(V->buf[k], _batch_layout(V, k), D->in[s][k], D->len[k], D->len[k], D->K->m, ctx);
}

/* Whether V does set 0 as slp_run did. */
static int
_batch_agrees(batch_version * V, const batch_data * D, gr_ctx_struct * ctx)
{
    const batch_kernel * K = D->K;
    slong k;
    int ok = 1;

    _batch_set(V, D, 0, ctx);
    _run(&V->fn, V->word, 1);
    for (k = 0; k <= K->nr_args; k++)
    {
        bench_result got, want;

        if (V->buf[k] == NULL || !_batch_written(K, k))
            continue;
        want.w = D->want[k];
        want.len = got.len = D->len[k] * K->m * D->sz;
        got.w = flint_malloc(got.len);
        slp_unpack(got.w, D->len[k], V->buf[k], _batch_layout(V, k), D->len[k], K->m, ctx);
        ok &= (K->fp != 0) ? _result_close(&got, &want, K->flt) : _result_equal(&got, &want);
        flint_free(got.w);
    }
    return ok;
}

/* Nanoseconds, finer than _now where that is only of whole microseconds. */
static double
_now_fine(void)
{
#if defined(__APPLE__)
    return (double) clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    return _now();
#endif
}

/* The nanoseconds that taking the time takes. */
static double
_clock_time(void)
{
    double t0 = _now_fine();
    slong i;

    for (i = 0; i < 100000; i++)
        (void) _now_fine();
    return (_now_fine() - t0) / 100000;
}

/* V[j].t = the nanoseconds an instance takes: the best of some rounds, in
 * each of which every version does all the sets, in turns. */
static void
_batch_time(batch_version * V, slong nr, const batch_data * D, gr_ctx_struct * ctx)
{
    slong r, j, s, reps[BATCH_WS + 2 * MAX_CC];
    double clock;

    _warm_up(200);
    clock = _clock_time();
    for (j = 0; j < nr; j++)
        for (reps[j] = 1; !D->K->fresh; reps[j] *= 2)
        {
            double t0;

            _batch_set(V + j, D, 0, ctx);
            t0 = _now_fine();
            _run(&V[j].fn, V[j].word, reps[j]);
            if (_now_fine() - t0 > 2e4)
                break;
        }

    for (r = 0; r < 15; r++)
        for (j = 0; j < nr; j++)
        {
            double t = 0;

            for (s = 0; s < BATCH_SETS; s++)
            {
                double t0;

                _batch_set(V + j, D, s, ctx);
                t0 = _now_fine();
                _run(&V[j].fn, V[j].word, reps[j]);
                t += _now_fine() - t0 - clock;
            }
            V[j].t = FLINT_MIN(V[j].t, t / (double) (BATCH_SETS * D->K->m * reps[j]));
        }
}

/* Prints the program of the batch as C, that over Z/nZ lowered to limbs. */
static void
_batch_emit(const char * src, const slp_t p, const slp_plan_t plan, gr_ctx_struct * limb)
{
    FILE * out = fopen(src, "w");
    slp_t q, r;

    if (out == NULL)
        flint_abort();
    fprintf(out, "#define SLP_C_RESTRICT restrict\n");
    slp_emit_c_prelude(out);
    slp_init(q, p->ctx);
    if (slp_batch(q, p, plan) != SLP_SUCCESS)
        flint_abort();
    if (_slp_ctx_nmod(p->ctx))
    {
        slp_arena_struct a;

        _slp_arena_init(&a);
        slp_init(r, limb);
        if (_slp_lower_nmod(r, q, 0, &a) != SLP_SUCCESS)
            flint_abort();
        if (slp_emit_c(out, r, "kernel") != 0)
            flint_abort();
        slp_clear(r);
        _slp_arena_clear(&a);
    }
    else if (slp_emit_c(out, q, "kernel") != 0)
        flint_abort();
    slp_clear(q);
    fclose(out);
}

static void
_plan_init(slp_plan_t plan, const batch_kernel * K, const slp_t p, int w)
{
    slong k;

    slp_plan_init(plan, p, 1);
    for (k = 0; k < K->nr_args; k++)
    {
        if (K->args[k].kind == BATCH_SHARED)
            slp_plan_share(plan, k, 1);
        else if (w != 0 && K->args[k].kind != BATCH_N)
        {
            slp_layout_t l;

            if (slp_layout_native(l, SLP_MAIN, p->ctx, w) != SLP_SUCCESS)
                flint_abort();
            slp_plan_fix(plan, k, l);
        }
    }
}

/* The cycles an instance of p takes by the plan, as _choose_lanes estimates
 * them (for the 64 blocks that cost.c takes a loop of unknown length to have,
 * and as many iterations of loops of n in p). */
static double
_batch_estimate(slp_compiler_t c, const slp_t p, const slp_plan_t plan)
{
    double cost = -1;
    slp_t q;

    slp_init(q, p->ctx);
    if (slp_batch(q, p, plan) == SLP_SUCCESS)
    {
        _slp_compiler_optimize(c, q, plan->fp);
        _slp_say_trips(&c->work);
        if (_slp_compiler_widen(c, &plan->target, plan->fp) == SLP_SUCCESS)
        {
            _slp_arena_reset(&c->arena);
            cost = _slp_cost(&c->work, _slp_compiler_machine(c, &plan->target), &c->arena)
                    / (64.0 * plan->lanes);
        }
    }
    slp_clear(q);
    return cost;
}

/* (by_lanes: what p-bench lanes prints) */
static void
_bench_batch(const char * dir, const batch_kernel * K, const compiler * cc, int nr_cc, slp_compiler_t comp,
        double unit, int by_lanes, flint_rand_t state)
{
    gr_ctx_t ctx, limb;
    slp_t p;
    slp_opts_struct opts[1];
    slp_target_struct target;
    slp_plan_t plan, plans[BATCH_WS + 1];
    slp_code_t code[BATCH_WS];
    batch_data D[1];
    batch_version V[BATCH_WS + 2 * MAX_CC];
    void * lib[2 * MAX_CC];
    slong nr = 0, k, r;
    int at[2 * MAX_CC], jat[BATCH_WS], j, best = 0, wc, chosen = -1;
    double tplan = 0, tcomp = 0;

    gr_ctx_init_limb(limb);
    if (K->mod != NULL && K->bits == 32)
    {
        gr_ctx_clear(limb);
        gr_ctx_init_uint(limb, 32);
        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, K->mod[0]));
    }
    else if (K->mod != NULL) gr_ctx_init_nmod(ctx, K->mod[0]);
    else if (K->flt == 64) GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    else if (K->flt == 32) gr_ctx_init_ffloat(ctx);
    else gr_ctx_init_uint(ctx, K->bits);
    K->build(p, ctx, K->n);
    _batch_data_init(D, K, p, state);

    _bench_target(&target, comp);
    if (getenv("SLP_BENCH_BITS") != NULL && getenv("SLP_BENCH_AVX2") == NULL)
        target.vector_bits = atoi(getenv("SLP_BENCH_BITS"));
    opts->target = &target;
    opts->fp = K->fp;
    opts->objective = SLP_OBJECTIVE_DEFAULT;

    /* the plan */
    _plan_init(plan, K, p, 0);
    for (r = 0; r <= 20; r++)
    {
        slp_code_t f;
        double t0 = _now(), t1;

        slp_code_init(f);
        if (slp_plan(plan, comp, p, opts) != SLP_SUCCESS)
        {
            flint_printf("%s: no plan\n", K->name);
            flint_abort();
        }
        t1 = _now();
        if (slp_compile_plan(f, comp, p, plan) != SLP_SUCCESS)
        {
            flint_printf("%s: not compiled\n", K->name);
            flint_abort();
        }
        /* (not the first, on cold caches) */
        if (r > 0)
        {
            tplan += (t1 - t0) / 20 / 1e3;
            tcomp += (_now() - t1) / 20 / 1e3;
        }
        slp_code_clear(f);
    }

    /* the JIT, for each W */
    for (k = 0; k < BATCH_WS; k++)
    {
        int w = 1 << k;

        _plan_init(plans[k], K, p, w);
        slp_code_init(code[k]);
        jat[k] = -1;
        if (slp_plan(plans[k], comp, p, opts) != SLP_SUCCESS)
            flint_abort();
        if (slp_compile_plan(code[k], comp, p, plans[k]) != SLP_SUCCESS)
            continue;
        _batch_version_init(V + nr, plans[k], code[k]->entry, D);
        if (!_batch_agrees(V + nr, D, ctx))
        {
            flint_printf("%s: the JIT's code for %d lanes disagrees\n", K->name, w);
            flint_abort();
        }
        if (w == plan->lanes)
            chosen = (int) k;
        jat[k] = (int) nr++;
    }
    if (chosen < 0 || jat[0] < 0)
        flint_abort();

    /* the C compilers, for W = 1 and wc */
    wc = (plan->lanes > 1) ? plan->lanes : 64 / (int) D->sz;
    _plan_init(plans[BATCH_WS], K, p, wc);
    if (slp_plan(plans[BATCH_WS], comp, p, opts) != SLP_SUCCESS)
        flint_abort();
    for (k = 0; k < 2; k++)
    {
        const slp_plan_struct * pl = (k == 0) ? plans[0] : plans[BATCH_WS];
        char src[512], so[1024];

        snprintf(src, sizeof(src), "%s/%s_%d.c", dir, K->name, pl->lanes);
        _batch_emit(src, p, pl, limb);
        for (j = 0; j < nr_cc; j++)
        {
            slong i = 2 * j + k;
            void * f = NULL;

            snprintf(so, sizeof(so), "%s/%s_%d_%s.so", dir, K->name, pl->lanes, cc[j].label);
            at[i] = -1;
            lib[i] = NULL;
            if (_cc(cc + j, src, so, K->fp) < 0)
                continue;
            if ((lib[i] = dlopen(so, RTLD_NOW | RTLD_LOCAL)) == NULL || (f = dlsym(lib[i], "kernel")) == NULL)
            {
                flint_printf("%s: %s\n", K->name, dlerror());
                flint_abort();
            }
            _batch_version_init(V + nr, pl, f, D);
            if (!_batch_agrees(V + nr, D, ctx))
            {
                flint_printf("%s: %s's code for %d lanes disagrees\n", K->name, cc[j].label, pl->lanes);
                flint_abort();
            }
            at[i] = (int) nr++;
        }
    }

    _batch_time(V, nr, D, ctx);
    for (k = 1; k < BATCH_WS; k++)
        if (jat[k] >= 0 && V[jat[k]].t < V[jat[best]].t)
            best = (int) k;

    if (by_lanes)
    {
        flint_printf("%-9s %9s", K->name, "estimate");
        for (k = 0; k < BATCH_WS; k++)
            flint_printf(" %8.2f%c", _batch_estimate(comp, p, plans[k]), (k == chosen) ? '*' : ' ');
        flint_printf("\n%-9s %9s", "", "time");
        for (k = 0; k < BATCH_WS; k++)
            if (jat[k] >= 0)
                flint_printf(" %8.2f%c", V[jat[k]].t * unit, (k == best) ? '*' : ' ');
            else
                flint_printf(" %8s ", "-");
        flint_printf("  %5.2f", V[jat[chosen]].t / V[jat[best]].t);
        if (plan->target.vector_bits != 0)
            flint_printf("  (%d bits)", plan->target.vector_bits);
        flint_printf("\n");
        goto done;
    }

    flint_printf("%-9s %4wd %3d %9.2f %9.2f %9.2f %4d", K->name, K->n, plan->lanes, V[jat[chosen]].t * unit,
            V[jat[0]].t * unit, V[jat[best]].t * unit, 1 << best);
    for (k = 0; k < 2; k++)
    {
        if (k == 1)
            flint_printf(" %4d", wc);
        for (j = 0; j < nr_cc; j++)
        {
            if (at[2 * j + k] >= 0)
                flint_printf(" %9.2f", V[at[2 * j + k]].t * unit);
            else
                flint_printf(" %9s", "-");
        }
    }
    flint_printf(" %9.0f %9.0f", tplan, tcomp);
    for (k = 0; k < BATCH_WS; k++)
        if (jat[k] < 0)
            flint_printf("  (W = %d not compiled)", 1 << k);
    flint_printf("\n");

done:
    for (k = 0; k < nr; k++)
        _batch_version_clear(V + k);
    for (k = 0; k < 2 * nr_cc; k++)
        if (lib[k] != NULL)
            dlclose(lib[k]);
    for (k = 0; k < BATCH_WS; k++)
        slp_code_clear(code[k]);
    for (k = 0; k <= BATCH_WS; k++)
        slp_plan_clear(plans[k]);
    slp_plan_clear(plan);
    _batch_data_clear(D);
    slp_clear(p);
    /* (comp outlives ctx) */
    _slp_reset(&comp->work, comp->limb);
    _slp_reset(&comp->tmp, comp->limb);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
}

static void
_bench_batches(const char * dir, flint_rand_t state, int by_lanes, int nr_only, char * const * only)
{
    compiler cc[MAX_CC];
    int nr_cc = by_lanes ? 0 : _compilers(cc, MAX_CC), j, k;
    double ghz = _ghz(), unit = (ghz > 0) ? ghz : 1;
    slp_compiler_t comp;
    slong ki;

    slp_compiler_init(comp);
    _read_costs(comp);
    flint_printf("batches: %s per instance", (ghz > 0) ? "cycles" : "nanoseconds");
    if (ghz > 0)
        flint_printf(", at %.2f GHz", ghz);
    if (by_lanes)
    {
        flint_printf(";\n* the W planned, and the fastest; last, the time of the one over that of the other\n\n%-19s", "W");
        for (k = 0; k < BATCH_WS; k++)
            flint_printf(" %8d ", 1 << k);
        flint_printf("\n");
    }
    else
    {
        flint_printf(";\nW: the lanes planned; best: the fastest of W = 1, 2, 4, ..., 64; then the C\n"
                     "compilers, on instances one after the other and on Wc interleaved; the times to\n"
                     "plan and to compile in us\n\n");

        flint_printf("%-9s %4s %3s %9s %9s %9s %4s", "kernel", "n", "W", "jit", "jit W=1", "jit best", "at W");
        for (k = 0; k < 2; k++)
        {
            if (k == 1)
                flint_printf(" %4s", "Wc");
            for (j = 0; j < nr_cc; j++)
                flint_printf(" %5.5s%s", cc[j].label, (k == 0) ? " W=1" : "  Wc");
        }
        flint_printf(" %9s %9s\n", "plan us", "jit us");
    }

    for (ki = 0; ki < NR_BATCH_KERNELS; ki++)
    {
        for (j = 0; j < nr_only && strcmp(only[j], batch_kernels[ki].name) != 0; j++)
            ;
        if (nr_only == 0 || j < nr_only)
            _bench_batch(dir, batch_kernels + ki, cc, nr_cc, comp, unit, by_lanes, state);
    }
    slp_compiler_clear(comp);
}

/* Residues of several limbs, and functions **********************************/

/* Programs over gr_ctx_init_mpn_mod, and programs with functions (see
 * "Functions" in slp.h), each timed in several versions, a row each:
 *
 *   - the JIT's code for arrays of plain residues and for arrays in Montgomery's
 *     form, with * after the one that slp_plan chooses;
 *   - of a program with functions, for that form, with none of them called, and
 *     with all (the rows before: those that the compiler chose);
 *   - the C compilers' code for the program lowered to limbs, for that form and
 *     with the reductions that the JIT took, its functions as functions of C;
 *   - a program written by hand on limbs, if there is one (only the
 *     lowering is then by hand: the JIT compiles it);
 *   - the same by FLINT's functions, and by blst's, which take Montgomery's form
 *     (and only for the moduli of BLS12-381).
 *
 * All must give what slp_run does, the data converted to the form.  Before them
 * the bounds: see _mm_bounds. */

/* floor(2^125 pi) + 3, a prime: of no special form */
static const ulong _mm_p127[2] = { UWORD(0x62633145c06e0eb9), UWORD(0x6487ed5110b4611a) };

/* What a kernel has to do, of residues of k limbs: products, squares,
 * reductions (of 2 k limbs to k, sums of products being reduced once),
 * additions of limbs besides those, and the most products that wait for each
 * other, each reduced. */
typedef struct
{
    double mul, sqr, red, add, seq;
}
mm_ops;

typedef struct
{
    const char * name;
    void (* build)(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o);
    slong k;                    /* limbs of the modulus (1: gr_ctx_init_nmod) */
    const ulong * mod;
    slong n;                    /* the elements of a loop, reported by element, or
                                   0: by call */
    int len[3];                 /* the elements of rp, ap and bp (0: no bp) */
    void * (* ref)(void);       /* by FLINT, or NULL, */
    const char * ref_name;
    void * (* blst)(slong k);   /* and by blst */
    const char * blst_name;
    void (* hand)(slp_t p, gr_ctx_t limb);  /* on limbs, in Montgomery's form, or NULL */
}
mm_kernel;

/* rp, ap (, bp) of nr[] elements, and the index 0 */
static slp_val
_mm_arrays(slp_t p, slp_arr * arr, const slong * nr)
{
    slong k;

    arr[0] = slp_output(p, SLP_MAIN);
    arr[1] = slp_input(p, SLP_MAIN);
    if (nr[2] != 0)
        arr[2] = slp_input(p, SLP_MAIN);
    for (k = 0; k < 3; k++)
        if (nr[k] != 0)
            slp_arr_len(p, arr[k], slp_const_z64(p, nr[k]));
    return slp_const_z64(p, 0);
}

/* rp, ap, bp -> rp = ap bp, one element */
static void
_build_mm_mul(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slp_arr a[3];
    slp_val i0;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 8, 16, 8);
    i0 = _mm_arrays(p, a, (slong []) { 1, 1, 1 });
    slp_store(p, a[0], i0, 0, slp_mul(p, slp_load(p, a[1], i0, 0), slp_load(p, a[2], i0, 0)));
    *o = (mm_ops) { 1, 0, 1, 0, 1 };
}

/* rp, ap -> rp = ap^2 */
static void
_build_mm_sqr(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slp_arr a[3];
    slp_val i0;

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 8, 16, 8);
    i0 = _mm_arrays(p, a, (slong []) { 1, 1, 0 });
    slp_store(p, a[0], i0, 0, slp_sqr(p, slp_load(p, a[1], i0, 0)));
    *o = (mm_ops) { 0, 1, 1, 0, 1 };
}

/* rp, ap, bp -> rp[i] = ap[i] bp[i] for i < n, independent */
static void
_build_mm_vmul(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slp_arr a[3];
    slp_loop l;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    _mm_arrays(p, a, (slong []) { n, n, n });
    l = slp_loop_begin(p, slp_const_z64(p, n), 1, 1, 0, NULL);
    slp_loop_independent(p, l);
    slp_store(p, a[0], l.index, 0, slp_mul(p, slp_load(p, a[1], l.index, 0), slp_load(p, a[2], l.index, 0)));
    slp_loop_end(p, l, NULL, NULL);
    *o = (mm_ops) { n, 0, n, 0, 1 };
}

/* rp, ap -> rp[i] = ap[i]^65537 for i < n, independent: 16 squares and a
 * product, one after the other */
static void
_build_mm_vpow(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slp_arr a[3];
    slp_val x, y;
    slp_loop l;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 40, 60, 8);
    _mm_arrays(p, a, (slong []) { n, n, 0 });
    l = slp_loop_begin(p, slp_const_z64(p, n), 1, 1, 0, NULL);
    slp_loop_independent(p, l);
    x = y = slp_load(p, a[1], l.index, 0);
    for (k = 0; k < 16; k++)
        y = slp_sqr(p, y);
    slp_store(p, a[0], l.index, 0, slp_mul(p, y, x));
    slp_loop_end(p, l, NULL, NULL);
    *o = (mm_ops) { n, 16 * n, 17 * n, 0, 17 };
}

/* rp, ap, bp -> rp[0] = the sum of ap[i] bp[i] for i < n, reduced once */
static void
_build_mm_dot(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    static const ulong zero[MPN_MOD_MAX_LIMBS] = { 0 };
    slp_arr a[3];
    slp_val i0, s;
    slp_loop l;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    i0 = _mm_arrays(p, a, (slong []) { 1, n, n });
    s = slp_const_main(p, zero);
    l = slp_loop_begin(p, slp_const_z64(p, n), 1, 1, 1, &s);
    s = slp_mul(p, slp_load(p, a[1], l.index, 0), slp_load(p, a[2], l.index, 0));
    s = slp_add(p, slp_loop_carried(l, 0), s);
    slp_loop_end(p, l, &s, &s);
    slp_store(p, a[0], i0, 0, s);
    *o = (mm_ops) { n, 0, 1, 2.0 * _slp_ctx_mpn_mod(ctx) * (n - 1), 1 };
}

/* A call of f, for na values of a and as many of b (or NULL), with nr results. */
static void
_mm_call(slp_t p, slp_func f, slp_val * r, slong nr, const slp_val * a, const slp_val * b, slong na)
{
    slp_val v[24];

    memcpy(v, a, na * sizeof(slp_val));
    if (b != NULL)
        memcpy(v + na, b, na * sizeof(slp_val));
    slp_fit_length(p, 1, nr, 1 + 2 * na);
    slp_call(p, r, f, v);
}

/* The body of a new function, with nr scalars x as its arguments. */
static slp_ptr
_mm_body(slp_t p, slp_func * f, slp_val * x, slong nr)
{
    slp_ptr g;
    slong k;

    *f = slp_func_new(p);
    g = slp_func_body(p, *f);
    slp_fit_length(g, 200, 300, 200);
    for (k = 0; k < nr; k++)
        x[k] = slp_scalar(g, SLP_MAIN);
    return g;
}

/* rp, ap -> rp = 1 / ap, as ap^(n - 2) for the prime n: its digits of 4 bits from the top, with a function
 * for x^16 y (and one for x^16), and ap^j for j < 16 first */
static void
_build_mm_inv(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slong nl = _slp_ctx_mpn_mod(ctx), i, k;
    slp_func f[2];
    slp_val i0, t[16], x[2];
    slp_arr a[3];
    ulong e[MPN_MOD_MAX_LIMBS];
    unsigned used = 0;
    slp_ptr g;

    (void) n;
    mpn_sub_1(e, MPN_MOD_CTX_MODULUS(ctx), nl, 2);

    slp_init(p, ctx);
    for (k = 0; k < 2; k++)
    {
        g = _mm_body(p, f + k, x, 2 - k);
        for (i = 0; i < 4; i++)
            x[0] = slp_sqr(g, x[0]);
        if (k == 0)
            x[0] = slp_mul(g, x[0], x[1]);
        slp_return_n(g, x, 1);
    }

    slp_fit_length(p, 30, 60, 8);
    i0 = _mm_arrays(p, a, (slong []) { 1, 1, 0 });
    *o = (mm_ops) { 0, 0, 0, 0, 0 };
    t[1] = slp_load(p, a[1], i0, 0);
    for (k = 2; k < 16; k++)
        t[k] = (k % 2 == 0) ? slp_sqr(p, t[k / 2]) : slp_mul(p, t[k - 1], t[1]);

    i = 16 * nl - 1;
#define DIGIT(i) ((e[(i) / 16] >> (4 * ((i) % 16))) & 15)
    while (DIGIT(i) == 0)
        i--;
    x[0] = t[DIGIT(i)];
    used |= 1 << DIGIT(i);
    for (i--; i >= 0; i--)
    {
        int zero = (DIGIT(i) == 0);

        used |= 1 << DIGIT(i);
        x[1] = zero ? x[0] : t[DIGIT(i)];
        slp_fit_length(p, 1, 1, 3);
        slp_call(p, x, f[zero], x);
        o->sqr += 4;
        o->mul += !zero;
        o->red += 5 - zero;
        o->seq += 5 - zero;
    }
#undef DIGIT
    /* the powers that are used, or that one used is made of */
    for (k = 15; k > 1; k--)
        if ((used >> k) & 1)
        {
            used |= 1 << ((k % 2 == 0) ? k / 2 : k - 1);
            o->sqr += (k % 2 == 0);
            o->mul += (k % 2 != 0);
            o->red++;
        }
    slp_fit_length(p, 2, 2, 4);
    slp_store(p, a[0], i0, 0, x[0]);
}

/* The tower of _build_fpk_mul over any ring, elements of it as one value each, with functions for
 * the products in F_p^2 (M) and F_p^6 (W).  When to reduce is the compiler's choice. */

/* r = a b in F_p^2 */
static void
_mm_fp2(slp_t p, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val t0 = slp_mul(p, a[0], b[0]), t1 = slp_mul(p, a[1], b[1]), t2;

    t2 = slp_mul(p, slp_add(p, a[0], a[1]), slp_add(p, b[0], b[1]));
    r[0] = slp_sub(p, t0, t1);
    r[1] = slp_sub(p, slp_sub(p, t2, t0), t1);
}

static void
_mm_add(slp_t p, slp_val * r, const slp_val * a, const slp_val * b, slong nr)
{
    slong k;

    for (k = 0; k < nr; k++)
        r[k] = slp_add(p, a[k], b[k]);
}

static void
_mm_sub(slp_t p, slp_val * r, const slp_val * a, const slp_val * b, slong nr)
{
    slong k;

    for (k = 0; k < nr; k++)
        r[k] = slp_sub(p, a[k], b[k]);
}

/* r = (u + 1) a */
static void
_mm_xi(slp_t p, slp_val * r, const slp_val * a)
{
    slp_val t = slp_sub(p, a[0], a[1]);

    r[1] = slp_add(p, a[0], a[1]);
    r[0] = t;
}

/* r = a b in F_p^6, by M */
static void
_mm_fp6(slp_t p, slp_func M, slp_val * r, const slp_val * a, const slp_val * b)
{
    slp_val t[6], x[2], y[2], z[2];
    slong k;

    for (k = 0; k < 6; k += 2)
        _mm_call(p, M, t + k, 2, a + k, b + k, 2);

    _mm_add(p, x, a + 2, a + 4, 2);
    _mm_add(p, y, b + 2, b + 4, 2);
    _mm_call(p, M, z, 2, x, y, 2);
    _mm_sub(p, z, z, t + 2, 2);
    _mm_sub(p, z, z, t + 4, 2);
    _mm_xi(p, z, z);
    _mm_add(p, r, t, z, 2);

    _mm_add(p, x, a, a + 2, 2);
    _mm_add(p, y, b, b + 2, 2);
    _mm_call(p, M, z, 2, x, y, 2);
    _mm_sub(p, z, z, t, 2);
    _mm_sub(p, z, z, t + 2, 2);
    _mm_xi(p, x, t + 4);
    _mm_add(p, r + 2, z, x, 2);

    _mm_add(p, x, a, a + 4, 2);
    _mm_add(p, y, b, b + 4, 2);
    _mm_call(p, M, z, 2, x, y, 2);
    _mm_sub(p, z, z, t, 2);
    _mm_sub(p, z, z, t + 4, 2);
    _mm_add(p, r + 4, z, t + 2, 2);
}

/* rp, ap, bp -> rp = ap bp in F_p^2 */
static void
_build_mm_fp2(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slong k = FLINT_MAX(_slp_ctx_mpn_mod(ctx), 1), i;
    slp_val i0, a[2], b[2], r[2];
    slp_arr arr[3];

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 20, 40, 20);
    i0 = _mm_arrays(p, arr, (slong []) { 2, 2, 2 });
    for (i = 0; i < 2; i++)
    {
        a[i] = slp_load(p, arr[1], i0, (int32_t) i);
        b[i] = slp_load(p, arr[2], i0, (int32_t) i);
    }
    _mm_fp2(p, r, a, b);
    for (i = 0; i < 2; i++)
        slp_store(p, arr[0], i0, (int32_t) i, r[i]);
    /* (2 sums of factors, 3 of products) */
    *o = (mm_ops) { 3, 0, 2, 8 * k, 1 };
}

/* rp, ap, bp -> rp = ap bp in F_p^12 */
static void
_build_mm_fp12(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slong k = FLINT_MAX(_slp_ctx_mpn_mod(ctx), 1), i;
    slp_val i0, a[12], b[12], r[12], t0[6], t1[6], x[6], y[6], z[6];
    slp_arr arr[3];
    slp_func M, W;
    slp_ptr g;

    (void) n;
    slp_init(p, ctx);
    g = _mm_body(p, &M, x, 4);
    _mm_fp2(g, r, x, x + 2);
    slp_return_n(g, r, 2);
    g = _mm_body(p, &W, a, 12);
    _mm_fp6(g, M, r, a, a + 6);
    slp_return_n(g, r, 6);

    slp_fit_length(p, 150, 200, 60);
    i0 = _mm_arrays(p, arr, (slong []) { 12, 12, 12 });
    for (i = 0; i < 12; i++)
    {
        a[i] = slp_load(p, arr[1], i0, (int32_t) i);
        b[i] = slp_load(p, arr[2], i0, (int32_t) i);
    }

    _mm_call(p, W, t0, 6, a, b, 6);
    _mm_call(p, W, t1, 6, a + 6, b + 6, 6);
    _mm_add(p, x, a, a + 6, 6);
    _mm_add(p, y, b, b + 6, 6);
    _mm_call(p, W, z, 6, x, y, 6);
    _mm_sub(p, z, z, t0, 6);
    _mm_sub(p, r + 6, z, t1, 6);
    _mm_xi(p, x, t1 + 4);
    memcpy(x + 2, t1, 4 * sizeof(slp_val));
    _mm_add(p, r, t0, x, 6);

    slp_fit_length(p, 12, 0, 48);
    for (i = 0; i < 12; i++)
        slp_store(p, arr[0], i0, (int32_t) i, r[i]);
    /* F_p^6: 6 M, 12 sums of factors and 22 of products; here 3 of those, 12 and 20 */
    *o = (mm_ops) { 54, 0, 12, (3 * (6 * 8 + 12 + 44) + 12 + 40) * k, 1 };
}

/* rp, ap -> rp = 2 ap in G1, as _build_g1_dbl */
static void
_build_mm_dbl(slp_t p, gr_ctx_t ctx, slong n, mm_ops * o)
{
    slong nl = _slp_ctx_mpn_mod(ctx), k;
    slp_val i0, x, y, z, A, B, C, D, E, X3, Y3, Z3;
    slp_arr a[3];

    (void) n;
    slp_init(p, ctx);
    slp_fit_length(p, 60, 80, 20);
    i0 = _mm_arrays(p, a, (slong []) { 3, 3, 0 });
    x = slp_load(p, a[1], i0, 0);
    y = slp_load(p, a[1], i0, 1);
    z = slp_load(p, a[1], i0, 2);

    A = slp_sqr(p, x);
    B = slp_sqr(p, y);
    C = slp_sqr(p, B);
    D = slp_sub(p, slp_sub(p, slp_sqr(p, slp_add(p, x, B)), A), C);
    D = slp_add(p, D, D);
    E = slp_add(p, slp_add(p, A, A), A);
    X3 = slp_sub(p, slp_sub(p, slp_sqr(p, E), D), D);
    Z3 = slp_mul(p, slp_add(p, z, z), y);
    for (k = 0; k < 3; k++)
        C = slp_add(p, C, C);
    Y3 = slp_sub(p, slp_mul(p, E, slp_sub(p, D, X3)), C);

    slp_store(p, a[0], i0, 0, X3);
    slp_store(p, a[0], i0, 1, Y3);
    slp_store(p, a[0], i0, 2, Z3);
    /* C only goes into sums: 6 reductions.  One after the other: B, D, X3 and Y3.  The sums: of k limbs x + B,
       3 A (2), 2 D, 2 z, D - X3; of 2 k limbs 2 in D, 1 in X3, 8 C by a shift and 1 in Y3 */
    *o = (mm_ops) { 2, 5, 6, (6 + 2 * 5) * nl, 4 };
}

/* The product in F_p^12 on limbs, by hand ***/

/* With what the compiler has for itself to work on integers of several limbs (words.c): all products unreduced,
 * their sums too, and 12 reductions of Montgomery's, with functions for the unreduced products in
 * F_p^2 (M) and F_p^6 (W) and for the reduction (R).  Values are in [-neg, pos] times p or p^2. */

typedef struct
{
    slp_words_ctx_struct o[1];
    slp_func M, R, W;
}
hand_ctx;

static ulong _hand_p2[2 * FP];

/* r = c p, or c p^2 if sq; returns its limbs */
static slong
_hand_mulp(ulong * r, ulong c, int sq)
{
    slong n = sq ? 2 * FP : FP;

    r[n] = mpn_mul_1(r, sq ? _hand_p2 : _bls381_p, n, c);
    for (n++; n > 0 && r[n - 1] == 0; n--)
        ;
    return n;
}

/* x = the integer of n limbs, 12 or 6, in [-neg, pos] times p^2 or p */
static void
_hand_set(hand_ctx * H, slp_words_struct * x, const slp_val * limb, slong n, ulong neg, ulong pos)
{
    ulong s[2 * FP + 1], t[2 * FP + 1];
    slong sn = _hand_mulp(s, neg, n == 2 * FP), tn = _hand_mulp(t, pos, n == 2 * FP);

    _slp_words_set(x, H->o, limb, n, s, sn, t, tn);
}

/* r = x + y and x - y, unreduced, and x + y mod p */
#define HADD(r, x, y) _slp_words_add(r, H->o, x, y, 2 * FP)
#define HSUB(r, x, y) _slp_words_sub(r, H->o, x, y, 2 * FP)

static void
_hand_addp(hand_ctx * H, slp_words_struct * r, const slp_words_struct * x, const slp_words_struct * y)
{
    _slp_words_add(r, H->o, x, y, FP);
    _slp_words_correct(r, H->o, r, _bls381_p, FP, FP);
}

/* The limbs of the n integers x in v, nl each. */
static void
_hand_limbs(slp_val * v, const slp_words_struct * x, slong n, slong nl)
{
    slong k;

    for (k = 0; k < n; k++)
        memcpy(v + k * nl, x[k].limb, nl * sizeof(slp_val));
}

/* The ranges of the results of M and W, and of what R takes (all ways). */
static const ulong _hand_m_neg[2] = { 1, 0 }, _hand_m_pos[2] = { 1, 2 };
static const ulong _hand_w_neg[6] = { 6, 7, 8, 8, 4, 4 }, _hand_w_pos[6] = { 8, 7, 8, 8, 4, 4 };
#define HAND_BIAS 26

/* r = f(a, b) for a and b of n elements, in the ranges neg and pos times p^2 */
static void
_hand_call(hand_ctx * H, slp_func f, slp_words_struct * r, const slp_words_struct * a,
        const slp_words_struct * b, slong n, const ulong * neg, const ulong * pos)
{
    slp_val v[12 * FP], u[12 * FP];
    slong k;

    _hand_limbs(v, a, n, FP);
    _hand_limbs(v + n * FP, b, n, FP);
    slp_fit_length(H->o->q, 1, 2 * n * FP, 2 * n * FP + 1);
    slp_call(H->o->q, u, f, v);
    for (k = 0; k < n; k++)
        _hand_set(H, r + k, u + 2 * FP * k, 2 * FP, neg[k], pos[k]);
}

static void
_hand_m(hand_ctx * H, slp_words_struct * r, const slp_words_struct * a, const slp_words_struct * b)
{
    slp_words_struct t0, t1, x, y;

    _slp_words_mul(&t0, H->o, a, b, 2 * FP);
    _slp_words_mul(&t1, H->o, a + 1, b + 1, 2 * FP);
    _slp_words_add(&x, H->o, a, a + 1, FP);
    _slp_words_add(&y, H->o, b, b + 1, FP);
    _slp_words_mul(r + 1, H->o, &x, &y, 2 * FP);
    HSUB(r, &t0, &t1);
    HSUB(r + 1, r + 1, &t0);
    HSUB(r + 1, r + 1, &t1);
}

static void
_hand_w(hand_ctx * H, slp_words_struct * r, const slp_words_struct * a, const slp_words_struct * b)
{
    static const int ii[3] = { 2, 0, 0 }, jj[3] = { 4, 2, 4 };
    slp_words_struct t[6], x[2], y[2], z[2], h;
    slong k, i;

    for (k = 0; k < 6; k += 2)
        _hand_call(H, H->M, t + k, a + k, b + k, 2, _hand_m_neg, _hand_m_pos);
    for (k = 0; k < 3; k++)
    {
        for (i = 0; i < 2; i++)
        {
            _hand_addp(H, x + i, a + ii[k] + i, a + jj[k] + i);
            _hand_addp(H, y + i, b + ii[k] + i, b + jj[k] + i);
        }
        _hand_call(H, H->M, z, x, y, 2, _hand_m_neg, _hand_m_pos);
        for (i = 0; i < 2; i++)
        {
            HSUB(z + i, z + i, t + ii[k] + i);
            HSUB(z + i, z + i, t + jj[k] + i);
        }
        if (k == 0)
        {
            HSUB(&h, z, z + 1);
            HADD(r + 1, z, z + 1);
            HADD(r, &h, t);
            HADD(r + 1, r + 1, t + 1);
        }
        else if (k == 1)
        {
            HADD(r + 2, z, t + 4);
            HSUB(r + 2, r + 2, t + 5);
            HADD(r + 3, z + 1, t + 4);
            HADD(r + 3, r + 3, t + 5);
        }
        else
        {
            HADD(r + 4, z, t + 2);
            HADD(r + 5, z + 1, t + 3);
        }
    }
}

/* r = x / 2^384 mod p for x in [-HAND_BIAS, HAND_BIAS] p^2 */
static void
_hand_r(hand_ctx * H, slp_words_struct * r, const slp_words_struct * x)
{
    slp_words_struct c;
    ulong t[2 * FP + 1];
    slong n = _hand_mulp(t, HAND_BIAS, 1), k;

    _slp_words_const(&c, H->o, t, n);
    _slp_words_add(r, H->o, x, &c, 2 * FP);
    _hand_set(H, r, r->limb, 2 * FP, 0, 2 * HAND_BIAS);
    /* (p / 2^384 is below 0.102: now below 6.4 p) */
    _slp_words_redc(r, H->o, r, _bls381_p, FP, FP);
    for (k = 4; k > 0; k /= 2)
    {
        n = _hand_mulp(t, k, 0);
        _slp_words_correct(r, H->o, r, t, n, FP);
    }
}

static void
_build_hand_fp12(slp_t p, gr_ctx_t limb)
{
    slp_arena_struct ar;
    hand_ctx H[1];
    slp_words_struct a[12], b[12], r[12], t0[6], t1[6], x[6], y[6];
    slp_val v[24 * FP], i0;
    slp_arr arr[3];
    slong k, i, f;

    _slp_arena_init(&ar);
    mpn_sqr(_hand_p2, _bls381_p, FP);
    slp_init(p, limb);

    for (f = 0; f < 3; f++)
    {
        static const slong nr_in[3] = { 4 * FP, 2 * FP, 12 * FP }, nr_out[3] = { 4 * FP, FP, 12 * FP };
        slp_ptr g;

        slp_func * func = (f == 0) ? &H->M : (f == 1) ? &H->R : &H->W;

        *func = slp_func_new(p);
        g = slp_func_body(p, *func);
        slp_fit_length(g, 0, nr_in[f], 0);
        for (k = 0; k < nr_in[f]; k++)
            v[k] = slp_scalar(g, SLP_MAIN);
        _slp_words_init(H->o, g, &ar);
        if (f == 1)
        {
            _hand_set(H, a, v, 2 * FP, HAND_BIAS, HAND_BIAS);
            _hand_r(H, r, a);
            _hand_limbs(v, r, 1, FP);
        }
        else
        {
            for (k = 0; k < nr_in[f] / FP; k++)
                _hand_set(H, a + k, v + k * FP, FP, 0, 1);
            if (f == 0)
                _hand_m(H, r, a, a + 2);
            else
                _hand_w(H, r, a, a + 6);
            _hand_limbs(v, r, nr_out[f] / (2 * FP), 2 * FP);
        }
        slp_fit_length(g, 1, 0, nr_out[f]);
        slp_return_n(g, v, nr_out[f]);
    }

    slp_fit_length(p, 24 * FP, 24 * FP + 20, 0);
    i0 = _mm_arrays(p, arr, (slong []) { 12 * FP, 12 * FP, 12 * FP });
    _slp_words_init(H->o, p, &ar);
    for (k = 0; k < 24; k++)
    {
        for (i = 0; i < FP; i++)
            v[i] = slp_load(p, arr[1 + k / 12], i0, (int32_t) (FP * (k % 12) + i));
        _hand_set(H, (k < 12) ? a + k : b + (k - 12), v, FP, 0, 1);
    }

    _hand_call(H, H->W, t0, a, b, 6, _hand_w_neg, _hand_w_pos);
    _hand_call(H, H->W, t1, a + 6, b + 6, 6, _hand_w_neg, _hand_w_pos);
    for (k = 0; k < 6; k++)
    {
        _hand_addp(H, x + k, a + k, a + 6 + k);
        _hand_addp(H, y + k, b + k, b + 6 + k);
    }
    _hand_call(H, H->W, r + 6, x, y, 6, _hand_w_neg, _hand_w_pos);
    for (k = 0; k < 6; k++)
    {
        HSUB(r + 6 + k, r + 6 + k, t0 + k);
        HSUB(r + 6 + k, r + 6 + k, t1 + k);
    }
    HADD(r, t0, t1 + 4);
    HSUB(r, r, t1 + 5);
    HADD(r + 1, t0 + 1, t1 + 4);
    HADD(r + 1, r + 1, t1 + 5);
    for (k = 2; k < 6; k++)
        HADD(r + k, t0 + k, t1 + k - 2);

    for (k = 0; k < 12; k++)
    {
        slp_fit_length(p, 1 + FP, FP, 2 * FP + 1 + 4 * FP);
        slp_call(p, v, H->R, r[k].limb);
        for (i = 0; i < FP; i++)
            slp_store(p, arr[0], i0, (int32_t) (FP * k + i), v[i]);
    }
    _slp_arena_clear(&ar);
}

#undef HADD
#undef HSUB

/* References ***/

/* for FLINT's functions: the ring, its limbs, and the elements of the kernel */
static gr_ctx_struct * _mm_ctx;
static slong _mm_k, _mm_n;

static void _mmf_mul(nn_ptr r, nn_srcptr a, nn_srcptr b) { mpn_mod_mul(r, a, b, _mm_ctx); }
static void _mmf_sqr(nn_ptr r, nn_srcptr a) { mpn_mod_sqr(r, a, _mm_ctx); }
static void _mmf_inv(nn_ptr r, nn_srcptr a) { GR_MUST_SUCCEED(mpn_mod_inv(r, a, _mm_ctx)); }
static void _mmf_dot(nn_ptr r, nn_srcptr a, nn_srcptr b) { _mpn_mod_vec_dot(r, NULL, 0, a, b, _mm_n, _mm_ctx); }

static void
_mmf_vmul(nn_ptr r, nn_srcptr a, nn_srcptr b)
{
    slong i;

    for (i = 0; i < _mm_n; i++)
        mpn_mod_mul(r + i * _mm_k, a + i * _mm_k, b + i * _mm_k, _mm_ctx);
}

static void
_mmf_vpow(nn_ptr r, nn_srcptr a)
{
    slong i;

    for (i = 0; i < _mm_n; i++)
        GR_MUST_SUCCEED(mpn_mod_pow_ui(r + i * _mm_k, a + i * _mm_k, 65537, _mm_ctx));
}

/* The tower and the doubling by FLINT's functions of one residue, each sum reduced, as one writes
 * them in C: of k limbs, or nmod's for k = 1. */

FLINT_FORCE_INLINE void
_el_mul(nn_ptr r, nn_srcptr a, nn_srcptr b, slong k)
{
    if (k == 1) r[0] = nmod_mul(a[0], b[0], NMOD_CTX(_mm_ctx));
    else mpn_mod_mul(r, a, b, _mm_ctx);
}

FLINT_FORCE_INLINE void
_el_add(nn_ptr r, nn_srcptr a, nn_srcptr b, slong n, slong k)
{
    slong i;

    for (i = 0; i < n; i++)
        if (k == 1) r[i] = nmod_add(a[i], b[i], NMOD_CTX(_mm_ctx));
        else mpn_mod_add(r + i * k, a + i * k, b + i * k, _mm_ctx);
}

FLINT_FORCE_INLINE void
_el_sub(nn_ptr r, nn_srcptr a, nn_srcptr b, slong n, slong k)
{
    slong i;

    for (i = 0; i < n; i++)
        if (k == 1) r[i] = nmod_sub(a[i], b[i], NMOD_CTX(_mm_ctx));
        else mpn_mod_sub(r + i * k, a + i * k, b + i * k, _mm_ctx);
}

FLINT_FORCE_INLINE void
_el_fp2(nn_ptr r, nn_srcptr a, nn_srcptr b, slong k)
{
    ulong t0[FP], t1[FP], x[FP], y[FP];

    _el_mul(t0, a, b, k);
    _el_mul(t1, a + k, b + k, k);
    _el_add(x, a, a + k, 1, k);
    _el_add(y, b, b + k, 1, k);
    _el_mul(r + k, x, y, k);
    _el_sub(r, t0, t1, 1, k);
    _el_sub(r + k, r + k, t0, 1, k);
    _el_sub(r + k, r + k, t1, 1, k);
}

FLINT_FORCE_INLINE void
_el_xi(nn_ptr r, nn_srcptr a, slong k)
{
    ulong t[FP];

    _el_sub(t, a, a + k, 1, k);
    _el_add(r + k, a, a + k, 1, k);
    flint_mpn_copyi(r, t, k);
}

FLINT_FORCE_INLINE void
_el_fp6(nn_ptr r, nn_srcptr a, nn_srcptr b, slong k)
{
    static const int ii[3] = { 2, 0, 0 }, jj[3] = { 4, 2, 4 };
    ulong t[6 * FP], x[2 * FP], y[2 * FP], z[3][2 * FP];
    slong i;

    for (i = 0; i < 6; i += 2)
        _el_fp2(t + i * k, a + i * k, b + i * k, k);
    for (i = 0; i < 3; i++)
    {
        _el_add(x, a + ii[i] * k, a + jj[i] * k, 2, k);
        _el_add(y, b + ii[i] * k, b + jj[i] * k, 2, k);
        _el_fp2(z[i], x, y, k);
        _el_sub(z[i], z[i], t + ii[i] * k, 2, k);
        _el_sub(z[i], z[i], t + jj[i] * k, 2, k);
    }
    _el_xi(z[0], z[0], k);
    _el_add(r, t, z[0], 2, k);
    _el_xi(x, t + 4 * k, k);
    _el_add(r + 2 * k, z[1], x, 2, k);
    _el_add(r + 4 * k, z[2], t + 2 * k, 2, k);
}

FLINT_FORCE_INLINE void
_el_fp12(nn_ptr r, nn_srcptr a, nn_srcptr b, slong k)
{
    ulong t0[6 * FP], t1[6 * FP], x[6 * FP], y[6 * FP], z[6 * FP];

    _el_fp6(t0, a, b, k);
    _el_fp6(t1, a + 6 * k, b + 6 * k, k);
    _el_add(x, a, a + 6 * k, 6, k);
    _el_add(y, b, b + 6 * k, 6, k);
    _el_fp6(z, x, y, k);
    _el_sub(z, z, t0, 6, k);
    _el_sub(r + 6 * k, z, t1, 6, k);
    _el_xi(x, t1 + 4 * k, k);
    flint_mpn_copyi(x + 2 * k, t1, 4 * k);
    _el_add(r, t0, x, 6, k);
}

static void _mmf_fp2(nn_ptr r, nn_srcptr a, nn_srcptr b) { _el_fp2(r, a, b, FP); }
static void _mmf_fp12(nn_ptr r, nn_srcptr a, nn_srcptr b) { _el_fp12(r, a, b, FP); }
static void _mmf_fp12_1(nn_ptr r, nn_srcptr a, nn_srcptr b) { _el_fp12(r, a, b, 1); }

static void
_mmf_dbl(nn_ptr r, nn_srcptr a)
{
    ulong A[FP], B[FP], C[FP], D[FP], E[FP], X3[FP], Z3[FP], t[FP];
    nn_srcptr x = a, y = a + FP, z = a + 2 * FP;
    slong i;

    _el_mul(A, x, x, FP);
    _el_mul(B, y, y, FP);
    _el_mul(C, B, B, FP);
    _el_add(t, x, B, 1, FP);
    _el_mul(D, t, t, FP);
    _el_sub(D, D, A, 1, FP);
    _el_sub(D, D, C, 1, FP);
    _el_add(D, D, D, 1, FP);
    _el_add(E, A, A, 1, FP);
    _el_add(E, E, A, 1, FP);
    _el_mul(X3, E, E, FP);
    _el_sub(X3, X3, D, 1, FP);
    _el_sub(X3, X3, D, 1, FP);
    _el_add(t, z, z, 1, FP);
    _el_mul(Z3, t, y, FP);
    for (i = 0; i < 3; i++)
        _el_add(C, C, C, 1, FP);
    _el_sub(t, D, X3, 1, FP);
    _el_mul(r + FP, E, t, FP);
    _el_sub(r + FP, r + FP, C, 1, FP);
    flint_mpn_copyi(r, X3, FP);
    flint_mpn_copyi(r + 2 * FP, Z3, FP);
}

#define MMF_REF(name) static void * _ref_mmf_##name(void) { return (void *) _mmf_##name; }
MMF_REF(mul) MMF_REF(sqr) MMF_REF(inv) MMF_REF(dot) MMF_REF(vmul) MMF_REF(vpow)
MMF_REF(fp2) MMF_REF(fp12) MMF_REF(fp12_1) MMF_REF(dbl)
#undef MMF_REF

/* blst's, for k = 4 those modulo r, for 6 modulo p */
static void (* _blst_mul)(ulong *, const ulong *, const ulong *);
static void (* _blst_sqr)(ulong *, const ulong *);

static void
_blst_vmul(nn_ptr r, nn_srcptr a, nn_srcptr b)
{
    slong i;

    for (i = 0; i < _mm_n; i++)
        _blst_mul(r + i * _mm_k, a + i * _mm_k, b + i * _mm_k);
}

static void
_blst_vpow(nn_ptr r, nn_srcptr a)
{
    slong i, j;

    for (i = 0; i < _mm_n; i++)
    {
        ulong x[FP];

        _blst_sqr(x, a + i * _mm_k);
        for (j = 1; j < 16; j++)
            _blst_sqr(x, x);
        _blst_mul(r + i * _mm_k, x, a + i * _mm_k);
    }
}

/* The function of the field of k limbs, or NULL. */
static void *
_blst_field(slong k, const char * fr, const char * fp)
{
    return (k == 4) ? _blst(fr) : (k == FP) ? _blst(fp) : NULL;
}

static void * _ref_blstk_mul(slong k) { return _blst_field(k, "blst_fr_mul", "blst_fp_mul"); }
static void * _ref_blstk_sqr(slong k) { return _blst_field(k, "blst_fr_sqr", "blst_fp_sqr"); }
static void * _ref_blstk_inv(slong k) { return _blst_field(k, "blst_fr_inverse", "blst_fp_inverse"); }

static void *
_ref_blstk_loop(slong k, void * f)
{
    _blst_mul = (void (*)(ulong *, const ulong *, const ulong *)) _ref_blstk_mul(k);
    _blst_sqr = (void (*)(ulong *, const ulong *)) _ref_blstk_sqr(k);
    return (_blst_mul != NULL && _blst_sqr != NULL) ? f : NULL;
}

static void * _ref_blstk_vmul(slong k) { return _ref_blstk_loop(k, (void *) _blst_vmul); }
static void * _ref_blstk_vpow(slong k) { return _ref_blstk_loop(k, (void *) _blst_vpow); }

/* the elements of the loops */
#define MM_N 32
#define MM_MUL(k, mod) { "mm_mul", _build_mm_mul, k, mod, 0, { 1, 1, 1 }, \
        _ref_mmf_mul, "mpn_mod_mul", _ref_blstk_mul, "blst" }
#define MM_SQR(k, mod) { "mm_sqr", _build_mm_sqr, k, mod, 0, { 1, 1, 0 }, \
        _ref_mmf_sqr, "mpn_mod_sqr", _ref_blstk_sqr, "blst" }
#define MM_VMUL(k, mod) { "mm_vmul", _build_mm_vmul, k, mod, MM_N, { MM_N, MM_N, MM_N }, \
        _ref_mmf_vmul, "mpn_mod_mul", _ref_blstk_vmul, "blst, one by one" }
#define MM_VPOW(k, mod) { "mm_vpow", _build_mm_vpow, k, mod, MM_N, { MM_N, MM_N, 0 }, \
        _ref_mmf_vpow, "mpn_mod_pow_ui", _ref_blstk_vpow, "blst, one by one" }
#define MM_DOT(k, mod) { "mm_dot", _build_mm_dot, k, mod, MM_N, { 1, MM_N, MM_N }, \
        _ref_mmf_dot, "_mpn_mod_vec_dot" }
#define MM_INV(k, mod) { "mm_inv", _build_mm_inv, k, mod, 0, { 1, 1, 0 }, \
        _ref_mmf_inv, "mpn_mod_inv (gcd)", _ref_blstk_inv, "blst (gcd)" }
static const mm_kernel mm_kernels[] = {
    MM_MUL(2, _mm_p127), MM_MUL(4, _bls381_r), MM_MUL(6, _bls381_p),
    MM_SQR(2, _mm_p127), MM_SQR(4, _bls381_r), MM_SQR(6, _bls381_p),
    MM_VMUL(2, _mm_p127), MM_VMUL(4, _bls381_r), MM_VMUL(6, _bls381_p),
    MM_VPOW(2, _mm_p127), MM_VPOW(4, _bls381_r), MM_VPOW(6, _bls381_p),
    MM_DOT(2, _mm_p127), MM_DOT(4, _bls381_r), MM_DOT(6, _bls381_p),
    MM_INV(2, _mm_p127), MM_INV(4, _bls381_r), MM_INV(6, _bls381_p),
    { "mm_fp2", _build_mm_fp2, 6, _bls381_p, 0, { 2, 2, 2 },
        _ref_mmf_fp2, "by mpn_mod_mul", _ref_blst_fp2, "blst" },
    { "mm_dbl", _build_mm_dbl, 6, _bls381_p, 0, { 3, 3, 0 },
        _ref_mmf_dbl, "by mpn_mod_mul", _ref_blst_dbl, "blst" },
    { "mm_fp12", _build_mm_fp12, 1, _nm63, 0, { 12, 12, 12 }, _ref_mmf_fp12_1, "by nmod_mul" },
    { "mm_fp12", _build_mm_fp12, 6, _bls381_p, 0, { 12, 12, 12 },
        _ref_mmf_fp12, "by mpn_mod_mul", _ref_blst_fp12, "blst", _build_hand_fp12 },
};
#undef MM_MUL
#undef MM_SQR
#undef MM_VMUL
#undef MM_VPOW
#undef MM_DOT
#undef MM_INV

#define NR_MM_KERNELS ((slong) (sizeof(mm_kernels) / sizeof(mm_kernels[0])))

/* The least cycles that o takes on the host by the algorithms named here, for residues of k limbs, if calls
 * overlap (thr) and if each waits for the one before (lat), or 0 where the machine is not known:
 *
 *   - a product has k^2 products of limbs, a square k (k + 1) / 2, and Montgomery's reduction
 *     k^2 and k low ones;
 *   - adding the 2 k^2 words of a product into 2 k takes 2 k^2 - 2 k additions, for a square k^2 + k - 2
 *     with the doubling, and for a reduction 2 k^2, and k more and k selects for its correction;
 *   - all of these take their turn at the multipliers, at the units for carries, and to be issued;
 *   - a product that is reduced is three multiplications one after the other (its own, that for the quotient, and that
 *     by n), a carry through k limbs, and a select.
 *
 * Loads, stores, moves and corrections of sums are not counted, nor what lat has besides: a word of the
 * result going through memory to the next call.  Other algorithms may take less, as a gcd does for an
 * inverse.  (Barrett's reduction takes about as many
 * products.) */
static void
_mm_bounds(double * thr, double * lat, const mm_ops * o, slong k, const slp_target_struct * t)
{
    double full = o->mul * k * k + o->sqr * (k * (k + 1) / 2) + o->red * k * k, low = o->red * k, sel = o->red * k;
    double add = o->mul * (2 * k * k - 2 * k) + o->sqr * (k * k + k - 2) + o->red * (2 * k * k + k) + o->add;
    double three;

    *thr = *lat = 0;
    if (t->arch == SLP_ARCH_ARM64)
    {
#if defined(__APPLE__)
        /* M4: 3 multiplications, 4 additions with flags and 6 instructions a cycle */
        *thr = FLINT_MAX((2 * full + low) / 3, add / 4);
        *thr = FLINT_MAX(*thr, (2 * full + low + add + sel) / 6);
        three = 9;
#else
        return;
#endif
    }
    else if (t->model == SLP_MODEL_GOLDEN_COVE || t->model == SLP_MODEL_ZEN4)
    {
        /* one multiplication and 6 instructions a cycle, and on Golden Cove 2 additions with carry */
        *thr = FLINT_MAX(full + low, (full + low + add + sel) / 6);
        if (t->model == SLP_MODEL_GOLDEN_COVE)
            *thr = FLINT_MAX(*thr, add / 2);
        three = 10;
    }
    else
        return;
    *lat = FLINT_MAX(*thr, o->seq * (three + k + 1));
}

/* A version of a kernel. */
typedef struct
{
    char label[40];
    bench_fn fn;
    int form;
    slong nr_func;          /* functions called, or -1 if not known */
    slong size;             /* bytes of code, or 0 */
    double comp;            /* the time to compile, in ms, or -1 */
    slp_code_t code;
    void * lib;
}
mm_version;

static void
_mm_args_init(bench_args * A, const mm_kernel * K, int form, flint_rand_t state)
{
    slong j, i;

    memset(A, 0, sizeof(*A));
    A->n = K->k;
    for (j = 0; j < 3 && K->len[j] != 0; j++)
    {
        slp_layout_t l;
        ulong * x;

        A->nr = j + 1;
        A->spec[j].kind = (j == 0) ? ARG_OUT : ARG_FIELD;
        A->len[j] = K->len[j] * K->k;
        A->bytes[j] = A->len[j] * sizeof(uint64_t);
        A->arr[j] = flint_calloc(A->len[j], sizeof(uint64_t));
        A->init[j] = flint_calloc(A->len[j], sizeof(uint64_t));
        A->word[j] = (uint64_t) (uintptr_t) A->arr[j];
        A->ptr[j] = A->arr[j];
        if (j == 0)
            continue;

        /* (not 0, and below the modulus by the top limb) */
        x = flint_malloc(A->bytes[j]);
        for (i = 0; i < A->len[j]; i++)
            x[i] = (i % K->k == K->k - 1) ? 1 + n_randint(state, K->mod[K->k - 1] - 1) : n_randtest(state);
        if (slp_layout_native(l, SLP_MAIN, _mm_ctx, 1) != SLP_SUCCESS)
            flint_abort();
        l->form = form;
        slp_pack(A->init[j], l, x, K->len[j], K->len[j], 1, _mm_ctx);
        flint_free(x);
    }
}

/* Compiles p by the JIT into V: what slp_compile does with calls. */
static void
_mm_jit(mm_version * V, const char * label, const mm_kernel * K, slp_compiler_t comp, const slp_t p,
        slp_opts_struct * opts, slp_calls_t calls)
{
    double t0;
    slong r;

    snprintf(V->label, sizeof(V->label), "%s", label);
    opts->calls = calls;
    for (r = 0, t0 = _now(); r == 0 || (r < 100 && _now() - t0 < 5e7); r++)
        if (slp_compile(V->code, comp, p, opts) != SLP_SUCCESS)
        {
            flint_printf("%s: not compiled\n", K->name);
            flint_abort();
        }
    V->comp = (_now() - t0) / (double) r / 1e6;
    V->nr_func = comp->nr_func;
    V->size = comp->code.len;
    V->fn.f = V->code->entry;
}

/* Writes p, over Z/nZ, as C to src: lowered to limbs, in Montgomery's form if redc. */
static void
_mm_emit(const char * src, const slp_t p, int redc)
{
    slp_arena_struct ar;
    gr_ctx_t limb;
    slp_t q;
    FILE * out = fopen(src, "w");
    int status, flags = redc ? SLP_MPN_REDC : 0;

    if (p->funcs != NULL && p->funcs->nr != 0)
        flags |= SLP_MPN_CALLS;
    if (out == NULL)
        flint_abort();
    gr_ctx_init_limb(limb);
    _slp_arena_init(&ar);
    slp_init(q, limb);
    status = _slp_ctx_mpn_mod(p->ctx) ? _slp_lower_mpn_mod(q, p, flags, &ar) : _slp_lower_nmod(q, p, 0, &ar);
    fprintf(out, "#define SLP_C_RESTRICT restrict\n");
    slp_emit_c_prelude(out);
    if (status != SLP_SUCCESS || slp_emit_c(out, q, "kernel") != 0)
        flint_abort();
    fclose(out);
    slp_clear(q);
    _slp_arena_clear(&ar);
    gr_ctx_clear(limb);
}

#define MM_VERSIONS (7 + MAX_CC)

static void
_bench_mm(const char * dir, const mm_kernel * K, const compiler * cc, int nr_cc, slp_compiler_t comp)
{
    gr_ctx_t ctx, limb;
    slp_t p, h;
    slp_opts_struct opts[1];
    slp_target_struct target;
    slp_plan_t plan;
    bench_args A[2], * As[MM_VERSIONS];
    bench_result want[2];
    bench_fn fn[MM_VERSIONS];
    mm_version V[MM_VERSIONS];
    mm_ops ops;
    double t[MM_VERSIONS], lat[MM_VERSIONS], thr, least, scale = (K->n != 0) ? (double) K->n : 1;
    int forms = (K->k > 1) ? 2 : 1, form, best, redc = 0, j, nr_args = (K->len[2] != 0) ? 3 : 2;
    slong nr = 0, k, bits = K->k * FLINT_BITS - flint_clz(K->mod[K->k - 1]);
    uint64_t ret[2] = { 0, 0 };
    char src[512];

    gr_ctx_init_limb(limb);
    if (K->k > 1)
        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, K->mod, K->k));
    else
        gr_ctx_init_nmod(ctx, K->mod[0]);
    _mm_ctx = ctx;
    _mm_k = K->k;
    _mm_n = K->n;
    for (k = 0; k < MM_VERSIONS; k++)
    {
        memset(V + k, 0, sizeof(V[k]));
        slp_code_init(V[k].code);
        V[k].nr_func = -1;
        V[k].comp = -1;
        V[k].fn.k = nr_args;
    }

    K->build(p, ctx, K->n, &ops);
    _bench_target(&target, comp);
    memset(opts, 0, sizeof(opts));
    opts->target = &target;

    /* the data, and what is to come of it, in each form */
    for (form = 0; form < forms; form++)
    {
        flint_rand_t state;

        /* (the same residues in each) */
        flint_rand_init(state);
        _mm_args_init(A + form, K, form, state);
        flint_rand_clear(state);
        _args_reset(A + form);
        if (form == SLP_FORM_PLAIN)
        {
            if (slp_run(ret, p, A->ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_abort();
        }
        else
        {
            slp_layout_t l;

            if (slp_layout_native(l, SLP_MAIN, ctx, 1) != SLP_SUCCESS)
                flint_abort();
            l->form = form;
            slp_pack(A[form].arr[0], l, want[0].w, K->len[0], K->len[0], 1, ctx);
        }
        _result(want + form, A + form, ret, 0);
    }
    /* the form that slp_plan chooses */
    slp_plan_init(plan, p, 0);
    if (slp_plan(plan, comp, p, opts) != SLP_SUCCESS)
        flint_abort();
    best = plan->args[1].form;
    slp_plan_clear(plan);

    for (form = 0; form < forms; form++)
    {
        char label[40];

        for (k = 0; k < p->nr_args; k++)
            p->args[k].form = form;
        snprintf(label, sizeof(label), "jit%s%s", (forms == 1) ? "" : (form == 0) ? ", plain" : ", Montgomery",
                (forms == 2 && form == best) ? " *" : "");
        V[nr].form = form;
        _mm_jit(V + nr++, label, K, comp, p, opts, SLP_CALLS_DEFAULT);
        if (form == best)
            redc = (form == SLP_FORM_MONTGOMERY) || (K->k > 1 && comp->redc);
    }
    for (k = 0; k < p->nr_args; k++)
        p->args[k].form = best;
    if (p->funcs != NULL && p->funcs->nr != 0)
    {
        V[nr].form = V[nr + 1].form = best;
        _mm_jit(V + nr++, "jit, none called", K, comp, p, opts, SLP_CALLS_NEVER);
        _mm_jit(V + nr++, "jit, all called", K, comp, p, opts, SLP_CALLS_ALWAYS);
    }
    if (K->hand != NULL)
    {
        K->hand(h, limb);
        V[nr].form = SLP_FORM_MONTGOMERY;
        _mm_jit(V + nr++, "by hand on limbs, jit", K, comp, h, opts, SLP_CALLS_DEFAULT);
        slp_clear(h);
    }

    /* the C compilers */
    snprintf(src, sizeof(src), "%s/%s_%ld.c", dir, K->name, (long) K->k);
    _mm_emit(src, p, redc);
    for (j = 0; j < nr_cc; j++)
    {
        char so[1024];

        snprintf(so, sizeof(so), "%s/%s_%ld_%.31s.so", dir, K->name, (long) K->k, cc[j].label);
        if ((V[nr].comp = _cc(cc + j, src, so, 0)) < 0)
            continue;
        if ((V[nr].lib = dlopen(so, RTLD_NOW | RTLD_LOCAL)) == NULL
                || (V[nr].fn.f = dlsym(V[nr].lib, "kernel")) == NULL)
        {
            flint_printf("%s: %s\n", K->name, dlerror());
            flint_abort();
        }
        snprintf(V[nr].label, sizeof(V[nr].label), "%.31s", cc[j].label);
        V[nr++].form = best;
    }

    /* the references */
    if (K->ref != NULL)
    {
        snprintf(V[nr].label, sizeof(V[nr].label), "%s", K->ref_name);
        V[nr++].fn.f = K->ref();
    }
    if (K->blst != NULL && (V[nr].fn.f = K->blst(K->k)) != NULL)
    {
        snprintf(V[nr].label, sizeof(V[nr].label), "%s", K->blst_name);
        V[nr++].form = SLP_FORM_MONTGOMERY;
    }

    for (k = 0; k < nr; k++)
    {
        bench_result got;

        As[k] = A + V[k].form;
        fn[k] = V[k].fn;
        _args_reset(As[k]);
        _call(fn + k, As[k], ret);
        _result(&got, As[k], ret, 0);
        if (!_result_equal(&got, want + V[k].form))
        {
            flint_printf("%s, %wd limbs: %s disagrees\n", K->name, K->k, V[k].label);
            flint_abort();
        }
        flint_free(got.w);
    }

    _time_all(t, lat, fn, (int) nr, As);

    _mm_bounds(&thr, &least, &ops, K->k, &comp->host);
    flint_printf("%-8s %5wd  %-22s", K->name, bits, "bound");
    if (thr > 0)
    {
        flint_printf(" %9.1f %6s", thr / scale, "");
        if (K->n == 0)
            flint_printf(" %9.1f", least);
    }
    else
        flint_printf(" %9s", "-");
    flint_printf("\n");
    for (k = 0; k < nr; k++)
    {
        flint_printf("%-8s %5s  %-22s %9.1f", "", "", V[k].label, t[k] / scale);
        if (thr > 0)
            flint_printf(" %6.2f", t[k] / thr);
        else
            flint_printf(" %6s", "-");
        /* (of a loop over independent elements it says nothing more) */
        if (K->n == 0 && lat[k] >= 0)
        {
            flint_printf(" %9.1f", lat[k]);
            if (thr > 0)
                flint_printf(" %6.2f", lat[k] / least);
            else
                flint_printf(" %6s", "-");
        }
        else
            flint_printf(" %9s %6s", "", "");
        if (V[k].nr_func >= 0)
            flint_printf(" %5wd %7wd", V[k].nr_func, V[k].size);
        else
            flint_printf(" %5s %7s", "", "");
        if (V[k].comp >= 0)
            flint_printf(" %9.2f", V[k].comp);
        flint_printf("\n");
    }
    fflush(stdout);

    for (k = 0; k < MM_VERSIONS; k++)
    {
        slp_code_clear(V[k].code);
        if (V[k].lib != NULL)
            dlclose(V[k].lib);
    }
    for (form = 0; form < forms; form++)
    {
        _args_clear(A + form);
        flint_free(want[form].w);
    }
    slp_clear(p);
    /* (comp outlives ctx) */
    _slp_reset(&comp->work, comp->limb);
    _slp_reset(&comp->tmp, comp->limb);
    _slp_reset(&comp->zn, comp->limb);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
}

/* Those named in only, or all if nr_only is 0. */
static void
_bench_mms(const char * dir, int nr_only, char * const * only)
{
    compiler cc[MAX_CC];
    int nr_cc = _compilers(cc, MAX_CC), j;
    slp_compiler_t comp;
    slong k;

    slp_compiler_init(comp);
    _read_costs(comp);
    flint_printf("residues of several limbs, and functions: %s per call, or per element (mm_v*, mm_dot:\n"
            "%d of them), and by the bound for the multipliers, carries and issue width; lat: of calls waiting\n"
            "for each other; functions called, bytes of code, and ms to compile (C: the whole process).\n"
            "*: the form of the arrays that slp_plan chooses, which the C and the rows on calls have too\n\n",
            (_ghz_now(1000) > 0) ? "cycles" : "nanoseconds", MM_N);
    flint_printf("%-8s %5s  %-22s %9s %6s %9s %6s %5s %7s %9s\n", "kernel", "bits", "", "time", "/bound", "lat", "/bound",
            "funcs", "bytes", "ms");
    for (k = 0; k < NR_MM_KERNELS; k++)
    {
        for (j = 0; j < nr_only && strcmp(only[j], mm_kernels[k].name) != 0; j++)
            ;
        if (nr_only == 0 || j < nr_only)
            _bench_mm(dir, mm_kernels + k, cc, nr_cc, comp);
    }
    slp_compiler_clear(comp);
}

/* Checking the C emitter ****************************************************/

typedef void (* boxed_fn)(uint64_t *, void * const *);

/* Whether the returns ra and rb of p agree: floats as their bits, but any
 * NaN as any other (as in t-compile). */
static int
_ret_same(const slp_struct * p, const uint64_t * ra, const uint64_t * rb)
{
    int flt = _slp_ctx_float(p->ctx);
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_RETURN)
        {
            for (k = 0; k < 2; k++)
            {
                slp_val v = p->ins[ix].in[k];

                if (v != SLP_NONE && p->vals[v].type == SLP_MAIN && flt != 0
                        ? !_slp_float_same_n(ra[k], rb[k], flt) : ra[k] != rb[k])
                    return 0;
            }
            return 1;
        }
    return ra[0] == rb[0] && ra[1] == rb[1];
}

#define CHECK_BATCH 25

static void
_check(const char * dir, slong nr, flint_rand_t state)
{
    compiler cc[MAX_CC];
    int nr_cc = _compilers(cc, MAX_CC);
    gr_ctx_t ctxs[6];
    slong preset, done, nr_checked = 0, nr_skipped = 0, nr_refused = 0, ri;

    if (nr_cc == 0)
        flint_abort();
    gr_ctx_init_limb(ctxs[0]);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctxs[1], 1, 0));
    gr_ctx_init_ffloat(ctxs[2]);
    gr_ctx_init_uint(ctxs[3], 8);
    gr_ctx_init_uint(ctxs[4], 16);
    gr_ctx_init_uint(ctxs[5], 32);

    /* over limbs, doubles, floats and limbs of 8, 16 and 32 bits */
    for (ri = 0; ri < 6; ri++)
    for (preset = 0; preset <= SLP_RAND_MIXED; preset++)
    {
        gr_ctx_struct * ctx = ctxs[ri];

        for (done = 0; done < nr; done += CHECK_BATCH)
        {
            slp_t p[CHECK_BATCH];
            slp_randtest_spec_t spec[CHECK_BATCH];
            int ok[CHECK_BATCH];
            slong b, nb = FLINT_MIN(CHECK_BATCH, nr - done);
            char src[512], so[512], name[32];
            FILE * out;
            void * lib;

            snprintf(src, sizeof(src), "%s/check.c", dir);
            snprintf(so, sizeof(so), "%s/check_%ld_%ld_%ld.so", dir, (long) ri, (long) preset, (long) done);
            out = fopen(src, "w");
            slp_emit_c_prelude(out);

            for (b = 0; b < nb; b++)
            {
                slp_randtest_opts_struct o;

                slp_randtest_opts_init(&o, ctx, (int) preset);
                o.nr_ins = 10 + n_randint(state, 300);
                o.nr_ret = (int) n_randint(state, 3);
                o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
                slp_init(p[b], ctx);
                slp_randtest_spec_init(spec[b]);
                slp_randtest(p[b], spec[b], state, &o);
                snprintf(name, sizeof(name), "f%ld", (long) b);
                ok[b] = (slp_emit_c(out, p[b], name) == 0);
            }
            fclose(out);

            if (_cc(cc, src, so, 0) < 0)
            {
                flint_printf("check: %s did not compile %s\n", cc[0].label, src);
                flint_abort();
            }
            /* (the system may refuse to load a library: macOS's malware
               scanner has taken code of random programs for malware) */
            if ((lib = dlopen(so, RTLD_NOW | RTLD_LOCAL)) == NULL)
            {
                flint_printf("check: %s not loaded (%s): %wd random programs not checked\n",
                        so, dlerror(), nb);
                nr_refused += nb;
                for (b = 0; b < nb; b++)
                {
                    slp_clear(p[b]);
                    slp_randtest_spec_clear(spec[b]);
                }
                continue;
            }

            for (b = 0; b < nb; b++)
            {
                slp_randtest_args_t x, y;
                boxed_fn g;
                slong t;

                if (!ok[b])
                {
                    nr_skipped++;
                    continue;
                }
                snprintf(name, sizeof(name), "f%ld_boxed", (long) b);
                g = (boxed_fn) dlsym(lib, name);

                slp_randtest_args_init(x, p[b]);
                slp_randtest_args_init(y, p[b]);
                for (t = 0; t < 4; t++)
                {
                    uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

                    slp_randtest_args_rand(x, p[b], spec[b], state);
                    slp_randtest_args_set(y, x);
                    if (slp_run(ra, p[b], x->ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
                        continue;
                    g(rb, y->ptr);
                    if (!slp_randtest_args_equal(x, y) || !_ret_same(p[b], ra, rb))
                    {
                        slp_print(p[b]);
                        flint_printf("\ncheck: %s disagrees with slp_run (ring %wd, preset %wd, program %wd, in %s)\n"
                                "returned %wx %wx, expected %wx %wx\n",
                                name, ri, preset, b, src, rb[0], rb[1], ra[0], ra[1]);
                        flint_abort();
                    }
                }
                nr_checked++;
                slp_randtest_args_clear(x);
                slp_randtest_args_clear(y);
            }

            dlclose(lib);
            for (b = 0; b < nb; b++)
            {
                slp_clear(p[b]);
                slp_randtest_spec_clear(spec[b]);
            }
        }
    }

    flint_printf("check: %wd programs agree with slp_run (%wd not supported, %wd in libraries not loaded)\n",
            nr_checked, nr_skipped, nr_refused);
    for (ri = 0; ri < 6; ri++)
        gr_ctx_clear(ctxs[ri]);
}

int
main(int argc, char ** argv)
{
    char dir[512];
    const char * tmp = getenv("TMPDIR");
    flint_rand_t state;

    _nmod_tables_init();

#if defined(__APPLE__)
    /* (for the fast cores) */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    snprintf(dir, sizeof(dir), "%s/slp-bench-XXXXXX", (tmp != NULL) ? tmp : "/tmp");
    if (mkdtemp(dir) == NULL)
        flint_abort();
    flint_rand_init(state);

    if (argc > 1 && strcmp(argv[1], "check") == 0)
        _check(dir, (argc > 2) ? strtol(argv[2], NULL, 10) : 100, state);
    else if (argc == 2 && strcmp(argv[1], "batch") == 0)
        _bench_batches(dir, state, 0, 0, NULL);
    else if (argc == 2 && strcmp(argv[1], "mm") == 0)
        _bench_mms(dir, 0, NULL);
    else if (argc > 1 && strcmp(argv[1], "lanes") == 0)
        _bench_batches(dir, state, 1, argc - 2, argv + 2);
    else
    {
        int j, nr_batch = 0, nr_mm = 0;
        slong k;

        for (j = 1; j < argc; j++)
            for (k = 0; k < NR_BATCH_KERNELS; k++)
                nr_batch += (strcmp(argv[j], batch_kernels[k].name) == 0);
        for (j = 1; j < argc; j++)
        {
            for (k = 0; k < NR_MM_KERNELS && strcmp(argv[j], mm_kernels[k].name) != 0; k++)
                ;
            nr_mm += (k < NR_MM_KERNELS);
        }
        if (argc == 1 || nr_batch + nr_mm < argc - 1)
            _bench(dir, state, argc - 1, argv + 1);
        if (argc == 1)
            flint_printf("\n");
        if (argc == 1 || nr_mm > 0)
            _bench_mms(dir, argc - 1, argv + 1);
        if (argc == 1)
            flint_printf("\n");
        if (argc == 1 || nr_batch > 0)
            _bench_batches(dir, state, 0, argc - 1, argv + 1);
    }

    flint_printf("\n(the C files and libraries are in %s)\n", dir);
    flint_rand_clear(state);
    flint_cleanup_master();
    return 0;
}
