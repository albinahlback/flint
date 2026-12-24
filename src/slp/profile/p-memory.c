/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Loops over Z/nZ, n = 998244353, by the width of the elements in memory and
 * that of the limbs computed with, on arrays from those that fit in the first
 * cache to those of which almost nothing fits in any:
 *
 *     64/64   elements of 64 bits, on limbs of 64 (padded)
 *     32/64   elements of 32 bits, on limbs of 64
 *     32/32   elements of 32 bits, on limbs of 32, scalars
 *     vector  elements of 32 bits, on vectors of limbs of 32, by slp_batch
 *             (not for loops that carry a value)
 *
 * in cycles an element (see p-bench.c), and the gigabytes of elements read
 * and written a second.  All are first checked to give the same.
 *
 *     p-memory           n = 2^10, 2^14, 2^18, 2^22 and 2^26
 *     p-memory K...      n = 2^K */

#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
# define _POSIX_C_SOURCE 200809L
#endif

#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__APPLE__)
# include <pthread.h>
# include <sys/qos.h>
#endif
#include "ulong_extras.h"
#include "nmod.h"
#include "gr.h"
#include "slp.h"

#define MODULUS UWORD(998244353)
#define CONSTANT UWORD(616948940)

#define NR_FORMS 4
#define NR_ROUNDS 9

typedef enum { K_MUL, K_AXPY, K_DOT, K_EVAL, NR_KERNELS } kernel_t;

/* (streams: the elements read and written for one of the loop) */
static const struct { const char * name; int streams; } kernels[NR_KERNELS] = {
    { "mul", 3 }, { "axpy", 3 }, { "dot", 2 }, { "eval", 1 },
};
static const char * forms[NR_FORMS] = { "64/64", "32/64", "32/32", "vector" };

/* Any function of these is called with four words. */
typedef uint64_t (* fn_t)(uint64_t, uint64_t, uint64_t, uint64_t);

static double
_now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9 * (double) t.tv_sec + (double) t.tv_nsec;
}

/* Cycles per nanosecond, by dependent adds, or 0 if not known. */
static double
_ghz(void)
{
    double best = 0;

#if defined(__aarch64__) || defined(__x86_64__)
    int r;

    /* (the first rounds let the clock rise) */
    for (r = 0; r < 20; r++)
    {
        uint64_t x = 1, n = 5000000;
        double t0 = _now();

# if defined(__aarch64__)
        __asm__ volatile("1:\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n"
                "subs %1, %1, #1\n b.ne 1b\n" : "+r" (x), "+r" (n) : : "cc");
# else
        __asm__ volatile("1:\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n"
                "sub $1, %1\n jnz 1b\n" : "+r" (x), "+r" (n) : : "cc");
# endif
        best = FLINT_MAX(best, 2e7 / (_now() - t0));
    }
#endif
    return best;
}

static slp_val
_const(slp_t p, ulong c)
{
    uint32_t h = (uint32_t) c;

    return slp_const_main(p, (p->ctx->sizeof_elem == 4) ? (gr_srcptr) &h : (gr_srcptr) &c);
}

/* mul: rp, ap, bp, n -> rp = ap bp;  axpy: rp, ap, n -> rp += c ap;
 * dot: ap, bp, n -> the sum of ap bp;  eval: ap, n, x -> ap at x, by Horner.
 * With one, that of one element for a batch, without n. */
static void
_build(slp_t p, gr_ctx_t ctx, kernel_t k, int one)
{
    slp_arr rp = 0, ap, bp = 0;
    slp_val n, i, x = SLP_NONE, s;
    slp_loop l = { 0, 0 };
    int carry = (k == K_DOT || k == K_EVAL);

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    if (k == K_MUL) rp = slp_output(p, SLP_MAIN);
    if (k == K_AXPY) rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    if (k == K_MUL || k == K_DOT) bp = slp_input(p, SLP_MAIN);
    n = one ? slp_const_z64(p, 1) : slp_scalar(p, SLP_Z64);
    if (k == K_EVAL) x = slp_scalar(p, SLP_MAIN);
    if (!carry) slp_arr_len(p, rp, n);
    slp_arr_len(p, ap, n);
    if (k == K_MUL || k == K_DOT) slp_arr_len(p, bp, n);

    s = _const(p, 0);
    if (one)
        i = slp_const_z64(p, 0);
    else
    {
        l = slp_loop_begin(p, n, 1, 1, carry, &s);
        i = l.index;
    }

    if (k == K_MUL)
        slp_store(p, rp, i, 0, slp_mul(p, slp_load(p, ap, i, 0), slp_load(p, bp, i, 0)));
    else if (k == K_AXPY)
    {
        x = slp_load(p, ap, i, 0);
        slp_store(p, rp, i, 0, slp_fma(p, x, _const(p, CONSTANT), slp_load(p, rp, i, 0)));
    }
    else if (k == K_DOT)
    {
        x = slp_load(p, ap, i, 0);
        s = slp_fma(p, x, slp_load(p, bp, i, 0), slp_loop_carried(l, 0));
    }
    else
        s = slp_fma(p, slp_loop_carried(l, 0), x, slp_load(p, ap, slp_sub(p, n, i), -1));

    if (!one)
        slp_loop_end(p, l, &s, &s);
    if (carry)
        slp_return(p, s);
}

/* Compiles kernel k of form j into f; returns 0 if there is none. */
static int
_compile(slp_code_t f, slp_compiler_t c, kernel_t k, int j)
{
    gr_ctx_t ctx, limb;
    slp_t p, q;
    int status, one = (j == 3);

    if (one && (k == K_DOT || k == K_EVAL))
        return 0;

    if (j == 0) GR_MUST_SUCCEED(gr_ctx_init_nmod(ctx, MODULUS));
    else GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, MODULUS));
    gr_ctx_init_uint(limb, 32);
    _build(p, ctx, k, one);
    slp_init(q, limb);

    if (one)
    {
        slp_plan_t plan;

        slp_plan_init(plan, p, 1);
        status = slp_plan(plan, c, p, NULL);
        if (status == SLP_SUCCESS)
            status = slp_compile_plan(f, c, p, plan);
        slp_plan_clear(plan);
    }
    else if (j == 2)
    {
        /* (over limbs of 32 bits, whose width slp_compile keeps) */
        slp_arena_struct a;

        slp_compiler_optimize(c, p);
        _slp_arena_init(&a);
        status = _slp_lower_nmod(q, &c->work, &a);
        _slp_arena_clear(&a);
        if (status == SLP_SUCCESS)
            status = slp_compile(f, c, q, NULL);
    }
    else
        status = slp_compile(f, c, p, NULL);

    if (status != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "p-memory: %s, %s not compiled\n", kernels[k].name, forms[j]);

    /* (c outlives the rings) */
    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    _slp_reset(&c->alt, c->limb);
    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
    return 1;
}

static uint64_t
_call(const slp_code_t f, kernel_t k, void * const * x, slong n)
{
    uint64_t r = (uint64_t) (uintptr_t) x[0], a = (uint64_t) (uintptr_t) x[1], b = (uint64_t) (uintptr_t) x[2];
    fn_t g = (fn_t) f->entry;

    switch (k)
    {
        case K_MUL: return g(r, a, b, (uint64_t) n);
        case K_AXPY: return g(r, a, (uint64_t) n, 0);
        case K_DOT: return g(a, b, (uint64_t) n, 0);
        default: return g(a, (uint64_t) n, CONSTANT, 0);
    }
}

int
main(int argc, char ** argv)
{
    static const int def[] = { 10, 14, 18, 22, 26 };
    int nr = (argc > 1) ? argc - 1 : 5, i, j, k, m, top = 0, r;
    slp_code_t f[NR_KERNELS][NR_FORMS];
    int have[NR_KERNELS][NR_FORMS];
    void * base[2][3], * x[2][3];
    slp_compiler_t c;
    flint_rand_t state;
    double ghz;
    slong t, len;

#if FLINT_BITS != 64
    flint_printf("p-memory: for 64 bits only\n");
    return 0;
#endif
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    for (i = 0; i < nr; i++)
    {
        int e = (argc > 1) ? atoi(argv[i + 1]) : def[i];

        if (e < 1 || e > 30)
            flint_throw(FLINT_ERROR, "p-memory: K from 1 to 30\n");
        top = FLINT_MAX(top, e);
    }
    len = WORD(1) << top;

    /* arrays 0 to 2 (r, a, b) of elements of 64 bits, and of 32.  (At
       different offsets in their pages: x86 mistakes a load for one of what
       was stored at the same offset in another.) */
    flint_rand_init(state);
    for (m = 0; m < 2; m++)
        for (i = 0; i < 3; i++)
        {
            size_t size = (size_t) len * (m ? 4 : 8) + 3 * 1088 + 4096;

            base[m][i] = flint_aligned_alloc(4096, (size + 4095) / 4096 * 4096);
            x[m][i] = (char *) base[m][i] + 1088 * i;
        }
    for (i = 0; i < 3; i++)
        for (t = 0; t < len; t++)
        {
            ulong v = n_randlimb(state) % MODULUS;

            ((uint64_t *) x[0][i])[t] = v;
            ((uint32_t *) x[1][i])[t] = (uint32_t) v;
        }

    slp_compiler_init(c);
    for (k = 0; k < NR_KERNELS; k++)
        for (j = 0; j < NR_FORMS; j++)
        {
            slp_code_init(f[k][j]);
            have[k][j] = _compile(f[k][j], c, (kernel_t) k, j);
        }

    ghz = _ghz();
    flint_printf("%s an element (and GB/s)", (ghz > 0) ? "cycles" : "ns");
    if (ghz > 0)
        flint_printf(", at %.2f GHz", ghz);
    flint_printf("; elements/limbs in bits\n\n%-5s %5s %10s", "", "n", "KB (64)");
    for (j = 0; j < NR_FORMS; j++)
        flint_printf(" %15s", forms[j]);
    flint_printf("\n");

    for (k = 0; k < NR_KERNELS; k++)
        for (i = 0; i < nr; i++)
        {
            int e = (argc > 1) ? atoi(argv[i + 1]) : def[i];
            slong n = WORD(1) << e, reps[NR_FORMS], s;
            double best[NR_FORMS];
            uint64_t ret[NR_FORMS];

            /* the same results */
            for (j = 0; j < NR_FORMS; j++)
            {
                if (!have[k][j])
                    continue;
                /* (r as a is, before) */
                memcpy(x[j != 0][0], x[j != 0][1], (size_t) n * (j ? 4 : 8));
                ret[j] = _call(f[k][j], (kernel_t) k, x[j != 0], n);
                if (k == K_DOT || k == K_EVAL)
                {
                    if (ret[j] != ret[0])
                        flint_throw(FLINT_ERROR, "p-memory: %s, %s disagrees\n", kernels[k].name, forms[j]);
                }
                else
                    for (t = 0; t < n && j != 0; t++)
                        if (((uint64_t *) x[0][0])[t] != ((uint32_t *) x[1][0])[t])
                            flint_throw(FLINT_ERROR, "p-memory: %s, %s disagrees\n", kernels[k].name, forms[j]);
            }

            /* the best of some rounds of 2 ms or a call, taking turns */
            for (j = 0; j < NR_FORMS; j++)
            {
                best[j] = 1e300;
                reps[j] = FLINT_MAX(1, (WORD(1) << 20) / n);
            }
            for (r = 0; r < NR_ROUNDS; r++)
                for (j = 0; j < NR_FORMS; j++)
                {
                    double t0;

                    if (!have[k][j])
                        continue;
                    /* (a call before, for what the others put out of the caches) */
                    if (n <= (WORD(1) << 18))
                        _call(f[k][j], (kernel_t) k, x[j != 0], n);
                    t0 = _now();
                    for (s = 0; s < reps[j]; s++)
                        _call(f[k][j], (kernel_t) k, x[j != 0], n);
                    best[j] = FLINT_MIN(best[j], (_now() - t0) / (double) reps[j] / (double) n);
                }

            flint_printf("%-5s  2^%-2d %10wd", (i == 0) ? kernels[k].name : "", e, kernels[k].streams * n / 128);
            for (j = 0; j < NR_FORMS; j++)
            {
                if (have[k][j])
                    flint_printf(" %7.2f (%5.1f)", best[j] * ((ghz > 0) ? ghz : 1),
                            kernels[k].streams * (j ? 4 : 8) / best[j]);
                else
                    flint_printf(" %15s", "-");
            }
            flint_printf("\n");
        }

    for (k = 0; k < NR_KERNELS; k++)
        for (j = 0; j < NR_FORMS; j++)
            slp_code_clear(f[k][j]);
    for (m = 0; m < 2; m++)
        for (i = 0; i < 3; i++)
            flint_aligned_free(base[m][i]);
    slp_compiler_clear(c);
    flint_rand_clear(state);
    flint_cleanup_master();
    return 0;
}
