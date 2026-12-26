/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Loops over Z/nZ, by the width of the elements in memory and that of the limbs
 * computed with, on arrays from those that fit in the first cache to those of which
 * almost nothing fits in any:
 *
 *     64/64     elements of 64 bits, on limbs of 64 (padded)
 *     32/64     elements of 32 bits, on limbs of 64
 *     16/64     elements of 16 bits, on limbs of 64
 *     32/32     elements of 32 bits, on limbs of 32, scalars
 *     vec 32    elements of 32 bits, the iterations marked as independent,
 *               and so on vectors where slp_compile takes these to be faster
 *               (not for eval, whose iterations are not)
 *     vec 16    elements of 16 bits, so too
 *     vec 8     elements of 8 bits, so too
 *
 * in cycles an element (by the clock before and after; ? if it did not stay as
 * it was, or is not known), and the gigabytes of elements read and written a
 * second.  Those of 16 and 8 bits are only there if n is at most 2^16
 * and 2^8.  All are first checked to give the same.  Of the last three, that
 * with the width that slp_plan chooses for arrays of this size has a star.
 *
 *     p-memory                mod 998244353 and 65521, for 2^10, 2^14, 2^18,
 *                             2^22 and 2^26 elements
 *     p-memory [-n N] [-r MS] K...
 *                             mod N, or those, for 2^K elements, after a rest of MS
 *                             milliseconds before each timing (30, say, for
 *                             machines that get slower under vectors) */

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
#include "longlong.h"
#include "ulong_extras.h"
#include "nmod.h"
#include "gr.h"
#include "slp.h"

/* (the constant of axpy, and the point of eval, mod n) */
#define CONSTANT(n) (UWORD(616948940) % (n))

#define NR_WIDTHS 4         /* of elements: 64 >> m bits, for m < NR_WIDTHS */
#define NR_FORMS 7
#define NR_ROUNDS 9

typedef enum { K_MUL, K_AXPY, K_DOT, K_EVAL, NR_KERNELS } kernel_t;

/* (streams: the elements read and written for one of the loop) */
static const struct { const char * name; int streams; } kernels[NR_KERNELS] = {
    { "mul", 3 }, { "axpy", 3 }, { "dot", 2 }, { "eval", 1 },
};
/* (word: of the elements; marked: as independent) */
static const struct { const char * name; int word, limb, marked; } forms[NR_FORMS] = {
    { "64/64", 64, 64, 0 }, { "32/64", 32, 64, 0 }, { "16/64", 16, 64, 0 }, { "32/32", 32, 32, 0 },
    { "vec 32", 32, 0, 1 }, { "vec 16", 16, 0, 1 }, { "vec 8", 8, 0, 1 },
};

/* Any function of these is called with four words. */
typedef uint64_t (* fn_t)(uint64_t, uint64_t, uint64_t, uint64_t);

static double
_now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1e9 * (double) t.tv_sec + (double) t.tv_nsec;
}

/* Cycles per nanosecond now, by dependent adds for some 0.06 ms, or 0 if not
 * known. */
static double
_ghz(void)
{
    double best = 0;

#if defined(__aarch64__) || defined(__x86_64__)
    int r;

    /* (the best, as interrupts only make it lower) */
    for (r = 0; r < 5; r++)
    {
        uint64_t x = 1, n = 12500;
        double t0 = _now();

# if defined(__aarch64__)
        __asm__ volatile("1:\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n add %0, %0, %0\n"
                "subs %1, %1, #1\n b.ne 1b\n" : "+r" (x), "+r" (n) : : "cc");
# else
        __asm__ volatile("1:\n add %0, %0\n add %0, %0\n add %0, %0\n add %0, %0\n"
                "sub $1, %1\n jnz 1b\n" : "+r" (x), "+r" (n) : : "cc");
# endif
        best = FLINT_MAX(best, 50000 / (_now() - t0));
    }
#endif
    return best;
}

/* Rests for ms milliseconds, if not 0, and then lets the clock rise again. */
static void
_rest(int ms)
{
    struct timespec t;
    double t0;

    if (ms == 0)
        return;
    t.tv_sec = 0;
    t.tv_nsec = 1000000 * (long) ms;
    nanosleep(&t, NULL);
    t0 = _now();
    while (_now() - t0 < 1.2e7)
        _ghz();
}

static slp_val
_const(slp_t p, ulong c)
{
    uint32_t h = (uint32_t) c;

    return slp_const_main(p, (p->ctx->sizeof_elem == 4) ? (gr_srcptr) &h : (gr_srcptr) &c);
}

/* mul: rp, ap, bp, n -> rp = ap bp;  axpy: rp, ap, n -> rp += c ap;
 * dot: ap, bp, n -> the sum of ap bp;  eval: ap, n, x -> ap at x, by Horner.
 * For len elements, if marked, with iterations that are marked as independent. */
static void
_build(slp_t p, gr_ctx_t ctx, kernel_t k, int marked, slong len)
{
    slp_arr rp = 0, ap, bp = 0;
    slp_val n, i, x = SLP_NONE, s;
    slp_loop l;
    int carry = (k == K_DOT || k == K_EVAL);

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 8);
    if (k == K_MUL) rp = slp_output(p, SLP_MAIN);
    if (k == K_AXPY) rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    if (k == K_MUL || k == K_DOT) bp = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    if (k == K_EVAL) x = slp_scalar(p, SLP_MAIN);
    if (!carry) slp_arr_len(p, rp, n);
    slp_arr_len(p, ap, n);
    if (k == K_MUL || k == K_DOT) slp_arr_len(p, bp, n);

    s = _const(p, 0);
    l = slp_loop_begin(p, n, 1, 1, carry, &s);
    slp_loop_expect(p, l, (double) len);
    if (marked && k != K_EVAL)
        slp_loop_independent(p, l);
    i = l.index;

    if (k == K_MUL)
        slp_store(p, rp, i, 0, slp_mul(p, slp_load(p, ap, i, 0), slp_load(p, bp, i, 0)));
    else if (k == K_AXPY)
    {
        x = slp_load(p, ap, i, 0);
        slp_store(p, rp, i, 0, slp_fma(p, x, _const(p, CONSTANT(NMOD_CTX(ctx).n)), slp_load(p, rp, i, 0)));
    }
    else if (k == K_DOT)
    {
        x = slp_load(p, ap, i, 0);
        s = slp_fma(p, x, slp_load(p, bp, i, 0), slp_loop_carried(l, 0));
    }
    else
        s = slp_fma(p, slp_loop_carried(l, 0), x, slp_load(p, ap, slp_sub(p, n, i), -1));

    slp_loop_end(p, l, &s, &s);
    if (carry)
        slp_return(p, s);
}

/* Compiles kernel k of form j, mod n, for len elements into f; returns 0 if there
 * is none. */
static int
_compile(slp_code_t f, slp_compiler_t c, kernel_t k, int j, ulong n, slong len)
{
    gr_ctx_t ctx, limb;
    slp_t p, q;
    slong i;
    int status, word = forms[j].word;

    if ((forms[j].marked && k == K_EVAL) || (n - 1) >> (word - 1) >> 1 != 0)
        return 0;

    if (word == 64) GR_MUST_SUCCEED(gr_ctx_init_nmod(ctx, n));
    else GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, (unsigned int) n));
    gr_ctx_init_uint(limb, 32);
    _build(p, ctx, k, forms[j].marked, len);
    slp_init(q, limb);
    for (i = 0; i < p->nr_arrs; i++)
        GR_MUST_SUCCEED(slp_arr_word(p, (slp_arr) i, word));

    if (forms[j].limb == 32)
    {
        /* (over limbs of 32 bits, whose width slp_compile keeps) */
        slp_arena_struct a;

        slp_compiler_optimize(c, p);
        _slp_arena_init(&a);
        status = _slp_lower_nmod(q, &c->work, 0, &a);
        _slp_arena_clear(&a);
        if (status == SLP_SUCCESS)
            status = slp_compile(f, c, q, NULL);
    }
    else
        status = slp_compile(f, c, p, NULL);

    if (status != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "p-memory: %s, %s not compiled\n", kernels[k].name, forms[j].name);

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

/* The width that slp_plan chooses for kernel k, over elements of 32 bits. */
static int
_planned(slp_compiler_t c, kernel_t k, ulong n, slong len)
{
    gr_ctx_t ctx;
    slp_plan_t plan;
    slp_t p;
    int word;

    GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, (unsigned int) n));
    _build(p, ctx, k, 1, len);
    slp_plan_init(plan, p, 0);
    word = (slp_plan(plan, c, p, NULL) == SLP_SUCCESS) ? plan->args[0].word : 0;
    slp_plan_clear(plan);
    slp_clear(p);
    gr_ctx_clear(ctx);
    return word;
}

static uint64_t
_call(const slp_code_t f, kernel_t k, void * const * x, slong n, ulong mod)
{
    uint64_t r = (uint64_t) (uintptr_t) x[0], a = (uint64_t) (uintptr_t) x[1], b = (uint64_t) (uintptr_t) x[2];
    fn_t g = (fn_t) f->entry;

    switch (k)
    {
        case K_MUL: return g(r, a, b, (uint64_t) n);
        case K_AXPY: return g(r, a, (uint64_t) n, 0);
        case K_DOT: return g(a, b, (uint64_t) n, 0);
        default: return g(a, (uint64_t) n, CONSTANT(mod), 0);
    }
}

/* All kernels mod n, for 2^e elements for the nr numbers e. */
static void
_table(slp_compiler_t c, ulong mod, const int * es, int nr, int rest, flint_rand_t state)
{
    void * base[NR_WIDTHS][3], * x[NR_WIDTHS][3];
    int i, j, k, m, r, top = 0;
    slong t, len;

    for (i = 0; i < nr; i++)
        top = FLINT_MAX(top, es[i]);
    len = WORD(1) << top;

    /* arrays 0 to 2 (r, a, b) of elements of each width.  (At different offsets in
       their pages: x86 mistakes a load for one of what was stored at the same
       offset in another.) */
    for (m = 0; m < NR_WIDTHS; m++)
        for (i = 0; i < 3; i++)
        {
            size_t size = (size_t) len * (8 >> m) + 3 * 1088 + 4096;

            base[m][i] = NULL;
            if ((mod - 1) >> ((64 >> m) - 1) >> 1 != 0)
                continue;
            base[m][i] = flint_aligned_alloc(4096, (size + 4095) / 4096 * 4096);
            x[m][i] = (char *) base[m][i] + 1088 * i;
        }
    for (i = 0; i < 3; i++)
        for (t = 0; t < len; t++)
        {
            ulong v = n_randlimb(state) % mod;

            for (m = 0; m < NR_WIDTHS; m++)
                if (base[m][i] != NULL)
                    _slp_word_set((char *) x[m][i] + t * (8 >> m), v, 8 >> m);
        }

    flint_printf("\nmod %wu\n%-5s %5s %10s", mod, "", "n", "KB (64)");
    for (j = 0; j < NR_FORMS; j++)
        if (base[flint_ctz(64 / forms[j].word)][0] != NULL)
            flint_printf(" %15s ", forms[j].name);
    flint_printf("\n");

    for (k = 0; k < NR_KERNELS; k++)
        for (i = 0; i < nr; i++)
        {
            slong n = WORD(1) << es[i], reps, s;
            slp_code_t f[NR_FORMS];
            int have[NR_FORMS], planned = _planned(c, (kernel_t) k, mod, n);
            double best[NR_FORMS], steady[NR_FORMS], cycles[NR_FORMS];
            uint64_t ret[NR_FORMS];
            void * const * y[NR_FORMS];

            for (j = 0; j < NR_FORMS; j++)
            {
                slp_code_init(f[j]);
                have[j] = _compile(f[j], c, (kernel_t) k, j, mod, n);
                best[j] = steady[j] = cycles[j] = 1e300;
                y[j] = x[flint_ctz(64 / forms[j].word)];
            }

            /* the same results */
            for (j = 0; j < NR_FORMS; j++)
            {
                slong sz = forms[j].word / 8;

                if (!have[j])
                    continue;
                /* (r as a is, before) */
                memcpy(y[j][0], y[j][1], (size_t) n * sz);
                ret[j] = _call(f[j], (kernel_t) k, y[j], n, mod);
                if (k == K_DOT || k == K_EVAL)
                {
                    if (ret[j] != ret[0])
                        flint_throw(FLINT_ERROR, "p-memory: %s, %s disagrees\n", kernels[k].name, forms[j].name);
                }
                else
                    for (t = 0; t < n && j != 0; t++)
                        if (((uint64_t *) y[0][0])[t] != _slp_word_get((char *) y[j][0] + t * sz, sz))
                            flint_throw(FLINT_ERROR, "p-memory: %s, %s disagrees\n", kernels[k].name, forms[j].name);
            }

            /* the best of some rounds of 2 ms or a call, taking turns; cycles by
               the best of those in which the clock stayed as it was, if any */
            reps = FLINT_MAX(1, (WORD(1) << 20) / n);
            for (r = 0; r < NR_ROUNDS; r++)
                for (j = 0; j < NR_FORMS; j++)
                {
                    double t0, g0, g1;

                    if (!have[j])
                        continue;
                    _rest(rest);
                    /* (a call before, for what the others put out of the caches, but
                       where these are much too small in any case) */
                    if (n <= (WORD(1) << 24))
                        _call(f[j], (kernel_t) k, y[j], n, mod);
                    g0 = _ghz();
                    t0 = _now();
                    for (s = 0; s < reps; s++)
                        _call(f[j], (kernel_t) k, y[j], n, mod);
                    t0 = (_now() - t0) / (double) reps / (double) n;
                    g1 = _ghz();
                    best[j] = FLINT_MIN(best[j], t0);
                    if (g0 < 1.02 * g1 && g1 < 1.02 * g0 && t0 < steady[j])
                    {
                        steady[j] = t0;
                        cycles[j] = t0 * (g0 + g1) / 2;
                    }
                }

            flint_printf("%-5s  2^%-2d %10wd", (i == 0) ? kernels[k].name : "", es[i], kernels[k].streams * n / 128);
            for (j = 0; j < NR_FORMS; j++)
            {
                if (have[j] && cycles[j] == 1e300)
                    flint_printf(" %7s (%5.1f)%c", "?",
                            kernels[k].streams * (forms[j].word / 8) / best[j],
                            (forms[j].marked && forms[j].word == planned) ? '*' : ' ');
                else if (have[j])
                    flint_printf(" %7.2f (%5.1f)%c", cycles[j],
                            kernels[k].streams * (forms[j].word / 8) / best[j],
                            (forms[j].marked && forms[j].word == planned) ? '*' : ' ');
                else if (base[flint_ctz(64 / forms[j].word)][0] != NULL)
                    flint_printf(" %15s ", "-");
                slp_code_clear(f[j]);
            }
            flint_printf("\n");
            fflush(stdout);
        }

    for (m = 0; m < NR_WIDTHS; m++)
        for (i = 0; i < 3; i++)
            if (base[m][i] != NULL)
                flint_aligned_free(base[m][i]);
}

int
main(int argc, char ** argv)
{
    static const int def[] = { 10, 14, 18, 22, 26 };
    ulong mods[2] = { UWORD(998244353), UWORD(65521) };
    int es[32], nr = 0, nr_mods = 2, rest = 0, i;
    slp_compiler_t c;
    flint_rand_t state;

#if FLINT_BITS != 64
    flint_printf("p-memory: for 64 bits only\n");
    return 0;
#endif
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    for (i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc)
        {
            mods[0] = strtoul(argv[++i], NULL, 10);
            nr_mods = 1;
            if (mods[0] < 2 || mods[0] > UWORD(0xffffffff))
                flint_throw(FLINT_ERROR, "p-memory: N from 2 to 2^32 - 1\n");
            continue;
        }
        if (strcmp(argv[i], "-r") == 0 && i + 1 < argc)
        {
            rest = atoi(argv[++i]);
            if (rest < 0 || rest > 999)
                flint_throw(FLINT_ERROR, "p-memory: MS from 0 to 999\n");
            continue;
        }
        if (nr == 32 || atoi(argv[i]) < 1 || atoi(argv[i]) > 30)
            flint_throw(FLINT_ERROR, "p-memory: K from 1 to 30, 32 of them at most\n");
        es[nr++] = atoi(argv[i]);
    }
    if (nr == 0)
        for (; nr < 5; nr++)
            es[nr] = def[nr];

    flint_rand_init(state);
    slp_compiler_init(c);
    flint_printf("cycles an element (and GB/s); elements/limbs in bits; * the width by slp_plan\n");

    for (i = 0; i < nr_mods; i++)
        _table(c, mods[i], es, nr, rest, state);

    slp_compiler_clear(c);
    flint_rand_clear(state);
    flint_cleanup_master();
    return 0;
}
