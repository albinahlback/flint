/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Overhead of the slp interpreter: time per call and per loop iteration. */

#include "profiler.h"
#include "ulong_extras.h"
#include "mpn_extras.h"
#include "fmpz.h"
#include "fmpz_vec.h"
#include "gr.h"
#include "slp.h"

/* (a, b) -> a + b on Z64 */
static void
_add_z64(slp_t p, gr_ctx_t ctx)
{
    slp_val a, b;

    slp_init(p, ctx);
    slp_fit_length(p, 2, 4, 0);
    a = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_Z64);
    slp_return(p, slp_add(p, a, b));
}

/* mpn_addmul_1 over the limb ring: (r, a, n, b) -> carry */
static void
_addmul_1(slp_t p, gr_ctx_t ctx)
{
    slp_arr r, a;
    slp_val n, b, zero, nc, i, cy, x, lo, hi, s1, c1, y, s2, c2, t1, t2, res;
    slp_loop l;
    ulong z = 0;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    r = slp_inplace(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, r, n);
    slp_arr_len(p, a, n);
    zero = slp_const_main(p, &z);
    nc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, n, 1, 1, 1, &zero);
    i = slp_loop_index(l);
    cy = slp_loop_carried(l, 0);
    x = slp_load(p, a, i, 0);
    slp_mulfull(p, &lo, &hi, x, b);
    slp_adc(p, &s1, &c1, lo, cy, nc);
    y = slp_load(p, r, i, 0);
    slp_adc(p, &s2, &c2, s1, y, nc);
    slp_store(p, r, i, 0, s2);
    slp_adc(p, &t1, NULL, hi, zero, c1);
    slp_adc(p, &t2, NULL, t1, zero, c2);
    slp_loop_end(p, l, &t2, &res);
    slp_return(p, res);
}

/* Over fmpz: y[i] = |x[i]|, s[0] = sum of y[i]^2 */
static void
_abs_sumsq(slp_t p, gr_ctx_t ctx)
{
    slp_arr x, y, s;
    slp_val n, zero, zi, one, i, acc, v, c, w, nv, sq, nacc, res;
    slp_loop l;
    slp_cond h;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 32, 32, 16);

    x = slp_input(p, SLP_MAIN);
    y = slp_output(p, SLP_MAIN);
    s = slp_output(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    one = slp_const_z64(p, 1);
    zi = slp_const_z64(p, 0);
    slp_arr_len(p, x, n);
    slp_arr_len(p, y, n);
    slp_arr_len(p, s, one);

    fmpz_init(f);
    zero = slp_const_main(p, f);
    fmpz_clear(f);

    l = slp_loop_begin(p, n, 1, 1, 1, &zero);
    i = slp_loop_index(l);
    acc = slp_loop_carried(l, 0);
    v = slp_load(p, x, i, 0);
    c = slp_lt(p, v, zero);
    h = slp_if(p, c, 1);
    nv = slp_neg(p, v);
    slp_else(p, h, &nv);
    slp_fi(p, h, &v, &w);
    slp_store(p, y, i, 0, w);
    sq = slp_sqr(p, w);
    nacc = slp_add(p, acc, sq);
    slp_loop_end(p, l, &nacc, &res);
    slp_store(p, s, zi, 0, res);
}

#define NS(t) ((t) * 1e9)

int
main(void)
{
    gr_ctx_t limb, zz;
    slp_t p;
    slong lens[] = { 1, 4, 16, 64, 256 };
    slong k;
    double tcpu, twall, tref;
    FLINT_TEST_INIT(state);

    gr_ctx_init_limb(limb);
    gr_ctx_init_fmpz(zz);

    flint_printf("%-22s %6s %12s %12s %10s\n", "program", "n", "ns/call", "ns/iter", "vs native");

    /* call overhead */
    {
        int64_t a = 3, b = 4;
        uint64_t ret[2];
        void * args[2] = { &a, &b };

        _add_z64(p, zz);
        TIMEIT_START
        (void) slp_run(ret, p, args, 0);
        TIMEIT_STOP_VALUES(tcpu, twall);
        flint_printf("%-22s %6s %12.1f %12s %10s\n", "add z64", "-", NS(twall), "-", "-");
        slp_clear(p);
    }

    /* mpn_addmul_1 */
    _addmul_1(p, limb);
    for (k = 0; k < (slong) (sizeof(lens) / sizeof(lens[0])); k++)
    {
        int64_t n = lens[k];
        nn_ptr r = flint_malloc(n * sizeof(ulong));
        nn_ptr a = flint_malloc(n * sizeof(ulong));
        ulong b = n_randtest(state);
        uint64_t ret[2];
        void * args[4] = { r, a, &n, &b };

        flint_mpn_rrandom(r, state, n);
        flint_mpn_rrandom(a, state, n);

        TIMEIT_START
        (void) slp_run(ret, p, args, 0);
        TIMEIT_STOP_VALUES(tcpu, twall);

        TIMEIT_START
        (void) mpn_addmul_1(r, a, n, b);
        TIMEIT_STOP_VALUES(tcpu, tref);

        flint_printf("%-22s %6wd %12.1f %12.2f %9.1fx\n", "addmul_1 (limb)", (slong) n,
                     NS(twall), NS(twall) / n, twall / tref);

        flint_free(r);
        flint_free(a);
    }
    slp_clear(p);

    /* fmpz loop with an if and a carried value */
    _abs_sumsq(p, zz);
    for (k = 0; k < (slong) (sizeof(lens) / sizeof(lens[0])); k++)
    {
        int64_t n = lens[k];
        fmpz * x = _fmpz_vec_init(n);
        fmpz * y = _fmpz_vec_init(n);
        fmpz_t s, t;
        void * args[4];
        slong j;

        fmpz_init(s);
        fmpz_init(t);
        _fmpz_vec_randtest(x, state, n, 20);

        args[0] = x;
        args[1] = y;
        args[2] = s;
        args[3] = &n;

        TIMEIT_START
        (void) slp_run(NULL, p, args, 0);
        TIMEIT_STOP_VALUES(tcpu, twall);

        TIMEIT_START
        fmpz_zero(s);
        for (j = 0; j < n; j++)
        {
            fmpz_abs(y + j, x + j);
            fmpz_mul(t, y + j, y + j);
            fmpz_add(s, s, t);
        }
        TIMEIT_STOP_VALUES(tcpu, tref);

        flint_printf("%-22s %6wd %12.1f %12.2f %9.1fx\n", "abs_sumsq (fmpz)", (slong) n,
                     NS(twall), NS(twall) / n, twall / tref);

        _fmpz_vec_clear(x, n);
        _fmpz_vec_clear(y, n);
        fmpz_clear(s);
        fmpz_clear(t);
    }
    slp_clear(p);

    gr_ctx_clear(limb);
    gr_ctx_clear(zz);
    FLINT_TEST_CLEAR(state);
    flint_cleanup_master();
    return 0;
}
