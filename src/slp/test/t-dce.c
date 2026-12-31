/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"

/* The programs being checked, printed on failure. */
static const slp_struct * _dce_p = NULL;
static const slp_struct * _dce_q = NULL;

static void
_dce_throw(flint_err_t exc, const char * msg, va_list ap)
{
    flint_vprintf(msg, ap);
    if (_dce_p != NULL)
    {
        flint_printf("p:\n");
        slp_print(_dce_p);
    }
    if (_dce_q != NULL)
    {
        flint_printf("q:\n");
        slp_print(_dce_q);
    }
    flint_abort();
}

static slong
_dce_count(const slp_t p, slp_op_t op)
{
    slong ix, n = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        n += (p->ins[ix].op == op);

    return n;
}

static slong
_dce_find(const slp_t p, slp_op_t op)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == op)
            return ix;

    return -1;
}

static void
_dce_ctx(gr_ctx_t ctx, flint_rand_t state)
{
    switch (n_randint(state, 5))
    {
        case 0: gr_ctx_init_limb(ctx); break;
        case 1: gr_ctx_init_uint(ctx, 8 << n_randint(state, 4)); break;
        case 2: gr_ctx_init_fmpz(ctx); break;
        case 3:
            if (n_randint(state, 2))
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
            else
                gr_ctx_init_ffloat(ctx);
            break;
        default:
            _slp_randtest_nmod(ctx, state);
            break;
    }
}

/* Over Z, with x, n scalars and r an output array of length n:
 *
 *     dead = x + x, inv(2) (fails over Z)
 *     for i in 0..n carrying (acc = 0, cnt = 0):
 *         r[i] = acc + i, next (acc + i, cnt + 1)
 *     do carrying z = x: next z + z, while 1 (never terminates)
 *     (u, w) = if x < n then (x + 1, x + 2) else (x - 1, x - 2)
 *     if x < n then x + 3
 *     return acc + u
 *
 * DCE should leave the store, acc, u and the return. */
static void
_dce_directed(slp_t p, gr_ctx_t ctx)
{
    slp_val x, n, c, z1, acc1, cnt1, init[2], next[2], res[2], y[2];
    slp_arr r;
    slp_loop l;
    slp_do h;
    slp_cond k;
    fmpz_t two;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 64);

    x = slp_scalar(p, SLP_Z64);
    n = slp_scalar(p, SLP_Z64);
    r = slp_output(p, SLP_Z64);
    slp_arr_len(p, r, n);

    slp_add(p, x, x);
    fmpz_init_set_ui(two, 2);
    slp_inv(p, slp_const_main(p, two));
    fmpz_clear(two);

    init[0] = init[1] = slp_const_z64(p, 0);
    l = slp_loop_begin(p, n, 1, 1, 2, init);
    acc1 = slp_add(p, slp_loop_carried(l, 0), slp_loop_index(l));
    cnt1 = slp_add(p, slp_loop_carried(l, 1), slp_const_z64(p, 1));
    slp_store(p, r, slp_loop_index(l), 0, acc1);
    next[0] = acc1;
    next[1] = cnt1;
    slp_loop_end(p, l, next, res);

    c = slp_const_carry(p, 1);
    h = slp_do_begin(p, 1, &x);
    z1 = slp_add(p, slp_do_carried(h, 0), slp_do_carried(h, 0));
    slp_do_end(p, h, c, &z1, NULL);

    c = slp_lt(p, x, n);
    k = slp_if(p, c, 2);
    y[0] = slp_add(p, x, slp_const_z64(p, 1));
    y[1] = slp_add(p, x, slp_const_z64(p, 2));
    slp_else(p, k, y);
    y[0] = slp_sub(p, x, slp_const_z64(p, 1));
    y[1] = slp_sub(p, x, slp_const_z64(p, 2));
    slp_fi(p, k, y, y);

    k = slp_if(p, c, 0);
    slp_add(p, x, slp_const_z64(p, 3));
    slp_else(p, k, NULL);
    slp_fi(p, k, NULL, NULL);

    slp_return(p, slp_add(p, res[0], y[0]));
}

TEST_FUNCTION_START(slp_dce, state)
{
    slong iter;

    flint_set_throw(_dce_throw);

    /* random programs */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q, q2;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        char * s1, * s2;
        slong where;
        int err;

        _dce_ctx(ctx, state);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = n_randint(state, 80);
        o.max_carried = n_randint(state, 7);
        o.max_res = n_randint(state, 7);
        o.nr_ret = n_randint(state, 4) - 1;
        o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
        o.max_n = 1 + n_randint(state, 20);
        o.edge = n_randint(state, 1001);

        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_init(q2, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);
        _slp_randtest_words(p, state);

        _dce_p = p;
        _dce_q = q;
        slp_dce(q, p);

        err = slp_verify(&where, q);
        if (err != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("error %d at %wd\n", err, where);

        if (q->nr_ins > p->nr_ins || q->nr_args != p->nr_args)
            TEST_FUNCTION_FAIL("%wd instructions and %wd arguments from %wd and %wd\n",
                    q->nr_ins, q->nr_args, p->nr_ins, p->nr_args);

        /* random programs are UB-free and succeed, so q behaves as p */
        if (!slp_randtest_equivalent(p, q, spec, state, 3))
        {
            flint_printf("p:\n");
            slp_print(p);
            flint_printf("q:\n");
            slp_print(q);
            TEST_FUNCTION_FAIL("not equivalent\n");
        }

        /* q has no dead code left, and aliasing gives the same */
        slp_dce(q2, q);
        slp_get_str(&s1, q);
        slp_get_str(&s2, q2);
        if (strcmp(s1, s2) != 0)
            TEST_FUNCTION_FAIL("not idempotent:\n%s", s2);
        flint_free(s2);

        slp_dce(p, p);
        _dce_p = NULL;
        slp_get_str(&s2, p);
        if (strcmp(s1, s2) != 0)
            TEST_FUNCTION_FAIL("aliased output differs:\n%s", s2);
        flint_free(s1);
        flint_free(s2);

        _dce_q = NULL;
        slp_randtest_spec_clear(spec);
        slp_clear(p);
        slp_clear(q);
        slp_clear(q2);
        gr_ctx_clear(ctx);
    }

    /* what is removed, and what is kept */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slong where, ix;
        int err, x;

        gr_ctx_init_fmpz(ctx);
        _dce_directed(p, ctx);
        slp_init(q, ctx);

        _dce_p = p;
        _dce_q = q;

        err = slp_verify(&where, p);
        if (err != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("directed program: error %d at %wd\n", err, where);

        slp_dce(q, p);

        err = slp_verify(&where, q);
        if (err != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("error %d at %wd\n", err, where);

        if (_dce_count(q, SLP_OP_ADD) != 3 || _dce_count(q, SLP_OP_SUB) != 1
                || _dce_count(q, SLP_OP_INV) != 0 || _dce_count(q, SLP_OP_DO_BEGIN) != 0
                || _dce_count(q, SLP_OP_IF) != 1 || _dce_count(q, SLP_OP_STORE) != 1
                || _dce_count(q, SLP_OP_LOOP_BEGIN) != 1)
            TEST_FUNCTION_FAIL("wrong instructions left\n");

        ix = _dce_find(q, SLP_OP_LOOP_BEGIN);
        if (q->ins[ix].nr_in != 2)
            TEST_FUNCTION_FAIL("dead carried value kept\n");

        ix = _dce_find(q, SLP_OP_FI);
        if (q->ins[ix].nr_out != 1)
            TEST_FUNCTION_FAIL("dead result kept\n");

        /* r = [0, 1, 3], returning 3 + (x < 3 ? x + 1 : x - 1) */
        for (x = 0; x < 6; x++)
        {
            int64_t xx = x, n = 3, r[3] = { -1, -1, -1 };
            uint64_t ret[2];
            void * args[3] = { &xx, &n, r };

            if (slp_run(ret, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("run failed\n");

            if (r[0] != 0 || r[1] != 1 || r[2] != 3
                    || (int64_t) ret[0] != 3 + ((x < 3) ? x + 1 : x - 1))
                TEST_FUNCTION_FAIL("x = %d: got %wd\n", x, (slong) ret[0]);
        }

        _dce_p = _dce_q = NULL;
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
