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
#include "slp.h"

static const slp_struct * _ut_p = NULL;
static const slp_struct * _ut_q = NULL;

static void
_ut_print(void)
{
    if (_ut_p != NULL)
    {
        flint_printf("p:\n");
        slp_print(_ut_p);
    }
    if (_ut_q != NULL)
    {
        flint_printf("q:\n");
        slp_print(_ut_q);
    }
}

static void
_ut_throw(flint_err_t exc, const char * msg, va_list ap)
{
    flint_vprintf(msg, ap);
    _ut_print();
    flint_abort();
}

/* A register budget for loops entered between their copies: none, enough
 * for the loops here, or any. */
static int
_ut_budget(flint_rand_t state)
{
    ulong r = n_randint(state, 3);

    return (r == 0) ? 0 : (r == 1) ? 13 : (int) n_randint(state, 16);
}

/* Loops entered between their copies, seen over the tests below. */
static slong _ut_seamed = 0;

static slong
_ut_nr_exact(const slp_t p)
{
    slong k, n = 0;

    for (k = 0; k < p->nr_ins; k++)
        /* (of a loop or an if, the flags are a number) */
        n += (p->ins[k].op >= SLP_OP_MOVE && p->ins[k].flags == SLP_INS_EXACT);

    return n;
}

static slong
_ut_count(const slp_t p, slp_op_t op)
{
    slong ix, n = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        n += (p->ins[ix].op == op);
    return n;
}

/* An add of n limbs with a carry, as a loop with facts min and mult, over
 * the trip count n, or the constant cn if that is at least 0. */
static void
_ut_add_n(slp_t p, gr_ctx_t limb, int32_t min, int32_t mult, int64_t cn)
{
    slp_arr r, a, b;
    slp_val n, init, next, out, x, y, s[2];
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 16, 32, 16);
    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    b = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, n);
    slp_arr_len(p, a, n);
    slp_arr_len(p, b, n);
    if (cn >= 0)
        n = slp_const_z64(p, cn);

    init = slp_const_carry(p, 0);
    l = slp_loop_begin(p, n, min, mult, 1, &init);
    x = slp_load(p, a, l.index, 0);
    y = slp_load(p, b, l.index, 0);
    slp_adc(p, s, s + 1, x, y, slp_loop_carried(l, 0));
    slp_store(p, r, l.index, 0, s[0]);
    next = s[1];
    slp_loop_end(p, l, &next, &out);
    slp_return(p, out);
}

/* A multiply of n limbs by b carrying h, of kind:
 *
 *     0  h = hi + c, hi the high word of a full product: deferred
 *     1  h = mulhi + c: deferred
 *     2  h = a word loaded + c: not deferred (it may wrap)
 *     3  the same, with an ASSUME that it does not: deferred
 *     4  h = (hi + a word) + c, a sum of a second chain: not deferred
 *     5  h also stored (to s): not deferred
 *     6  h added with a carry other than 0: not deferred
 *     7  the carry out of hi + c also used: not deferred
 *     8  h also added to a word, stored to s: not deferred */
static void
_ut_mul_1(slp_t p, gr_ctx_t limb, int kind)
{
    slp_arr r, s, a;
    slp_val n, len, b, zl, zc, h, x, w, lo, hi, d, cd, t, u, out;
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 32, 64, 16);
    r = slp_output(p, SLP_MAIN);
    s = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    len = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, r, len);
    slp_arr_len(p, s, len);
    slp_arr_len(p, a, len);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, n, 0, 1, 1, &b);
    h = slp_loop_carried(l, 0);
    x = slp_load(p, a, l.index, 0);
    w = slp_load(p, a, l.index, 1);
    slp_mulfull(p, &lo, &hi, x, b);
    slp_adc(p, &d, &cd, lo, h, (kind == 6) ? slp_lt(p, x, b) : zc);
    slp_store(p, r, l.index, 0, d);
    if (kind == 1)
        hi = slp_mulhi(p, x, b);
    else if (kind == 2 || kind == 3)
        hi = w;
    else if (kind == 4)
        slp_adc(p, &hi, &u, hi, w, zc);
    slp_adc(p, &t, &u, hi, zl, cd);
    if (kind == 3)
        slp_assume(p, slp_not(p, u));
    if (kind == 5)
        slp_store(p, s, l.index, 0, h);
    if (kind == 8)
    {
        slp_val v, vc;

        slp_adc(p, &v, &vc, h, x, zc);
        slp_store(p, s, l.index, 0, v);
    }
    if (kind == 7)
    {
        slp_val v, vc;

        slp_adc(p, &v, &vc, x, x, u);
        slp_store(p, s, l.index, 0, v);
    }
    slp_loop_end(p, l, &t, &out);
    slp_return(p, out);
}

/* rp += ap b with carries c1, c2 and the high word h carried apart (as
 * p-bench's addmul_1c), of kind:
 *
 *     0  added up after the loop as h + c1, then + c2: merged
 *     1  added up as h + c2, then + c1, with the chains' carries carried
 *        the other way round: merged
 *     2  nothing used after the loop: merged
 *     3  c1 starting at 1: not merged
 *     4  c1 also added to b after the loop: not merged
 *     5  a third chain, adding tp at i with a carry c3: not merged (the
 *        sum may take three words)
 *     6  the sum of the first chain also stored (to tp): not merged
 *     7  the next h a word loaded, not the high word: not merged
 *     8  the carry out of the first chain also used: not merged
 *     9  one chain, as mpn_mul_1 with its carry carried: not merged (one
 *        carry stays in the flags)
 *    10  only h + c1 used after the loop: not merged
 *    11  c1 also added in the body (to tp): not merged */
/* r += a b over n words (with t beside, of len words, as r and a), from
 * the word carried h: s, c = lo + h; s2, c2 = s + r; next h = (hi + 0 +
 * c) + 0 + c2, the form split into hi, c and c2; or not, for kind
 * 1: next h = (t + 0 + c) + 0 + c2 (for the bound);
 * 2: s also stored to t (a sum of the A_i used elsewhere);
 * 3: s2 = s + r + c3, c3 the carry of a + a (a carry in not 0);
 * 4: s3 = s2 + t too (three carries, beyond the bound);
 * 6: the carry of hi + 0 + c used, in a + a + it, stored to t;
 * and kind 5, s3 = s2 + 0 too, split into three. */
static void
_ut_addmul(slp_t p, gr_ctx_t limb, int kind)
{
    slp_arr rp, ap, tp;
    slp_val n, len, b, zl, zc, h, a, r, lo, hi, s, c, s2, c2, t1, t2, u, res;
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 48, 96, 16);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    tp = slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    len = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, tp, len);
    zl = slp_const_main(p, (ulong []) { 0 });
    zc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, n, 0, 1, 1, &zl);
    h = slp_loop_carried(l, 0);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, b);
    slp_adc(p, &s, &c, lo, h, zc);
    slp_adc(p, &t1, &u, (kind == 1) ? slp_load(p, tp, l.index, 0) : hi, zl, c);
    if (kind == 6)
    {
        slp_val x, xc;

        slp_adc(p, &x, &xc, a, a, u);
        slp_store(p, tp, l.index, 0, x);
    }
    if (kind == 3)
    {
        slp_val x, c3;

        slp_adc(p, &x, &c3, a, a, zc);
        slp_adc(p, &s2, &c2, s, r, c3);
    }
    else
        slp_adc(p, &s2, &c2, s, r, zc);
    slp_adc(p, &t2, &u, t1, zl, c2);
    if (kind == 2)
        slp_store(p, tp, l.index, 0, s);
    if (kind == 4 || kind == 5)
    {
        slp_val s3, c3;

        slp_adc(p, &s3, &c3, s2, (kind == 4) ? slp_load(p, tp, l.index, 0) : zl, zc);
        slp_adc(p, &t2, &u, t2, zl, c3);
        s2 = s3;
    }
    slp_store(p, rp, l.index, 0, s2);
    slp_loop_end(p, l, &t2, &res);
    slp_return(p, res);
}

static void
_ut_addmul_c(slp_t p, gr_ctx_t limb, int kind)
{
    slp_arr rp, ap, tp;
    slp_val n, len, b, zl, init[4], c1, c2, c3 = SLP_NONE, h, a, r, lo, hi, s, t, next[4], res[4], u, v, w;
    slp_loop l;
    slong nr = (kind == 5) ? 4 : 3, i1 = (kind == 1) ? 1 : 0, i2 = 1 - i1;

    slp_init(p, limb);
    slp_fit_length(p, 48, 96, 16);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    tp = (kind == 6 || kind == 11) ? slp_output(p, SLP_MAIN) : slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    len = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, tp, len);
    zl = slp_const_main(p, (ulong []) { 0 });
    init[0] = init[1] = init[3] = slp_const_carry(p, 0);
    if (kind == 3)
        init[i1] = slp_const_carry(p, 1);
    init[2] = zl;

    if (kind == 9)
    {
        init[1] = zl;
        l = slp_loop_begin(p, n, 0, 1, 2, init);
        c1 = slp_loop_carried(l, 0);
        h = slp_loop_carried(l, 1);
        a = slp_load(p, ap, l.index, 0);
        slp_mulfull(p, &lo, &hi, a, b);
        slp_adc(p, &s, &next[0], lo, h, c1);
        slp_store(p, rp, l.index, 0, s);
        next[1] = hi;
        slp_loop_end(p, l, next, res);
        slp_adc(p, &w, &v, res[1], zl, res[0]);
        slp_return(p, w);
        return;
    }

    l = slp_loop_begin(p, n, 0, 1, nr, init);
    c1 = slp_loop_carried(l, i1);
    c2 = slp_loop_carried(l, i2);
    h = slp_loop_carried(l, 2);
    if (kind == 5)
        c3 = slp_loop_carried(l, 3);
    a = slp_load(p, ap, l.index, 0);
    r = slp_load(p, rp, l.index, 0);
    slp_mulfull(p, &lo, &hi, a, b);
    slp_adc(p, &s, &next[i1], lo, h, c1);
    slp_adc(p, &t, &next[i2], r, s, c2);
    if (kind == 5)
        slp_adc(p, &t, &next[3], t, slp_load(p, tp, l.index, 0), c3);
    if (kind == 6)
        slp_store(p, tp, l.index, 0, s);
    if (kind == 11)
    {
        slp_val x, xc;

        slp_adc(p, &x, &xc, a, a, c1);
        slp_store(p, tp, l.index, 0, x);
    }
    if (kind == 8)
    {
        slp_val x, xc;

        slp_adc(p, &x, &xc, a, a, next[i1]);
        slp_store(p, tp, l.index, 0, x);
    }
    slp_store(p, rp, l.index, 0, t);
    next[2] = (kind == 7) ? slp_load(p, tp, l.index, 1) : hi;
    slp_loop_end(p, l, next, res);

    if (kind == 2)
    {
        slp_return(p, zl);
        return;
    }
    if (kind == 10)
    {
        slp_adc(p, &u, &v, res[2], zl, res[i1]);
        slp_return(p, u);
        return;
    }
    if (kind == 1)
    {
        slp_adc(p, &u, &v, res[2], zl, res[i2]);
        slp_adc(p, &w, &v, u, zl, res[i1]);
    }
    else
    {
        slp_adc(p, &u, &v, res[2], zl, res[i1]);
        slp_adc(p, &w, &v, u, zl, res[i2]);
    }
    if (kind == 5)
        slp_adc(p, &w, &v, w, zl, res[3]);
    if (kind == 4)
    {
        slp_val x;

        slp_adc(p, &x, &v, b, zl, res[i1]);
        slp_return2(p, w, x);
    }
    else
        slp_return(p, w);
}

/* A sum of m words in r, that the products a[i] b are added to for i < n, the words
 * above them by the last zeros being 0 and the others a[i], each addition with its
 * operands in either order (swap).  Kinds: 1, the first word is also read by an op on
 * the products; 2, the last carry is added up; 3, a carry goes in; 4, there is a fact
 * on the last carry; 5, the first word as added to is also read. */
static void
_ut_sum(slp_t p, gr_ctx_t limb, int m, int zeros, int kind, int swap)
{
    slp_val n, b, i0, zl, a, s[6], next[6], x[6], cy;
    slp_arr rp, ap;
    slp_loop l;
    int k, nr = m + (kind == 2 || kind == 5);

    slp_init(p, limb);
    slp_fit_length(p, 48, 64, 24);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 6));
    slp_arr_len(p, ap, n);
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    cy = slp_const_carry(p, kind == 3);
    for (k = 0; k < nr; k++)
        s[k] = slp_load(p, rp, i0, k);
    l = slp_loop_begin(p, n, 0, 1, nr, s);
    for (k = 0; k < nr; k++)
        s[k] = slp_loop_carried(l, k);
    a = slp_load(p, ap, l.index, 0);
    slp_mulfull(p, &x[0], &x[1], a, b);
    for (k = 2; k < m; k++)
        x[k] = (k >= m - zeros) ? zl : a;
    if (kind == 1)
        x[1] = slp_xor(p, x[1], s[0]);
    for (k = 0; k < m; k++)
        slp_adc(p, &next[k], &cy, ((swap >> k) & 1) ? x[k] : s[k], ((swap >> k) & 1) ? s[k] : x[k], cy);
    if (kind == 2)
        next[m] = slp_sel(p, cy, a, s[m]);
    if (kind == 5)
        next[m] = slp_xor(p, s[m], next[0]);
    if (kind == 4)
        slp_assume(p, slp_not(p, cy));
    slp_loop_end(p, l, next, s);
    for (k = 0; k < nr; k++)
        slp_store(p, rp, i0, k, s[k]);
}

/* The sum of the ap[o1 + i] ap[o2 + i + 1], in three words, for i < n, or the
 * constant cn if that is at least 0, these sums of the index either way around (swap), with
 * the low products stored to rp[o1 + i].  Kinds: 1, ap[i] is added too; 2, o1 + i is also
 * multiplied, so that it is no mere index; 3, o1 is a constant. */
static void
_ut_based(slp_t p, gr_ctx_t limb, int kind, int swap, int64_t cn)
{
    slp_val n, len, o1, o2, i1, i2, i0, x, y, lo, hi, zl, cy, s[3], next[3];
    slp_arr rp, ap, sp;
    slp_loop l;
    int k;

    slp_init(p, limb);
    slp_fit_length(p, 48, 64, 24);
    rp = slp_inplace(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    sp = slp_output(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    o1 = slp_scalar(p, SLP_Z64);
    o2 = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, 80);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, sp, slp_const_z64(p, 3));
    if (cn >= 0)
        n = slp_const_z64(p, cn);
    if (kind == 3)
        o1 = slp_const_z64(p, 7);
    i0 = slp_const_z64(p, 0);
    zl = slp_const_main(p, (ulong []) { 0 });
    s[0] = s[1] = s[2] = zl;
    l = slp_loop_begin(p, n, 0, 1, 3, s);
    i1 = (swap & 1) ? slp_add(p, l.index, o1) : slp_add(p, o1, l.index);
    i2 = (swap & 2) ? slp_add(p, l.index, o2) : slp_add(p, o2, l.index);
    x = slp_load(p, ap, i1, 0);
    y = slp_load(p, ap, i2, 1);
    if (kind == 1)
        y = slp_xor(p, y, slp_load(p, ap, l.index, 0));
    if (kind == 2)
        y = slp_xor(p, y, slp_load(p, ap, slp_and(p, slp_mul(p, i1, i1), slp_const_z64(p, 63)), 0));
    slp_mulfull(p, &lo, &hi, x, y);
    slp_store(p, rp, i1, 0, lo);
    cy = slp_const_carry(p, 0);
    slp_adc(p, &next[0], &cy, slp_loop_carried(l, 0), lo, cy);
    slp_adc(p, &next[1], &cy, slp_loop_carried(l, 1), hi, cy);
    slp_adc(p, &next[2], &cy, slp_loop_carried(l, 2), zl, cy);
    slp_loop_end(p, l, next, s);
    for (k = 0; k < 3; k++)
        slp_store(p, sp, i0, k, s[k]);
}

TEST_FUNCTION_START(slp_unroll, state)
{
    slong iter, nr_unrolled = 0;
    slp_compiler_t c;
    slp_arena_struct a;

    flint_set_throw(_ut_throw);
    _slp_arena_init(&a);

    /* random programs, optimised and unrolled, behave as before */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slong where, nr, loops;
        int err;

        if (n_randint(state, 2))
            gr_ctx_init_limb(ctx);
        else
            gr_ctx_init_fmpz(ctx);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = n_randint(state, 80);
        o.max_carried = n_randint(state, 4);
        o.nr_ret = n_randint(state, 4) - 1;
        o.max_n = 1 + n_randint(state, 40);
        o.edge = n_randint(state, 1001);

        /* (a compiler of its own, as its program refers to ctx) */
        slp_compiler_init(c);
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);

        slp_compiler_optimize(c, p);
        _slp_arena_reset(&a);
        _ut_p = &c->work;
        _ut_q = q;
        nr = _slp_unroll(q, &c->work, 1, 4, _ut_budget(state), 0, &a);

        if (nr == 0)
        {
            if (q->nr_ins != 0)
                TEST_FUNCTION_FAIL("nothing unrolled, but q is not empty\n");
        }
        else
        {
            nr_unrolled++;
            err = slp_verify(&where, q);
            if (err != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("error %d at %wd\n", err, where);
            }
            /* (an unrolled loop is a main loop and a rest loop, or one
               of them for a constant trip count, or one entered between
               its copies) */
            _ut_seamed += (_ut_count(q, SLP_OP_SEAM) != 0);
            loops = _ut_count(q, SLP_OP_LOOP_BEGIN) - _ut_count(&c->work, SLP_OP_LOOP_BEGIN);
            if (loops < 0 || loops > nr || q->nr_args != p->nr_args)
                TEST_FUNCTION_FAIL("%wd loops unrolled into %wd more\n", nr, loops);
            if (!slp_randtest_equivalent(p, q, spec, state, 3))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("not equivalent\n");
            }
            /* the copies keep SLP_INS_EXACT (what unroll adds has not) */
            if (_ut_nr_exact(q) < _ut_nr_exact(&c->work))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("%wd exact instructions from %wd\n",
                        _ut_nr_exact(q), _ut_nr_exact(&c->work));
            }
        }

        _ut_p = _ut_q = NULL;
        slp_randtest_spec_clear(spec);
        slp_clear(q);
        slp_clear(p);
        slp_compiler_clear(c);
        gr_ctx_clear(ctx);
    }

    /* (some program must have had a loop to unroll) */
    if (nr_unrolled == 0)
        TEST_FUNCTION_FAIL("no random program unrolled\n");

    /* an add of n limbs is unrolled 4 times, with a rest loop unless 4
       divides mult (or the constant trip count), and a main loop unless
       the constant trip count is below 4; or, with enough registers, as
       one loop entered between its 4 copies (8: three pointers, a counter
       and four values at once); it adds as before for every n */
    {
        gr_ctx_t limb;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
        {
            int32_t min = (int32_t) n_randint(state, 10), mult = (int32_t) 1 << n_randint(state, 4);
            int64_t cn = -1, n;
            slp_t p, q;
            slong nr, loops, where;
            int rest, full, budget = _ut_budget(state), seamed;

            if (n_randint(state, 2))
                do
                    cn = mult * (int64_t) n_randint(state, 40 / mult + 1);
                while (cn < min);

            _ut_add_n(p, limb, min, mult, cn);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, 1, 4, budget, 0, &a);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("add_n: %wd loops unrolled, or invalid\n", nr);

            seamed = (_ut_count(q, SLP_OP_SEAM) != 0);
            _ut_seamed += seamed;
            rest = seamed ? 0 : (cn >= 0) ? (cn % 4 != 0) : (mult % 4 != 0);
            full = seamed || cn < 0 || cn >= 4;
            loops = _ut_count(q, SLP_OP_LOOP_BEGIN);
            if (seamed != (budget >= 8))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("add_n (budget %d): seamed %d\n", budget, seamed);
            }
            if ((seamed && _ut_count(q, SLP_OP_SEAM) != 3) || loops != rest + full || _ut_count(q, SLP_OP_ADC) != rest + 4 * full
                    || _ut_count(q, SLP_OP_LOAD) != 2 * (rest + 4 * full))
                TEST_FUNCTION_FAIL("add_n (min %d, mult %d, n %wd): %wd loops\n",
                        (int) min, (int) mult, (slong) cn, loops);

            for (n = min; n <= 40; n += 1)
            {
                ulong r[2][40], x[40], y[40];
                uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };
                slong j;

                if (n % mult != 0 || (cn >= 0 && n != cn))
                    continue;
                for (j = 0; j < 40; j++)
                {
                    x[j] = n_randtest(state);
                    y[j] = n_randtest(state);
                    r[0][j] = r[1][j] = n_randtest(state);
                }
                for (j = 0; j < 2; j++)
                {
                    void * args[4] = { r[j], x, y, &n };

                    if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("add_n: run failed\n");
                }
                if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || ret[0][0] != ret[1][0])
                    TEST_FUNCTION_FAIL("add_n (min %d, mult %d): differs at n = %wd\n",
                            (int) min, (int) mult, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        gr_ctx_clear(limb);
    }

    /* a carried word h = x + c is carried as x and c when that may be (see
       _ut_mul_1), and the multiply is as before for every n, with words
       all B - 1 at times (and small for an ASSUME) */
    {
        gr_ctx_t limb;
        int kind;

        slong seamed = 0;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
        {
            slp_t p, q;
            slong nr, where, j, carried;
            int64_t n = (int64_t) n_randint(state, 21), len = 24;
            ulong r[2][2][24], x[24], b;
            uint64_t ret[2] = { 0, 0 };
            int ones = (n_randint(state, 4) == 0);

            kind = (int) n_randint(state, 9);
            _ut_mul_1(p, limb, kind);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, 1, 4, _ut_budget(state), 0, &a);
            seamed += (_ut_count(q, SLP_OP_SEAM) != 0);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("mul_1 (kind %d): %wd loops unrolled, or invalid\n", kind, nr);
            }
            carried = 0;
            for (j = 0; j < q->nr_ins; j++)
                if (q->ins[j].op == SLP_OP_LOOP_BEGIN)
                    carried = FLINT_MAX(carried, q->ins[j].nr_in - 1);
            if ((carried == 2) != (kind == 0 || kind == 1 || kind == 3) || carried < 1)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("mul_1 (kind %d): %wd carried\n", kind, carried);
            }

            b = ones ? UWORD_MAX : n_randtest(state);
            for (j = 0; j < 24; j++)
            {
                x[j] = ones ? UWORD_MAX : n_randtest(state);
                r[0][0][j] = r[0][1][j] = n_randtest(state);
            }
            if (kind == 3)
            {
                b >>= 2;
                for (j = 0; j < 24; j++)
                    x[j] >>= 2;
            }
            memcpy(r[1], r[0], sizeof(r[0]));
            for (j = 0; j < 2; j++)
            {
                void * args[6] = { r[j][0], r[j][1], x, &n, &len, &b };

                if (slp_run(ret + j, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("mul_1 (kind %d): run failed\n", kind);
            }
            if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || ret[0] != ret[1])
            {
                _ut_print();
                TEST_FUNCTION_FAIL("mul_1 (kind %d): differs at n = %wd\n", kind, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        if (seamed == 0)
            TEST_FUNCTION_FAIL("mul_1: no loop entered between its copies\n");
        _ut_seamed += seamed;
        gr_ctx_clear(limb);
    }

    /* carries carried beside a word are merged into it when that may be
       (see _ut_addmul_c), and the sum is as before for every n, with words
       all B - 1 at times; or, for a target keeping two carries in its
       flags (adx), not merged if there are two, the loop then unrolled 8
       times (all its products made 8 times, or 9 with the rest) */
    {
        gr_ctx_t limb;
        int kind;

        slong nr_wide = 0;

        slong seamed = 0;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
        {
            slp_t p, q;
            slong nr, where, j, carried;
            int64_t n = (int64_t) n_randint(state, 21), len = 24;
            ulong r[2][2][24], x[24], b;
            uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };
            int ones = (n_randint(state, 3) == 0), adx = n_randint(state, 2), ncy = 0;

            kind = (int) n_randint(state, 12);
            _ut_addmul_c(p, limb, kind);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, adx ? 2 : 1, adx ? 8 : 4, _ut_budget(state), 0, &a);
            seamed += (_ut_count(q, SLP_OP_SEAM) != 0);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1c (kind %d): %wd loops unrolled, or invalid\n", kind, nr);
            }
            /* (never entered between its copies if its carries are merged) */
            if (!adx && kind <= 2 && _ut_count(q, SLP_OP_SEAM) != 0)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1c (kind %d): merged, and entered\n", kind);
            }
            carried = 0;
            for (j = 0; j < q->nr_ins; j++)
                if (q->ins[j].op == SLP_OP_LOOP_BEGIN)
                    carried = FLINT_MAX(carried, q->ins[j].nr_in - 1);
            for (j = 0; j < p->nr_ins; j++)
                if (p->ins[j].op == SLP_OP_LOOP_BEGIN)
                {
                    slong k;

                    for (k = 0; k + 1 < p->ins[j].nr_in; k++)
                        ncy += (p->vals[p->ins[j].out0 + 1 + k].type == SLP_CARRY);
                }
            if (!adx && (carried == 1) != (kind <= 2))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1c (kind %d): %wd carried\n", kind, carried);
            }
            nr_wide += (adx && ncy == 2);
            if (adx && ncy == 2 && (carried != 3 || _ut_count(q, SLP_OP_MULFULL) < 8))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1c (kind %d), two carries kept: %wd carried, %wd products\n",
                        kind, carried, _ut_count(q, SLP_OP_MULFULL));
            }

            b = ones ? UWORD_MAX : n_randtest(state);
            for (j = 0; j < 24; j++)
            {
                x[j] = ones ? UWORD_MAX : n_randtest(state);
                r[0][0][j] = ones ? UWORD_MAX : n_randtest(state);
                r[0][1][j] = ones ? UWORD_MAX : n_randtest(state);
            }
            memcpy(r[1], r[0], sizeof(r[0]));
            for (j = 0; j < 2; j++)
            {
                void * args[6] = { r[j][0], x, r[j][1], &n, &len, &b };

                if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("addmul_1c (kind %d): run failed\n", kind);
            }
            if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1c (kind %d): differs at n = %wd\n", kind, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        if (nr_wide == 0)
            TEST_FUNCTION_FAIL("addmul_1c: no loop with two carries kept\n");
        if (seamed == 0)
            TEST_FUNCTION_FAIL("addmul_1c: no loop entered between its copies\n");
        _ut_seamed += seamed;
        gr_ctx_clear(limb);
    }

    /* a carried word made by ADCs adding carries is split into them when
       the target keeps them all in its flags (see _ut_addmul): then
       carried as hi, c and c2, and unrolled 8 times (kind 0; kind 5 has
       a body too long for that, split in three); the sum is as before
       for every n, with words all B - 1 at times */
    {
        gr_ctx_t limb;
        slong nr_split = 0;

        slong seamed = 0;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
        {
            slp_t p, q;
            slong nr, where, j, carried, ncarried = 0;
            int64_t n = (int64_t) n_randint(state, 21), len = 24;
            ulong r[2][2][24], x[24], b;
            uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };
            int ones = (n_randint(state, 3) == 0), kind = (int) n_randint(state, 7);
            int carries = 1 + (int) n_randint(state, 3);
            int split = (kind == 0 && carries >= 2) ? 2 : (kind == 5 && carries >= 3) ? 3 : 0;

            _ut_addmul(p, limb, kind);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, carries, (carries >= 2) ? 8 : 4, _ut_budget(state), 0, &a);
            seamed += (_ut_count(q, SLP_OP_SEAM) != 0);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1 (kind %d): %wd loops unrolled, or invalid\n", kind, nr);
            }
            carried = 0;
            for (j = 0; j < q->nr_ins; j++)
                if (q->ins[j].op == SLP_OP_LOOP_BEGIN)
                {
                    slong k;

                    carried = FLINT_MAX(carried, q->ins[j].nr_in - 1);
                    for (k = 0; k + 1 < q->ins[j].nr_in; k++)
                        ncarried += (q->vals[q->ins[j].out0 + 1 + k].type == SLP_CARRY);
                }
            nr_split += (split != 0);
            if (split ? (carried != split + 1 || (split == 2 && _ut_count(q, SLP_OP_MULFULL) < 8))
                      : (carried != 1 || ncarried != 0))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1 (kind %d, %d carries): %wd carried, %wd products\n",
                        kind, carries, carried, _ut_count(q, SLP_OP_MULFULL));
            }

            b = ones ? UWORD_MAX : n_randtest(state);
            for (j = 0; j < 24; j++)
            {
                x[j] = ones ? UWORD_MAX : n_randtest(state);
                r[0][0][j] = ones ? UWORD_MAX : n_randtest(state);
                r[0][1][j] = ones ? UWORD_MAX : n_randtest(state);
            }
            memcpy(r[1], r[0], sizeof(r[0]));
            for (j = 0; j < 2; j++)
            {
                void * args[6] = { r[j][0], x, r[j][1], &n, &len, &b };

                if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("addmul_1 (kind %d): run failed\n", kind);
            }
            if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
            {
                _ut_print();
                TEST_FUNCTION_FAIL("addmul_1 (kind %d): differs at n = %wd\n", kind, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        if (nr_split == 0)
            TEST_FUNCTION_FAIL("addmul_1: none split\n");
        if (seamed == 0)
            TEST_FUNCTION_FAIL("addmul_1: no loop entered between its copies\n");
        _ut_seamed += seamed;
        gr_ctx_clear(limb);
    }

    /* sums of 2 to 4 words that nothing else reads are added up apart in the copies
       (see unroll.c): a loop entered between them then carries their words too, but
       for those that only carries go into, and in the copies of others the sum is
       only read after the last product; and they are as before for every n */
    {
        gr_ctx_t limb;
        slong nr_seen[2][2] = { { 0, 0 }, { 0, 0 } }, nr_turns = 0;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 400 * flint_test_multiplier(); iter++)
        {
            slp_t p, q;
            slong nr, where, j, k, ix = -1, last = -1, first = -1;
            int ones = (n_randint(state, 3) == 0);
            int m = 2 + (int) n_randint(state, 4), zeros = (int) n_randint(state, m - 1);
            int kind = (int) n_randint(state, 6), extra, seams, apart, carried, is;
            int64_t n = (int64_t) n_randint(state, 21);
            ulong r[2][6], x[20], b;
            void * args[4];

            int may = (int) n_randint(state, 2), turns, carries = 1 + (int) n_randint(state, 2);

            /* (the fact holds if the last word stays small) */
            if (kind == 4 && zeros == 0)
                m = 2;
            if (kind != 0 && m > 4)
                m = 4, zeros = FLINT_MIN(zeros, 2);
            extra = (kind == 2 || kind == 5);
            apart = (m <= 4 && (kind == 0 || kind == 4));

            _ut_sum(p, limb, m, zeros, kind, (int) n_randint(state, 32));
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, carries, 4, n_randint(state, 2) ? 32 : 0, may, &a);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("sum of %d words (kind %d): %wd loops unrolled, or invalid\n", m, kind, nr);
            }

            seams = (_ut_count(q, SLP_OP_SEAM) != 0);
            for (j = 0; j < q->nr_ins; j++)
            {
                if (q->ins[j].op == SLP_OP_LOOP_BEGIN)
                    ix = j;
                if (q->ins[j].op == SLP_OP_MULFULL)
                    last = j;
            }
            carried = q->ins[ix].nr_in - 1;
            /* (two chains in turns: the carry of each goes around the loop) */
            turns = (seams && may && carries == 2 && kind == 4 && m == 2);
            nr_turns += turns;
            for (j = 1, k = 0; j <= carried; j++)
                k += (q->vals[q->ins[ix].out0 + j].type == SLP_CARRY);
            if (k != 2 * turns || (turns && (_ut_count(q, SLP_OP_ADC) != 8 || carried != 4)))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("sum of two words: %d carried, %wd of them carries\n", carried, k);
            }
            if (seams)
                is = (carried > m + extra);
            else
            {
                /* (the first reader of the first word) */
                const slp_val h = q->ins[ix].out0 + 1;

                for (j = q->nr_ins - 1; j > ix; j--)
                    if ((q->ins[j].op == SLP_OP_ADC || q->ins[j].op == SLP_OP_XOR)
                            && (q->ins[j].in[0] == h || q->ins[j].in[1] == h))
                        first = j;
                is = (first > last);
            }
            nr_seen[seams][is]++;
            if (is != apart || (seams && carried != m + extra + (apart ? m - zeros : 0)))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("sum of %d words (%d of them 0, kind %d): %d carried, apart %d\n",
                        m, zeros, kind, carried, is);
            }

            /* (words all B - 1 at times, which carry out of the sum) */
            b = ones ? UWORD_MAX : n_randtest(state);
            for (j = 0; j < 20; j++)
                x[j] = ones ? UWORD_MAX : n_randtest(state);
            if (kind == 4 && m == 2)
            {
                b >>= 8;
                for (j = 0; j < 20; j++)
                    x[j] >>= 8;
            }
            for (j = 0; j < 6; j++)
                r[0][j] = r[1][j] = (kind == 4 && j == m - 1) ? 0 : n_randtest(state);
            for (j = 0; j < 2; j++)
            {
                args[0] = r[j]; args[1] = x; args[2] = &n; args[3] = &b;
                if (slp_run(NULL, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("sum of %d words (kind %d): run failed\n", m, kind);
            }
            if (memcmp(r[0], r[1], sizeof(r[0])) != 0)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("sum of %d words (kind %d): differs at n = %wd\n", m, kind, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        if (nr_seen[0][0] == 0 || nr_seen[0][1] == 0 || nr_seen[1][0] == 0 || nr_seen[1][1] == 0 || nr_turns == 0)
            TEST_FUNCTION_FAIL("sums of words: not all kinds seen\n");
        gr_ctx_clear(limb);
    }

    /* (some loop must have been entered between its copies) */
    /* a loop at sums of its index is unrolled too, if these are only indices, the sums
       being made once for each copy that sees none before it, and is as before */
    {
        gr_ctx_t limb;
        slong seen[2] = { 0, 0 };

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 400 * flint_test_multiplier(); iter++)
        {
            int kind = iter % 4, budget = n_randint(state, 2) ? 32 : _ut_budget(state), seamed, j;
            int64_t cn = n_randint(state, 2) ? -1 : (int64_t) n_randint(state, 30), n, o1, o2;
            slp_t p, q;
            slong nr, where, k;

            _ut_based(p, limb, kind, n_randint(state, 4), cn);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            if (slp_verify(&where, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("sums of the index (kind %d): invalid\n", kind);
            nr = _slp_unroll(q, p, 1, 4, budget, 0, &a);
            if (nr != (kind != 2) || (nr != 0 && slp_verify(&where, q) != SLP_SUCCESS))
                TEST_FUNCTION_FAIL("sums of the index (kind %d): %wd loops unrolled, or invalid\n", kind, nr);
            seamed = (_ut_count(q, SLP_OP_SEAM) != 0);
            _ut_seamed += seamed;
            seen[seamed] += (nr != 0);

            for (n = 0; n < 30 && nr != 0; n++)
            {
                ulong r[2][80], x[80], t[2][3];
                uint64_t ret[2][2];

                if (cn >= 0 && n != cn)
                    continue;
                o1 = n_randint(state, 50);
                o2 = n_randint(state, 50);
                for (k = 0; k < 80; k++)
                {
                    x[k] = n_randtest(state);
                    r[0][k] = r[1][k] = n_randtest(state);
                }
                for (j = 0; j < 2; j++)
                {
                    void * args[6] = { r[j], x, t[j], &n, &o1, &o2 };

                    if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("sums of the index (kind %d): run failed\n", kind);
                }
                if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || memcmp(t[0], t[1], sizeof(t[0])) != 0)
                    TEST_FUNCTION_FAIL("sums of the index (kind %d): differs at n = %wd\n", kind, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        if (seen[0] == 0 || seen[1] == 0)
            TEST_FUNCTION_FAIL("sums of the index: %wd loops with a rest, %wd entered between copies\n", seen[0], seen[1]);
        gr_ctx_clear(limb);
    }

    if (_ut_seamed == 0)
        TEST_FUNCTION_FAIL("no loop entered between its copies\n");

    _slp_arena_clear(&a);
    TEST_FUNCTION_END(state);
}
