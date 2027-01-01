/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "nmod.h"
#include "dfloat.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

/* the most iterations, 3 of the largest W tested, and the length of arrays */
#define MOST 48
#define LEN (4 * MOST + 40)

/* What the loops of _cut_program do, for i < n, on arrays r and a of limbs and
 * z of Z64, a permutation. */
enum
{
    /* these are cut */
    CUT_PLAIN,          /* r[i] = a[i] + a[i + 5] */
    CUT_INPLACE,        /* r[i] = r[i] a[i] */
    CUT_MULT,           /* CUT_PLAIN, for n a multiple of 4 */
    CUT_FROM,           /* r[i + n - 1] = a[2 i] */
    CUT_BACK,           /* r[n - i] = a[i - n + n] */
    CUT_GATHER,         /* r[i] = a[z[i]] */
    CUT_LOOP,           /* r[i] = sum of a[i + 2 j] for j < 3 */
    CUT_DO,             /* the same, by a do loop and with ifs */
    CUT_INNER,          /* for j < 3, marked if J: r[60 j + i] = a[i] + a[j] */
    CUT_INNER_J,
    CUT_OUTER,          /* for j < n, marked: r[4 i + 2 j] = a[i], if j < 2 */
    CUT_TWO,            /* CUT_PLAIN, and then r[i + 60] = r[i] */
    CUT_CONST,          /* CUT_PLAIN, for i < 70 */
    CUT_SUM,            /* s = s + a[i] */
    CUT_SUMS,           /* s = s + a[i] + a[i + 1], t = a[i] < 9 ? t : t xor a[i],
                           u = u - a[i] a[i + 1], and r[i] = a[i] */
    CUT_NR,

    /* and these are not */
    NOT_UNMARKED = CUT_NR,
    NOT_CARRIED,        /* s = 2 s + a[i] */
    NOT_PREFIX,         /* s = s + a[i], r[i] = s */
    NOT_MIXED,          /* s = s a[i] + a[i + 1] */
    NOT_CROSSED,        /* (s, t) = (t + a[i], s + a[i]) */
    NOT_ONCE,           /* s = a[i] < 9 ? a[i] : s + a[i] */
    NOT_FEW,            /* CUT_PLAIN, for i < 64 */
    NOT_LANES,          /* for i < 4, marked: CUT_PLAIN's loop to r[i + 4 j] */
    NOT_BLOCKS,         /* the same with the loops the other way around */
    NOT_STEPS,          /* r[2 i] = a[3 i] */
    NOT_DOWN,           /* r[n - i] = a[n - i] */
    NOT_COUNT,          /* r[i] = sum of a[j] for j < i */
    NOT_NR
};

static void
_cut_program(slp_t p, int what, gr_ctx_t ctx)
{
    slp_arr r, a, z;
    slp_val n, len, count, zero, one, two, three, v60, four, i, j, x, t, s, init, y[3] = { 0 };
    slp_loop l, m;
    slp_do h;
    slp_cond f;
    ulong o = 0;
    int nested = 0, mult = (what == CUT_MULT) ? 4 : 1, k;
    int nr_sums = (what == CUT_SUMS) ? 3 : (what == NOT_CROSSED) ? 2 : (what == CUT_SUM || what == NOT_CARRIED
            || what == NOT_PREFIX || what == NOT_MIXED || what == NOT_ONCE);

    slp_init(p, ctx);
    r = slp_inplace(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    z = slp_input(p, SLP_Z64);
    n = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, LEN);
    slp_arr_len(p, r, len);
    slp_arr_len(p, a, len);
    slp_arr_len(p, z, len);
    zero = slp_const_z64(p, 0);
    one = slp_const_z64(p, 1);
    two = slp_const_z64(p, 2);
    three = slp_const_z64(p, 3);
    four = slp_const_z64(p, 4);
    v60 = slp_const_z64(p, 60);
    init = slp_const_main(p, &o);
    count = (what == CUT_CONST) ? slp_const_z64(p, 70) : (what == NOT_FEW) ? slp_const_z64(p, 64) : n;
    slp_fit_length(p, 60, 60, 60);

    if (what == CUT_INNER || what == CUT_INNER_J || what == NOT_LANES)
    {
        m = slp_loop_begin(p, (what == NOT_LANES) ? four : n, 0, 1, 0, NULL);
        if (what != CUT_INNER)
            slp_loop_independent(p, m);
        nested = 1;
        j = slp_loop_index(m);
    }

    for (k = 0; k < nr_sums; k++)
        y[k] = slp_load(p, a, four, k);
    l = slp_loop_begin(p, count, 0, mult, nr_sums, y);
    if (what != NOT_UNMARKED)
        slp_loop_independent(p, l);
    i = slp_loop_index(l);

    switch (what)
    {
        case CUT_INPLACE:
            slp_store(p, r, i, 0, slp_mul(p, slp_load(p, r, i, 0), slp_load(p, a, i, 0)));
            break;
        case CUT_FROM:
            slp_store(p, r, slp_add(p, n, i), -1, slp_load(p, a, slp_mul_2exp(p, i, one), 0));
            break;
        case CUT_BACK:
            slp_store(p, r, slp_sub(p, n, i), 0, slp_load(p, a, slp_add(p, slp_sub(p, i, n), n), 0));
            break;
        case CUT_GATHER:
            slp_store(p, r, i, 0, slp_load(p, a, slp_load(p, z, i, 0), 0));
            break;
        case CUT_LOOP:
        case NOT_COUNT:
            m = slp_loop_begin(p, (what == NOT_COUNT) ? i : three, 0, 1, 1, &init);
            j = slp_loop_index(m);
            x = slp_load(p, a, (what == NOT_COUNT) ? j : slp_add(p, slp_mul(p, j, two), i), 0);
            x = slp_add(p, x, slp_loop_carried(m, 0));
            slp_loop_end(p, m, &x, &x);
            slp_store(p, r, i, 0, x);
            break;
        case CUT_DO:
            y[0] = init;
            y[1] = zero;
            h = slp_do_begin(p, 2, y);
            t = slp_do_carried(h, 1);
            x = slp_load(p, a, slp_add(p, i, slp_mul_2exp(p, t, one)), 0);
            s = slp_add(p, x, slp_do_carried(h, 0));
            f = slp_if(p, slp_lt(p, x, init), 1);
            slp_else(p, f, &x);
            slp_fi(p, f, &s, &x);
            y[0] = x;
            y[1] = slp_add(p, t, one);
            slp_do_end(p, h, slp_lt(p, y[1], three), y, y);
            slp_store(p, r, i, 0, y[0]);
            break;
        case CUT_INNER:
        case CUT_INNER_J:
            f = slp_if(p, slp_lt(p, j, three), 0);
            x = slp_add(p, slp_load(p, a, i, 0), slp_load(p, a, j, 0));
            slp_store(p, r, slp_add(p, slp_mul(p, j, v60), i), 0, x);
            slp_else(p, f, NULL);
            slp_fi(p, f, NULL, NULL);
            break;
        case CUT_OUTER:
        case NOT_BLOCKS:
            m = slp_loop_begin(p, (what == CUT_OUTER) ? n : four, 0, 1, 0, NULL);
            slp_loop_independent(p, m);
            j = slp_loop_index(m);
            if (what == CUT_OUTER)
            {
                f = slp_if(p, slp_lt(p, j, two), 0);
                j = slp_mul_2exp(p, j, one);
            }
            slp_store(p, r, slp_add(p, slp_mul_2exp(p, i, two), j), 0, slp_load(p, a, i, 0));
            if (what == CUT_OUTER)
            {
                slp_else(p, f, NULL);
                slp_fi(p, f, NULL, NULL);
            }
            slp_loop_end(p, m, NULL, NULL);
            break;
        case NOT_LANES:
            slp_store(p, r, slp_add(p, slp_mul_2exp(p, i, two), j), 0, slp_load(p, a, i, 0));
            break;
        case CUT_SUM:
        case NOT_CARRIED:
        case NOT_PREFIX:
        case NOT_MIXED:
            x = slp_load(p, a, i, 0);
            s = slp_loop_carried(l, 0);
            y[0] = (what == NOT_MIXED) ? slp_fma(p, s, x, slp_load(p, a, i, 1)) : slp_add(p, s, x);
            if (what == NOT_CARRIED)
                y[0] = slp_add(p, y[0], s);
            if (what == NOT_PREFIX)
                slp_store(p, r, i, 0, y[0]);
            break;
        case CUT_SUMS:
            x = slp_load(p, a, i, 0);
            t = slp_load(p, a, i, 1);
            y[0] = slp_add(p, t, slp_add(p, slp_loop_carried(l, 0), x));
            o = 9;
            f = slp_if(p, slp_lt(p, x, slp_const_main(p, &o)), 1);
            s = slp_loop_carried(l, 1);
            slp_else(p, f, &s);
            s = slp_xor(p, x, s);
            slp_fi(p, f, &s, y + 1);
            y[2] = slp_sub(p, slp_loop_carried(l, 2), slp_mul(p, x, t));
            slp_store(p, r, i, 0, x);
            break;
        case NOT_CROSSED:
            x = slp_load(p, a, i, 0);
            y[0] = slp_add(p, slp_loop_carried(l, 1), x);
            y[1] = slp_add(p, slp_loop_carried(l, 0), x);
            break;
        case NOT_ONCE:
            x = slp_load(p, a, i, 0);
            o = 9;
            f = slp_if(p, slp_lt(p, x, slp_const_main(p, &o)), 1);
            slp_else(p, f, &x);
            s = slp_add(p, slp_loop_carried(l, 0), x);
            slp_fi(p, f, &s, y);
            break;
        case NOT_DOWN:
            j = slp_sub(p, n, i);
            slp_store(p, r, j, 0, slp_load(p, a, j, 0));
            break;
        case NOT_STEPS:
            x = slp_load(p, a, slp_mul(p, i, three), 0);
            slp_store(p, r, slp_mul_2exp(p, i, one), 0, x);
            break;
        default:
            slp_store(p, r, i, 0, slp_add(p, slp_load(p, a, i, 0), slp_load(p, a, i, 5)));
    }

    slp_loop_end(p, l, y, y);
    if (nested)
        slp_loop_end(p, m, NULL, NULL);
    for (k = 0; k < nr_sums; k++)
        slp_store(p, r, zero, LEN - 1 - k, y[k]);
    if (what == CUT_TWO)
    {
        slp_fit_length(p, 10, 10, 0);
        l = slp_loop_begin(p, n, 0, 1, 0, NULL);
        slp_loop_independent(p, l);
        slp_store(p, r, slp_loop_index(l), 60, slp_load(p, r, slp_loop_index(l), 0));
        slp_loop_end(p, l, NULL, NULL);
    }
}

static slong
_cut_count(const slp_t p, slp_op_t op)
{
    slong ix, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        nr += (p->ins[ix].op == op);
    return nr;
}

typedef void (* _cut_boxed_fn)(uint64_t *, void * const *);

/* Random bodies: iteration i has the elements i + MOST k, k < NR_OWN, of r to
 * itself. */
#define NR_OWN 4
#define NR_POOL 10
#define NR_SUMS 3

typedef struct
{
    slp_ptr p;
    slp_arr r, a;
    slp_val i, n, step, zero, two;      /* (step is MOST) */
    slp_val pool[NR_POOL];              /* the values that may be used, */
    slong nr;                           /* and how many there are */
    slp_val s[NR_SUMS];                 /* sums carried by all loops, */
    int op[NR_SUMS], nr_s;              /* their ops, and how many */
}
cut_gen;

/* Updates sum k by x. */
static void
_cut_update(cut_gen * g, int k, slp_val x)
{
    slp_ptr p = g->p;
    slp_val s = g->s[k];

    slp_fit_length(p, 1, 1, 0);
    switch (g->op[k])
    {
        case 0: s = slp_add(p, s, x); break;
        case 1: s = slp_add(p, x, s); break;
        case 2: s = slp_sub(p, s, x); break;
        case 3: s = slp_fma(p, x, g->pool[0], s); break;
        case 4: s = slp_mul(p, s, x); break;
        case 5: s = slp_min(p, x, s); break;
        case 6: s = slp_max(p, s, x); break;
        case 7: s = slp_and(p, s, x); break;
        case 8: s = slp_or(p, s, x); break;
        default: s = slp_xor(p, x, s);
    }
    /* (of small integers in doubles, so exact in any order) */
    if (_slp_ctx_float(p->ctx))
        p->ins[p->nr_ins - 1].flags |= SLP_INS_REASSOC;
    g->s[k] = s;
}

static void
_cut_push(cut_gen * g, slp_val v)
{
    if (g->nr < NR_POOL)
        g->pool[g->nr++] = v;
    else
        g->pool[NR_POOL - 1] = v;
}

static void
_cut_block(cut_gen * g, int depth, flint_rand_t state)
{
    slp_ptr p = g->p;
    slong nr = 1 + n_randint(state, 5), k;

    for (k = 0; k < nr; k++)
    {
        slp_val x = g->pool[n_randint(state, g->nr)], y = g->pool[n_randint(state, g->nr)], i = g->i, last;
        int32_t off = MOST * (int32_t) n_randint(state, NR_OWN);
        slp_val u[1 + NR_SUMS], was[NR_SUMS];
        slong nr0 = g->nr;
        slp_loop l;
        slp_cond f;
        int j;

        memcpy(was, g->s, sizeof(was));
        if (g->nr_s != 0 && n_randint(state, 2))
            _cut_update(g, n_randint(state, g->nr_s), x);

        slp_fit_length(p, 8, 8, 0);
        if (off != 0 && n_randint(state, 3) == 0)
        {
            i = slp_add(p, i, g->step);
            off -= MOST;
        }

        switch (n_randint(state, (depth < 2) ? 9 : 6))
        {
            case 0:
            case 1: _cut_push(g, slp_add(p, x, y)); break;
            case 2: _cut_push(g, slp_load(p, n_randint(state, 3) ? g->r : g->a, i, off)); break;
            case 3:
            case 4: slp_store(p, g->r, i, off, x); break;
            /* (what all iterations have in common) */
            case 5: _cut_push(g, slp_load(p, g->a, g->n, off)); break;
            /* (what is made in an arm or a loop is not seen after it) */
            case 6:
            case 7:
                f = slp_if(p, slp_lt(p, x, y), 1 + g->nr_s);
                last = g->pool[NR_POOL - 1];
                memcpy(was, g->s, sizeof(was));
                _cut_block(g, depth + 1, state);
                u[0] = g->pool[n_randint(state, g->nr)];
                memcpy(u + 1, g->s, sizeof(was));
                g->nr = nr0;
                g->pool[NR_POOL - 1] = last;
                slp_fit_length(p, 3, 3 + NR_SUMS, 20);
                slp_else(p, f, u);
                memcpy(g->s, was, sizeof(was));
                if (g->nr_s != 0 && n_randint(state, 2))
                    _cut_update(g, n_randint(state, g->nr_s), y);
                u[0] = x;
                memcpy(u + 1, g->s, sizeof(was));
                slp_fit_length(p, 1, 1 + NR_SUMS, 10);
                slp_fi(p, f, u, u);
                memcpy(g->s, u + 1, sizeof(was));
                _cut_push(g, u[0]);
                break;
            default:
                u[0] = x;
                memcpy(u + 1, g->s, sizeof(was));
                slp_fit_length(p, 1, 2 + NR_SUMS, 10);
                l = slp_loop_begin(p, g->two, 0, 1, 1 + g->nr_s, u);
                last = g->pool[NR_POOL - 1];
                _cut_push(g, slp_loop_carried(l, 0));
                for (j = 0; j < g->nr_s; j++)
                    g->s[j] = slp_loop_carried(l, 1 + j);
                _cut_block(g, depth + 1, state);
                u[0] = g->pool[n_randint(state, g->nr)];
                memcpy(u + 1, g->s, sizeof(was));
                g->nr = nr0;
                g->pool[NR_POOL - 1] = last;
                slp_fit_length(p, 1, 1 + NR_SUMS, 10);
                slp_loop_end(p, l, u, u);
                memcpy(g->s, u + 1, sizeof(was));
                _cut_push(g, u[0]);
        }
    }
}

/* A random program, cut into pieces of w, then simplified, widened and
 * compiled, for all counts up to 9 w, or MOST.  Returns whether it was widened. */
static int
_cut_random(slp_compiler_t c, gr_ctx_t ctx, int w, slp_arena_ptr a, flint_rand_t state)
{
    cut_gen g;
    slp_t p, q[3];
    slp_val len;
    slp_loop l;
    slp_code_t f;
    slong where, j;
    int64_t n;
    int k, v, few, min, wide, compiled, masks = n_randint(state, 3), limb = _slp_ctx_limb(ctx);

    slp_init(p, ctx);
    for (k = 0; k < 3; k++)
        slp_init(q[k], ctx);
    slp_code_init(f);

    g.p = p;
    g.r = slp_inplace(p, SLP_MAIN);
    g.a = slp_input(p, SLP_MAIN);
    g.n = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, LEN);
    g.step = slp_const_z64(p, MOST);
    g.zero = slp_const_z64(p, 0);
    g.two = slp_const_z64(p, 2);
    slp_arr_len(p, g.r, len);
    slp_arr_len(p, g.a, len);
    slp_fit_length(p, 20, 20, 20);
    /* (sums, all of them updated at least once) */
    g.nr_s = n_randint(state, NR_SUMS + 1);
    memset(g.s, 0, sizeof(g.s));
    for (k = 0; k < g.nr_s; k++)
    {
        g.op[k] = n_randint(state, limb ? 10 : 6);
        if (!limb && g.op[k] == 4)
            g.op[k] = 6;
        g.s[k] = slp_load(p, g.a, g.zero, LEN - 1 - k);
    }
    /* (at least w times, or any) */
    min = n_randint(state, 2) ? w : 0;
    l = slp_loop_begin(p, g.n, min, 1, g.nr_s, g.s);
    slp_loop_independent(p, l);
    g.i = slp_loop_index(l);
    for (k = 0; k < g.nr_s; k++)
        g.s[k] = slp_loop_carried(l, k);
    g.pool[0] = slp_load(p, g.a, g.i, 0);
    g.pool[1] = slp_load(p, g.r, g.i, MOST);
    g.nr = 2;
    g.pool[NR_POOL - 1] = g.pool[0];
    _cut_block(&g, 0, state);
    for (k = 0; k < g.nr_s; k++)
        _cut_update(&g, k, g.pool[n_randint(state, g.nr)]);
    slp_fit_length(p, 1 + NR_SUMS, NR_SUMS, 10);
    slp_loop_end(p, l, g.s, g.s);
    for (k = 0; k < g.nr_s; k++)
        slp_store(p, g.r, g.zero, LEN - 1 - k, g.s[k]);
    if (slp_verify(&where, p) != SLP_SUCCESS)
        flint_throw(FLINT_TEST_FAIL, "random program not valid, at %wd\n", where);

    _slp_arena_reset(a);
    v = (n_randint(state, 3) == 0) ? 0 : 1 << n_randint(state, FLINT_BIT_COUNT((ulong) w) - 1);
    v = (v < 2) ? 0 : v;
    few = n_randint(state, 2) ? 0 : n_randint(state, 2 * w + 2);
    if (_slp_cut(q[0], p, w, v, masks, few, a) != 1)
        flint_throw(FLINT_TEST_FAIL, "random program not cut\n");
    slp_simplify(q[1], q[0]);
    slp_dce(q[1], q[1]);
    _slp_arena_reset(a);
    wide = (_slp_widen(q[2], q[1], NULL, 1 << n_randint(state, 5), masks, a) != 0);
    compiled = (slp_compile(f, c, wide ? q[2] : q[1], NULL) == SLP_SUCCESS);

    /* (so many that wide pieces are made where nothing is said of n) */
    for (n = min; n <= FLINT_MIN(MOST, 9 * w); n++)
    {
        /* (small integers, in limbs or doubles) */
        ulong r[5][LEN], b[LEN];

        for (j = 0; j < LEN; j++)
        {
            ulong x = n_randint(state, 20), y = n_randint(state, 20);
            double d = x, e = y;

            if (!limb)
            {
                memcpy(&x, &d, sizeof(double));
                memcpy(&y, &e, sizeof(double));
            }
            b[j] = x;
            for (k = 0; k < 5; k++)
                r[k][j] = y;
        }

        for (k = 0; k < 4 + compiled; k++)
        {
            void * args[3];
            slp_srcptr s = (k == 0) ? p : q[(k < 4) ? k - 1 : 0];

            if (k == 3 && !wide)
                continue;
            args[0] = r[k];
            args[1] = b;
            args[2] = &n;
            if (k < 4 && slp_verify(&where, s) != SLP_SUCCESS)
            {
                slp_print(s);
                flint_throw(FLINT_TEST_FAIL, "random program (%d) not valid, at %wd\n", k, where);
            }
            if (k == 4)
                ((_cut_boxed_fn) f->boxed)(NULL, args);
            else if (slp_run(NULL, s, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "random program (%d): status\n", k);
            if (memcmp(r[k], r[0], sizeof(r[0])) != 0)
            {
                slp_print(p);
                slp_print(s);
                flint_throw(FLINT_TEST_FAIL, "random program (%d), pieces of %d, n = %wd\n", k, w, (slong) n);
            }
        }
    }

    slp_code_clear(f);
    slp_clear(p);
    for (k = 0; k < 3; k++)
        slp_clear(q[k]);
    return wide;
}

/* What slp_loop_expect says is kept, with the mark, by itself and by the passes,
 * and passed on to the pieces and the rest. */
static void
_cut_expect(gr_ctx_t ctx, slp_arena_ptr a)
{
    static const double n[] = { 0, 0.3, 0.5, 1, 1.5, 3, 7.5, 16, 17, 64, 65, 100, 1000.5, 1024, 20000, 1e6, 3e9, 1e11, 1e300 };
    slp_t p, q[3];
    slong i, ix;
    int k, w, whole;

    /* the numbers that are kept go up, and are kept as they are */
    slp_init(p, ctx);
    slp_fit_length(p, 2, 2, 0);
    {
        slp_loop l = slp_loop_begin(p, slp_const_z64(p, 1), 0, 1, 0, NULL);

        for (k = 1; k < 128; k++)
        {
            slp_loop_expect(p, l, _slp_expect_value(k));
            if (!(_slp_expect_value(k) > _slp_expect_value(k - 1)) || p->ins[0].flags != k)
                flint_throw(FLINT_TEST_FAIL, "expected %f, kept as %d, not %d\n", _slp_expect_value(k),
                        (int) p->ins[0].flags, k);
        }
    }
    slp_clear(p);

    for (i = 0; i < (slong) (sizeof(n) / sizeof(n[0])); i++)
    for (whole = 0; whole < 2; whole++)
    {
        double y, z = FLINT_MIN(FLINT_MAX(n[i], 9 / 32.0), 12884901888.0), off = (z <= 64) ? 1.07 : (z <= 1024) ? 1.12 : 1.23;
        slp_arr r, x;
        slp_val len;
        slp_loop l;

        slp_init(p, ctx);
        for (k = 0; k < 3; k++)
            slp_init(q[k], ctx);
        slp_fit_length(p, 10, 10, 0);
        r = slp_output(p, SLP_MAIN);
        x = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, len);
        slp_arr_len(p, x, len);
        l = slp_loop_begin(p, len, 0, whole ? 64 : 1, 0, NULL);
        if (_slp_loop_expected(p->ins) != 0)
            flint_throw(FLINT_TEST_FAIL, "expected before anything is said\n");
        slp_loop_expect(p, l, 5);
        slp_loop_independent(p, l);
        slp_loop_expect(p, l, n[i]);
        slp_store(p, r, l.index, 0, slp_load(p, x, l.index, 0));
        slp_loop_end(p, l, NULL, NULL);

        y = _slp_loop_expected(p->ins);
        if (!(p->ins[0].flags & SLP_INS_INDEPENDENT) || slp_verify(NULL, p) != SLP_SUCCESS
                || !(y >= z / off && y <= z * off) || (n[i] >= 1 && n[i] <= 16 && y != n[i]))
            flint_throw(FLINT_TEST_FAIL, "expected %f, kept as %f\n", n[i], y);

        slp_simplify(q[0], p);
        slp_dce(q[1], q[0]);
        if (q[0]->ins[0].flags != p->ins[0].flags || q[1]->ins[0].flags != p->ins[0].flags)
            flint_throw(FLINT_TEST_FAIL, "expected %f: not kept\n", n[i]);

        /* the iterations of the pieces and the rest are as many */
        for (w = 2; w <= 64; w *= 2)
        {
            double pieces = 0, rest = 0;

            _slp_arena_reset(a);
            _slp_reset(q[2], ctx);
            _slp_cut(q[2], q[1], w, 0, 0, 0, a);
            for (ix = 0, k = 0; ix < q[2]->nr_ins; ix++)
                if (q[2]->ins[ix].op == SLP_OP_LOOP_BEGIN)
                {
                    if (k == 0) pieces = _slp_loop_expected(q[2]->ins + ix);
                    if (k == 2) rest = _slp_loop_expected(q[2]->ins + ix);
                    k++;
                }
            z = w * pieces + rest;
            if (k != 3 - whole || !(rest <= 1.07 * ((y < w) ? FLINT_MIN(y, w - 1) : (w - 1) / 2.0)) || !(z >= 0.9 * y)
                    || !(z <= 1.1 * y + 0.3 * w) || (!whole && !(rest > 0)))
                flint_throw(FLINT_TEST_FAIL, "expected %f: %f pieces of %d and %f\n", y, pieces, w, rest);
        }

        slp_clear(p);
        for (k = 0; k < 3; k++)
            slp_clear(q[k]);
    }
}

/* The pieces of a sum are only come to if there are any, unless the loop is known
 * to run W times.  All are right for any count, also within a loop that passes
 * the sum on. */
static void
_cut_check(slp_compiler_t c, gr_ctx_t ctx, slp_arena_ptr a)
{
    int kind, w;

    for (kind = 0; kind < 3; kind++)
    for (w = 4; w <= 16; w *= 2)
    {
        slp_t p, q;
        slp_code_t f;
        slp_arr r, x;
        slp_val n, len, zero, s, t;
        slp_loop l, m;
        ulong y[LEN], b[LEN], sum;
        int64_t i, j;
        slong ifs;

        slp_init(p, ctx);
        slp_init(q, ctx);
        r = slp_inplace(p, SLP_MAIN);
        x = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        zero = slp_const_z64(p, 0);
        len = slp_const_z64(p, LEN);
        slp_arr_len(p, r, len);
        slp_arr_len(p, x, len);
        slp_fit_length(p, 20, 20, 20);
        s = slp_load(p, r, zero, 0);
        if (kind == 1)
        {
            m = slp_loop_begin(p, slp_const_z64(p, 100), 0, 1, 1, &s);
            slp_loop_independent(p, m);
            s = slp_loop_carried(m, 0);
        }
        l = slp_loop_begin(p, n, (kind == 2) ? 16 : 0, 1, 1, &s);
        slp_loop_independent(p, l);
        t = slp_add(p, slp_loop_carried(l, 0), slp_load(p, x, slp_loop_index(l), 0));
        slp_loop_end(p, l, &t, &s);
        if (kind == 1)
            slp_loop_end(p, m, &s, &s);
        slp_store(p, r, zero, 0, s);
        if (slp_verify(NULL, p) != SLP_SUCCESS)
            flint_throw(FLINT_TEST_FAIL, "sum %d not valid\n", kind);

        _slp_arena_reset(a);
        if (_slp_cut(q, p, w, (w > 4) ? 4 : 0, 0, 0, a) != 1 || slp_verify(NULL, q) != SLP_SUCCESS)
            flint_throw(FLINT_TEST_FAIL, "sum %d, pieces of %d: not cut\n", kind, w);
        ifs = _cut_count(q, SLP_OP_IF);
        if (ifs != ((kind == 2) ? 0 : 1 + (w > 4)))
            flint_throw(FLINT_TEST_FAIL, "sum %d, pieces of %d: %wd ifs\n", kind, w, ifs);

        slp_code_init(f);
        if (slp_compile(f, c, p, NULL) == SLP_SUCCESS)
            for (i = (kind == 2) ? 16 : 0; i <= MOST; i++)
            {
                void * args[3];

                for (j = 0, sum = 0; j < LEN; j++)
                {
                    b[j] = UWORD(0x9e3779b97f4a7c15) * (ulong) (j + 1);
                    sum += (j < i) ? b[j] : 0;
                }
                sum = 5 + ((kind == 1) ? 100 * sum : sum);
                args[0] = y;
                args[1] = b;
                args[2] = &i;
                y[0] = 5;
                if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || y[0] != sum)
                    flint_throw(FLINT_TEST_FAIL, "sum %d of %wd: wrong when run\n", kind, (slong) i);
                y[0] = 5;
                ((_cut_boxed_fn) f->boxed)(NULL, args);
                if (y[0] != sum)
                    flint_throw(FLINT_TEST_FAIL, "sum %d of %wd: wrong when compiled\n", kind, (slong) i);
            }
        slp_code_clear(f);
        slp_clear(p);
        slp_clear(q);
    }
}

/* slp_compile, for r[i] = a[i] r[i] + a[i] over the ring of ctx, of elements of
 * size bytes: with vectors by default (if the host has them), without if few
 * iterations are expected, and right for any count. */
static void
_cut_compile(slp_compiler_t c, gr_ctx_t ctx, slong size, flint_rand_t state)
{
    unsigned char r[2][8 * LEN], a[8 * LEN];
    slong i;
    int64_t n;
    int k, j, wide;

    /* (0: nothing said, 1: once, 2: a multiple of 16) */
    for (k = 0; k < 3; k++)
    {
        slp_t p;
        slp_code_t f;
        slp_arr y, x;
        slp_val len, u, v;
        slp_loop l;

        slp_init(p, ctx);
        slp_code_init(f);
        slp_fit_length(p, 10, 10, 0);
        y = slp_inplace(p, SLP_MAIN);
        x = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, y, len);
        slp_arr_len(p, x, len);
        l = slp_loop_begin(p, len, 0, (k == 2) ? 16 : 1, 0, NULL);
        slp_loop_independent(p, l);
        if (k == 1)
            slp_loop_expect(p, l, 1);
        u = slp_load(p, x, l.index, 0);
        v = slp_load(p, y, l.index, 0);
        slp_store(p, y, l.index, 0, slp_add(p, slp_mul(p, u, v), u));
        slp_loop_end(p, l, NULL, NULL);

        slp_compiler_optimize(c, p);
        GR_MUST_SUCCEED(_slp_compiler_widen(c, &c->host, 0));
        for (i = 0, wide = 0; i < c->work.nr_vals; i++)
            wide |= (c->work.vals[i].lanes > 1);
        if (_slp_backend(c->host.arch)->lanes(&c->host, _slp_ctx_float(c->work.ctx), 32, SLP_OP_BROADCAST) > 1
                && c->host.arch == SLP_ARCH_ARM64 && wide != (k != 1))
            flint_throw(FLINT_TEST_FAIL, "loop %d of elements of %wd bytes: vectors %d\n", k, size, wide);

        if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
            flint_throw(FLINT_TEST_FAIL, "loop %d not compiled\n", k);

        for (n = 0; n <= LEN; n += (k == 2) ? 16 : 1)
        {
            for (i = 0; i < LEN; i++)
                for (j = 0; j < 2; j++)
                {
                    unsigned char * z = (j ? a : r[0]) + size * i;
                    ulong t = n_randint(state, 1000);

                    if (_slp_ctx_float(ctx) == 64) *(double *) z = (double) t;
                    else if (_slp_ctx_float(ctx) == 32) *(float *) z = (float) t;
                    else if (size == 4) *(uint32_t *) z = (uint32_t) t;
                    else *(uint64_t *) z = t;
                }
            memcpy(r[1], r[0], sizeof(r[0]));
            for (j = 0; j < 2; j++)
            {
                void * args[3];

                args[0] = r[j];
                args[1] = a;
                args[2] = &n;
                if (j == 1)
                    ((_cut_boxed_fn) f->boxed)(NULL, args);
                else if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    flint_throw(FLINT_TEST_FAIL, "loop %d: status\n", k);
            }
            if (memcmp(r[0], r[1], size * LEN) != 0)
                flint_throw(FLINT_TEST_FAIL, "loop %d of elements of %wd bytes, n = %wd\n", k, size, (slong) n);
        }

        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        slp_code_clear(f);
        slp_clear(p);
    }
}

/* Loops over Z/nZ are widened before they are lowered: r[i] = a[i] is said to
 * be s ? f(r[i]) : g(r[i]), with ops that neither fail there nor are known on
 * limbs, is one on vectors, on limbs of 32 bits.  The elements of the ring have e
 * bits, and those of r and a wr and wa in memory. */
static void
_cut_arms(slp_compiler_t c, ulong m, int e, int wr, int wa, flint_rand_t state)
{
    unsigned char r[2][4 * LEN], a[4 * LEN];
    gr_ctx_t ctx;
    slp_t p;
    slp_code_t f;
    slp_arr y, x;
    slp_val len, u, v, z, k3;
    slp_loop l;
    slp_cond cond;
    slong i;
    int64_t n;
    int j, wide = 0, nr_if = 0;

    if (e == 32) GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, (unsigned int) m));
    else gr_ctx_init_nmod(ctx, m);
    slp_init(p, ctx);
    slp_code_init(f);
    slp_fit_length(p, 20, 20, 0);
    y = slp_inplace(p, SLP_MAIN);
    x = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, y, len);
    slp_arr_len(p, x, len);
    GR_MUST_SUCCEED(slp_arr_word(p, y, wr));
    GR_MUST_SUCCEED(slp_arr_word(p, x, wa));
    k3 = slp_const_z64(p, 3);
    l = slp_loop_begin(p, len, 0, 1, 0, NULL);
    slp_loop_independent(p, l);
    u = slp_load(p, x, l.index, 0);
    v = slp_load(p, y, l.index, 0);
    cond = slp_if(p, slp_eq(p, u, v), 1);
    z = slp_fma(p, u, v, slp_neg(p, slp_mul_2exp(p, v, k3)));
    slp_else(p, cond, &z);
    z = slp_sub(p, slp_sqr(p, u), (m % 2) ? slp_div_2exp(p, v, k3) : v);
    slp_fi(p, cond, &z, &z);
    slp_store(p, y, l.index, 0, z);
    slp_loop_end(p, l, NULL, NULL);
    GR_MUST_SUCCEED(slp_verify(NULL, p));

    slp_compiler_optimize(c, p);
    GR_MUST_SUCCEED(_slp_compiler_widen(c, &c->host, 0));
    for (i = 0; i < c->work.nr_vals; i++)
        wide |= (c->work.vals[i].lanes > 1);
    for (i = 0; i < c->work.nr_ins; i++)
        nr_if += (c->work.ins[i].op == SLP_OP_IF);
    if ((c->host.arch == SLP_ARCH_ARM64 && !wide && m <= UINT32_MAX)
            || (wide && _slp_ctx_limb(c->work.ctx) != ((m <= UINT32_MAX) ? 32 : 64)))
        flint_throw(FLINT_TEST_FAIL, "arms mod %wu: vectors or none, %d ifs\n", m, nr_if);

    /* p and what it was widened to, run; then p and its code */
    for (i = 0; i < 2 * (LEN + 1); i++)
    {
        const slp_struct * q = (i <= LEN) ? &c->work : NULL;
        slong h;

        n = i % (LEN + 1);
        if (i == LEN + 1)
            GR_MUST_SUCCEED(slp_compile(f, c, p, NULL));
        for (h = 0; h < LEN; h++)
        {
            ulong t = n_randint(state, m);

            _slp_word_set(a + h * (wa / 8), t, wa / 8);
            t = n_randint(state, 2) ? t : n_randint(state, m);
            _slp_word_set(r[0] + h * (wr / 8), t, wr / 8);
            _slp_word_set(r[1] + h * (wr / 8), t, wr / 8);
        }
        for (j = 0; j < 2; j++)
        {
            void * args[3];

            args[0] = r[j];
            args[1] = a;
            args[2] = &n;
            if (j == 1 && q == NULL)
                ((_cut_boxed_fn) f->boxed)(NULL, args);
            else if (slp_run(NULL, (j == 1) ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "arms mod %wu: status\n", m);
        }
        if (memcmp(r[0], r[1], LEN * (wr / 8)) != 0)
            flint_throw(FLINT_TEST_FAIL, "arms mod %wu, of %d and %d bits, n = %wd, %s\n", m, wr, wa, (slong) n,
                    (q != NULL) ? "widened" : "compiled");
    }

    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    slp_code_clear(f);
    slp_clear(p);
    gr_ctx_clear(ctx);
}

/* Sums over the ring of ctx (limbs, Z/nZ, or floats), of elements of size bytes, by
 * slp_compile: kind 0: s + a[i] b[i]; 1: s - a[i] b[i] + a[i]; 2: s a[i]; and of
 * limbs, 3: the least and the most of a[i], with 0; 4: the xor of a[i] and the
 * and of b[i].  With vectors if the host has them, if they are said to be worth
 * it, and right for any count.  The sums and products of floats, which are exact
 * here, are only on vectors if fp allows it.  If word is not 0, the elements of
 * a and b, of Z/nZ, have so many bits in memory; and if size is 4, where the ring
 * has elements of 8, the four sums have 32. */
static void
_cut_sums(slp_compiler_t c, gr_ctx_t ctx, slong size, int word, int kind, uint32_t fp, flint_rand_t state)
{
    unsigned char a[2][8 * LEN], r[2][8 * 4];
    int flt = _slp_ctx_float(ctx), nr = (kind < 3) ? 1 : (kind == 3) ? 3 - (flt && !fp) : 2, k, wide = 0;
    slp_opts_struct opts = { NULL, 0 };
    ulong m = (_slp_ctx_nmod(ctx) != 0) ? NMOD_CTX(ctx).n : 0;
    slp_t p;
    slp_code_t f;
    slp_arr x[2], y;
    slp_val len, zero, s[3], u, v;
    slp_loop l;
    slong i;
    int64_t n;

    slp_init(p, ctx);
    slp_code_init(f);
    slp_fit_length(p, 20, 20, 20);
    y = slp_inplace(p, SLP_MAIN);
    x[0] = slp_input(p, SLP_MAIN);
    x[1] = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, y, slp_const_z64(p, 4));
    slp_arr_len(p, x[0], len);
    slp_arr_len(p, x[1], len);
    for (k = 0; k < 2 && word != 0; k++)
        GR_MUST_SUCCEED(slp_arr_word(p, x[k], word));
    if (size == 4 && _slp_ctx_nmod(ctx) == 64)
        GR_MUST_SUCCEED(slp_arr_word(p, y, 32));
    zero = slp_const_z64(p, 0);
    for (k = 0; k < nr; k++)
        s[k] = slp_load(p, y, zero, k);
    l = slp_loop_begin(p, len, 0, 1, nr, s);
    slp_loop_independent(p, l);
    slp_loop_expect(p, l, 1000);
    for (k = 0; k < nr; k++)
        s[k] = slp_loop_carried(l, k);
    u = slp_load(p, x[0], l.index, 0);
    v = slp_load(p, x[1], l.index, 0);
    if (kind == 0 || nr == 3)
        s[nr - 1] = slp_fma(p, u, v, s[nr - 1]);
    if (kind == 1)
        s[0] = slp_add(p, slp_sub(p, s[0], slp_mul(p, u, v)), u);
    if (kind == 2)
        s[0] = slp_mul(p, s[0], u);
    if (kind == 3)
    {
        s[0] = slp_min(p, s[0], u);
        s[1] = slp_max(p, s[1], u);
    }
    if (kind == 4)
    {
        s[0] = slp_xor(p, s[0], u);
        s[1] = slp_and(p, s[1], v);
    }
    slp_loop_end(p, l, s, s);
    for (k = 0; k < nr; k++)
        slp_store(p, y, zero, k, s[k]);
    GR_MUST_SUCCEED(slp_verify(NULL, p));

    memset(&opts, 0, sizeof(opts));
    opts.fp = fp;
    _slp_compiler_optimize(c, p, fp);
    GR_MUST_SUCCEED(_slp_compiler_widen(c, &c->host, fp));
    for (i = 0; i < c->work.nr_vals; i++)
        wide |= (c->work.vals[i].lanes > 1);
    if ((size == 4 || flt) && c->host.arch == SLP_ARCH_ARM64 && wide != (!flt || fp || kind == 3))
        flint_throw(FLINT_TEST_FAIL, "sum %d mod %wu, floats of %d bits: vectors %d\n", kind, m, flt, wide);

    GR_MUST_SUCCEED(slp_compile(f, c, p, &opts));
    for (n = 0; n <= LEN; n++)
    {
        for (k = 0; k < 2; k++)
            for (i = 0; i < LEN + (k == 0 ? 4 : 0); i++)
            {
                /* (large ones, for sums that are reduced late; and few zeros) */
                ulong t = n_randint(state, 3) ? n_randlimb(state) : ~n_randint(state, 3);
                unsigned char * z = (i < LEN) ? a[k] : r[0];

                if (m != 0)
                    t = n_randint(state, 3) ? t % m : m - 1;
                if (kind == 4 && k == 1)
                    t |= n_randlimb(state) | n_randlimb(state);
                if (flt)
                {
                    /* (with -0; and the factors of a product powers of 2) */
                    double d = (double) (t % 20) - 10;

                    if (kind == 2 && i < LEN)
                        d = ldexp((t & 4) ? 1.0 : -1.0, (int) (t % 3) - 1);
                    if (d == 0 && (t & 1024))
                        d = -d;
                    /* (now and then, where they stay what they are) */
                    if (kind == 3 && nr == 2 && n % 4 == 0 && t % 64 == 0)
                        d = (t & 1024) ? NAN : (t & 2048) ? INFINITY : -INFINITY;
                    if (flt == 64) ((double *) z)[i % LEN] = d;
                    else ((float *) z)[i % LEN] = (float) d;
                }
                else if (word != 0 && i < LEN) _slp_word_set(z + i * (word / 8), t, word / 8);
                else if (size == 4) ((uint32_t *) z)[i % LEN] = (uint32_t) t;
                else ((uint64_t *) z)[i % LEN] = t;
            }
        memcpy(r[1], r[0], sizeof(r[0]));
        for (k = 0; k < 2; k++)
        {
            void * args[4];

            args[0] = r[k];
            args[1] = a[0];
            args[2] = a[1];
            args[3] = &n;
            if (k == 1)
                ((_cut_boxed_fn) f->boxed)(NULL, args);
            else if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "sum %d mod %wu: status\n", kind, m);
        }
        for (k = 0; k < nr; k++)
        {
            const unsigned char * u0 = r[0] + size * k, * u1 = r[1] + size * k;

            /* (any NaN is as good) */
            if (flt == 64 && isnan(*(const double *) u0) && isnan(*(const double *) u1))
                continue;
            if (flt == 32 && isnan(*(const float *) u0) && isnan(*(const float *) u1))
                continue;
            if (memcmp(u0, u1, size) != 0)
                break;
        }
        if (k < nr)
            flint_throw(FLINT_TEST_FAIL, "sum %d mod %wu, n = %wd\n", kind, m, (slong) n);
    }

    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    slp_code_clear(f);
    slp_clear(p);
}

/* The rest of a loop of n floats (r[i] = a[i] b[i] and the sum of these) is done under
 * a mask where the target has them, else one by one. */
static void
_cut_masked(slp_compiler_t c)
{
    slp_target_struct t;
    slp_opts_struct opts = { NULL, SLP_FP_REASSOC | SLP_FP_CONTRACT, SLP_OBJECTIVE_DEFAULT };
    gr_ctx_t ctx;
    int evex;

    gr_ctx_init_ffloat(ctx);
    opts.target = &t;
    for (evex = 0; evex < 2; evex++)
    {
        slp_t p;
        slp_code_t f;
        slp_arr r, a, b;
        slp_val n, zero, s, x;
        slp_loop l;
        slong k, nr = 0, nr_store = 0, nr_single = 0;

        memset(&t, 0, sizeof(t));
        t.arch = SLP_ARCH_X86_64;
        t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | (evex ? SLP_X86_EVEX : 0);
        t.vector_bits = 256;

        slp_init(p, ctx);
        r = slp_output(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, n);
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        zero = slp_const_z64(p, 0);
        slp_fit_length(p, 20, 20, 20);
        s = slp_load(p, a, zero, 0);
        l = slp_loop_begin(p, n, 1, 1, 1, &s);
        slp_loop_independent(p, l);
        /* (else fewer than some n are done by scalars) */
        slp_loop_expect(p, l, 64);
        x = slp_mul(p, slp_load(p, a, slp_loop_index(l), 0), slp_load(p, b, slp_loop_index(l), 0));
        slp_store(p, r, slp_loop_index(l), 0, x);
        s = slp_add(p, slp_loop_carried(l, 0), x);
        slp_loop_end(p, l, &s, &s);
        slp_return(p, s);

        /* (as slp_batch says it, of the iterations that there are) */
        for (k = 0; k < p->nr_ins; k++)
            if (p->ins[k].op == SLP_OP_LOAD)
                p->ins[k].flags |= SLP_INS_EXISTS;

        slp_code_init(f);
        if (slp_verify(NULL, p) != SLP_SUCCESS || slp_compile(f, c, p, &opts) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "rest under a mask: not compiled\n");
        for (k = 0; k < c->mir.nr_ins; k++)
        {
            unsigned op = c->mir.ins[k].op;

            nr += (op == X86M_VLOADK || op == X86M_VLOADXK);
            nr_store += (op == X86M_VSTOREK || op == X86M_VSTOREXK);
            nr_single += ((op == X86M_VSTORE || op == X86M_VSTOREX) && c->mir.ins[k].vec == 0);
        }
        /* (once each: a loop that runs once at most is not unrolled) */
        if (nr != 2 * evex || nr_store != evex || (nr_single == 0) != evex)
            flint_throw(FLINT_ERROR, "rest under a mask: %wd loads, %wd stores, %wd of scalars (%d)\n", nr, nr_store,
                    nr_single, evex);
        slp_code_clear(f);
        slp_clear(p);
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
    }
    gr_ctx_clear(ctx);
}

/* The most x[i], with 8 doubles in a register: if n is expected to be less than 8, by
 * pieces of one register (and the rest under a mask), as all sizes are estimated to
 * take the same, but by larger ones if n is large. */
static void
_cut_short(slp_compiler_t c)
{
    static const int n[] = { 2, 3, 5, 7, 400 };
    slp_target_struct t;
    slp_opts_struct opts = { NULL, SLP_FP_FINITE | SLP_FP_NO_SIGNED_ZEROS | SLP_FP_REASSOC, SLP_OBJECTIVE_DEFAULT };
    gr_ctx_t ctx;
    int i;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | SLP_X86_EVEX;
    t.vector_bits = 512;
    t.model = SLP_MODEL_GOLDEN_COVE;
    opts.target = &t;
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    for (i = 0; i < 5; i++)
    {
        slp_t p;
        slp_code_t f;
        slp_arr r, a;
        slp_val m, zero, s;
        slp_loop l;
        slong k, nr = 0;

        slp_init(p, ctx);
        r = slp_inplace(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        m = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, slp_const_z64(p, 1));
        slp_arr_len(p, a, m);
        zero = slp_const_z64(p, 0);
        slp_fit_length(p, 20, 20, 20);
        s = slp_load(p, r, zero, 0);
        l = slp_loop_begin(p, m, 0, 1, 1, &s);
        slp_loop_independent(p, l);
        slp_loop_expect(p, l, n[i]);
        s = slp_max(p, slp_load(p, a, slp_loop_index(l), 0), slp_loop_carried(l, 0));
        slp_loop_end(p, l, &s, &s);
        slp_store(p, r, zero, 0, s);

        slp_code_init(f);
        if (slp_compile(f, c, p, &opts) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "short loops: not compiled\n");
        for (k = 0; k < c->work.nr_ins; k++)
            nr += (c->work.ins[k].op == SLP_OP_LOAD && c->work.vals[c->work.ins[k].out0].lanes == 8);
        if ((n[i] < 8) ? (nr != 1) : (nr < 3))
            flint_throw(FLINT_ERROR, "short loops: %wd loads of vectors where %d iterations are expected\n", nr, n[i]);
        slp_code_clear(f);
        slp_clear(p);
    }
    gr_ctx_clear(ctx);
}

/* The sum of a[i] b[i] for i < n, by masks: with floats for all n, but over Z/nZ,
 * where adding up the lanes takes long, by scalars if n is less than a vector. */
static void
_cut_few(slp_compiler_t c)
{
    slp_target_struct t;
    slp_opts_struct opts = { NULL, SLP_FP_REASSOC | SLP_FP_CONTRACT, SLP_OBJECTIVE_DEFAULT };
    int nmod, wide;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | SLP_X86_EVEX;
    opts.target = &t;
    for (wide = 0; wide < 2; wide++)
    for (nmod = 0; nmod < 2; nmod++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_arr r, a, b;
        slp_val n, zero, s, x;
        slp_loop l;
        slong k, nr = 0, nr_one = 0;

        t.vector_bits = wide ? 512 : 256;
        t.model = wide ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_ZEN4;
        if (nmod) GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, 998244353));
        else gr_ctx_init_ffloat(ctx);

        slp_init(p, ctx);
        r = slp_inplace(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, slp_const_z64(p, 1));
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        zero = slp_const_z64(p, 0);
        slp_fit_length(p, 20, 20, 20);
        s = slp_load(p, r, zero, 0);
        l = slp_loop_begin(p, n, 0, 1, 1, &s);
        slp_loop_independent(p, l);
        slp_loop_expect(p, l, 64);
        x = slp_load(p, a, slp_loop_index(l), 0);
        s = slp_fma(p, x, slp_load(p, b, slp_loop_index(l), 0), slp_loop_carried(l, 0));
        slp_loop_end(p, l, &s, &s);
        slp_store(p, r, zero, 0, s);

        slp_code_init(f);
        if (slp_verify(NULL, p) != SLP_SUCCESS || slp_compile(f, c, p, &opts) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "few iterations: not compiled\n");
        for (k = 0; k < c->work.nr_ins; k++)
        {
            slp_ins_srcptr ins = c->work.ins + k;

            nr += (ins->op == SLP_OP_LOAD_IF);
            nr_one += (ins->op == SLP_OP_LOAD && c->work.vals[ins->out0].lanes == 1);
        }
        /* (r[0], and a[i] and b[i], as a loop of a few iterations is not unrolled) */
        if (nr != 2 || nr_one != (nmod ? 3 : 1))
            flint_throw(FLINT_ERROR, "few iterations: %wd masked loads, %wd of scalars (%d, %d)\n", nr, nr_one,
                    nmod, wide);
        slp_code_clear(f);
        slp_clear(p);
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        gr_ctx_clear(ctx);
    }
}

/* Sums of products mod n, of a count of which nothing is said, or that it is about
 * 64: only the first are also done by scalars, for few iterations, and in pieces of
 * one register before those of more. */
static void
_cut_least(slp_compiler_t c)
{
    slp_target_struct t = c->host;
    slp_opts_struct opts = { 0 };
    gr_ctx_t ctx;
    int said;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | SLP_X86_EVEX;
    t.vector_bits = 256;
    t.model = SLP_MODEL_ZEN4;
    opts.target = &t;
    GR_MUST_SUCCEED(gr_ctx_init_nmod(ctx, (UWORD(1) << 60) - 93));
    for (said = 0; said < 2; said++)
    {
        slp_t p;
        slp_code_t f;
        slp_arr a, b;
        slp_val n, s, x;
        slp_loop l;
        ulong o = 0;
        slong k, one = 0, many = 0, least = 0;

        slp_init(p, ctx);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        s = slp_const_main(p, &o);
        slp_fit_length(p, 20, 20, 20);
        l = slp_loop_begin(p, n, 0, 1, 1, &s);
        slp_loop_independent(p, l);
        if (said)
            slp_loop_expect(p, l, 1000);
        x = slp_load(p, a, slp_loop_index(l), 0);
        s = slp_fma(p, x, slp_load(p, b, slp_loop_index(l), 0), slp_loop_carried(l, 0));
        slp_loop_end(p, l, &s, &s);
        slp_return(p, s);

        slp_code_init(f);
        if (slp_verify(NULL, p) != SLP_SUCCESS || slp_compile(f, c, p, &opts) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "least: not compiled\n");
        for (k = 0; k < c->work.nr_ins; k++)
        {
            slp_ins_srcptr ins = c->work.ins + k;

            if (ins->op == SLP_OP_LOAD && c->work.vals[ins->out0].lanes == 1)
                one++;
            many += (ins->op == SLP_OP_LOAD && c->work.vals[ins->out0].lanes > 1);
            /* (from more iterations on than a register has lanes) */
            if (ins->op == SLP_OP_LE && ins->in[1] == 0 && c->work.vals[ins->in[0]].kind == SLP_VAL_CONST
                    && c->work.cst64[c->work.vals[ins->in[0]].aux] > 4
                    && c->work.cst64[c->work.vals[ins->in[0]].aux] < 64)
                least++;
        }
        if (many == 0 || (!said && (one == 0 || least != 1)) || (said && least != 0))
            flint_throw(FLINT_ERROR, "least: said %d, %wd loads of vectors, %wd of scalars, %wd tests\n",
                    said, many, one, least);
        slp_code_clear(f);
        slp_clear(p);
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
    }
    gr_ctx_clear(ctx);
}

TEST_FUNCTION_START(slp_cut, state)
{
    gr_ctx_t ctx;
    slp_arena_struct a;
    slong iter;
    int what, w, v, j, k, masks, few;

    gr_ctx_init_limb(ctx);
    _slp_arena_init(&a);
    _cut_expect(ctx, &a);

    for (what = 0; what < NOT_NR; what++)
    for (w = 2; w <= 64; w *= 2)
    for (v = 0; v < w; v = (v == 0) ? 2 : 2 * v)
    for (masks = 0; masks < 3; masks++)
    {
        slp_t p, q[3];
        slong nr, wide, where, loops;
        int64_t n;

        _cut_program(p, what, ctx);
        if (slp_verify(&where, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("program %d not valid, at %wd\n", what, where);
        for (k = 0; k < 3; k++)
            slp_init(q[k], ctx);
        _slp_arena_reset(&a);
        few = n_randint(state, 2) ? 0 : n_randint(state, 2 * w + 2);
        nr = _slp_cut(q[0], p, w, v, masks, few, &a);
        if (nr != (what < CUT_NR) + (what == CUT_TWO) || (nr == 0 && q[0]->nr_ins != 0))
            TEST_FUNCTION_FAIL("program %d, pieces of %d: %wd cut\n", what, w, nr);

        if (nr != 0)
        {
            slp_simplify(q[1], q[0]);
            slp_dce(q[1], q[1]);
            _slp_arena_reset(&a);
            wide = _slp_widen(q[2], q[1], NULL, 1 << n_randint(state, 5), masks, &a);
            /* (and a rest of 6 in a constant count) */
            if (wide < nr)
            {
                slp_print(q[1]);
                TEST_FUNCTION_FAIL("program %d, pieces of %d: %wd widened\n", what, w, wide);
            }

            /* loops of loops, those of v and the rest only if there may be
               any */
            loops = _cut_count(q[0], SLP_OP_LOOP_BEGIN);
            k = (v != 0) ? v : w;
            /* (and one more for few iterations) */
            if ((what == CUT_PLAIN || (what == CUT_MULT && k > 4)) && few > (masks ? 1 : k))
                loops--;
            if (!masks && ((what == CUT_PLAIN && loops != 3 + 2 * (v != 0))
                    || (what == CUT_MULT && loops != 2 + 2 * (v != 0 && w > 4) + (k > 4))
                    || (what == CUT_CONST && loops != 2 + 2 * (v != 0 && 70 % w >= v) + (70 % k != 0))))
                TEST_FUNCTION_FAIL("program %d, pieces of %d: %wd loops\n", what, w, loops);

            /* (wide pieces of sums only for many iterations) */
            if (what == CUT_SUM && _cut_count(q[0], SLP_OP_SEL) != (few != 0 && v != 0))
                TEST_FUNCTION_FAIL("program %d, pieces of %d and %d, few %d: which pieces\n", what, w, v, few);

            /* (the rest too, if that is asked for) */
            if (what == CUT_PLAIN && (_cut_count(q[2], SLP_OP_STORE_IF) != 0) != (masks != 0))
                TEST_FUNCTION_FAIL("program %d, pieces of %d: rest under a mask\n", what, w);

            /* (vectors of the pieces, not of the loop over these) */
            for (j = 0, k = 1; what == CUT_CONST && j < q[2]->nr_ins; j++)
                if (q[2]->ins[j].op == SLP_OP_LOAD)
                    k = FLINT_MAX(k, q[2]->vals[q[2]->ins[j].out0].lanes);
            if (what == CUT_CONST && k != w)
                TEST_FUNCTION_FAIL("a constant count, pieces of %d: vectors of %d\n", w, k);

            for (n = 0; n <= MOST; n += (what == CUT_MULT) ? 4 : 1)
            {
                ulong r[4][LEN], a0[LEN];
                int64_t z[LEN];

                for (j = 0; j < LEN; j++)
                {
                    a0[j] = n_randlimb(state);
                    r[0][j] = n_randlimb(state);
                    z[j] = j;
                }
                for (j = LEN - 1; j > 0; j--)
                {
                    slong i = n_randint(state, j + 1);
                    FLINT_SWAP(int64_t, z[j], z[i]);
                }
                for (j = 1; j < 4; j++)
                    memcpy(r[j], r[0], sizeof(r[0]));

                for (j = 0; j < 4; j++)
                {
                    slp_srcptr s = (j == 0) ? p : q[j - 1];
                    void * args[4];

                    args[0] = r[j];
                    args[1] = a0;
                    args[2] = z;
                    args[3] = &n;
                    if (slp_verify(&where, s) != SLP_SUCCESS)
                    {
                        slp_print(s);
                        TEST_FUNCTION_FAIL("program %d (%d) not valid, at %wd\n", what, j, where);
                    }
                    if (slp_run(NULL, s, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("program %d (%d): status\n", what, j);
                    if (memcmp(r[j], r[0], sizeof(r[0])) != 0)
                    {
                        slp_print(p);
                        slp_print(s);
                        TEST_FUNCTION_FAIL("program %d (%d), pieces of %d, n = %wd\n", what, j, w, (slong) n);
                    }
                }
            }
        }

        slp_clear(p);
        for (k = 0; k < 3; k++)
            slp_clear(q[k]);
    }

    {
        slp_compiler_t c;
        gr_ctx_t dbl;
        slong nr = 0, nr_iter = 1000 * flint_test_multiplier();

        slp_compiler_init(c);
        _cut_least(c);
        _cut_check(c, ctx, &a);
        _cut_masked(c);
        _cut_few(c);
    _cut_short(c);
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
        for (iter = 0; iter < nr_iter; iter++)
            nr += _cut_random(c, (iter % 2) ? ctx : dbl, 2 << n_randint(state, 4), &a, state);
        /* (not those with a loop in an arm) */
        if (3 * nr < nr_iter)
            TEST_FUNCTION_FAIL("%wd of %wd random programs widened\n", nr, nr_iter);

        if (FLINT_BITS == 64)
        {
            gr_ctx_t ring[5];

            GR_MUST_SUCCEED(gr_ctx_init_nmod32(ring[0], 998244353));
            GR_MUST_SUCCEED(gr_ctx_init_nmod32(ring[1], 1009));
            gr_ctx_init_uint(ring[2], 32);
            gr_ctx_init_ffloat(ring[3]);
            for (k = 0; k < 4; k++)
            {
                _cut_compile(c, ring[k], 4, state);
                gr_ctx_clear(ring[k]);
            }
            _cut_compile(c, dbl, 8, state);
            {
                static const ulong mods[] = { 2, 1009, 65537, 998244353, 0x7fffffff, 0xfffffffb, 1000000, UWORD(1) << 31 };

                for (j = 0; j < 5; j++)
                {
                    gr_ctx_t u32;

                    gr_ctx_init_uint(u32, 32);
                    _cut_sums(c, u32, 4, 0, j, 0, state);
                    _cut_sums(c, ctx, 8, 0, j, 0, state);
                    for (k = 0; k < 2 && j < 4; k++)
                    {
                        gr_ctx_t flt;

                        gr_ctx_init_ffloat(flt);
                        _cut_sums(c, flt, 4, 0, j, k ? SLP_FP_REASSOC : 0, state);
                        _cut_sums(c, dbl, 8, 0, j, k ? SLP_FP_REASSOC | SLP_FP_CONTRACT : 0, state);
                        gr_ctx_clear(flt);
                    }
                    gr_ctx_clear(u32);
                }
                for (k = 0; k < (int) (sizeof(mods) / sizeof(mods[0])); k++)
                    for (j = 0; j < 3; j++)
                    {
                        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ring[0], (unsigned int) mods[k]));
                        _cut_sums(c, ring[0], 4, 0, j, 0, state);
                        gr_ctx_clear(ring[0]);
                        gr_ctx_init_nmod(ring[0], mods[k]);
                        _cut_sums(c, ring[0], 8, 0, j, 0, state);
                        _cut_sums(c, ring[0], 4, 32, j, 0, state);
                        gr_ctx_clear(ring[0]);
                    }
            }
            for (j = 32; j <= 64; j *= 2)
            {
                _cut_arms(c, 998244353, j, 32, 32, state);
                _cut_arms(c, 1009, j, 32, 32, state);
                _cut_arms(c, 1000000, j, 32, 32, state);
                _cut_arms(c, UINT32_C(1) << 20, j, 32, 32, state);
            }
            /* the largest n on limbs of 32 bits, and the first two that are not, of
               which one has elements of 32 */
            _cut_arms(c, UINT32_MAX, 64, 32, 32, state);
            _cut_arms(c, UWORD(1) << 32, 64, 32, 32, state);
            for (j = 0; j < 3; j++)
            {
                gr_ctx_init_nmod(ring[0], UWORD(1) << 32);
                _cut_sums(c, ring[0], 8, 32, j, 0, state);
                gr_ctx_clear(ring[0]);
            }
            /* elements of fewer bits in memory than the ring has */
            {
                static const ulong mods[] = { 2, 251, 256, 1009, 65521, 65536 };
                int wr, wa;

                for (k = 0; k < (int) (sizeof(mods) / sizeof(mods[0])); k++)
                    for (wa = (mods[k] <= 256) ? 8 : 16; wa <= 32; wa *= 2)
                    {
                        for (wr = (mods[k] <= 256) ? 8 : 16; wr <= 32; wr *= 2)
                            for (j = 32; j <= 64; j *= 2)
                                _cut_arms(c, mods[k], j, wr, wa, state);
                        for (j = 0; j < 3; j++)
                        {
                            GR_MUST_SUCCEED(gr_ctx_init_nmod32(ring[0], (unsigned int) mods[k]));
                            _cut_sums(c, ring[0], 4, wa, j, 0, state);
                            gr_ctx_clear(ring[0]);
                            gr_ctx_init_nmod(ring[0], mods[k]);
                            _cut_sums(c, ring[0], 8, wa, j, 0, state);
                            _cut_sums(c, ring[0], 4, wa, j, 0, state);
                            gr_ctx_clear(ring[0]);
                        }
                    }
            }
        }

        /* (the ring may be gone when c is used next) */
        slp_compiler_clear(c);
        gr_ctx_clear(dbl);
    }

    _slp_arena_clear(&a);
    gr_ctx_clear(ctx);

    TEST_FUNCTION_END(state);
}

#undef MOST
#undef LEN
#undef NR_OWN
#undef NR_POOL
