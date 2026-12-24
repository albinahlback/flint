/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "gr.h"
#include "gr_vec.h"
#include "dfloat.h"
#include "slp.h"

#define MAX_LANES 8
#define NR_ARR 6        /* vectors in the input, */
#define NR_OUT 4        /* and in the output */
#define NR_CST 8
#define NR_UNI 2        /* scalar arguments used in all lanes */

/* (for use outside of the test function) */
#define SL_FAIL(...) flint_throw(FLINT_ERROR, __VA_ARGS__)

static void
_sl_ring(gr_ctx_t ctx, int k)
{
    if (k == 0) gr_ctx_init_fmpz(ctx);
    else if (k == 1) gr_ctx_init_limb(ctx);
    else if (k == 2) gr_ctx_init_uint(ctx, 8);
    else if (k == 3) gr_ctx_init_nmod(ctx, 1000003);
    else if (k == 4) gr_ctx_init_ffloat(ctx);
    else if (k == 5) GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    else gr_ctx_init_nmod32(ctx, 1000003);
}

/* The number num / 2, or for num = -1, -0 (in rings without them: |num|). */
static void
_sl_half(gr_ptr x, int num, gr_ctx_t ctx)
{
    int flt = _slp_ctx_float(ctx);
    double d = (num == -1) ? -0.0 : 0.5 * num;
    float f = (float) d;

    if (flt == 64) memcpy(x, &d, 8);
    else if (flt == 32) memcpy(x, &f, 4);
    else GR_MUST_SUCCEED(gr_set_ui(x, FLINT_ABS(num), ctx));
}

/* v in w lanes, if they are more than one. */
static slp_val
_sl_all(slp_t p, slp_val v, int w)
{
    return (w == 1) ? v : slp_broadcast(p, v, w);
}

/* A program of the arrays r and a, scalars lane, u[0], u[1] and n: made
 * twice by the same choices from seed, with values of w lanes, for lane =
 * 0, and for w = 1 with scalars, doing what the former does in one lane;
 * per is the number of lanes of the former.  If uni, it uses u, and its
 * results are exact over doubles for operands that are small multiples of
 * 1/2. */
static void
_sl_program(slp_t p, ulong seed, int w, int per, int uni, gr_ctx_t ctx)
{
    static const int half[NR_CST] = { 0, -1, 2, 2, 4, 4, 1, 16 };
    flint_rand_t state;
    slp_arr r, a;
    slp_val lane, n, u[NR_UNI], c[NR_CST], sh[4], v[60], cy[30], x, y, z, t;
    slp_loop l = { 0 };
    slong nr = 0, nr_cy = 0, k, nr_op, in = -1, out = -1;
    int flt = _slp_ctx_float(ctx), limb = _slp_ctx_limb(ctx);
    gr_ptr e;

    flint_rand_init(state);
    flint_rand_set_seed(state, seed, seed + 1);
    GR_TMP_INIT(e, ctx);
    slp_init(p, ctx);

    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    lane = slp_scalar(p, SLP_Z64);
    for (k = 0; k < NR_UNI; k++)
        u[k] = slp_scalar(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, slp_const_z64(p, NR_OUT * per));
    slp_arr_len(p, a, slp_const_z64(p, NR_ARR * per));

    slp_fit_length(p, 150, 200, 100);
    for (k = 0; k < NR_CST; k++)
    {
        _sl_half(e, half[k], ctx);
        c[k] = _sl_all(p, slp_const_main(p, e), w);
    }
    for (k = 0; k < 4; k++)
        sh[k] = _sl_all(p, slp_const_z64(p, k), w);
    for (k = 0; k < 2; k++)
        cy[nr_cy++] = _sl_all(p, slp_const_carry(p, k), w);
    for (k = 0; k < NR_ARR; k++)
        v[nr++] = slp_load_lanes(p, a, lane, k * per, w);
    if (uni)
        for (k = 0; k < NR_UNI; k++)
            c[2 + k] = _sl_all(p, u[k], w);

    nr_op = 1 + n_randint(state, uni ? 14 : 30);
    if (n_randint(state, 2))
    {
        /* some of them in a loop, run n times: which may be none, so that
           only what cannot fail leaves it */
        in = n_randint(state, nr_op);
        out = in + n_randint(state, FLINT_MIN(nr_op - in, uni ? 5 : 8));
    }

    for (k = 0; k < nr_op; k++)
    {
        int op = n_randint(state, 16);

        if (k == in)
        {
            x = v[n_randint(state, nr)];
            l = slp_loop_begin(p, n, 0, 1, 1, &x);
            v[nr++] = slp_loop_carried(l, 0);
        }

        /* (y does not depend on the others, so that nothing grows fast) */
        x = v[n_randint(state, 2) ? nr - 1 : (slong) n_randint(state, nr)];
        z = n_randint(state, 4) ? v[n_randint(state, nr)] : c[n_randint(state, NR_CST)];
        y = n_randint(state, 2) ? v[n_randint(state, NR_ARR)] : c[n_randint(state, NR_CST)];
        if (n_randint(state, uni ? 3 : 12) == 0)
            x = c[n_randint(state, NR_CST)];
        if (n_randint(state, 8) == 0)
            z = x;

        if (op < 3) t = slp_add(p, x, z);
        else if (op < 6) t = slp_sub(p, x, z);
        else if (op < 9) t = slp_mul(p, x, y);
        else if (op == 9) t = slp_fma(p, x, y, z);
        else if (op == 10) t = slp_neg(p, x);
        else if (op == 11 && _slp_ctx_nmod(ctx)) t = slp_mul(p, y, x);
        else if (op == 11) t = slp_mul_2exp(p, x, sh[n_randint(state, 4)]);
        else if (op == 12)
            t = slp_sel(p, cy[n_randint(state, nr_cy)], x, z);
        else if (op == 13 && _slp_ctx_nmod(ctx))
            t = slp_mul(p, x, x);
        else if (op == 13)
        {
            cy[nr_cy++] = n_randint(state, 2) ? slp_lt(p, x, z) : slp_eq(p, x, z);
            t = slp_neg(p, z);
        }
        else if (flt)
        {
            /* (u is 1, 2 or 4) */
            if (uni) y = c[2 + n_randint(state, 4)];
            if (op == 14) t = slp_div(p, x, y);
            else t = n_randint(state, 2) ? slp_min(p, x, z) : slp_max(p, z, x);
        }
        else if (limb && op == 14)
        {
            slp_val b = cy[n_randint(state, nr_cy)];

            if (n_randint(state, 2)) slp_adc(p, &t, cy + nr_cy, x, y, b);
            else slp_sbb(p, &t, cy + nr_cy, x, y, b);
            nr_cy++;
        }
        else if (limb)
        {
            slp_val d = c[4 + n_randint(state, 4)];
            int j = n_randint(state, 5);

            t = (j == 0) ? slp_div(p, x, d) : (j == 1) ? slp_rem(p, x, d) : (j == 2) ? slp_and(p, x, y)
                : (j == 3) ? slp_xor(p, x, y) : slp_or(p, x, y);
        }
        else
            t = slp_mul(p, z, y);
        v[nr++] = t;

        if (k == out)
        {
            /* (what was made in it is not visible after) */
            slp_loop_end(p, l, &t, &t);
            nr = NR_ARR;
            nr_cy = 2;
            v[nr++] = t;
        }
    }

    for (k = 0; k < NR_OUT; k++)
        slp_store(p, r, lane, k * per, v[FLINT_MAX(nr - 1 - k, 0)]);

    GR_TMP_CLEAR(e, ctx);
    flint_rand_clear(state);
}

/* The next instruction of p from ix that is not a BROADCAST. */
static slong
_sl_next(const slp_t p, slong ix)
{
    while (ix < p->nr_ins && p->ins[ix].op == SLP_OP_BROADCAST)
        ix++;
    return ix;
}

static void
_sl_test_random(int uni, uint32_t fp, slp_arena_ptr ar, flint_rand_t state, gr_ctx_t ctx)
{
    ulong seed = n_randlimb(state);
    int64_t n = n_randint(state, 3);
    int w = 2 + n_randint(state, MAX_LANES - 1), j, flt = _slp_ctx_float(ctx);
    slong k, l, ix, iy, sz = ctx->sizeof_elem, where;
    slp_t p[2], q[2];
    gr_ptr a, u, r[3];

    a = gr_heap_init_vec(NR_ARR * MAX_LANES, ctx);
    u = gr_heap_init_vec(NR_UNI, ctx);
    for (j = 0; j < 3; j++)
        r[j] = gr_heap_init_vec(NR_OUT * MAX_LANES, ctx);
    for (k = 0; k < NR_ARR * MAX_LANES; k++)
    {
        if (!uni && !flt) GR_MUST_SUCCEED(gr_randtest(GR_ENTRY(a, k, sz), state, ctx));
        else _sl_half(GR_ENTRY(a, k, sz), (int) n_randint(state, 8) - 1, ctx);
    }
    for (k = 0; k < NR_UNI; k++)
        _sl_half(GR_ENTRY(u, k, sz), 2 << n_randint(state, 3), ctx);

    _sl_program(p[0], seed, 1, w, uni, ctx);
    _sl_program(p[1], seed, w, w, uni, ctx);
    for (j = 0; j < 2; j++)
    {
        slp_t t;
        int round;

        if (slp_verify(&where, p[j]) != SLP_SUCCESS)
            SL_FAIL("program %d not valid, at %wd\n", j, where);

        /* (twice, as the compiler does) */
        slp_init(q[j], ctx);
        for (round = 0; round < 2; round++)
        {
            _slp_arena_reset(ar);
            slp_init(t, ctx);
            _slp_simplify(t, round ? q[j] : p[j], fp, ar);
            if (slp_verify(&where, t) != SLP_SUCCESS)
            {
                slp_print(p[j]);
                slp_print(t);
                SL_FAIL("simplified program %d not valid, at %wd\n", j, where);
            }
            slp_dce(t, t);
            slp_clear(q[j]);
            *q[j] = *t;
        }
    }

    /* the same is made of the lanes as of scalars, but for BROADCASTs */
    if (!uni)
    {
        ix = _sl_next(q[0], 0);
        iy = _sl_next(q[1], 0);
        while (ix < q[0]->nr_ins && iy < q[1]->nr_ins && q[0]->ins[ix].op == q[1]->ins[iy].op
                && q[0]->ins[ix].flags == q[1]->ins[iy].flags)
        {
            ix = _sl_next(q[0], ix + 1);
            iy = _sl_next(q[1], iy + 1);
        }
        if (ix < q[0]->nr_ins || iy < q[1]->nr_ins)
        {
            slp_print(p[0]);
            slp_print(q[0]);
            slp_print(q[1]);
            SL_FAIL("lanes and scalars simplified in different ways, %wd and %wd\n", ix, iy);
        }
    }

    /* r[0] as given, r[1] simplified, r[2] by scalars, simplified; for
       relaxed instructions on inexact operands, only the last two agree */
    for (j = 0; j < 3; j++)
        for (l = 0; l < ((j == 2) ? w : 1); l++)
        {
            int64_t lane = l;
            void * args[6];

            args[0] = r[j];
            args[1] = a;
            args[2] = &lane;
            args[3] = u;
            args[4] = GR_ENTRY(u, 1, sz);
            args[5] = &n;
            if (slp_run(NULL, (j == 0) ? p[1] : (j == 1) ? q[1] : q[0], args,
                        (j == 2) ? 0 : SLP_RUN_DEBUG) != GR_SUCCESS)
                SL_FAIL("status, %wd\n", (slong) j);
        }

    for (k = 0; k < NR_OUT * w; k++)
        for (j = 0; j < 2; j++)
        {
            gr_srcptr x = GR_ENTRY(r[1], k, sz), y = GR_ENTRY(r[2 * j], k, sz);

            if (j == 0 && fp != 0 && !uni)
                continue;
            /* (without relaxations -0 and +0 are kept apart) */
            if (flt && (memcmp(x, y, sz) == 0 || gr_equal(x, x, ctx) != T_TRUE))
                continue;
            if ((flt && fp == 0) || gr_equal(x, y, ctx) != T_TRUE)
            {
                slp_print(p[1]);
                slp_print(q[1]);
                SL_FAIL("%d lanes, entry %wd, %s\n", w, k, j ? "from scalars" : "from as given");
            }
        }

    gr_heap_clear_vec(a, NR_ARR * MAX_LANES, ctx);
    gr_heap_clear_vec(u, NR_UNI, ctx);
    for (j = 0; j < 3; j++)
        gr_heap_clear_vec(r[j], NR_OUT * MAX_LANES, ctx);
    for (j = 0; j < 2; j++)
    {
        slp_clear(p[j]);
        slp_clear(q[j]);
    }
}

/* What the programs below store to r, for vectors x and y of 4 doubles, or
 * limbs, and scalars s and t; and the instructions there should be of some
 * ops, besides loads and stores. */
enum
{
    S_FMA,          /* x y + s: one FMA */
    S_FMA_SCALARS,  /* s t + s: one FMA of scalars */
    S_SCALARS,      /* (s + t) (s - t): of scalars */
    S_RECIP,        /* x / s, y / s: one INV, of a scalar */
    S_NEG,          /* x y - s: a NEG of a scalar */
    S_NEG_NEG,      /* x y - broadcast(-s): one FMA, no NEG */
    S_TREE_SCALARS, /* x + s + t: an ADD of vectors, one of scalars */
    S_TREE,         /* 1 + x + 2 + y + 3: two ADDs */
    S_LAST,         /* insert(insert(x, 1, s), 1, t): one INSERT */
    S_SAME,         /* insert(x, 2, extract(x, 2)): x */
    S_SPLAT,        /* insert(broadcast(s), 2, s): the BROADCAST */
    S_PAST,         /* extract(insert(insert(x, 1, s), 2, t), l) for l = 1,
                       2, 3: s, t and one EXTRACT from x */
    S_READ,         /* extract(broadcast(s), 3) = s */
    S_OTHER,        /* insert(x, 1, extract(x, 2)): as it is */
    S_FROM,         /* insert(x, 1, extract(y, 1)): as it is */
    S_ANY,          /* sel(any(broadcast(c)), s, t): no ANY */
    S_ANY_TWICE,    /* any(x < y) twice: one ANY */
    S_KNOWN,        /* assume n == 0; extract(insert(x, 1, n), 1) and
                       y + broadcast(n), on Z64: 0 and y */
    S_PERM_BACK,    /* lanes rotated by 1 and then 3: x */
    S_PERM_TWO,     /* ... by 1 and then 1, and by 2: one PERM */
    S_PERM_BOTH,    /* ... by 1, and then neighbours exchanged: two PERMs, as
                       a target may have no other */
    S_PERM_SPLAT,   /* of a BROADCAST: that */
    S_PERM_READ,    /* a lane of one: one of x */
    S_BITS_ALL,     /* load_if and store_if by bits(15): LOAD and STORE */
    S_BITS_NONE,    /* by bits(16): 0, and no STORE_IF */
    S_BITS_TWICE,   /* bits(n) twice, of 4 lanes, and once of 2: two BITS */
    S_IF_SPLAT,     /* load_if by broadcast(n == 0): by the scalar */
    S_NR
};

static void
_sl_test_case(int what, slp_arena_ptr ar)
{
    static const struct { int op; int nr; int lanes; int all; } want[S_NR] = {
        { SLP_OP_FMA, 1, 4, 2 }, { SLP_OP_FMA, 1, 1, 2 }, { SLP_OP_MUL, 1, 1, 4 },
        { SLP_OP_INV, 1, 1, 4 }, { SLP_OP_NEG, 1, 1, 3 }, { SLP_OP_FMA, 1, 4, 2 },
        { SLP_OP_ADD, 1, 4, 3 }, { SLP_OP_ADD, 2, 4, 3 },
        { SLP_OP_INSERT, 1, 4, 1 }, { SLP_OP_INSERT, 0, 4, 0 }, { SLP_OP_BROADCAST, 1, 4, 1 },
        { SLP_OP_EXTRACT, 1, 1, 1 }, { SLP_OP_EXTRACT, 0, 1, 0 }, { SLP_OP_INSERT, 1, 4, 2 },
        { SLP_OP_INSERT, 1, 4, 2 }, { SLP_OP_ANY, 0, 1, 4 }, { SLP_OP_ANY, 1, 1, 5 },
        { SLP_OP_ADD, 0, 4, 2 },
        { SLP_OP_PERM, 0, 4, 0 }, { SLP_OP_PERM, 1, 4, 1 }, { SLP_OP_PERM, 2, 4, 2 }, { SLP_OP_BROADCAST, 1, 4, 1 },
        { SLP_OP_EXTRACT, 1, 1, 1 },
        { SLP_OP_LOAD, 3, 4, 0 }, { SLP_OP_BROADCAST, 1, 4, 1 }, { SLP_OP_BITS, 1, 4, 5 },
        { SLP_OP_LOAD_IF, 1, 4, 2 } };
    static const uint8_t by1[4] = { 1, 2, 3, 0 }, by2[4] = { 2, 3, 0, 1 }, by3[4] = { 3, 0, 1, 2 },
        next[4] = { 1, 0, 3, 2 };
    gr_ctx_t ctx;
    slp_t p, q;
    slp_arr r, a, b;
    slp_val i, n, x, y, s, t, u, v;
    slong k, nr = 0, all = 0;

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    slp_init(p, ctx);
    slp_init(q, ctx);
    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    b = slp_inplace(p, SLP_Z64);
    s = slp_scalar(p, SLP_MAIN);
    t = slp_scalar(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, slp_const_z64(p, 8));
    slp_arr_len(p, a, slp_const_z64(p, 8));
    slp_arr_len(p, b, slp_const_z64(p, 8));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 50, 50, 15);
    x = slp_load_lanes(p, a, i, 0, 4);
    y = slp_load_lanes(p, a, i, 4, 4);
    u = slp_broadcast(p, s, 4);
    v = slp_broadcast(p, t, 4);

    switch (what)
    {
        case S_FMA: x = slp_add(p, slp_mul(p, x, y), u); break;
        case S_FMA_SCALARS: x = slp_add(p, slp_mul(p, u, v), u); break;
        case S_SCALARS: x = slp_mul(p, slp_add(p, u, v), slp_sub(p, u, v)); break;
        case S_RECIP:
            slp_store(p, r, i, 4, slp_div(p, y, u));
            x = slp_div(p, x, u);
            break;
        case S_NEG: x = slp_sub(p, slp_mul(p, x, y), u); break;
        case S_NEG_NEG:
            x = slp_sub(p, slp_mul(p, x, y), slp_broadcast(p, slp_neg(p, s), 4));
            break;
        case S_TREE_SCALARS: x = slp_add(p, slp_add(p, x, u), v); break;
        case S_TREE:
            for (k = 1; k <= 3; k++)
            {
                double d = k;
                slp_val c = slp_broadcast(p, slp_const_main(p, &d), 4);

                x = (k == 2) ? slp_add(p, slp_add(p, x, c), y) : slp_add(p, x, c);
            }
            break;
        case S_LAST: x = slp_insert(p, slp_insert(p, x, 1, s), 1, t); break;
        case S_SAME: x = slp_insert(p, x, 2, slp_extract(p, x, 2)); break;
        case S_SPLAT: x = slp_insert(p, u, 2, s); break;
        case S_PAST:
            x = slp_insert(p, slp_insert(p, x, 1, s), 2, t);
            for (k = 1; k < 4; k++)
                slp_store(p, r, i, 3 + k, slp_extract(p, x, k));
            x = y;
            break;
        case S_READ:
            slp_store(p, r, i, 4, slp_extract(p, u, 3));
            break;
        case S_OTHER: x = slp_insert(p, x, 1, slp_extract(p, x, 2)); break;
        case S_FROM: x = slp_insert(p, x, 1, slp_extract(p, y, 1)); break;
        case S_ANY:
        case S_ANY_TWICE:
            for (k = 0; k < 2; k++)
            {
                y = (what == S_ANY) ? slp_broadcast(p, slp_lt(p, s, t), 4) : slp_lt(p, x, slp_load_lanes(p, a, i, 4, 4));
                y = slp_broadcast(p, slp_sel(p, slp_any(p, y), k ? t : s, s), 4);
                slp_store(p, r, i, (int32_t) (4 * k), y);
            }
            x = y;
            break;
        case S_KNOWN:
            u = slp_load_lanes(p, b, i, 0, 4);
            v = slp_broadcast(p, n, 4);
            t = slp_insert(p, u, 1, n);
            slp_assume(p, slp_eq(p, n, i));
            slp_store(p, b, i, 0, slp_add(p, u, v));
            slp_store(p, b, i, 4, slp_extract(p, t, 1));
            break;
        case S_PERM_BACK: x = slp_perm(p, slp_perm(p, x, by1, 4), by3, 4); break;
        case S_PERM_TWO:
            slp_store(p, r, i, 4, slp_perm(p, x, by2, 4));
            x = slp_perm(p, slp_perm(p, x, by1, 4), by1, 4);
            break;
        case S_PERM_BOTH: x = slp_perm(p, slp_perm(p, x, by1, 4), next, 4); break;
        case S_PERM_SPLAT: x = slp_perm(p, u, by1, 4); break;
        case S_PERM_READ:
            slp_store(p, r, i, 4, slp_extract(p, slp_perm(p, x, by1, 4), 2));
            break;
        case S_BITS_ALL:
        case S_BITS_NONE:
            u = slp_bits(p, slp_const_z64(p, (what == S_BITS_ALL) ? 15 : 16), 4);
            slp_store_if(p, r, i, 4, u, y);
            if (what == S_BITS_ALL)
                slp_store(p, r, i, 4, x);
            x = slp_load_if(p, a, i, 2, u, 4);
            break;
        case S_BITS_TWICE:
            for (k = 0; k < 2; k++)
                slp_store_if(p, r, i, 4, slp_bits(p, n, 4), y);
            slp_store_if(p, r, i, 6, slp_bits(p, n, 2), slp_load_lanes(p, a, i, 0, 2));
            break;
        case S_IF_SPLAT:
            x = slp_load_if(p, a, i, 2, slp_broadcast(p, slp_eq(p, n, i), 4), 4);
            break;
    }
    slp_store(p, r, i, 0, x);

    _slp_arena_reset(ar);
    _slp_simplify(q, p, (what == S_KNOWN) ? 0 : SLP_FP_CONTRACT | SLP_FP_RECIP
                  | ((what == S_TREE || what == S_TREE_SCALARS) ? SLP_FP_REASSOC : 0), ar);
    slp_dce(q, q);
    if (slp_verify(NULL, q) != SLP_SUCCESS)
        SL_FAIL("case %d not valid\n", what);

    for (k = 0; k < q->nr_ins; k++)
    {
        slp_ins_srcptr ins = q->ins + k;

        all += (ins->op != SLP_OP_LOAD && ins->op != SLP_OP_STORE);
        /* (n is known to be 0) */
        if (what == S_KNOWN && ins->op == SLP_OP_STORE)
            nr += (q->vals[ins->in[0]].kind == SLP_VAL_ARG || q->vals[ins->in[1]].kind == SLP_VAL_ARG);
        if (what == S_IF_SPLAT && ins->op == SLP_OP_LOAD_IF && q->vals[ins->in[1]].lanes != 1)
            SL_FAIL("a condition for all lanes is not a scalar\n");
        nr += (ins->op == want[what].op && ins->nr_out != 0 && q->vals[ins->out0].lanes == want[what].lanes);
    }
    if (nr != want[what].nr || all != want[what].all)
    {
        slp_print(p);
        slp_print(q);
        SL_FAIL("case %d: %wd instructions of %wd\n", what, nr, all);
    }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
}

/* 3 * 2 + x is 2 * 3 + x: constants are ordered by value, over Z too. */
static void
_sl_test_order(void)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr r;
    slp_val i, x, c[2];
    slong k;

    gr_ctx_init_fmpz(ctx);
    slp_init(p, ctx);
    r = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, r, slp_const_z64(p, 4));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 20, 20, 0);
    x = slp_load_lanes(p, r, i, 0, 4);
    for (k = 0; k < 2; k++)
    {
        fmpz e = 3 - k;
        c[k] = slp_broadcast(p, slp_const_main(p, &e), 4);
    }
    slp_store(p, r, i, 0, slp_fma(p, c[0], c[1], x));
    slp_simplify(p, p);

    for (k = 0; k < p->nr_ins; k++)
        if (p->ins[k].op == SLP_OP_FMA)
        {
            slp_val v = p->ins[p->vals[p->ins[k].in[0]].aux].in[0];

            if (*(const fmpz *) GR_ENTRY(p->cst, p->vals[v].aux, sizeof(fmpz)) != 2)
                SL_FAIL("order of constants\n");
        }

    slp_clear(p);
    gr_ctx_clear(ctx);
}

TEST_FUNCTION_START(slp_simplify_lanes, state)
{
    slp_arena_struct ar;
    slong iter;
    int k;

    _slp_arena_init(&ar);

    for (k = 0; k < S_NR; k++)
        _sl_test_case(k, &ar);
    _sl_test_order();

    for (k = 0; k < 7; k++)
    {
        gr_ctx_t ctx;

        _sl_ring(ctx, k);
        for (iter = 0; iter < 3000 * flint_test_multiplier(); iter++)
        {
            uint32_t fp = (_slp_ctx_float(ctx) && n_randint(state, 2)) ? n_randint(state, SLP_INS_RELAX >> 1) + 1 : 0;

            /* (what is relaxed is exact only over doubles) */
            _sl_test_random((k == 4 && fp != 0) ? 0 : n_randint(state, 2), fp, &ar, state, ctx);
        }
        gr_ctx_clear(ctx);
    }

    _slp_arena_clear(&ar);

    TEST_FUNCTION_END(state);
}

#undef MAX_LANES
#undef NR_ARR
#undef NR_OUT
#undef NR_CST
#undef NR_UNI
#undef SL_FAIL
