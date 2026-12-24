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
#include "slp.h"

#define LEN 64

/* What the loops of _widen_program do, for i in 0..w, on arrays r and a of
 * limbs and z and y of Z64, of which z is a permutation of 0..w, for a
 * scalar n.  Random batches are widened in t-batch.c. */
enum
{
    /* these are widened */
    W_PLAIN,            /* r[i] = a[i] + a[i + 5] */
    W_STEPS,            /* r[2 i + 1] = a[40 - 3 i] */
    W_INDEX,            /* y[i] = 4 (i + n) - i + (i xor n) */
    W_GATHER,           /* r[i] = a[z[i] + 2] */
    W_SCATTER,          /* r[z[i] + 2] = a[i], y[z[i]] = i, y[z[i] + 32] = n */
    W_UNIFORM,          /* r[i] = a[n] + a[i - i + 3] */
    W_LOOP,             /* r[i] = sum of a[i + j] for j < n */
    W_CARRIED,          /* s = u = t = 0; for j < n: (s, u, t) = (u, a[i],
                           t + 1); r[i] = s, y[i] = t */
    W_DO,               /* x = i; do x = x + x, k = k + 1 while k < n;
                           y[i] = x */
    W_IF,               /* r[i] = (n < 3) ? a[i] : a[n], y[i] in the arms */
    W_CALLER,           /* W_PLAIN, by a value and with one after the loop */
    W_ASSUME,           /* assume i < 64; r[i] = a[i] */
    W_NESTED,           /* for j in 0..3, marked: r[4 i + j] = a[i] */
    W_ONE,              /* W_PLAIN, then such a loop storing to r[i + 20]:
                           not marked, */
    W_TWO,              /* or marked, of 5 iterations */
    W_SELECT,           /* x = a[i]; (r[i], y[i], y[i + 32]) = (x < n) ?
                           (x + 3, i, n) : (x < 5) ? (x 3, n, n) : (n, 1, n),
                           with assumes in the arms */
    W_ARM,              /* a uniform if in such an arm */
    W_SAME,             /* (r[i], y[i]) = (a[i], i) from both arms, with an
                           assume of n in an arm, and one after it */
    W_AFTER,            /* N_LOAD, and then W_PLAIN to r[i + 20] */
    W_LOADS,            /* r[i] = (a[i] < n) ? a[i + 1] : a[w - 1 - i] */
    W_NEAR,             /* r[i] = a[n] + a[n + 2] + ((a[i] < n) ? a[n + 1] : 0) */
    W_BOTH,             /* (r[i], y[2 i + 1]) = (a[i] < n) ? (2 a[i], i) :
                           (n, n), by stores in the arms */
    W_ONLY,             /* if (a[i] < n) (r[i], y[2 i + 1]) = (n, i) */
    W_CHAIN,            /* r[i] = one of three, by stores in nested arms, the
                           inner if in the else arm, */
    W_CHAIN2,           /* or the then arm, */
    W_INNER,            /* and if the outer else arm has none */
    W_TWICE,            /* if (a[i] < n) r[i] = a[i], r[i] = 2 r[i];
                           else r[i] = n, r[i] = r[i] + n */
    W_ARMS,             /* a uniform if with a store in such an arm */
    W_OUTER,            /* for j < n, marked: W_PLAIN's loop, with
                           if (z[i] < 64 (1 - j)) r[i] = a[i] */
    W_WITHIN,           /* the same with the loops the other way around */
    W_SUMS,             /* sums by each op, of a[i], a[i] < n, ..., s_k = r[k]
                           before and r[32 + k] after the loop, */
    W_LIFTED,           /* the same with loops for j < 2, j < n around it */
    W_BITS,             /* y[i] = (n >> i) & 1 ? n >> i : i */
    W_NR,

    /* and these are not */
    N_UNMARKED = W_NR,
    N_COUNT,            /* n times */
    N_CARRIED,          /* s = 2 s + a[i] */
    N_IF,               /* a condition that varies, of loads and stores, */
    N_LOAD,             /* of a load, */
    N_DIV,              /* of a quotient, */
    N_ARM,              /* of a loop, */
    N_REST,             /* of a load after an if in the arm */
    N_SCATTER,          /* of a store to r[z[i]], loaded before, */
    N_USE,              /* of a sum of Z64 that is stored, */
    N_FAR,              /* or r[i + n] */
    N_LOOP,             /* a count, */
    N_DO,               /* the condition of a do loop */
    N_STORE,            /* r[n] = a[i] */
    N_NR
};

#define W_NR_SUMS 12

static void
_widen_program(slp_t p, int what, int w, gr_ctx_t ctx)
{
    slp_arr r, a, z, y;
    slp_val n, len, c, zero, one, i, x, t, u, v[4], init[3], one_n = SLP_NONE, sum[W_NR_SUMS];
    slp_loop l, m, out[2];
    slp_do h;
    slp_cond f;
    ulong o = 0;
    int k, sums = (what == W_SUMS || what == W_LIFTED) ? W_NR_SUMS : 0;

    slp_init(p, ctx);
    r = slp_inplace(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    z = slp_input(p, SLP_Z64);
    y = slp_inplace(p, SLP_Z64);
    n = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, LEN);
    slp_arr_len(p, r, len);
    slp_arr_len(p, a, len);
    slp_arr_len(p, z, len);
    slp_arr_len(p, y, len);
    c = slp_const_z64(p, w);
    zero = slp_const_z64(p, 0);
    one = slp_const_z64(p, 1);
    init[0] = slp_const_main(p, &o);
    init[1] = init[0];
    init[2] = zero;
    v[0] = slp_const_z64(p, 2);
    v[1] = slp_const_z64(p, 3);
    slp_fit_length(p, 60, 60, 60);

    if (what == W_CALLER)
        one_n = slp_add(p, n, one);

    if (what == W_OUTER)
    {
        m = slp_loop_begin(p, n, 0, 1, 0, NULL);
        slp_loop_independent(p, m);
    }
    if (sums)
    {
        slp_fit_length(p, 200, 200, 200);
        for (k = 0; k < sums; k++)
        {
            sum[k] = slp_load(p, r, zero, k);
            if (k >= 9)
                sum[k] = slp_lt(p, sum[k], slp_load(p, r, zero, k + 9));
        }
        for (k = 0; k < 2 && what == W_LIFTED; k++)
        {
            out[k] = slp_loop_begin(p, k ? n : v[0], 0, 1, sums, sum);
            for (o = 0; o < (ulong) sums; o++)
                sum[o] = slp_loop_carried(out[k], o);
        }
        l = slp_loop_begin(p, c, 0, 1, sums, sum);
    }
    else
        l = slp_loop_begin(p, (what == N_COUNT) ? n : c, 0, 1, (what == N_CARRIED), init);
    if (what != N_UNMARKED)
        slp_loop_independent(p, l);
    i = slp_loop_index(l);

    switch (what)
    {
        case W_SUMS:
        case W_LIFTED:
            x = slp_load(p, a, i, 0);
            t = slp_load(p, a, i, 8);
            u = slp_lt(p, x, t);
            for (k = 0; k < sums; k++)
                sum[k] = slp_loop_carried(l, k);
            sum[0] = slp_add(p, x, sum[0]);
            sum[1] = slp_sub(p, slp_fma(p, x, t, sum[1]), t);
            sum[2] = slp_mul(p, sum[2], slp_mul(p, x, t));
            sum[3] = slp_min(p, sum[3], x);
            sum[4] = slp_max(p, sum[4], x);
            sum[5] = slp_and(p, sum[5], x);
            sum[6] = slp_or(p, sum[6], x);
            sum[7] = slp_xor(p, sum[7], x);
            /* (how many) */
            o = 1;
            f = slp_if(p, u, 1);
            v[2] = slp_add(p, sum[8], slp_const_main(p, &o));
            slp_else(p, f, v + 2);
            slp_fi(p, f, sum + 8, sum + 8);
            sum[9] = slp_and(p, sum[9], u);
            sum[10] = slp_or(p, u, sum[10]);
            sum[11] = slp_xor(p, sum[11], u);
            break;
        case W_PLAIN:
        case W_ONE:
        case W_TWO:
        case N_UNMARKED:
        case N_COUNT:
            slp_store(p, r, i, 0, slp_add(p, slp_load(p, a, i, 0), slp_load(p, a, i, 5)));
            break;
        case W_STEPS:
            x = slp_load(p, a, slp_mul(p, v[1], slp_neg(p, i)), 40);
            slp_store(p, r, slp_add(p, slp_mul_2exp(p, i, one), one), 0, x);
            break;
        case W_INDEX:
            x = slp_sub(p, slp_mul_2exp(p, slp_add(p, i, n), v[0]), i);
            slp_store(p, y, i, 0, slp_add(p, x, slp_xor(p, i, n)));
            break;
        case W_GATHER:
            slp_store(p, r, i, 0, slp_load(p, a, slp_load(p, z, i, 0), 2));
            break;
        case W_SCATTER:
            t = slp_load(p, z, i, 0);
            slp_store(p, r, t, 2, slp_load(p, a, i, 0));
            slp_store(p, y, t, 0, i);
            slp_store(p, y, t, 32, n);
            break;
        case W_UNIFORM:
            x = slp_load(p, a, slp_sub(p, i, i), 3);
            slp_store(p, r, i, 0, slp_add(p, slp_load(p, a, n, 0), x));
            break;
        case W_LOOP:
        case N_LOOP:
            m = slp_loop_begin(p, (what == N_LOOP) ? i : n, 0, 1, 1, init);
            x = slp_load(p, a, slp_add(p, i, slp_loop_index(m)), 0);
            x = slp_add(p, slp_loop_carried(m, 0), x);
            slp_loop_end(p, m, &x, &x);
            slp_store(p, r, i, 0, x);
            break;
        case W_CARRIED:
            m = slp_loop_begin(p, n, 0, 1, 3, init);
            v[0] = slp_loop_carried(m, 1);
            v[1] = slp_load(p, a, i, 0);
            v[2] = slp_add(p, slp_loop_carried(m, 2), one);
            slp_loop_end(p, m, v, v);
            slp_store(p, r, i, 0, v[0]);
            slp_store(p, y, i, 0, v[2]);
            break;
        case W_DO:
        case N_DO:
            init[0] = i;
            init[1] = zero;
            h = slp_do_begin(p, 2, init);
            v[0] = slp_add(p, slp_do_carried(h, 0), slp_do_carried(h, 0));
            v[1] = slp_add(p, slp_do_carried(h, 1), one);
            slp_do_end(p, h, slp_lt(p, v[1], (what == N_DO) ? i : n), v, v);
            slp_store(p, y, i, 0, v[0]);
            break;
        case W_IF:
        case N_IF:
            f = slp_if(p, slp_lt(p, (what == N_IF) ? i : n, v[1]), 1);
            x = slp_load(p, a, i, 0);
            slp_store(p, y, i, 0, i);
            slp_else(p, f, &x);
            t = slp_load(p, a, n, 0);
            slp_store(p, y, i, 0, n);
            slp_fi(p, f, &t, &x);
            slp_store(p, r, i, 0, x);
            break;
        case W_BITS:
            t = slp_div_2exp(p, n, i);
            f = slp_if(p, slp_bits(p, t, 1), 1);
            slp_else(p, f, &t);
            slp_fi(p, f, &i, &t);
            slp_store(p, y, i, 0, t);
            break;
        case W_SELECT:
        {
            slp_val y1[3], y2[3], five, nn;
            slp_cond g;
            ulong c5 = 5, c3 = 3;

            five = slp_const_main(p, &c5);
            t = slp_const_main(p, &c3);
            slp_fit_length(p, 60, 60, 60);
            nn = slp_set_z64(p, n);
            x = slp_load(p, a, i, 0);
            f = slp_if(p, slp_lt(p, x, nn), 3);
            slp_assume(p, slp_lt(p, x, nn));
            y1[0] = slp_add(p, x, t);
            y1[1] = i;
            y1[2] = n;
            slp_else(p, f, y1);
            slp_assume(p, slp_le(p, nn, x));
            g = slp_if(p, slp_lt(p, x, five), 2);
            y1[0] = slp_mul(p, x, t);
            y1[1] = n;
            slp_else(p, g, y1);
            y1[0] = nn;
            y1[1] = one;
            slp_fi(p, g, y1, y2);
            y2[2] = n;
            slp_fi(p, f, y2, v);
            slp_store(p, r, i, 0, v[0]);
            slp_store(p, y, i, 0, v[1]);
            slp_store(p, y, i, 32, v[2]);
            break;
        }
        case W_ARM:
        {
            slp_cond g;

            x = slp_load(p, a, i, 0);
            t = slp_load(p, a, i, 1);
            f = slp_if(p, slp_lt(p, x, t), 1);
            g = slp_if(p, slp_lt(p, n, v[1]), 1);
            u = slp_mul(p, x, t);
            slp_else(p, g, &u);
            slp_fi(p, g, &t, &u);
            slp_else(p, f, &u);
            slp_fi(p, f, &x, &u);
            slp_store(p, r, i, 0, u);
            break;
        }
        case W_SAME:
        {
            slp_val y1[3], y2[3], nn = slp_set_z64(p, n);

            x = slp_load(p, a, i, 0);
            f = slp_if(p, slp_lt(p, x, nn), 3);
            slp_assume(p, slp_lt(p, zero, n));
            y1[0] = y2[0] = x;
            y1[1] = y2[1] = i;
            y1[2] = x;
            y2[2] = nn;
            slp_else(p, f, y1);
            slp_fi(p, f, y2, v);
            slp_assume(p, slp_lt(p, n, len));
            slp_store(p, r, i, 0, v[0]);
            slp_store(p, y, i, 0, v[1]);
            slp_store(p, r, i, 32, v[2]);
            break;
        }
        case N_LOAD:
        case N_DIV:
        case N_ARM:
        case N_REST:
        case W_AFTER:
            t = slp_load(p, a, i, 0);
            f = slp_if(p, slp_lt(p, i, n), 1);
            if (what == N_REST)
            {
                slp_cond g = slp_if(p, slp_lt(p, i, one), 1);

                slp_else(p, g, &t);
                slp_fi(p, g, init, &x);
                x = slp_add(p, x, slp_load(p, a, n, 0));
            }
            else if (what == N_LOAD || what == W_AFTER)
                x = slp_load(p, a, n, 0);
            else if (what == N_DIV)
                x = slp_div(p, t, slp_set_z64(p, n));
            else
            {
                m = slp_loop_begin(p, n, 0, 1, 1, &t);
                x = slp_add(p, slp_loop_carried(m, 0), t);
                slp_loop_end(p, m, &x, &x);
            }
            slp_else(p, f, &x);
            slp_fi(p, f, &t, &x);
            slp_store(p, r, i, 0, x);
            break;
        case W_LOADS:
        case W_NEAR:
            u = slp_set_z64(p, n);
            x = slp_load(p, a, i, 0);
            if (what == W_NEAR)
                t = slp_add(p, slp_load(p, a, n, 0), slp_load(p, a, n, 2));
            f = slp_if(p, slp_lt(p, x, u), 1);
            x = (what == W_NEAR) ? slp_load(p, a, n, 1) : slp_load(p, a, slp_add(p, i, one), 0);
            slp_else(p, f, &x);
            x = (what == W_NEAR) ? init[0] : slp_load(p, a, slp_sub(p, c, i), -1);
            slp_fi(p, f, &x, &x);
            slp_store(p, r, i, 0, (what == W_NEAR) ? slp_add(p, x, t) : x);
            break;
        case W_BOTH:
        case W_ONLY:
        case W_TWICE:
        case N_SCATTER:
        case N_USE:
        case N_FAR:
            u = slp_set_z64(p, n);
            x = slp_load(p, a, i, 0);
            t = (what == N_SCATTER) ? slp_load(p, z, i, 0) : (what == N_FAR) ? slp_add(p, i, n) : i;
            if (what == N_SCATTER)
                x = slp_add(p, x, slp_load(p, r, t, 0));
            f = slp_if(p, slp_lt(p, x, u), 0);
            if (what == W_BOTH)
            {
                slp_store(p, r, i, 0, slp_add(p, x, x));
                slp_store(p, y, slp_mul(p, i, v[0]), 1, i);
            }
            else if (what == W_ONLY)
            {
                slp_store(p, r, i, 0, u);
                slp_store(p, y, slp_mul(p, i, v[0]), 1, i);
            }
            else if (what == N_USE)
                slp_store(p, y, i, 0, slp_add(p, i, n));
            else
                slp_store(p, r, t, 0, x);
            if (what == W_TWICE)
            {
                x = slp_load(p, r, i, 0);
                slp_store(p, r, i, 0, slp_add(p, x, x));
            }
            slp_else(p, f, NULL);
            if (what == W_BOTH || what == W_TWICE)
                slp_store(p, r, i, 0, u);
            if (what == W_BOTH)
                slp_store(p, y, slp_mul(p, i, v[0]), 1, n);
            if (what == W_TWICE)
            {
                x = slp_load(p, r, i, 0);
                slp_store(p, r, i, 0, slp_add(p, x, u));
            }
            slp_fi(p, f, NULL, NULL);
            break;
        case W_CHAIN:
        case W_CHAIN2:
        case W_INNER:
        case W_ARMS:
        {
            slp_cond g;

            u = slp_set_z64(p, n);
            x = slp_load(p, a, i, 0);
            t = slp_load(p, a, i, 1);
            f = slp_if(p, slp_lt(p, x, u), 0);
            if (what == W_CHAIN)
            {
                slp_store(p, r, i, 0, u);
                slp_else(p, f, NULL);
            }
            g = slp_if(p, (what == W_ARMS) ? slp_lt(p, n, v[1]) : slp_lt(p, t, x), 0);
            slp_store(p, r, i, 0, t);
            slp_else(p, g, NULL);
            slp_store(p, r, i, 0, slp_add(p, x, t));
            slp_fi(p, g, NULL, NULL);
            if (what != W_CHAIN)
                slp_else(p, f, NULL);
            if (what == W_CHAIN2)
                slp_store(p, r, i, 0, u);
            slp_fi(p, f, NULL, NULL);
            break;
        }
        case W_CALLER:
            slp_store(p, y, i, 0, slp_add(p, one_n, i));
            break;
        case W_ASSUME:
            slp_assume(p, slp_lt(p, i, len));
            slp_store(p, r, i, 0, slp_load(p, a, i, 0));
            break;
        case W_OUTER:
        case W_WITHIN:
            if (what == W_WITHIN)
            {
                m = slp_loop_begin(p, n, 0, 1, 0, NULL);
                slp_loop_independent(p, m);
            }
            t = slp_mul(p, slp_loop_index(m), len);
            f = slp_if(p, slp_lt(p, slp_load(p, z, i, 0), slp_sub(p, len, t)), 0);
            slp_store(p, r, i, 0, slp_load(p, a, i, 0));
            slp_else(p, f, NULL);
            slp_fi(p, f, NULL, NULL);
            if (what == W_WITHIN)
                slp_loop_end(p, m, NULL, NULL);
            break;
        case W_NESTED:
            m = slp_loop_begin(p, v[1], 0, 1, 0, NULL);
            slp_loop_independent(p, m);
            u = slp_add(p, slp_mul_2exp(p, i, v[0]), slp_loop_index(m));
            slp_store(p, r, u, 0, slp_load(p, a, i, 0));
            slp_loop_end(p, m, NULL, NULL);
            break;
        case N_CARRIED:
            v[0] = slp_loop_carried(l, 0);
            v[0] = slp_add(p, slp_add(p, v[0], slp_load(p, a, i, 0)), v[0]);
            break;
        case N_STORE:
            slp_store(p, r, n, 0, slp_load(p, a, i, 0));
            break;
    }

    slp_loop_end(p, l, sums ? sum : v, sums ? sum : v);
    for (k = 1; k >= 0 && what == W_LIFTED; k--)
        slp_loop_end(p, out[k], sum, sum);
    for (k = 0; k < sums; k++)
        slp_store(p, r, zero, 32 + k, (k < 9) ? sum[k] : slp_sel(p, sum[k], sum[0], init[0]));
    if (what == W_OUTER)
        slp_loop_end(p, m, NULL, NULL);
    if (what == N_CARRIED)
        slp_store(p, r, zero, 0, v[0]);
    if (what == W_CALLER)
        slp_store(p, y, one_n, 30, one_n);
    if (what == W_ONE || what == W_TWO || what == W_AFTER)
    {
        c = slp_const_z64(p, 5);
        slp_fit_length(p, 10, 10, 10);
        l = slp_loop_begin(p, c, 0, 1, 0, NULL);
        if (what == W_TWO || what == W_AFTER)
            slp_loop_independent(p, l);
        i = slp_loop_index(l);
        slp_store(p, r, i, 20, slp_add(p, slp_load(p, r, i, 0), slp_load(p, a, i, 0)));
        slp_loop_end(p, l, NULL, NULL);
    }
}

static slong
_widen_count(const slp_t p, slp_op_t op)
{
    slong ix, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        nr += (p->ins[ix].op == op);
    return nr;
}

/* Random bodies of nested ifs, with loads and stores in their arms.  Each of
 * the w iterations of the loop has the elements i + w k, k < NR_OWN, of r to
 * itself, and element i + w k has all of its indices made anew. */
#define NR_OWN 4
#define NR_POOL 12

typedef struct
{
    slp_ptr p;
    slp_arr r, a;
    slp_val i, n, zero, step;   /* (step is w) */
    slp_val pool[NR_POOL];      /* the values that may be used, */
    slong nr;                   /* and how many there are */
    int w;
}
widen_gen;

static void
_widen_push(widen_gen * g, slp_val v)
{
    if (g->nr < NR_POOL)
        g->pool[g->nr++] = v;
    else
        g->pool[NR_POOL - 1] = v;
}

static void
_widen_block(widen_gen * g, int depth, flint_rand_t state)
{
    slp_ptr p = g->p;
    slong nr = 1 + n_randint(state, 5), k;

    for (k = 0; k < nr; k++)
    {
        slp_val x = g->pool[n_randint(state, g->nr)], y = g->pool[n_randint(state, g->nr)], i = g->i, v[2], last;
        int32_t off = g->w * (int32_t) n_randint(state, NR_OWN);
        slp_cond f;
        slong nr0;
        /* (an index too, that a load after the if is of) */
        int two = (depth == 0 && n_randint(state, 3) == 0);

        slp_fit_length(p, 8, 8, 0);
        if (n_randint(state, 3) == 0)
            i = slp_add(p, i, g->zero);
        else if (off != 0 && n_randint(state, 3) == 0)
        {
            i = slp_add(p, i, g->step);
            off -= g->w;
        }

        switch (n_randint(state, (depth < 3) ? 8 : 5))
        {
            case 0: _widen_push(g, slp_add(p, x, y)); break;
            case 1: _widen_push(g, slp_load(p, n_randint(state, 3) ? g->r : g->a, i, off)); break;
            case 2:
            case 3:
            case 4: slp_store(p, g->r, i, off, x); break;
            default:
                f = slp_if(p, n_randint(state, 5) ? slp_lt(p, x, y) : slp_lt(p, g->n, g->zero), 1 + two);
                nr0 = g->nr;
                last = g->pool[NR_POOL - 1];   /* (what is made in an arm is not seen after it) */
                _widen_block(g, depth + 1, state);
                v[0] = g->pool[n_randint(state, g->nr)];
                g->nr = nr0;
                g->pool[NR_POOL - 1] = last;
                slp_fit_length(p, 2, 2, 3);
                if (two)
                    v[1] = n_randint(state, 4) ? slp_add(p, g->i, g->step) : g->i;
                slp_else(p, f, v);
                if (n_randint(state, 4) != 0)
                    _widen_block(g, depth + 1, state);
                v[0] = g->pool[n_randint(state, g->nr)];
                g->nr = nr0;
                g->pool[NR_POOL - 1] = last;
                slp_fit_length(p, 4, 5, 3);
                if (two)
                    v[1] = n_randint(state, 2) ? slp_add(p, slp_add(p, g->i, g->step), g->step) : g->i;
                slp_fi(p, f, v, v);
                _widen_push(g, v[0]);
                if (two)
                    _widen_push(g, slp_load(p, g->r, v[1], 0));
        }
    }
}

typedef void (* _widen_boxed_fn)(uint64_t *, void * const *);

static slong nr_any;

/* Returns whether the loop was widened. */
static int
_widen_random(slp_compiler_t c, gr_ctx_t ctx, slp_arena_ptr a, flint_rand_t state)
{
    widen_gen g;
    slp_t p, q[2];
    slp_val len, count;
    slp_loop l;
    slp_code_t f;
    slong iter, where, j;
    uint8_t * guard;
    int k, res, compiled, limb = _slp_ctx_limb(ctx);

    slp_init(p, ctx);
    slp_init(q[0], ctx);
    slp_init(q[1], ctx);
    slp_code_init(f);

    g.p = p;
    g.w = 2 << n_randint(state, 3);
    g.r = slp_inplace(p, SLP_MAIN);
    g.a = slp_input(p, SLP_MAIN);
    g.n = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, NR_OWN * g.w);
    count = slp_const_z64(p, g.w);
    g.zero = slp_const_z64(p, 0);
    g.step = count;
    slp_arr_len(p, g.r, len);
    slp_arr_len(p, g.a, len);
    slp_fit_length(p, 10, 10, 0);
    l = slp_loop_begin(p, count, 0, 1, 0, NULL);
    slp_loop_independent(p, l);
    g.i = slp_loop_index(l);
    g.pool[0] = slp_load(p, g.a, g.i, 0);
    g.pool[1] = slp_load(p, g.a, g.i, g.w);
    g.nr = 2;
    g.pool[NR_POOL - 1] = g.pool[0];
    _widen_block(&g, 0, state);
    slp_fit_length(p, 1, 0, 0);
    slp_loop_end(p, l, NULL, NULL);
    if (slp_verify(&where, p) != SLP_SUCCESS)
        flint_throw(FLINT_TEST_FAIL, "random program not valid, at %wd\n", where);

    _slp_arena_reset(a);
    /* with some arms only run if a lane takes them */
    guard = _slp_arena_alloc(a, p->nr_ins);
    for (j = 0; j < p->nr_ins; j++)
        guard[j] = n_randint(state, 3) != 0;
    res = (_slp_widen(q[0], p, n_randint(state, 4) ? guard : NULL, 1 << n_randint(state, 4), n_randint(state, 2), a) != 0);
    nr_any += _widen_count(q[0], SLP_OP_ANY);
    if (res)
    {
        slp_simplify(q[1], q[0]);
        slp_dce(q[1], q[1]);
    }
    compiled = (res && slp_compile(f, c, q[1], NULL) == SLP_SUCCESS);

    for (iter = 0; iter < 5 && res; iter++)
    {
        /* (small integers, in limbs or doubles) */
        ulong r[4][NR_OWN * 8], b[NR_OWN * 8];
        int64_t n = (int64_t) n_randint(state, 2) - 1;

        for (j = 0; j < NR_OWN * 8; j++)
        {
            ulong x = n_randint(state, 20), y = n_randint(state, 20);
            double d = x, e = y;

            if (!limb)
            {
                memcpy(&x, &d, sizeof(double));
                memcpy(&y, &e, sizeof(double));
            }
            b[j] = x;
            for (k = 0; k < 4; k++)
                r[k][j] = y;
        }

        for (k = 0; k < 3 + compiled; k++)
        {
            void * args[3];
            slp_srcptr s = (k == 0) ? p : q[(k == 1) ? 0 : 1];

            args[0] = r[k];
            args[1] = b;
            args[2] = &n;
            if (slp_verify(&where, s) != SLP_SUCCESS)
            {
                slp_print(s);
                flint_throw(FLINT_TEST_FAIL, "random program (%d) not valid, at %wd\n", k, where);
            }
            if (k == 3)
                ((_widen_boxed_fn) f->boxed)(NULL, args);
            else if (slp_run(NULL, s, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "random program (%d): status\n", k);
            if (memcmp(r[k], r[0], sizeof(r[0])) != 0)
            {
                slp_print(p);
                slp_print(s);
                flint_throw(FLINT_TEST_FAIL, "random program (%d), %d lanes\n", k, g.w);
            }
        }
    }

    slp_code_clear(f);
    slp_clear(p);
    slp_clear(q[0]);
    slp_clear(q[1]);
    return res;
}

TEST_FUNCTION_START(slp_widen, state)
{
    static const int widths[] = { 2, 3, 4, 8 };
    gr_ctx_t ctx;
    slp_arena_struct a;
    slong iter;
    int what, k, j, all, masks, nr_masked = 0;

    gr_ctx_init_limb(ctx);
    _slp_arena_init(&a);

    for (what = 0; what < N_NR; what++)
    for (k = 0; k < 4; k++)
    for (all = 0; all < 2; all++)
    for (masks = 0; masks < 2; masks++)
    {
        slp_t p, q[2];
        slong nr, where;
        uint8_t * guard;

        _widen_program(p, what, widths[k], ctx);
        if (slp_verify(&where, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("program %d not valid, at %wd\n", what, where);
        slp_init(q[0], ctx);
        slp_init(q[1], ctx);
        _slp_arena_reset(&a);
        /* (and with every arm only run if a lane takes it) */
        guard = _slp_arena_alloc(&a, p->nr_ins);
        memset(guard, 1, p->nr_ins);
        nr = _slp_widen(q[0], p, all ? guard : NULL, 1 << n_randint(state, 4), masks, &a);
        /* (under masks some more can be) */
        nr_masked += (masks && what >= W_NR && nr != 0);
        if ((masks ? nr < (what < W_NR) + (what == W_TWO) : nr != (what < W_NR) + (what == W_TWO))
                || (nr == 0 && q[0]->nr_ins != 0))
            TEST_FUNCTION_FAIL("program %d, %d lanes: %wd widened\n", what, widths[k], nr);

        if (nr != 0)
        {
            slp_simplify(q[1], q[0]);
            slp_dce(q[1], q[1]);

            for (iter = 0; iter < 20; iter++)
            {
                ulong r[3][LEN], a0[LEN];
                int64_t z[LEN], y[3][LEN], n = n_randint(state, 7);
                slp_srcptr s;

                for (j = 0; j < LEN; j++)
                {
                    a0[j] = n_randint(state, 2) ? n_randlimb(state) : n_randint(state, 10);
                    r[0][j] = n_randlimb(state);
                    y[0][j] = n_randint(state, 100);
                    z[j] = j;
                }
                for (j = widths[k] - 1; j > 0; j--)
                {
                    slong i = n_randint(state, j + 1);
                    FLINT_SWAP(int64_t, z[j], z[i]);
                }
                for (j = 1; j < 3; j++)
                {
                    memcpy(r[j], r[0], sizeof(r[0]));
                    memcpy(y[j], y[0], sizeof(y[0]));
                }

                for (j = 0; j < 3; j++)
                {
                    void * args[5];

                    args[0] = r[j];
                    args[1] = a0;
                    args[2] = z;
                    args[3] = y[j];
                    args[4] = &n;
                    s = (j == 0) ? p : q[j - 1];
                    if (slp_verify(&where, s) != SLP_SUCCESS)
                    {
                        slp_print(s);
                        TEST_FUNCTION_FAIL("program %d (%d) not valid, at %wd\n", what, j, where);
                    }
                    if (slp_run(NULL, s, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("program %d (%d): status\n", what, j);
                    if (memcmp(r[j], r[0], sizeof(r[0])) != 0 || memcmp(y[j], y[0], sizeof(y[0])) != 0)
                    {
                        slp_print(p);
                        slp_print(s);
                        TEST_FUNCTION_FAIL("program %d (%d), %d lanes\n", what, j, widths[k]);
                    }
                }
            }

            /* vectors are loaded and stored whole, and what is uniform is
               not made a vector before it has to be */
            /* (the loops around a sum carry its lanes) */
            for (j = 0; j < q[0]->nr_ins; j++)
                if (what == W_LIFTED && q[0]->ins[j].op == SLP_OP_LOOP_BEGIN)
                    for (iter = 1; iter <= W_NR_SUMS; iter++)
                        if (q[0]->vals[q[0]->ins[j].out0 + iter].lanes != widths[k])
                            TEST_FUNCTION_FAIL("sum %wd not carried in lanes\n", iter - 1);
            if (what == W_PLAIN && (q[1]->nr_ins != 4 || _widen_count(q[1], SLP_OP_LOAD) != 2))
                TEST_FUNCTION_FAIL("plain: %wd instructions\n", q[1]->nr_ins);
            if (what == W_UNIFORM && (_widen_count(q[1], SLP_OP_LOAD) != 2
                        || _widen_count(q[1], SLP_OP_BROADCAST) != 1))
                TEST_FUNCTION_FAIL("uniform loads\n");
            /* no if is left, but for the uniform one, and no assume; what is
               the same in both arms stays a scalar */
            if (!all && (what == W_SELECT || what == W_ARM)
                    && (_widen_count(q[0], SLP_OP_IF) != (what == W_ARM)
                        || _widen_count(q[0], SLP_OP_ASSUME) != 0
                        || _widen_count(q[0], SLP_OP_SEL) != ((what == W_SELECT) ? 4 : 1)))
                TEST_FUNCTION_FAIL("program %d: ifs, assumes or sels\n", what);
            if (what == W_SAME && (_widen_count(q[0], SLP_OP_SEL) != 1 || _widen_count(q[0], SLP_OP_ASSUME) != 1))
                TEST_FUNCTION_FAIL("program %d: sels or assumes\n", what);
            /* what both arms store is one store, that loads nothing (y by
               lanes) */
            if (!all && !masks && ((what == W_BOTH && (_widen_count(q[1], SLP_OP_STORE) != 1 + widths[k]
                            || _widen_count(q[1], SLP_OP_LOAD) != 1))
                    || ((what == W_CHAIN || what == W_CHAIN2) && (_widen_count(q[1], SLP_OP_STORE) != 1
                            || _widen_count(q[1], SLP_OP_LOAD) != 2))
                    || (what == W_INNER && (_widen_count(q[1], SLP_OP_STORE) != 1
                            || _widen_count(q[1], SLP_OP_LOAD) != 3))))
            {
                slp_print(q[1]);
                TEST_FUNCTION_FAIL("program %d: loads or stores\n", what);
            }
            if (what == W_NESTED && _widen_count(q[1], SLP_OP_LOOP_BEGIN) != 1)
                TEST_FUNCTION_FAIL("nested loops\n");
        }

        slp_clear(p);
        slp_clear(q[0]);
        slp_clear(q[1]);
    }

    if (nr_masked == 0)
        TEST_FUNCTION_FAIL("nothing widened by masks alone\n");

    {
        slp_compiler_t c;
        gr_ctx_t dbl;
        slong nr = 0, nr_iter = 1000 * flint_test_multiplier();

        slp_compiler_init(c);
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
        for (iter = 0; iter < nr_iter; iter++)
            nr += _widen_random(c, (iter % 2) ? ctx : dbl, &a, state);
        if (2 * nr < nr_iter)
            TEST_FUNCTION_FAIL("%wd of %wd random programs widened\n", nr, nr_iter);
        if (nr_any < nr_iter)
            TEST_FUNCTION_FAIL("%wd arms run only if taken\n", nr_any);
        /* (the ring may be gone when c is used next) */
        slp_compiler_clear(c);
        gr_ctx_clear(dbl);
    }

    _slp_arena_clear(&a);
    gr_ctx_clear(ctx);

    TEST_FUNCTION_END(state);
}

#undef LEN
#undef NR_OWN
#undef NR_POOL
