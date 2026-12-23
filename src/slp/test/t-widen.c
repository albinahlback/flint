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
    W_NR,

    /* and these are not */
    N_UNMARKED = W_NR,
    N_COUNT,            /* n times */
    N_CARRIED,          /* s = s + a[i] */
    N_IF,               /* a condition that varies, of loads and stores, */
    N_LOAD,             /* of a load, */
    N_DIV,              /* of a quotient, */
    N_ARM,              /* of a loop, */
    N_REST,             /* of a load after an if in the arm */
    N_LOOP,             /* a count, */
    N_DO,               /* the condition of a do loop */
    N_STORE,            /* r[n] = a[i] */
    N_NR
};

static void
_widen_program(slp_t p, int what, int w, gr_ctx_t ctx)
{
    slp_arr r, a, z, y;
    slp_val n, len, c, zero, one, i, x, t, u, v[4], init[3], one_n = SLP_NONE;
    slp_loop l, m;
    slp_do h;
    slp_cond f;
    ulong o = 0;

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

    l = slp_loop_begin(p, (what == N_COUNT) ? n : c, 0, 1, (what == N_CARRIED), init);
    if (what != N_UNMARKED)
        slp_loop_independent(p, l);
    i = slp_loop_index(l);

    switch (what)
    {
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
                x = slp_add(p, x, slp_load(p, a, i, 1));
            }
            else if (what == N_LOAD || what == W_AFTER)
                x = slp_load(p, a, i, 1);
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
        case W_CALLER:
            slp_store(p, y, i, 0, slp_add(p, one_n, i));
            break;
        case W_ASSUME:
            slp_assume(p, slp_lt(p, i, len));
            slp_store(p, r, i, 0, slp_load(p, a, i, 0));
            break;
        case W_NESTED:
            m = slp_loop_begin(p, v[1], 0, 1, 0, NULL);
            slp_loop_independent(p, m);
            u = slp_add(p, slp_mul_2exp(p, i, v[0]), slp_loop_index(m));
            slp_store(p, r, u, 0, slp_load(p, a, i, 0));
            slp_loop_end(p, m, NULL, NULL);
            break;
        case N_CARRIED:
            v[0] = slp_add(p, slp_loop_carried(l, 0), slp_load(p, a, i, 0));
            break;
        case N_STORE:
            slp_store(p, r, n, 0, slp_load(p, a, i, 0));
            break;
    }

    slp_loop_end(p, l, v, v);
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

TEST_FUNCTION_START(slp_widen, state)
{
    static const int widths[] = { 2, 3, 4, 8 };
    gr_ctx_t ctx;
    slp_arena_struct a;
    slong iter;
    int what, k, j;

    gr_ctx_init_limb(ctx);
    _slp_arena_init(&a);

    for (what = 0; what < N_NR; what++)
    for (k = 0; k < 4; k++)
    {
        slp_t p, q[2];
        slong nr, where;

        _widen_program(p, what, widths[k], ctx);
        if (slp_verify(&where, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("program %d not valid, at %wd\n", what, where);
        slp_init(q[0], ctx);
        slp_init(q[1], ctx);
        _slp_arena_reset(&a);
        nr = _slp_widen(q[0], p, &a);
        if (nr != (what < W_NR) + (what == W_TWO) || (nr == 0 && q[0]->nr_ins != 0))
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
            if (what == W_PLAIN && (q[1]->nr_ins != 4 || _widen_count(q[1], SLP_OP_LOAD) != 2))
                TEST_FUNCTION_FAIL("plain: %wd instructions\n", q[1]->nr_ins);
            if (what == W_UNIFORM && (_widen_count(q[1], SLP_OP_LOAD) != 2
                        || _widen_count(q[1], SLP_OP_BROADCAST) != 1))
                TEST_FUNCTION_FAIL("uniform loads\n");
            /* no if is left, but for the uniform one, and no assume; what is
               the same in both arms stays a scalar */
            if ((what == W_SELECT || what == W_ARM)
                    && (_widen_count(q[0], SLP_OP_IF) != (what == W_ARM)
                        || _widen_count(q[0], SLP_OP_ASSUME) != 0
                        || _widen_count(q[0], SLP_OP_SEL) != ((what == W_SELECT) ? 4 : 1)))
                TEST_FUNCTION_FAIL("program %d: ifs, assumes or sels\n", what);
            if (what == W_SAME && (_widen_count(q[0], SLP_OP_SEL) != 1 || _widen_count(q[0], SLP_OP_ASSUME) != 1))
                TEST_FUNCTION_FAIL("program %d: sels or assumes\n", what);
            if (what == W_NESTED && _widen_count(q[1], SLP_OP_LOOP_BEGIN) != 1)
                TEST_FUNCTION_FAIL("nested loops\n");
        }

        slp_clear(p);
        slp_clear(q[0]);
        slp_clear(q[1]);
    }

    _slp_arena_clear(&a);
    gr_ctx_clear(ctx);

    TEST_FUNCTION_END(state);
}

#undef LEN
