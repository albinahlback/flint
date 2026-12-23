/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "ulong_extras.h"
#include "gr.h"
#include "slp.h"

/* A load of a[ki i + kj j + kn n + off], for a of length ln n, or l if ln = 0,
 * in an arm of an if in loops over i < n, or i < n - l if ln != 0, and over
 * j < m, or j < i if m = 0.  With near, the
 * elements off - 1 and off + near of the same index are loaded in the body. */
typedef struct
{
    int ki, kj, kn, off, ln, l, m, near;
    int exists;         /* what is expected */
}
exists_case;

static const exists_case cases[] =
{
    { 1, 0, 0,  0,  1, 0, 3, -1,  1 },
    { 1, 0, 0,  1,  1, 0, 3, -1,  0 },
    { 1, 0, 0, -1,  1, 0, 3, -1,  0 },
    { 1, 0, 0,  1,  1, 1, 3, -1,  1 },
    {-1, 0, 1, -1,  1, 0, 3, -1,  1 },
    {-1, 0, 1,  0,  1, 0, 3, -1,  0 },
    { 0, 0, 0,  0,  1, 0, 3, -1,  1 },   /* (n >= 1 in the loop) */
    { 0, 0, 0,  1,  1, 0, 3, -1,  0 },
    { 2, 0, 0,  1,  2, 0, 3, -1,  1 },
    { 3, 1, 0,  0,  3, 0, 3, -1,  1 },
    { 3, 1, 0,  0,  3, 0, 4, -1,  0 },
    { 0, 1, 0,  0,  0, 3, 3, -1,  1 },
    { 0, 1, 0,  0,  0, 2, 3, -1,  0 },
    { 1, 0, 0,  0,  0, 9, 3, -1,  0 },
    { 0, 1, 0,  0,  1, 0, 0, -1,  1 },
    { 1,-1, 0, -1,  1, 0, 0, -1,  1 },
    { 1, 1, 0,  0,  2, 0, 0, -1,  1 },
    { 0, 0, 1,  0,  0, 9, 3,  0,  1 },
    { 0, 0, 1,  0,  0, 9, 3, -1,  0 },
};

static slp_val
_exists_index(slp_t p, slp_val i, slp_val j, slp_val n, const exists_case * c)
{
    slp_val ki = slp_const_z64(p, c->ki), kj = slp_const_z64(p, c->kj), kn = slp_const_z64(p, c->kn);

    slp_fit_length(p, 10, 10, 0);
    return slp_add(p, slp_add(p, slp_mul(p, i, ki), slp_mul(p, kj, j)), slp_mul(p, n, kn));
}

static int
_exists(const exists_case * c, gr_ctx_t ctx, slp_arena_ptr a)
{
    slp_t p;
    slp_arr arr;
    slp_val n, m, i, j, len, cond, one, k;
    slp_loop li, lj;
    slp_cond f;
    uint8_t r[64];
    slong ix, nr, where;

    slp_init(p, ctx);
    arr = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    cond = slp_scalar(p, SLP_CARRY);
    slp_fit_length(p, 40, 40, 0);
    m = slp_const_z64(p, c->m);
    len = (c->ln == 0) ? slp_const_z64(p, c->l) : n;
    slp_arr_len(p, arr, len);
    if (c->ln != 0)
        slp_arr_times(p, arr, slp_const_z64(p, c->ln));
    one = slp_const_z64(p, c->l);
    slp_fit_length(p, 40, 40, 0);
    li = slp_loop_begin(p, (c->ln == 0) ? n : slp_sub(p, n, one), 0, 1, 0, NULL);
    i = slp_loop_index(li);
    lj = slp_loop_begin(p, (c->m == 0) ? i : m, 0, 1, 0, NULL);
    j = slp_loop_index(lj);
    f = slp_if(p, cond, 0);
    k = _exists_index(p, i, j, n, c);
    (void) slp_load(p, arr, k, c->off);
    slp_else(p, f, NULL);
    slp_fi(p, f, NULL, NULL);
    if (c->near >= 0)
    {
        k = _exists_index(p, i, j, n, c);
        (void) slp_load(p, arr, k, c->off - 1);
        (void) slp_load(p, arr, k, c->off + c->near);
    }
    slp_loop_end(p, lj, NULL, NULL);
    slp_loop_end(p, li, NULL, NULL);

    if (slp_verify(&where, p) != SLP_SUCCESS || p->nr_ins > 64)
        flint_throw(FLINT_TEST_FAIL, "not valid, at %wd\n", where);

    _slp_arena_reset(a);
    nr = _slp_exists(r, p, a);
    for (ix = 0; ix < p->nr_ins; ix++)
        nr -= r[ix];
    if (nr != 0)
        flint_throw(FLINT_TEST_FAIL, "wrong count\n");
    for (ix = 0; ix < p->nr_ins; ix++)
        nr += r[ix];
    slp_clear(p);
    return nr != 0;
}

/* Other programs, of an access to a[k] in an arm, for scalars k and n and a
 * of n elements, of which none exists for all that is known. */
enum
{
    E_AFTER,        /* a[0], after a loop to n */
    E_HOME,         /* a[k] after a loop with it */
    E_ARRAY,        /* a[k] after b[k] */
    E_BELOW,        /* a[k] after a[k + 1], */
    E_ABOVE,        /* or after a[k - 1] */
    E_LARGE,        /* a[(2^50 + 1) i - 2^50 i], i < n */
    E_NR
};

static int
_exists_none(int what, gr_ctx_t ctx, slp_arena_ptr a)
{
    slp_t p;
    slp_arr arr, b;
    slp_val n, k, cond, c, d;
    slp_loop l;
    slp_cond f;
    uint8_t r[64];
    slong nr, where;

    slp_init(p, ctx);
    arr = slp_input(p, SLP_MAIN);
    b = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    k = slp_scalar(p, SLP_Z64);
    cond = slp_scalar(p, SLP_CARRY);
    slp_arr_len(p, arr, n);
    slp_arr_len(p, b, n);
    c = slp_const_z64(p, ((int64_t) 1 << 50) + 1);
    d = slp_const_z64(p, (int64_t) 1 << 50);
    slp_fit_length(p, 40, 40, 0);

    l = slp_loop_begin(p, n, 0, 1, 0, NULL);
    if (what == E_HOME)
        (void) slp_load(p, arr, k, 0);
    if (what == E_LARGE)
        k = slp_sub(p, slp_mul(p, slp_loop_index(l), c), slp_mul(p, slp_loop_index(l), d));
    else
        slp_loop_end(p, l, NULL, NULL);
    if (what == E_ARRAY)
        (void) slp_load(p, b, k, 0);
    if (what == E_BELOW || what == E_ABOVE)
        (void) slp_load(p, arr, k, (what == E_BELOW) ? 1 : -1);
    if (what == E_AFTER)
        k = slp_const_z64(p, 0);
    slp_fit_length(p, 5, 5, 0);
    f = slp_if(p, cond, 0);
    (void) slp_load(p, arr, k, 0);
    slp_else(p, f, NULL);
    slp_fi(p, f, NULL, NULL);
    if (what == E_LARGE)
        slp_loop_end(p, l, NULL, NULL);

    if (slp_verify(&where, p) != SLP_SUCCESS || p->nr_ins > 64)
        flint_throw(FLINT_TEST_FAIL, "not valid, at %wd\n", where);
    _slp_arena_reset(a);
    nr = _slp_exists(r, p, a);
    slp_clear(p);
    return nr == 0;
}

/* Whether the element is there for all small n. */
static int
_exists_all(const exists_case * c)
{
    int n, i, j, k;

    for (n = 1; n <= 8; n++)
        for (i = 0; i < ((c->ln == 0) ? n : n - c->l); i++)
            for (j = 0; j < ((c->m == 0) ? i : c->m); j++)
            {
                k = c->ki * i + c->kj * j + c->kn * n + c->off;
                if (k < 0 || k >= ((c->ln == 0) ? c->l : c->ln * n))
                    return 0;
            }
    return 1;
}

TEST_FUNCTION_START(slp_exists, state)
{
    gr_ctx_t ctx;
    slp_arena_struct a;
    slong iter, nr = 0, nr_all = 0;
    size_t k;

    gr_ctx_init_limb(ctx);
    _slp_arena_init(&a);

    for (k = 0; k < sizeof(cases) / sizeof(cases[0]); k++)
        if (_exists(cases + k, ctx, &a) != cases[k].exists)
            TEST_FUNCTION_FAIL("case %d\n", (int) k);

    for (k = 0; k < E_NR; k++)
        if (!_exists_none((int) k, ctx, &a))
            TEST_FUNCTION_FAIL("program %d\n", (int) k);

    /* what is found is so, and most that is so is found */
    for (iter = 0; iter < 5000 * flint_test_multiplier(); iter++)
    {
        exists_case c;
        int r, all;

        c.ki = (int) n_randint(state, 5) - 2;
        c.kj = (int) n_randint(state, 5) - 2;
        c.kn = (int) n_randint(state, 4) - 1;
        c.off = (int) n_randint(state, 7) - 3;
        c.ln = (int) n_randint(state, 4);
        c.l = (c.ln == 0) ? (int) n_randint(state, 9) : (int) n_randint(state, 5) - 2;
        c.m = (int) n_randint(state, 4);
        c.near = -1;
        r = _exists(&c, ctx, &a);
        all = _exists_all(&c);
        if (r && !all)
            TEST_FUNCTION_FAIL("%d i + %d j + %d n + %d, length %d n, %d, m = %d\n",
                    c.ki, c.kj, c.kn, c.off, c.ln, c.l, c.m);
        nr += r;
        nr_all += all;
    }
    if (3 * nr < 2 * nr_all)
        TEST_FUNCTION_FAIL("%wd found of %wd\n", nr, nr_all);

    _slp_arena_clear(&a);
    gr_ctx_clear(ctx);

    TEST_FUNCTION_END(state);
}
