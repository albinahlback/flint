/*
    Copyright (C) 2027 Albin Ahlbäck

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
#include "mpn_mod.h"
#include "slp.h"
#include "../jit.h"

#define MAX_N 21        /* iterations, */
#define MAX_K 4         /* limbs, */
#define MAX_E 3         /* elements an iteration, */
#define TURNS_LEN (MAX_E * MAX_N + 4)
#define TURNS_POOL 24   /* and values to choose from */

typedef void (* _turns_boxed_fn)(uint64_t *, void * const *);

typedef struct
{
    slp_ptr p;
    slp_arr r, a;
    slp_val i, n2, pool[TURNS_POOL];
    slong nr;
    int e;
}
turns_gen;

static slp_val
_turns_pick(turns_gen * g, flint_rand_t state)
{
    return g->pool[n_randint(state, g->nr)];
}

/* Some ops on the values there are, and ifs, and loops inside. */
static void
_turns_block(turns_gen * g, int depth, flint_rand_t state)
{
    slong k, nr = 1 + n_randint(state, 5);
    slp_ptr p = g->p;

    for (k = 0; k < nr && g->nr + 1 < TURNS_POOL; k++)
    {
        slp_val x = _turns_pick(g, state), y = _turns_pick(g, state), v;

        slp_fit_length(p, 4, 6, 8);
        switch (n_randint(state, depth < 2 ? 8 : 5))
        {
            case 0: v = slp_add(p, x, y); break;
            case 1: v = slp_sub(p, x, y); break;
            case 2: v = slp_sqr(p, x); break;
            case 3: v = slp_fma(p, x, y, _turns_pick(g, state)); break;
            case 4: case 5: v = slp_mul(p, x, y); break;
            case 6:
            {
                /* by the index, or by what is the same in all */
                slp_val c = slp_lt(p, n_randint(state, 2) ? g->i : slp_const_z64(p, 3), g->n2), t;
                slp_cond h = slp_if(p, c, 1);
                slong nr0 = g->nr;

                _turns_block(g, depth + 1, state);
                t = _turns_pick(g, state);
                g->nr = nr0;
                slp_fit_length(p, 2, 2, 4);
                slp_else(p, h, &t);
                _turns_block(g, depth + 1, state);
                t = _turns_pick(g, state);
                g->nr = nr0;
                slp_fit_length(p, 2, 2, 4);
                slp_fi(p, h, &t, &v);
                break;
            }
            default:
            {
                slong nr0 = g->nr;
                slp_loop l = slp_loop_begin(p, n_randint(state, 2) ? slp_const_z64(p, 1 + n_randint(state, 3)) : g->n2,
                        0, 1, 1, &x);

                g->pool[g->nr++] = slp_loop_carried(l, 0);
                _turns_block(g, depth + 1, state);
                x = _turns_pick(g, state);
                g->nr = nr0;
                slp_fit_length(p, 2, 2, 4);
                slp_loop_end(p, l, &x, &v);
            }
        }
        g->pool[g->nr++] = v;
    }
}

/* r[e i + j] = some function of r[e i + ...], a[e i + ...] and what is the same in all iterations, and maybe a
 * sum.  The count is c, or an argument if c = 0; in two loops if nest. */
static void
_turns_program(slp_t p, gr_ctx_t ctx, slong c, int nest, flint_rand_t state)
{
    turns_gen g;
    slp_val n, len, zero, s[1];
    slp_loop l, m;
    int j, sum = n_randint(state, 3) == 0;

    slp_init(p, ctx);
    g.p = p;
    g.e = 1 + n_randint(state, MAX_E);
    g.r = slp_inplace(p, SLP_MAIN);
    g.a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    g.n2 = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, TURNS_LEN);
    slp_arr_len(p, g.r, len);
    slp_arr_len(p, g.a, len);
    zero = slp_const_z64(p, 0);
    slp_fit_length(p, 30, 30, 20);
    s[0] = slp_load(p, g.a, zero, TURNS_LEN - 1);
    g.pool[0] = slp_load(p, g.a, zero, TURNS_LEN - 2);
    if (c != 0)
        n = slp_const_z64(p, c);
    if (nest)
    {
        l = slp_loop_begin(p, slp_const_z64(p, 3), 0, 1, sum, s);
        slp_loop_independent(p, l);
        s[0] = sum ? slp_loop_carried(l, 0) : s[0];
        m = slp_loop_begin(p, slp_const_z64(p, 7), 0, 1, sum, s);
        g.i = slp_add(p, slp_mul(p, slp_loop_index(l), slp_const_z64(p, 7)), slp_loop_index(m));
    }
    else
    {
        m = slp_loop_begin(p, n, 0, 1, sum, s);
        g.i = slp_loop_index(m);
    }
    slp_loop_independent(p, m);
    s[0] = sum ? slp_loop_carried(m, 0) : s[0];
    n = (g.e == 1) ? g.i : slp_mul(p, g.i, slp_const_z64(p, g.e));
    for (g.nr = 1, j = 0; j < g.e; j++)
    {
        g.pool[g.nr++] = slp_load(p, g.r, n, j);
        g.pool[g.nr++] = slp_load(p, g.a, n, j);
    }
    _turns_block(&g, 0, state);
    slp_fit_length(p, 12, 12, 8);
    for (j = 0; j < g.e; j++)
        slp_store(p, g.r, n, j, g.pool[g.nr - 1 - j]);
    if (sum)
        s[0] = slp_add(p, s[0], _turns_pick(&g, state));
    slp_loop_end(p, m, s, s);
    if (nest)
        slp_loop_end(p, l, s, s);
    slp_store(p, g.r, zero, TURNS_LEN - 1, s[0]);
}

/* A loop of n iterations, each of N products one after the other, or w products that do not wait for another. */
static void
_turns_chain(slp_t p, gr_ctx_t ctx, slong n, int N, int w)
{
    slp_arr r, a;
    slp_val len, x, y[16], i;
    slp_loop l;
    int j, k;

    slp_init(p, ctx);
    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    len = (n == 0) ? slp_scalar(p, SLP_Z64) : slp_const_z64(p, n);
    slp_arr_len(p, r, len);
    slp_arr_len(p, a, len);
    slp_fit_length(p, N * w + 2 * w + 10, N * w + 2 * w + 10, 4);
    l = slp_loop_begin(p, len, 0, 1, 0, NULL);
    slp_loop_independent(p, l);
    i = slp_loop_index(l);
    x = slp_load(p, a, i, 0);
    for (k = 0; k < w; k++)
        y[k] = slp_add(p, x, (k == 0) ? x : y[k - 1]);
    for (j = 0; j < N; j++)
        for (k = 0; k < w; k++)
            y[k] = slp_mul(p, y[k], x);
    for (k = 1; k < w; k++)
        y[0] = slp_add(p, y[0], y[k]);
    slp_store(p, r, i, 0, y[0]);
    slp_loop_end(p, l, NULL, NULL);
}

static void
_turns_elem(ulong * x, slong nr, gr_ctx_t ctx, flint_rand_t state)
{
    slong k = MPN_MOD_CTX_NLIMBS(ctx), i;

    for (i = 0; i < nr; i++)
    {
        flint_mpn_urandomb(x + k * i, state, 64 * k);
        if (mpn_cmp(x + k * i, MPN_MOD_CTX_MODULUS(ctx), k) >= 0)
            mpn_tdiv_qr((ulong [MAX_K + 1]) { 0 }, x + k * i, 0, x + k * i, k, MPN_MOD_CTX_MODULUS(ctx), k);
    }
}

/* The ops op of p, and the lanes of its values at most in lanes. */
static slong
_turns_count(int * lanes, const slp_t p, slp_op_t op)
{
    slong nr = 0, k;

    for (k = 0; k < p->nr_ins; k++)
        nr += (p->ins[k].op == op);
    for (*lanes = 1, k = 0; k < p->nr_vals; k++)
        *lanes = FLINT_MAX(*lanes, p->vals[k].lanes);
    return nr;
}

TEST_FUNCTION_START(slp_turns, state)
{
    slp_compiler_t c;
    slong iter, any = 0;
    int w, k, lanes;

    slp_compiler_init(c);

    /* as many products at a time, and a rest of what is left; none of several lanes */
    {
        gr_ctx_t ctx;
        slong n;

        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, (ulong []) { 13, 5, UWORD(1) << 50 }, 3));
        for (n = 0; n < 70; n += (n < 10) ? 1 : 7)
            for (w = 2; w <= 4; w *= 2)
            {
                slp_t p;
                slong nr, want = (n == 0) ? w + 1 : (n < w) ? n : w + n % w;
                int ok;

                _turns_chain(p, ctx, n, 1, 1);
                _slp_compiler_optimize(c, p, 0);
                FLINT_SWAP(slp_struct, c->base, c->work);
                ok = _slp_compiler_turns(c, &c->base, w, 0);
                if (ok != (n != 1))
                    TEST_FUNCTION_FAIL("%wd iterations, %d in turns: returned %d\n", n, w, ok);
                nr = _turns_count(&lanes, &c->work, SLP_OP_MUL);
                if (ok && (nr != want || lanes != 1))
                    TEST_FUNCTION_FAIL("%wd iterations, %d in turns: %wd products, %d lanes\n", n, w, nr, lanes);
                slp_clear(p);
                _slp_reset(&c->base, c->limb);
                _slp_reset(&c->work, c->limb);
                _slp_reset(&c->tmp, c->limb);
            }
        gr_ctx_clear(ctx);
    }

    /* of nested loops, the innermost */
    for (w = 2; w <= 4; w *= 2)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr r;
        slp_val len, i, x;
        slp_loop l, m;
        slong nr;

        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, (ulong []) { 13, 5, UWORD(1) << 50 }, 3));
        slp_init(p, ctx);
        r = slp_inplace(p, SLP_MAIN);
        len = slp_const_z64(p, 16 * 13);
        slp_arr_len(p, r, len);
        slp_fit_length(p, 12, 12, 0);
        l = slp_loop_begin(p, slp_const_z64(p, 16), 0, 1, 0, NULL);
        slp_loop_independent(p, l);
        m = slp_loop_begin(p, slp_const_z64(p, 13), 0, 1, 0, NULL);
        slp_loop_independent(p, m);
        i = slp_add(p, slp_mul(p, slp_loop_index(l), slp_const_z64(p, 13)), slp_loop_index(m));
        x = slp_load(p, r, i, 0);
        slp_store(p, r, i, 0, slp_sqr(p, x));
        slp_loop_end(p, m, NULL, NULL);
        slp_loop_end(p, l, NULL, NULL);
        _slp_compiler_optimize(c, p, 0);
        FLINT_SWAP(slp_struct, c->base, c->work);
        if (!_slp_compiler_turns(c, &c->base, w, 0))
            TEST_FUNCTION_FAIL("nested loops, %d in turns: none\n", w);
        nr = _turns_count(&lanes, &c->work, SLP_OP_SQR);
        if (nr != w + 1 || lanes != 1)
            TEST_FUNCTION_FAIL("nested loops, %d in turns: %wd squares, %d lanes\n", w, nr, lanes);
        slp_clear(p);
        _slp_reset(&c->base, c->limb);
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        gr_ctx_clear(ctx);
    }

    /* what is chosen: for chains, but not if there is nothing to be done meanwhile, nor where the code then is
       not in the cache any more */
    {
        static const struct { int arch, limbs, N, w; slong n; int turns; } T[] = {
            { 0, 2, 32, 1, 0, 1 }, { 0, 3, 16, 1, 40, 1 }, { 0, 4, 1, 12, 0, 0 }, { 0, 4, 32, 1, 1, 0 },
            { 1, 2, 32, 1, 0, 1 }, { 1, 4, 12, 1, 0, 1 }, { 1, 4, 1, 12, 0, 0 }, { 1, 4, 64, 1, 0, 0 },
        };

        for (k = 0; k < (int) (sizeof(T) / sizeof(T[0])); k++)
        {
            slp_target_struct t;
            slp_opts_struct opts = { &t, 0 };
            slp_code_t f;
            slp_t p;
            gr_ctx_t ctx;
            ulong n[4] = { 13, 5, 7, 9 };

            n[T[k].limbs - 1] = UWORD(1) << 62;
            GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, n, T[k].limbs));
            memset(&t, 0, sizeof(t));
            t.arch = T[k].arch ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64;
            if (T[k].arch)
            {
                t.model = SLP_MODEL_GOLDEN_COVE;
                t.features = SLP_X86_BMI2 | SLP_X86_ADX;
            }
            _turns_chain(p, ctx, T[k].n, T[k].N, T[k].w);
            slp_code_init(f);
            if (slp_compile(f, c, p, &opts) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("loop %d not compiled\n", k);
            if ((c->turns < 1) != T[k].turns)
                TEST_FUNCTION_FAIL("loop %d: estimated at %f of the time without turns\n", k, c->turns);
            /* (the loads of limbs: of two iterations or more, and those of one left over) */
            if (T[k].turns && _turns_count(&lanes, &c->work, SLP_OP_LOAD) < 3 * T[k].limbs - (T[k].n != 0) * T[k].limbs)
                TEST_FUNCTION_FAIL("loop %d: not compiled in turns\n", k);
            slp_code_clear(f);
            slp_clear(p);
            gr_ctx_clear(ctx);
        }
    }

    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        ulong n[MAX_K];
        slong K = 2 + n_randint(state, MAX_K - 1), c0 = n_randint(state, 2) ? n_randint(state, MAX_N + 1) : 0, where, size, j;
        int nest = n_randint(state, 4) == 0, compiled, ok;
        static ulong a[TURNS_LEN * MAX_K], r0[TURNS_LEN * MAX_K], r[2][TURNS_LEN * MAX_K];

        for (j = 0; j < K; j++)
            n[j] = n_randlimb(state);
        n[K - 1] = (n[K - 1] | 1) >> n_randint(state, 2);
        n[K - 1] += (n[K - 1] == 0);
        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, n, K));
        size = TURNS_LEN * K * sizeof(ulong);
        _turns_program(p, ctx, c0, nest, state);
        if (slp_verify(&where, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("random program not valid, at %wd\n", where);

        slp_code_init(f);
        for (w = 1; w <= 4; w *= 2)
        {
            slong nn;

            /* (1: compiled, with what is estimated to be best) */
            compiled = ok = 0;
            if (w == 1)
                compiled = (slp_compile(f, c, p, NULL) == SLP_SUCCESS && f->boxed != NULL);
            else
            {
                _slp_compiler_optimize(c, p, 0);
                FLINT_SWAP(slp_struct, c->base, c->work);
                ok = _slp_compiler_turns(c, &c->base, w, 0);
                any += ok;
                (void) _turns_count(&lanes, &c->work, SLP_OP_MUL);
                if (ok && lanes != 1)
                    TEST_FUNCTION_FAIL("values of %d lanes\n", lanes);
            }

            for (nn = (c0 != 0 || nest) ? MAX_N : 0; (compiled || ok) && nn <= MAX_N; nn += 1 + n_randint(state, 4))
            {
                int64_t nr = nn, n2 = n_randint(state, 6);
                void * args[4];

                _turns_elem(a, TURNS_LEN, ctx, state);
                _turns_elem(r0, TURNS_LEN, ctx, state);
                memcpy(r[0], r0, size);
                memcpy(r[1], r0, size);
                args[1] = a;
                args[2] = &nr;
                args[3] = &n2;
                args[0] = r[0];
                if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("random program: status\n");
                args[0] = r[1];
                if (compiled)
                    ((_turns_boxed_fn) f->boxed)(NULL, args);
                else if (slp_run(NULL, &c->work, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    TEST_FUNCTION_FAIL("random program, %d in turns: status\n", w);
                if (memcmp(r[0], r[1], size) != 0)
                {
                    slp_print(p);
                    slp_print(&c->work);
                    TEST_FUNCTION_FAIL("%s, %d in turns, n = %wd of %wd limbs\n", compiled ? "compiled" : "run", w, nn, K);
                }
            }
            _slp_reset(&c->base, c->limb);
            _slp_reset(&c->work, c->limb);
            _slp_reset(&c->tmp, c->limb);
        }
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }
    if (any < 300 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd in turns\n", any);

    slp_compiler_clear(c);
    TEST_FUNCTION_END(state);
}

#undef MAX_N
#undef MAX_K
#undef MAX_E
#undef TURNS_LEN
#undef TURNS_POOL
