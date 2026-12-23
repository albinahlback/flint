/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "dfloat.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

#define COST_KINDS 8

/* The program of a kind for one instance, over a ring of floats, or for
 * kind 0 of any; n is the count of its loop, if it has one. */
static void
_cost_program(slp_t p, int kind, slong n)
{
    slp_arr a, b, r;
    slp_val len, i, s, t, v[16];
    slp_loop l;
    slong j, h;

    a = slp_input(p, SLP_MAIN);
    b = slp_input(p, SLP_MAIN);
    r = slp_inplace(p, SLP_MAIN);
    len = slp_const_z64(p, FLINT_MAX(n, 16));
    slp_arr_len(p, a, len);
    slp_arr_len(p, b, len);
    slp_arr_len(p, r, len);
    i = slp_const_z64(p, 0);
    len = slp_const_z64(p, n);
    slp_fit_length(p, 200, 200, 20);

    switch (kind)
    {
        case 0:     /* a sum of products: each waits for the one before */
            s = slp_load(p, r, i, 0);
            l = slp_loop_begin(p, len, 0, 1, 1, &s);
            t = slp_mul(p, slp_load(p, a, slp_loop_index(l), 0), slp_load(p, b, slp_loop_index(l), 0));
            s = slp_add(p, slp_loop_carried(l, 0), t);
            slp_loop_end(p, l, &s, &s);
            slp_store(p, r, i, 0, s);
            break;
        case 1:     /* products, that wait for nothing */
        case 2:     /* conversions, which vectors do not have (yet) */
        case 3:     /* quotients */
        case 5:     /* one of two sums, by an if */
        case 6:     /* ... with a load in an arm that may be of an element that
                       is not there, which is not widened */
        case 7:     /* a store and a load in an arm */
            l = slp_loop_begin(p, len, 0, 1, 0, NULL);
            i = slp_loop_index(l);
            s = slp_load(p, a, i, 0);
            t = slp_load(p, b, i, 0);
            if (kind == 7)
            {
                slp_cond f = slp_if(p, slp_lt(p, s, t), 0);

                slp_store(p, r, i, 0, slp_add(p, s, slp_load(p, r, i, 0)));
                slp_else(p, f, NULL);
                slp_fi(p, f, NULL, NULL);
                slp_loop_end(p, l, NULL, NULL);
                break;
            }
            if (kind >= 5)
            {
                slp_cond f = slp_if(p, slp_lt(p, s, t), 1);

                v[0] = slp_add(p, s, t);
                slp_else(p, f, v);
                v[0] = slp_sub(p, s, (kind == 6) ? slp_load(p, r, i, 1) : t);
                slp_fi(p, f, v, &s);
            }
            else
                s = (kind == 1) ? slp_mul(p, s, t) : (kind == 3) ? slp_div(p, s, t)
                : slp_add(p, slp_set_z64(p, slp_get_z64(p, s)), slp_set_z64(p, slp_get_z64(p, t)));
            slp_store(p, r, i, 0, s);
            slp_loop_end(p, l, NULL, NULL);
            break;
        default:    /* butterflies on 16 values, which 2 registers for each
                       would not hold */
            for (j = 0; j < 16; j++)
                v[j] = slp_load(p, r, i, (int32_t) j);
            for (h = 8; h > 0; h /= 2)
                for (j = 0; j < 16; j++)
                    if (!(j & h))
                    {
                        s = v[j];
                        t = v[j + h];
                        v[j] = slp_add(p, s, t);
                        v[j + h] = slp_sub(p, s, t);
                    }
            for (j = 0; j < 16; j++)
                slp_store(p, r, i, (int32_t) j, v[j]);
    }
}

TEST_FUNCTION_START(slp_cost, state)
{
    slp_compiler_t c;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    const slp_machine_struct * mach;
    slong iter;
    int kind;

    slp_compiler_init(c);
    memset(&t, 0, sizeof(t));
    opts.target = &t;

    /* the lanes chosen, for doubles and floats, on arm64 and x86-64 (any
       host) */
    for (iter = 0; iter < 4; iter++)
        for (kind = 0; kind < COST_KINDS; kind++)
        {
            gr_ctx_t ctx;
            slp_t p, q;
            slp_plan_t plan;
            double x1, x2;
            int x86 = (iter >= 2), ring = iter % 2, w = (x86 ? 4 : 2) << ring, lanes, ok;
            slong k, nr = 0;

            t.arch = x86 ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64;
            t.features = x86 ? SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA : 0;
            mach = _slp_backend(t.arch)->machine(&t);

            if (ring) gr_ctx_init_ffloat(ctx);
            else GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

            slp_init(p, ctx);
            _cost_program(p, kind, 32);
            if (slp_verify(NULL, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("program %d not valid\n", kind);

            slp_plan_init(plan, p, 1);
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("no plan (%d)\n", kind);
            lanes = plan->lanes;
            /* (x86-64 has no vector compares yet, which ifs become) */
            ok = (kind == 0) ? (lanes >= 4 * w)
                    : (kind == 2 || kind == 6 || (x86 && (kind == 5 || kind == 7))) ? (lanes == 1)
                    : (kind == 4) ? (lanes == w) : (lanes >= w);
            if (!ok || slp_layout_equal(plan->args + 2, plan->args + 0) == 0 || plan->args[2].lanes != lanes)
                TEST_FUNCTION_FAIL("%d lanes for program %d, ring %d\n", lanes, kind, ring);

            /* and the code made has them */
            {
                slp_code_t f;

                slp_code_init(f);
                if (slp_compile_plan(f, c, p, plan) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("program %d not compiled\n", kind);
                for (k = 0; k < c->work.nr_vals; k++)
                    nr += (c->work.vals[k].lanes == w);
                if ((nr != 0) != (lanes > 1))
                    TEST_FUNCTION_FAIL("%wd vectors for %d lanes, program %d\n", nr, lanes, kind);
                slp_code_clear(f);
            }

            /* lanes that do not pay are left as a loop of scalars */
            if (kind == 2)
            {
                slp_layout_t l;

                GR_MUST_SUCCEED(slp_layout_native(l, SLP_MAIN, ctx, w));
                slp_plan_fix(plan, 0, l);
                if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != w)
                    TEST_FUNCTION_FAIL("lanes fixed\n");
                slp_init(q, ctx);
                if (slp_batch(q, p, plan) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("no batch\n");
                _slp_compiler_optimize(c, q, 0);
                if (_slp_compiler_widen(c, &t, 0) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("not widened or split\n");
                for (k = 0; k < c->work.nr_vals; k++)
                    if (c->work.vals[k].lanes > 1)
                        TEST_FUNCTION_FAIL("vectors that do not pay\n");
                slp_clear(q);
                slp_plan_share(plan, 0, 0);
            }

            /* one instance at a time for the least latency, and on targets
               without vectors */
            opts.objective = SLP_OBJECTIVE_LATENCY;
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != 1)
                TEST_FUNCTION_FAIL("%d lanes for latency\n", plan->lanes);
            opts.objective = SLP_OBJECTIVE_DEFAULT;
            t.arch = SLP_ARCH_X86_64;
            t.features = 0;
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != 1)
                TEST_FUNCTION_FAIL("%d lanes without AVX2\n", plan->lanes);
            slp_plan_clear(plan);

            /* twice the iterations take about twice as long */
            slp_init(q, ctx);
            _cost_program(q, kind, 64);
            _slp_arena_reset(&c->arena);
            x1 = _slp_cost(p, mach, &c->arena);
            _slp_arena_reset(&c->arena);
            x2 = _slp_cost(q, mach, &c->arena);
            if (!(x1 > 0) || (kind != 4 && !(x2 > 1.6 * x1 && x2 < 2.1 * x1)) || (kind == 4 && x1 != x2))
                TEST_FUNCTION_FAIL("program %d: %f, then %f\n", kind, x1, x2);
            /* of a sum, at least the adds one after the other */
            if (kind == 0 && x1 < 32 * 2)
                TEST_FUNCTION_FAIL("sum: %f\n", x1);
            /* and of ifs, their branches */
            if (kind == 5 && x1 < 32 * mach->branch)
                TEST_FUNCTION_FAIL("ifs: %f\n", x1);

            _slp_reset(&c->work, c->limb);
            _slp_reset(&c->tmp, c->limb);
            slp_clear(q);
            slp_clear(p);
            gr_ctx_clear(ctx);
        }

    /* any program */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        double x;

        switch (n_randint(state, 3))
        {
            case 0: gr_ctx_init_limb(ctx); break;
            case 1: gr_ctx_init_ffloat(ctx); break;
            default: GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        }
        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 100);
        slp_randtest(p, spec, state, &o);

        _slp_arena_reset(&c->arena);
        x = _slp_cost(p, mach, &c->arena);
        if (!(x >= 0 && x < 1e30))
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("cost %f\n", x);
        }
        slp_randtest_spec_clear(spec);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);

    TEST_FUNCTION_END(state);
}
