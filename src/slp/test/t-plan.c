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

#define CHECK(c) do { if (!(c)) TEST_FUNCTION_FAIL("line %d: %s\n", __LINE__, #c); } while (0)

/* Whether l is the layout as the ring has it, of these lanes. */
static int
_plan_is(const slp_layout_struct * l, slp_type_t type, gr_ctx_t ctx, int lanes, int shared)
{
    slp_layout_t e;

    if (slp_layout_native(e, type, ctx, lanes) != SLP_SUCCESS)
        return 0;
    e->shared = shared;
    return slp_layout_equal(l, e);
}

TEST_FUNCTION_START(slp_plan, state)
{
    slp_compiler_t c;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    slong ring;

    slp_compiler_init(c);
    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_ARM64;        /* (any host) */
    opts.target = &t;

    for (ring = 0; ring < 5; ring++)
    {
        gr_ctx_t ctx;
        slp_t p, z;
        slp_plan_t plan;
        slp_layout_t l, l1;
        slp_val n, s, f, x;
        slp_arr a, b, r;
        int j;

        switch (ring)
        {
            case 0: gr_ctx_init_limb(ctx); break;
            case 1: gr_ctx_init_uint(ctx, 8); break;
            case 2: GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0)); break;
            case 3: gr_ctx_init_ffloat(ctx); break;
            default: _slp_randtest_nmod(ctx, state);
        }

        /* (n, s, f, a[n], b[n], r[n]) -> r[0] = s a[0], and returns
           it with f */
        slp_init(p, ctx);
        n = slp_scalar(p, SLP_Z64);
        s = slp_scalar(p, SLP_MAIN);
        f = slp_scalar(p, SLP_CARRY);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_Z64);
        r = slp_output(p, SLP_MAIN);
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        slp_arr_len(p, r, n);
        x = slp_const_z64(p, 0);
        slp_fit_length(p, 10, 10, 10);
        s = slp_mul(p, s, slp_load(p, a, x, 0));
        slp_store(p, r, x, 0, s);
        slp_return2(p, s, f);
        CHECK(slp_verify(NULL, p) == SLP_SUCCESS);

        /* one instance */
        slp_plan_init(plan, p, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
        CHECK(plan->objective == SLP_OBJECTIVE_LATENCY && plan->lanes == 1);
        CHECK(plan->target.arch == t.arch && plan->fp == 0);
        CHECK(plan->nr_ret == 2);
        CHECK(_plan_is(plan->args + 0, SLP_Z64, ctx, 1, 0));
        CHECK(_plan_is(plan->args + 3, SLP_MAIN, ctx, 1, 0));
        slp_layout_native(l, SLP_MAIN, ctx, 4);
        slp_plan_fix(plan, 3, l);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
        slp_plan_clear(plan);

        /* a batch, planned twice */
        slp_plan_init(plan, p, 1);
        for (j = 0; j < 2; j++)
        {
            opts.objective = j ? SLP_OBJECTIVE_LATENCY : SLP_OBJECTIVE_DEFAULT;
            opts.fp = j ? SLP_FP_REASSOC : 0;
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            CHECK(plan->objective == (j ? SLP_OBJECTIVE_LATENCY : SLP_OBJECTIVE_THROUGHPUT));
            CHECK(plan->fp == opts.fp);
        }
        opts.objective = SLP_OBJECTIVE_DEFAULT;
        opts.fp = 0;
        CHECK(plan->args[0].shared && !plan->args[1].shared && !plan->args[2].shared);
        CHECK(!plan->args[3].shared && !plan->args[4].shared && !plan->args[5].shared);

        /* the lanes of a layout fixed are those of all that varies */
        slp_plan_fix(plan, 3, l);
        slp_plan_share(plan, 4, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
        CHECK(plan->lanes == 4);
        CHECK(_plan_is(plan->args + 0, SLP_Z64, ctx, 1, 1));
        CHECK(_plan_is(plan->args + 1, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 2, SLP_Z64, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 3, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 4, SLP_Z64, ctx, 1, 1));
        CHECK(_plan_is(plan->args + 5, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->ret + 0, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->ret + 1, SLP_Z64, ctx, 4, 0));

        /* a shared one fixed does not matter to them; others must agree */
        slp_layout_native(l1, SLP_Z64, ctx, 1);
        l1->shared = 1;
        slp_plan_fix(plan, 4, l1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);
        slp_plan_fix_native(plan, 5);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_share(plan, 5, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);
        slp_plan_share(plan, 3, 0);
        slp_plan_fix_native(plan, 5);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 1);

        /* written and shared; a length that varies */
        slp_plan_share(plan, 5, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
        slp_plan_share(plan, 5, 0);
        slp_plan_share(plan, 0, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_share(plan, 0, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);

        /* layouts not valid, or not supported */
        for (j = 0; j < 5; j++)
        {
            *l1 = *l;
            if (j == 0) l1->lanes = 0;
            if (j == 1) l1->shared = 1;
            if (j == 2) l1->word = (l->word == 64) ? 32 : 64;
            if (j == 3) l1->kind ^= SLP_WORD_UINT ^ SLP_WORD_FLOAT;
            if (j == 4) l1->radix = l1->digit = 7;
            slp_plan_fix(plan, 3, l1);
            CHECK(slp_plan(plan, c, p, &opts) == ((j == 4) ? SLP_ERR_UNSUPPORTED : SLP_ERR_ARG));
        }
        slp_plan_fix(plan, 3, l);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);

        /* no JIT; another program */
        t.arch = SLP_ARCH_UNKNOWN;
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        t.arch = SLP_ARCH_ARM64;
        slp_init(z, ctx);
        CHECK(slp_plan(plan, c, z, &opts) == SLP_ERR_ARG);
        slp_plan_clear(plan);

        /* no arguments, and nothing returned */
        slp_plan_init(plan, z, 1);
        CHECK(slp_plan(plan, c, z, &opts) == SLP_SUCCESS && plan->nr_ret == 0 && plan->lanes == 1);
        slp_plan_clear(plan);

        slp_clear(z);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* a ring that is not of words */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_plan_t plan;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_scalar(p, SLP_MAIN);
        slp_plan_init(plan, p, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_clear(plan);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* elements of fewer bits than the ring has are not laid out yet, but are
       printed */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_plan_t plan;
        slp_arr a;
        slp_val x;
        char * str;
        int batch;

        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, 251));
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_fit_length(p, 8, 8, 0);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 1));
        x = slp_load(p, a, slp_const_z64(p, 0), 0);
        slp_store(p, a, slp_const_z64(p, 0), 0, slp_mul(p, x, x));
        for (batch = 0; batch < 2; batch++)
        {
            CHECK(slp_arr_word(p, a, 32) == SLP_SUCCESS);
            slp_plan_init(plan, p, batch);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            CHECK(slp_arr_word(p, a, 8) == SLP_SUCCESS);
            if (batch)
                CHECK(slp_batch(q, p, plan) == SLP_ERR_UNSUPPORTED);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
            slp_plan_clear(plan);
        }
        GR_MUST_SUCCEED(slp_get_str(&str, p));
        CHECK(strstr(str, " as u8") != NULL);
        flint_free(str);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);
    TEST_FUNCTION_END(state);
}

#undef CHECK
