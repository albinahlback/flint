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
#include "fmpz.h"
#include "fmpq.h"
#include "gr.h"
#include "slp.h"

static void
_compiler_ctx(gr_ctx_t ctx, flint_rand_t state)
{
    switch (n_randint(state, 4))
    {
        case 0: gr_ctx_init_limb(ctx); break;
        case 1: gr_ctx_init_uint(ctx, 8 << n_randint(state, 4)); break;
        case 2: gr_ctx_init_fmpz(ctx); break;
        default:
            _slp_randtest_nmod(ctx, state);
            break;
    }
}

TEST_FUNCTION_START(slp_compiler, state)
{
    slong iter;

    /* the arena: aligned, disjoint blocks, merged at a reset */
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        slp_arena_struct a;
        slong round, k, nr;
        unsigned char * ptr[64];
        size_t len[64];

        _slp_arena_init(&a);

        for (round = 0; round < 4; round++)
        {
            size_t total = 0;

            _slp_arena_reset(&a);
            nr = n_randint(state, 64);

            for (k = 0; k < nr; k++)
            {
                len[k] = n_randint(state, 2) ? n_randint(state, 100)
                                             : n_randint(state, 20000);
                ptr[k] = _slp_arena_alloc(&a, len[k]);
                total += len[k];

                if (((size_t) ptr[k] & 15) != 0)
                    TEST_FUNCTION_FAIL("not aligned\n");
                memset(ptr[k], (int) k, len[k]);
            }

            for (k = 0; k < nr; k++)
            {
                size_t j;

                for (j = 0; j < len[k]; j++)
                    if (ptr[k][j] != (unsigned char) k)
                        TEST_FUNCTION_FAIL("allocations overlap\n");
            }

            /* the same allocations again fit in one block */
            _slp_arena_reset(&a);
            if (a.nr_old != 0 || a.used != 0 || (nr != 0 && a.alloc < total))
                TEST_FUNCTION_FAIL("not merged: %wd old blocks, %wd < %wd\n",
                        a.nr_old, (slong) a.alloc, (slong) total);
        }

        _slp_arena_clear(&a);
    }

    /* resetting a program for a context with another element size */
    {
        gr_ctx_t qq, zz;
        slp_t p;
        fmpq_t x;
        fmpz_t y;

        gr_ctx_init_fmpq(qq);
        gr_ctx_init_fmpz(zz);
        fmpq_init(x);
        fmpz_init(y);

        slp_init(p, qq);
        slp_fit_length(p, 4, 4, 0);
        fmpq_set_si(x, 1, 3);
        slp_return(p, slp_add(p, slp_scalar(p, SLP_MAIN), slp_const_main(p, x)));

        _slp_reset(p, zz);
        if (p->nr_ins != 0 || p->nr_vals != 0 || p->nr_args != 0 || p->nr_cst != 0)
            TEST_FUNCTION_FAIL("reset: not empty\n");

        slp_fit_length(p, 4, 4, 0);
        fmpz_set_si(y, -5);
        slp_return(p, slp_add(p, slp_scalar(p, SLP_MAIN), slp_const_main(p, y)));
        if (p->nr_cst != 1 || p->nr_ins != 2 || !fmpz_equal(p->cst, y))
            TEST_FUNCTION_FAIL("reset: rebuilt program\n");

        slp_clear(p);
        fmpq_clear(x);
        fmpz_clear(y);
        gr_ctx_clear(qq);
        gr_ctx_clear(zz);
    }

    /* one compiler reused across programs and rings gives slp_simplify and
       slp_dce */
    {
        slp_compiler_t c;

        slp_compiler_init(c);

        for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
        {
            gr_ctx_t ctx;
            slp_t p, q;
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            char * s1, * s2;

            _compiler_ctx(ctx, state);
            slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
            o.nr_ins = n_randint(state, 2) ? n_randint(state, 40) : n_randint(state, 400);
            o.nr_ret = -1;
            o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);

            slp_init(p, ctx);
            slp_init(q, ctx);
            slp_randtest_spec_init(spec);
            slp_randtest(p, spec, state, &o);
        _slp_randtest_words(p, state);

            slp_simplify(q, p);
            slp_dce(q, q);
            slp_compiler_optimize(c, p);

            slp_get_str(&s1, q);
            slp_get_str(&s2, &c->work);
            if (strcmp(s1, s2) != 0)
                TEST_FUNCTION_FAIL("compiler and passes differ:\n%s\n%s", s1, s2);
            flint_free(s1);
            flint_free(s2);

            if (c->arena.nr_old != 0 && iter % 2)
            {
                /* the next compilation of the same program uses one block */
                slp_compiler_optimize(c, p);
                slp_compiler_optimize(c, p);
                if (c->arena.nr_old != 0)
                    TEST_FUNCTION_FAIL("arena not settled\n");
            }

            slp_randtest_spec_clear(spec);
            slp_clear(p);
            slp_clear(q);

            /* c->work and c->tmp refer to ctx */
            _slp_reset(&c->work, ctx);
            _slp_reset(&c->tmp, ctx);
            gr_ctx_clear(ctx);
        }

        slp_compiler_clear(c);
    }

    TEST_FUNCTION_END(state);
}
