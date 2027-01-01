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

    /* what is allocated after a mark is reused, and what was before it stays */
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        slp_arena_struct a;
        slp_arena_mark_struct mark;
        slong round, k, n0 = n_randint(state, 6000);
        unsigned char * before, * ptr;

        _slp_arena_init(&a);
        /* (also where all fits in the block that there is) */
        if (n_randint(state, 2))
        {
            _slp_arena_alloc(&a, 1);
            _slp_arena_alloc(&a, 60000);
            _slp_arena_reset(&a);
        }
        if (n_randint(state, 4) == 0)
            n0 = 0;
        before = (n0 != 0) ? _slp_arena_alloc(&a, n0) : NULL;
        for (k = 0; k < n0; k++)
            before[k] = (unsigned char) k;
        for (round = 0; round < 50; round++)
        {
            mark = _slp_arena_mark(&a);
            for (k = 0; k < 5; k++)
            {
                size_t len = n_randint(state, 10000);

                ptr = _slp_arena_alloc(&a, len);
                memset(ptr, 255, len);
            }
            _slp_arena_release(&a, mark);
        }
        for (k = 0; k < n0; k++)
            if (before[k] != (unsigned char) k)
                TEST_FUNCTION_FAIL("overwritten after a release\n");
        if (a.used_old + a.alloc > 300000)
            TEST_FUNCTION_FAIL("not released\n");
        _slp_arena_clear(&a);
    }

    /* the memory for a straight program four times as long is not much more than four times as
       large, for programs with many networks of carries and many runs of the scheduler */
    {
        gr_ctx_t ctx;
        slp_compiler_t c;
        slp_code_t f;
        slp_target_struct t;
        slp_opts_struct opts = { &t, 0 };
        int arch, k;

        memset(&t, 0, sizeof(t));
        gr_ctx_init_limb(ctx);
        for (arch = 0; arch < 2; arch++)
        {
            size_t used[2];

            t.arch = arch ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64;
            t.features = arch ? SLP_X86_BMI2 | SLP_X86_ADX : 0;
            for (k = 0; k < 2; k++)
            {
                slong n = k ? 1600 : 400, i, j;
                slp_val x[6][4], y[6], lo, hi, cy, z;
                slp_arr a;
                slp_t p;

                slp_compiler_init(c);
                slp_code_init(f);
                slp_init(p, ctx);
                slp_fit_length(p, 40 * n + 20, 60 * n + 20, 20);
                a = slp_inplace(p, SLP_MAIN);
                slp_arr_len(p, a, slp_const_z64(p, 30));
                z = slp_const_z64(p, 0);
                for (i = 0; i < 6; i++)
                {
                    y[i] = slp_load(p, a, z, 24 + i);
                    for (j = 0; j < 4; j++)
                        x[i][j] = slp_load(p, a, z, 4 * i + j);
                }
                /* six chains in turns: x = high limbs of x y + x */
                for (i = 0; i < n; i++)
                {
                    slp_val * u = x[i % 6], w[5], h = SLP_NONE;

                    for (j = 0; j < 4; j++)
                    {
                        slp_val c1, c2, zero = slp_const_main(p, (ulong []) { 0 });

                        slp_mulfull(p, &lo, &hi, u[j], y[i % 6]);
                        slp_adc(p, &w[j], &c1, lo, u[(j + 1) % 4], slp_const_carry(p, 0));
                        if (j > 0)
                            slp_adc(p, &w[j], &c2, w[j], h, slp_const_carry(p, 0));
                        else
                            c2 = slp_const_carry(p, 0);
                        slp_adc(p, &h, &cy, hi, zero, c1);
                        slp_adc(p, &h, &cy, h, zero, c2);
                    }
                    w[4] = h;
                    for (j = 0; j < 4; j++)
                        u[j] = w[j + 1];
                }
                for (i = 0; i < 24; i++)
                    slp_store(p, a, z, i, x[i / 4][i % 4]);
                if (slp_compile(f, c, p, &opts) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("not compiled\n");
                used[k] = c->arena.used_old + c->arena.alloc;
                slp_code_clear(f);
                slp_clear(p);
                slp_compiler_clear(c);
            }
            if (used[1] > 6 * used[0])
                TEST_FUNCTION_FAIL("arch %d: %wu bytes, %wu for a program four times as long\n", arch,
                        (ulong) used[0], (ulong) used[1]);
        }
        gr_ctx_clear(ctx);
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
