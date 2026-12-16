/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"

static const slp_struct * _ut_p = NULL;
static const slp_struct * _ut_q = NULL;

static void
_ut_print(void)
{
    if (_ut_p != NULL)
    {
        flint_printf("p:\n");
        slp_print(_ut_p);
    }
    if (_ut_q != NULL)
    {
        flint_printf("q:\n");
        slp_print(_ut_q);
    }
}

static void
_ut_throw(flint_err_t exc, const char * msg, va_list ap)
{
    flint_vprintf(msg, ap);
    _ut_print();
    flint_abort();
}

static slong
_ut_count(const slp_t p, slp_op_t op)
{
    slong ix, n = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        n += (p->ins[ix].op == op);
    return n;
}

/* An add of n limbs with a carry, as a loop with facts min and mult, over
 * the trip count n, or the constant cn if that is at least 0. */
static void
_ut_add_n(slp_t p, gr_ctx_t limb, int32_t min, int32_t mult, int64_t cn)
{
    slp_arr r, a, b;
    slp_val n, init, next, out, x, y, s[2];
    slp_loop l;

    slp_init(p, limb);
    slp_fit_length(p, 16, 32, 16);
    r = slp_output(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    b = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, n);
    slp_arr_len(p, a, n);
    slp_arr_len(p, b, n);
    if (cn >= 0)
        n = slp_const_z64(p, cn);

    init = slp_const_carry(p, 0);
    l = slp_loop_begin(p, n, min, mult, 1, &init);
    x = slp_load(p, a, l.index, 0);
    y = slp_load(p, b, l.index, 0);
    slp_adc(p, s, s + 1, x, y, slp_loop_carried(l, 0));
    slp_store(p, r, l.index, 0, s[0]);
    next = s[1];
    slp_loop_end(p, l, &next, &out);
    slp_return(p, out);
}

TEST_FUNCTION_START(slp_unroll, state)
{
    slong iter, nr_unrolled = 0;
    slp_compiler_t c;
    slp_arena_struct a;

    flint_set_throw(_ut_throw);
    _slp_arena_init(&a);

    /* random programs, optimised and unrolled, behave as before */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slong where, nr, loops;
        int err;

        if (n_randint(state, 2))
            gr_ctx_init_limb(ctx);
        else
            gr_ctx_init_fmpz(ctx);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = n_randint(state, 80);
        o.max_carried = n_randint(state, 4);
        o.nr_ret = n_randint(state, 4) - 1;
        o.max_n = 1 + n_randint(state, 40);
        o.edge = n_randint(state, 1001);

        /* (a compiler of its own, as its program refers to ctx) */
        slp_compiler_init(c);
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);

        slp_compiler_optimize(c, p);
        _slp_arena_reset(&a);
        _ut_p = &c->work;
        _ut_q = q;
        nr = _slp_unroll(q, &c->work, &a);

        if (nr == 0)
        {
            if (q->nr_ins != 0)
                TEST_FUNCTION_FAIL("nothing unrolled, but q is not empty\n");
        }
        else
        {
            nr_unrolled++;
            err = slp_verify(&where, q);
            if (err != SLP_SUCCESS)
            {
                _ut_print();
                TEST_FUNCTION_FAIL("error %d at %wd\n", err, where);
            }
            /* (an unrolled loop is a main loop and a rest loop, or one
               of them for a constant trip count) */
            loops = _ut_count(q, SLP_OP_LOOP_BEGIN) - _ut_count(&c->work, SLP_OP_LOOP_BEGIN);
            if (loops < 0 || loops > nr || q->nr_args != p->nr_args)
                TEST_FUNCTION_FAIL("%wd loops unrolled into %wd more\n", nr, loops);
            if (!slp_randtest_equivalent(p, q, spec, state, 3))
            {
                _ut_print();
                TEST_FUNCTION_FAIL("not equivalent\n");
            }
        }

        _ut_p = _ut_q = NULL;
        slp_randtest_spec_clear(spec);
        slp_clear(q);
        slp_clear(p);
        slp_compiler_clear(c);
        gr_ctx_clear(ctx);
    }

    /* (some program must have had a loop to unroll) */
    if (nr_unrolled == 0)
        TEST_FUNCTION_FAIL("no random program unrolled\n");

    /* an add of n limbs is unrolled 4 times, with a rest loop unless 4
       divides mult (or the constant trip count), and a main loop unless
       the constant trip count is below 4; it adds as before for every n */
    {
        gr_ctx_t limb;

        gr_ctx_init_limb(limb);
        for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
        {
            int32_t min = (int32_t) n_randint(state, 10), mult = (int32_t) 1 << n_randint(state, 4);
            int64_t cn = -1, n;
            slp_t p, q;
            slong nr, loops, where;
            int rest, full;

            if (n_randint(state, 2))
                do
                    cn = mult * (int64_t) n_randint(state, 40 / mult + 1);
                while (cn < min);

            _ut_add_n(p, limb, min, mult, cn);
            slp_init(q, limb);
            _slp_arena_reset(&a);
            _ut_p = p;
            _ut_q = q;
            nr = _slp_unroll(q, p, &a);
            if (nr != 1 || slp_verify(&where, q) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("add_n: %wd loops unrolled, or invalid\n", nr);

            rest = (cn >= 0) ? (cn % 4 != 0) : (mult % 4 != 0);
            full = (cn < 0 || cn >= 4);
            loops = _ut_count(q, SLP_OP_LOOP_BEGIN);
            if (loops != rest + full || _ut_count(q, SLP_OP_ADC) != rest + 4 * full
                    || _ut_count(q, SLP_OP_LOAD) != 2 * (rest + 4 * full))
                TEST_FUNCTION_FAIL("add_n (min %d, mult %d, n %wd): %wd loops\n",
                        (int) min, (int) mult, (slong) cn, loops);

            for (n = min; n <= 40; n += 1)
            {
                ulong r[2][40], x[40], y[40];
                uint64_t ret[2][2] = { { 0, 0 }, { 0, 0 } };
                slong j;

                if (n % mult != 0 || (cn >= 0 && n != cn))
                    continue;
                for (j = 0; j < 40; j++)
                {
                    x[j] = n_randtest(state);
                    y[j] = n_randtest(state);
                    r[0][j] = r[1][j] = n_randtest(state);
                }
                for (j = 0; j < 2; j++)
                {
                    void * args[4] = { r[j], x, y, &n };

                    if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        TEST_FUNCTION_FAIL("add_n: run failed\n");
                }
                if (memcmp(r[0], r[1], sizeof(r[0])) != 0 || ret[0][0] != ret[1][0])
                    TEST_FUNCTION_FAIL("add_n (min %d, mult %d): differs at n = %wd\n",
                            (int) min, (int) mult, (slong) n);
            }

            _ut_p = _ut_q = NULL;
            slp_clear(q);
            slp_clear(p);
        }
        gr_ctx_clear(limb);
    }

    _slp_arena_clear(&a);
    TEST_FUNCTION_END(state);
}
