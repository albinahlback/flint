/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "gr.h"
#include "slp.h"

/* Appends random instructions, reserving exactly the space each one needs,
 * and checks that growing the arrays keeps their contents. */
TEST_FUNCTION_START(slp_fit_length, state)
{
    slong iter;

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_val a, b, init[8], next[8];
        slp_loop l;
        slong len, nr_expected, ix, jx, k, nr_carried;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);

        /* a stand-in for an argument value */
        slp_fit_length(p, 0, 1, 0);
        a = p->nr_vals++;
        p->vals[a].type = SLP_MAIN;

        len = n_randint(state, 100);
        nr_expected = 0;
        for (ix = 0; ix < len; ix++)
        {
            switch (n_randint(state, 3))
            {
                case 0:
                    slp_fit_length(p, 1, 1, 0);
                    a = slp_add(p, a, a);
                    nr_expected += 1;
                    break;
                case 1:
                    slp_fit_length(p, 1, 2, 0);
                    slp_adc(p, &a, &b, a, a, a);
                    nr_expected += 1;
                    break;
                default:
                    nr_carried = n_randint(state, 9);
                    for (k = 0; k < nr_carried; k++)
                        init[k] = a;

                    slp_fit_length(p, 1, 1 + nr_carried,
                            (3 + nr_carried > 4) ? 3 + nr_carried : 0);
                    l = slp_loop_begin(p, a, 1, 1, nr_carried, init);

                    for (k = 0; k < nr_carried; k++)
                        next[k] = slp_loop_carried(l, k);

                    slp_fit_length(p, 1, nr_carried,
                            (1 + nr_carried > 4) ? 1 + nr_carried : 0);
                    slp_loop_end(p, l, next, NULL);
                    nr_expected += 2;
            }

            if (p->nr_ins > p->alloc_ins || p->nr_vals > p->alloc_vals
                    || p->nr_ext > p->alloc_ext)
                TEST_FUNCTION_FAIL("count exceeds allocation\n");
        }

        if (p->nr_ins != nr_expected)
            TEST_FUNCTION_FAIL("nr_ins = %wd, expected %wd\n", p->nr_ins, nr_expected);

        /* every output still points back at its instruction */
        for (ix = 0; ix < p->nr_ins; ix++)
        {
            slp_ins_srcptr ins = p->ins + ix;

            for (jx = 0; jx < ins->nr_out; jx++)
                if (p->vals[ins->out0 + jx].kind != SLP_VAL_INS
                        || p->vals[ins->out0 + jx].aux != ix)
                    TEST_FUNCTION_FAIL("output %wd of instruction %wd\n", jx, ix);
        }

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
