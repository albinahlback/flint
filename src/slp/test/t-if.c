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

/* Builds an if with results, whose operand slots are stored inline and in
 * ext, followed by an if without else, and reads every slot back. */
TEST_FUNCTION_START(slp_if, state)
{
    slong iter;

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_cond h, g;
        slp_val c, yt[8], ye[8], res[8];
        slong nr_res, nr_slots, k;
        slp_ins_srcptr ins;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);

        nr_res = n_randint(state, 9);

        slp_fit_length(p, 5, 1 + 3 * nr_res, 2 + 2 * nr_res);

        /* stand-ins for argument values */
        p->nr_vals = 1 + 2 * nr_res;
        c = 0;
        p->vals[c].type = SLP_CARRY;
        for (k = 0; k < nr_res; k++)
        {
            yt[k] = 1 + k;
            ye[k] = 1 + nr_res + k;
            p->vals[yt[k]].type = SLP_MAIN;
            p->vals[ye[k]].type = SLP_MAIN;
        }

        h = slp_if(p, c, nr_res);
        slp_else(p, h, yt);
        slp_fi(p, h, ye, res);
        g = slp_if(p, c, 0);
        slp_fi(p, g, NULL, NULL);

        if (p->nr_ins != 5 || h.begin != 0 || g.begin != 3)
            TEST_FUNCTION_FAIL("nr_ins = %wd\n", p->nr_ins);

        nr_slots = 2 * ((1 + nr_res > 4) ? 1 + nr_res : 0);
        if (p->nr_ext != nr_slots)
            TEST_FUNCTION_FAIL("nr_ext = %wd, expected %wd\n", p->nr_ext, nr_slots);

        ins = p->ins + 0;
        if (ins->nr_out != 0 || slp_ins_nr_slots(ins) != 1
                || slp_ins_get_slot(p, ins, 0) != c)
            TEST_FUNCTION_FAIL("if slots\n");

        ins = p->ins + 1;
        if (ins->nr_out != 0 || slp_ins_nr_slots(ins) != 1 + nr_res
                || slp_ins_get_slot(p, ins, nr_res) != h.begin)
            TEST_FUNCTION_FAIL("else slots, nr_res = %wd\n", nr_res);
        for (k = 0; k < nr_res; k++)
            if (slp_ins_get_slot(p, ins, k) != yt[k])
                TEST_FUNCTION_FAIL("else yield %wd\n", k);

        ins = p->ins + 2;
        if (ins->nr_out != nr_res || slp_ins_nr_slots(ins) != 1 + nr_res
                || slp_ins_get_slot(p, ins, nr_res) != h.begin)
            TEST_FUNCTION_FAIL("fi slots, nr_res = %wd\n", nr_res);
        for (k = 0; k < nr_res; k++)
            if (slp_ins_get_slot(p, ins, k) != ye[k]
                    || res[k] != ins->out0 + k
                    || p->vals[res[k]].type != SLP_MAIN
                    || p->vals[res[k]].kind != SLP_VAL_INS
                    || p->vals[res[k]].aux != 2)
                TEST_FUNCTION_FAIL("fi result %wd\n", k);

        ins = p->ins + 4;
        if (ins->nr_out != 0 || ins->out0 != SLP_NONE
                || slp_ins_get_slot(p, ins, 0) != g.begin)
            TEST_FUNCTION_FAIL("fi without else\n");

        if (p->nr_vals != 1 + 3 * nr_res)
            TEST_FUNCTION_FAIL("nr_vals = %wd\n", p->nr_vals);

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
