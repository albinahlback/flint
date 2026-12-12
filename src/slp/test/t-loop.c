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

/* Builds nested loops whose operand slots are stored inline and in ext, and
 * reads every slot back. */
TEST_FUNCTION_START(slp_loop, state)
{
    slong iter;

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_loop outer, inner;
        slp_val n, init[8], next[8], res[8];
        slong nr_carried, nr_slots, k;
        slp_ins_srcptr ins;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);

        nr_carried = n_randint(state, 9);

        p->alloc_ins = 4;
        p->alloc_vals = 64;
        p->alloc_ext = 64;
        p->ins = flint_malloc(p->alloc_ins * sizeof(slp_ins_t));
        p->vals = flint_malloc(p->alloc_vals * sizeof(slp_val_struct));
        p->ext = flint_malloc(p->alloc_ext * sizeof(uint32_t));

        /* stand-ins for argument values */
        p->nr_vals = 1 + nr_carried;
        n = 0;
        for (k = 0; k < nr_carried; k++)
        {
            init[k] = 1 + k;
            p->vals[init[k]].type = SLP_N64;
        }

        outer = slp_loop_begin(p, n, 1, 1, 0, NULL);
        inner = slp_loop_begin(p, n, 2, 4, nr_carried, init);
        for (k = 0; k < nr_carried; k++)
            next[k] = slp_loop_carried(inner, k);
        slp_loop_end(p, inner, next, res);
        slp_loop_end(p, outer, NULL, NULL);

        if (p->nr_ins != 4)
            TEST_FUNCTION_FAIL("nr_ins = %wd\n", p->nr_ins);

        nr_slots = ((3 + nr_carried > 4) ? 3 + nr_carried : 0)
                 + ((1 + nr_carried > 4) ? 1 + nr_carried : 0);
        if (p->nr_ext != nr_slots)
            TEST_FUNCTION_FAIL("nr_ext = %wd, expected %wd\n", p->nr_ext, nr_slots);

        ins = p->ins + 1;
        if (slp_ins_nr_slots(ins) != 3 + nr_carried
                || slp_ins_get_slot(p, ins, 0) != n
                || slp_ins_get_slot(p, ins, 1 + nr_carried) != 2
                || slp_ins_get_slot(p, ins, 2 + nr_carried) != 4)
            TEST_FUNCTION_FAIL("loop_begin slots, nr_carried = %wd\n", nr_carried);
        for (k = 0; k < nr_carried; k++)
            if (slp_ins_get_slot(p, ins, 1 + k) != init[k]
                    || p->vals[slp_loop_carried(inner, k)].type != SLP_N64)
                TEST_FUNCTION_FAIL("loop_begin carried %wd\n", k);

        ins = p->ins + 2;
        if (slp_ins_nr_slots(ins) != 1 + nr_carried
                || slp_ins_get_slot(p, ins, nr_carried) != inner.index)
            TEST_FUNCTION_FAIL("loop_end slots, nr_carried = %wd\n", nr_carried);
        for (k = 0; k < nr_carried; k++)
            if (slp_ins_get_slot(p, ins, k) != next[k]
                    || p->vals[res[k]].type != SLP_N64
                    || p->vals[res[k]].aux != 2)
                TEST_FUNCTION_FAIL("loop_end carried %wd\n", k);

        ins = p->ins + 3;
        if (slp_ins_get_slot(p, ins, 0) != outer.index)
            TEST_FUNCTION_FAIL("outer loop_end\n");

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
