/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* The code is structured, as made from slp programs: a loop is a label
 * and, later, a branch back to it, and other branches go forward.  So a
 * range in the order of the instructions is all a register needs, once a
 * register defined before a loop and live in it is kept to the branch
 * back.  On a path where a register is not live, as in the else arm of an
 * if whose results the then arm set, this wastes it, but is not wrong. */
void
_slp_live(slp_live_ptr L, const slp_mir_struct * m, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, ix, k, v;
    slong * start, * end, * label;

    start = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    end = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
        start[v] = end[v] = -1;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def + x->nr_use; k++)
        {
            /* (in a slot, or zero, it needs no range) */
            if (m->vreg[o[k]].spill != SLP_NONE || (m->vreg[o[k]].flags & SLP_VREG_ZERO))
                continue;

            if (start[o[k]] < 0)
            {
                /* a use before any def would read nothing */
                FLINT_ASSERT(k < x->nr_def);
                start[o[k]] = ix;
            }
            end[o[k]] = ix;
        }

        if (x->op == SLP_MIR_LABEL)
            label[x->aux] = ix;
    }

    /* Inner loops end first, so what they extend is seen by the loops
       around them. */
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        slong h;

        if (x->op < SLP_MIR_TARGET || !(_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH))
            continue;

        h = label[x->aux];
        if (h > ix)
            continue;

        for (v = 0; v < nr_vreg; v++)
            if (start[v] < h && end[v] >= h && end[v] < ix)
                end[v] = ix;
    }

    L->start = start;
    L->end = end;
}
