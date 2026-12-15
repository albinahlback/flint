/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* Register assignment by linear scan over the order of the instructions.
 *
 * Each virtual register gets one interval of that order, from its first def
 * to its last def or use, in which it keeps one register.  The code is
 * structured, as made from slp programs: a loop is a label and, later, a
 * branch back to it, and other branches go forward.  So the interval is
 * all the register needs, once a register defined before a loop and used
 * in it (live around the loop) is kept to the branch back.  A register
 * defined in several places, such as a value carried by a loop or the
 * result of an if, is live from its first def on.  On a path where it is
 * not live, as in the else arm of an if whose results the then arm set,
 * this wastes the register, but is not wrong.
 *
 * At each instruction, the registers whose intervals end there are freed
 * before the defs get theirs (one machine instruction reads its operands
 * before it writes), except those defined there, freed after. */

/* The registers that may be given, in the order they are tried: those the
 * caller saves first. */
static const uint8_t _arm64_gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

/* Whether vreg v is a def of x. */
static int
_defines(const slp_mir_struct * m, slp_mins_srcptr x, slong v)
{
    slong k;

    for (k = 0; k < x->nr_def; k++)
        if (m->opnd[x->opnd + k] == (uint32_t) v)
            return 1;
    return 0;
}

int
_slp_assign(slp_mir_ptr m, slp_arena_ptr a)
{
    const uint8_t * order;
    slong nr_order, nr_vreg = m->nr_vreg, ix, k, v;
    slong * start, * end, * head, * next, * label;
    uint64_t busy = 0;          /* GPRs holding live values */
    uint32_t flags = SLP_NONE;  /* the last flags defined */

    switch (m->arch)
    {
        case SLP_ARCH_ARM64:
            order = _arm64_gpr;
            nr_order = sizeof(_arm64_gpr);
            break;
        default:
            return SLP_ERR_UNSUPPORTED;
    }

    start = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    end = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
        start[v] = end[v] = -1;

    /* the intervals, and where the labels are */
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def + x->nr_use; k++)
        {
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

    /* Registers live around a loop are kept to its branch back.  Inner
       loops end first, so what they extend is seen by the loops around
       them. */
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

    /* the registers by where their intervals end */
    for (ix = 0; ix < m->nr_ins; ix++)
        head[ix] = -1;
    for (v = 0; v < nr_vreg; v++)
        if (start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR)
        {
            next[v] = head[end[v]];
            head[end[v]] = v;
        }

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * def = m->opnd + x->opnd;
        const uint32_t * use = def + x->nr_def;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);

        /* no flags were defined between a def of flags and its uses */
        for (k = 0; k < x->nr_use; k++)
            FLINT_ASSERT(m->vreg[use[k]].cls != SLP_RC_FLAGS || use[k] == flags);

        for (v = head[ix]; v >= 0; v = next[v])
            if (!_defines(m, x, v))
            {
                FLINT_ASSERT((busy >> m->vreg[v].reg) & 1);
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
            }

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * r = m->vreg + def[k];

            if (r->cls == SLP_RC_FLAGS)
            {
                r->reg = 0;
                flags = def[k];
                continue;
            }

            if (start[def[k]] < ix)
            {
                /* defined again, in its register */
                FLINT_ASSERT((busy >> r->reg) & 1);
                continue;
            }

            if (r->reg == SLP_NOREG)
            {
                unsigned want = r->pref;
                int tied = (k == 0 && (info->flags & SLP_MOP_TIED));
                slong j;

                if (tied)
                    want = m->vreg[use[0]].reg;
                else if (x->op == SLP_MIR_COPY && m->vreg[use[k]].cls == SLP_RC_GPR)
                    want = m->vreg[use[k]].reg;     /* no move, if free */

                if (want != SLP_NOREG && !((busy >> want) & 1))
                    r->reg = (uint8_t) want;
                else
                {
                    /* (the code was made so that a tied use is dead) */
                    FLINT_ASSERT(!tied);
                    for (j = 0; j < nr_order && ((busy >> order[j]) & 1); j++)
                        ;
                    if (j == nr_order)
                        return SLP_ERR_UNSUPPORTED;
                    r->reg = order[j];
                }
            }

            FLINT_ASSERT(!((busy >> r->reg) & 1));
            busy |= UINT64_C(1) << r->reg;
        }

        /* intervals ending at a def (values never used) */
        for (v = head[ix]; v >= 0; v = next[v])
            if (_defines(m, x, v))
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
    }

    /* (only checked) */
    (void) flags;

    return SLP_SUCCESS;
}
