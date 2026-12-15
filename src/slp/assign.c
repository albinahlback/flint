/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* Register assignment by linear scan over the order of the instructions:
 * each virtual register keeps one register for its live range.  At each
 * instruction, the registers whose ranges end there are freed before the
 * defs get theirs (one machine instruction reads its operands before it
 * writes), except those defined there, freed after.  The ranges are
 * intervals of one line, so this needs no more registers than are live at
 * once, which _slp_spill has seen to. */

/* The registers that may be given, in the order they are tried: those the
 * caller saves first. */
static const uint8_t _arm64_gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

slong
_slp_regs(const uint8_t ** order, slp_arch_t arch)
{
    switch (arch)
    {
        case SLP_ARCH_ARM64:
            *order = _arm64_gpr;
            return sizeof(_arm64_gpr);
        default:
            *order = NULL;
            return 0;
    }
}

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
_slp_assign(slp_mir_ptr m, const slp_live_struct * L, slp_arena_ptr a)
{
    const uint8_t * order;
    slong nr_order = _slp_regs(&order, m->arch);
    slong nr_vreg = m->nr_vreg, ix, k, v;
    slong * head, * next;
    uint64_t busy = 0;
    uint32_t flags = SLP_NONE;  /* the last flags defined */

    if (nr_order == 0)
        return SLP_ERR_UNSUPPORTED;

    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));

    /* the registers by where their ranges end */
    for (ix = 0; ix < m->nr_ins; ix++)
        head[ix] = -1;
    for (v = 0; v < nr_vreg; v++)
        if (L->start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR)
        {
            next[v] = head[L->end[v]];
            head[L->end[v]] = v;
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
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * r = m->vreg + def[k];
            unsigned want;
            slong j;

            if (r->cls == SLP_RC_FLAGS)
            {
                r->reg = 0;
                flags = def[k];
                continue;
            }

            /* in a slot (an operand of a copy) */
            if (r->spill != SLP_NONE)
                continue;

            if (L->start[def[k]] < ix)
            {
                /* defined again, in its register */
                FLINT_ASSERT(r->reg != SLP_NOREG && ((busy >> r->reg) & 1));
                continue;
            }

            if (r->reg != SLP_NOREG)
            {
                /* given before: pinned */
                FLINT_ASSERT(!((busy >> r->reg) & 1));
                if ((busy >> r->reg) & 1)
                    return SLP_ERR_UNSUPPORTED;
                busy |= UINT64_C(1) << r->reg;
                continue;
            }

            want = r->pref;
            if (k == 0 && (info->flags & SLP_MOP_TIED))
                want = m->vreg[use[0]].reg;
            else if (x->op == SLP_MIR_COPY && m->vreg[use[k]].spill == SLP_NONE)
                want = m->vreg[use[k]].reg;     /* no move, if free */

            if (want != SLP_NOREG && !((busy >> want) & 1))
                r->reg = (uint8_t) want;
            else
            {
                /* (the code was made so that a tied use is dead) */
                FLINT_ASSERT(k != 0 || !(info->flags & SLP_MOP_TIED));
                for (j = 0; j < nr_order && ((busy >> order[j]) & 1); j++)
                    ;
                /* (_slp_spill left enough) */
                FLINT_ASSERT(j < nr_order);
                if (j == nr_order)
                    return SLP_ERR_UNSUPPORTED;
                r->reg = order[j];
            }

            busy |= UINT64_C(1) << r->reg;
        }

        /* ranges ending at a def (values never used) */
        for (v = head[ix]; v >= 0; v = next[v])
            if (_defines(m, x, v))
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
    }

    (void) flags;

    return SLP_SUCCESS;
}
