/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* Register assignment for code without branches.  The code is in SSA form,
 * so the live ranges are intervals of the instruction order, and giving
 * registers in that order, freeing each at the last use of its value, needs
 * no more registers than are ever live at once.  The uses of an
 * instruction are freed before its defs get registers: one machine
 * instruction reads its operands before it writes. */

/* The registers of a class that may be given, in the order they are tried:
 * those the caller saves first. */
static const uint8_t _arm64_gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

int
_slp_assign(slp_mir_ptr m, slp_arena_ptr a)
{
    const uint8_t * order;
    slong nr_order, ix, k;
    slong * last;
    uint64_t busy = 0;          /* GPRs holding live values */
    uint32_t flags = SLP_NONE;  /* the flags register holds this */

    switch (m->arch)
    {
        case SLP_ARCH_ARM64:
            order = _arm64_gpr;
            nr_order = sizeof(_arm64_gpr);
            break;
        default:
            return SLP_ERR_UNSUPPORTED;
    }

    /* the last use of each virtual register, or -1 */
    last = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    for (k = 0; k < m->nr_vreg; k++)
        last[k] = -1;
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        for (k = 0; k < x->nr_use; k++)
            last[m->opnd[x->opnd + x->nr_def + k]] = ix;
    }

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * def = m->opnd + x->opnd;
        const uint32_t * use = def + x->nr_def;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);
        uint64_t dead = 0;

        FLINT_ASSERT(!(info->flags & SLP_MOP_BRANCH) && x->op != SLP_MIR_LABEL);

        for (k = 0; k < x->nr_use; k++)
        {
            slp_vreg_struct * v = m->vreg + use[k];

            if (v->cls == SLP_RC_FLAGS)
            {
                /* no other flags were set since */
                FLINT_ASSERT(flags == use[k]);
                continue;
            }

            FLINT_ASSERT(v->reg != SLP_NOREG && ((busy >> v->reg) & 1));
            if (last[use[k]] == ix)
                dead |= UINT64_C(1) << v->reg;
        }

        /* (after all uses, as a value may be used twice) */
        busy &= ~dead;
        dead = 0;

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * v = m->vreg + def[k];

            if (v->cls == SLP_RC_FLAGS)
            {
                v->reg = 0;
                flags = def[k];
                continue;
            }

            if (k == 0 && (info->flags & SLP_MOP_TIED))
            {
                /* the use is dead here (the code was made so) */
                FLINT_ASSERT(last[use[0]] == ix);
                v->reg = m->vreg[use[0]].reg;
            }
            else if (v->reg == SLP_NOREG)
            {
                slong j;

                if (v->pref != SLP_NOREG && !((busy >> v->pref) & 1))
                    v->reg = v->pref;
                else
                {
                    for (j = 0; j < nr_order && ((busy >> order[j]) & 1); j++)
                        ;
                    if (j == nr_order)
                        return SLP_ERR_UNSUPPORTED;
                    v->reg = order[j];
                }
            }

            FLINT_ASSERT(!((busy >> v->reg) & 1));
            busy |= UINT64_C(1) << v->reg;
            if (last[def[k]] < 0)
                dead |= UINT64_C(1) << v->reg;
        }

        /* a value never used is written, then freed */
        busy &= ~dead;
    }

    /* (only checked) */
    (void) flags;

    return SLP_SUCCESS;
}
