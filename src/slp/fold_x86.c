/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Folding of loads, on x86-64.
 *
 * A load t = [rb + imm] whose value has one use, as the last register use
 * of an op with a form reading it from memory (add, adc, adcx, mulx, cmp,
 * ...), becomes that operand: t = load rb, imm; d = adc d, t, f becomes
 * d = adcm d, rb, f (imm).  So the load needs no register of its own, and
 * the op no instruction before it.  The load moves down to the op, so
 * between them no instruction may write rb, store to a word that may be
 * the same (a store through rb to another word may be in between), or be
 * a label, a branch or a target-independent op other than a copy.  As
 * loads write no flags, this may come after _slp_flags; it comes before
 * register allocation, which sees the ops with memory operands as any
 * other. */

#include "jit.h"

/* The op that reads its last register use (use 1) from memory instead, or
 * 0. */
static unsigned
_folded(unsigned op)
{
    switch (op)
    {
        case X86M_ADD: return X86M_ADDM;
        case X86M_SUB: return X86M_SUBM;
        case X86M_AND: return X86M_ANDM;
        case X86M_OR: return X86M_ORM;
        case X86M_XOR: return X86M_XORM;
        case X86M_IMUL: return X86M_IMULM;
        case X86M_ADDS: return X86M_ADDSM;
        case X86M_SUBS: return X86M_SUBSM;
        case X86M_ADC: return X86M_ADCM;
        case X86M_SBB: return X86M_SBBM;
        case X86M_ADCS: return X86M_ADCSM;
        case X86M_SBBS: return X86M_SBBSM;
        case X86M_ADCX: return X86M_ADCXM;
        case X86M_ADOX: return X86M_ADOXM;
        case X86M_CMP: return X86M_CMPM;
        case X86M_MULX: return X86M_MULXM;
        default: return 0;
    }
}

/* Whether the load [b + imm] may move down over the instructions after ix
 * up to (not including) u. */
static int
_may_move(const slp_mir_struct * m, slong ix, slong u, uint32_t b, int64_t imm)
{
    for (ix++; ix < u; ix++)
    {
        const slp_mins_struct * y = m->ins + ix;
        const uint32_t * op = m->opnd + y->opnd;
        unsigned fl;
        slong j;

        if (y->op < SLP_MIR_TARGET && y->op != SLP_MIR_COPY)
            return 0;
        for (j = 0; j < y->nr_def; j++)
            if (op[j] == b)
                return 0;
        if (y->op < SLP_MIR_TARGET)
            continue;
        fl = _slp_mop_info(m, y->op)->flags;
        if (fl & SLP_MOP_BRANCH)
            return 0;
        if ((fl & SLP_MOP_STORE) && ((fl & (SLP_MOP_INDEXED | SLP_MOP_PAIR))
                || op[y->nr_def + 1] != b || (y->imm < imm + 8 && imm < y->imm + 8)))
            return 0;
    }
    return 1;
}

void
_slp_x86_fold(slp_mir_ptr m, slp_arena_ptr a)
{
    slong nv = m->nr_vreg, ix, k, j;
    slong * nr_use, * at;
    char * dead;
    int any = 0;

    nr_use = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    at = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    dead = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1));
    memset(nr_use, 0, nv * sizeof(slong));
    memset(dead, 0, m->nr_ins);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = m->opnd[x->opnd + j];

            nr_use[v]++;
            at[v] = ix;
        }
    }

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        slp_mins_struct * y;
        uint32_t t, b, * op;
        unsigned f;
        slong u;

        if (x->op != X86M_LOAD)
            continue;
        t = m->opnd[x->opnd];
        b = m->opnd[x->opnd + 1];
        if (nr_use[t] != 1 || m->vreg[t].reg != SLP_NOREG || at[t] <= ix)
            continue;
        u = at[t];
        y = m->ins + u;
        if (y->op < SLP_MIR_TARGET || (f = _folded(y->op)) == 0)
            continue;
        op = m->opnd + y->opnd + y->nr_def;
        if (op[1] != t || !_may_move(m, ix, u, b, x->imm))
            continue;

        y->op = f;
        y->imm = x->imm;
        op[1] = b;
        dead[ix] = 1;
        any = 1;
    }

    if (!any)
        return;
    for (ix = k = 0; ix < m->nr_ins; ix++)
        if (!dead[ix])
            m->ins[k++] = m->ins[ix];
    m->nr_ins = k;
}
