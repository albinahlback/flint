/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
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
 * before it writes), except those defined there, freed after.
 *
 * Where no register is free, the register whose interval ends last, of
 * those live there and of the one wanting a register, is spilled: it gets
 * a stack slot, and the code is rewritten so that it is stored there after
 * each def and loaded into a new register before each use (the new
 * registers are temporaries, live only around one instruction, and never
 * spilled).  A parallel copy reads and writes slots itself; it gets two
 * scratch registers (as defs) for that.  The scan then starts again; each
 * scan spills at least one register, until one spills none. */

/* The registers that may be given, in the order they are tried: those the
 * caller saves first. */
static const uint8_t _arm64_gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

/* At most this many slots (so that offsets from sp stay in the immediates
   of loads and stores). */
#define SLP_MAX_SLOTS 3500

typedef struct
{
    slp_mir_ptr m;
    slp_arena_ptr a;
    const uint8_t * order;
    slong nr_order;
    uint8_t * pin;              /* register given before assignment, or SLP_NOREG */
    slong alloc_pin;
}
_ra_struct;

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

static int
_spilled(const slp_mir_struct * m, uint32_t v)
{
    return m->vreg[v].spill != SLP_NONE;
}

/* One scan.  Returns SLP_SUCCESS, with the registers to spill marked in
 * spill (and their number in *nr_spill), or SLP_ERR_UNSUPPORTED. */
static int
_scan(_ra_struct * R, uint8_t * spill, slong * nr_spill)
{
    slp_mir_ptr m = R->m;
    slp_arena_ptr a = R->a;
    slong nr_vreg = m->nr_vreg, ix, k, v;
    slong * start, * end, * head, * next, * label;
    slong owner[32];            /* the register holding each register's value, or -1 */
    uint64_t busy = 0;
    uint32_t flags = SLP_NONE;  /* the last flags defined */

    *nr_spill = 0;

    start = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    end = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));

    for (k = 0; k < 32; k++)
        owner[k] = -1;
    for (v = 0; v < nr_vreg; v++)
    {
        start[v] = end[v] = -1;
        spill[v] = 0;
    }

    /* the intervals, and where the labels are */
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def + x->nr_use; k++)
        {
            /* (in a slot, it needs no interval; its defs may be gone, to
               temporaries, leaving copies reading the slot) */
            if (_spilled(m, o[k]))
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
        if (start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR && !_spilled(m, v))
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
            if (!_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG && owner[m->vreg[v].reg] == v)
            {
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
                owner[m->vreg[v].reg] = -1;
            }

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * r = m->vreg + def[k];
            uint64_t excl = 0;
            unsigned want;
            int tied;
            slong j;

            if (r->cls == SLP_RC_FLAGS)
            {
                r->reg = 0;
                flags = def[k];
                continue;
            }

            /* in a slot, or to be */
            if (_spilled(m, def[k]) || spill[def[k]])
            {
                FLINT_ASSERT(x->op == SLP_MIR_COPY || spill[def[k]]);
                continue;
            }

            if (start[def[k]] < ix)
            {
                /* defined again, in its register */
                FLINT_ASSERT(owner[r->reg] == def[k]);
                continue;
            }

            if (r->reg != SLP_NOREG)
            {
                /* given before: pinned */
                FLINT_ASSERT(*nr_spill > 0 || owner[r->reg] < 0);
                if (owner[r->reg] >= 0)
                    return SLP_ERR_UNSUPPORTED;
                busy |= UINT64_C(1) << r->reg;
                owner[r->reg] = def[k];
                continue;
            }

            /* the scratch registers of a copy are none of its operands */
            if (x->op == SLP_MIR_COPY && k >= x->nr_use)
                for (j = 0; j < x->nr_def + x->nr_use; j++)
                {
                    const slp_vreg_struct * u = m->vreg + def[j];

                    if (j != k && u->reg != SLP_NOREG && !_spilled(m, def[j]))
                        excl |= UINT64_C(1) << u->reg;
                }

            want = r->pref;
            tied = (k == 0 && (info->flags & SLP_MOP_TIED));
            if (tied)
                want = m->vreg[use[0]].reg;
            else if (x->op == SLP_MIR_COPY && k < x->nr_use && !_spilled(m, use[k]))
                want = m->vreg[use[k]].reg;     /* no move, if free */

            if (want != SLP_NOREG && !(((busy | excl) >> want) & 1))
                r->reg = (uint8_t) want;
            else
            {
                /* (the code was made so that a tied use is dead) */
                FLINT_ASSERT(!tied || *nr_spill > 0);
                for (j = 0; j < R->nr_order && (((busy | excl) >> R->order[j]) & 1); j++)
                    ;

                if (j < R->nr_order)
                    r->reg = R->order[j];
                else
                {
                    /* spill what ends last: one in a register, or this */
                    slong best = (r->flags & SLP_VREG_TEMP) ? -1 : (slong) def[k];
                    unsigned breg = SLP_NOREG;

                    for (j = 0; j < R->nr_order; j++)
                    {
                        unsigned g = R->order[j];
                        slong u = owner[g];

                        if (u < 0 || ((excl >> g) & 1) || (m->vreg[u].flags & SLP_VREG_TEMP))
                            continue;
                        if (best < 0 || end[u] > end[best])
                        {
                            best = u;
                            breg = g;
                        }
                    }

                    /* Else, for a scratch register, an operand of this copy
                       in a register (it may end here, and be free but
                       excluded): it is in a slot from the next scan. */
                    if (best < 0)
                        for (j = 0; j < x->nr_def + x->nr_use; j++)
                        {
                            slong u = def[j];

                            if ((m->vreg[u].flags & SLP_VREG_TEMP) || _spilled(m, u) || spill[u]
                                    || m->vreg[u].reg == SLP_NOREG)
                                continue;
                            if (best < 0 || end[u] > end[best])
                                best = u;
                        }

                    if (best < 0)
                        return SLP_ERR_UNSUPPORTED;

                    spill[best] = 1;
                    (*nr_spill)++;
                    if (best == def[k] || breg == SLP_NOREG || owner[breg] != best)
                        continue;

                    /* this takes its register */
                    owner[breg] = -1;
                    busy &= ~(UINT64_C(1) << breg);
                    r->reg = (uint8_t) breg;
                }
            }

            FLINT_ASSERT(!((busy >> r->reg) & 1));
            busy |= UINT64_C(1) << r->reg;
            owner[r->reg] = def[k];
        }

        /* intervals ending at a def (values never used) */
        for (v = head[ix]; v >= 0; v = next[v])
            if (_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG && owner[m->vreg[v].reg] == v)
            {
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
                owner[m->vreg[v].reg] = -1;
            }
    }

    (void) flags;

    return SLP_SUCCESS;
}

/* A new temporary register, pinned to reg (or not, for SLP_NOREG). */
static uint32_t
_temp(_ra_struct * R, unsigned reg)
{
    uint32_t t = _slp_mir_vreg(R->m, SLP_RC_GPR);

    R->m->vreg[t].flags = SLP_VREG_TEMP;

    if (t >= R->alloc_pin)
    {
        slong n = FLINT_MAX(2 * R->alloc_pin, (slong) t + 1);
        uint8_t * p = _slp_arena_alloc(R->a, n);

        memcpy(p, R->pin, R->alloc_pin);
        R->pin = p;
        R->alloc_pin = n;
    }
    R->pin[t] = (uint8_t) reg;
    return t;
}

/* Rewrites the code so that the spilled registers live in their slots. */
static void
_rewrite(_ra_struct * R)
{
    slp_mir_ptr m = R->m;
    slong nr_ins = m->nr_ins, ix, k, j;
    slp_mins_struct * ins = _slp_arena_alloc(R->a, FLINT_MAX(nr_ins, 1) * sizeof(slp_mins_struct));
    uint32_t * opnd = _slp_arena_alloc(R->a, FLINT_MAX(m->nr_opnd, 1) * sizeof(uint32_t));
    uint32_t ops[2 * 256 + 2];

    memcpy(ins, m->ins, nr_ins * sizeof(slp_mins_struct));
    memcpy(opnd, m->opnd, m->nr_opnd * sizeof(uint32_t));
    m->nr_ins = 0;
    m->nr_opnd = 0;

    for (ix = 0; ix < nr_ins; ix++)
    {
        const slp_mins_struct * x = ins + ix;
        const uint32_t * o = opnd + x->opnd;
        slong nd = x->nr_def, nu = x->nr_use, nr_scratch = 0;
        slp_mins_ptr y;

        if (x->op == SLP_MIR_COPY)
        {
            int any = 0;

            for (k = 0; k < nd + nu; k++)
                any |= _spilled(m, o[k]);

            for (k = 0; k < nd; k++)
                ops[k] = o[k];
            if (any && nd == nu)
            {
                ops[nd] = _temp(R, SLP_NOREG);
                ops[nd + 1] = _temp(R, SLP_NOREG);
                nr_scratch = 2;
            }
            for (k = 0; k < nu; k++)
                ops[nd + nr_scratch + k] = o[nd + k];

            y = _slp_mir_add(m, x->op, nd + nr_scratch, nu, ops);
            y->cc = x->cc;
            y->aux = x->aux;
            y->imm = x->imm;
            continue;
        }

        /* loads before */
        for (k = 0; k < nu; k++)
        {
            uint32_t v = o[nd + k];

            ops[nd + k] = v;
            if (!_spilled(m, v))
                continue;

            for (j = 0; j < k && o[nd + j] != v; j++)
                ;
            if (j < k)
                ops[nd + k] = ops[nd + j];
            else
            {
                uint32_t t = _temp(R, SLP_NOREG);

                m->vreg[t].pref = m->vreg[v].pref;
                _slp_mir_add(m, SLP_MIR_RELOAD, 1, 0, &t)->imm = m->vreg[v].spill;
                ops[nd + k] = t;
            }
        }

        for (k = 0; k < nd; k++)
            ops[k] = _spilled(m, o[k]) ? _temp(R, R->pin[o[k]]) : o[k];

        y = _slp_mir_add(m, x->op, nd, nu, ops);
        y->cc = x->cc;
        y->aux = x->aux;
        y->imm = x->imm;

        /* stores after */
        for (k = 0; k < nd; k++)
            if (ops[k] != o[k])
                _slp_mir_add(m, SLP_MIR_SPILL, 0, 1, ops + k)->imm = m->vreg[o[k]].spill;
    }
}

int
_slp_assign(slp_mir_ptr m, slp_arena_ptr a)
{
    _ra_struct R;
    uint8_t * spill;
    slong nr_spill, v;
    int status;

    R.m = m;
    R.a = a;

    switch (m->arch)
    {
        case SLP_ARCH_ARM64:
            R.order = _arm64_gpr;
            R.nr_order = sizeof(_arm64_gpr);
            break;
        default:
            return SLP_ERR_UNSUPPORTED;
    }

    R.alloc_pin = FLINT_MAX(m->nr_vreg, 1);
    R.pin = _slp_arena_alloc(a, R.alloc_pin);
    for (v = 0; v < m->nr_vreg; v++)
        R.pin[v] = m->vreg[v].reg;

    for (;;)
    {
        spill = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));
        status = _scan(&R, spill, &nr_spill);
        if (status != SLP_SUCCESS || nr_spill == 0)
            return status;

        for (v = 0; v < m->nr_vreg; v++)
            if (spill[v])
                m->vreg[v].spill = (uint32_t) m->nr_slot++;
        if (m->nr_slot > SLP_MAX_SLOTS)
            return SLP_ERR_UNSUPPORTED;

        _rewrite(&R);

        for (v = 0; v < m->nr_vreg; v++)
            m->vreg[v].reg = R.pin[v];
    }
}
