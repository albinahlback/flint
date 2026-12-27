/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdlib.h>
#include "jit.h"

/* Register assignment by linear scan over the order of the instructions:
 * each virtual register keeps one register for its live range.  At each
 * instruction, the registers whose ranges end there are freed before the
 * defs get theirs (one machine instruction reads its operands before it
 * writes), except those defined there, freed after.  The ranges are
 * intervals of one line, so this needs no more registers than are live at
 * once, which _slp_spill has seen to.
 *
 * Registers given before (pinned, by isel for operands that must be in a
 * certain register) are kept, and reserve their register on their range:
 * another value only takes a register if no pinned range of it starts in
 * its own, and that may leave none for it.  Such a value is marked
 * SLP_VREG_EVICT, to be spilled before trying again (see _slp_regalloc).
 * A temporary of _slp_spill has nothing to give, so if there is none for it
 * another value live there is marked (see _make_room).
 *
 * A value that dies in a copy, or as the tied operand of a two-address op,
 * goes on in the def there, which wants its register: so a register is
 * first looked for that no pinned range takes up to where that chain ends,
 * as one free only over the range of the value would leave the chain to
 * be evicted where it meets one (as the high word of the last mulx of a
 * row of a product, in rdx, freed by its multiplier, would, carried on as
 * the top word of the row to where the next row loads rdx). */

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

/* The pinned ranges, by register: those of register r are pin[first[r]],
 * pin[first[r] + 1], ... (in the order of their starts) up to first[r + 1],
 * and cur[r] is the first of them not before the instruction being
 * assigned. */

/* (general registers are numbered below 32 on every target, and
   floating-point ones from SLP_FPR0 = 32 below 64) */
#define NR_REGS 64

typedef struct
{
    slong start;
    slong vreg;
}
_pin_struct;

typedef struct
{
    slong first[NR_REGS + 1];
    slong cur[NR_REGS];
    _pin_struct * pin;
}
_fixed_struct;

static int
_pin_cmp(const void * x, const void * y)
{
    slong a = ((const _pin_struct *) x)->start, b = ((const _pin_struct *) y)->start;

    return (a > b) - (a < b);
}

static void
_fixed_init(_fixed_struct * F, const slp_mir_struct * m, const slp_live_struct * L,
        const uint8_t * pinned, slong n, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, v, r, i;
    slong * count = F->first + 1;

    for (r = 0; r <= NR_REGS; r++)
        F->first[r] = 0;
    for (r = 0; r < NR_REGS; r++)
        F->cur[r] = 0;
    if (n == 0)
        return;

    for (v = 0; v < nr_vreg; v++)
        if (pinned[v])
        {
            FLINT_ASSERT(m->vreg[v].reg < NR_REGS);
            count[m->vreg[v].reg]++;
        }
    for (r = 0; r < NR_REGS; r++)
        F->first[r + 1] += F->first[r];
    for (r = 0; r < NR_REGS; r++)
        F->cur[r] = F->first[r];

    F->pin = _slp_arena_alloc(a, n * sizeof(_pin_struct));

    /* by register, in the order of the virtual registers, which is mostly
       that of their starts already (isel and _slp_spill make them in the
       order of the code); those of a register that are not are sorted */
    for (v = 0; v < nr_vreg; v++)
        if (pinned[v])
        {
            _pin_struct * p = F->pin + F->cur[m->vreg[v].reg]++;

            p->start = L->start[v];
            p->vreg = v;
        }

    for (r = 0; r < NR_REGS; r++)
    {
        slong lo = F->first[r], hi = F->first[r + 1];

        for (i = lo + 1; i < hi && F->pin[i - 1].start <= F->pin[i].start; i++)
            ;
        if (i < hi)
            qsort(F->pin + lo, hi - lo, sizeof(_pin_struct), _pin_cmp);
        F->cur[r] = lo;
    }
}

/* Whether register r is pinned by another range than v's in [s, e], v's
 * range, where s is the instruction being assigned: one starting before e,
 * or at e if v is defined there, as then v holds r while the defs are
 * made. */
static int
_fixed_clash(_fixed_struct * F, const slp_mir_struct * m, unsigned r, slong v, slong s, slong e)
{
    slong i;

    /* (most registers are pinned nowhere ahead) */
    if (F->cur[r] == F->first[r + 1])
        return 0;

    while (F->cur[r] < F->first[r + 1] && F->pin[F->cur[r]].start < s)
        F->cur[r]++;

    for (i = F->cur[r]; i < F->first[r + 1] && F->pin[i].start <= e; i++)
        if (F->pin[i].vreg != v && (F->pin[i].start < e || e == s || _defines(m, m->ins + e, v)))
            return 1;

    return 0;
}

/* Sets gend[v] to the end of the chain that v starts (see above). */
static void
_chain_ends(slong * gend, const slp_mir_struct * m, const slp_live_struct * L)
{
    slong ix, v;

    for (v = 0; v < m->nr_vreg; v++)
        gend[v] = L->end[v];
    for (ix = m->nr_ins - 1; ix >= 0; ix--)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * opnd = m->opnd + x->opnd;

        if (x->nr_def >= 1 && x->nr_use >= 1 && L->end[opnd[x->nr_def]] == ix
                && ((x->op == SLP_MIR_COPY && x->nr_def == 1)
                    || (_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED)))
            gend[opnd[x->nr_def]] = FLINT_MAX(gend[opnd[x->nr_def]], gend[opnd[0]]);
    }
}

/* Marks a value to be spilled, for the temporary t, that instruction ix
 * defines and that finds no register: one that holds a register t could
 * have, not pinned by others in its range, and that is no operand of the
 * instruction t is for, if there is one; of those, the one live longest.
 * holds[r] is the value in r, for the registers in busy.  Returns 0 if all
 * are temporaries, pinned or marked already. */
static int
_make_room(slp_mir_ptr m, const slp_live_struct * L, _fixed_struct * F, const uint8_t * pinned,
        const uint32_t * holds, uint64_t busy, const uint8_t * order, slong nr_order, uint32_t t, slong ix)
{
    slp_mins_srcptr x = m->ins + ((m->ins[ix].op == SLP_MIR_SPILL || m->ins[ix].op == SLP_MIR_RELOAD
                || m->ins[ix].nr_use == 0 || m->ins[ix].op == SLP_MIR_COPY) ? L->end[t] : ix);
    slong best = -1, j, k;
    int brank = 0;

    for (j = 0; j < nr_order; j++)
    {
        uint32_t v;
        int rank = 2;

        if (!((busy >> order[j]) & 1))
            continue;
        v = holds[order[j]];
        if (pinned[v] || (m->vreg[v].flags & (SLP_VREG_TEMP | SLP_VREG_EVICT)))
            continue;
        for (k = 0; k < x->nr_def + x->nr_use; k++)
            if (m->opnd[x->opnd + k] == v)
                rank = 0;
        rank += !_fixed_clash(F, m, order[j], t, ix, L->end[t]);
        if (best < 0 || rank > brank || (rank == brank && L->end[v] > L->end[best]))
        {
            best = v;
            brank = rank;
        }
    }
    if (best < 0)
        return 0;
    m->vreg[best].flags |= SLP_VREG_EVICT;
    return 1;
}

int
_slp_assign(slp_mir_ptr m, const slp_live_struct * L, slp_arena_ptr a)
{
    const uint8_t * gorder, * forder;
    slong nr_gorder = _slp_regs(&gorder, m->arch, m->features, SLP_RC_GPR);
    slong nr_forder = _slp_regs(&forder, m->arch, m->features, SLP_RC_FPR);
    slong nr_vreg = m->nr_vreg, nr_evict = 0, nr_pinned = 0, ix, k, v;
    slong * head, * next, * gend;
    uint8_t * pinned;
    _fixed_struct F;
    uint64_t busy = 0;
    uint32_t holds[NR_REGS];
    int missing = 0;

    if (nr_gorder == 0)
        return SLP_ERR_UNSUPPORTED;

    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    pinned = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    gend = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    _chain_ends(gend, m, L);

    /* the registers by where their ranges end */
    for (ix = 0; ix < m->nr_ins; ix++)
        head[ix] = -1;
    for (v = 0; v < nr_vreg; v++)
    {
        pinned[v] = 0;
        if (L->start[v] >= 0 && m->vreg[v].cls != SLP_RC_FLAGS)
        {
            if (m->vreg[v].cls == SLP_RC_FPR && nr_forder == 0)
                return SLP_ERR_UNSUPPORTED;
            next[v] = head[L->end[v]];
            head[L->end[v]] = v;
            if (m->vreg[v].reg != SLP_NOREG && !(m->vreg[v].flags & SLP_VREG_ZERO))
            {
                pinned[v] = 1;
                nr_pinned++;
            }
        }
    }

    _fixed_init(&F, m, L, pinned, nr_pinned, a);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * def = m->opnd + x->opnd;
        const uint32_t * use = def + x->nr_def;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);

        for (v = head[ix]; v >= 0; v = next[v])
            if (!_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG)
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * r = m->vreg + def[k];
            const uint8_t * order = (r->cls == SLP_RC_FPR) ? forder : gorder;
            slong nr_order = (r->cls == SLP_RC_FPR) ? nr_forder : nr_gorder;
            unsigned want;
            slong j;

            /* (the flags are one register, which _slp_flags has seen to) */
            if (r->cls == SLP_RC_FLAGS)
            {
                r->reg = 0;
                continue;
            }

            /* in a slot (an operand of a copy) */
            if (r->spill != SLP_NONE)
                continue;

            if (L->start[def[k]] < ix)
            {
                /* defined again, in its register (or to be tried again) */
                FLINT_ASSERT(r->reg == SLP_NOREG ? (nr_evict != 0 || missing)
                                                 : ((busy >> r->reg) & 1) != 0);
                continue;
            }

            if (pinned[def[k]])
            {
                /* (pinned ranges of a register do not meet, and other
                   values keep off them) */
                FLINT_ASSERT(!((busy >> r->reg) & 1));
                if ((busy >> r->reg) & 1)
                    return SLP_ERR_UNSUPPORTED;
                busy |= UINT64_C(1) << r->reg;
                holds[r->reg] = def[k];
                continue;
            }

            want = r->pref;
            if (k == 0 && (info->flags & SLP_MOP_TIED))
                want = m->vreg[use[0]].reg;
            else if (x->op == SLP_MIR_COPY && m->vreg[use[k]].spill == SLP_NONE)
                want = m->vreg[use[k]].reg;     /* no move, if free */

            if (k == 0 && (info->flags & SLP_MOP_TIED))
            {
                /* (it can have no other) */
                if (want != SLP_NOREG && !((busy >> want) & 1)
                        && !_fixed_clash(&F, m, want, def[k], ix, L->end[def[k]]))
                    r->reg = (uint8_t) want;
            }
            else
            {
                /* over the chain, then over its own range */
                int pass;

                for (pass = (gend[def[k]] == L->end[def[k]]); pass < 2 && r->reg == SLP_NOREG; pass++)
                {
                    slong e = pass ? L->end[def[k]] : gend[def[k]];

                    if (want != SLP_NOREG && !((busy >> want) & 1)
                            && !_fixed_clash(&F, m, want, def[k], ix, e))
                        r->reg = (uint8_t) want;
                    else
                    {
                        for (j = 0; j < nr_order; j++)
                            if (!((busy >> order[j]) & 1)
                                    && !_fixed_clash(&F, m, order[j], def[k], ix, e))
                                break;
                        if (j < nr_order)
                            r->reg = order[j];
                    }
                }
            }

            if (r->reg == SLP_NOREG)
            {
                /* to be spilled; a temporary has nothing to give, but one
                   tied to a value that is to be spilled itself only waits
                   for it: then its operand is a temporary, in a register */
                if (k == 0 && (info->flags & SLP_MOP_TIED) && m->vreg[use[0]].reg == SLP_NOREG
                        && !(m->vreg[use[0]].flags & SLP_VREG_EVICT))
                    continue;       /* (it waits for a temporary that waits) */
                if (r->flags & SLP_VREG_TEMP)
                {
                    if (k == 0 && (info->flags & SLP_MOP_TIED))
                    {
                        slp_vreg_struct * u = m->vreg + use[0];

                        if (u->flags & SLP_VREG_EVICT)
                            continue;
                        if (!pinned[use[0]] && !(u->flags & SLP_VREG_TEMP))
                        {
                            u->flags |= SLP_VREG_EVICT;
                            nr_evict++;
                            continue;
                        }
                    }
                    if (_make_room(m, L, &F, pinned, holds, busy, order, nr_order, def[k], ix))
                        nr_evict++;
                    else
                        missing = 1;
                    continue;
                }
                r->flags |= SLP_VREG_EVICT;
                nr_evict++;
                continue;
            }

            busy |= UINT64_C(1) << r->reg;
            holds[r->reg] = def[k];
        }

        /* ranges ending at a def (values never used) */
        for (v = head[ix]; v >= 0; v = next[v])
            if (_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG)
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
    }

    if (nr_evict == 0)
        return missing ? SLP_ERR_UNSUPPORTED : SLP_SUCCESS;

    /* (to try again from the start) */
    for (v = 0; v < nr_vreg; v++)
        if (!pinned[v] && m->vreg[v].cls != SLP_RC_FLAGS && L->start[v] >= 0)
            m->vreg[v].reg = SLP_NOREG;

    return SLP_ASSIGN_EVICT;
}

int
_slp_regalloc(slp_mir_ptr m, slp_arena_ptr a)
{
    slp_live_struct L;
    int status;

    _slp_live(&L, m, a);
    status = _slp_spill(m, &L, a);

    /* (each round puts a value more in a slot for good, so they end; most
       code needs one, and hardly any more than two) */
    while (status == SLP_SUCCESS && (status = _slp_assign(m, &L, a)) == SLP_ASSIGN_EVICT)
        status = _slp_spill_evicted(m, &L, a);

    return status;
}
