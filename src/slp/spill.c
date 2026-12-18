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

/* Spilling, by the live ranges of _slp_live.
 *
 * What _slp_assign needs at an instruction, as it frees the registers of
 * the values whose ranges end there (except those defined there) before
 * the defs get theirs: with A the values in registers live into it (start
 * < ix <= end), at most k registers
 *
 *     before it:  |A| + the spilled values it uses (loaded into temporaries
 *                 by instructions before it, all live into it)
 *     at its defs: |A| - those of A ending there, not defined there
 *                 + the defs starting there or spilled (into temporaries)
 *
 * but a parallel copy reads and writes slots itself, so its spilled
 * operands count for nothing.  The instructions are gone through in order,
 * with A, and where too many registers are needed, values are spilled:
 * of A, those not operands of the instruction (or, of a copy, not used
 * there for the last time), and the new defs of a copy.  Spilling one
 * frees its register on all its range, and needs no more before; the one
 * spilled is that with the least cost (its defs and uses, weighted by 8 to
 * the depth of the loops they are in) per instruction of its range left.
 *
 * Then the code is rewritten: a spilled value is stored to its slot after
 * each def (of a temporary) and loaded into a temporary before each
 * instruction using it, but for copies.  The temporaries are live around
 * one instruction, so their ranges are known, as are the others' (moved
 * with their instructions). */

/* At most this many slots (so that their offsets from sp stay in what
   loads and stores reach). */
#define SLP_MAX_SLOTS 3500

/* Weights at loop depth 0, 1, ... */
static const double _weight[] = { 1, 8, 64, 512, 4096, 32768, 262144 };

typedef struct
{
    slp_mir_ptr m;
    slp_live_ptr L;
    uint8_t * spill;            /* to be spilled */
    slong * act;                /* A */
    slong * pos;                /* index of each value in act, or -1 */
    slong nr_act;
    slong * opix;               /* last instruction each value is an operand of */
    uint8_t * isdef;            /* a def there */
    uint8_t * isuse;            /* a use there */
}
_spill_struct;

static void
_act_remove(_spill_struct * S, slong v)
{
    slong i = S->pos[v], u = S->act[S->nr_act - 1];

    FLINT_ASSERT(i >= 0);
    S->act[i] = u;
    S->pos[u] = i;
    S->pos[v] = -1;
    S->nr_act--;
}

static int
_gpr(const slp_mir_struct * m, uint32_t v)
{
    return m->vreg[v].cls == SLP_RC_GPR;
}

/* The registers instruction ix needs, as above. */
static slong
_need(const _spill_struct * S, slong ix, const slong * dying, slong nr_dying)
{
    const slp_mir_struct * m = S->m;
    slp_mins_srcptr x = m->ins + ix;
    const uint32_t * def = m->opnd + x->opnd;
    const uint32_t * use = def + x->nr_def;
    int copy = (x->op == SLP_MIR_COPY);
    slong k, nd = 0, nu = 0, nk = 0, before, at;

    /* (operands are counted once, at their first place) */
    for (k = 0; k < x->nr_def; k++)
    {
        uint32_t v = def[k];

        if (!_gpr(m, v))
            continue;
        if (S->spill[v] ? !copy : (S->L->start[v] == ix))
        {
            slong j;

            for (j = 0; j < k && def[j] != v; j++)
                ;
            nd += (j == k);
        }
    }

    if (!copy)
        for (k = 0; k < x->nr_use; k++)
        {
            uint32_t v = use[k];
            slong j;

            if (!_gpr(m, v) || !S->spill[v])
                continue;
            for (j = 0; j < k && use[j] != v; j++)
                ;
            nu += (j == k);
        }

    /* those of A ending here, not defined here */
    for (k = 0; k < nr_dying; k++)
    {
        slong v = dying[k];

        if (S->pos[v] >= 0 && !(S->opix[v] == ix && S->isdef[v]))
            nk++;
    }

    before = S->nr_act + nu;
    at = S->nr_act - nk + nd;
    return FLINT_MAX(before, at);
}

/* The value to spill at instruction ix, or -1. */
static slong
_victim(const _spill_struct * S, slong ix, const double * cost)
{
    const slp_mir_struct * m = S->m;
    slp_mins_srcptr x = m->ins + ix;
    int copy = (x->op == SLP_MIR_COPY);
    slong best = -1, i, n = S->nr_act + (copy ? x->nr_def : 0);
    double bcost = 0;

    for (i = 0; i < n; i++)
    {
        slong v;
        double c;

        if (i < S->nr_act)
        {
            v = S->act[i];
            if (S->opix[v] == ix && (!copy || (S->isuse[v] && !S->isdef[v] && S->L->end[v] == ix)))
                continue;
        }
        else
        {
            /* a new def of a copy */
            v = m->opnd[x->opnd + (i - S->nr_act)];
            if (!_gpr(m, v) || S->spill[v] || S->L->start[v] != ix)
                continue;
        }

        if (m->vreg[v].flags & SLP_VREG_TEMP)
            continue;

        c = cost[v] / (double) (S->L->end[v] - ix + 1);
        if (best < 0 || c < bcost || (c == bcost && S->L->end[v] > S->L->end[best]))
        {
            best = v;
            bcost = c;
        }
    }

    return best;
}

/* A new temporary, for v, from instruction s to e. */
static uint32_t
_temp(slp_mir_ptr m, slong * start, slong * end, uint32_t v, slong s, slong e)
{
    uint32_t t = _slp_mir_vreg(m, SLP_RC_GPR);

    m->vreg[t].flags = SLP_VREG_TEMP;
    m->vreg[t].pref = m->vreg[v].pref;
    start[t] = s;
    end[t] = e;
    return t;
}

/* Rewrites m for the spilled values, and sets L to the new live ranges. */
static void
_rewrite(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a)
{
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, ix, k, j, v;
    slp_mins_struct * ins = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slp_mins_struct));
    uint32_t * opnd = _slp_arena_alloc(a, FLINT_MAX(m->nr_opnd, 1) * sizeof(uint32_t));
    slong * newpos = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slong));
    /* (at most a temporary an operand) */
    slong * start = _slp_arena_alloc(a, FLINT_MAX(nr_vreg + m->nr_opnd, 1) * sizeof(slong));
    slong * end = _slp_arena_alloc(a, FLINT_MAX(nr_vreg + m->nr_opnd, 1) * sizeof(slong));
    uint32_t ops[2 * 256];

    memcpy(ins, m->ins, nr_ins * sizeof(slp_mins_struct));
    memcpy(opnd, m->opnd, m->nr_opnd * sizeof(uint32_t));
    m->nr_ins = 0;
    m->nr_opnd = 0;

    for (ix = 0; ix < nr_ins; ix++)
    {
        const slp_mins_struct * x = ins + ix;
        const uint32_t * o = opnd + x->opnd;
        slong nd = x->nr_def, nu = x->nr_use, first = m->nr_ins, here;
        slp_mins_ptr y;

        if (x->op == SLP_MIR_COPY)
        {
            for (k = 0; k < nd + nu; k++)
                ops[k] = o[k];
        }
        else
        {
            /* loads before (their temporaries end at the instruction, whose
               place is known once they are all made) */
            for (k = 0; k < nu; k++)
            {
                v = o[nd + k];
                ops[nd + k] = (uint32_t) v;
                if (m->vreg[v].spill == SLP_NONE)
                    continue;

                for (j = 0; j < k && o[nd + j] != (uint32_t) v; j++)
                    ;
                if (j < k)
                    ops[nd + k] = ops[nd + j];
                else
                {
                    uint32_t t = _temp(m, start, end, v, m->nr_ins, -1);

                    /* (keeping a pinned register, which the use needs) */
                    m->vreg[t].reg = m->vreg[v].reg;
                    _slp_mir_add(m, SLP_MIR_RELOAD, 1, 0, &t)->imm = m->vreg[v].spill;
                    ops[nd + k] = t;
                }
            }

            /* defs into temporaries, keeping a pinned register (which the
               def needs) */
            for (k = 0; k < nd; k++)
            {
                v = o[k];
                ops[k] = (uint32_t) v;
                if (m->vreg[v].spill != SLP_NONE)
                {
                    ops[k] = _temp(m, start, end, v, -1, -1);
                    m->vreg[ops[k]].reg = m->vreg[v].reg;
                }
            }
        }

        here = m->nr_ins;
        y = _slp_mir_add(m, x->op, nd, nu, ops);
        y->cc = x->cc;
        y->aux = x->aux;
        y->imm = x->imm;
        newpos[ix] = here;

        for (j = first; j < here; j++)
            end[m->opnd[m->ins[j].opnd]] = here;

        /* stores after */
        if (x->op != SLP_MIR_COPY)
            for (k = 0; k < nd; k++)
                if (ops[k] != o[k])
                {
                    start[ops[k]] = here;
                    end[ops[k]] = m->nr_ins;
                    _slp_mir_add(m, SLP_MIR_SPILL, 0, 1, ops + k)->imm = m->vreg[o[k]].spill;
                }
    }

    for (v = 0; v < nr_vreg; v++)
    {
        if (L->start[v] < 0 || m->vreg[v].spill != SLP_NONE)
            start[v] = end[v] = -1;
        else
        {
            start[v] = newpos[L->start[v]];
            end[v] = newpos[L->end[v]];
        }
    }

    L->start = start;
    L->end = end;
}

/* The most registers an instruction of m needs, as above, by L, with no
 * value spilled but operands of copies (in slots). */
static slong
_max_need(const slp_mir_struct * m, const slp_live_struct * L, slp_arena_ptr a)
{
    slong n = m->nr_ins + 1, ix, j, v, live = 0, max = 0;
    slong * born = _slp_arena_alloc(a, n * sizeof(slong));       /* start = ix */
    slong * stays = _slp_arena_alloc(a, n * sizeof(slong));      /* start = ix < end */
    slong * ends = _slp_arena_alloc(a, n * sizeof(slong));       /* start < ix = end */

    memset(born, 0, n * sizeof(slong));
    memset(stays, 0, n * sizeof(slong));
    memset(ends, 0, n * sizeof(slong));
    for (v = 0; v < m->nr_vreg; v++)
        if (L->start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR)
        {
            born[L->start[v]]++;
            if (L->end[v] > L->start[v])
            {
                stays[L->start[v]]++;
                ends[L->end[v]]++;
            }
        }

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        slong dying = ends[ix];

        /* (those defined here keep their registers) */
        for (j = 0; j < x->nr_def; j++)
            if (m->vreg[o[j]].cls == SLP_RC_GPR && L->start[o[j]] >= 0
                    && L->start[o[j]] < ix && L->end[o[j]] == ix)
                dying--;

        max = FLINT_MAX(max, live);
        max = FLINT_MAX(max, live - dying + born[ix]);
        live += stays[ix] - ends[ix];
    }

    return max;
}

int
_slp_spill(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a)
{
    const uint8_t * order;
    slong nr_reg = _slp_regs(&order, m->arch);
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, nr_spill = 0, ix, k, v;
    _spill_struct S;
    slong * head, * next, * label, * depth, * dying;
    double * cost;

    if (nr_reg == 0)
        return SLP_ERR_UNSUPPORTED;

    /* (most code spills nothing) */
    if (_max_need(m, L, a) <= nr_reg)
        return SLP_SUCCESS;

    S.m = m;
    S.L = L;
    S.spill = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.act = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.pos = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.opix = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.isdef = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.isuse = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.nr_act = 0;
    cost = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(double));
    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    dying = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    depth = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
    {
        S.spill[v] = 0;
        S.pos[v] = -1;
        S.opix[v] = -1;
        cost[v] = 0;
    }

    /* the loop depth of each instruction */
    for (ix = 0; ix <= nr_ins; ix++)
        depth[ix] = 0;
    for (ix = 0; ix < nr_ins; ix++)
        if (m->ins[ix].op == SLP_MIR_LABEL)
            label[m->ins[ix].aux] = ix;
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH)
                && label[x->aux] <= ix)
        {
            depth[label[x->aux]]++;
            depth[ix + 1]--;
        }
    }
    for (ix = 1; ix <= nr_ins; ix++)
        depth[ix] += depth[ix - 1];

    /* the costs, and the values by where their ranges end */
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        double w = _weight[FLINT_MIN(depth[ix], (slong) (sizeof(_weight) / sizeof(_weight[0])) - 1)];

        head[ix] = -1;
        for (k = 0; k < x->nr_def + x->nr_use; k++)
            cost[m->opnd[x->opnd + k]] += w;
    }
    for (v = 0; v < nr_vreg; v++)
        if (L->start[v] >= 0 && _gpr(m, v))
        {
            next[v] = head[L->end[v]];
            head[L->end[v]] = v;
        }

    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        slong nr_dying = 0;

        for (k = 0; k < x->nr_def + x->nr_use; k++)
        {
            v = o[k];
            if (S.opix[v] != ix)
            {
                S.opix[v] = ix;
                S.isdef[v] = S.isuse[v] = 0;
            }
            if (k < x->nr_def)
                S.isdef[v] = 1;
            else
                S.isuse[v] = 1;
        }
        for (v = head[ix]; v >= 0; v = next[v])
            dying[nr_dying++] = v;

        while (_need(&S, ix, dying, nr_dying) > nr_reg)
        {
            v = _victim(&S, ix, cost);
            if (v < 0)
                return SLP_ERR_UNSUPPORTED;

            S.spill[v] = 1;
            nr_spill++;
            if (S.pos[v] >= 0)
                _act_remove(&S, v);
        }

        /* A for the next instruction */
        for (k = 0; k < nr_dying; k++)
            if (S.pos[dying[k]] >= 0)
                _act_remove(&S, dying[k]);
        for (k = 0; k < x->nr_def; k++)
        {
            v = o[k];
            if (_gpr(m, v) && !S.spill[v] && L->start[v] == ix && L->end[v] > ix && S.pos[v] < 0)
            {
                S.pos[v] = S.nr_act;
                S.act[S.nr_act++] = v;
            }
        }
    }

    if (nr_spill == 0)
        return SLP_SUCCESS;

    if (m->nr_slot + nr_spill > SLP_MAX_SLOTS)
        return SLP_ERR_UNSUPPORTED;
    for (v = 0; v < nr_vreg; v++)
        if (S.spill[v])
            m->vreg[v].spill = (uint32_t) m->nr_slot++;

    _rewrite(m, L, a);

    FLINT_ASSERT(_max_need(m, L, a) <= nr_reg);

    return SLP_SUCCESS;
}

int
_slp_spill_evicted(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a)
{
    slong v, nr = 0;

    for (v = 0; v < m->nr_vreg; v++)
        nr += (m->vreg[v].flags & SLP_VREG_EVICT) != 0;

    if (m->nr_slot + nr > SLP_MAX_SLOTS)
        return SLP_ERR_UNSUPPORTED;

    for (v = 0; v < m->nr_vreg; v++)
        if (m->vreg[v].flags & SLP_VREG_EVICT)
        {
            m->vreg[v].flags &= ~SLP_VREG_EVICT;
            m->vreg[v].spill = (uint32_t) m->nr_slot++;
        }

    _rewrite(m, L, a);
    return SLP_SUCCESS;
}
