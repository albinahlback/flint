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
 * with their instructions).
 *
 * But a value loaded from an input array (SLP_VREG_REMAT), with no label
 * or branch in its range, is made again instead (rematerialized): its load
 * is gone, and each instruction using it loads it again, from its base,
 * into a temporary, or reads it from memory itself, where the target has
 * that form (the hook folded), as mulx [base + imm] on x86-64; a copy of
 * it is a load into the copy's def, after the copy (unless that def is
 * spilled, when it has a slot after all).  So its base is kept (never spilled, and live to
 * its end, if that is later, as it is defined once), and it costs only its
 * uses, at half the weight.
 *
 * (If then too few registers are left somewhere, as with more arrays than
 * registers, no load is made again, and any base may be spilled.)
 *
 * So is a constant (an op that the hook constant takes, as movi), defined
 * once, wherever it is: each instruction using it, and each copy of it,
 * makes it again, as its def did.  On x86-64 this keeps the zero that the
 * rows of a product share out of the stack.  But it keeps its cost, as
 * making it again takes an ALU (as a mov of an immediate), as reading a
 * spilled load from memory does not.
 *
 * So, too, is a value made by one ALU op from registers alone (the hook
 * remake), as add or lea, with no label or branch in its range, when its
 * uses are live wherever it is used (see _remakes): each instruction using
 * it makes it again into a temporary, which saves the store and the reload
 * from memory.  This undoes common subexpressions (merged by
 * _slp_simplify, which cannot see registers) where they would be spilled.
 * Its uses are not kept from being spilled, as a base is: if one of them is
 * spilled, after all, the value gets a slot.
 *
 * And so is an argument of a function (see "Calls" in jit.h), wherever it is used: its ARG
 * is gone, and each instruction using it loads it from the word where the caller then has to
 * store it, by an IN_LOAD, to a slot at once if it is copied to a value in one.  It costs as a
 * load made again.  This is also so if _slp_assign finds no register for it, as an ARG left is one
 * in a register.
 *
 * Values whose ranges do not meet share a slot (see _give_slots), so that
 * the frame is as large as what is spilled at once, not in all.
 *
 * The classes of registers (general and floating-point) are spilled one
 * after the other, each by its own count; the code is rewritten once. */

/* At most this many slots, 8 MiB of them: more than the stack of a thread
   has room for, as a rule, and what the backends can address. */
#define SLP_MAX_SLOTS (1 << 20)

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
    uint8_t * keep;             /* the base of a value made again: never spilled */
    int cls;                    /* the class being spilled */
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

/* Whether v is of a class that registers are given for (not the flags). */
static int
_alloc(const slp_mir_struct * m, uint32_t v)
{
    return m->vreg[v].cls != SLP_RC_FLAGS;
}

/* Whether the instruction x of m, making a value made again, is a load. */
static int
_loads(const slp_mir_struct * m, const slp_mins_struct * x)
{
    return x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_LOAD);
}

/* Likewise, or an argument of a function. */
static int
_reads(const slp_mir_struct * m, const slp_mins_struct * x)
{
    return _loads(m, x) || _slp_is_param(m, x);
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

        if (m->vreg[v].cls != S->cls)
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

            if (m->vreg[v].cls != S->cls || !S->spill[v])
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
            if (m->vreg[v].cls != S->cls || S->spill[v] || S->L->start[v] != ix)
                continue;
        }

        if ((m->vreg[v].flags & SLP_VREG_TEMP) || S->keep[v])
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

/* Whether instruction ix of m defines v. */
static int
_defines(const slp_mir_struct * m, slong ix, slong v)
{
    slp_mins_srcptr x = m->ins + ix;
    slong k;

    for (k = 0; k < x->nr_def; k++)
        if (m->opnd[x->opnd + k] == (uint32_t) v)
            return 1;
    return 0;
}

/* Slots of the same class have offsets equal modulo 1024.  On some processors
 * (SLP_TUNE_SLOTS_1K), a load from a slot soon after a store to another of its class costs
 * some 30 cycles.  So a value is stored to a slot in whose class no other value is
 * loaded in the next SLOT_WINDOW instructions, if there is one among the last SLOT_TRIES
 * unused ones or, if there are fewer than SLOT_CLASSES of those, the next new ones, and else to that where the first such load is last.
 * With more than SLOT_MANY slots, all of them are taken as they come, for the time that takes. */
#define SLOT_CLASSES 128
#define SLOT_WINDOW 600
#define SLOT_TRIES 128
#define SLOT_MANY 4096

typedef struct
{
    slong * holder;             /* the value in each slot, or -1 */
    slong * use;                /* the instructions that use each value, in order: */
    slong * first;              /* those of v from first[v] to first[v + 1] */
}
slot_classes_struct;

static void
_slot_classes_init(slot_classes_struct * s, slp_mir_srcptr m, const uint8_t * which, slong nr_slot, slp_arena_ptr a)
{
    slong ix, k, v, nr = 0;

    s->holder = _slp_arena_alloc(a, FLINT_MAX(nr_slot, 1) * sizeof(slong));
    s->use = _slp_arena_alloc(a, FLINT_MAX(m->nr_opnd, 1) * sizeof(slong));
    s->first = _slp_arena_alloc(a, (m->nr_vreg + 2) * sizeof(slong));
    for (k = 0; k < nr_slot; k++)
        s->holder[k] = -1;
    for (v = 0; v < m->nr_vreg + 2; v++)
        s->first[v] = 0;

    /* (first[v + 2] counts, then first[v + 1] is where the next of v goes) */
    for (ix = 0; ix < m->nr_ins; ix++)
        for (k = 0; k < m->ins[ix].nr_use; k++)
        {
            v = m->opnd[m->ins[ix].opnd + m->ins[ix].nr_def + k];
            if (which[v])
                s->first[v + 2]++;
        }
    for (v = 0; v < m->nr_vreg + 2; v++)
        s->first[v] = (nr += s->first[v]);
    for (ix = 0; ix < m->nr_ins; ix++)
        for (k = 0; k < m->ins[ix].nr_use; k++)
        {
            v = m->opnd[m->ins[ix].opnd + m->ins[ix].nr_def + k];
            if (which[v])
                s->use[s->first[v + 1]++] = ix;
        }
}

/* The first load after instruction ix from a slot of the class of k, of nr slots, or
 * WORD_MAX. */
static slong
_slot_class_load(const slot_classes_struct * s, slong k, slong nr, slong ix)
{
    slong first = WORD_MAX, j;

    for (j = k % SLOT_CLASSES; j < nr; j += SLOT_CLASSES)
        if (s->holder[j] >= 0)
        {
            slong lo = s->first[s->holder[j]], hi = s->first[s->holder[j] + 1], end = hi;

            while (lo < hi)
            {
                slong mid = lo + (hi - lo) / 2;

                if (s->use[mid] <= ix)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            if (lo < end)
                first = FLINT_MIN(first, s->use[lo]);
        }
    return first;
}

/* Gives each v with which[v] a slot, or m->wide of them, aligned, if it is
 * wide, past those m has.  By their ranges in L they share them as
 * _slp_assign has registers shared: a slot is free for the values that an
 * instruction defines if the range of the last value in it ends there,
 * unless that is defined there too.  (What is used is loaded before what is
 * defined is stored, and a copy does all at once.)  Wide values share with
 * wide ones only, so that two slots of a copy are the same or disjoint. */
static int
_give_slots(slp_mir_ptr m, const slp_live_struct * L, const uint8_t * which, slp_arena_ptr a)
{
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, nr = m->nr_slot, ix, v, w, nr_free, max;
    slong * born = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slong));
    slong * dies = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slong));
    slong * next_born = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    slong * next_dies = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    uint32_t * unused = _slp_arena_alloc(a, (nr_vreg + SLOT_CLASSES) * sizeof(uint32_t));
    int wide, classes = (_slp_tune(m->model) & SLP_TUNE_SLOTS_1K) != 0;
    slot_classes_struct s;

    for (wide = 1; wide >= 0; wide--)
    {
        slong size = wide ? m->wide : 1;

        for (ix = 0; ix < nr_ins; ix++)
            born[ix] = dies[ix] = -1;
        for (v = w = 0; v < nr_vreg; v++)
            if (which[v] && ((m->vreg[v].flags & SLP_VREG_WIDE) != 0) == wide)
            {
                FLINT_ASSERT(L->start[v] >= 0);
                next_born[v] = born[L->start[v]];
                born[L->start[v]] = v;
                next_dies[v] = dies[L->end[v]];
                dies[L->end[v]] = v;
                w++;
            }
        if (w == 0)
            continue;

        nr += -nr & (size - 1);
        nr_free = 0;
        max = nr + w + SLOT_CLASSES;
        if (!wide && classes)
            _slot_classes_init(&s, m, which, max, a);
        for (ix = 0; ix < nr_ins; ix++)
        {
            for (v = dies[ix]; v >= 0; v = next_dies[v])
                if (L->start[v] < ix && !_defines(m, ix, v))
                {
                    unused[nr_free++] = m->vreg[v].spill;
                    if (!wide && classes)
                        s.holder[m->vreg[v].spill] = -1;
                }
            for (v = born[ix]; v >= 0; v = next_born[v])
            {
                if (!wide && classes && nr <= SLOT_MANY)
                {
                    slong best = -1, load = -1, j, t;

                    for (j = nr_free - 1; j >= 0 && j >= nr_free - SLOT_TRIES && load <= ix + SLOT_WINDOW; j--)
                        if ((t = _slot_class_load(&s, unused[j], nr, ix)) > load)
                        {
                            load = t;
                            best = j;
                        }
                    /* (new ones passed over are left unused) */
                    for (j = nr; nr_free < SLOT_CLASSES && j < max && j < nr + SLOT_CLASSES && load <= ix + SLOT_WINDOW; j++)
                        if ((t = _slot_class_load(&s, j, nr, ix)) > load)
                        {
                            load = t;
                            best = nr_free + j - nr;
                        }
                    for (; best >= nr_free; nr_free++)
                        unused[nr_free] = (uint32_t) nr++;
                    if (nr > SLP_MAX_SLOTS)
                        return SLP_ERR_UNSUPPORTED;
                    m->vreg[v].spill = unused[best];
                    unused[best] = unused[--nr_free];
                    s.holder[m->vreg[v].spill] = v;
                }
                else if (nr_free > 0)
                    m->vreg[v].spill = unused[--nr_free];
                else
                {
                    if (nr + size > SLP_MAX_SLOTS)
                        return SLP_ERR_UNSUPPORTED;
                    m->vreg[v].spill = (uint32_t) nr;
                    nr += size;
                }
            }
            for (v = dies[ix]; v >= 0; v = next_dies[v])
                if (L->start[v] == ix || _defines(m, ix, v))
                {
                    unused[nr_free++] = m->vreg[v].spill;
                    if (!wide && classes)
                        s.holder[m->vreg[v].spill] = -1;
                }
        }
    }

    m->nr_slot = nr;
    return SLP_SUCCESS;
}

/* A new temporary, for v, from instruction s to e. */
static uint32_t
_temp(slp_mir_ptr m, slong * start, slong * end, uint32_t v, slong s, slong e)
{
    uint32_t t = _slp_mir_vreg(m, m->vreg[v].cls);

    m->vreg[t].flags = SLP_VREG_TEMP | (m->vreg[v].flags & SLP_VREG_WIDE);
    m->vreg[t].pref = m->vreg[v].pref;
    start[t] = s;
    end[t] = e;
    return t;
}

/* Appends to m the instruction d (one def, at most 4 uses, its operands in
 * opnd), which makes a value made again, with def t instead, and returns
 * it. */
static slp_mins_ptr
_remade(slp_mir_ptr m, const slp_mins_struct * d, const uint32_t * opnd, uint32_t t)
{
    uint32_t o[1 + 4];
    slp_mins_ptr y;
    slong k;

    FLINT_ASSERT(d->nr_def == 1 && d->nr_use <= 4);
    o[0] = t;
    for (k = 0; k < d->nr_use; k++)
        o[1 + k] = opnd[d->opnd + 1 + k];
    y = _slp_mir_add(m, _slp_is_param(m, d) ? SLP_MIR_IN_LOAD : d->op, 1, d->nr_use, o);
    y->aux = d->aux;
    y->imm = _slp_is_param(m, d) ? d->imm - 64 : d->imm;
    y->cc = d->cc;
    y->single = d->single;
    y->width = d->width;
    y->vec = d->vec;
    return y;
}

/* Rewrites m for the spilled values, those with a slot and those made
 * again (by the instruction remat[v] of m, or -1, as above; remat may be
 * NULL), and sets L to the new live ranges. */
static void
_rewrite(slp_mir_ptr m, slp_live_ptr L, const slong * remat, slp_arena_ptr a)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, ix, k, j, v;
    slp_mins_struct * ins = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slp_mins_struct));
    uint32_t * opnd = _slp_arena_alloc(a, FLINT_MAX(m->nr_opnd, 1) * sizeof(uint32_t));
    slong * newpos = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slong));
    /* (at most a temporary an operand) */
    slong * start = _slp_arena_alloc(a, FLINT_MAX(nr_vreg + m->nr_opnd, 1) * sizeof(slong));
    slong * end = _slp_arena_alloc(a, FLINT_MAX(nr_vreg + m->nr_opnd, 1) * sizeof(slong));
    uint32_t ops[2 * 256];
    /* the new place of the def of a value copied from one made again */
    slong * moved = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    /* the last such place of each def, and the last such load from each base */
    slong * late = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
        moved[v] = late[v] = -1;

    memcpy(ins, m->ins, nr_ins * sizeof(slp_mins_struct));
    memcpy(opnd, m->opnd, m->nr_opnd * sizeof(uint32_t));
    m->nr_ins = 0;
    m->nr_opnd = 0;

    for (ix = 0; ix < nr_ins; ix++)
    {
        const slp_mins_struct * x = ins + ix;
        const uint32_t * o = opnd + x->opnd;
        slong nd = x->nr_def, nu = x->nr_use, first = m->nr_ins, here;
        unsigned op = x->op;
        int64_t imm = x->imm;
        uint32_t aux = x->aux;
        slp_mins_ptr y;

        /* (the load of a value made again is gone) */
        if (remat != NULL && nd == 1 && remat[o[0]] == ix)
        {
            newpos[ix] = m->nr_ins;
            continue;
        }

        if (x->op == SLP_MIR_COPY)
        {
            /* (but the pairs of a value made again, loaded after) */
            slong n = 0;

            for (k = 0; k < nd; k++)
                if (remat == NULL || remat[o[nd + k]] < 0)
                {
                    ops[n] = o[k];
                    ops[nd + n++] = o[nd + k];
                }
            for (k = 0; k < n; k++)
                ops[n + k] = ops[nd + k];
            if (n < nd)
            {
                here = m->nr_ins;
                if (n > 0)
                {
                    y = _slp_mir_add(m, SLP_MIR_COPY, n, n, ops);
                    y->cc = x->cc;
                    y->aux = x->aux;
                    y->imm = x->imm;
                }
                newpos[ix] = here;
                for (k = 0; k < nd; k++)
                    if (remat[o[nd + k]] >= 0)
                    {
                        const slp_mins_struct * d = ins + remat[o[nd + k]];

                        y = _remade(m, d, opnd, o[k]);
                        if (L->start[o[k]] == ix)
                            moved[o[k]] = m->nr_ins - 1;
                        /* (even if it is not used after that) */
                        late[o[k]] = m->nr_ins - 1;
                        if (_loads(m, d))
                            late[opnd[d->opnd + 1]] = m->nr_ins - 1;
                    }
                continue;
            }
        }
        else
        {
            /* loads before (their temporaries end at the instruction, whose
               place is known once they are all made) */
            for (k = 0; k < nu; k++)
            {
                v = o[nd + k];
                ops[nd + k] = (uint32_t) v;
                if (remat != NULL && remat[v] >= 0)
                {
                    const slp_mins_struct * d = ins + remat[v];
                    uint32_t t;

                    for (j = 0; j < nu && (j == k || o[nd + j] != (uint32_t) v); j++)
                        ;
                    /* read from memory by the instruction itself, if it is of
                       the width of the load, or loaded (or made, a constant)
                       into a temporary */
                    if ((_loads(m, d) || (_slp_is_param(m, d) && m->sp != SLP_NONE)) && k == 1 && j == nu && op == x->op && x->op >= SLP_MIR_TARGET
                            && x->width == d->width && x->vec == d->vec
                            && B->folded != NULL && B->folded(x->op) != 0
                            && m->vreg[v].reg == SLP_NOREG)
                    {
                        op = B->folded(x->op);
                        imm = _loads(m, d) ? d->imm : d->imm - 64;
                        aux = d->aux;
                        ops[nd + k] = _loads(m, d) ? opnd[d->opnd + 1] : m->sp;
                        continue;
                    }
                    for (j = 0; j < k && o[nd + j] != (uint32_t) v; j++)
                        ;
                    if (j < k)
                    {
                        ops[nd + k] = ops[nd + j];
                        continue;
                    }
                    t = _temp(m, start, end, v, m->nr_ins, -1);
                    m->vreg[t].reg = m->vreg[v].reg;
                    _remade(m, d, opnd, t);
                    ops[nd + k] = t;
                    continue;
                }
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
                if (m->vreg[v].spill != SLP_NONE && x->op != SLP_MIR_IN_LOAD)
                {
                    ops[k] = _temp(m, start, end, v, -1, -1);
                    m->vreg[ops[k]].reg = m->vreg[v].reg;
                }
            }
        }

        here = m->nr_ins;
        y = _slp_mir_add(m, op, nd, nu, ops);
        y->cc = x->cc;
        y->single = x->single;
        y->width = x->width;
        y->vec = x->vec;
        y->aux = aux;
        y->imm = imm;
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
        if (L->start[v] < 0 || m->vreg[v].spill != SLP_NONE || (remat != NULL && remat[v] >= 0))
            start[v] = end[v] = -1;
        else
        {
            start[v] = (moved[v] >= 0) ? moved[v] : newpos[L->start[v]];
            end[v] = FLINT_MAX(newpos[L->end[v]], late[v]);
        }
    }

    L->start = start;
    L->end = end;
}

/* The most registers of class cls an instruction of m needs, as above, by
 * L, with no value spilled but operands of copies (in slots). */
static slong
_max_need(const slp_mir_struct * m, const slp_live_struct * L, int cls, slp_arena_ptr a)
{
    slong n = m->nr_ins + 1, ix, j, v, live = 0, max = 0;
    slong * born = _slp_arena_alloc(a, n * sizeof(slong));       /* start = ix */
    slong * stays = _slp_arena_alloc(a, n * sizeof(slong));      /* start = ix < end */
    slong * ends = _slp_arena_alloc(a, n * sizeof(slong));       /* start < ix = end */

    memset(born, 0, n * sizeof(slong));
    memset(stays, 0, n * sizeof(slong));
    memset(ends, 0, n * sizeof(slong));
    for (v = 0; v < m->nr_vreg; v++)
        if (L->start[v] >= 0 && m->vreg[v].cls == cls)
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
            if (m->vreg[o[j]].cls == cls && L->start[o[j]] >= 0
                    && L->start[o[j]] < ix && L->end[o[j]] == ix)
                dying--;

        max = FLINT_MAX(max, live);
        max = FLINT_MAX(max, live - dying + born[ix]);
        live += stays[ix] - ends[ix];
    }

    return max;
}

/* Whether the value v that instruction ix of m makes, by an op that the
 * hook remake takes, may be made again where it is used: v and its uses
 * are defined once (ndef), are not pinned, temporaries or (v) the zero
 * register, and each use, but the zero register, is live where v is used:
 * its range goes on past that of v, or ends with it at an instruction that
 * is not a copy (which, of a value made again, makes it after itself).
 *
 * Labels and branches in the range of v do not matter (as they do for a
 * load, whose base has its range extended): v and its uses are defined
 * once, its uses before v, so wherever v is used, in or after a loop,
 * they hold what they held when v was made. */
static int
_remakes(const slp_mir_struct * m, const slp_live_struct * L, const slong * ndef, slong ix)
{
    slp_mins_srcptr x = m->ins + ix;
    const uint32_t * o = m->opnd + x->opnd;
    uint32_t v = o[0];
    slong k, e = L->end[v];

    if (ndef[v] != 1 || L->start[v] != ix || e <= ix || !_alloc(m, v)
            || m->vreg[v].reg != SLP_NOREG
            || (m->vreg[v].flags & (SLP_VREG_TEMP | SLP_VREG_ZERO)))
        return 0;

    for (k = 0; k < x->nr_use; k++)
    {
        uint32_t u = o[1 + k];

        if (m->vreg[u].cls != m->vreg[v].cls)
            return 0;
        if (m->vreg[u].flags & SLP_VREG_ZERO)
            continue;
        if (ndef[u] != 1 || m->vreg[u].reg != SLP_NOREG
                || (m->vreg[u].flags & SLP_VREG_TEMP)
                || L->start[u] < 0 || L->start[u] >= ix || L->end[u] < e
                || (L->end[u] == e && m->ins[e].op == SLP_MIR_COPY))
            return 0;
    }

    return 1;
}

/* Sets remat[v] to the instruction of m loading v, or making it as a
 * constant or by an ALU op (see _remakes), if v may be made again (see above), else to -1, keep[b] for
 * the base b of each load, extending its range in L to cover v, and
 * cost[v] for each load to its uses, by their weights w[] (those of their
 * instructions), halved. */
static void
_remat(slong * remat, uint8_t * keep, double * cost, const slp_mir_struct * m,
        slp_live_ptr L, const double * w, slp_arena_ptr a)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, ix, k, v;
    slong * ndef = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    slong * ctl = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
    {
        ndef[v] = 0;
        remat[v] = -1;
    }

    /* the defs of each value, those copies use, and the labels and
       branches before each instruction */
    ctl[0] = 0;
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def; k++)
            ndef[o[k]]++;
        ctl[ix + 1] = ctl[ix] + (x->op < SLP_MIR_TARGET ? x->op == SLP_MIR_LABEL
                                 : (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH) != 0);
    }

    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        uint32_t b;

        if (x->nr_def != 1 || (x->op < SLP_MIR_TARGET && !_slp_is_param(m, x)))
            continue;
        v = o[0];
        if (x->nr_use == 0)
        {
            if ((_slp_is_param(m, x) || (B->constant != NULL && B->constant(x->op))) && ndef[v] == 1
                    && L->start[v] == ix && L->end[v] > ix && _alloc(m, v)
                    && !(m->vreg[v].flags & (SLP_VREG_TEMP | SLP_VREG_ZERO)))
                remat[v] = ix;
            continue;
        }
        if (B->remake != NULL && B->remake(x->op))
        {
            if (_remakes(m, L, ndef, ix))
                remat[v] = ix;
            continue;
        }
        if (x->nr_use != 1)
            continue;
        b = o[1];
        if (!(m->vreg[v].flags & SLP_VREG_REMAT) || ndef[v] != 1
                || L->start[v] != ix || L->end[v] <= ix || ndef[b] != 1
                || !_gpr(m, b) || L->start[b] < 0 || L->start[b] >= ix
                || (m->vreg[b].flags & (SLP_VREG_TEMP | SLP_VREG_ZERO))
                || ctl[L->end[v] + 1] != ctl[L->start[b]])
            continue;
        remat[v] = ix;
        keep[b] = 1;
        L->end[b] = FLINT_MAX(L->end[b], L->end[v]);
    }

    /* (the costs of the uses alone of loads: a constant, or a value made
       by an ALU op, keeps its cost, made again as it is by an op where it is
       used, as on x86-64 a mov of an immediate, which takes an ALU where a
       load takes none) */
    for (v = 0; v < nr_vreg; v++)
        if (remat[v] >= 0 && _reads(m, m->ins + remat[v]))
            cost[v] = 0;
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        for (k = 0; k < x->nr_use; k++)
        {
            v = m->opnd[x->opnd + x->nr_def + k];
            if (remat[v] >= 0 && _reads(m, m->ins + remat[v]))
                cost[v] += w[ix] / 2;
        }
    }
}

/* Chooses the values of class S->cls to spill (setting S->spill), so that
 * no instruction needs more than nr_reg registers of it; returns their
 * number, or -1 if an instruction needs too many by itself. */
static slong
_choose(_spill_struct * S, slong nr_reg, const double * cost, slong * head, slong * next,
        slong * dying)
{
    slp_mir_ptr m = S->m;
    slp_live_ptr L = S->L;
    slong nr_ins = m->nr_ins, nr_spill = 0, ix, k, v;

    S->nr_act = 0;
    for (v = 0; v < m->nr_vreg; v++)
    {
        S->pos[v] = -1;
        S->opix[v] = -1;
    }
    for (ix = 0; ix < nr_ins; ix++)
        head[ix] = -1;
    for (v = 0; v < m->nr_vreg; v++)
        if (L->start[v] >= 0 && m->vreg[v].cls == S->cls)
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
            if (S->opix[v] != ix)
            {
                S->opix[v] = ix;
                S->isdef[v] = S->isuse[v] = 0;
            }
            if (k < x->nr_def)
                S->isdef[v] = 1;
            else
                S->isuse[v] = 1;
        }
        for (v = head[ix]; v >= 0; v = next[v])
            dying[nr_dying++] = v;

        while (_need(S, ix, dying, nr_dying) > nr_reg)
        {
            v = _victim(S, ix, cost);
            if (v < 0)
                return -1;

            S->spill[v] = 1;
            nr_spill++;
            if (S->pos[v] >= 0)
                _act_remove(S, v);
        }

        /* A for the next instruction */
        for (k = 0; k < nr_dying; k++)
            if (S->pos[dying[k]] >= 0)
                _act_remove(S, dying[k]);
        for (k = 0; k < x->nr_def; k++)
        {
            v = o[k];
            if (m->vreg[v].cls == S->cls && !S->spill[v] && L->start[v] == ix
                    && L->end[v] > ix && S->pos[v] < 0)
            {
                S->pos[v] = S->nr_act;
                S->act[S->nr_act++] = v;
            }
        }
    }

    return nr_spill;
}

int
_slp_spill(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a)
{
    static const int cls[2] = { SLP_RC_GPR, SLP_RC_FPR };
    const uint8_t * order;
    slong nr_reg[2], need[2];
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, nr_spill = 0, ix, k, v, c;
    _spill_struct S;
    slong * head, * next, * label, * depth, * dying, * remat;
    double * cost, * all, * w;
    int again = 0;

    /* (most code spills nothing) */
    for (c = 0; c < 2; c++)
    {
        nr_reg[c] = _slp_regs(&order, m->arch, m->features, cls[c]);
        need[c] = _max_need(m, L, cls[c], a);
        if (need[c] != 0 && nr_reg[c] == 0)
            return SLP_ERR_UNSUPPORTED;
    }
    if (need[0] <= nr_reg[0] && need[1] <= nr_reg[1])
        return SLP_SUCCESS;

    S.m = m;
    S.L = L;
    S.spill = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.act = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.pos = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.opix = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    S.isdef = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.isuse = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    S.keep = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    memset(S.keep, 0, FLINT_MAX(nr_vreg, 1));
    remat = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    w = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(double));
    cost = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(double));
    all = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(double));
    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    dying = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    depth = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));

    for (v = 0; v < nr_vreg; v++)
    {
        S.spill[v] = 0;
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

    /* the costs */
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        w[ix] = _weight[FLINT_MIN(depth[ix], (slong) (sizeof(_weight) / sizeof(_weight[0])) - 1)];
        for (k = 0; k < x->nr_def + x->nr_use; k++)
            cost[m->opnd[x->opnd + k]] += w[ix];
    }
    memcpy(all, cost, nr_vreg * sizeof(double));
    _remat(remat, S.keep, cost, m, L, w, a);

    for (c = 0; c < 2; c++)
    {
        slong n;

        /* (as the ranges of the bases kept are longer now) */
        if (_max_need(m, L, cls[c], a) <= nr_reg[c])
            continue;
        S.cls = cls[c];
        n = _choose(&S, nr_reg[c], cost, head, next, dying);
        if (n < 0 && !again)
        {
            /* the bases kept are too many: load nothing again */
            again = 1;
            for (v = 0; v < nr_vreg; v++)
            {
                S.spill[v] = S.keep[v] = 0;
                cost[v] = all[v];
                if (remat[v] >= 0 && _loads(m, m->ins + remat[v]))
                    remat[v] = -1;
            }
            nr_spill = 0;
            c = -1;
            continue;
        }
        if (n < 0)
            return SLP_ERR_UNSUPPORTED;
        nr_spill += n;
    }

    if (nr_spill == 0)
        return SLP_SUCCESS;

    /* (slots for those not made again, as those copied to a value
       spilled) */
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        if (x->op == SLP_MIR_COPY)
            for (k = 0; k < x->nr_def; k++)
                if (S.spill[o[k]] && remat[o[x->nr_def + k]] >= 0
                        && !_slp_is_param(m, m->ins + remat[o[x->nr_def + k]]))
                    remat[o[x->nr_def + k]] = -1;
    }
    /* (and for those made by an ALU op from a value spilled after all,
       which is not in its register where they are used) */
    for (v = 0; v < nr_vreg; v++)
        if (S.spill[v] && remat[v] >= 0 && m->ins[remat[v]].nr_use != 0 && !_loads(m, m->ins + remat[v]))
        {
            slp_mins_srcptr x = m->ins + remat[v];

            for (k = 0; k < x->nr_use; k++)
                if (S.spill[m->opnd[x->opnd + 1 + k]])
                    remat[v] = -1;
        }
    for (v = 0; v < nr_vreg; v++)
    {
        if (!S.spill[v])
            remat[v] = -1;
        S.spill[v] = (S.spill[v] && remat[v] < 0);
    }
    if (_give_slots(m, L, S.spill, a) != SLP_SUCCESS)
        return SLP_ERR_UNSUPPORTED;

    _rewrite(m, L, remat, a);

    FLINT_ASSERT(_max_need(m, L, SLP_RC_GPR, a) <= nr_reg[0]);
    FLINT_ASSERT(_max_need(m, L, SLP_RC_FPR, a) <= nr_reg[1]);

    return SLP_SUCCESS;
}

int
_slp_spill_evicted(slp_mir_ptr m, slp_live_ptr L, slp_arena_ptr a)
{
    uint8_t * which = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));
    slong * remat = NULL, ix, v;

    for (v = 0; v < m->nr_vreg; v++)
    {
        which[v] = (m->vreg[v].flags & SLP_VREG_EVICT) != 0;
        m->vreg[v].flags &= ~SLP_VREG_EVICT;
    }

    /* (the arguments of a function, which nothing else defines, are at the top) */
    if (m->self != NULL)
    {
        remat = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
        for (v = 0; v < m->nr_vreg; v++)
            remat[v] = -1;
        for (ix = 0; ix < m->nr_ins && m->ins[ix].op == SLP_MIR_ARG; ix++)
        {
            v = m->opnd[m->ins[ix].opnd];
            if (which[v] && _slp_is_param(m, m->ins + ix))
            {
                remat[v] = ix;
                which[v] = 0;
            }
        }
    }
    if (_give_slots(m, L, which, a) != SLP_SUCCESS)
        return SLP_ERR_UNSUPPORTED;

    _rewrite(m, L, remat, a);
    return SLP_SUCCESS;
}
