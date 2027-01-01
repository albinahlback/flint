/*
    Copyright (C) 2027 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* Slots in the words for the functions called.
 *
 * A value in a slot that is passed to a function in a word is loaded, and stored there, and a
 * result returned in a word that goes to a slot likewise.  Where the word is not used for
 * anything else while the value lives, it is made the slot of the value instead, and nothing is moved.
 * This is right as a function only writes the words of its results, which are not those of its
 * arguments.
 *
 * The web of a slot here is a store to it and the loads before the next one.  It takes the word which
 * saves the most.  A word is busy from the store of an argument to the call, and from a call that returns
 * something in it to the load of that.  Programs with labels are left alone.
 *
 * Most values in slots are there as they live across other calls, which use the same words, so that
 * of what calls move at most a few per cent of the instructions are saved.  Products in towers over Z/nZ take
 * 0.985 of the time on Golden Cove on average where this changes them (0.93 at best), and 0.99 on the M4
 * (2027-01-01). */

typedef struct
{
    slong lo;
    slong hi;
    slong who;                  /* the web that it belongs to, or -1 */
    slong next;
}
_busy_struct;

/* Slot k that x stores to (def) or loads from, by its operand j, or -1. */
static slong
_slot_of(const slp_mir_struct * m, slp_mins_srcptr x, slong j, int def)
{
    const slp_vreg_struct * v;

    if (x->op == SLP_MIR_SPILL || x->op == SLP_MIR_RELOAD)
        return (j == 0 && def == (x->op == SLP_MIR_SPILL)) ? (slong) x->imm : -1;
    if (j >= (def ? x->nr_def : x->nr_use))
        return -1;
    v = m->vreg + m->opnd[x->opnd + (def ? 0 : x->nr_def) + j];
    return (v->spill != SLP_NONE) ? (slong) v->spill : -1;
}

slong
_slp_share_slots(slp_mir_ptr m, slp_arena_ptr a)
{
    slong nr_ins = m->nr_ins, nr_web = 0, nr_busy = 0, nr_gone = 0, call = 0, ix, j, k, w, s;
    slong * web, * lo, * hi, * moves, * next_move, * refs, * next_ref, * ref, nr_ref = 0, * from, * to, * def, * nr_use, * seen, * first, * save, * pend;
    uint8_t * gone, * bad;
    _busy_struct * busy;

    if (m->nr_out == 0 || m->nr_slot == 0)
        return 0;
    for (ix = 0; ix < nr_ins; ix++)
        if (m->ins[ix].op == SLP_MIR_LABEL)
            return 0;

    /* the web in each slot, as of now; that of each store and load of the words; and the spilled
       registers that copies have as operands, which are of one web, or it is bad */
    web = _slp_arena_alloc(a, m->nr_slot * sizeof(slong));
    from = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    to = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    lo = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    hi = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    bad = _slp_arena_alloc(a, m->nr_opnd + nr_ins);
    /* (by web, in lists: the stores to and loads from words that move it, and the other instructions
       that its slot is in) */
    moves = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    next_move = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    refs = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    next_ref = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    ref = _slp_arena_alloc(a, (m->nr_opnd + nr_ins) * sizeof(slong));
    def = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    nr_use = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    seen = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    for (k = 0; k < m->nr_slot; k++)
        web[k] = -1;
    for (k = 0; k < m->nr_vreg; k++)
    {
        def[k] = seen[k] = -1;
        nr_use[k] = 0;
    }
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        int d;

        from[ix] = to[ix] = -1;
        for (d = 0; d < 2; d++)     /* (loads, then stores) */
            for (j = 0; j < FLINT_MAX(1, d ? x->nr_def : x->nr_use); j++)
            {
                if ((s = _slot_of(m, x, j, d)) < 0)
                    continue;
                if (d)
                {
                    web[s] = nr_web;
                    lo[nr_web] = ix;
                    moves[nr_web] = refs[nr_web] = -1;
                    bad[nr_web++] = (m->wide > 1 && (m->vreg[o[j]].flags & SLP_VREG_WIDE));
                }
                FLINT_ASSERT(web[s] >= 0);
                hi[web[s]] = ix;
                ref[nr_ref] = ix;
                next_ref[nr_ref] = refs[web[s]];
                refs[web[s]] = nr_ref++;
                if (x->op == SLP_MIR_SPILL || x->op == SLP_MIR_RELOAD)
                    *((d) ? to + ix : from + ix) = web[s];
                else
                {
                    k = o[(d ? 0 : x->nr_def) + j];
                    if (seen[k] >= 0 && seen[k] != web[s])
                        bad[seen[k]] = bad[web[s]] = 1;
                    seen[k] = web[s];
                }
            }
        for (k = 0; k < x->nr_use; k++)
            nr_use[o[x->nr_def + k]]++;
        /* (an argument from a slot: the value loaded for it, or that was stored before) */
        if (x->op == SLP_MIR_OUT_STORE && def[o[0]] >= 0 && m->ins[def[o[0]]].op == SLP_MIR_RELOAD)
            from[ix] = from[def[o[0]]];
        for (k = 0; k < x->nr_def; k++)
            def[o[k]] = ix;
        /* (a result to a slot) */
        if (x->op == SLP_MIR_SPILL && def[o[0]] >= 0 && m->ins[def[o[0]]].op == SLP_MIR_OUT_LOAD)
            to[def[o[0]]] = to[ix];
    }

    /* when the words are busy */
    busy = _slp_arena_alloc(a, (2 * nr_ins + 1) * sizeof(_busy_struct));
    first = _slp_arena_alloc(a, m->nr_out * sizeof(slong));
    pend = _slp_arena_alloc(a, m->nr_out * sizeof(slong));
    save = _slp_arena_alloc(a, m->nr_out * sizeof(slong));
    for (w = 0; w < m->nr_out; w++)
    {
        first[w] = pend[w] = -1;
        save[w] = 0;
    }
#define BUSY(w, l, h, v) \
    do { \
        busy[nr_busy].lo = (l); \
        busy[nr_busy].hi = (h); \
        busy[nr_busy].who = (v); \
        busy[nr_busy].next = first[w]; \
        first[w] = nr_busy++; \
    } while (0)
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        if (x->op == SLP_MIR_OUT_STORE)
        {
            /* (stores for a call are together, as a rule) */
            for (call = FLINT_MAX(call, ix + 1); m->ins[call].op != SLP_MIR_CALL; call++)
                ;
            BUSY(x->imm, ix, call, from[ix]);
        }
        else if (x->op == SLP_MIR_CALL)
        {
            const slp_iface_struct * I = m->iface + x->aux;

            /* (written in any case) */
            for (k = 0; k < I->nr_out; k++)
                if (I->out[k] != SLP_NONE && I->out[k] >= 64)
                {
                    pend[I->out[k] - 64] = nr_busy;
                    BUSY(I->out[k] - 64, ix, ix, -1);
                }
        }
        else if (x->op == SLP_MIR_OUT_LOAD)
        {
            busy[pend[x->imm]].hi = ix;
            busy[pend[x->imm]].who = to[ix];
        }
    }

    gone = _slp_arena_alloc(a, nr_ins);
    for (ix = 0; ix < nr_ins; ix++)
        gone[ix] = 0;

    for (ix = nr_ins - 1; ix >= 0; ix--)
    {
        k = (m->ins[ix].op == SLP_MIR_OUT_STORE) ? from[ix] : (m->ins[ix].op == SLP_MIR_OUT_LOAD) ? to[ix] : -1;
        if (k >= 0)
        {
            next_move[ix] = moves[k];
            moves[k] = ix;
        }
    }

    for (k = 0; k < nr_web; k++)
    {
        slong best = -1, l = lo[k];

        if (bad[k] || moves[k] < 0)
            continue;
        /* (from the load of a result, which is before the store to the slot) */
        l = FLINT_MIN(l, moves[k]);
        for (ix = moves[k]; ix >= 0; ix = next_move[ix])
            save[m->ins[ix].imm] += 1 + (nr_use[m->opnd[m->ins[ix].opnd]] == 1);
        for (ix = moves[k]; ix >= 0; ix = next_move[ix])
        {
            w = m->ins[ix].imm;
            if (save[w] > 0 && (best < 0 || save[w] > save[best]))
            {
                for (j = first[w]; j >= 0; j = busy[j].next)
                    if (busy[j].who != k && busy[j].lo <= hi[k] && busy[j].hi >= l)
                        break;
                if (j < 0)
                    best = w;
            }
        }
        for (ix = moves[k]; ix >= 0; ix = next_move[ix])
            save[m->ins[ix].imm] = 0;
        if (best < 0)
            continue;

        BUSY(best, l, hi[k], k);
        for (ix = moves[k]; ix >= 0; ix = next_move[ix])
        {
            slp_mins_srcptr x = m->ins + ix;
            slong v = m->opnd[x->opnd];

            if (x->imm != best)
                continue;
            if (x->op == SLP_MIR_OUT_STORE)
            {
                gone[ix] = 1;
                if (nr_use[v] == 1)
                    gone[def[v]] = 1;
            }
            else
            {
                gone[lo[k]] = 1;
                if (nr_use[v] == 1)
                    gone[ix] = 1;
            }
        }
        /* slots from nr_slot are the words */
        for (s = refs[k]; s >= 0; s = next_ref[s])
        {
            slp_mins_ptr x = m->ins + ref[s];
            const uint32_t * o = m->opnd + x->opnd;

            if (x->op == SLP_MIR_SPILL || x->op == SLP_MIR_RELOAD)
                x->imm = m->nr_slot + best;
            else
                for (j = 0; j < x->nr_def + x->nr_use; j++)
                    if (seen[o[j]] == k)
                        m->vreg[o[j]].spill = (uint32_t) (m->nr_slot + best);
        }
    }
#undef BUSY

    for (ix = j = 0; ix < nr_ins; ix++)
        if (gone[ix])
            nr_gone++;
        else
            m->ins[j++] = m->ins[ix];
    m->nr_ins = j;
    return nr_gone;
}
