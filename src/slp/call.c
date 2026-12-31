/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

/* The interfaces of functions: see "Calls" in jit.h. */

/* A result used this many instructions after the call, or later, is one used late. */
#define LATE 1000

/* A loop is taken to run this many times, down to a depth of DEEP. */
#define RUNS 8
#define DEEP 6

/* Adds to I the calls in p, which runs w times, and to late[f][k], how late result k of
 * function f is used after them. */
static void
_calls(slp_iface_struct * I, double ** late, slp_srcptr p, double w, slp_arena_ptr a)
{
    slong * first = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slong));
    slong ix, k, depth = 0;

    for (k = 0; k < p->nr_vals; k++)
        first[k] = -1;

    /* (backwards, so that first is the first use after) */
    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];

        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
            depth++;
        else if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
            depth--;
        else if (ins->op == SLP_OP_CALL)
        {
            slp_iface_struct * J = I + s[ins->nr_in];
            double x = w;

            for (k = 0; k < FLINT_MIN(depth, DEEP); k++)
                x *= RUNS;
            J->calls += x;
            for (k = 0; k < ins->nr_out; k++)
            {
                slong u = first[ins->out0 + k];

                if (u >= 0)
                    J->out[k] = 0;
                late[s[ins->nr_in]][k] += x * (double) ((u >= 0) ? FLINT_MIN(u - ix, LATE) : LATE);
            }
        }

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE)
                first[s[k]] = ix;
    }
}

slp_iface_struct *
_slp_ifaces(const slp_t p, slong nr_reg, slp_arena_ptr a)
{
    slong nr = p->funcs->nr, f, k, j;
    slp_iface_struct * I = _slp_arena_alloc(a, FLINT_MAX(nr, 1) * sizeof(slp_iface_struct));
    double ** late = _slp_arena_alloc(a, FLINT_MAX(nr, 1) * sizeof(double *));

    for (f = 0; f < nr; f++)
    {
        slp_srcptr g = p->funcs->body[f];

        I[f].nr_in = g->nr_args;
        I[f].nr_out = _slp_returned(NULL, g);
        I[f].in = _slp_arena_alloc(a, FLINT_MAX(I[f].nr_in, 1) * sizeof(uint32_t));
        I[f].out = _slp_arena_alloc(a, FLINT_MAX(I[f].nr_out, 1) * sizeof(uint32_t));
        I[f].clobber = 0;
        I[f].nr_word = 0;
        I[f].at = 0;
        I[f].calls = 0;
        late[f] = _slp_arena_alloc(a, FLINT_MAX(I[f].nr_out, 1) * sizeof(double));
        for (k = 0; k < I[f].nr_in; k++)
            I[f].in[k] = SLP_NONE;
        for (k = 0; k < I[f].nr_out; k++)
        {
            I[f].out[k] = SLP_NONE;
            late[f][k] = 0;
        }
    }

    /* (all calls of a function are in the program and the functions after it) */
    _calls(I, late, p, 1, a);
    for (f = nr - 1; f >= 0; f--)
    {
        slp_srcptr g = p->funcs->body[f];
        uint8_t * done = _slp_arena_alloc(a, FLINT_MAX(I[f].nr_out, 1));
        const uint32_t * v = NULL;
        slong nr_given = 0;

        if (I[f].calls == 0)
            continue;
        _calls(I, late, g, I[f].calls, a);

        /* the results used, from the best (a value returned twice is in one
           register) */
        _slp_returned(&v, g);
        for (k = 0; k < I[f].nr_out; k++)
            done[k] = (I[f].out[k] == SLP_NONE);
        for (;;)
        {
            slong best = -1;
            int again = 0;

            for (k = 0; k < I[f].nr_out; k++)
                if (!done[k] && (best < 0 || late[f][k] < late[f][best]
                            || (late[f][k] == late[f][best] && v[k] > v[best])))
                    best = k;
            if (best < 0)
                break;
            for (j = 0; j < I[f].nr_out; j++)
                again |= (j != best && done[j] && I[f].out[j] == 0 && v[j] == v[best]);
            done[best] = 1;
            if (!again && nr_given == nr_reg)
                I[f].out[best] = 64 + (uint32_t) I[f].nr_word++;
            else
                nr_given += !again;
        }
    }

    return I;
}

int
_slp_iface_set(slp_mir_ptr m, slp_arena_ptr a)
{
    slp_iface_struct * I = m->self;
    slong * nr_use = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    slp_mins_srcptr ret = m->ins + m->nr_ins - 1;
    uint64_t taken = 0;
    slong ix, k;

    FLINT_ASSERT(m->nr_ins > 0 && ret->op == SLP_MIR_RET);
    if (m->nr_slot + m->nr_out > SLP_FUNC_SLOTS)
        return SLP_ERR_UNSUPPORTED;

    for (k = 0; k < m->nr_vreg; k++)
        nr_use[k] = 0;
    for (ix = 0; ix < m->nr_ins; ix++)
        for (k = 0; k < m->ins[ix].nr_use; k++)
            nr_use[m->opnd[m->ins[ix].opnd + m->ins[ix].nr_def + k]]++;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_ptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        if (_slp_is_param(m, x) && nr_use[o[0]] != 0)
        {
            unsigned r = m->vreg[o[0]].reg;

            FLINT_ASSERT(r != SLP_NOREG && m->vreg[o[0]].spill == SLP_NONE);
            FLINT_ASSERT(ix == 0 || m->ins[ix - 1].op == SLP_MIR_ARG);
            FLINT_ASSERT(!((taken >> r) & 1));
            if ((taken >> r) & 1)
                return SLP_ERR_UNSUPPORTED;
            taken |= UINT64_C(1) << r;
            I->in[x->imm - 64] = r;
        }
        else if (x->op == SLP_MIR_IN_LOAD)
        {
            k = x->imm;
            if (I->in[k] == SLP_NONE)
                I->in[k] = 64 + (uint32_t) I->nr_word++;
            FLINT_ASSERT(I->in[k] >= 64);
            x->imm = I->in[k] - 64;
        }

        for (k = 0; k < x->nr_def; k++)
        {
            const slp_vreg_struct * v = m->vreg + o[k];

            if (v->cls != SLP_RC_FLAGS && v->reg != SLP_NOREG && v->spill == SLP_NONE)
                I->clobber |= UINT64_C(1) << v->reg;
        }
    }

    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] < 64)
            I->out[k] = m->vreg[m->opnd[ret->opnd + ret->nr_def + I->out[k]]].reg;
    return SLP_SUCCESS;
}
