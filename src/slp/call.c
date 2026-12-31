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

/* The register that a call leaves the return address in, or SLP_NOREG if that is on the
 * stack. */
static unsigned
_link(const slp_mir_struct * m)
{
    return (m->arch == SLP_ARCH_ARM64) ? A64_LR : SLP_NOREG;
}

uint32_t
_slp_isel_params(slp_mir_ptr m, uint32_t * v, slong n)
{
    uint32_t o[2] = { SLP_NONE, SLP_NONE };
    unsigned lr = _link(m);
    slong k;

    /* (the link register is free for other values once it is copied, but no argument
       may be there, as the call writes it) */
    if (lr != SLP_NOREG)
    {
        o[1] = _slp_mir_vreg(m, SLP_RC_GPR);
        m->vreg[o[1]].reg = (uint8_t) lr;
        _slp_mir_add(m, SLP_MIR_ARG, 1, 0, o + 1)->imm = lr;
    }
    for (k = 0; k < n; k++)
    {
        v[k] = _slp_mir_vreg(m, SLP_RC_GPR);
        _slp_mir_add(m, SLP_MIR_ARG, 1, 0, v + k)->imm = 64 + k;
    }
    if (lr != SLP_NOREG)
    {
        o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
        m->vreg[o[0]].pref = (uint8_t) lr;
        _slp_mir_add(m, SLP_MIR_COPY, 1, 1, o);
    }
    return o[0];
}

void
_slp_isel_return(slp_mir_ptr m, uint32_t lr, const uint32_t * v, const uint32_t * s)
{
    slp_iface_struct * I = m->self;
    slong k, j, n = 0, n0;
    uint32_t use[64];

    if (lr != SLP_NONE)
        use[n++] = lr;
    n0 = n;
    for (k = 0; k < I->nr_out; k++)
    {
        if (I->out[k] == SLP_NONE)
            continue;
        if (I->out[k] >= 64)
        {
            _slp_mir_add(m, SLP_MIR_IN_STORE, 0, 1, v + k)->imm = I->out[k] - 64;
            continue;
        }
        /* (one register for a value returned twice, as _slp_ifaces counts, though a constant
           may be made for each) */
        for (j = 0; j < k && !(s[j] == s[k] && I->out[j] < 64); j++)
            ;
        if (j < k)
        {
            I->out[k] = I->out[j];
            continue;
        }
        for (j = n0; j < n && use[j] != v[k]; j++)
            ;
        if (j == n)
        {
            FLINT_ASSERT(n < 64);
            use[n++] = v[k];
        }
        I->out[k] = (uint32_t) j;
    }
    _slp_mir_add(m, SLP_MIR_RET, 0, n, use);
}

void
_slp_isel_call(slp_mir_ptr m, uint32_t f, uint32_t * res, const uint32_t * v)
{
    const slp_iface_struct * I = m->iface + f;
    uint32_t arg[64], pin[64], ops[2 * 64];
    uint32_t dst[UINT8_MAX], from[UINT8_MAX], both[2 * UINT8_MAX];
    uint64_t defs = I->clobber;
    slong k, n = 0, nd = 0, nr = 0;

    if (_link(m) != SLP_NOREG)
        defs |= UINT64_C(1) << _link(m);

    /* the arguments */
    for (k = 0; k < I->nr_in; k++)
        if (I->in[k] != SLP_NONE && I->in[k] >= 64)
            _slp_mir_add(m, SLP_MIR_OUT_STORE, 0, 1, v + k)->imm = I->in[k] - 64;
    for (k = 0; k < I->nr_in; k++)
        if (I->in[k] < 64)
        {
            slp_vreg_struct * u = m->vreg + v[k];

            if (u->pref == SLP_NOREG && u->reg == SLP_NOREG)
                u->pref = (uint8_t) I->in[k];
            from[n] = v[k];
            arg[n] = _slp_mir_vreg(m, SLP_RC_GPR);
            m->vreg[arg[n++]].reg = (uint8_t) I->in[k];
        }
    if (n > 0)
    {
        memcpy(ops, arg, n * sizeof(uint32_t));
        memcpy(ops + n, from, n * sizeof(uint32_t));
        _slp_mir_add(m, SLP_MIR_COPY, n, n, ops);
    }

    /* the call, defining the registers with results and the others written */
    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] < 64)
            defs |= UINT64_C(1) << I->out[k];
    for (k = 0; k < 64; k++)
        if ((defs >> k) & 1)
        {
            pin[k] = _slp_mir_vreg(m, (k >= SLP_FPR0) ? SLP_RC_FPR : SLP_RC_GPR);
            m->vreg[pin[k]].reg = (uint8_t) k;
            ops[nd++] = pin[k];
        }
    memcpy(ops + nd, arg, n * sizeof(uint32_t));
    _slp_mir_add(m, SLP_MIR_CALL, nd, n, ops)->aux = f;
    m->nr_out = FLINT_MAX(m->nr_out, I->nr_word);

    /* the results */
    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] < 64)
        {
            dst[nr] = res[k] = _slp_mir_vreg(m, SLP_RC_GPR);
            from[nr++] = pin[I->out[k]];
        }
    if (nr > 0)
    {
        memcpy(both, dst, nr * sizeof(uint32_t));
        memcpy(both + nr, from, nr * sizeof(uint32_t));
        _slp_mir_add(m, SLP_MIR_COPY, nr, nr, both);
    }
    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] != SLP_NONE && I->out[k] >= 64)
        {
            res[k] = _slp_mir_vreg(m, SLP_RC_GPR);
            _slp_mir_add(m, SLP_MIR_OUT_LOAD, 1, 0, res + k)->imm = I->out[k] - 64;
        }
}

/* The word of argument k, given if it has none yet. */
static uint32_t
_word(slp_iface_struct * I, slong k)
{
    if (I->in[k] == SLP_NONE)
        I->in[k] = 64 + (uint32_t) I->nr_word++;
    FLINT_ASSERT(I->in[k] >= 64);
    return I->in[k] - 64;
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
            x->imm = _word(I, x->imm);
        /* (read by an op itself: at what the emitter has for an IN_LOAD) */
        else if (m->sp != SLP_NONE && x->nr_use >= 2 && o[x->nr_def + 1] == m->sp)
            x->imm = 8 * (m->nr_out + m->nr_slot + 1 + (slong) _word(I, x->imm));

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
