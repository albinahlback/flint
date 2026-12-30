/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/


#include "slp.h"

slp_func
slp_func_new(slp_t p)
{
    slp_funcs_ptr t = p->funcs;
    slp_ptr g;

    if (p->func != SLP_NONE)
        flint_throw(FLINT_ERROR, "slp_func_new: not in the body of a function");

    if (t == NULL)
    {
        t = p->funcs = flint_malloc(sizeof(slp_funcs_struct));
        t->body = NULL;
        t->nr = t->alloc = 0;
    }
    if (t->nr == t->alloc)
    {
        t->alloc = FLINT_MAX(4, 2 * t->alloc);
        t->body = flint_realloc(t->body, t->alloc * sizeof(slp_ptr));
    }

    g = flint_malloc(sizeof(slp_struct));
    slp_init(g, p->ctx);
    g->funcs = t;
    g->func = (slp_func) t->nr;
    t->body[t->nr] = g;
    return (slp_func) t->nr++;
}

slong
_slp_returned(const uint32_t ** v, const slp_t p)
{
    const uint32_t * s;
    slong ix, nr;

    /* (the last instruction, or in the else arm of an if that is) */
    for (ix = p->nr_ins - 1; ix >= 0 && p->ins[ix].op != SLP_OP_RETURN; ix--)
        ;
    if (ix < 0)
        return 0;

    nr = p->ins[ix].nr_in;
    s = (nr <= 4) ? p->ins[ix].in : p->ext + p->ins[ix].in[0];
    if (nr == 2)
        nr = (s[0] == SLP_NONE) ? 0 : (s[1] == SLP_NONE) ? 1 : 2;
    if (v != NULL)
        *v = s;
    return nr;
}

void
slp_call(slp_t p, slp_val * res, slp_func f, const slp_val * args)
{
    slp_srcptr g = slp_func_body(p, f);
    slp_ins_ptr ins = p->ins + p->nr_ins;
    const uint32_t * v = NULL;
    slong nr_out = _slp_returned(&v, g), nr_in = g->nr_args, k;
    slp_val r = (nr_out != 0) ? p->nr_vals : SLP_NONE;
    uint32_t * s;

    /* (none calls itself, and SLP_NONE of a program is after all) */
    FLINT_ASSERT(f < p->func);

    /* (they are bytes of the record) */
    if (nr_in > UINT8_MAX)
        flint_throw(FLINT_ERROR, "slp_call: %wd arguments", nr_in);

    ins->op = SLP_OP_CALL;
    ins->flags = 0;
    ins->nr_in = nr_in;
    ins->nr_out = nr_out;
    ins->out0 = r;

    s = _slp_ins_alloc_slots(p, ins, 1 + nr_in);
    for (k = 0; k < nr_in; k++)
        s[k] = args[k];
    s[nr_in] = f;

    for (k = 0; k < nr_out; k++)
    {
        p->vals[r + k].type = g->vals[v[k]].type;
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = 1;
        p->vals[r + k].aux = p->nr_ins;

        if (res != NULL) res[k] = r + k;
    }

    p->nr_ins++;
    p->nr_vals += nr_out;
}
