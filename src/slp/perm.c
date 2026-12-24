/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "slp.h"

uint32_t
_slp_perm_add(slp_t p, const uint8_t * ix, int nr)
{
    slong k;

    /* (the first place where they are, which stays the first) */
    for (k = 0; k + nr <= p->nr_perm; k++)
        if (memcmp(p->perm + k, ix, nr) == 0)
            return (uint32_t) k;

    if (p->nr_perm + nr > p->alloc_perm)
    {
        p->alloc_perm = FLINT_MAX(p->nr_perm + nr, 2 * p->alloc_perm);
        p->perm = flint_realloc(p->perm, p->alloc_perm);
    }
    k = p->nr_perm;
    memcpy(p->perm + k, ix, nr);
    p->nr_perm += nr;
    return (uint32_t) k;
}

void
_slp_copy_perms(slp_t q, const slp_t p)
{
    FLINT_ASSERT(q->nr_perm == 0);
    if (p->nr_perm != 0)
        _slp_perm_add(q, p->perm, (int) p->nr_perm);
}

int
_slp_perm_kind(int * k, const uint8_t * ix, int nr)
{
    int j, rotate = 1, exchange = 1;

    *k = ix[0];
    for (j = 0; j < nr; j++)
    {
        rotate &= (ix[j] == (j + *k) % nr);
        exchange &= (ix[j] == (j ^ *k));
    }
    if (rotate)
        return (*k == 0) ? SLP_PERM_SAME : SLP_PERM_ROTATE;
    return (exchange && *k < nr && (*k & (*k - 1)) == 0) ? SLP_PERM_EXCHANGE : SLP_PERM_ANY;
}

slp_val
slp_perm(slp_t p, slp_val a, const uint8_t * ix, int lanes)
{
    slp_ins_ptr ins = p->ins + p->nr_ins;
    slp_val r = p->nr_vals;

    ins->op = SLP_OP_PERM;
    ins->flags = 0;
    ins->nr_in = 1;
    ins->nr_out = 1;
    ins->out0 = r;
    ins->in[0] = a;
    ins->in[1] = _slp_perm_add(p, ix, lanes);

    p->vals[r].type = p->vals[a].type;
    p->vals[r].kind = SLP_VAL_INS;
    p->vals[r].lanes = lanes;
    p->vals[r].aux = p->nr_ins;

    p->nr_ins++;
    p->nr_vals++;
    return r;
}
