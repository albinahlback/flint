/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "gr.h"
#include "slp.h"

static slp_val
_slp_const64(slp_t p, slp_type_t type, uint64_t c)
{
    slp_val r;

    slp_fit_length(p, 0, 1, 0);
    _slp_fit_tables(p, 0, 0, 1, 0);

    r = p->nr_vals;
    p->vals[r].type = type;
    p->vals[r].kind = SLP_VAL_CONST;
    p->vals[r].aux = p->nr_cst64;

    p->cst64[p->nr_cst64] = c;

    p->nr_vals++;
    p->nr_cst64++;
    return r;
}

slp_val slp_const_z64  (slp_t p, int64_t c)  { return _slp_const64(p, SLP_Z64,   c);      }
slp_val slp_const_n64  (slp_t p, uint64_t c) { return _slp_const64(p, SLP_N64,   c);      }
slp_val slp_const_carry(slp_t p, int c)      { return _slp_const64(p, SLP_CARRY, c != 0); }

slp_val
slp_const_main(slp_t p, gr_srcptr c)
{
    slp_val r;
    gr_ptr x;

    slp_fit_length(p, 0, 1, 0);
    _slp_fit_tables(p, 0, 0, 0, 1);

    x = gr_heap_init(p->ctx);
    GR_MUST_SUCCEED(gr_set(x, c, p->ctx));

    r = p->nr_vals;
    p->vals[r].type = SLP_MAIN;
    p->vals[r].kind = SLP_VAL_CONST;
    p->vals[r].aux = p->nr_cst;

    p->cst[p->nr_cst] = x;

    p->nr_vals++;
    p->nr_cst++;
    return r;
}
