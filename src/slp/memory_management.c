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

void
slp_init(slp_t p, gr_ctx_t ctx)
{
    p->ins = NULL;
    p->nr_ins = 0;
    p->alloc_ins = 0;

    p->ext = NULL;
    p->nr_ext = 0;
    p->alloc_ext = 0;

    p->vals = NULL;
    p->nr_vals = 0;
    p->alloc_vals = 0;

    p->arrs = NULL;
    p->nr_arrs = 0;
    p->alloc_arrs = 0;

    p->args = NULL;
    p->nr_args = 0;
    p->alloc_args = 0;

    p->cst64 = NULL;
    p->nr_cst64 = 0;
    p->alloc_cst64 = 0;

    p->cst = NULL;
    p->nr_cst = 0;
    p->alloc_cst = 0;

    p->ctx = ctx;
}

void
slp_clear(slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_cst; ix++)
        gr_heap_clear(p->cst[ix], p->ctx);

    flint_free(p->ins);
    flint_free(p->ext);
    flint_free(p->vals);
    flint_free(p->arrs);
    flint_free(p->args);
    flint_free(p->cst64);
    flint_free(p->cst);
}
