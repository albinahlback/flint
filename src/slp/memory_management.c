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

    p->perm = NULL;
    p->nr_perm = 0;
    p->alloc_perm = 0;

    p->cst = NULL;
    p->nr_cst = 0;
    p->alloc_cst = 0;
    p->sz_cst = 0;

    p->funcs = NULL;
    p->func = SLP_NONE;

    p->ctx = ctx;
    p->ins_flags = 0;
}

/* Ids and offsets are uint32_t with SLP_NONE reserved, so counts are at most
 * SLP_NONE (and WORD_MAX on 32-bit platforms). */
#define SLP_MAX_LEN ((slong) FLINT_MIN((ulong) WORD_MAX, (ulong) SLP_NONE))

/* Returns the new allocation for len entries, at least doubling alloc. */
static slong
_slp_grow(slong alloc, slong len, const char * name)
{
    if (len > SLP_MAX_LEN)
        flint_throw(FLINT_ERROR, "slp_fit_length: too many %s", name);

    if (alloc <= SLP_MAX_LEN / 2) len = FLINT_MAX(len, 2 * alloc);
    else len = SLP_MAX_LEN;

    return len;
}

void
slp_fit_length(slp_t p, slong nr_ins, slong nr_vals, slong nr_ext)
{
    if (p->nr_ins + nr_ins > p->alloc_ins)
    {
        p->alloc_ins = _slp_grow(p->alloc_ins, p->nr_ins + nr_ins, "instructions");
        p->ins = flint_realloc(p->ins, p->alloc_ins * sizeof(slp_ins_struct));
    }

    if (p->nr_vals + nr_vals > p->alloc_vals)
    {
        p->alloc_vals = _slp_grow(p->alloc_vals, p->nr_vals + nr_vals, "values");
        p->vals = flint_realloc(p->vals, p->alloc_vals * sizeof(slp_val_info_struct));
    }

    if (p->nr_ext + nr_ext > p->alloc_ext)
    {
        p->alloc_ext = _slp_grow(p->alloc_ext, p->nr_ext + nr_ext, "ext slots");
        p->ext = flint_realloc(p->ext, p->alloc_ext * sizeof(uint32_t));
    }
}

void
_slp_fit_tables(slp_t p, slong nr_args, slong nr_arrs, slong nr_cst64, slong nr_cst)
{
    if (p->nr_args + nr_args > p->alloc_args)
    {
        p->alloc_args = _slp_grow(p->alloc_args, p->nr_args + nr_args, "arguments");
        p->args = flint_realloc(p->args, p->alloc_args * sizeof(slp_arg_struct));
    }

    if (p->nr_arrs + nr_arrs > p->alloc_arrs)
    {
        p->alloc_arrs = _slp_grow(p->alloc_arrs, p->nr_arrs + nr_arrs, "arrays");
        p->arrs = flint_realloc(p->arrs, p->alloc_arrs * sizeof(slp_arr_info_struct));
    }

    if (p->nr_cst64 + nr_cst64 > p->alloc_cst64)
    {
        p->alloc_cst64 = _slp_grow(p->alloc_cst64, p->nr_cst64 + nr_cst64, "constants");
        p->cst64 = flint_realloc(p->cst64, p->alloc_cst64 * sizeof(uint64_t));
    }

    if (p->nr_cst + nr_cst > p->alloc_cst)
    {
        p->alloc_cst = _slp_grow(p->alloc_cst, p->nr_cst + nr_cst, "constants");
        p->cst = flint_realloc(p->cst, p->alloc_cst * p->ctx->sizeof_elem);
        p->sz_cst = p->ctx->sizeof_elem;
    }
}

/* Clears the functions of p, if p owns them, but not their table. */
static void
_clear_funcs(slp_t p)
{
    slong k;

    if (p->funcs == NULL || p->func != SLP_NONE)
        return;
    for (k = 0; k < p->funcs->nr; k++)
    {
        slp_clear(p->funcs->body[k]);
        flint_free(p->funcs->body[k]);
    }
    p->funcs->nr = 0;
}

void
_slp_reset(slp_t p, gr_ctx_t ctx)
{
    _clear_funcs(p);
    if (p->nr_cst != 0)
        _gr_vec_clear(p->cst, p->nr_cst, p->ctx);

    /* the MAIN constants are sized by the context, and the old context may
       be gone if there are none (or another one made in its place) */
    if (p->ctx != ctx || p->sz_cst != ctx->sizeof_elem)
    {
        flint_free(p->cst);
        p->cst = NULL;
        p->alloc_cst = 0;
    }

    p->nr_ins = 0;
    p->nr_ext = 0;
    p->nr_vals = 0;
    p->nr_arrs = 0;
    p->nr_args = 0;
    p->nr_cst64 = 0;
    p->nr_perm = 0;
    p->nr_cst = 0;
    p->ctx = ctx;
    p->ins_flags = 0;
}

void
slp_clear(slp_t p)
{
    _clear_funcs(p);
    if (p->funcs != NULL && p->func == SLP_NONE)
    {
        flint_free(p->funcs->body);
        flint_free(p->funcs);
    }

    /* (the context of an empty program may be NULL) */
    if (p->nr_cst != 0)
        _gr_vec_clear(p->cst, p->nr_cst, p->ctx);

    flint_free(p->ins);
    flint_free(p->ext);
    flint_free(p->vals);
    flint_free(p->arrs);
    flint_free(p->args);
    flint_free(p->cst64);
    flint_free(p->perm);
    flint_free(p->cst);
}
