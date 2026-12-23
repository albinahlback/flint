/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "gr.h"
#include "slp.h"

int
slp_layout_native(slp_layout_t l, slp_type_t type, gr_ctx_struct * ctx, int lanes)
{
    int kind = SLP_WORD_UINT, word = 64;

    FLINT_ASSERT(lanes >= 1 && lanes <= UINT16_MAX);

    if (type == SLP_MAIN)
    {
        if (_slp_ctx_float(ctx))
        {
            kind = SLP_WORD_FLOAT;
            word = _slp_ctx_float(ctx);
        }
        else if (_slp_ctx_limb(ctx))
            word = _slp_ctx_limb(ctx);
        else if (_slp_ctx_nmod(ctx))
            word = _slp_ctx_nmod(ctx);
        else
            return SLP_ERR_UNSUPPORTED;
    }
    else if (type != SLP_Z64)
        return SLP_ERR_UNSUPPORTED;

    memset(l, 0, sizeof(slp_layout_struct));
    l->kind = kind;
    l->word = word;
    l->lanes = lanes;
    l->nr_words = 1;
    return SLP_SUCCESS;
}

int
slp_layout_equal(const slp_layout_t l1, const slp_layout_t l2)
{
    return l1->kind == l2->kind && l1->word == l2->word && l1->radix == l2->radix
        && l1->digit == l2->digit && l1->lanes == l2->lanes
        && l1->shared == l2->shared && l1->nr_words == l2->nr_words;
}

/* The blocks of an array for m instances. */
static slong
_nr_blocks(const slp_layout_t l, slong m)
{
    if (l->shared)
        return 1;
    return m / l->lanes + (m % l->lanes != 0);
}

size_t
slp_layout_size(const slp_layout_t l, slong len, slong m)
{
    return (size_t) _nr_blocks(l, m) * l->lanes * (size_t) len * l->nr_words * (l->word / 8);
}

/* Sets word i rs of r to word i xs of x, words being of sz bytes, for
 * i < n. */
static void
_copy_words(char * r, slong rs, const char * x, slong xs, slong n, slong sz)
{
    slong i;

    rs *= sz;
    xs *= sz;

    /* (a memcpy of constant size is a load and a store) */
    switch (sz)
    {
        case 8: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 8); break;
        case 4: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 4); break;
        case 2: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 2); break;
        default: for (i = 0; i < n; i++) r[i * rs] = x[i * xs];
    }
}

static void
_check_layout(const slp_layout_t l, const gr_ctx_struct * ctx)
{
    if (l->radix != 0 || l->nr_words != 1)
        flint_throw(FLINT_ERROR, "slp_layout: elements of several digits are not supported\n");

    FLINT_ASSERT(!l->shared || l->lanes == 1);
    FLINT_ASSERT(l->word / 8 == ((ctx == NULL) ? 8 : (slong) ctx->sizeof_elem));
    (void) ctx;
}

void
slp_pack(void * r, const slp_layout_t l, gr_srcptr x, slong stride, slong len, slong m,
        gr_ctx_struct * ctx)
{
    slong sz = l->word / 8, w = l->lanes, nr, j;

    _check_layout(l, ctx);
    if (l->shared)
        m = 1;
    nr = _nr_blocks(l, m) * w;

    for (j = 0; j < nr; j++)
        _copy_words((char *) r + ((j / w) * len * w + j % w) * sz, w,
                (const char *) x + FLINT_MIN(j, m - 1) * stride * sz, 1, len, sz);
}

void
slp_unpack(gr_ptr x, slong stride, const void * r, const slp_layout_t l, slong len, slong m,
        gr_ctx_struct * ctx)
{
    slong sz = l->word / 8, w = l->lanes, j;

    _check_layout(l, ctx);
    if (l->shared)
        m = 1;

    for (j = 0; j < m; j++)
        _copy_words((char *) x + j * stride * sz, 1,
                (const char *) r + ((j / w) * len * w + j % w) * sz, w, len, sz);
}
