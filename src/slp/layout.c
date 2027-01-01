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
#include "mpn_mod.h"
#include "slp.h"

int
slp_layout_native(slp_layout_t l, slp_type_t type, gr_ctx_struct * ctx, int lanes)
{
    int kind = SLP_WORD_UINT, word = 64, nr = 1;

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
        else if (_slp_ctx_mpn_mod(ctx))
            nr = _slp_ctx_mpn_mod(ctx);
        else
            return SLP_ERR_UNSUPPORTED;
    }
    else if (type != SLP_Z64)
        return SLP_ERR_UNSUPPORTED;

    memset(l, 0, sizeof(slp_layout_struct));
    l->kind = kind;
    l->word = word;
    l->lanes = lanes;
    l->nr_words = nr;
    return SLP_SUCCESS;
}

int
slp_layout_equal(const slp_layout_t l1, const slp_layout_t l2)
{
    return l1->kind == l2->kind && l1->word == l2->word && l1->radix == l2->radix
        && l1->digit == l2->digit && l1->lanes == l2->lanes
        && l1->shared == l2->shared && l1->form == l2->form && l1->nr_words == l2->nr_words;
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

/* Sets word i rs of r, of rsz bytes, to word i xs of x, of xsz bytes, for
 * i < n. */
static void
_copy_words(char * r, slong rs, slong rsz, const char * x, slong xs, slong xsz, slong n)
{
    slong i, sz = rsz;

    rs *= rsz;
    xs *= xsz;

    /* (sizes that are constant, as below) */
    if (rsz != xsz)
    {
#define COPY(a, b) \
        case 16 * (a) + (b): \
            for (i = 0; i < n; i++) \
                _slp_word_set(r + i * rs, _slp_word_get(x + i * xs, b), a); \
            break;
        switch (16 * rsz + xsz)
        {
            COPY(1, 4) COPY(2, 4) COPY(1, 8) COPY(2, 8) COPY(4, 8)
            COPY(4, 1) COPY(4, 2) COPY(8, 1) COPY(8, 2) COPY(8, 4)
            default: FLINT_ASSERT(0);
        }
#undef COPY
        return;
    }

    /* (a memcpy of constant size is a load and a store) */
    switch (sz)
    {
        case 8: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 8); break;
        case 4: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 4); break;
        case 2: for (i = 0; i < n; i++) memcpy(r + i * rs, x + i * xs, 2); break;
        default: for (i = 0; i < n; i++) r[i * rs] = x[i * xs];
    }
}

/* Checks l, and returns the bytes of an element in the ring, or of each of the limbs that it is. */
static slong
_check_layout(const slp_layout_t l, const gr_ctx_struct * ctx)
{
    slong nr = (ctx == NULL) ? 1 : FLINT_MAX(_slp_ctx_mpn_mod(ctx), 1), sz = (ctx == NULL) ? 8 : (slong) ctx->sizeof_elem / nr;

    if (l->radix != 0 || l->nr_words != nr)
        flint_throw(FLINT_ERROR, "slp_layout: elements of several digits are not supported\n");

    if (l->form != SLP_FORM_PLAIN && (l->form != SLP_FORM_MONTGOMERY || ctx == NULL || !_slp_form_fits(ctx)))
        flint_throw(FLINT_ERROR, "slp_layout: the ring does not have this form\n");

    FLINT_ASSERT(!l->shared || l->lanes == 1);
    FLINT_ASSERT(l->word / 8 == sz || (ctx != NULL && _slp_word_fits(ctx, l->word)));
    return sz;
}

/* Sets n elements of D words of r to those of x times c.  From an element of r to the next are rs words, and
 * from a word of it to the next rw, and for x xs and xw. */
static void
_convert(ulong * r, slong rs, slong rw, const ulong * x, slong xs, slong xw, slong n, slong D, gr_srcptr c, gr_ctx_struct * ctx)
{
    ulong t[MPN_MOD_MAX_LIMBS];
    slong i, d;

    for (i = 0; i < n; i++)
    {
        for (d = 0; d < D; d++)
            memcpy(t + d, x + i * xs + d * xw, sizeof(ulong));
        GR_MUST_SUCCEED(gr_mul(t, t, c, ctx));
        for (d = 0; d < D; d++)
            memcpy(r + i * rs + d * rw, t + d, sizeof(ulong));
    }
}

void
slp_pack(void * r, const slp_layout_t l, gr_srcptr x, slong stride, slong len, slong m,
        gr_ctx_struct * ctx)
{
    slong sz = l->word / 8, xsz = _check_layout(l, ctx), w = l->lanes, D = l->nr_words, nr, j, d;

    if (l->shared)
        m = 1;
    nr = _nr_blocks(l, m) * w;

    if (l->form != SLP_FORM_PLAIN)
    {
        ulong c[MPN_MOD_MAX_LIMBS];

        _slp_form_scale(c, ctx, 0);
        for (j = 0; j < nr; j++)
            _convert((ulong *) r + (j / w) * len * D * w + j % w, D * w, w,
                    (const ulong *) x + FLINT_MIN(j, m - 1) * stride * D, D, 1, len, D, c, ctx);
        return;
    }

    for (j = 0; j < nr; j++)
        for (d = 0; d < D; d++)
            _copy_words((char *) r + (((j / w) * len * D + d) * w + j % w) * sz, D * w, sz,
                    (const char *) x + (FLINT_MIN(j, m - 1) * stride * D + d) * xsz, D, xsz, len);
}

void
slp_unpack(gr_ptr x, slong stride, const void * r, const slp_layout_t l, slong len, slong m,
        gr_ctx_struct * ctx)
{
    slong sz = l->word / 8, xsz = _check_layout(l, ctx), w = l->lanes, D = l->nr_words, j, d;

    if (l->shared)
        m = 1;

    if (l->form != SLP_FORM_PLAIN)
    {
        ulong c[MPN_MOD_MAX_LIMBS];

        _slp_form_scale(c, ctx, 1);
        for (j = 0; j < m; j++)
            _convert((ulong *) x + j * stride * D, D, 1,
                    (const ulong *) r + (j / w) * len * D * w + j % w, D * w, w, len, D, c, ctx);
        return;
    }

    for (j = 0; j < m; j++)
        for (d = 0; d < D; d++)
            _copy_words((char *) x + (j * stride * D + d) * xsz, D, xsz,
                    (const char *) r + (((j / w) * len * D + d) * w + j % w) * sz, D * w, sz, len);
}
