/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "dfloat.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"

#define LAYOUT_GUARD 16

/* Packing and unpacking against the formula of slp_layout_struct, byte by
 * byte, with guards around what is written. */
TEST_FUNCTION_START(slp_layout, state)
{
    slong iter, nr_narrow = 0, nr_form = 0;

    for (iter = 0; iter < 5000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ring;
        gr_ctx_struct * ctx = ring;
        slp_layout_t l, l2;
        slp_type_t type = SLP_MAIN;
        int kind = SLP_WORD_UINT, word = 64, lanes, shared;
        slong len, m, mm, stride, sz, rsz, w, nx, i, j, k, blocks, D = 1, d;
        ulong n = 0;
        unsigned char * x, * y, * r, * e, * xf;
        int form;
        size_t nr;

        switch (n_randint(state, 13))
        {
            case 0: gr_ctx_init_limb(ring); break;
            case 1: word = 8;  gr_ctx_init_uint(ring, 8);  break;
            case 2: word = 16; gr_ctx_init_uint(ring, 16); break;
            case 3: word = 32; gr_ctx_init_uint(ring, 32); break;
            case 4: kind = SLP_WORD_FLOAT; GR_MUST_SUCCEED(gr_ctx_init_dfloat(ring, 1, 0)); break;
            case 5: kind = SLP_WORD_FLOAT; word = 32; gr_ctx_init_ffloat(ring); break;
            case 6: gr_ctx_init_limb(ring); type = SLP_Z64; ctx = NULL; break;
            /* n of D limbs, the elements (any words, as they are only copied) */
            case 7:
            case 8:
            {
                ulong v[MPN_MOD_MAX_LIMBS];

                D = 2 + n_randint(state, MPN_MOD_MAX_LIMBS - 1);
                for (i = 0; i < D; i++)
                    v[i] = n_randlimb(state) | 1;
                GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ring, v, D));
                break;
            }
            /* Z/nZ, whose elements may have fewer bits if n fits */
            default: n = (UWORD(1) << (8 << n_randint(state, 3)));
                     n = n_randint(state, 2) ? n : 1 + n_randint(state, n);
                     if (n_randint(state, 2) && n <= UWORD(0xffffffff))
                     {
                         word = 32;
                         GR_MUST_SUCCEED(gr_ctx_init_nmod32(ring, (unsigned int) n));
                     }
                     else
                         GR_MUST_SUCCEED(gr_ctx_init_nmod(ring, n));
        }

        shared = (n_randint(state, 5) == 0);
        lanes = shared ? 1 : 1 + n_randint(state, 17);
        len = n_randint(state, 10);
        m = n_randint(state, 50);
        stride = len + n_randint(state, 4);
        mm = shared ? 1 : m;            /* the instances stored */
        rsz = word / 8;
        w = lanes;

        if (slp_layout_native(l, type, ctx, lanes) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("native layout refused\n");
        l->shared = shared;
        form = (D != 1 && n_randint(state, 2)) ? SLP_FORM_MONTGOMERY : SLP_FORM_PLAIN;
        l->form = form;
        nr_form += (form != SLP_FORM_PLAIN);
        if (l->kind != kind || l->word != word || l->lanes != lanes || l->nr_words != D || l->radix != 0)
            TEST_FUNCTION_FAIL("native layout wrong (word %d)\n", word);
        if (n != 0)
        {
            int narrow = 8 << n_randint(state, 4);

            if (narrow < word && n - 1 <= (UWORD(1) << narrow) - 1)
            {
                l->word = word = narrow;
                nr_narrow++;
            }
        }
        sz = word / 8;

        *l2 = *l;
        if (!slp_layout_equal(l, l2))
            TEST_FUNCTION_FAIL("equal layouts differ\n");
        l2->lanes++;
        if (slp_layout_equal(l, l2))
            TEST_FUNCTION_FAIL("different layouts equal\n");
        *l2 = *l;
        l2->form ^= 1;
        if (slp_layout_equal(l, l2))
            TEST_FUNCTION_FAIL("layouts of different forms equal\n");

        blocks = (mm + w - 1) / w;
        nr = slp_layout_size(l, len, m);
        if (nr != (size_t) (blocks * w * len * D * sz))
            TEST_FUNCTION_FAIL("size %wu (len %wd, m %wd, lanes %d)\n", (ulong) nr, len, m, lanes);

        nx = (mm * stride + 1) * D * rsz;
        x = flint_malloc(nx);
        xf = flint_malloc(nx);
        y = flint_malloc(nx);
        r = flint_malloc(nr + 2 * LAYOUT_GUARD);
        e = flint_malloc(nr + 2 * LAYOUT_GUARD);
        for (k = 0; k < nx; k++)
            x[k] = n_randint(state, 256);
        for (k = 0; k < nx / rsz && n != 0; k++)
            _slp_word_set(x + k * rsz, n_randint(state, 4) ? n_randlimb(state) % n : n - 1, rsz);
        /* (x in the form: a 2^(64 D), for elements that are reduced) */
        for (k = 0; k < nx / (D * rsz) && form != SLP_FORM_PLAIN; k++)
        {
            ulong t[MPN_MOD_MAX_LIMBS];

            GR_MUST_SUCCEED(gr_randtest(t, state, ring));
            memcpy(x + k * D * rsz, t, D * rsz);
        }
        memcpy(xf, x, nx);
        for (k = 0; k < nx / (D * rsz) && form != SLP_FORM_PLAIN; k++)
        {
            ulong t[MPN_MOD_MAX_LIMBS];

            memcpy(t, x + k * D * rsz, D * rsz);
            GR_MUST_SUCCEED(gr_mul_2exp_si(t, t, 64 * D, ring));
            memcpy(xf + k * D * rsz, t, D * rsz);
        }
        memset(r, 0xa5, nr + 2 * LAYOUT_GUARD);
        memset(e, 0xa5, nr + 2 * LAYOUT_GUARD);

        /* what is expected, by the formula, with the last instance as
           padding */
        for (j = 0; j < blocks * w; j++)
            for (i = 0; i < len; i++)
                for (d = 0; d < D; d++)
                    _slp_word_set(e + LAYOUT_GUARD + ((((j / w) * len + i) * D + d) * w + j % w) * sz,
                            _slp_word_get(xf + ((FLINT_MIN(j, mm - 1) * stride + i) * D + d) * rsz, rsz), sz);

        slp_pack(r + LAYOUT_GUARD, l, x, stride, len, m, ctx);
        if (memcmp(r, e, nr + 2 * LAYOUT_GUARD) != 0)
            TEST_FUNCTION_FAIL("pack (word %d, lanes %d, shared %d, len %wd, m %wd, stride %wd)\n",
                    word, lanes, shared, len, m, stride);

        /* back, over a y that must stay between the instances; what is in
           the padding must not matter */
        for (j = mm; j < blocks * w; j++)
            for (i = 0; i < len * D; i++)
                memset(r + LAYOUT_GUARD + (((j / w) * len * D + i) * w + j % w) * sz, 0x77, sz);
        memset(y, 0x3c, nx);
        slp_unpack(y, stride, r + LAYOUT_GUARD, l, len, m, ctx);
        for (k = 0; k < nx; k++)
        {
            slong at = k / (rsz * D);
            int in = (at < mm * stride && at % stride < len);

            if (y[k] != (in ? x[k] : 0x3c))
                TEST_FUNCTION_FAIL("unpack (word %d, lanes %d, shared %d, len %wd, m %wd, stride %wd)\n",
                        word, lanes, shared, len, m, stride);
        }

        flint_free(x);
        flint_free(xf);
        flint_free(y);
        flint_free(r);
        flint_free(e);
        gr_ctx_clear(ring);
    }

    if (nr_narrow < iter / 20)
        TEST_FUNCTION_FAIL("%wd layouts of fewer bits\n", nr_narrow);

    if (nr_form < iter / 20)
        TEST_FUNCTION_FAIL("%wd layouts in Montgomery's form\n", nr_form);

    /* elements that are not words */
    {
        gr_ctx_t ring;
        slp_layout_t l;

        gr_ctx_init_fmpz(ring);
        if (slp_layout_native(l, SLP_MAIN, ring, 4) != SLP_ERR_UNSUPPORTED
                || slp_layout_native(l, SLP_CARRY, ring, 4) != SLP_ERR_UNSUPPORTED)
            TEST_FUNCTION_FAIL("layout of elements that are not words\n");
        gr_ctx_clear(ring);
    }

    TEST_FUNCTION_END(state);
}

#undef LAYOUT_GUARD
