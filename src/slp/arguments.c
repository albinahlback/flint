/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "nmod.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"

slp_val
slp_scalar(slp_t p, slp_type_t type)
{
    slp_val r;
    slp_arg_ptr arg;

    slp_fit_length(p, 0, 1, 0);
    _slp_fit_tables(p, 1, 0, 0, 0);

    r = p->nr_vals;
    p->vals[r].type = type;
    p->vals[r].kind = SLP_VAL_ARG;
    p->vals[r].lanes = 1;
    p->vals[r].aux = p->nr_args;

    arg = p->args + p->nr_args;
    arg->is_array = 0;
    arg->word = 0;
    arg->form = SLP_FORM_PLAIN;
    arg->_unused = 0;
    arg->idx = r;

    p->nr_vals++;
    p->nr_args++;
    return r;
}

static slp_arr
_slp_array(slp_t p, slp_type_t type, slp_arr_kind_t kind)
{
    slp_arr r;
    slp_arr_info_ptr arr;
    slp_arg_ptr arg;

    _slp_fit_tables(p, 1, 1, 0, 0);

    r = p->nr_arrs;
    arr = p->arrs + r;
    arr->kind = kind;
    arr->type = type;
    arr->arg = p->nr_args;
    arr->len = SLP_NONE;
    arr->times = SLP_NONE;

    arg = p->args + p->nr_args;
    arg->is_array = 1;
    arg->word = 0;
    arg->form = SLP_FORM_PLAIN;
    arg->_unused = 0;
    arg->idx = r;

    p->nr_arrs++;
    p->nr_args++;
    return r;
}

slp_arr slp_input  (slp_t p, slp_type_t type) { return _slp_array(p, type, SLP_ARR_INPUT);   }
slp_arr slp_output (slp_t p, slp_type_t type) { return _slp_array(p, type, SLP_ARR_OUTPUT);  }
slp_arr slp_inplace(slp_t p, slp_type_t type) { return _slp_array(p, type, SLP_ARR_INPLACE); }

void
slp_arr_len(slp_t p, slp_arr arr, slp_val len)
{
    p->arrs[arr].len = len;
}

void
slp_arr_times(slp_t p, slp_arr arr, slp_val times)
{
    p->arrs[arr].times = times;
}

int
_slp_word_fits(const gr_ctx_t ctx, int word)
{
    int w = _slp_ctx_nmod(ctx);

    return (word == 8 || word == 16 || word == 32) && word < w
        && NMOD_CTX(ctx).n - 1 <= (UWORD(1) << word) - 1;
}

int
slp_arr_word(slp_t p, slp_arr arr, int word)
{
    int w = _slp_ctx_nmod(p->ctx);

    if (w == 0 || arr < 0 || (slong) arr >= p->nr_arrs || p->arrs[arr].type != SLP_MAIN
            || (word != w && !_slp_word_fits(p->ctx, word)))
        return SLP_ERR_ARG;
    p->args[p->arrs[arr].arg].word = (uint8_t) ((word == w) ? 0 : word);
    return SLP_SUCCESS;
}

int
_slp_form_fits(const gr_ctx_t ctx)
{
    return _slp_ctx_mpn_mod(ctx) != 0 && (MPN_MOD_CTX_MODULUS(ctx)[0] & 1);
}

void
_slp_form_scale(gr_ptr c, gr_ctx_t ctx, int back)
{
    slong e = 64 * (slong) _slp_ctx_mpn_mod(ctx);

    FLINT_ASSERT(_slp_form_fits(ctx));
    GR_MUST_SUCCEED(gr_one(c, ctx));
    GR_MUST_SUCCEED(gr_mul_2exp_si(c, c, back ? -e : e, ctx));
}

void
_slp_copy_words(slp_t q, const slp_t p)
{
    slong k;

    FLINT_ASSERT(q->nr_args == p->nr_args);
    for (k = 0; k < p->nr_args; k++)
    {
        q->args[k].word = p->args[k].word;
        q->args[k].form = p->args[k].form;
    }
}
