/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <gmp.h>
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "gr_generic.h"

/* The ring Z/2^FLINT_BITS Z with elements of type ulong: limb arithmetic
   with wraparound. */

static int
limb_ctx_write(gr_stream_t out, gr_ctx_t ctx)
{
    int status = GR_SUCCESS;
    status |= gr_stream_write(out, "Integers mod 2^");
    status |= gr_stream_write_si(out, FLINT_BITS);
    status |= gr_stream_write(out, " (limb)");
    return status;
}

static void limb_init(ulong * x, const gr_ctx_t ctx) { x[0] = 0; }
static void limb_clear(ulong * x, const gr_ctx_t ctx) { }
static void limb_swap(ulong * x, ulong * y, const gr_ctx_t ctx) { FLINT_SWAP(ulong, *x, *y); }
static void limb_set_shallow(ulong * res, const ulong * x, const gr_ctx_t ctx) { res[0] = x[0]; }

static int
limb_randtest(ulong * res, flint_rand_t state, const gr_ctx_t ctx)
{
    res[0] = n_randtest(state);
    return GR_SUCCESS;
}

static int
limb_write(gr_stream_t out, const ulong * x, const gr_ctx_t ctx)
{
    return gr_stream_write_ui(out, x[0]);
}

static int limb_zero(ulong * x, const gr_ctx_t ctx) { x[0] = 0; return GR_SUCCESS; }
static int limb_one(ulong * x, const gr_ctx_t ctx) { x[0] = 1; return GR_SUCCESS; }
static int limb_neg_one(ulong * x, const gr_ctx_t ctx) { x[0] = UWORD_MAX; return GR_SUCCESS; }

static int limb_set(ulong * res, const ulong * x, const gr_ctx_t ctx) { res[0] = x[0]; return GR_SUCCESS; }
static int limb_set_si(ulong * res, slong v, const gr_ctx_t ctx) { res[0] = (ulong) v; return GR_SUCCESS; }
static int limb_set_ui(ulong * res, ulong v, const gr_ctx_t ctx) { res[0] = v; return GR_SUCCESS; }

static int
limb_set_fmpz(ulong * res, const fmpz_t v, const gr_ctx_t ctx)
{
    if (!COEFF_IS_MPZ(*v))
    {
        res[0] = (ulong) *v;
    }
    else
    {
        mpz_ptr z = COEFF_TO_PTR(*v);
        res[0] = (z->_mp_size > 0) ? z->_mp_d[0] : -z->_mp_d[0];
    }

    return GR_SUCCESS;
}

static int
limb_get_fmpz(fmpz_t res, const ulong * x, const gr_ctx_t ctx)
{
    fmpz_set_ui(res, x[0]);
    return GR_SUCCESS;
}

static truth_t limb_is_zero(const ulong * x, const gr_ctx_t ctx) { return (x[0] == 0) ? T_TRUE : T_FALSE; }
static truth_t limb_is_one(const ulong * x, const gr_ctx_t ctx) { return (x[0] == 1) ? T_TRUE : T_FALSE; }
static truth_t limb_is_neg_one(const ulong * x, const gr_ctx_t ctx) { return (x[0] == UWORD_MAX) ? T_TRUE : T_FALSE; }
static truth_t limb_equal(const ulong * x, const ulong * y, const gr_ctx_t ctx) { return (x[0] == y[0]) ? T_TRUE : T_FALSE; }

static int limb_neg(ulong * res, const ulong * x, const gr_ctx_t ctx) { res[0] = -x[0]; return GR_SUCCESS; }
static int limb_add(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx) { res[0] = x[0] + y[0]; return GR_SUCCESS; }
static int limb_add_si(ulong * res, const ulong * x, slong y, const gr_ctx_t ctx) { res[0] = x[0] + (ulong) y; return GR_SUCCESS; }
static int limb_add_ui(ulong * res, const ulong * x, ulong y, const gr_ctx_t ctx) { res[0] = x[0] + y; return GR_SUCCESS; }
static int limb_sub(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx) { res[0] = x[0] - y[0]; return GR_SUCCESS; }
static int limb_sub_si(ulong * res, const ulong * x, slong y, const gr_ctx_t ctx) { res[0] = x[0] - (ulong) y; return GR_SUCCESS; }
static int limb_sub_ui(ulong * res, const ulong * x, ulong y, const gr_ctx_t ctx) { res[0] = x[0] - y; return GR_SUCCESS; }
static int limb_mul(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx) { res[0] = x[0] * y[0]; return GR_SUCCESS; }
static int limb_mul_si(ulong * res, const ulong * x, slong y, const gr_ctx_t ctx) { res[0] = x[0] * (ulong) y; return GR_SUCCESS; }
static int limb_mul_ui(ulong * res, const ulong * x, ulong y, const gr_ctx_t ctx) { res[0] = x[0] * y; return GR_SUCCESS; }
static int limb_addmul(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx) { res[0] += x[0] * y[0]; return GR_SUCCESS; }
static int limb_submul(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx) { res[0] -= x[0] * y[0]; return GR_SUCCESS; }
static int limb_mul_two(ulong * res, const ulong * x, const gr_ctx_t ctx) { res[0] = x[0] << 1; return GR_SUCCESS; }
static int limb_sqr(ulong * res, const ulong * x, const gr_ctx_t ctx) { res[0] = x[0] * x[0]; return GR_SUCCESS; }

/* Multiplication by 2^y; for y < 0 this is a division by 2^-y, which is not
   unique since 2 is not a unit. */
static int
limb_mul_2exp_si(ulong * res, const ulong * x, slong y, const gr_ctx_t ctx)
{
    if (y < 0)
        return GR_DOMAIN;

    res[0] = (y < FLINT_BITS) ? x[0] << y : 0;
    return GR_SUCCESS;
}

static truth_t
limb_is_invertible(const ulong * x, const gr_ctx_t ctx)
{
    return (x[0] & 1) ? T_TRUE : T_FALSE;
}

static int
limb_inv(ulong * res, const ulong * x, const gr_ctx_t ctx)
{
    if (!(x[0] & 1))
        return GR_DOMAIN;

    res[0] = n_binvert(x[0]);
    return GR_SUCCESS;
}

static int
limb_div(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx)
{
    if (!(y[0] & 1))
        return GR_DOMAIN;

    res[0] = x[0] * n_binvert(y[0]);
    return GR_SUCCESS;
}

/* y divides x if and only if x = 0 or y has at most as many trailing zeros
   as x. */
static truth_t
limb_divides(const ulong * y, const ulong * x, const gr_ctx_t ctx)
{
    if (x[0] == 0)
        return T_TRUE;

    if (y[0] == 0)
        return T_FALSE;

    return (flint_ctz(y[0]) <= flint_ctz(x[0])) ? T_TRUE : T_FALSE;
}

static int
limb_div_nonunique(ulong * res, const ulong * x, const ulong * y, const gr_ctx_t ctx)
{
    int v;

    if (x[0] == 0)
    {
        res[0] = 0;
        return GR_SUCCESS;
    }

    if (y[0] == 0)
        return GR_DOMAIN;

    v = flint_ctz(y[0]);
    if (v > flint_ctz(x[0]))
        return GR_DOMAIN;

    res[0] = (x[0] >> v) * n_binvert(y[0] >> v);
    return GR_SUCCESS;
}

static int
limb_ctx_fq_prime(fmpz_t res, gr_ctx_t ctx)
{
    return GR_DOMAIN;
}

int _limb_methods_initialized = 0;

gr_static_method_table _limb_methods;

gr_method_tab_input _limb_methods_input[] =
{
    {GR_METHOD_CTX_WRITE,       (gr_funcptr) limb_ctx_write},
    {GR_METHOD_CTX_IS_RING,     (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_COMMUTATIVE_RING, (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_INTEGRAL_DOMAIN,  (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_FIELD,            (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_UNIQUE_FACTORIZATION_DOMAIN,
                                        (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_FINITE,   (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_FINITE_CHARACTERISTIC,
                                (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_EXACT,    (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_CANONICAL,
                                (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_FQ_PRIME,    (gr_funcptr) limb_ctx_fq_prime},
    {GR_METHOD_INIT,            (gr_funcptr) limb_init},
    {GR_METHOD_CLEAR,           (gr_funcptr) limb_clear},
    {GR_METHOD_SWAP,            (gr_funcptr) limb_swap},
    {GR_METHOD_SET_SHALLOW,     (gr_funcptr) limb_set_shallow},
    {GR_METHOD_RANDTEST,        (gr_funcptr) limb_randtest},
    {GR_METHOD_WRITE,           (gr_funcptr) limb_write},
    {GR_METHOD_ZERO,            (gr_funcptr) limb_zero},
    {GR_METHOD_ONE,             (gr_funcptr) limb_one},
    {GR_METHOD_NEG_ONE,         (gr_funcptr) limb_neg_one},
    {GR_METHOD_IS_ZERO,         (gr_funcptr) limb_is_zero},
    {GR_METHOD_IS_ONE,          (gr_funcptr) limb_is_one},
    {GR_METHOD_IS_NEG_ONE,      (gr_funcptr) limb_is_neg_one},
    {GR_METHOD_EQUAL,           (gr_funcptr) limb_equal},
    {GR_METHOD_SET,             (gr_funcptr) limb_set},
    {GR_METHOD_SET_SI,          (gr_funcptr) limb_set_si},
    {GR_METHOD_SET_UI,          (gr_funcptr) limb_set_ui},
    {GR_METHOD_SET_FMPZ,        (gr_funcptr) limb_set_fmpz},
    {GR_METHOD_GET_FMPZ,        (gr_funcptr) limb_get_fmpz},
    {GR_METHOD_NEG,             (gr_funcptr) limb_neg},
    {GR_METHOD_ADD,             (gr_funcptr) limb_add},
    {GR_METHOD_ADD_SI,          (gr_funcptr) limb_add_si},
    {GR_METHOD_ADD_UI,          (gr_funcptr) limb_add_ui},
    {GR_METHOD_SUB,             (gr_funcptr) limb_sub},
    {GR_METHOD_SUB_SI,          (gr_funcptr) limb_sub_si},
    {GR_METHOD_SUB_UI,          (gr_funcptr) limb_sub_ui},
    {GR_METHOD_MUL,             (gr_funcptr) limb_mul},
    {GR_METHOD_MUL_SI,          (gr_funcptr) limb_mul_si},
    {GR_METHOD_MUL_UI,          (gr_funcptr) limb_mul_ui},
    {GR_METHOD_ADDMUL,          (gr_funcptr) limb_addmul},
    {GR_METHOD_SUBMUL,          (gr_funcptr) limb_submul},
    {GR_METHOD_MUL_TWO,         (gr_funcptr) limb_mul_two},
    {GR_METHOD_SQR,             (gr_funcptr) limb_sqr},
    {GR_METHOD_MUL_2EXP_SI,     (gr_funcptr) limb_mul_2exp_si},
    {GR_METHOD_IS_INVERTIBLE,   (gr_funcptr) limb_is_invertible},
    {GR_METHOD_INV,             (gr_funcptr) limb_inv},
    {GR_METHOD_DIV,             (gr_funcptr) limb_div},
    {GR_METHOD_DIVIDES,         (gr_funcptr) limb_divides},
    {GR_METHOD_DIV_NONUNIQUE,   (gr_funcptr) limb_div_nonunique},
    {0,                         (gr_funcptr) NULL},
};

void
gr_ctx_init_limb(gr_ctx_t ctx)
{
    ctx->which_ring = GR_CTX_LIMB;
    ctx->sizeof_elem = sizeof(ulong);
    ctx->size_limit = WORD_MAX;

    ctx->methods = _limb_methods;

    if (!_limb_methods_initialized)
    {
        gr_method_tab_init(_limb_methods, _limb_methods_input);
        _limb_methods_initialized = 1;
    }
}
