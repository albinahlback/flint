/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdint.h>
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

/* Z/2^w Z for w = 8, 16, 32: elements as uintN_t (sizeof_elem = w / 8, by
   which gr_ctx_uint_bits tells the width), the methods reading and
   writing them through words reduced mod 2^w. */

static ulong
_uint_get(gr_srcptr x, const gr_ctx_t ctx)
{
    switch (ctx->sizeof_elem)
    {
        case 1: return *(const uint8_t *) x;
        case 2: return *(const uint16_t *) x;
        default: return *(const uint32_t *) x;
    }
}

static int
_uint_put(gr_ptr res, ulong v, const gr_ctx_t ctx)
{
    switch (ctx->sizeof_elem)
    {
        case 1: *(uint8_t *) res = (uint8_t) v; break;
        case 2: *(uint16_t *) res = (uint16_t) v; break;
        default: *(uint32_t *) res = (uint32_t) v; break;
    }
    return GR_SUCCESS;
}

#define UINT_BITS(ctx) (8 * (ctx)->sizeof_elem)
#define UINT_MASK(ctx) ((UWORD(1) << UINT_BITS(ctx)) - 1)
#define G(x) _uint_get(x, ctx)
#define P(r, v) _uint_put(r, v, ctx)

static int
uint_ctx_write(gr_stream_t out, gr_ctx_t ctx)
{
    int status = GR_SUCCESS;
    status |= gr_stream_write(out, "Integers mod 2^");
    status |= gr_stream_write_si(out, UINT_BITS(ctx));
    status |= gr_stream_write(out, " (uint)");
    return status;
}

static void uint_init(gr_ptr x, const gr_ctx_t ctx) { P(x, 0); }
static void uint_clear(gr_ptr x, const gr_ctx_t ctx) { }
static void uint_swap(gr_ptr x, gr_ptr y, const gr_ctx_t ctx) { ulong t = G(x); P(x, G(y)); P(y, t); }
static void uint_set_shallow(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx) { P(res, G(x)); }

static int
uint_randtest(gr_ptr res, flint_rand_t state, const gr_ctx_t ctx)
{
    ulong m = UINT_MASK(ctx);

    /* (n_randtest's special values, also near 2^w) */
    switch (n_randint(state, 4))
    {
        case 0: return P(res, m - n_randint(state, 4));
        case 1: return P(res, n_randint(state, 4));
        default: return P(res, n_randtest(state));
    }
}

static int uint_write(gr_stream_t out, gr_srcptr x, const gr_ctx_t ctx) { return gr_stream_write_ui(out, G(x)); }

static int uint_zero(gr_ptr x, const gr_ctx_t ctx) { return P(x, 0); }
static int uint_one(gr_ptr x, const gr_ctx_t ctx) { return P(x, 1); }
static int uint_neg_one(gr_ptr x, const gr_ctx_t ctx) { return P(x, UWORD_MAX); }

static int uint_set(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx) { return P(res, G(x)); }
static int uint_set_si(gr_ptr res, slong v, const gr_ctx_t ctx) { return P(res, (ulong) v); }
static int uint_set_ui(gr_ptr res, ulong v, const gr_ctx_t ctx) { return P(res, v); }

static int
uint_set_fmpz(gr_ptr res, const fmpz_t v, const gr_ctx_t ctx)
{
    ulong w;

    limb_set_fmpz(&w, v, ctx);
    return P(res, w);
}

static int
uint_get_fmpz(fmpz_t res, gr_srcptr x, const gr_ctx_t ctx)
{
    fmpz_set_ui(res, G(x));
    return GR_SUCCESS;
}

static truth_t uint_is_zero(gr_srcptr x, const gr_ctx_t ctx) { return (G(x) == 0) ? T_TRUE : T_FALSE; }
static truth_t uint_is_one(gr_srcptr x, const gr_ctx_t ctx) { return (G(x) == 1) ? T_TRUE : T_FALSE; }
static truth_t uint_is_neg_one(gr_srcptr x, const gr_ctx_t ctx) { return (G(x) == UINT_MASK(ctx)) ? T_TRUE : T_FALSE; }
static truth_t uint_equal(gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return (G(x) == G(y)) ? T_TRUE : T_FALSE; }

static int uint_neg(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx) { return P(res, -G(x)); }
static int uint_add(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return P(res, G(x) + G(y)); }
static int uint_add_si(gr_ptr res, gr_srcptr x, slong y, const gr_ctx_t ctx) { return P(res, G(x) + (ulong) y); }
static int uint_add_ui(gr_ptr res, gr_srcptr x, ulong y, const gr_ctx_t ctx) { return P(res, G(x) + y); }
static int uint_sub(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return P(res, G(x) - G(y)); }
static int uint_sub_si(gr_ptr res, gr_srcptr x, slong y, const gr_ctx_t ctx) { return P(res, G(x) - (ulong) y); }
static int uint_sub_ui(gr_ptr res, gr_srcptr x, ulong y, const gr_ctx_t ctx) { return P(res, G(x) - y); }
static int uint_mul(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return P(res, G(x) * G(y)); }
static int uint_mul_si(gr_ptr res, gr_srcptr x, slong y, const gr_ctx_t ctx) { return P(res, G(x) * (ulong) y); }
static int uint_mul_ui(gr_ptr res, gr_srcptr x, ulong y, const gr_ctx_t ctx) { return P(res, G(x) * y); }
static int uint_addmul(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return P(res, G(res) + G(x) * G(y)); }
static int uint_submul(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx) { return P(res, G(res) - G(x) * G(y)); }
static int uint_mul_two(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx) { return P(res, G(x) << 1); }
static int uint_sqr(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx) { return P(res, G(x) * G(x)); }

static int
uint_mul_2exp_si(gr_ptr res, gr_srcptr x, slong y, const gr_ctx_t ctx)
{
    if (y < 0)
        return GR_DOMAIN;

    return P(res, (y < UINT_BITS(ctx)) ? G(x) << y : 0);
}

static truth_t uint_is_invertible(gr_srcptr x, const gr_ctx_t ctx) { return (G(x) & 1) ? T_TRUE : T_FALSE; }

static int
uint_inv(gr_ptr res, gr_srcptr x, const gr_ctx_t ctx)
{
    if (!(G(x) & 1))
        return GR_DOMAIN;

    return P(res, n_binvert(G(x)));
}

static int
uint_div(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx)
{
    if (!(G(y) & 1))
        return GR_DOMAIN;

    return P(res, G(x) * n_binvert(G(y)));
}

static truth_t
uint_divides(gr_srcptr y, gr_srcptr x, const gr_ctx_t ctx)
{
    ulong a = G(x), b = G(y);

    if (a == 0)
        return T_TRUE;

    if (b == 0)
        return T_FALSE;

    return (flint_ctz(b) <= flint_ctz(a)) ? T_TRUE : T_FALSE;
}

static int
uint_div_nonunique(gr_ptr res, gr_srcptr x, gr_srcptr y, const gr_ctx_t ctx)
{
    ulong a = G(x), b = G(y);
    int v;

    if (a == 0)
        return P(res, 0);

    if (b == 0)
        return GR_DOMAIN;

    v = flint_ctz(b);
    if (v > flint_ctz(a))
        return GR_DOMAIN;

    /* (a / 2^v) (b / 2^v)^-1 is a solution mod 2^(w - v), so mod 2^w */
    return P(res, (a >> v) * n_binvert(b >> v));
}

#undef G
#undef P

int _uint_methods_initialized = 0;

gr_static_method_table _uint_methods;

gr_method_tab_input _uint_methods_input[] =
{
    {GR_METHOD_CTX_WRITE,       (gr_funcptr) uint_ctx_write},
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
    {GR_METHOD_INIT,            (gr_funcptr) uint_init},
    {GR_METHOD_CLEAR,           (gr_funcptr) uint_clear},
    {GR_METHOD_SWAP,            (gr_funcptr) uint_swap},
    {GR_METHOD_SET_SHALLOW,     (gr_funcptr) uint_set_shallow},
    {GR_METHOD_RANDTEST,        (gr_funcptr) uint_randtest},
    {GR_METHOD_WRITE,           (gr_funcptr) uint_write},
    {GR_METHOD_ZERO,            (gr_funcptr) uint_zero},
    {GR_METHOD_ONE,             (gr_funcptr) uint_one},
    {GR_METHOD_NEG_ONE,         (gr_funcptr) uint_neg_one},
    {GR_METHOD_IS_ZERO,         (gr_funcptr) uint_is_zero},
    {GR_METHOD_IS_ONE,          (gr_funcptr) uint_is_one},
    {GR_METHOD_IS_NEG_ONE,      (gr_funcptr) uint_is_neg_one},
    {GR_METHOD_EQUAL,           (gr_funcptr) uint_equal},
    {GR_METHOD_SET,             (gr_funcptr) uint_set},
    {GR_METHOD_SET_SI,          (gr_funcptr) uint_set_si},
    {GR_METHOD_SET_UI,          (gr_funcptr) uint_set_ui},
    {GR_METHOD_SET_FMPZ,        (gr_funcptr) uint_set_fmpz},
    {GR_METHOD_GET_FMPZ,        (gr_funcptr) uint_get_fmpz},
    {GR_METHOD_NEG,             (gr_funcptr) uint_neg},
    {GR_METHOD_ADD,             (gr_funcptr) uint_add},
    {GR_METHOD_ADD_SI,          (gr_funcptr) uint_add_si},
    {GR_METHOD_ADD_UI,          (gr_funcptr) uint_add_ui},
    {GR_METHOD_SUB,             (gr_funcptr) uint_sub},
    {GR_METHOD_SUB_SI,          (gr_funcptr) uint_sub_si},
    {GR_METHOD_SUB_UI,          (gr_funcptr) uint_sub_ui},
    {GR_METHOD_MUL,             (gr_funcptr) uint_mul},
    {GR_METHOD_MUL_SI,          (gr_funcptr) uint_mul_si},
    {GR_METHOD_MUL_UI,          (gr_funcptr) uint_mul_ui},
    {GR_METHOD_ADDMUL,          (gr_funcptr) uint_addmul},
    {GR_METHOD_SUBMUL,          (gr_funcptr) uint_submul},
    {GR_METHOD_MUL_TWO,         (gr_funcptr) uint_mul_two},
    {GR_METHOD_SQR,             (gr_funcptr) uint_sqr},
    {GR_METHOD_MUL_2EXP_SI,     (gr_funcptr) uint_mul_2exp_si},
    {GR_METHOD_IS_INVERTIBLE,   (gr_funcptr) uint_is_invertible},
    {GR_METHOD_INV,             (gr_funcptr) uint_inv},
    {GR_METHOD_DIV,             (gr_funcptr) uint_div},
    {GR_METHOD_DIVIDES,         (gr_funcptr) uint_divides},
    {GR_METHOD_DIV_NONUNIQUE,   (gr_funcptr) uint_div_nonunique},
    {0,                         (gr_funcptr) NULL},
};

void
gr_ctx_init_uint(gr_ctx_t ctx, int bits)
{
    if (bits == FLINT_BITS)
    {
        gr_ctx_init_limb(ctx);
        return;
    }

    if (bits != 8 && bits != 16 && bits != 32)
        flint_throw(FLINT_ERROR, "gr_ctx_init_uint: bits = %d\n", bits);

    ctx->which_ring = GR_CTX_LIMB;
    ctx->sizeof_elem = bits / 8;
    ctx->size_limit = WORD_MAX;

    ctx->methods = _uint_methods;

    if (!_uint_methods_initialized)
    {
        gr_method_tab_init(_uint_methods, _uint_methods_input);
        _uint_methods_initialized = 1;
    }
}
