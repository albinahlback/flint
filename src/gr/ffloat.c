/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "gr_generic.h"

/* IEEE 754 single precision with elements of type float, as the plain
   doubles of dfloat (d1) are for double precision: results are rounded
   once, overflow gives inf, and inf and NaN are elements.

   Each method does one operation on floats, so that nothing is contracted.
   The operations stay correctly rounded where C evaluates floats in double
   or long double (FLT_EVAL_METHOD 1 or 2): these have at least 2 * 24 + 2
   bits, enough for add, sub, mul, div and sqrt rounded twice to round as
   once. */

static int
ffloat_ctx_write(gr_stream_t out, gr_ctx_t ctx)
{
    return gr_stream_write(out, "Floating-point numbers in single precision (ffloat)");
}

static int ffloat_ctx_get_real_prec(slong * res, gr_ctx_t ctx) { *res = 24; return GR_SUCCESS; }
static int ffloat_ctx_set_real_prec(gr_ctx_t ctx, slong prec) { return GR_UNABLE; }

static void ffloat_init(float * x, const gr_ctx_t ctx) { x[0] = 0.0f; }
static void ffloat_clear(float * x, const gr_ctx_t ctx) { }
static void ffloat_swap(float * x, float * y, const gr_ctx_t ctx) { FLINT_SWAP(float, *x, *y); }
static void ffloat_set_shallow(float * res, const float * x, const gr_ctx_t ctx) { res[0] = x[0]; }

/* Mostly small integers and halves, or random finite floats; one in
   sixteen a special value (+-0, +-inf, NaN, a subnormal, the largest). */
static int
ffloat_randtest(float * res, flint_rand_t state, const gr_ctx_t ctx)
{
    static const float special[8] = { 0.0f, -0.0f, INFINITY, -INFINITY, NAN,
                                       0x1p-149f, -0x1p-127f, 0x1.fffffep127f };
    uint32_t u;

    switch (n_randint(state, 16))
    {
        case 0:
            res[0] = special[n_randint(state, 8)];
            break;
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
            res[0] = (float) ((slong) n_randint(state, 41) - 20) / 2;
            break;
        default:
            /* a significand and sign at random, an exponent in [-32, 31] */
            u = (uint32_t) n_randtest(state);
            u = (u & UINT32_C(0x807fffff)) | ((uint32_t) (127 - 32 + n_randint(state, 64)) << 23);
            memcpy(res, &u, sizeof(float));
    }

    return GR_SUCCESS;
}

/* The shortest decimal that reads back as x. */
static int
ffloat_write(gr_stream_t out, const float * x, const gr_ctx_t ctx)
{
    char s[32];
    int prec;

    if (isnan(x[0]))
        return gr_stream_write(out, "nan");
    if (isinf(x[0]))
        return gr_stream_write(out, (x[0] > 0) ? "+inf" : "-inf");

    for (prec = 1; prec < 9; prec++)
    {
        snprintf(s, sizeof(s), "%.*g", prec, (double) x[0]);
        if (strtof(s, NULL) == x[0])
            break;
    }
    snprintf(s, sizeof(s), "%.*g", prec, (double) x[0]);

    return gr_stream_write(out, s);
}

static int ffloat_zero(float * x, const gr_ctx_t ctx) { x[0] = 0.0f; return GR_SUCCESS; }
static int ffloat_one(float * x, const gr_ctx_t ctx) { x[0] = 1.0f; return GR_SUCCESS; }
static int ffloat_neg_one(float * x, const gr_ctx_t ctx) { x[0] = -1.0f; return GR_SUCCESS; }
static int ffloat_pos_inf(float * x, const gr_ctx_t ctx) { x[0] = INFINITY; return GR_SUCCESS; }
static int ffloat_neg_inf(float * x, const gr_ctx_t ctx) { x[0] = -INFINITY; return GR_SUCCESS; }
static int ffloat_nan(float * x, const gr_ctx_t ctx) { x[0] = NAN; return GR_SUCCESS; }

static int ffloat_set(float * res, const float * x, const gr_ctx_t ctx) { res[0] = x[0]; return GR_SUCCESS; }
static int ffloat_set_d(float * res, double x, const gr_ctx_t ctx) { res[0] = (float) x; return GR_SUCCESS; }
static int ffloat_get_d(double * res, const float * x, const gr_ctx_t ctx) { res[0] = x[0]; return GR_SUCCESS; }

/* x rounded to nearest, once: the 40 leading bits of |x| as a double, the
   last of them set if any bit below them is (which is below the bit that
   decides the rounding to 24 bits), rounded to float and scaled.  (The
   scaling is exact, or overflows to inf as x does.) */
static int
ffloat_set_fmpz(float * res, const fmpz_t x, const gr_ctx_t ctx)
{
    flint_bitcnt_t b = fmpz_bits(x);
    fmpz_t t;
    float f;

    if (b <= 53)
    {
        res[0] = (float) fmpz_get_d(x);
        return GR_SUCCESS;
    }

    if (b > 200)
    {
        res[0] = (fmpz_sgn(x) > 0) ? INFINITY : -INFINITY;
        return GR_SUCCESS;
    }

    fmpz_init(t);
    fmpz_abs(t, x);
    fmpz_tdiv_q_2exp(t, t, b - 40);
    if (fmpz_val2(x) < b - 40)
        fmpz_setbit(t, 0);
    f = (float) fmpz_get_d(t);
    res[0] = (float) ldexp((double) f, (int) (b - 40));
    if (fmpz_sgn(x) < 0)
        res[0] = -res[0];
    fmpz_clear(t);

    return GR_SUCCESS;
}

static int
ffloat_set_si(float * res, slong v, const gr_ctx_t ctx)
{
    fmpz_t t;

    if (FLINT_UABS(v) <= (UWORD(1) << 53))
    {
        res[0] = (float) (double) v;
        return GR_SUCCESS;
    }

    fmpz_init_set_si(t, v);
    ffloat_set_fmpz(res, t, ctx);
    fmpz_clear(t);
    return GR_SUCCESS;
}

static int
ffloat_set_ui(float * res, ulong v, const gr_ctx_t ctx)
{
    fmpz_t t;

    if (v <= (UWORD(1) << 53))
    {
        res[0] = (float) (double) v;
        return GR_SUCCESS;
    }

    fmpz_init_set_ui(t, v);
    ffloat_set_fmpz(res, t, ctx);
    fmpz_clear(t);
    return GR_SUCCESS;
}

static int
ffloat_get_fmpz(fmpz_t res, const float * x, const gr_ctx_t ctx)
{
    if (!isfinite(x[0]) || floorf(x[0]) != x[0])
        return GR_DOMAIN;

    fmpz_set_d(res, (double) x[0]);
    return GR_SUCCESS;
}

static truth_t
ffloat_is_zero(const float * x, const gr_ctx_t ctx)
{
    return isnan(x[0]) ? T_UNKNOWN : (x[0] == 0.0f) ? T_TRUE : T_FALSE;
}

static truth_t
ffloat_is_one(const float * x, const gr_ctx_t ctx)
{
    return isnan(x[0]) ? T_UNKNOWN : (x[0] == 1.0f) ? T_TRUE : T_FALSE;
}

static truth_t
ffloat_is_neg_one(const float * x, const gr_ctx_t ctx)
{
    return isnan(x[0]) ? T_UNKNOWN : (x[0] == -1.0f) ? T_TRUE : T_FALSE;
}

static truth_t
ffloat_equal(const float * x, const float * y, const gr_ctx_t ctx)
{
    if (isnan(x[0]) || isnan(y[0]))
        return T_UNKNOWN;
    return (x[0] == y[0]) ? T_TRUE : T_FALSE;
}

static int ffloat_neg(float * res, const float * x, const gr_ctx_t ctx) { res[0] = -x[0]; return GR_SUCCESS; }
static int ffloat_abs(float * res, const float * x, const gr_ctx_t ctx) { res[0] = fabsf(x[0]); return GR_SUCCESS; }
static int ffloat_add(float * res, const float * x, const float * y, const gr_ctx_t ctx) { res[0] = x[0] + y[0]; return GR_SUCCESS; }
static int ffloat_sub(float * res, const float * x, const float * y, const gr_ctx_t ctx) { res[0] = x[0] - y[0]; return GR_SUCCESS; }
static int ffloat_mul(float * res, const float * x, const float * y, const gr_ctx_t ctx) { res[0] = x[0] * y[0]; return GR_SUCCESS; }
static int ffloat_sqr(float * res, const float * x, const gr_ctx_t ctx) { res[0] = x[0] * x[0]; return GR_SUCCESS; }
static int ffloat_mul_two(float * res, const float * x, const gr_ctx_t ctx) { res[0] = x[0] + x[0]; return GR_SUCCESS; }

static int
ffloat_mul_2exp_si(float * res, const float * x, slong e, const gr_ctx_t ctx)
{
    /* (beyond 400, the result is 0 or inf as for 400) */
    res[0] = ldexpf(x[0], (int) FLINT_MAX(FLINT_MIN(e, 400), -400));
    return GR_SUCCESS;
}

static int
ffloat_div(float * res, const float * x, const float * y, const gr_ctx_t ctx)
{
    if (y[0] == 0.0f)
        return GR_DOMAIN;
    res[0] = x[0] / y[0];
    return GR_SUCCESS;
}

static int
ffloat_inv(float * res, const float * x, const gr_ctx_t ctx)
{
    if (x[0] == 0.0f)
        return GR_DOMAIN;
    res[0] = 1.0f / x[0];
    return GR_SUCCESS;
}

static int
ffloat_sqrt(float * res, const float * x, const gr_ctx_t ctx)
{
    if (x[0] < 0.0f)
        return GR_DOMAIN;
    res[0] = sqrtf(x[0]);
    return GR_SUCCESS;
}

static int
ffloat_cmp(int * res, const float * x, const float * y, const gr_ctx_t ctx)
{
    if (isnan(x[0]) || isnan(y[0]))
    {
        *res = 0;
        return GR_UNABLE;
    }
    *res = (x[0] < y[0]) ? -1 : (x[0] > y[0]);
    return GR_SUCCESS;
}

int _ffloat_methods_initialized = 0;

gr_static_method_table _ffloat_methods;

gr_method_tab_input _ffloat_methods_input[] =
{
    {GR_METHOD_CTX_WRITE,       (gr_funcptr) ffloat_ctx_write},
    {GR_METHOD_CTX_IS_RING,     (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_COMMUTATIVE_RING, (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_INTEGRAL_DOMAIN,  (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_FIELD,            (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_UNIQUE_FACTORIZATION_DOMAIN,
                                        (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_FINITE,           (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_FINITE_CHARACTERISTIC,
                                        (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_ALGEBRAICALLY_CLOSED,
                                        (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_ORDERED_RING,     (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_APPROX_COMMUTATIVE_RING,
                                        (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_IS_EXACT,            (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_IS_CANONICAL,        (gr_funcptr) gr_generic_ctx_predicate_false},
    {GR_METHOD_CTX_HAS_REAL_PREC,       (gr_funcptr) gr_generic_ctx_predicate_true},
    {GR_METHOD_CTX_SET_REAL_PREC,       (gr_funcptr) ffloat_ctx_set_real_prec},
    {GR_METHOD_CTX_GET_REAL_PREC,       (gr_funcptr) ffloat_ctx_get_real_prec},
    {GR_METHOD_INIT,            (gr_funcptr) ffloat_init},
    {GR_METHOD_CLEAR,           (gr_funcptr) ffloat_clear},
    {GR_METHOD_SWAP,            (gr_funcptr) ffloat_swap},
    {GR_METHOD_SET_SHALLOW,     (gr_funcptr) ffloat_set_shallow},
    {GR_METHOD_RANDTEST,        (gr_funcptr) ffloat_randtest},
    {GR_METHOD_WRITE,           (gr_funcptr) ffloat_write},
    {GR_METHOD_ZERO,            (gr_funcptr) ffloat_zero},
    {GR_METHOD_ONE,             (gr_funcptr) ffloat_one},
    {GR_METHOD_NEG_ONE,         (gr_funcptr) ffloat_neg_one},
    {GR_METHOD_IS_ZERO,         (gr_funcptr) ffloat_is_zero},
    {GR_METHOD_IS_ONE,          (gr_funcptr) ffloat_is_one},
    {GR_METHOD_IS_NEG_ONE,      (gr_funcptr) ffloat_is_neg_one},
    {GR_METHOD_EQUAL,           (gr_funcptr) ffloat_equal},
    {GR_METHOD_SET,             (gr_funcptr) ffloat_set},
    {GR_METHOD_SET_SI,          (gr_funcptr) ffloat_set_si},
    {GR_METHOD_SET_UI,          (gr_funcptr) ffloat_set_ui},
    {GR_METHOD_SET_FMPZ,        (gr_funcptr) ffloat_set_fmpz},
    {GR_METHOD_SET_D,           (gr_funcptr) ffloat_set_d},
    {GR_METHOD_GET_FMPZ,        (gr_funcptr) ffloat_get_fmpz},
    {GR_METHOD_GET_D,           (gr_funcptr) ffloat_get_d},
    {GR_METHOD_NEG,             (gr_funcptr) ffloat_neg},
    {GR_METHOD_ADD,             (gr_funcptr) ffloat_add},
    {GR_METHOD_SUB,             (gr_funcptr) ffloat_sub},
    {GR_METHOD_MUL,             (gr_funcptr) ffloat_mul},
    {GR_METHOD_MUL_TWO,         (gr_funcptr) ffloat_mul_two},
    {GR_METHOD_SQR,             (gr_funcptr) ffloat_sqr},
    {GR_METHOD_MUL_2EXP_SI,     (gr_funcptr) ffloat_mul_2exp_si},
    {GR_METHOD_DIV,             (gr_funcptr) ffloat_div},
    {GR_METHOD_INV,             (gr_funcptr) ffloat_inv},
    {GR_METHOD_SQRT,            (gr_funcptr) ffloat_sqrt},
    {GR_METHOD_ABS,             (gr_funcptr) ffloat_abs},
    {GR_METHOD_CONJ,            (gr_funcptr) ffloat_set},
    {GR_METHOD_RE,              (gr_funcptr) ffloat_set},
    {GR_METHOD_CMP,             (gr_funcptr) ffloat_cmp},
    {GR_METHOD_POS_INF,         (gr_funcptr) ffloat_pos_inf},
    {GR_METHOD_NEG_INF,         (gr_funcptr) ffloat_neg_inf},
    {GR_METHOD_UINF,            (gr_funcptr) gr_not_in_domain},
    {GR_METHOD_UNDEFINED,       (gr_funcptr) ffloat_nan},
    {GR_METHOD_UNKNOWN,         (gr_funcptr) ffloat_nan},
    {GR_METHOD_I,               (gr_funcptr) gr_not_in_domain},
    {0,                         (gr_funcptr) NULL},
};

void
gr_ctx_init_ffloat(gr_ctx_t ctx)
{
    ctx->which_ring = GR_CTX_FFLOAT;
    ctx->sizeof_elem = sizeof(float);
    ctx->size_limit = WORD_MAX;

    ctx->methods = _ffloat_methods;

    if (!_ffloat_methods_initialized)
    {
        gr_method_tab_init(_ffloat_methods, _ffloat_methods_input);
        _ffloat_methods_initialized = 1;
    }
}
