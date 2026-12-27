/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "longlong.h"
#include "ulong_extras.h"
#include "mpn_extras.h"
#include "fmpz.h"
#include "fmpz_vec.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

/* Catching flint_throw: while _run_expect_throw is set, a throw jumps back
 * to _run_jmp instead of aborting. */
static jmp_buf _run_jmp;
static int _run_expect_throw = 0;

static void
_run_throw(flint_err_t exc, const char * msg, va_list ap)
{
    if (_run_expect_throw)
        longjmp(_run_jmp, 1);

    flint_vprintf(msg, ap);
    flint_abort();
}

/* Returns 1 if slp_run throws in debug mode. */
static int
_run_throws(const slp_t p, void * const * args)
{
    uint64_t ret[2];
    int thrown;

    _run_expect_throw = 1;
    if (setjmp(_run_jmp) == 0)
    {
        (void) slp_run(ret, p, args, SLP_RUN_DEBUG);
        thrown = 0;
    }
    else
        thrown = 1;
    _run_expect_throw = 0;

    return thrown;
}

/* mpn_addmul_1 over the limb ring: (r, a, n, b) -> carry */
static void
_run_addmul_1(slp_t p, gr_ctx_t ctx)
{
    slp_arr r, a;
    slp_val n, b, zero, nc, i, cy, x, lo, hi, s1, c1, y, s2, c2, t1, t2, res;
    slp_loop l;
    ulong z = 0;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    r = slp_inplace(p, SLP_MAIN);
    a = slp_input(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, r, n);
    slp_arr_len(p, a, n);
    zero = slp_const_main(p, &z);
    nc = slp_const_carry(p, 0);

    l = slp_loop_begin(p, n, 1, 1, 1, &zero);
    i = slp_loop_index(l);
    cy = slp_loop_carried(l, 0);
    x = slp_load(p, a, i, 0);
    slp_mulfull(p, &lo, &hi, x, b);
    slp_adc(p, &s1, &c1, lo, cy, nc);
    y = slp_load(p, r, i, 0);
    slp_adc(p, &s2, &c2, s1, y, nc);
    slp_store(p, r, i, 0, s2);
    slp_adc(p, &t1, NULL, hi, zero, c1);
    slp_adc(p, &t2, NULL, t1, zero, c2);
    slp_loop_end(p, l, &t2, &res);
    slp_return(p, res);
}

/* (a, b) -> op(a, b) on Z64 */
static void
_run_z64_binop(slp_t p, gr_ctx_t ctx, slp_op_t op)
{
    slp_val a, b, r;

    slp_init(p, ctx);
    slp_fit_length(p, 2, 4, 0);
    a = slp_scalar(p, SLP_Z64);
    b = slp_scalar(p, SLP_Z64);

    switch (op)
    {
        case SLP_OP_ADD: r = slp_add(p, a, b); break;
        case SLP_OP_SUB: r = slp_sub(p, a, b); break;
        case SLP_OP_MUL: r = slp_mul(p, a, b); break;
        case SLP_OP_DIV: r = slp_div(p, a, b); break;
        case SLP_OP_REM: r = slp_rem(p, a, b); break;
        case SLP_OP_MUL_2EXP: r = slp_mul_2exp(p, a, b); break;
        case SLP_OP_DIV_2EXP: r = slp_div_2exp(p, a, b); break;
        case SLP_OP_AND: r = slp_and(p, a, b); break;
        case SLP_OP_XOR: r = slp_xor(p, a, b); break;
        case SLP_OP_MIN: r = slp_min(p, a, b); break;
        case SLP_OP_MAX: r = slp_max(p, a, b); break;
        case SLP_OP_LT: r = slp_lt(p, a, b); break;
        case SLP_OP_LE: r = slp_le(p, a, b); break;
        default: r = slp_eq(p, a, b);
    }

    slp_return(p, r);
}

static int64_t
_run_z64_expect(slp_op_t op, int64_t a, int64_t b)
{
    switch (op)
    {
        case SLP_OP_ADD: return a + b;
        case SLP_OP_SUB: return a - b;
        case SLP_OP_MUL: return a * b;
        case SLP_OP_DIV: return a / b;
        case SLP_OP_REM: return a % b;
        case SLP_OP_MUL_2EXP: return a * ((int64_t) 1 << b);
        case SLP_OP_DIV_2EXP:
        {
            /* floor(a / 2^b) */
            int64_t d = (int64_t) 1 << b, q = a / d;
            return (a % d < 0) ? q - 1 : q;
        }
        case SLP_OP_AND: return a & b;
        case SLP_OP_XOR: return a ^ b;
        case SLP_OP_MIN: return FLINT_MIN(a, b);
        case SLP_OP_MAX: return FLINT_MAX(a, b);
        case SLP_OP_LT: return a < b;
        case SLP_OP_LE: return a <= b;
        default: return a == b;
    }
}

/* Over fmpz, with x of length n and y of length n:
 *
 *      acc = 0
 *      for i in 0..n:
 *          v = x[i]
 *          w = (v < 0) ? -v : v      (an if with a result)
 *          y[i] = w
 *          acc = acc + w * w
 *      s[0] = acc
 */
static void
_run_abs_sumsq(slp_t p, gr_ctx_t ctx)
{
    slp_arr x, y, s;
    slp_val n, zero, zi, one, i, acc, v, c, w, nv, sq, nacc, res;
    slp_loop l;
    slp_cond h;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 32, 32, 16);

    x = slp_input(p, SLP_MAIN);
    y = slp_output(p, SLP_MAIN);
    s = slp_output(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    one = slp_const_z64(p, 1);
    zi = slp_const_z64(p, 0);
    slp_arr_len(p, x, n);
    slp_arr_len(p, y, n);
    slp_arr_len(p, s, one);

    fmpz_init(f);
    zero = slp_const_main(p, f);
    fmpz_clear(f);

    l = slp_loop_begin(p, n, 1, 1, 1, &zero);
    i = slp_loop_index(l);
    acc = slp_loop_carried(l, 0);
    v = slp_load(p, x, i, 0);
    c = slp_lt(p, v, zero);
    h = slp_if(p, c, 1);
    nv = slp_neg(p, v);
    slp_else(p, h, &nv);
    slp_fi(p, h, &v, &w);
    slp_store(p, y, i, 0, w);
    sq = slp_sqr(p, w);
    nacc = slp_add(p, acc, sq);
    slp_loop_end(p, l, &nacc, &res);
    slp_store(p, s, zi, 0, res);
}

/* Newton's method for floor(sqrt(n)), n >= 1, on Z64:
 *
 *      x = n
 *      do { y = (x + n / x) / 2;  c = y < x;  x = c ? y : x; } while (c)
 */
static void
_run_isqrt(slp_t p, gr_ctx_t ctx)
{
    slp_val n, one, x, q, t, y, c, z, res;
    slp_do d;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 16, 8);

    n = slp_scalar(p, SLP_Z64);
    one = slp_const_z64(p, 1);

    d = slp_do_begin(p, 1, &n);
    x = slp_do_carried(d, 0);
    q = slp_div(p, n, x);
    t = slp_add(p, x, q);
    y = slp_div_2exp(p, t, one);
    c = slp_lt(p, y, x);
    z = slp_sel(p, c, y, x);
    slp_do_end(p, d, c, &z, &res);
    slp_return(p, res);
}

/* Euclid's algorithm over fmpz: (g, a, b) with b > 0 -> g[0] = gcd(a, b).
 *
 *      do { r = a mod b;  (a, b) = (b, r); } while (r != 0)
 *
 * With move, b is carried over as a copy made in the body, so that the
 * carried values are swapped rather than copied. */
static void
_run_gcd(slp_t p, gr_ctx_t ctx, int move)
{
    slp_arr g;
    slp_val a, b, zero, init[2], next[2], res[2], c;
    slp_do d;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 16, 8);

    g = slp_output(p, SLP_MAIN);
    a = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, g, slp_const_z64(p, 1));
    fmpz_init(f);
    zero = slp_const_main(p, f);
    fmpz_clear(f);

    init[0] = a;
    init[1] = b;
    d = slp_do_begin(p, 2, init);
    next[1] = slp_rem(p, slp_do_carried(d, 0), slp_do_carried(d, 1));
    next[0] = move ? slp_move(p, slp_do_carried(d, 1)) : slp_do_carried(d, 1);
    c = slp_ne(p, next[1], zero);
    slp_do_end(p, d, c, next, res);
    slp_store(p, g, slp_const_z64(p, 0), 0, res[0]);
}

/* Carries v_0, ..., v_{m-1} (v_k = 10 k, fmpz if main, else Z64) and a
 * counter, rotating the v_k once per iteration, steps times.  Over fmpz the
 * results go to an output array of length m, else v_0 and v_{m-1} are
 * returned. */
static void
_run_rotate(slp_t p, gr_ctx_t ctx, slong m, slong steps, int is_main)
{
    slp_val init[9], next[9], res[9], one, lim, c;
    slp_arr out = 0;
    slp_do d;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 32, 64, 32);

    if (is_main)
    {
        out = slp_output(p, SLP_MAIN);
        slp_arr_len(p, out, slp_const_z64(p, m));
    }

    one = slp_const_z64(p, 1);
    lim = slp_const_z64(p, steps);

    for (k = 0; k < m; k++)
    {
        fmpz_t f;

        fmpz_init_set_ui(f, 10 * k);
        init[k] = is_main ? slp_const_main(p, f) : slp_const_z64(p, 10 * k);
        fmpz_clear(f);
    }
    init[m] = slp_const_z64(p, 0);

    d = slp_do_begin(p, m + 1, init);
    for (k = 0; k < m; k++)
        next[k] = slp_do_carried(d, (k + 1) % m);
    next[m] = slp_add(p, slp_do_carried(d, m), one);
    c = slp_lt(p, next[m], lim);
    slp_do_end(p, d, c, next, res);

    if (is_main)
    {
        for (k = 0; k < m; k++)
            slp_store(p, out, slp_const_z64(p, k), 0, res[k]);
    }
    else
        slp_return2(p, res[0], res[m - 1]);
}

/* Over fmpz, a for loop (is_do = 0) or a do loop running 3 times,
 * carrying (x, m, y) = (0, 1, 5) with next (x - 1, m + m, x); returns
 * (y, x).  The word y is set to the carried x, after x is updated in the
 * list but by a parallel copy, beside a MAIN value defined in the body. */
static void
_run_mixed(slp_t p, gr_ctx_t ctx, int is_do)
{
    slp_val init[3], next[3], res[3], car[3];
    slp_loop l;
    slp_do d;
    fmpz_t f;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    fmpz_init_set_ui(f, 1);
    init[0] = slp_const_z64(p, 0);
    init[1] = slp_const_main(p, f);
    init[2] = slp_const_z64(p, 5);
    fmpz_clear(f);

    if (is_do)
    {
        d = slp_do_begin(p, 3, init);
        for (k = 0; k < 3; k++)
            car[k] = slp_do_carried(d, k);
    }
    else
    {
        l = slp_loop_begin(p, slp_const_z64(p, 3), 1, 1, 3, init);
        for (k = 0; k < 3; k++)
            car[k] = slp_loop_carried(l, k);
    }

    next[0] = slp_sub(p, car[0], slp_const_z64(p, 1));
    next[1] = slp_add(p, car[1], car[1]);
    next[2] = car[0];

    if (is_do)
        slp_do_end(p, d, slp_lt(p, slp_const_z64(p, -3), next[0]), next, res);
    else
        slp_loop_end(p, l, next, res);

    slp_return2(p, res[2], res[0]);
}

/* Over fmpz:  (r, n) -> 0 if n < 0, otherwise r[i] += 1 and n */
static void
_run_early_return(slp_t p, gr_ctx_t ctx)
{
    slp_arr r;
    slp_val n, zero, one, c, v, w;
    slp_loop l;
    slp_cond h;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 16);

    r = slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, n);
    zero = slp_const_z64(p, 0);
    fmpz_init_set_ui(f, 1);
    one = slp_const_main(p, f);
    fmpz_clear(f);

    c = slp_lt(p, n, zero);
    h = slp_if(p, c, 0);
    slp_return(p, zero);
    slp_fi(p, h, NULL, NULL);

    l = slp_loop_begin(p, n, 1, 1, 0, NULL);
    v = slp_load(p, r, slp_loop_index(l), 0);
    w = slp_add(p, v, one);
    slp_store(p, r, slp_loop_index(l), 0, w);
    slp_loop_end(p, l, NULL, NULL);
    slp_return(p, n);
}

/* Doubles: the program r = op(x, y, z) (as many operands as op takes, a
 * shift count k for the 2exp ops), and what IEEE 754 makes of it, written
 * independently of the interpreter.  Each reference result is a single C
 * operation, so contraction cannot fuse anything. */
static void
_run_float_prog(slp_t p, slp_op_t op)
{
    slp_val x, y, z, r;

    slp_fit_length(p, 4, 8, 0);
    x = slp_scalar(p, SLP_MAIN);
    y = slp_scalar(p, (op == SLP_OP_MUL_2EXP || op == SLP_OP_DIV_2EXP) ? SLP_Z64 : SLP_MAIN);
    z = slp_scalar(p, SLP_MAIN);
    switch (op)
    {
        case SLP_OP_ADD:      r = slp_add(p, x, y); break;
        case SLP_OP_SUB:      r = slp_sub(p, x, y); break;
        case SLP_OP_MUL:      r = slp_mul(p, x, y); break;
        case SLP_OP_DIV:      r = slp_div(p, x, y); break;
        case SLP_OP_MIN:      r = slp_min(p, x, y); break;
        case SLP_OP_MAX:      r = slp_max(p, x, y); break;
        case SLP_OP_EQ:       r = slp_eq(p, x, y); break;
        case SLP_OP_NE:       r = slp_ne(p, x, y); break;
        case SLP_OP_LT:       r = slp_lt(p, x, y); break;
        case SLP_OP_LE:       r = slp_le(p, x, y); break;
        case SLP_OP_NEG:      r = slp_neg(p, x); break;
        case SLP_OP_SQR:      r = slp_sqr(p, x); break;
        case SLP_OP_INV:      r = slp_inv(p, x); break;
        case SLP_OP_ABS:      r = slp_abs(p, x); break;
        case SLP_OP_SQRT:     r = slp_sqrt(p, x); break;
        case SLP_OP_FMA:      r = slp_fma(p, x, y, z); break;
        case SLP_OP_MUL_2EXP: r = slp_mul_2exp(p, x, y); break;
        default:              r = slp_div_2exp(p, x, y); break;
    }
    slp_return(p, r);
}

static uint64_t
_run_float_ref(slp_op_t op, uint64_t xb, uint64_t yb, uint64_t zb)
{
    double x, y, z, r;
    int64_t k = (int64_t) yb;

    memcpy(&x, &xb, sizeof(double));
    memcpy(&y, &yb, sizeof(double));
    memcpy(&z, &zb, sizeof(double));

    /* counts of 2200 or more under- or overflow every nonzero double */
    if (k > 2200)
        k = 2200;

    switch (op)
    {
        case SLP_OP_ADD: r = x + y; break;
        case SLP_OP_SUB: r = x - y; break;
        case SLP_OP_MUL: r = x * y; break;
        case SLP_OP_DIV: r = x / y; break;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            /* IEEE 754-2019 minimum and maximum */
            if (isnan(x) || isnan(y))
                r = NAN;
            else if (x == 0 && y == 0)
                r = ((signbit(x) != 0) == (op == SLP_OP_MIN)) ? x : y;
            else
                r = ((x < y) == (op == SLP_OP_MIN)) ? x : y;
            break;
        case SLP_OP_EQ:  return x == y;
        case SLP_OP_NE:  return !(x == y);
        case SLP_OP_LT:  return x < y;
        case SLP_OP_LE:  return x <= y;
        case SLP_OP_NEG: r = -x; break;
        case SLP_OP_SQR: r = x * x; break;
        case SLP_OP_INV: r = 1 / x; break;
        case SLP_OP_ABS: r = fabs(x); break;
        case SLP_OP_SQRT: r = sqrt(x); break;
        case SLP_OP_FMA: r = fma(x, y, z); break;
        case SLP_OP_MUL_2EXP: r = ldexp(x, (int) k); break;
        default:              r = ldexp(x, (int) -k); break;
    }

    memcpy(&xb, &r, sizeof(double));
    return xb;
}

/* As _run_float_ref, for floats (in the low 32 bits), by C float
 * arithmetic. */
static uint64_t
_run_float32_ref(slp_op_t op, uint64_t xb, uint64_t yb, uint64_t zb)
{
    float x, y, z, r;
    uint32_t u;
    int64_t k = (int64_t) yb;

    u = (uint32_t) xb; memcpy(&x, &u, sizeof(float));
    u = (uint32_t) yb; memcpy(&y, &u, sizeof(float));
    u = (uint32_t) zb; memcpy(&z, &u, sizeof(float));

    /* counts of 300 or more under- or overflow every nonzero float */
    if (k > 300)
        k = 300;

    switch (op)
    {
        case SLP_OP_ADD: r = x + y; break;
        case SLP_OP_SUB: r = x - y; break;
        case SLP_OP_MUL: r = x * y; break;
        case SLP_OP_DIV: r = x / y; break;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            if (isnan(x) || isnan(y))
                r = NAN;
            else if (x == 0 && y == 0)
                r = ((signbit(x) != 0) == (op == SLP_OP_MIN)) ? x : y;
            else
                r = ((x < y) == (op == SLP_OP_MIN)) ? x : y;
            break;
        case SLP_OP_EQ:  return x == y;
        case SLP_OP_NE:  return !(x == y);
        case SLP_OP_LT:  return x < y;
        case SLP_OP_LE:  return x <= y;
        case SLP_OP_NEG: r = -x; break;
        case SLP_OP_SQR: r = x * x; break;
        case SLP_OP_INV: r = 1 / x; break;
        case SLP_OP_ABS: r = fabsf(x); break;
        case SLP_OP_SQRT: r = sqrtf(x); break;
        case SLP_OP_FMA: r = fmaf(x, y, z); break;
        case SLP_OP_MUL_2EXP: r = ldexpf(x, (int) k); break;
        default:              r = ldexpf(x, (int) -k); break;
    }

    memcpy(&u, &r, sizeof(float));
    return u;
}

/* Limbs of width w (8, 16, 32, 64): the program r = op(x, y, z) (a Z64
 * count y for the shifts and rotations; a carry z for ADC and SBB),
 * returning its results, and their reference by fmpz and bit loops,
 * written independently of the interpreter; 0 if op fails (INV of an
 * even limb). */
static const slp_op_t _limb_ops[] = {
    SLP_OP_ADD, SLP_OP_SUB, SLP_OP_NEG, SLP_OP_MUL, SLP_OP_MULLO, SLP_OP_MULHI,
    SLP_OP_MULFULL, SLP_OP_FMA, SLP_OP_SQR, SLP_OP_MUL_2EXP, SLP_OP_DIV_2EXP,
    SLP_OP_ROTL, SLP_OP_ROTR, SLP_OP_NOT, SLP_OP_AND, SLP_OP_OR, SLP_OP_XOR,
    SLP_OP_MIN, SLP_OP_MAX, SLP_OP_CLZ, SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE,
    SLP_OP_ADC, SLP_OP_SBB, SLP_OP_DIV, SLP_OP_REM, SLP_OP_DIVREM, SLP_OP_INV,
    SLP_OP_SET_Z64, SLP_OP_GET_Z64, SLP_OP_CTZ, SLP_OP_POPCNT, SLP_OP_MADD52LO,
    SLP_OP_MADD52HI };

static int
_is_count(slp_op_t op)
{
    return op == SLP_OP_MUL_2EXP || op == SLP_OP_DIV_2EXP || op == SLP_OP_ROTL || op == SLP_OP_ROTR;
}

/* Whether the second operand y of the test of op is a Z64 (for SET_Z64,
 * its only one). */
static int
_y_z64(slp_op_t op)
{
    return _is_count(op) || op == SLP_OP_SET_Z64;
}

static void
_run_limb_prog(slp_t p, slp_op_t op)
{
    slp_val x, y, z, r, r2 = SLP_NONE;

    slp_fit_length(p, 4, 8, 0);
    x = slp_scalar(p, SLP_MAIN);
    y = slp_scalar(p, _y_z64(op) ? SLP_Z64 : SLP_MAIN);
    z = slp_scalar(p, (op == SLP_OP_ADC || op == SLP_OP_SBB) ? SLP_CARRY : SLP_MAIN);
    switch (op)
    {
        case SLP_OP_ADD:      r = slp_add(p, x, y); break;
        case SLP_OP_SUB:      r = slp_sub(p, x, y); break;
        case SLP_OP_NEG:      r = slp_neg(p, x); break;
        case SLP_OP_MUL:      r = slp_mul(p, x, y); break;
        case SLP_OP_MULLO:    r = slp_mullo(p, x, y); break;
        case SLP_OP_MULHI:    r = slp_mulhi(p, x, y); break;
        case SLP_OP_MULFULL:  slp_mulfull(p, &r, &r2, x, y); break;
        case SLP_OP_MADD52LO: r = _slp_madd52lo(p, x, y, z); break;
        case SLP_OP_MADD52HI: r = _slp_madd52hi(p, x, y, z); break;
        case SLP_OP_FMA:      r = slp_fma(p, x, y, z); break;
        case SLP_OP_SQR:      r = slp_sqr(p, x); break;
        case SLP_OP_MUL_2EXP: r = slp_mul_2exp(p, x, y); break;
        case SLP_OP_DIV_2EXP: r = slp_div_2exp(p, x, y); break;
        case SLP_OP_ROTL:     r = slp_rotl(p, x, y); break;
        case SLP_OP_ROTR:     r = slp_rotr(p, x, y); break;
        case SLP_OP_NOT:      r = slp_not(p, x); break;
        case SLP_OP_AND:      r = slp_and(p, x, y); break;
        case SLP_OP_OR:       r = slp_or(p, x, y); break;
        case SLP_OP_XOR:      r = slp_xor(p, x, y); break;
        case SLP_OP_MIN:      r = slp_min(p, x, y); break;
        case SLP_OP_MAX:      r = slp_max(p, x, y); break;
        case SLP_OP_CLZ:      r = slp_clz(p, x); break;
        case SLP_OP_CTZ:      r = slp_ctz(p, x); break;
        case SLP_OP_POPCNT:   r = slp_popcnt(p, x); break;
        case SLP_OP_EQ:       r = slp_eq(p, x, y); break;
        case SLP_OP_NE:       r = slp_ne(p, x, y); break;
        case SLP_OP_LT:       r = slp_lt(p, x, y); break;
        case SLP_OP_LE:       r = slp_le(p, x, y); break;
        case SLP_OP_ADC:      slp_adc(p, &r, &r2, x, y, z); break;
        case SLP_OP_SBB:      slp_sbb(p, &r, &r2, x, y, z); break;
        case SLP_OP_DIV:      r = slp_div(p, x, y); break;
        case SLP_OP_REM:      r = slp_rem(p, x, y); break;
        case SLP_OP_DIVREM:   slp_divrem(p, &r, &r2, x, y); break;
        case SLP_OP_SET_Z64:  r = slp_set_z64(p, y); break;
        case SLP_OP_GET_Z64:  r = slp_get_z64(p, x); break;
        default:              r = slp_inv(p, x); break;
    }
    if (r2 != SLP_NONE)
        slp_return2(p, r, r2);
    else
        slp_return(p, r);
}

static int
_run_limb_ref(uint64_t * r, slp_op_t op, ulong x, ulong y, ulong z, int w)
{
    fmpz_t a, b, c, t, m;
    ulong mask = (w == FLINT_BITS) ? UWORD_MAX : (UWORD(1) << w) - 1;
    int64_t k = (int64_t) y;
    int i, ok = 1;

    fmpz_init_set_ui(a, x);
    fmpz_init_set_ui(b, y);
    fmpz_init_set_ui(c, z);
    fmpz_init(t);
    fmpz_init(m);
    fmpz_one_2exp(m, w);
    r[1] = 0;

#define LOW(f) (fmpz_fdiv_r_2exp(t, f, w), fmpz_get_ui(t))
    switch (op)
    {
        case SLP_OP_ADD: fmpz_add(t, a, b); r[0] = LOW(t); break;
        case SLP_OP_SUB: fmpz_sub(t, a, b); r[0] = LOW(t); break;
        case SLP_OP_NEG: fmpz_neg(t, a); r[0] = LOW(t); break;
        case SLP_OP_MUL:
        case SLP_OP_MULLO: fmpz_mul(t, a, b); r[0] = LOW(t); break;
        case SLP_OP_SQR: fmpz_mul(t, a, a); r[0] = LOW(t); break;
        case SLP_OP_FMA: fmpz_mul(t, a, b); fmpz_add(t, t, c); r[0] = LOW(t); break;
        case SLP_OP_MADD52LO:
        case SLP_OP_MADD52HI:
            fmpz_fdiv_r_2exp(a, a, 52);
            fmpz_fdiv_r_2exp(b, b, 52);
            fmpz_mul(t, a, b);
            if (op == SLP_OP_MADD52LO) fmpz_fdiv_r_2exp(t, t, 52);
            else fmpz_fdiv_q_2exp(t, t, 52);
            fmpz_add(t, t, c);
            r[0] = LOW(t);
            break;
        case SLP_OP_MULHI: fmpz_mul(t, a, b); fmpz_fdiv_q_2exp(t, t, w); r[0] = fmpz_get_ui(t); break;
        case SLP_OP_MULFULL:
            fmpz_mul(t, a, b);
            r[0] = LOW(t);
            fmpz_mul(t, a, b);
            fmpz_fdiv_q_2exp(t, t, w);
            r[1] = fmpz_get_ui(t);
            break;
        case SLP_OP_MUL_2EXP:
            fmpz_mul_2exp(t, a, FLINT_MIN(k, 200));
            r[0] = LOW(t);
            break;
        case SLP_OP_DIV_2EXP:
            fmpz_fdiv_q_2exp(t, a, FLINT_MIN(k, 200));
            r[0] = fmpz_get_ui(t);
            break;
        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            /* bit i goes to bit i + k (left) or i - k, mod w */
            r[0] = 0;
            for (i = 0; i < w; i++)
            {
                int64_t j = (op == SLP_OP_ROTL) ? i + (k % w) : i - (k % w);

                j = ((j % w) + w) % w;
                r[0] |= ((x >> i) & 1) << j;
            }
            break;
        case SLP_OP_NOT: r[0] = ~x & mask; break;
        case SLP_OP_AND: r[0] = x & y; break;
        case SLP_OP_OR: r[0] = x | y; break;
        case SLP_OP_XOR: r[0] = x ^ y; break;
        case SLP_OP_MIN: r[0] = (fmpz_cmp(a, b) <= 0) ? x : y; break;
        case SLP_OP_MAX: r[0] = (fmpz_cmp(a, b) >= 0) ? x : y; break;
        case SLP_OP_CLZ:
            for (i = w - 1; i >= 0 && !((x >> i) & 1); i--)
                ;
            r[0] = (ulong) (w - 1 - i);
            break;
        case SLP_OP_CTZ:
            for (i = 0; i < w && !((x >> i) & 1); i++)
                ;
            r[0] = (ulong) i;
            break;
        case SLP_OP_POPCNT:
            for (r[0] = 0, i = 0; i < w; i++)
                r[0] += (x >> i) & 1;
            break;
        case SLP_OP_EQ: r[0] = fmpz_equal(a, b); break;
        case SLP_OP_NE: r[0] = !fmpz_equal(a, b); break;
        case SLP_OP_LT: r[0] = (fmpz_cmp(a, b) < 0); break;
        case SLP_OP_LE: r[0] = (fmpz_cmp(a, b) <= 0); break;
        case SLP_OP_ADC:
            fmpz_add(t, a, b);
            fmpz_add(t, t, c);
            r[1] = (fmpz_cmp(t, m) >= 0);
            r[0] = LOW(t);
            break;
        case SLP_OP_SBB:
            fmpz_sub(t, a, b);
            fmpz_sub(t, t, c);
            r[1] = (fmpz_sgn(t) < 0);
            r[0] = LOW(t);
            break;
        case SLP_OP_DIV: fmpz_fdiv_q(t, a, b); r[0] = fmpz_get_ui(t); break;
        case SLP_OP_REM: fmpz_fdiv_r(t, a, b); r[0] = fmpz_get_ui(t); break;
        case SLP_OP_DIVREM:
            fmpz_fdiv_q(t, a, b);
            r[0] = fmpz_get_ui(t);
            fmpz_fdiv_r(t, a, b);
            r[1] = fmpz_get_ui(t);
            break;
        /* y mod 2^w; x as a Z64, of 64 bits in two's complement */
        case SLP_OP_SET_Z64: fmpz_set_si(t, (slong) y); r[0] = LOW(t); break;
        case SLP_OP_GET_Z64:
            fmpz_set(t, a);
            if (fmpz_bits(t) == 64)
                fmpz_sub(t, t, m);
            r[0] = (ulong) fmpz_get_si(t);
            break;
        default:
            ok = fmpz_invmod(t, a, m);
            r[0] = ok ? fmpz_get_ui(t) : 0;
            break;
    }
#undef LOW

    fmpz_clear(a);
    fmpz_clear(b);
    fmpz_clear(c);
    fmpz_clear(t);
    fmpz_clear(m);
    return ok;
}

/* a limb of width w, mostly near the edges */
static ulong
_run_limb_rand(flint_rand_t state, int w)
{
    ulong mask = (w == FLINT_BITS) ? UWORD_MAX : (UWORD(1) << w) - 1, h = UWORD(1) << (w - 1);

    switch (n_randint(state, 6))
    {
        case 0: return n_randint(state, 4);
        case 1: return mask - n_randint(state, 4);
        case 2: return (h + n_randint(state, 4) - 2) & mask;
        default: return n_randtest(state) & mask;
    }
}

/* FROM_WORD and TO_WORD, at both ends of what they are defined on, and outside. */
static int
_run_words(void)
{
    static const struct { uint64_t word, dbl; } t[] = {
        { 0, 0 }, { 1, UINT64_C(0x3ff0000000000000) }, { 3, UINT64_C(0x4008000000000000) },
        { UINT64_C(0x8000000000000), UINT64_C(0x4320000000000000) },
        { UINT64_C(0xfffffffffffff), UINT64_C(0x432ffffffffffffe) } };
    /* 2^52, 1/2, -1 and NaN are not there; nor the bits of 1 and of 2^-1022 */
    static const uint64_t no[2][4] = { { UINT64_C(0x4330000000000000), UINT64_C(0x3fe0000000000000),
        UINT64_C(0xbff0000000000000), UINT64_C(0x7ff8000000000000) },
        { UINT64_C(0x3ff0000000000000), UINT64_C(0x10000000000000), UINT64_C(0x8000000000000001),
            UINT64_C(0x8000000000000000) } };
    gr_ctx_t ctx;
    uint64_t r[2], x, minus = UINT64_C(1) << 63;
    void * args[1] = { &x };
    int from, ok = 1;
    size_t k;

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    for (from = 0; from < 2; from++)
    {
        slp_t p;
        slp_val v;

        slp_init(p, ctx);
        slp_fit_length(p, 4, 4, 0);
        v = slp_scalar(p, SLP_MAIN);
        slp_return(p, from ? _slp_from_word(p, v) : _slp_to_word(p, v));
        for (k = 0; k < sizeof(t) / sizeof(t[0]); k++)
        {
            x = from ? t[k].word : t[k].dbl;
            ok &= (slp_run(r, p, args, SLP_RUN_DEBUG) == GR_SUCCESS && r[0] == (from ? t[k].dbl : t[k].word));
        }
        if (!from)
        {
            x = minus;
            ok &= (slp_run(r, p, args, SLP_RUN_DEBUG) == GR_SUCCESS && r[0] == 0);
        }
        for (k = 0; k < 4; k++)
        {
            x = no[from][k];
            ok &= _run_throws(p, args);
        }
        slp_clear(p);
    }
    gr_ctx_clear(ctx);
    return ok;
}

TEST_FUNCTION_START(slp_run, state)
{
    gr_ctx_t limb, zz;
    slp_t p;
    slong iter;

    flint_set_throw(_run_throw);
    if (!_run_words())
        TEST_FUNCTION_FAIL("from_word or to_word\n");

    gr_ctx_init_limb(limb);
    gr_ctx_init_fmpz(zz);

    /* mpn_addmul_1 */
    _run_addmul_1(p, limb);
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        ulong r[20], r2[20], a[20], b, cy;
        int64_t n = 1 + n_randint(state, 20);
        uint64_t ret[2];
        void * args[4];
        slong k;

        for (k = 0; k < n; k++)
        {
            r[k] = r2[k] = n_randtest(state);
            a[k] = n_randtest(state);
        }
        b = n_randtest(state);

        args[0] = r;
        args[1] = a;
        args[2] = &n;
        args[3] = &b;

        if (slp_run(ret, p, args, (iter % 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS)
            TEST_FUNCTION_FAIL("addmul_1: status\n");

        cy = mpn_addmul_1(r2, a, n, b);
        if (ret[0] != cy || mpn_cmp(r, r2, n) != 0)
            TEST_FUNCTION_FAIL("addmul_1: n = %wd\n", (slong) n);
    }

    /* reading past the end */
    {
        ulong r[4] = { 0 }, a[4] = { 0 }, b = 1;
        int64_t n = 4;
        void * args[4] = { r, a, &n, &b };

        p->ins[1].in[2] = 1;                /* load a[i + 1] */
        if (!_run_throws(p, args))
            TEST_FUNCTION_FAIL("addmul_1: index out of range not caught\n");
        p->ins[1].in[2] = 0;

        n = 0;                              /* below min */
        if (!_run_throws(p, args))
            TEST_FUNCTION_FAIL("addmul_1: trip count below min not caught\n");

        n = 4;
        p->ins[0].in[2] = (uint32_t) -1;    /* invalid program: min < 0 */
        if (!_run_throws(p, args))
            TEST_FUNCTION_FAIL("addmul_1: invalid program not caught\n");
    }
    slp_clear(p);

    /* Z64 semantics follow C, except DIV_2EXP, which floors */
    {
        slp_op_t ops[] = { SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_REM,
                           SLP_OP_MUL_2EXP, SLP_OP_DIV_2EXP, SLP_OP_AND, SLP_OP_XOR,
                           SLP_OP_MIN, SLP_OP_MAX, SLP_OP_LT, SLP_OP_LE, SLP_OP_EQ };
        slong k;

        for (k = 0; k < (slong) (sizeof(ops) / sizeof(ops[0])); k++)
        {
            _run_z64_binop(p, zz, ops[k]);

            for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
            {
                int64_t a = (int64_t) n_randint(state, 2001) - 1000;
                int64_t b = (int64_t) n_randint(state, 2001) - 1000;
                uint64_t ret[2];
                void * args[2] = { &a, &b };

                if (ops[k] == SLP_OP_MUL_2EXP || ops[k] == SLP_OP_DIV_2EXP)
                    b = n_randint(state, 40);
                if ((ops[k] == SLP_OP_DIV || ops[k] == SLP_OP_REM) && b == 0)
                    b = 7;

                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || (int64_t) ret[0] != _run_z64_expect(ops[k], a, b))
                    TEST_FUNCTION_FAIL("z64 %s(%wd, %wd) = %wd\n", slp_op_info[ops[k]].name,
                                       (slong) a, (slong) b, (slong) (int64_t) ret[0]);
            }

            if (ops[k] == SLP_OP_DIV)
            {
                int64_t a = 5, b = 0;
                void * args[2] = { &a, &b };

                if (!_run_throws(p, args))
                    TEST_FUNCTION_FAIL("z64 division by zero not caught\n");
            }

            if (ops[k] == SLP_OP_ADD)
            {
                int64_t a = INT64_MAX, b = 1;
                void * args[2] = { &a, &b };

                if (!_run_throws(p, args))
                    TEST_FUNCTION_FAIL("z64 overflow not caught\n");
            }

            slp_clear(p);
        }
    }

    /* swapping carried values */
    {
        slp_val n, a, b, init[2], next[2], res[2];
        slp_loop l;

        slp_init(p, zz);
        slp_fit_length(p, 4, 16, 8);
        n = slp_scalar(p, SLP_Z64);
        a = slp_const_z64(p, 3);
        b = slp_const_z64(p, 5);
        init[0] = a;
        init[1] = b;
        l = slp_loop_begin(p, n, 1, 1, 2, init);
        next[0] = slp_loop_carried(l, 1);
        next[1] = slp_loop_carried(l, 0);
        slp_loop_end(p, l, next, res);
        slp_return2(p, res[0], res[1]);

        for (iter = 1; iter < 6; iter++)
        {
            int64_t m = iter;
            uint64_t ret[2];
            void * args[1] = { &m };

            if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || ret[0] != ((iter % 2) ? 5 : 3) || ret[1] != ((iter % 2) ? 3 : 5))
                TEST_FUNCTION_FAIL("swap, n = %wd\n", iter);
        }

        slp_clear(p);
    }

    /* fmpz: carried values that are not defined in the loop body, or occur
       twice, must be copied and not swapped.  With (a, b) = (0, 1),
       fib gives (a, b) <- (b, a + b) and dup gives (a, b) <- (a + b, a + b). */
    {
        int dup;

        for (dup = 0; dup < 2; dup++)
        {
            slp_arr out;
            slp_val n, zi, two, init[2], next[2], res[2], t;
            slp_loop l;
            fmpz_t f;

            slp_init(p, zz);
            slp_fit_length(p, 8, 16, 8);
            out = slp_output(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            zi = slp_const_z64(p, 0);
            two = slp_const_z64(p, 2);
            slp_arr_len(p, out, two);
            fmpz_init(f);
            init[0] = slp_const_main(p, f);
            fmpz_one(f);
            init[1] = slp_const_main(p, f);
            fmpz_clear(f);

            l = slp_loop_begin(p, n, 1, 1, 2, init);
            t = slp_add(p, slp_loop_carried(l, 0), slp_loop_carried(l, 1));
            next[0] = dup ? t : slp_loop_carried(l, 1);
            next[1] = t;
            slp_loop_end(p, l, next, res);
            slp_store(p, out, zi, 0, res[0]);
            slp_store(p, out, zi, 1, res[1]);

            for (iter = 1; iter < 8; iter++)
            {
                int64_t m = iter;
                fmpz o[2], e[2];
                void * args[2] = { o, &m };
                slong j;

                fmpz_init(o + 0); fmpz_init(o + 1);
                fmpz_init(e + 0); fmpz_init_set_ui(e + 1, 1);
                for (j = 0; j < iter; j++)
                {
                    fmpz_add(e + 0, e + 0, e + 1);
                    if (dup)
                        fmpz_set(e + 1, e + 0);
                    else
                        fmpz_swap(e + 0, e + 1);
                }

                if (slp_run(NULL, p, args, (iter % 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS
                        || !fmpz_equal(o + 0, e + 0) || !fmpz_equal(o + 1, e + 1))
                    TEST_FUNCTION_FAIL("fmpz carried values, dup = %d, n = %wd\n", dup, iter);

                fmpz_clear(o + 0); fmpz_clear(o + 1);
                fmpz_clear(e + 0); fmpz_clear(e + 1);
            }

            slp_clear(p);
        }
    }

    /* fmpz: absolute values and sum of squares */
    _run_abs_sumsq(p, zz);
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        int64_t n = 1 + n_randint(state, 10);
        fmpz * x = _fmpz_vec_init(n);
        fmpz * y = _fmpz_vec_init(n);
        fmpz_t s, t, u;
        void * args[4];
        slong k;

        fmpz_init(s);
        fmpz_init(t);
        fmpz_init(u);
        _fmpz_vec_randtest(x, state, n, 100);

        args[0] = x;
        args[1] = y;
        args[2] = s;
        args[3] = &n;

        if (slp_run(NULL, p, args, (iter % 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS)
            TEST_FUNCTION_FAIL("abs_sumsq: status\n");

        for (k = 0; k < n; k++)
        {
            fmpz_abs(t, x + k);
            if (!fmpz_equal(t, y + k))
                TEST_FUNCTION_FAIL("abs_sumsq: y[%wd]\n", k);
            fmpz_addmul(u, t, t);
        }
        if (!fmpz_equal(u, s))
            TEST_FUNCTION_FAIL("abs_sumsq: sum\n");

        _fmpz_vec_clear(x, n);
        _fmpz_vec_clear(y, n);
        fmpz_clear(s);
        fmpz_clear(t);
        fmpz_clear(u);
    }
    slp_clear(p);

    /* early return */
    _run_early_return(p, zz);
    {
        fmpz r[3];
        int64_t n;
        uint64_t ret[2];
        void * args[2] = { r, &n };
        slong k;

        for (k = 0; k < 3; k++)
            fmpz_init_set_ui(r + k, 10 * k);

        n = -3;
        if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != 0
                || !fmpz_equal_ui(r + 2, 20))
            TEST_FUNCTION_FAIL("early return taken\n");

        n = 3;
        if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != 3
                || !fmpz_equal_ui(r + 0, 1) || !fmpz_equal_ui(r + 2, 21))
            TEST_FUNCTION_FAIL("early return not taken\n");

        for (k = 0; k < 3; k++)
            fmpz_clear(r + k);
    }
    slp_clear(p);

    /* udivrem_2by1 */
    {
        slp_val hi, lo, d, dinv, q, r;

        slp_init(p, limb);
        slp_fit_length(p, 2, 8, 0);
        hi = slp_scalar(p, SLP_MAIN);
        lo = slp_scalar(p, SLP_MAIN);
        d = slp_scalar(p, SLP_MAIN);
        dinv = slp_scalar(p, SLP_MAIN);
        slp_udivrem_2by1(p, &q, &r, hi, lo, d, dinv);
        slp_return2(p, q, r);

        for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
        {
            ulong vd = n_randtest(state) | (UWORD(1) << (FLINT_BITS - 1));
            ulong vhi = n_randtest(state) % vd, vlo = n_randtest(state);
            ulong vdinv = n_preinvert_limb(vd), eq, er;
            uint64_t ret[2];
            void * args[4] = { &vhi, &vlo, &vd, &vdinv };

            udiv_qrnnd(eq, er, vhi, vlo, vd);
            if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || ret[0] != eq || ret[1] != er)
                TEST_FUNCTION_FAIL("udivrem_2by1\n");
        }

        {
            ulong vd = 3, vhi = 0, vlo = 7, vdinv = 0;
            void * args[4] = { &vhi, &vlo, &vd, &vdinv };

            if (!_run_throws(p, args))
                TEST_FUNCTION_FAIL("udivrem_2by1: unnormalised divisor not caught\n");
        }

        slp_clear(p);
    }

    /* do loops: Newton's method on words */
    _run_isqrt(p, zz);
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        int64_t n = 1 + n_randint(state, (n_randint(state, 2) ? 100 : (UWORD(1) << 62)));
        uint64_t ret[2];
        void * args[1] = { &n };

        if (slp_run(ret, p, args, (iter % 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS
                || ret[0] != n_sqrt(n))
            TEST_FUNCTION_FAIL("isqrt(%wd) = %wu\n", (slong) n, (ulong) ret[0]);
    }
    slp_clear(p);

    /* do loops: Euclid over fmpz, with carried values copied or swapped */
    {
        int move;

        for (move = 0; move < 2; move++)
        {
            fmpz_t g, a, b, e;

            fmpz_init(g);
            fmpz_init(a);
            fmpz_init(b);
            fmpz_init(e);
            _run_gcd(p, zz, move);

            for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
            {
                void * args[3] = { g, a, b };

                fmpz_randtest_unsigned(a, state, 200);
                fmpz_randtest_not_zero(b, state, 200);
                fmpz_abs(b, b);
                if (n_randint(state, 2))
                    fmpz_mul(a, a, b);

                fmpz_gcd(e, a, b);
                if (slp_run(NULL, p, args, (iter % 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS
                        || !fmpz_equal(g, e))
                    TEST_FUNCTION_FAIL("gcd, move = %d\n", move);
            }

            slp_clear(p);
            fmpz_clear(g);
            fmpz_clear(a);
            fmpz_clear(b);
            fmpz_clear(e);
        }
    }

    /* do loops: the condition is read before the carried values change.
       With c the carried flag, the body runs once more after the flag
       becomes false: i = 4, not 3. */
    {
        slp_val init[2], next[2], res[2], three;
        uint64_t ret[2];
        slp_do d;

        slp_init(p, zz);
        slp_fit_length(p, 16, 16, 8);
        init[0] = slp_const_z64(p, 0);
        init[1] = slp_const_carry(p, 1);
        three = slp_const_z64(p, 3);
        d = slp_do_begin(p, 2, init);
        next[0] = slp_add(p, slp_do_carried(d, 0), slp_const_z64(p, 1));
        next[1] = slp_lt(p, next[0], three);
        slp_do_end(p, d, slp_do_carried(d, 1), next, res);
        slp_return2(p, res[0], res[1]);

        if (slp_run(ret, p, NULL, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != 4 || ret[1] != 0)
            TEST_FUNCTION_FAIL("do: carried condition, got %wu, %wu\n",
                    (ulong) ret[0], (ulong) ret[1]);
        slp_clear(p);
    }

    /* do loops over fmpz, with the carried flag as condition: i, f and k
       carried, next (i + 1, i + 1 < 3, y).  With y from outside the loop,
       the carried values are copied; with a copy of y made in the body,
       they are swapped. */
    {
        int move;

        for (move = 0; move < 2; move++)
        {
            slp_val init[3], next[3], res[3], one, three, y;
            slp_arr out;
            slp_do d;
            fmpz_t f;
            fmpz r[2];
            void * args[1] = { r };

            slp_init(p, zz);
            slp_fit_length(p, 16, 16, 8);
            out = slp_output(p, SLP_MAIN);
            slp_arr_len(p, out, slp_const_z64(p, 2));

            fmpz_init(f);
            init[0] = slp_const_main(p, f);
            init[2] = slp_const_main(p, f);
            fmpz_set_ui(f, 1);
            one = slp_const_main(p, f);
            fmpz_set_ui(f, 3);
            three = slp_const_main(p, f);
            fmpz_set_ui(f, 7);
            y = slp_const_main(p, f);
            fmpz_clear(f);
            init[1] = slp_const_carry(p, 1);

            d = slp_do_begin(p, 3, init);
            next[0] = slp_add(p, slp_do_carried(d, 0), one);
            next[1] = slp_lt(p, next[0], three);
            next[2] = move ? slp_move(p, y) : y;
            slp_do_end(p, d, slp_do_carried(d, 1), next, res);
            slp_store(p, out, slp_const_z64(p, 0), 0, res[0]);
            slp_store(p, out, slp_const_z64(p, 1), 0, res[2]);

            fmpz_init(r + 0);
            fmpz_init(r + 1);
            if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || !fmpz_equal_ui(r + 0, 4) || !fmpz_equal_ui(r + 1, 7))
                TEST_FUNCTION_FAIL("do over fmpz: carried condition, move = %d\n", move);
            fmpz_clear(r + 0);
            fmpz_clear(r + 1);
            slp_clear(p);
        }
    }

    /* a word set to a carried value beside a MAIN value from the body */
    for (iter = 0; iter < 2; iter++)
    {
        uint64_t ret[2];

        _run_mixed(p, zz, iter);
        if (slp_run(ret, p, NULL, SLP_RUN_DEBUG) != GR_SUCCESS
                || (int64_t) ret[0] != -2 || (int64_t) ret[1] != -3)
            TEST_FUNCTION_FAIL("%s loop, mixed carried values: got %wd, %wd\n",
                    iter ? "do" : "for", (slong) ret[0], (slong) ret[1]);
        slp_clear(p);
    }

    /* do loops: rotating up to 8 carried values (operand slots in ext),
       words and fmpz */
    for (iter = 0; iter < 100 * flint_test_multiplier(); iter++)
    {
        int is_main = n_randint(state, 2);
        slong m = 1 + n_randint(state, 8), steps = 1 + n_randint(state, 20), k;
        fmpz vals[8];
        uint64_t ret[2];
        void * args[1] = { vals };

        _run_rotate(p, zz, m, steps, is_main);

        if (is_main)
        {
            for (k = 0; k < m; k++)
                fmpz_init(vals + k);

            if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("do: rotating fmpz, status\n");
            for (k = 0; k < m; k++)
                if (!fmpz_equal_ui(vals + k, 10 * ((k + steps) % m)))
                    TEST_FUNCTION_FAIL("do: rotating %wd fmpz %wd times\n", m, steps);

            for (k = 0; k < m; k++)
                fmpz_clear(vals + k);
        }
        else if (slp_run(ret, p, NULL, SLP_RUN_DEBUG) != GR_SUCCESS
                || ret[0] != (uint64_t) (10 * (steps % m))
                || ret[1] != (uint64_t) (10 * ((m - 1 + steps) % m)))
        {
            TEST_FUNCTION_FAIL("do: rotating %wd words %wd times\n", m, steps);
        }

        slp_clear(p);
    }

    /* loops said to have independent iterations, in debug mode:
           for j in 0..2: for i in 0..5: x = a[i + d], b[i e + j f] = x
       with b = a if same, or x = b[i e + j f] read (and written, if read is
       1), or x = b[4] if read is 3 */
    {
        /* what is marked: 1 the inner loop, 2 the outer one */
        static const struct { int same, d, e, f, read, mark, ok; } T[] = {
            { 0, 0, 1, 0, 0, 1, 1 },   /* b[i] = a[i] */
            { 1, 0, 1, 0, 0, 1, 1 },   /* a[i] = a[i] */
            { 1, 1, 1, 0, 0, 1, 0 },   /* a[i] = a[i + 1], read, then written */
            { 1, 5, 1, 0, 0, 1, 1 },   /* a[i] = a[i + 5] */
            { 1, 4, 1, 0, 0, 1, 0 },   /* a[i] = a[i + 4], only a[4] of both */
            { 0, 0, 0, 0, 0, 1, 0 },   /* b[0] = a[i], written by all */
            { 0, 0, 0, 0, 0, 0, 1 },   /* ... not marked */
            { 0, 0, 0, 0, 2, 1, 1 },   /* b[0] read by all */
            { 0, 0, 1, 0, 0, 2, 0 },   /* b[i] written again by the next j */
            { 0, 0, 1, 0, 0, 3, 0 },
            { 0, 0, 1, 0, 2, 3, 1 },   /* b[i] read by all j */
            { 0, 0, 1, 0, 1, 1, 1 },   /* b[i] read and written by one i */
                    { 0, 0, 1, 0, 3, 1, 0 },   /* b[4] read by all i, then written by i = 4 */
            { 0, 0, 1, 1, 0, 1, 1 },   /* b[i + j], by another i in the next j */
            { 0, 0, 1, 1, 0, 2, 0 },
        };
        gr_ctx_t ctx;
        slong t;

        gr_ctx_init_fmpz(ctx);
        for (t = 0; t < (slong) (sizeof(T) / sizeof(T[0])); t++)
        {
            slp_t p;
            slp_arr a, b;
            slp_val n, m, x, i, len;
            slp_loop lj, li;
            int64_t av[10] = { 0 }, bv[10] = { 0 };
            void * args[2];

            args[0] = av;
            args[1] = bv;
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_Z64);
            b = slp_inplace(p, SLP_Z64);
            len = slp_const_z64(p, 10);
            slp_arr_len(p, a, len);
            slp_arr_len(p, b, len);
            n = slp_const_z64(p, 5);
            m = slp_const_z64(p, 2);
            i = slp_const_z64(p, T[t].e);
            slp_fit_length(p, 20, 20, 10);

            lj = slp_loop_begin(p, m, 1, 1, 0, NULL);
            if (T[t].mark & 2)
                slp_loop_independent(p, lj);
            li = slp_loop_begin(p, n, 1, 1, 0, NULL);
            if (T[t].mark & 1)
                slp_loop_independent(p, li);
            x = slp_load(p, a, slp_loop_index(li), T[t].d);
            i = slp_mul(p, slp_loop_index(li), i);
            if (T[t].f)
                i = slp_add(p, i, slp_loop_index(lj));
            if (T[t].read == 3)
                x = slp_load(p, b, n, -1);
            else if (T[t].read)
                x = slp_load(p, b, i, 0);
            if (T[t].read != 2)
                slp_store(p, T[t].same ? a : b, i, 0, x);
            slp_loop_end(p, li, NULL, NULL);
            slp_loop_end(p, lj, NULL, NULL);

            if (_run_throws(p, args) != !T[t].ok)
                TEST_FUNCTION_FAIL("independent iterations, case %wd\n", t);
            /* (not checked otherwise) */
            if (slp_run(NULL, p, args, 0) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("independent iterations, case %wd: status\n", t);
            slp_clear(p);
        }
        gr_ctx_clear(ctx);
    }

    /* what is undefined in some lane throws: an element outside the array, of
       10, a sum that overflows, and an element of another iteration */
    {
        /* load 4 lanes at i, add c in lane 3, and store at i + d, for i in
           0, s, 2s; in a loop marked independent */
        static const struct { int i, s, d; } T[] = {
            { 0, 0, 6 },          /* the same elements written thrice */
            { 0, 1, 0 },
            { 0, 3, 0 },          /* overlapping in one */
            { -2, 4, 0 },         /* from -2 on */
            { 0, 4, 0 },          /* up to 11 */
            { 0, 4, -4 },         /* written below 0 */
        };
        gr_ctx_t ctx;
        slong t;
        int n;

        gr_ctx_init_fmpz(ctx);
        for (t = 0; t < (slong) (sizeof(T) / sizeof(T[0])) + 4; t++)
        for (n = 1; n <= 3; n++)
        {
            slp_t p;
            slp_arr a;
            slp_val i, v, len;
            slp_loop l;
            int64_t av[14] = { 0 };
            void * args[1];
            int s, i0, d, ok, k = t - (slong) (sizeof(T) / sizeof(T[0]));
            int64_t c = 0;

            if (k < 0)
            {
                i0 = T[t].i; s = T[t].s; d = T[t].d;
                ok = (t <= 2) ? n == 1 : (t == 4) && n <= 2;
            }
            else
            {
                /* the last lane in the last element, or one past it; and an
                   overflow in the last lane, or none */
                i0 = (k == 1) ? 7 : 6; s = 0; d = 0; c = (k == 3) ? INT64_MAX : 1;
                ok = (k == 0 || k == 2) && n == 1;
            }

            args[0] = av;
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_Z64);
            len = slp_const_z64(p, 10);
            slp_arr_len(p, a, len);
            slp_fit_length(p, 20, 20, 10);
            for (i = 0; i < 14; i++)
                av[i] = 1;
            i = slp_const_z64(p, n);
            v = slp_const_z64(p, s);
            len = slp_const_z64(p, c);
            l = slp_loop_begin(p, i, 1, 1, 0, NULL);
            slp_loop_independent(p, l);
            i = slp_mul(p, slp_loop_index(l), v);
            v = slp_load_lanes(p, a, i, i0, 4);
            v = slp_add(p, v, slp_insert(p, slp_sub(p, v, v), 3, len));
            slp_store(p, a, i, i0 + d, v);
            slp_loop_end(p, l, NULL, NULL);

            if (_run_throws(p, args) != !ok)
                TEST_FUNCTION_FAIL("lanes, case %wd, %d iterations\n", t, n);
            slp_clear(p);
        }
        gr_ctx_clear(ctx);
    }

    /* a false assume throws in debug mode, and is ignored otherwise */
    {
        slp_val x, c;
        int64_t xv;
        uint64_t ret[2];
        void * args[1] = { &xv };

        slp_init(p, zz);
        slp_fit_length(p, 4, 4, 0);
        x = slp_scalar(p, SLP_Z64);
        c = slp_lt(p, x, slp_const_z64(p, 10));
        slp_assume(p, c);
        slp_return(p, x);

        for (xv = 8; xv <= 11; xv++)
        {
            if (_run_throws(p, args) != (xv >= 10))
                TEST_FUNCTION_FAIL("assume: x = %wd\n", (slong) xv);
            if (slp_run(ret, p, args, 0) != GR_SUCCESS || ret[0] != (uint64_t) xv)
                TEST_FUNCTION_FAIL("assume, without debug: x = %wd\n", (slong) xv);
        }

        slp_clear(p);
    }

    /* doubles follow IEEE 754, not the gr methods of dfloat */
    {
#define P0   UINT64_C(0)
#define N0   UINT64_C(0x8000000000000000)
#define ONE  UINT64_C(0x3ff0000000000000)
#define TWO  UINT64_C(0x4000000000000000)
#define INF  UINT64_C(0x7ff0000000000000)
#define NINF UINT64_C(0xfff0000000000000)
#define NAN_ UINT64_C(0x7ff8000000000000)
        static const struct { slp_op_t op; uint64_t x, y, r; } c[] = {
            { SLP_OP_MIN, P0, N0, N0 }, { SLP_OP_MIN, N0, P0, N0 },
            { SLP_OP_MAX, N0, P0, P0 }, { SLP_OP_MAX, P0, N0, P0 },
            { SLP_OP_MIN, NAN_, ONE, NAN_ }, { SLP_OP_MIN, ONE, NAN_, NAN_ },
            { SLP_OP_MAX, NAN_, ONE, NAN_ }, { SLP_OP_MAX, ONE, NAN_, NAN_ },
            { SLP_OP_MIN, ONE, TWO, ONE }, { SLP_OP_MAX, ONE, TWO, TWO },
            { SLP_OP_DIV, ONE, P0, INF }, { SLP_OP_DIV, ONE, N0, NINF },
            { SLP_OP_DIV, P0, P0, NAN_ }, { SLP_OP_INV, N0, 0, NINF },
            { SLP_OP_EQ, NAN_, NAN_, 0 }, { SLP_OP_NE, NAN_, NAN_, 1 },
            { SLP_OP_LT, NAN_, ONE, 0 }, { SLP_OP_LE, ONE, NAN_, 0 },
            { SLP_OP_EQ, P0, N0, 1 }, { SLP_OP_LT, N0, P0, 0 },
            { SLP_OP_LE, N0, P0, 1 }, { SLP_OP_ADD, P0, N0, P0 },
            { SLP_OP_ADD, N0, N0, N0 }, { SLP_OP_SUB, P0, P0, P0 },
            { SLP_OP_SUB, INF, INF, NAN_ }, { SLP_OP_MUL, P0, NINF, NAN_ },
            { SLP_OP_MUL, N0, ONE, N0 }, { SLP_OP_NEG, P0, 0, N0 },
            { SLP_OP_SQR, N0, 0, P0 } };
        /* (x, k, x * 2^k or x / 2^k): one rounding, ties to even, and
           counts past 2200 clamped */
        static const struct { int down; uint64_t x; int64_t k; uint64_t r; } t[] = {
            { 0, UINT64_C(1), 5000, INF }, { 0, UINT64_C(1), 1074, ONE },
            { 1, ONE, 1074, UINT64_C(1) }, { 1, ONE, 1075, P0 },
            { 1, UINT64_C(0x4008000000000000), 1075, UINT64_C(2) },
            { 1, UINT64_C(0x4008000000000000), 1074, UINT64_C(3) },
            { 1, NINF, 5000, NINF }, { 1, ONE, INT64_MAX, P0 },
            { 0, N0, 3, N0 } };
        gr_ctx_t ctx;
        slp_val x, y, r;
        uint64_t ret[2], xv, yv;
        int64_t kv;
        void * args[3];
        slong k;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

        for (k = 0; k < (slong) (sizeof(c) / sizeof(c[0])); k++)
        {
            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_MAIN);
            switch (c[k].op)
            {
                case SLP_OP_MIN: r = slp_min(p, x, y); break;
                case SLP_OP_MAX: r = slp_max(p, x, y); break;
                case SLP_OP_DIV: r = slp_div(p, x, y); break;
                case SLP_OP_INV: r = slp_inv(p, x); break;
                case SLP_OP_EQ:  r = slp_eq(p, x, y); break;
                case SLP_OP_NE:  r = slp_ne(p, x, y); break;
                case SLP_OP_LT:  r = slp_lt(p, x, y); break;
                case SLP_OP_LE:  r = slp_le(p, x, y); break;
                case SLP_OP_ADD: r = slp_add(p, x, y); break;
                case SLP_OP_SUB: r = slp_sub(p, x, y); break;
                case SLP_OP_MUL: r = slp_mul(p, x, y); break;
                case SLP_OP_NEG: r = slp_neg(p, x); break;
                default:         r = slp_sqr(p, x); break;
            }
            slp_return(p, r);

            xv = c[k].x;
            yv = c[k].y;
            args[0] = &xv;
            args[1] = &yv;
            if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || !_slp_float_same(ret[0], c[k].r))
                TEST_FUNCTION_FAIL("doubles: case %wd (%s)\n", k, slp_op_info[c[k].op].name);
            slp_clear(p);
        }

        for (k = 0; k < (slong) (sizeof(t) / sizeof(t[0])); k++)
        {
            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            x = slp_scalar(p, SLP_MAIN);
            y = slp_scalar(p, SLP_Z64);
            slp_return(p, t[k].down ? slp_div_2exp(p, x, y) : slp_mul_2exp(p, x, y));

            xv = t[k].x;
            kv = t[k].k;
            args[0] = &xv;
            args[1] = &kv;
            if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != t[k].r)
                TEST_FUNCTION_FAIL("doubles: 2exp case %wd\n", k);
            slp_clear(p);
        }

        /* arrays and constants: r[0] = fma(a[0], a[1], c), rounded once,
           and r[1] = a[0] + c */
        {
            double av[2], rv[2], cv;
            uint64_t a0 = UINT64_C(0x3ff0000000000001), cb = UINT64_C(0xbff0000000000002);
            slp_arr in, out;
            int64_t n = 2;
            void * aa[3];

            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            in = slp_input(p, SLP_MAIN);
            out = slp_output(p, SLP_MAIN);
            x = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, in, x);
            slp_arr_len(p, out, x);
            memcpy(&cv, &cb, sizeof(cv));
            y = slp_const_main(p, &cv);
            r = slp_load(p, in, slp_const_z64(p, 0), 0);
            slp_store(p, out, slp_const_z64(p, 0), 0,
                      slp_fma(p, r, slp_load(p, in, slp_const_z64(p, 0), 1), y));
            slp_store(p, out, slp_const_z64(p, 0), 1, slp_add(p, r, y));

            memcpy(av, &a0, sizeof(double));
            memcpy(av + 1, &a0, sizeof(double));
            aa[0] = av;
            aa[1] = rv;
            aa[2] = &n;
            if (slp_run(NULL, p, aa, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("doubles: arrays: status\n");
            memcpy(&xv, rv, sizeof(double));
            memcpy(&yv, rv + 1, sizeof(double));
            /* (1 + 2^-52)^2 - (1 + 2^-51) = 2^-104; the sum is -2^-52 */
            if (xv != UINT64_C(0x3970000000000000) || yv != UINT64_C(0xbcb0000000000000))
                TEST_FUNCTION_FAIL("doubles: arrays: %016llx %016llx\n",
                                   (unsigned long long) xv, (unsigned long long) yv);
            slp_clear(p);
        }

        /* every op on every pair (FMA: triple) of special doubles, and the
           2exp ops on every special double and count, against the reference */
        {
            static const uint64_t e[18] = {
                UINT64_C(0), UINT64_C(0x8000000000000000), UINT64_C(0x3ff0000000000000),
                UINT64_C(0xbff0000000000000), UINT64_C(0x4000000000000000),
                UINT64_C(0x3ff0000000000001), UINT64_C(0xbff0000000000002),
                UINT64_C(0x3fd5555555555555), UINT64_C(0x7ff0000000000000),
                UINT64_C(0xfff0000000000000), UINT64_C(0x7ff8000000000000),
                UINT64_C(0xfff8000000000001), UINT64_C(0x0000000000000001),
                UINT64_C(0x000fffffffffffff), UINT64_C(0x0010000000000000),
                UINT64_C(0x7fefffffffffffff), UINT64_C(0x8010000000000000),
                UINT64_C(0xffefffffffffffff) };
            static const int64_t counts[10] = {
                0, 1, 52, 1022, 1074, 1075, 1076, 2200, 5000, INT64_MAX };
            static const slp_op_t ops[18] = {
                SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_MIN,
                SLP_OP_MAX, SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE,
                SLP_OP_NEG, SLP_OP_SQR, SLP_OP_INV, SLP_OP_ABS, SLP_OP_SQRT,
                SLP_OP_FMA, SLP_OP_MUL_2EXP, SLP_OP_DIV_2EXP };
            slong i, a, b, c, nr_in, nr_y, nr_z;
            int cnt;
            uint64_t zv, want;

            /* the reference itself fuses: (1 + 2^-52)^2 - (1 + 2^-51) = 2^-104 */
            if (_run_float_ref(SLP_OP_FMA, e[5], e[5], e[6]) != UINT64_C(0x3970000000000000))
                TEST_FUNCTION_FAIL("doubles: the reference fma does not fuse\n");

            for (i = 0; i < 18; i++)
            {
                cnt = (ops[i] == SLP_OP_MUL_2EXP || ops[i] == SLP_OP_DIV_2EXP);
                nr_in = slp_op_info[ops[i]].nr_in;
                nr_y = (nr_in < 2) ? 1 : cnt ? 10 : 18;
                nr_z = (nr_in < 3) ? 1 : 18;

                slp_init(p, ctx);
                _run_float_prog(p, ops[i]);

                for (a = 0; a < 18; a++)
                for (b = 0; b < nr_y; b++)
                for (c = 0; c < nr_z; c++)
                {
                    xv = e[a];
                    yv = cnt ? (uint64_t) counts[b] : e[b];
                    zv = e[c];
                    args[0] = &xv;
                    args[1] = &yv;
                    args[2] = &zv;
                    want = _run_float_ref(ops[i], xv, yv, zv);
                    if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                            || !_slp_float_same(ret[0], want))
                        TEST_FUNCTION_FAIL("doubles: %s(%016llx, %016llx, %016llx) = %016llx, expected %016llx\n",
                            slp_op_info[ops[i]].name, (unsigned long long) xv,
                            (unsigned long long) yv, (unsigned long long) zv,
                            (unsigned long long) ret[0], (unsigned long long) want);
                }

                slp_clear(p);
            }
        }

        /* conversions: GET_Z64 rounds toward zero, and is undefined (throws
           in debug mode) out of [-2^63, 2^63) and on a NaN; SET_Z64 rounds
           to nearest, ties to even */
        {
            static const struct { uint64_t x; int64_t r; } g[10] = {
                { P0, 0 }, { N0, 0 }, { UINT64_C(0x4004000000000000), 2 },
                { UINT64_C(0xc004000000000000), -2 },
                { UINT64_C(0x3fefffffffffffff), 0 }, { UINT64_C(1), 0 },
                { UINT64_C(0xbff0000000000000), -1 },
                { UINT64_C(0x4340000000000001), INT64_C(9007199254740994) },
                { UINT64_C(0x43dfffffffffffff), INT64_C(9223372036854774784) },
                { UINT64_C(0xc3e0000000000000), INT64_MIN } };
            static const uint64_t bad[5] = {
                UINT64_C(0x43e0000000000000), UINT64_C(0xc3e0000000000001),
                INF, NINF, NAN_ };
            static const struct { int64_t x; uint64_t r; } st[8] = {
                { 0, P0 }, { 1, ONE }, { -1, UINT64_C(0xbff0000000000000) },
                { INT64_C(9007199254740993), UINT64_C(0x4340000000000000) },
                { INT64_C(9007199254740995), UINT64_C(0x4340000000000002) },
                { -INT64_C(9007199254740993), UINT64_C(0xc340000000000000) },
                { INT64_MAX, UINT64_C(0x43e0000000000000) },
                { INT64_MIN, UINT64_C(0xc3e0000000000000) } };

            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            slp_return(p, slp_get_z64(p, slp_scalar(p, SLP_MAIN)));
            for (k = 0; k < 10; k++)
            {
                xv = g[k].x;
                args[0] = &xv;
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || (int64_t) ret[0] != g[k].r)
                    TEST_FUNCTION_FAIL("doubles: get_z64(%016llx) = %wd, expected %wd\n",
                        (unsigned long long) xv, (slong) ret[0], (slong) g[k].r);
            }
            for (k = 0; k < 5; k++)
            {
                xv = bad[k];
                args[0] = &xv;
                if (!_run_throws(p, args))
                    TEST_FUNCTION_FAIL("doubles: get_z64(%016llx) does not throw\n",
                        (unsigned long long) xv);
            }
            slp_clear(p);

            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            slp_return(p, slp_set_z64(p, slp_scalar(p, SLP_Z64)));
            for (k = 0; k < 8; k++)
            {
                kv = st[k].x;
                args[0] = &kv;
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != st[k].r)
                    TEST_FUNCTION_FAIL("doubles: set_z64(%wd) = %016llx\n",
                        (slong) kv, (unsigned long long) ret[0]);
            }
            slp_clear(p);
        }

        gr_ctx_clear(ctx);
    }

    /* floats: every op on every pair (FMA: triple) of special floats, and
       the 2exp ops on every special float and count, against C float
       arithmetic; FMA on random triples, many near a tie; conversions; and
       arrays and constants of floats */
    {
        static const uint32_t e[18] = {
            0, 0x80000000, 0x3f800000, 0xbf800000, 0x40000000, 0x3f800001,
            0xbf800002, 0x3eaaaaab, 0x7f800000, 0xff800000, 0x7fc00000,
            0xffc00001, 0x00000001, 0x007fffff, 0x00800000, 0x7f7fffff,
            0x80800000, 0xff7fffff };
        static const int64_t counts[10] = { 0, 1, 23, 126, 149, 150, 151, 300, 5000, INT64_MAX };
        static const slp_op_t ops[18] = {
            SLP_OP_ADD, SLP_OP_SUB, SLP_OP_MUL, SLP_OP_DIV, SLP_OP_MIN,
            SLP_OP_MAX, SLP_OP_EQ, SLP_OP_NE, SLP_OP_LT, SLP_OP_LE,
            SLP_OP_NEG, SLP_OP_SQR, SLP_OP_INV, SLP_OP_ABS, SLP_OP_SQRT,
            SLP_OP_FMA, SLP_OP_MUL_2EXP, SLP_OP_DIV_2EXP };
        gr_ctx_t ctx;
        uint64_t ret[2], want;
        void * args[3];
        slong i, a, b, c, k, nr_in, nr_y, nr_z;
        int cnt;

        gr_ctx_init_ffloat(ctx);

        /* the same results: NaNs whatever their sign and payload, but not
           inf and NaN, or +0 and -0 */
        if (!_slp_float_same_n(0x7fc00000, 0xffc00001, 32) || _slp_float_same_n(0x7f800000, 0x7fc00000, 32)
                || _slp_float_same_n(0, 0x80000000, 32) || _slp_float_same_n(0x7f800000, 0xff800000, 32)
                || !_slp_float_same_n(UINT64_C(0x7ff8000000000000), UINT64_C(0xfff0000000000001), 64)
                || _slp_float_same_n(UINT64_C(0x7ff0000000000000), UINT64_C(0x7ff8000000000000), 64)
                || _slp_float_same_n(0x7fc00000, 0x7fc00001, 64))
            TEST_FUNCTION_FAIL("floats: _slp_float_same_n\n");

        /* (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46, fused */
        if (_run_float32_ref(SLP_OP_FMA, e[5], e[5], e[6]) != UINT32_C(0x28800000))
            TEST_FUNCTION_FAIL("floats: the reference fma does not fuse\n");

        for (i = 0; i < 18; i++)
        {
            cnt = (ops[i] == SLP_OP_MUL_2EXP || ops[i] == SLP_OP_DIV_2EXP);
            nr_in = slp_op_info[ops[i]].nr_in;
            nr_y = (nr_in < 2) ? 1 : cnt ? 10 : 18;
            nr_z = (nr_in < 3) ? 1 : 18;

            slp_init(p, ctx);
            _run_float_prog(p, ops[i]);

            for (a = 0; a < 18; a++)
            for (b = 0; b < nr_y; b++)
            for (c = 0; c < nr_z; c++)
            {
                uint32_t xv = e[a], yv = e[b], zv = e[c];
                int64_t kv = cnt ? counts[b] : 0;

                args[0] = &xv;
                args[1] = cnt ? (void *) &kv : (void *) &yv;
                args[2] = &zv;
                want = _run_float32_ref(ops[i], xv, cnt ? (uint64_t) kv : yv, zv);
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || !_slp_float_same_n(ret[0], want, 32))
                    TEST_FUNCTION_FAIL("floats: %s(%08x, %08x, %08x) = %08llx, expected %08llx\n",
                        slp_op_info[ops[i]].name, (unsigned) xv, cnt ? (unsigned) kv : (unsigned) yv,
                        (unsigned) zv, (unsigned long long) ret[0], (unsigned long long) want);
            }

            /* FMA on random triples: of random floats, or a + b c near a
               tie (a product of 24-bit significands and an addend that
               cancels most of it) */
            for (k = 0; ops[i] == SLP_OP_FMA && k < 10000 * flint_test_multiplier(); k++)
            {
                uint32_t v[3];
                float f[3];

                for (c = 0; c < 3; c++)
                    v[c] = (uint32_t) n_randtest(state);
                if (n_randint(state, 2))
                {
                    for (c = 0; c < 2; c++)
                        v[c] = (v[c] & 0x807fffff) | ((uint32_t) (127 - 8 + n_randint(state, 16)) << 23);
                    memcpy(f, v, 2 * sizeof(float));
                    f[2] = -(f[0] * f[1]);
                    memcpy(v + 2, f + 2, sizeof(float));
                    v[2] += (uint32_t) n_randint(state, 5) - 2;
                }
                args[0] = v;
                args[1] = v + 1;
                args[2] = v + 2;
                want = _run_float32_ref(SLP_OP_FMA, v[0], v[1], v[2]);
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                        || !_slp_float_same_n(ret[0], want, 32))
                    TEST_FUNCTION_FAIL("floats: fma(%08x, %08x, %08x) = %08llx, expected %08llx\n",
                        (unsigned) v[0], (unsigned) v[1], (unsigned) v[2],
                        (unsigned long long) ret[0], (unsigned long long) want);
            }

            slp_clear(p);
        }

        /* conversions: GET_Z64 toward zero, throwing out of range; SET_Z64
           to nearest, ties to even */
        {
            static const struct { uint32_t x; int64_t r; } g[6] = {
                { 0x80000000, 0 }, { 0x40200000, 2 }, { 0xc0200000, -2 },
                { 0x3f7fffff, 0 }, { 0x5effffff, INT64_C(9223371487098961920) },
                { 0xdf000000, INT64_MIN } };
            static const uint32_t bad[3] = { 0x5f000000, 0x7f800000, 0x7fc00000 };
            static const struct { int64_t x; uint32_t r; } st[5] = {
                { -1, 0xbf800000 }, { 16777217, 0x4b800000 }, { 16777219, 0x4b800002 },
                { INT64_MAX, 0x5f000000 }, { (INT64_C(1) << 62) + (INT64_C(1) << 38) + 1, 0x5e800001 } };

            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            slp_return(p, slp_get_z64(p, slp_scalar(p, SLP_MAIN)));
            for (k = 0; k < 6; k++)
            {
                args[0] = (void *) &g[k].x;
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || (int64_t) ret[0] != g[k].r)
                    TEST_FUNCTION_FAIL("floats: get_z64(%08x) = %wd\n", (unsigned) g[k].x, (slong) ret[0]);
            }
            for (k = 0; k < 3; k++)
            {
                args[0] = (void *) (bad + k);
                if (!_run_throws(p, args))
                    TEST_FUNCTION_FAIL("floats: get_z64(%08x) does not throw\n", (unsigned) bad[k]);
            }
            slp_clear(p);

            slp_init(p, ctx);
            slp_fit_length(p, 2, 4, 0);
            slp_return(p, slp_set_z64(p, slp_scalar(p, SLP_Z64)));
            for (k = 0; k < 5; k++)
            {
                args[0] = (void *) &st[k].x;
                if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != st[k].r)
                    TEST_FUNCTION_FAIL("floats: set_z64(%wd) = %08llx\n", (slong) st[k].x,
                        (unsigned long long) ret[0]);
            }
            slp_clear(p);
        }

        /* r[0] = fma(a[0], a[1], c) and r[1] = a[0] + c, in arrays of 4-byte
           floats, with a canary after them */
        {
            uint32_t av[2] = { 0x3f800001, 0x3f800001 }, rv[3] = { 0, 0, 0xdeadbeef };
            float cv;
            uint32_t cb = 0xbf800002;
            slp_arr in, out;
            slp_val x, y, r;
            int64_t n = 2;
            void * aa[3];

            slp_init(p, ctx);
            slp_fit_length(p, 8, 16, 0);
            in = slp_input(p, SLP_MAIN);
            out = slp_output(p, SLP_MAIN);
            x = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, in, x);
            slp_arr_len(p, out, x);
            memcpy(&cv, &cb, sizeof(cv));
            y = slp_const_main(p, &cv);
            r = slp_load(p, in, slp_const_z64(p, 0), 0);
            slp_store(p, out, slp_const_z64(p, 0), 0,
                      slp_fma(p, r, slp_load(p, in, slp_const_z64(p, 0), 1), y));
            slp_store(p, out, slp_const_z64(p, 0), 1, slp_add(p, r, y));
            slp_return(p, y);

            aa[0] = av;
            aa[1] = rv;
            aa[2] = &n;
            if (slp_run(ret, p, aa, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("floats: arrays: status\n");
            /* 2^-46, and -2^-23; the constant returned in the low half */
            if (rv[0] != 0x28800000 || rv[1] != 0xb4000000 || rv[2] != 0xdeadbeef || ret[0] != cb)
                TEST_FUNCTION_FAIL("floats: arrays: %08x %08x %08x, returned %016llx\n",
                                   (unsigned) rv[0], (unsigned) rv[1], (unsigned) rv[2],
                                   (unsigned long long) ret[0]);
            slp_clear(p);
        }

        gr_ctx_clear(ctx);
    }

    /* rounding to integers, of doubles, and of floats where they are the
       same number; and the bits of both */
    {
#define R(x, r, f, c) { UINT64_C(x), { UINT64_C(r), UINT64_C(f), UINT64_C(c) } }
        static const struct { uint64_t x, r[3]; } t[] = {
            R(0x3fe0000000000000, 0, 0, 0x3ff0000000000000),                /* 1/2 */
            R(0xbfe0000000000000, 0x8000000000000000, 0xbff0000000000000, 0x8000000000000000),
            R(0x3ff8000000000000, 0x4000000000000000, 0x3ff0000000000000, 0x4000000000000000), /* 3/2 */
            R(0x4004000000000000, 0x4000000000000000, 0x4000000000000000, 0x4008000000000000), /* 5/2 */
            R(0xc004000000000000, 0xc000000000000000, 0xc008000000000000, 0xc000000000000000),
            R(0x4004000020000000, 0x4008000000000000, 0x4000000000000000, 0x4008000000000000), /* above 5/2 */
            R(0x3fdfffffe0000000, 0, 0, 0x3ff0000000000000),                /* below 1/2 */
            R(0, 0, 0, 0),
            R(0x8000000000000000, 0x8000000000000000, 0x8000000000000000, 0x8000000000000000),
            R(0x36a0000000000000, 0, 0, 0x3ff0000000000000),                /* 2^-149 */
            R(0xb6a0000000000000, 0x8000000000000000, 0xbff0000000000000, 0x8000000000000000),
            R(0x415fffffe0000000, 0x4160000000000000, 0x415fffffc0000000, 0x4160000000000000), /* 2^23 - 1/2 */
            R(0x7ff0000000000000, 0x7ff0000000000000, 0x7ff0000000000000, 0x7ff0000000000000),
            R(0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000, 0xfff0000000000000),
            R(0x7ff8000000000000, 0x7ff8000000000000, 0x7ff8000000000000, 0x7ff8000000000000),
            /* doubles alone: 2^52 - 1/2, 2^52 + 1, 2^63, 2^-1074, above 1/2 */
            R(0x432fffffffffffff, 0x4330000000000000, 0x432ffffffffffffe, 0x4330000000000000),
            R(0x4330000000000001, 0x4330000000000001, 0x4330000000000001, 0x4330000000000001),
            R(0x43e0000000000000, 0x43e0000000000000, 0x43e0000000000000, 0x43e0000000000000),
            R(0x0000000000000001, 0, 0, 0x3ff0000000000000),
            R(0x3fe0000000000001, 0x3ff0000000000000, 0, 0x3ff0000000000000) };
#undef R
        slong k, nr = sizeof(t) / sizeof(t[0]);
        int j, single;

        for (single = 0; single < 2; single++)
        {
            gr_ctx_t ctx;
            slp_val x;
            uint64_t ret[2];
            void * args[1];

            if (single)
                gr_ctx_init_ffloat(ctx);
            else
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

            for (j = 0; j < 3; j++)
            {
                slp_init(p, ctx);
                slp_fit_length(p, 2, 4, 0);
                x = slp_scalar(p, SLP_MAIN);
                slp_return(p, (j == 0) ? slp_round(p, x) : (j == 1) ? slp_floor(p, x) : slp_ceil(p, x));
                for (k = 0; k < nr; k++)
                {
                    uint64_t want = t[k].r[j];
                    double d, e;
                    float s, v;
                    uint32_t u;

                    memcpy(&d, &t[k].x, sizeof(d));
                    memcpy(&e, &want, sizeof(e));
                    s = (float) d;
                    v = (float) e;
                    if (single && d == d && (double) s != d)
                        continue;
                    if (single)
                    {
                        memcpy(&u, &v, sizeof(u));
                        want = u;
                    }
                    args[0] = single ? (void *) &s : (void *) &d;
                    if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                            || !_slp_float_same_n(ret[0], want, single ? 32 : 64))
                        TEST_FUNCTION_FAIL("%s of %d bits, of the double %016llx: %016llx\n",
                                (j == 0) ? "round" : (j == 1) ? "floor" : "ceil", single ? 32 : 64,
                                (unsigned long long) t[k].x, (unsigned long long) ret[0]);
                }
                slp_clear(p);
            }

            /* the bits, those of a float zero-extended, and only the low
               half taken */
            for (j = 0; j < 2; j++)
            {
                slp_init(p, ctx);
                slp_fit_length(p, 2, 4, 0);
                x = slp_scalar(p, j ? SLP_Z64 : SLP_MAIN);
                slp_return(p, j ? slp_set_bits(p, x) : slp_get_bits(p, x));
                for (k = 0; k < 100 * flint_test_multiplier(); k++)
                {
                    uint64_t b = n_randtest(state), want;
                    uint32_t u;

                    if (single ? (b & 0x7f800000) == 0x7f800000
                               : ((b >> 52) & 0x7ff) == 0x7ff)
                        continue;       /* (a NaN or an infinity) */
                    u = (uint32_t) b;
                    want = single ? u : b;
                    args[0] = (single && j == 0) ? (void *) &u : (void *) &b;
                    if (slp_run(ret, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0] != want)
                        TEST_FUNCTION_FAIL("%s_bits of %d bits: %016llx for %016llx\n", j ? "set" : "get",
                                single ? 32 : 64, (unsigned long long) ret[0], (unsigned long long) b);
                }
                slp_clear(p);
            }
            gr_ctx_clear(ctx);
        }
    }

    {
#undef P0
#undef N0
#undef ONE
#undef TWO
#undef INF
#undef NINF
#undef NAN_
    }

    /* every limb op at every width against its reference */
    {
        static const int widths[4] = { 8, 16, 32, 64 };
        slong i, j, n;
        gr_ctx_t u;

        for (j = 0; j < 4; j++)
        {
            int w = widths[j];

            gr_ctx_init_uint(u, w);
            for (i = 0; i < (slong) (sizeof(_limb_ops) / sizeof(_limb_ops[0])); i++)
            {
                slp_op_t op = _limb_ops[i];

                if (w != 64 && (slp_op_info[op].flags & SLP_OP_LIMB64))
                    continue;
                slp_init(p, u);
                _run_limb_prog(p, op);
                for (n = 0; n < 200 * flint_test_multiplier(); n++)
                {
                    uint64_t x = _run_limb_rand(state, w), y, z, ret[2] = { 0, 0 }, want[2];
                    uint64_t xe[1], ye[1], ze[1];
                    void * args[3];
                    int ok;

                    if (op == SLP_OP_SET_Z64)
                        y = n_randtest(state);
                    else if (_is_count(op))
                        y = (n_randint(state, 4) == 0) ? (uint64_t) ((int64_t) n_randint(state, 400) - 200)
                                                       : n_randint(state, 2 * w + 2);
                    else
                        y = _run_limb_rand(state, w);
                    if ((op == SLP_OP_MUL_2EXP || op == SLP_OP_DIV_2EXP) && (int64_t) y < 0)
                        y = -y;
                    if ((op == SLP_OP_DIV || op == SLP_OP_REM || op == SLP_OP_DIVREM) && y == 0)
                        y = 1;
                    z = (op == SLP_OP_ADC || op == SLP_OP_SBB) ? n_randint(state, 2) : _run_limb_rand(state, w);

                    /* the elements as the ring stores them, the rest as words */
                    _slp_word_set(xe, x, w / 8);
                    if (_y_z64(op)) ye[0] = y; else _slp_word_set(ye, y, w / 8);
                    if (op == SLP_OP_ADC || op == SLP_OP_SBB) ze[0] = z; else _slp_word_set(ze, z, w / 8);
                    args[0] = xe;
                    args[1] = ye;
                    args[2] = ze;

                    ok = _run_limb_ref(want, op, x, y, z, w);
                    if ((slp_run(ret, p, args, SLP_RUN_DEBUG) == GR_SUCCESS) != ok
                            || (ok && (ret[0] != want[0] || ret[1] != want[1])))
                        TEST_FUNCTION_FAIL("%s at width %d of %wu, %wu, %wu: %wu %wu, want %wu %wu (%d)\n",
                            slp_op_info[op].name, w, x, y, z, ret[0], ret[1], want[0], want[1], ok);
                }
                slp_clear(p);
            }

            /* what is only at width 64 */
            slp_init(p, u);
            slp_fit_length(p, 2, 4, 0);
            {
                slp_val a = slp_scalar(p, SLP_MAIN), q, r;

                slp_divrem_preinv(p, &q, &r, a, a, a);
                slp_return2(p, q, r);
            }
            if (slp_verify(NULL, p) != ((w == 64) ? SLP_SUCCESS : SLP_ERR_TYPE))
                TEST_FUNCTION_FAIL("divrem_preinv at width %d\n", w);
            slp_clear(p);
            for (n = 0; n < 2; n++)
            {
                slp_init(p, u);
                _run_limb_prog(p, n ? SLP_OP_MADD52HI : SLP_OP_MADD52LO);
                if (slp_verify(NULL, p) != ((w == 64) ? SLP_SUCCESS : SLP_ERR_TYPE))
                    TEST_FUNCTION_FAIL("madd52 at width %d\n", w);
                slp_clear(p);
            }
            gr_ctx_clear(u);
        }
    }

    gr_ctx_clear(limb);
    gr_ctx_clear(zz);

    TEST_FUNCTION_END(state);
}
