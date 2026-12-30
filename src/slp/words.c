/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "mpn_extras.h"
#include "slp.h"
#include "jit.h"

/* Integers of several limbs, for the passes that turn a program over some ring into
 * one over limbs of 64 bits.
 *
 * Such an integer x is known to be in a range [-neg, pos], and is held in nr limbs mod
 * 2^(64 nr).  Where that has room for the range (_slp_words_size), it is x: without a sign
 * if neg = 0, else in two's complement.  It need not have: sums wrap around, so that of
 * a formula only what it leaves has to fit, not what it goes through.
 *
 * Each op is told how many limbs m of its result to make.  An operand of fewer is
 * extended, by zeros or its sign, and so must fit in those that it has.
 *
 * The carries are those of the plain ways to do it, limb by limb and row by row:
 * _slp_columns puts them in the order that suits the target. */

/* Ranges *********************************************************************/

static slong
_normal(nn_srcptr x, slong n)
{
    while (n > 0 && x[n - 1] == 0)
        n--;
    return n;
}

/* r = x + y, in memory from o; returns its size */
static slong
_range_add(nn_ptr * r, slp_words_ctx_struct * o, nn_srcptr x, slong xn, nn_srcptr y, slong yn)
{
    nn_ptr z;

    if (xn < yn)
    {
        FLINT_SWAP(nn_srcptr, x, y);
        FLINT_SWAP(slong, xn, yn);
    }
    z = _slp_arena_alloc(o->a, (xn + 1) * sizeof(ulong));
    flint_mpn_copyi(z, x, xn);
    z[xn] = (yn == 0) ? 0 : mpn_add(z, x, xn, y, yn);
    *r = z;
    return _normal(z, xn + 1);
}

static slong
_range_mul(nn_ptr * r, slp_words_ctx_struct * o, nn_srcptr x, slong xn, nn_srcptr y, slong yn)
{
    if (xn < yn)
    {
        FLINT_SWAP(nn_srcptr, x, y);
        FLINT_SWAP(slong, xn, yn);
    }
    *r = _slp_arena_alloc(o->a, (xn + yn + 1) * sizeof(ulong));
    if (yn == 0)
        return 0;
    flint_mpn_mul(*r, x, xn, y, yn);
    return _normal(*r, xn + yn);
}

/* Sets x to the greater of x and y. */
static void
_range_max(nn_ptr * x, slong * xn, nn_ptr y, slong yn)
{
    if (yn > *xn || (yn == *xn && yn != 0 && mpn_cmp(y, *x, yn) > 0))
    {
        *x = y;
        *xn = yn;
    }
}

slong
_slp_words_size(const slp_words_struct * x)
{
    slong bits = (x->pos_nr == 0) ? 0 : 64 * (x->pos_nr - 1) + FLINT_BIT_COUNT(x->pos[x->pos_nr - 1]);

    if (x->neg_nr != 0)
    {
        /* (-2^k takes k bits and the sign) */
        slong b = 64 * (x->neg_nr - 1) + FLINT_BIT_COUNT(x->neg[x->neg_nr - 1]);

        b -= (flint_mpn_zero_p(x->neg, x->neg_nr - 1) && (x->neg[x->neg_nr - 1] & (x->neg[x->neg_nr - 1] - 1)) == 0);
        bits = FLINT_MAX(bits, b) + 1;
    }
    return FLINT_MAX((bits + 63) / 64, 1);
}

/* Values *********************************************************************/

void
_slp_words_init(slp_words_ctx_struct * o, slp_ptr q, slp_arena_ptr a)
{
    ulong zero = 0;

    FLINT_ASSERT(_slp_ctx_limb(q->ctx) == 64);

    o->q = q;
    o->a = a;
    slp_fit_length(q, 0, 2, 0);
    o->zero = slp_const_main(q, &zero);
    o->none = slp_const_carry(q, 0);
}

static void
_new(slp_words_struct * r, slp_words_ctx_struct * o, slong nr)
{
    FLINT_ASSERT(nr >= 1);

    r->nr = nr;
    r->limb = _slp_arena_alloc(o->a, nr * sizeof(slp_val));
}

void
_slp_words_set(slp_words_struct * r, slp_words_ctx_struct * o, const slp_val * limb, slong nr,
        nn_srcptr neg, slong neg_nr, nn_srcptr pos, slong pos_nr)
{
    slong k;

    _new(r, o, nr);
    for (k = 0; k < nr; k++)
        r->limb[k] = limb[k];
    r->neg_nr = _normal(neg, neg_nr);
    r->pos_nr = _normal(pos, pos_nr);
    r->neg = _slp_arena_alloc(o->a, (r->neg_nr + 1) * sizeof(ulong));
    r->pos = _slp_arena_alloc(o->a, (r->pos_nr + 1) * sizeof(ulong));
    flint_mpn_copyi(r->neg, neg, r->neg_nr);
    flint_mpn_copyi(r->pos, pos, r->pos_nr);
}

void
_slp_words_const(slp_words_struct * r, slp_words_ctx_struct * o, nn_srcptr x, slong nr)
{
    slong k;

    nr = _normal(x, nr);
    _new(r, o, FLINT_MAX(nr, 1));
    slp_fit_length(o->q, 0, nr, 0);
    r->limb[0] = o->zero;
    for (k = 0; k < nr; k++)
        r->limb[k] = (x[k] == 0) ? o->zero : slp_const_main(o->q, x + k);
    r->neg_nr = 0;
    r->neg = _slp_arena_alloc(o->a, sizeof(ulong));
    r->pos_nr = nr;
    r->pos = _slp_arena_alloc(o->a, (nr + 1) * sizeof(ulong));
    flint_mpn_copyi(r->pos, x, nr);
}

/* What the limbs of x from x->nr on are, if m are asked for. */
static slp_val
_extension(slp_words_ctx_struct * o, const slp_words_struct * x, slong m)
{
    slp_ptr q = o->q;

    if (m <= x->nr)
        return SLP_NONE;
    FLINT_ASSERT(x->nr >= _slp_words_size(x));
    if (x->neg_nr == 0)
        return o->zero;
    slp_fit_length(q, 2, 3, 0);
    return slp_sub(q, o->zero, slp_div_2exp(q, x->limb[x->nr - 1], slp_const_z64(q, 63)));
}

/* Arithmetic *****************************************************************/

static void
_add_sub(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y,
        slong m, int sub)
{
    slp_ptr q = o->q;
    slp_words_struct t;
    slp_val c = o->none, xt, yt;
    slong k;

    /* (r may be x or y) */
    t.neg_nr = _range_add(&t.neg, o, x->neg, x->neg_nr, sub ? y->pos : y->neg, sub ? y->pos_nr : y->neg_nr);
    t.pos_nr = _range_add(&t.pos, o, x->pos, x->pos_nr, sub ? y->neg : y->pos, sub ? y->neg_nr : y->pos_nr);
    m = (m == 0) ? _slp_words_size(&t) : m;
    xt = _extension(o, x, m);
    yt = _extension(o, y, m);
    _new(&t, o, m);
    slp_fit_length(q, m, 2 * m, 0);
    for (k = 0; k < m; k++)
    {
        slp_val a = (k < x->nr) ? x->limb[k] : xt, b = (k < y->nr) ? y->limb[k] : yt;

        if (sub)
            slp_sbb(q, &t.limb[k], &c, a, b, c);
        else
            slp_adc(q, &t.limb[k], &c, a, b, c);
    }
    *r = t;
}

void
_slp_words_add(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m)
{
    _add_sub(r, o, x, y, m, 0);
}

void
_slp_words_sub(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m)
{
    _add_sub(r, o, x, y, m, 1);
}

void
_slp_words_neg(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong m)
{
    slp_words_struct z;

    _slp_words_const(&z, o, NULL, 0);
    _add_sub(r, o, &z, x, m, 1);
}

/* (hi, lo) = x y + t + c, which fits */
static void
_muladd(slp_words_ctx_struct * o, slp_val * hi, slp_val * lo, slp_val x, slp_val y, slp_val t, slp_val c)
{
    slp_ptr q = o->q;
    slp_val l, h, cy, no;

    slp_fit_length(q, 5, 10, 0);
    slp_mulfull(q, &l, &h, x, y);
    slp_adc(q, &l, &cy, l, t, o->none);
    slp_adc(q, &h, &no, h, o->zero, cy);
    slp_adc(q, lo, &cy, l, c, o->none);
    slp_adc(q, hi, &no, h, o->zero, cy);
}

/* The nr limbs t: the products x_i y_j of the limbs of x and y (from x->nr on, xt, and yt)
 * for i < xn, j < yn and i + j >= lo, each times 2^(64 (i + j - lo)), and the high words
 * of those with i + j = lo - 1, mod 2^(64 nr). */
static void
_rows(slp_words_ctx_struct * o, slp_val * t, const slp_words_struct * x, slong xn, slp_val xt,
        const slp_words_struct * y, slong yn, slp_val yt, slong lo, slong nr)
{
    slp_ptr q = o->q;
    slong i, j, k;

    for (k = 0; k < nr; k++)
        t[k] = o->zero;
    for (i = 0; i < yn; i++)
    {
        slp_val b = (i < y->nr) ? y->limb[i] : yt, c = o->zero;

        if (i + xn < lo)
            continue;
        if (i < lo)
        {
            /* (where the row has no more than this, t[0] is still 0) */
            j = lo - 1 - i;
            slp_fit_length(q, 1, 1, 0);
            c = slp_mulhi(q, (j < x->nr) ? x->limb[j] : xt, b);
        }
        for (j = FLINT_MAX(lo - i, 0); j < xn && i + j - lo < nr; j++)
        {
            slp_val a = (j < x->nr) ? x->limb[j] : xt;

            k = i + j - lo;
            if (k < nr - 1)
                _muladd(o, &c, &t[k], a, b, t[k], c);
            else
            {
                /* (of the last limb only what is below 2^64) */
                slp_val no;

                slp_fit_length(q, 3, 5, 0);
                slp_adc(q, &t[k], &no, t[k], c, o->none);
                slp_adc(q, &t[k], &no, t[k], slp_mul(q, a, b), o->none);
            }
        }
        if (i + xn - lo < nr)
            t[i + xn - lo] = c;
    }
}

void
_slp_words_mul(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m)
{
    slp_words_struct t;
    slong xn, yn, k;
    slp_val xt, yt;
    nn_ptr z;

    t.neg_nr = _range_mul(&t.neg, o, x->neg, x->neg_nr, y->pos, y->pos_nr);
    k = _range_mul(&z, o, x->pos, x->pos_nr, y->neg, y->neg_nr);
    _range_max(&t.neg, &t.neg_nr, z, k);
    t.pos_nr = _range_mul(&t.pos, o, x->pos, x->pos_nr, y->pos, y->pos_nr);
    k = _range_mul(&z, o, x->neg, x->neg_nr, y->neg, y->neg_nr);
    _range_max(&t.pos, &t.pos_nr, z, k);
    m = (m == 0) ? _slp_words_size(&t) : m;

    /* (two's complement is right mod 2^(64 m) with all the limbs to there) */
    xn = (x->neg_nr == 0) ? FLINT_MIN(x->nr, m) : m;
    yn = (y->neg_nr == 0) ? FLINT_MIN(y->nr, m) : m;
    /* (an operand not known to fit is only right mod 2^(64 nr)) */
    FLINT_ASSERT(m <= x->nr || x->nr >= _slp_words_size(x));
    FLINT_ASSERT(m <= y->nr || y->nr >= _slp_words_size(y));
    xt = _extension(o, x, xn);
    yt = _extension(o, y, yn);

    _new(&t, o, m);
    _rows(o, t.limb, x, xn, xt, y, yn, yt, 0, m);
    *r = t;
}

slong
_slp_words_mulhi(slp_words_struct * r, slp_val * guard, slp_words_ctx_struct * o, const slp_words_struct * x,
        const slp_words_struct * y, slong k, slong m)
{
    slp_words_struct t;
    slong lo = FLINT_MAX(k - 1, 0), nr = k - lo + m, n = FLINT_MIN(x->nr, y->nr), i;
    slp_val * l = _slp_arena_alloc(o->a, nr * sizeof(slp_val));

    FLINT_ASSERT(k >= 0);
    FLINT_ASSERT(x->neg_nr == 0 && x->nr >= _slp_words_size(x));
    FLINT_ASSERT(y->neg_nr == 0 && y->nr >= _slp_words_size(y));

    _rows(o, l, x, x->nr, SLP_NONE, y, y->nr, SLP_NONE, lo, nr);
    _new(&t, o, m);
    for (i = 0; i < m; i++)
        t.limb[i] = l[k - lo + i];
    if (guard != NULL)
        *guard = (k == 0) ? o->zero : l[0];

    t.neg = _slp_arena_alloc(o->a, sizeof(ulong));
    t.neg_nr = 0;
    t.pos_nr = _range_mul(&t.pos, o, x->pos, x->pos_nr, y->pos, y->pos_nr);
    t.pos += FLINT_MIN(k, t.pos_nr);
    t.pos_nr = FLINT_MAX(t.pos_nr - k, 0);
    *r = t;

    /* With B = 2^64, left out are the low words of the at most c1 = min(k - 1, n) products of
       column k - 2, less than c1 B^(k - 1) together, and the columns below it, of at most
       c2 = min(k - 2, n) products each, less than c2 B^(k - 1).  In whole guard limbs that
       is at most c1 + c2 - 1. */
    return (k < 2) ? 0 : FLINT_MIN(k - 1, n) + FLINT_MIN(k - 2, n) - 1;
}

void
_slp_words_sqr(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t;
    slong n, i, j, k;
    slp_val c, d, e;

    if (x->neg_nr != 0)
    {
        _slp_words_mul(&t, o, x, x, m);
        t.neg_nr = 0;
        *r = t;
        return;
    }
    t.neg = _slp_arena_alloc(o->a, sizeof(ulong));
    t.neg_nr = 0;
    t.pos_nr = _range_mul(&t.pos, o, x->pos, x->pos_nr, x->pos, x->pos_nr);
    m = (m == 0) ? _slp_words_size(&t) : m;
    n = FLINT_MIN(x->nr, m);
    FLINT_ASSERT(m <= x->nr || x->nr >= _slp_words_size(x));

    /* the products x_i x_j for i < j, by rows, */
    _new(&t, o, m);
    for (k = 0; k < m; k++)
        t.limb[k] = o->zero;
    for (i = 0; i < n; i++)
    {
        c = o->zero;
        for (j = i + 1; j < n && i + j < m; j++)
        {
            if (i + j < m - 1)
                _muladd(o, &c, &t.limb[i + j], x->limb[j], x->limb[i], t.limb[i + j], c);
            else
            {
                slp_val no;

                slp_fit_length(q, 3, 5, 0);
                slp_adc(q, &t.limb[m - 1], &no, t.limb[m - 1], c, o->none);
                slp_adc(q, &t.limb[m - 1], &no, t.limb[m - 1], slp_mul(q, x->limb[j], x->limb[i]), o->none);
            }
        }
        if (i + 1 < n && i + n < m)
            t.limb[i + n] = c;
    }

    /* twice that, and the squares x_i^2 */
    slp_fit_length(q, 3 * m, 6 * m, 0);
    c = d = o->none;
    e = o->zero;
    for (k = 0; k < m; k++)
        slp_adc(q, &t.limb[k], &c, t.limb[k], t.limb[k], c);
    for (k = 0; k < m; k++)
    {
        slp_val s = e;

        if (k % 2 == 0)
        {
            s = e = o->zero;
            if (k / 2 < n && k == m - 1)
                s = slp_mul(q, x->limb[k / 2], x->limb[k / 2]);
            else if (k / 2 < n)
                slp_mulfull(q, &s, &e, x->limb[k / 2], x->limb[k / 2]);
        }
        slp_adc(q, &t.limb[k], &d, t.limb[k], s, d);
    }

    *r = t;
}

/* Shifts and corrections *****************************************************/

/* r = floor(x / 2^k), or if up the least integer that is no less; returns its size */
static slong
_range_shr(nn_ptr * r, slp_words_ctx_struct * o, nn_srcptr x, slong xn, slong k, int up)
{
    slong w = k / 64, n = FLINT_MAX(xn - w, 0);
    nn_ptr z = _slp_arena_alloc(o->a, (n + 1) * sizeof(ulong));

    if (n != 0 && k % 64 != 0)
        up &= (mpn_rshift(z, x + w, n, k % 64) != 0 || !flint_mpn_zero_p(x, w));
    else
    {
        flint_mpn_copyi(z, x + FLINT_MIN(w, xn), n);
        up &= !flint_mpn_zero_p(x, FLINT_MIN(w, xn));
    }
    z[n] = 0;
    if (up)
        z[n] = (n == 0) ? 1 : mpn_add_1(z, z, n, 1);
    *r = z;
    return _normal(z, n + 1);
}

static slong
_range_shl(nn_ptr * r, slp_words_ctx_struct * o, nn_srcptr x, slong xn, slong k)
{
    slong w = k / 64;
    nn_ptr z = _slp_arena_alloc(o->a, (xn + w + 1) * sizeof(ulong));

    flint_mpn_zero(z, w);
    z[xn + w] = 0;
    if (xn != 0 && k % 64 != 0)
        z[xn + w] = mpn_lshift(z + w, x, xn, k % 64);
    else
        flint_mpn_copyi(z + w, x, xn);
    *r = z;
    return _normal(z, xn + w + 1);
}

void
_slp_words_shl(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong k, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t;
    slong w = k / 64, i;
    slp_val xt = _extension(o, x, m - w), last = o->zero, up, down;

    _new(&t, o, m);
    slp_fit_length(q, 3 * m, 3 * m + 2, 0);
    up = slp_const_z64(q, k % 64);
    down = slp_const_z64(q, 64 - k % 64);
    for (i = 0; i < m; i++)
    {
        slp_val a = (i < w) ? o->zero : (i - w < x->nr) ? x->limb[i - w] : xt;

        t.limb[i] = a;
        if (k % 64 != 0 && i >= w)
        {
            t.limb[i] = slp_mul_2exp(q, a, up);
            if (i > w)
                t.limb[i] = slp_or(q, t.limb[i], slp_div_2exp(q, last, down));
        }
        last = a;
    }
    t.neg_nr = _range_shl(&t.neg, o, x->neg, x->neg_nr, k);
    t.pos_nr = _range_shl(&t.pos, o, x->pos, x->pos_nr, k);
    *r = t;
}

void
_slp_words_shr(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, slong k, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t;
    slong w = k / 64, i;
    slp_val xt = _extension(o, x, w + m + (k % 64 != 0)), up, down;

    _new(&t, o, m);
    slp_fit_length(q, 3 * m, 3 * m + 2, 0);
    down = slp_const_z64(q, k % 64);
    up = slp_const_z64(q, 64 - k % 64);
    for (i = 0; i < m; i++)
    {
        slp_val a = (i + w < x->nr) ? x->limb[i + w] : xt, b = (i + w + 1 < x->nr) ? x->limb[i + w + 1] : xt;

        t.limb[i] = a;
        if (k % 64 != 0)
        {
            t.limb[i] = slp_div_2exp(q, a, down);
            if (b != o->zero)
                t.limb[i] = slp_or(q, t.limb[i], slp_mul_2exp(q, b, up));
        }
    }
    t.neg_nr = _range_shr(&t.neg, o, x->neg, x->neg_nr, k, 1);
    t.pos_nr = _range_shr(&t.pos, o, x->pos, x->pos_nr, k, 0);
    *r = t;
}

/* x = x_1 2^(64 k) + x_0, 0 <= x_0 < 2^(64 k): x_0 is reduced limb by limb, each time by the
 * multiple of n that makes the lowest one 0, which leaves at most n; then x_1 is added, in
 * one chain of carries. */
void
_slp_words_redc(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, nn_srcptr n, slong k, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t, h, c;
    slp_val ninv, xt = _extension(o, x, k);
    slp_val * l = _slp_arena_alloc(o->a, (k + 1) * sizeof(slp_val));
    ulong inv = n[0];
    slong i, j;

    FLINT_ASSERT((n[0] & 1) && x->nr >= _slp_words_size(x));

    /* -1 / n modulo 2^64: n itself is 1 / n modulo 8, and each step doubles the bits */
    for (i = 0; i < 5; i++)
        inv *= 2 - n[0] * inv;
    inv = -inv;

    for (i = 0; i < k; i++)
        l[i] = (i < x->nr) ? x->limb[i] : xt;
    _slp_words_const(&c, o, n, k);
    slp_fit_length(q, 0, 1, 0);
    ninv = slp_const_main(q, &inv);
    for (i = 0; i < k; i++)
    {
        slp_val u, lo, no, b = o->none, d = o->none, * hi = _slp_arena_alloc(o->a, k * sizeof(slp_val));

        /* l = (l + u c) / 2^64, by a chain of the low words and one of the high ones, which
           leaves k limbs: less than (2^(64 k) + (2^64 - 1) 2^(64 k)) / 2^64 */
        slp_fit_length(q, 3 * k + 2, 6 * k + 3, 0);
        u = slp_mul(q, l[0], ninv);
        for (j = 0; j < k; j++)
        {
            slp_mulfull(q, &lo, hi + j, u, (j < c.nr) ? c.limb[j] : o->zero);
            slp_adc(q, &l[j], &b, l[j], lo, b);
        }
        slp_adc(q, &l[k], &no, o->zero, o->zero, b);
        for (j = 0; j < k; j++)
            slp_adc(q, &l[j], &d, l[j + 1], hi[j], d);
    }
    /* (at most (2^(64 k) - 1) (n + 1) / 2^(64 k) < n + 1) */
    _slp_words_set(&t, o, l, k, NULL, 0, n, k);

    _slp_words_shr(&h, o, x, 64 * k, FLINT_MAX(x->nr - k, 1));
    _slp_words_add(r, o, &h, &t, m);
}

void
_slp_words_correct(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, nn_srcptr y, slong yn, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t, d, c;
    slong n = _slp_words_size(x), k;
    slp_val b = o->none;
    nn_ptr z;

    yn = _normal(y, yn);
    FLINT_ASSERT(yn != 0 && x->neg_nr == 0 && x->nr >= n);

    /* (it never is so great) */
    if (x->pos_nr < yn || (x->pos_nr == yn && mpn_cmp(x->pos, y, yn) < 0))
    {
        slp_words_struct zero;

        t = *x;
        if (m > x->nr)
        {
            _slp_words_const(&zero, o, NULL, 0);
            _slp_words_add(&t, o, x, &zero, m);
        }
        t.nr = m;
        *r = t;
        return;
    }

    _slp_words_const(&c, o, y, yn);
    _new(&d, o, n);
    slp_fit_length(q, n + FLINT_MIN(m, n), 2 * n + FLINT_MIN(m, n), 0);
    for (k = 0; k < n; k++)
        slp_sbb(q, &d.limb[k], &b, x->limb[k], (k < yn) ? c.limb[k] : o->zero, b);
    _new(&t, o, m);
    for (k = 0; k < m; k++)
        t.limb[k] = (k < n) ? slp_sel(q, b, x->limb[k], d.limb[k]) : o->zero;

    /* less than y, or what is left of the most */
    t.neg = _slp_arena_alloc(o->a, sizeof(ulong));
    t.neg_nr = 0;
    t.pos = _slp_arena_alloc(o->a, x->pos_nr * sizeof(ulong));
    mpn_sub(t.pos, x->pos, x->pos_nr, y, yn);
    t.pos_nr = _normal(t.pos, x->pos_nr);
    z = _slp_arena_alloc(o->a, yn * sizeof(ulong));
    mpn_sub_1(z, y, yn, 1);
    _range_max(&t.pos, &t.pos_nr, z, _normal(z, yn));
    *r = t;
}

void
_slp_words_submod(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y,
        nn_srcptr n, slong nn, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t, c;
    slp_val b = o->none, e = o->none, * d = _slp_arena_alloc(o->a, FLINT_MAX(FLINT_MAX(x->nr, y->nr), m) * sizeof(slp_val));
    slong l = FLINT_MAX(FLINT_MAX(x->nr, y->nr), m), k;
    nn_ptr z;

    nn = _normal(n, nn);
    FLINT_ASSERT(x->neg_nr == 0 && x->nr >= _slp_words_size(x));
    FLINT_ASSERT(y->neg_nr == 0 && y->nr >= _slp_words_size(y));
    /* (y <= n) */
    FLINT_ASSERT(nn <= m && (y->pos_nr < nn || (y->pos_nr == nn && mpn_cmp(y->pos, n, nn) <= 0)));

    _slp_words_const(&c, o, n, nn);
    _new(&t, o, m);
    slp_fit_length(q, l + 2 * m, 2 * l + 3 * m, 0);
    for (k = 0; k < l; k++)
        slp_sbb(q, &d[k], &b, (k < x->nr) ? x->limb[k] : o->zero, (k < y->nr) ? y->limb[k] : o->zero, b);
    for (k = 0; k < m; k++)
        slp_adc(q, &t.limb[k], &e, d[k], (k < nn) ? c.limb[k] : o->zero, e);
    for (k = 0; k < m; k++)
        t.limb[k] = slp_sel(q, b, t.limb[k], d[k]);

    /* at most x, or less than n */
    t.neg = _slp_arena_alloc(o->a, sizeof(ulong));
    t.neg_nr = 0;
    t.pos = x->pos;
    t.pos_nr = x->pos_nr;
    z = _slp_arena_alloc(o->a, nn * sizeof(ulong));
    mpn_sub_1(z, n, nn, 1);
    _range_max(&t.pos, &t.pos_nr, z, _normal(z, nn));
    *r = t;
}
