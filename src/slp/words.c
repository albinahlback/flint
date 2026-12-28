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
    slp_val c = o->none, xt = _extension(o, x, m), yt = _extension(o, y, m);
    slong k;

    /* (r may be x or y) */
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
    t.neg_nr = _range_add(&t.neg, o, x->neg, x->neg_nr, sub ? y->pos : y->neg, sub ? y->pos_nr : y->neg_nr);
    t.pos_nr = _range_add(&t.pos, o, x->pos, x->pos_nr, sub ? y->neg : y->pos, sub ? y->neg_nr : y->pos_nr);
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

void
_slp_words_mul(slp_words_struct * r, slp_words_ctx_struct * o, const slp_words_struct * x, const slp_words_struct * y, slong m)
{
    slp_ptr q = o->q;
    slp_words_struct t;
    /* (two's complement is right mod 2^(64 m) with all the limbs to there) */
    slong xn = (x->neg_nr == 0) ? FLINT_MIN(x->nr, m) : m, yn = (y->neg_nr == 0) ? FLINT_MIN(y->nr, m) : m, i, j, k;
    slp_val xt, yt;
    nn_ptr z;

    /* (an operand not known to fit is only right mod 2^(64 nr)) */
    FLINT_ASSERT(m <= x->nr || x->nr >= _slp_words_size(x));
    FLINT_ASSERT(m <= y->nr || y->nr >= _slp_words_size(y));
    xt = _extension(o, x, xn);
    yt = _extension(o, y, yn);

    _new(&t, o, m);
    for (k = 0; k < m; k++)
        t.limb[k] = o->zero;
    for (i = 0; i < yn; i++)
    {
        slp_val b = (i < y->nr) ? y->limb[i] : yt, c = o->zero;

        for (j = 0; j < xn && i + j < m; j++)
        {
            slp_val a = (j < x->nr) ? x->limb[j] : xt;

            if (i + j < m - 1)
                _muladd(o, &c, &t.limb[i + j], a, b, t.limb[i + j], c);
            else
            {
                /* (of the last limb only what is below 2^64) */
                slp_fit_length(q, 3, 3, 0);
                t.limb[m - 1] = slp_add(q, slp_add(q, t.limb[m - 1], c), slp_mul(q, a, b));
            }
        }
        if (i + xn < m)
            t.limb[i + xn] = c;
    }

    t.neg_nr = _range_mul(&t.neg, o, x->neg, x->neg_nr, y->pos, y->pos_nr);
    k = _range_mul(&z, o, x->pos, x->pos_nr, y->neg, y->neg_nr);
    _range_max(&t.neg, &t.neg_nr, z, k);
    t.pos_nr = _range_mul(&t.pos, o, x->pos, x->pos_nr, y->pos, y->pos_nr);
    k = _range_mul(&z, o, x->neg, x->neg_nr, y->neg, y->neg_nr);
    _range_max(&t.pos, &t.pos_nr, z, k);
    *r = t;
}
