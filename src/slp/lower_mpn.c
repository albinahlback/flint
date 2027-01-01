/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "fmpz.h"
#include "fmpz_vec.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"
#include "jit.h"

/* Programs over Z/nZ, n of k > 1 limbs, as programs over limbs, by the integers of
 * words.c.
 *
 * In memory and as arguments, values are in [0, n) and k limbs.
 * Between instructions, products and sums may be wide: any integer known to be in some
 * range, of as many limbs as that takes, if all that use them are sums in the same block.
 * Which are is chosen by _choose.
 *
 * So may the arguments and results of a function be, each one for all calls of it: arguments that
 * it does nothing with but to add to them, for the least range that has what all calls give; and
 * a result, which a caller that does not only add to it reduces.  What a result may be is known for
 * each call, from what that gives (see _steps).
 *
 * A sum that a loop carries may be wide too, c -> c + d with d in a known range [-a, b]: after at
 * most T iterations it is in the range of what it began as and [-T a, T b].  Where the count of
 * the loop is not known, T = 2^63, which takes a limb more at most.
 *
 * Reduction is by correction, x - 2^j n if that is not negative, where x is known to be less
 * than a few n, and else Barrett's: with t limbs that hold floor(x / 2^e),
 *
 *     h = floor(x / 2^e),  v = floor(2^(e + 64 t) / n),  u = floor(h v / 2^(64 t)),
 *
 * u is floor(x / n) or a little less, so that x - u n is known from its low limbs.  How
 * much less follows from the greatest x can be, and from that how it is corrected.  For
 * n = 2^b it is the low bits.
 *
 * Barrett's is long, so where calls are wanted, it is made a function where it occurs twice or more
 * for x of as many limbs, one for all of these: for the least range that has all of theirs.  To know
 * them, the program is lowered once without such functions.
 *
 * With SLP_MPN_REDC, what is in [0, n) is held in Montgomery's form between instructions: a is a R mod n,
 * R = 2^(64 k).  A wide value then is a R^w for one of these weights w:
 *
 *   - 1 for sums of reduced ones, and products by constants of one limb, which stay as they are; it is
 *     reduced as above;
 *   - 2 for other products and sums with these, in which a term of weight 1 is shifted by k limbs;
 *     it is reduced by _slp_words_redc, and then as above, which mostly is one correction.
 *
 * What is loaded is multiplied by R^2 mod n and reduced, and what is stored is reduced once
 * more, but for arrays that are in that form in memory too.  Arguments and results of functions are
 * in that form.  What a loop carries, and a wide argument, has the greatest weight of all that it is made of (see _weights).  (Without SLP_MPN_REDC all weights are 1,
 * with R = 1.) */

/* At most this many n are taken away by corrections alone. */
#define MAX_CORRECT 4

/* The reductions of integers of some number of limbs, which is less than MAX_RED, and some weight. */
#define MAX_RED 64

typedef struct
{
    slong nr;                   /* how many there are */
    slp_words_struct range;     /* one that has the ranges of all (no limbs, but how many) */
    slp_func func;              /* the function that does them, or SLP_NONE */
}
_red_struct;

/* The program or the body of a function, and what is chosen for it. */
typedef struct
{
    slp_srcptr p;
    uint8_t * late;             /* by value of p: it is wide */
    uint8_t * weight;           /* and then its weight */
    uint8_t * barred;           /* it may not be: one that a loop carries, or an argument */
    slp_words_struct ** step;   /* of one that a loop carries: the range of what an iteration
                                   adds to it (no limbs) */
    slong * node;               /* that of _cut, or -1 */
    double times;               /* how often it is expected to run */
    slp_words_struct * got;     /* of one that a call returns wide: what that may return */
    /* of a function, by argument: the range of a wide one over all calls, and as many limbs (but
       none here), and that of the last call that _steps saw */
    slp_words_struct * in, * last_in;
    /* and by result */
    slong nr_out;
    const uint32_t * out;       /* the value returned */
    uint8_t * out_late, * out_barred;
    slong * out_node;
    slp_words_struct * range, * last_out;   /* as in and last_in */
    int seen;                   /* _steps saw a call */
}
_prog_struct;

typedef struct
{
    slp_words_ctx_struct w;
    slp_ptr q;
    slp_srcptr p;
    _prog_struct * prog;        /* by function, and last the program */
    slong nr_prog;
    const _prog_struct * cur;   /* that of p */
    _red_struct * red;          /* by the limbs of what is reduced, those of weight 2
                                   after all others, or NULL for no functions */
    int noting;                 /* red is being made */
    slong nr_red;               /* the functions made for them, before those of p */
    slong work;                 /* the instructions that _steps saw */
    slp_arena_ptr a;
    slong k;                    /* limbs of n */
    nn_srcptr n;
    nn_ptr top;                 /* n - 1 */
    slong bits;                 /* n <= 2^bits, least */
    int mask;                   /* n = 2^bits */
    int redc;                   /* Montgomery's form */
    nn_srcptr rr;               /* and then R^2 mod n */
    const uint8_t * weight;     /* and then its weight */
    const uint8_t * late;       /* by value of p: it is wide */
    slp_words_struct ** wide;   /* and then what it is */
    slp_words_struct ** step;   /* as above */
    slp_val ** limb;            /* by value of p of type MAIN: its k limbs */
    slp_val ** plain;           /* and those not in Montgomery's form, if known, or NULL */
    slp_val * map;              /* and of another type: its value in q */
    uint32_t * ins;             /* by instruction of p that begins a block: that in q */
}
slp_lower_mpn_struct;

/* Residues *******************************************************************/

static slp_val *
_new(slp_lower_mpn_struct * o)
{
    return _slp_arena_alloc(o->a, o->k * sizeof(slp_val));
}

/* The constant v of p, of type MAIN, not in Montgomery's form. */
static nn_srcptr
_plain_const(slp_srcptr p, slp_val v)
{
    FLINT_ASSERT(p->vals[v].kind == SLP_VAL_CONST);
    return GR_ENTRY(p->cst, p->vals[v].aux, p->ctx->sizeof_elem);
}

/* x R^w mod n */
static nn_srcptr
_to_form(slp_lower_mpn_struct * o, nn_srcptr x, int w)
{
    nn_ptr r = _slp_arena_alloc(o->a, o->k * sizeof(ulong));

    GR_MUST_SUCCEED(gr_mul_2exp_si(r, x, 64 * o->k * w, o->p->ctx));
    return r;
}

/* and as it is held */
static nn_srcptr
_const(slp_lower_mpn_struct * o, slp_srcptr p, slp_val v)
{
    return o->redc ? _to_form(o, _plain_const(p, v), 1) : _plain_const(p, v);
}

static slp_val *
_const_limbs(slp_lower_mpn_struct * o, nn_srcptr c)
{
    slp_words_struct x;
    slp_val * r = _new(o);
    slong j;

    _slp_words_const(&x, &o->w, c, o->k);
    for (j = 0; j < o->k; j++)
        r[j] = (j < x.nr) ? x.limb[j] : o->w.zero;
    return r;
}

/* The limbs of the value v of p, of type MAIN. */
static slp_val *
_limbs(slp_lower_mpn_struct * o, slp_val v)
{
    FLINT_ASSERT(!o->late[v]);
    if (o->limb[v] == NULL)
        o->limb[v] = _const_limbs(o, _const(o, o->p, v));
    return o->limb[v];
}

static int
_weight(const slp_lower_mpn_struct * o, slp_val v)
{
    return o->late[v] ? o->weight[v] : 1;
}

/* v as an integer, whose range is known. */
static void
_get(slp_words_struct * x, slp_lower_mpn_struct * o, slp_val v)
{
    slp_srcptr p = o->p;

    /* (a constant is known to be no more than it is) */
    if (o->late[v])
        *x = *o->wide[v];
    else if (p->vals[v].kind == SLP_VAL_CONST)
        _slp_words_set(x, &o->w, _limbs(o, v), o->k, NULL, 0, _const(o, p, v), o->k);
    else
        _slp_words_set(x, &o->w, _limbs(o, v), o->k, NULL, 0, o->top, o->k);
}

/* What v of p, of another type or none, is in q. */
static slp_val
_map(slp_lower_mpn_struct * o, uint32_t v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = o->p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST && info->type != SLP_MAIN);
    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) o->p->cst64[info->aux]);
    else
        o->map[v] = slp_const_carry(o->q, (int) o->p->cst64[info->aux]);
    return o->map[v];
}

/* Reduction ******************************************************************/

/* x, of which this is known otherwise, is in [-neg, pos] */
static void
_range(slp_words_struct * x, slp_lower_mpn_struct * o, const fmpz_t neg, const fmpz_t pos)
{
    x->neg_nr = fmpz_size(neg);
    x->pos_nr = fmpz_size(pos);
    x->neg = _slp_arena_alloc(o->a, (x->neg_nr + 1) * sizeof(ulong));
    x->pos = _slp_arena_alloc(o->a, (x->pos_nr + 1) * sizeof(ulong));
    if (x->neg_nr != 0)
        fmpz_get_ui_array(x->neg, x->neg_nr, neg);
    if (x->pos_nr != 0)
        fmpz_get_ui_array(x->pos, x->pos_nr, pos);
}

/* and in [0, top] */
static void
_known(slp_words_struct * x, slp_lower_mpn_struct * o, const fmpz_t top)
{
    fmpz_t zero;

    fmpz_init(zero);
    _range(x, o, zero, top);
    fmpz_clear(zero);
}

static void
_most(fmpz_t r, const slp_words_struct * x)
{
    if (x->pos_nr == 0)
        fmpz_zero(r);
    else
        fmpz_set_ui_array(r, x->pos, x->pos_nr);
}

static void
_least(fmpz_t r, const slp_words_struct * x)
{
    if (x->neg_nr == 0)
        fmpz_zero(r);
    else
        fmpz_set_ui_array(r, x->neg, x->neg_nr);
}

/* r = x mod 2^bits, as k limbs */
static void
_low_bits(slp_val * r, slp_lower_mpn_struct * o, const slp_words_struct * x)
{
    slong j, nr = (o->bits + 63) / 64;
    ulong m = UWORD_MAX >> (64 * nr - o->bits);

    FLINT_ASSERT(x->nr >= nr);
    slp_fit_length(o->q, 1, 2, 0);
    for (j = 0; j < o->k; j++)
        r[j] = (j < nr) ? x->limb[j] : o->w.zero;
    if (m != UWORD_MAX)
        r[nr - 1] = slp_and(o->q, r[nr - 1], slp_const_main(o->q, &m));
}

/* The limbs of the quotient that _barrett would use for x in [0, top]. */
static slong
_quotient_limbs(const slp_lower_mpn_struct * o, const fmpz_t top)
{
    return FLINT_MAX(((slong) fmpz_bits(top) - o->bits + 63) / 64, 1);
}

/* x in [0, top], top >= MAX_CORRECT n, to the least that one product by the inverse of n
 * makes of it (see above). */
static void
_barrett(slp_words_struct * x, slp_lower_mpn_struct * o, const fmpz_t top, const fmpz_t n)
{
    slp_words_struct h, v, u, c;
    fmpz_t f, g, most;
    slong t, e, m, nr, miss;
    nn_ptr z;

    fmpz_init(f);
    fmpz_init(g);
    fmpz_init(most);

    /* the limbs that x / 2^bits needs, and the least e for which x / 2^e has no more */
    t = _quotient_limbs(o, top);
    e = FLINT_MAX((slong) fmpz_bits(top) - 64 * t, 0);

    fmpz_one(f);
    fmpz_mul_2exp(f, f, e + 64 * t);
    fmpz_fdiv_q(f, f, n);
    nr = fmpz_size(f);
    z = _slp_arena_alloc(o->a, nr * sizeof(ulong));
    fmpz_get_ui_array(z, nr, f);
    _slp_words_const(&v, &o->w, z, nr);
    _slp_words_shr(&h, &o->w, x, e, t);
    /* (u may need a limb more than h) */
    fmpz_fdiv_q(f, top, n);
    miss = _slp_words_mulhi(&u, NULL, &o->w, &h, &v, t, fmpz_size(f));
    _known(&u, o, f);

    /* x / n = h v / 2^(64 t) + a + b, with a < 2^e / n for the bits of x not in h, and b < h /
       2^(64 t) for what v is less than it was, and u > h v / 2^(64 t) - 1 - miss / 2^64.  So x
       - u n < 2^e + n h / 2^(64 t) + n + n miss / 2^64. */
    fmpz_one(most);
    fmpz_mul_2exp(most, most, e);
    fmpz_add(most, most, n);
    fmpz_fdiv_q_2exp(f, top, e);
    fmpz_mul(f, f, n);
    fmpz_cdiv_q_2exp(f, f, 64 * t);
    fmpz_add(most, most, f);
    fmpz_mul_si(g, n, miss);
    fmpz_cdiv_q_2exp(g, g, 64);
    fmpz_add(most, most, g);
    fmpz_sub_ui(most, most, 1);
    if (fmpz_cmp(top, most) < 0)
        fmpz_set(most, top);

    m = fmpz_size(most);
    _slp_words_const(&c, &o->w, o->n, o->k);
    _slp_words_mul(&u, &o->w, &u, &c, m);
    _slp_words_sub(x, &o->w, x, &u, m);
    _known(x, o, most);

    fmpz_clear(f);
    fmpz_clear(g);
    fmpz_clear(most);
}

/* r = c n 2^(64 j), the least that is no less than x, with j as great as it can be with r not
 * much more than x (so that only the limbs from j on have to be added or subtracted) */
static nn_ptr
_multiple(fmpz_t r, slong * nr, slp_lower_mpn_struct * o, const fmpz_t x, const fmpz_t n)
{
    slong j = FLINT_MAX(((slong) fmpz_bits(x) - o->bits - 5) / 64, 0);
    fmpz_t t;
    nn_ptr z;

    fmpz_init(t);
    fmpz_mul_2exp(t, n, 64 * j);
    fmpz_cdiv_q(r, x, t);
    fmpz_mul(r, r, t);
    fmpz_clear(t);
    *nr = fmpz_size(r);
    z = _slp_arena_alloc(o->a, *nr * sizeof(ulong));
    fmpz_get_ui_array(z, *nr, r);
    return z;
}

/* x in [0, top] corrected once or twice, if it then takes a shorter quotient. */
static void
_shorten(slp_words_struct * x, slp_lower_mpn_struct * o, const fmpz_t n)
{
    slp_words_struct y = *x;
    fmpz_t top, f, g;
    nn_ptr z[2];
    slong nr[2], t;
    int i, k;

    fmpz_init(top);
    fmpz_init(f);
    fmpz_init(g);
    _most(top, x);
    t = _quotient_limbs(o, top);
    for (k = 0; k < 2 && _quotient_limbs(o, top) == t; k++)
    {
        /* by about half of the most, which leaves the greater of the rest and what is below that */
        fmpz_cdiv_q_2exp(f, top, 1);
        z[k] = _multiple(g, nr + k, o, f, n);
        fmpz_sub(top, top, g);
        fmpz_sub_ui(g, g, 1);
        if (fmpz_cmp(top, g) < 0)
            fmpz_set(top, g);
    }
    if (_quotient_limbs(o, top) < t)
    {
        for (i = 0; i < k; i++)
            _slp_words_correct(&y, &o->w, &y, z[i], nr[i], FLINT_MIN(y.nr, _slp_words_size(&y)));
        *x = y;
    }
    fmpz_clear(top);
    fmpz_clear(f);
    fmpz_clear(g);
}

/* Appends an op with these slots, whose results are of types type (one value each); returns
 * the first. */
static slp_val
_put(slp_lower_mpn_struct * o, int op, int flags, const uint32_t * t, slong nr_in, slong nr, const uint8_t * type, slong nr_out)
{
    slp_ptr q = o->q;
    slp_ins_ptr out;
    slp_val res = (nr_out == 0) ? SLP_NONE : (slp_val) q->nr_vals;
    uint32_t * u;
    slong k;

    slp_fit_length(q, 1, nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = op;
    out->flags = flags;
    out->nr_in = nr_in;
    out->nr_out = nr_out;
    out->out0 = res;
    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];
    for (k = 0; k < nr_out; k++)
    {
        slp_val_info_ptr info = q->vals + q->nr_vals++;

        info->type = type[k];
        info->kind = SLP_VAL_INS;
        info->lanes = 1;
        info->aux = q->nr_ins;
    }
    q->nr_ins++;
    return res;
}

/* x, known to fit m limbs, with those */
static void
_extend(slp_words_struct * x, slp_lower_mpn_struct * o, slong m)
{
    slp_words_struct zero;

    /* (what its limbs may hold can be more than it is: see _carry) */
    if (x->nr >= m)
    {
        x->nr = m;
        return;
    }
    _slp_words_const(&zero, &o->w, NULL, 0);
    _slp_words_add(x, &o->w, x, &zero, m);
}

/* Notes that x, of weight w, is to be reduced by more than corrections, in red. */
static void
_note(slp_lower_mpn_struct * o, const slp_words_struct * x, int w)
{
    slong nr = _slp_words_size(x);
    _red_struct * R;
    fmpz_t neg, pos, f;

    if (nr >= MAX_RED)
        return;
    R = o->red + nr + (w - 1) * MAX_RED;
    fmpz_init(neg);
    fmpz_init(pos);
    fmpz_init(f);
    _least(neg, x);
    _most(pos, x);
    if (R->nr++ != 0)
    {
        _least(f, &R->range);
        if (fmpz_cmp(neg, f) < 0)
            fmpz_set(neg, f);
        _most(f, &R->range);
        if (fmpz_cmp(pos, f) < 0)
            fmpz_set(pos, f);
    }
    _range(&R->range, o, neg, pos);
    /* (one more if some have the top bit and others a sign) */
    R->range.nr = _slp_words_size(&R->range);
    R->range.limb = NULL;
    fmpz_clear(neg);
    fmpz_clear(pos);
    fmpz_clear(f);
}

/* Sets r to x reduced by a call of the function for that; returns 0 if there is none. */
static int
_reduce_call(slp_val * r, slp_lower_mpn_struct * o, const slp_words_struct * y, int w)
{
    slong nr = _slp_words_size(y), j;
    const _red_struct * R;
    slp_words_struct x = *y;
    uint32_t t[MAX_RED + 2];
    uint8_t type[MPN_MOD_MAX_LIMBS];
    slp_val v;

    if (nr >= MAX_RED || (R = o->red + nr + (w - 1) * MAX_RED)->func == SLP_NONE)
        return 0;
    _extend(&x, o, R->range.nr);
    for (j = 0; j < x.nr; j++)
        t[j] = x.limb[j];
    t[x.nr] = R->func;
    for (j = 0; j < o->k; j++)
        type[j] = SLP_MAIN;
    v = _put(o, SLP_OP_CALL, 0, t, x.nr, x.nr + 1, type, o->k);
    for (j = 0; j < o->k; j++)
        r[j] = v + j;
    return 1;
}

/* x of weight w that fits its limbs, reduced to k limbs in [0, n), and to weight w - 1 if that is 2 */
static slp_val *
_reduce(slp_lower_mpn_struct * o, const slp_words_struct * y, int w)
{
    slp_words_struct x = *y;
    slp_val * r = _new(o);
    fmpz_t top, n, f;
    slong j, nr = 0;
    nn_ptr z = NULL;

    if (o->mask)
    {
        _low_bits(r, o, &x);
        return r;
    }

    fmpz_init(top);
    fmpz_init(n);
    fmpz_init(f);
    fmpz_set_ui_array(n, o->n, o->k);

    if (w == 2)
    {
        if (o->noting)
            _note(o, &x, w);
        else if (o->red != NULL && _reduce_call(r, o, &x, w))
            goto done;
        /* (x + u n) / R < n for x < n, as u < R */
        _most(top, &x);
        _slp_words_redc(&x, &o->w, &x, o->n, o->k, 0);
        if (y->neg_nr == 0 && fmpz_cmp(top, n) < 0)
        {
            fmpz_sub_ui(top, n, 1);
            _known(&x, o, top);
        }
    }

    _most(top, &x);
    if (x.neg_nr != 0)
    {
        /* a multiple of n on top, for it to be no less than 0 */
        fmpz_set_ui_array(f, x.neg, x.neg_nr);
        z = _multiple(f, &nr, o, f, n);
        fmpz_add(top, top, f);
    }
    fmpz_mul_ui(f, n, MAX_CORRECT);
    if (w == 1 && o->red != NULL && fmpz_cmp(top, f) >= 0)
    {
        if (o->noting)
            _note(o, &x, w);
        else if (_reduce_call(r, o, &x, w))
            goto done;
    }

    if (x.neg_nr != 0)
    {
        slp_words_struct c;

        _slp_words_const(&c, &o->w, z, nr);
        _slp_words_add(&x, &o->w, &x, &c, fmpz_size(top));
        _known(&x, o, top);
    }

    if (fmpz_cmp(top, f) >= 0)
    {
        _shorten(&x, o, n);
        _most(top, &x);
        _barrett(&x, o, top, n);
    }

    while (_most(top, &x), fmpz_cmp(top, n) >= 0)
    {
        /* the greatest 2^j n that x may be */
        fmpz_fdiv_q(f, top, n);
        fmpz_mul_2exp(f, n, fmpz_bits(f) - 1);
        nr = fmpz_size(f);
        z = _slp_arena_alloc(o->a, nr * sizeof(ulong));
        fmpz_get_ui_array(z, nr, f);
        _slp_words_correct(&x, &o->w, &x, z, nr, nr);
    }

    for (j = 0; j < o->k; j++)
        r[j] = (j < x.nr) ? x.limb[j] : o->w.zero;

done:
    fmpz_clear(top);
    fmpz_clear(n);
    fmpz_clear(f);
    return r;
}

/* Instructions ***************************************************************/

/* x, k limbs in [0, n), in Montgomery's form, if that is used. */
static slp_val *
_enter(slp_lower_mpn_struct * o, slp_val * x)
{
    slp_words_struct a, c;

    if (!o->redc)
        return x;
    _slp_words_set(&a, &o->w, x, o->k, NULL, 0, o->top, o->k);
    _slp_words_const(&c, &o->w, o->rr, o->k);
    _slp_words_mul(&a, &o->w, &a, &c, 0);
    return _reduce(o, &a, 2);
}

/* The limbs of v of p, not in that form. */
static const slp_val *
_leave(slp_lower_mpn_struct * o, slp_val v)
{
    slp_words_struct x;

    if (!o->redc)
        return _limbs(o, v);
    if (o->plain[v] != NULL)
        return o->plain[v];
    if (o->p->vals[v].kind == SLP_VAL_CONST)
        return o->plain[v] = _const_limbs(o, _plain_const(o->p, v));
    _get(&x, o, v);
    return _reduce(o, &x, 2);
}

/* x of weight v made to have weight w, which is no less */
static void
_raise(slp_lower_mpn_struct * o, slp_words_struct * x, int v, int w)
{
    FLINT_ASSERT(v <= w);
    if (v < w)
        _slp_words_shl(x, &o->w, x, 64 * o->k, _slp_words_size(x) + o->k);
}

/* x of weight *v and y of weight w made to have the same, the greater, which *v is set to */
static void
_align(slp_lower_mpn_struct * o, slp_words_struct * x, int * v, slp_words_struct * y, int w)
{
    int u = FLINT_MAX(*v, w);

    _raise(o, x, *v, u);
    _raise(o, y, w, u);
    *v = u;
}

/* The result x, of weight w, of the op that makes r, in range: as it is if r is wide, or reduced. */
static void
_done(slp_lower_mpn_struct * o, slp_val r, const slp_words_struct * x, int w)
{
    if (o->late[r])
    {
        FLINT_ASSERT(o->weight[r] == w);
        o->wide[r] = _slp_arena_alloc(o->a, sizeof(slp_words_struct));
        *o->wide[r] = *x;
    }
    else
        o->limb[r] = _reduce(o, x, w);
}

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The most iterations of the loop that ins begins. */
static void
_trips(fmpz_t r, slp_srcptr p, slp_ins_srcptr ins)
{
    slp_val n = _slots(p, ins)[0];

    if (p->vals[n].kind == SLP_VAL_CONST)
        fmpz_set_ui(r, FLINT_MAX((int64_t) p->cst64[p->vals[n].aux], 0));
    else
        fmpz_set_ui(r, UWORD(1) << 63);
}

/* The range of the wide value c that the loop of ins carries, from the x that it begins as, and
 * so its limbs. */
static void
_carry(slp_lower_mpn_struct * o, slp_ins_srcptr ins, slp_val c, const slp_words_struct * x)
{
    slp_words_struct * w = _slp_arena_alloc(o->a, sizeof(slp_words_struct));
    fmpz_t n, f, neg, pos;

    fmpz_init(n);
    fmpz_init(f);
    fmpz_init(neg);
    fmpz_init(pos);
    _trips(n, o->p, ins);
    _least(neg, x);
    _least(f, o->step[c]);
    fmpz_addmul(neg, f, n);
    _most(pos, x);
    _most(f, o->step[c]);
    fmpz_addmul(pos, f, n);
    _range(w, o, neg, pos);
    w->nr = _slp_words_size(w);
    w->limb = _slp_arena_alloc(o->a, w->nr * sizeof(slp_val));
    o->wide[c] = w;
    fmpz_clear(n);
    fmpz_clear(f);
    fmpz_clear(neg);
    fmpz_clear(pos);
}

/* The argument k of g, a function, if it is wide, or SLP_NONE. */
static slp_val
_wide_arg(const _prog_struct * g, slong k)
{
    slp_srcptr p = g->p;

    return (k < p->nr_args && p->vals[p->args[k].idx].type == SLP_MAIN && g->late[p->args[k].idx]) ? p->args[k].idx : SLP_NONE;
}

/* The range that the value in slot k of ins is given in, if it is wide outside of the program too:
 * in a RETURN of a function, or a CALL.  NULL if that is reduced, or there is none. */
static const slp_words_struct *
_given(const slp_lower_mpn_struct * o, slp_ins_srcptr ins, slong k)
{
    const _prog_struct * g = o->cur;

    if (ins->op == SLP_OP_RETURN)
        return (k < g->nr_out && g->out_late[k]) ? g->range + k : NULL;
    if (ins->op != SLP_OP_CALL)
        return NULL;
    g = o->prog + _slots(o->p, ins)[ins->nr_in];
    return (_wide_arg(g, k) != SLP_NONE) ? g->in + k : NULL;
}

/* The same of the result k of a CALL. */
static const slp_words_struct *
_passed(const slp_lower_mpn_struct * o, slp_ins_srcptr ins, slong k)
{
    const _prog_struct * g;

    if (ins->op != SLP_OP_CALL)
        return NULL;
    g = o->prog + _slots(o->p, ins)[ins->nr_in];
    return (k < g->nr_out && g->out_late[k]) ? g->range + k : NULL;
}

/* The weight of what _given or _passed gives. */
static int
_call_weight(const slp_lower_mpn_struct * o, slp_ins_srcptr ins, slong k, int result)
{
    const _prog_struct * g = (ins->op == SLP_OP_RETURN) ? o->cur : o->prog + _slots(o->p, ins)[ins->nr_in];

    return g->weight[(result || ins->op == SLP_OP_RETURN) ? g->out[k] : g->p->args[k].idx];
}

/* The slot k of ins, where a wide value goes on as one that is carried: that, or SLP_NONE. */
static slp_val
_carried(const slp_lower_mpn_struct * o, slp_ins_srcptr ins, slong k)
{
    slp_srcptr p = o->p;
    slp_val c;

    if (ins->op == SLP_OP_LOOP_BEGIN && k >= 1 && k < ins->nr_in)
        c = ins->out0 + k;
    else if (ins->op == SLP_OP_LOOP_END && k < ins->nr_in)
        c = _slots(p, ins)[ins->nr_in] + 1 + k;
    else
        return SLP_NONE;
    return (p->vals[c].type == SLP_MAIN && o->late[c]) ? c : SLP_NONE;
}

/* Instruction ix, each of its operands and results in Z/nZ as its limbs. */
static int
_copy(slp_lower_mpn_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    /* (UINT8_MAX at most are used, but one value more may be put before that is seen) */
    uint32_t t[2 * UINT8_MAX + 4];
    uint8_t type[2 * UINT8_MAX + 1];
    slong nr = 0, nr_in, nr_out = 0, k, j;
    slp_val r;

    for (k = 0; k < ins->nr_in; k++)
    {
        slp_val c = _carried(o, ins, k);

        if (nr >= UINT8_MAX)
            return SLP_ERR_UNSUPPORTED;
        /* (what is absent comes last: see below) */
        if (ins->op == SLP_OP_RETURN && s[k] == SLP_NONE)
            continue;
        if (c != SLP_NONE)
        {
            slp_words_struct x;
            slong m;

            _get(&x, o, s[k]);
            _raise(o, &x, _weight(o, s[k]), o->weight[c]);
            if (ins->op == SLP_OP_LOOP_BEGIN)
                _carry(o, ins, c, &x);
            m = o->wide[c]->nr;
            FLINT_ASSERT(m <= UINT8_MAX);
            _extend(&x, o, m);
            for (j = 0; j < m; j++)
                t[nr++] = x.limb[j];
        }
        else if (_given(o, ins, k) != NULL)
        {
            slp_words_struct x;

            /* (as what it was made of is known over all calls of this function, it may seem to be
               more than it is) */
            _get(&x, o, s[k]);
            _raise(o, &x, _weight(o, s[k]), _call_weight(o, ins, k, 0));
            _extend(&x, o, _given(o, ins, k)->nr);
            for (j = 0; j < x.nr; j++)
                t[nr++] = x.limb[j];
        }
        else if (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN)
        {
            const slp_val * x = _limbs(o, s[k]);

            for (j = 0; j < o->k; j++)
                t[nr++] = x[j];
        }
        else
            t[nr++] = _map(o, s[k]);
    }
    if (ins->op == SLP_OP_RETURN)
        while (nr < 2)
            t[nr++] = SLP_NONE;
    nr_in = nr;
    for (; k < slp_ins_nr_slots(ins); k++)
        t[nr++] = s[k] + ((ins->op == SLP_OP_CALL) ? o->nr_red : 0);
    /* (see _copy in lower.c) */
    if (ins->op == SLP_OP_LOOP_END)
        t[nr_in] = o->map[s[ins->nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[nr_in] = o->ins[s[ins->nr_in]];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val v = ins->out0 + k, c = _carried(o, ins, k);
        const slp_words_struct * w = _passed(o, ins, k);
        slong m = (p->vals[v].type != SLP_MAIN) ? 1 : (c != SLP_NONE) ? o->wide[c]->nr : (w != NULL) ? w->nr : o->k;

        if (nr_out >= UINT8_MAX)
            return SLP_ERR_UNSUPPORTED;
        for (j = 0; j < m; j++)
            type[nr_out++] = p->vals[v].type;
    }
    if (nr_in >= UINT8_MAX || nr_out >= UINT8_MAX)
        return SLP_ERR_UNSUPPORTED;

    o->ins[ix] = (uint32_t) o->q->nr_ins;
    r = _put(o, ins->op, ins->flags, t, nr_in, nr, type, nr_out);
    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val v = ins->out0 + k, c = _carried(o, ins, k);
        const slp_words_struct * w = _passed(o, ins, k);

        if (p->vals[v].type != SLP_MAIN)
            o->map[v] = r++;
        else if (c == SLP_NONE && w == NULL)
        {
            o->limb[v] = _new(o);
            for (j = 0; j < o->k; j++)
                o->limb[v][j] = r++;
        }
        else if (ins->op == SLP_OP_LOOP_BEGIN)
            for (j = 0; j < o->wide[c]->nr; j++)
                o->wide[c]->limb[j] = r++;
        else
        {
            slp_words_struct x = (w != NULL) ? o->cur->got[v] : *o->wide[c];

            if (w != NULL)
                x.nr = w->nr;

            /* (what is reduced here comes after all the results) */
            x.limb = _slp_arena_alloc(o->a, x.nr * sizeof(slp_val));
            for (j = 0; j < x.nr; j++)
                x.limb[j] = r++;
            _done(o, v, &x, (w != NULL) ? _call_weight(o, ins, k, 1) : o->weight[c]);
        }
    }
    return SLP_SUCCESS;
}

/* A LOAD or STORE of a residue, maybe under a condition: k of them. */
static int
_memory(slp_lower_mpn_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = _slots(o->p, ins);
    int store = (ins->op == SLP_OP_STORE || ins->op == SLP_OP_STORE_IF);
    int64_t off = (int64_t) (int32_t) s[ins->nr_in + 1] * o->k;
    int form = o->p->args[o->p->arrs[s[ins->nr_in]].arg].form;
    const slp_val * x = !store ? NULL : (form != SLP_FORM_PLAIN) ? _limbs(o, s[0]) : _leave(o, s[0]);
    slp_val * r = store ? NULL : _new(o);
    uint8_t type = SLP_MAIN;
    uint32_t t[5];
    slong j, k;

    if (off < INT32_MIN || off > INT32_MAX - o->k)
        return SLP_ERR_UNSUPPORTED;

    for (k = store; k < ins->nr_in; k++)
        t[k] = _map(o, s[k]);
    slp_fit_length(o->q, 1, 2, 0);
    t[store] = slp_mul(o->q, t[store], slp_const_z64(o->q, o->k));
    t[ins->nr_in] = s[ins->nr_in];
    for (j = 0; j < o->k; j++)
    {
        slp_val v;

        if (store)
            t[0] = x[j];
        t[ins->nr_in + 1] = (uint32_t) (int32_t) (off + j);
        v = _put(o, ins->op, ins->flags, t, ins->nr_in, ins->nr_in + 2, &type, !store);
        if (!store)
            r[j] = v;
    }
    if (!store && form != SLP_FORM_PLAIN)
        o->limb[ins->out0] = r;
    else if (!store)
    {
        o->plain[ins->out0] = r;
        o->limb[ins->out0] = _enter(o, r);
    }
    return SLP_SUCCESS;
}

/* Whether a = b */
static slp_val
_equal(slp_lower_mpn_struct * o, const slp_val * a, const slp_val * b, int ne)
{
    slp_ptr q = o->q;
    slp_val d = SLP_NONE;
    slong j;

    slp_fit_length(q, 2 * o->k, 2 * o->k, 0);
    for (j = 0; j < o->k; j++)
    {
        slp_val e = slp_xor(q, a[j], b[j]);

        d = (j == 0) ? e : slp_or(q, d, e);
    }
    return ne ? slp_ne(q, d, o->w.zero) : slp_eq(q, d, o->w.zero);
}

/* r = x + y, or x - y if sub, with x = 0 if SLP_NONE */
static void
_sum(slp_lower_mpn_struct * o, slp_val r, slp_val x, slp_val y, int sub)
{
    slp_words_struct a, b;
    /* (of 2^bits the low limbs do) */
    slong m = o->mask ? o->k : 0, j;
    int w = _weight(o, (x == SLP_NONE) ? y : x);

    if (x == SLP_NONE)
        _slp_words_const(&a, &o->w, NULL, 0);
    else
        _get(&a, o, x);
    _get(&b, o, y);

    if (sub && !o->mask && !o->late[r] && (x == SLP_NONE || !o->late[x]) && !o->late[y])
    {
        _slp_words_submod(&a, &o->w, &a, &b, o->n, o->k, o->k);
        o->limb[r] = _new(o);
        for (j = 0; j < o->k; j++)
            o->limb[r][j] = a.limb[j];
        return;
    }
    _align(o, &a, &w, &b, _weight(o, y));
    if (sub)
        _slp_words_sub(&a, &o->w, &a, &b, m);
    else
        _slp_words_add(&a, &o->w, &a, &b, m);
    _done(o, r, &a, w);
}

/* Whether v is a constant that multiplies as it is, also with SLP_MPN_REDC. */
static int
_short(const slp_lower_mpn_struct * o, slp_srcptr p, slp_val v)
{
    return o->redc && p->vals[v].kind == SLP_VAL_CONST && flint_mpn_zero_p(_plain_const(p, v) + 1, o->k - 1);
}

/* The weight of x y. */
static int
_product_weight(const slp_lower_mpn_struct * o, slp_srcptr p, slp_val x, slp_val y)
{
    return (o->redc && (x == y || !(_short(o, p, x) || _short(o, p, y)))) ? 2 : 1;
}

/* w = 2^e mod n, or 2^-e if inv, for a constant e; 0 if there is none */
static int
_power_of_2(ulong * w, slp_srcptr p, slp_val e, int inv)
{
    int64_t k;

    if (p->vals[e].kind != SLP_VAL_CONST)
        return 0;
    k = (int64_t) p->cst64[p->vals[e].aux];
    return k >= 0 && gr_one(w, p->ctx) == GR_SUCCESS
        && gr_mul_2exp_si(w, w, inv ? -(slong) k : (slong) k, p->ctx) == GR_SUCCESS;
}

/* r = x y + z (without z if that is SLP_NONE); x x if y is x */
static void
_muladd(slp_lower_mpn_struct * o, slp_val r, slp_val x, slp_val y, slp_val z)
{
    slp_words_struct a, b, c;
    slong m = o->mask ? o->k : 0;
    int w = _product_weight(o, o->p, x, y);

    if (_short(o, o->p, x))
        FLINT_SWAP(slp_val, x, y);
    _get(&a, o, x);
    _get(&b, o, y);
    if (x != y && _short(o, o->p, y))
        _slp_words_const(&b, &o->w, _plain_const(o->p, y), 1);
    if (x == y)
        _slp_words_sqr(&a, &o->w, &a, m);
    else
        _slp_words_mul(&a, &o->w, &a, &b, m);
    if (z != SLP_NONE)
    {
        _get(&c, o, z);
        _align(o, &a, &w, &c, _weight(o, z));
        _slp_words_add(&a, &o->w, &a, &c, m);
    }
    _done(o, r, &a, w);
}

/* r = x 2^e, or x 2^-e if inv, for a constant e; 0 if there is none */
static int
_mul_2exp(slp_lower_mpn_struct * o, slp_val r, slp_val x, slp_val e, int inv)
{
    ulong w[MPN_MOD_MAX_LIMBS];
    slp_words_struct a, b;
    nn_srcptr c = w;
    int long_c;

    if (!_power_of_2(w, o->p, e, inv))
        return 0;

    /* (as _muladd) */
    long_c = (o->redc && !flint_mpn_zero_p(w + 1, o->k - 1));
    if (long_c)
        c = _to_form(o, w, 1);
    _get(&a, o, x);
    _slp_words_const(&b, &o->w, c, o->k);
    _slp_words_mul(&a, &o->w, &a, &b, o->mask ? o->k : 0);
    _done(o, r, &a, 1 + long_c);
    return 1;
}

/* An op on residues that gives one; 0 if it has no such form. */
static int
_ring(slp_lower_mpn_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = ins->in;
    slp_val r = ins->out0;
    slong j;

    switch (ins->op)
    {
        case SLP_OP_MOVE:
            o->limb[r] = _limbs(o, s[0]);
            o->plain[r] = o->plain[s[0]];
            return 1;

        case SLP_OP_SEL:
        {
            const slp_val * x = _limbs(o, s[1]), * y = _limbs(o, s[2]);
            slp_val c = _map(o, s[0]);

            o->limb[r] = _new(o);
            slp_fit_length(o->q, o->k, o->k, 0);
            for (j = 0; j < o->k; j++)
                o->limb[r][j] = slp_sel(o->q, c, x[j], y[j]);
            return 1;
        }

        case SLP_OP_ADD: _sum(o, r, s[0], s[1], 0); return 1;
        case SLP_OP_SUB: _sum(o, r, s[0], s[1], 1); return 1;
        case SLP_OP_NEG: _sum(o, r, SLP_NONE, s[0], 1); return 1;
        case SLP_OP_MUL: _muladd(o, r, s[0], s[1], SLP_NONE); return 1;
        case SLP_OP_SQR: _muladd(o, r, s[0], s[0], SLP_NONE); return 1;
        case SLP_OP_FMA: _muladd(o, r, s[0], s[1], s[2]); return 1;

        case SLP_OP_MUL_2EXP: return _mul_2exp(o, r, s[0], s[1], 0);
        case SLP_OP_DIV_2EXP: return _mul_2exp(o, r, s[0], s[1], 1);

        /* INV and the divisions, which may fail */
        default: return 0;
    }
}

/* Late reduction *************************************************************/

static int
_is_sum(slp_ins_srcptr ins)
{
    return ins->op == SLP_OP_ADD || ins->op == SLP_OP_SUB || ins->op == SLP_OP_NEG;
}

/* Whether r may be wide, from its op: a sum or product. */
static int
_makes_wide(slp_srcptr p, slp_ins_srcptr ins)
{
    if (ins->nr_out != 1 || p->vals[ins->out0].type != SLP_MAIN)
        return 0;
    switch (ins->op)
    {
        case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_NEG:
        case SLP_OP_MUL: case SLP_OP_SQR: case SLP_OP_FMA:
        case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP:
            return 1;
        default:
            return 0;
    }
}

#define WEIGHT_MOST 1000000

/* The node of argument k of g, a function, or -1. */
static slong
_arg_node(const _prog_struct * g, slong k)
{
    return g->node[g->p->args[k].idx];
}

/* The edges of g, with those of its results, and of what the functions that it calls are given. */
static void
_edges(slp_flow_struct * F, slp_lower_mpn_struct * o, const _prog_struct * g, slong cost, slong any)
{
    slp_srcptr p = g->p;
    slong b = 0, k = o->k, s = 0, t = 1, ix, j;
    const slong * node = g->node;
    slong * block = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_vals, 1) * sizeof(slong));
    slong * stack = _slp_arena_alloc(o->a, (p->nr_ins + 1) * sizeof(slong));
    double * weight = _slp_arena_alloc(o->a, (p->nr_ins + 1) * sizeof(double));

    for (j = 0; j < p->nr_vals; j++)
        block[j] = 0;
    stack[0] = 0;
    weight[0] = FLINT_MIN(g->times, WEIGHT_MOST);
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * u = _slots(p, ins);
        int wide = _makes_wide(p, ins), sum = (wide && _is_sum(ins));
        slong v = wide ? node[ins->out0] : -1, w = (slong) weight[b];

        for (j = 0; j < ins->nr_in; j++)
        {
            slp_val c = SLP_NONE;

            if (u[j] == SLP_NONE || node[u[j]] == -1)
                continue;
            if (ins->op == SLP_OP_LOOP_BEGIN && j >= 1)
                c = ins->out0 + j;
            else if (ins->op == SLP_OP_LOOP_END)
                c = u[ins->nr_in] + 1 + j;

            if (ins->op == SLP_OP_RETURN && j < g->nr_out && g->out_node[j] != -1)
            {
                _slp_flow_edge(F, node[u[j]], g->out_node[j], any);
                _slp_flow_edge(F, g->out_node[j], node[u[j]], any);
                _slp_flow_edge(F, g->out_node[j], t, k * w);
            }
            else if (block[u[j]] != stack[b])
                _slp_flow_edge(F, node[u[j]], t, any);
            else if (ins->op == SLP_OP_CALL && _arg_node(o->prog + u[ins->nr_in], j) != -1)
                _slp_flow_edge(F, node[u[j]], _arg_node(o->prog + u[ins->nr_in], j), any);
            else if (c != SLP_NONE && node[c] != -1)
                _slp_flow_edge(F, node[u[j]], node[c], any);
            else if (sum)
                _slp_flow_edge(F, node[u[j]], v + 1, any);
            else if (!(ins->op == SLP_OP_FMA && j == 2))
                _slp_flow_edge(F, node[u[j]], t, any);
        }
        if (sum)
        {
            _slp_flow_edge(F, s, v, 3 * k * w);
            _slp_flow_edge(F, v, t, 2 * k * w);
            _slp_flow_edge(F, v + 1, v, (cost - 2 * k) * w);
        }
        else if (wide)
            _slp_flow_edge(F, s, v, cost * w);

        if (ins->op == SLP_OP_CALL)
        {
            _prog_struct * h = o->prog + u[ins->nr_in];

            h->times = FLINT_MIN(h->times + weight[b], WEIGHT_MOST);
            for (j = 0; j < ins->nr_in; j++)
                if (_arg_node(h, j) != -1)
                    _slp_flow_edge(F, _arg_node(h, j), t, k * w);
            for (j = 0; j < ins->nr_out; j++)
                if (h->out_node[j] != -1)
                {
                    _slp_flow_edge(F, node[ins->out0 + j], h->out_node[j], any);
                    _slp_flow_edge(F, h->out_node[j], node[ins->out0 + j], cost * w);
                }
        }

        /* blocks, by the instruction that begins them or goes on with another arm */
        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN: case SLP_OP_DO_BEGIN: case SLP_OP_IF:
            {
                double x = (ins->op == SLP_OP_IF) ? 1 : 10;

                if (ins->op == SLP_OP_LOOP_BEGIN && p->vals[u[0]].kind == SLP_VAL_CONST)
                    x = (double) (int64_t) p->cst64[p->vals[u[0]].aux];
                else if (ins->op == SLP_OP_LOOP_BEGIN && _slp_loop_expected(ins) > 0)
                    x = _slp_loop_expected(ins);
                stack[b + 1] = ix + 1;
                weight[b + 1] = FLINT_MIN(weight[b] * FLINT_MAX(x, 1), WEIGHT_MOST);
                b++;
                break;
            }
            case SLP_OP_ELSE:
                stack[b] = ix + 1;
                break;
            case SLP_OP_LOOP_END: case SLP_OP_DO_END: case SLP_OP_FI:
                b--;
                break;
            default:
                break;
        }

        /* (carried ones are of the block that begins here, and results of that around it) */
        for (j = 0; j < ins->nr_out; j++)
            block[ins->out0 + j] = stack[b];
        if (ins->op == SLP_OP_LOOP_END)
            for (j = 0; j < ins->nr_in; j++)
            {
                slong c = node[u[ins->nr_in] + 1 + j], r = node[ins->out0 + j];

                if (c == -1)
                    continue;
                _slp_flow_edge(F, c, node[u[j]], any);
                _slp_flow_edge(F, r, c, any);
                _slp_flow_edge(F, c, r, cost * (slong) weight[b]);
            }
    }
}

/* Sets late for the values that are to be wide, and out_late for the results of functions, but not
 * those that are barred.
 *
 * Not to reduce the products x and y, but only x + y, saves a reduction; but if x is a term of ten
 * sums, ten may have to be made for that of x.  So this is a cut of least cost: the values are
 * nodes, on the side of s if wide and on that of t if not.  With B the cost of a reduction, and
 * counting limbs that are added, subtracted or selected,
 *
 *   - a product costs B if it is not wide;
 *   - a sum costs 2 k if wide, k + B if not wide but with a term that is, and 3 k if none is:
 *     then it is corrected;
 *   - what is used by anything but a sum, or the last operand of an FMA, or in another block,
 *     where it might be reduced more often, is not wide;
 *   - what a loop carries is wide if and only if what it is next is so, and has to be if what
 *     it begins as is; and then its result costs B if it is not wide;
 *   - a result of a function is wide if and only if the value returned is, and has to be if that of any
 *     call is; it costs k for each call then, to pass its limbs, and B for each where it is not wide
 *     after that;
 *   - an argument of a function has to be wide if what any call gives is, and costs k for each call then;
 *
 * all times how often the block is expected to run, over all calls of the function that it is
 * in.  (That any term is wide is a node of its own, on the side of s if one of the terms is.)
 * Where there are several best ways, it is that with the fewest wide values. */
static void
_cut(slp_lower_mpn_struct * o)
{
    slong nr = 0, max = 0, f, ix, j, k = o->k, s = 0, t = 1, any = WORD_MAX / 4;
    /* (a high product, a low one, each with its additions, and a correction) */
    slong cost = 4 * k * (k + 1) + 2 * k;
    uint8_t * side;
    slp_flow_struct F;

    /* the nodes, two for each value that may be wide, the second for the terms; of functions
       before those that call them */
    for (f = 0; f < o->nr_prog; f++)
    {
        _prog_struct * g = o->prog + f;
        slp_srcptr p = g->p;

        memset(g->late, 0, p->nr_vals);
        for (j = 0; j < p->nr_vals; j++)
            g->node[j] = -1;
        for (j = 0; p->func != SLP_NONE && j < p->nr_args; j++)
            if (p->vals[p->args[j].idx].type == SLP_MAIN && !g->barred[p->args[j].idx])
                g->node[p->args[j].idx] = 2 + 2 * nr++;
        for (ix = 0; ix < p->nr_ins; ix++)
        {
            slp_ins_srcptr ins = p->ins + ix;
            const uint32_t * u = _slots(p, ins);

            /* (of each instruction at most three edges, one for each operand, or three where they are
               given to a caller or function, and four for each value carried) */
            max += 3 + ((ins->op == SLP_OP_RETURN || ins->op == SLP_OP_CALL) ? 3 : 1) * ins->nr_in + 4 * ins->nr_out;
            if (_makes_wide(p, ins))
                g->node[ins->out0] = 2 + 2 * nr++;
            else if (ins->op == SLP_OP_CALL)
            {
                for (j = 0; j < ins->nr_out; j++)
                    if (o->prog[u[ins->nr_in]].out_node[j] != -1)
                        g->node[ins->out0 + j] = 2 + 2 * nr++;
            }
            else if (ins->op == SLP_OP_LOOP_END)
            {
                slp_val c = u[ins->nr_in] + 1;

                for (j = 0; j < ins->nr_in; j++)
                    if (p->vals[c + j].type == SLP_MAIN && !g->barred[c + j] && g->node[u[j]] != -1)
                    {
                        g->node[c + j] = 2 + 2 * nr++;
                        g->node[ins->out0 + j] = 2 + 2 * nr++;
                    }
            }
        }
        for (j = 0; j < g->nr_out; j++)
        {
            g->out_late[j] = 0;
            g->out_node[j] = (g->out_barred[j] || g->node[g->out[j]] == -1) ? -1 : 2 + 2 * nr++;
        }
        g->times = 0;
    }
    if (nr == 0)
        return;

    _slp_flow_init(&F, 2 + 2 * nr, max, o->a);
    /* (from the program down, so that it is known how often each is called) */
    o->prog[o->nr_prog - 1].times = 1;
    for (f = o->nr_prog - 1; f >= 0; f--)
        _edges(&F, o, o->prog + f, cost, any);

    side = _slp_arena_alloc(o->a, 2 + 2 * nr);
    _slp_flow_cut(side, &F, s, t);
    for (f = 0; f < o->nr_prog; f++)
    {
        _prog_struct * g = o->prog + f;

        for (j = 0; j < g->p->nr_vals; j++)
            g->late[j] = (g->node[j] != -1 && side[g->node[j]]);
        for (j = 0; j < g->nr_out; j++)
            g->out_late[j] = (g->out_node[j] != -1 && side[g->out_node[j]]);
    }
}

/* The weight of v, a value of g. */
static int
_term(const _prog_struct * g, slp_val v)
{
    return g->late[v] ? g->weight[v] : 1;
}

/* Raises the weight of v, a value of g, to w; returns whether it was less. */
static int
_at_least(_prog_struct * g, slp_val v, int w)
{
    if (g->weight[v] >= w)
        return 0;
    g->weight[v] = w;
    return 1;
}

/* Sets weight for the wide values: the least for which that of a sum is the greatest of its terms', of what a
 * loop carries no less than that of what it begins as and is next, and of an argument no less than that of what any call
 * gives. */
static void
_weights(slp_lower_mpn_struct * o)
{
    slong f, ix, j;
    int any;

    for (f = 0; f < o->nr_prog; f++)
        memset(o->prog[f].weight, 1, o->prog[f].p->nr_vals);

    do
    {
        any = 0;
        for (f = 0; f < o->nr_prog && o->redc; f++)
        {
            _prog_struct * g = o->prog + f;
            slp_srcptr p = g->p;

            for (ix = 0; ix < p->nr_ins; ix++)
            {
                slp_ins_srcptr ins = p->ins + ix;
                const uint32_t * u = _slots(p, ins);
                slp_val r = ins->out0;
                ulong c[MPN_MOD_MAX_LIMBS];

                if (ins->op == SLP_OP_LOOP_END)
                {
                    slp_val to = u[ins->nr_in] + 1;
                    const uint32_t * init = _slots(p, p->ins + p->vals[to - 1].aux) + 1;

                    for (j = 0; j < ins->nr_in; j++)
                        if (g->late[to + j])
                        {
                            any |= _at_least(g, to + j, FLINT_MAX(_term(g, init[j]), _term(g, u[j])));
                            any |= _at_least(g, r + j, g->weight[to + j]);
                        }
                }
                else if (ins->op == SLP_OP_CALL)
                {
                    _prog_struct * h = o->prog + u[ins->nr_in];

                    for (j = 0; j < ins->nr_in; j++)
                        if (_wide_arg(h, j) != SLP_NONE)
                            any |= _at_least(h, _wide_arg(h, j), _term(g, u[j]));
                    for (j = 0; j < ins->nr_out; j++)
                        if (h->out_late[j])
                            any |= _at_least(g, r + j, h->weight[h->out[j]]);
                }
                else if (_makes_wide(p, ins) && g->late[r])
                    switch (ins->op)
                    {
                        case SLP_OP_ADD: case SLP_OP_SUB:
                            any |= _at_least(g, r, FLINT_MAX(_term(g, u[0]), _term(g, u[1])));
                            break;
                        case SLP_OP_NEG: any |= _at_least(g, r, _term(g, u[0])); break;
                        case SLP_OP_MUL: any |= _at_least(g, r, _product_weight(o, p, u[0], u[1])); break;
                        case SLP_OP_SQR: any |= _at_least(g, r, 2); break;
                        case SLP_OP_FMA:
                            any |= _at_least(g, r, FLINT_MAX(_product_weight(o, p, u[0], u[1]), _term(g, u[2])));
                            break;
                        default:
                            /* (if there is none, this is not lowered) */
                            if (_power_of_2(c, p, u[1], ins->op == SLP_OP_DIV_2EXP) && !flint_mpn_zero_p(c + 1, o->k - 1))
                                any |= _at_least(g, r, 2);
                    }
            }
        }
    }
    while (any);
}

/* [-neg, pos], in which a number of weight v is, made that of weight w */
static void
_scale(slp_lower_mpn_struct * o, fmpz_t neg, fmpz_t pos, int v, int w)
{
    FLINT_ASSERT(v <= w);
    fmpz_mul_2exp(neg, neg, 64 * o->k * (w - v));
    fmpz_mul_2exp(pos, pos, 64 * o->k * (w - v));
}

/* What _steps knows of a value: it is in [-neg, pos], or if base is not SLP_NONE, it is the
 * wide value base, that a loop carries, and a number in that range, or BASE_BAD, more than one such
 * or one not simply added. */
#define BASE_BAD (SLP_NONE - 1)

/* The most limbs that the slots, or the results, of an op can be (see _copy). */
#define MAX_LIMBS (UINT8_MAX - 1)

/* w, a range that is not known at all if of no limbs, made to have also [-neg, pos], and as many
 * limbs as that takes */
static void
_join(slp_words_struct * w, slp_lower_mpn_struct * o, const fmpz_t neg, const fmpz_t pos)
{
    fmpz_t a, b;

    fmpz_init(a);
    fmpz_init(b);
    if (w->nr != 0)
    {
        _least(a, w);
        _most(b, w);
    }
    if (w->nr == 0 || fmpz_cmp(a, neg) < 0 || fmpz_cmp(b, pos) < 0)
    {
        if (fmpz_cmp(a, neg) < 0)
            fmpz_set(a, neg);
        if (fmpz_cmp(b, pos) < 0)
            fmpz_set(b, pos);
        _range(w, o, a, b);
        w->nr = _slp_words_size(w);
        w->limb = NULL;
    }
    fmpz_clear(a);
    fmpz_clear(b);
}

static int
_same_range(const slp_words_struct * x, const slp_words_struct * y)
{
    return x->neg_nr == y->neg_nr && x->pos_nr == y->pos_nr
        && (x->neg_nr == 0 || mpn_cmp(x->neg, y->neg, x->neg_nr) == 0)
        && (x->pos_nr == 0 || mpn_cmp(x->pos, y->pos, x->pos_nr) == 0);
}

/* w, the range of what is reduced */
static void
_reduced(slp_words_struct * w, slp_lower_mpn_struct * o)
{
    w->neg_nr = 0;
    w->neg = o->top;
    w->pos = o->top;
    w->pos_nr = o->k;
    MPN_NORM(w->pos, w->pos_nr);
    w->nr = o->k;
    w->limb = NULL;
}

/* The most instructions that _steps sees, of a function again for each call that gives it something
 * else, before no function has a wide argument. */
#define MAX_WORK 2000000

/* Sets step for the wide values of g that loops carry, got for what calls return, and for the
 * functions called in and range.  g is seen as called with wide arguments of the ranges in (NULL if it is
 * the program), and so are the functions it calls, each time: all of these are for any call seen since
 * _choose cleared them, and last_out is for this one.  Bars the values that are not, in each iteration,
 * what they were and a number in a known range; returns whether it did. */
static int
_steps(slp_lower_mpn_struct * o, _prog_struct * g, const slp_words_struct * in)
{
    slp_srcptr p = g->p;
    uint8_t * barred = g->barred;
    const uint8_t * late = g->late;
    slong nr_vals = p->nr_vals, ix, j;
    slp_val * base = _slp_arena_alloc(o->a, FLINT_MAX(nr_vals, 1) * sizeof(slp_val));
    fmpz * neg = _fmpz_vec_init(nr_vals), * pos = _fmpz_vec_init(nr_vals);
    fmpz_t n, a, b;
    int any = 0;

    fmpz_init(n);
    fmpz_init(a);
    fmpz_init(b);
    fmpz_set_ui_array(n, o->top, o->k);
    for (j = 0; j < nr_vals; j++)
    {
        base[j] = SLP_NONE;
        if (p->vals[j].type == SLP_MAIN && p->vals[j].kind == SLP_VAL_CONST)
            fmpz_set_ui_array(pos + j, _const(o, p, j), o->k);
        else if (p->vals[j].type == SLP_MAIN)
            fmpz_set(pos + j, n);
    }
    for (j = 0; p->func != SLP_NONE && j < p->nr_args; j++)
        if (_wide_arg(g, j) != SLP_NONE)
        {
            _least(neg + p->args[j].idx, in + j);
            _most(pos + p->args[j].idx, in + j);
            _join(g->in + j, o, neg + p->args[j].idx, pos + p->args[j].idx);
            g->last_in[j] = in[j];
        }
    g->seen = 1;
    o->work += p->nr_ins;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * u = _slots(p, ins);
        slp_val r = ins->out0, x = u[0], y = u[1];

        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            for (j = 1; j < ins->nr_out; j++)
                if (late[r + j])
                {
                    fmpz_zero(pos + r + j);
                    base[r + j] = r + j;
                }
        }
        else if (ins->op == SLP_OP_LOOP_END)
        {
            slp_val i0 = u[ins->nr_in], c = i0 + 1;
            slp_ins_srcptr begin = p->ins + p->vals[i0].aux;
            const uint32_t * init = _slots(p, begin) + 1;
            slong nr = 1;

            /* (too many limbs for an instruction: then none of them) */
            for (j = 0; j < ins->nr_in; j++)
                nr += (p->vals[c + j].type != SLP_MAIN) ? 1 : late[c + j] ? 2 * o->k + 4 : o->k;
            for (j = 0; j < ins->nr_in; j++)
            {
                slp_words_struct * w;

                if (p->vals[c + j].type != SLP_MAIN || !late[c + j])
                    continue;
                if (base[u[j]] != c + j || nr >= UINT8_MAX)
                {
                    barred[c + j] = 1;
                    any = 1;
                    base[r + j] = BASE_BAD;
                    continue;
                }
                if (g->step[c + j] == NULL)
                {
                    w = g->step[c + j] = _slp_arena_alloc(o->a, sizeof(slp_words_struct));
                    w->nr = 0;
                }
                _join(g->step[c + j], o, neg + u[j], pos + u[j]);
                _trips(n, p, begin);
                base[r + j] = base[init[j]];
                fmpz_set(neg + r + j, neg + init[j]);
                fmpz_set(pos + r + j, pos + init[j]);
                /* (what is next is made of c, and so has its weight) */
                FLINT_ASSERT(_term(g, u[j]) == g->weight[c + j]);
                _scale(o, neg + r + j, pos + r + j, _term(g, init[j]), g->weight[c + j]);
                fmpz_addmul(neg + r + j, n, neg + u[j]);
                fmpz_addmul(pos + r + j, n, pos + u[j]);
                /* (a sum of loops in loops may be of any size) */
                if (fmpz_size(neg + r + j) > 2 * o->k + 2 || fmpz_size(pos + r + j) > 2 * o->k + 2)
                {
                    barred[c + j] = 1;
                    any = 1;
                }
                /* (reduced, it is another number) */
                if (!late[r + j])
                {
                    base[r + j] = SLP_NONE;
                    fmpz_zero(neg + r + j);
                    fmpz_set_ui_array(pos + r + j, o->top, o->k);
                }
            }
        }
        else if (ins->op == SLP_OP_CALL)
        {
            _prog_struct * h = o->prog + u[ins->nr_in];
            slp_words_struct * w = _slp_arena_alloc(o->a, (ins->nr_in + 1) * sizeof(slp_words_struct));
            int same = h->seen;

            for (j = 0; j < ins->nr_in; j++)
            {
                if (_wide_arg(h, j) == SLP_NONE)
                    continue;
                fmpz_set(a, neg + u[j]);
                fmpz_set(b, pos + u[j]);
                _scale(o, a, b, _term(g, u[j]), h->weight[h->p->args[j].idx]);
                _range(w + j, o, a, b);
                /* (of what a loop carries, only what is added to it is known here) */
                if (base[u[j]] != SLP_NONE)
                {
                    h->barred[h->p->args[j].idx] = 1;
                    any = 1;
                }
                same = same && _same_range(w + j, h->last_in + j);
            }
            /* (all is seen again if any is barred) */
            if (!same && !any)
                any |= (h->seen && o->work > MAX_WORK) || _steps(o, h, w);
            if (any)
                break;
            for (j = 0; j < ins->nr_out; j++)
                if (h->out_late[j])
                {
                    _least(neg + r + j, h->last_out + j);
                    _most(pos + r + j, h->last_out + j);
                    _join(g->got + r + j, o, neg + r + j, pos + r + j);
                    /* (reduced at once, it is another number) */
                    if (!late[r + j])
                    {
                        fmpz_zero(neg + r + j);
                        fmpz_set_ui_array(pos + r + j, o->top, o->k);
                    }
                }
        }
        else if (_makes_wide(p, ins) && late[r])
        {
            slp_val t = SLP_NONE, v = SLP_NONE;
            int w = g->weight[r];

            /* (where what a loop carries is shifted here, this is not part of what is next for it, which
               would have its weight, and so base is not used) */
            switch (ins->op)
            {
                case SLP_OP_ADD:
                case SLP_OP_SUB:
                    fmpz_set(neg + r, neg + x);
                    fmpz_set(pos + r, pos + x);
                    _scale(o, neg + r, pos + r, _term(g, x), w);
                    fmpz_set(a, neg + y);
                    fmpz_set(b, pos + y);
                    _scale(o, a, b, _term(g, y), w);
                    if (ins->op == SLP_OP_SUB)
                        fmpz_swap(a, b);
                    fmpz_add(neg + r, neg + r, a);
                    fmpz_add(pos + r, pos + r, b);
                    t = base[x];
                    v = (base[y] == SLP_NONE || ins->op == SLP_OP_ADD) ? base[y] : BASE_BAD;
                    break;
                case SLP_OP_NEG:
                    fmpz_set(neg + r, pos + x);
                    fmpz_set(pos + r, neg + x);
                    t = (base[x] == SLP_NONE) ? SLP_NONE : BASE_BAD;
                    break;
                case SLP_OP_MUL: case SLP_OP_FMA:
                    /* (a constant as it is, if it is not in Montgomery's form) */
                    fmpz_set(a, pos + x);
                    fmpz_set(b, pos + y);
                    if (x != y && _short(o, p, x))
                        fmpz_set_ui(a, _plain_const(p, x)[0]);
                    else if (x != y && _short(o, p, y))
                        fmpz_set_ui(b, _plain_const(p, y)[0]);
                    fmpz_mul(pos + r, a, b);
                    if (ins->op == SLP_OP_FMA)
                    {
                        fmpz_zero(neg + r);
                        _scale(o, neg + r, pos + r, _product_weight(o, p, x, y), w);
                        fmpz_set(a, neg + u[2]);
                        fmpz_set(b, pos + u[2]);
                        _scale(o, a, b, _term(g, u[2]), w);
                        fmpz_add(neg + r, neg + r, a);
                        fmpz_add(pos + r, pos + r, b);
                        t = base[u[2]];
                    }
                    break;
                case SLP_OP_SQR:
                    fmpz_mul(pos + r, pos + x, pos + x);
                    break;
                default:
                    /* (by a power of 2 mod n) */
                    fmpz_set_ui_array(n, o->top, o->k);
                    fmpz_mul(pos + r, pos + x, n);
            }
            base[r] = (t == SLP_NONE) ? v : (v == SLP_NONE) ? t : BASE_BAD;
        }
    }

    for (j = 0; j < g->nr_out && !any; j++)
        if (g->out_late[j])
        {
            _range(g->last_out + j, o, neg + g->out[j], pos + g->out[j]);
            _join(g->range + j, o, neg + g->out[j], pos + g->out[j]);
        }

    _fmpz_vec_clear(neg, nr_vals);
    _fmpz_vec_clear(pos, nr_vals);
    fmpz_clear(n);
    fmpz_clear(a);
    fmpz_clear(b);
    return any;
}

/* Bars the wide arguments or results of g that make them too many limbs; returns whether there are
 * any. */
static int
_too_many(slp_lower_mpn_struct * o, _prog_struct * g)
{
    slp_srcptr p = g->p;
    slong nr = 0, j;
    int any = 0;

    for (j = 0; j < p->nr_args; j++)
        nr += (_wide_arg(g, j) != SLP_NONE) ? g->in[j].nr : (p->vals[p->args[j].idx].type == SLP_MAIN) ? o->k : 1;
    for (j = 0; j < p->nr_args && nr > MAX_LIMBS; j++)
        if (_wide_arg(g, j) != SLP_NONE)
        {
            nr -= g->in[j].nr - o->k;
            g->barred[p->args[j].idx] = 1;
            any = 1;
        }

    nr = 0;
    for (j = 0; j < g->nr_out; j++)
        nr += g->out_late[j] ? g->range[j].nr : (p->vals[g->out[j]].type == SLP_MAIN) ? o->k : 1;
    for (j = 0; j < g->nr_out && nr > MAX_LIMBS; j++)
        if (g->out_late[j])
        {
            nr -= g->range[j].nr - o->k;
            g->out_barred[j] = 1;
            any = 1;
        }
    return any;
}

/* Sets prog, for p with its functions: what is wide. */
static void
_choose(slp_lower_mpn_struct * o, slp_srcptr p)
{
    slong nr_func = (p->funcs == NULL) ? 0 : p->funcs->nr, f, ix, nr;
    slp_arena_ptr a = o->a;
    int again;

    o->nr_prog = nr_func + 1;
    o->prog = _slp_arena_alloc(a, o->nr_prog * sizeof(_prog_struct));
    for (f = 0; f <= nr_func; f++)
    {
        _prog_struct * g = o->prog + f;
        slong nr_vals;

        g->p = (f < nr_func) ? p->funcs->body[f] : p;
        nr_vals = FLINT_MAX(g->p->nr_vals, 1);
        g->late = _slp_arena_alloc(a, nr_vals);
        g->weight = _slp_arena_alloc(a, nr_vals);
        g->barred = _slp_arena_alloc(a, nr_vals);
        g->step = _slp_arena_alloc(a, nr_vals * sizeof(slp_words_struct *));
        g->node = _slp_arena_alloc(a, nr_vals * sizeof(slong));
        memset(g->late, 0, nr_vals);
        memset(g->barred, 0, nr_vals);
        memset(g->weight, 1, nr_vals);

        g->got = _slp_arena_alloc(a, nr_vals * sizeof(slp_words_struct));
        g->in = _slp_arena_alloc(a, FLINT_MAX(g->p->nr_args, 1) * sizeof(slp_words_struct));
        g->last_in = _slp_arena_alloc(a, FLINT_MAX(g->p->nr_args, 1) * sizeof(slp_words_struct));
        g->out = NULL;
        g->nr_out = (f < nr_func) ? _slp_returned(&g->out, g->p) : 0;
        nr = FLINT_MAX(g->nr_out, 1);
        g->out_late = _slp_arena_alloc(a, nr);
        g->out_barred = _slp_arena_alloc(a, nr);
        g->out_node = _slp_arena_alloc(a, nr * sizeof(slong));
        g->range = _slp_arena_alloc(a, nr * sizeof(slp_words_struct));
        g->last_out = _slp_arena_alloc(a, nr * sizeof(slp_words_struct));
        memset(g->out_late, 0, nr);

        /* (only where there is one RETURN, at the end, as _slp_inline leaves them) */
        nr = 0;
        for (ix = 0; ix < g->p->nr_ins; ix++)
            nr += (g->p->ins[ix].op == SLP_OP_RETURN);
        memset(g->out_barred, !(nr == 1 && g->p->ins[g->p->nr_ins - 1].op == SLP_OP_RETURN), FLINT_MAX(g->nr_out, 1));
    }
    if (o->mask)
        return;

    do
    {
        _cut(o);
        _weights(o);
        o->work = 0;
        for (f = 0; f <= nr_func; f++)
        {
            _prog_struct * g = o->prog + f;

            g->seen = 0;
            for (ix = 0; ix < g->p->nr_vals; ix++)
            {
                g->got[ix].nr = 0;
                g->step[ix] = NULL;
            }
            for (ix = 0; ix < g->p->nr_args; ix++)
                _reduced(g->in + ix, o);
            for (ix = 0; ix < g->nr_out; ix++)
                g->range[ix].nr = 0;
        }

        again = _steps(o, o->prog + nr_func, NULL);
        for (f = 0; f < nr_func && o->work > MAX_WORK; f++)
            for (ix = 0; ix < o->prog[f].p->nr_args; ix++)
                o->prog[f].barred[o->prog[f].p->args[ix].idx] = 1;
        /* (those that are not called) */
        for (f = nr_func - 1; f >= 0 && !again; f--)
            if (!o->prog[f].seen)
                again |= _steps(o, o->prog + f, o->prog[f].in);
        for (f = 0; f < nr_func && !again; f++)
            again |= _too_many(o, o->prog + f);
    }
    while (again);
}

/* The pass *******************************************************************/

static int
_signature(slp_lower_mpn_struct * o)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong k, j;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_val v = p->args[k].idx;

        if (p->args[k].is_array)
        {
            slp_type_t type = (slp_type_t) p->arrs[v].type;

            if (p->arrs[v].kind == SLP_ARR_INPUT) slp_input(q, type);
            else if (p->arrs[v].kind == SLP_ARR_OUTPUT) slp_output(q, type);
            else slp_inplace(q, type);
        }
        else if (p->func != SLP_NONE && _wide_arg(o->cur, k) != SLP_NONE)
        {
            slp_words_struct * w = _slp_arena_alloc(o->a, sizeof(slp_words_struct));

            *w = o->cur->in[k];
            w->limb = _slp_arena_alloc(o->a, w->nr * sizeof(slp_val));
            slp_fit_length(q, 0, w->nr, 0);
            for (j = 0; j < w->nr; j++)
                w->limb[j] = slp_scalar(q, SLP_MAIN);
            o->wide[v] = w;
        }
        else if (p->vals[v].type == SLP_MAIN)
        {
            o->limb[v] = _new(o);
            for (j = 0; j < o->k; j++)
                o->limb[v][j] = slp_scalar(q, SLP_MAIN);
        }
        else
            o->map[v] = slp_scalar(q, (slp_type_t) p->vals[v].type);
    }

    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_val len = p->arrs[k].len, times = p->arrs[k].times;

        if (p->arrs[k].type != SLP_MAIN)
        {
            slp_arr_len(q, k, _map(o, len));
            if (times != SLP_NONE)
                slp_arr_times(q, k, _map(o, times));
            continue;
        }

        /* k times as many: of the two, one is a constant (or there is but one) */
        if (times != SLP_NONE && p->vals[times].kind != SLP_VAL_CONST)
            FLINT_SWAP(slp_val, len, times);
        if (times != SLP_NONE && p->vals[times].kind != SLP_VAL_CONST)
            return SLP_ERR_UNSUPPORTED;
        slp_fit_length(q, 0, 1, 0);
        slp_arr_len(q, k, _map(o, len));
        slp_arr_times(q, k, slp_const_z64(q, o->k * ((times == SLP_NONE) ? 1 : (int64_t) p->cst64[p->vals[times].aux])));
    }
    return SLP_SUCCESS;
}

/* Sets q, empty but for functions, to the program g or the body of the function that it is. */
static int
_program(slp_lower_mpn_struct * o, slp_ptr q, const _prog_struct * g)
{
    slp_srcptr p = g->p;
    slp_arena_ptr a = o->a;
    slong ix, k;
    int status;

    for (k = 0; k < p->nr_vals; k++)
        if (p->vals[k].lanes != 1)
            return SLP_ERR_UNSUPPORTED;

    o->q = q;
    o->p = p;
    o->cur = g;
    o->late = g->late;
    o->weight = g->weight;
    o->step = g->step;
    o->ins = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    o->map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o->limb = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val *));
    o->plain = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val *));
    for (k = 0; k < p->nr_vals; k++)
    {
        o->map[k] = SLP_NONE;
        o->limb[k] = NULL;
        o->plain[k] = NULL;
    }

    o->wide = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_words_struct *));

    status = _signature(o);
    if (status != SLP_SUCCESS)
        return status;
    _slp_words_init(&o->w, q, a);
    for (k = 0; o->redc && p->func == SLP_NONE && k < p->nr_args; k++)
    {
        slp_val v = p->args[k].idx;

        if (p->args[k].is_array || p->vals[v].type != SLP_MAIN)
            continue;
        o->plain[v] = o->limb[v];
        o->limb[v] = _enter(o, o->limb[v]);
    }

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int any = 0;

        for (k = 0; k < ins->nr_in; k++)
            any |= (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN);
        for (k = 0; k < ins->nr_out; k++)
            any |= (p->vals[ins->out0 + k].type == SLP_MAIN);

        /* (of a program, a residue is no word to return) */
        if (!any || (ins->op <= SLP_OP_FI && !(ins->op == SLP_OP_RETURN && p->func == SLP_NONE)
                    && ins->op != SLP_OP_SEAM))
            status = _copy(o, ix);
        else if (ins->op >= SLP_OP_LOAD && ins->op <= SLP_OP_STORE_IF)
            status = _memory(o, ins);
        else if (ins->op == SLP_OP_EQ || ins->op == SLP_OP_NE)
        {
            const slp_val * x = _limbs(o, s[0]);

            o->map[ins->out0] = _equal(o, x, _limbs(o, s[1]), ins->op == SLP_OP_NE);
        }
        else if (ins->nr_out != 1 || p->vals[ins->out0].type != SLP_MAIN || !_ring(o, ins))
            status = SLP_ERR_UNSUPPORTED;
        if (status != SLP_SUCCESS)
            return status;
    }

    return SLP_SUCCESS;
}

int
_slp_lower_mpn_fits(const slp_t g)
{
    slong k = _slp_ctx_mpn_mod(g->ctx), nr_in = 0, nr_out = 0, nr, j;
    const uint32_t * v = NULL;

    for (j = 0; j < g->nr_args; j++)
        nr_in += (g->vals[g->args[j].idx].type == SLP_MAIN) ? k : 1;
    nr = _slp_returned(&v, g);
    for (j = 0; j < nr; j++)
        nr_out += (g->vals[v[j]].type == SLP_MAIN) ? k : 1;
    return nr_in <= MAX_LIMBS && nr_out <= MAX_LIMBS;
}

/* The functions of p, after those for reductions, and p. */
static int
_programs(slp_lower_mpn_struct * o, slp_ptr q)
{
    slong f;
    int status;

    for (f = 0; f < o->nr_prog - 1; f++)
    {
        status = _program(o, slp_func_body(q, slp_func_new(q)), o->prog + f);
        if (status != SLP_SUCCESS)
            return status;
    }
    return _program(o, q, o->prog + f);
}

/* The function of q that does the reductions R, of weight w. */
static void
_reduction(slp_lower_mpn_struct * o, slp_ptr q, _red_struct * R, int w)
{
    slp_words_struct x = R->range;
    slong j;

    R->func = slp_func_new(q);
    o->q = slp_func_body(q, R->func);
    x.limb = _slp_arena_alloc(o->a, x.nr * sizeof(slp_val));
    slp_fit_length(o->q, 0, x.nr, 0);
    for (j = 0; j < x.nr; j++)
        x.limb[j] = slp_scalar(o->q, SLP_MAIN);
    _slp_words_init(&o->w, o->q, o->a);
    /* (in place) */
    x.limb = _reduce(o, &x, w);
    slp_fit_length(o->q, 1, 0, o->k);
    slp_return_n(o->q, x.limb, o->k);
}

int
_slp_lower_mpn_mod(slp_t q, const slp_t p, int flags, slp_arena_ptr a)
{
    slp_lower_mpn_struct o;
    _red_struct * red;
    slong j;
    int status, any = 0;

    FLINT_ASSERT(_slp_ctx_mpn_mod(p->ctx) != 0);
    FLINT_ASSERT(_slp_ctx_limb(q->ctx) == 64);
    if ((flags & SLP_MPN_REDC) && !(MPN_MOD_CTX_MODULUS(p->ctx)[0] & 1))
        return SLP_ERR_UNSUPPORTED;
    if (!(flags & SLP_MPN_REDC) && _slp_has_form(p))
        return SLP_ERR_UNSUPPORTED;

    o.a = a;
    o.k = MPN_MOD_CTX_NLIMBS(p->ctx);
    o.n = MPN_MOD_CTX_MODULUS(p->ctx);
    o.top = _slp_arena_alloc(a, o.k * sizeof(ulong));
    mpn_sub_1(o.top, o.n, o.k, 1);
    o.bits = 64 * (o.k - 1) + ((o.top[o.k - 1] == 0) ? 0 : FLINT_BIT_COUNT(o.top[o.k - 1]));
    /* (n has one bit more than n - 1 if it is a power of 2, and only then) */
    o.mask = (64 * (o.k - 1) + FLINT_BIT_COUNT(o.n[o.k - 1]) != o.bits);
    o.redc = ((flags & SLP_MPN_REDC) != 0);
    o.rr = NULL;
    if (o.redc)
    {
        nn_ptr one = _slp_arena_alloc(a, o.k * sizeof(ulong));

        o.p = p;
        GR_MUST_SUCCEED(gr_one(one, p->ctx));
        o.rr = _to_form(&o, one, 2);
    }
    _choose(&o, p);

    red = _slp_arena_alloc(a, 2 * MAX_RED * sizeof(_red_struct));
    for (j = 0; j < 2 * MAX_RED; j++)
    {
        red[j].nr = 0;
        red[j].func = SLP_NONE;
    }
    o.nr_red = 0;
    o.noting = ((flags & SLP_MPN_CALLS) != 0);
    o.red = o.noting ? red : NULL;
    status = _programs(&o, q);
    for (j = 0; j < 2 * MAX_RED; j++)
        any |= (red[j].nr > 1);
    if (status != SLP_SUCCESS || !any)
        return status;

    /* once more, with these functions */
    _slp_reset(q, q->ctx);
    o.noting = 0;
    o.red = NULL;
    for (j = 0; j < 2 * MAX_RED; j++)
        if (red[j].nr > 1)
        {
            _reduction(&o, q, red + j, 1 + j / MAX_RED);
            o.nr_red++;
        }
    o.red = red;
    return _programs(&o, q);
}
