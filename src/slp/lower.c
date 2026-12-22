/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "ulong_extras.h"
#include "nmod.h"
#include "gr.h"
#include "slp.h"

/* Programs over Z/nZ are turned into programs over the limb ring, with the
 * same instructions but for the arithmetic of MAIN values, which are kept in
 * [0, n).  n is known here, and so chooses how products are reduced; x below
 * is a product a b, or a b + c, of values in [0, n), so x <= n^2 - n:
 *
 *  - RED_MASK, for n = 2^k: x mod 2^64, masked.
 *
 *  - RED_LEMIRE: with c = ceil(2^64 / n) and e = c n - 2^64, where
 *    0 <= e < n, let x = q n + r.  Then c x = q 2^64 + (r 2^64 + e x) / n, so
 *    that if e x < 2^64, the last term is less than 2^64, and n times it is
 *    r 2^64 + e x, of high limb r: x mod n is mulhi(c x mod 2^64, n), exactly
 *    (Lemire, Kaser and Kurz, Faster remainder by direct computation).  As
 *    e is known, the condition is checked for n itself; it always holds for
 *    n <= 2642245, the greatest n with n^3 < 2^64.
 *
 *  - RED_WORD, for other n < 2^32, where x is one limb: Barrett's
 *    reduction, as NMOD_RED.
 *
 *  - RED_BOUNDED, for other n < 2^62: Barrett's, as NMOD_RED2_BOUNDED.
 *
 *  - RED_FULL, for other n: the division of Moller and Granlund, by
 *    n 2^norm.
 *
 * Products by a constant w have cheaper ways, for n not a power of 2:
 *
 *  - with c = ceil(w 2^64 / n) and e = c n - w 2^64 < n, a w mod n is
 *    mulhi(c a mod 2^64, n) if e a < 2^64 for all a < n, by the argument
 *    above: always for n < 2^32;
 *
 *  - for other n < 2^63, Shoup's product. */

#define RED_MASK    0
#define RED_LEMIRE  1
#define RED_WORD    2
#define RED_BOUNDED 3
#define RED_FULL    4

typedef struct
{
    slp_ptr q;
    slp_srcptr p;
    slp_val * map;          /* values of p -> values of q */
    uint32_t * ins;         /* instructions of p that begin blocks -> of q */
    nmod_t mod;
    int red;                /* RED_* */
    ulong c;                /* of RED_LEMIRE */
    slp_val nv;             /* n, or SLP_NONE before its first use */
}
slp_lower_struct;

/* Building *******************************************************************/

static slp_val
_limb(slp_lower_struct * o, ulong x)
{
    return slp_const_main(o->q, &x);
}

static slp_val
_n(slp_lower_struct * o)
{
    if (o->nv == SLP_NONE)
        o->nv = _limb(o, o->mod.n);
    return o->nv;
}

static slp_val
_shl(slp_lower_struct * o, slp_val a, int k)
{
    return (k == 0) ? a : slp_mul_2exp(o->q, a, slp_const_z64(o->q, k));
}

static slp_val
_shr(slp_lower_struct * o, slp_val a, int k)
{
    return (k == 0) ? a : slp_div_2exp(o->q, a, slp_const_z64(o->q, k));
}

static slp_val
_mask(slp_lower_struct * o, slp_val a)
{
    return slp_and(o->q, a, _limb(o, o->mod.n - 1));
}

/* a mod n for a < 2n */
static slp_val
_correct(slp_lower_struct * o, slp_val a)
{
    slp_val d, borrow;

    slp_sbb(o->q, &d, &borrow, a, _n(o), slp_const_carry(o->q, 0));
    return slp_sel(o->q, borrow, a, d);
}

static slp_val
_add(slp_lower_struct * o, slp_val a, slp_val b)
{
    slp_ptr q = o->q;
    slp_val d, borrow;

    if (o->red == RED_MASK)
        return _mask(o, slp_add(q, a, b));

    if (o->mod.norm != 0)
        return _correct(o, slp_add(q, a, b));

    /* a + b may be 2^64 or more: a - (n - b), if not negative */
    slp_sbb(q, &d, &borrow, a, slp_sub(q, _n(o), b), slp_const_carry(q, 0));
    return slp_sel(q, borrow, slp_add(q, a, b), d);
}

static slp_val
_sub(slp_lower_struct * o, slp_val a, slp_val b)
{
    slp_ptr q = o->q;
    slp_val d, borrow;

    if (o->red == RED_MASK)
        return _mask(o, slp_sub(q, a, b));

    slp_sbb(q, &d, &borrow, a, b, slp_const_carry(q, 0));
    return slp_sel(q, borrow, slp_add(q, d, _n(o)), d);
}

static slp_val
_neg(slp_lower_struct * o, slp_val a)
{
    slp_ptr q = o->q;
    slp_val zero;

    if (o->red == RED_MASK)
        return _mask(o, slp_neg(q, a));

    zero = _limb(o, 0);
    return slp_sel(q, slp_eq(q, a, zero), zero, slp_sub(q, _n(o), a));
}

/* Barrett's inverse: floor(2^(127 - norm) / n), or one less */
static ulong
_barrett(const slp_lower_struct * o)
{
    return (o->mod.ninv >> 1) | (UWORD(1) << (FLINT_BITS - 1));
}

/* a b + c mod n; a b if c is SLP_NONE */
static slp_val
_muladd(slp_lower_struct * o, slp_val a, slp_val b, slp_val c)
{
    slp_ptr q = o->q;
    int norm = o->mod.norm;
    slp_val x, hi, lo, t, r;

    if (o->red <= RED_WORD)
    {
        x = (c == SLP_NONE) ? slp_mul(q, a, b) : slp_fma(q, a, b, c);

        if (o->red == RED_MASK)
            return _mask(o, x);

        if (o->red == RED_LEMIRE)
            return slp_mulhi(q, slp_mul(q, x, _limb(o, o->c)), _n(o));

        t = _shr(o, slp_mulhi(q, x, _limb(o, _barrett(o))), FLINT_BITS - 1 - norm);
        return _correct(o, slp_sub(q, x, slp_mul(q, t, _n(o))));
    }

    /* (for RED_FULL, the product times 2^norm: it is less than n 2^norm
       times 2^64) */
    if (o->red == RED_FULL)
    {
        b = _shl(o, b, norm);
        if (c != SLP_NONE)
            c = _shl(o, c, norm);
    }

    slp_mulfull(q, &lo, &hi, a, b);
    if (c != SLP_NONE)
    {
        slp_val carry;

        slp_adc(q, &lo, &carry, lo, c, slp_const_carry(q, 0));
        slp_adc(q, &hi, &carry, hi, _limb(o, 0), carry);
    }

    if (o->red == RED_FULL)
    {
        slp_udivrem_2by1(q, &t, &r, hi, lo, _limb(o, o->mod.n << norm), _limb(o, o->mod.ninv));
        return _shr(o, r, norm);
    }

    /* the bits of the product from s on, less than 2^64 */
    {
        int s = FLINT_BITS - 2 - norm;

        x = slp_or(q, _shl(o, hi, FLINT_BITS - s), _shr(o, lo, s));
        t = _shr(o, slp_mulhi(q, x, _limb(o, _barrett(o))), 1);
        return _correct(o, slp_sub(q, lo, slp_mul(q, t, _n(o))));
    }
}

/* a w mod n for w < n */
static slp_val
_mul_const(slp_lower_struct * o, slp_val a, ulong w)
{
    slp_ptr q = o->q;
    ulong n = o->mod.n, c, e;

    if (o->red != RED_MASK && o->mod.norm != 0)
    {
        /* w 2^64 = c n + r, with r < n */
        c = n_mulmod_precomp_shoup(w, n);
        e = -(c * n);
        e = (e == 0) ? 0 : n - e;

        if (n_mulhi(e, n - 1) == 0)
            return slp_mulhi(q, slp_mul(q, a, _limb(o, c + (e != 0))), _n(o));

        return _correct(o, slp_sub(q, slp_mul(q, a, _limb(o, w)),
                    slp_mul(q, slp_mulhi(q, a, _limb(o, c)), _n(o))));
    }

    return _muladd(o, a, _limb(o, w), SLP_NONE);
}

/* The pass *******************************************************************/

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static ulong
_const(const slp_lower_struct * o, slp_val v)
{
    return ((const ulong *) o->p->cst)[o->p->vals[v].aux];
}

static slp_val
_map(slp_lower_struct * o, uint32_t v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = o->p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) o->p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) o->p->cst64[info->aux]);
    else
        o->map[v] = _limb(o, _const(o, v));

    return o->map[v];
}

static void
_signature(slp_lower_struct * o)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong k;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_arg_srcptr g = p->args + k;

        if (g->is_array)
        {
            slp_arr_info_srcptr arr = p->arrs + g->idx;

            if (arr->kind == SLP_ARR_INPUT) slp_input(q, (slp_type_t) arr->type);
            else if (arr->kind == SLP_ARR_OUTPUT) slp_output(q, (slp_type_t) arr->type);
            else slp_inplace(q, (slp_type_t) arr->type);
        }
        else
            o->map[g->idx] = slp_scalar(q, (slp_type_t) p->vals[g->idx].type);
    }

    for (k = 0; k < p->nr_arrs; k++)
        slp_arr_len(q, k, _map(o, p->arrs[k].len));
}

/* Copies instruction ix, t having room for its slots. */
static void
_copy(slp_lower_struct * o, slong ix, uint32_t * t)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), k;
    uint32_t * u;
    slp_ins_ptr out;

    /* (constants reserve their own space) */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(o, s[k]);
    for (; k < nr; k++)
        t[k] = s[k];

    /* the immediate of what goes on with a block or ends it is the index of
       the loop, or the instruction that began it */
    if (ins->op == SLP_OP_LOOP_END)
        t[ins->nr_in] = o->map[s[ins->nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[ins->nr_in] = o->ins[s[ins->nr_in]];

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;
    out->out0 = (ins->nr_out == 0) ? SLP_NONE : (uint32_t) q->nr_vals;

    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val_info_ptr info = q->vals + q->nr_vals;

        info->type = p->vals[ins->out0 + k].type;
        info->kind = SLP_VAL_INS;
        info->aux = q->nr_ins;
        o->map[ins->out0 + k] = q->nr_vals++;
    }

    o->ins[ix] = q->nr_ins++;
}

/* Sets r to a times the element 2^k, or 2^-k if inv, for a constant k;
 * returns 0 if there is none. */
static int
_mul_2exp(slp_val * r, slp_lower_struct * o, slp_val a, slp_val k, int inv)
{
    slp_srcptr p = o->p;
    gr_ctx_struct * ctx = p->ctx;
    int64_t e;
    ulong w;

    if (p->vals[k].kind != SLP_VAL_CONST)
        return 0;

    e = (int64_t) p->cst64[p->vals[k].aux];
    if (e < 0 || e > WORD_MAX)
        return 0;

    if (gr_one(&w, ctx) != GR_SUCCESS
            || gr_mul_2exp_si(&w, &w, inv ? -(slong) e : (slong) e, ctx) != GR_SUCCESS)
        return 0;

    *r = _mul_const(o, _map(o, a), w);
    return 1;
}

static void
_choose(slp_lower_struct * o)
{
    ulong n = o->mod.n;

    if ((n & (n - 1)) == 0)
        o->red = RED_MASK;
    else if (n < (UWORD(1) << (FLINT_BITS / 2)))
    {
        /* c n = 2^64 + e */
        o->c = UWORD_MAX / n + 1;
        o->red = (n_mulhi(o->c * n, n * n - n) == 0) ? RED_LEMIRE : RED_WORD;
    }
    else
        o->red = (o->mod.norm >= 2) ? RED_BOUNDED : RED_FULL;
}

int
_slp_lower_nmod(slp_t q, const slp_t p, slp_arena_ptr ar)
{
    slp_lower_struct o;
    slong ix, k, nr_slots = 4;
    uint32_t * t;

    FLINT_ASSERT(_slp_ctx_nmod(p->ctx) && _slp_ctx_limb(q->ctx) == 64);

    o.q = q;
    o.p = p;
    o.mod = NMOD_CTX(p->ctx);
    o.nv = SLP_NONE;
    _choose(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
        nr_slots = FLINT_MAX(nr_slots, slp_ins_nr_slots(p->ins + ix));

    o.map = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));
    o.ins = _slp_arena_alloc(ar, p->nr_ins * sizeof(uint32_t));
    t = _slp_arena_alloc(ar, nr_slots * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
        o.map[k] = SLP_NONE;

    slp_fit_length(q, 2 * p->nr_ins, 2 * p->nr_vals, p->nr_ext);
    _signature(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = ins->in;
        slp_val a, b;

        /* the ops that depend on the ring have MAIN operands first */
        if (ins->op < SLP_OP_ADD || p->vals[s[0]].type != SLP_MAIN)
        {
            /* (or make one from a Z64, which is not defined over Z/nZ) */
            if (ins->op == SLP_OP_SET_Z64)
                return SLP_ERR_UNSUPPORTED;
            _copy(&o, ix, t);
            continue;
        }

        /* (the most is FMA with RED_BOUNDED: 12 instructions, giving 15
           values, and 11 constants, which take of the same room) */
        slp_fit_length(q, 16, 32, 0);

        switch (ins->op)
        {
            case SLP_OP_EQ:
            case SLP_OP_NE:
                _copy(&o, ix, t);
                continue;

            case SLP_OP_ADD:
                a = _map(&o, s[0]);
                a = _add(&o, a, _map(&o, s[1]));
                break;

            case SLP_OP_SUB:
                a = _map(&o, s[0]);
                a = _sub(&o, a, _map(&o, s[1]));
                break;

            case SLP_OP_NEG:
                a = _neg(&o, _map(&o, s[0]));
                break;

            case SLP_OP_MUL:
                if (p->vals[s[1]].kind == SLP_VAL_CONST)
                    a = _mul_const(&o, _map(&o, s[0]), _const(&o, s[1]));
                else if (p->vals[s[0]].kind == SLP_VAL_CONST)
                    a = _mul_const(&o, _map(&o, s[1]), _const(&o, s[0]));
                else
                    a = _muladd(&o, _map(&o, s[0]), _map(&o, s[1]), SLP_NONE);
                break;

            case SLP_OP_SQR:
                a = _map(&o, s[0]);
                a = _muladd(&o, a, a, SLP_NONE);
                break;

            case SLP_OP_FMA:
                a = _map(&o, s[0]);
                b = _map(&o, s[1]);
                a = _muladd(&o, a, b, _map(&o, s[2]));
                break;

            case SLP_OP_MUL_2EXP:
            case SLP_OP_DIV_2EXP:
                if (!_mul_2exp(&a, &o, s[0], s[1], ins->op == SLP_OP_DIV_2EXP))
                    return SLP_ERR_UNSUPPORTED;
                break;

            /* INV and the divisions, which may fail */
            default:
                return SLP_ERR_UNSUPPORTED;
        }

        o.map[ins->out0] = a;
    }

    return SLP_SUCCESS;
}
