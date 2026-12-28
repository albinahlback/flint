/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "fmpz.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"
#include "jit.h"

/* Programs over Z/nZ, n of k > 1 limbs, as programs over limbs, by the integers of
 * words.c.
 *
 * Every value is in [0, n) and k limbs, in memory, as an argument, and between
 * instructions: each op reduces its result.  (To come: sums that are not, where all
 * that uses them can take it.)
 *
 * Reduction is by correction, x - 2^j n if that is not negative, where x is known to be less
 * than a few n, and else Barrett's: with t limbs that hold floor(x / 2^e),
 *
 *     h = floor(x / 2^e),  v = floor(2^(e + 64 t) / n),  u = floor(h v / 2^(64 t)),
 *
 * u is floor(x / n) or a little less, so that x - u n is known from its low limbs.  How
 * much less follows from the greatest x can be, and from that how it is corrected.  For
 * n = 2^b it is the low bits. */

/* At most this many n are taken away by corrections alone. */
#define MAX_CORRECT 4

typedef struct
{
    slp_words_ctx_struct w;
    slp_ptr q;
    slp_srcptr p;
    slp_arena_ptr a;
    slong k;                    /* limbs of n */
    nn_srcptr n;
    nn_ptr top;                 /* n - 1 */
    slong bits;                 /* n <= 2^bits, least */
    int mask;                   /* n = 2^bits */
    slp_val ** limb;            /* by value of p of type MAIN: its k limbs */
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

/* The limbs of the value v of p, of type MAIN. */
static slp_val *
_limbs(slp_lower_mpn_struct * o, slp_val v)
{
    slp_srcptr p = o->p;

    if (o->limb[v] == NULL)
    {
        slp_words_struct x;
        slong j;

        FLINT_ASSERT(p->vals[v].kind == SLP_VAL_CONST);
        _slp_words_const(&x, &o->w, GR_ENTRY(p->cst, p->vals[v].aux, p->ctx->sizeof_elem), o->k);
        o->limb[v] = _new(o);
        for (j = 0; j < o->k; j++)
            o->limb[v][j] = (j < x.nr) ? x.limb[j] : o->w.zero;
    }
    return o->limb[v];
}

/* v as an integer, whose range is known. */
static void
_get(slp_words_struct * x, slp_lower_mpn_struct * o, slp_val v)
{
    slp_srcptr p = o->p;

    /* (a constant is known to be no more than it is) */
    if (p->vals[v].kind == SLP_VAL_CONST)
        _slp_words_set(x, &o->w, _limbs(o, v), o->k, NULL, 0, GR_ENTRY(p->cst, p->vals[v].aux, p->ctx->sizeof_elem), o->k);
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

/* x, of which this is known otherwise, is in [0, top] */
static void
_known(slp_words_struct * x, slp_lower_mpn_struct * o, const fmpz_t top)
{
    slong nr = FLINT_MAX(fmpz_size(top), 1);
    nn_ptr z = _slp_arena_alloc(o->a, nr * sizeof(ulong));

    fmpz_get_ui_array(z, nr, top);
    _slp_words_set(x, &o->w, x->limb, x->nr, NULL, 0, z, nr);
}

static void
_most(fmpz_t r, const slp_words_struct * x)
{
    if (x->pos_nr == 0)
        fmpz_zero(r);
    else
        fmpz_set_ui_array(r, x->pos, x->pos_nr);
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
    fmpz_fdiv_q_2exp(f, top, o->bits);
    t = FLINT_MAX((slong) (fmpz_bits(f) + 63) / 64, 1);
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

/* x >= 0 that fits its limbs, reduced to k limbs in [0, n) */
static slp_val *
_reduce(slp_lower_mpn_struct * o, const slp_words_struct * y)
{
    slp_words_struct x = *y;
    slp_val * r = _new(o);
    fmpz_t top, n, f;
    slong j;

    if (o->mask)
    {
        _low_bits(r, o, &x);
        return r;
    }

    fmpz_init(top);
    fmpz_init(n);
    fmpz_init(f);
    fmpz_set_ui_array(n, o->n, o->k);

    _most(top, &x);
    fmpz_mul_ui(f, n, MAX_CORRECT);
    if (fmpz_cmp(top, f) >= 0)
        _barrett(&x, o, top, n);

    while (_most(top, &x), fmpz_cmp(top, n) >= 0)
    {
        slong nr;
        nn_ptr z;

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
    fmpz_clear(top);
    fmpz_clear(n);
    fmpz_clear(f);
    return r;
}

/* Instructions ***************************************************************/

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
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

/* Instruction ix, each of its operands and results in Z/nZ as its k limbs; t and type
 * have room for k times its slots and results. */
static int
_copy(slp_lower_mpn_struct * o, slong ix, uint32_t * t, uint8_t * type)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = 0, nr_in, nr_out = 0, k, j;
    slp_val r;

    for (k = 0; k < ins->nr_in; k++)
        if (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN)
        {
            const slp_val * x = _limbs(o, s[k]);

            for (j = 0; j < o->k; j++)
                t[nr++] = x[j];
        }
        else
            t[nr++] = _map(o, s[k]);
    nr_in = nr;
    for (; k < slp_ins_nr_slots(ins); k++)
        t[nr++] = s[k];
    /* (see _copy in lower.c) */
    if (ins->op == SLP_OP_LOOP_END)
        t[nr_in] = o->map[s[ins->nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[nr_in] = o->ins[s[ins->nr_in]];

    for (k = 0; k < ins->nr_out; k++)
        for (j = 0; j < ((p->vals[ins->out0 + k].type == SLP_MAIN) ? o->k : 1); j++)
            type[nr_out++] = p->vals[ins->out0 + k].type;
    if (nr_in >= UINT8_MAX || nr_out >= UINT8_MAX)
        return SLP_ERR_UNSUPPORTED;

    o->ins[ix] = (uint32_t) o->q->nr_ins;
    r = _put(o, ins->op, ins->flags, t, nr_in, nr, type, nr_out);
    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val v = ins->out0 + k;

        if (p->vals[v].type != SLP_MAIN)
            o->map[v] = r++;
        else
        {
            o->limb[v] = _new(o);
            for (j = 0; j < o->k; j++)
                o->limb[v][j] = r++;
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
    const slp_val * x = store ? _limbs(o, s[0]) : NULL;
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
    if (!store)
        o->limb[ins->out0] = r;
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

/* x - y (0 - y if x is SLP_NONE) */
static slp_val *
_sub(slp_lower_mpn_struct * o, slp_val x, slp_val y)
{
    slp_words_struct a, b;
    slp_val * r;
    slong j;

    if (x == SLP_NONE)
        _slp_words_const(&a, &o->w, NULL, 0);
    else
        _get(&a, o, x);
    _get(&b, o, y);
    if (o->mask)
    {
        r = _new(o);
        _slp_words_sub(&a, &o->w, &a, &b, o->k);
        _low_bits(r, o, &a);
        return r;
    }
    _slp_words_submod(&a, &o->w, &a, &b, o->n, o->k, o->k);
    r = _new(o);
    for (j = 0; j < o->k; j++)
        r[j] = a.limb[j];
    return r;
}

/* x y + z (without z if that is SLP_NONE); x x if y is x */
static slp_val *
_muladd(slp_lower_mpn_struct * o, slp_val x, slp_val y, slp_val z)
{
    slp_words_struct a, b, c;
    /* (of 2^bits the low limbs do) */
    slong m = o->mask ? o->k : 2 * o->k;

    _get(&a, o, x);
    _get(&b, o, y);
    if (x == y)
        _slp_words_sqr(&a, &o->w, &a, m);
    else
    {
        slp_words_struct u;

        _slp_words_mul(&u, &o->w, &a, &b, m);
        a = u;
    }
    if (z != SLP_NONE)
    {
        _get(&c, o, z);
        _slp_words_add(&a, &o->w, &a, &c, m);
    }
    return _reduce(o, &a);
}

/* x 2^e, or x 2^-e if inv, for a constant e; NULL if there is none */
static slp_val *
_mul_2exp(slp_lower_mpn_struct * o, slp_val x, slp_val e, int inv)
{
    slp_srcptr p = o->p;
    gr_ctx_struct * ctx = p->ctx;
    ulong w[MPN_MOD_MAX_LIMBS];
    slp_words_struct a, b;
    int64_t k;

    if (p->vals[e].kind != SLP_VAL_CONST)
        return NULL;
    k = (int64_t) p->cst64[p->vals[e].aux];
    if (k < 0 || gr_one(w, ctx) != GR_SUCCESS || gr_mul_2exp_si(w, w, inv ? -(slong) k : (slong) k, ctx) != GR_SUCCESS)
        return NULL;

    _get(&a, o, x);
    _slp_words_const(&b, &o->w, w, o->k);
    _slp_words_mul(&a, &o->w, &a, &b, o->mask ? o->k : 2 * o->k);
    return _reduce(o, &a);
}

/* An op on residues that gives one, or NULL. */
static slp_val *
_ring(slp_lower_mpn_struct * o, slp_ins_srcptr ins)
{
    const uint32_t * s = ins->in;
    slp_words_struct a, b;
    slp_val * r;
    slong j;

    switch (ins->op)
    {
        case SLP_OP_MOVE:
            return _limbs(o, s[0]);

        case SLP_OP_SEL:
        {
            const slp_val * x = _limbs(o, s[1]), * y = _limbs(o, s[2]);
            slp_val c = _map(o, s[0]);

            r = _new(o);
            slp_fit_length(o->q, o->k, o->k, 0);
            for (j = 0; j < o->k; j++)
                r[j] = slp_sel(o->q, c, x[j], y[j]);
            return r;
        }

        case SLP_OP_ADD:
            _get(&a, o, s[0]);
            _get(&b, o, s[1]);
            /* (one limb more if it may be needed) */
            _slp_words_add(&a, &o->w, &a, &b, o->mask ? o->k : (o->bits + 1 + 63) / 64);
            return _reduce(o, &a);

        case SLP_OP_SUB: return _sub(o, s[0], s[1]);
        case SLP_OP_NEG: return _sub(o, SLP_NONE, s[0]);
        case SLP_OP_MUL: return _muladd(o, s[0], s[1], SLP_NONE);
        case SLP_OP_SQR: return _muladd(o, s[0], s[0], SLP_NONE);
        case SLP_OP_FMA: return _muladd(o, s[0], s[1], s[2]);

        case SLP_OP_MUL_2EXP: return _mul_2exp(o, s[0], s[1], 0);
        case SLP_OP_DIV_2EXP: return _mul_2exp(o, s[0], s[1], 1);

        /* INV and the divisions, which may fail */
        default: return NULL;
    }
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

int
_slp_lower_mpn_mod(slp_t q, const slp_t p, slp_arena_ptr a)
{
    slp_lower_mpn_struct o;
    slong ix, k, nr = 4;
    uint32_t * t;
    uint8_t * type;
    int status;

    FLINT_ASSERT(_slp_ctx_mpn_mod(p->ctx) != 0);
    FLINT_ASSERT(_slp_ctx_limb(q->ctx) == 64);

    for (k = 0; k < p->nr_vals; k++)
        if (p->vals[k].lanes != 1)
            return SLP_ERR_UNSUPPORTED;

    o.q = q;
    o.p = p;
    o.a = a;
    o.k = MPN_MOD_CTX_NLIMBS(p->ctx);
    o.n = MPN_MOD_CTX_MODULUS(p->ctx);
    o.top = _slp_arena_alloc(a, o.k * sizeof(ulong));
    mpn_sub_1(o.top, o.n, o.k, 1);
    o.bits = 64 * (o.k - 1) + ((o.top[o.k - 1] == 0) ? 0 : FLINT_BIT_COUNT(o.top[o.k - 1]));
    /* (n has one bit more than n - 1 if it is a power of 2, and only then) */
    o.mask = (64 * (o.k - 1) + FLINT_BIT_COUNT(o.n[o.k - 1]) != o.bits);

    for (ix = 0; ix < p->nr_ins; ix++)
        nr = FLINT_MAX(nr, FLINT_MAX(slp_ins_nr_slots(p->ins + ix), p->ins[ix].nr_out));
    t = _slp_arena_alloc(a, o.k * nr * sizeof(uint32_t));
    type = _slp_arena_alloc(a, o.k * nr);
    o.ins = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.limb = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val *));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.map[k] = SLP_NONE;
        o.limb[k] = NULL;
    }

    status = _signature(&o);
    if (status != SLP_SUCCESS)
        return status;
    _slp_words_init(&o.w, q, a);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int any = 0;

        for (k = 0; k < ins->nr_in; k++)
            any |= (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN);
        for (k = 0; k < ins->nr_out; k++)
            any |= (p->vals[ins->out0 + k].type == SLP_MAIN);

        if (!any || (ins->op <= SLP_OP_FI && ins->op != SLP_OP_RETURN && ins->op != SLP_OP_SEAM))
            status = _copy(&o, ix, t, type);
        else if (ins->op >= SLP_OP_LOAD && ins->op <= SLP_OP_STORE_IF)
            status = _memory(&o, ins);
        else if (ins->op == SLP_OP_EQ || ins->op == SLP_OP_NE)
        {
            const slp_val * x = _limbs(&o, s[0]);

            o.map[ins->out0] = _equal(&o, x, _limbs(&o, s[1]), ins->op == SLP_OP_NE);
        }
        else if (ins->nr_out != 1 || p->vals[ins->out0].type != SLP_MAIN || (o.limb[ins->out0] = _ring(&o, ins)) == NULL)
            status = SLP_ERR_UNSUPPORTED;
        if (status != SLP_SUCCESS)
            return status;
    }

    return SLP_SUCCESS;
}
