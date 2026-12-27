/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "gr.h"
#include "slp.h"
#include "jit.h"

/* Values of several lanes split into parts that a register holds.
 *
 * With registers of W lanes of MAIN, a MAIN value of L lanes becomes
 * floor(L / W) values of W lanes (the lanes 0 to W - 1, and so on), and a
 * scalar for each lane left; and so does one of CARRY, if the target has SEL
 * on vectors (its CARRYs are then masks).  Z64 values, for which no target
 * has vectors yet, become L scalars, as all do if W = 1.
 *
 * An op that the target has on W lanes is done on each part, a shift or
 * rotation if it is by the same count in all lanes.  Any other is
 * done on each lane, and its result put together by a BROADCAST of the
 * first lane and INSERTs of the others.  The lanes of such a value are kept
 * as well, so that another op done by lanes takes them from there and not
 * by an EXTRACT; the vector is then left to dce if nothing uses it.  Loops
 * and ifs pass on the parts.
 *
 * Each part of the result of a PERM is a part of its operand, if it is all of
 * its lanes in order, or a PERM of it, if the target has that (see
 * _slp_perm_kind), else it is put together from lanes.
 *
 * Limbs of 64 bits whose elements in memory are narrower are loaded and stored by
 * lanes, as no target has that for vectors.
 *
 * A LOAD_IF or STORE_IF by lanes, or by one condition for all, is an if around
 * loads or stores, a BITS by lanes shifts and masks, and a MADD52LO or MADD52HI
 * a product, shifts and a sum: no target need have them on scalars.
 *
 * So every program is split into one that the target can do, if maybe
 * slowly. */

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    const uint8_t * lanes;  /* op -> the lanes the target has it on */
    int w;                  /* the lanes of a register */
    int masks;              /* whether CARRY has vectors */
    slong * at;             /* value of p -> its place in part and lane */
    slp_val * part;         /* its parts */
    slp_val * lane;         /* its lanes where they are scalars of q, or SLP_NONE */
    uint32_t * imap;        /* instruction of p -> of q, for begins */
    slp_arena_ptr a;
}
slp_split_struct;

/* The operand slots of ins of p. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Whether v of p is of a type that has vectors. */
static int
_has_vec(const slp_split_struct * o, slp_val v)
{
    int type = o->p->vals[v].type;

    return o->w > 1 && (type == SLP_MAIN || (type == SLP_CARRY && o->masks));
}

/* Whether the elements of array arr of p are loaded and stored one by one. */
static int
_by_element(const slp_split_struct * o, slp_arr arr)
{
    return o->p->arrs[arr].type == SLP_MAIN && _slp_ctx_limb(o->p->ctx) == 64 && _slp_elem_size(o->p, arr) < 8;
}

/* The parts of v of p that are vectors, and all its parts. */
static int
_nr_vec(const slp_split_struct * o, slp_val v)
{
    return _has_vec(o, v) ? o->p->vals[v].lanes / o->w : 0;
}

static int
_nr_part(const slp_split_struct * o, slp_val v)
{
    int n = _nr_vec(o, v);

    return n + (o->p->vals[v].lanes - n * o->w);
}

/* The lanes of part k of v of p, the first of them being *l. */
static int
_part_lanes(const slp_split_struct * o, slp_val v, int k, int * l)
{
    int n = _nr_vec(o, v);

    *l = (k < n) ? k * o->w : n * o->w + (k - n);
    return (k < n) ? o->w : 1;
}

/* Part k of v of p. */
static slp_val
_part(slp_split_struct * o, slp_val v, int k)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info = p->vals + v;
    slp_val * r = o->part + o->at[v] + k;

    if (*r == SLP_NONE)
    {
        FLINT_ASSERT(info->kind == SLP_VAL_CONST);
        if (info->type == SLP_Z64)
            *r = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
        else if (info->type == SLP_CARRY)
            *r = slp_const_carry(o->q, (int) p->cst64[info->aux]);
        else
            *r = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));
    }

    return *r;
}

/* Lane l of v of p, as a scalar.  (An EXTRACT made here is not kept, as it
 * may be inside of a loop or if that v is used after.) */
static slp_val
_lane(slp_split_struct * o, slp_val v, int l)
{
    int n = _nr_vec(o, v);
    slp_val r = o->lane[o->at[v] + l];

    if (r != SLP_NONE)
        return r;
    if (l >= n * o->w)
        return _part(o, v, n + (l - n * o->w));

    r = _part(o, v, l / o->w);
    slp_fit_length(o->q, 1, 1, 0);
    return slp_extract(o->q, r, l % o->w);
}

/* Makes part k of v of p from its lanes, which are set. */
static void
_part_from_lanes(slp_split_struct * o, slp_val v, int k)
{
    const slp_val * s = o->lane + o->at[v];
    int l, j, w = _part_lanes(o, v, k, &l);
    slp_val r = s[l];

    if (w > 1)
    {
        slp_fit_length(o->q, w, w, 0);
        r = slp_broadcast(o->q, r, w);
        for (j = 1; j < w; j++)
            if (s[l + j] != s[l])
                r = slp_insert(o->q, r, j, s[l + j]);
    }
    o->part[o->at[v] + k] = r;
}

/* Makes all of them. */
static void
_from_lanes(slp_split_struct * o, slp_val v)
{
    int k;

    for (k = 0; k < _nr_part(o, v); k++)
        _part_from_lanes(o, v, k);
}

/* Makes part k of r of p, that the PERM ix of v is. */
static void
_perm(slp_split_struct * o, slp_val r, int k, slp_val v, const uint8_t * ix)
{
    int l, j, i, w = _part_lanes(o, r, k, &l), from, kind = SLP_PERM_ANY;
    uint8_t iy[64];

    ix += l;
    from = ix[0] / o->w;
    if (w > 1 && from < _nr_vec(o, v))
    {
        for (j = 0; j < w && ix[j] / w == from; j++)
            iy[j] = ix[j] % w;
        if (j == w)
            kind = _slp_perm_kind(&i, iy, w);
    }

    if (kind == SLP_PERM_SAME)
        o->part[o->at[r] + k] = _part(o, v, from);
    else if (kind != SLP_PERM_ANY && o->lanes[SLP_OP_PERM] == w)
    {
        slp_val a = _part(o, v, from);

        slp_fit_length(o->q, 1, 1, 0);
        o->part[o->at[r] + k] = slp_perm(o->q, a, iy, w);
    }
    else
    {
        for (j = 0; j < w; j++)
            o->lane[o->at[r] + l + j] = _lane(o, v, ix[j]);
        _part_from_lanes(o, r, k);
    }
}

/* Appends op with the operands and immediates t (nr_in and nr of them) and
 * nr_out outputs, to be given their types and lanes, and returns it. */
static slp_ins_ptr
_append(slp_split_struct * o, slp_ins_srcptr ins, slong nr_in, slong nr, const uint32_t * t, slong nr_out)
{
    slp_ptr q = o->q;
    slp_ins_ptr out;
    uint32_t * u;
    slong k;

    slp_fit_length(q, 1, nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = nr_in;
    out->nr_out = nr_out;
    out->out0 = (nr_out == 0) ? SLP_NONE : (uint32_t) q->nr_vals;
    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];
    q->nr_vals += nr_out;
    q->nr_ins++;
    return out;
}

/* Sets value r of q, an output of the last instruction, to one of the type
 * of v of p, of w lanes. */
static void
_out(slp_split_struct * o, slp_val r, slp_val v, int w)
{
    slp_val_info_ptr info = o->q->vals + r;

    info->type = o->p->vals[v].type;
    info->kind = SLP_VAL_INS;
    info->lanes = w;
    info->aux = (uint32_t) (o->q->nr_ins - 1);
}

/* An instruction that passes on parts: of control flow, or on scalars. */
static int
_parts(slp_split_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), nr_in = 0, nr_out = 0, k, n;
    slp_op_t op = (slp_op_t) ins->op;
    slp_ins_ptr out;
    uint32_t * t;
    slp_val r;
    int j, l, w;

    for (k = 0; k < ins->nr_in; k++)
        nr_in += (s[k] == SLP_NONE) ? 1 : _nr_part(o, s[k]);
    for (k = 0; k < ins->nr_out; k++)
        nr_out += _nr_part(o, ins->out0 + k);
    if (nr_in > UINT8_MAX || nr_out > UINT8_MAX)
        return SLP_ERR_UNSUPPORTED;

    t = _slp_arena_alloc(o->a, (nr_in + nr - ins->nr_in + 1) * sizeof(uint32_t));
    for (k = 0, n = 0; k < ins->nr_in; k++)
        if (s[k] == SLP_NONE)
            t[n++] = SLP_NONE;
        else
            for (j = 0; j < _nr_part(o, s[k]); j++)
                t[n++] = _part(o, s[k], j);
    for ( ; k < nr; k++)
        t[n++] = s[k];

    /* immediates naming values or instructions */
    if (op == SLP_OP_LOOP_END || op == SLP_OP_SEAM)
        t[nr_in] = _part(o, s[ins->nr_in], 0);
    else if (op == SLP_OP_DO_END || op == SLP_OP_ELSE || op == SLP_OP_FI)
        t[nr_in] = o->imap[s[ins->nr_in]];

    out = _append(o, ins, nr_in, n, t, nr_out);
    o->imap[ix] = (uint32_t) (o->q->nr_ins - 1);
    r = out->out0;
    for (k = 0; k < ins->nr_out; k++)
        for (j = 0; j < _nr_part(o, ins->out0 + k); j++)
        {
            w = _part_lanes(o, ins->out0 + k, j, &l);
            _out(o, r, ins->out0 + k, w);
            o->part[o->at[ins->out0 + k] + j] = r++;
        }

    return SLP_SUCCESS;
}

/* a or b, or b if a is SLP_NONE. */
static slp_val
_or(slp_split_struct * o, slp_val a, slp_val b)
{
    if (a == SLP_NONE)
        return b;
    slp_fit_length(o->q, 1, 1, 0);
    return slp_or(o->q, a, b);
}

/* The zero of the type of v of p, a constant. */
static int
_zero(slp_val * r, slp_split_struct * o, slp_val v)
{
    gr_ctx_struct * ctx = o->p->ctx;
    gr_ptr x;
    int status;

    if (o->p->vals[v].type == SLP_Z64)
    {
        *r = slp_const_z64(o->q, 0);
        return SLP_SUCCESS;
    }

    GR_TMP_INIT(x, ctx);
    status = gr_zero(x, ctx);
    if (status == GR_SUCCESS)
        *r = slp_const_main(o->q, x);
    GR_TMP_CLEAR(x, ctx);
    return (status == GR_SUCCESS) ? SLP_SUCCESS : SLP_ERR_UNSUPPORTED;
}

/* The LOAD_IF or STORE_IF ix of p: by parts where the condition has vectors that
 * the target does it by, and else in ifs, one around all parts if there is
 * one condition. */
static int
_conditional(slp_split_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slp_op_t op = (slp_op_t) ins->op;
    int load = (op == SLP_OP_LOAD_IF), at = !load;
    slp_val v = load ? ins->out0 : s[0], c = s[at + 1], i = _part(o, s[at], 0), a, zero = SLP_NONE;
    slp_arr arr = s[ins->nr_in];
    int32_t off = (int32_t) s[ins->nr_in + 1];
    int j, l, w, nr = _nr_part(o, v), lanes = p->vals[v].lanes, vec;
    int one = (p->vals[c].lanes == 1 && !_by_element(o, arr));
    slp_val * t, * r;
    slp_cond h;

    if (off > INT32_MAX - lanes || nr > UINT8_MAX)
        return SLP_ERR_UNSUPPORTED;
    if (load && _zero(&zero, o, v) != SLP_SUCCESS)
        return SLP_ERR_UNSUPPORTED;

    if (one)
    {
        t = _slp_arena_alloc(o->a, 3 * nr * sizeof(slp_val));
        r = t + nr;
        a = SLP_NONE;
        if (load && _nr_vec(o, v) != 0)
        {
            slp_fit_length(q, 1, 1, 0);
            a = slp_broadcast(q, zero, o->w);
        }
        /* (first what makes constants) */
        c = _part(o, c, 0);
        for (j = 0; j < nr; j++)
            r[nr + j] = load ? SLP_NONE : _part(o, v, j);

        slp_fit_length(q, nr + 3, 2 * nr, 2 * nr + 2);
        h = slp_if(q, c, load ? nr : 0);
        for (j = 0; j < nr; j++)
        {
            w = _part_lanes(o, v, j, &l);
            if (load) t[j] = slp_load_lanes(q, arr, i, off + l, w);
            else slp_store(q, arr, i, off + l, r[nr + j]);
        }
        if (load)
        {
            slp_else(q, h, t);
            for (j = 0; j < nr; j++)
                t[j] = (j < _nr_vec(o, v)) ? a : zero;
        }
        slp_fi(q, h, t, r);
        for (j = 0; load && j < nr; j++)
            o->part[o->at[v] + j] = r[j];
        return SLP_SUCCESS;
    }

    vec = (o->lanes[op] == o->w && _has_vec(o, v) && _has_vec(o, c) && !_by_element(o, arr)) ? _nr_vec(o, v) : 0;
    for (j = 0; j < vec; j++)
    {
        slp_val b = _part(o, c, j);

        a = load ? SLP_NONE : _part(o, v, j);
        slp_fit_length(q, 1, 1, 5);
        if (load)
            o->part[o->at[v] + j] = slp_load_if(q, arr, i, off + j * o->w, b, o->w);
        else
            slp_store_if(q, arr, i, off + j * o->w, b, a);
    }

    for (l = vec * o->w; l < lanes; l++)
    {
        slp_val b = _lane(o, c, (p->vals[c].lanes == 1) ? 0 : l), x;

        a = load ? SLP_NONE : _lane(o, v, l);
        slp_fit_length(q, 4, 2, 0);
        h = slp_if(q, b, load);
        if (load)
        {
            x = slp_load(q, arr, i, off + l);
            slp_else(q, h, &x);
            slp_fi(q, h, &zero, &x);
            o->lane[o->at[v] + l] = x;
        }
        else
        {
            slp_store(q, arr, i, off + l, a);
            slp_fi(q, h, NULL, NULL);
        }
    }
    for (j = vec; load && j < nr; j++)
        _part_from_lanes(o, v, j);
    return SLP_SUCCESS;
}

/* The BITS ix of p. */
static void
_bits(slp_split_struct * o, slong ix)
{
    slp_ptr q = o->q;
    slp_ins_srcptr ins = o->p->ins + ix;
    slp_val r = ins->out0, n = _part(o, ins->in[0], 0), a, k, one, zero;
    int l, j, lanes = o->p->vals[r].lanes, vec = (o->lanes[SLP_OP_BITS] == o->w) ? _nr_vec(o, r) : 0;

    for (j = 0; j < vec; j++)
    {
        k = slp_const_z64(q, j * o->w);
        slp_fit_length(q, 2, 2, 0);
        a = (j == 0) ? n : slp_div_2exp(q, n, k);
        o->part[o->at[r] + j] = slp_bits(q, a, o->w);
    }

    one = slp_const_z64(q, 1);
    zero = slp_const_z64(q, 0);
    for (l = vec * o->w; l < lanes; l++)
    {
        k = slp_const_z64(q, l);
        slp_fit_length(q, 3, 3, 0);
        a = (l == 0) ? n : slp_div_2exp(q, n, k);
        o->lane[o->at[r] + l] = slp_ne(q, slp_and(q, a, one), zero);
    }
    for (j = vec; j < _nr_part(o, r); j++)
        _part_from_lanes(o, r, j);
}

/* The MADD52LO or MADD52HI op on scalars t of q. */
static slp_val
_madd52(slp_split_struct * o, slp_op_t op, const uint32_t * t)
{
    slp_ptr q = o->q;
    slp_val k = slp_const_z64(q, 12), a;

    slp_fit_length(q, 5, 5, 0);
    if (op == SLP_OP_MADD52LO)
        /* (the bits from 52 on of the product, and of its factors, go) */
        a = slp_mul_2exp(q, slp_mullo(q, t[0], t[1]), k);
    else
    {
        /* the bits from 40 on of the product, as it is taken times 2^24 */
        a = slp_mul_2exp(q, t[0], k);
        a = slp_mulhi(q, a, (t[0] == t[1]) ? a : slp_mul_2exp(q, t[1], k));
    }
    return slp_add(q, slp_div_2exp(q, a, k), t[2]);
}

static int
_instruction(slp_split_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0, a;
    uint32_t t[8];
    slong k;
    int l, j, w, vec, lanes, count, madd = (op == SLP_OP_MADD52LO || op == SLP_OP_MADD52HI);

    if (op == SLP_OP_LOAD_IF || op == SLP_OP_STORE_IF)
        return _conditional(o, ix);
    if (op == SLP_OP_BITS)
    {
        _bits(o, ix);
        return SLP_SUCCESS;
    }

    /* (an EXTRACT, an ANY and a STORE have no result that is a vector) */
    lanes = (op == SLP_OP_EXTRACT || op == SLP_OP_ANY || op == SLP_OP_STORE) ? p->vals[s[0]].lanes
          : (r != SLP_NONE) ? p->vals[r].lanes : 1;
    if (op <= SLP_OP_FI || (lanes == 1 && !madd))
        return _parts(o, ix);

    switch (op)
    {
        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        {
            int load = (op == SLP_OP_LOAD);
            slp_val v = load ? r : s[0];
            int32_t off = (int32_t) s[load ? 2 : 3];

            if (off > INT32_MAX - lanes)
                return SLP_ERR_UNSUPPORTED;
            if (_by_element(o, s[load ? 1 : 2]))
            {
                a = _part(o, s[load ? 0 : 1], 0);
                for (l = 0; l < lanes; l++)
                {
                    slp_val x = load ? SLP_NONE : _lane(o, v, l);

                    slp_fit_length(q, 1, 1, 0);
                    if (load)
                        o->lane[o->at[v] + l] = slp_load(q, s[1], a, off + l);
                    else
                        slp_store(q, s[2], a, off + l, x);
                }
                if (load)
                    _from_lanes(o, v);
                return SLP_SUCCESS;
            }
            for (j = 0; j < _nr_part(o, v); j++)
            {
                w = _part_lanes(o, v, j, &l);
                a = _part(o, s[load ? 0 : 1], 0);
                slp_fit_length(q, 1, 1, 0);
                if (load)
                    o->part[o->at[v] + j] = slp_load_lanes(q, s[1], a, off + l, w);
                else
                    slp_store(q, s[2], a, off + l, _part(o, v, j));
            }
            return SLP_SUCCESS;
        }

        case SLP_OP_BROADCAST:
            a = _part(o, s[0], 0);
            for (l = 0; l < lanes; l++)
                o->lane[o->at[r] + l] = a;
            if (_nr_vec(o, r) != 0)
            {
                slp_fit_length(q, 1, 1, 0);
                t[0] = slp_broadcast(q, a, o->w);
            }
            /* (one register for all) */
            for (j = 0; j < _nr_part(o, r); j++)
                o->part[o->at[r] + j] = (j < _nr_vec(o, r)) ? t[0] : a;
            return SLP_SUCCESS;

        case SLP_OP_INSERT:
        case SLP_OP_MOVE:
            for (j = 0; j < _nr_part(o, r); j++)
                o->part[o->at[r] + j] = _part(o, s[0], j);
            for (l = 0; l < lanes; l++)
                o->lane[o->at[r] + l] = o->lane[o->at[s[0]] + l];
            if (op == SLP_OP_MOVE)
                return SLP_SUCCESS;

            a = _part(o, s[1], 0);
            l = (int) s[2];
            o->lane[o->at[r] + l] = a;
            j = _nr_vec(o, r);
            if (l >= j * o->w)
                o->part[o->at[r] + j + (l - j * o->w)] = a;
            else
            {
                slp_fit_length(q, 1, 1, 0);
                j = l / o->w;
                o->part[o->at[r] + j] = slp_insert(q, o->part[o->at[r] + j], l % o->w, a);
            }
            return SLP_SUCCESS;

        case SLP_OP_EXTRACT:
            o->part[o->at[r]] = _lane(o, s[0], (int) s[1]);
            return SLP_SUCCESS;

        case SLP_OP_PERM:
        {
            const uint8_t * ix = p->perm + s[1];

            /* (those that are scalars already) */
            for (l = 0; l < lanes; l++)
                o->lane[o->at[r] + l] = o->lane[o->at[s[0]] + ix[l]];
            for (j = 0; j < _nr_part(o, r); j++)
                _perm(o, r, j, s[0], ix);
            return SLP_SUCCESS;
        }

        case SLP_OP_ANY:
            /* of the OR of the vectors, and then with the scalars */
            a = SLP_NONE;
            if (_nr_vec(o, s[0]) != 0 && o->lanes[op] == o->w && o->lanes[SLP_OP_OR] == o->w)
            {
                for (j = 0; j < _nr_vec(o, s[0]); j++)
                    a = _or(o, a, _part(o, s[0], j));
                slp_fit_length(q, 1, 1, 0);
                a = slp_any(q, a);
                l = _nr_vec(o, s[0]) * o->w;
            }
            else
                l = 0;
            for ( ; l < lanes; l++)
                a = _or(o, a, _lane(o, s[0], l));
            o->part[o->at[r]] = a;
            return SLP_SUCCESS;

        default:
            break;
    }

    /* on vectors, if the target has the op on them, and they are of types
       that have vectors (or a scalar count) */
    count = ((slp_op_info[op].flags & SLP_OP_SHIFT) && p->vals[s[1]].lanes == 1);
    vec = (o->lanes[op] == o->w);
    for (k = 0; k < ins->nr_out; k++)
        vec &= _has_vec(o, r + k);
    for (k = 0; k < ins->nr_in; k++)
        vec &= (_has_vec(o, s[k]) || (k == 1 && count));

    FLINT_ASSERT(ins->nr_in <= 4 && slp_ins_nr_slots(ins) == ins->nr_in);
    if (vec)
    {
        for (j = 0; j < _nr_part(o, r); j++)
        {
            for (k = 0; k < ins->nr_in; k++)
                t[k] = _part(o, s[k], (k == 1 && count) ? 0 : j);
            if (madd && _part_lanes(o, r, j, &l) == 1)
            {
                o->part[o->at[r] + j] = _madd52(o, op, t);
                continue;
            }
            a = _append(o, ins, ins->nr_in, ins->nr_in, t, ins->nr_out)->out0;
            for (k = 0; k < ins->nr_out; k++)
            {
                _out(o, a + k, r + k, _part_lanes(o, r + k, j, &l));
                o->part[o->at[r + k] + j] = a + k;
            }
        }
        return SLP_SUCCESS;
    }

    for (l = 0; l < lanes; l++)
    {
        for (k = 0; k < ins->nr_in; k++)
            t[k] = _lane(o, s[k], (k == 1 && count) ? 0 : l);
        if (madd)
        {
            o->lane[o->at[r] + l] = _madd52(o, op, t);
            continue;
        }
        a = _append(o, ins, ins->nr_in, ins->nr_in, t, ins->nr_out)->out0;
        for (k = 0; k < ins->nr_out; k++)
        {
            _out(o, a + k, r + k, 1);
            o->lane[o->at[r + k] + l] = a + k;
        }
    }
    for (k = 0; k < ins->nr_out; k++)
        _from_lanes(o, r + k);
    return SLP_SUCCESS;
}

/* The signature of p, unchanged. */
static void
_signature(slp_split_struct * o)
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
            o->part[o->at[g->idx]] = slp_scalar(q, (slp_type_t) p->vals[g->idx].type);
    }
    _slp_copy_words(q, p);

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, (slp_arr) k, _part(o, p->arrs[k].len, 0));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, (slp_arr) k, _part(o, p->arrs[k].times, 0));
    }
}

int
_slp_split(slp_t q, const slp_t p, const uint8_t * lanes, slp_arena_ptr a)
{
    slp_split_struct o;
    slong ix, k, n = 0;
    int status = SLP_SUCCESS;

    o.p = p;
    o.q = q;
    o.a = a;
    o.lanes = lanes;
    o.w = lanes[SLP_OP_BROADCAST];
    o.masks = (lanes[SLP_OP_SEL] == o.w);
    o.at = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slong));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.at[k] = n;
        n += p->vals[k].lanes;
    }
    o.part = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(slp_val));
    o.lane = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(slp_val));
    for (k = 0; k < n; k++)
        o.part[k] = o.lane[k] = SLP_NONE;
    o.imap = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));

    _signature(&o);
    for (ix = 0; ix < p->nr_ins && status == SLP_SUCCESS; ix++)
        status = _instruction(&o, ix);
    return status;
}
