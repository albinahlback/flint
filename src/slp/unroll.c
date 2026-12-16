/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "gr.h"
#include "slp.h"

/* A loop whose body is straight (no loop, if or return) and short, and
 * uses its index only as the index of loads and stores, at small offsets,
 * is unrolled into u copies of its body (u = 2, 4 or 8):
 *
 *     rem = n & (u - 1)
 *     loop rem (min 0): body                  (the rest)
 *     m = n >> log2(u)
 *     loop m (min min / u, mult mult / u or 1): with i = rem + (k << log2(u)),
 *         body at i, body at i + 1, ..., body at i + u - 1
 *
 * where the rest is left out (and i = k << log2(u)) if u divides mult, or
 * n is a constant that it divides.  A copy reads the next values of the
 * copy before it for the carried values, and its loads and stores are at
 * the offsets plus its number.  Everything else is copied as it is. */

/* The most instructions of a body that is unrolled, and the most it may
 * have for 4 copies (else 2), or 8 if it carries two carries or more: the
 * flags then trade between their chains once a run of the copies. */
#define UNROLL_BODY     32
#define UNROLL_BODY_4   8
#define UNROLL_BODY_8   6

/* The farthest offset from the index of a load or store in a loop that is
 * unrolled: the copies are then in what loads and stores at a pointer
 * reach, pairs included. */
#define UNROLL_OFF      28

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_val * map;              /* value of p -> value of q */
    uint32_t * imap;            /* instruction of p -> of q, for begins */
    uint32_t * tmp;             /* room for the operands of an instruction */
}
slp_unroll_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The value of q for v of p, making constants as needed. */
static slp_val
_map(slp_unroll_struct * o, uint32_t v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;

    if (o->map[v] != SLP_NONE)
        return o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_unroll: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* Appends to q the instruction ix of p, with its operands mapped; a load or
 * store at index then is at i instead, and delta further. */
static void
_copy_ins(slp_unroll_struct * o, slong ix, slp_val index, slp_val i, int32_t delta)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr_slots = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    unsigned op = ins->op;
    slp_ins_ptr out;
    uint32_t * u;

    /* constants first, as they reserve their own space; the index of a
       load or store at index is i */
    for (k = 0; k < nr_in; k++)
        o->tmp[k] = (index != SLP_NONE && s[k] == index) ? i : _map(o, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr_slots > 4) ? nr_slots : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;

    u = _slp_ins_alloc_slots(q, out, nr_slots);
    for (k = 0; k < nr_in; k++)
        u[k] = o->tmp[k];
    for (k = nr_in; k < nr_slots; k++)
        u[k] = s[k];

    /* immediates naming values or instructions */
    switch (op)
    {
        case SLP_OP_LOOP_END:
            u[nr_in] = o->map[s[nr_in]];
            break;
        case SLP_OP_DO_END:
        case SLP_OP_ELSE:
        case SLP_OP_FI:
            u[nr_in] = o->imap[s[nr_in]];
            break;
        case SLP_OP_LOAD:
            if (s[0] == index && index != SLP_NONE)
                u[2] = (uint32_t) ((int32_t) s[2] + delta);
            break;
        case SLP_OP_STORE:
            if (s[1] == index && index != SLP_NONE)
                u[3] = (uint32_t) ((int32_t) s[3] + delta);
            break;
        default:
            break;
    }

    if (ins->nr_out == 0)
        out->out0 = SLP_NONE;
    else
    {
        out->out0 = (slp_val) q->nr_vals;
        for (k = 0; k < ins->nr_out; k++)
        {
            slp_val r = (slp_val) q->nr_vals++;

            q->vals[r].type = p->vals[ins->out0 + k].type;
            q->vals[r].kind = SLP_VAL_INS;
            q->vals[r].aux = (uint32_t) q->nr_ins;
            o->map[ins->out0 + k] = r;
        }
    }

    o->imap[ix] = (uint32_t) q->nr_ins;
    q->nr_ins++;
}

/* How many copies of the body of the loop at instruction ix of p to make,
 * or 1 if it is not unrolled; *end is then set to its LOOP_END. */
static int
_factor(const slp_unroll_struct * o, slong ix, slong * end)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    slp_val index = B->out0;
    slong e, k, nc = 0;

    for (e = ix + 1; e < p->nr_ins && e - ix <= UNROLL_BODY + 1; e++)
    {
        slp_ins_srcptr ins = p->ins + e;
        const uint32_t * s = _slots(p, ins);
        unsigned op = ins->op;
        int i = (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1 : -1;

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] == index && k != i)
                return 1;
        if (op == SLP_OP_LOOP_END)
        {
            *end = e;
            for (k = 1; k < B->nr_in; k++)
            {
                slong j;

                /* a carried value that is the carry into an ADC or SBB */
                for (j = ix + 1; j < e; j++)
                    if ((p->ins[j].op == SLP_OP_ADC || p->ins[j].op == SLP_OP_SBB)
                            && p->ins[j].in[2] == index + k)
                        break;
                nc += (j < e);
            }
            return (e - ix - 1 <= UNROLL_BODY_8 && nc >= 2) ? 8
                : (e - ix - 1 <= UNROLL_BODY_4) ? 4 : 2;
        }
        if (op <= SLP_OP_FI)
            return 1;
        if (i >= 0 && s[i] == index
                && ((int32_t) s[i + 2] < -UNROLL_OFF || (int32_t) s[i + 2] > UNROLL_OFF))
            return 1;
    }
    return 1;
}

/* Copies of the body of the loop at instruction ix of p (to end) into q,
 * from carried values c of q, with its index at i; the next values of the
 * last are written to next. */
static void
_copies(slp_unroll_struct * o, slong ix, slong end, const slp_val * c, slp_val i,
        slong u, slp_val * next)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    const uint32_t * e = _slots(p, p->ins + end);
    slong nr = B->nr_in - 1, j, k, x;

    for (k = 0; k < nr; k++)
        next[k] = c[k];
    for (j = 0; j < u; j++)
    {
        for (k = 0; k < nr; k++)
            o->map[B->out0 + 1 + k] = next[k];
        for (x = ix + 1; x < end; x++)
            _copy_ins(o, x, B->out0, i, (int32_t) j);
        /* (all read before the carried values change) */
        for (k = 0; k < nr; k++)
            next[k] = _map(o, e[k]);
    }
}

/* Appends to q the loop at instruction ix of p (to end) unrolled into u
 * copies. */
static void
_unrolled(slp_unroll_struct * o, slong ix, slong end, slong u)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr B = p->ins + ix, E = p->ins + end;
    const uint32_t * s = _slots(p, B);
    slong nr = B->nr_in - 1, k, sh = (u == 2) ? 1 : (u == 4) ? 2 : 3;
    int32_t min = (int32_t) s[nr + 1], mult = (int32_t) s[nr + 2];
    slp_val n = _map(o, s[0]), rem = SLP_NONE, m, i, * c, * next;
    slp_val_info_srcptr nv = p->vals + s[0];
    slp_loop l;
    int rest = (mult % u != 0), cn = (nv->kind == SLP_VAL_CONST);
    int64_t w = cn ? (int64_t) p->cst64[nv->aux] : 0;

    c = flint_malloc(2 * FLINT_MAX(nr, 1) * sizeof(slp_val));
    next = c + FLINT_MAX(nr, 1);
    for (k = 0; k < nr; k++)
        c[k] = _map(o, s[1 + k]);

    /* (a constant trip count is split here, as nothing simplifies the
       program after) */
    if (cn)
        rest = ((w & (u - 1)) != 0);

    /* (constants are made before the room for the instructions, as they
       take room of their own) */
    if (rest)
    {
        slp_val mask = slp_const_z64(q, cn ? (w & (u - 1)) : (u - 1));

        slp_fit_length(q, 3, 2 + nr, 3 + nr);
        rem = cn ? mask : slp_and(q, n, mask);
        l = slp_loop_begin(q, rem, cn ? (int32_t) (w & (u - 1)) : 0, 1, nr, c);
        for (k = 0; k < nr; k++)
            c[k] = slp_loop_carried(l, k);
        _copies(o, ix, end, c, slp_loop_index(l), 1, next);
        slp_fit_length(q, 1, nr, 1 + nr);
        slp_loop_end(q, l, next, c);
    }

    /* (no main loop for a constant trip count below u) */
    if (!cn || (w >> sh) != 0)
    {
        slp_val shift = slp_const_z64(q, sh), kw;

        m = cn ? slp_const_z64(q, w >> sh) : SLP_NONE;
        slp_fit_length(q, 4, 4 + nr, 3 + nr);
        if (!cn)
            m = slp_div_2exp(q, n, shift);
        l = slp_loop_begin(q, m, cn ? (int32_t) (w >> sh) : (min >> sh),
                (mult % u == 0) ? mult / (int32_t) u : 1, nr, c);
        for (k = 0; k < nr; k++)
            c[k] = slp_loop_carried(l, k);
        kw = slp_mul_2exp(q, slp_loop_index(l), shift);
        i = rest ? slp_add(q, rem, kw) : kw;
        _copies(o, ix, end, c, i, u, next);
        slp_fit_length(q, 1, nr, 1 + nr);
        slp_loop_end(q, l, next, c);
    }

    for (k = 0; k < nr; k++)
        o->map[E->out0 + k] = c[k];
    flint_free(c);
}

/* The signature of p, unchanged. */
static void
_signature(slp_unroll_struct * o)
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

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
        slp_arr_len(q, (slp_arr) k, _map(o, p->arrs[k].len));
}

slong
_slp_unroll(slp_t q, const slp_t p, slp_arena_ptr a)
{
    slp_unroll_struct o;
    slong ix, end, u, nr = 0, width = 1;

    o.p = p;
    o.q = q;

    /* (q is left empty if nothing is unrolled) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && _factor(&o, ix, &end) > 1)
            break;
    if (ix == p->nr_ins)
        return 0;

    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    memset(o.map, 0xff, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.imap = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, p->ins[ix].nr_in);
    o.tmp = _slp_arena_alloc(a, width * sizeof(uint32_t));

    _signature(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (u = _factor(&o, ix, &end)) > 1)
        {
            _unrolled(&o, ix, end, u);
            ix = end;
            nr++;
        }
        else
            _copy_ins(&o, ix, SLP_NONE, SLP_NONE, 0);
    }

    return nr;
}
