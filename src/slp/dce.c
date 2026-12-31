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

/* What is kept is the least solution of these rules:
 *
 *  - STORE and RETURN are kept, and their operands are live;
 *  - another instruction outside the control ops is kept if one of its
 *    outputs is live, and then its operands are live;
 *  - carried value k of a loop is kept if it or result k is live, and then
 *    its initial value and next value k are live;
 *  - a loop or an if is kept if an instruction inside it is kept or one of
 *    its results is live; then its trip count, its condition (for a do
 *    loop) or its condition (for an if) is live;
 *  - result k of an if is kept if it is live, and then both yields k are
 *    live, and the else arm is kept.
 *
 * It is found by marking from the stores and returns: a forward pass
 * records the block structure and the roots, and a worklist then visits
 * every live value once, keeping what defines it together with the
 * enclosing blocks.  As values only become live when something kept needs
 * them, cycles that nothing outside needs (such as a counter only used to
 * update itself) stay dead.  This is linear in the size of p. */

typedef struct
{
    slp_srcptr p;
    char * live;            /* per value */
    char * keep;            /* per instruction; 2 for a root not yet done */
    uint32_t * parent;      /* per instruction: the innermost LOOP_BEGIN,
                               DO_BEGIN, IF (then arm) or ELSE (else arm)
                               containing it, or SLP_NONE */
    uint32_t * partner;     /* begin -> its end; FI -> its ELSE or SLP_NONE */
    uint32_t * work;        /* live values to visit */
    slong nr_work;
}
slp_dce_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The begin of an end instruction, or the IF of an ELSE.  LOOP_END refers
 * to the index of its loop, the others to the instruction. */
static uint32_t
_begin(slp_srcptr p, slp_ins_srcptr ins)
{
    uint32_t b = _slots(p, ins)[ins->nr_in];

    return (ins->op == SLP_OP_LOOP_END) ? p->vals[b].aux : b;
}

static void
_mark(slp_dce_struct * d, uint32_t v)
{
    if (v != SLP_NONE && !d->live[v])
    {
        d->live[v] = 1;
        d->work[d->nr_work++] = v;
    }
}

/* Keeps the block h (with its end, and its condition or trip count live),
 * and those around it. */
static void
_keep_block(slp_dce_struct * d, uint32_t h)
{
    slp_srcptr p = d->p;

    while (h != SLP_NONE && !d->keep[h])
    {
        slp_ins_srcptr ins = p->ins + h;
        uint32_t e;

        d->keep[h] = 1;

        if (ins->op == SLP_OP_ELSE)
        {
            h = d->parent[h];
            continue;
        }

        e = d->partner[h];
        d->keep[e] = 1;

        if (ins->op == SLP_OP_DO_BEGIN)
            _mark(d, _slots(p, p->ins + e)[0]);
        else    /* the trip count, or the condition of an if */
            _mark(d, _slots(p, ins)[0]);

        h = d->parent[h];
    }
}

static void
_keep_ins(slp_dce_struct * d, uint32_t ix)
{
    slp_srcptr p = d->p;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong k;

    if (d->keep[ix] == 1)
        return;

    d->keep[ix] = 1;
    for (k = 0; k < ins->nr_in; k++)
        _mark(d, s[k]);

    _keep_block(d, d->parent[ix]);
}

/* Records the structure, and marks the roots for _keep_ins; returns the
 * largest number of inputs or outputs of an instruction, and sets *depth
 * to the deepest nesting. */
static slong
_structure(slp_dce_struct * d, uint32_t * stack, slong * depth)
{
    slp_srcptr p = d->p;
    slong ix, k, nr = 0, width = 0;

    *depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        uint32_t b, h;

        width = FLINT_MAX(width, FLINT_MAX(ins->nr_in, ins->nr_out));
        d->parent[ix] = (nr != 0) ? stack[nr - 1] : SLP_NONE;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                stack[nr++] = ix;
                *depth = FLINT_MAX(*depth, nr);
                break;

            case SLP_OP_ELSE:
                stack[nr - 1] = ix;
                break;

            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                h = stack[--nr];
                b = _begin(p, ins);
                d->partner[b] = ix;
                d->partner[ix] = (h != b) ? h : SLP_NONE;
                d->parent[ix] = d->parent[b];
                break;

            /* (an ASSUME too: it carries a fact, and is dropped by isel) */
            case SLP_OP_STORE:
            case SLP_OP_STORE_IF:
            case SLP_OP_ASSUME:
            case SLP_OP_RETURN:
                d->keep[ix] = 2;
                for (k = 0; k < ins->nr_in; k++)
                    _mark(d, s[k]);
                break;

            default:
                break;
        }
    }

    return width;
}

/* Visits the live values until there are none left. */
static void
_drain(slp_dce_struct * d)
{
    slp_srcptr p = d->p;

    while (d->nr_work != 0)
    {
        slp_val v = d->work[--d->nr_work];
        slp_val_info_srcptr info = p->vals + v;
        slp_ins_srcptr ins, end;
        const uint32_t * s;
        uint32_t ix, b, k;

        if (info->kind != SLP_VAL_INS)
            continue;

        ix = info->aux;
        ins = p->ins + ix;
        s = _slots(p, ins);
        k = v - ins->out0;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
                _keep_block(d, ix);
                if (k != 0)     /* a carried value, not the index */
                {
                    end = p->ins + d->partner[ix];
                    _mark(d, s[k]);
                    _mark(d, _slots(p, end)[k - 1]);
                }
                break;

            case SLP_OP_LOOP_END:
                b = _begin(p, ins);
                _keep_block(d, b);
                _mark(d, _slots(p, p->ins + b)[1 + k]);
                _mark(d, s[k]);
                break;

            case SLP_OP_DO_BEGIN:
                end = p->ins + d->partner[ix];
                _keep_block(d, ix);
                _mark(d, s[k]);
                _mark(d, _slots(p, end)[1 + k]);
                break;

            case SLP_OP_DO_END:
                b = _begin(p, ins);
                _keep_block(d, b);
                _mark(d, _slots(p, p->ins + b)[k]);
                _mark(d, s[1 + k]);
                break;

            case SLP_OP_FI:
                /* an if with results has an else arm */
                b = d->partner[ix];
                _keep_block(d, b);
                _mark(d, _slots(p, p->ins + b)[k]);
                _mark(d, s[k]);
                break;

            default:
                _keep_ins(d, ix);
        }
    }
}

/* Rebuilding ****************************************************************/

typedef struct
{
    slp_ptr q;
    slp_val * map;          /* value of p -> value of q */
}
slp_dce_out_struct;

/* The value of q for the live value v of p, making constants as needed. */
static slp_val
_map(slp_dce_out_struct * o, slp_srcptr p, uint32_t v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;

    if (o->map[v] != SLP_NONE)
        return o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_dce: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* New outputs of the instruction just appended to q, for the outputs of
 * ins. */
static void
_outputs(slp_dce_out_struct * o, slp_srcptr p, slp_ins_srcptr ins)
{
    slp_ptr q = o->q;
    slp_ins_ptr out = q->ins + q->nr_ins;
    slong k;

    if (ins->nr_out == 0)
    {
        out->out0 = SLP_NONE;
        return;
    }

    out->out0 = q->nr_vals;
    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val r = q->nr_vals++;

        q->vals[r].type = p->vals[ins->out0 + k].type;
        q->vals[r].kind = SLP_VAL_INS;
        q->vals[r].lanes = p->vals[ins->out0 + k].lanes;
        q->vals[r].aux = q->nr_ins;
        o->map[ins->out0 + k] = r;
    }
}

/* Appends a copy of an instruction that is not a control op. */
static void
_copy_ins(slp_dce_out_struct * o, slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_ptr q = o->q;
    slong nr_slots = slp_ins_nr_slots(ins), k;
    uint32_t t[UINT8_MAX];
    uint32_t * u;
    slp_ins_ptr out;

    /* constants first, as they reserve their own space */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(o, p, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr_slots > 4) ? nr_slots : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;

    u = _slp_ins_alloc_slots(q, out, nr_slots);
    for (k = 0; k < ins->nr_in; k++)
        u[k] = t[k];
    for (k = ins->nr_in; k < nr_slots; k++)
        u[k] = s[k];

    _outputs(o, p, ins);
    q->nr_ins++;
}

/* The kept carried values of the loop ending at end, or results of the if
 * ending at end: their indices are written to kept, and their number is
 * returned.  carried is the first carried value, or SLP_NONE for an if. */
static slong
_kept_list(const slp_dce_struct * d, uint32_t * kept, slp_ins_srcptr end, slp_val carried)
{
    slong k, nr = 0;

    for (k = 0; k < end->nr_out; k++)
        if (d->live[end->out0 + k] || (carried != SLP_NONE && d->live[carried + k]))
            kept[nr++] = k;

    return nr;
}

/* The handle of an open block of q. */
typedef union
{
    slp_loop loop;
    slp_do dos;
    slp_cond cond;
}
slp_dce_block;

static void
_rebuild(slp_dce_out_struct * o, const slp_dce_struct * d, slp_arena_ptr ar,
        slong width, slong depth)
{
    slp_srcptr p = d->p;
    slp_ptr q = o->q;
    slong ix, j, nr, top = 0;
    uint32_t * kept = _slp_arena_alloc(ar, width * sizeof(uint32_t));
    slp_val * a = _slp_arena_alloc(ar, width * sizeof(slp_val));
    slp_val * r = _slp_arena_alloc(ar, width * sizeof(slp_val));
    slp_dce_block * blk = _slp_arena_alloc(ar, depth * sizeof(slp_dce_block));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_ins_srcptr end;
        slp_val c;

        if (!d->keep[ix])
            continue;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
                end = p->ins + d->partner[ix];
                nr = _kept_list(d, kept, end, ins->out0 + 1);
                c = _map(o, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, 1 + nr, 3 + nr);
                blk[top].loop = slp_loop_begin(q, c, (int32_t) s[ins->nr_in],
                                              (int32_t) s[ins->nr_in + 1], nr, a);
                q->ins[q->nr_ins - 1].flags = ins->flags;
                o->map[ins->out0] = slp_loop_index(blk[top].loop);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + 1 + kept[j]] = slp_loop_carried(blk[top].loop, j);
                top++;
                break;

            case SLP_OP_LOOP_END:
                nr = _kept_list(d, kept, ins, p->ins[_begin(p, ins)].out0 + 1);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_loop_end(q, blk[--top].loop, a, r);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = r[j];
                break;

            case SLP_OP_DO_BEGIN:
                end = p->ins + d->partner[ix];
                nr = _kept_list(d, kept, end, ins->out0);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, nr);
                blk[top].dos = slp_do_begin(q, nr, a);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = slp_do_carried(blk[top].dos, j);
                top++;
                break;

            case SLP_OP_DO_END:
                nr = _kept_list(d, kept, ins, p->ins[_begin(p, ins)].out0);
                c = _map(o, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, nr, 2 + nr);
                slp_do_end(q, blk[--top].dos, c, a, r);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = r[j];
                break;

            case SLP_OP_IF:
                end = p->ins + d->partner[ix];
                nr = _kept_list(d, kept, end, SLP_NONE);
                c = _map(o, p, s[0]);

                slp_fit_length(q, 1, 0, 0);
                blk[top].cond = slp_if(q, c, nr);
                q->ins[blk[top++].cond.begin].flags = ins->flags;
                break;

            /* kept if it has code or the if has results */
            case SLP_OP_ELSE:
                end = p->ins + d->partner[_begin(p, ins)];
                nr = _kept_list(d, kept, end, SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, 0, 1 + nr);
                slp_else(q, blk[top - 1].cond, a);
                break;

            case SLP_OP_FI:
                nr = _kept_list(d, kept, ins, SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_fi(q, blk[--top].cond, a, r);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = r[j];
                break;

            default:
                _copy_ins(o, p, ins, s);
        }
    }
}

/* The signature of p, unchanged. */
static void
_signature(slp_dce_out_struct * o, slp_srcptr p)
{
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
    _slp_copy_words(q, p);
    _slp_copy_perms(q, p);

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, k, _map(o, p, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, k, _map(o, p, p->arrs[k].times));
    }
}

void
_slp_dce(slp_t q, const slp_t p, slp_arena_ptr a)
{
    slp_dce_struct d;
    slp_dce_out_struct o;
    slong n = p->nr_ins, v = p->nr_vals, ix, k, width, depth;
    uint32_t * stack;

    /* (the functions, each by itself) */
    if (p->func == SLP_NONE && p->funcs != NULL)
        for (k = 0; k < p->funcs->nr; k++)
            _slp_dce(slp_func_body(q, slp_func_new(q)), p->funcs->body[k], a);

    d.p = p;
    d.live = _slp_arena_alloc(a, v);
    d.keep = _slp_arena_alloc(a, n);
    d.parent = _slp_arena_alloc(a, n * sizeof(uint32_t));
    d.partner = _slp_arena_alloc(a, n * sizeof(uint32_t));
    d.work = _slp_arena_alloc(a, v * sizeof(uint32_t));
    d.nr_work = 0;
    memset(d.live, 0, v);
    memset(d.keep, 0, n);

    /* a block takes at least two instructions */
    stack = _slp_arena_alloc(a, (n / 2 + 1) * sizeof(uint32_t));
    width = _structure(&d, stack, &depth);

    for (ix = 0; ix < n; ix++)
    {
        if (d.keep[ix] == 2)
        {
            d.keep[ix] = 1;
            _keep_block(&d, d.parent[ix]);
        }
    }

    _drain(&d);

    /* the worklist is empty, and becomes the map */
    o.q = q;
    o.map = d.work;
    for (k = 0; k < v; k++)
        o.map[k] = SLP_NONE;

    _signature(&o, p);
    _rebuild(&o, &d, a, width, depth);
}

void
slp_dce(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    slp_t t;

    if (p->func != SLP_NONE || q->func != SLP_NONE)
        flint_throw(FLINT_ERROR, "slp_dce: the body of a function\n");

    _slp_arena_init(&a);
    slp_init(t, p->ctx);

    _slp_dce(t, p, &a);

    /* q may be p */
    _slp_arena_clear(&a);
    slp_clear(q);
    *q = *t;
}
