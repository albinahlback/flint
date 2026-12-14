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

/* Liveness is the least fixpoint of these rules, found by backward passes
 * until nothing changes:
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
 *    live.
 *
 * As the rules only make more values live, cycles that nothing outside
 * needs (such as a counter only used to update itself) stay dead. */

typedef struct
{
    slp_srcptr p;
    char * live;            /* per value */
    char * keep;            /* per instruction */
    slong * match;          /* begin <-> end, ELSE -> IF */
    slong * els;            /* per IF and FI: its ELSE, or -1 */
    int changed;
}
slp_dce_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static void
_mark(slp_dce_struct * d, uint32_t v)
{
    if (v != SLP_NONE && !d->live[v])
    {
        d->live[v] = 1;
        d->changed = 1;
    }
}

static void
_keep(slp_dce_struct * d, slong ix)
{
    if (!d->keep[ix])
    {
        d->keep[ix] = 1;
        d->changed = 1;
    }
}

/* Whether an instruction strictly between lo and hi is kept. */
static int
_any_kept(const slp_dce_struct * d, slong lo, slong hi)
{
    slong ix;

    for (ix = lo + 1; ix < hi; ix++)
        if (d->keep[ix])
            return 1;

    return 0;
}

/* Whether one of the n values from v is live. */
static int
_any_live(const slp_dce_struct * d, slp_val v, slong n)
{
    slong k;

    for (k = 0; k < n; k++)
        if (d->live[v + k])
            return 1;

    return 0;
}

static void
_match_blocks(slp_dce_struct * d, slp_arena_ptr a)
{
    slp_srcptr p = d->p;
    slong * stack = _slp_arena_alloc(a, p->nr_ins * sizeof(slong));
    slong ix, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_op_t op = (slp_op_t) p->ins[ix].op;

        d->match[ix] = -1;
        d->els[ix] = -1;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
        {
            stack[depth++] = ix;
        }
        else if (op == SLP_OP_ELSE)
        {
            d->els[stack[depth - 1]] = ix;
            d->match[ix] = stack[depth - 1];
        }
        else if (op == SLP_OP_LOOP_END || op == SLP_OP_DO_END || op == SLP_OP_FI)
        {
            slong b = stack[--depth];

            d->match[ix] = b;
            d->match[b] = ix;
            d->els[ix] = d->els[b];
        }
    }
}

/* One backward pass. */
static void
_pass(slp_dce_struct * d)
{
    slp_srcptr p = d->p;
    slong ix, k;

    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;
        slong b, e, nr;
        slp_val carried;

        switch (op)
        {
            case SLP_OP_RETURN:
            case SLP_OP_STORE:
                _keep(d, ix);
                for (k = 0; k < ins->nr_in; k++)
                    _mark(d, s[k]);
                break;

            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
                b = d->match[ix];
                nr = (op == SLP_OP_LOOP_END) ? ins->nr_in : ins->nr_in - 1;
                carried = p->ins[b].out0 + (op == SLP_OP_LOOP_END);
                for (k = 0; k < nr; k++)
                    if (d->live[ins->out0 + k] || d->live[carried + k])
                        _mark(d, s[(op == SLP_OP_LOOP_END) ? k : 1 + k]);
                break;

            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
                e = d->match[ix];
                if (!_any_kept(d, ix, e) && !_any_live(d, p->ins[e].out0, p->ins[e].nr_out))
                    break;

                _keep(d, ix);
                _keep(d, e);

                nr = p->ins[e].nr_out;
                carried = ins->out0 + (op == SLP_OP_LOOP_BEGIN);
                for (k = 0; k < nr; k++)
                    if (d->live[p->ins[e].out0 + k] || d->live[carried + k])
                        _mark(d, s[(op == SLP_OP_LOOP_BEGIN) ? 1 + k : k]);

                if (op == SLP_OP_LOOP_BEGIN)
                    _mark(d, s[0]);
                else
                    _mark(d, _slots(p, p->ins + e)[0]);
                break;

            case SLP_OP_FI:
                for (k = 0; k < ins->nr_out; k++)
                {
                    if (!d->live[ins->out0 + k])
                        continue;

                    _mark(d, s[k]);
                    _mark(d, _slots(p, p->ins + d->els[ix])[k]);
                }
                break;

            case SLP_OP_ELSE:
                break;

            case SLP_OP_IF:
                e = d->match[ix];
                if (!_any_kept(d, ix, e) && !_any_live(d, p->ins[e].out0, p->ins[e].nr_out))
                    break;

                _keep(d, ix);
                _keep(d, e);
                if (d->els[ix] >= 0)
                    _keep(d, d->els[ix]);
                _mark(d, s[0]);
                break;

            default:
                if (!_any_live(d, ins->out0, ins->nr_out))
                    break;

                _keep(d, ix);
                for (k = 0; k < ins->nr_in; k++)
                    _mark(d, s[k]);
        }
    }
}

/* Rebuilding ****************************************************************/

typedef struct
{
    slp_ptr q;
    slp_val * map;          /* value of p -> value of q */
    slp_loop * loop;        /* per LOOP_BEGIN */
    slp_do * dos;           /* per DO_BEGIN */
    slp_cond * cond;        /* per IF */
    char * has_else;        /* per IF: whether q has an else arm */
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
    uint32_t t[4];
    uint32_t * u;
    slp_ins_ptr out;

    FLINT_ASSERT(ins->nr_in <= 4);

    /* constants first, as they reserve their own space */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(o, p, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr_slots > 4) ? nr_slots : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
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

/* The kept carried values of the loop ending at e, or results of the if
 * ending at e: their indices are written to kept, and their number is
 * returned.  carried is the first carried value, or SLP_NONE for an if. */
static slong
_kept_list(const slp_dce_struct * d, slong * kept, slp_ins_srcptr end, slp_val carried)
{
    slong k, nr = 0;

    for (k = 0; k < end->nr_out; k++)
        if (d->live[end->out0 + k] || (carried != SLP_NONE && d->live[carried + k]))
            kept[nr++] = k;

    return nr;
}

static void
_rebuild(slp_dce_out_struct * o, const slp_dce_struct * d, slp_arena_ptr ar)
{
    slp_srcptr p = d->p;
    slp_ptr q = o->q;
    slong ix, j, nr;
    slong * kept = _slp_arena_alloc(ar, p->nr_vals * sizeof(slong));
    slp_val * a = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));
    slp_val * r = _slp_arena_alloc(ar, p->nr_vals * sizeof(slp_val));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;
        slp_ins_srcptr end;
        slong b, e;

        if (!d->keep[ix])
            continue;

        switch (op)
        {
            case SLP_OP_LOOP_BEGIN:
            {
                slp_val n;

                end = p->ins + d->match[ix];
                nr = _kept_list(d, kept, end, ins->out0 + 1);
                n = _map(o, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, 1 + nr, 3 + nr);
                o->loop[ix] = slp_loop_begin(q, n, (int32_t) s[ins->nr_in],
                                            (int32_t) s[ins->nr_in + 1], nr, a);
                o->map[ins->out0] = slp_loop_index(o->loop[ix]);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + 1 + kept[j]] = slp_loop_carried(o->loop[ix], j);
                break;
            }

            case SLP_OP_LOOP_END:
                b = d->match[ix];
                nr = _kept_list(d, kept, ins, p->ins[b].out0 + 1);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_loop_end(q, o->loop[b], a, r);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = r[j];
                break;

            case SLP_OP_DO_BEGIN:
                end = p->ins + d->match[ix];
                nr = _kept_list(d, kept, end, ins->out0);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, nr);
                o->dos[ix] = slp_do_begin(q, nr, a);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = slp_do_carried(o->dos[ix], j);
                break;

            case SLP_OP_DO_END:
            {
                slp_val c;

                b = d->match[ix];
                nr = _kept_list(d, kept, ins, p->ins[b].out0);
                c = _map(o, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, nr, 2 + nr);
                slp_do_end(q, o->dos[b], c, a, r);
                for (j = 0; j < nr; j++)
                    o->map[ins->out0 + kept[j]] = r[j];
                break;
            }

            case SLP_OP_IF:
            {
                slp_val c = _map(o, p, s[0]);

                e = d->match[ix];
                end = p->ins + e;
                nr = _kept_list(d, kept, end, SLP_NONE);

                /* an else arm left empty is dropped, if there are no
                   results */
                b = d->els[ix];
                o->has_else[ix] = (b >= 0) && (nr > 0 || _any_kept(d, b, e));

                slp_fit_length(q, 1, 0, 0);
                o->cond[ix] = slp_if(q, c, nr);
                break;
            }

            case SLP_OP_ELSE:
                b = d->match[ix];
                if (!o->has_else[b])
                    break;

                nr = _kept_list(d, kept, p->ins + d->match[b], SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, 0, 1 + nr);
                slp_else(q, o->cond[b], a);
                break;

            case SLP_OP_FI:
                b = d->match[ix];
                nr = _kept_list(d, kept, ins, SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(o, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_fi(q, o->cond[b], a, r);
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

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
        slp_arr_len(q, k, _map(o, p, p->arrs[k].len));
}

void
_slp_dce(slp_t q, const slp_t p, slp_arena_ptr a)
{
    slp_dce_struct d;
    slp_dce_out_struct o;
    slong n = p->nr_ins, v = p->nr_vals, k;

    d.p = p;
    d.live = _slp_arena_alloc(a, v);
    d.keep = _slp_arena_alloc(a, n);
    d.match = _slp_arena_alloc(a, n * sizeof(slong));
    d.els = _slp_arena_alloc(a, n * sizeof(slong));
    memset(d.live, 0, v);
    memset(d.keep, 0, n);

    _match_blocks(&d, a);

    do
    {
        d.changed = 0;
        _pass(&d);
    }
    while (d.changed);

    o.q = q;
    o.map = _slp_arena_alloc(a, v * sizeof(slp_val));
    o.loop = _slp_arena_alloc(a, n * sizeof(slp_loop));
    o.dos = _slp_arena_alloc(a, n * sizeof(slp_do));
    o.cond = _slp_arena_alloc(a, n * sizeof(slp_cond));
    o.has_else = _slp_arena_alloc(a, n);
    memset(o.has_else, 0, n);
    for (k = 0; k < v; k++)
        o.map[k] = SLP_NONE;

    _signature(&o, p);
    _rebuild(&o, &d, a);
}

void
slp_dce(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    slp_t t;

    _slp_arena_init(&a);
    slp_init(t, p->ctx);

    _slp_dce(t, p, &a);

    /* q may be p */
    _slp_arena_clear(&a);
    slp_clear(q);
    *q = *t;
}
