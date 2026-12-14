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
_mark(slp_dce_struct * D, uint32_t v)
{
    if (v != SLP_NONE && !D->live[v])
    {
        D->live[v] = 1;
        D->changed = 1;
    }
}

static void
_keep(slp_dce_struct * D, slong ix)
{
    if (!D->keep[ix])
    {
        D->keep[ix] = 1;
        D->changed = 1;
    }
}

/* Whether an instruction strictly between lo and hi is kept. */
static int
_any_kept(const slp_dce_struct * D, slong lo, slong hi)
{
    slong ix;

    for (ix = lo + 1; ix < hi; ix++)
        if (D->keep[ix])
            return 1;

    return 0;
}

/* Whether one of the n values from v is live. */
static int
_any_live(const slp_dce_struct * D, slp_val v, slong n)
{
    slong k;

    for (k = 0; k < n; k++)
        if (D->live[v + k])
            return 1;

    return 0;
}

static void
_match_blocks(slp_dce_struct * D)
{
    slp_srcptr p = D->p;
    slong * stack = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    slong ix, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_op_t op = (slp_op_t) p->ins[ix].op;

        D->match[ix] = -1;
        D->els[ix] = -1;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
        {
            stack[depth++] = ix;
        }
        else if (op == SLP_OP_ELSE)
        {
            D->els[stack[depth - 1]] = ix;
            D->match[ix] = stack[depth - 1];
        }
        else if (op == SLP_OP_LOOP_END || op == SLP_OP_DO_END || op == SLP_OP_FI)
        {
            slong b = stack[--depth];

            D->match[ix] = b;
            D->match[b] = ix;
            D->els[ix] = D->els[b];
        }
    }

    flint_free(stack);
}

/* One backward pass. */
static void
_pass(slp_dce_struct * D)
{
    slp_srcptr p = D->p;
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
                _keep(D, ix);
                for (k = 0; k < ins->nr_in; k++)
                    _mark(D, s[k]);
                break;

            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
                b = D->match[ix];
                nr = (op == SLP_OP_LOOP_END) ? ins->nr_in : ins->nr_in - 1;
                carried = p->ins[b].out0 + (op == SLP_OP_LOOP_END);
                for (k = 0; k < nr; k++)
                    if (D->live[ins->out0 + k] || D->live[carried + k])
                        _mark(D, s[(op == SLP_OP_LOOP_END) ? k : 1 + k]);
                break;

            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
                e = D->match[ix];
                if (!_any_kept(D, ix, e) && !_any_live(D, p->ins[e].out0, p->ins[e].nr_out))
                    break;

                _keep(D, ix);
                _keep(D, e);

                nr = p->ins[e].nr_out;
                carried = ins->out0 + (op == SLP_OP_LOOP_BEGIN);
                for (k = 0; k < nr; k++)
                    if (D->live[p->ins[e].out0 + k] || D->live[carried + k])
                        _mark(D, s[(op == SLP_OP_LOOP_BEGIN) ? 1 + k : k]);

                if (op == SLP_OP_LOOP_BEGIN)
                    _mark(D, s[0]);
                else
                    _mark(D, _slots(p, p->ins + e)[0]);
                break;

            case SLP_OP_FI:
                for (k = 0; k < ins->nr_out; k++)
                {
                    if (!D->live[ins->out0 + k])
                        continue;

                    _mark(D, s[k]);
                    _mark(D, _slots(p, p->ins + D->els[ix])[k]);
                }
                break;

            case SLP_OP_ELSE:
                break;

            case SLP_OP_IF:
                e = D->match[ix];
                if (!_any_kept(D, ix, e) && !_any_live(D, p->ins[e].out0, p->ins[e].nr_out))
                    break;

                _keep(D, ix);
                _keep(D, e);
                if (D->els[ix] >= 0)
                    _keep(D, D->els[ix]);
                _mark(D, s[0]);
                break;

            default:
                if (!_any_live(D, ins->out0, ins->nr_out))
                    break;

                _keep(D, ix);
                for (k = 0; k < ins->nr_in; k++)
                    _mark(D, s[k]);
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
_map(slp_dce_out_struct * O, slp_srcptr p, uint32_t v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;

    if (O->map[v] != SLP_NONE)
        return O->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_dce: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        O->map[v] = slp_const_z64(O->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        O->map[v] = slp_const_carry(O->q, (int) p->cst64[info->aux]);
    else
        O->map[v] = slp_const_main(O->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return O->map[v];
}

/* New outputs of the instruction just appended to q, for the outputs of
 * ins. */
static void
_outputs(slp_dce_out_struct * O, slp_srcptr p, slp_ins_srcptr ins)
{
    slp_ptr q = O->q;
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
        O->map[ins->out0 + k] = r;
    }
}

/* Appends a copy of an instruction that is not a control op. */
static void
_copy_ins(slp_dce_out_struct * O, slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_ptr q = O->q;
    slong nr_slots = slp_ins_nr_slots(ins), k;
    uint32_t t[4];
    uint32_t * u;
    slp_ins_ptr out;

    FLINT_ASSERT(ins->nr_in <= 4);

    /* constants first, as they reserve their own space */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(O, p, s[k]);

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

    _outputs(O, p, ins);
    q->nr_ins++;
}

/* The kept carried values of the loop ending at e, or results of the if
 * ending at e: their indices are written to kept, and their number is
 * returned.  carried is the first carried value, or SLP_NONE for an if. */
static slong
_kept_list(const slp_dce_struct * D, slong * kept, slp_ins_srcptr end, slp_val carried)
{
    slong k, nr = 0;

    for (k = 0; k < end->nr_out; k++)
        if (D->live[end->out0 + k] || (carried != SLP_NONE && D->live[carried + k]))
            kept[nr++] = k;

    return nr;
}

static void
_rebuild(slp_dce_out_struct * O, const slp_dce_struct * D)
{
    slp_srcptr p = D->p;
    slp_ptr q = O->q;
    slong ix, j, nr;
    slong * kept = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(slong));
    slp_val * a = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    slp_val * r = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;
        slp_ins_srcptr end;
        slong b, e;

        if (!D->keep[ix])
            continue;

        switch (op)
        {
            case SLP_OP_LOOP_BEGIN:
            {
                slp_val n;

                end = p->ins + D->match[ix];
                nr = _kept_list(D, kept, end, ins->out0 + 1);
                n = _map(O, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, 1 + nr, 3 + nr);
                O->loop[ix] = slp_loop_begin(q, n, (int32_t) s[ins->nr_in],
                                            (int32_t) s[ins->nr_in + 1], nr, a);
                O->map[ins->out0] = slp_loop_index(O->loop[ix]);
                for (j = 0; j < nr; j++)
                    O->map[ins->out0 + 1 + kept[j]] = slp_loop_carried(O->loop[ix], j);
                break;
            }

            case SLP_OP_LOOP_END:
                b = D->match[ix];
                nr = _kept_list(D, kept, ins, p->ins[b].out0 + 1);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_loop_end(q, O->loop[b], a, r);
                for (j = 0; j < nr; j++)
                    O->map[ins->out0 + kept[j]] = r[j];
                break;

            case SLP_OP_DO_BEGIN:
                end = p->ins + D->match[ix];
                nr = _kept_list(D, kept, end, ins->out0);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, nr);
                O->dos[ix] = slp_do_begin(q, nr, a);
                for (j = 0; j < nr; j++)
                    O->map[ins->out0 + kept[j]] = slp_do_carried(O->dos[ix], j);
                break;

            case SLP_OP_DO_END:
            {
                slp_val c;

                b = D->match[ix];
                nr = _kept_list(D, kept, ins, p->ins[b].out0);
                c = _map(O, p, s[0]);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[1 + kept[j]]);

                slp_fit_length(q, 1, nr, 2 + nr);
                slp_do_end(q, O->dos[b], c, a, r);
                for (j = 0; j < nr; j++)
                    O->map[ins->out0 + kept[j]] = r[j];
                break;
            }

            case SLP_OP_IF:
            {
                slp_val c = _map(O, p, s[0]);

                e = D->match[ix];
                end = p->ins + e;
                nr = _kept_list(D, kept, end, SLP_NONE);

                /* an else arm left empty is dropped, if there are no
                   results */
                b = D->els[ix];
                O->has_else[ix] = (b >= 0) && (nr > 0 || _any_kept(D, b, e));

                slp_fit_length(q, 1, 0, 0);
                O->cond[ix] = slp_if(q, c, nr);
                break;
            }

            case SLP_OP_ELSE:
                b = D->match[ix];
                if (!O->has_else[b])
                    break;

                nr = _kept_list(D, kept, p->ins + D->match[b], SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[kept[j]]);

                slp_fit_length(q, 1, 0, 1 + nr);
                slp_else(q, O->cond[b], a);
                break;

            case SLP_OP_FI:
                b = D->match[ix];
                nr = _kept_list(D, kept, ins, SLP_NONE);
                for (j = 0; j < nr; j++)
                    a[j] = _map(O, p, s[kept[j]]);

                slp_fit_length(q, 1, nr, 1 + nr);
                slp_fi(q, O->cond[b], a, r);
                for (j = 0; j < nr; j++)
                    O->map[ins->out0 + kept[j]] = r[j];
                break;

            default:
                _copy_ins(O, p, ins, s);
        }
    }

    flint_free(kept);
    flint_free(a);
    flint_free(r);
}

/* The signature of p, unchanged. */
static void
_signature(slp_dce_out_struct * O, slp_srcptr p)
{
    slp_ptr q = O->q;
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
            O->map[g->idx] = slp_scalar(q, (slp_type_t) p->vals[g->idx].type);
    }

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
        slp_arr_len(q, k, _map(O, p, p->arrs[k].len));
}

void
slp_dce(slp_t q, const slp_t p)
{
    slp_dce_struct D;
    slp_dce_out_struct O;
    slp_t t;
    slong n = FLINT_MAX(p->nr_ins, 1), v = FLINT_MAX(p->nr_vals, 1), k;

    slp_init(t, p->ctx);

    D.p = p;
    D.live = flint_calloc(v, 1);
    D.keep = flint_calloc(n, 1);
    D.match = flint_malloc(n * sizeof(slong));
    D.els = flint_malloc(n * sizeof(slong));

    _match_blocks(&D);

    do
    {
        D.changed = 0;
        _pass(&D);
    }
    while (D.changed);

    O.q = t;
    O.map = flint_malloc(v * sizeof(slp_val));
    O.loop = flint_malloc(n * sizeof(slp_loop));
    O.dos = flint_malloc(n * sizeof(slp_do));
    O.cond = flint_malloc(n * sizeof(slp_cond));
    O.has_else = flint_calloc(n, 1);
    for (k = 0; k < v; k++)
        O.map[k] = SLP_NONE;

    _signature(&O, p);
    _rebuild(&O, &D);

    flint_free(D.live);
    flint_free(D.keep);
    flint_free(D.match);
    flint_free(D.els);
    flint_free(O.map);
    flint_free(O.loop);
    flint_free(O.dos);
    flint_free(O.cond);
    flint_free(O.has_else);

    /* q may be p */
    slp_clear(q);
    *q = *t;
}
