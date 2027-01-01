/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <string.h>
#include "ulong_extras.h"
#include "gr.h"
#include "slp.h"
#include "jit.h"

/* The program for a batch (see slp_batch in slp.h).  The element i + off
 * of an array of len elements an instance that varies is element
 *
 *     i W + ((b len) W + l) + off W
 *
 * of the array of the batch.  The part in brackets is made once for each
 * length, before the code of p, so that in a loop of p over i this is an
 * address as _slp_isel_pointers knows them. */

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_plan_srcptr plan;
    slp_val * map;              /* value of p -> value of q */
    slp_val * base;             /* length (a value of p) -> (b len) W + l */
    uint32_t * ins;             /* instruction of p -> of q, for begins */
    uint32_t * tmp;             /* room for the operands of an instruction */
    slp_val b, l;               /* the block, and the lane (or SLP_NONE) */
    slp_arr ret[2];             /* the arrays of the values returned */
    uint8_t * exists;           /* see _slp_exists */
}
slp_batch_struct;

/* Enough for any of the short sequences here. */
#define NR_ROOM 16

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static slp_val
_map(slp_batch_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* v W */
static slp_val
_times_w(slp_batch_struct * o, slp_val v)
{
    slp_ptr q = o->q;
    int w = o->plan->lanes;
    slp_val c;

    if (w == 1)
        return v;
    c = slp_const_z64(q, ((w & (w - 1)) == 0) ? (int64_t) FLINT_BIT_COUNT((ulong) w) - 1 : w);
    slp_fit_length(q, 1, 1, 0);
    return ((w & (w - 1)) == 0) ? slp_mul_2exp(q, v, c) : slp_mul(q, v, c);
}

/* (b len) W + l, for a value len of q, or b W + l if it is SLP_NONE */
static slp_val
_base(slp_batch_struct * o, slp_val len)
{
    slp_ptr q = o->q;
    slp_val v = o->b;

    slp_fit_length(q, 1, 1, 0);
    if (len != SLP_NONE)
        v = slp_mul(q, v, len);
    v = _times_w(o, v);
    slp_fit_length(q, 1, 1, 0);
    return (o->l == SLP_NONE) ? v : slp_add(q, v, o->l);
}

/* Whether the array arr of p varies. */
static int
_varies(const slp_batch_struct * o, slp_arr arr)
{
    return !o->plan->args[o->p->arrs[arr].arg].shared;
}

/* Gives the array of argument k of q, if it is of MAIN elements, the word
 * and form of l. */
static void
_set_word(slp_ptr q, slong k, slp_layout_srcptr l)
{
    if (q->arrs[q->args[k].idx].type == SLP_MAIN)
    {
        q->args[k].word = _slp_layout_word(l, q->ctx);
        q->args[k].form = l->form;
    }
}

/* Declares the arguments of q, and returns m. */
static slp_val
_signature(slp_batch_struct * o, slp_ins_srcptr ret)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_val m;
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
        {
            slp_type_t type = (slp_type_t) p->vals[g->idx].type;

            if (o->plan->args[k].shared)
                o->map[g->idx] = slp_scalar(q, type);
            else
                slp_input(q, (type == SLP_CARRY) ? SLP_Z64 : type);
        }
        if (q->args[k].is_array)
            _set_word(q, k, o->plan->args + k);
    }

    for (k = 0; k < o->plan->nr_ret; k++)
    {
        slp_type_t type = (slp_type_t) p->vals[ret->in[k]].type;

        o->ret[k] = slp_output(q, (type == SLP_CARRY) ? SLP_Z64 : type);
        _set_word(q, q->nr_args - 1, o->plan->ret + k);
    }
    m = slp_scalar(q, SLP_Z64);

    for (k = 0; k < q->nr_arrs; k++)
    {
        uint32_t arg = q->arrs[k].arg;

        /* (the arguments of p keep their places) */
        if ((slong) arg < p->nr_args && p->args[arg].is_array)
        {
            slp_arr_len(q, k, _map(o, p->arrs[p->args[arg].idx].len));
            if (!o->plan->args[arg].shared)
                slp_arr_times(q, k, m);
        }
        else
            slp_arr_len(q, k, m);
    }

    return m;
}

/* Appends the load or store ix of p from an array that varies. */
static void
_access(slp_batch_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr ins = p->ins + ix;
    slp_ptr q = o->q;
    const uint32_t * s = _slots(p, ins);
    int at = _slp_op_index((slp_op_t) ins->op), cond = (ins->nr_in == at + 2);
    slp_val i = s[at], addr, v, c;
    slp_arr arr = s[ins->nr_in], qarr = (slp_arr) q->args[p->arrs[arr].arg].idx;
    int64_t off = (int32_t) s[ins->nr_in + 1], w = o->plan->lanes;

    addr = o->base[p->arrs[arr].len];
    if (p->vals[i].kind == SLP_VAL_CONST
            && (int64_t) p->cst64[p->vals[i].aux] >= INT32_MIN
            && (int64_t) p->cst64[p->vals[i].aux] <= INT32_MAX)
        off += (int64_t) p->cst64[p->vals[i].aux];
    else
    {
        slp_val iw = _times_w(o, _map(o, i));

        slp_fit_length(q, 1, 1, 0);
        addr = slp_add(q, iw, addr);
    }

    off *= w;
    if (off < INT32_MIN || off > INT32_MAX)
    {
        c = slp_const_z64(q, off);
        slp_fit_length(q, 1, 1, 0);
        addr = slp_add(q, addr, c);
        off = 0;
    }

    v = (at == 1) ? _map(o, s[0]) : SLP_NONE;
    c = cond ? _map(o, s[at + 1]) : SLP_NONE;
    slp_fit_length(q, 1, 1, 5);
    if (at == 0)
        o->map[ins->out0] = cond ? slp_load_if(q, qarr, addr, (int32_t) off, c, 1)
                                 : slp_load(q, qarr, addr, (int32_t) off);
    else if (cond)
        slp_store_if(q, qarr, addr, (int32_t) off, c, v);
    else
        slp_store(q, qarr, addr, (int32_t) off, v);
    q->ins[q->nr_ins - 1].flags = (!cond && o->exists[ix]) ? SLP_INS_EXISTS : 0;
}

/* Copies instruction ix of p. */
static void
_copy(slp_batch_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), k;
    uint32_t * t = o->tmp, * u;
    slp_ins_ptr out;

    /* (constants reserve their own space) */
    for (k = 0; k < ins->nr_in; k++)
        t[k] = _map(o, s[k]);
    for (; k < nr; k++)
        t[k] = s[k];

    /* the immediate of what goes on with a block or ends it is the index of
       the loop, or the instruction that began it; those of a load or store,
       here from an array that is shared, begin with the array */
    if (ins->op == SLP_OP_LOOP_END)
        t[ins->nr_in] = o->map[s[ins->nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[ins->nr_in] = o->ins[s[ins->nr_in]];
    else if (_slp_op_index((slp_op_t) ins->op) == 0)
        t[ins->nr_in] = q->args[p->arrs[s[ins->nr_in]].arg].idx;

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = (ins->op != SLP_OP_LOAD) ? ins->flags : o->exists[ix] ? SLP_INS_EXISTS : 0;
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
        info->lanes = p->vals[ins->out0 + k].lanes;
        info->aux = q->nr_ins;
        o->map[ins->out0 + k] = q->nr_vals++;
    }

    o->ins[ix] = q->nr_ins++;
}

static int
_has_lanes(slp_srcptr p)
{
    slong k;

    for (k = 0; k < p->nr_vals; k++)
        if (p->vals[k].lanes > 1)
            return 1;
    return 0;
}

int
slp_batch(slp_t q, const slp_t p, const slp_plan_t plan)
{
    slp_batch_struct o;
    slp_loop lb, ll;
    slp_val m, n, c, base1 = SLP_NONE;
    slong k, ix, nr_slots = 4, nr_ins = p->nr_ins;
    slp_ins_srcptr ret = NULL;
    slp_arena_struct a;
    int w = plan->lanes, status, calls;

    if (!plan->batch || w < 1 || plan->nr_args != p->nr_args)
        return SLP_ERR_ARG;
    /* (the limbs of an element are consecutive in the programs over that ring) */
    if (w > 1 && _slp_ctx_mpn_mod(p->ctx))
        return SLP_ERR_UNSUPPORTED;

    calls = _slp_has_op(p, SLP_OP_CALL);

    /* (the bodies of functions in place of their calls) */
    if (calls && !_slp_plan_calls(plan))
    {
        slp_t t;

        slp_init(t, p->ctx);
        status = slp_inline(t, p);
        if (status == SLP_SUCCESS)
            status = slp_batch(q, t, plan);
        slp_clear(t);
        return status;
    }

    for (ix = 0; ix < nr_ins; ix++)
    {
        if (p->ins[ix].op == SLP_OP_SEAM || (p->ins[ix].op == SLP_OP_RETURN && ix != nr_ins - 1))
            return SLP_ERR_UNSUPPORTED;
        nr_slots = FLINT_MAX(nr_slots, slp_ins_nr_slots(p->ins + ix));
    }
    /* (the elements of an instance are not consecutive) */
    if (_has_lanes(p))
        return SLP_ERR_UNSUPPORTED;
    for (k = 0; calls && k < p->funcs->nr; k++)
        if (_has_lanes(p->funcs->body[k]))
            return SLP_ERR_UNSUPPORTED;
    if (nr_ins != 0 && p->ins[nr_ins - 1].op == SLP_OP_RETURN)
        ret = p->ins + --nr_ins;

    _slp_arena_init(&a);
    /* (at the same indices, so that the calls stay as they are) */
    status = calls ? _slp_copy_funcs(q, p, &a) : SLP_SUCCESS;
    if (status != SLP_SUCCESS)
    {
        _slp_arena_clear(&a);
        return status;
    }

    o.p = p;
    o.q = q;
    o.plan = plan;
    o.map = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.base = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.ins = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    o.tmp = flint_malloc(nr_slots * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
        o.map[k] = o.base[k] = SLP_NONE;

    o.exists = _slp_arena_alloc(&a, FLINT_MAX(p->nr_ins, 1));
    (void) _slp_exists(o.exists, p, &a);

    slp_fit_length(q, 2 * p->nr_ins + NR_ROOM, p->nr_vals + p->nr_ins + NR_ROOM, p->nr_ext);
    m = _signature(&o, ret);

    /* the loops over the blocks, and the lanes */
    n = m;
    if (w > 1)
    {
        int two = ((w & (w - 1)) == 0);

        c = slp_const_z64(q, two ? (int64_t) FLINT_BIT_COUNT((ulong) w) - 1 : w);
        slp_fit_length(q, 1, 1, 0);
        n = two ? slp_div_2exp(q, m, c) : slp_div(q, m, c);
    }
    slp_fit_length(q, 1, 1, 0);
    lb = slp_loop_begin(q, n, 0, 1, 0, NULL);
    slp_loop_independent(q, lb);
    if (plan->expect != 0)
        slp_loop_expect(q, lb, ceil(plan->expect / w));
    o.b = slp_loop_index(lb);
    o.l = SLP_NONE;
    if (w > 1)
    {
        c = slp_const_z64(q, w);
        slp_fit_length(q, 1, 1, 0);
        ll = slp_loop_begin(q, c, w, w, 0, NULL);
        slp_loop_independent(q, ll);
        o.l = slp_loop_index(ll);
    }

    /* where the elements of the instance start, and its scalars */
    for (k = 0; k < p->nr_arrs; k++)
        if (_varies(&o, k) && o.base[p->arrs[k].len] == SLP_NONE)
            o.base[p->arrs[k].len] = _base(&o, _map(&o, p->arrs[k].len));

    for (k = 0; k < p->nr_args; k++)
    {
        slp_val v = p->args[k].idx, x;

        if (p->args[k].is_array || plan->args[k].shared)
            continue;
        if (base1 == SLP_NONE)
            base1 = _base(&o, SLP_NONE);
        slp_fit_length(q, 1, 1, 0);
        x = slp_load(q, (slp_arr) q->args[k].idx, base1, 0);
        if (p->vals[v].type == SLP_CARRY)
        {
            c = slp_const_z64(q, 0);
            slp_fit_length(q, 1, 1, 0);
            x = slp_ne(q, x, c);
        }
        o.map[v] = x;
    }

    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (_slp_op_index((slp_op_t) ins->op) >= 0 && _varies(&o, _slots(p, ins)[ins->nr_in]))
            _access(&o, ix);
        else
            _copy(&o, ix);
    }

    for (k = 0; k < plan->nr_ret; k++)
    {
        slp_val v = _map(&o, ret->in[k]);

        if (base1 == SLP_NONE)
            base1 = _base(&o, SLP_NONE);
        if (q->vals[v].type == SLP_CARRY)
        {
            slp_val c1 = slp_const_z64(q, 1), c0 = slp_const_z64(q, 0);

            slp_fit_length(q, 1, 1, 0);
            v = slp_sel(q, v, c1, c0);
        }
        slp_fit_length(q, 1, 0, 0);
        slp_store(q, o.ret[k], base1, 0, v);
    }

    slp_fit_length(q, 2, 0, 0);
    if (w > 1)
        slp_loop_end(q, ll, NULL, NULL);
    slp_loop_end(q, lb, NULL, NULL);

    _slp_arena_clear(&a);
    flint_free(o.map);
    flint_free(o.base);
    flint_free(o.ins);
    flint_free(o.tmp);
    return SLP_SUCCESS;
}

int
slp_compile_plan(slp_code_t f, slp_compiler_t c, const slp_t p, const slp_plan_t plan)
{
    slp_opts_struct opts;
    slp_t q;
    int status;

    memset(&opts, 0, sizeof(opts));
    opts.target = &plan->target;
    opts.fp = plan->fp;
    opts.objective = plan->objective;
    opts.calls = _slp_plan_calls(plan) ? SLP_CALLS_ALWAYS : SLP_CALLS_NEVER;

    if (!plan->batch)
    {
        slp_struct r;

        if (plan->nr_args != p->nr_args)
            return SLP_ERR_ARG;
        _slp_plan_words(&r, p, plan);
        status = slp_compile(f, c, &r, &opts);
        flint_free(r.args);
        return status;
    }

    slp_init(q, p->ctx);
    status = slp_batch(q, p, plan);
    if (status == SLP_SUCCESS)
        status = slp_compile(f, c, q, &opts);
    slp_clear(q);
    return status;
}
