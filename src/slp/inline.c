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

/* Bodies in place of calls.
 *
 * The RETURNs of a body give the results of the call, and what comes after them
 * in the body is not to be done.  They are never in loops, and last in their
 * blocks, so that this is said by ifs: with an if that has RETURNs,
 *
 *   - if one of its arms always returns, all that comes after the if goes into
 *     the other arm, and the new if gives what is returned;
 *   - else, if an arm returns on some of its paths, the new if gives a flag too,
 *     whether it did, and all that comes after goes into the other arm of a
 *     second if, of that flag.
 *
 * So nothing is there twice, and the last RETURN alone, as in most bodies,
 * takes no if at all. */

/* What a block does: goes on after it, returns, or either. */
enum { NEVER, ALWAYS, SOMETIMES };

/* A program, or the body of a function.  As no function is called while it is
 * itself run, one map for each is enough. */
typedef struct
{
    slp_srcptr p;               /* NULL before its first call */
    slp_val * map;              /* value of p -> value of q; of a constant,
                                   SLP_NONE until it is used */
    uint32_t * ins;             /* instruction of p -> of q, for begins */
    slong * els;                /* by IF: its ELSE, or its FI if there is none, */
    slong * fi;                 /* and its FI, */
    uint8_t (* arm)[2];         /* and what its arms do */
    int all;                    /* p returns on every path */
}
_frame_struct;

typedef struct
{
    slp_ptr q;
    slp_arena_ptr a;
    const slp_func * call;      /* by function: what it is in q, or SLP_NONE for its body
                                   in place of its calls */
    _frame_struct * func;
    slp_val zero[SLP_TYPE_COUNT];
    int status;
}
_inline_struct;

/* Where to go on after an arm: after the if of FI fi, to hi. */
typedef struct _next_struct
{
    slong fi;
    slong hi;
    const struct _next_struct * next;
}
_next_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static void
_frame_init(_frame_struct * F, slp_srcptr p, slp_arena_ptr a)
{
    slong n = FLINT_MAX(p->nr_ins, 1), ix, depth = 0;
    slong * stack = _slp_arena_alloc(a, n * sizeof(slong));
    /* by depth: whether the block returns at its end, and anywhere */
    uint8_t * done = _slp_arena_alloc(a, n + 1), * any = _slp_arena_alloc(a, n + 1);

    F->p = p;
    F->map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    F->ins = _slp_arena_alloc(a, n * sizeof(uint32_t));
    F->els = _slp_arena_alloc(a, n * sizeof(slong));
    F->fi = _slp_arena_alloc(a, n * sizeof(slong));
    F->arm = _slp_arena_alloc(a, 2 * n);

    for (ix = 0; ix < p->nr_vals; ix++)
        F->map[ix] = SLP_NONE;

    done[0] = any[0] = 0;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slong top = (depth > 0) ? stack[depth - 1] : -1;

        switch (p->ins[ix].op)
        {
            case SLP_OP_RETURN:
                done[depth] = any[depth] = 1;
                break;
            case SLP_OP_IF:
                F->els[ix] = -1;
                F->arm[ix][1] = NEVER;
                stack[depth++] = ix;
                done[depth] = any[depth] = 0;
                break;
            case SLP_OP_ELSE:
            case SLP_OP_FI:
                F->arm[top][F->els[top] >= 0] =
                    done[depth] ? ALWAYS : any[depth] ? SOMETIMES : NEVER;
                if (F->els[top] < 0)
                    F->els[top] = ix;
                done[depth] = any[depth] = 0;
                if (p->ins[ix].op == SLP_OP_FI)
                {
                    F->fi[top] = ix;
                    depth--;
                    any[depth] |= (F->arm[top][0] != NEVER || F->arm[top][1] != NEVER);
                    done[depth] = (F->arm[top][0] == ALWAYS && F->arm[top][1] == ALWAYS);
                }
                break;
            default:
                break;
        }
    }
    F->all = done[0];
}

static slp_val
_map(_inline_struct * o, _frame_struct * F, slp_val v)
{
    slp_val_info_srcptr info;

    if (v == SLP_NONE || F->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : F->map[v];

    info = F->p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST);
    if (info->type == SLP_Z64)
        F->map[v] = slp_const_z64(o->q, (int64_t) F->p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        F->map[v] = slp_const_carry(o->q, (int) F->p->cst64[info->aux]);
    else
        F->map[v] = slp_const_main(o->q,
                GR_ENTRY(F->p->cst, info->aux, o->q->ctx->sizeof_elem));
    return F->map[v];
}

/* A value like v of p, for where there is none: 0. */
static slp_val
_none(_inline_struct * o, slp_srcptr p, slp_val v)
{
    int type = p->vals[v].type, lanes = p->vals[v].lanes;

    if (o->zero[type] == SLP_NONE)
    {
        if (type == SLP_Z64)
            o->zero[type] = slp_const_z64(o->q, 0);
        else if (type == SLP_CARRY)
            o->zero[type] = slp_const_carry(o->q, 0);
        else
        {
            gr_ptr x;

            GR_TMP_INIT(x, o->q->ctx);
            GR_MUST_SUCCEED(gr_zero(x, o->q->ctx));
            o->zero[type] = slp_const_main(o->q, x);
            GR_TMP_CLEAR(x, o->q->ctx);
        }
    }
    if (lanes == 1)
        return o->zero[type];
    slp_fit_length(o->q, 1, 1, 0);
    return slp_broadcast(o->q, o->zero[type], lanes);
}

/* Copies instruction ix of F. */
static void
_copy(_inline_struct * o, _frame_struct * F, slong ix)
{
    slp_srcptr p = F->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    uint32_t t[UINT8_MAX + 4], * u;
    slp_ins_ptr out;

    /* (constants reserve their own space) */
    for (k = 0; k < nr_in; k++)
        t[k] = _map(o, F, s[k]);
    for (; k < nr; k++)
        t[k] = s[k];

    /* the immediates that are places in p */
    if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_SEAM)
        t[nr_in] = F->map[s[nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        t[nr_in] = F->ins[s[nr_in]];
    else if (ins->op == SLP_OP_CALL)
        t[nr_in] = o->call[s[nr_in]];
    else if (ins->op == SLP_OP_PERM)
        t[nr_in] = _slp_perm_add(q, p->perm + s[nr_in], p->vals[ins->out0].lanes);
    else if (_slp_op_index((slp_op_t) ins->op) >= 0)
        t[nr_in] = q->args[p->arrs[s[nr_in]].arg].idx;

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = nr_in;
    out->nr_out = ins->nr_out;
    out->out0 = (ins->nr_out == 0) ? SLP_NONE : (uint32_t) q->nr_vals;
    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val_info_ptr info = q->vals + q->nr_vals;

        *info = p->vals[ins->out0 + k];
        info->aux = q->nr_ins;
        F->map[ins->out0 + k] = q->nr_vals++;
    }

    F->ins[ix] = q->nr_ins++;
}

/* The parts of an if of q with nr results, reserving their space. */
static slp_cond
_if(_inline_struct * o, slp_val c, slong nr)
{
    slp_fit_length(o->q, 1, 0, 0);
    return slp_if(o->q, c, nr);
}

static void
_else(_inline_struct * o, slp_cond h, const slp_val * x)
{
    slp_fit_length(o->q, 1, 0, 1 + h.nr_res);
    slp_else(o->q, h, x);
}

static void
_fi(_inline_struct * o, slp_cond h, const slp_val * y, slp_val * res)
{
    slp_fit_length(o->q, 1, h.nr_res, 1 + h.nr_res);
    slp_fi(o->q, h, y, res);
}

static void _call(_inline_struct * o, _frame_struct * F, slong ix);

/* Whether instruction ix of F is a call that the body takes the place of. */
static int
_inlined(const _inline_struct * o, const _frame_struct * F, slong ix)
{
    slp_ins_srcptr ins = F->p->ins + ix;

    return ins->op == SLP_OP_CALL && o->call[_slots(F->p, ins)[ins->nr_in]] == SLP_NONE;
}

/* How many values _body gives. */
static slong
_width(const _frame_struct * F, int all, slong close)
{
    slong nr = _slp_returned(NULL, F->p);

    return all ? nr : 1 + nr + ((close < 0) ? 0 : F->p->ins[close].nr_out);
}

/* Sets out to what _body gives where the values ret (of q) are returned, or if
 * ret is NULL, where the end is come to with the values y of F. */
static void
_give(_inline_struct * o, _frame_struct * F, slp_val * out, const slp_val * ret,
        const uint32_t * y, int all, slong close)
{
    const uint32_t * v = NULL;
    slong nr = _slp_returned(&v, F->p), k;

    FLINT_ASSERT(!all || ret != NULL);
    if (!all)
        *out++ = slp_const_carry(o->q, ret != NULL);
    for (k = 0; k < nr; k++)
        *out++ = (ret != NULL) ? ret[k] : _none(o, F->p, v[k]);
    if (!all && close >= 0)
        for (k = 0; k < F->p->ins[close].nr_out; k++)
            *out++ = (ret == NULL) ? _map(o, F, y[k])
                                   : _none(o, F->p, F->p->ins[close].out0 + k);
}

/* Appends what F does from instruction ix on up to hi, the end of a block (its
 * ELSE or FI, or the end of F), and then as next says, up to the end of the
 * last block there, which is an arm of the if of FI close, or F if that is -1.
 * If all is set, this returns on every path, and out is set to what it returns.
 * Else out is set to a flag, whether it returned; to what it then returned; and
 * to the values that the arm gives otherwise. */
static void
_body(_inline_struct * o, _frame_struct * F, slp_val * out, slong ix, slong hi,
        const _next_struct * next, int all, slong close)
{
    slp_srcptr p = F->p;
    slong nr = _width(F, all, close), nr_ret = _slp_returned(NULL, p), k;

    /* (the results of an if are bytes of the record) */
    if (nr > UINT8_MAX)
        o->status = SLP_ERR_UNSUPPORTED;

    while (o->status == SLP_SUCCESS)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s;
        slong els, fi;
        slp_val * x, * y;
        slp_cond h;

        if (ix == hi)
        {
            s = (hi < p->nr_ins) ? _slots(p, ins) : NULL;
            if (next == NULL)
            {
                _give(o, F, out, NULL, s, all, close);
                return;
            }
            for (k = 0; k < p->ins[next->fi].nr_out; k++)
                F->map[p->ins[next->fi].out0 + k] = _map(o, F, s[k]);
            ix = next->fi + 1;
            hi = next->hi;
            next = next->next;
            continue;
        }

        if (_inlined(o, F, ix))
        {
            _call(o, F, ix++);
            continue;
        }
        if (ins->op == SLP_OP_RETURN)
        {
            s = _slots(p, ins);
            x = _slp_arena_alloc(o->a, (nr_ret + 1) * sizeof(slp_val));
            for (k = 0; k < nr_ret; k++)
                x[k] = _map(o, F, s[k]);
            _give(o, F, out, x, NULL, all, close);
            return;
        }
        if (ins->op != SLP_OP_IF || (F->arm[ix][0] == NEVER && F->arm[ix][1] == NEVER))
        {
            _copy(o, F, ix++);
            continue;
        }

        els = F->els[ix];
        fi = F->fi[ix];
        if (F->arm[ix][0] == ALWAYS || F->arm[ix][1] == ALWAYS)
        {
            /* the rest in the arm that may go on, if there is one */
            _next_struct rest;
            int r0 = (F->arm[ix][0] == ALWAYS), r1 = (F->arm[ix][1] == ALWAYS);

            rest.fi = fi;
            rest.hi = hi;
            rest.next = next;
            x = _slp_arena_alloc(o->a, (2 * nr + 1) * sizeof(slp_val));
            y = x + nr;
            h = _if(o, _map(o, F, ins->in[0]), nr);
            o->q->ins[h.begin].flags = ins->flags;
            _body(o, F, x, ix + 1, els, r0 ? NULL : &rest, all, close);
            _else(o, h, x);
            _body(o, F, y, els + (els != fi), fi, r1 ? NULL : &rest, all, close);
            _fi(o, h, y, out);
            return;
        }
        else
        {
            slong m = _width(F, 0, fi);

            x = _slp_arena_alloc(o->a, 2 * (m + nr) * sizeof(slp_val));
            y = x + m;
            h = _if(o, _map(o, F, ins->in[0]), m);
            o->q->ins[h.begin].flags = ins->flags;
            _body(o, F, x, ix + 1, els, NULL, 0, fi);
            if (o->status != SLP_SUCCESS)
                return;
            _else(o, h, x);
            _body(o, F, y, els + (els != fi), fi, NULL, 0, fi);
            _fi(o, h, y, x);
            for (k = 0; k < p->ins[fi].nr_out; k++)
                F->map[p->ins[fi].out0 + k] = x[1 + nr_ret + k];

            /* the rest, unless this returned */
            y = x + m;
            h = _if(o, x[0], nr);
            _give(o, F, y, x + 1, NULL, all, close);
            _else(o, h, y);
            _body(o, F, y, fi + 1, hi, next, all, close);
            _fi(o, h, y, out);
            return;
        }
    }
}

/* Appends the body of the function that instruction ix of F calls. */
static void
_call(_inline_struct * o, _frame_struct * F, slong ix)
{
    slp_ins_srcptr ins = F->p->ins + ix;
    const uint32_t * s = _slots(F->p, ins);
    slp_func f = s[ins->nr_in];
    _frame_struct * G = o->func + f;
    slp_val * out;
    slong k;

    if (G->p == NULL)
        _frame_init(G, F->p->funcs->body[f], o->a);
    for (k = 0; k < ins->nr_in; k++)
        G->map[G->p->args[k].idx] = _map(o, F, s[k]);

    out = _slp_arena_alloc(o->a, (_width(G, G->all, -1) + 1) * sizeof(slp_val));
    _body(o, G, out, 0, G->p->nr_ins, NULL, G->all, -1);

    /* (a function whose end can be come to returns nothing, and out is but the flag) */
    FLINT_ASSERT(G->all || ins->nr_out == 0);
    if (o->status == SLP_SUCCESS)
        for (k = 0; k < ins->nr_out; k++)
            F->map[ins->out0 + k] = out[k];
}

/* Declares the arguments of p in q. */
static void
_declare(_inline_struct * o, _frame_struct * F)
{
    slp_srcptr p = F->p;
    slp_ptr q = o->q;
    slong k;

    for (k = 0; k < p->nr_args; k++)
    {
        uint32_t idx = p->args[k].idx;

        if (!p->args[k].is_array)
            F->map[idx] = slp_scalar(q, (slp_type_t) p->vals[idx].type);
        else if (p->arrs[idx].kind == SLP_ARR_INPUT)
            slp_input(q, (slp_type_t) p->arrs[idx].type);
        else if (p->arrs[idx].kind == SLP_ARR_OUTPUT)
            slp_output(q, (slp_type_t) p->arrs[idx].type);
        else
            slp_inplace(q, (slp_type_t) p->arrs[idx].type);
    }
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr arr = q->args[p->arrs[k].arg].idx;

        slp_arr_len(q, arr, _map(o, F, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, arr, _map(o, F, p->arrs[k].times));
    }
    _slp_copy_words(q, p);
}

int
_slp_has_op(const slp_t p, slp_op_t op)
{
    slong ix, f, nr = (p->funcs == NULL || p->func != SLP_NONE) ? 0 : p->funcs->nr;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == op)
            return 1;
    for (f = 0; f < nr; f++)
        if (_slp_has_op(p->funcs->body[f], op))
            return 1;
    return 0;
}

/* Appends p, a program or the body of a function, to q, which is empty but for
 * its functions.  Of a function, all RETURNs become one, at its end. */
static int
_append(slp_t q, const slp_t p, const slp_func * call, slp_arena_ptr a)
{
    slong nr_func = (p->funcs == NULL) ? 0 : p->funcs->nr, k;
    _inline_struct o;
    _frame_struct F;

    o.q = q;
    o.a = a;
    o.call = call;
    o.func = _slp_arena_alloc(a, (nr_func + 1) * sizeof(_frame_struct));
    o.status = SLP_SUCCESS;
    for (k = 0; k < nr_func; k++)
        o.func[k].p = NULL;
    for (k = 0; k < SLP_TYPE_COUNT; k++)
        o.zero[k] = SLP_NONE;

    _frame_init(&F, p, a);
    _declare(&o, &F);

    if (p->func != SLP_NONE)
    {
        slong nr = _slp_returned(NULL, p);
        slp_val * out = _slp_arena_alloc(a, (_width(&F, F.all, -1) + 1) * sizeof(slp_val));

        _body(&o, &F, out, 0, p->nr_ins, NULL, F.all, -1);
        if (o.status == SLP_SUCCESS)
        {
            slp_fit_length(q, 1, 0, nr);
            slp_return_n(q, out, nr);
        }
        return o.status;
    }

    for (k = 0; k < p->nr_ins && o.status == SLP_SUCCESS; k++)
        if (_inlined(&o, &F, k))
            _call(&o, &F, k);
        else
            _copy(&o, &F, k);
    return o.status;
}

int
_slp_inline(slp_t q, const slp_t p, const uint8_t * keep, slp_arena_ptr a)
{
    slong nr_func = (p->funcs == NULL) ? 0 : p->funcs->nr, k;
    slp_func * call = _slp_arena_alloc(a, (nr_func + 1) * sizeof(slp_func));
    int status = SLP_SUCCESS;

    /* (a body calls only those before it) */
    for (k = 0; k < nr_func && status == SLP_SUCCESS; k++)
    {
        call[k] = SLP_NONE;
        if (keep == NULL || !keep[k])
            continue;
        call[k] = slp_func_new(q);
        status = _append(slp_func_body(q, call[k]), p->funcs->body[k], call, a);
    }
    return (status == SLP_SUCCESS) ? _append(q, p, call, a) : status;
}

int
_slp_copy_funcs(slp_t q, const slp_t p, slp_arena_ptr a)
{
    slong nr = (p->funcs == NULL) ? 0 : p->funcs->nr, k;
    slp_func * call = _slp_arena_alloc(a, (nr + 1) * sizeof(slp_func));
    int status = SLP_SUCCESS;

    for (k = 0; k < nr && status == SLP_SUCCESS; k++)
    {
        call[k] = slp_func_new(q);
        status = _append(slp_func_body(q, call[k]), p->funcs->body[k], call, a);
    }
    return status;
}

int
slp_inline(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    int status;

    _slp_arena_init(&a);
    status = _slp_inline(q, p, NULL, &a);
    _slp_arena_clear(&a);
    return status;
}
