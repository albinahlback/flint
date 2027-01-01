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

/* Scopes are identified by an instruction index: a loop body by its
 * LOOP_BEGIN or DO_BEGIN, the arms of an if by its IF and its ELSE, and the top level
 * by nr_ins.  A value is visible while the scope defining it is open.
 *
 * A block returns if it ends with a RETURN, or with an IF whose two arms
 * both return.  Nothing may follow in a block that returns.
 *
 * Functions are verified in their order, each before what may call it, so
 * that a call can go by the arguments and the returned values of its
 * function. */
typedef struct
{
    slp_srcptr p;
    uint32_t * scope;       /* per value: defining scope, or SLP_NONE */
    char * open;            /* per scope: an instruction, the top level
                               (nr_ins), or the body of the LOOP_BEGIN at
                               ix up to its first SEAM (nr_ins + 1 + ix) */
    slong * stack;          /* LOOP_BEGIN, DO_BEGIN or IF of each open block */
    slong * arm;            /* per open block: the scope of what it defines
                               now (an IF, its ELSE, a DO_BEGIN, or the
                               body of a LOOP_BEGIN or its last SEAM) */
    char * done;            /* per depth: whether the innermost arm returns */
    char * then_done;       /* per open if: whether its then arm returns */
    slong depth;
    slong loop_depth;
    int limb;
    int flt;                /* over a float ring */
    int ordered;
    int nr_ret;             /* number of values returned, or -1 */
    uint8_t ret_type[256];
}
slp_verifier;

#define TRY(x) do { int _s = (x); if (_s != SLP_SUCCESS) return _s; } while (0)

/* Tables ********************************************************************/

/* Whether p is what the body of a function must be, as far as its tables go. */
static int
_verify_body(slp_srcptr p)
{
    slong ix;

    if (p->funcs == NULL || (slong) p->func >= p->funcs->nr || p->funcs->body[p->func] != p)
        return SLP_ERR_FORMAT;

    /* only scalars, as the ring has them */
    for (ix = 0; ix < p->nr_args; ix++)
        if (p->args[ix].is_array || p->args[ix].word != 0 || p->args[ix].form != SLP_FORM_PLAIN)
            return SLP_ERR_ARG;
    return (p->nr_arrs == 0) ? SLP_SUCCESS : SLP_ERR_ARRAY;
}

static int
_verify_tables(slp_srcptr p)
{
    slong ix;

    if (p->func != SLP_NONE)
        TRY(_verify_body(p));

    for (ix = 0; ix < p->nr_vals; ix++)
    {
        slp_val_info_srcptr v = p->vals + ix;

        if (v->type >= SLP_TYPE_COUNT)
            return SLP_ERR_TYPE;

        if (v->kind == SLP_VAL_ARG)
        {
            if ((slong) v->aux >= p->nr_args || p->args[v->aux].is_array
                    || p->args[v->aux].idx != (uint32_t) ix)
                return SLP_ERR_ARG;
        }
        else if (v->kind == SLP_VAL_CONST)
        {
            if (v->type == SLP_MAIN)
            {
                if ((slong) v->aux >= p->nr_cst)
                    return SLP_ERR_HANDLE;
            }
            else if ((slong) v->aux >= p->nr_cst64)
                return SLP_ERR_HANDLE;
            else if (v->type == SLP_CARRY && p->cst64[v->aux] > 1)
                return SLP_ERR_RANGE;
        }
        else if (v->kind != SLP_VAL_INS)
            return SLP_ERR_FORMAT;

        if (v->lanes == 0 || (v->kind != SLP_VAL_INS && v->lanes != 1))
            return SLP_ERR_LANES;
    }

    for (ix = 0; ix < p->nr_args; ix++)
    {
        slp_arg_srcptr a = p->args + ix;
        int type;

        if (a->is_array)
        {
            if ((slong) a->idx >= p->nr_arrs || p->arrs[a->idx].arg != (uint32_t) ix)
                return SLP_ERR_ARG;
        }
        else if ((slong) a->idx >= p->nr_vals || p->vals[a->idx].kind != SLP_VAL_ARG
                || p->vals[a->idx].aux != (uint32_t) ix)
            return SLP_ERR_ARG;

        type = a->is_array ? p->arrs[a->idx].type : p->vals[a->idx].type;
        if (a->form != SLP_FORM_PLAIN && (a->form != SLP_FORM_MONTGOMERY || !a->is_array || type != SLP_MAIN
                || !_slp_form_fits(p->ctx)))
            return SLP_ERR_ARG;
        if (a->word != 0 && (type != SLP_MAIN || (a->word != 8 && a->word != 16 && a->word != 32)
                || (a->word >= _slp_ctx_limb(p->ctx) && !(a->is_array && _slp_word_fits(p->ctx, a->word)))))
            return SLP_ERR_ARG;
    }

    for (ix = 0; ix < p->nr_arrs; ix++)
    {
        slp_arr_info_srcptr a = p->arrs + ix;
        slp_val_info_srcptr len;
        int k;

        if ((slong) a->arg >= p->nr_args || !p->args[a->arg].is_array
                || p->args[a->arg].idx != (uint32_t) ix)
            return SLP_ERR_ARG;

        if (a->kind > SLP_ARR_INPLACE)
            return SLP_ERR_ARRAY;

        if (!(SLP_TYPE_MASK(a->type) & slp_op_info[SLP_OP_LOAD].types))
            return SLP_ERR_TYPE;

        /* the length is known at function entry */
        for (k = 0; k < 2; k++)
        {
            slp_val v = (k == 0) ? a->len : a->times;

            if (k == 1 && v == SLP_NONE)
                continue;
            if ((slong) v >= p->nr_vals)
                return SLP_ERR_ARRAY;
            len = p->vals + v;
            if (len->kind == SLP_VAL_INS || len->type != SLP_Z64)
                return SLP_ERR_ARRAY;
        }
    }

    return SLP_SUCCESS;
}

/* Instructions **************************************************************/

static int
_use(uint8_t * type, slp_verifier * V, uint32_t v)
{
    if ((slong) v >= V->p->nr_vals || V->scope[v] == SLP_NONE)
        return SLP_ERR_HANDLE;
    if (!V->open[V->scope[v]])
        return SLP_ERR_SCOPE;
    *type = V->p->vals[v].type;
    return SLP_SUCCESS;
}

static int
_check_type(const slp_verifier * V, slp_op_t op, uint8_t t)
{
    slp_op_info_srcptr info = slp_op_info + op;

    if (!(SLP_TYPE_MASK(t) & info->types))
        return SLP_ERR_TYPE;

    if (t == SLP_MAIN && V->flt)
        return ((info->flags & SLP_OP_FLOAT) && (!(info->flags & SLP_OP_FLOAT64) || _slp_ctx_float(V->p->ctx) == 64))
            ? SLP_SUCCESS : SLP_ERR_TYPE;

    if (t == SLP_MAIN && (info->flags & SLP_OP_FLOAT_ONLY))
        return SLP_ERR_TYPE;

    if (t == SLP_MAIN && (info->flags & SLP_OP_LIMB) && !V->limb
            && !(op == SLP_OP_RETURN && _slp_ctx_nmod(V->p->ctx)))
        return SLP_ERR_TYPE;

    if (t == SLP_MAIN && (info->flags & SLP_OP_LIMB64) && V->limb != 64)
        return SLP_ERR_TYPE;

    if (t == SLP_MAIN && (info->flags & SLP_OP_ORDERED) && !V->limb && !V->ordered)
        return SLP_ERR_TYPE;

    return SLP_SUCCESS;
}

static int
_check_arr(slp_srcptr p, uint32_t arr, int store)
{
    if ((slong) arr >= p->nr_arrs)
        return SLP_ERR_HANDLE;

    if (p->arrs[arr].kind == (store ? SLP_ARR_INPUT : SLP_ARR_OUTPUT))
        return SLP_ERR_ARRAY;

    return SLP_SUCCESS;
}

/* The top block if it is opened by op, otherwise -1. */
static slong
_top(const slp_verifier * V, slp_op_t op)
{
    slong top;

    if (V->depth == 0)
        return -1;

    top = V->stack[V->depth - 1];
    return (V->p->ins[top].op == op) ? top : -1;
}

/* Checks that instruction ix is the last of its block. */
static int
_check_last(const slp_verifier * V, slong ix)
{
    slp_op_t next;

    if (ix + 1 == V->p->nr_ins)
        return SLP_SUCCESS;

    next = (slp_op_t) V->p->ins[ix + 1].op;
    if (next != SLP_OP_ELSE && next != SLP_OP_FI)
        return SLP_ERR_RETURN;

    return SLP_SUCCESS;
}

static int
_verify_return(slp_verifier * V, slong ix, const uint32_t * s)
{
    uint8_t t[256];
    int k, nr = V->p->ins[ix].nr_in;

    if (nr == 2 && s[0] == SLP_NONE)
    {
        if (s[1] != SLP_NONE)
            return SLP_ERR_FORMAT;
        nr = 0;
    }
    else if (nr == 2 && s[1] == SLP_NONE)
        nr = 1;

    for (k = 0; k < nr; k++)
    {
        TRY(_use(t + k, V, s[k]));
        /* (a function may return elements of any ring) */
        if (V->p->func == SLP_NONE)
            TRY(_check_type(V, SLP_OP_RETURN, t[k]));
    }

    /* not in a loop, and last in its block */
    if (V->loop_depth != 0)
        return SLP_ERR_RETURN;
    TRY(_check_last(V, ix));
    V->done[V->depth] = 1;

    if (V->nr_ret < 0)
    {
        V->nr_ret = nr;
        for (k = 0; k < nr; k++)
            V->ret_type[k] = t[k];
    }
    else
    {
        if (nr != V->nr_ret)
            return SLP_ERR_RETURN;
        for (k = 0; k < nr; k++)
            if (t[k] != V->ret_type[k])
                return SLP_ERR_RETURN;
    }

    return SLP_SUCCESS;
}

/* Checks the call ins, of operands s, whose types are t, and sets res to the types of its
 * results. */
static int
_verify_call(uint8_t * res, slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s, const uint8_t * t)
{
    const uint32_t * v = NULL;
    slp_func f = s[ins->nr_in];
    slp_srcptr g;
    slong k;

    /* one made before this (and SLP_NONE, of a program, is after all) */
    if (p->funcs == NULL || (slong) f >= p->funcs->nr || f >= p->func)
        return SLP_ERR_HANDLE;

    g = p->funcs->body[f];
    if (ins->nr_in != g->nr_args || ins->nr_out != _slp_returned(&v, g))
        return SLP_ERR_FORMAT;
    for (k = 0; k < ins->nr_in; k++)
        if (t[k] != g->vals[g->args[k].idx].type)
            return SLP_ERR_TYPE;
    for (k = 0; k < ins->nr_out; k++)
        res[k] = g->vals[v[k]].type;
    return SLP_SUCCESS;
}

/* Checks the instruction ix, except for its outputs, and opens and closes
 * scopes.  Sets res[k] to the type of output k and *scope to the scope in
 * which the outputs are defined. */
static int
_verify_ins(uint8_t * res, uint32_t * scope, slp_verifier * V, slong ix,
        const uint32_t * s)
{
    slp_srcptr p = V->p;
    slp_ins_srcptr ins = p->ins + ix;
    slp_op_t op = (slp_op_t) ins->op;
    slong nr_in = ins->nr_in, k, top;
    uint8_t t[256];

    /* the second value of a return may be absent */
    if (op == SLP_OP_RETURN)
        return _verify_return(V, ix, s);

    for (k = 0; k < nr_in; k++)
        TRY(_use(t + k, V, s[k]));

    *scope = (V->depth == 0) ? (uint32_t) p->nr_ins : (uint32_t) V->arm[V->depth - 1];

    switch (op)
    {
        case SLP_OP_CALL:
            return _verify_call(res, p, ins, s, t);

        case SLP_OP_LOAD:
            TRY(_check_arr(p, s[1], 0));
            if (t[0] != SLP_Z64)
                return SLP_ERR_TYPE;
            res[0] = p->arrs[s[1]].type;
            return SLP_SUCCESS;

        case SLP_OP_STORE:
            TRY(_check_arr(p, s[2], 1));
            if (t[1] != SLP_Z64 || t[0] != p->arrs[s[2]].type)
                return SLP_ERR_TYPE;
            return SLP_SUCCESS;

        case SLP_OP_LOAD_IF:
            TRY(_check_arr(p, s[2], 0));
            if (t[0] != SLP_Z64 || t[1] != SLP_CARRY)
                return SLP_ERR_TYPE;
            res[0] = p->arrs[s[2]].type;
            return SLP_SUCCESS;

        case SLP_OP_STORE_IF:
            TRY(_check_arr(p, s[3], 1));
            if (t[1] != SLP_Z64 || t[2] != SLP_CARRY || t[0] != p->arrs[s[3]].type)
                return SLP_ERR_TYPE;
            return SLP_SUCCESS;

        case SLP_OP_BITS:
            if (t[0] != SLP_Z64)
                return SLP_ERR_TYPE;
            res[0] = SLP_CARRY;
            return SLP_SUCCESS;

        case SLP_OP_LOOP_BEGIN:
            if (t[0] != SLP_Z64)
                return SLP_ERR_TYPE;
            if ((int32_t) s[nr_in] < 0 || (int32_t) s[nr_in + 1] < 1)
                return SLP_ERR_LOOP;
            res[0] = SLP_Z64;
            for (k = 1; k < nr_in; k++)
            {
                TRY(_check_type(V, op, t[k]));
                res[k] = t[k];
            }
            /* (its index and carried values are seen in all its body,
               what its body defines only up to the next SEAM) */
            V->stack[V->depth] = ix;
            V->arm[V->depth] = p->nr_ins + 1 + ix;
            V->depth++;
            V->done[V->depth] = 0;
            V->loop_depth++;
            V->open[ix] = 1;
            V->open[p->nr_ins + 1 + ix] = 1;
            *scope = ix;
            return SLP_SUCCESS;

        case SLP_OP_SEAM:
            top = _top(V, SLP_OP_LOOP_BEGIN);
            if (top < 0 || (p->ins[top].flags & SLP_INS_INDEPENDENT)
                    || s[nr_in] != p->ins[top].out0 || nr_in != p->ins[top].nr_in - 1)
                return SLP_ERR_LOOP;
            for (k = 0; k < nr_in; k++)
            {
                res[k] = p->vals[p->ins[top].out0 + 1 + k].type;
                if (t[k] != res[k])
                    return SLP_ERR_TYPE;
            }
            V->open[V->arm[V->depth - 1]] = 0;
            V->open[ix] = 1;
            V->arm[V->depth - 1] = ix;
            *scope = ix;
            return SLP_SUCCESS;

        case SLP_OP_LOOP_END:
            top = _top(V, SLP_OP_LOOP_BEGIN);
            if (top < 0 || s[nr_in] != p->ins[top].out0 || nr_in != p->ins[top].nr_in - 1)
                return SLP_ERR_LOOP;
            for (k = 0; k < nr_in; k++)
            {
                res[k] = p->vals[p->ins[top].out0 + 1 + k].type;
                if (t[k] != res[k])
                    return SLP_ERR_TYPE;
            }
            V->open[V->arm[V->depth - 1]] = 0;
            V->open[top] = 0;
            V->depth--;
            V->loop_depth--;
            *scope = (V->depth == 0) ? (uint32_t) p->nr_ins : (uint32_t) V->arm[V->depth - 1];
            return SLP_SUCCESS;

        case SLP_OP_DO_BEGIN:
            for (k = 0; k < nr_in; k++)
            {
                TRY(_check_type(V, op, t[k]));
                res[k] = t[k];
            }
            V->stack[V->depth] = ix;
            V->arm[V->depth] = ix;
            V->depth++;
            V->done[V->depth] = 0;
            V->loop_depth++;
            V->open[ix] = 1;
            *scope = ix;
            return SLP_SUCCESS;

        case SLP_OP_DO_END:
            top = _top(V, SLP_OP_DO_BEGIN);
            if (top < 0 || s[nr_in] != (uint32_t) top || nr_in != p->ins[top].nr_in + 1)
                return SLP_ERR_LOOP;
            if (t[0] != SLP_CARRY)
                return SLP_ERR_TYPE;
            for (k = 1; k < nr_in; k++)
            {
                res[k - 1] = p->vals[p->ins[top].out0 + k - 1].type;
                if (t[k] != res[k - 1])
                    return SLP_ERR_TYPE;
            }
            V->open[top] = 0;
            V->depth--;
            V->loop_depth--;
            *scope = (V->depth == 0) ? (uint32_t) p->nr_ins : (uint32_t) V->arm[V->depth - 1];
            return SLP_SUCCESS;

        case SLP_OP_IF:
            if (t[0] != SLP_CARRY)
                return SLP_ERR_TYPE;
            V->stack[V->depth] = ix;
            V->arm[V->depth] = ix;
            V->depth++;
            V->done[V->depth] = 0;
            V->open[ix] = 1;
            return SLP_SUCCESS;

        case SLP_OP_ELSE:
            top = _top(V, SLP_OP_IF);
            if (top < 0 || V->arm[V->depth - 1] != top || s[nr_in] != (uint32_t) top)
                return SLP_ERR_LOOP;
            for (k = 0; k < nr_in; k++)
                TRY(_check_type(V, op, t[k]));
            V->open[top] = 0;
            V->open[ix] = 1;
            V->arm[V->depth - 1] = ix;
            V->then_done[V->depth - 1] = V->done[V->depth];
            V->done[V->depth] = 0;
            return SLP_SUCCESS;

        case SLP_OP_FI:
        {
            slong els;
            int done;

            top = _top(V, SLP_OP_IF);
            if (top < 0 || s[nr_in] != (uint32_t) top)
                return SLP_ERR_LOOP;

            els = V->arm[V->depth - 1];
            if (els == top)
            {
                /* no else arm */
                if (nr_in != 0)
                    return SLP_ERR_LOOP;
            }
            else
            {
                slp_ins_srcptr e = p->ins + els;
                const uint32_t * es = slp_ins_nr_slots(e) <= 4 ? e->in : p->ext + e->in[0];

                if (e->nr_in != nr_in)
                    return SLP_ERR_LOOP;
                for (k = 0; k < nr_in; k++)
                {
                    if (p->vals[es[k]].type != t[k])
                        return SLP_ERR_TYPE;
                    if (p->vals[es[k]].lanes != p->vals[s[k]].lanes)
                        return SLP_ERR_LANES;
                }
            }

            for (k = 0; k < nr_in; k++)
            {
                TRY(_check_type(V, op, t[k]));
                res[k] = t[k];
            }

            done = (els != top) && V->then_done[V->depth - 1] && V->done[V->depth];

            V->open[els] = 0;
            V->depth--;
            *scope = (V->depth == 0) ? (uint32_t) p->nr_ins : (uint32_t) V->arm[V->depth - 1];

            if (done)
            {
                TRY(_check_last(V, ix));
                V->done[V->depth] = 1;
            }

            return SLP_SUCCESS;
        }

        case SLP_OP_ASSUME:
            if (t[0] != SLP_CARRY)
                return SLP_ERR_TYPE;
            return SLP_SUCCESS;

        case SLP_OP_SEL:
            if (t[0] != SLP_CARRY || t[1] != t[2])
                return SLP_ERR_TYPE;
            TRY(_check_type(V, op, t[1]));
            res[0] = t[1];
            return SLP_SUCCESS;

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            if (t[1] != SLP_Z64)
                return SLP_ERR_TYPE;
            TRY(_check_type(V, op, t[0]));
            res[0] = t[0];
            return SLP_SUCCESS;

        case SLP_OP_SET_Z64:
        case SLP_OP_SET_BITS:
            if (t[0] != SLP_Z64)
                return SLP_ERR_TYPE;
            TRY(_check_type(V, op, SLP_MAIN));
            res[0] = SLP_MAIN;
            return SLP_SUCCESS;

        case SLP_OP_GET_Z64:
        case SLP_OP_GET_BITS:
            TRY(_check_type(V, op, t[0]));
            res[0] = SLP_Z64;
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
            if (t[0] != t[1] || t[2] != SLP_CARRY)
                return SLP_ERR_TYPE;
            TRY(_check_type(V, op, t[0]));
            res[0] = t[0];
            res[1] = SLP_CARRY;
            return SLP_SUCCESS;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            if (t[0] != t[1])
                return SLP_ERR_TYPE;
            TRY(_check_type(V, op, t[0]));
            res[0] = SLP_CARRY;
            return SLP_SUCCESS;

        default:
            /* all operands and results of type T */
            for (k = 1; k < nr_in; k++)
                if (t[k] != t[0])
                    return SLP_ERR_TYPE;
            TRY(_check_type(V, op, t[0]));
            for (k = 0; k < ins->nr_out; k++)
                res[k] = t[0];
            return SLP_SUCCESS;
    }
}

/* Checks the shape of the record: counts and operand slots. */
static int
_verify_format(const uint32_t ** s, slp_srcptr p, slp_ins_srcptr ins)
{
    slp_op_info_srcptr info;
    slong nr_slots;

    if (ins->op >= SLP_OP_COUNT)
        return SLP_ERR_FORMAT;

    /* SLP_INS_EXACT or relaxations only on ops from MOVE on, not both,
       and SLP_INS_EXISTS only on LOAD and STORE; those of a LOOP_BEGIN are
       SLP_INS_INDEPENDENT and a number, and those of an IF a number */
    if (ins->op == SLP_OP_LOAD || ins->op == SLP_OP_STORE)
    {
        if ((ins->flags & ~SLP_INS_EXISTS) != 0)
            return SLP_ERR_FORMAT;
    }
    else if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_IF)
        ;       /* (any number, see slp_loop_expect and slp_if_prob) */
    else if ((ins->flags & ~(SLP_INS_EXACT | SLP_INS_RELAX)) != 0
            || (ins->flags != 0 && ins->op < SLP_OP_MOVE)
            || ((ins->flags & SLP_INS_EXACT) && (ins->flags & SLP_INS_RELAX)))
        return SLP_ERR_FORMAT;

    info = slp_op_info + ins->op;

    switch (ins->op)
    {
        case SLP_OP_RETURN:
            if (ins->nr_in < 2 || (ins->nr_in > 2 && p->func == SLP_NONE) || ins->nr_out != 0)
                return SLP_ERR_FORMAT;
            break;
        case SLP_OP_CALL:
            break;      /* (see _verify_call) */
        case SLP_OP_LOOP_BEGIN:
            if (ins->nr_in < 1 || ins->nr_out != ins->nr_in)
                return SLP_ERR_FORMAT;
            break;
        case SLP_OP_LOOP_END:
        case SLP_OP_SEAM:
        case SLP_OP_DO_BEGIN:
        case SLP_OP_FI:
            if (ins->nr_out != ins->nr_in)
                return SLP_ERR_FORMAT;
            break;
        case SLP_OP_DO_END:
            if (ins->nr_in < 1 || ins->nr_out != ins->nr_in - 1)
                return SLP_ERR_FORMAT;
            break;
        case SLP_OP_ELSE:
            if (ins->nr_out != 0)
                return SLP_ERR_FORMAT;
            break;
        default:
            if (ins->nr_in != info->nr_in || ins->nr_out != info->nr_out)
                return SLP_ERR_FORMAT;
    }

    if (ins->nr_out == 0 && ins->out0 != SLP_NONE)
        return SLP_ERR_FORMAT;

    nr_slots = slp_ins_nr_slots(ins);
    if (nr_slots <= 4)
        *s = ins->in;
    else if ((slong) ins->in[0] + nr_slots > p->nr_ext)
        return SLP_ERR_FORMAT;
    else
        *s = p->ext + ins->in[0];

    return SLP_SUCCESS;
}

/* Defines the outputs of instruction ix in scope. */
static int
_define_outputs(slp_verifier * V, slong ix, const uint8_t * res, uint32_t scope)
{
    slp_srcptr p = V->p;
    slp_ins_srcptr ins = p->ins + ix;
    slong k;

    if (ins->nr_out == 0)
        return SLP_SUCCESS;

    if ((slong) ins->out0 + ins->nr_out > p->nr_vals)
        return SLP_ERR_HANDLE;

    for (k = 0; k < ins->nr_out; k++)
    {
        uint32_t v = ins->out0 + k;
        slp_val_info_srcptr val = p->vals + v;

        if (val->kind != SLP_VAL_INS || val->aux != (uint32_t) ix || V->scope[v] != SLP_NONE)
            return SLP_ERR_HANDLE;
        if (val->type != res[k])
            return SLP_ERR_TYPE;

        V->scope[v] = scope;
    }

    return SLP_SUCCESS;
}

/* Whether the nr values v[k] have as many lanes as those from r on. */
static int
_same_lanes(slp_srcptr p, const uint32_t * v, slp_val r, slong nr)
{
    slong k;

    for (k = 0; k < nr; k++)
        if (p->vals[v[k]].lanes != p->vals[r + k].lanes)
            return 0;
    return 1;
}

/* Checks the lanes of the operands s and the outputs of ins, which are
 * otherwise valid (those of the arms of an if are compared at its FI). */
static int
_verify_lanes(slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_val r = ins->out0, first;
    slong nr_in = ins->nr_in, k;
    int ok = 1, w;

#define LANES(v) (p->vals[v].lanes)

    switch (ins->op)
    {
        case SLP_OP_RETURN:
            for (k = 0; k < nr_in; k++)
                ok &= (s[k] == SLP_NONE || LANES(s[k]) == 1);
            break;

        case SLP_OP_CALL:
            for (k = 0; k < nr_in; k++)
                ok &= (LANES(s[k]) == 1);
            for (k = 0; k < ins->nr_out; k++)
                ok &= (LANES(r + k) == 1);
            break;

        case SLP_OP_LOOP_BEGIN:
            ok = LANES(s[0]) == 1 && LANES(r) == 1 && _same_lanes(p, s + 1, r + 1, nr_in - 1);
            break;

        case SLP_OP_LOOP_END:
        case SLP_OP_SEAM:
            ok = _same_lanes(p, s, r, nr_in) && _same_lanes(p, s, s[nr_in] + 1, nr_in);
            break;

        case SLP_OP_DO_END:
            first = p->ins[s[nr_in]].out0;
            ok = LANES(s[0]) == 1 && _same_lanes(p, s + 1, r, nr_in - 1)
                && _same_lanes(p, s + 1, first, nr_in - 1);
            break;

        case SLP_OP_DO_BEGIN:
        case SLP_OP_FI:
            ok = _same_lanes(p, s, r, nr_in);
            break;

        case SLP_OP_ELSE:
            break;

        case SLP_OP_IF:
        case SLP_OP_ASSUME:
        case SLP_OP_LOAD:
            ok = LANES(s[0]) == 1;
            break;

        case SLP_OP_STORE:
            ok = LANES(s[1]) == 1;
            break;

        case SLP_OP_LOAD_IF:
            ok = LANES(s[0]) == 1 && (LANES(s[1]) == 1 || LANES(s[1]) == LANES(r));
            break;

        case SLP_OP_STORE_IF:
            ok = LANES(s[1]) == 1 && (LANES(s[2]) == 1 || LANES(s[2]) == LANES(s[0]));
            break;

        case SLP_OP_BITS:
            ok = LANES(s[0]) == 1 && LANES(r) <= 64;
            break;

        case SLP_OP_BROADCAST:
            ok = LANES(s[0]) == 1 && LANES(r) >= 2;
            break;

        case SLP_OP_INSERT:
            w = LANES(s[0]);
            ok = w >= 2 && LANES(s[1]) == 1 && LANES(r) == w && s[2] < (uint32_t) w;
            break;

        case SLP_OP_EXTRACT:
            w = LANES(s[0]);
            ok = w >= 2 && LANES(r) == 1 && s[1] < (uint32_t) w;
            break;

        case SLP_OP_ANY:
            ok = LANES(s[0]) >= 2 && LANES(r) == 1;
            break;

        case SLP_OP_PERM:
            w = LANES(r);
            ok = LANES(s[0]) >= 2 && w >= 2 && w <= 64 && (slong) s[1] + w <= p->nr_perm;
            for (k = 0; ok && k < w; k++)
                ok = (p->perm[s[1] + k] < FLINT_MIN(LANES(s[0]), 64));
            break;

        default:
            w = LANES(s[0]);
            for (k = 1; k < nr_in; k++)
                ok &= (LANES(s[k]) == w || (LANES(s[k]) == 1 && (slp_op_info[ins->op].flags & SLP_OP_SHIFT)));
            for (k = 0; k < ins->nr_out; k++)
                ok &= (LANES(r + k) == w);
    }

#undef LANES

    return ok ? SLP_SUCCESS : SLP_ERR_LANES;
}

static int
_verify(slong * where, slp_verifier * V)
{
    slp_srcptr p = V->p;
    slong ix;

    *where = -1;
    TRY(_verify_tables(p));

    for (ix = 0; ix < p->nr_vals; ix++)
        V->scope[ix] = (p->vals[ix].kind == SLP_VAL_INS) ? SLP_NONE : (uint32_t) p->nr_ins;
    for (ix = 0; ix < 2 * p->nr_ins + 1; ix++)
        V->open[ix] = 0;
    V->open[p->nr_ins] = 1;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s;
        uint8_t res[256];
        uint32_t scope;

        *where = ix;
        TRY(_verify_format(&s, p, p->ins + ix));
        TRY(_verify_ins(res, &scope, V, ix, s));
        TRY(_define_outputs(V, ix, res, scope));
        TRY(_verify_lanes(p, p->ins + ix, s));
    }

    if (V->depth != 0)
    {
        *where = V->stack[V->depth - 1];
        return SLP_ERR_LOOP;
    }

    /* falling off the end returns nothing */
    if (V->nr_ret > 0 && !V->done[0])
    {
        *where = p->nr_ins - 1;
        return SLP_ERR_RETURN;
    }

    /* every instruction output is defined by its instruction */
    *where = -1;
    for (ix = 0; ix < p->nr_vals; ix++)
        if (V->scope[ix] == SLP_NONE)
            return SLP_ERR_HANDLE;

    return SLP_SUCCESS;
}

/* As slp_verify, but for the functions, which are valid if p may call them. */
static int
_verify_one(slong * where, slp_srcptr p)
{
    slp_verifier V;
    int status;

    V.p = p;
    V.scope = flint_malloc(FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    V.open = flint_malloc(2 * p->nr_ins + 1);
    V.stack = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    V.arm = flint_malloc(FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    V.done = flint_malloc(p->nr_ins + 1);
    V.then_done = flint_malloc(FLINT_MAX(p->nr_ins, 1));
    V.done[0] = 0;
    V.depth = 0;
    V.loop_depth = 0;
    V.limb = _slp_ctx_limb(p->ctx);
    V.flt = (_slp_ctx_float(p->ctx) != 0);
    V.ordered = (gr_ctx_is_ordered_ring(p->ctx) == T_TRUE);
    V.nr_ret = -1;

    status = _verify(where, &V);

    flint_free(V.scope);
    flint_free(V.open);
    flint_free(V.stack);
    flint_free(V.arm);
    flint_free(V.done);
    flint_free(V.then_done);

    return status;
}

int
slp_verify(slong * where, const slp_t p)
{
    slong w, f, nr = (p->funcs == NULL) ? 0 : FLINT_MIN((ulong) p->funcs->nr, (ulong) p->func);
    int status = SLP_SUCCESS;

    for (f = 0; f < nr && status == SLP_SUCCESS; f++)
    {
        slp_srcptr g = p->funcs->body[f];

        w = -1;
        status = (g->func != (slp_func) f || g->funcs != p->funcs || g->ctx != p->ctx)
            ? SLP_ERR_FORMAT : _verify_one(&w, g);
        if (status != SLP_SUCCESS)
            w = -2 - f;
    }
    if (status == SLP_SUCCESS)
        status = _verify_one(&w, p);

    if (where != NULL)
        *where = w;

    return status;
}

#undef TRY
