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
#include "nmod.h"
#include "gr.h"
#include "jit.h"

/* What fixed says of an argument. */
#define PLAN_FREE   0
#define PLAN_FIXED  1       /* to the layout in args */
#define PLAN_NATIVE 2       /* to that of p, with 1 lane */

static slp_type_t
_arg_type(const slp_t p, slong k)
{
    uint32_t idx = p->args[k].idx;

    return (slp_type_t) (p->args[k].is_array ? p->arrs[idx].type : p->vals[idx].type);
}

void
slp_plan_init(slp_plan_t plan, const slp_t p, int batch)
{
    slong k, n = p->nr_args;

    memset(plan, 0, sizeof(slp_plan_struct));
    plan->args = flint_calloc(FLINT_MAX(n, 1), sizeof(slp_layout_struct));
    plan->fixed = flint_calloc(FLINT_MAX(n, 1), 1);
    plan->nr_args = n;
    plan->batch = (batch != 0);

    for (k = 0; k < n; k++)
        plan->args[k].shared = plan->batch && !p->args[k].is_array && _arg_type(p, k) == SLP_Z64;
}

void
slp_plan_clear(slp_plan_t plan)
{
    flint_free(plan->args);
    flint_free(plan->fixed);
}

void
slp_plan_share(slp_plan_t plan, slong k, int shared)
{
    FLINT_ASSERT(k >= 0 && k < plan->nr_args);
    plan->args[k].shared = (shared != 0);
    plan->fixed[k] = PLAN_FREE;
}

void
slp_plan_word(slp_plan_t plan, int word)
{
    plan->word = word;
}

void
slp_plan_expect(slp_plan_t plan, double m)
{
    plan->expect = (m > 0) ? m : 0;
}

void
slp_plan_fix(slp_plan_t plan, slong k, const slp_layout_t l)
{
    FLINT_ASSERT(k >= 0 && k < plan->nr_args);
    plan->args[k] = *l;
    plan->fixed[k] = PLAN_FIXED;
}

void
slp_plan_fix_native(slp_plan_t plan, slong k)
{
    FLINT_ASSERT(k >= 0 && k < plan->nr_args);
    plan->fixed[k] = PLAN_NATIVE;
}

/* Sets l to the layout as the ring has it of values of a type, a CARRY as
 * a Z64. */
static int
_native(slp_layout_ptr l, slp_type_t type, const slp_t p, int lanes, int shared)
{
    int status = slp_layout_native(l, (type == SLP_CARRY) ? SLP_Z64 : type, p->ctx,
            shared ? 1 : lanes);

    /* (kept if refused, as what the caller asked for) */
    l->shared = shared;
    return status;
}

/* Whether argument k of p is an array as compiled: one of p, or a scalar
 * that varies. */
static int
_in_memory(const slp_plan_struct * plan, const slp_t p, slong k)
{
    return p->args[k].is_array || (plan->batch && !plan->args[k].shared);
}

void
_slp_plan_words(slp_ptr r, const slp_t p, const slp_plan_struct * plan)
{
    slong k;

    *r = *p;
    r->args = flint_malloc(FLINT_MAX(p->nr_args, 1) * sizeof(slp_arg_struct));
    for (k = 0; k < p->nr_args; k++)
    {
        r->args[k] = p->args[k];
        if (p->args[k].is_array && _arg_type(p, k) == SLP_MAIN)
        {
            r->args[k].word = _slp_layout_word(plan->args + k, p->ctx);
            r->args[k].form = plan->args[k].form;
        }
    }
}

/* Sets the layouts of the arguments that are not fixed, and those of the
 * values returned by ret (if any are), with plan->lanes.  Elements have the word
 * that was asked for, else that of p, else word (0: as the ring has them); and the form
 * of p, or if that is plain, form. */
static int
_set_layouts(slp_plan_struct * plan, const slp_t p, slp_ins_srcptr ret, int word, int form)
{
    slong k;
    int status;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_layout_ptr l = plan->args + k;

        if (plan->fixed[k] == PLAN_FIXED)
            continue;
        status = _native(l, _arg_type(p, k), p, plan->lanes, l->shared);
        if (status != SLP_SUCCESS)
            return status;
        if (p->args[k].word != 0)
            l->word = p->args[k].word;
        l->form = p->args[k].form;
        if (plan->fixed[k] == PLAN_FREE && _arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k))
        {
            if (plan->word != 0)
                l->word = plan->word;
            else if (word != 0 && p->args[k].word == 0)
                l->word = word;
            if (l->form == SLP_FORM_PLAIN)
                l->form = form;
        }
    }

    for (k = 0; k < plan->nr_ret; k++)
    {
        slp_type_t type = (slp_type_t) p->vals[ret->in[k]].type;

        status = _native(plan->ret + k, type, p, plan->lanes, 0);
        if (status != SLP_SUCCESS)
            return status;
        if ((plan->word != 0 || word != 0) && plan->batch && type == SLP_MAIN)
            plan->ret[k].word = (plan->word != 0) ? plan->word : word;
        if (plan->batch && type == SLP_MAIN)
            plan->ret[k].form = form;
    }

    return SLP_SUCCESS;
}

/* Checks the layout l that the caller fixed for argument k of p. */
static int
_check_fixed(const slp_plan_struct * plan, const slp_t p, slong k)
{
    const slp_layout_struct * l = plan->args + k;
    slp_layout_t e;
    int status;

    if (l->lanes == 0 || l->nr_words == 0 || (l->shared && l->lanes != 1))
        return SLP_ERR_ARG;
    status = _native(e, _arg_type(p, k), p, l->lanes, l->shared);
    if (status != SLP_SUCCESS)
        return status;
    if (l->radix != 0 || l->nr_words != e->nr_words)
        return SLP_ERR_UNSUPPORTED;
    if (_arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k) && _slp_word_fits(p->ctx, l->word))
        e->word = l->word;
    if (l->form != SLP_FORM_PLAIN && (l->form != SLP_FORM_MONTGOMERY || !_slp_form_fits(p->ctx)))
        return SLP_ERR_UNSUPPORTED;
    if (_arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k))
        e->form = l->form;
    return slp_layout_equal(l, e) ? SLP_SUCCESS : SLP_ERR_ARG;
}

/* The most lanes tried, in registers and in all. */
#define MAX_REGS 8
#define MAX_LANES 64

/* Vectors of 512 bits are taken unless the time estimated with them is above
 * this times that with 256: where the estimates are the same, they are mostly
 * faster, as half as many instructions do the work. */
#define WIDER 1.1

/* The MAIN lanes of a register of the target in code for p by the plan, whose
 * layouts are set: those of the limbs, for Z/nZ (see _slp_compiler_limb). */
static int
_vector_lanes(const slp_plan_struct * plan, slp_compiler_t c, const slp_t p)
{
    const slp_target_struct * t = &plan->target;
    gr_ctx_struct * ctx = p->ctx;
    slong ix, k;

    /* (those of several limbs are only computed with one by one) */
    if (_slp_ctx_mpn_mod(ctx))
        return 1;
    if (_slp_ctx_nmod(ctx))
    {
        ctx = (NMOD_CTX(ctx).n <= UINT32_MAX) ? c->limb32 : c->limb;
        for (k = 0; k < p->nr_args; k++)
            if (_arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k) && plan->args[k].word > 32)
                ctx = c->limb;
        /* (a batch puts what is returned in arrays) */
        for (ix = 0; ix < p->nr_ins && plan->batch; ix++)
            for (k = 0; k < plan->nr_ret && p->ins[ix].op == SLP_OP_RETURN; k++)
                if (p->vals[p->ins[ix].in[k]].type == SLP_MAIN && plan->ret[k].word > 32)
                    ctx = c->limb;
    }
    return _slp_backend(t->arch)->lanes(t, _slp_ctx_float(ctx), _slp_ctx_limb(ctx), SLP_OP_BROADCAST);
}

void
_slp_say_trips(slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && _slp_loop_expected(p->ins + ix) == 0)
        {
            slp_loop l = { p->ins[ix].out0, p->ins[ix].nr_in - 1 };

            slp_loop_expect(p, l, SLP_TRIPS);
        }
}

/* The time estimated for p, one instance or a batch of them, as compiled by the plan, or -1
 * if it is not. */
static double
_time(const slp_plan_struct * plan, slp_compiler_t c, const slp_t p)
{
    const slp_target_struct * t = &plan->target;
    double cost = -1;
    int status;

    if (_slp_has_op(p, SLP_OP_CALL))
        status = _slp_compiler_lower_calls(c, t, p, NULL, plan->fp, 1);
    else
    {
        _slp_compiler_optimize(c, p, plan->fp);
        _slp_say_trips(&c->work);
        status = _slp_compiler_widen(c, t, plan->fp);
    }
    if (status == SLP_SUCCESS)
        cost = _slp_cost_all(c, &c->work, _slp_compiler_machine(c, t));
    /* (the ring may be gone when c is used next) */
    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    return cost;
}

/* The time estimated for an instance by the plan, whose lanes and layouts are set, or -1
 * if it is not compiled so: that of a block, of many, by its lanes, or if
 * plan->expect is said, that of the blocks these instances take, by how many
 * they are. */
static double
_estimate(const slp_plan_struct * plan, slp_compiler_t c, const slp_t p)
{
    double cost = -1;
    slong ix;
    slp_t q;

    if (!plan->batch)
    {
        slp_struct r;

        _slp_plan_words(&r, p, plan);
        cost = _time(plan, c, &r);
        flint_free(r.args);
        return cost;
    }

    slp_init(q, p->ctx);
    if (slp_batch(q, p, plan) == SLP_SUCCESS)
    {
        cost = _time(plan, c, q);
        if (cost >= 0 && plan->expect == 0)
            cost /= plan->lanes;
        else if (cost >= 0)
        {
            /* (of as many blocks as the flags of the loop say, which is not
               just how many there are) */
            double nr = ceil(plan->expect / plan->lanes);

            for (ix = 0; q->ins[ix].op != SLP_OP_LOOP_BEGIN; ix++) ;
            cost = cost / _slp_loop_expected(q->ins + ix) * nr / plan->expect;
        }
    }
    slp_clear(q);
    return cost;
}

/* Sets plan->lanes, the instances that code for the plan computes at once, to
 * the W of the least estimated time an instance, or the first that is near it,
 * as fewer lanes take less memory at a time; or to fixed if that is not 0.
 * Returns the estimate. */
static double
_choose_lanes(slp_plan_struct * plan, slp_compiler_t c, const slp_t p, int fixed)
{
    int v = _vector_lanes(plan, c, p);
    double cost[8], best = 0;
    int lanes[8], nr = 0, k, w;

    if (fixed != 0)
    {
        plan->lanes = fixed;
        return _estimate(plan, c, p);
    }

    for (w = 1; w <= FLINT_MIN(v * MAX_REGS, MAX_LANES); w = (w == 1) ? v : 2 * w)
    {
        plan->lanes = w;
        cost[nr] = _estimate(plan, c, p);
        if (cost[nr] < 0)
            break;
        lanes[nr] = w;
        best = (nr == 0) ? cost[0] : FLINT_MIN(best, cost[nr]);
        nr++;
    }

    for (k = 0; k < nr; k++)
        if (cost[k] <= 1.05 * best)
        {
            plan->lanes = lanes[k];
            return cost[k];
        }
    plan->lanes = 1;
    return -1;
}

/* Sets plan->lanes, to fixed if that is not 0, and the size of the vectors if
 * the target leaves it open; the rest of what the caller asked for, and
 * nr_ret, are set. */
static void
_choose(slp_plan_struct * plan, slp_compiler_t c, const slp_t p, int fixed)
{
    double cost, cost2;
    int lanes;

    plan->lanes = (fixed != 0) ? fixed : 1;
    if (!plan->batch || fixed == 1 || plan->objective != SLP_OBJECTIVE_THROUGHPUT
            || _vector_lanes(plan, c, p) == 1)
        return;

    if (!_slp_compiler_two_widths(c, &plan->target))
    {
        if (fixed == 0)
            _choose_lanes(plan, c, p, 0);
        return;
    }

    plan->target.vector_bits = 256;
    cost = _choose_lanes(plan, c, p, fixed);
    lanes = plan->lanes;
    plan->target.vector_bits = 512;
    cost2 = _choose_lanes(plan, c, p, fixed);
    if (cost2 < 0 || (cost >= 0 && cost2 > WIDER * cost))
    {
        plan->target.vector_bits = 256;
        plan->lanes = lanes;
    }
}

/* What the Z64 v of p is, as a length: a constant, or as often as a loop
 * of that count is expected to run, or 0 if that is not known. */
static double
_length(const slp_t p, slp_val v)
{
    double x = 0;
    slong ix;

    if (p->vals[v].kind == SLP_VAL_CONST)
        return (double) (int64_t) p->cst64[p->vals[v].aux];
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op == SLP_OP_LOOP_BEGIN
                && ((slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0])[0] == v)
            x = FLINT_MAX(x, _slp_loop_expected(ins));
    }
    return x;
}

/* The time estimated for getting the arrays of the plan to and from where they are,
 * by instance, as if all of each were gone over once, and called again and again
 * on the same; or -1 if it is not known how large they are.  (A shared array is
 * gone over by every instance, and taken to stay in the first caches.) */
static double
_memory(const slp_plan_struct * plan, slp_compiler_t c, const slp_t p)
{
    double size = 0, read = 0, write = 0, m = plan->batch ? plan->expect : 1;
    slp_memory_struct memory[SLP_MEMORIES];
    slong k;

    if (m == 0)
        return -1;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_layout_srcptr l = plan->args + k;
        double x = l->nr_words * (l->word / 8);
        slp_arr_info_srcptr arr = NULL;

        if (p->args[k].is_array)
        {
            arr = p->arrs + p->args[k].idx;
            x *= _length(p, arr->len);
            if (arr->times != SLP_NONE)
                x *= _length(p, arr->times);
            if (x == 0 && !(p->vals[arr->len].kind == SLP_VAL_CONST && arr->times == SLP_NONE))
                return -1;
        }
        else if (!_in_memory(plan, p, k))
            continue;

        size += l->shared ? x : m * x;
        if (l->shared)
            continue;
        if (arr != NULL && arr->kind != SLP_ARR_INPUT)
            write += x;
        else
            read += x;
    }
    for (k = 0; k < plan->nr_ret && plan->batch; k++)
    {
        double x = plan->ret[k].nr_words * (plan->ret[k].word / 8);

        size += m * x;
        write += x;
    }

    _slp_compiler_memory(memory, c, &plan->target);
    return _slp_memory_cost(memory, size, read, write);
}

/* A word of fewer bits is taken if the time estimated is less than this times that
 * with more. */
#define NARROWER 0.95

/* Chooses the word of the elements that nothing was said of, with the lanes for it
 * (or fixed), where those that the ring has were chosen, with lanes for them: 32
 * bits instead of 64, if n fits, if that is estimated to be faster, as it mostly is for
 * the vectors there are then; and fewer than 32 where it is not the arithmetic that
 * takes the time, but getting the arrays from memory, as computing on such
 * elements is mostly slower.  Returns it, or 0 for that of the ring. */
static int
_choose_word(slp_plan_struct * plan, slp_compiler_t c, const slp_t p, slp_ins_srcptr ret, int fixed, int bits)
{
    slp_plan_struct best = *plan;
    double mem, cost, time;
    int word = _slp_ctx_nmod(p->ctx), res = 0;

    if (plan->word != 0 || word == 0 || !_slp_word_fits(p->ctx, word / 2))
        return 0;
    /* (without knowing how large the arrays are, as if they were small) */
    mem = _memory(plan, c, p);
    if (word == 32 && mem <= 0)
        return 0;
    cost = _estimate(plan, c, p);
    if (cost < 0)
        return 0;
    time = FLINT_MAX(mem, cost);

    while (word > 8 && (word != 32 || mem > cost) && _slp_word_fits(p->ctx, word / 2))
    {
        word /= 2;
        plan->lanes = 1;
        plan->target.vector_bits = bits;
        if (_set_layouts(plan, p, ret, word, SLP_FORM_PLAIN) != SLP_SUCCESS)
            break;
        _choose(plan, c, p, fixed);
        cost = _estimate(plan, c, p);
        if (cost < 0)
            break;
        mem = _memory(plan, c, p);
        if (FLINT_MAX(mem, cost) < NARROWER * time)
        {
            time = FLINT_MAX(mem, cost);
            best = *plan;
            res = word;
        }
    }

    plan->lanes = best.lanes;
    plan->target = best.target;
    return res;
}

/* Chooses the form of the elements of the arrays that nothing was said of, for the plan with its
 * layouts set: Montgomery's, if that is estimated to be faster.  g is p, or p with the
 * functions that the code calls. */
static int
_choose_form(slp_plan_struct * plan, slp_compiler_t c, const slp_t p, const slp_t g, slp_ins_srcptr ret)
{
    double cost, x = -1;
    slong k;
    int any = 0;

    if (!_slp_form_fits(p->ctx)
            || !(_slp_has_op(p, SLP_OP_MUL) || _slp_has_op(p, SLP_OP_SQR) || _slp_has_op(p, SLP_OP_FMA)))
        return SLP_FORM_PLAIN;
    for (k = 0; k < p->nr_args; k++)
        any |= (plan->fixed[k] == PLAN_FREE && _arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k));
    if (!any)
        return SLP_FORM_PLAIN;

    cost = _estimate(plan, c, g);
    /* (where its functions cannot be called, as it is compiled then) */
    if (cost < 0 && g != p)
    {
        g = p;
        cost = _estimate(plan, c, g);
    }
    /* (if it is computed in that form already, the two are only to be compared as they are) */
    if (!c->redc)
        cost /= _slp_redc_margin(&plan->target, _slp_ctx_mpn_mod(p->ctx));
    if (_set_layouts(plan, p, ret, 0, SLP_FORM_MONTGOMERY) == SLP_SUCCESS)
        x = _estimate(plan, c, g);
    return (x >= 0 && (cost < 0 || x < cost)) ? SLP_FORM_MONTGOMERY : SLP_FORM_PLAIN;
}

/* slp_plan for p, which has no calls: g, or g with the bodies of functions in their place. */
static int
_plan(slp_plan_t plan, slp_compiler_t c, const slp_t p, const slp_t g, slp_opts_srcptr opts)
{
    const slp_backend_struct * B;
    slong k, ix;
    int lanes = 0, status, word, bits;

    plan->target = (opts != NULL && opts->target != NULL) ? *opts->target : c->host;
    plan->fp = (opts != NULL) ? opts->fp : 0;
    plan->objective = (opts != NULL) ? opts->objective : SLP_OBJECTIVE_DEFAULT;
    plan->calls = (opts != NULL) ? opts->calls : SLP_CALLS_DEFAULT;
    if (plan->objective == SLP_OBJECTIVE_DEFAULT)
        plan->objective = plan->batch ? SLP_OBJECTIVE_THROUGHPUT : SLP_OBJECTIVE_LATENCY;

    B = _slp_backend(plan->target.arch);
    if (B == NULL || B->isel == NULL)
        return SLP_ERR_UNSUPPORTED;

    /* (limbs of programs that were lowered may have words that nothing says
       they fit in) */
    for (k = 0; k < p->nr_args; k++)
        if (p->args[k].word != 0 && !_slp_word_fits(p->ctx, p->args[k].word))
            return SLP_ERR_UNSUPPORTED;
    if (plan->word != 0 && !_slp_word_fits(p->ctx, plan->word))
    {
        slp_layout_t e;

        status = slp_layout_native(e, SLP_MAIN, p->ctx, 1);
        if (status != SLP_SUCCESS)
            return status;
        if (plan->word != e->word)
            return SLP_ERR_ARG;
    }

    /* what the caller asked for */
    for (k = 0; k < p->nr_args; k++)
    {
        slp_layout_srcptr l = plan->args + k;
        int w;

        if (l->shared && p->args[k].is_array && p->arrs[p->args[k].idx].kind != SLP_ARR_INPUT)
            return SLP_ERR_ARG;
        if (plan->fixed[k] == PLAN_FIXED)
        {
            status = _check_fixed(plan, p, k);
            if (status != SLP_SUCCESS)
                return status;
        }
        if (plan->fixed[k] == PLAN_FREE || l->shared)
            continue;

        w = (plan->fixed[k] == PLAN_NATIVE) ? 1 : l->lanes;
        if (lanes != 0 && w != lanes)
            return SLP_ERR_UNSUPPORTED;
        lanes = w;
    }

    if (!plan->batch && lanes > 1)
        return SLP_ERR_ARG;
    if (lanes > 1 && _slp_ctx_mpn_mod(p->ctx))
        return SLP_ERR_UNSUPPORTED;

    /* the lengths (arguments or constants), the same for all instances */
    if (plan->batch)
        for (k = 0; k < p->nr_arrs; k++)
        {
            slp_val_info_srcptr v = p->vals + p->arrs[k].len;

            if (v->kind == SLP_VAL_ARG && !plan->args[v->aux].shared)
                return SLP_ERR_UNSUPPORTED;
        }

    /* the returned values (all RETURNs have the same types) */
    plan->nr_ret = 0;
    memset(plan->ret, 0, sizeof(plan->ret));
    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_RETURN; ix++) ;
    if (ix < p->nr_ins)
        while (plan->nr_ret < 2 && p->ins[ix].in[plan->nr_ret] != SLP_NONE)
            plan->nr_ret++;

    /* (the words, by which the lanes are chosen, and then the lanes) */
    plan->lanes = 1;
    bits = plan->target.vector_bits;
    status = _set_layouts(plan, p, p->ins + ix, 0, SLP_FORM_PLAIN);
    if (status != SLP_SUCCESS)
        return status;
    _choose(plan, c, p, lanes);
    word = _choose_word(plan, c, p, p->ins + ix, lanes, bits);
    return _set_layouts(plan, p, p->ins + ix, word, _choose_form(plan, c, p, _slp_plan_calls(plan) ? g : p, p->ins + ix));
}

int
slp_plan(slp_plan_t plan, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts)
{
    slp_t t;
    int status;

    if (plan->nr_args != p->nr_args)
        return SLP_ERR_ARG;
    if (!_slp_has_op(p, SLP_OP_CALL))
        return _plan(plan, c, p, p, opts);

    slp_init(t, p->ctx);
    status = slp_inline(t, p);
    if (status == SLP_SUCCESS)
        status = _plan(plan, c, t, p, opts);
    slp_clear(t);
    return status;
}
