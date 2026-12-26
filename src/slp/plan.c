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

/* Sets the layouts of the arguments that are not fixed, and those of the
 * values returned by ret (if any are), with plan->lanes. */
static int
_set_layouts(slp_plan_struct * plan, const slp_t p, slp_ins_srcptr ret)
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
        if (plan->word != 0 && plan->fixed[k] == PLAN_FREE && _arg_type(p, k) == SLP_MAIN
                && _in_memory(plan, p, k))
            l->word = plan->word;
    }

    for (k = 0; k < plan->nr_ret; k++)
    {
        slp_type_t type = (slp_type_t) p->vals[ret->in[k]].type;

        status = _native(plan->ret + k, type, p, plan->lanes, 0);
        if (status != SLP_SUCCESS)
            return status;
        if (plan->word != 0 && plan->batch && type == SLP_MAIN)
            plan->ret[k].word = plan->word;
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
    if (l->radix != 0 || l->nr_words != 1)
        return SLP_ERR_UNSUPPORTED;

    status = _native(e, _arg_type(p, k), p, l->lanes, l->shared);
    if (status != SLP_SUCCESS)
        return status;
    if (_arg_type(p, k) == SLP_MAIN && _in_memory(plan, p, k) && _slp_word_fits(p->ctx, l->word))
        e->word = l->word;
    return slp_layout_equal(l, e) ? SLP_SUCCESS : SLP_ERR_ARG;
}

/* The most lanes tried, in registers and in all. */
#define MAX_REGS 8
#define MAX_LANES 64

/* Vectors of 512 bits are taken unless the time estimated with them is above
 * this times that with 256: where the estimates are the same, they are mostly
 * faster, as half as many instructions do the work. */
#define WIDER 1.1

/* The MAIN lanes of a register of the target t in code for programs over ctx:
 * those of the limbs, for Z/nZ. */
static int
_vector_lanes(slp_compiler_t c, const slp_target_struct * t, gr_ctx_struct * ctx)
{
    if (_slp_ctx_nmod(ctx))
        ctx = _slp_compiler_limb(c, ctx);
    return _slp_backend(t->arch)->lanes(t, _slp_ctx_float(ctx), _slp_ctx_limb(ctx), SLP_OP_BROADCAST);
}

/* The time estimated for an instance by the plan, whose lanes are set, or -1
 * if it is not compiled so: that of a block, of many, by its lanes, or if
 * plan->expect is said, that of the blocks these instances take, by how many
 * they are. */
static double
_estimate(const slp_plan_struct * plan, slp_compiler_t c, const slp_t p)
{
    const slp_target_struct * t = &plan->target;
    double cost = -1;
    slong ix;
    slp_t q;

    slp_init(q, p->ctx);
    if (slp_batch(q, p, plan) == SLP_SUCCESS)
    {
        _slp_compiler_optimize(c, q, plan->fp);
        if (_slp_compiler_widen(c, t, plan->fp) == SLP_SUCCESS)
        {
            _slp_arena_reset(&c->arena);
            cost = _slp_cost(&c->work, _slp_compiler_machine(c, t), &c->arena);
            if (plan->expect == 0)
                cost /= plan->lanes;
            else
            {
                /* (of as many blocks as the flags of the loop say, which is not
                   just how many there are) */
                double nr = ceil(plan->expect / plan->lanes);

                for (ix = 0; q->ins[ix].op != SLP_OP_LOOP_BEGIN; ix++) ;
                cost = cost / _slp_loop_expected(q->ins + ix) * nr / plan->expect;
            }
        }
    }
    slp_clear(q);
    /* (the ring may be gone when c is used next) */
    _slp_reset(&c->work, c->limb);
    _slp_reset(&c->tmp, c->limb);
    return cost;
}

/* Sets plan->lanes, the instances that code for the plan computes at once, to
 * the W of the least estimated time an instance, or the first that is near it,
 * as fewer lanes take less memory at a time; or to fixed if that is not 0.
 * Returns the estimate. */
static double
_choose_lanes(slp_plan_struct * plan, slp_compiler_t c, const slp_t p, int fixed)
{
    const slp_target_struct * t = &plan->target;
    int v = _vector_lanes(c, t, p->ctx);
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
            || _vector_lanes(c, &plan->target, p->ctx) == 1)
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

int
slp_plan(slp_plan_t plan, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts)
{
    const slp_backend_struct * B;
    slong k, ix;
    int lanes = 0, status;

    if (plan->nr_args != p->nr_args)
        return SLP_ERR_ARG;

    plan->target = (opts != NULL && opts->target != NULL) ? *opts->target : c->host;
    plan->fp = (opts != NULL) ? opts->fp : 0;
    plan->objective = (opts != NULL) ? opts->objective : SLP_OBJECTIVE_DEFAULT;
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
    status = _set_layouts(plan, p, p->ins + ix);
    if (status != SLP_SUCCESS)
        return status;
    _choose(plan, c, p, lanes);
    return _set_layouts(plan, p, p->ins + ix);
}
