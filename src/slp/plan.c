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
#include "jit.h"

/* What fixed says of an argument. */
#define PLAN_FREE   0
#define PLAN_FIXED  1       /* to the layout in args */
#define PLAN_NATIVE 2       /* to that of the ring, with 1 lane */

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

/* Checks the layout l that the caller fixed for argument k of p. */
static int
_check_fixed(const slp_layout_struct * l, const slp_t p, slong k)
{
    slp_layout_t e;
    int status;

    if (l->lanes == 0 || l->nr_words == 0 || (l->shared && l->lanes != 1))
        return SLP_ERR_ARG;
    if (l->radix != 0 || l->nr_words != 1)
        return SLP_ERR_UNSUPPORTED;

    status = _native(e, _arg_type(p, k), p, l->lanes, l->shared);
    if (status != SLP_SUCCESS)
        return status;
    return slp_layout_equal(l, e) ? SLP_SUCCESS : SLP_ERR_ARG;
}

/* The instances that code for the plan computes at once, given that the
 * caller fixed none.  (Nothing makes code for more than one yet.  This is to
 * be the W of the least estimated cost an instance for the objective and
 * target, 1 being general registers.) */
static int
_choose_lanes(const slp_plan_struct * plan, const slp_t p)
{
    (void) plan;
    (void) p;
    return 1;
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

    /* what the caller asked for */
    for (k = 0; k < p->nr_args; k++)
    {
        slp_layout_srcptr l = plan->args + k;
        int w;

        if (l->shared && p->args[k].is_array && p->arrs[p->args[k].idx].kind != SLP_ARR_INPUT)
            return SLP_ERR_ARG;
        if (plan->fixed[k] == PLAN_FIXED)
        {
            status = _check_fixed(l, p, k);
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

    plan->lanes = (lanes != 0) ? lanes : _choose_lanes(plan, p);

    for (k = 0; k < p->nr_args; k++)
        if (plan->fixed[k] != PLAN_FIXED)
        {
            status = _native(plan->args + k, _arg_type(p, k), p, plan->lanes, plan->args[k].shared);
            if (status != SLP_SUCCESS)
                return status;
        }

    /* the returned values (all RETURNs have the same types) */
    plan->nr_ret = 0;
    memset(plan->ret, 0, sizeof(plan->ret));
    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_RETURN; ix++) ;
    if (ix < p->nr_ins)
        for (k = 0; k < 2 && p->ins[ix].in[k] != SLP_NONE; k++)
        {
            status = _native(plan->ret + k, (slp_type_t) p->vals[p->ins[ix].in[k]].type, p, plan->lanes, 0);
            if (status != SLP_SUCCESS)
                return status;
            plan->nr_ret++;
        }

    return SLP_SUCCESS;
}
