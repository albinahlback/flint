/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "gr.h"
#include "jit.h"

/* Arena *********************************************************************/

#define SLP_ARENA_MIN 4096

void
_slp_arena_init(slp_arena_ptr a)
{
    a->base = NULL;
    a->used = 0;
    a->alloc = 0;
    a->used_old = 0;
    a->old = NULL;
    a->nr_old = 0;
    a->alloc_old = 0;
}

void
_slp_arena_clear(slp_arena_ptr a)
{
    slong k;

    for (k = 0; k < a->nr_old; k++)
        flint_free(a->old[k]);

    flint_free(a->old);
    flint_free(a->base);
}

void
_slp_arena_reset(slp_arena_ptr a)
{
    slong k;

    /* merge into one block, large enough for all that was used */
    if (a->nr_old != 0)
    {
        size_t n = a->used_old + a->used;

        for (k = 0; k < a->nr_old; k++)
            flint_free(a->old[k]);
        a->nr_old = 0;
        a->used_old = 0;

        flint_free(a->base);
        a->alloc = FLINT_MAX(n + n / 2, a->alloc);
        a->base = flint_malloc(a->alloc);
    }

    a->used = 0;
}

void *
_slp_arena_alloc(slp_arena_ptr a, size_t n)
{
    void * r;

    n = (n + 15) & ~(size_t) 15;

    if (n > a->alloc - a->used || a->base == NULL)
    {
        if (a->base != NULL)
        {
            if (a->nr_old == a->alloc_old)
            {
                a->alloc_old = FLINT_MAX(2 * a->alloc_old, 4);
                a->old = flint_realloc(a->old, a->alloc_old * sizeof(void *));
            }

            a->old[a->nr_old++] = a->base;
            a->used_old += a->used;
        }

        a->alloc = FLINT_MAX(FLINT_MAX(2 * a->alloc, n), SLP_ARENA_MIN);
        a->base = flint_malloc(a->alloc);
        a->used = 0;
    }

    /* flint_malloc returns memory aligned to 16 */
    r = a->base + a->used;
    a->used += n;
    return r;
}

/* Compiler ******************************************************************/

void
slp_compiler_init(slp_compiler_t c)
{
    _slp_arena_init(&c->arena);
    slp_init(&c->work, NULL);
    slp_init(&c->tmp, NULL);
    slp_init(&c->alt, NULL);
    _slp_mir_init(&c->mir);
    c->code.data = NULL;
    c->code.len = 0;
    c->code.alloc = 0;
    slp_target_host(&c->host);
    c->costs = NULL;
    gr_ctx_init_limb(c->limb);
    gr_ctx_init_uint(c->limb32, 32);
}

void
slp_compiler_clear(slp_compiler_t c)
{
    _slp_arena_clear(&c->arena);
    slp_clear(&c->work);
    slp_clear(&c->tmp);
    slp_clear(&c->alt);
    _slp_mir_clear(&c->mir);
    flint_free(c->code.data);
    flint_free(c->costs);
    gr_ctx_clear(c->limb);
    gr_ctx_clear(c->limb32);
}

#if FLINT_WANT_ASSERT
/* Throws if p, the input (stage NULL) or the output of a pass, is not
 * valid. */
static void
_check(const slp_t p, const char * stage)
{
    slong where;
    int code = slp_verify(&where, p);

    if (code != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "slp_compiler_optimize: %s%s (error %d at %wd)\n",
                (stage == NULL) ? "invalid program" : "invalid output of ",
                (stage == NULL) ? "" : stage, code, where);
}
#else
#define _check(p, stage)
#endif

/* c->work optimised once more */
static void
_optimize_again(slp_compiler_t c, uint32_t fp)
{
    gr_ctx_struct * ctx = c->work.ctx;

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, ctx);
    _slp_simplify(&c->tmp, &c->work, fp, &c->arena);
    _check(&c->tmp, "slp_simplify");

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, ctx);
    _slp_dce(&c->work, &c->tmp, &c->arena);
    _check(&c->work, "slp_dce");
}

void
_slp_compiler_optimize(slp_compiler_t c, const slp_t p, uint32_t fp)
{
    _check(p, NULL);

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, p->ctx);
    _slp_simplify(&c->tmp, p, fp, &c->arena);
    _check(&c->tmp, "slp_simplify");

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, p->ctx);
    _slp_dce(&c->work, &c->tmp, &c->arena);
    _check(&c->work, "slp_dce");

    if (fp != 0)
        _optimize_again(c, fp);
}

void
slp_compiler_optimize(slp_compiler_t c, const slp_t p)
{
    _slp_compiler_optimize(c, p, 0);
}

/* The lanes of a vector register that the target t does each op on. */
static void
_lanes(uint8_t * lanes, const slp_backend_struct * B, const slp_target_struct * t, gr_ctx_t ctx)
{
    int k;

    for (k = 0; k < SLP_OP_COUNT; k++)
        lanes[k] = (uint8_t) B->lanes(t, _slp_ctx_float(ctx), _slp_ctx_limb(ctx), (slp_op_t) k);
}

/* Splits the values of several lanes of c->work, if there are any, into
 * those that registers of the target t hold (see _slp_split). */
static int
_split(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t)
{
    gr_ctx_struct * ctx = c->work.ctx;
    uint8_t lanes[SLP_OP_COUNT];
    slong v;
    int status;

    for (v = 0; v < c->work.nr_vals && c->work.vals[v].lanes == 1; v++) ;
    if (v == c->work.nr_vals)
        return SLP_SUCCESS;

    _lanes(lanes, B, t, ctx);

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, ctx);
    status = _slp_split(&c->tmp, &c->work, lanes, &c->arena);
    if (status != SLP_SUCCESS)
        return status;
    _check(&c->tmp, "_slp_split");
    /* (vectors made of lanes that are only used as those) */
    slp_dce(&c->tmp, &c->tmp);
    FLINT_SWAP(slp_struct, c->work, c->tmp);
    return SLP_SUCCESS;
}

gr_ctx_struct *
_slp_compiler_limb(slp_compiler_t c, const gr_ctx_t ctx)
{
    return (_slp_ctx_nmod(ctx) == 32) ? c->limb32 : c->limb;
}

/* c->work over limbs, if it is over Z/nZ: simplify has folded and merged
 * what it can there, and now does so with the limb arithmetic. */
static int
_lower(slp_compiler_t c)
{
    int status;

    if (!_slp_ctx_nmod(c->work.ctx))
        return SLP_SUCCESS;

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, _slp_compiler_limb(c, c->work.ctx));
    status = _slp_lower_nmod(&c->tmp, &c->work, &c->arena);
    if (status != SLP_SUCCESS)
        return status;
    _check(&c->tmp, "_slp_lower_nmod");
    FLINT_SWAP(slp_struct, c->work, c->tmp);
    _optimize_again(c, 0);
    return SLP_SUCCESS;
}

int
_slp_compiler_widen(slp_compiler_t c, const slp_target_struct * t, uint32_t fp)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    gr_ctx_struct * ctx;
    uint8_t lanes[SLP_OP_COUNT], * guard;
    double cost = 0, cost0 = 0;
    int status, status0;

    status = _lower(c);
    if (status != SLP_SUCCESS)
        return status;
    ctx = c->work.ctx;

    if (B->lanes(t, _slp_ctx_float(ctx), _slp_ctx_limb(ctx), SLP_OP_BROADCAST) == 1)
        return _split(c, B, t);

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, ctx);
    _lanes(lanes, B, t, ctx);
    guard = _slp_arena_alloc(&c->arena, FLINT_MAX(c->work.nr_ins, 1));
    _slp_guards(guard, &c->work, _slp_compiler_machine(c, t), lanes, &c->arena);
    if (_slp_widen(&c->tmp, &c->work, guard, &c->arena) == 0)
        return _split(c, B, t);
    _check(&c->tmp, "_slp_widen");

    /* alt: as it was; work: widened */
    FLINT_SWAP(slp_struct, c->alt, c->work);
    FLINT_SWAP(slp_struct, c->work, c->tmp);
    _optimize_again(c, fp);
    status = _split(c, B, t);
    if (status == SLP_SUCCESS)
    {
        _slp_arena_reset(&c->arena);
        cost = _slp_cost(&c->work, _slp_compiler_machine(c, t), &c->arena);
    }

    FLINT_SWAP(slp_struct, c->alt, c->work);
    status0 = _split(c, B, t);
    if (status0 == SLP_SUCCESS)
    {
        _slp_arena_reset(&c->arena);
        cost0 = _slp_cost(&c->work, _slp_compiler_machine(c, t), &c->arena);
    }

    if (status == SLP_SUCCESS && (status0 != SLP_SUCCESS || cost < cost0))
        FLINT_SWAP(slp_struct, c->alt, c->work);
    else
        status = status0;

    /* (the ring may be gone when alt is used next) */
    _slp_reset(&c->alt, c->limb);
    return status;
}

int
slp_compile(slp_code_t f, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts)
{
    const slp_target_struct * t = (opts != NULL && opts->target != NULL) ? opts->target : &c->host;
    const slp_backend_struct * B = _slp_backend(t->arch);
    size_t boxed;
    slong ix;
    int status;

    if (B == NULL || B->isel == NULL)
        return SLP_ERR_UNSUPPORTED;
    /* (SEAMs are made by unrolling, which the passes before it do not
       expect) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_SEAM)
            return SLP_ERR_UNSUPPORTED;
    _slp_compiler_optimize(c, p, (opts != NULL) ? opts->fp : 0);

    /* limbs, not elements of Z/nZ, and values of the lanes that registers
       have */
    status = _slp_compiler_widen(c, t, (opts != NULL) ? opts->fp : 0);
    if (status != SLP_SUCCESS)
        return status;

    /* (what unroll makes needs no simplifying) */
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, c->work.ctx);
    if (_slp_unroll(&c->tmp, &c->work, B->carries(t), B->wide(t), B->enters(t), &c->arena) != 0)
    {
        _check(&c->tmp, "_slp_unroll");
        FLINT_SWAP(slp_struct, c->work, c->tmp);
    }

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, c->work.ctx);
    if (_slp_columns(&c->tmp, &c->work, B->carries(t), &c->arena) != 0)
    {
        _check(&c->tmp, "_slp_columns");
        FLINT_SWAP(slp_struct, c->work, c->tmp);
    }

    _slp_arena_reset(&c->arena);
    _slp_mir_reset(&c->mir, t->arch);
    c->mir.features = t->features;
    c->mir.model = t->model;
    status = B->isel(&c->mir, &c->work, t, &c->arena);
    if (status == SLP_SUCCESS)
    {
        _slp_mir_dce(&c->mir, &c->arena);
        if (B->fold != NULL)
            B->fold(&c->mir, &c->arena);
        _slp_sched(&c->mir, &c->arena);
        status = _slp_flags(&c->mir, &c->arena);
    }
    if (status == SLP_SUCCESS && B->peep != NULL)
        B->peep(&c->mir, &c->arena);
    if (status == SLP_SUCCESS)
        status = _slp_regalloc(&c->mir, &c->arena);
    if (status != SLP_SUCCESS)
        return status;

    c->code.len = 0;
    B->emit(&c->code, &c->mir, &c->arena);
    boxed = B->boxed(&c->code, &c->work, 0);

    if (t->arch != c->host.arch)
        return SLP_SUCCESS;

    return _slp_code_set(f, c->code.data, c->code.len, (slong) boxed);
}
