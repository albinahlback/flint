/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "nmod.h"
#include "gr.h"
#include "dfloat.h"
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

slp_arena_mark_struct
_slp_arena_mark(slp_arena_ptr a)
{
    slp_arena_mark_struct mark;

    mark.nr_old = a->nr_old;
    mark.used = a->used;
    return mark;
}

void
_slp_arena_release(slp_arena_ptr a, slp_arena_mark_struct mark)
{
    /* (a block added since has nothing from before.  Those filled in between stay until the
       reset, but each block is twice as large as the last, so that all goes in one soon) */
    a->used = (a->nr_old == mark.nr_old) ? mark.used : 0;
}

/* Compiler ******************************************************************/

void
slp_compiler_init(slp_compiler_t c)
{
    _slp_arena_init(&c->arena);
    slp_init(&c->work, NULL);
    slp_init(&c->tmp, NULL);
    slp_init(&c->alt, NULL);
    slp_init(&c->zn, NULL);
    slp_init(&c->low, NULL);
    slp_init(&c->base, NULL);
    slp_init(&c->best, NULL);
    slp_init(&c->one, NULL);
    _slp_mir_init(&c->mir);
    memset(&c->code, 0, sizeof(slp_buf_struct));
    memset(&c->fcode, 0, sizeof(slp_buf_struct));
    memset(&c->bcode, 0, sizeof(slp_buf_struct));
    _slp_arena_init(&c->farena);
    c->nr_func = 0;
    c->redc = 0;
    slp_target_host(&c->host);
    c->costs = NULL;
    c->caches = 0;
    gr_ctx_init_limb(c->limb);
    gr_ctx_init_uint(c->limb32, 32);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(c->dbl, 1, 0));
}

void
slp_compiler_clear(slp_compiler_t c)
{
    _slp_arena_clear(&c->arena);
    slp_clear(&c->work);
    slp_clear(&c->tmp);
    slp_clear(&c->alt);
    slp_clear(&c->zn);
    slp_clear(&c->low);
    slp_clear(&c->base);
    slp_clear(&c->best);
    slp_clear(&c->one);
    _slp_mir_clear(&c->mir);
    flint_free(c->code.data);
    flint_free(c->fcode.data);
    flint_free(c->bcode.data);
    _slp_arena_clear(&c->farena);
    flint_free(c->costs);
    gr_ctx_clear(c->limb);
    gr_ctx_clear(c->limb32);
    gr_ctx_clear(c->dbl);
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

/* Whether p has values of several lanes. */
static int
_has_lanes(const slp_t p)
{
    slong v;

    for (v = 0; v < p->nr_vals && p->vals[v].lanes == 1; v++) ;
    return v < p->nr_vals;
}

/* Whether p has a loop that _slp_widen might widen. */
static int
_has_independent(const slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (p->ins[ix].flags & SLP_INS_INDEPENDENT))
            return 1;
    return 0;
}

/* Whether p has a loop for _slp_widen with a bit for each iteration, as the rests
 * under masks that _slp_cut makes. */
static int
_has_rest(const slp_t p)
{
    slong ix;
    int in = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN)
            in = (p->ins[ix].flags & SLP_INS_INDEPENDENT) != 0;
        if (in && p->ins[ix].op == SLP_OP_BITS && p->vals[p->ins[ix].out0].lanes == 1)
            return 1;
    }
    return 0;
}

/* Whether p has ops that _slp_split takes away on scalars too. */
static int
_has_split_ops(const slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        switch (p->ins[ix].op)
        {
            case SLP_OP_LOAD_IF: case SLP_OP_STORE_IF: case SLP_OP_BITS:
            case SLP_OP_MADD52LO: case SLP_OP_MADD52HI:
                return 1;
            default:
                break;
        }
    return 0;
}

/* Splits the values of several lanes of c->work, if there are any, into
 * those that registers of the target t hold (see _slp_split). */
static int
_split(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t)
{
    gr_ctx_struct * ctx = c->work.ctx;
    uint8_t lanes[SLP_OP_COUNT];
    int status;

    if (!_has_lanes(&c->work) && !_has_split_ops(&c->work))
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
_slp_compiler_limb(slp_compiler_t c, const slp_t p)
{
    slong k;

    if (NMOD_CTX(p->ctx).n > UINT32_MAX)
        return c->limb;
    for (k = 0; k < p->nr_arrs; k++)
        if (p->arrs[k].type == SLP_MAIN && _slp_elem_size(p, k) > 4)
            return c->limb;
    return c->limb32;
}

/* q set to p, over Z/nZ, on the limbs of a ring held by c; how: SLP_LOWER_IFMA or 0. */
static int
_lower(slp_ptr q, slp_compiler_t c, slp_srcptr p, const slp_machine_struct * mach, gr_ctx_struct * limb, int how)
{
    int status;

    _slp_arena_reset(&c->arena);
    _slp_reset(q, limb);
    status = _slp_lower_nmod(q, p, how | (mach->signs ? SLP_LOWER_SIGNS : 0)
            | (mach->half.nr != 0 ? SLP_LOWER_HALVES : 0), &c->arena);
    if (status == SLP_SUCCESS)
        _check(q, "_slp_lower_nmod");
    return status;
}

/* Whether p has products of vectors, which products of 52 bits or doubles may do. */
static int
_has_products(const slp_t p)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
        switch (p->ins[ix].op)
        {
            case SLP_OP_MUL: case SLP_OP_SQR: case SLP_OP_FMA:
            case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP:
                if (p->vals[p->ins[ix].out0].type == SLP_MAIN && p->vals[p->ins[ix].out0].lanes > 1)
                    return 1;
                break;
            default:
                break;
        }
    return 0;
}

int
_slp_ifma_best(const slp_t p, int w)
{
    slong ix;
    int k, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN: case SLP_OP_DO_BEGIN:
                depth++;
                break;
            case SLP_OP_LOOP_END: case SLP_OP_DO_END:
                depth--;
                break;
            case SLP_OP_INSERT:
                return 0;
            case SLP_OP_EXTRACT:
                /* (the lanes of a sum are added up after its loop) */
                if (depth > 0)
                    return 0;
                break;
            case SLP_OP_MUL: case SLP_OP_SQR: case SLP_OP_FMA:
            case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP:
                if (depth == 0 && p->vals[ins->out0].type == SLP_MAIN && p->vals[ins->out0].lanes > 1)
                    return 0;
                break;
            default:
                break;
        }
        for (k = 0; k < ins->nr_out; k++)
        {
            slp_val_info_srcptr v = p->vals + ins->out0 + k;

            if (v->type == SLP_MAIN && v->lanes > 1 && v->lanes % w != 0)
                return 0;
        }
    }
    return 1;
}

/* c->work, if over Z/nZ, on those limbs and optimised, and then split (see _split).
 * Where the target has products of 52 bits that do for n, or n is so small that doubles
 * do, it is lowered with these too, and is what is estimated to take the least time, but
 * for where the first are taken at once (see _slp_ifma_best). */
static int
_lower_split(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, gr_ctx_struct * limb)
{
    const slp_machine_struct * mach = _slp_compiler_machine(c, t);
    enum { LIMBS, IFMA, DOUBLES, NR_WAYS };
    double x, best = 0;
    int way[NR_WAYS] = { 1, 0, 0 }, k, nr, any = 0, status = SLP_SUCCESS;

    if (!_slp_ctx_nmod(c->work.ctx))
        return _split(c, B, t);

    if (_slp_ctx_limb(limb) == 64 && _has_products(&c->work))
    {
        ulong n = NMOD_CTX(c->work.ctx).n;
        int w = B->lanes(t, 0, 64, SLP_OP_MADD52LO);

        way[IFMA] = (_slp_lower_has_ifma(n) && w > 1);
        way[LIMBS] = !(way[IFMA] && _slp_ifma_best(&c->work, w));
        way[DOUBLES] = (way[LIMBS] && _slp_lower_has_doubles(n) && B->lanes(t, 64, 0, SLP_OP_FROM_WORD) > 1);
    }
    nr = way[LIMBS] + way[IFMA] + way[DOUBLES];
    FLINT_SWAP(slp_struct, c->zn, c->work);
    for (k = 0; k < NR_WAYS && status == SLP_SUCCESS; k++)
    {
        if (!way[k])
            continue;
        status = _lower(&c->work, c, &c->zn, mach, (k == DOUBLES) ? c->dbl : limb, (k == IFMA) ? SLP_LOWER_IFMA : 0);
        if (status == SLP_SUCCESS)
        {
            _optimize_again(c, 0);
            status = _split(c, B, t);
        }
        if (status == SLP_SUCCESS && nr > 1)
        {
            _slp_arena_reset(&c->arena);
            x = _slp_cost(&c->work, mach, &c->arena);
            if (!any || x < best)
            {
                any = 1;
                FLINT_SWAP(slp_struct, c->low, c->work);
                best = x;
            }
        }
    }
    if (status == SLP_SUCCESS && nr > 1)
        FLINT_SWAP(slp_struct, c->low, c->work);
    /* (the ring may be gone when this is used next) */
    _slp_reset(&c->zn, c->limb);
    return status;
}

/* c->work set to c->zn, over Z/nZ with n of several limbs, on limbs and optimised, and then split;
 * flags as _slp_lower_mpn_mod has them. */
static int
_lower_zn(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, int flags)
{
    int status;

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, c->limb);
    status = _slp_lower_mpn_mod(&c->work, &c->zn, flags, &c->arena);
    if (status == SLP_SUCCESS)
    {
        _check(&c->work, "_slp_lower_mpn_mod");
        _optimize_again(c, 0);
        status = _split(c, B, t);
    }
    return status;
}

/* What the products of p, which runs times times, may gain by Montgomery's form, less what its loads and stores take
 * for it (see _may_redc).  If runs is not NULL, adds to it how often each function is called. */
static double
_gain(double * runs, slp_srcptr p, double times, slp_arena_ptr a)
{
    double gain = 0;
    double * stack = _slp_arena_alloc(a, (p->nr_ins + 1) * sizeof(double));
    slong depth = 0, ix;

    stack[0] = times;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
        double x = 0;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
                x = FLINT_MAX(_slp_loop_trips(p, ix), 0);
                stack[depth + 1] = stack[depth] * x;
                depth++;
                break;
            case SLP_OP_LOOP_END: case SLP_OP_DO_END:
                depth--;
                break;
            case SLP_OP_CALL:
                if (runs != NULL)
                    runs[s[ins->nr_in]] += stack[depth];
                break;
            case SLP_OP_STORE: case SLP_OP_STORE_IF:
                gain -= (p->vals[s[0]].type == SLP_MAIN) * stack[depth];
                break;
            case SLP_OP_LOAD: case SLP_OP_LOAD_IF:
                gain -= 2 * (p->vals[ins->out0].type == SLP_MAIN) * stack[depth];
                break;
            case SLP_OP_MUL: case SLP_OP_SQR: case SLP_OP_FMA:
                gain += 2 * (p->vals[ins->out0].type == SLP_MAIN) * stack[depth];
                break;
            default:
                break;
        }
    }
    return gain;
}

/* Sets runs to how often each function of p runs, and last p, once. */
static void
_runs_of(double * runs, slp_srcptr p, slp_arena_ptr a)
{
    slong nr = (p->funcs == NULL) ? 0 : p->funcs->nr, f;

    for (f = 0; f < nr; f++)
        runs[f] = 0;
    runs[nr] = 1;
    /* (a function calls only those before it) */
    for (f = nr; f >= 0; f--)
        if (runs[f] != 0)
            _gain(runs, (f < nr) ? p->funcs->body[f] : p, runs[f], a);
}

/* Whether Montgomery's form may make p faster: what is loaded costs a product and a reduction, and
 * what is stored a reduction, while a product is not made faster by more than it takes. */
static int
_may_redc(slp_compiler_t c, const slp_t p)
{
    slong nr = (p->funcs == NULL) ? 0 : p->funcs->nr, f, k;
    double gain = 0;
    double * runs;

    _slp_arena_reset(&c->arena);
    runs = _slp_arena_alloc(&c->arena, (nr + 1) * sizeof(double));
    _runs_of(runs, p, &c->arena);
    for (k = 0; k < p->nr_args; k++)
        gain -= (!p->args[k].is_array && p->vals[p->args[k].idx].type == SLP_MAIN) ? 2 : 0;
    for (f = 0; f <= nr; f++)
        if (runs[f] != 0)
            gain += _gain(NULL, (f < nr) ? p->funcs->body[f] : p, runs[f], &c->arena);
    return gain > 0;
}

/* The estimated time of p with its functions, each as often as it runs. */
double
_slp_cost_all(slp_compiler_t c, const slp_t p, const slp_machine_struct * mach)
{
    slong nr = (p->funcs == NULL) ? 0 : p->funcs->nr, f;
    double x;
    double * runs;

    _slp_arena_reset(&c->arena);
    runs = _slp_arena_alloc(&c->arena, (nr + 1) * sizeof(double));
    _runs_of(runs, p, &c->arena);
    x = _slp_cost(p, mach, &c->arena);
    for (f = 0; f < nr; f++)
        if (runs[f] != 0)
            x += runs[f] * _slp_cost(p->funcs->body[f], mach, &c->arena);
    return x;
}

/* Montgomery's form is taken if this times the time estimated for it is less, with n of k limbs.  Each row of its
 * reductions depends on the one before, and has two chains of carries: where there is one carry flag, these run one after
 * the other, which takes more than estimated, and the more the longer they are.  Of 220 programs with n of 2 to 8
 * limbs, the choice made with this takes less than 1 % longer than the best on average, on the M4 and on Golden Cove,
 * and never to take that form 4 and 9 %.  (x86-64 without ADX and n of more limbs were not measured.) */
double
_slp_redc_margin(const slp_target_struct * t, slong k)
{
    return (t->arch == SLP_ARCH_X86_64 && (t->features & SLP_X86_ADX)) ? 1 : 1 + 0.025 * FLINT_MIN(k, 8);
}

/* c->work, over Z/nZ with n of several limbs, on limbs and optimised, and then split; with functions
 * for reductions if calls.  Residues are in Montgomery's form if any array is, or if that is estimated to take less
 * time. */
static int
_lower_words(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, int calls)
{
    int flags = calls ? SLP_MPN_CALLS : 0, status;

    c->redc = 0;
    FLINT_SWAP(slp_struct, c->zn, c->work);
    if (_slp_has_form(&c->zn))
    {
        c->redc = 1;
        status = _lower_zn(c, B, t, flags | SLP_MPN_REDC);
    }
    else if (_may_redc(c, &c->zn) && _lower_zn(c, B, t, flags | SLP_MPN_REDC) == SLP_SUCCESS)
    {
        const slp_machine_struct * mach = _slp_compiler_machine(c, t);
        double x;

        x = _slp_cost_all(c, &c->work, mach);
        FLINT_SWAP(slp_struct, c->low, c->work);
        status = _lower_zn(c, B, t, flags);
        if (status == SLP_SUCCESS && _slp_redc_margin(t, _slp_ctx_mpn_mod(c->zn.ctx)) * x < _slp_cost_all(c, &c->work, mach))
        {
            c->redc = 1;
            FLINT_SWAP(slp_struct, c->low, c->work);
        }
    }
    else
        status = _lower_zn(c, B, t, flags);
    /* (the ring may be gone when this is used next) */
    _slp_reset(&c->zn, c->limb);
    return status;
}

/* The guards of p (see _slp_guards), in scratch memory, or NULL if p can not
 * be lowered.  Over Z/nZ they are those of p on limbs, in c->alt, which has the
 * same ifs in the same order. */
static uint8_t *
_guards(slp_compiler_t c, slp_srcptr p, const slp_machine_struct * mach, const uint8_t * lanes, gr_ctx_struct * limb)
{
    uint8_t * guard, * g;
    slong ix, jx = 0;

    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_IF; ix++) ;
    if (ix == p->nr_ins || !_slp_ctx_nmod(p->ctx))
    {
        _slp_arena_reset(&c->arena);
        guard = _slp_arena_alloc(&c->arena, FLINT_MAX(p->nr_ins, 1));
        _slp_guards(guard, p, mach, lanes, &c->arena);
        return guard;
    }

    if (_lower(&c->alt, c, p, mach, limb, 0) != SLP_SUCCESS)
        return NULL;
    _slp_arena_reset(&c->arena);
    guard = _slp_arena_alloc(&c->arena, p->nr_ins);
    g = _slp_arena_alloc(&c->arena, c->alt.nr_ins);
    _slp_guards(g, &c->alt, mach, lanes, &c->arena);

    memset(guard, 0, p->nr_ins);
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_IF || p->ins[ix].op == SLP_OP_ELSE)
        {
            while (c->alt.ins[jx].op != SLP_OP_IF && c->alt.ins[jx].op != SLP_OP_ELSE)
                jx++;
            FLINT_ASSERT(c->alt.ins[jx].op == p->ins[ix].op);
            guard[ix] = g[jx++];
        }
    return guard;
}

/* A larger W is taken if this times the time estimated is less, so also if it
 * seems a little slower: it is faster if there are more iterations than thought,
 * and hardly slower if there are fewer, as the rest is in vectors too.  But where no
 * loop is expected to run W times it must be estimated to be faster: all W are then
 * estimated to take the same, and the smallest is fastest.  And so must it to be taken in
 * place of one register where it is not known how often the loop runs: what it takes to
 * enter another loop is lost up to some thousand iterations if it is not. */
#define MORE 0.95

/* Whether an independent loop of p may well run w times. */
static int
_runs(const slp_t p, int w)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_val_info_srcptr v;
        double n;

        if (ins->op != SLP_OP_LOOP_BEGIN || !(ins->flags & SLP_INS_INDEPENDENT))
            continue;
        v = p->vals + ((slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0])[0];
        n = (v->kind == SLP_VAL_CONST) ? (double) p->cst64[v->aux] : _slp_loop_expected(ins);
        if (n >= w || (n == 0 && v->kind != SLP_VAL_CONST))
            return 1;
    }
    return 0;
}

/* But vectors are only taken if this times their time is less than that of
 * scalars: where these are close, the vectors were mostly slower.  Here the call
 * counts too: a loop of a few iterations takes a cycle for each on top of it, while
 * the vectors are done meanwhile.  (Between vectors it would make all the same that
 * are done by then, and so take the largest W.) */
#define VECTORS 1.05

/* Whether ins begins a loop that may be cut and of which it is not known how often
 * it runs. */
static int
_unknown(const slp_t p, slp_ins_srcptr ins)
{
    return ins->op == SLP_OP_LOOP_BEGIN && ins->flags == SLP_INS_INDEPENDENT
        && p->vals[((slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0])[0]].kind != SLP_VAL_CONST;
}

/* Says that the loops of p for which that is so are expected to run n times, and
 * marks these in set, or, with n = 0, that it is not known for those marked. */
static void
_expect(slp_t p, uint8_t * set, double n)
{
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_ptr ins = p->ins + ix;

        if (n != 0)
            set[ix] = _unknown(p, ins);
        if (set[ix])
        {
            slp_loop l = { ins->out0, ins->nr_in - 1 };

            ins->flags = SLP_INS_INDEPENDENT;
            if (n != 0)
                slp_loop_expect(p, l, n);
        }
    }
}

/* The estimated time of p, of a call of it if call is set, with those loops run n
 * times, or if n = 0 as often as is assumed. */
static double
_cost_at(slp_compiler_t c, slp_ptr p, const slp_machine_struct * mach, double n, int call)
{
    uint8_t * set = NULL;
    double x;

    if (n != 0)
    {
        set = flint_malloc(FLINT_MAX(p->nr_ins, 1));
        _expect(p, set, n);
    }
    _slp_arena_reset(&c->arena);
    x = call ? _slp_call_cost(p, mach, &c->arena) : _slp_cost(p, mach, &c->arena);
    if (n != 0)
    {
        _expect(p, set, 0);
        flint_free(set);
    }
    return x;
}

/* Sets c->work to c->base with its loops widened, after those of n iterations
 * are cut into pieces of w, then v, if w is not 0, on limbs of the ring limb if it is
 * over Z/nZ, and cost to its estimated time.  rest is how to do the rests, if there
 * are masks for that (SLP_REST_...), and few as _slp_cut has it.  Returns 0 if there
 * is nothing to be widened, or cut, or it can not be done. */
static int
_widened(double * cost, slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t,
        gr_ctx_struct * limb, int w, int v, int rest, int few, uint32_t fp)
{
    gr_ctx_struct * ctx = c->base.ctx;
    const slp_machine_struct * mach = _slp_compiler_machine(c, t);
    slp_ptr p = &c->base;
    uint8_t lanes[SLP_OP_COUNT], * guard;
    int masks;

    _lanes(lanes, B, t, limb);
    masks = (lanes[SLP_OP_LOAD_IF] > 1);
    /* (cut again without a rest under masks, if _slp_widen did not take that) */
    for (rest = masks ? rest : SLP_REST_SINGLE; ; rest = SLP_REST_SINGLE)
    {
        _slp_arena_reset(&c->arena);
        if (w != 0)
        {
            _slp_reset(&c->work, ctx);
            if (_slp_cut(&c->work, &c->base, w, (w > v) ? v : 0, rest, few, &c->arena) == 0)
                return 0;
            _check(&c->work, "_slp_cut");
            p = &c->work;
        }

        guard = _guards(c, p, mach, lanes, limb);
        if (guard == NULL)
            return 0;
        _slp_reset(&c->tmp, ctx);
        if (_slp_widen(&c->tmp, p, guard, lanes[SLP_OP_BROADCAST], masks, &c->arena) == 0)
            return 0;
        _check(&c->tmp, "_slp_widen");
        if (w == 0 || !rest || !_has_rest(&c->tmp))
            break;
    }

    FLINT_SWAP(slp_struct, c->work, c->tmp);
    _optimize_again(c, fp);
    if (_lower_split(c, B, t, limb) != SLP_SUCCESS)
        return 0;
    *cost = _cost_at(c, &c->work, mach, (few != 0) ? SLP_TRIPS_FAR : 0, 0);
    return 1;
}

/* From how many iterations on, less than SLP_TRIPS_FAR, vectors are estimated to be
 * worth it for the loops of c->base of which it is not known how often they run, or
 * that if they are not.  far is the estimated time of a call with these run
 * SLP_TRIPS_FAR times, in pieces of the v lanes of a register.  The time is taken to be
 * that of v iterations up to v, and to grow linearly from there on.  That of scalars is
 * estimated for FEWEST iterations or more, and grows linearly up to there: a loop said to
 * run a few times is not unrolled, but this one is, as that is not known. */
#define FEWEST 9

/* This times the time of vectors must be less than that of scalars there.  (Of 1.05 to
 * 1.25, it lost least where the wrong of the two was taken, for sums over Z/nZ of 4 to 256
 * iterations on Zen 4 and the Xeon.) */
#define VECTORS_LEAST 1.15

static int
_least(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, gr_ctx_struct * limb,
        int v, double far, uint32_t fp)
{
    const slp_machine_struct * mach = _slp_compiler_machine(c, t);
    uint8_t * set = flint_malloc(c->base.nr_ins);
    int ok, lo = 0, hi = SLP_TRIPS_FAR;
    double x, near, one[2];

    _expect(&c->base, set, v);
    ok = _widened(&x, c, B, t, limb, v, v, SLP_REST_MASKED, 0, fp);
    _expect(&c->base, set, 0);
    flint_free(set);
    if (!ok)
        return 1;
    near = _cost_at(c, &c->work, mach, 0, 1);
    one[0] = _cost_at(c, &c->one, mach, FEWEST, 1);
    one[1] = _cost_at(c, &c->one, mach, 2 * FEWEST, 1);

    /* (vectors win for hi, or it is the most, and not for lo) */
    while (hi - lo > 1)
    {
        int n = (lo + hi) / 2;

        x = near + FLINT_MAX(n - v, 0) * (far - near) / (SLP_TRIPS_FAR - v);
        if (VECTORS_LEAST * x < (n >= FEWEST ? _cost_at(c, &c->one, mach, n, 1)
                    : one[0] - (FEWEST - n) * (one[1] - one[0]) / FEWEST))
            hi = n;
        else
            lo = n;
    }
    return hi;
}

/* How to do the rests of the loops of c->base, by pieces of the v lanes of a
 * register: under masks, but only after whole pieces if v - 1 iterations in all are
 * estimated to take DEAR times that of scalars (c->one) or more, as where the lanes of
 * a sum are dear to add up.  (What loops of a few iterations take is estimated too low,
 * as the misprediction of their ends is not seen.  Sums of floats are estimated at up to
 * 1.1 times that of scalars, and those over Z/nZ from 1.07 times on, where scalars took a
 * tenth to four fifths of the time less on Zen 4 and the Xeon.)  Where it is not known how
 * often they run, _least says when. */
#define DEAR 1.15

static int
_rests(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, gr_ctx_struct * limb,
        int v, uint32_t fp)
{
    slp_ptr p = &c->base;
    uint8_t lanes[SLP_OP_COUNT], * flags;
    double x[2];
    slong ix;
    int sums = 0, res = SLP_REST_MASKED, k, ok = 0;

    _lanes(lanes, B, t, limb);
    if (lanes[SLP_OP_LOAD_IF] <= 1)
        return SLP_REST_SINGLE;
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (p->ins[ix].flags & SLP_INS_INDEPENDENT)
                && !_unknown(p, p->ins + ix))
            sums |= (p->ins[ix].nr_in > 1);
    if (!sums)
        return res;

    /* (with what is expected of the loops set to that) */
    flags = flint_malloc(p->nr_ins);
    for (k = 0; k < 2; k++)
    {
        slp_ptr q = (k == 0) ? p : &c->one;

        if (k != 0)
            flags = flint_realloc(flags, q->nr_ins);
        for (ix = 0; ix < q->nr_ins; ix++)
        {
            flags[ix] = q->ins[ix].flags;
            if (q->ins[ix].op == SLP_OP_LOOP_BEGIN && (q->ins[ix].flags & SLP_INS_INDEPENDENT))
            {
                slp_loop l = { q->ins[ix].out0, q->ins[ix].nr_in - 1 };

                slp_loop_expect(q, l, v - 1);
            }
        }
        if (k == 0)
            ok = _widened(x, c, B, t, limb, v, v, SLP_REST_MASKED, 0, fp);
        else
            x[1] = _cost_at(c, q, _slp_compiler_machine(c, t), 0, 0);
        for (ix = 0; ix < q->nr_ins; ix++)
            q->ins[ix].flags = flags[ix];
    }
    flint_free(flags);
    if (ok && x[0] > DEAR * x[1])
        res = SLP_REST_AFTER;
    return res;
}

int
_slp_compiler_turns(slp_compiler_t c, const slp_t p0, int w, uint32_t fp)
{
    gr_ctx_struct * ctx = p0->ctx;
    slp_ptr p = &c->work;
    uint8_t lanes[SLP_OP_COUNT], * guard;
    slong ix;

    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, ctx);
    if (_slp_cut(&c->work, p0, w, 0, SLP_REST_SCALARS, 0, &c->arena) != 0)
        _check(&c->work, "_slp_cut");
    else
    {
        _slp_reset(&c->work, ctx);
        _slp_dce(&c->work, p0, &c->arena);
    }

    /* (_slp_widen would take all the iterations of these at once) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN)
        {
            slp_val_info_srcptr n = p->vals + ((slp_ins_nr_slots(p->ins + ix) <= 4) ? p->ins[ix].in
                    : p->ext + p->ins[ix].in[0])[0];

            if (n->kind == SLP_VAL_CONST && (int64_t) p->cst64[n->aux] > w)
                p->ins[ix].flags &= ~SLP_INS_INDEPENDENT;
        }

    _slp_arena_reset(&c->arena);
    guard = _slp_arena_alloc(&c->arena, FLINT_MAX(p->nr_ins, 1));
    memset(guard, 0, p->nr_ins);
    _slp_reset(&c->tmp, ctx);
    if (_slp_widen(&c->tmp, p, guard, 1, 0, &c->arena) == 0)
        return 0;
    _check(&c->tmp, "_slp_widen");
    FLINT_SWAP(slp_struct, c->work, c->tmp);
    _optimize_again(c, fp);

    /* (each lane a scalar) */
    memset(lanes, 1, sizeof(lanes));
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, ctx);
    if (_slp_split(&c->tmp, &c->work, lanes, &c->arena) != SLP_SUCCESS)
        return 0;
    _check(&c->tmp, "_slp_split");
    slp_dce(&c->tmp, &c->tmp);
    FLINT_SWAP(slp_struct, c->work, c->tmp);
    return 1;
}

/* Iterations are only done in turns if the first of these times the time estimated is less, and 4 and not 2 if the
 * second is.  (The first is so large for loops of one product, whose iterations overlap anyway: the estimate has them
 * gain up to a tenth by turns on Golden Cove, and a fifth on the M4, and they lose some 5 %.) */
#define TURNS(t) ((t)->arch == SLP_ARCH_ARM64 ? 1.18 : 1.1)
#define MORE_TURNS 1.05

/* The time estimated for p, on limbs, for t, for comparing ways to do iterations in turns.  This is of chains of
 * products of words and carries, for which three things matter that do not elsewhere:
 *
 *  - of instructions that wait for others, there are about 100 at a time, as the schedulers for words
 *    have room for, and not as many as may be in flight;
 *  - a chain that takes about as long as the units need for all there is waits for these too (see queue in
 *    slp_machine_struct): one of products mod n of 3 or 4 limbs takes 1.3 times as long as either on Golden Cove;
 *  - where the code of a loop is not in the first cache, each instruction takes some time to come: 12 bytes of them
 *    a cycle on Golden Cove, and 8.5 on the M4.
 *
 * Of 208 loops over Z/nZ with n of 2 to 6 limbs, of 5 and 64 iterations (chains of 1 to 128 products, squares and
 * additions, and products in extensions of degree 2 to 12), what is chosen with this takes 4 % longer on average
 * than the best of W = 1, 2 and 4 on Golden Cove, and W = 1 23 %; and of 115 on the M4, 0.3 % and 57 %.  (The
 * numbers were chosen for these.  Zen 4 was not measured.) */
static double
_turns_cost(slp_compiler_t c, slp_ptr p, const slp_target_struct * t)
{
    slp_machine_struct m = *_slp_compiler_machine(c, t);
    double fetch = 0.64, x, y = 0;
    slong size = 4200, ix, begin = 0, depth = 0;

    m.words = 100;
    m.queue = 2.6;
    if (t->arch == SLP_ARCH_ARM64)
    {
        size = 40000;
        fetch = 0.57;
        m.queue = 6;
    }

    x = _cost_at(c, p, &m, 0, 1);
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        unsigned op = p->ins[ix].op;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN)
        {
            if (depth++ == 0)
                begin = ix;
        }
        else if ((op == SLP_OP_LOOP_END || op == SLP_OP_DO_END) && --depth == 0 && ix - begin > size)
            y += FLINT_MAX(_slp_loop_trips(p, begin), 0) * fetch * (ix - begin);
    }
    return FLINT_MAX(x, y);
}

/* c->work, over Z/nZ with n of several limbs, on limbs, with the iterations of its independent loops done
 * W = 2 or 4 in turns, if that is estimated to take less time: a product waits for the one before it in
 * its iteration, and most of what the machine could do meanwhile is left undone. */
static int
_in_turns(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, uint32_t fp)
{
    gr_ctx_struct * ctx = c->work.ctx;
    double one, best, x;
    int status, w, redc;

    FLINT_SWAP(slp_struct, c->base, c->work);
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, ctx);
    _slp_dce(&c->work, &c->base, &c->arena);
    status = _lower_words(c, B, t, 0);
    if (status == SLP_SUCCESS)
    {
        one = best = _turns_cost(c, &c->work, t);
        redc = c->redc;
        FLINT_SWAP(slp_struct, c->best, c->work);
        for (w = 2; w <= 4; w *= 2)
        {
            if (!_slp_compiler_turns(c, &c->base, w, fp) || _lower_words(c, B, t, 0) != SLP_SUCCESS)
                break;
            x = _turns_cost(c, &c->work, t);
            if ((w == 2 ? TURNS(t) : MORE_TURNS) * x >= best)
                break;
            best = x;
            redc = c->redc;
            FLINT_SWAP(slp_struct, c->best, c->work);
        }
        FLINT_SWAP(slp_struct, c->best, c->work);
        c->redc = redc;
        c->turns = (one > 0) ? best / one : 1;
    }

    /* (the ring may be gone when these are used next) */
    _slp_reset(&c->base, c->limb);
    _slp_reset(&c->best, c->limb);
    _slp_reset(&c->tmp, c->limb);
    return status;
}

int
_slp_compiler_widen(slp_compiler_t c, const slp_target_struct * t, uint32_t fp)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    gr_ctx_struct * ctx = c->work.ctx, * wide = ctx, * scalar = ctx;
    const slp_machine_struct * mach = _slp_compiler_machine(c, t);
    double cost = 0, x;
    int status, any = 0, v, w, rest, few = 0, at_v = 0, far;
    slong ix;

    c->turns = 1;
    if (_slp_ctx_mpn_mod(ctx))
        return _has_independent(&c->work) ? _in_turns(c, B, t, fp) : _lower_words(c, B, t, 0);

    /* Z/nZ is lowered after widening, as what it is lowered to for sums is no
       longer seen to be one.  Elements of 32 bits or fewer are computed with in
       limbs of 32 in vectors, but as scalars in limbs of 64 bits, which hold a
       product */
    if (_slp_ctx_nmod(ctx))
    {
        wide = _slp_compiler_limb(c, &c->work);
        scalar = _has_lanes(&c->work) ? wide : c->limb;
    }

    v = B->lanes(t, _slp_ctx_float(wide), _slp_ctx_limb(wide), SLP_OP_BROADCAST);
    if (v == 1 || !_has_independent(&c->work))
        return _lower_split(c, B, t, scalar);

    /* as it is, */
    FLINT_SWAP(slp_struct, c->base, c->work);
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, ctx);
    _slp_dce(&c->work, &c->base, &c->arena);
    status = _lower_split(c, B, t, scalar);
    if (status == SLP_SUCCESS)
    {
        FLINT_SWAP(slp_struct, c->one, c->work);
        for (ix = 0; ix < c->base.nr_ins; ix++)
            few |= _unknown(&c->base, c->base.ins + ix);
        far = few ? SLP_TRIPS_FAR : 0;

        /* the loops of a constant count that can be widened as they are, then those
           of n iterations too, by one to four registers of lanes (eight were as
           often worse than better, sums too) */
        rest = _rests(c, B, t, wide, v, fp);
        for (w = 0; w <= 4 * v; w = (w == 0) ? v : 2 * w)
        {
            if (!_widened(&x, c, B, t, wide, w, v, rest, few, fp))
                continue;
            /* (at_v: the best so far is of one register) */
            if (!any || ((_runs(&c->base, w) && !(few != 0 && at_v)) ? MORE : 1) * x < cost)
            {
                FLINT_SWAP(slp_struct, c->best, c->work);
                cost = x;
                any = 1;
                at_v = (w == v);
            }
            /* (now it is known what it takes to run often) */
            if (w == v && few != 0)
                few = _least(c, B, t, wide, v, _cost_at(c, at_v ? &c->best : &c->work, mach, far, 1), fp);
        }
        if (at_v && few > (rest == SLP_REST_SINGLE ? v : 1) && _widened(&x, c, B, t, wide, v, v, rest, few, fp))
            FLINT_SWAP(slp_struct, c->best, c->work);

        if (any)
            any = (few < SLP_TRIPS_FAR && VECTORS * _cost_at(c, &c->best, mach, far, 1)
                    < _cost_at(c, &c->one, mach, far, 1));
        if (any)
            FLINT_SWAP(slp_struct, c->work, c->best);
        else
            FLINT_SWAP(slp_struct, c->work, c->one);
    }

    /* (the ring may be gone when these are used next) */
    _slp_reset(&c->alt, c->limb);
    _slp_reset(&c->base, c->limb);
    _slp_reset(&c->best, c->limb);
    _slp_reset(&c->one, c->limb);
    return status;
}

/* Unrolls the loops of *p, and rewrites its networks of carries, for t, by which it may become
 * another program: r and s are for those (over any ring, and empty if what they were is
 * not needed; if *p is the body of a function, so is what it becomes). */
static void
_shape(slp_srcptr * p, slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t,
        slp_ptr r, slp_ptr s)
{
    int body = ((*p)->func != SLP_NONE), k;

    for (k = 0; k < 2; k++)
    {
        slp_ptr q = (k == 0) ? r : s;
        slong nr;

        _slp_arena_reset(&c->arena);
        _slp_reset(q, (*p)->ctx);
        if (body)
            q = slp_func_body(q, slp_func_new(q));
        if (k == 0)
            nr = _slp_unroll(q, *p, B->carries(t), B->wide(t), B->enters(t),
                    (_slp_tune(t->model) & SLP_TUNE_TURNS) != 0, &c->arena);
        else
            nr = _slp_columns(q, *p, B->carries(t), &c->arena);
        if (nr != 0)
        {
            _check((k == 0) ? r : s, (k == 0) ? "_slp_unroll" : "_slp_columns");
            *p = q;
        }
    }
}

/* Appends to b the machine code of p for t.  If p calls functions, or is one, I is the
 * interfaces of the functions, and self its own or NULL. */
static int
_machine_code(slp_buf_ptr b, slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t,
        slp_srcptr p, const slp_iface_struct * I, slp_iface_struct * self)
{
    slp_mir_ptr m = &c->mir;
    int status;

    _slp_arena_reset(&c->arena);
    _slp_mir_reset(m, t->arch);
    m->features = t->features;
    m->model = t->model;
    m->iface = I;
    m->self = self;
    status = B->isel(m, p, t, &c->arena);
    if (status == SLP_SUCCESS)
    {
        _slp_isel_constants(m, &c->arena);
        _slp_mir_dce(m, &c->arena);
        if (B->fold != NULL)
            B->fold(m, &c->arena);
        _slp_sched(m, &c->arena);
        status = _slp_flags(m, &c->arena);
    }
    if (status == SLP_SUCCESS && B->peep != NULL)
        B->peep(m, &c->arena);
    if (status == SLP_SUCCESS)
        status = _slp_regalloc(m, &c->arena);
    if (status == SLP_SUCCESS && I != NULL)
        _slp_share_slots(m, &c->arena);
    if (status == SLP_SUCCESS && self != NULL)
        status = _slp_iface_set(m, &c->arena);
    if (status == SLP_SUCCESS)
        B->emit(b, m, &c->arena);
    return status;
}

/* Whether the calls in p, optimised, can stay. */
static int
_may_call(const slp_t p)
{
    slong f;

    if ((!_slp_ctx_limb(p->ctx) && !_slp_ctx_nmod(p->ctx) && !_slp_ctx_mpn_mod(p->ctx)) || !_slp_has_op(p, SLP_OP_CALL)
            || _has_lanes(p) || _has_split_ops(p))
        return 0;
    for (f = 0; f < p->funcs->nr; f++)
        if (_has_lanes(p->funcs->body[f]) || _has_split_ops(p->funcs->body[f]))
            return 0;
    return 1;
}

int
_slp_compiler_lower_calls(slp_compiler_t c, const slp_target_struct * t, const slp_t p, const uint8_t * keep,
        uint32_t fp, int trips)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    slong nr = p->funcs->nr, f;
    uint8_t * stay;
    int status;

    _slp_arena_reset(&c->farena);
    stay = _slp_arena_alloc(&c->farena, nr);
    for (f = 0; f < nr; f++)
        stay[f] = (keep == NULL || keep[f])
            && (!_slp_ctx_mpn_mod(p->ctx) || _slp_lower_mpn_fits(p->funcs->body[f]));
    _slp_reset(&c->alt, p->ctx);
    status = _slp_inline(&c->alt, p, stay, &c->farena);
    if (status == SLP_SUCCESS)
    {
        _check(&c->alt, "_slp_inline");
        _slp_compiler_optimize(c, &c->alt, fp);
        if (!_may_call(&c->work))
            status = SLP_ERR_UNSUPPORTED;
    }
    if (status == SLP_SUCCESS && trips)
    {
        _slp_say_trips(&c->work);
        for (f = 0; f < c->work.funcs->nr; f++)
            _slp_say_trips(c->work.funcs->body[f]);
    }
    if (status == SLP_SUCCESS && _slp_ctx_mpn_mod(p->ctx))
        status = _lower_words(c, B, t, 1);
    else if (status == SLP_SUCCESS && _slp_ctx_nmod(p->ctx))
        status = _lower_split(c, B, t, c->limb);

    /* (the ring may be gone when this is used next) */
    _slp_reset(&c->alt, c->limb);
    return status;
}

/* Sets c->code to the machine code of p for t, with those of its functions that are called
 * after it, and c->work to p as it is compiled.  Only those stay of which keep is not 0, or all if
 * it is NULL.  Returns SLP_ERR_UNSUPPORTED if p must have
 * its functions put in place of the calls.  (Loops are not widened, and those of
 * a program or function that calls others are not unrolled.)  If time is not NULL, sets it to that estimated, or
 * to -1 if it is not known. */
static int
_compile_calls(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, const slp_t p,
        const uint8_t * keep, uint32_t fp, double * time)
{
    slong nr, f, nr_reg;
    const uint8_t * order;
    slp_iface_struct * I;
    slp_trace_struct * T, main;
    int status = _slp_compiler_lower_calls(c, t, p, keep, fp, 0), ok = 1;

    c->nr_func = 0;
    if (status != SLP_SUCCESS)
        return status;

    /* (of those that are kept) */
    nr = c->work.funcs->nr;
    /* (some registers are left, for what is live besides the results) */
    nr_reg = _slp_regs(&order, t->arch, t->features, SLP_RC_GPR) - 4;
    I = _slp_ifaces(&c->work, nr_reg, &c->farena);
    T = _slp_arena_alloc(&c->farena, (nr + 1) * sizeof(slp_trace_struct));
    c->fcode.len = 0;
    for (f = 0; f < nr && status == SLP_SUCCESS; f++)
    {
        slp_srcptr g = c->work.funcs->body[f];

        if (I[f].calls == 0)
            continue;
        if (!_slp_has_op(g, SLP_OP_CALL))
            _shape(&g, c, B, t, &c->tmp, &c->alt);
        I[f].at = c->fcode.len;
        status = _machine_code(&c->fcode, c, B, t, g, I, I + f);
        if (time != NULL && status == SLP_SUCCESS)
            ok = ok && _slp_trace(T + f, &c->mir, g, c->fcode.len - I[f].at, &c->farena);
        c->nr_func++;
    }
    if (status == SLP_SUCCESS)
    {
        c->code.len = 0;
        status = _machine_code(&c->code, c, B, t, &c->work, I, NULL);
    }
    if (time != NULL && status == SLP_SUCCESS)
    {
        ok = ok && _slp_trace(&main, &c->mir, &c->work, c->code.len, &c->farena);
        *time = ok ? _slp_trace_time(&main, T, I, t, &c->farena) : -1;
    }
    if (status == SLP_SUCCESS && c->fcode.len != 0)
    {
        _slp_buf_fit(&c->code, c->fcode.len);
        memcpy(c->code.data + c->code.len, c->fcode.data, c->fcode.len);
        c->code.len += c->fcode.len;
    }
    if (status != SLP_SUCCESS)
        c->nr_func = 0;

    /* (the ring may be gone when this is used next) */
    _slp_reset(&c->alt, c->limb);
    return status;
}

/* The same with the functions of p, if it has any, put in place of their calls. */
static int
_compile_inline(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t, const slp_t p,
        uint32_t fp, double * time)
{
    slp_srcptr q = &c->work;
    int status;

    c->nr_func = 0;
    /* (functions that are not called are left out by this too) */
    if (p->funcs != NULL && p->funcs->nr != 0)
    {
        _slp_reset(&c->alt, p->ctx);
        status = slp_inline(&c->alt, p);
        if (status == SLP_SUCCESS)
            _slp_compiler_optimize(c, &c->alt, fp);
        /* (the ring may be gone when this is used next) */
        _slp_reset(&c->alt, c->limb);
        if (status != SLP_SUCCESS)
            return status;
    }
    else
        _slp_compiler_optimize(c, p, fp);

    /* limbs, not elements of Z/nZ, and values of the lanes that registers
       have */
    status = _slp_compiler_widen(c, t, fp);
    if (status != SLP_SUCCESS)
        return status;

    /* (what unroll makes needs no simplifying) */
    _shape(&q, c, B, t, &c->tmp, &c->alt);
    if (q == &c->tmp)
        FLINT_SWAP(slp_struct, c->work, c->tmp);
    else if (q == &c->alt)
        FLINT_SWAP(slp_struct, c->work, c->alt);
    _slp_reset(&c->alt, c->limb);

    c->code.len = 0;
    status = _machine_code(&c->code, c, B, t, &c->work, NULL, NULL);
    if (time != NULL && status == SLP_SUCCESS)
    {
        slp_trace_struct T;

        _slp_arena_reset(&c->farena);
        *time = _slp_trace(&T, &c->mir, &c->work, c->code.len, &c->farena)
            ? _slp_trace_time(&T, NULL, NULL, t, &c->farena) : -1;
        /* (which counts instructions, not what they wait for) */
        if (*time > 0)
            *time *= c->turns;
    }
    return status;
}

/* Functions are not called in a program that executes fewer instructions than this without calls. */
#define MIN_CALLS 1000

/* The functions tried one by one, at most. */
#define MAX_TRY 8

/* Puts the code in c->code, with its boxed entry, in c->bcode, as the best so far. */
static void
_keep_code(size_t * boxed, slong * nr_func, slp_compiler_t c, const slp_backend_struct * B)
{
    *boxed = B->boxed(&c->code, &c->work, 0);
    *nr_func = c->nr_func;
    FLINT_SWAP(slp_buf_struct, c->code, c->bcode);
}

/* The same with those functions called for which the time estimated is the least of those tried: without
 * calls, with all called, and from the better of these, with each called that was not and the other way,
 * the last first, where a change stays if it is for the better.  Sets boxed to the boxed entry.
 * (c->work and c->mir are then those of the last one tried.) */
static int
_compile_best(size_t * boxed, slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t,
        const slp_t p, uint32_t fp)
{
    slong nr = p->funcs->nr, f, k, n, nr_func = 0, nr_try = 0;
    uint8_t * keep;
    double best = -1, time;
    int status = _compile_inline(c, B, t, p, fp, &best), calls;

    if (status == SLP_SUCCESS)
        _keep_code(boxed, &nr_func, c, B);

    /* (-1 if the time is not known) */
    if (status != SLP_SUCCESS || (best >= MIN_CALLS && _slp_has_op(p, SLP_OP_CALL)))
    {
        calls = (_compile_calls(c, B, t, p, NULL, fp, &time) == SLP_SUCCESS);
        if (calls && (status != SLP_SUCCESS || (time >= 0 && time < best)))
        {
            _keep_code(boxed, &nr_func, c, B);
            best = time;
        }
        else if (calls)
            calls = (time >= 0) ? 0 : -1;
        else
            calls = -1;

        /* (calls: whether the best has any, or -1 if there is nothing else to try) */
        keep = flint_malloc(nr);
        memset(keep, calls == 1, nr);
        for (f = nr - 1; f >= 0 && nr > 1 && calls >= 0 && best >= 0 && nr_try < MAX_TRY; f--, nr_try++)
        {
            keep[f] ^= 1;
            for (k = n = 0; k < nr; k++)
                n += keep[k];
            if (n != 0 && _compile_calls(c, B, t, p, keep, fp, &time) == SLP_SUCCESS && time >= 0 && time < best)
            {
                _keep_code(boxed, &nr_func, c, B);
                best = time;
            }
            else
                keep[f] ^= 1;
        }
        flint_free(keep);
        if (calls == 1)
            status = SLP_SUCCESS;
    }

    if (status == SLP_SUCCESS)
        FLINT_SWAP(slp_buf_struct, c->code, c->bcode);
    c->nr_func = nr_func;
    return status;
}

int
slp_compile(slp_code_t f, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts)
{
    const slp_target_struct * t = (opts != NULL && opts->target != NULL) ? opts->target : &c->host;
    const slp_backend_struct * B = _slp_backend(t->arch);
    slp_calls_t calls = (opts != NULL) ? opts->calls : SLP_CALLS_DEFAULT;
    uint32_t fp = (opts != NULL) ? opts->fp : 0;
    size_t boxed = 0;
    int status;

    c->nr_func = 0;
    if (B == NULL || B->isel == NULL)
        return SLP_ERR_UNSUPPORTED;
    /* (SEAMs are made by unrolling, which the passes before it do not
       expect) */
    if (_slp_has_op(p, SLP_OP_SEAM))
        return SLP_ERR_UNSUPPORTED;

    if (p->funcs != NULL && p->funcs->nr != 0)
        _check(p, NULL);
    if (calls == SLP_CALLS_DEFAULT && p->funcs != NULL && p->funcs->nr != 0)
        status = _compile_best(&boxed, c, B, t, p, fp);
    else
    {
        status = SLP_ERR_UNSUPPORTED;
        if (calls == SLP_CALLS_ALWAYS && p->funcs != NULL && p->funcs->nr != 0)
            status = _compile_calls(c, B, t, p, NULL, fp, NULL);
        if (status != SLP_SUCCESS)
            status = _compile_inline(c, B, t, p, fp, NULL);
        if (status == SLP_SUCCESS)
            boxed = B->boxed(&c->code, &c->work, 0);
    }
    if (status != SLP_SUCCESS)
        return status;

    if (t->arch != c->host.arch)
        return SLP_SUCCESS;

    return _slp_code_set(f, c->code.data, c->code.len, (slong) boxed);
}
