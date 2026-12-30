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
    c->code.data = NULL;
    c->code.len = 0;
    c->code.alloc = 0;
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
    if (_slp_has_op(p, SLP_OP_CALL))
        flint_throw(FLINT_ERROR, "slp_compiler_optimize: a program with calls\n");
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

/* c->work, over Z/nZ with n of several limbs, on limbs and optimised, and then split. */
static int
_lower_words(slp_compiler_t c, const slp_backend_struct * B, const slp_target_struct * t)
{
    int status;

    FLINT_SWAP(slp_struct, c->zn, c->work);
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->work, c->limb);
    status = _slp_lower_mpn_mod(&c->work, &c->zn, &c->arena);
    if (status == SLP_SUCCESS)
    {
        _check(&c->work, "_slp_lower_mpn_mod");
        _optimize_again(c, 0);
        status = _split(c, B, t);
    }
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
_slp_compiler_widen(slp_compiler_t c, const slp_target_struct * t, uint32_t fp)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    gr_ctx_struct * ctx = c->work.ctx, * wide = ctx, * scalar = ctx;
    const slp_machine_struct * mach = _slp_compiler_machine(c, t);
    double cost = 0, x;
    int status, any = 0, v, w, rest, few = 0, at_v = 0, far;
    slong ix;

    if (_slp_ctx_mpn_mod(ctx))
        return _lower_words(c, B, t);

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

int
slp_compile(slp_code_t f, slp_compiler_t c, const slp_t p, slp_opts_srcptr opts)
{
    const slp_target_struct * t = (opts != NULL && opts->target != NULL) ? opts->target : &c->host;
    const slp_backend_struct * B = _slp_backend(t->arch);
    size_t boxed;
    int status;

    if (B == NULL || B->isel == NULL)
        return SLP_ERR_UNSUPPORTED;
    /* (SEAMs are made by unrolling, which the passes before it do not
       expect) */
    if (_slp_has_op(p, SLP_OP_SEAM))
        return SLP_ERR_UNSUPPORTED;
    if (_slp_has_op(p, SLP_OP_CALL))
    {
        _check(p, NULL);
        _slp_reset(&c->alt, p->ctx);
        status = slp_inline(&c->alt, p);
        if (status == SLP_SUCCESS)
            _slp_compiler_optimize(c, &c->alt, (opts != NULL) ? opts->fp : 0);
        /* (the ring may be gone when this is used next) */
        _slp_reset(&c->alt, c->limb);
        if (status != SLP_SUCCESS)
            return status;
    }
    else
        _slp_compiler_optimize(c, p, (opts != NULL) ? opts->fp : 0);

    /* limbs, not elements of Z/nZ, and values of the lanes that registers
       have */
    status = _slp_compiler_widen(c, t, (opts != NULL) ? opts->fp : 0);
    if (status != SLP_SUCCESS)
        return status;

    /* (what unroll makes needs no simplifying) */
    _slp_arena_reset(&c->arena);
    _slp_reset(&c->tmp, c->work.ctx);
    if (_slp_unroll(&c->tmp, &c->work, B->carries(t), B->wide(t), B->enters(t),
                (_slp_tune(t->model) & SLP_TUNE_TURNS) != 0, &c->arena) != 0)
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
        _slp_isel_constants(&c->mir, &c->arena);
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
