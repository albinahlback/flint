/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "nmod.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"

/* Elements in memory, of the width of those of the programs. */
typedef union
{
    ulong w[96];
    uint32_t h[96];
}
_lower_elems;

static ulong
_lower_get(const _lower_elems * x, slong i, gr_ctx_t ctx)
{
    return (ctx->sizeof_elem == 4) ? x->h[i] : x->w[i];
}

static void
_lower_set(_lower_elems * x, slong i, ulong c, gr_ctx_t ctx)
{
    if (ctx->sizeof_elem == 4)
        x->h[i] = (uint32_t) c;
    else
        x->w[i] = c;
}

/* A constant of p. */
static slp_val
_lower_const(slp_t p, ulong c)
{
    uint32_t h = (uint32_t) c;

    return slp_const_main(p, (p->ctx->sizeof_elem == 4) ? (gr_srcptr) &h : (gr_srcptr) &c);
}

/* Z/nZ with elements of e bits, and the ring of limbs of w bits. */
static void
_lower_ctx(gr_ctx_t ctx, gr_ctx_t limb, ulong n, int e, int w)
{
    if (e == 32)
        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, n));
    else
        GR_MUST_SUCCEED(gr_ctx_init_nmod(ctx, n));
    gr_ctx_init_uint(limb, w);
}

/* A modulus of at most w bits, near a bound of the reductions if it may be. */
static ulong
_lower_modulus(flint_rand_t state, int w)
{
    ulong n, k;

    if (w == 64)
        return _slp_randtest_modulus(state);

    k = 1 + n_randint(state, 32);
    switch (n_randint(state, 6))
    {
        /* near the greatest n with n^3 < 2^32, or up to 2^16 */
        case 0: n = 1625 - 8 + n_randint(state, n_randint(state, 2) ? 17 : 64000); break;
        case 1: n = (UWORD(1) << k) + n_randint(state, 9) - 4; break;
        /* of 31 bits, where the corrections differ, and close to 2^31 */
        case 2: n = (UWORD(1) << 30) + n_randint(state, UWORD(1) << 30); break;
        case 3: n = (UWORD(1) << 31) - n_randint(state, UWORD(1) << n_randint(state, 30)); break;
        case 4: n = (UWORD(1) << 32) - 1 - n_randint(state, UWORD(1) << n_randint(state, 32)); break;
        default: n = (n_randlimb(state) >> 32) >> n_randint(state, 32); break;
    }
    n &= UWORD(0xffffffff);
    return (n == 0) ? 1 : n;
}

/* q, over limb, set to p lowered. */
static int
_lower(slp_t q, const slp_t p, int signs)
{
    slp_arena_struct a;
    int status;

    _slp_arena_init(&a);
    status = _slp_lower_nmod(q, p, signs, &a);
    _slp_arena_clear(&a);
    return status;
}

static void
_lower_fail(const slp_t p, const slp_t q, ulong n, const char * what)
{
    flint_printf("n = %wu\np:\n", n);
    slp_print(p);
    flint_printf("q:\n");
    slp_print(q);
    flint_throw(FLINT_ERROR, "slp_lower: %s\n", what);
}

typedef void (* _lower_boxed_fn)(uint64_t *, void * const *);

/* Whether slp_run does the same with p and q, which is p lowered (or that
 * optimised), or if f is not NULL, the code f of p does, on random
 * arguments: q takes the elements of Z/nZ as they are in p. */
static int
_lower_agrees(const slp_t p, const slp_struct * q, const slp_code_struct * f,
        const slp_randtest_spec_t spec, flint_rand_t state, slong nr)
{
    slp_randtest_args_t a, b;
    slong i;
    int ok = 1;

    slp_randtest_args_init(a, p);
    slp_randtest_args_init(b, p);

    for (i = 0; i < nr && ok; i++)
    {
        uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

        slp_randtest_args_rand(a, p, spec, state);
        slp_randtest_args_set(b, a);
        ok = slp_run(ra, p, a->ptr, SLP_RUN_DEBUG) == GR_SUCCESS;
        if (f != NULL)
            ((_lower_boxed_fn) f->boxed)(rb, b->ptr);
        else
            ok = ok && slp_run(rb, q, b->ptr, SLP_RUN_DEBUG) == GR_SUCCESS;
        ok = ok && slp_randtest_args_equal(a, b) && ra[0] == rb[0] && ra[1] == rb[1];
    }

    slp_randtest_args_clear(a);
    slp_randtest_args_clear(b);
    return ok;
}

#define _LOWER_OPS 13

/* rp, a, b, c -> every op, with the constant w and counts k (for a power of
 * 2) and, for odd n, a quotient by 2^k; on vectors of lanes if that is not 1,
 * of which one lane is taken */
static void
_lower_every_op(slp_t p, gr_ctx_t ctx, ulong w, slong k, int lanes)
{
    slp_arr rp;
    slp_val a, b, c, a1, c1, v, r[_LOWER_OPS];
    slong i;

    slp_init(p, ctx);
    slp_fit_length(p, 80, 80, 0);
    rp = slp_output(p, SLP_MAIN);
    a = a1 = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    c = c1 = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, _LOWER_OPS));
    v = _lower_const(p, w);
    if (lanes > 1)
    {
        a = slp_broadcast(p, a, lanes);
        b = slp_broadcast(p, b, lanes);
        c = slp_broadcast(p, c, lanes);
        v = slp_broadcast(p, v, lanes);
    }

    r[0] = slp_add(p, a, b);
    r[1] = slp_sub(p, a, b);
    r[2] = slp_neg(p, a);
    r[3] = slp_mul(p, a, b);
    r[4] = slp_sqr(p, a);
    r[5] = slp_fma(p, a, b, c);
    r[6] = slp_mul(p, a, v);
    r[7] = slp_mul(p, v, b);
    r[8] = slp_fma(p, a, v, c);
    r[9] = slp_add(p, a, v);
    r[10] = slp_sub(p, v, b);
    r[11] = slp_mul_2exp(p, a, slp_const_z64(p, k));
    r[12] = (NMOD_CTX(ctx).n & 1) ? slp_div_2exp(p, a, slp_const_z64(p, k))
                                  : slp_sel(p, slp_eq(p, a, b), c, a);

    for (i = 0; i < _LOWER_OPS; i++)
    {
        if (lanes > 1)
            r[i] = slp_extract(p, r[i], (int) (i % lanes));
        slp_store(p, rp, slp_const_z64(p, i), 0, r[i]);
    }
    slp_return2(p, r[5], slp_ne(p, a1, c1));
}

/* Operands for n: the ends, products close to n^2, and b with a b close to 0 mod n, where the
 * quotients of the reductions are most easily one off. */
static void
_lower_operands(ulong * x, ulong n, flint_rand_t state)
{
    ulong e[6] = { 0, 1, n - 1, n - 2, n / 2, n / 2 + 1 };
    slong i;

    for (i = 0; i < 3; i++)
        x[i] = (n_randint(state, 3) == 0) ? e[n_randint(state, 6)] % n : n_randlimb(state) % n;

    if (n_randint(state, 4) == 0)
    {
        for (i = 0; i < 3; i++)
            x[i] = n - 1 - n_randint(state, n / 64 + 1);
    }
    else if (n > 1 && n_randint(state, 2) && n_gcd(x[0], n) == 1)
    {
        ulong t = n_randint(state, 5) % n;

        if (n_randint(state, 2))
            t = n_negmod(t, n);
        x[1] = n_mulmod2(n_invmod(x[0], n), t, n);
    }
}

static slong
_lower_count(const slp_t p, slp_op_t op)
{
    slong ix, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        nr += (p->ins[ix].op == op);
    return nr;
}

#define _LOWER_X86 (SLP_X86_BMI1 | SLP_X86_BMI2 | SLP_X86_ADX | SLP_X86_LZCNT | SLP_X86_POPCNT)

/* rp, ap, bp, len, c -> rp = c ap + bp and rp = w ap, and the sum of the
 * products returned */
static void
_lower_loop(slp_t p, gr_ctx_t ctx, ulong w)
{
    slp_arr rp, ap, bp;
    slp_val len, a, b, c, s, res;
    slp_loop l;

    slp_init(p, ctx);
    slp_fit_length(p, 32, 32, 16);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_inplace(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    c = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, len);
    slp_arr_len(p, ap, len);
    slp_arr_len(p, bp, len);
    s = _lower_const(p, 0);
    l = slp_loop_begin(p, len, 0, 1, 1, &s);
    a = slp_load(p, ap, l.index, 0);
    b = slp_load(p, bp, l.index, 0);
    slp_store(p, rp, l.index, 0, slp_fma(p, c, a, b));
    slp_store(p, ap, l.index, 0, slp_mul(p, a, _lower_const(p, w)));
    s = slp_fma(p, a, b, slp_loop_carried(l, 0));
    slp_loop_end(p, l, &s, &res);
    slp_return(p, res);
}

/* Compiles p for an architecture, with features f; the code is run where
 * it can be, on nr sets of arguments for spec, or else on nr sets of
 * operands for the program of every op. */
static void
_lower_compile(slp_compiler_t c, const slp_t p, slp_arch_t arch, uint64_t f,
        const slp_randtest_spec_struct * spec, flint_rand_t state, slong nr, slp_calls_t calls)
{
    slp_target_struct t, host;
    slp_opts_struct opts = { NULL, 0 };
    slp_code_t code;
    ulong n = NMOD_CTX(p->ctx).n;
    slong i, j;

    slp_target_host(&host);
    t = host;
    t.arch = arch;
    t.features = f;
    t.model = SLP_MODEL_GENERIC;
    t.vector_bits = 0;
    opts.target = &t;
    opts.calls = calls;

    slp_code_init(code);
    if (slp_compile(code, c, p, &opts) != SLP_SUCCESS)
        _lower_fail(p, &c->work, n, "not compiled");

    if (arch != host.arch || (host.features & f) != f)
        nr = 0;

    if (spec != NULL && nr != 0 && !_lower_agrees(p, NULL, code, spec, state, nr))
    {
        _slp_code_print(c->code.data, c->code.len, arch);
        _lower_fail(p, &c->work, n, "code disagrees");
    }

    for (i = 0; i < nr && spec == NULL; i++)
    {
        ulong x[3];
        _lower_elems z[3], y[2];
        void * args[4] = { y, z, z + 1, z + 2 };
        uint64_t ra[2], rb[2];

        _lower_operands(x, n, state);
        for (j = 0; j < 3; j++)
            _lower_set(z + j, 0, x[j], p->ctx);
        GR_MUST_SUCCEED(slp_run(ra, p, args, SLP_RUN_DEBUG));
        args[0] = y + 1;
        ((_lower_boxed_fn) code->boxed)(rb, args);
        for (j = 0; j < _LOWER_OPS; j++)
            if (_lower_get(y, j, p->ctx) != _lower_get(y + 1, j, p->ctx) || ra[0] != rb[0] || ra[1] != rb[1])
            {
                flint_printf("op %wd of %wu, %wu, %wu: %wu, expected %wu\n",
                        j, x[0], x[1], x[2], _lower_get(y + 1, j, p->ctx), _lower_get(y, j, p->ctx));
                _slp_code_print(c->code.data, c->code.len, arch);
                _lower_fail(p, &c->work, n, "a wrong result of the code");
            }
    }

    slp_code_clear(code);
}

/* The same for each architecture. */
static void
_lower_compile_all(slp_compiler_t c, const slp_t p,
        const slp_randtest_spec_struct * spec, flint_rand_t state, slong nr)
{
    /* (with calls for most that have functions) */
    slp_calls_t calls = (p->funcs != NULL && n_randint(state, 4)) ? SLP_CALLS_ALWAYS : SLP_CALLS_NEVER;

    _lower_compile(c, p, SLP_ARCH_ARM64, 0, spec, state, nr, calls);
    _lower_compile(c, p, SLP_ARCH_X86_64, n_randint(state, 2) ? _LOWER_X86 : 0, spec, state, nr, calls);
}

/* Assumes that the Z64 v is at most c, said in one of _LOWER_FORMS ways. */
#define _LOWER_FORMS 5

static void
_lower_assume(slp_t p, slp_val v, int64_t c, int form)
{
    slp_val k = slp_const_z64(p, c), k1 = slp_const_z64(p, c + 1), t;

    slp_fit_length(p, 8, 8, 0);
    switch (form)
    {
        case 0: t = slp_le(p, v, k); break;
        case 1: t = slp_lt(p, v, k1); break;
        case 2: t = slp_not(p, slp_lt(p, k, v)); break;
        case 3: t = slp_not(p, slp_le(p, k1, v)); break;
        default: t = slp_not(p, slp_not(p, slp_le(p, v, k))); break;
    }
    slp_assume(p, t);
}

/* Sums, kept in limbs and reduced late. */

#define _LOWER_LEN 48

typedef struct
{
    slp_ptr p;
    flint_rand_struct * state;
    slp_arr ap, rp;
    slp_val x[64];              /* reduced values */
    slong nr;
    slong left;                 /* loops that may still be made */
}
_lower_gen;

static slp_val
_lower_pick(_lower_gen * g)
{
    if (n_randint(g->state, 6) == 0)
    {
        ulong n = NMOD_CTX(g->p->ctx).n;
        ulong w = n_randint(g->state, 2) ? n - 1 : n_randlimb(g->state) % n;

        return _lower_const(g->p, w);
    }
    return g->x[n_randint(g->state, g->nr)];
}

/* A term: a value, a product, or a sum. */
static slp_val
_lower_term(_lower_gen * g, int depth)
{
    slp_ptr p = g->p;
    slp_val a, b;

    slp_fit_length(p, 8, 16, 0);
    switch (n_randint(g->state, depth > 0 ? 8 : 4))
    {
        case 0: return _lower_pick(g);
        case 1: return slp_sqr(p, _lower_pick(g));
        case 2:
        case 3: a = _lower_pick(g); return slp_mul(p, a, _lower_pick(g));
        case 4: a = _lower_term(g, depth - 1); return slp_neg(p, a);
        case 5: a = _lower_term(g, depth - 1); b = _lower_term(g, depth - 1);
                slp_fit_length(p, 8, 16, 0); return slp_sub(p, a, b);
        case 6: a = _lower_term(g, depth - 1); b = _lower_term(g, depth - 1);
                slp_fit_length(p, 8, 16, 0); return slp_add(p, a, b);
        default: a = _lower_pick(g); b = _lower_pick(g);
                return slp_fma(p, a, b, _lower_term(g, depth - 1));
    }
}

/* s with some terms added (or taken off), at times used otherwise too, or
 * taken from a term. */
static slp_val
_lower_chain(_lower_gen * g, slp_val s)
{
    slp_ptr p = g->p;
    slong k, nr = 1 + n_randint(g->state, 4);
    slp_val a, b;

    for (k = 0; k < nr; k++)
    {
        int odd = (n_randint(g->state, 20) == 0);

        a = _lower_term(g, 2);
        slp_fit_length(p, 8, 16, 0);
        switch (n_randint(g->state, 4))
        {
            case 0: s = slp_add(p, s, a); break;
            case 1: s = slp_add(p, a, s); break;
            case 2: s = odd ? slp_sub(p, a, s) : slp_sub(p, s, a); break;
            default: a = _lower_pick(g); b = _lower_pick(g);
                     s = slp_fma(p, a, b, s); break;
        }
        if (odd && g->nr < 64)
            g->x[g->nr++] = s;
    }
    return s;
}

static void
_lower_sums_loop(_lower_gen * g, slp_val len, int depth)
{
    slp_ptr p = g->p;
    slp_val s[4], next[4], res[4];
    slong k, nr = 1 + n_randint(g->state, 4), nr_x;
    slp_loop l;

    g->left--;
    for (k = 0; k < nr; k++)
        s[k] = _lower_pick(g);
    if (n_randint(g->state, 2))
        len = slp_const_z64(p, 1 + n_randint(g->state, _LOWER_LEN));
    else if (n_randint(g->state, 2))
        _lower_assume(p, len, _LOWER_LEN + n_randint(g->state, 3), (int) n_randint(g->state, _LOWER_FORMS));

    slp_fit_length(p, 8, 32, 16);
    l = slp_loop_begin(p, len, 1, 1, nr, s);
    nr_x = g->nr;
    if (g->nr < 60)
    {
        g->x[g->nr++] = slp_load(p, g->ap, l.index, 0);
        g->x[g->nr++] = slp_load(p, g->ap, l.index, _LOWER_LEN);
    }
    for (k = 0; k < nr; k++)
        next[k] = _lower_chain(g, slp_loop_carried(l, k));
    if (depth > 0 && g->left > 0 && n_randint(g->state, 3) == 0)
    {
        /* (results, no longer in the scope of the inner loop) */
        _lower_sums_loop(g, len, depth - 1);
        next[0] = _lower_chain(g, next[0]);
    }
    slp_fit_length(p, 8, 32, 16);
    /* (carried on by another at times) */
    if (nr > 1 && n_randint(g->state, 8) == 0)
        FLINT_SWAP(slp_val, next[0], next[1]);
    slp_store(p, g->rp, l.index, 0, next[n_randint(g->state, nr)]);
    slp_loop_end(p, l, next, res);

    g->nr = nr_x;
    for (k = 0; k < nr && g->nr < 64; k++)
        g->x[g->nr++] = res[k];
}

/* rp, ap, len, a, b -> loops of sums, and sums of their results */
static void
_lower_sums(slp_t p, gr_ctx_t ctx, flint_rand_t state)
{
    _lower_gen g;
    slp_val len;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 16, 32, 0);
    g.p = p;
    g.state = state;
    g.rp = slp_output(p, SLP_MAIN);
    g.ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    g.x[0] = slp_scalar(p, SLP_MAIN);
    g.x[1] = slp_scalar(p, SLP_MAIN);
    g.nr = 2;
    g.left = 4;
    slp_arr_len(p, g.rp, slp_const_z64(p, _LOWER_LEN));
    slp_arr_len(p, g.ap, slp_const_z64(p, 2 * _LOWER_LEN));

    for (k = n_randint(state, 3); k >= 0; k--)
        if (g.left > 0)
            _lower_sums_loop(&g, len, 1);
    g.x[g.nr - 1] = _lower_chain(&g, _lower_pick(&g));
    slp_fit_length(p, 8, 16, 0);
    slp_return2(p, g.x[g.nr - 1], _lower_chain(&g, _lower_pick(&g)));
}

/* Runs p of _lower_sums (or one with its arguments) and q, p lowered, and
 * the code of p if c is not NULL, on elements random (max = 0) or all n - 1, and len
 * (or if it is 0, a random one). */
static void
_lower_check_sums(slp_compiler_t c, const slp_t p, const slp_t q, flint_rand_t state, int max, int64_t len)
{
    ulong n = NMOD_CTX(p->ctx).n;
    _lower_elems a, y[3], x[2];
    uint64_t ret[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } };
    slong i, j;
    slp_code_t f;
    slp_target_struct host;
    int nr = 2, high = max ? 0 : (int) n_randint(state, 3);

    if (len == 0)
        len = 1 + n_randint(state, _LOWER_LEN);
    for (i = 0; i < 2 * _LOWER_LEN; i++)
        _lower_set(&a, i, (max || (high && n_randint(state, 8))) ? n - 1 - (high == 2) * (n_randint(state, 3) % n)
                                                                 : n_randlimb(state) % n, p->ctx);
    for (i = 0; i < 2; i++)
        _lower_set(x + i, 0, (max || high) ? n - 1 : n_randlimb(state) % n, p->ctx);
    for (j = 0; j < 3; j++)
        for (i = 0; i < _LOWER_LEN; i++)
            _lower_set(y + j, i, 0, p->ctx);

    slp_target_host(&host);
    slp_code_init(f);
    if (c != NULL && host.arch != SLP_ARCH_UNKNOWN)
    {
        if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
            _lower_fail(p, q, n, "sums not compiled");
        nr = 3;
    }

    for (j = 0; j < nr; j++)
    {
        void * args[5] = { y + j, &a, &len, x, x + 1 };

        if (j == 2)
            ((_lower_boxed_fn) f->boxed)(ret[j], args);
        else if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            _lower_fail(p, q, n, "slp_run failed");
        for (i = 0; i < _LOWER_LEN; i++)
            if (_lower_get(y + j, i, p->ctx) != _lower_get(y, i, p->ctx))
                _lower_fail(p, q, n, j == 1 ? "sums stored differ" : "sums stored by the code differ");
        if (ret[j][0] != ret[0][0] || ret[j][1] != ret[0][1])
            _lower_fail(p, q, n, j == 1 ? "sums differ" : "sums by the code differ");
    }
    slp_code_clear(f);
}

/* rp, ap, len, a, b -> the sum of nr terms, x + a b or (sub) x - a b, one
 * after the other (loop = 0), in a loop of nr (1), or in a loop of len,
 * assumed to be at most nr (2) */
static void
_lower_one_sum(slp_t p, gr_ctx_t ctx, slong nr, int loop, int sub)
{
    slp_arr rp, ap;
    slp_val a, b, s, res, len;
    slp_loop l;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 2 * nr + 8, 2 * nr + 16, 8);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    a = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    slp_arr_len(p, ap, slp_const_z64(p, 1));
    s = a;
    if (loop == 2)
        _lower_assume(p, len, nr, (int) (nr % _LOWER_FORMS));
    if (loop)
        l = slp_loop_begin(p, (loop == 2) ? len : slp_const_z64(p, nr), 1, 1, 1, &s);
    if (loop)
        s = slp_loop_carried(l, 0);
    for (k = 0; k < (loop ? 1 : nr); k++)
        s = sub ? slp_sub(p, s, slp_mul(p, a, b)) : slp_fma(p, a, b, s);
    if (loop)
    {
        slp_loop_end(p, l, &s, &res);
        s = res;
    }
    slp_return(p, s);
}

/* rp, ap, len, a, b -> the sum or difference of the results of nr loops of
 * len products a b, len being unknown */
static void
_lower_many_sums(slp_t p, gr_ctx_t ctx, slong nr, flint_rand_t state)
{
    slp_arr rp, ap;
    slp_val a, b, s, res, sum = SLP_NONE, len;
    slp_loop l;
    slong k;

    slp_init(p, ctx);
    slp_fit_length(p, 4 * nr + 8, 8 * nr + 16, 8 * nr);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    a = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    slp_arr_len(p, ap, slp_const_z64(p, 1));
    for (k = 0; k < nr; k++)
    {
        s = a;
        l = slp_loop_begin(p, len, 0, 1, 1, &s);
        s = slp_fma(p, a, b, slp_loop_carried(l, 0));
        slp_loop_end(p, l, &s, &res);
        sum = (k == 0) ? res : n_randint(state, 4) ? slp_add(p, sum, res) : slp_sub(p, sum, res);
    }
    slp_return(p, sum);
}

/* rp, ap, len, a, b -> sums by a loop on values of several lanes, and ops with
 * constants that are the same in all of them */
static void
_lower_wide(slp_t p, gr_ctx_t ctx, int lanes, flint_rand_t state)
{
    ulong n = NMOD_CTX(ctx).n;
    slp_arr rp, ap;
    slp_val len, i0, x, y, c, s[3], res[3];
    slp_loop l;
    int k;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 16);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    s[0] = slp_broadcast(p, slp_scalar(p, SLP_MAIN), lanes);
    c = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, _LOWER_LEN));
    slp_arr_len(p, ap, slp_const_z64(p, 2 * _LOWER_LEN));
    i0 = slp_const_z64(p, 0);
    s[1] = slp_load_lanes(p, ap, i0, 1, lanes);
    s[2] = c;       /* (a scalar among them) */

    l = slp_loop_begin(p, n_randint(state, 2) ? len : slp_const_z64(p, 1 + n_randint(state, _LOWER_LEN)),
            1, 1, 3, s);
    x = slp_load_lanes(p, ap, l.index, 0, lanes);
    y = slp_load_lanes(p, ap, l.index, _LOWER_LEN - lanes, lanes);
    s[0] = slp_fma(p, x, y, slp_loop_carried(l, 0));
    s[1] = slp_mul(p, x, slp_broadcast(p, n_randint(state, 2) ? c : _lower_const(p, n_randlimb(state) % n), lanes));
    s[1] = n_randint(state, 2) ? slp_sub(p, slp_loop_carried(l, 1), s[1]) : slp_add(p, s[1], slp_loop_carried(l, 1));
    s[2] = slp_fma(p, slp_load(p, ap, l.index, 0), c, slp_loop_carried(l, 2));
    slp_loop_end(p, l, s, res);

    x = slp_mul_2exp(p, res[1], slp_broadcast(p, slp_const_z64(p, n_randint(state, 70)), lanes));
    y = slp_sub(p, slp_neg(p, res[0]), slp_mul(p, x, res[1]));
    for (k = 0; k < 4 && (k + 1) * lanes <= _LOWER_LEN; k++)
        slp_store(p, rp, i0, k * lanes, (k == 0) ? res[0] : (k == 1) ? res[1] : (k == 2) ? x : y);
    slp_return(p, slp_add(p, res[2], slp_extract(p, y, (int) n_randint(state, lanes))));
}

/* rp, ap, len, a, b -> what loops leave that sum products of vectors, a few in an
 * iteration or many, added and subtracted, with squares, products by constants, elements
 * alone and sums of these, in several sums at once and beside values carried otherwise;
 * one loop at times in another */
static void
_lower_halved(slp_t p, gr_ctx_t ctx, int lanes, flint_rand_t state)
{
    ulong n = NMOD_CTX(ctx).n;
    slp_arr rp, ap;
    slp_val len, i0, v[6], s[5], res[5], out[3], a, b, x, y;
    slp_loop l, m;
    slong k, j, t, nr, nest = (n_randint(state, 4) == 0);
    int32_t min = 0, mult = 1;
    int plain = (n_randint(state, 4) == 0);     /* (no products) */

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 64);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    a = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, _LOWER_LEN));
    slp_arr_len(p, ap, slp_const_z64(p, 2 * _LOWER_LEN));
    i0 = slp_const_z64(p, 0);
    if (n_randint(state, 3) == 0)
    {
        mult = 1 + (int32_t) n_randint(state, 12);
        k = mult * (slong) n_randint(state, _LOWER_LEN / mult + 1);
        min = n_randint(state, 2) ? (int32_t) k : 0;
        len = slp_const_z64(p, k);
    }
    else if (n_randint(state, 3) == 0)
        _lower_assume(p, len, INT64_C(1) << (6 + n_randint(state, 40)), (int) n_randint(state, _LOWER_FORMS));

    s[0] = slp_broadcast(p, a, lanes);
    s[1] = slp_load_lanes(p, ap, i0, 1, lanes);
    s[2] = b;
    s[3] = slp_broadcast(p, b, lanes);
    if (nest)
    {
        slp_fit_length(p, 8, 16, 16);
        s[4] = s[1];
        m = slp_loop_begin(p, slp_const_z64(p, 1 + n_randint(state, 3)), 1, 1, 5, s);
        for (k = 0; k < 3; k++)
            s[k] = slp_loop_carried(m, k);
    }
    slp_fit_length(p, 16, 16, 16);
    l = slp_loop_begin(p, len, min, mult, 4, s);
    v[0] = slp_load_lanes(p, ap, l.index, 0, lanes);
    v[1] = slp_load_lanes(p, ap, l.index, _LOWER_LEN - lanes, lanes);
    v[2] = slp_load_lanes(p, ap, l.index, (int32_t) n_randint(state, _LOWER_LEN - lanes + 1), lanes);
    v[3] = slp_broadcast(p, slp_loop_carried(l, 2), lanes);
    v[4] = slp_broadcast(p, _lower_const(p, n_randint(state, 2) ? n - 1 : n_randlimb(state) % n), lanes);
    v[5] = slp_broadcast(p, _lower_const(p, (n_randint(state, 3) << (32 * n_randint(state, 2))) % n), lanes);
    for (j = 0; j < 2; j++)
    {
        x = slp_loop_carried(l, j);
        nr = 1 + n_randint(state, n_randint(state, 4) ? 3 : 20);
        for (k = 0; k < nr; k++)
        {
            int sub = (n_randint(state, 3) == 0);

            slp_fit_length(p, 40, 40, 0);
            if (plain)
            {
                y = v[n_randint(state, 6)];
                if (n_randint(state, 2))
                    y = n_randint(state, 2) ? slp_add(p, y, v[n_randint(state, 6)]) : slp_sub(p, y, v[n_randint(state, 6)]);
                x = sub ? slp_sub(p, x, y) : slp_add(p, x, y);
                continue;
            }
            if (n_randint(state, 3) == 0)
            {
                x = slp_fma(p, v[n_randint(state, 6)], v[n_randint(state, 6)], x);
                continue;
            }
            y = n_randint(state, 4) ? slp_mul(p, v[n_randint(state, 6)], v[n_randint(state, 6)]) : v[n_randint(state, 6)];
            for (t = n_randint(state, 4); t > 0; t--)
            {
                slp_val z = v[n_randint(state, 6)];

                switch (n_randint(state, 5))
                {
                    case 0: y = slp_fma(p, z, v[n_randint(state, 6)], y); break;
                    case 1: y = slp_sub(p, y, slp_mul(p, z, v[n_randint(state, 6)])); break;
                    case 2: y = slp_sub(p, z, y); break;
                    case 3: y = slp_sub(p, slp_sqr(p, z), y); break;
                    default: y = slp_add(p, slp_sqr(p, z), y); break;
                }
            }
            x = sub ? slp_sub(p, x, y) : n_randint(state, 2) ? slp_add(p, x, y) : slp_add(p, y, x);
        }
        out[j] = x;
    }
    slp_fit_length(p, 16, 16, 16);
    s[0] = out[0];
    s[1] = out[1];
    s[2] = slp_fma(p, slp_load(p, ap, l.index, 0), a, slp_loop_carried(l, 2));
    /* (no sum of the others, or one of elements alone, or one of none) */
    s[3] = (nr % 3 == 0) ? slp_mul(p, slp_loop_carried(l, 3), v[0]) : (nr % 3 == 1)
        ? slp_add(p, slp_loop_carried(l, 3), v[1]) : slp_loop_carried(l, 3);
    slp_loop_end(p, l, s, res);
    if (nest)
    {
        slp_fit_length(p, 16, 16, 16);
        /* (what a loop leaves as a term) */
        res[0] = slp_fma(p, res[1], res[1], res[0]);
        x = slp_loop_carried(m, 3);
        x = slp_add(p, slp_fma(p, res[1], res[1], x), res[3]);
        res[4] = slp_fma(p, res[1], res[0], slp_loop_carried(m, 4));
        res[3] = x;
        slp_loop_end(p, m, res, res);
        res[1] = slp_add(p, res[1], res[4]);
    }

    slp_fit_length(p, 16, 16, 16);
    out[0] = res[0];
    out[1] = res[1];
    out[2] = slp_sub(p, slp_mul(p, res[0], res[3]), res[1]);
    for (k = 0; k < 3 && (k + 1) * lanes <= _LOWER_LEN; k++)
        slp_store(p, rp, i0, (int32_t) (k * lanes), out[k]);
    slp_return(p, slp_add(p, res[2], slp_extract(p, res[3], (int) n_randint(state, lanes))));
}

/* ap, len -> the sum of the squares of ap by a loop, with facts on len of
 * kind (< _LOWER_FACTS), that say when compiling the loop that len is at
 * most 2^20 (returning 1), or not */
#define _LOWER_FACTS 24

static int
_lower_facts(slp_t p, gr_ctx_t ctx, int kind)
{
    static const char used[_LOWER_FACTS] = { 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1,
        1, 0, 1, 1, 0 };
    int64_t c = INT64_C(1) << 20;
    slp_arr ap;
    slp_val len, x, zero, one, k, s, res, trip;
    slp_loop l, m;
    slp_cond h;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 64);
    ap = slp_input(p, SLP_MAIN);
    len = trip = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, len);
    zero = _lower_const(p, 0);
    one = slp_const_z64(p, 1);
    k = slp_const_z64(p, c);
    s = zero;

#define SUM(res) do { \
        l = slp_loop_begin(p, trip, 0, 1, 1, &zero); \
        x = slp_load(p, ap, l.index, 0); \
        x = slp_fma(p, x, x, slp_loop_carried(l, 0)); \
        slp_loop_end(p, l, &x, res); \
    } while (0)

    if (kind >= 1 && kind <= 5)
        _lower_assume(p, len, c, kind - 1);
    else if (kind == 6)
        slp_assume(p, slp_not(p, slp_ne(p, k, len)));
    else if (kind == 7 || kind == 8 || kind == 9)
    {
        /* in an arm: the loop after it, in the other, or in the same */
        h = slp_if(p, slp_le(p, len, one), 1);
        _lower_assume(p, len, c, 0);
        if (kind == 9)
            SUM(&s);
        slp_else(p, h, &s);
        s = zero;
        if (kind == 8)
            SUM(&s);
        slp_fi(p, h, &s, &s);
        if (kind != 7)
        {
            slp_return(p, s);
            return used[kind];
        }
    }
    else if (kind == 10)
        slp_assume(p, slp_le(p, k, len));       /* the least */
    else if (kind == 11)
        slp_assume(p, slp_not(p, slp_le(p, len, k)));
    else if (kind == 12)
    {
        _lower_assume(p, len, c, 0);
        _lower_assume(p, len, INT64_C(1) << 40, 1);
    }
    else if (kind == 13)
    {
        /* in the body of a loop before */
        m = slp_loop_begin(p, len, 0, 1, 0, NULL);
        _lower_assume(p, len, c, 0);
        slp_loop_end(p, m, NULL, NULL);
    }
    else if (kind == 14)
    {
        /* before a loop around it */
        _lower_assume(p, len, c, 0);
        m = slp_loop_begin(p, len, 0, 1, 1, &s);
        SUM(&res);
        res = slp_mul(p, res, slp_loop_carried(m, 0));
        slp_loop_end(p, m, &res, &s);
        slp_return(p, s);
        return used[kind];
    }
    else if (kind == 15 || kind == 18)
    {
        /* what an arm says more is forgotten, not what was known: too much
           for two limbs, or little enough */
        _lower_assume(p, len, (kind == 15) ? INT64_C(1) << 40 : c, 0);
        h = slp_if(p, slp_le(p, len, one), 0);
        _lower_assume(p, len, (kind == 15) ? c : 1, 0);
        slp_fi(p, h, NULL, NULL);
    }
    else if (kind == 16)
    {
        SUM(&res);
        _lower_assume(p, len, c, 0);            /* too late */
        slp_return(p, res);
        return used[kind];
    }
    else if (kind == 17)
        slp_assume(p, slp_lt(p, len, slp_const_z64(p, INT64_MIN + 1)));     /* never */
    else if (kind == 19 || kind == 20)
    {
        /* a quotient, of what is known to be little enough or not */
        _lower_assume(p, len, (kind == 19) ? 8 * c : INT64_C(1) << 60, 0);
        trip = slp_div_2exp(p, len, slp_const_z64(p, 3));
    }
    else if (kind == 21)
    {
        /* a quotient of a quotient, known itself */
        trip = slp_div_2exp(p, len, one);
        _lower_assume(p, trip, 2 * c, 0);
        trip = slp_div_2exp(p, trip, one);
    }
    else if (kind == 22 || kind == 23)
        /* what a mask leaves, or one that leaves the sign */
        trip = slp_and(p, len, slp_const_z64(p, (kind == 22) ? 7 : -8));

    SUM(&res);
    slp_return(p, res);
#undef SUM
    return used[kind];
}

/* The most values that a loop of p carries. */
static slong
_lower_carried(const slp_t p)
{
    slong ix, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_END)
            nr = FLINT_MAX(nr, p->ins[ix].nr_in);
    return nr;
}

/* The square root of 2^bits / nr, about, or 2^64 - 1. */
static ulong
_lower_edge(slong bits, slong nr)
{
    double x = ldexp(1.0, (int) bits) / (double) nr;

    x = sqrt(x);
    return (x >= 18446744073709549568.0) ? UWORD_MAX : (ulong) x;
}

/* Products of vectors, with something added or not, modulo n of 33 to 52 bits, by
 * products of 52 bits alone if n is such that these do, as all of up to 50 bits are. */
static void
_lower_ifma(flint_rand_t state)
{
    int bits = n_randint(state, 2) ? 49 + (int) n_randint(state, 4) : 33 + (int) n_randint(state, 20), has;
    ulong n = (UWORD(1) << bits) - 1, x[2][24], c[2];
    gr_ctx_t ctx, limb;
    slp_t p, q;
    slp_arr ap;
    slp_val i, a, b, y, u, v, r[8];
    slong k, j;

    switch (n_randint(state, 4))
    {
        case 0: n -= n_randint(state, 100); break;
        case 1: n = (n >> 1) + 2 + n_randint(state, 100); break;
        default: n -= n_randlimb(state) & (n >> 1);
    }
    if ((n & (n - 1)) == 0)
        n++;
    has = _slp_lower_has_ifma(n);
    if (bits <= 50 ? !has : (bits == 52 && has))
        flint_throw(FLINT_ERROR, "slp_lower: products of 52 bits: %d for n = %wu\n", has, n);

    gr_ctx_init_nmod(ctx, n);
    gr_ctx_init_limb(limb);
    c[0] = n_randint(state, 2) ? n - 1 - n_randint(state, 3) : 1 + n_randlimb(state) % (n - 1);
    slp_init(p, ctx);
    ap = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, ap, slp_const_z64(p, 24));
    i = slp_const_z64(p, 0);
    u = slp_const_main(p, c);
    slp_fit_length(p, 40, 40, 40);
    u = slp_broadcast(p, u, 2);
    a = slp_load_lanes(p, ap, i, 0, 2);
    b = slp_load_lanes(p, ap, i, 2, 2);
    y = slp_load_lanes(p, ap, i, 4, 2);
    r[0] = slp_mul(p, a, b);
    r[1] = slp_sqr(p, a);
    r[2] = slp_fma(p, a, b, y);
    r[3] = slp_mul(p, a, u);
    r[4] = slp_fma(p, u, b, y);
    r[5] = slp_sub(p, slp_mul(p, a, y), b);
    r[6] = slp_sub(p, a, slp_mul(p, b, y));
    v = slp_mul(p, b, b);
    r[7] = slp_add(p, a, v);
    for (k = 0; k < 8; k++)
        slp_store(p, ap, i, 8 + 2 * (int) k, r[k]);

    slp_init(q, limb);
    if (_lower(q, p, SLP_LOWER_IFMA) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
        _lower_fail(p, q, n, "products of 52 bits: not lowered");
    if ((_lower_count(q, SLP_OP_MADD52HI) != 0) != has
            || (has && _lower_count(q, SLP_OP_MULHI) + _lower_count(q, SLP_OP_MULFULL) + _lower_count(q, SLP_OP_MUL) != 0))
        _lower_fail(p, q, n, "products of 52 bits: others made");

    for (k = 0; k < 20; k++)
    {
        for (j = 0; j < 24; j++)
            x[0][j] = x[1][j] = n_randint(state, 3) ? n_randlimb(state) % n
                    : n_randint(state, 4) ? n - 1 - n_randint(state, 3) : n_randint(state, 3);
        for (j = 0; j < 2; j++)
        {
            void * args[1] = { x[j] };

            if (slp_run(NULL, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _lower_fail(p, q, n, "slp_run failed");
        }
        if (memcmp(x[0], x[1], sizeof(x[0])) != 0)
            _lower_fail(p, q, n, "wrong products of 52 bits");
    }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
}

/* Sums over loops of vectors of elements (kind 0), of two each (1), of differences (2), or
 * of products (3), modulo n = 2^bits - 59, at most 2^k
 * iterations if k is not 0: how many values are carried and loops made, and that they
 * are right for as many iterations as blocks have, and one more or less, where all terms
 * are as great as they may be.  If folds, of 8 lanes, that are added up to 2 after it: then
 * only these are reduced.  how: as for _slp_lower_nmod. */
static void
_lower_long_sums(int folds, int how)
{
    static const struct { int bits, kind, k, carried, loops; } known[] = {
        { 20, 0, 0, 1, 2 }, { 30, 0, 0, 1, 2 }, { 30, 1, 0, 1, 2 }, { 33, 0, 0, 1, 2 }, { 50, 0, 0, 1, 2 },
        { 50, 1, 0, 1, 2 }, { 50, 2, 0, 1, 2 }, { 51, 1, 0, 1, 2 }, { 52, 1, 0, 2, 2 }, { 60, 0, 0, 2, 2 },
        { 60, 1, 0, 2, 2 }, { 64, 0, 0, 2, 1 }, { 20, 3, 0, 1, 2 }, { 25, 3, 0, 1, 2 }, { 30, 3, 0, 2, 2 },
        { 32, 3, 0, 2, 2 }, { 50, 0, 13, 1, 1 }, { 50, 0, 20, 1, 2 }, { 60, 0, 20, 2, 1 }, { 30, 3, 20, 2, 1 },
        { 50, 0, 6, 1, 1 }, { 25, 3, 13, 1, 1 } };
    slong at, k, j;

    for (at = 0; at < (slong) (sizeof(known) / sizeof(*known)); at++)
    {
        int bits = known[at].bits, kind = known[at].kind;
        ulong n = (UWORD_MAX >> (64 - bits)) - 58, a[18], t;
        uint64_t res[2];
        gr_ctx_t ctx, limb;
        nmod_t mod;
        slp_t p, q;
        slp_arr ap;
        slp_val len, s, x, y;
        slp_loop l;
        ulong zero = 0;
        int lanes = folds ? 8 : 2, w;

        gr_ctx_init_nmod(ctx, n);
        gr_ctx_init_limb(limb);
        nmod_init(&mod, n);
        slp_init(p, ctx);
        slp_fit_length(p, 40, 40, 20);
        ap = slp_input(p, SLP_MAIN);
        len = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, ap, slp_const_z64(p, 18));
        if (known[at].k != 0)
            slp_assume(p, slp_le(p, len, slp_const_z64(p, INT64_C(1) << known[at].k)));
        s = folds ? slp_broadcast(p, slp_const_main(p, &zero), lanes) : slp_load_lanes(p, ap, slp_const_z64(p, 0), 0, 2);
        l = slp_loop_begin(p, len, 0, 1, 1, &s);
        x = slp_load_lanes(p, ap, slp_const_z64(p, 0), 2, lanes);
        y = slp_load_lanes(p, ap, slp_const_z64(p, 0), 10, lanes);
        x = (kind == 0) ? x : (kind == 1) ? slp_add(p, x, y) : (kind == 2) ? slp_sub(p, x, y) : slp_mul(p, x, y);
        s = slp_add(p, slp_loop_carried(l, 0), x);
        slp_loop_end(p, l, &s, &s);
        for (w = lanes / 2; w >= 2; w /= 2)
        {
            uint8_t lane[2][4];

            for (k = 0; k < w; k++)
            {
                lane[0][k] = (uint8_t) k;
                lane[1][k] = (uint8_t) (w + k);
            }
            x = slp_perm(p, s, lane[1], w);
            s = slp_add(p, slp_perm(p, s, lane[0], w), x);
        }
        slp_return2(p, slp_extract(p, s, 0), slp_extract(p, s, 1));

        slp_init(q, limb);
        if (_lower(q, p, how) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
            _lower_fail(p, q, n, "a long sum not lowered");
        if (how == SLP_LOWER_HALVES && !folds && (_lower_carried(q) != known[at].carried || _lower_count(q, SLP_OP_LOOP_END) != known[at].loops))
        {
            flint_printf("%d bits, kind %d, 2^%d: %wd carried, %wd loops\n", bits, kind, known[at].k,
                _lower_carried(q), (slong) _lower_count(q, SLP_OP_LOOP_END));
            _lower_fail(p, q, n, "a long sum carried otherwise than expected");
        }

        /* (all lanes added up before one reduction,) */
        if (how == SLP_LOWER_HALVES && folds)
            for (k = 0; k < q->nr_ins; k++)
                if ((q->ins[k].op == SLP_OP_MULHI || q->ins[k].op == SLP_OP_MULFULL || q->ins[k].op == SLP_OP_MIN)
                        && q->vals[q->ins[k].out0].lanes > 2 && (kind == 0 || kind == 3) && bits < 64 && known[at].k == 0)
                    _lower_fail(p, q, n, "a long sum reduced before its lanes are added up");

        /* (blocks leave room for terms x + y as they are; those of 2^12 iterations have none
           for n of 51 bits) */
        if (how == SLP_LOWER_HALVES && kind == 1 && bits <= 50)
        {
            int in = 0;

            for (k = 0; k < q->nr_ins && q->ins[k].op != SLP_OP_LOOP_END; k++)
            {
                in += (q->ins[k].op == SLP_OP_LOOP_BEGIN);
                if (in == 2 && q->ins[k].op == SLP_OP_MIN && q->vals[q->ins[k].out0].type == SLP_MAIN)
                    _lower_fail(p, q, n, "a term of a long sum reduced");
            }
            if (in != 2)
                _lower_fail(p, q, n, "a long sum not in blocks");
        }

        for (k = 0; k < 18; k++)
            a[k] = (kind == 2 && k >= 2 + lanes) ? 0 : n - 1;
        t = (kind == 0 || kind == 2) ? n - 1 : (kind == 1) ? nmod_add(n - 1, n - 1, mod) : 1;
        for (k = 0; k <= 15; k++)
            for (j = -1; j <= 1; j++)
            {
                int64_t m = (INT64_C(1) << k) + j;
                void * args[2] = { a, &m };
                ulong z = nmod_mul((folds ? 4 : 1) * m % n, t, mod);

                if (!folds)
                    z = nmod_add(z, n - 1, mod);
                if (known[at].k != 0 && m > (INT64_C(1) << known[at].k))
                    continue;
                if (slp_run(res, q, args, SLP_RUN_DEBUG) != GR_SUCCESS || res[0] != z || res[1] != z)
                    _lower_fail(p, q, n, "a long sum is wrong");
            }
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        gr_ctx_clear(limb);
    }
}

/* Sums of products of 52 bits, as great as they may be: nr terms one after the other, or
 * nr in each of len iterations of a loop, added or subtracted, with all elements n - 1 or
 * n - 2, or a subtracted factor 0, or a product whose low half is nearly 2^52; and more
 * elements added in the end, or if less than 0, -more before the products, which are then
 * all added, with n of 50 bits. */
static void
_lower_ifma_sum(flint_rand_t state, slong nr, slong len, int elements, int more)
{
    static const int size[6] = { 33, 47, 48, 49, 50, 51 };
    int bits = size[n_randint(state, 6)], sub = (int) n_randint(state, 3), two, j;
    ulong n = (UWORD(1) << bits) - 1 - n_randint(state, 200), x[2][8];
    gr_ctx_t ctx, limb;
    slp_t p, q;
    slp_arr ap;
    slp_val i, a, b, s;
    slp_loop l;
    slong k;

    if (n_randint(state, 3) == 0)
        n = (UWORD(1) << (bits - 1)) + 1 + n_randint(state, 200);
    while (!_slp_lower_has_ifma(n))
        n = (UWORD(1) << 50) - 1 - n_randint(state, 200);
    if (more < 0)
    {
        n = (UWORD(1) << 50) - 1 - n_randint(state, 200);
        sub = 0;
    }

    gr_ctx_init_nmod(ctx, n);
    gr_ctx_init_limb(limb);
    slp_init(p, ctx);
    ap = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, ap, slp_const_z64(p, 8));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 3 * nr + 16, 3 * nr + 16, 16);
    a = slp_load_lanes(p, ap, i, 0, 2);
    b = slp_load_lanes(p, ap, i, 2, 2);
    s = slp_load_lanes(p, ap, i, 4, 2);
    for (k = more; k < 0; k++)
        s = slp_add(p, s, a);
    if (len != 0)
    {
        l = slp_loop_begin(p, slp_const_z64(p, len), 1, 1, 1, &s);
        s = slp_loop_carried(l, 0);
    }
    for (k = 0; k < nr; k++)
    {
        int minus = (sub == 1 || (sub == 2 && n_randint(state, 2)));

        if (minus)
            s = slp_sub(p, s, slp_mul(p, a, b));
        else if (elements && n_randint(state, 4) == 0)
            s = slp_add(p, slp_add(p, s, a), slp_sqr(p, a));
        else
            s = slp_fma(p, a, b, s);
    }
    if (len != 0)
        slp_loop_end(p, l, &s, &s);
    for (k = 0; k < more; k++)
        s = slp_add(p, s, a);
    slp_store(p, ap, i, 6, s);

    slp_init(q, limb);
    if (_lower(q, p, SLP_LOWER_IFMA) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
        _lower_fail(p, q, n, "sums of products of 52 bits: not lowered");
    /* (reduced once, but for more than 4096 terms: by products of 52 bits alone, two at
       most for each term, seven to reduce them) */
    two = _lower_count(q, SLP_OP_MADD52LO) + _lower_count(q, SLP_OP_MADD52HI);
    if ((len == 0 && nr <= 4096) || (len != 0 && nr <= 32))
        if (two > 2 * (_lower_count(p, SLP_OP_MUL) + _lower_count(p, SLP_OP_FMA) + _lower_count(p, SLP_OP_SQR)) + 7
                || _lower_count(q, SLP_OP_MULFULL) + _lower_count(q, SLP_OP_MULHI) + _lower_count(q, SLP_OP_MUL) != 0)
            _lower_fail(p, q, n, "sums of products of 52 bits: more or other products");

    for (k = 0; k < 8; k++)
    {
        for (j = 0; j < 8; j++)
            x[0][j] = x[1][j] = (k == 0) ? n - 1 : (k == 1 && j / 2 == 1) ? 0 : (k == 3) ? n_randlimb(state) % n
                    : n - 1 - n_randint(state, 2);
        /* (a b = -d mod 2^52 for a small d, if there is such b < n) */
        for (j = 0; j < 40 && k >= 4; j++)
        {
            ulong u = (n - 1 - n_randint(state, n / 8)) | 1, d = 1 + j / 20, v = u, y;
            int i1;

            for (i1 = 0; i1 < 5; i1++)
                v *= 2 - u * v;
            y = (-d * v) & ((UWORD(1) << 52) - 1);
            if (u < n && y < n)
            {
                x[0][0] = x[1][0] = x[0][1] = x[1][1] = u;
                x[0][2] = x[1][2] = x[0][3] = x[1][3] = y;
                break;
            }
        }
        for (j = 0; j < 2; j++)
        {
            void * args[1] = { x[j] };

            if (slp_run(NULL, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _lower_fail(p, q, n, "slp_run failed");
        }
        if (memcmp(x[0], x[1], sizeof(x[0])) != 0)
        {
            flint_printf("%wd terms, %wd iterations, n = %wu\n", nr, len, n);
            if (nr <= 40)
                _lower_fail(p, q, n, "wrong sums of products of 52 bits");
            flint_throw(FLINT_ERROR, "slp_lower: wrong sums of products of 52 bits\n");
        }
    }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
}

/* A modulus that doubles do for, often close to an end of these. */
static ulong
_lower_doubles_modulus(flint_rand_t state)
{
    ulong n;

    do
    {
        switch (n_randint(state, 4))
        {
            case 0: n = (UWORD(1) << 50) - 1 - n_randint(state, 100); break;
            case 1: n = (UWORD(1) << 32) + n_randint(state, 100); break;
            case 2: n = (UWORD(1) << (33 + n_randint(state, 17))) + n_randint(state, 9) - 4; break;
            default: n = (n_randlimb(state) >> 14) >> n_randint(state, 17); break;
        }
    }
    while (!_slp_lower_has_doubles(n));
    return n;
}

/* The programs above over doubles: every op, on operands as for limbs, and with quotients
 * close to a half (kind 0); loops of sums (1 to 3); and random ones (4). */
static void
_lower_doubles(slp_compiler_t c, flint_rand_t state, int kind)
{
    ulong n = _lower_doubles_modulus(state), x[3], cst[3];
    slp_randtest_spec_t spec;
    gr_ctx_t ctx, dbl;
    slp_t p, q;
    slong i, j;

    gr_ctx_init_nmod(ctx, n);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
    slp_init(q, dbl);
    if (kind == 0)
    {
        _lower_operands(cst, n, state);
        _lower_every_op(p, ctx, cst[n_randint(state, 3)], n_randint(state, 200), 1 << n_randint(state, 3));
    }
    else if (kind == 1) _lower_sums(p, ctx, state);
    else if (kind == 2) _lower_wide(p, ctx, 2 + n_randint(state, 15), state);
    else if (kind == 3) _lower_halved(p, ctx, 2 + (int) n_randint(state, 7), state);
    else
    {
        slp_randtest_opts_struct o;

        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 100);
        o.edge = n_randint(state, 1001);
        o.w_op[SLP_OP_INV] = 0;
        slp_randtest_spec_init(spec);
        slp_init(p, ctx);
        slp_randtest(p, spec, state, &o);
        _slp_randtest_words(p, state);
    }

    if (_lower(q, p, 0) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
        _lower_fail(p, q, n, "doubles: not lowered");
    if (n_randint(state, 2))
    {
        slp_simplify(q, q);
        slp_dce(q, q);
    }

    for (i = 0; i < 20 && kind == 0; i++)
    {
        ulong y[2][_LOWER_OPS];
        uint64_t ret[2][2];
        void * args[4] = { NULL, x, x + 1, x + 2 };

        _lower_operands(x, n, state);
        /* (a b = (n +- 1) / 2 or so, mod n) */
        if (i % 2 && x[0] != 0 && n_gcd(x[0], n) == 1)
            x[1] = n_mulmod2(n_invmod(x[0], n), n / 2 + n_randint(state, 3), n);
        if (i % 4 == 3)
            x[2] = n - 1 - n_randint(state, 2);
        for (j = 0; j < 2; j++)
        {
            args[0] = y[j];
            if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _lower_fail(p, q, n, "doubles: slp_run failed");
        }
        for (j = 0; j < _LOWER_OPS; j++)
            if (y[0][j] != y[1][j])
            {
                flint_printf("op %wd of %wu, %wu, %wu: %wu, expected %wu\n", j, x[0], x[1], x[2], y[1][j], y[0][j]);
                _lower_fail(p, q, n, "doubles: a wrong result");
            }
        if (ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
            _lower_fail(p, q, n, "doubles: a wrong returned value");
    }
    if (kind == 0 && n_randint(state, 8) == 0)
        _lower_compile_all(c, p, NULL, state, 20);
    if (kind >= 1 && kind <= 3)
    {
        _lower_check_sums(NULL, p, q, state, 1, 0);
        _lower_check_sums(NULL, p, q, state, 0, 0);
        _lower_check_sums(n_randint(state, 8) ? NULL : c, p, q, state, 0, _LOWER_LEN);
    }
    if (kind == 4)
    {
        if (!_lower_agrees(p, q, NULL, spec, state, 5))
            _lower_fail(p, q, n, "doubles: programs disagree");
        slp_randtest_spec_clear(spec);
    }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(dbl);
}

/* Over doubles an element that is loaded and stored as it is is not converted. */
static void
_lower_doubles_copy(void)
{
    gr_ctx_t ctx, dbl;
    slp_t p, q;
    slp_arr a;
    slp_val i, x, y;

    gr_ctx_init_nmod(ctx, (UWORD(1) << 50) - 27);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
    slp_init(p, ctx);
    slp_init(q, dbl);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 8));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 8, 8, 8);
    x = slp_load_lanes(p, a, i, 0, 2);
    y = slp_load_lanes(p, a, i, 2, 2);
    slp_store(p, a, i, 4, x);
    slp_store(p, a, i, 6, slp_mul(p, x, y));
    if (_lower(q, p, 0) != SLP_SUCCESS || _lower_count(q, SLP_OP_FROM_WORD) != 2 || _lower_count(q, SLP_OP_TO_WORD) != 1)
        _lower_fail(p, q, NMOD_CTX(ctx).n, "doubles: a copy converted");
    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(dbl);
}

/* Over doubles a sum of products, and a loop that adds up some, is corrected once. */
static void
_lower_doubles_late(void)
{
    int kind, k;

    for (kind = 0; kind < 2; kind++)
    {
        gr_ctx_t ctx, dbl;
        slp_t p, q;
        slp_arr a;
        slp_val i, s, one[2];
        slp_loop l;

        gr_ctx_init_nmod(ctx, (UWORD(1) << 50) - 27);
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
        slp_init(p, ctx);
        slp_init(q, dbl);
        a = slp_input(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 16));
        i = slp_const_z64(p, 0);
        slp_fit_length(p, 40, 40, 16);
        s = slp_load(p, a, i, 0);
        if (kind == 1)
        {
            l = slp_loop_begin(p, slp_const_z64(p, 8), 1, 1, 1, &s);
            s = slp_loop_carried(l, 0);
            i = l.index;
        }
        for (k = 0; k < (kind ? 1 : 8); k++)
        {
            slp_val x = slp_load(p, a, i, k), y = slp_load(p, a, i, k + 8);

            s = (k % 3 == 2) ? slp_sub(p, s, slp_mul(p, x, y)) : slp_fma(p, x, y, s);
        }
        if (kind == 1)
        {
            one[0] = s;
            slp_loop_end(p, l, one, one + 1);
            s = one[1];
        }
        slp_return(p, s);
        if (_lower(q, p, 0) != SLP_SUCCESS || _lower_count(q, SLP_OP_SEL) != 1)
            _lower_fail(p, q, NMOD_CTX(ctx).n, "doubles: a sum not reduced late");
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        gr_ctx_clear(dbl);
    }
}

/* Loops of u copies split by SEAMs (see t-seam.c), whose count is that of the copies: one sum of
 * products goes through all copies, and one is added to by the last copy alone, from what
 * the loop carries, which is seen there too.  Nothing says then what the loop runs at most, and
 * it is not cut into blocks, over doubles or in limbs (how), where such a sum of a
 * loop without SEAMs is (u = 1). */
static void
_lower_seams(flint_rand_t state, ulong n, int dbl, int how, slong u, int lanes)
{
    ulong x[128];
    gr_ctx_t ctx, ring;
    slp_t p, q;
    slp_arr ap;
    slp_val m, uc, e, i, z, y, s[2], next[2];
    slp_loop l;
    slong j, k;
    int64_t len;

    gr_ctx_init_nmod(ctx, n);
    if (dbl)
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ring, 1, 0));
    else
        gr_ctx_init_limb(ring);
    slp_init(p, ctx);
    slp_init(q, ring);
    slp_fit_length(p, 24 + 10 * u, 40 + 20 * u, 40 + 20 * u);
    ap = slp_input(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, ap, slp_const_z64(p, 128));
    uc = slp_const_z64(p, u);
    e = slp_rem(p, slp_sub(p, uc, slp_rem(p, m, uc)), uc);
    s[0] = slp_load_lanes(p, ap, slp_const_z64(p, 0), 0, lanes);
    s[1] = slp_load_lanes(p, ap, slp_const_z64(p, 0), 2, lanes);
    l = slp_loop_begin(p, m, 0, 1, 2, s);
    s[1] = slp_loop_carried(l, 1);
    for (j = 0; j < u; j++)
    {
        if (j > 0)
        {
            next[0] = next[1] = s[1];
            slp_seam(p, l, next, s);
        }
        i = slp_add(p, slp_sub(p, slp_mul(p, slp_loop_index(l), uc), e), slp_const_z64(p, j));
        z = slp_load_lanes(p, ap, i, 0, lanes);
        y = slp_load_lanes(p, ap, i, 64, lanes);
        s[1] = slp_fma(p, z, y, s[1]);
    }
    next[0] = slp_fma(p, z, y, slp_loop_carried(l, 0));
    next[1] = s[1];
    slp_loop_end(p, l, next, s);
    for (j = 0; j < 2 && lanes > 1; j++)
        s[j] = slp_sub(p, slp_extract(p, s[j], 0), slp_extract(p, s[j], 1));
    slp_return2(p, s[0], s[1]);

    if (slp_verify(NULL, p) != SLP_SUCCESS || _lower(q, p, how) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
        _lower_fail(p, q, n, "a loop with seams not lowered");
    if (_lower_count(q, SLP_OP_SEAM) != u - 1)
        _lower_fail(p, q, n, "seams lost");
    /* (without them it is cut where sums are kept over doubles, or in halves) */
    if (n == (UWORD(1) << 50) - 27
            && _lower_count(q, SLP_OP_LOOP_END) != 1 + (u == 1 && (dbl || (how != 0 && lanes > 1))))
        _lower_fail(p, q, n, "a loop with seams cut, or one without not");

    for (len = 0; len <= 60; len++)
        for (k = 0; k < 2; k++)
        {
            uint64_t r[2][2] = { { 0, 0 }, { 0, 0 } };
            void * args[2] = { x, &len };

            for (j = 0; j < 128; j++)
                x[j] = (k == 0 && j % 2 == 0) ? n - 1 : n_randint(state, n);
            if (slp_run(r[0], p, args, SLP_RUN_DEBUG) != GR_SUCCESS || slp_run(r[1], q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _lower_fail(p, q, n, "a loop with seams: slp_run failed");
            if (r[0][0] != r[1][0] || r[0][1] != r[1][1])
                _lower_fail(p, q, n, "a loop with seams: a wrong sum");
        }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(ring);
}

/* s and a few products and terms of v[lo] to v[7], added or subtracted; s may be SLP_NONE. */
static slp_val
_lower_loose_sum(slp_t p, slp_val s, const slp_val * v, slong lo, ulong n, int lanes, flint_rand_t state)
{
    slong nr = 1 + n_randint(state, n_randint(state, 4) ? 3 : 12);

    slp_fit_length(p, 60, 60, 20);
    for ( ; nr > 0; nr--)
    {
        slp_val x = v[lo + n_randint(state, 8 - lo)], z = v[lo + n_randint(state, 8 - lo)], t;
        int kind = n_randint(state, 8);

        if (kind == 0 && s != SLP_NONE)
            t = x;
        else if (kind == 1)
        {
            t = _lower_const(p, n_randint(state, 2) ? n_randlimb(state) % n : n - 1);
            t = slp_mul(p, x, (lanes > 1) ? slp_broadcast(p, t, lanes) : t);
        }
        else if (kind == 2)
            t = slp_mul(p, x, x);
        else if (kind == 3 && s != SLP_NONE)
        {
            s = slp_fma(p, x, z, s);
            continue;
        }
        else if (kind == 4)
            /* (a sum of its own) */
            t = slp_fma(p, x, z, slp_mul(p, z, v[lo + n_randint(state, 8 - lo)]));
        else
            t = slp_mul(p, x, z);
        s = (s == SLP_NONE) ? t : n_randint(state, 3) ? slp_add(p, s, t) : slp_sub(p, s, t);
    }
    return s;
}

/* Values left below multiples of n, on limbs of w bits: programs that use each value several
 * times, in sums, products, by a loop at times that carries some, swapped, and to store;
 * on elements that are mostly 0 or n - 1.  If sums, some of them are of products, and
 * two values carried are such sums. */
static void
_lower_loose(slp_compiler_t c, flint_rand_t state, int w, int sums)
{
    /* of so many bits is n for there to be a k n above it that fits, and more */
    int e = (w == 32) ? 32 : 64, lanes = 1 << n_randint(state, 3), bits = 3 + n_randint(state, w - 4), loop, t;
    ulong n = (UWORD(1) << (bits - 1)) + n_randtest_bits(state, bits - 1) / 2, y[2][16];
    gr_ctx_t ctx, limb;
    slp_t p, q;
    slp_arr rp, ap;
    slp_val v[8], i0, len, init[4];
    slp_loop l;
    slong i, j, k, nr, lo;

    if (n_randint(state, 3) == 0)
        n = (UWORD(1) << bits) - 1 - n_randint(state, FLINT_MIN(100, UWORD(1) << (bits - 2)));
    _lower_ctx(ctx, limb, n, e, w);
    slp_init(p, ctx);
    slp_init(q, limb);
    slp_fit_length(p, 200, 300, 60);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    len = slp_scalar(p, SLP_Z64);
    if (sums && n_randint(state, 4))
        _lower_assume(p, len, (INT64_C(8) << n_randint(state, 30)) - 1, n_randint(state, 4));
    slp_arr_len(p, rp, slp_const_z64(p, 16));
    slp_arr_len(p, ap, slp_const_z64(p, 32));
    i0 = slp_const_z64(p, 0);
    for (i = 0; i < 8; i++)
        v[i] = slp_load_lanes(p, ap, i0, (int32_t) (4 * i), lanes);

    /* before the loop, in it, and after it */
    loop = n_randint(state, 2);
    for (t = 0; t <= 2 * loop; t++)
    {
        if (t == 1)
        {
            for (i = 0; i < 4; i++)
                init[i] = v[i];
            l = slp_loop_begin(p, len, 0, 1, 4, init);
            for (i = 0; i < 4; i++)
                v[i] = slp_loop_carried(l, i);
        }
        /* (v[0] and v[1] are the sums carried) */
        lo = (sums && t == 1) ? 2 : 0;
        nr = 1 + n_randint(state, sums ? 10 : loop ? 20 : 40);
        for (k = 0; k < nr; k++)
        {
            slp_val x = v[lo + n_randint(state, 8 - lo)], z = v[lo + n_randint(state, 8 - lo)], r;

            if (sums && n_randint(state, 3) == 0)
            {
                v[lo + n_randint(state, 8 - lo)] = _lower_loose_sum(p, SLP_NONE, v, lo, n, lanes, state);
                continue;
            }
            switch (n_randint(state, 12))
            {
                case 0: case 1: case 2: r = slp_add(p, x, z); break;
                case 3: case 4: case 5: r = slp_sub(p, x, z); break;
                case 6: r = slp_neg(p, x); break;
                case 7: r = slp_mul(p, x, z); break;
                case 8: r = slp_fma(p, x, z, v[lo + n_randint(state, 8 - lo)]); break;
                case 9: r = slp_mul(p, x, x); break;
                case 10: r = slp_mul_2exp(p, x, slp_const_z64(p, n_randint(state, 9))); break;
                default:
                    r = _lower_const(p, n_randint(state, 3) ? n_randlimb(state) % n : n - 1);
                    r = slp_mul(p, x, (lanes > 1) ? slp_broadcast(p, r, lanes) : r);
            }
            v[lo + n_randint(state, 8 - lo)] = r;
        }
        if (t == 1)
        {
            for (i = 0; i < 4; i++)
                init[i] = (i < lo) ? _lower_loose_sum(p, v[i], v, lo, n, lanes, state) : v[lo + n_randint(state, 4 - lo)];
            slp_loop_end(p, l, init, v);
            /* (the others are of the loop) */
            for (i = 4; i < 8; i++)
                v[i] = v[i - 4];
        }
    }
    for (i = 0; i < 4; i++)
        slp_store(p, rp, i0, (int32_t) (4 * i), v[i]);

    if (slp_verify(NULL, p) != SLP_SUCCESS || _lower(q, p, n_randint(state, 4) | (sums ? SLP_LOWER_PIECE(n_randint(state, 4)) : 0)) != SLP_SUCCESS
            || slp_verify(NULL, q) != SLP_SUCCESS)
        _lower_fail(p, q, n, "values below multiples of n: not lowered");
    for (i = 0; i < 20; i++)
    {
        _lower_elems a, z;
        uint64_t ret[2];
        int64_t m = n_randint(state, 7);
        void * args[3] = { &z, &a, &m };

        for (j = 0; j < 32; j++)
        {
            int kind = (i < 4) ? (int) (i + j * (i / 2)) % 2 : (int) n_randint(state, 4);

            _lower_set(&a, j, (kind == 0) ? n - 1 : (kind == 1) ? 0 : (kind == 2) ? n_randint(state, n) : n / 2, ctx);
        }
        for (k = 0; k < 2; k++)
        {
            for (j = 0; j < 16; j++)
                _lower_set(&z, j, 0, ctx);
            if (slp_run(ret, k ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _lower_fail(p, q, n, "values below multiples of n: slp_run failed");
            for (j = 0; j < 16; j++)
                y[k][j] = _lower_get(&z, j, ctx);
        }
        for (j = 0; j < 16; j++)
            if (y[0][j] != y[1][j])
            {
                flint_printf("element %wd: %wu, expected %wu\n", j, y[1][j], y[0][j]);
                _lower_fail(p, q, n, "values below multiples of n: a wrong result");
            }
    }

    /* and as code */
    if (n_randint(state, 20) == 0)
    {
        slp_code_t f;
        _lower_elems a, z[2];
        uint64_t ret[2];
        int64_t m = n_randint(state, 7);
        void * args[3] = { NULL, &a, &m };
        int status;

        memset(z, 0, sizeof(z));
        for (j = 0; j < 32; j++)
            _lower_set(&a, j, n_randint(state, 2) ? n - 1 : n_randint(state, n), ctx);
        slp_code_init(f);
        status = slp_compile(f, c, p, NULL);
        if (status == SLP_SUCCESS)
        {
            args[0] = z;
            GR_MUST_SUCCEED(slp_run(ret, p, args, SLP_RUN_DEBUG));
            args[0] = z + 1;
            ((_lower_boxed_fn) f->boxed)(ret, args);
            for (j = 0; j < 16; j++)
                if (_lower_get(z, j, ctx) != _lower_get(z + 1, j, ctx))
                    _lower_fail(p, q, n, "values below multiples of n: wrong code");
        }
        else if (status != SLP_ERR_UNSUPPORTED)
            _lower_fail(p, q, n, "values below multiples of n: not compiled");
        slp_code_clear(f);
    }

    slp_clear(p);
    slp_clear(q);
    gr_ctx_clear(ctx);
    gr_ctx_clear(limb);
}

/* How many corrections (SELs, on scalars) a program takes: Horner's rule by a loop, none in it
 * but one after it, if n leaves room for 2 n (n - 1) + n; a butterfly of three layers; and a
 * sum of squares of differences by a loop, none in it. */
static void
_lower_loose_count(void)
{
    int kind;

    for (kind = 0; kind < 5; kind++)
    {
        /* (62 bits leave none, and a power of 2 needs none) */
        ulong n = (kind == 1) ? (UWORD(1) << 62) - 57 : (kind == 3) ? UWORD(1) << 50 : (UWORD(1) << 60) - 93;
        static const slong most[5] = { 1, 100, 16, 0, 1 };
        gr_ctx_t ctx, limb;
        slp_t p, q;
        slp_arr ap;
        slp_val a[8], i0, x, s;
        slp_loop l;
        slong i, j, h, nr;

        _lower_ctx(ctx, limb, n, 64, 64);
        slp_init(p, ctx);
        slp_init(q, limb);
        slp_fit_length(p, 80, 100, 20);
        ap = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, ap, slp_const_z64(p, 8));
        i0 = slp_const_z64(p, 0);
        if (kind < 2)
        {
            x = slp_load(p, ap, i0, 0);
            s = slp_load(p, ap, i0, 1);
            l = slp_loop_begin(p, slp_const_z64(p, 8), 1, 1, 1, &s);
            s = slp_fma(p, slp_loop_carried(l, 0), x, slp_load(p, ap, l.index, 0));
            slp_loop_end(p, l, &s, &s);
            slp_store(p, ap, i0, 0, s);
        }
        else if (kind == 4)
        {
            s = _lower_const(p, 0);
            l = slp_loop_begin(p, slp_const_z64(p, 8), 1, 1, 1, &s);
            x = slp_sub(p, slp_load(p, ap, l.index, 0), slp_load(p, ap, i0, 1));
            s = slp_add(p, slp_loop_carried(l, 0), slp_sqr(p, x));
            slp_loop_end(p, l, &s, &s);
            slp_store(p, ap, i0, 0, s);
        }
        else
        {
            for (i = 0; i < 8; i++)
                a[i] = slp_load(p, ap, i0, (int32_t) i);
            for (h = 4; h != 0; h /= 2)
                for (i = 0; i < 8; i += 2 * h)
                    for (j = i; j < i + h; j++)
                    {
                        x = slp_sub(p, a[j], a[j + h]);
                        a[j] = slp_add(p, a[j], a[j + h]);
                        a[j + h] = slp_mul(p, x, _lower_const(p, n / 3 + j));
                    }
            for (i = 0; i < 8; i++)
                slp_store(p, ap, i0, (int32_t) i, a[i]);
        }
        if (_lower(q, p, 0) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
            _lower_fail(p, q, n, "corrections: not lowered");
        slp_simplify(q, q);
        slp_dce(q, q);
        nr = _lower_count(q, SLP_OP_SEL);
        for (i = 0, j = 0; i < q->nr_ins && (kind == 0 || kind == 4); i++)
        {
            j += (q->ins[i].op == SLP_OP_LOOP_BEGIN) - (q->ins[i].op == SLP_OP_LOOP_END);
            if (j != 0 && q->ins[i].op == SLP_OP_SEL)
                _lower_fail(p, q, n, "a correction in a loop that needs none");
        }
        if (nr > most[kind] || (kind == 1 && nr < 1))
        {
            flint_printf("kind %d: %wd corrections\n", kind, nr);
            _lower_fail(p, q, n, "more corrections than it takes");
        }
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        gr_ctx_clear(limb);
    }
}

/* Over doubles, a product added to a sum of as many elements as there is room for: with
 * what the product was rounded by it would be too much. */
static void
_lower_doubles_full(void)
{
    int nr, sub;

    for (nr = 1; nr <= 14; nr++)
        for (sub = 0; sub < 3; sub++)
        {
            ulong n = (UWORD(1) << 50) - 27, x[16];
            uint64_t ret[2][2];
            void * args[1] = { x };
            gr_ctx_t ctx, dbl;
            slp_t p, q;
            slp_arr a;
            slp_val i0, s, t;
            int k;

            gr_ctx_init_nmod(ctx, n);
            GR_MUST_SUCCEED(gr_ctx_init_dfloat(dbl, 1, 0));
            slp_init(p, ctx);
            slp_init(q, dbl);
            slp_fit_length(p, 40, 40, 0);
            a = slp_input(p, SLP_MAIN);
            slp_arr_len(p, a, slp_const_z64(p, 16));
            i0 = slp_const_z64(p, 0);
            s = slp_load(p, a, i0, 0);
            for (k = 1; k < nr; k++)
                s = slp_add(p, s, slp_load(p, a, i0, k));
            t = slp_mul(p, slp_load(p, a, i0, 14), slp_load(p, a, i0, 15));
            s = (sub == 0) ? slp_add(p, s, t) : (sub == 1) ? slp_sub(p, s, t) : slp_sub(p, t, s);
            slp_return(p, s);
            if (_lower(q, p, 0) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
                _lower_fail(p, q, n, "doubles: a full sum not lowered");
            for (k = 0; k < 16; k++)
                x[k] = n - 1 - (k == 15);
            if (slp_run(ret[0], p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || slp_run(ret[1], q, args, SLP_RUN_DEBUG) != GR_SUCCESS || ret[0][0] != ret[1][0])
                _lower_fail(p, q, n, "doubles: a full sum and a product");
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(dbl);
        }
}

/* What a loop carries in two limbs is said to carry nothing out of them, also where it
 * nearly does: with 16 products a[i]^2, 1 or 2 an iteration, and a[0], for n just below 2^62 and
 * a[i] = n - 1.  Not for a greater n, where it takes three limbs. */
static void
_lower_tight(flint_rand_t state)
{
    slong k, i;

    for (k = 0; k < 40; k++)
    {
        ulong n = (k % 4 < 2) ? (UWORD(1) << 62) - 1 - 2 * n_randint(state, 1 + k)
                              : (UWORD(1) << 62) + 1 + 2 * n_randint(state, 1 + k), x[16];
        int two = k % 2, wide = k % 4 >= 2;
        int64_t most = two ? 8 : 16, len;
        gr_ctx_t ctx, limb;
        slp_t p, q;
        slp_arr ap;
        slp_val m, s, i0;
        slp_loop l;

        _lower_ctx(ctx, limb, n, 64, 64);
        slp_init(p, ctx);
        slp_init(q, limb);
        slp_fit_length(p, 40, 40, 20);
        ap = slp_input(p, SLP_MAIN);
        m = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, ap, slp_const_z64(p, 16));
        slp_assume(p, slp_le(p, m, slp_const_z64(p, most)));
        i0 = slp_const_z64(p, 0);
        s = slp_load(p, ap, i0, 0);
        l = slp_loop_begin(p, m, 0, 1, 1, &s);
        s = slp_load(p, ap, l.index, 0);
        s = slp_fma(p, s, s, slp_loop_carried(l, 0));
        if (two)
        {
            slp_val y = slp_load(p, ap, l.index, 8);

            s = slp_fma(p, y, y, s);
        }
        slp_loop_end(p, l, &s, &s);
        slp_return(p, s);

        if (_lower(q, p, 0) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
            _lower_fail(p, q, n, "a sum near 2^128 not lowered");
        /* (the fact on m is there too) */
        if (_lower_carried(q) != (wide ? 3 : 2) || _lower_count(q, SLP_OP_ASSUME) != 1 + (wide ? 0 : 1 + two))
            _lower_fail(p, q, n, "a sum near 2^128: not the facts on its carries");
        for (len = 0; len <= most; len++)
        {
            uint64_t r[2][2] = { { 0, 0 }, { 0, 0 } };
            void * args[2] = { x, &len };

            for (i = 0; i < 16; i++)
                x[i] = n - 1;
            if (slp_run(r[0], p, args, SLP_RUN_DEBUG) != GR_SUCCESS
                    || slp_run(r[1], q, args, SLP_RUN_DEBUG) != GR_SUCCESS || r[0][0] != r[1][0])
                _lower_fail(p, q, n, "a sum near 2^128: wrong, or a fact that does not hold");
        }
        slp_clear(q);
        slp_clear(p);
        gr_ctx_clear(ctx);
        gr_ctx_clear(limb);
    }
}

TEST_FUNCTION_START(slp_lower, state)
{
#if FLINT_BITS == 64
    slp_compiler_t c;
    slong iter;
    int w, e, k0;

    slp_compiler_init(c);

    /* elements of e bits on limbs of w */
    for (k0 = 0; k0 < 3; k0++)
    {
        e = (k0 == 1) ? 64 : 32;
        w = (k0 == 0) ? 32 : 64;

        /* every op, for moduli near every bound, as slp_run has it over Z/nZ */
        for (iter = 0; iter < 3000 * flint_test_multiplier(); iter++)
        {
            ulong n = _lower_modulus(state, e), x[3], cst[3];
            _lower_elems z[3], y[2];
            uint64_t ret[2][2];
            gr_ctx_t ctx, limb;
            slp_t p, q;
            slong i, j;

            /* (one where what is left before two corrections may be n + 2^63 or
               more: for 2 % of the products of values close to n) */
            if (e == 64 && n_randint(state, 8) == 0)
                n = UWORD(7946033052280402337);
            _lower_ctx(ctx, limb, n, e, w);
            _lower_operands(cst, n, state);
            _lower_every_op(p, ctx, cst[n_randint(state, 3)], n_randint(state, 200), 1 << n_randint(state, 3));
            slp_init(q, limb);

            if (_lower(q, p, n_randint(state, 4)) != SLP_SUCCESS)
                _lower_fail(p, q, n, "not lowered");

            for (i = 0; i < 20; i++)
            {
                void * args[4] = { NULL, z, z + 1, z + 2 };

                _lower_operands(x, n, state);
                for (j = 0; j < 3; j++)
                    _lower_set(z + j, 0, x[j], ctx);
                for (j = 0; j < 2; j++)
                {
                    args[0] = y + j;
                    if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        _lower_fail(p, q, n, "slp_run failed");
                }

                /* (against products of two limbs too, as gr has its own
                   reductions) */
                if (_lower_get(y, 3, ctx) != n_mulmod2(x[0], x[1], n))
                    _lower_fail(p, q, n, "a wrong product over Z/nZ");
                for (j = 0; j < _LOWER_OPS; j++)
                    if (_lower_get(y, j, ctx) != _lower_get(y + 1, j, ctx))
                    {
                        flint_printf("op %wd of %wu, %wu, %wu: %wu, expected %wu\n",
                                j, x[0], x[1], x[2], _lower_get(y + 1, j, ctx), _lower_get(y, j, ctx));
                        _lower_fail(p, q, n, "a wrong result");
                    }
                if (ret[0][0] != ret[1][0] || ret[0][1] != ret[1][1])
                    _lower_fail(p, q, n, "a wrong returned value");
            }

            if (iter % 4 == 0)
                _lower_compile_all(c, p, NULL, state, 20);

            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* the first moduli for which c = ceil(2^64 / n) = (2^64 + e) / n does
           not do for all products: it is first wrong for the greatest, that is
           (n - 1)^2 + (n - 1), when e times it is 2^64 or more */
        {
            ulong n, nr = 0;

            for (n = (w == 64) ? 2642246 : 1626; nr < 200; n++)
            {
                ulong y;
                _lower_elems x;
                void * args[3] = { &x, &x, &x };
                gr_ctx_t ctx, limb;
                slp_t p, q;
                slp_val a, b;

                if ((w == 64) ? n_mulhi((UWORD_MAX / n + 1) * n, n * n - n) == 0
                        : ((UINT32_MAX / n + 1) * n - (UWORD(1) << 32)) * (n * n - n) < (UWORD(1) << 32))
                    continue;

                nr++;
                _lower_ctx(ctx, limb, n, e, w);
                _lower_set(&x, 0, n - 1, ctx);
                slp_init(p, ctx);
                slp_init(q, limb);
                slp_fit_length(p, 8, 8, 0);
                a = slp_scalar(p, SLP_MAIN);
                b = slp_scalar(p, SLP_MAIN);
                slp_return(p, slp_fma(p, a, b, slp_scalar(p, SLP_MAIN)));
                if (_lower(q, p, 0) != SLP_SUCCESS)
                    _lower_fail(p, q, n, "not lowered");
                GR_MUST_SUCCEED(slp_run((uint64_t *) &y, q, args, SLP_RUN_DEBUG));
                if (y != 0)
                    _lower_fail(p, q, n, "a wrong result close to n^2");
                slp_clear(p);
                slp_clear(q);
                gr_ctx_clear(ctx);
                gr_ctx_clear(limb);
            }
        }

        /* loops of sums */
        {
            slong nr_wide = 0, nr_loops = 0;

            for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
            {
                ulong n = _lower_modulus(state, e);
                slong i, k, where;
                gr_ctx_t ctx, limb;
                slp_t p, q;

                _lower_ctx(ctx, limb, n, e, w);
                _lower_sums(p, ctx, state);
                slp_init(q, limb);
                if (_lower(q, p, 0) != SLP_SUCCESS)
                    _lower_fail(p, q, n, "sums not lowered");
                if (slp_verify(&where, q) != SLP_SUCCESS)
                    _lower_fail(p, q, n, "sums lowered to an invalid program");
                for (i = 0; i < 4; i++)
                    _lower_check_sums(c, p, q, state, i == 0, 0);
                if (iter % 8 == 0)
                    _lower_compile(c, p, SLP_ARCH_X86_64, 0, NULL, state, 0, SLP_CALLS_NEVER);

                for (k = 0; k < 2; k++)
                    for (i = 0; i < (k ? q : p)->nr_ins; i++)
                        if ((k ? q : p)->ins[i].op == SLP_OP_LOOP_END)
                        {
                            nr_wide += k ? (k ? q : p)->ins[i].nr_in : -(slong) p->ins[i].nr_in;
                            nr_loops += k;
                        }
                slp_clear(p);
                slp_clear(q);
                gr_ctx_clear(ctx);
                gr_ctx_clear(limb);
            }

            /* (sums of products of 32 bits mostly fit in a limb of 64) */
            if (e == w && nr_wide < nr_loops / 4)
                TEST_FUNCTION_FAIL("%wd limbs more carried by %wd loops\n", nr_wide, nr_loops);
        }

        /* sums that just fit in 1 or 2 limbs, or do not, or that come close to
           where a reduction no longer does, with all operands n - 1 */
        for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
        {
            slong nr = 1 + n_randint(state, 40), bits;
            int loop = (int) n_randint(state, 3), sub = (int) n_randint(state, 2);
            ulong n;
            gr_ctx_t ctx, limb;
            slp_t p, q;

            /* (w, 2 w, or b + w - 2 for n of b bits, so that n nr is 2^(w - 2)) */
            bits = n_randint(state, 2) ? w : 2 * w;
            n = n_randint(state, 3) ? _lower_edge(bits, nr) : (UWORD(1) << (w - 2)) / (ulong) nr;
            /* (or b + 31, up to which two corrections may do) */
            if (w == 32 && n_randint(state, 3) == 0)
                n = (UWORD(1) << 31) / (ulong) nr;
            if (e == 32)
                n = FLINT_MIN(n, UINT32_MAX - 4);
            n += n_randint(state, 9) - 4;
            if (n < 3)
                n = 3;

            _lower_ctx(ctx, limb, n, e, w);
            _lower_one_sum(p, ctx, nr, loop, sub);
            slp_init(q, limb);
            if (_lower(q, p, 0) != SLP_SUCCESS)
                _lower_fail(p, q, n, "a sum not lowered");
            /* one reduction, for sums of products not masked */
            if ((n & (n - 1)) != 0 && _lower_count(q, SLP_OP_MULHI)
                    + _lower_count(q, SLP_OP_UDIVREM_2BY1) > 3)
                _lower_fail(p, q, n, "a sum reduced more than once");
            /* (a count at most nr is as good as one of nr) */
            if (loop == 2)
            {
                slp_t r, t;

                _lower_one_sum(r, ctx, nr, 1, sub);
                slp_init(t, limb);
                if (_lower(t, r, 0) != SLP_SUCCESS || _lower_carried(t) != _lower_carried(q))
                    _lower_fail(p, q, n, "a sum of at most nr terms carried as if it had more");
                slp_clear(r);
                slp_clear(t);
            }
            _lower_check_sums(c, p, q, state, 1, nr);
            _lower_check_sums(c, p, q, state, 0, nr);
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* the results of several loops, each nearly too great to be carried */
        for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
        {
            ulong n = n_randint(state, 2) ? (UWORD_MAX >> (64 - e)) - n_randint(state, 1000) : _lower_modulus(state, e);
            gr_ctx_t ctx, limb;
            slp_t p, q;

            _lower_ctx(ctx, limb, n, e, w);
            _lower_many_sums(p, ctx, 1 + n_randint(state, 8), state);
            slp_init(q, limb);
            if (_lower(q, p, 0) != SLP_SUCCESS)
                _lower_fail(p, q, n, "several sums not lowered");
            _lower_check_sums(c, p, q, state, 1, 0);
            _lower_check_sums(c, p, q, state, 0, 0);
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* on several lanes */
        for (iter = 0; iter < 500 * flint_test_multiplier(); iter++)
        {
            ulong n = _lower_modulus(state, e);
            gr_ctx_t ctx, limb;
            slp_t p, q;

            _lower_ctx(ctx, limb, n, e, w);
            _lower_wide(p, ctx, 2 + n_randint(state, 15), state);
            slp_init(q, limb);
            if (_lower(q, p, (iter % 2 && w == 64) ? SLP_LOWER_IFMA : 0) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
                _lower_fail(p, q, n, "lanes not lowered");
            _lower_check_sums(c, p, q, state, 1, 0);
            _lower_check_sums(c, p, q, state, 0, 0);
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* products of vectors in 52 bits: for n of 33 to 52 bits, by those alone if they do */
        for (iter = 0; iter < 3000 * flint_test_multiplier() && k0 == 1; iter++)
            _lower_ifma(state);
        for (iter = 0; iter < 1500 * flint_test_multiplier() && k0 == 1; iter++)
            _lower_ifma_sum(state, 1 + n_randint(state, 40), 0, 1, n_randint(state, 4));
        for (iter = 0; iter < 60 && k0 == 1; iter++)
            _lower_ifma_sum(state, 4093 + iter % 6, 0, iter % 5 == 0, n_randint(state, 5));
        /* (a low half of nearly 2^64, which what the high one leaves is added to) */
        for (iter = 0; iter < 10 && k0 == 1; iter++)
            _lower_ifma_sum(state, 4095, 0, 0, -3);
        /* (blocks of 2^11 iterations, 2^10 of two products, and so on) */
        for (iter = 0; iter < 200 && k0 == 1; iter++)
            _lower_ifma_sum(state, 1 + iter % 5, (iter % 2) ? 1 + n_randint(state, 5000)
                : (WORD(4096) >> n_randint(state, 3)) + 1 - (slong) n_randint(state, 3), iter % 3 == 0, 0);
        for (iter = 0; iter < 20 && k0 == 1; iter++)
            _lower_ifma_sum(state, 20 + n_randint(state, 60), 1 + n_randint(state, 400), 1, 0);

        /* one limb, below multiples of n */
        for (iter = 0; iter < 8000 * flint_test_multiplier(); iter++)
            _lower_loose(c, state, w, iter % 2);

        /* over doubles */
        for (iter = 0; iter < 5000 * flint_test_multiplier() && k0 == 1; iter++)
            _lower_doubles(c, state, (int) (iter % 5));
        if (k0 == 1)
        {
            _lower_doubles_copy();
            _lower_doubles_late();
            _lower_doubles_full();
            _lower_tight(state);
            _lower_loose_count();
            for (iter = 0; iter < 8; iter++)
                _lower_long_sums(iter % 2, ((iter & 2) ? SLP_LOWER_HALVES : 0) | ((iter & 4) ? SLP_LOWER_IFMA : 0));
            for (iter = 0; iter < 24; iter++)
            {
                static const int hows[3] = { 0, SLP_LOWER_HALVES | SLP_LOWER_PIECE(2), SLP_LOWER_HALVES | SLP_LOWER_IFMA | SLP_LOWER_PIECE(2) };

                slong u = 1 + iter % 4;
                int lanes = 1 + (iter / 4) % 2, k;

                _lower_seams(state, (UWORD(1) << 50) - 27, 1, 0, u, lanes);
                _lower_seams(state, (UWORD(1) << 50) - 27, 0, hows[iter / 8], u, lanes);
                /* (each reduction, that of 2^k too) */
                for (k = 0; k < 4; k++)
                {
                    static const ulong ns[4] = { 998244353, UWORD(1) << 50, (UWORD(1) << 62) - 57, UWORD_MAX - 58 };

                    _lower_seams(state, ns[k], 0, hows[iter / 8], u, lanes);
                }
            }
        }
        if (k0 == 1 && (_slp_lower_has_doubles(UINT32_MAX) || !_slp_lower_has_doubles((UWORD(1) << 32) + 1)
                    || !_slp_lower_has_doubles((UWORD(1) << 50) - 1) || _slp_lower_has_doubles((UWORD(1) << 50) + 1)
                    || _slp_lower_has_doubles(UWORD(1) << 40)))
            TEST_FUNCTION_FAIL("doubles: the moduli\n");

        /* on limbs of 64 bits, sums of products of halves, over blocks of a few iterations at times */
        for (iter = 0; iter < 3000 * flint_test_multiplier() && k0 == 1; iter++)
        {
            ulong n = n_randint(state, 4) ? _vec_columns_modulus(state) : _lower_modulus(state, e);
            int how = SLP_LOWER_HALVES | (int) n_randint(state, 2) | (n_randint(state, 2) ? SLP_LOWER_IFMA : 0);
            gr_ctx_t ctx, limb;
            slp_t p, q;

            if (n_randint(state, 3))
                how |= SLP_LOWER_PIECE(1 + (int) n_randint(state, 6));
            _lower_ctx(ctx, limb, n, e, w);
            _lower_halved(p, ctx, 2 + (int) n_randint(state, 7), state);
            slp_init(q, limb);
            if (_lower(q, p, how) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
                _lower_fail(p, q, n, "sums in halves not lowered");
            _lower_check_sums(NULL, p, q, state, 1, 0);
            _lower_check_sums(NULL, p, q, state, 0, 0);
            _lower_check_sums(NULL, p, q, state, 0, _LOWER_LEN);
            if (iter % 8 == 0)
                _lower_check_sums(c, p, q, state, iter % 16 == 0, 0);
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* how many values these are, and whether the loop is cut: for n of so many bits,
           and at most 2^k iterations if k is not 0 */
        for (iter = 0; iter < 14 && k0 == 1; iter++)
        {
            static const struct { int bits, k, carried, loops; } known[14] = {
                { 33, 0, 4, 2 }, { 40, 0, 4, 2 }, { 50, 0, 4, 2 }, { 54, 0, 5, 2 }, { 60, 0, 6, 2 },
                { 63, 0, 6, 2 }, { 64, 0, 6, 2 }, { 50, 12, 4, 1 }, { 50, 20, 5, 1 }, { 60, 3, 4, 1 },
                { 60, 2, 4, 1 }, { 64, 29, 6, 1 }, { 64, 40, 6, 2 }, { 63, 30, 6, 1 } };
            ulong n = (UWORD_MAX >> (64 - known[iter].bits)) - 58;
            gr_ctx_t ctx, limb;
            slp_t p, q;
            slp_arr ap;
            slp_val len, s, x;
            slp_loop l;

            _lower_ctx(ctx, limb, n, e, w);
            slp_init(p, ctx);
            slp_fit_length(p, 16, 16, 16);
            ap = slp_input(p, SLP_MAIN);
            len = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, ap, slp_const_z64(p, 4));
            if (known[iter].k != 0)
                slp_assume(p, slp_le(p, len, slp_const_z64(p, INT64_C(1) << known[iter].k)));
            s = slp_load_lanes(p, ap, slp_const_z64(p, 0), 0, 2);
            l = slp_loop_begin(p, len, 0, 1, 1, &s);
            x = slp_load_lanes(p, ap, slp_const_z64(p, 0), 2, 2);
            s = slp_fma(p, x, slp_load_lanes(p, ap, slp_const_z64(p, 0), 1, 2), slp_loop_carried(l, 0));
            slp_loop_end(p, l, &s, &s);
            slp_return(p, slp_extract(p, s, 0));
            slp_init(q, limb);
            if (_lower(q, p, SLP_LOWER_HALVES) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
                _lower_fail(p, q, n, "a sum in halves not lowered");
            if (_lower_carried(q) != known[iter].carried || _lower_count(q, SLP_OP_LOOP_END) != known[iter].loops)
            {
                flint_printf("%d bits, 2^%d: %wd carried, %wd loops\n", known[iter].bits, known[iter].k,
                    _lower_carried(q), (slong) _lower_count(q, SLP_OP_LOOP_END));
                _lower_fail(p, q, n, "a sum in halves carried otherwise than expected");
            }
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* where a fact on the trip count holds: two limbs carried, not three,
           by a loop of products modulo n of 50 bits; as the program is, and
           simplified */
        if (e == w)
        {
            /* (with 32 bits 3 limbs carried, not 4, for n > 2^31) */
            ulong n = n_nextprime(UWORD(1) << ((w == 64) ? 49 : 31), 1);
            gr_ctx_t ctx, limb;
            int k, simplify;

            _lower_ctx(ctx, limb, n, e, w);
            for (k = 0; k < 2 * _LOWER_FACTS; k++)
            {
                slp_t p, q;
                slong nr_wide;
                int used = _lower_facts(p, ctx, k / 2);

                simplify = k % 2;
                if (simplify)
                    slp_simplify(p, p);
                slp_init(q, limb);
                if (slp_verify(NULL, p) != SLP_SUCCESS || _lower(q, p, 0) != SLP_SUCCESS)
                    _lower_fail(p, q, n, "a sum with a fact not lowered");
                nr_wide = _lower_carried(q);
                if (nr_wide != ((k / 2 == 17) ? 1 : (used ? 2 : 3) + (w == 32)))
                {
                    flint_printf("fact %d, simplified %d: %wd limbs carried\n", k / 2, simplify, nr_wide);
                    _lower_fail(p, q, n, "a fact used where it does not hold, or not where it does");
                }
                slp_clear(p);
                slp_clear(q);
            }
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);

            /* but 2 for any trip count, if n < 2^31 */
            for (k = 0; k < 2 * _LOWER_FACTS && w == 32; k++)
            {
                slp_t p, q;

                n = (k % 2) ? 998244353 : UINT32_C(0x7fffffff);
                _lower_ctx(ctx, limb, n, e, w);
                _lower_facts(p, ctx, k / 2);
                slp_init(q, limb);
                if (_lower(q, p, 0) != SLP_SUCCESS || _lower_carried(q) != ((k / 2 == 17) ? 1 : 2))
                    _lower_fail(p, q, n, "a sum not folded");
                slp_clear(p);
                slp_clear(q);
                gr_ctx_clear(ctx);
                gr_ctx_clear(limb);
            }
        }

        /* sums of products of vectors, in columns or not */
        for (iter = 0; iter < 1000 * flint_test_multiplier() && k0 == 1; iter++)
        {
            ulong n = _vec_columns_modulus(state), x[2][32];
            gr_ctx_t ctx, limb;
            slp_t p, q;
            slong i, j;

            _lower_ctx(ctx, limb, n, e, w);
            _vec_columns_program(p, ctx, n, 2, state);
            slp_init(q, limb);
            if (_lower(q, p, SLP_LOWER_HALVES | n_randint(state, 2) | (iter % 2 ? SLP_LOWER_IFMA : 0)) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS)
                _lower_fail(p, q, n, "not lowered");
            for (i = 0; i < 4; i++)
            {
                for (j = 0; j < 32; j++)
                    x[0][j] = x[1][j] = (i == 0 || n_randint(state, 3) == 0) ? n - 1 - n_randint(state, 1 + i)
                        : n_randlimb(state) % n;
                for (j = 0; j < 2; j++)
                {
                    void * args[1] = { x[j] };

                    if (slp_run(NULL, j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                        _lower_fail(p, q, n, "slp_run failed");
                }
                if (memcmp(x[0], x[1], sizeof(x[0])) != 0)
                    _lower_fail(p, q, n, "wrong sums of products");
            }
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* random programs, as they are and simplified before and after; those with
           elements of 64 bits on limbs of 32 too, if they have 32 in memory */
        for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
        {
            int narrow = (e == 64 && n_randint(state, 2));
            ulong n = _lower_modulus(state, narrow ? 32 : e);
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            gr_ctx_t ctx, limb;
            slp_t p, q;
            slong where, i;
            int status, simplify = (int) n_randint(state, 2), loop = (n_randint(state, 5) == 0);

            _lower_ctx(ctx, limb, n, e, narrow ? 32 : w);
            slp_init(q, limb);
            slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
            o.nr_ins = 1 + n_randint(state, 100);
            o.edge = n_randint(state, 1001);
            o.w_op[SLP_OP_INV] = 0;
            o.nr_funcs = n_randint(state, 2) ? 0 : 1 + n_randint(state, 3);
            slp_randtest_spec_init(spec);
            slp_init(p, ctx);
            slp_randtest(p, spec, state, &o);
            _slp_randtest_words(p, state);
            for (i = 0; i < p->nr_arrs && narrow; i++)
                if (p->arrs[i].type == SLP_MAIN && _slp_arg_size(p, p->arrs[i].arg) > 4)
                    GR_MUST_SUCCEED(slp_arr_word(p, i, 32));
            _lower_compile_all(c, p, spec, state, 4);

            if (loop)
            {
                slp_t r;
                slong len = n_randint(state, 20);
                _lower_elems v[5], x;
                ulong y[2];
                void * args[2][5] = { { v, v + 1, v + 2, &len, &x }, { v + 3, v + 4, v + 2, &len, &x } };
                slp_target_struct host;
                slp_code_t f;
                slong k;

                _lower_set(&x, 0, n_randlimb(state) % n, ctx);
                for (k = 0; k < len; k++)
                {
                    _lower_set(v + 1, k, n_randlimb(state) % n, ctx);
                    _lower_set(v + 2, k, n_randlimb(state) % n, ctx);
                    _lower_set(v + 4, k, _lower_get(v + 1, k, ctx), ctx);
                }

                slp_target_host(&host);
                slp_code_init(f);
                _lower_loop(r, ctx, n_randlimb(state) % n);
                _lower_compile_all(c, r, NULL, state, 0);
                if (host.arch != SLP_ARCH_UNKNOWN)
                {
                    if (slp_compile(f, c, r, NULL) != SLP_SUCCESS)
                        _lower_fail(r, &c->work, n, "a loop not compiled");
                    GR_MUST_SUCCEED(slp_run((uint64_t *) y, r, args[0], SLP_RUN_DEBUG));
                    ((_lower_boxed_fn) f->boxed)((uint64_t *) (y + 1), args[1]);
                    if (y[0] != y[1])
                        _lower_fail(r, &c->work, n, "a loop returns another value");
                    for (k = 0; k < len; k++)
                        if (_lower_get(v, k, ctx) != _lower_get(v + 3, k, ctx)
                                || _lower_get(v + 1, k, ctx) != _lower_get(v + 4, k, ctx))
                            _lower_fail(r, &c->work, n, "a loop stores other values");
                }
                slp_code_clear(f);
                slp_clear(r);
            }

            if (simplify)
                slp_simplify(p, p);
            if (_lower(q, p, 0) != SLP_SUCCESS)
                _lower_fail(p, q, n, "not lowered");
            if ((status = slp_verify(&where, q)) != SLP_SUCCESS)
            {
                flint_printf("error %d at %wd\n", status, where);
                _lower_fail(p, q, n, "an invalid program");
            }
            if (simplify)
            {
                slp_simplify(q, q);
                slp_dce(q, q);
            }
            if (!_lower_agrees(p, q, NULL, spec, state, 5))
                _lower_fail(p, q, n, "programs disagree");

            slp_clear(p);
            slp_clear(q);
            slp_randtest_spec_clear(spec);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }

        /* the reduction chosen, by its ops: of a product, and of one by a
           constant */
        {
            /* (min tells the corrections of 32 bits apart: 1, 2, or 1 of the
               remainder of a division, that has a compare) */
            static const struct { int w; ulong n; int nr[2][7]; } t[] = {
                /*                            mul mulhi mulfull div and min lt */
                { 64, UWORD(1) << 40,       { { 1, 0, 0, 0, 1, 0, 0 }, { 1, 0, 0, 0, 1, 0, 0 } } },
                { 64, UWORD(1) << 63,       { { 1, 0, 0, 0, 1, 0, 0 }, { 1, 0, 0, 0, 1, 0, 0 } } },
                { 64, 3,                    { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 64, 2642245,              { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 64, 4294967291,           { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 64, 4294967231,           { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 64, 3000000019,           { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 64, UWORD(1099511627791), { { 1, 1, 1, 0, 0, 0, 0 }, { 2, 1, 0, 0, 0, 0, 0 } } },
                { 64, (UWORD(1) << 62) - 57, { { 1, 1, 1, 0, 0, 0, 0 }, { 2, 1, 0, 0, 0, 0, 0 } } },
                { 64, (UWORD(1) << 62) + 135, { { 0, 0, 1, 1, 0, 0, 0 }, { 2, 1, 0, 0, 0, 0, 0 } } },
                { 64, UWORD_MAX - 58,       { { 0, 0, 1, 1, 0, 0, 0 }, { 0, 0, 1, 1, 0, 0, 0 } } },
                { 32, UWORD(1) << 20,       { { 1, 0, 0, 0, 1, 0, 0 }, { 1, 0, 0, 0, 1, 0, 0 } } },
                { 32, UWORD(1) << 31,       { { 1, 0, 0, 0, 1, 0, 0 }, { 1, 0, 0, 0, 1, 0, 0 } } },
                { 32, 3,                    { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 32, 1625,                 { { 2, 1, 0, 0, 0, 0, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 32, 65521,                { { 2, 1, 0, 0, 0, 1, 0 }, { 1, 1, 0, 0, 0, 0, 0 } } },
                { 32, 100003,               { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 998244353,            { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 2013265921,           { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 2130706433,           { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 2147483647,           { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 1100000009,           { { 1, 1, 1, 0, 0, 1, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 1610000009,           { { 1, 1, 1, 0, 0, 2, 0 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 2141229601,           { { 1, 0, 2, 0, 0, 1, 1 }, { 2, 1, 0, 0, 0, 1, 0 } } },
                { 32, 4294967291,           { { 1, 0, 2, 0, 0, 1, 1 }, { 1, 0, 2, 0, 0, 1, 1 } } },
            };
            static const slp_op_t op[7] = { SLP_OP_MUL, SLP_OP_MULHI, SLP_OP_MULFULL,
                                            SLP_OP_UDIVREM_2BY1, SLP_OP_AND, SLP_OP_MIN, SLP_OP_LT };
            slong i, j, k;

            for (i = 0; i < (slong) (sizeof(t) / sizeof(t[0])); i++)
                for (j = 0; j < 2 && t[i].w == w && (t[i].n >> (e - 1)) <= 1; j++)
                {
                    /* (about 0.618 n: for constants such as n - 2 and these n, close
                       to powers of 2, the first way may do beyond 2^32) */
                    ulong cst = n_mulhi(t[i].n, UWORD(0x9e3779b97f4a7c15));
                    gr_ctx_t ctx, limb;
                    slp_t p, q;
                    slp_val a, b;

                    _lower_ctx(ctx, limb, t[i].n, e, w);
                    slp_init(p, ctx);
                    slp_init(q, limb);
                    slp_fit_length(p, 8, 8, 0);
                    a = slp_scalar(p, SLP_MAIN);
                    b = slp_scalar(p, SLP_MAIN);
                    slp_return(p, slp_mul(p, a, j ? _lower_const(p, cst) : b));
                    if (_lower(q, p, 0) != SLP_SUCCESS)
                        _lower_fail(p, q, t[i].n, "not lowered");
                    for (k = 0; k < 7; k++)
                        if (_lower_count(q, op[k]) != t[i].nr[j][k])
                            _lower_fail(p, q, t[i].n, "another reduction");
                    slp_clear(p);
                    slp_clear(q);
                    gr_ctx_clear(ctx);
                    gr_ctx_clear(limb);
                }
        }

        /* what has no lowered form */
        {
            int i;

            for (i = 0; i < 4; i++)
            {
                gr_ctx_t ctx, limb;
                slp_t p, q;
                slp_val a, k;

                _lower_ctx(ctx, limb, 10, e, w);
                slp_init(p, ctx);
                slp_init(q, limb);
                slp_fit_length(p, 8, 8, 0);
                a = slp_scalar(p, SLP_MAIN);
                k = slp_scalar(p, SLP_Z64);
                slp_return(p, (i == 0) ? slp_inv(p, a)
                            : (i == 1) ? slp_mul_2exp(p, a, k)
                            : (i == 2) ? slp_div_2exp(p, a, k)
                            /* (2 has no inverse) */
                            : slp_div_2exp(p, a, slp_const_z64(p, 1)));
                if (_lower(q, p, 0) != SLP_ERR_UNSUPPORTED)
                    _lower_fail(p, q, 10, "lowered");
                {
                    slp_code_t f;

                    slp_code_init(f);
                    if (slp_compile(f, c, p, NULL) != SLP_ERR_UNSUPPORTED)
                        _lower_fail(p, q, 10, "compiled");
                    slp_code_clear(f);
                }
                slp_clear(p);
                slp_clear(q);
                gr_ctx_clear(ctx);
                gr_ctx_clear(limb);
            }
        }

        /* but an inverse that is folded */
        {
            gr_ctx_t ctx, limb;
            slp_t p;

            _lower_ctx(ctx, limb, 10, e, w);
            slp_init(p, ctx);
            slp_fit_length(p, 8, 8, 0);
            slp_return(p, slp_mul(p, slp_scalar(p, SLP_MAIN), slp_inv(p, _lower_const(p, 7))));
            _lower_compile_all(c, p, NULL, state, 0);
            slp_clear(p);
            gr_ctx_clear(ctx);
            gr_ctx_clear(limb);
        }
    }

    slp_compiler_clear(c);
    TEST_FUNCTION_END(state);
#else
    TEST_FUNCTION_END_SKIPPED(state);
#endif
}
