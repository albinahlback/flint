/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "test_helpers.h"
#include "mpn_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"
#include "../jit.h"

typedef void (* _mpn_boxed_fn)(uint64_t *, void * const *);

/* n of k limbs, often where a reduction is most easily wrong */
static void
_mpn_modulus(fmpz_t n, flint_rand_t state, slong k)
{
    slong lo = 64 * (k - 1), b = lo + 1 + n_randint(state, 64);

    do
    {
        if (n_randint(state, 4) == 0)
            b = n_randint(state, 2) ? 64 * k : lo + 1;
        fmpz_one(n);
        fmpz_mul_2exp(n, n, b);
        switch (n_randint(state, 5))
        {
            /* a power of 2, or close to one on either side */
            case 0: fmpz_fdiv_q_2exp(n, n, 1); break;
            case 1: fmpz_sub_ui(n, n, n_randtest_not_zero(state)); break;
            case 2:
                fmpz_fdiv_q_2exp(n, n, 1);
                fmpz_add_ui(n, n, n_randtest(state));
                break;
            case 3: fmpz_randtest_unsigned(n, state, b); break;
            default: fmpz_randbits_unsigned(n, state, b);
        }
    }
    while ((slong) fmpz_size(n) != k);
}

/* An element, often one of the least, the greatest, or those about n / 2. */
static void
_mpn_elem(ulong * x, flint_rand_t state, gr_ctx_t ctx)
{
    slong k = MPN_MOD_CTX_NLIMBS(ctx);
    fmpz_t t, n;

    fmpz_init(t);
    fmpz_init(n);
    fmpz_set_ui_array(n, MPN_MOD_CTX_MODULUS(ctx), k);
    switch (n_randint(state, 5))
    {
        case 0: fmpz_set_ui(t, n_randint(state, 3)); break;
        case 1: fmpz_sub_ui(t, n, 1 + n_randint(state, 3)); break;
        case 2:
            fmpz_fdiv_q_2exp(t, n, 1);
            fmpz_add_ui(t, t, n_randint(state, 2));
            break;
        case 3: fmpz_randtest_mod(t, state, n); break;
        default: fmpz_randm(t, state, n);
    }
    fmpz_get_ui_array(x, k, t);
    fmpz_clear(t);
    fmpz_clear(n);
}

/* The arguments of p, for p lowered: a pointer to each limb of a scalar. */
static void
_mpn_args(void ** r, const slp_t p, void * const * args, slong k)
{
    slong i, j;

    for (i = 0; i < p->nr_args; i++)
        if (p->args[i].is_array || p->vals[p->args[i].idx].type != SLP_MAIN)
            *r++ = args[i];
        else
            for (j = 0; j < k; j++)
                *r++ = (ulong *) args[i] + j;
}

static void
_mpn_fail(const slp_t p, const slp_t q, gr_ctx_t ctx, const char * what)
{
    slong k;

    flint_printf("n =");
    for (k = 0; k < MPN_MOD_CTX_NLIMBS(ctx); k++)
        flint_printf(" %016wx", MPN_MOD_CTX_MODULUS(ctx)[k]);
    flint_printf("\np:\n");
    slp_print(p);
    if (q != NULL)
    {
        flint_printf("q:\n");
        slp_print(q);
    }
    flint_throw(FLINT_ERROR, "slp_lower_mpn: %s\n", what);
}

/* q and, where there is a JIT, f set to p lowered and compiled; whether there is a f.  *redc says whether
 * to do so in Montgomery's form, and is set to 0 if p has none.  If it is, some of the arrays of p may be
 * put in that form. */
static int
_mpn_lower(slp_t q, slp_code_t f, slp_compiler_t c, slp_t p, slp_calls_t calls, int * redc, slp_arena_ptr a,
        flint_rand_t state)
{
    slp_opts_struct o = { NULL, 0 };
    slong where;
    int status, flags = (calls == SLP_CALLS_ALWAYS) ? SLP_MPN_CALLS : 0;

    if (*redc && !(MPN_MOD_CTX_MODULUS(p->ctx)[0] & 1))
    {
        _slp_arena_reset(a);
        if (_slp_lower_mpn_mod(q, p, flags | SLP_MPN_REDC, a) != SLP_ERR_UNSUPPORTED)
            _mpn_fail(p, q, p->ctx, "Montgomery's form");
        _slp_reset(q, q->ctx);
        *redc = 0;
    }
    if (*redc && n_randint(state, 2))
    {
        _slp_randtest_words(p, state);
        _slp_arena_reset(a);
        if (_slp_has_form(p) && _slp_lower_mpn_mod(q, p, flags, a) != SLP_ERR_UNSUPPORTED)
            _mpn_fail(p, q, p->ctx, "Montgomery's form in arrays");
        _slp_reset(q, q->ctx);
    }
    _slp_arena_reset(a);
    if (_slp_lower_mpn_mod(q, p, flags | (*redc ? SLP_MPN_REDC : 0), a) != SLP_SUCCESS)
        _mpn_fail(p, NULL, p->ctx, "not lowered");
    status = slp_verify(&where, q);
    if (status != SLP_SUCCESS)
    {
        flint_printf("error %d at %wd\n", status, where);
        _mpn_fail(p, q, p->ctx, "not valid");
    }
    memset(&o, 0, sizeof(o));
    o.calls = calls;
    /* (q, as slp_compile may choose the other) */
    status = slp_compile(f, c, (*redc && !(_slp_has_form(p) && n_randint(state, 2))) ? q : p, &o);
    if (status != SLP_SUCCESS && c->host.arch != SLP_ARCH_UNKNOWN)
        _mpn_fail(p, q, p->ctx, "not compiled");
    return status == SLP_SUCCESS;
}

#define MPN_OPS 19

/* Every op, on operands a, b, c, scalars or loaded, and with the constant w. */
static void
_mpn_every_op(slp_t p, gr_ctx_t ctx, const ulong * w, slong e, int scalars)
{
    slp_arr rp, ap = 0;
    slp_val a, b, c, v, z, r[MPN_OPS];
    slong i;

    slp_init(p, ctx);
    slp_fit_length(p, 80, 80, 0);
    rp = slp_output(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, MPN_OPS));
    z = slp_const_z64(p, 0);
    if (scalars)
    {
        a = slp_scalar(p, SLP_MAIN);
        b = slp_scalar(p, SLP_MAIN);
        c = slp_scalar(p, SLP_MAIN);
    }
    else
    {
        ap = slp_input(p, SLP_MAIN);
        slp_arr_len(p, ap, slp_const_z64(p, 3));
        a = slp_load(p, ap, z, 0);
        b = slp_load(p, ap, z, 1);
        c = slp_load(p, ap, z, 2);
    }
    v = slp_const_main(p, w);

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
    r[11] = slp_mul_2exp(p, a, slp_const_z64(p, e));
    r[12] = (MPN_MOD_CTX_MODULUS(ctx)[0] & 1) ? slp_div_2exp(p, a, slp_const_z64(p, e)) : slp_sqr(p, c);
    r[13] = slp_sel(p, slp_eq(p, a, b), c, a);
    r[14] = slp_sel(p, slp_ne(p, b, c), c, b);
    r[15] = slp_fma(p, r[3], r[1], r[2]);
    r[16] = slp_fma(p, a, a, a);
    r[17] = slp_sub(p, b, a);
    r[18] = slp_add(p, a, a);
    for (i = 0; i < MPN_OPS; i++)
        slp_store(p, rp, z, (int32_t) i, r[i]);
}

#define MPN_SUMS 24

/* Products and sums of three inputs, and of one another, some of them stored: r[i] is of a random
 * op and random operands. */
static slong
_mpn_sums(slp_t p, gr_ctx_t ctx, flint_rand_t state)
{
    slp_arr rp, ap;
    slp_val r[MPN_SUMS + 3], z;
    slong i, nr = 0;

    slp_init(p, ctx);
    slp_fit_length(p, 80, 80, 0);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, MPN_SUMS));
    slp_arr_len(p, ap, slp_const_z64(p, 3));
    z = slp_const_z64(p, 0);
    for (i = 0; i < 3; i++)
        r[i] = slp_load(p, ap, z, (int32_t) i);
    for (; i < MPN_SUMS + 3; i++)
    {
        slp_val a = r[n_randint(state, i)], b = r[n_randint(state, i)], c = r[i - 1 - n_randint(state, FLINT_MIN(i, 4))];

        switch (n_randint(state, 8))
        {
            case 0: case 1: r[i] = slp_mul(p, a, b); break;
            case 2: r[i] = slp_fma(p, a, b, c); break;
            case 3: r[i] = slp_neg(p, c); break;
            case 4: case 5: r[i] = slp_sub(p, c, a); break;
            case 6: r[i] = slp_sub(p, a, c); break;
            default: r[i] = slp_add(p, c, a);
        }
        if (n_randint(state, 5) == 0 || i == MPN_SUMS + 2)
            slp_store(p, rp, z, (int32_t) nr++, r[i]);
    }
    return nr;
}

#define MPN_LOOPS 12

/* Sums carried by a loop over n, an argument or (if len >= 0) that constant, of a kind:
 * returns whether nothing should be reduced in the loop.
 *
 *   0: a dot product, 1: that taken from an input, 2: a sum of elements, 3: that of their
 *   negatives and of products by a constant, 4: a complex dot product, two sums, 5: a sum from an
 *   input, that is also a factor after the loop, 6: a loop in a loop, with one sum through
 *   both, 7: the sum of dot products each from 0, 8: a sum that is stored in each iteration,
 *   9: x -> a - x, 10: Horner's rule, 11: two sums that change places */
static int
_mpn_loop(slp_t p, gr_ctx_t ctx, int kind, slong len)
{
    static const int late[MPN_LOOPS] = { 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 };
    slp_arr rp, ap, bp;
    slp_val n, z, x, y, i, s[2], t[2], c0;
    slp_loop l, l2;
    ulong w[MPN_MOD_MAX_LIMBS];

    slp_init(p, ctx);
    slp_fit_length(p, 100, 100, 40);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    bp = slp_input(p, SLP_MAIN);
    n = (len >= 0) ? slp_const_z64(p, len) : slp_scalar(p, SLP_Z64);
    slp_arr_len(p, rp, slp_const_z64(p, 2));
    slp_arr_len(p, ap, slp_const_z64(p, 16));
    slp_arr_len(p, bp, slp_const_z64(p, 16));
    z = slp_const_z64(p, 0);
    GR_MUST_SUCCEED(gr_zero(w, ctx));
    c0 = slp_const_main(p, w);
    GR_MUST_SUCCEED(gr_set_si(w, -3, ctx));

    s[0] = (kind == 1 || kind == 5 || kind >= 9) ? slp_load(p, ap, z, 15) : c0;
    s[1] = (kind == 11) ? slp_load(p, bp, z, 15) : c0;
    l = slp_loop_begin(p, n, 0, 1, (kind == 4 || kind == 11) ? 2 : 1, s);
    i = slp_loop_index(l);
    s[0] = slp_loop_carried(l, 0);
    x = slp_load(p, ap, i, 0);
    y = slp_load(p, bp, i, 0);
    switch (kind)
    {
        case 0: case 5: t[0] = slp_fma(p, x, y, s[0]); break;
        case 1: t[0] = slp_sub(p, s[0], slp_mul(p, x, y)); break;
        case 2: t[0] = slp_add(p, x, s[0]); break;
        case 3: t[0] = slp_add(p, slp_sub(p, slp_neg(p, x), y), slp_fma(p, y, slp_const_main(p, w), s[0])); break;
        case 4:
        {
            slp_val u = slp_load(p, ap, i, 8), v = slp_load(p, bp, i, 8);

            s[1] = slp_loop_carried(l, 1);
            t[0] = slp_add(p, s[0], slp_sub(p, slp_mul(p, x, y), slp_mul(p, u, v)));
            t[1] = slp_fma(p, x, v, slp_fma(p, u, y, s[1]));
            break;
        }
        case 6: case 7:
            t[0] = (kind == 6) ? s[0] : c0;
            l2 = slp_loop_begin(p, slp_const_z64(p, 5), 5, 5, 1, t);
            t[0] = slp_fma(p, x, slp_load(p, bp, slp_loop_index(l2), 3), slp_loop_carried(l2, 0));
            slp_loop_end(p, l2, t, t);
            if (kind == 7)
                t[0] = slp_add(p, t[0], s[0]);
            break;
        case 8:
            t[0] = slp_fma(p, x, y, s[0]);
            slp_store(p, rp, z, 1, t[0]);
            break;
        case 9: t[0] = slp_sub(p, slp_mul(p, x, y), s[0]); break;
        case 10: t[0] = slp_fma(p, s[0], y, x); break;
        default:
            t[0] = slp_fma(p, x, y, slp_loop_carried(l, 1));
            t[1] = slp_sub(p, s[0], x);
    }
    slp_loop_end(p, l, t, s);
    slp_store(p, rp, z, 0, (kind == 5) ? slp_mul(p, s[0], slp_load(p, bp, z, 1)) : s[0]);
    if (kind == 4 || kind == 11)
        slp_store(p, rp, z, 1, s[1]);
    else if (kind != 8)
        slp_store(p, rp, z, 1, slp_neg(p, s[0]));
    return late[kind];
}

/* The high products in the loops of q, which reductions have, and products there have not. */
static slong
_mpn_high_in_loops(const slp_t q)
{
    slong ix, nr = 0;
    int depth = 0;

    for (ix = 0; ix < q->nr_ins; ix++)
    {
        depth += (q->ins[ix].op == SLP_OP_LOOP_BEGIN) - (q->ins[ix].op == SLP_OP_LOOP_END);
        nr += (depth > 0 && q->ins[ix].op == SLP_OP_MULHI);
    }
    return nr;
}

/* The products of limbs in q, not in its functions. */
static slong
_mpn_count(slp_srcptr q)
{
    slong ix, nr = 0;

    for (ix = 0; ix < q->nr_ins; ix++)
        nr += (q->ins[ix].op == SLP_OP_MULFULL || q->ins[ix].op == SLP_OP_MULHI || q->ins[ix].op == SLP_OP_MUL)
            && q->vals[q->ins[ix].out0].type == SLP_MAIN;
    return nr;
}

/* With n of 4 limbs: f(a, b) = (a b, a b - a), and a program that calls it three times and either adds
 * the results up or uses each one as a factor.  What f returns is to be reduced after the sums in the
 * former, and in f in the latter: by a function for all six if calls. */
static void
_mpn_test_results(gr_ctx_t ctx, slp_t q, slp_arena_ptr a, int factors, int calls)
{
    slp_t p;
    slp_ptr g;
    slp_arr rp, ap;
    slp_val z, x[4], r[2], s[2];
    slp_func f;
    slong c[2], nr;
    int i;

    slp_init(p, ctx);
    f = slp_func_new(p);
    g = slp_func_body(p, f);
    slp_fit_length(g, 10, 10, 0);
    x[0] = slp_scalar(g, SLP_MAIN);
    x[1] = slp_scalar(g, SLP_MAIN);
    r[0] = slp_mul(g, x[0], x[1]);
    r[1] = slp_sub(g, r[0], x[0]);
    slp_return_n(g, r, 2);

    slp_fit_length(p, 40, 40, 10);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 2));
    slp_arr_len(p, ap, slp_const_z64(p, 4));
    z = slp_const_z64(p, 0);
    for (i = 0; i < 4; i++)
        x[i] = slp_load(p, ap, z, i);
    slp_call(p, s, f, x);
    for (i = 1; i < 3; i++)
    {
        slp_call(p, r, f, x + i);
        s[0] = factors ? slp_mul(p, s[0], r[0]) : slp_add(p, s[0], r[0]);
        s[1] = factors ? slp_mul(p, s[1], r[1]) : slp_sub(p, s[1], r[1]);
    }
    slp_store(p, rp, z, 0, s[0]);
    slp_store(p, rp, z, 1, s[1]);

    _slp_arena_reset(a);
    if (_slp_lower_mpn_mod(q, p, calls, a) != SLP_SUCCESS)
        _mpn_fail(p, NULL, ctx, "not lowered");
    if (calls)
    {
        if (q->funcs->nr != 2 || _mpn_count(q) != 4 * 16 || _mpn_count(slp_func_body(q, 1)) != 16
                || _mpn_count(slp_func_body(q, 0)) > 30 || _mpn_count(slp_func_body(q, 0)) == 0)
            _mpn_fail(p, q, ctx, "reductions as functions");
        slp_clear(p);
        return;
    }
    c[0] = _mpn_count(q);
    c[1] = _mpn_count(slp_func_body(q, f));
    nr = _slp_returned(NULL, slp_func_body(q, f));
    if (factors ? (c[0] > 4 * (16 + 30) || c[1] <= 16 || nr != 8) : (c[0] == 0 || c[0] > 2 * 30 || c[1] != 16 || nr <= 8))
    {
        flint_printf("%wd and %wd products of limbs, %wd limbs returned, factors %d\n", c[0], c[1], nr, factors);
        _mpn_fail(p, q, ctx, "results of functions");
    }
    slp_clear(p);
}

/* The products of limbs in this lowered: if uses is 0, the product of two elements of F_p^2, by
 * four products, which should be reduced as two sums; else a product that is a term of so many
 * sums, which should be reduced itself, once.  The arrays are in the form given. */
static slong
_mpn_count_fp2(gr_ctx_t ctx, slp_t q, slp_arena_ptr a, int uses, int flags, int form)
{
    slp_t p;
    slp_arr rp, ap;
    slp_val z, x[4], u, v;
    slong nr;
    int i;

    slp_init(p, ctx);
    slp_fit_length(p, 80, 80, 0);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 8));
    slp_arr_len(p, ap, slp_const_z64(p, 4));
    z = slp_const_z64(p, 0);
    for (i = 0; i < 4; i++)
        x[i] = slp_load(p, ap, z, i);
    if (uses == 0)
    {
        slp_store(p, rp, z, 0, slp_sub(p, slp_mul(p, x[0], x[2]), slp_mul(p, x[1], x[3])));
        slp_store(p, rp, z, 1, slp_fma(p, x[0], x[3], slp_mul(p, x[1], x[2])));
    }
    else
    {
        u = slp_mul(p, x[0], x[1]);
        for (i = 0; i < uses; i++)
        {
            v = slp_add(p, u, x[i % 4]);
            slp_store(p, rp, z, i, (i < 4) ? v : slp_neg(p, v));
        }
    }
    p->args[0].form = p->args[1].form = form;
    _slp_arena_reset(a);
    if (_slp_lower_mpn_mod(q, p, flags, a) != SLP_SUCCESS)
        _mpn_fail(p, NULL, ctx, "not lowered");
    nr = _mpn_count(q);
    slp_clear(p);
    return nr;
}

/* Appends nr sums and products, or only sums, to p, of the values v, of which there are *nv, and more after that,
 * and at most calls calls of functions f < nf, of na[f] arguments and nr_ret[f] results. */
static void
_mpn_rand(slp_t p, flint_rand_t state, slp_val * v, slong * nv, slong nr, const slong * na, const slong * nr_ret,
        slong nf, slong calls, int sums)
{
    slong k, j, f;

    for (k = 0; k < nr; k++)
    {
        slp_val a[140], x[3], r;

        /* (often one of the last few) */
        for (j = 0; j < 3; j++)
            x[j] = v[n_randint(state, 2) ? *nv - 1 - (slong) n_randint(state, FLINT_MIN(*nv, 5)) : (slong) n_randint(state, *nv)];
        slp_fit_length(p, 2, 140, 141);
        if (calls > 0 && nf > 0 && n_randint(state, 6) == 0)
        {
            f = n_randint(state, nf);
            for (j = 0; j < na[f]; j++)
                a[j] = v[n_randint(state, *nv)];
            slp_call(p, v + *nv, (slp_func) f, a);
            *nv += nr_ret[f];
            calls--;
            continue;
        }
        switch (sums ? 5 + (int) n_randint(state, 3) : (int) n_randint(state, 9))
        {
            case 0: r = slp_mul(p, x[0], x[1]); break;
            /* (of fewer limbs than other products) */
            case 8: r = slp_mul_2exp(p, x[0], slp_const_z64(p, n_randint(state, 70))); break;
            case 1: r = slp_fma(p, x[0], x[1], x[2]); break;
            case 7: r = slp_neg(p, x[0]); break;
            case 3: r = slp_sel(p, slp_eq(p, x[0], x[1]), x[1], x[2]); break;
            case 4: case 5: r = slp_sub(p, x[0], x[1]); break;
            default: r = slp_add(p, x[0], x[1]); /* (2, 6) */
        }
        v[(*nv)++] = r;
    }
}

/* f(x, y) = x + y, f(f(a b, c d), a c): what f is given and returns is to be reduced once, after all. */
static void
_mpn_test_arguments(gr_ctx_t ctx, slp_t q, slp_arena_ptr a)
{
    slp_t p;
    slp_ptr g;
    slp_arr rp, ap;
    slp_val z, x[4], u[2];
    slp_func f;
    int i;

    slp_init(p, ctx);
    f = slp_func_new(p);
    g = slp_func_body(p, f);
    slp_fit_length(g, 10, 10, 0);
    x[0] = slp_scalar(g, SLP_MAIN);
    x[1] = slp_scalar(g, SLP_MAIN);
    x[0] = slp_add(g, x[0], x[1]);
    slp_return_n(g, x, 1);

    slp_fit_length(p, 40, 40, 10);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    slp_arr_len(p, ap, slp_const_z64(p, 4));
    z = slp_const_z64(p, 0);
    for (i = 0; i < 4; i++)
        x[i] = slp_load(p, ap, z, i);
    u[0] = slp_mul(p, x[0], x[1]);
    u[1] = slp_mul(p, x[2], x[3]);
    slp_call(p, u, f, u);
    u[1] = slp_mul(p, x[0], x[2]);
    slp_call(p, u, f, u);
    slp_store(p, rp, z, 0, u[0]);

    _slp_arena_reset(a);
    if (_slp_lower_mpn_mod(q, p, 0, a) != SLP_SUCCESS)
        _mpn_fail(p, NULL, ctx, "not lowered");
    if (_mpn_count(q) <= 3 * 16 || _mpn_count(q) > 3 * 16 + 30 || _mpn_count(slp_func_body(q, f)) != 0
            || slp_func_body(q, f)->nr_args <= 8)
        _mpn_fail(p, q, ctx, "arguments of functions");
    slp_clear(p);
}

/* Wide arguments of far different ranges, the greatest first, for functions whose own sums are to be
 * right for all of them:
 *
 *     g(x, y) = x + y,  f(x, y, e) = ((c + g(x, y) + e^2)^2, (g(x, y) + e^2)^2),
 *
 * with c = y + 5 e made by a loop,
 *
 * and a sum that a loop carries, given in the loop to another function as g (as it bars that
 * argument). */
static void
_mpn_test_ranges(flint_rand_t state, slp_compiler_t comp, gr_ctx_t limb, slp_arena_ptr arena)
{
    slong iter;

    for (iter = 0; iter < 40 * flint_test_multiplier(); iter++)
    {
        slong k = 2 + n_randint(state, 5), i, run;
        ulong x[2 * MPN_MOD_MAX_LIMBS], r[3][7 * MPN_MOD_MAX_LIMBS];
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_ptr h;
        slp_code_t code;
        slp_arr rp, ap;
        slp_val z, a, b, u, v, w[3], c[2], t;
        slp_func f, g[4];
        slp_loop l;
        int jit, calls, y, redc = n_randint(state, 2);

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        slp_init(p, ctx);
        for (i = 0; i < 4; i++)
        {
            g[i] = slp_func_new(p);
            h = slp_func_body(p, g[i]);
            slp_fit_length(h, 10, 10, 10);
            a = slp_scalar(h, SLP_MAIN);
            b = slp_scalar(h, SLP_MAIN);
            w[0] = slp_add(h, a, b);
            slp_return_n(h, w, 1);
        }

        f = slp_func_new(p);
        h = slp_func_body(p, f);
        slp_fit_length(h, 20, 20, 20);
        w[0] = slp_scalar(h, SLP_MAIN);
        w[1] = slp_scalar(h, SLP_MAIN);
        w[2] = slp_scalar(h, SLP_MAIN);
        l = slp_loop_begin(h, slp_const_z64(h, 5), 0, 1, 1, w + 1);
        t = slp_add(h, slp_loop_carried(l, 0), w[2]);
        slp_loop_end(h, l, &t, &u);
        slp_call(h, &v, g[0], w);
        /* (there is something to reduce in any case) */
        u = slp_fma(h, w[2], w[2], slp_add(h, u, v));
        v = slp_fma(h, w[2], w[2], v);
        c[0] = slp_mul(h, u, u);
        c[1] = slp_mul(h, v, v);
        slp_return_n(h, c, 2);

        slp_fit_length(p, 60, 60, 30);
        rp = slp_output(p, SLP_MAIN);
        ap = slp_input(p, SLP_MAIN);
        slp_arr_len(p, rp, slp_const_z64(p, 7));
        slp_arr_len(p, ap, slp_const_z64(p, 2));
        z = slp_const_z64(p, 0);
        a = slp_load(p, ap, z, 0);
        b = slp_load(p, ap, z, 1);
        u = slp_mul(p, a, b);
        for (i = 0; i < 8; i++)
            u = slp_add(p, u, u);
        w[0] = u;
        w[1] = slp_add(p, u, a);
        w[2] = b;
        slp_call(p, c, f, w);
        slp_store(p, rp, z, 0, c[0]);
        slp_store(p, rp, z, 3, c[1]);
        w[0] = a;
        w[1] = b;
        slp_call(p, c, f, w);
        slp_store(p, rp, z, 1, c[0]);
        slp_store(p, rp, z, 4, c[1]);

        /* c0 += a b, c1 += b g(c0, a), 50 times */
        w[0] = a;
        w[1] = b;
        l = slp_loop_begin(p, slp_const_z64(p, 50), 0, 1, 2, w);
        c[0] = slp_fma(p, a, b, slp_loop_carried(l, 0));
        w[0] = c[0];
        w[1] = a;
        slp_call(p, &v, g[1], w);
        c[1] = slp_fma(p, v, b, slp_loop_carried(l, 1));
        slp_loop_end(p, l, c, w);
        slp_store(p, rp, z, 2, slp_add(p, w[0], w[1]));

        /* g(a b - 200 a, b^2) and g(a + a b, b^2), the latter sum by a loop: of a b and a, the latter may
           be what takes another limb, in Montgomery's form */
        slp_fit_length(p, 250, 250, 30);
        u = slp_mul(p, a, b);
        for (i = 0; i < 200; i++)
            u = slp_sub(p, u, a);
        w[0] = u;
        w[1] = slp_sqr(p, b);
        slp_call(p, &v, g[2], w);
        slp_store(p, rp, z, 5, v);
        w[0] = a;
        w[1] = slp_sqr(p, b);
        l = slp_loop_begin(p, slp_const_z64(p, 1), 0, 1, 1, w);
        c[0] = slp_fma(p, a, b, slp_loop_carried(l, 0));
        slp_loop_end(p, l, c, w);
        slp_call(p, &v, g[3], w);
        slp_store(p, rp, z, 6, v);

        slp_init(q, limb);
        slp_code_init(code);
        calls = n_randint(state, 2);
        jit = _mpn_lower(q, code, comp, p, calls ? SLP_CALLS_ALWAYS : SLP_CALLS_NEVER, &redc, arena, state);
        /* (else this tests nothing; of 2^b, none is wide) */
        fmpz_sub_ui(n, n, 1);
        if (!calls && fmpz_bits(n) != fmpz_popcnt(n) && slp_func_body(q, f)->nr_args <= 3 * k)
            _mpn_fail(p, q, ctx, "no wide arguments");
        for (run = 0; run < 8; run++)
        {
            for (i = 0; i < 2; i++)
                if (run == 0)
                    mpn_sub_1(x + i * k, MPN_MOD_CTX_MODULUS(ctx), k, 1);
                else
                    _mpn_elem(x + i * k, state, ctx);
            for (y = 0; y < 2 + jit; y++)
            {
                void * args[2] = { r[y], x };

                if (y < 2 && slp_run(NULL, (y == 0) ? p : q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _mpn_fail(p, q, ctx, "slp_run of functions");
                if (y == 2)
                    ((_mpn_boxed_fn) code->boxed)(NULL, args);
                if (y > 0 && mpn_cmp(r[0], r[y], 7 * k) != 0)
                    _mpn_fail(p, q, ctx, (y == 1) ? "ranges of functions, run" : "ranges of functions, compiled");
            }
        }
        slp_code_clear(code);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }
}

/* Programs with functions whose arguments and results may be more limbs than a CALL can have,
 * called also in a loop. */
static void
_mpn_test_calls(flint_rand_t state, slp_compiler_t c, gr_ctx_t limb)
{
    slong iter, nr_calls = 0, nr_run = 0, nr_redc = 0;
    slp_code_t code;

    slp_code_init(code);
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        slong k = 2 + n_randint(state, n_randint(state, 4) ? 3 : MPN_MOD_MAX_LIMBS - 1), nf = 1 + n_randint(state, 3);
        slong most = n_randint(state, 3) ? 8 : 280 / k, na[3], nr_ret[3], f, nv, j, run;
        slp_val v[1200], ret[140], zero, car[3];
        slp_arr in, out;
        slp_opts_struct o = { NULL, 0 };
        slp_loop l;
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_arena_struct a;
        ulong * x, * r[2];
        int ok, redc;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        slp_init(p, ctx);
        for (f = 0; f < nf; f++)
        {
            slp_ptr g = slp_func_body(p, slp_func_new(p));

            na[f] = 1 + n_randint(state, most);
            nr_ret[f] = 1 + n_randint(state, most);
            slp_fit_length(g, 2, 150, 150);
            for (nv = 0; nv < na[f]; nv++)
                v[nv] = slp_scalar(g, SLP_MAIN);
            _mpn_rand(g, state, v, &nv, n_randint(state, 20), na, nr_ret, f, 2, (int) n_randint(state, 2));
            for (j = 0; j < nr_ret[f]; j++)
                ret[j] = v[nv - 1 - (slong) n_randint(state, FLINT_MIN(nv, 12))];
            slp_fit_length(g, 1, 0, 150);
            slp_return_n(g, ret, nr_ret[f]);
        }

        slp_fit_length(p, 20, 30, 20);
        out = slp_output(p, SLP_MAIN);
        in = slp_input(p, SLP_MAIN);
        slp_arr_len(p, out, slp_const_z64(p, 8));
        slp_arr_len(p, in, slp_const_z64(p, 6));
        zero = slp_const_z64(p, 0);
        for (nv = 0; nv < 6; nv++)
            v[nv] = slp_load(p, in, zero, (int32_t) nv);
        _mpn_rand(p, state, v, &nv, 10, na, nr_ret, nf, 3, 0);
        slp_fit_length(p, 1, 10, 10);
        l = slp_loop_begin(p, slp_const_z64(p, 3), 0, 1, 3, v + nv - 3);
        for (j = 0; j < 3; j++)
            v[nv + j] = slp_loop_carried(l, j);
        {
            slong top = nv;

            nv += 3;
            _mpn_rand(p, state, v, &nv, 10, na, nr_ret, nf, 2, 0);
            for (j = 0; j < 3; j++)
                car[j] = v[nv - 1 - j];
            slp_fit_length(p, 1, 10, 10);
            nv = top + 3;
            slp_loop_end(p, l, car, v + top);
        }
        _mpn_rand(p, state, v, &nv, 10, na, nr_ret, nf, 2, 0);
        slp_fit_length(p, 10, 0, 0);
        for (j = 0; j < 8; j++)
            slp_store(p, out, zero, (int32_t) j, v[nv - 1 - j]);

        if (slp_verify(NULL, p) != SLP_SUCCESS)
            _mpn_fail(p, NULL, ctx, "calls, not valid");
        memset(&o, 0, sizeof(o));
        o.calls = SLP_CALLS_ALWAYS;
        /* in Montgomery's form, if all fits into calls then, or what slp_compile chooses */
        redc = (n_randint(state, 2) && fmpz_is_odd(n));
        if (redc)
        {
            slp_init(q, limb);
            _slp_arena_init(&a);
            redc = (_slp_lower_mpn_mod(q, p, SLP_MPN_REDC | SLP_MPN_CALLS, &a) == SLP_SUCCESS);
            _slp_arena_clear(&a);
            if (redc && slp_verify(NULL, q) != SLP_SUCCESS)
                _mpn_fail(p, q, ctx, "calls, Montgomery's form not valid");
            ok = (slp_compile(code, c, redc ? q : p, &o) == SLP_SUCCESS);
            slp_clear(q);
        }
        else
            ok = (slp_compile(code, c, p, &o) == SLP_SUCCESS);
        nr_redc += redc;
        if (!ok && c->host.arch != SLP_ARCH_UNKNOWN)
            _mpn_fail(p, NULL, ctx, "calls, not compiled");
        nr_run += ok;
        nr_calls += ok && (c->nr_func > 0);

        x = flint_malloc(6 * k * sizeof(ulong));
        r[0] = flint_malloc(8 * k * sizeof(ulong));
        r[1] = flint_malloc(8 * k * sizeof(ulong));
        for (run = 0; run < 10 && ok; run++)
        {
            void * args[2] = { r[0], x };

            for (j = 0; j < 6; j++)
                if (run < 3)
                {
                    /* all n - 1, or 0 or that */
                    flint_mpn_zero(x + j * k, k);
                    if (run == 0 || n_randint(state, 2))
                        mpn_sub_1(x + j * k, MPN_MOD_CTX_MODULUS(ctx), k, 1);
                }
                else
                    _mpn_elem(x + j * k, state, ctx);
            if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                _mpn_fail(p, NULL, ctx, "calls, slp_run");
            args[0] = r[1];
            ((_mpn_boxed_fn) code->boxed)(NULL, args);
            if (mpn_cmp(r[0], r[1], 8 * k) != 0)
                _mpn_fail(p, &c->work, ctx, "calls, compiled");
        }
        flint_free(x);
        flint_free(r[0]);
        flint_free(r[1]);
        slp_clear(p);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }
    if (nr_redc < 30 * flint_test_multiplier())
        flint_throw(FLINT_ERROR, "slp_lower_mpn: only %wd programs with calls in Montgomery's form\n", nr_redc);
    if (2 * nr_calls < nr_run)
        flint_throw(FLINT_ERROR, "slp_lower_mpn: only %wd of %wd programs with calls\n", nr_calls, nr_run);
    if (flint_test_multiplier() > 20)
        flint_printf("(%wd of %wd with calls) ", nr_calls, nr_run);
    slp_code_clear(code);
}

/* x^len y for n of four limbs, for which Montgomery's form is to have one function for the reductions of all
 * products, and, where there are many, to be taken by slp_compile. */
static void
_mpn_test_powers(slp_t q, slp_compiler_t comp, slp_arena_ptr a)
{
    /* (nothing special, as Barrett's reduction gains from that) */
    static const ulong n[4] = { UWORD(0x8d1f3b5792c4e6a1), UWORD(0x3c6ef372fe94f82b), UWORD(0xa54ff53a5f1d36f1), UWORD(0x510e527fade682d1) };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr rp, ap;
    slp_val z, x, y;
    slp_code_t f;
    slp_opts_struct o;
    slp_target_struct t;
    size_t size;
    slong i, j;

    GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, n, 4));
    for (j = 0; j < 2; j++)
    {
        slp_init(p, ctx);
        slp_fit_length(p, 80, 80, 0);
        rp = slp_output(p, SLP_MAIN);
        ap = slp_input(p, SLP_MAIN);
        slp_arr_len(p, rp, slp_const_z64(p, 1));
        slp_arr_len(p, ap, slp_const_z64(p, 2));
        z = slp_const_z64(p, 0);
        x = slp_load(p, ap, z, 0);
        y = slp_load(p, ap, z, 1);
        for (i = 0; i < 8 + 32 * j; i++)
            y = slp_mul(p, y, x);
        slp_store(p, rp, z, 0, y);

        _slp_reset(q, q->ctx);
        _slp_arena_reset(a);
        if (_slp_lower_mpn_mod(q, p, (j == 0) ? SLP_MPN_REDC | SLP_MPN_CALLS : 0, a) != SLP_SUCCESS)
            _mpn_fail(p, NULL, ctx, "not lowered");
        /* (the two loads are products too; that for the store is the only one of four limbs) */
        if (j == 0 && (q->funcs->nr != 1 || _mpn_count(slp_func_body(q, 0)) != 20 || _mpn_count(q) != (8 + 2) * 16 + 20))
            _mpn_fail(p, q, ctx, "functions for Montgomery's reductions");
        if (j == 1)
        {
            /* it takes less code, for arm64 */
            slp_code_init(f);
            memset(&o, 0, sizeof(o));
            memset(&t, 0, sizeof(t));
            t.arch = SLP_ARCH_ARM64;
            o.target = &t;
            if (slp_compile(f, comp, q, &o) != SLP_SUCCESS)
                _mpn_fail(p, q, ctx, "not compiled");
            size = comp->code.len;
            if (slp_compile(f, comp, p, &o) != SLP_SUCCESS || comp->code.len > 0.8 * size)
                _mpn_fail(p, q, ctx, "Montgomery's form is not taken");
            slp_code_clear(f);
        }
        slp_clear(p);
    }
    gr_ctx_clear(ctx);
}

/* r = a^2, with a function that is not called and returns too much for an instruction. */
static void
_mpn_test_uncalled(gr_ctx_t ctx, slp_compiler_t comp)
{
    slp_t p;
    slp_ptr g;
    slp_arr rp, ap;
    slp_val z, x[100];
    slp_code_t f;
    slp_opts_struct o;
    slong i;

    slp_init(p, ctx);
    g = slp_func_body(p, slp_func_new(p));
    slp_fit_length(g, 10, 200, 100);
    for (i = 0; i < 100; i++)
        x[i] = slp_scalar(g, SLP_MAIN);
    slp_return_n(g, x, 100);
    slp_fit_length(p, 10, 10, 0);
    rp = slp_output(p, SLP_MAIN);
    ap = slp_input(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, 1));
    slp_arr_len(p, ap, slp_const_z64(p, 1));
    z = slp_const_z64(p, 0);
    slp_store(p, rp, z, 0, slp_sqr(p, slp_load(p, ap, z, 0)));
    slp_code_init(f);
    for (i = 0; i < 2; i++)
    {
        memset(&o, 0, sizeof(o));
        o.calls = i ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT;
        if (slp_compile(f, comp, p, &o) != SLP_SUCCESS && comp->host.arch != SLP_ARCH_UNKNOWN)
            _mpn_fail(p, NULL, ctx, "a function that is not called");
    }
    slp_code_clear(f);
    slp_clear(p);
}

/* _slp_lower_mpn_mod, and slp_compile over this ring. */
TEST_FUNCTION_START(slp_lower_mpn, state)
{
    slong iter, nr_redc = 0;
    gr_ctx_t limb;
    slp_arena_struct arena;
    slp_compiler_t comp;

    gr_ctx_init_limb(limb);
    _slp_arena_init(&arena);
    slp_compiler_init(comp);

    _mpn_test_calls(state, comp, limb);
    _mpn_test_ranges(state, comp, limb, &arena);

    /* each op, against gr, by slp_run */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_code_t f;
        ulong w[MPN_MOD_MAX_LIMBS], x[3 * MPN_MOD_MAX_LIMBS], r[3][MPN_OPS * MPN_MOD_MAX_LIMBS];
        slong k = (n_randint(state, 10) == 0) ? 2 + n_randint(state, MPN_MOD_MAX_LIMBS - 1) : 2 + n_randint(state, 4);
        slong i, j, run;
        int scalars = n_randint(state, 2), jit, redc, z;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        _mpn_elem(w, state, ctx);
        if (n_randint(state, 3) == 0)
        {
            /* (small, or 2^j) */
            GR_MUST_SUCCEED(gr_set_ui(w, n_randint(state, 20), ctx));
            if (n_randint(state, 2))
                GR_MUST_SUCCEED(gr_mul_2exp_si(w, w, n_randint(state, 64 * k), ctx));
        }

        _mpn_every_op(p, ctx, w, n_randint(state, n_randint(state, 2) ? 5 : 1000), scalars);
        slp_init(q, limb);
        slp_code_init(f);
        redc = n_randint(state, 2);
        jit = _mpn_lower(q, f, comp, p, SLP_CALLS_DEFAULT, &redc, &arena, state);
        nr_redc += redc;

        for (run = 0; run < 40; run++)
        {
            void * args[4] = { NULL, x, x + k, x + 2 * k }, * args2[1 + 3 * MPN_MOD_MAX_LIMBS];

            for (i = 0; i < 3; i++)
                _mpn_elem(x + i * k, state, ctx);
            if (n_randint(state, 4) == 0)
            {
                /* a b close to 0 mod n, from either side, if a has an inverse */
                ulong t[MPN_MOD_MAX_LIMBS];

                if (gr_inv(t, x, ctx) == GR_SUCCESS)
                {
                    GR_MUST_SUCCEED(gr_mul_si(x + k, t, (slong) n_randint(state, 7) - 3, ctx));
                    if (n_randint(state, 2))
                        GR_MUST_SUCCEED(gr_set_si(x + 2 * k, (slong) n_randint(state, 7) - 3, ctx));
                }
            }

            for (z = 0; z < 2 + jit; z++)
            {
                memset(r[z], 0xff, sizeof(r[z]));
                args[0] = r[z];
                _mpn_args(args2, p, args, k);
                if (z < 2 && slp_run(NULL, (z == 0) ? p : q, (z == 0) ? args : args2, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _mpn_fail(p, q, ctx, "slp_run");
                if (z == 2)
                    ((_mpn_boxed_fn) f->boxed)(NULL, args2);
                for (i = 0; z > 0 && i < MPN_OPS; i++)
                    if (mpn_cmp(r[0] + i * k, r[z] + i * k, k) != 0)
                    {
                        flint_printf("op %wd, %s, scalars %d\n", i, (z == 1) ? "run" : "compiled", scalars);
                        for (j = 0; j < 3 * k; j++)
                            flint_printf("%016wx%s", x[j], (j % k == k - 1) ? "\n" : " ");
                        _mpn_fail(p, q, ctx, "wrong");
                    }
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    /* products and sums, reduced late */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_code_t f;
        ulong x[3 * MPN_MOD_MAX_LIMBS], r[3][MPN_SUMS * MPN_MOD_MAX_LIMBS];
        slong k = 2 + n_randint(state, 5), i, nr, run;
        int jit, redc, z;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        nr = _mpn_sums(p, ctx, state);
        slp_init(q, limb);
        slp_code_init(f);
        redc = n_randint(state, 2);
        jit = _mpn_lower(q, f, comp, p, SLP_CALLS_DEFAULT, &redc, &arena, state);
        nr_redc += redc;

        for (run = 0; run < 40; run++)
        {
            for (i = 0; i < 3; i++)
                if (run < 8)
                {
                    /* 0 or n - 1 */
                    flint_mpn_zero(x + i * k, k);
                    if ((run >> i) & 1)
                        mpn_sub_1(x + i * k, MPN_MOD_CTX_MODULUS(ctx), k, 1);
                }
                else
                    _mpn_elem(x + i * k, state, ctx);
            for (z = 0; z < 2 + jit; z++)
            {
                void * args[2] = { r[z], x };

                if (z < 2 && slp_run(NULL, (z == 0) ? p : q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _mpn_fail(p, q, ctx, "slp_run of sums");
                if (z == 2)
                    ((_mpn_boxed_fn) f->boxed)(NULL, args);
                if (z > 0 && mpn_cmp(r[0], r[z], nr * k) != 0)
                    _mpn_fail(p, q, ctx, (z == 1) ? "sums, run" : "sums, compiled");
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    /* sums carried by loops */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_code_t f;
        ulong x[2 * 16 * MPN_MOD_MAX_LIMBS], r[3][2 * MPN_MOD_MAX_LIMBS];
        slong k = 2 + n_randint(state, 5), len = n_randint(state, 2) ? (slong) n_randint(state, 9) : -1, i, run;
        int kind = iter % MPN_LOOPS, jit, redc, late, z;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        late = _mpn_loop(p, ctx, kind, len);
        slp_init(q, limb);
        slp_code_init(f);
        redc = n_randint(state, 2);
        jit = _mpn_lower(q, f, comp, p, SLP_CALLS_DEFAULT, &redc, &arena, state);
        nr_redc += redc;
        /* (of 2^b, there is nothing to it; and a loop of one iteration may as well) */
        fmpz_sub_ui(n, n, 1);
        if (late && fmpz_bits(n) == fmpz_popcnt(n))
            late = 0;
        if (late && (len == -1 || len > 1) && _mpn_high_in_loops(q) != 0)
            _mpn_fail(p, q, ctx, "a loop that reduces");

        for (run = 0; run < 30; run++)
        {
            int64_t m = (len >= 0) ? len : (int64_t) n_randint(state, 9);

            for (i = 0; i < 32; i++)
                if (run < 6)
                {
                    /* all n - 1, or 0 or that */
                    flint_mpn_zero(x + i * k, k);
                    if (run < 2 || n_randint(state, 2))
                        mpn_sub_1(x + i * k, MPN_MOD_CTX_MODULUS(ctx), k, 1);
                }
                else
                    _mpn_elem(x + i * k, state, ctx);
            for (z = 0; z < 2 + jit; z++)
            {
                void * args[4] = { r[z], x, x + 16 * k, &m };

                flint_mpn_zero(r[z], 2 * k);
                if (z < 2 && slp_run(NULL, (z == 0) ? p : q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _mpn_fail(p, q, ctx, "slp_run of a loop");
                if (z == 2)
                    ((_mpn_boxed_fn) f->boxed)(NULL, args);
                if (z > 0 && mpn_cmp(r[0], r[z], 2 * k) != 0)
                {
                    flint_printf("kind %d, n = %wd\n", kind, (slong) m);
                    _mpn_fail(p, q, ctx, (z == 1) ? "a loop, run" : "a loop, compiled");
                }
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    /* how often they are reduced: with four limbs, a product takes 16 products of limbs, and a
       reduction at most 17 + 13 */
    for (iter = 0; iter < 2; iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t q;
        slong c[2], d[2], e[2], i;

        fmpz_init(n);
        fmpz_one(n);
        fmpz_mul_2exp(n, n, 256 - 3 * iter);
        fmpz_sub_ui(n, n, 189);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        for (i = 0; i < 2; i++)
        {
            slp_init(q, limb);
            c[i] = _mpn_count_fp2(ctx, q, &arena, (i == 0) ? 0 : 8, 0, SLP_FORM_PLAIN);
            slp_clear(q);
            slp_init(q, limb);
            d[i] = _mpn_count_fp2(ctx, q, &arena, (i == 0) ? 0 : 8, SLP_MPN_REDC, SLP_FORM_PLAIN);
            slp_clear(q);
            slp_init(q, limb);
            e[i] = _mpn_count_fp2(ctx, q, &arena, (i == 0) ? 0 : 8, SLP_MPN_REDC, SLP_FORM_MONTGOMERY);
            slp_clear(q);
            slp_init(q, limb);
            _mpn_test_results(ctx, q, &arena, (int) i, 0);
            slp_clear(q);
        }
        if (iter == 1)
        {
            slp_init(q, limb);
            _mpn_test_results(ctx, q, &arena, 1, 1);
            slp_clear(q);
        }
        slp_init(q, limb);
        _mpn_test_arguments(ctx, q, &arena);
        slp_clear(q);
        slp_init(q, limb);
        _mpn_test_powers(q, comp, &arena);
        _mpn_test_uncalled(ctx, comp);
        slp_clear(q);
        if (c[0] > 4 * 16 + 2 * 30 || c[1] > 16 + 30)
            TEST_FUNCTION_FAIL("%wd and %wd products of limbs\n", c[0], c[1]);
        /* Montgomery's takes 16 + 4, also for each of the two or eight stores, and for the four loads, which
           also take a product by R^2 mod n, here one limb */
        if (d[0] != 4 * 24 + 4 * 16 + 2 * 20 + 2 * 20 || d[1] != 4 * 24 + 36 + 8 * 20)
            TEST_FUNCTION_FAIL("%wd and %wd products of limbs, Montgomery\n", d[0], d[1]);
        /* (and nothing for the loads and stores of arrays in that form) */
        if (e[0] != 4 * 16 + 2 * 20 || e[1] != 16 + 20)
            TEST_FUNCTION_FAIL("%wd and %wd products of limbs, arrays in Montgomery's form\n", e[0], e[1]);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    /* random programs, with loops and ifs */
    for (iter = 0; iter < 400 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p, q;
        slp_code_t f;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_randtest_args_t a[3];
        void ** args;
        slong k = 2 + n_randint(state, 3), run;
        int jit, redc, z;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        slp_randtest_opts_init(&o, ctx, (int) n_randint(state, 5));
        o.nr_ins = 5 + n_randint(state, 40);
        o.w_op[SLP_OP_INV] = 0;
        o.nr_funcs = n_randint(state, 4);
        slp_init(p, ctx);
        slp_init(q, limb);
        slp_code_init(f);
        slp_randtest_spec_init(spec);
        slp_randtest(p, spec, state, &o);
        redc = n_randint(state, 2);
        jit = _mpn_lower(q, f, comp, p, n_randint(state, 4) ? SLP_CALLS_ALWAYS : SLP_CALLS_NEVER, &redc, &arena, state);
        nr_redc += redc;

        for (z = 0; z < 3; z++)
            slp_randtest_args_init(a[z], p);
        args = flint_malloc((p->nr_args * k + 1) * sizeof(void *));

        for (run = 0; run < 5; run++)
        {
            uint64_t ret[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } };

            slp_randtest_args_rand(a[0], p, spec, state);
            slp_randtest_args_set(a[1], a[0]);
            slp_randtest_args_set(a[2], a[0]);
            for (z = 0; z < 2 + jit; z++)
            {
                _mpn_args(args, p, a[z]->ptr, k);
                if (z < 2 && slp_run(ret[z], (z == 0) ? p : q, (z == 0) ? a[z]->ptr : args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _mpn_fail(p, q, ctx, "slp_run of a random program");
                if (z == 2)
                    ((_mpn_boxed_fn) f->boxed)(ret[z], args);
                if (!slp_randtest_args_equal(a[0], a[z]) || ret[0][0] != ret[z][0] || ret[0][1] != ret[z][1])
                    _mpn_fail(p, q, ctx, (z == 1) ? "a random program, run" : "a random program, compiled");
            }
        }

        flint_free(args);
        for (z = 0; z < 3; z++)
            slp_randtest_args_clear(a[z]);
        slp_randtest_spec_clear(spec);
        slp_code_clear(f);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    /* x^e and the like, for which slp_compile may well choose Montgomery's form itself */
    for (iter = 0; iter < 60 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        fmpz_t n;
        slp_t p;
        slp_code_t f;
        slp_opts_struct o;
        slp_arr rp, ap;
        slp_val x, y, z;
        slong k = 2 + n_randint(state, 5), len = n_randint(state, 50), i, run;

        fmpz_init(n);
        _mpn_modulus(n, state, k);
        GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx, n));
        slp_init(p, ctx);
        rp = slp_output(p, SLP_MAIN);
        ap = slp_input(p, SLP_MAIN);
        slp_fit_length(p, 2 * len + 10, 2 * len + 10, 0);
        slp_arr_len(p, rp, slp_const_z64(p, 1));
        slp_arr_len(p, ap, slp_const_z64(p, 1));
        z = slp_const_z64(p, 0);
        x = y = slp_load(p, ap, z, 0);
        for (i = 0; i < len; i++)
            switch (n_randint(state, 8))
            {
                case 0: y = slp_add(p, y, x); break;
                case 1: case 2: y = slp_mul(p, y, x); break;
                case 3: y = slp_fma(p, y, y, x); break;
                default: y = slp_sqr(p, y);
            }
        slp_store(p, rp, z, 0, y);
        slp_code_init(f);
        memset(&o, 0, sizeof(o));
        o.calls = n_randint(state, 2) ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT;
        if (slp_compile(f, comp, p, &o) == SLP_SUCCESS)
            for (run = 0; run < 10; run++)
            {
                ulong u[MPN_MOD_MAX_LIMBS], r[2][MPN_MOD_MAX_LIMBS];
                void * args[2] = { r[0], u };

                _mpn_elem(u, state, ctx);
                GR_MUST_SUCCEED(slp_run(NULL, p, args, SLP_RUN_DEBUG));
                args[0] = r[1];
                ((_mpn_boxed_fn) f->boxed)(NULL, args);
                if (mpn_cmp(r[0], r[1], k) != 0)
                    _mpn_fail(p, NULL, ctx, "a power");
            }
        else if (comp->host.arch != SLP_ARCH_UNKNOWN)
            _mpn_fail(p, NULL, ctx, "a power is not compiled");
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
        fmpz_clear(n);
    }

    if (nr_redc < 150 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("%wd programs in Montgomery's form\n", nr_redc);

    slp_compiler_clear(comp);
    _slp_arena_clear(&arena);
    gr_ctx_clear(limb);
    TEST_FUNCTION_END(state);
}
