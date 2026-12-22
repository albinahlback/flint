/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "ulong_extras.h"
#include "nmod.h"
#include "gr.h"
#include "slp.h"

/* q, over limb, set to p lowered. */
static int
_lower(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    int status;

    _slp_arena_init(&a);
    status = _slp_lower_nmod(q, p, &a);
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
 * arguments: the elements of Z/nZ are words, so that q takes those of p. */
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
 * 2) and, for odd n, a quotient by 2^k */
static void
_lower_every_op(slp_t p, gr_ctx_t ctx, ulong w, slong k)
{
    slp_arr rp;
    slp_val a, b, c, v, r[_LOWER_OPS];
    slong i;

    slp_init(p, ctx);
    slp_fit_length(p, 64, 64, 0);
    rp = slp_output(p, SLP_MAIN);
    a = slp_scalar(p, SLP_MAIN);
    b = slp_scalar(p, SLP_MAIN);
    c = slp_scalar(p, SLP_MAIN);
    slp_arr_len(p, rp, slp_const_z64(p, _LOWER_OPS));
    v = slp_const_main(p, &w);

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
        slp_store(p, rp, slp_const_z64(p, i), 0, r[i]);
    slp_return2(p, r[5], slp_ne(p, a, c));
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
    ulong zero = 0;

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
    s = slp_const_main(p, &zero);
    l = slp_loop_begin(p, len, 0, 1, 1, &s);
    a = slp_load(p, ap, l.index, 0);
    b = slp_load(p, bp, l.index, 0);
    slp_store(p, rp, l.index, 0, slp_fma(p, c, a, b));
    slp_store(p, ap, l.index, 0, slp_mul(p, a, slp_const_main(p, &w)));
    s = slp_fma(p, a, b, slp_loop_carried(l, 0));
    slp_loop_end(p, l, &s, &res);
    slp_return(p, res);
}

/* Compiles p for an architecture, with features f; the code is run where
 * it can be, on nr sets of arguments for spec, or else on nr sets of
 * operands for the program of every op.  Returns 1 if p was lowered but the
 * registers could not be assigned, which happens to a few random programs
 * in 10^5 over any ring (on arm64), else 0. */
static int
_lower_compile(slp_compiler_t c, const slp_t p, slp_arch_t arch, uint64_t f,
        const slp_randtest_spec_struct * spec, flint_rand_t state, slong nr)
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

    slp_code_init(code);
    if (slp_compile(code, c, p, &opts) != SLP_SUCCESS)
    {
        slp_code_clear(code);
        if (spec == NULL || c->work.ctx != c->limb)
            _lower_fail(p, &c->work, n, "not compiled");
        return 1;
    }

    if (arch != host.arch || (host.features & f) != f)
        nr = 0;

    if (spec != NULL && nr != 0 && !_lower_agrees(p, NULL, code, spec, state, nr))
    {
        _slp_code_print(c->code.data, c->code.len, arch);
        _lower_fail(p, &c->work, n, "code disagrees");
    }

    for (i = 0; i < nr && spec == NULL; i++)
    {
        ulong x[3], y[2][_LOWER_OPS];
        void * args[4] = { y[0], x, x + 1, x + 2 };
        uint64_t ra[2], rb[2];

        _lower_operands(x, n, state);
        GR_MUST_SUCCEED(slp_run(ra, p, args, SLP_RUN_DEBUG));
        args[0] = y[1];
        ((_lower_boxed_fn) code->boxed)(rb, args);
        for (j = 0; j < _LOWER_OPS; j++)
            if (y[0][j] != y[1][j] || ra[0] != rb[0] || ra[1] != rb[1])
            {
                flint_printf("op %wd of %wu, %wu, %wu: %wu, expected %wu\n",
                        j, x[0], x[1], x[2], y[1][j], y[0][j]);
                _slp_code_print(c->code.data, c->code.len, arch);
                _lower_fail(p, &c->work, n, "a wrong result of the code");
            }
    }

    slp_code_clear(code);
    return 0;
}

/* The same for each architecture; returns how many times it was 1. */
static slong
_lower_compile_all(slp_compiler_t c, const slp_t p,
        const slp_randtest_spec_struct * spec, flint_rand_t state, slong nr)
{
    slong refused = _lower_compile(c, p, SLP_ARCH_ARM64, 0, spec, state, nr);

    return refused + _lower_compile(c, p, SLP_ARCH_X86_64,
            n_randint(state, 2) ? _LOWER_X86 : 0, spec, state, nr);
}

TEST_FUNCTION_START(slp_lower, state)
{
#if FLINT_BITS == 64
    gr_ctx_t limb;
    slp_compiler_t c;
    slong iter, refused = 0;

    gr_ctx_init_limb(limb);
    slp_compiler_init(c);

    /* every op, for moduli near every bound, as slp_run has it over Z/nZ */
    for (iter = 0; iter < 3000 * flint_test_multiplier(); iter++)
    {
        ulong n = _slp_randtest_modulus(state), x[3], w[3], y[2][_LOWER_OPS];
        uint64_t ret[2][2];
        gr_ctx_t ctx;
        slp_t p, q;
        slong i, j;

        gr_ctx_init_nmod(ctx, n);
        _lower_operands(w, n, state);
        _lower_every_op(p, ctx, w[n_randint(state, 3)], n_randint(state, 200));
        slp_init(q, limb);

        if (_lower(q, p) != SLP_SUCCESS)
            _lower_fail(p, q, n, "not lowered");

        for (i = 0; i < 20; i++)
        {
            void * args[4] = { NULL, x, x + 1, x + 2 };

            _lower_operands(x, n, state);
            for (j = 0; j < 2; j++)
            {
                args[0] = y[j];
                if (slp_run(ret[j], j ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                    _lower_fail(p, q, n, "slp_run failed");
            }

            /* (against products of two limbs too, as gr has its own
               reductions) */
            if (y[0][3] != n_mulmod2(x[0], x[1], n))
                _lower_fail(p, q, n, "a wrong product over Z/nZ");
            for (j = 0; j < _LOWER_OPS; j++)
                if (y[0][j] != y[1][j])
                {
                    flint_printf("op %wd of %wu, %wu, %wu: %wu, expected %wu\n",
                            j, x[0], x[1], x[2], y[1][j], y[0][j]);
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
    }

    /* the first moduli for which c = ceil(2^64 / n) = (2^64 + e) / n does
       not do for all products: it is first wrong for the greatest, that is
       (n - 1)^2 + (n - 1), when e times it is 2^64 or more */
    {
        ulong n, nr = 0;

        for (n = 2642246; nr < 200; n++)
        {
            ulong x = n - 1, y;
            void * args[3] = { &x, &x, &x };
            gr_ctx_t ctx;
            slp_t p, q;
            slp_val a, b;

            if (n_mulhi((UWORD_MAX / n + 1) * n, n * n - n) == 0)
                continue;

            nr++;
            gr_ctx_init_nmod(ctx, n);
            slp_init(p, ctx);
            slp_init(q, limb);
            slp_fit_length(p, 8, 8, 0);
            a = slp_scalar(p, SLP_MAIN);
            b = slp_scalar(p, SLP_MAIN);
            slp_return(p, slp_fma(p, a, b, slp_scalar(p, SLP_MAIN)));
            if (_lower(q, p) != SLP_SUCCESS)
                _lower_fail(p, q, n, "not lowered");
            GR_MUST_SUCCEED(slp_run((uint64_t *) &y, q, args, SLP_RUN_DEBUG));
            if (y != 0)
                _lower_fail(p, q, n, "a wrong result close to n^2");
            slp_clear(p);
            slp_clear(q);
            gr_ctx_clear(ctx);
        }
    }

    /* random programs, as they are and simplified before and after */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        ulong n = _slp_randtest_modulus(state);
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        gr_ctx_t ctx;
        slp_t p, q;
        slong where;
        int status, simplify = (int) n_randint(state, 2), loop = (n_randint(state, 5) == 0);

        gr_ctx_init_nmod(ctx, n);
        slp_init(q, limb);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 100);
        o.edge = n_randint(state, 1001);
        o.w_op[SLP_OP_INV] = 0;
        slp_randtest_spec_init(spec);
        slp_init(p, ctx);
        slp_randtest(p, spec, state, &o);
        refused += _lower_compile_all(c, p, spec, state, 4);

        if (loop)
        {
            slp_t r;
            slong len = n_randint(state, 20);
            ulong * v = flint_malloc((5 * len + 1) * sizeof(ulong));
            ulong x = n_randlimb(state) % n, y[2];
            void * args[2][5] = { { v, v + len, v + 2 * len, &len, &x },
                                  { v + 3 * len, v + 4 * len, v + 2 * len, &len, &x } };
            slp_target_struct host;
            slp_code_t f;
            slong k;

            for (k = 0; k < 3 * len; k++)
                v[k] = n_randlimb(state) % n;
            for (k = 0; k < len; k++)
                v[4 * len + k] = v[len + k];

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
                    if (v[k] != v[3 * len + k] || v[len + k] != v[4 * len + k])
                        _lower_fail(r, &c->work, n, "a loop stores other values");
            }
            slp_code_clear(f);
            slp_clear(r);
            flint_free(v);
        }

        if (simplify)
            slp_simplify(p, p);
        if (_lower(q, p) != SLP_SUCCESS)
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
    }

    if (refused > 2 + flint_test_multiplier())
        TEST_FUNCTION_FAIL("%wd programs not compiled\n", refused);

    /* the reduction chosen, by its ops: of a product, and of one by a
       constant */
    {
        static const struct { ulong n; int nr[2][5]; } t[] = {
            /*                        mul mulhi mulfull div and */
            { UWORD(1) << 40,       { { 1, 0, 0, 0, 1 }, { 1, 0, 0, 0, 1 } } },
            { UWORD(1) << 63,       { { 1, 0, 0, 0, 1 }, { 1, 0, 0, 0, 1 } } },
            { 3,                    { { 2, 1, 0, 0, 0 }, { 1, 1, 0, 0, 0 } } },
            { 2642245,              { { 2, 1, 0, 0, 0 }, { 1, 1, 0, 0, 0 } } },
            { 4294967291,           { { 2, 1, 0, 0, 0 }, { 1, 1, 0, 0, 0 } } },
            { 4294967231,           { { 2, 1, 0, 0, 0 }, { 1, 1, 0, 0, 0 } } },
            { 3000000019,           { { 2, 1, 0, 0, 0 }, { 1, 1, 0, 0, 0 } } },
            { UWORD(1099511627791), { { 1, 1, 1, 0, 0 }, { 2, 1, 0, 0, 0 } } },
            { (UWORD(1) << 62) - 57, { { 1, 1, 1, 0, 0 }, { 2, 1, 0, 0, 0 } } },
            { (UWORD(1) << 62) + 135, { { 0, 0, 1, 1, 0 }, { 2, 1, 0, 0, 0 } } },
            { UWORD_MAX - 58,       { { 0, 0, 1, 1, 0 }, { 0, 0, 1, 1, 0 } } },
        };
        static const slp_op_t op[5] = { SLP_OP_MUL, SLP_OP_MULHI, SLP_OP_MULFULL,
                                        SLP_OP_UDIVREM_2BY1, SLP_OP_AND };
        slong i, j, k;

        for (i = 0; i < (slong) (sizeof(t) / sizeof(t[0])); i++)
            for (j = 0; j < 2; j++)
            {
                /* (about 0.618 n: for constants such as n - 2 and these n, close
                   to powers of 2, the first way may do beyond 2^32) */
                ulong w = n_mulhi(t[i].n, UWORD(0x9e3779b97f4a7c15));
                gr_ctx_t ctx;
                slp_t p, q;
                slp_val a, b;

                gr_ctx_init_nmod(ctx, t[i].n);
                slp_init(p, ctx);
                slp_init(q, limb);
                slp_fit_length(p, 8, 8, 0);
                a = slp_scalar(p, SLP_MAIN);
                b = slp_scalar(p, SLP_MAIN);
                slp_return(p, slp_mul(p, a, j ? slp_const_main(p, &w) : b));
                if (_lower(q, p) != SLP_SUCCESS)
                    _lower_fail(p, q, t[i].n, "not lowered");
                for (k = 0; k < 5; k++)
                    if (_lower_count(q, op[k]) != t[i].nr[j][k])
                        _lower_fail(p, q, t[i].n, "another reduction");
                slp_clear(p);
                slp_clear(q);
                gr_ctx_clear(ctx);
            }
    }

    /* what has no lowered form */
    {
        int i;

        for (i = 0; i < 4; i++)
        {
            gr_ctx_t ctx;
            slp_t p, q;
            slp_val a, k;

            gr_ctx_init_nmod(ctx, 10);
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
            if (_lower(q, p) != SLP_ERR_UNSUPPORTED)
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
        }
    }

    /* but an inverse that is folded */
    {
        gr_ctx_t ctx;
        slp_t p;
        ulong x = 7;

        gr_ctx_init_nmod(ctx, 10);
        slp_init(p, ctx);
        slp_fit_length(p, 8, 8, 0);
        slp_return(p, slp_mul(p, slp_scalar(p, SLP_MAIN), slp_inv(p, slp_const_main(p, &x))));
        _lower_compile_all(c, p, NULL, state, 0);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);
    gr_ctx_clear(limb);
    TEST_FUNCTION_END(state);
#else
    TEST_FUNCTION_END_SKIPPED(state);
#endif
}
