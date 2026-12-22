/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "ulong_extras.h"
#include "fmpz.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"

/* The program being run, printed if slp_run throws. */
static const slp_struct * _randtest_cur = NULL;

static void
_randtest_throw(flint_err_t exc, const char * msg, va_list ap)
{
    flint_vprintf(msg, ap);
    if (_randtest_cur != NULL)
        slp_print(_randtest_cur);
    flint_abort();
}

/* Over fmpz, (r, n, x) with r of length n: returns x + c if which is 0,
 * else stores c to r[0]. */
static void
_randtest_differ(slp_t p, gr_ctx_t ctx, int which, slong c)
{
    slp_arr r;
    slp_val n, x;
    fmpz_t f;

    slp_init(p, ctx);
    slp_fit_length(p, 8, 8, 0);
    r = slp_inplace(p, SLP_MAIN);
    n = slp_scalar(p, SLP_Z64);
    x = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, r, n);

    if (which == 0)
    {
        slp_return(p, slp_add(p, x, slp_const_z64(p, c)));
    }
    else
    {
        fmpz_init_set_ui(f, c);
        slp_store(p, r, slp_const_z64(p, 0), 0, slp_const_main(p, f));
        fmpz_clear(f);
    }
}

static void
_randtest_ctx(gr_ctx_t ctx, flint_rand_t state)
{
    switch (n_randint(state, 5))
    {
        case 0: gr_ctx_init_limb(ctx); break;
        case 1: gr_ctx_init_uint(ctx, 8 << n_randint(state, 4)); break;
        case 2: gr_ctx_init_fmpz(ctx); break;
        case 3:
            if (n_randint(state, 2))
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
            else
                gr_ctx_init_ffloat(ctx);
            break;
        default:
            gr_ctx_init_nmod(ctx, n_randint(state, 2)
                ? n_randtest_prime(state, 0) : n_randtest_not_zero(state));
            break;
    }
}

static void
_randtest_opts(slp_randtest_opts_ptr o, gr_ctx_t ctx, flint_rand_t state)
{
    int depth;

    slp_randtest_opts_init(o, ctx, n_randint(state, SLP_RAND_MIXED + 1));

    o->nr_ins = n_randint(state, 80);
    depth = n_randint(state, 4);
    o->max_depth = FLINT_MIN(o->max_depth, depth);
    o->max_carried = n_randint(state, 7);
    o->max_res = n_randint(state, 7);
    o->nr_scalars = n_randint(state, 6);
    o->nr_arrays = n_randint(state, 4);
    o->max_n = 1 + n_randint(state, 20);
    o->max_bits = 1 + n_randint(state, 300);
    o->locality = n_randint(state, 1001);
    o->edge = n_randint(state, 1001);

    if (n_randint(state, 4) == 0)
    {
        int op, t;

        for (op = SLP_OP_MOVE; op < SLP_OP_COUNT; op++)
            o->w_op[op] = n_randint(state, 3) ? n_randint(state, 20) : 0;
        for (t = 0; t < SLP_TYPE_COUNT; t++)
            o->w_type[t] = n_randint(state, 20);
    }
}

TEST_FUNCTION_START(slp_randtest, state)
{
    slong iter;

    flint_set_throw(_randtest_throw);

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec, spec2;
        slp_randtest_args_t args;
        flint_rand_t s1, s2;
        ulong seed1 = n_randlimb(state), seed2 = n_randlimb(state);
        char * str1, * str2;
        slong where, k;
        int status;

        _randtest_ctx(ctx, state);
        _randtest_opts(&o, ctx, state);

        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest_spec_init(spec2);

        /* deterministic for a given seed, also when q and spec2 already
           hold a program */
        if (n_randint(state, 2))
        {
            slp_randtest_opts_struct o2;

            _randtest_opts(&o2, ctx, state);
            slp_randtest(q, spec2, state, &o2);
        }

        flint_rand_init(s1);
        flint_rand_init(s2);
        flint_rand_set_seed(s1, seed1, seed2);
        flint_rand_set_seed(s2, seed1, seed2);

        slp_randtest(p, spec, s1, &o);
        slp_randtest(q, spec2, s2, &o);

        GR_MUST_SUCCEED(slp_get_str(&str1, p));
        GR_MUST_SUCCEED(slp_get_str(&str2, q));
        if (strcmp(str1, str2) != 0 || spec->nr_args != spec2->nr_args
                || memcmp(spec->args, spec2->args,
                          spec->nr_args * sizeof(slp_randtest_arg_struct)) != 0)
            TEST_FUNCTION_FAIL("not deterministic\n%s\n%s\n", str1, str2);
        flint_free(str1);
        flint_free(str2);

        /* valid, with a spec for every argument */
        status = slp_verify(&where, p);
        if (status != SLP_SUCCESS)
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("error %d at %wd\n", status, where);
        }

        if (spec->nr_args != p->nr_args)
            TEST_FUNCTION_FAIL("spec has %wd arguments, program %wd\n",
                    spec->nr_args, p->nr_args);

        /* within the bounds used for allocation */
        {
            slong nr_ins, nr_vals, nr_ext, nr_args;

            _slp_randtest_bounds(&nr_ins, &nr_vals, &nr_ext, &nr_args, &o);
            if (p->nr_ins > nr_ins || p->nr_vals > nr_vals
                    || p->nr_ext > nr_ext || p->nr_args > nr_args)
                TEST_FUNCTION_FAIL("bounds exceeded: %wd > %wd ins, %wd > %wd vals, "
                        "%wd > %wd ext or %wd > %wd args\n",
                        p->nr_ins, nr_ins, p->nr_vals, nr_vals,
                        p->nr_ext, nr_ext, p->nr_args, nr_args);
        }

        /* no undefined behaviour (debug traps it) and no failure */
        _randtest_cur = p;
        slp_randtest_args_init(args, p);
        for (k = 0; k < 4; k++)
        {
            uint64_t ret[2];

            slp_randtest_args_rand(args, p, spec, state);
            status = slp_run(ret, p, args->ptr, SLP_RUN_DEBUG);
            if (status != GR_SUCCESS)
            {
                slp_print(p);
                gr_ctx_println(ctx);
                TEST_FUNCTION_FAIL("status %d\n", status);
            }
        }
        slp_randtest_args_clear(args);
        _randtest_cur = NULL;

        /* copies compare equal, and differ after a change */
        {
            slp_randtest_args_t a, b;

            slp_randtest_args_init(a, p);
            slp_randtest_args_init(b, p);
            slp_randtest_args_rand(a, p, spec, state);
            slp_randtest_args_set(b, a);
            if (!slp_randtest_args_equal(a, b) || !slp_randtest_args_equal(b, a))
                TEST_FUNCTION_FAIL("copy not equal\n");

            for (k = 0; k < p->nr_args; k++)
            {
                if (b->is_array[k] && b->len[k] == 0)
                    continue;

                if (b->type[k] == SLP_Z64)
                    *(int64_t *) b->ptr[k] ^= 1;
                else if (b->type[k] == SLP_CARRY)
                    *(int *) b->ptr[k] = !*(int *) b->ptr[k];
                /* (x + 1 may be x for doubles; the top exponent bit is
                   set in at most one of x and x with it flipped, so at
                   most one is a NaN) */
                else if (_slp_ctx_float(ctx) == 32)
                    *(uint32_t *) b->ptr[k] ^= UINT32_C(1) << 30;
                else if (_slp_ctx_float(ctx))
                    *(uint64_t *) b->ptr[k] ^= UINT64_C(1) << 62;
                else
                    GR_MUST_SUCCEED(gr_add_ui(b->ptr[k], b->ptr[k], 1, ctx));

                /* x + 1 = x only in the zero ring */
                if (slp_randtest_args_equal(a, b) && gr_ctx_is_zero_ring(ctx) != T_TRUE)
                    TEST_FUNCTION_FAIL("changed argument %wd compares equal\n", k);

                slp_randtest_args_set(b, a);
                if (!slp_randtest_args_equal(a, b))
                    TEST_FUNCTION_FAIL("copy not equal after a change\n");

                /* NaNs of other signs and payloads compare equal */
                if (_slp_ctx_float(ctx) && b->type[k] == SLP_MAIN)
                {
                    _slp_word_set(a->ptr[k], (_slp_ctx_float(ctx) == 32)
                        ? UINT64_C(0x7fc00000) : UINT64_C(0x7ff8000000000000), ctx->sizeof_elem);
                    _slp_word_set(b->ptr[k], (_slp_ctx_float(ctx) == 32)
                        ? UINT64_C(0xff800001) : UINT64_C(0xfff0000000000001), ctx->sizeof_elem);
                    if (!slp_randtest_args_equal(a, b))
                        TEST_FUNCTION_FAIL("NaNs not equal\n");
                    slp_randtest_args_set(b, a);
                }
            }

            slp_randtest_args_clear(a);
            slp_randtest_args_clear(b);
        }

        /* a program is equivalent to the same program generated again */
        if (!slp_randtest_equivalent(p, q, spec, state, 2))
            TEST_FUNCTION_FAIL("not equivalent to itself\n");

        flint_rand_clear(s1);
        flint_rand_clear(s2);
        slp_randtest_spec_clear(spec);
        slp_randtest_spec_clear(spec2);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    /* programs that differ in the value returned, or in what they store */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_randtest_spec_t spec;
        slp_randtest_arg_ptr a;
        int which;

        gr_ctx_init_fmpz(ctx);

        /* (r: 8-bit entries, n in [1, 4], x in [-100, 100]) */
        slp_randtest_spec_init(spec);
        spec->args = a = flint_calloc(3, sizeof(slp_randtest_arg_struct));
        spec->nr_args = spec->alloc_args = 3;
        a[0].kind = SLP_RAND_ARG_BITS;
        a[0].hi = 8;
        a[1].kind = SLP_RAND_ARG_SIZE;
        a[1].mult = 1;
        a[1].lo = 1;
        a[1].hi = 4;
        a[2].kind = SLP_RAND_ARG_RANGE;
        a[2].lo = -100;
        a[2].hi = 100;

        for (which = 0; which < 2; which++)
        {
            _randtest_differ(p, ctx, which, 1);
            _randtest_differ(q, ctx, which, 2);

            if (!slp_randtest_equivalent(p, p, spec, state, 3))
                TEST_FUNCTION_FAIL("hand-written program not equivalent to itself\n");
            if (slp_randtest_equivalent(p, q, spec, state, 3))
                TEST_FUNCTION_FAIL("programs differing in %s are equivalent\n",
                        (which == 0) ? "the value returned" : "a store");

            slp_clear(p);
            slp_clear(q);
        }

        slp_randtest_spec_clear(spec);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
