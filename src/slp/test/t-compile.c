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
#include "fmpz.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

typedef void (* _compile_boxed_fn)(uint64_t *, void * const *);

#if defined(__aarch64__) || defined(_M_ARM64)
# define _COMPILE_RUNS 1
#else
# define _COMPILE_RUNS 0
#endif

/* Whether the code of f does what slp_run does with p on nr sets of
 * arguments for spec. */
static int
_compile_agrees(const slp_code_t f, const slp_t p, const slp_randtest_spec_t spec,
        flint_rand_t state, slong nr)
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

        if (slp_run(ra, p, a->ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");
        ((_compile_boxed_fn) f->boxed)(rb, b->ptr);

        ok = slp_randtest_args_equal(a, b) && ra[0] == rb[0] && ra[1] == rb[1];
        if (!ok)
        {
            flint_printf("arguments:\n");
            slp_randtest_args_print(a);
            flint_printf("\nafter slp_run, returning %wu, %wu:\n", (ulong) ra[0], (ulong) ra[1]);
            slp_randtest_args_print(a);
            flint_printf("\nafter the code, returning %wu, %wu:\n", (ulong) rb[0], (ulong) rb[1]);
            slp_randtest_args_print(b);
            flint_printf("\n");
        }
    }

    slp_randtest_args_clear(a);
    slp_randtest_args_clear(b);
    return ok;
}

/* Compiles p, which must be supported, and checks it against slp_run on
 * args (when the host runs the code). */
static void
_compile_check_args(slp_compiler_t c, const slp_t p, void * const * args, const char * what)
{
    slp_code_t f;
    uint64_t ra[2] = { 0, 0 }, rb[2] = { 0, 0 };

    slp_code_init(f);
    if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
    {
        slp_print(p);
        flint_throw(FLINT_ERROR, "%s: not compiled\n", what);
    }

    if (_COMPILE_RUNS)
    {
        if (slp_run(ra, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "%s: slp_run failed\n", what);
        ((_compile_boxed_fn) f->boxed)(rb, args);
        if (ra[0] != rb[0] || ra[1] != rb[1])
        {
            slp_print(p);
            flint_throw(FLINT_ERROR, "%s: returned %wx, %wx, expected %wx, %wx\n", what,
                    (ulong) rb[0], (ulong) rb[1], (ulong) ra[0], (ulong) ra[1]);
        }
    }

    slp_code_clear(f);
}

TEST_FUNCTION_START(slp_compile, state)
{
    slp_compiler_t c;
    gr_ctx_t limb, zz;
    slong iter, nr_compiled = 0;

    slp_compiler_init(c);
    gr_ctx_init_limb(limb);
    gr_ctx_init_fmpz(zz);

    /* random programs without loops or ifs: what compiles agrees with
       slp_run (programs needing more registers do not compile, yet) */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        int over_z = n_randint(state, 4) == 0;
        gr_ctx_struct * ctx = over_z ? zz : limb;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_t p;
        slp_code_t f;
        int status;

        slp_randtest_opts_init(&o, ctx, SLP_RAND_STRAIGHT);
        o.nr_ins = 1 + n_randint(state, 80);
        o.nr_ret = (int) n_randint(state, 4) - 1;
        o.nr_scalars = n_randint(state, 12);
        o.edge = n_randint(state, 1001);
        o.locality = n_randint(state, 1001);
        o.w_op[SLP_OP_INV] = 0;
        o.w_op[SLP_OP_UDIVREM_2BY1] = 0;
        if (over_z)
            o.w_type[SLP_MAIN] = 0;

        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_code_init(f);
        slp_randtest(p, spec, state, &o);

        status = slp_compile(f, c, p, NULL);
        if (status == SLP_SUCCESS)
        {
            nr_compiled++;
            if (_COMPILE_RUNS && !_compile_agrees(f, p, spec, state, 4))
            {
                slp_print(p);
                flint_printf("\noptimised:\n");
                slp_print(&c->work);
                flint_printf("\n");
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("compiled code disagrees\n");
            }
            if (!_COMPILE_RUNS && (f->entry != NULL || c->code.len == 0))
                TEST_FUNCTION_FAIL("code for another host\n");
        }
        else if (status != SLP_ERR_UNSUPPORTED)
            TEST_FUNCTION_FAIL("status %d\n", status);

        slp_code_clear(f);
        slp_clear(p);
        slp_randtest_spec_clear(spec);
    }

    if (nr_compiled < 100 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd programs compiled\n", nr_compiled);

    /* constants of every shape, returned */
    {
        static const uint64_t w[] = {
            0, 1, 0xffff, 0x10000, 0xffff0000, 0x12340000ffff, UINT64_MAX,
            ~UINT64_C(0xff), ~UINT64_C(0xffff0000), UINT64_C(0x5555555555555555),
            UINT64_C(0x123456789abcdef0), UINT64_C(1) << 63, UINT64_C(0x8000000000000001),
            UINT64_C(0xffffffff00000000), UINT64_C(0x00ff00ff00ff00ff), 4095, 4096
        };
        slong i, n = sizeof(w) / sizeof(w[0]);

        for (i = 0; i < n; i++)
        {
            slp_t p;
            ulong x = w[i], y = ~w[i];

            slp_init(p, limb);
            slp_fit_length(p, 4, 4, 0);
            slp_return2(p, slp_const_main(p, &x), slp_const_main(p, &y));
            _compile_check_args(c, p, NULL, "constant");
            slp_clear(p);
        }
    }

    /* returned values moved to x0, x1 in every way */
    {
        int i, j;

        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
            {
                slp_t p;
                slp_val v[3];
                int64_t x[3] = { 11, -22, 33 };
                void * args[3] = { x, x + 1, x + 2 };

                slp_init(p, limb);
                slp_fit_length(p, 4, 4, 0);
                v[0] = slp_scalar(p, SLP_Z64);
                v[1] = slp_scalar(p, SLP_Z64);
                v[2] = slp_scalar(p, SLP_Z64);
                slp_return2(p, v[i], v[j]);
                _compile_check_args(c, p, args, "returns");
                slp_clear(p);
            }
    }

    /* loads and stores at constant indices beyond the immediate range,
       and at offsets from an index */
    {
        slp_t p;
        slp_arr x, y;
        slp_val i, n, t;
        ulong * xa = flint_malloc(6000 * sizeof(ulong));
        ulong * ya = flint_malloc(6000 * sizeof(ulong));
        int64_t ii = 3000, nn = 6000;
        void * args[4] = { xa, ya, &nn, &ii };
        slong k;

        for (k = 0; k < 6000; k++)
        {
            xa[k] = n_randtest(state);
            ya[k] = 0;
        }

        slp_init(p, limb);
        slp_fit_length(p, 32, 32, 0);
        x = slp_input(p, SLP_MAIN);
        y = slp_output(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        i = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, x, n);
        slp_arr_len(p, y, n);
        t = slp_add(p, slp_load(p, x, slp_const_z64(p, 5000), 0), slp_load(p, x, i, -2000));
        slp_store(p, y, slp_const_z64(p, 4095), 1, t);
        slp_store(p, y, i, 2999, slp_load(p, x, slp_const_z64(p, 0), 0));
        slp_store(p, y, i, -3000, slp_load(p, x, i, 0));
        slp_return2(p, t, slp_load(p, x, slp_const_z64(p, 5999), 0));
        _compile_check_args(c, p, args, "indices");

        if (_COMPILE_RUNS && (ya[4096] != xa[5000] + xa[1000] || ya[5999] != xa[0] || ya[0] != xa[3000]))
            TEST_FUNCTION_FAIL("indices: wrong stores\n");

        flint_free(xa);
        flint_free(ya);
        slp_clear(p);
    }

    /* limb shifts by variable counts, from 64 on giving 0 */
    {
        int64_t k;

        for (k = 0; k <= 70; k++)
        {
            slp_t p;
            slp_val a, n;
            ulong aa = n_randtest(state) | 1;
            void * args[2] = { &aa, &k };

            slp_init(p, limb);
            slp_fit_length(p, 4, 4, 0);
            a = slp_scalar(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            slp_return2(p, slp_mul_2exp(p, a, n), slp_div_2exp(p, a, n));
            _compile_check_args(c, p, args, "shifts");
            slp_clear(p);
        }
    }

    /* not supported (yet): loops, MAIN values over Z, x86-64 */
    {
        slp_t p;
        slp_code_t f;
        slp_loop l;
        slp_val r, init, next;
        slp_target_struct t;
        slp_opts_struct opts = { NULL, 0, NULL };

        slp_code_init(f);

        slp_init(p, limb);
        slp_fit_length(p, 8, 8, 8);
        r = slp_scalar(p, SLP_Z64);
        init = slp_const_z64(p, 0);
        l = slp_loop_begin(p, r, 1, 1, 1, &init);
        next = slp_add(p, slp_loop_carried(l, 0), slp_loop_index(l));
        slp_loop_end(p, l, &next, &r);
        slp_return(p, r);
        if (slp_compile(f, c, p, NULL) != SLP_ERR_UNSUPPORTED || f->entry != NULL)
            TEST_FUNCTION_FAIL("loop compiled\n");
        slp_clear(p);

        slp_init(p, zz);
        slp_fit_length(p, 4, 4, 0);
        r = slp_scalar(p, SLP_MAIN);
        slp_store(p, slp_output(p, SLP_MAIN), slp_const_z64(p, 0), 0, slp_add(p, r, r));
        slp_arr_len(p, 0, slp_const_z64(p, 1));
        if (slp_compile(f, c, p, NULL) != SLP_ERR_UNSUPPORTED || f->entry != NULL)
            TEST_FUNCTION_FAIL("fmpz compiled\n");
        slp_clear(p);

        slp_init(p, limb);
        slp_fit_length(p, 4, 4, 0);
        r = slp_scalar(p, SLP_Z64);
        slp_return2(p, slp_add(p, r, r), SLP_NONE);
        t.arch = SLP_ARCH_X86_64;
        t.features = 0;
        t.model = SLP_MODEL_GENERIC;
        t.vector_bits = 0;
        opts.target = &t;
        if (slp_compile(f, c, p, &opts) != SLP_ERR_UNSUPPORTED || f->entry != NULL)
            TEST_FUNCTION_FAIL("x86-64 compiled\n");
        slp_clear(p);

        slp_code_clear(f);
    }

    slp_compiler_clear(c);
    gr_ctx_clear(limb);
    gr_ctx_clear(zz);

    TEST_FUNCTION_END(state);
}
