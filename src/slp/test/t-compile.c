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
            flint_printf("\n");
            _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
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

    /* random programs of every preset: what compiles agrees with slp_run
       (programs needing more registers do not compile, yet) */
    for (iter = 0; iter < 300 * flint_test_multiplier(); iter++)
    {
        int over_z = n_randint(state, 4) == 0;
        gr_ctx_struct * ctx = over_z ? zz : limb;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_t p;
        slp_code_t f;
        int status;

        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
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
                flint_printf("\n");
                _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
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

    /* chains of ADC and SBB, with carries in from the carry before (in
       the flags, of either polarity), its negation, constants, an argument
       or a compare between */
    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val x[4], cy, acc, t;
        ulong xx[4];
        int cc;
        void * args[5];
        slong k, n = 1 + n_randint(state, 12);

        slp_init(p, limb);
        slp_fit_length(p, 6 * n + 8, 12 * n + 16, 0);
        for (k = 0; k < 4; k++)
            x[k] = slp_scalar(p, SLP_MAIN);
        cy = slp_scalar(p, SLP_CARRY);
        acc = x[0];

        for (k = 0; k < n; k++)
        {
            slp_val cin;

            switch (n_randint(state, 6))
            {
                case 0: cin = cy; break;
                case 1: cin = slp_not(p, cy); break;
                case 2: cin = slp_const_carry(p, (int) n_randint(state, 2)); break;
                case 3: cin = slp_lt(p, acc, x[n_randint(state, 4)]); break;
                case 4: t = slp_eq(p, acc, x[1]); cin = cy; acc = slp_sel(p, t, acc, x[2]); break;
                default: cin = cy;
            }

            if (n_randint(state, 2))
                slp_adc(p, &acc, &cy, acc, x[n_randint(state, 4)], cin);
            else
                slp_sbb(p, &acc, &cy, x[n_randint(state, 4)], acc, cin);
        }
        slp_return2(p, slp_sel(p, cy, acc, slp_not(p, acc)), cy);

        for (k = 0; k < 4; k++)
        {
            xx[k] = n_randtest(state);
            args[k] = xx + k;
        }
        cc = (int) n_randint(state, 2);
        args[4] = &cc;

        _compile_check_args(c, p, args, "carry chain");
        slp_clear(p);
    }

    /* spilling: loops and do loops carrying more values than there are
       registers, passed on permuted (so their copies, in slots, have
       cycles) or mixed, from arguments (most on the stack) */
    for (iter = 0; iter < 20 * flint_test_multiplier(); iter++)
    {
        slp_t p;
        slp_val cv[65], next[65], res[65], init[65], n, t, u;
        ulong x[64];
        int64_t nn = 1 + n_randint(state, 4);
        void * args[65];
        slong k, K = 8 + n_randint(state, 57), perm[64];
        int do_loop = n_randint(state, 2);

        for (k = 0; k < K; k++)
            perm[k] = k;
        for (k = 0; k < K; k++)
        {
            slong j = k + n_randint(state, K - k), tt = perm[k];

            perm[k] = perm[j];
            perm[j] = tt;
        }

        slp_init(p, limb);
        slp_fit_length(p, 4 * K + 16, 8 * K + 32, 4 * K + 8);
        n = slp_scalar(p, SLP_Z64);
        for (k = 0; k < K; k++)
            init[k] = slp_scalar(p, SLP_MAIN);

        if (do_loop)
        {
            /* the last carried value counts down from n */
            slp_do d;

            init[K] = n;
            d = slp_do_begin(p, K + 1, init);
            for (k = 0; k < K; k++)
                cv[k] = slp_do_carried(d, k);
            for (k = 0; k < K; k++)
                next[k] = (k % 3 == 0) ? slp_add(p, cv[perm[k]], cv[k]) : cv[perm[k]];
            next[K] = slp_sub(p, slp_do_carried(d, K), slp_const_z64(p, 1));
            slp_do_end(p, d, slp_lt(p, slp_const_z64(p, 0), next[K]), next, res);
        }
        else
        {
            slp_loop l = slp_loop_begin(p, n, 1, 1, K, init);

            for (k = 0; k < K; k++)
                cv[k] = slp_loop_carried(l, k);
            for (k = 0; k < K; k++)
                next[k] = (k % 3 == 0) ? slp_add(p, cv[perm[k]], cv[k]) : cv[perm[k]];
            slp_loop_end(p, l, next, res);
        }

        /* all of them, weighted, so that each is seen */
        t = res[0];
        u = res[0];
        for (k = 1; k < K; k++)
        {
            t = slp_add(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), res[k]);
            u = slp_xor(p, u, res[k]);
        }
        slp_return2(p, t, u);

        args[0] = &nn;
        for (k = 0; k < K; k++)
        {
            x[k] = n_randtest(state);
            args[1 + k] = x + k;
        }

        _compile_check_args(c, p, args, do_loop ? "wide do loop" : "wide loop");
        if (K > 32 && c->mir.nr_slot == 0)
            TEST_FUNCTION_FAIL("wide loop of %wd: no spills\n", K);
        slp_clear(p);
    }

    /* spilling, how much: a loop rotating K carried values needs K + 3
       registers in it (with n, the index and the next index), so there is
       nothing to spill up to K = 26, and little past it */
    {
        static const slong sizes[] = { 8, 20, 26, 27, 28, 29, 30 };
        slong s;

        for (s = 0; s < (slong) (sizeof(sizes) / sizeof(sizes[0])); s++)
        {
            slp_t p;
            slp_val cv[30], next[30], res[30], init[30], n, t;
            slong k, K = sizes[s];
            int64_t nn = 3;
            ulong x[30];
            void * args[31];
            slp_loop l;

            slp_init(p, limb);
            slp_fit_length(p, 4 * K + 16, 8 * K + 32, 4 * K + 8);
            n = slp_scalar(p, SLP_Z64);
            for (k = 0; k < K; k++)
                init[k] = slp_scalar(p, SLP_MAIN);
            l = slp_loop_begin(p, n, 1, 1, K, init);
            for (k = 0; k < K; k++)
                cv[k] = slp_loop_carried(l, k);
            for (k = 0; k < K; k++)
                next[k] = cv[(k + 1) % K];
            slp_loop_end(p, l, next, res);
            t = res[0];
            for (k = 1; k < K; k++)
                t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), res[k]);
            slp_return(p, t);

            args[0] = &nn;
            for (k = 0; k < K; k++)
            {
                x[k] = n_randtest(state);
                args[1 + k] = x + k;
            }

            _compile_check_args(c, p, args, "rotating loop");
            if (c->mir.nr_slot > FLINT_MAX(0, 2 * (K + 3 - 29)))
                TEST_FUNCTION_FAIL("rotating loop of %wd: %wd slots\n", K, c->mir.nr_slot);
            slp_clear(p);
        }
    }

    /* spilling: K values all live at once (made in order, used in reverse,
       each changing the result), for frames past 4095 bytes; past the slots
       there may be, unsupported */
    for (iter = 0; iter < 2 * flint_test_multiplier() + 5; iter++)
    {
        /* first: over the slots, then frames of 1, 3, 5 and 6 segments
           (and as many arguments as can be) */
        static const slong sizes[] = { 4000, 700, 1600, 2600, 3300 };
        slp_t p;
        slp_val x[4], * v, t;
        ulong xv[4];
        void * args[4];
        slong k, K = (iter < 5) ? sizes[iter] : 20 + n_randint(state, 3200);
        int status;

        slp_init(p, limb);
        slp_fit_length(p, 6 * K + 16, 6 * K + 16, 0);
        v = flint_malloc(K * sizeof(slp_val));
        for (k = 0; k < 4; k++)
            x[k] = slp_scalar(p, SLP_MAIN);
        for (k = 0; k < K; k++)
            v[k] = slp_mul(p, x[k % 4], slp_const_main(p, (ulong []) { 2 * k + 3 }));
        t = v[K - 1];
        for (k = K - 2; k >= 0; k--)
            t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        slp_return(p, t);

        for (k = 0; k < 4; k++)
        {
            xv[k] = n_randtest(state);
            args[k] = xv + k;
        }

        if (K > 3600)
        {
            slp_code_t f;

            slp_code_init(f);
            status = slp_compile(f, c, p, NULL);
            if (status != SLP_ERR_UNSUPPORTED)
                TEST_FUNCTION_FAIL("%wd live values: status %d\n", K, status);
            slp_code_clear(f);
        }
        else
        {
            _compile_check_args(c, p, args, "many live values");
            if (8 * c->mir.nr_slot < 4096 * ((K - 30) / 512))
                TEST_FUNCTION_FAIL("%wd live values: %wd slots\n", K, c->mir.nr_slot);
        }

        flint_free(v);
        slp_clear(p);
    }

    /* many arguments, all live to the end, and each changing the result
       (t = 3t ^ v[k]): those from 8 on are loaded from
       above a frame of many slots, beyond what one load reaches; past the
       arguments there may be, unsupported */
    for (iter = 0; iter < flint_test_multiplier() + 5; iter++)
    {
        static const slong sizes[] = { SLP_A64_MAX_ARGS + 1, 9, 600, 1500, 3000 };
        slp_t p;
        slp_val * v, t;
        ulong * xv;
        void ** args;
        slong k, N = (iter < 5) ? sizes[iter] : 9 + n_randint(state, 3000);

        slp_init(p, limb);
        slp_fit_length(p, 5 * N + 16, 5 * N + 16, 0);
        v = flint_malloc(N * sizeof(slp_val));
        xv = flint_malloc(N * sizeof(ulong));
        args = flint_malloc(N * sizeof(void *));
        for (k = 0; k < N; k++)
            v[k] = slp_scalar(p, SLP_MAIN);
        t = v[N - 1];
        for (k = N - 2; k >= 0; k--)
            t = slp_xor(p, slp_mul(p, t, slp_const_main(p, (ulong []) { 3 })), v[k]);
        slp_return(p, t);

        for (k = 0; k < N; k++)
        {
            xv[k] = n_randtest(state);
            args[k] = xv + k;
        }

        if (N > SLP_A64_MAX_ARGS)
        {
            slp_code_t f;
            int status;

            slp_code_init(f);
            status = slp_compile(f, c, p, NULL);
            if (status != SLP_ERR_UNSUPPORTED)
                TEST_FUNCTION_FAIL("%wd arguments: status %d\n", N, status);
            slp_code_clear(f);
        }
        else
            _compile_check_args(c, p, args, "many arguments");

        flint_free(v);
        flint_free(xv);
        flint_free(args);
        slp_clear(p);
    }

    /* spilling: large random programs of every preset, with operands drawn
       from all values, so that many are live */
    {
        slong nr_spilled = 0;

        for (iter = 0; iter < 10 * flint_test_multiplier(); iter++)
        {
            slp_randtest_opts_struct o;
            slp_randtest_spec_t spec;
            slp_t p;
            slp_code_t f;

            slp_randtest_opts_init(&o, limb, n_randint(state, SLP_RAND_MIXED + 1));
            o.nr_ins = 100 + n_randint(state, 400);
            o.nr_ret = (int) n_randint(state, 3);
            o.locality = n_randint(state, 200);
            o.w_op[SLP_OP_INV] = 0;
            o.w_op[SLP_OP_UDIVREM_2BY1] = 0;

            slp_init(p, limb);
            slp_randtest_spec_init(spec);
            slp_code_init(f);
            slp_randtest(p, spec, state, &o);

            if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("large program not compiled\n");
            nr_spilled += (c->mir.nr_slot != 0);
            if (_COMPILE_RUNS && !_compile_agrees(f, p, spec, state, 2))
            {
                slp_print(p);
                flint_printf("\n");
                _slp_code_print(c->code.data, c->code.len, SLP_ARCH_ARM64);
                TEST_FUNCTION_FAIL("large program disagrees\n");
            }

            slp_code_clear(f);
            slp_clear(p);
            slp_randtest_spec_clear(spec);
        }

        if (nr_spilled == 0)
            TEST_FUNCTION_FAIL("no large program spilled\n");
    }

    /* do loops on a compare made just before (so on its flags), stepping
       by more than 1 so that the conditions differ: x = s, 2s, ... while
       x < b, x <= b, not b < x, not b <= x, x == b or not x != b (all of
       which end; NOT inverts the condition on the flags) */
    {
        slong i;

        for (i = 0; i < 6; i++)
            {
                int64_t st, bound;

                for (st = 1; st <= 4; st++)
                    for (bound = -1; bound <= 13; bound++)
                    {
                        slp_t p;
                        slp_val s, b, x, cond, zero;
                        slp_do d;
                        void * args[2] = { &st, &bound };

                        slp_init(p, limb);
                        slp_fit_length(p, 16, 16, 8);
                        s = slp_scalar(p, SLP_Z64);
                        b = slp_scalar(p, SLP_Z64);
                        zero = slp_const_z64(p, 0);
                        d = slp_do_begin(p, 1, &zero);
                        x = slp_add(p, slp_do_carried(d, 0), s);
                        switch (i)
                        {
                            case 0: cond = slp_lt(p, x, b); break;
                            case 1: cond = slp_le(p, x, b); break;
                            case 2: cond = slp_not(p, slp_lt(p, b, x)); break;
                            case 3: cond = slp_not(p, slp_le(p, b, x)); break;
                            case 4: cond = slp_eq(p, x, b); break;
                            default: cond = slp_not(p, slp_ne(p, x, b)); break;
                        }
                        slp_do_end(p, d, cond, &x, &x);
                        slp_return(p, x);

                        _compile_check_args(c, p, args, "do on flags");
                        slp_clear(p);
                    }
            }
    }

    /* an n-limb add is three arguments (the length is unused), n times two
       loads, adds or adcs and a store, then a cset for the carry and ret */
    {
        slong n, k, nr_cset, nr_add;

        for (n = 1; n <= 8; n++)
        {
            slp_t p;
            slp_arr A, B, R;
            slp_val len, cy;
            slp_code_t f;

            slp_init(p, limb);
            slp_fit_length(p, 8 * n + 8, 8 * n + 16, 0);
            A = slp_input(p, SLP_MAIN);
            B = slp_input(p, SLP_MAIN);
            R = slp_output(p, SLP_MAIN);
            len = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, A, len);
            slp_arr_len(p, B, len);
            slp_arr_len(p, R, len);
            cy = slp_const_carry(p, 0);
            for (k = 0; k < n; k++)
            {
                slp_val r, i = slp_const_z64(p, k);

                slp_adc(p, &r, &cy, slp_load(p, A, i, 0), slp_load(p, B, i, 0), cy);
                slp_store(p, R, i, 0, r);
            }
            slp_return(p, cy);

            slp_code_init(f);
            if (slp_compile(f, c, p, NULL) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("add_n: not compiled\n");

            nr_cset = nr_add = 0;
            for (k = 0; k < c->mir.nr_ins; k++)
            {
                unsigned op = c->mir.ins[k].op;

                nr_cset += (op == A64M_CSET);
                nr_add += (op == A64M_ADDS || op == A64M_ADCS);
            }
            if (nr_cset != 1 || nr_add != n || c->mir.nr_ins != 4 * n + 5)
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("add_n %wd: %wd csets, %wd adds\n", n, nr_cset, nr_add);
            }

            slp_code_clear(f);
            slp_clear(p);
        }
    }

    /* not supported (yet): INV, MAIN values over Z, x86-64 */
    {
        slp_t p;
        slp_code_t f;
        slp_val r;
        slp_target_struct t;
        slp_opts_struct opts = { NULL, 0, NULL };

        slp_code_init(f);

        slp_init(p, limb);
        slp_fit_length(p, 8, 8, 8);
        r = slp_scalar(p, SLP_MAIN);
        slp_return(p, slp_inv(p, r));
        if (slp_compile(f, c, p, NULL) != SLP_ERR_UNSUPPORTED || f->entry != NULL)
            TEST_FUNCTION_FAIL("inv compiled\n");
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
