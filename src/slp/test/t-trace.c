/*
    Copyright (C) 2027 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <string.h>
#include "test_helpers.h"
#include "gr.h"
#include "slp.h"
#include "slp/jit.h"

#define KB 1024

enum { TRACE_CALL, TRACE_LOOP, TRACE_END };

/* Sets p to nr rounds of calls of nr_func functions in turn, each given and returning two limbs.
 * That of size[k] = 0 does one ADD, and is called four times a round, and another does size[k] MULHIs and ADDs. */
static void
_trace_calls(slp_t p, const slong * size, slong nr_func, slong nr)
{
    slp_ptr g;
    slp_func fn[3];
    slp_val x[2], y, z;
    slp_arr a;
    slong k, j, i;

    for (j = 0; j < nr_func; j++)
    {
        fn[j] = slp_func_new(p);
        g = slp_func_body(p, fn[j]);
        x[0] = slp_scalar(g, SLP_MAIN);
        x[1] = slp_scalar(g, SLP_MAIN);
        slp_fit_length(g, 2 * size[j] + 2, 2 * size[j] + 1, 2);
        if (size[j] == 0)
            x[0] = slp_add(g, x[0], x[1]);
        for (k = 0; k < size[j]; k++)
        {
            y = slp_mulhi(g, x[0], x[1]);
            z = slp_add(g, x[0], y);
            x[0] = x[1];
            x[1] = z;
        }
        slp_return_n(g, x, 2);
    }

    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 2));
    z = slp_const_z64(p, 0);
    slp_fit_length(p, 4 + 12 * nr, 4 + 24 * nr, 8);
    x[0] = slp_load(p, a, z, 0);
    x[1] = slp_load(p, a, z, 1);
    for (k = 0; k < nr; k++)
        for (j = 0; j < nr_func; j++)
            for (i = 0; i < (size[j] == 0 ? 4 : 1); i++)
                slp_call(p, x, fn[j], x);
    slp_store(p, a, z, 0, x[0]);
    slp_store(p, a, z, 1, x[1]);
}

TEST_FUNCTION_START(slp_trace, state)
{
    slp_compiler_t c;
    slp_arena_struct a;
    slp_target_struct t;
    slong iter, nr_ok = 0, nr = 0, nr_loop = 0;

    slp_compiler_init(c);
    _slp_arena_init(&a);
    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;

    /* times of traces made by hand: code of len bytes, and 1000 instructions */
    for (iter = 0; iter < 2; iter++)
    {
        slp_trace_event_struct ev[12];
        slp_trace_struct T = { ev, 0, 1000, 4 * KB }, f[2] = { { NULL, 0, 500, 4 * KB }, { NULL, 0, 500, 32 * KB } };
        slp_iface_struct I[2];
        double size[2], miss[2], m0, m1;
        slong k;

        memset(I, 0, sizeof(I));
        I[1].at = 4 * KB;
        t.model = iter ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_GENERIC;
        _slp_code_caches(size, miss, &t);
        m0 = iter ? miss[0] : 0;        /* (there is no first) */
        m1 = m0 + miss[1];
        if (size[1] != 32 * KB || (size[0] != 0) != iter)
            TEST_FUNCTION_FAIL("caches\n");

#define TIME(x) \
        do { \
            double time = _slp_trace_time(&T, f, I, &t, &a); \
            if (fabs(time - (x)) > 1e-6 * (x)) \
                TEST_FUNCTION_FAIL("line %d: %g, not %g\n", __LINE__, time, (double) (x)); \
        } while (0)

        /* in all caches, in the second, and in none */
        TIME(1000);
        T.len = 16 * KB;
        TIME(1000 + 16 * KB * m0);
        T.len = 64 * KB;
        TIME(1000 + 64 * KB * m1);

        /* the small function, ten times from small code; and with the large one between, which takes the
           place of all */
        T.len = 1 * KB;
        T.nr = 10;
        for (k = 0; k < 10; k++)
        {
            ev[k].kind = TRACE_CALL;
            ev[k].f = 0;
            ev[k].at = 0;
        }
        TIME(1000 + 10 * 500);
        for (k = 0; k < 10; k += 2)
            ev[k].f = 1;
        TIME(1000 + 10 * 500 + 5 * 36 * KB * m1 + 1 * KB * m1);

        /* a loop of 3 iterations larger than the caches, and of 100 that is small, before code that is not */
        T.nr = 2;
        T.len = 64 * KB;
        ev[0].kind = TRACE_LOOP;
        ev[0].at = 0;
        ev[1].kind = TRACE_END;
        ev[1].at = 64 * KB;
        ev[1].trips = 3;
        TIME(1000 + 3 * 64 * KB * m1);
        ev[1].at = 4 * KB;
        ev[1].trips = 100;
        TIME(1000 + 64 * KB * m1);

        /* a call in two loops */
        T.nr = 5;
        T.len = 1 * KB;
        for (k = 0; k < 5; k++)
        {
            ev[k].kind = (k < 2) ? TRACE_LOOP : (k == 2) ? TRACE_CALL : TRACE_END;
            ev[k].f = 0;
            ev[k].at = 0;
            ev[k].trips = 10 * k;
        }
        TIME(1000 + 30 * 40 * 500);
        ev[3].trips = 0.5;
        TIME(1000 + 0.5 * 40 * 500);
        _slp_arena_reset(&a);
#undef TIME
    }

    /* those of random programs */
    for (iter = 0; iter < 500 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_randtest_spec_t spec;
        slp_randtest_opts_struct o;
        slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT, SLP_CALLS_NEVER };
        slp_trace_struct T;
        slp_code_t f;
        slong k, depth = 0, at = 0, loops = 0;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        slp_randtest_spec_init(spec);
        slp_randtest_opts_init(&o, ctx, (int) n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 60);
        slp_randtest(p, spec, state, &o);
        opts.target = n_randint(state, 2) ? &t : NULL;
        if (slp_compile(f, c, p, &opts) == SLP_SUCCESS)
        {
            nr++;
            _slp_arena_reset(&a);
            if (_slp_trace(&T, &c->mir, &c->work, c->code.len, &a))
            {
                nr_ok++;
                for (k = 0; k < T.nr; k++)
                {
                    depth += (T.ev[k].kind == TRACE_LOOP) - (T.ev[k].kind == TRACE_END);
                    loops += (T.ev[k].kind == TRACE_LOOP);
                    if (T.ev[k].kind == TRACE_CALL || depth < 0 || T.ev[k].at < at || T.ev[k].at > T.len)
                        TEST_FUNCTION_FAIL("events out of order\n");
                    at = T.ev[k].at;
                }
                nr_loop += (loops != 0);
                if (depth != 0 || _slp_trace_time(&T, NULL, NULL, &t, &a) < T.nr_ins)
                    TEST_FUNCTION_FAIL("time or loops of a random program\n");
            }
        }
        slp_randtest_spec_clear(spec);
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }
    if (c->host.arch != SLP_ARCH_UNKNOWN && (nr < iter / 2 || nr_ok < nr - nr / 10 || nr_loop < nr / 20))
        TEST_FUNCTION_FAIL("%wd programs, %wd compiled, %wd with traces, %wd with loops\n", iter, nr, nr_ok, nr_loop);

    /* which functions slp_compile calls: how many of them it should, where the code in place of all
       calls is small, fits in the cache, or does not */
    for (iter = 0; iter < 2 * 6; iter++)
    {
        static const struct { slong nr_func, size[3], nr, want; } P[6] = {
            { 1, { 100 }, 3, 0 }, { 1, { 100 }, 6, 0 }, { 1, { 100 }, 60, 1 },
            { 2, { 100, 0 }, 60, 1 }, { 2, { 100, 90 }, 50, 2 }, { 3, { 0, 100, 90 }, 50, 2 } };
        slong w = iter / 2, nr_func[3], k, n[3] = { 0, 0, 0 };
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_compiler_t d;
        slp_opts_struct opts = { &t, 0, SLP_OBJECTIVE_DEFAULT, SLP_CALLS_DEFAULT };
        slp_trace_struct T;
        size_t len[3];

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        slp_compiler_init(d);
        _trace_calls(p, P[w].size, P[w].nr_func, P[w].nr);
        t.model = (iter % 2) ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_GENERIC;
        for (k = 0; k < 3; k++)
        {
            opts.calls = (k == 0) ? SLP_CALLS_DEFAULT : (k == 1) ? SLP_CALLS_NEVER : SLP_CALLS_ALWAYS;
            if (slp_compile(f, d, p, &opts) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("not compiled\n");
            len[k] = d->code.len;
            nr_func[k] = d->nr_func;
            /* (calls are not tried in a small program) */
            if (k == 0 && (d->fcode.len == 0) != (w == 0))
                TEST_FUNCTION_FAIL("program %wd: calls tried or not\n", w);
        }
        if (nr_func[0] != P[w].want || nr_func[1] != 0 || nr_func[2] != P[w].nr_func
                || (len[0] == len[1]) != (P[w].want == 0) || (P[w].want == P[w].nr_func && len[0] != len[2]))
            TEST_FUNCTION_FAIL("program %wd, model %wd: %wd, %wd, %wd functions, %wu, %wu, %wu bytes\n", w, iter % 2,
                    nr_func[0], nr_func[1], nr_func[2], (ulong) len[0], (ulong) len[1], (ulong) len[2]);

        /* the calls in the trace of the last of these */
        _slp_arena_reset(&a);
        if (!_slp_trace(&T, &d->mir, &d->work, len[2], &a))
            TEST_FUNCTION_FAIL("no trace\n");
        for (k = 0; k < T.nr; k++)
            if (T.ev[k].kind == TRACE_CALL && T.ev[k].f < 3)
                n[T.ev[k].f]++;
        for (k = 0; k < 3; k++)
            if (n[k] != ((k >= P[w].nr_func) ? 0 : (P[w].size[k] == 0) ? 4 * P[w].nr : P[w].nr))
                TEST_FUNCTION_FAIL("program %wd: %wd calls of function %wd in the trace\n", w, n[k], k);

        /* and what it computes, on the host */
        opts.target = NULL;
        opts.calls = SLP_CALLS_DEFAULT;
        if (slp_compile(f, d, p, &opts) == SLP_SUCCESS)
        {
            ulong x[2], y[2];
            void * ax = x, * ay = y;

            for (k = 0; k < 2; k++)
                x[k] = y[k] = n_randlimb(state);
            if (slp_run(NULL, p, &ax, 0) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("slp_run\n");
            ((void (*)(uint64_t *, void * const *)) f->boxed)(NULL, &ay);
            if (x[0] != y[0] || x[1] != y[1])
                TEST_FUNCTION_FAIL("wrong\n");
        }
        slp_compiler_clear(d);
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    _slp_arena_clear(&a);
    slp_compiler_clear(c);
    TEST_FUNCTION_END(state);
}

#undef KB
