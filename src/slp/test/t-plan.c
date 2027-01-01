/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "dfloat.h"
#include "gr.h"
#include "mpn_mod.h"
#include "slp.h"

typedef void (* _plan_boxed_fn)(uint64_t *, void * const *);

#define CHECK(c) do { if (!(c)) TEST_FUNCTION_FAIL("line %d: %s\n", __LINE__, #c); } while (0)

/* Whether l is the layout as the ring has it, of these lanes. */
static int
_plan_is(const slp_layout_struct * l, slp_type_t type, gr_ctx_t ctx, int lanes, int shared)
{
    slp_layout_t e;

    if (slp_layout_native(e, type, ctx, lanes) != SLP_SUCCESS)
        return 0;
    e->shared = shared;
    return slp_layout_equal(l, e);
}

TEST_FUNCTION_START(slp_plan, state)
{
    slp_compiler_t c;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    slong ring;

    slp_compiler_init(c);
    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_ARM64;        /* (any host) */
    opts.target = &t;

    for (ring = 0; ring < 5; ring++)
    {
        gr_ctx_t ctx;
        slp_t p, z;
        slp_plan_t plan;
        slp_layout_t l, l1;
        slp_val n, s, f, x;
        slp_arr a, b, r;
        int j;

        switch (ring)
        {
            case 0: gr_ctx_init_limb(ctx); break;
            case 1: gr_ctx_init_uint(ctx, 8); break;
            case 2: GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0)); break;
            case 3: gr_ctx_init_ffloat(ctx); break;
            default: _slp_randtest_nmod(ctx, state);
        }

        /* (n, s, f, a[n], b[n], r[n]) -> r[0] = s a[0], and returns
           it with f */
        slp_init(p, ctx);
        n = slp_scalar(p, SLP_Z64);
        s = slp_scalar(p, SLP_MAIN);
        f = slp_scalar(p, SLP_CARRY);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_Z64);
        r = slp_output(p, SLP_MAIN);
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        slp_arr_len(p, r, n);
        x = slp_const_z64(p, 0);
        slp_fit_length(p, 10, 10, 10);
        s = slp_mul(p, s, slp_load(p, a, x, 0));
        slp_store(p, r, x, 0, s);
        slp_return2(p, s, f);
        CHECK(slp_verify(NULL, p) == SLP_SUCCESS);

        /* one instance */
        slp_plan_init(plan, p, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
        CHECK(plan->objective == SLP_OBJECTIVE_LATENCY && plan->lanes == 1);
        CHECK(plan->target.arch == t.arch && plan->fp == 0);
        CHECK(plan->nr_ret == 2);
        CHECK(_plan_is(plan->args + 0, SLP_Z64, ctx, 1, 0));
        CHECK(_plan_is(plan->args + 3, SLP_MAIN, ctx, 1, 0));
        slp_layout_native(l, SLP_MAIN, ctx, 4);
        slp_plan_fix(plan, 3, l);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
        slp_plan_clear(plan);

        /* a batch, planned twice */
        slp_plan_init(plan, p, 1);
        for (j = 0; j < 2; j++)
        {
            opts.objective = j ? SLP_OBJECTIVE_LATENCY : SLP_OBJECTIVE_DEFAULT;
            opts.fp = j ? SLP_FP_REASSOC : 0;
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            CHECK(plan->objective == (j ? SLP_OBJECTIVE_LATENCY : SLP_OBJECTIVE_THROUGHPUT));
            CHECK(plan->fp == opts.fp);
        }
        opts.objective = SLP_OBJECTIVE_DEFAULT;
        opts.fp = 0;
        CHECK(plan->args[0].shared && !plan->args[1].shared && !plan->args[2].shared);
        CHECK(!plan->args[3].shared && !plan->args[4].shared && !plan->args[5].shared);

        /* the lanes of a layout fixed are those of all that varies */
        slp_plan_fix(plan, 3, l);
        slp_plan_share(plan, 4, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
        CHECK(plan->lanes == 4);
        CHECK(_plan_is(plan->args + 0, SLP_Z64, ctx, 1, 1));
        CHECK(_plan_is(plan->args + 1, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 2, SLP_Z64, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 3, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->args + 4, SLP_Z64, ctx, 1, 1));
        CHECK(_plan_is(plan->args + 5, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->ret + 0, SLP_MAIN, ctx, 4, 0));
        CHECK(_plan_is(plan->ret + 1, SLP_Z64, ctx, 4, 0));

        /* a shared one fixed does not matter to them; others must agree */
        slp_layout_native(l1, SLP_Z64, ctx, 1);
        l1->shared = 1;
        slp_plan_fix(plan, 4, l1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);
        slp_plan_fix_native(plan, 5);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_share(plan, 5, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);
        slp_plan_share(plan, 3, 0);
        slp_plan_fix_native(plan, 5);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 1);

        /* written and shared; a length that varies */
        slp_plan_share(plan, 5, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
        slp_plan_share(plan, 5, 0);
        slp_plan_share(plan, 0, 0);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_share(plan, 0, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);

        /* layouts not valid, or not supported */
        for (j = 0; j < 5; j++)
        {
            *l1 = *l;
            if (j == 0) l1->lanes = 0;
            if (j == 1) l1->shared = 1;
            if (j == 2) l1->word = (l->word == 64) ? 32 : 64;
            if (j == 3) l1->kind ^= SLP_WORD_UINT ^ SLP_WORD_FLOAT;
            if (j == 4) l1->radix = l1->digit = 7;
            slp_plan_fix(plan, 3, l1);
            CHECK(slp_plan(plan, c, p, &opts) == ((j == 4) ? SLP_ERR_UNSUPPORTED : SLP_ERR_ARG));
        }
        slp_plan_fix(plan, 3, l);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 4);

        /* no JIT; another program */
        t.arch = SLP_ARCH_UNKNOWN;
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        t.arch = SLP_ARCH_ARM64;
        slp_init(z, ctx);
        CHECK(slp_plan(plan, c, z, &opts) == SLP_ERR_ARG);
        slp_plan_clear(plan);

        /* no arguments, and nothing returned */
        slp_plan_init(plan, z, 1);
        CHECK(slp_plan(plan, c, z, &opts) == SLP_SUCCESS && plan->nr_ret == 0 && plan->lanes == 1);
        slp_plan_clear(plan);

        slp_clear(z);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* how many instances there are: r = a b + r of doubles, in lanes if they
       are many, but not if there is one; the loop over the blocks is said to
       be as long */
    {
        static const double ms[] = { 0, 1, 2, 3, 100, 1e6, -1 };
        gr_ctx_t ctx;
        slp_t p, q;
        slp_plan_t plan;
        slp_val z;
        slp_arr a, b, r;
        slong ix;
        int i, many = 0;

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(p, ctx);
        slp_fit_length(p, 8, 8, 0);
        r = slp_inplace(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_MAIN);
        z = slp_const_z64(p, 0);
        slp_arr_len(p, r, slp_const_z64(p, 4));
        slp_arr_len(p, a, slp_const_z64(p, 4));
        slp_arr_len(p, b, slp_const_z64(p, 4));
        for (i = 0; i < 4; i++)
        {
            slp_fit_length(p, 8, 8, 0);
            slp_store(p, r, z, i, slp_fma(p, slp_load(p, a, z, i), slp_load(p, b, z, i), slp_load(p, r, z, i)));
        }
        slp_plan_init(plan, p, 1);
        for (i = 0; i < (int) (sizeof(ms) / sizeof(ms[0])); i++)
        {
            double x;

            slp_plan_expect(plan, ms[i]);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            if (i == 0) many = plan->lanes;
            CHECK(many > 1 && plan->lanes == ((ms[i] == 1) ? 1 : (ms[i] == 2 || ms[i] == 3) ? 2 : many));
            slp_init(q, ctx);
            CHECK(slp_batch(q, p, plan) == SLP_SUCCESS);
            for (ix = 0; q->ins[ix].op != SLP_OP_LOOP_BEGIN; ix++) ;
            x = _slp_loop_expected(q->ins + ix) * plan->lanes;
            CHECK((ms[i] <= 0) ? x == 0 : (x >= ms[i] / 1.23 && x < 1.23 * (ms[i] + plan->lanes)));
            slp_clear(q);
        }
        slp_plan_clear(plan);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* the word chosen, if nothing is said of it: r[i] = a[i] b[i] + s for i < n mod
       m, by the size of the arrays, for a machine whose memory is slow.  Only n matters: over the ring of elements of 64 bits as
       over that of 32, the code is the same */
    {
        static const struct { ulong m; double n; int word; } want[] = {
            { 251, 0, 0 }, { 251, 1000, 0 }, { 251, 1e7, 8 }, { 256, 1e7, 8 }, { 257, 1e7, 16 },
            { 65521, 1e7, 16 }, { 65537, 1e7, 0 }, { 65521, 1000, 0 },
            { 4294967291, 1000, 0 }, { 4294967291, 1e7, 0 }, { 4294967311, 1e7, 64 } };
        slp_target_struct gc;
        slp_opts_struct o = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
        unsigned char * code = NULL;
        size_t len = 0;
        int i, batch, nr, ring;

        memset(&gc, 0, sizeof(gc));
        gc.arch = SLP_ARCH_X86_64;
        gc.model = SLP_MODEL_GOLDEN_COVE;
        gc.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI1 | SLP_X86_BMI2 | SLP_X86_EVEX;
        o.target = &gc;

        for (i = 0; i < (int) (sizeof(want) / sizeof(want[0])); i++)
        for (batch = 0; batch < 2; batch++)
        for (ring = (want[i].m > UINT32_MAX) ? 64 : 32; ring <= 64; ring *= 2)
        {
            int word = want[i].word ? want[i].word : 32;
            gr_ctx_t ctx;
            slp_t p;
            slp_plan_t plan;
            slp_code_t f;
            slp_layout_t l;
            slp_arr a, b, r;
            slp_val n, v, t0;
            slp_loop lo;

            if (ring == 32)
                GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, (unsigned int) want[i].m));
            else
                gr_ctx_init_nmod(ctx, want[i].m);
            slp_init(p, ctx);
            slp_code_init(f);
            slp_fit_length(p, 10, 10, 10);
            r = slp_output(p, SLP_MAIN);
            a = slp_input(p, SLP_MAIN);
            b = slp_input(p, SLP_MAIN);
            v = slp_scalar(p, SLP_MAIN);
            n = batch ? slp_const_z64(p, 4) : slp_scalar(p, SLP_Z64);
            nr = batch ? 4 : 1;
            slp_arr_len(p, r, n);
            slp_arr_len(p, a, n);
            slp_arr_len(p, b, n);
            lo = slp_loop_begin(p, n, 0, 1, 0, NULL);
            slp_loop_independent(p, lo);
            if (!batch && want[i].n != 0)
                slp_loop_expect(p, lo, want[i].n);
            t0 = slp_fma(p, slp_load(p, a, lo.index, 0), slp_load(p, b, lo.index, 0), v);
            slp_store(p, r, lo.index, 0, t0);
            slp_loop_end(p, lo, NULL, NULL);

#define WORDS(wr, wa, wb, wv) CHECK(slp_plan(plan, c, p, &o) == SLP_SUCCESS && plan->args[0].word == (wr) \
        && plan->args[1].word == (wa) && plan->args[2].word == (wb) && plan->args[3].word == (wv))

            slp_plan_init(plan, p, batch);
            if (batch)
                slp_plan_expect(plan, want[i].n / nr);
            /* (a scalar is an array, but not of one instance) */
            WORDS(word, word, word, batch ? word : ring);
            /* (with elements of 64 bits, if the target has their products) */
            CHECK(plan->lanes == 1 || batch);
            CHECK(plan->lanes > 1 || !batch || word == 64);
            CHECK(plan->args[0].lanes == plan->lanes && plan->args[1].lanes == plan->lanes);
            CHECK(slp_compile_plan(f, c, p, plan) == SLP_SUCCESS);
            if (ring == 32)
            {
                len = c->code.len;
                code = flint_realloc(code, len);
                memcpy(code, c->code.data, len);
            }
            else if (word != 64)
                CHECK(c->code.len == len && memcmp(c->code.data, code, len) == 0);

            /* by the caches of the host, if it is that: with larger ones the arrays
               are in them, and with smaller ones they are not */
            if (want[i].n == 1e7 && want[i].m <= 65536)
            {
                slp_target_struct host = c->host;
                slp_memory_struct mem[SLP_MEMORIES];
                double old[2] = { c->cache[0], c->cache[1] };
                int known = c->caches;

                c->host = gc;
                c->caches = 1;
                c->cache[0] = 1e9;
                c->cache[1] = 0;
                WORDS(32, 32, 32, batch ? 32 : ring);
                c->cache[1] = 1e10;
                _slp_compiler_memory(mem, c, &gc);
                CHECK(mem[0].size == 1e9 && mem[1].size == 1e10);
                c->cache[1] = 0;
                _slp_compiler_memory(mem, c, &gc);
                CHECK(mem[0].size == 1e9 && mem[1].size == 1e9);
                c->cache[0] = 1e6;
                c->cache[1] = 2e6;
                WORDS(word, word, word, batch ? word : ring);
                /* (the tables, if they are not known, or for another machine) */
                c->caches = -1;
                c->cache[0] = c->cache[1] = 1e9;
                WORDS(word, word, word, batch ? word : ring);
                c->caches = 1;
                c->cache[0] = 1e9;
                c->host.features ^= SLP_X86_ADX;
                WORDS(word, word, word, batch ? word : ring);
                c->host = host;
                c->caches = known;
                c->cache[0] = old[0];
                c->cache[1] = old[1];
            }

            /* what is said stays */
            slp_plan_word(plan, ring);
            WORDS(ring, ring, ring, ring);
            slp_plan_word(plan, 0);
            if (want[i].m <= 65536)
            {
                CHECK(slp_arr_word(p, a, 16) == SLP_SUCCESS);
                WORDS(word, 16, word, batch ? word : ring);
                CHECK(slp_arr_word(p, a, ring) == SLP_SUCCESS);
                slp_layout_native(l, SLP_MAIN, ctx, plan->lanes);
                l->word = 16;
                slp_plan_fix(plan, 2, l);
                WORDS(word, word, 16, batch ? word : ring);
                CHECK(plan->lanes == l->lanes);
            }
            slp_plan_clear(plan);
            slp_code_clear(f);
            slp_clear(p);
            gr_ctx_clear(ctx);
#undef WORDS
        }
        flint_free(code);
    }

    /* n of several limbs: elements of as many words, one instance at a time: r[i] = a[i] s */
    if (FLINT_BITS == 64)
    {
        static const ulong m[3] = { 5, 0, 7 };
        gr_ctx_t ctx;
        slp_t p, q;
        slp_plan_t plan;
        slp_layout_t l;
        slp_code_t f;
        slp_arr a, r;
        slp_val s, z;
        int batch, j;

        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, m, 3));
        slp_init(p, ctx);
        r = slp_output(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        s = slp_scalar(p, SLP_MAIN);
        z = slp_const_z64(p, 0);
        slp_arr_len(p, r, slp_const_z64(p, 2));
        slp_arr_len(p, a, slp_const_z64(p, 2));
        for (j = 0; j < 2; j++)
        {
            slp_fit_length(p, 3, 3, 0);
            slp_store(p, r, z, j, slp_mul(p, slp_load(p, a, z, j), s));
        }
        slp_code_init(f);
        for (batch = 0; batch < 2; batch++)
        {
            slp_plan_init(plan, p, batch);
            slp_plan_expect(plan, 1e9);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->lanes == 1);
            for (j = 0; j < 3; j++)
            {
                /* (whatever the form, for which see below) */
                *l = plan->args[j];
                l->form = SLP_FORM_PLAIN;
                CHECK(_plan_is(l, SLP_MAIN, ctx, 1, 0) && l->nr_words == 3 && l->word == 64);
            }
            CHECK(slp_compile_plan(f, c, p, plan) == SLP_SUCCESS);
            slp_plan_word(plan, 64);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            slp_plan_word(plan, 32);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_word(plan, 0);

            /* (not of other words, nor interleaved) */
            slp_layout_native(l, SLP_MAIN, ctx, 1);
            slp_plan_fix(plan, 1, l);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            l->nr_words = 2;
            slp_plan_fix(plan, 1, l);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
            slp_layout_native(l, SLP_MAIN, ctx, 4);
            slp_plan_fix(plan, 1, l);
            CHECK(slp_plan(plan, c, p, &opts) == (batch ? SLP_ERR_UNSUPPORTED : SLP_ERR_ARG));
            slp_plan_share(plan, 1, 0);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS);
            if (batch)
            {
                slp_init(q, ctx);
                plan->lanes = 2;
                CHECK(slp_batch(q, p, plan) == SLP_ERR_UNSUPPORTED);
                slp_clear(q);
            }
            slp_plan_clear(plan);
        }
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* Montgomery's form: chosen for r = a^(2^16) s, not for r = a + s, and only for n odd */
    for (int i = 0; i < 3 && FLINT_BITS == 64; i++)
    {
        static const ulong m[2][3] = { { UWORD(0x1eabfffeb153ffff), UWORD(0x6730d2a0f6b0f624), UWORD(0x1a0111ea397fe69a) },
                                       { UWORD(0x1eabfffeb153fffe), UWORD(0x6730d2a0f6b0f624), UWORD(0x1a0111ea397fe69a) } };
        int odd = (i != 1), sum = (i == 2), batch, j, k;
        gr_ctx_t ctx;
        slp_t p;
        slp_plan_t plan;
        slp_target_struct tx;
        slp_opts_struct ox = { &tx, 0, SLP_OBJECTIVE_DEFAULT };
        slp_layout_t l;
        slp_code_t f;
        slp_arr a, r;
        slp_val s, z, x;

        /* (where there are two chains of carries, by which it gains clearly) */
        memset(&tx, 0, sizeof(tx));
        tx.arch = SLP_ARCH_X86_64;
        tx.features = SLP_X86_BMI2 | SLP_X86_ADX;
        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, m[!odd], 3));
        CHECK(_slp_form_fits(ctx) == odd);
        slp_init(p, ctx);
        r = slp_output(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        s = slp_scalar(p, SLP_MAIN);
        z = slp_const_z64(p, 0);
        slp_arr_len(p, r, slp_const_z64(p, 1));
        slp_arr_len(p, a, slp_const_z64(p, 1));
        slp_fit_length(p, 20, 20, 0);
        x = slp_load(p, a, z, 0);
        for (j = 0; j < 16 && !sum; j++)
            x = slp_mul(p, x, x);
        slp_store(p, r, z, 0, sum ? slp_add(p, x, s) : slp_mul(p, x, s));
        slp_code_init(f);

        for (batch = 0; batch < 2; batch++)
        {
            int form = (odd && !sum) ? SLP_FORM_MONTGOMERY : SLP_FORM_PLAIN;

            slp_plan_init(plan, p, batch);
            CHECK(slp_plan(plan, c, p, &ox) == SLP_SUCCESS);
            /* (a scalar is as the ring has it, unless it varies) */
            CHECK(plan->args[0].form == form && plan->args[1].form == form);
            CHECK(plan->args[2].form == (batch ? form : SLP_FORM_PLAIN));
            /* (chosen again, it is the same) */
            CHECK(slp_plan(plan, c, p, &ox) == SLP_SUCCESS && plan->args[0].form == form);

            /* as the code for it has it, for the host: on data that is packed and unpacked */
            if (c->host.arch != SLP_ARCH_UNKNOWN)
            {
                ulong v[3][9], d[3][9], w[3], ww[3];
                int64_t nr = batch ? 3 : 1;
                void * args[6];

                CHECK(slp_plan(plan, c, p, NULL) == SLP_SUCCESS);
                CHECK(slp_compile_plan(f, c, p, plan) == SLP_SUCCESS);
                for (j = 0; j < 9; j++)
                    GR_MUST_SUCCEED(gr_randtest(v[j / 3] + 3 * (j % 3), state, ctx));
                for (j = 0; j < 3; j++)
                    slp_pack(d[j], plan->args + j, v[j], 1, 1, nr, ctx);
                args[0] = d[0];
                args[1] = d[1];
                for (j = 0; j < 3; j++)
                    args[2 + j] = batch ? (j == 0) ? (void *) d[2] : (void *) &nr : (void *) (d[2] + j);
                ((_plan_boxed_fn) f->boxed)(NULL, args);
                slp_unpack(v[0], 1, d[0], plan->args, 1, nr, ctx);
                for (j = 0; j < nr; j++)
                {
                    GR_MUST_SUCCEED(gr_set(w, v[1] + 3 * j, ctx));
                    for (k = 0; k < 16 && !sum; k++)
                        GR_MUST_SUCCEED(gr_sqr(w, w, ctx));
                    GR_MUST_SUCCEED(sum ? gr_add(ww, w, v[2] + 3 * j, ctx) : gr_mul(ww, w, v[2] + 3 * j, ctx));
                    CHECK(memcmp(ww, v[0] + 3 * j, sizeof(ww)) == 0);
                }
            }

            /* what the caller says is kept: all as in p, */
            for (j = 0; j < 3; j++)
                slp_plan_fix_native(plan, j);
            CHECK(slp_plan(plan, c, p, &ox) == SLP_SUCCESS);
            for (j = 0; j < 3; j++)
                CHECK(plan->args[j].form == SLP_FORM_PLAIN);
            /* or one array in the form, where the ring has it, */
            slp_layout_native(l, SLP_MAIN, ctx, 1);
            l->form = SLP_FORM_MONTGOMERY;
            slp_plan_fix(plan, 1, l);
            CHECK(slp_plan(plan, c, p, &ox) == (odd ? SLP_SUCCESS : SLP_ERR_UNSUPPORTED));
            CHECK(plan->args[1].form == SLP_FORM_MONTGOMERY && (!odd || plan->args[0].form == SLP_FORM_PLAIN));
            /* which a scalar that is passed is not, */
            slp_plan_fix_native(plan, 1);
            l->shared = batch;
            slp_plan_fix(plan, 2, l);
            CHECK(slp_plan(plan, c, p, &ox) == (odd ? SLP_ERR_ARG : SLP_ERR_UNSUPPORTED));
            /* and there is no other */
            l->shared = 0;
            l->form = 2;
            slp_plan_fix(plan, 1, l);
            CHECK(slp_plan(plan, c, p, &ox) == SLP_ERR_UNSUPPORTED);
            slp_plan_clear(plan);
        }

        /* the argument of a program */
        p->args[1].form = SLP_FORM_MONTGOMERY;
        CHECK(slp_verify(NULL, p) == (odd ? SLP_SUCCESS : SLP_ERR_ARG));
        if (odd)
        {
            char * str;

            GR_MUST_SUCCEED(slp_get_str(&str, p));
            CHECK(strstr(str, " as montgomery") != NULL);
            flint_free(str);
            slp_plan_init(plan, p, 0);
            slp_plan_fix_native(plan, 1);
            CHECK(slp_plan(plan, c, p, &ox) == SLP_SUCCESS && plan->args[1].form == SLP_FORM_MONTGOMERY);
            slp_plan_clear(plan);
        }
        p->args[1].form = 2;
        CHECK(slp_verify(NULL, p) == SLP_ERR_ARG);
        p->args[1].form = SLP_FORM_PLAIN;
        p->args[2].form = SLP_FORM_MONTGOMERY;
        CHECK(slp_verify(NULL, p) == SLP_ERR_ARG);
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* functions that are called: r = f(f(f(f(a, s), s), s), s) with f(x, y) = x^(2^8) y, which has, if i = 1,
       more arguments (of limbs) than calls may, and if i = 2, values of several lanes */
    for (int i = 0; i < 3 && FLINT_BITS == 64; i++)
    {
        static const ulong m[3] = { UWORD(0x1eabfffeb153ffff), UWORD(0x6730d2a0f6b0f624), UWORD(0x1a0111ea397fe69a) };
        slong nr_args = (i == 1) ? 90 : 2, j, k;
        gr_ctx_t ctx;
        slp_t p, q;
        slp_ptr g;
        slp_plan_t plan;
        slp_target_struct tx;
        slp_opts_struct o = { &tx, 0, SLP_OBJECTIVE_DEFAULT };
        slp_code_t f;
        slp_arr a, r;
        slp_val v[90], z, x;
        slp_func fn;
        int batch, calls;

        /* (as above) */
        memset(&tx, 0, sizeof(tx));
        tx.arch = SLP_ARCH_X86_64;
        tx.features = SLP_X86_BMI2 | SLP_X86_ADX;
        GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, m, 3));
        slp_init(p, ctx);
        fn = slp_func_new(p);
        g = slp_func_body(p, fn);
        for (j = 0; j < nr_args; j++)
            v[j] = slp_scalar(g, SLP_MAIN);
        slp_fit_length(g, 110, 110, 1);
        x = v[0];
        for (j = 0; j < 8; j++)
            x = slp_mul(g, x, x);
        x = slp_mul(g, x, v[1]);
        for (j = 2; j < nr_args; j++)
            x = slp_add(g, x, v[j]);
        if (i == 2)
            x = slp_extract(g, slp_broadcast(g, x, 2), 1);
        slp_return_n(g, &x, 1);

        r = slp_output(p, SLP_MAIN);
        a = slp_input(p, SLP_MAIN);
        v[1] = slp_scalar(p, SLP_MAIN);
        z = slp_const_z64(p, 0);
        slp_arr_len(p, r, slp_const_z64(p, 1));
        slp_arr_len(p, a, slp_const_z64(p, 1));
        for (j = 2; j < nr_args; j++)
            v[j] = v[1];
        slp_fit_length(p, 6, 6, 4 * 91);
        v[0] = slp_load(p, a, z, 0);
        for (j = 0; j < 4; j++)
            slp_call(p, v, fn, v);
        slp_store(p, r, z, 0, v[0]);
        slp_code_init(f);

        for (batch = 0; batch < 2; batch++)
            for (calls = 0; calls < 2; calls++)
            {
                ulong x1[3][9], d[3][9], w[3];
                int64_t nr = batch ? 3 : 1;
                void * args[6];

                o.calls = calls ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT;
                slp_plan_init(plan, p, batch);
                CHECK(slp_plan(plan, c, p, &o) == SLP_SUCCESS && plan->calls == o.calls);
                CHECK(i == 2 || plan->args[0].form == SLP_FORM_MONTGOMERY);
                if (batch)
                {
                    slp_init(q, ctx);
                    CHECK(slp_batch(q, p, plan) == (i == 2 ? SLP_ERR_UNSUPPORTED : SLP_SUCCESS));
                    CHECK(i == 2 || _slp_has_op(q, SLP_OP_CALL) == calls);
                    slp_clear(q);
                }

                /* (for the host, and then what it gives) */
                o.target = NULL;
                if (i != 2 && c->host.arch != SLP_ARCH_UNKNOWN)
                {
                    CHECK(slp_plan(plan, c, p, &o) == SLP_SUCCESS);
                    CHECK(slp_compile_plan(f, c, p, plan) == SLP_SUCCESS);
                    CHECK((c->nr_func != 0) == (calls && i == 0));
                    for (j = 0; j < 9; j++)
                        GR_MUST_SUCCEED(gr_randtest(x1[j / 3] + 3 * (j % 3), state, ctx));
                    for (j = 0; j < 3; j++)
                        slp_pack(d[j], plan->args + j, x1[j], 1, 1, nr, ctx);
                    args[0] = d[0];
                    args[1] = d[1];
                    for (j = 0; j < 3; j++)
                        args[2 + j] = batch ? (j == 0) ? (void *) d[2] : (void *) &nr : (void *) (d[2] + j);
                    ((_plan_boxed_fn) f->boxed)(NULL, args);
                    slp_unpack(x1[0], 1, d[0], plan->args, 1, nr, ctx);
                    for (j = 0; j < nr; j++)
                    {
                        const ulong * y = x1[2] + 3 * j;
                        ulong t[3];

                        GR_MUST_SUCCEED(gr_set(w, x1[1] + 3 * j, ctx));
                        for (k = 0; k < 32; k++)
                        {
                            GR_MUST_SUCCEED(gr_sqr(w, w, ctx));
                            if (k % 8 == 7)
                            {
                                GR_MUST_SUCCEED(gr_mul(w, w, y, ctx));
                                GR_MUST_SUCCEED(gr_mul_si(t, y, nr_args - 2, ctx));
                                GR_MUST_SUCCEED(gr_add(w, w, t, ctx));
                            }
                        }
                        CHECK(memcmp(w, x1[0] + 3 * j, sizeof(w)) == 0);
                    }
                }
                o.target = &tx;
                slp_plan_clear(plan);
            }
        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* a ring that is not of words */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_plan_t plan;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        slp_scalar(p, SLP_MAIN);
        slp_plan_init(plan, p, 1);
        CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
        slp_plan_clear(plan);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* elements of fewer bits than the ring has: (a[1], b[1] in place, s, z) ->
       b[0] = a[0] s + b[0], returned with z, mod 251 */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_plan_t plan;
        slp_layout_t l;
        slp_arr a, b;
        slp_val s, x, z0, z;
        char * str;
        int e, batch;

        for (e = 0; e < 4; e++)
        {
            batch = e & 1;
            if (e < 2)
                GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, 251));
            else
                gr_ctx_init_nmod(ctx, 251);
            slp_init(p, ctx);
            slp_fit_length(p, 8, 8, 0);
            a = slp_input(p, SLP_MAIN);
            b = slp_inplace(p, SLP_MAIN);
            s = slp_scalar(p, SLP_MAIN);
            z = slp_scalar(p, SLP_Z64);
            z0 = slp_const_z64(p, 0);
            slp_arr_len(p, a, slp_const_z64(p, 1));
            slp_arr_len(p, b, slp_const_z64(p, 1));
            x = slp_fma(p, slp_load(p, a, z0, 0), s, slp_load(p, b, z0, 0));
            slp_store(p, b, z0, 0, x);
            slp_return2(p, x, z);

#define WORDS(wa, wb, ws, wr) CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS \
        && plan->args[0].word == (wa) && plan->args[1].word == (wb) && plan->args[2].word == (ws) \
        && plan->args[3].word == 64 && plan->ret[0].word == (wr) && plan->ret[1].word == 64)
#define RING (e < 2 ? 32 : 64)

            /* as p has them, but for vectors there are 32 bits instead of 64 */
            slp_plan_init(plan, p, batch);
#define AUTO (batch ? 32 : RING)
            WORDS(AUTO, AUTO, AUTO, AUTO);
            CHECK(slp_arr_word(p, a, 8) == SLP_SUCCESS);
            WORDS(8, AUTO, AUTO, AUTO);
            GR_MUST_SUCCEED(slp_get_str(&str, p));
            CHECK(strstr(str, " as u8") != NULL);
            flint_free(str);

            /* asked for, but for scalars that are passed as they are */
            slp_plan_word(plan, 16);
            WORDS(16, 16, batch ? 16 : RING, batch ? 16 : RING);
            slp_plan_word(plan, RING);
            WORDS(RING, RING, RING, RING);
            slp_plan_word(plan, 8);
            if (batch)
            {
                slp_plan_share(plan, 2, 1);
                WORDS(8, 8, RING, 8);
                slp_plan_share(plan, 0, 1);
                WORDS(8, 8, RING, 8);
                slp_plan_share(plan, 2, 0);
                slp_plan_share(plan, 0, 0);
            }

            /* or as fixed, whatever is asked for */
            slp_plan_fix_native(plan, 0);
            slp_plan_fix_native(plan, 1);
            WORDS(8, RING, batch ? 8 : RING, batch ? 8 : RING);
            slp_plan_share(plan, 0, 0);
            slp_plan_share(plan, 1, 0);
            slp_layout_native(l, SLP_MAIN, ctx, 1);
            l->word = 16;
            slp_plan_fix(plan, 0, l);
            WORDS(16, 8, batch ? 8 : RING, batch ? 8 : RING);
            slp_plan_word(plan, 0);
            WORDS(16, AUTO, AUTO, AUTO);

            /* a scalar has another word only where it is an array */
            slp_plan_fix(plan, 2, l);
            if (batch)
                WORDS(16, AUTO, 16, AUTO);
            else
                CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            l->shared = batch;
            slp_plan_fix(plan, 2, l);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_share(plan, 2, 0);
            WORDS(16, AUTO, AUTO, AUTO);

            /* no such words, whether asked for or fixed */
            slp_plan_word(plan, 24);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_word(plan, 128);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_word(plan, 0);
            l->shared = 0;
            l->word = 24;
            slp_plan_fix(plan, 0, l);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_clear(plan);
            slp_clear(p);
            gr_ctx_clear(ctx);

            /* n does not fit; other rings; limbs with words from lowering */
            if (e < 2)
                GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, 257));
            else
                gr_ctx_init_uint(ctx, 32);
            slp_init(p, ctx);
            a = slp_input(p, SLP_MAIN);
            slp_arr_len(p, a, slp_const_z64(p, 1));
            slp_plan_init(plan, p, batch);
            slp_plan_word(plan, 8);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_word(plan, 32);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_SUCCESS && plan->args[0].word == 32);
            slp_plan_word(plan, 0);
            slp_layout_native(l, SLP_MAIN, ctx, 1);
            l->word = 8;
            slp_plan_fix(plan, 0, l);
            CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_ARG);
            slp_plan_share(plan, 0, 0);
            if (e >= 2)
            {
                p->args[0].word = 8;
                CHECK(slp_verify(NULL, p) == SLP_SUCCESS);
                CHECK(slp_plan(plan, c, p, &opts) == SLP_ERR_UNSUPPORTED);
            }
            slp_plan_clear(plan);
            slp_clear(p);
            gr_ctx_clear(ctx);
#undef WORDS
#undef AUTO
#undef RING
        }
    }

    slp_compiler_clear(c);
    TEST_FUNCTION_END(state);
}

#undef CHECK
