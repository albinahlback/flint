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

typedef void (* _batch_boxed_fn)(uint64_t * ret, void * const * args);

/* Whether the n elements x and y, of type, of p are the same. */
static int
_batch_same(const slp_t p, slp_type_t type, const void * x, const void * y, slong n)
{
    slong sz = (type == SLP_MAIN) ? p->ctx->sizeof_elem : 8, i;
    int fl = (type == SLP_MAIN) ? _slp_ctx_float(p->ctx) : 0;

    if (n == 0 || memcmp(x, y, n * sz) == 0)
        return 1;
    for (i = 0; i < n && fl; i++)
        if (!_slp_float_same_n(_slp_word_get((const char *) x + i * sz, sz),
                    _slp_word_get((const char *) y + i * sz, sz), fl))
            return 0;
    return fl != 0;
}

/* Sets x to the scalar or array of an instance, of len elements, as elements
 * to pack: as the ring has them, whatever the word and form in p, or a CARRY as a Z64. */
static void
_batch_elems(char * x, const slp_t p, const slp_randtest_args_struct * a, slong k, slong len)
{
    slong sz = (a->type[k] == SLP_MAIN) ? (slong) a->ctx->sizeof_elem : 8, i;

    if (a->word[k] != 0)
        for (i = 0; i < len; i++)
            _slp_word_set(x + i * sz, _slp_word_get((const char *) a->ptr[k] + i * (a->word[k] / 8),
                        a->word[k] / 8), sz);
    else if (a->is_array[k] || a->type[k] != SLP_CARRY)
    {
        if (len != 0)
            memcpy(x, a->ptr[k], len * sz);
        for (i = 0; i < len && p->args[k].form != SLP_FORM_PLAIN; i++)
            GR_MUST_SUCCEED(gr_mul_2exp_si(x + i * sz, x + i * sz, -8 * sz, p->ctx));
    }
    else
        *(int64_t *) x = *(const int *) a->ptr[k];
}

/* That p is compiled by a plan for one instance, with the words and forms the plan
 * chooses, to the code of p with these. */
static void
_batch_one(slp_compiler_t c, slp_t p, flint_rand_t state)
{
    slp_plan_t plan;
    slp_code_t f;
    slp_opts_struct opts = { NULL, 0 }, calls = { NULL, 0 };
    uint8_t * code = NULL, * word = flint_malloc(2 * p->nr_args + 1);
    slong k, len = 0;
    int status;

    calls.calls = n_randint(state, 2) ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT;
    slp_code_init(f);
    slp_plan_init(plan, p, 0);
    slp_plan_word(plan, 8 << n_randint(state, 4));
    if (slp_plan(plan, c, p, &calls) != SLP_SUCCESS)
        slp_plan_word(plan, 0);
    if (slp_plan(plan, c, p, &calls) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "no plan for one instance\n");
    status = slp_compile_plan(f, c, p, plan);
    if (status == SLP_SUCCESS)
    {
        len = c->code.len;
        code = flint_malloc(len);
        memcpy(code, c->code.data, len);
    }
    for (k = 0; k < p->nr_args; k++)
    {
        word[k] = p->args[k].word;
        word[p->nr_args + k] = p->args[k].form;
        p->args[k].form = plan->args[k].form;
        if (p->args[k].is_array && p->arrs[p->args[k].idx].type == SLP_MAIN)
            p->args[k].word = (_slp_ctx_mpn_mod(p->ctx) || plan->args[k].word == 8 * p->ctx->sizeof_elem) ? 0 : plan->args[k].word;
    }
    opts.target = &plan->target;
    opts.fp = plan->fp;
    opts.objective = plan->objective;
    opts.calls = calls.calls;
    if (slp_compile(f, c, p, &opts) != status
            || (status == SLP_SUCCESS && ((slong) c->code.len != len || memcmp(code, c->code.data, len) != 0)))
        flint_throw(FLINT_ERROR, "the plan for one instance gives other code\n");
    for (k = 0; k < p->nr_args; k++)
    {
        p->args[k].word = word[k];
        p->args[k].form = word[p->nr_args + k];
    }
    flint_free(code);
    flint_free(word);
    slp_plan_clear(plan);
    slp_code_clear(f);
}

/* Checks the batch of p by plan, for m instances (the last of them in the
 * padding, if m0 < m), run by slp_run and, if f is not NULL, by f. */
static void
_batch_check(const slp_t p, const slp_t q, const slp_code_struct * f, const slp_randtest_spec_t spec,
        const slp_plan_t plan, slong m0, flint_rand_t state)
{
    slong w = plan->lanes, m = (m0 + w - 1) / w * w, n = p->nr_args, nq = q->nr_args, j, k, which;
    slp_randtest_args_struct * a = flint_malloc(FLINT_MAX(m0, 1) * sizeof(slp_randtest_args_struct));
    uint64_t * ret = flint_calloc(2 * FLINT_MAX(m0, 1), sizeof(uint64_t));
    void ** in = flint_calloc(nq, sizeof(void *)), ** out = flint_calloc(nq, sizeof(void *));
    size_t * size = flint_calloc(nq, sizeof(size_t));
    int64_t mm = m;
    slp_randtest_spec_t one;

    /* the instances: those after the first with its shared values */
    one->nr_args = one->alloc_args = n;
    one->edge = spec->edge;
    one->args = flint_malloc(FLINT_MAX(n, 1) * sizeof(slp_randtest_arg_struct));
    for (k = 0; k < n; k++)
        one->args[k] = spec->args[k];

    for (j = 0; j < m0; j++)
    {
        slp_randtest_args_init(a + j, p);
        slp_randtest_args_rand(a + j, p, one, state);
        for (k = 0; k < n; k++)
        {
            slong sz = (a[0].word[k] != 0) ? a[0].word[k] / 8
                     : (a[0].type[k] == SLP_MAIN) ? (slong) p->ctx->sizeof_elem
                     : (a[0].type[k] == SLP_CARRY) ? (slong) sizeof(int) : 8;

            if (!plan->args[k].shared)
                continue;
            if (j == 0 && a[0].type[k] == SLP_Z64 && !a[0].is_array[k]
                    && one->args[k].kind != SLP_RAND_ARG_DERIVED)
                one->args[k].lo = one->args[k].hi = *(const int64_t *) a[0].ptr[k];
            if (j != 0)
                memcpy(a[j].ptr[k], a[0].ptr[k], sz * (a[0].is_array[k] ? a[0].len[k] : 1));
        }
    }

    /* the batch */
    for (k = 0; k < nq && m0 != 0; k++)
    {
        int isret = (k >= n);
        slong len = (isret || !a[0].is_array[k]) ? 1 : a[0].len[k];
        slp_layout_srcptr l = isret ? plan->ret + (k - n) : plan->args + k;
        slong sz;

        if (k == nq - 1 || (!isret && !a[0].is_array[k] && l->shared))
            continue;
        size[k] = slp_layout_size(l, len, m0);
        in[k] = flint_calloc(size[k] + 1, 1);
        out[k] = flint_malloc(size[k] + 1);
        if (!isret)
        {
            char * x;

            sz = (a[0].type[k] == SLP_MAIN) ? (slong) p->ctx->sizeof_elem : 8;
            x = flint_malloc(m0 * len * sz + 1);
            for (j = 0; j < (l->shared ? 1 : m0); j++)
                _batch_elems(x + j * len * sz, p, a + j, k, len);
            slp_pack(in[k], l, x, len, len, m0, (a[0].type[k] != SLP_MAIN) ? NULL : p->ctx);
            flint_free(x);
        }
    }

    for (j = 0; j < m0; j++)
        if (slp_run(ret + 2 * j, p, a[j].ptr, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run failed\n");

    for (which = 0; which < 1 + (f != NULL) && m0 != 0; which++)
    {
        void ** args = flint_malloc(nq * sizeof(void *));

        for (k = 0; k < nq; k++)
        {
            if (in[k] != NULL)
                memcpy(out[k], in[k], size[k]);
            args[k] = (k == nq - 1) ? (void *) &mm : (in[k] != NULL) ? out[k] : a[0].ptr[k];
        }

        if (which == 0 && slp_run(NULL, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "slp_run of a batch failed\n");
        if (which == 1)
        {
            uint64_t no[2];
            slong D = FLINT_MAX(_slp_ctx_mpn_mod(p->ctx), 1), d;
            void ** limbs = flint_malloc(nq * D * sizeof(void *)), ** r = limbs;

            /* (the code takes the limbs of a scalar one by one) */
            for (k = 0; k < nq; k++)
                if (k < n && in[k] == NULL && a[0].type[k] == SLP_MAIN)
                    for (d = 0; d < D; d++)
                        *r++ = (char *) args[k] + 8 * d;
                else
                    *r++ = args[k];
            ((_batch_boxed_fn) f->boxed)(no, limbs);
            flint_free(limbs);
        }

        for (k = 0; k < nq - 1; k++)
        {
            int isret = (k >= n);
            slong len = (isret || !a[0].is_array[k]) ? 1 : a[0].len[k];
            slp_layout_srcptr l = isret ? plan->ret + (k - n) : plan->args + k;
            slp_type_t type;
            slong sz;
            char * x, * want;

            if (in[k] == NULL)
                continue;
            if (isret)
                type = q->arrs[q->args[k].idx].type;
            else
                type = (a[0].type[k] == SLP_CARRY) ? SLP_Z64 : a[0].type[k];

            sz = (type == SLP_MAIN) ? (slong) p->ctx->sizeof_elem : 8;
            want = flint_malloc(len * sz + 8);
            x = flint_malloc(m0 * len * sz + 1);
            slp_unpack(x, len, out[k], l, len, m0, (type == SLP_MAIN) ? p->ctx : NULL);
            for (j = 0; j < (l->shared ? 1 : m0); j++)
            {
                if (isret)
                    _slp_word_set(want, ret[2 * j + k - n], sz);
                else
                    _batch_elems(want, p, a + j, k, len);
                if (!_batch_same(p, type, want, x + j * len * sz, len))
                {
                    slp_print(p);
                    flint_printf("\n");
                    slp_print(q);
                    flint_throw(FLINT_ERROR, "%s: instance %wd of %wd (lanes %wd), argument %wd\n",
                            which ? "compiled" : "slp_run", j, m0, w, k);
                }
            }
            flint_free(x);
            flint_free(want);
        }
        flint_free(args);
    }

    for (j = 0; j < m0; j++)
        slp_randtest_args_clear(a + j);
    for (k = 0; k < nq; k++)
    {
        flint_free(in[k]);
        flint_free(out[k]);
    }
    flint_free(a);
    flint_free(ret);
    flint_free(in);
    flint_free(out);
    flint_free(size);
    flint_free(one->args);
}

/* Whether the loops of a batch, first in q if it has any, are marked. */
static int
_batch_marked(const slp_t q, int w)
{
    slong ix, nr = 0;

    for (ix = 0; ix < q->nr_ins && nr < 1 + (w > 1); ix++)
        if (q->ins[ix].op == SLP_OP_LOOP_BEGIN)
        {
            if (!(q->ins[ix].flags & SLP_INS_INDEPENDENT))
                return 0;
            nr++;
        }
    return 1;
}

TEST_FUNCTION_START(slp_batch, state)
{
    static const int lanes[] = { 1, 1, 2, 3, 4, 8, 16 };
    slp_compiler_t c, c2;
    slong iter, nr_ok = 0, nr_run = 0, nr_lanes = 0, nr_wide = 0, nr_wide_run = 0, nr_chosen = 0, nr_narrow = 0, nr_limbs = 0, nr_form = 0, nr_calls = 0;

    slp_compiler_init(c);
    slp_compiler_init(c2);

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        slp_plan_t plan;
        slp_code_t f;
        slp_val r;
        slong k, where;
        int status, w = lanes[n_randint(state, 7)], compiled, chosen, word, kept;
        slp_opts_struct opts = { NULL, 0 };

        switch (n_randint(state, 7))
        {
            case 0: gr_ctx_init_limb(ctx); break;
            case 1: gr_ctx_init_uint(ctx, 8 << n_randint(state, 3)); break;
            case 2: GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0)); break;
            case 3: gr_ctx_init_ffloat(ctx); break;
            case 4:
                if (FLINT_BITS == 64)
                {
                    ulong v[4];

                    for (k = 0; k < 4; k++)
                        v[k] = n_randtest_not_zero(state);
                    GR_MUST_SUCCEED(_gr_ctx_init_mpn_mod(ctx, v, 2 + n_randint(state, 3)));
                    w = 1;
                    break;
                }
                /* fall through */
            default: _slp_randtest_nmod(ctx, state);
        }

        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_code_init(f);
        slp_randtest_spec_init(spec);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 40);
        o.nr_ret = (int) n_randint(state, 3);
        o.nr_funcs = n_randint(state, 3) ? 0 : 1 + n_randint(state, 3);
        if (n_randint(state, 8) != 0)
            o.w_op[SLP_OP_RETURN] = 0;
        slp_randtest(p, spec, state, &o);
        _slp_randtest_words(p, state);
        _batch_one(c, p, state);

        /* any sharing that is allowed, but that Z64 scalars, among them
           lengths and what those are derived from, stay shared */
        slp_plan_init(plan, p, 1);
        chosen = (n_randint(state, 4) == 0);
        if (n_randint(state, 2))
            slp_plan_expect(plan, 1 + (double) (n_randlimb(state) >> n_randint(state, FLINT_BITS)));
        word = 8 << n_randint(state, 4);
        if (_slp_word_fits(ctx, word) && n_randint(state, 2))
            slp_plan_word(plan, word);
        for (k = 0; k < p->nr_args; k++)
        {
            int arr = p->args[k].is_array;
            slp_type_t type = (slp_type_t) (arr ? p->arrs[p->args[k].idx].type : p->vals[p->args[k].idx].type);
            slp_layout_t l;

            if (!arr && type == SLP_Z64)
                continue;
            if (arr && p->arrs[p->args[k].idx].kind != SLP_ARR_INPUT)
                ;
            else if (n_randint(state, 3) == 0)
            {
                slp_plan_share(plan, k, 1);
                continue;
            }
            /* (this gives the lanes, or else slp_plan chooses them) */
            if (chosen)
                continue;
            GR_MUST_SUCCEED(slp_layout_native(l, type == SLP_CARRY ? SLP_Z64 : type, ctx, w));
            word = 8 << n_randint(state, 4);
            if (type == SLP_MAIN && _slp_word_fits(ctx, word))
                l->word = word;
            if (type == SLP_MAIN && _slp_form_fits(ctx) && n_randint(state, 2))
                l->form = SLP_FORM_MONTGOMERY;
            if (n_randint(state, 4) != 0)
                slp_plan_fix(plan, k, l);
        }
        opts.calls = n_randint(state, 2) ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT;
        if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("no plan\n");
        w = plan->lanes;
        nr_chosen += (chosen && w > 1);
        for (k = 0, r = 0; k < p->nr_args; k++)
            r |= (!plan->args[k].shared && plan->args[k].word < 8 * ctx->sizeof_elem
                    && _slp_ctx_nmod(ctx) != 0);
        nr_narrow += r;
        for (k = 0, r = 0; k < p->nr_args; k++)
            r |= (plan->args[k].form != p->args[k].form);
        nr_form += r;

        status = slp_batch(q, p, plan);
        for (k = 0, r = 0; k < p->nr_ins - 1; k++)
            r |= (p->ins[k].op == SLP_OP_RETURN);
        if (status != (r ? SLP_ERR_UNSUPPORTED : SLP_SUCCESS))
            TEST_FUNCTION_FAIL("slp_batch: %d\n", status);

        /* (its functions are called if that was asked for, one instance at a time) */
        kept = (status == SLP_SUCCESS && _slp_has_op(q, SLP_OP_CALL));
        if (status == SLP_SUCCESS && kept != (opts.calls == SLP_CALLS_ALWAYS && w == 1 && _slp_has_op(p, SLP_OP_CALL)))
            TEST_FUNCTION_FAIL("calls in the batch: %d\n", kept);

        if (status == SLP_SUCCESS)
        {
            nr_ok++;
            if (slp_verify(&where, q) != SLP_SUCCESS)
            {
                slp_print(q);
                TEST_FUNCTION_FAIL("batch not valid, at %wd\n", where);
            }

            compiled = (slp_compile_plan(f, c, p, plan) == SLP_SUCCESS);
            nr_run += compiled;
            nr_calls += (compiled && c->nr_func != 0);
            if (!kept && c->nr_func != 0)
                TEST_FUNCTION_FAIL("functions called by code of a plan without\n");
            nr_limbs += compiled && _slp_ctx_mpn_mod(ctx);
            for (k = 0; k < 3; k++)
                _batch_check(p, q, compiled ? f : NULL, spec, plan, n_randint(state, 2 * w + 2), state);

            /* optimised, the arrays are as long as before, and the loops
               still marked */
            slp_compiler_optimize(c, q);
            /* (if all is shared, the second loop is one of p) */
            if (_batch_marked(q, w) && !_batch_marked(&c->work, w))
                TEST_FUNCTION_FAIL("mark lost by simplify or dce\n");
            if (_slp_ctx_nmod(ctx))
            {
                slp_t z;

                slp_init(z, _slp_compiler_limb(c, q));
                _slp_arena_reset(&c->arena);
                if (_slp_lower_nmod(z, q, 0, &c->arena) == SLP_SUCCESS && _batch_marked(q, w)
                        && !_batch_marked(z, w))
                    TEST_FUNCTION_FAIL("mark lost by lowering\n");
                slp_clear(z);
            }

            /* with its lanes as those of values: as it is, simplified, or
               lowered; and simplified after that */
            if (w > 1)
            {
                slp_t y, z;
                int from = n_randint(state, _slp_ctx_nmod(ctx) ? 3 : 2);
                uint8_t * guard;

                slp_init(z, (from == 2) ? _slp_compiler_limb(c, q) : ctx);
                _slp_arena_reset(&c->arena);
                if (from == 2 && _slp_lower_nmod(z, &c->work, 0, &c->arena) != SLP_SUCCESS)
                    from = 1;
                slp_init(y, (from == 2) ? _slp_compiler_limb(c, q) : ctx);
                _slp_arena_reset(&c->arena);
                nr_lanes++;
                k = ((from == 0) ? q : (from == 1) ? &c->work : z)->nr_ins;
                guard = _slp_arena_alloc(&c->arena, FLINT_MAX(k, 1));
                memset(guard, n_randint(state, 2), FLINT_MAX(k, 1));
                if (_slp_widen(y, (from == 0) ? q : (from == 1) ? &c->work : z, guard, 1 << n_randint(state, 4), 0, &c->arena) != 0)
                {
                    nr_wide++;
                    for (k = 0; k < 2; k++)
                    {
                        if (slp_verify(&where, y) != SLP_SUCCESS)
                        {
                            slp_print(y);
                            TEST_FUNCTION_FAIL("widened (%d, %wd): not valid, at %wd\n", from, k, where);
                        }
                        /* (as code too, if all of its ops are compiled) */
                        compiled = (slp_compile(f, c2, y, NULL) == SLP_SUCCESS);
                        nr_wide_run += compiled;
                        _batch_check(p, y, compiled ? f : NULL, spec, plan, 1 + n_randint(state, 2 * w), state);
                        slp_simplify(y, y);
                        slp_dce(y, y);
                    }
                }
                slp_clear(y);
                slp_clear(z);
            }
            _batch_check(p, &c->work, NULL, spec, plan, 1 + n_randint(state, w), state);
        }

        slp_plan_clear(plan);
        slp_randtest_spec_clear(spec);
        slp_code_clear(f);
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        _slp_reset(&c2->work, c2->limb);
        _slp_reset(&c2->tmp, c2->limb);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    if (FLINT_BITS == 64 && nr_narrow < iter / 40)
        TEST_FUNCTION_FAIL("%wd plans with elements of fewer bits\n", nr_narrow);
    if (nr_wide < nr_lanes / 4)
        TEST_FUNCTION_FAIL("%wd of %wd batches widened\n", nr_wide, nr_lanes);
    if (c->host.arch != SLP_ARCH_UNKNOWN && nr_wide_run < nr_wide / 2)
        TEST_FUNCTION_FAIL("%wd of %wd times widened compiled\n", nr_wide_run, 2 * nr_wide);
    if (c->host.arch == SLP_ARCH_ARM64 && nr_chosen < iter / 100)
        TEST_FUNCTION_FAIL("%wd plans choosing several lanes\n", nr_chosen);
    if (nr_ok < iter / 2 || (c->host.arch != SLP_ARCH_UNKNOWN && nr_run < nr_ok / 4))
        TEST_FUNCTION_FAIL("%wd programs, %wd batches, %wd compiled\n", iter, nr_ok, nr_run);

    if (FLINT_BITS == 64 && c->host.arch != SLP_ARCH_UNKNOWN && nr_limbs < iter / 40)
        TEST_FUNCTION_FAIL("%wd batches over Z/nZ with n of several limbs\n", nr_limbs);

    if (FLINT_BITS == 64 && c->host.arch != SLP_ARCH_UNKNOWN && nr_calls < iter / 200)
        TEST_FUNCTION_FAIL("%wd batches with calls\n", nr_calls);
    if (FLINT_BITS == 64 && nr_form < iter / 200)
        TEST_FUNCTION_FAIL("%wd plans that change the form\n", nr_form);

    /* not a batch; a length that is not known at entry */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_plan_t plan;
        slp_val n;
        slp_arr a;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_init(q, ctx);
        slp_plan_init(plan, p, 0);
        if (slp_plan(plan, c, p, NULL) == SLP_SUCCESS && slp_batch(q, p, plan) != SLP_ERR_ARG)
            TEST_FUNCTION_FAIL("batch by a plan for one instance\n");
        slp_plan_clear(plan);

        n = slp_scalar(p, SLP_Z64);
        a = slp_input(p, SLP_MAIN);
        slp_arr_len(p, a, n);
        slp_arr_times(p, a, n);
        slp_fit_length(p, 1, 1, 0);
        if (slp_verify(NULL, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("length n * n not valid\n");
        slp_arr_times(p, a, slp_add(p, n, n));
        if (slp_verify(NULL, p) != SLP_ERR_ARRAY)
            TEST_FUNCTION_FAIL("length by an instruction valid\n");
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);
    slp_compiler_clear(c2);
    TEST_FUNCTION_END(state);
}
