/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/


#include <setjmp.h>
#include <stdarg.h>
#include <string.h>
#include "test_helpers.h"
#include "fmpz.h"
#include "gr.h"
#include "nmod.h"
#include "fmpq.h"
#include "gr_vec.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

static jmp_buf _func_jmp;
static char _func_msg[200];

static int _func_expect_throw = 0;

static void
_func_throw(flint_err_t exc, const char * msg, va_list ap)
{
    if (_func_expect_throw)
    {
        strncpy(_func_msg, msg, sizeof(_func_msg) - 1);
        longjmp(_func_jmp, 1);
    }

    flint_vprintf(msg, ap);
    flint_abort();
}

/* Appends to p what function f does to a and k, by a call, or, if inl, as its
 * code itself.
 *
 *     0: (x, y, k) -> x y + c, x, x, k + 1             (one value twice)
 *     1: (x, k) -> x after k times x = $0(x, x, i)[0]  (a loop, a nested call)
 *     2: (x, y, k) -> $1(x, k) and y if k < 3, else y and x
 */
static void
_func_code(slp_t p, slp_val * r, int f, slp_val x, slp_val y, slp_val k, gr_srcptr c, int inl)
{
    slp_val a[3], b[4], t[2];
    slp_loop l;
    slp_cond h;

    slp_fit_length(p, 20, 40, 60);
    if (!inl)
    {
        a[0] = x;
        a[1] = (f == 1) ? k : y;
        a[2] = k;
        slp_call(p, r, f, a);
        return;
    }

    switch (f)
    {
        case 0:
            r[0] = slp_add(p, slp_mul(p, x, y), slp_const_main(p, c));
            r[1] = r[2] = x;
            r[3] = slp_add(p, k, slp_const_z64(p, 1));
            break;
        case 1:
            l = slp_loop_begin(p, k, 0, 1, 1, &x);
            a[0] = slp_loop_carried(l, 0);
            _func_code(p, b, 0, a[0], a[0], slp_loop_index(l), c, (inl > 1) ? 2 : 0);
            slp_loop_end(p, l, b, r);
            break;
        default:
            h = slp_if(p, slp_lt(p, k, slp_const_z64(p, 3)), 2);
            _func_code(p, t, 1, x, y, k, c, (inl > 1) ? 2 : 0);
            t[1] = y;
            slp_else(p, h, t);
            t[0] = y;
            t[1] = x;
            slp_fi(p, h, t, r);
    }
}

/* (out[8], x[2], k): out set by calls, or if inl > 1 by the code itself. */
static void
_func_prog(slp_t p, gr_ctx_t ctx, gr_srcptr c, int inl)
{
    slp_arr out, in;
    slp_val k, zero, x, y, r[4], s[4], t[2], u[2];
    slong f, j;

    slp_init(p, ctx);
    for (f = 0; f < 3 && inl == 1; f++)
    {
        slp_ptr g = slp_func_body(p, slp_func_new(p));

        slp_fit_length(g, 20, 40, 60);
        x = slp_scalar(g, SLP_MAIN);
        y = (f == 1) ? SLP_NONE : slp_scalar(g, SLP_MAIN);
        k = slp_scalar(g, SLP_Z64);
        _func_code(g, r, (int) f, x, y, k, c, 1);
        slp_return_n(g, r, (f == 0) ? 4 : (f == 1) ? 1 : 2);
    }

    out = slp_output(p, SLP_MAIN);
    in = slp_input(p, SLP_MAIN);
    k = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, out, slp_const_z64(p, 8));
    slp_arr_len(p, in, slp_const_z64(p, 2));
    zero = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 60, 60);
    x = slp_load(p, in, zero, 0);
    y = slp_load(p, in, zero, 1);
    /* (r is still used after the same function is called again) */
    _func_code(p, r, 0, x, y, k, c, inl > 1 ? 2 : 0);
    _func_code(p, s, 0, r[0], r[1], r[3], c, inl > 1 ? 2 : 0);
    _func_code(p, t, 2, x, s[0], k, c, inl > 1 ? 2 : 0);
    _func_code(p, u, 2, y, r[0], s[3], c, inl > 1 ? 2 : 0);
    slp_fit_length(p, 10, 0, 0);
    for (j = 0; j < 2; j++)
    {
        slp_store(p, out, zero, (int32_t) j, r[2 * j]);
        slp_store(p, out, zero, (int32_t) (2 + j), s[2 * j]);
        slp_store(p, out, zero, (int32_t) (4 + j), t[j]);
        slp_store(p, out, zero, (int32_t) (6 + j), u[j]);
    }
    slp_return(p, s[3]);
}

typedef void (* _func_boxed_fn)(uint64_t *, void * const *);

/* Compiles p, for the host if that can be, and for both targets to see that it can be done,
 * with what calls says done with its functions.  Returns whether it runs, as f. */
static int
_func_compile(slp_code_t f, slp_compiler_t c, const slp_t p, slp_calls_t calls)
{
    static const slp_arch_t arch[2] = { SLP_ARCH_ARM64, SLP_ARCH_X86_64 };
    slp_target_struct t;
    slp_opts_struct o;
    int k;

    memset(&t, 0, sizeof(t));
    memset(&o, 0, sizeof(o));
    o.target = &t;
    o.calls = calls;
    for (k = 0; k < 2; k++)
    {
        int status;

        t.arch = arch[k];
        t.features = (k == 0) ? 0 : SLP_X86_BMI2 | SLP_X86_ADX | SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA;
        if (t.arch == c->host.arch)
            continue;
        status = slp_compile(f, c, p, &o);
        if (status != SLP_SUCCESS)
        {
            slp_print(p);
            flint_throw(FLINT_ERROR, "not compiled for target %d: error %d\n", k, status);
        }
    }
    o.target = NULL;
    return slp_compile(f, c, p, &o) == SLP_SUCCESS;
}

/* The calls in p and its functions. */
static slong
_func_calls(slp_srcptr p)
{
    slong nr = 0, k;

    for (k = 0; k < p->nr_ins; k++)
        nr += (p->ins[k].op == SLP_OP_CALL);
    if (p->func == SLP_NONE && p->funcs != NULL)
        for (k = 0; k < p->funcs->nr; k++)
            nr += _func_calls(p->funcs->body[k]);
    return nr;
}

/* Whether all functions of q have one RETURN, their last instruction. */
static int
_func_one_return(const slp_t q)
{
    slong f, ix;

    for (f = 0; q->funcs != NULL && f < q->funcs->nr; f++)
    {
        slp_srcptr g = q->funcs->body[f];

        for (ix = 0; ix < g->nr_ins; ix++)
            if ((g->ins[ix].op == SLP_OP_RETURN) != (ix == g->nr_ins - 1))
                return 0;
        if (g->nr_ins == 0)
            return 0;
    }
    return 1;
}

/* slp_inline and slp_compile on random programs with functions, against slp_run.  Returns 1
 * (after printing) if they are wrong. */
static int
_test_inline(flint_rand_t state)
{
    gr_ctx_t ctx[4];
    slp_compiler_t c;
    slp_code_t code;
    slong iter, k;

    gr_ctx_init_limb(ctx[0]);
    gr_ctx_init_uint(ctx[1], 32);
    gr_ctx_init_fmpz(ctx[2]);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx[3], 1, 0));
    slp_compiler_init(c);
    slp_code_init(code);

    for (iter = 0; iter < 4000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_struct * R = ctx[iter % 4];
        slp_randtest_opts_struct o[1];
        slp_randtest_spec_t spec;
        slp_t p, q;
        int bad;

        slp_init(p, R);
        slp_init(q, R);
        slp_randtest_spec_init(spec);

        /* (many calls, and functions that often return early) */
        slp_randtest_opts_init(o, R, n_randint(state, 3) ? SLP_RAND_BRANCHY : SLP_RAND_MIXED);
        o->nr_ins = 1 + n_randint(state, 80);
        o->nr_funcs = 1 + n_randint(state, 4);
        o->w_op[SLP_OP_CALL] = 200;
        o->w_op[SLP_OP_IF] = o->w_op[SLP_OP_ELSE] = 50;
        o->w_op[SLP_OP_RETURN] = 1 + n_randint(state, 40);
        slp_randtest(p, spec, state, o);

        bad = (slp_verify(NULL, p) != SLP_SUCCESS || slp_inline(q, p) != SLP_SUCCESS
                || slp_verify(NULL, q) != SLP_SUCCESS || _slp_has_op(q, SLP_OP_CALL)
                || !slp_randtest_equivalent(p, q, spec, state, 6));

        /* some functions kept, and their bodies optimised */
        if (!bad)
        {
            slp_arena_struct a;
            uint8_t keep[4];
            slong nr = 0;

            for (k = 0; k < 4; k++)
            {
                keep[k] = (n_randint(state, 3) != 0);
                nr += (k < p->funcs->nr && keep[k]);
            }
            _slp_arena_init(&a);
            _slp_reset(q, R);
            bad = (_slp_inline(q, p, keep, &a) != SLP_SUCCESS || slp_verify(NULL, q) != SLP_SUCCESS
                    || ((q->funcs == NULL) ? 0 : q->funcs->nr) != nr || !_func_one_return(q)
                    || (nr == p->funcs->nr && _func_calls(q) != _func_calls(p))
                    || !slp_randtest_equivalent(p, q, spec, state, 6));
            if (!bad)
            {
                slp_simplify(q, q);
                slp_dce(q, q);
                bad = (slp_verify(NULL, q) != SLP_SUCCESS || !_func_one_return(q)
                        || !slp_randtest_equivalent(p, q, spec, state, 6));
            }
            _slp_arena_clear(&a);
        }

        if (!bad && iter % 4 != 2 && _func_compile(code, c, p, n_randint(state, 4) ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT))
        {
            slp_randtest_args_t b, d;
            const uint32_t * v;
            slong i, nr = _slp_returned(&v, p);

            slp_randtest_args_init(b, p);
            slp_randtest_args_init(d, p);
            for (i = 0; i < 6 && !bad; i++)
            {
                uint64_t r1[2] = { 0 }, r2[2] = { 0 };

                slp_randtest_args_rand(b, p, spec, state);
                slp_randtest_args_set(d, b);
                bad = (slp_run(r1, p, b->ptr, SLP_RUN_DEBUG) != GR_SUCCESS);
                ((_func_boxed_fn) code->boxed)(r2, d->ptr);
                bad |= !slp_randtest_args_equal(b, d);
                for (k = 0; k < nr; k++)
                    bad |= (_slp_ctx_float(R) && p->vals[v[k]].type == SLP_MAIN)
                        ? !_slp_float_same_n(r1[k], r2[k], _slp_ctx_float(R)) : (r1[k] != r2[k]);
            }
            slp_randtest_args_clear(b);
            slp_randtest_args_clear(d);
        }

        if (bad)
        {
            slp_print(p);
            flint_printf("\ninlined:\n");
            slp_print(q);
            flint_printf("slp_inline or slp_compile, ring %wd\n", iter % 4);
            return 1;
        }

        slp_clear(p);
        slp_clear(q);
        slp_randtest_spec_clear(spec);
    }

    /* too many results: f returns 200 values, from an arm that may also go on with 100 */
    {
        slp_t p, q;
        slp_ptr g;
        slp_val v[200], y[100], x, t;
        slp_cond h, i;

        slp_init(p, ctx[0]);
        slp_init(q, ctx[0]);
        g = slp_func_body(p, slp_func_new(p));
        slp_fit_length(g, 20, 300, 1000);
        x = slp_scalar(g, SLP_CARRY);
        t = slp_scalar(g, SLP_CARRY);
        for (k = 0; k < 200; k++)
            v[k] = x;
        h = slp_if(g, x, 100);
        i = slp_if(g, t, 0);
        slp_return_n(g, v, 200);
        slp_fi(g, i, NULL, NULL);
        slp_else(g, h, v);
        slp_fi(g, h, v, y);
        slp_return_n(g, v, 200);
        slp_fit_length(p, 3, 300, 10);
        v[0] = v[1] = slp_scalar(p, SLP_CARRY);
        slp_call(p, NULL, 0, v);
        if (slp_verify(NULL, p) != SLP_SUCCESS || slp_inline(q, p) != SLP_ERR_UNSUPPORTED
                || slp_compile(code, c, p, NULL) != SLP_ERR_UNSUPPORTED)
        {
            flint_printf("too many results\n");
            return 1;
        }
        slp_clear(p);
        slp_clear(q);
    }

    slp_code_clear(code);
    slp_compiler_clear(c);
    for (k = 0; k < 4; k++)
        gr_ctx_clear(ctx[k]);
    return 0;
}

/* A value of p at random: one of the nr in v, those made last more often. */
static slp_val
_func_pick(flint_rand_t state, const slp_val * v, slong nr)
{
    return v[n_randint(state, 2) ? nr - 1 - (slong) n_randint(state, FLINT_MIN(nr, 4)) : (slong) n_randint(state, nr)];
}

/* Appends nr random instructions to p, on the limbs v, or elements of Z/nZ, of which there are *nv, and more after
 * that.  Functions f < nf, of na[f] arguments and nr_ret[f] results, are called, at most calls
 * times.  If loops, there may be one, with more in it. */
static void
_func_rand(slp_t p, flint_rand_t state, slp_val * v, slong * nv, slong nr, const slong * na,
        const slong * nr_ret, slong nf, slong calls, int loops)
{
    slp_val a[64], c = SLP_NONE;
    ulong n = _slp_ctx_nmod(p->ctx) ? NMOD_CTX(p->ctx).n : 0;
    slong k, j, f;

    for (k = 0; k < nr; k++)
    {
        slp_val x = _func_pick(state, v, *nv), y = _func_pick(state, v, *nv);
        ulong w;

        slp_fit_length(p, 4, 70, 70);
        /* (only what a loop carries is used after it) */
        if (loops && n_randint(state, 20) == 0)
        {
            slong nr_car = n_randint(state, n_randint(state, 3) ? 5 : 40), top = *nv;
            slp_loop l;

            for (j = 0; j < nr_car; j++)
                a[j] = _func_pick(state, v, *nv);
            l = slp_loop_begin(p, slp_const_z64(p, 3), 0, 1, nr_car, a);
            for (j = 0; j < nr_car; j++)
                v[(*nv)++] = slp_loop_carried(l, j);
            _func_rand(p, state, v, nv, 20, na, nr_ret, nf, calls, 0);
            for (j = 0; j < nr_car; j++)
                a[j] = _func_pick(state, v, *nv);
            slp_fit_length(p, 1, 70, 70);
            slp_loop_end(p, l, a, v + top);
            *nv = top + nr_car;
            loops = 0;
            continue;
        }
        switch (n_randint(state, 8))
        {
            case 0: v[(*nv)++] = (n != 0) ? slp_mul(p, x, y) : slp_mullo(p, x, y); break;
            case 1:
                v[(*nv)++] = (n != 0) ? slp_fma(p, x, y, _func_pick(state, v, *nv)) : slp_mulhi(p, x, y);
                break;
            case 2:
                w = (n != 0) ? n_randtest(state) % n : n_randtest(state);
                v[(*nv)++] = (n == 0) ? slp_xor(p, x, slp_const_main(p, &w))
                    : (w % 2) ? slp_sub(p, x, y) : slp_mul(p, x, slp_const_main(p, &w));
                break;
            /* (a carry is often used after a call) */
            case 3: c = (n != 0) ? slp_eq(p, x, y) : slp_lt(p, x, y); break;
            case 4: if (c != SLP_NONE) v[(*nv)++] = slp_sel(p, c, x, y); break;
            case 5:
                if (nf > 0 && calls > 0)
                {
                    f = n_randint(state, nf);
                    for (j = 0; j < na[f]; j++)
                        a[j] = _func_pick(state, v, *nv);
                    slp_call(p, v + *nv, (slp_func) f, a);
                    *nv += nr_ret[f];
                    calls--;
                }
                break;
            default: v[(*nv)++] = slp_add(p, x, y);
        }
    }
}

/* Programs whose functions have up to 60 arguments and results, that call each other, also in
 * loops, compiled with calls against slp_run.  Returns 1 (after printing) if they are wrong. */
static int
_test_calls(flint_rand_t state)
{
    gr_ctx_t ctx[2], zn;
    slp_compiler_t c;
    slp_code_t code;
    slong iter, nr_calls[2] = { 0 }, nr_run[2] = { 0 }, k;

    gr_ctx_init_limb(ctx[0]);
    gr_ctx_init_uint(ctx[1], 32);
    slp_compiler_init(c);
    slp_code_init(code);

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        /* (with elements of 32 bits, over Z/2^32 Z or Z/nZ, or of 64) */
        int half = (iter % 4 == 3), mod = (iter % 8 == 1 || iter % 8 == 3 || iter % 8 == 5);
        gr_ctx_struct * R = mod ? zn : ctx[half];
        ulong n = 0;
        slong nf = 1 + n_randint(state, 4), most = 1 + n_randint(state, 60), na[4], nr_ret[4], f, nv;
        slong nr_in = 1 + n_randint(state, 40);
        slp_val v[4000], ret[64], zero;
        slp_arr in, out;
        slp_t p;
        uint64_t u[40], r1[32], r2[32];
        uint32_t u32[40], s1[32], s2[32];
        void * args[2];
        int bad = 0, ok;

        if (mod)
        {
            n = _slp_randtest_modulus(state);
            if (half)
                n = FLINT_MAX(n >> 32, 1);
            GR_MUST_SUCCEED(half ? gr_ctx_init_nmod32(zn, n) : gr_ctx_init_nmod(zn, n));
        }
        slp_init(p, R);
        for (f = 0; f < nf; f++)
        {
            slp_ptr g = slp_func_body(p, slp_func_new(p));
            ulong w = n_randint(state, 2) ? (mod ? 5 % n : 5) : 0;

            na[f] = n_randint(state, most + 1);
            nr_ret[f] = n_randint(state, most + 1);
            slp_fit_length(g, 10, 70, 70);
            for (k = 0; k < na[f]; k++)
                v[k] = slp_scalar(g, SLP_MAIN);
            nv = na[f];
            v[nv++] = slp_const_main(g, &w);
            _func_rand(g, state, v, &nv, n_randint(state, 60), na, nr_ret, f, 3, 1);
            /* (sometimes with 700 values live at once, in a frame of more than a page) */
            if (n_randint(state, 50) == 0)
            {
                slong top = nv;

                slp_fit_length(g, 2100, 2100, 0);
                for (k = 0; k < 700; k++, nv++)
                    v[nv] = mod ? slp_add(g, v[nv - 1], v[k % top]) : slp_mulhi(g, v[nv - 1], v[k % top]);
                for (k = 0; k < 700; k++, nv++)
                {
                    slp_val x = slp_add(g, v[nv - 1], v[top + k]);

                    v[nv] = mod ? slp_mul(g, x, v[k % top]) : slp_mullo(g, x, v[k % top]);
                }
            }
            for (k = 0; k < nr_ret[f]; k++)
                ret[k] = _func_pick(state, v, nv);
            /* (also many times the same constant) */
            if (n_randint(state, 8) == 0)
            {
                slp_val c = slp_const_main(g, &w);

                for (k = 0; k < nr_ret[f]; k++)
                    if (n_randint(state, 4))
                        ret[k] = c;
            }
            slp_fit_length(g, 1, 0, 70);
            slp_return_n(g, ret, nr_ret[f]);
        }

        slp_fit_length(p, 50, 60, 20);
        in = slp_input(p, SLP_MAIN);
        out = slp_output(p, SLP_MAIN);
        slp_arr_len(p, in, slp_const_z64(p, nr_in));
        slp_arr_len(p, out, slp_const_z64(p, 32));
        zero = slp_const_z64(p, 0);
        for (nv = 0; nv < nr_in; nv++)
            v[nv] = slp_load(p, in, zero, (int32_t) nv);
        _func_rand(p, state, v, &nv, n_randint(state, 80), na, nr_ret, nf, 8, 1);
        slp_fit_length(p, 33, 0, 0);
        for (k = 0; k < 32; k++)
            slp_store(p, out, zero, (int32_t) k, _func_pick(state, v, nv));
        slp_return(p, SLP_NONE);

        bad = (slp_verify(NULL, p) != SLP_SUCCESS);
        if (!bad)
        {
            ok = _func_compile(code, c, p, SLP_CALLS_ALWAYS);
            nr_run[mod] += ok;
            nr_calls[mod] += ok && (c->nr_func > 0);
            for (k = 0; k < 40; k++)
                u32[k] = (uint32_t) (u[k] = mod ? n_randtest(state) % n : n_randtest(state));
            args[0] = half ? (void *) u32 : (void *) u;
            args[1] = half ? (void *) s1 : (void *) r1;
            bad = (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS);
            args[1] = half ? (void *) s2 : (void *) r2;
            if (ok)
            {
                uint64_t none[2];

                ((_func_boxed_fn) code->boxed)(none, args);
                bad |= half ? memcmp(s1, s2, sizeof(s1)) != 0 : memcmp(r1, r2, sizeof(r1)) != 0;
            }
        }
        if (bad)
        {
            slp_print(p);
            flint_printf("calls, iteration %wd: wrong\n", iter);
            return 1;
        }
        slp_clear(p);
        if (mod)
            gr_ctx_clear(zn);
    }

    /* (most have a call that stays) */
    for (k = 0; k < 2; k++)
    {
        if (2 * nr_calls[k] < nr_run[k])
        {
            flint_printf("only %wd of %wd programs with calls\n", nr_calls[k], nr_run[k]);
            return 1;
        }
        if (flint_test_multiplier() > 20)
            flint_printf("(%wd of %wd with calls) ", nr_calls[k], nr_run[k]);
    }

    slp_code_clear(code);
    slp_compiler_clear(c);
    gr_ctx_clear(ctx[0]);
    gr_ctx_clear(ctx[1]);
    return 0;
}

/* The passes that take no bodies alone, and a batch of a program with calls.  Returns 1 (after printing)
 * if they are wrong. */
static int
_test_batch(void)
{
    gr_ctx_t ctx;
    slp_t p, q;
    slp_ptr g;
    slp_opts_struct o = { NULL, 0 };
    slp_plan_t plan;
    slp_compiler_t c;
    slp_val x, y, r;
    slp_cond h;
    slp_arr in, out;
    uint64_t ret[2], u[16], v[16];
    ulong c0 = 0, c7 = 7;
    int64_t m = 16;
    void * args[3];
    slong k;

    gr_ctx_init_limb(ctx);
    slp_compiler_init(c);
    slp_init(p, ctx);
    slp_init(q, ctx);

    /* x -> 7 if x = 0, else x^2 */
    g = slp_func_body(p, slp_func_new(p));
    slp_fit_length(g, 10, 10, 10);
    x = slp_scalar(g, SLP_MAIN);
    y = slp_const_main(g, &c0);
    h = slp_if(g, slp_eq(g, x, y), 0);
    slp_return(g, slp_const_main(g, &c7));
    slp_fi(g, h, NULL, NULL);
    slp_return(g, slp_mul(g, x, x));

    slp_fit_length(p, 10, 10, 10);
    in = slp_input(p, SLP_MAIN);
    out = slp_output(p, SLP_MAIN);
    slp_arr_len(p, in, slp_const_z64(p, 1));
    slp_arr_len(p, out, slp_const_z64(p, 1));
    x = slp_load(p, in, slp_const_z64(p, 0), 0);
    slp_call(p, &r, 0, &x);
    slp_store(p, out, slp_const_z64(p, 0), 0, r);

    for (k = 0; k < 2; k++)
    {
        volatile int thrown = 0;

        _func_expect_throw = 1;
        if (setjmp(_func_jmp) != 0)
            thrown = 1;
        else if (k == 0)
            slp_dce(q, g);
        else
            slp_simplify(q, g);
        _func_expect_throw = 0;
        if (!thrown || strstr(_func_msg, "body") == NULL)
        {
            flint_printf("pass %wd took a body\n", k);
            return 1;
        }
    }

    o.calls = SLP_CALLS_NEVER;
    slp_plan_init(plan, p, 1);
    if (slp_plan(plan, c, p, &o) != SLP_SUCCESS || slp_batch(q, p, plan) != SLP_SUCCESS
            || slp_verify(NULL, q) != SLP_SUCCESS || _slp_has_op(q, SLP_OP_CALL))
    {
        flint_printf("batch of calls\n");
        return 1;
    }
    for (k = 0; k < 16; k++)
        u[k] = k % 5;
    args[0] = u;
    args[1] = v;
    args[2] = &m;
    if (slp_run(ret, q, args, SLP_RUN_DEBUG) != GR_SUCCESS)
        return 1;
    for (k = 0; k < 16; k++)
        if (v[k] != ((u[k] == 0) ? 7 : u[k] * u[k]))
        {
            flint_printf("batch of calls: element %wd\n", k);
            return 1;
        }

    slp_plan_clear(plan);
    slp_clear(p);
    slp_clear(q);
    slp_compiler_clear(c);
    gr_ctx_clear(ctx);
    return 0;
}

/* slp_run on calls.  Returns 1 (after printing) if it is wrong. */
static int
_test_run(flint_rand_t state)
{
    gr_ctx_t ctx[7];
    fmpz_t n;
    slp_compiler_t comp;
    slp_code_t code;
    slong iter, k;

    slp_compiler_init(comp);
    slp_code_init(code);
    gr_ctx_init_limb(ctx[0]);
    gr_ctx_init_uint(ctx[1], 32);
    gr_ctx_init_fmpz(ctx[2]);
    gr_ctx_init_nmod(ctx[3], 1000003);
    fmpz_init(n);
    fmpz_ui_pow_ui(n, 10, 50);
    fmpz_add_ui(n, n, 151);
    GR_MUST_SUCCEED(gr_ctx_init_mpn_mod(ctx[4], n));
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx[5], 1, 0));
    gr_ctx_init_fmpq(ctx[6]);

    for (iter = 0; iter < 700 * flint_test_multiplier(); iter++)
    {
        gr_ctx_struct * R = ctx[iter % 7];
        int64_t kv = n_randint(state, 5);
        slp_t p, q;
        gr_ptr x, c, r1, r2;
        void * args[3];
        uint64_t v1[2] = { 0 }, v2[2] = { 0 };
        int s1, s2;

        x = gr_heap_init_vec(2, R);
        c = gr_heap_init(R);
        r1 = gr_heap_init_vec(8, R);
        r2 = gr_heap_init_vec(8, R);
        if (_slp_ctx_float(R))
        {
            /* (finite, as gr has it) */
            for (k = 0; k < 2; k++)
                GR_MUST_SUCCEED(gr_set_si(GR_ENTRY(x, k, R->sizeof_elem), (slong) n_randint(state, 100) - 50, R));
            GR_MUST_SUCCEED(gr_set_si(c, n_randint(state, 10), R));
        }
        else
        {
            GR_MUST_SUCCEED(_gr_vec_randtest(x, state, 2, R));
            GR_MUST_SUCCEED(gr_randtest(c, state, R));
        }

        _func_prog(p, R, c, 1);
        _func_prog(q, R, c, 2);
        args[1] = x;
        args[2] = &kv;
        args[0] = r1;
        s1 = slp_run(v1, p, args, n_randint(state, 2) ? SLP_RUN_DEBUG : 0);
        args[0] = r2;
        s2 = slp_run(v2, q, args, SLP_RUN_DEBUG);
        /* compiled, but for the rings that have no code */
        if (s1 == GR_SUCCESS && iter % 7 != 2 && iter % 7 != 6 && _func_compile(code, comp, p,
                    n_randint(state, 2) ? SLP_CALLS_ALWAYS : SLP_CALLS_DEFAULT))
        {
            args[0] = r2;
            ((_func_boxed_fn) code->boxed)(v2, args);
            if (v1[0] != v2[0] || _gr_vec_equal(r1, r2, 8, R) != T_TRUE)
            {
                slp_print(p);
                flint_printf("calls compiled, ring %wd, k = %wd\n", iter % 7, (slong) kv);
                return 1;
            }
            args[0] = r2;
            s2 = slp_run(v2, q, args, 0);
        }
        if (s1 != GR_SUCCESS || s2 != GR_SUCCESS || v1[0] != v2[0] || v1[0] != (uint64_t) kv + 2
                || _gr_vec_equal(r1, r2, 8, R) != T_TRUE)
        {
            slp_print(p);
            flint_printf("calls, ring %wd: status %d and %d, k = %wd\n", iter % 7, s1, s2, (slong) kv);
            return 1;
        }

        slp_clear(p);
        slp_clear(q);
        gr_heap_clear_vec(x, 2, R);
        gr_heap_clear(c, R);
        gr_heap_clear_vec(r1, 8, R);
        gr_heap_clear_vec(r2, 8, R);
    }

    /* an op that fails, and one that is undefined, in a function called by another:
       (x, k) -> 1 / x, k + k */
    for (iter = 0; iter < 4; iter++)
    {
        slp_t p;
        slp_ptr g;
        slp_val v[2], r[2];
        fmpq_t x;
        int64_t kv = (iter & 1) ? INT64_MAX : 4;
        void * args[2] = { x, &kv };
        uint64_t ret[2];
        slong f;
        volatile int thrown = 0;
        volatile int status = -1;

        fmpq_init(x);
        fmpq_set_si(x, (iter & 2) ? 0 : 3, 1);
        slp_init(p, ctx[6]);
        for (f = 0; f <= 2; f++)
        {
            g = (f < 2) ? slp_func_body(p, slp_func_new(p)) : p;
            slp_fit_length(g, 4, 8, 8);
            v[0] = slp_scalar(g, SLP_MAIN);
            v[1] = slp_scalar(g, SLP_Z64);
            if (f == 0)
            {
                r[1] = slp_add(g, v[1], v[1]);
                r[0] = slp_inv(g, v[0]);
            }
            else
                slp_call(g, r, f - 1, v);
            if (f < 2) slp_return_n(g, r, 2);
            else slp_return(g, r[1]);
        }

        _func_expect_throw = 1;
        if (setjmp(_func_jmp) == 0)
            status = slp_run(ret, p, args, SLP_RUN_DEBUG);
        else
            thrown = 1;
        _func_expect_throw = 0;
        if (thrown != (iter & 1) || (thrown && strstr(_func_msg, "function") == NULL)
                || (!thrown && (status != ((iter & 2) ? GR_DOMAIN : GR_SUCCESS) || (status == GR_SUCCESS && ret[0] != 8))))
        {
            flint_printf("failing in a function, case %wd: thrown %d, status %d\n", iter, thrown, status);
            return 1;
        }
        slp_clear(p);
        fmpq_clear(x);
    }

    fmpz_clear(n);
    slp_code_clear(code);
    slp_compiler_clear(comp);
    for (k = 0; k < 7; k++)
        gr_ctx_clear(ctx[k]);
    return 0;
}

/* The functions of a program, and the records that slp_call and slp_return_n
 * make. */
TEST_FUNCTION_START(slp_func, state)
{
    slong iter;

    flint_set_throw(_func_throw);
    if (_test_run(state))
        TEST_FUNCTION_FAIL("slp_run\n");
    if (_test_batch())
        TEST_FUNCTION_FAIL("batch\n");
    if (_test_calls(state))
        TEST_FUNCTION_FAIL("");
    if (_test_inline(state))
        TEST_FUNCTION_FAIL("slp_inline\n");

    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slong nr_func = 1 + n_randint(state, 12), f, k, round;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);

        /* (again after a reset, which drops the functions) */
        for (round = 0; round < 2; round++)
        {
            slp_ptr first = NULL;

            for (f = 0; f <= nr_func; f++)
            {
                slp_ptr g = p;
                slp_val v[256], res[256];
                slong nr_arg = n_randint(state, n_randint(state, 2) ? 6 : 256);
                slong nr_ret = (f < nr_func) ? n_randint(state, n_randint(state, 2) ? 6 : 256) : n_randint(state, 3);
                const uint32_t * ret = NULL;
                slong callee, nr_in, nr_out;

                if (f < nr_func)
                {
                    if (slp_func_new(p) != (slp_func) f)
                        TEST_FUNCTION_FAIL("function %wd has another number\n", f);
                    g = slp_func_body(p, f);
                    if (f == 0)
                        first = g;
                }
                if (slp_func_body(g, 0) != first || g->ctx != ctx || g->funcs != p->funcs
                        || g->func != ((f < nr_func) ? (slp_func) f : SLP_NONE))
                    TEST_FUNCTION_FAIL("body %wd\n", f);

                /* arguments of any type, one at least to draw from */
                for (k = 0; k < FLINT_MAX(nr_arg, 1); k++)
                    v[k] = slp_scalar(g, (slp_type_t) n_randint(state, SLP_TYPE_COUNT));
                nr_arg = g->nr_args;

                if (f > 0)
                {
                    slp_srcptr h;
                    slp_val arg[256];
                    slp_ins_srcptr ins;

                    callee = n_randint(state, f);
                    h = slp_func_body(g, callee);
                    nr_in = h->nr_args;
                    nr_out = _slp_returned(&ret, h);
                    for (k = 0; k < nr_in; k++)
                        arg[k] = v[n_randint(state, nr_arg)];

                    slp_fit_length(g, 1, nr_out, 1 + nr_in);
                    slp_call(g, n_randint(state, 4) ? res : NULL, callee, arg);

                    ins = g->ins + g->nr_ins - 1;
                    if (ins->op != SLP_OP_CALL || ins->nr_in != nr_in || ins->nr_out != nr_out
                            || slp_ins_nr_slots(ins) != 1 + nr_in
                            || slp_ins_get_slot(g, ins, nr_in) != (uint32_t) callee
                            || (nr_out == 0) != (ins->out0 == SLP_NONE))
                        TEST_FUNCTION_FAIL("call of %wd in %wd\n", callee, f);
                    for (k = 0; k < nr_in; k++)
                        if (slp_ins_get_slot(g, ins, k) != arg[k])
                            TEST_FUNCTION_FAIL("argument %wd\n", k);
                    for (k = 0; k < nr_out; k++)
                        if (g->vals[ins->out0 + k].type != h->vals[ret[k]].type
                                || g->vals[ins->out0 + k].aux != (uint32_t) (g->nr_ins - 1))
                            TEST_FUNCTION_FAIL("result %wd\n", k);
                }

                if (_slp_returned(NULL, g) != 0)
                    TEST_FUNCTION_FAIL("values returned without a RETURN\n");
                for (k = 0; k < nr_ret; k++)
                    res[k] = n_randint(state, g->nr_vals);
                slp_fit_length(g, 1, 0, nr_ret);
                slp_return_n(g, res, nr_ret);
                if (_slp_returned(&ret, g) != nr_ret)
                    TEST_FUNCTION_FAIL("%wd values returned\n", nr_ret);
                for (k = 0; k < nr_ret; k++)
                    if (ret[k] != res[k])
                        TEST_FUNCTION_FAIL("returned value %wd\n", k);
            }

            if (round == 0)
            {
                _slp_reset(p, ctx);
                if (p->funcs->nr != 0)
                    TEST_FUNCTION_FAIL("functions after a reset\n");
            }
        }

        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    TEST_FUNCTION_END(state);
}
