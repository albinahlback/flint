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
#include "ulong_extras.h"
#include "double_extras.h"
#include "gr.h"
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

/* (every op on lanes, and random programs of them, are in t-lanes.c) */

/* What to compile for, and whether that runs here: set by the test. */
static slp_target_struct _vec_target;
static slp_opts_struct _vec_opts = { &_vec_target, 0 };
static int _vec_runs;

/* The doubles, or floats, of a vector register. */
static int
_vec_lanes(int single)
{
    return ((_vec_target.arch == SLP_ARCH_ARM64) ? 2 : _slp_x86_vec(&_vec_target) / 8) << (single != 0);
}

/* Whether each vector in slots of c is at a multiple of its size, of an rsp that
 * is made one if there are any (sp of arm64 always is), and each ret
 * of x86-64 code with vectors, of no other, comes after a vzeroupper (but
 * the last, of the boxed entry, which calls the code). */
static int
_vec_clean(const slp_compiler_t c)
{
    size_t at = 0;
    char s[128];
    int wide = 0, zero = 0, bad = 0, slots = 0, nr_and = 0;
    char and[32];
    slong k;

    for (k = 0; k < c->mir.nr_vreg; k++)
        if (c->mir.vreg[k].flags & SLP_VREG_WIDE)
        {
            wide = 1;
            if (c->mir.vreg[k].spill != SLP_NONE && c->mir.vreg[k].spill % c->mir.wide != 0)
                return 0;
            slots |= (c->mir.vreg[k].spill != SLP_NONE);
        }
    if (_vec_target.arch != SLP_ARCH_X86_64)
        return 1;
    snprintf(and, sizeof(and), "and rsp, %d", -8 * (int) c->mir.wide);
    while (at < c->code.len)
    {
        at += _slp_x86_disasm(s, sizeof(s), c->code.data + at, c->code.len - at);
        if (strcmp(s, "ret") == 0)
        {
            if (bad)
                return 0;
            bad = (zero != wide);
        }
        zero = (strcmp(s, "vzeroupper") == 0);
        nr_and += (strcmp(s, and) == 0);
    }
    return nr_and == slots;
}

/* The number of instructions of op in the code last made. */
static slong
_vec_count(const slp_compiler_t c, unsigned op)
{
    slong k, n = 0;

    for (k = 0; k < c->mir.nr_ins; k++)
        n += (c->mir.ins[k].op == op);
    return n;
}

/* Compiles p for the target and, where that runs, checks that it leaves in the
 * arrays, the first nr_arr arguments, of size[k] bytes, what slp_run does. */
static void
_vec_check(slp_compiler_t c, const slp_t p, void * const * args, const size_t * size, slong nr_arr,
        const char * what)
{
    slp_code_t f;
    void * x[2][24];
    slong k, j;

    slp_code_init(f);
    if (slp_compile(f, c, p, &_vec_opts) != SLP_SUCCESS)
    {
        slp_print(p);
        flint_throw(FLINT_ERROR, "vectors: %s: not compiled\n", what);
    }
    if (_vec_target.arch == SLP_ARCH_ARM64 ? !_compile_a64_readable(c) : !_compile_x86_readable(c))
    {
        _slp_code_print(c->code.data, c->code.len, _vec_target.arch);
        flint_throw(FLINT_ERROR, "vectors: %s: code the disassembler does not read\n", what);
    }
    if (!_vec_clean(c))
    {
        _slp_code_print(c->code.data, c->code.len, _vec_target.arch);
        flint_throw(FLINT_ERROR, "vectors: %s: slots or vzeroupper\n", what);
    }

    if (_vec_runs)
    {
        for (j = 0; j < 2; j++)
            for (k = 0; k < p->nr_args; k++)
            {
                x[j][k] = args[k];
                if (k < nr_arr)
                    x[j][k] = memcpy(flint_malloc(size[k]), args[k], size[k]);
            }
        if (slp_run(NULL, p, x[0], SLP_RUN_DEBUG) != GR_SUCCESS)
            flint_throw(FLINT_ERROR, "vectors: %s: slp_run failed\n", what);
        ((_compile_boxed_fn) f->boxed)(NULL, x[1]);
        for (k = 0; k < nr_arr; k++)
            if (memcmp(x[0][k], x[1][k], size[k]) != 0)
            {
                slp_print(p);
                _slp_mir_print(&c->mir);
                _slp_code_print(c->code.data, c->code.len, _vec_target.arch);
                flint_throw(FLINT_ERROR, "vectors: %s: array %wd\n", what, k);
            }
        for (j = 0; j < 2; j++)
            for (k = 0; k < nr_arr; k++)
                flint_free(x[j][k]);
    }

    slp_code_clear(f);
}

static void
_vec_ring(gr_ctx_t ctx, int single)
{
    if (single) gr_ctx_init_ffloat(ctx);
    else GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
}

/* Sets the n entries of x to small multiples of 1/8 that are not 0. */
static void
_vec_rand(void * x, slong n, int single, flint_rand_t state)
{
    slong k;

    for (k = 0; k < n; k++)
    {
        double d = ((double) n_randint(state, 100) + 1) / 8;

        if (n_randint(state, 2)) d = -d;
        if (single) ((float *) x)[k] = (float) d;
        else ((double *) x)[k] = d;
    }
}

/* A PERM of v of w lanes: a rotation, an exchange, or any. */
static slp_val
_vec_perm(slp_t p, slp_val v, int w, flint_rand_t state)
{
    uint8_t ix[64];
    int k = 1 + n_randint(state, w - 1), kind = n_randint(state, 5), j;

    while (kind >= 3 && (k & (k - 1)) != 0)
        k &= k - 1;
    for (j = 0; j < w; j++)
        ix[j] = (uint8_t) ((kind == 0) ? (int) n_randint(state, w) : (kind < 3) ? (j + k) % w : (j ^ k) % w);
    return slp_perm(p, v, ix, w);
}

/* n vectors live at once, and some doubles and words among them. */
static void
_vec_pressure(slp_compiler_t c, int single, slong n, slong nr_word, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b, z;
    slp_val i, len, v[64], w[40], s, t;
    double x[512], y[18];
    int64_t zz[40];
    void * args[3];
    slong k, nr_wide = 0;
    int l = _vec_lanes(single);

    _vec_ring(ctx, single);
    _vec_rand(x, single ? 1024 : 512, single, state);
    memset(y, 0, sizeof(y));
    for (k = 0; k < 40; k++)
        zz[k] = (int64_t) n_randbits(state, 30);
    args[0] = x;
    args[1] = y;
    args[2] = zz;

    slp_init(p, ctx);
    a = slp_input(p, SLP_MAIN);
    b = slp_output(p, SLP_MAIN);
    z = slp_inplace(p, SLP_Z64);
    len = slp_const_z64(p, single ? 1024 : 512);
    slp_arr_len(p, a, len);
    len = slp_const_z64(p, 18);
    slp_arr_len(p, b, len);
    len = slp_const_z64(p, 40);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 8 * n + 4 * 40, 8 * n + 4 * 40, 0);

    for (k = 0; k < nr_word; k++)
        w[k] = slp_mul(p, slp_load(p, z, i, (int32_t) k), slp_load(p, z, i, (int32_t) k));
    /* (a scalar first, whose sign mask is not that of the vectors; then every
       fifth is one; and of an input some are only read, which may be read
       again instead of spilled) */
    slp_store(p, b, i, 17, slp_neg(p, slp_load(p, a, i, 3)));
    for (k = 0; k < n; k++)
    {
        v[k] = slp_load_lanes(p, a, i, (int32_t) (l * k), (k % 5 == 4) ? 1 : l);
        if (k % 3 != 0)
            v[k] = slp_neg(p, v[k]);
    }
    s = t = SLP_NONE;
    for (k = 0; k < n; k++)
        if (k % 5 == 4) t = (t == SLP_NONE) ? v[k] : slp_sub(p, v[k], t);
        else s = (s == SLP_NONE) ? v[k] : slp_sub(p, v[k], s);
    for (k = n - 1; k >= 0; k--)
        if (k % 5 == 4) t = slp_add(p, v[k], slp_max(p, t, v[(k + 5) % (n - n % 5)]));
        else s = slp_sub(p, slp_min(p, v[k], s), v[(k + 1) % 5 == 4 ? 0 : (k + 1) % n]);
    slp_store(p, b, i, 0, s);
    if (t != SLP_NONE)
        slp_store(p, b, i, 16, t);
    for (k = 0; k < nr_word; k++)
        slp_store(p, z, i, (int32_t) k, slp_sub(p, w[k], w[(k + 1) % nr_word]));

    {
        size_t size[3] = { sizeof(x), sizeof(y), sizeof(zz) };

        _vec_check(c, p, args, size, 3, "pressure");
    }
    for (k = 0; k < c->mir.nr_vreg; k++)
        nr_wide += (c->mir.vreg[k].spill != SLP_NONE && (c->mir.vreg[k].flags & SLP_VREG_WIDE));
    if (n >= 48 && nr_wide == 0)
        flint_throw(FLINT_ERROR, "vectors: pressure: no vector spilled\n");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* n vectors of doubles live at once, among them words, for slots past what the offset
 * of a load reaches on arm64 (65536 bytes for vectors). */
static void
_vec_far(slp_compiler_t c, slong n, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, x[8], * v, s;
    double y[128];
    void * args[1];
    size_t size[1] = { sizeof(y) };
    slong k, nr_wide = 0;
    int l = _vec_lanes(0);

    _vec_ring(ctx, 0);
    _vec_rand(y, 128, 0, state);
    args[0] = y;
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 128));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 4 * n + 32, 4 * n + 32, 0);
    v = flint_malloc(n * sizeof(slp_val));
    for (k = 0; k < 8; k++)
        x[k] = slp_load_lanes(p, a, i, (int32_t) (l * k), l);
    /* (all different, so that none is merged with another) */
    for (k = 0; k < n; k++)
        v[k] = slp_sub(p, (k < 8) ? x[k] : v[k - 8 + k % 3], x[(k * 5 + 1) % 8]);
    s = x[0];
    for (k = n - 1; k >= 0; k--)
        s = slp_sub(p, slp_min(p, v[k], s), v[(k * 7 + 3) % n]);
    slp_store(p, a, i, 0, s);
    _vec_check(c, p, args, size, 1, "far slots");
    for (k = 0; k < c->mir.nr_vreg; k++)
        if (c->mir.vreg[k].spill != SLP_NONE && (c->mir.vreg[k].flags & SLP_VREG_WIDE))
            nr_wide = FLINT_MAX(nr_wide, (slong) c->mir.vreg[k].spill);
    if (n >= 5000 && nr_wide < 8192)
        flint_throw(FLINT_ERROR, "vectors: far slots: up to %wd only\n", nr_wide);
    flint_free(v);
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* n vectors live at once, and arguments passed on the stack: 12 MAIN values (of
 * which 8 are in registers) and nr_word words (3 at most in registers), in any
 * order. */
static void
_vec_stack(slp_compiler_t c, int single, slong n, slong nr_word, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b, z;
    slp_val i, len, v[64], g[12], w[9], s;
    double x[512], y[8];
    int64_t zz[9], words[9];
    char mains[12][8];
    void * args[24] = { x, y, zz };
    size_t size[3] = { sizeof(x), sizeof(y), sizeof(zz) };
    slong k, ng = 0, nw = 0;
    int l = _vec_lanes(single);

    _vec_ring(ctx, single);
    _vec_rand(x, single ? 1024 : 512, single, state);
    memset(y, 0, sizeof(y));
    memset(zz, 0, sizeof(zz));

    slp_init(p, ctx);
    a = slp_input(p, SLP_MAIN);
    b = slp_output(p, SLP_MAIN);
    z = slp_output(p, SLP_Z64);
    while (ng < 12 || nw < nr_word)
    {
        k = 3 + ng + nw;
        if (nw == nr_word || (ng < 12 && n_randint(state, 2)))
        {
            _vec_rand(mains[ng], 1, single, state);
            args[k] = mains[ng];
            g[ng++] = slp_scalar(p, SLP_MAIN);
        }
        else
        {
            words[nw] = (int64_t) n_randbits(state, 60);
            args[k] = words + nw;
            w[nw++] = slp_scalar(p, SLP_Z64);
        }
    }
    len = slp_const_z64(p, single ? 1024 : 512);
    slp_arr_len(p, a, len);
    len = slp_const_z64(p, single ? 16 : 8);
    slp_arr_len(p, b, len);
    len = slp_const_z64(p, 9);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 6 * n + 50, 6 * n + 50, 0);

    for (k = 0; k < n; k++)
        v[k] = slp_neg(p, slp_load_lanes(p, a, i, (int32_t) (l * k), l));
    s = v[0];
    for (k = 1; k < n; k++)
        s = slp_sub(p, v[k], s);
    for (k = 0; k < 12; k++)
        s = slp_sub(p, slp_broadcast(p, g[k], l), s);
    for (k = n - 1; k >= 0; k--)
        s = slp_sub(p, v[k], s);
    slp_store(p, b, i, 0, s);
    for (k = 0; k < nr_word; k++)
        slp_store(p, z, i, (int32_t) k, w[k]);

    _vec_check(c, p, args, size, 3, "stack arguments");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Stores of scalars into the last lanes of vectors loaded before them, and
 * loads of vectors after such stores, among n words more than there are
 * registers for, which has the scheduler reorder: not those that touch the
 * same lane. */
static void
_vec_overlap(slp_compiler_t c, int single, slong n, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b, z;
    slp_val i, len, v[40], u[40];
    double x[96], y[96];
    int64_t zz[40];
    void * args[3] = { x, y, zz };
    size_t size[3] = { sizeof(x), sizeof(y), sizeof(zz) };
    int w = _vec_lanes(single);
    slong k;

    _vec_ring(ctx, single);
    _vec_rand(x, single ? 192 : 96, single, state);
    _vec_rand(y, single ? 192 : 96, single, state);
    for (k = 0; k < 40; k++)
        zz[k] = (int64_t) n_randbits(state, 16);     /* (whose products below stay in a word) */

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    b = slp_inplace(p, SLP_MAIN);
    z = slp_inplace(p, SLP_Z64);
    len = slp_const_z64(p, single ? 192 : 96);
    slp_arr_len(p, a, len);
    slp_arr_len(p, b, len);
    len = slp_const_z64(p, 40);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 12 * n + 10, 12 * n + 10, 0);
    for (k = 0; k < n; k++)
        u[k] = slp_load(p, z, i, (int32_t) k);
    for (k = 0; k < n; k++)
    {
        int32_t at = (int32_t) (w * n_randint(state, 4)), l = (int32_t) n_randint(state, w);

        if (n_randint(state, 2))
        {
            v[k] = slp_load_lanes(p, a, i, at, w);
            slp_store(p, b, i, (int32_t) (w * (k % 12)), v[k]);
        }
        else
            slp_store(p, a, i, at + l, slp_set_z64(p, u[n_randint(state, n)]));
        u[k] = slp_add(p, slp_mul(p, u[k], u[n - 1 - k]), u[(k + 7) % n]);
        if (n_randint(state, 3) == 0)
            slp_store(p, z, i, (int32_t) n_randint(state, 40), u[n_randint(state, n)]);
    }
    for (k = 0; k < n; k++)
        slp_store(p, z, i, (int32_t) k, u[k]);
    _vec_check(c, p, args, size, 3, "overlap");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* A loop passing on n values, vectors, floats and words, each time in
 * another order (of those of a kind): copies with cycles, in registers and
 * in slots. */
static void
_vec_copies(slp_compiler_t c, int single, slong n, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, z;
    slp_val i, len, nt, v[60];
    slp_loop l;
    double x0[480];
    int64_t zz[60], m;
    int kind[60], wl = _vec_lanes(single);
    slong perm[60], k, j;
    void * args[3];

    _vec_ring(ctx, single);
    _vec_rand(x0, single ? 960 : 480, single, state);
    for (k = 0; k < 60; k++)
        zz[k] = k;

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    z = slp_inplace(p, SLP_Z64);
    nt = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, wl * 60);
    slp_arr_len(p, a, len);
    len = slp_const_z64(p, 60);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 3 * n + 10, 4 * n + 10, 2 * n + 10);

    for (k = 0; k < n; k++)
    {
        kind[k] = n_randint(state, 5);
        perm[k] = k;
        if (kind[k] == 4) v[k] = slp_load(p, z, i, (int32_t) k);
        else v[k] = slp_load_lanes(p, a, i, (int32_t) (wl * k), (kind[k] == 3) ? 1 : wl);
        if (kind[k] < 3)
            kind[k] = 0;
    }
    for (k = 0; k < 3 * n; k++)
    {
        slong r = n_randint(state, n), s = n_randint(state, n);

        if (kind[r] == kind[s])
            FLINT_SWAP(slong, perm[r], perm[s]);
    }

    l = slp_loop_begin(p, nt, 0, 1, n, v);
    {
        slp_val u[60];

        for (k = 0; k < n; k++)
        {
            j = perm[k];
            u[k] = slp_loop_carried(l, j);
            /* (some are new, so that not all are copies) */
            if (n_randint(state, 6) == 0)
                u[k] = slp_add(p, u[k], slp_loop_carried(l, k));
        }
        slp_loop_end(p, l, u, v);
    }
    for (k = 0; k < n; k++)
        slp_store(p, (kind[k] == 4) ? z : a, i, (int32_t) ((kind[k] == 4) ? k : wl * k), v[k]);

    args[0] = x0;
    args[1] = zz;
    args[2] = &m;
    for (m = 0; m < 6; m++)
    {
        size_t size[2] = { sizeof(x0), sizeof(zz) };

        _vec_check(c, p, args, size, 2, "copies");
    }

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* A loop carrying nr vectors, each made by ops that write the register of an
 * operand (fmla, fmls, ins) from what is there: from its last value mostly,
 * but also from another's, one in the middle, or one used again. */
static void
_vec_sums(slp_compiler_t c, int single, slong nr, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, len, m, x, s, v[8], u[60];
    slp_loop l;
    double y[100];
    int64_t n;
    int w = _vec_lanes(single);
    slong k, j, nu, body = 1 + n_randint(state, 12);
    slong last[8];
    void * args[2];
    size_t size[1] = { sizeof(y) };

    _vec_ring(ctx, single);
    _vec_rand(y, 100, single, state);
    /* (so that sums of products stay finite) */
    for (k = 0; k < 100; k++)
        if (single) ((float *) y)[k] /= 16;
        else y[k] /= 16;

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, 100);
    slp_arr_len(p, a, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 100, 100, 40);
    for (k = 0; k < nr; k++)
        v[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    s = slp_load(p, a, i, 50);
    l = slp_loop_begin(p, m, 0, 1, nr, v);
    x = slp_load_lanes(p, a, slp_loop_index(l), 60, w);
    for (k = 0; k < nr; k++)
    {
        u[k] = slp_loop_carried(l, k);
        last[k] = k;
    }
    nu = nr;
    u[nu++] = x;
    for (k = 0; k < body; k++)
    {
        slong at = n_randint(state, nr);
        slp_val t = u[n_randint(state, 5) ? last[at] : (slong) n_randint(state, nu)];
        slp_val f = u[n_randint(state, 5) ? nr : (slong) n_randint(state, nu)];

        j = n_randint(state, 5);
        u[nu] = (j == 0) ? slp_insert(p, t, n_randint(state, w), s)
              : (j == 4) ? _vec_perm(p, t, w, state)
              : (j == 1) ? slp_fma(p, x, slp_neg(p, f), t) : slp_fma(p, x, f, t);
        last[at] = nu++;
    }
    for (k = 0; k < nr; k++)
        v[k] = u[n_randint(state, 6) ? last[k] : (slong) n_randint(state, nu)];
    slp_loop_end(p, l, v, v);
    for (k = 0; k < nr; k++)
        slp_store(p, a, i, (int32_t) (w * k), v[k]);

    args[0] = y;
    args[1] = &n;
    for (n = 0; n < 5; n++)
        _vec_check(c, p, args, size, 1, "sums");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Masks: compares of vectors with NaNs, infinities and zeros of both signs
 * among them, and random ops on their results, which SELs then read, some
 * carried by a loop, some extracted, and some from words. */
static void
_vec_masks(slp_compiler_t c, int single, flint_rand_t state)
{
    static const double special[8] = { 0.0, -0.0, 1.0, -1.0, 2.5, D_INF, -D_INF, D_NAN };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, len, m, x[4], u[60], v[3], t, f;
    slp_loop l;
    double y[64];
    int64_t n;
    int w = _vec_lanes(single), op;
    slong k, nu = 0, nr = 1 + n_randint(state, 3), body = 1 + n_randint(state, n_randint(state, 3) ? 12 : 50);
    void * args[2];
    size_t size[1] = { sizeof(y) };

    _vec_ring(ctx, single);
    for (k = 0; k < (single ? 128 : 64); k++)
        if (single) ((float *) y)[k] = (float) special[n_randint(state, 8)];
        else y[k] = special[n_randint(state, 8)];

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, single ? 128 : 64);
    slp_arr_len(p, a, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 500, 500, 40);
    for (k = 0; k < 4; k++)
        x[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    for (k = 0; k < nr; k++)
        v[k] = (k == 1) ? slp_broadcast(p, slp_ne(p, m, i), w) : slp_le(p, x[k], x[k + 1]);
    l = slp_loop_begin(p, m, 0, 1, nr, v);
    for (k = 0; k < nr; k++)
        u[nu++] = slp_loop_carried(l, k);
    for (k = 0; k < body; k++)
    {
        slp_val b = x[n_randint(state, 4)], d = x[n_randint(state, 4)];

        t = u[n_randint(state, nu)];
        f = u[n_randint(state, nu)];
        op = (int) n_randint(state, 16);
        t = (op == 0) ? slp_eq(p, b, d) : (op == 1) ? slp_ne(p, b, d)
                : (op == 2) ? slp_lt(p, b, d) : (op == 3) ? slp_le(p, b, d)
                : (op == 4) ? slp_and(p, t, f) : (op == 5) ? slp_or(p, t, f)
                : (op == 6) ? slp_xor(p, t, f) : (op == 7) ? slp_eq(p, t, f)
                : (op == 8) ? slp_ne(p, t, f) : (op == 9) ? slp_not(p, t)
                : (op == 10) ? slp_sel(p, t, f, u[n_randint(state, nu)])
                : (op == 11) ? slp_insert(p, t, n_randint(state, w), slp_extract(p, f, n_randint(state, w)))
                : (op == 12) ? slp_insert(p, t, n_randint(state, w), slp_lt(p, slp_loop_index(l), m))
                : (op == 13) ? slp_broadcast(p, slp_any(p, t), w)
                : (op == 15) ? _vec_perm(p, t, w, state)
                : slp_broadcast(p, slp_extract(p, t, n_randint(state, w)), w);
        u[nu++] = t;
        if (n_randint(state, 3) == 0)
            x[n_randint(state, 4)] = slp_sel(p, t, b, d);
        /* (as those of x would not be made if none ran) */
        slp_store(p, a, i, (int32_t) (w * (4 + n_randint(state, 4))), slp_sel(p, t, b, d));
    }
    for (k = 0; k < nr; k++)
        v[k] = u[n_randint(state, nu)];
    slp_loop_end(p, l, v, v);
    x[0] = slp_load_lanes(p, a, i, 0, w);
    x[1] = slp_load_lanes(p, a, i, w, w);
    for (k = 0; k < nr; k++)
        slp_store(p, a, i, (int32_t) (w * k), slp_sel(p, v[k], x[0], x[1]));
    if (slp_verify(NULL, p) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "vectors: masks: program not valid\n");

    args[0] = y;
    args[1] = &n;
    for (n = 0; n < 4; n++)
        _vec_check(c, p, args, size, 1, "masks");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

#define VEC_LEN 6000

/* Loads and stores of vectors and scalars, near and overlapping each other
 * at first + s i + off for an i of a loop (by a pointer, if nothing else is
 * done with it) or a constant, and far away. */
static void
_vec_memory(slp_compiler_t c, int single, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b;
    slp_val first, len, at, v[40], nt;
    slp_loop l;
    void * x = flint_malloc(VEC_LEN * 8), * y = flint_malloc(VEC_LEN * 8), * args[4];
    int64_t f0 = 40 + n_randint(state, 4), m;
    slong k, nr = 0, body = 2 + n_randint(state, 14);
    int wl = _vec_lanes(single), s = n_randint(state, 4), loop = n_randint(state, 4) != 0;
    int far = n_randint(state, 3) == 0;
    int32_t base = far ? (int32_t) n_randint(state, 5700) : 0;
    size_t size[2];

    size[0] = size[1] = VEC_LEN * (single ? 4 : 8);

    _vec_ring(ctx, single);
    _vec_rand(x, VEC_LEN, single, state);
    _vec_rand(y, VEC_LEN, single, state);

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    b = n_randint(state, 2) ? slp_inplace(p, SLP_MAIN) : a;
    first = slp_scalar(p, SLP_Z64);
    nt = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, VEC_LEN);
    slp_arr_len(p, a, len);
    if (b != a)
        slp_arr_len(p, b, len);
    if (n_randint(state, 4) == 0)
        first = slp_const_z64(p, f0);
    slp_const_z64(p, 0);
    slp_const_z64(p, s);
    slp_fit_length(p, 60, 60, 20);
    v[nr++] = slp_load_lanes(p, a, first, 0, wl);
    v[nr++] = slp_load_lanes(p, b, first, 1, wl);

    if (loop)
        l = slp_loop_begin(p, nt, 0, 1, 0, NULL);
    at = first;
    if (loop && s != 0)
    {
        at = slp_loop_index(l);
        if (s == 2)
            at = slp_mul_2exp(p, at, slp_const_z64(p, 1));
        slp_fit_length(p, 60, 60, 20);
        if (s != 3)
            at = slp_add(p, first, at);
        else
            at = slp_add(p, first, slp_mul(p, at, slp_loop_index(l)));
    }
    for (k = 0; k < body; k++)
    {
        int32_t off = base + (int32_t) n_randint(state, 12) - (far ? 0 : 6);
        slp_arr r = n_randint(state, 2) ? a : b;
        int w = n_randint(state, 4) ? wl : 1;

        if (n_randint(state, 2))
        {
            slp_val u = slp_load_lanes(p, r, at, off, w);

            if (w == 1)
                u = slp_insert(p, v[n_randint(state, nr)], n_randint(state, wl), u);
            else if (n_randint(state, 2))
                u = slp_add(p, u, v[n_randint(state, nr)]);
            v[nr++] = u;
        }
        else
        {
            slp_val u = v[n_randint(state, nr)];

            slp_store(p, r, at, off, (w > 1) ? u : slp_extract(p, u, n_randint(state, wl)));
        }
    }
    if (loop)
        slp_loop_end(p, l, NULL, NULL);
    if (slp_verify(NULL, p) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "vectors: memory: not valid\n");

    args[0] = x;
    args[1] = y;
    args[1 + (b != a)] = &f0;
    args[2 + (b != a)] = &m;
    for (m = 0; m < 5; m++)
        _vec_check(c, p, args, size, 1 + (b != a), "memory");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
    flint_free(x);
    flint_free(y);
}

/* Whether the target has vectors of limbs of 64 bits. */
static int
_vec_has_64(void)
{
    return _slp_backend(_vec_target.arch)->lanes(&_vec_target, 0, 64, SLP_OP_BROADCAST) > 1;
}

/* Limbs of 32 or 64 bits: random ops on vectors of w, n of them live at once, in a
 * loop that passes them on, with shifts by constants and by words, masks, and
 * lanes that go to general registers and back.  Returns the vectors spilled. */
static slong
_vec_limbs(slp_compiler_t c, int bits, slong n, int w, flint_rand_t state)
{
    /* (for 32 bits, the low halves) */
    static const uint64_t edge[2][6] = {
        { 0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0xffff0000 },
        { 0, 1, INT64_MAX, UINT64_C(1) << 63, UINT64_MAX, UINT64_MAX << 32 } };
    const uint64_t * edges = edge[bits == 64];
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, z;
    slp_val i, len, m, cnt, v[60], u[60], x, y, s, f;
    slp_loop l;
    uint64_t xs[60 * 16 + 16], cst;
    int sz = bits / 8;
    int64_t zs[8], ms = n_randint(state, 4), cs = n_randint(state, 2) ? (int64_t) n_randint(state, 300)
        : (int64_t) n_randbits(state, 40);
    void * args[4] = { xs, zs, &ms, &cs };
    size_t size[2] = { (60 * 16 + 16) * sz, sizeof(zs) };
    slong k, nr_op = n + n_randint(state, 20), nr = 0;

    for (k = 0; k < 60 * 16 + 16; k++)
        _slp_word_set((char *) xs + sz * k, n_randint(state, 4) ? n_randlimb(state) : edges[n_randint(state, 6)], sz);
    /* (also counts whose low half alone is small) */
    if (n_randint(state, 4) == 0)
        cs = ((int64_t) 1 << (32 + n_randint(state, 20))) + (int64_t) n_randint(state, 40);
    for (k = 0; k < 8; k++)
        zs[k] = n_randint(state, n_randint(state, 2) ? 2 * bits + 6 : 300);

    if (bits == 64) gr_ctx_init_limb(ctx);
    else gr_ctx_init_uint(ctx, bits);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    z = slp_inplace(p, SLP_Z64);
    m = slp_scalar(p, SLP_Z64);
    cnt = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 60 * 16 + 16));
    len = slp_const_z64(p, 8);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 100, 100, 200);
    for (k = 0; k < n; k++)
        v[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    l = slp_loop_begin(p, m, 0, 1, n, v);
    for (k = 0; k < n; k++)
        u[k] = slp_loop_carried(l, k);
    for (k = 0; k < nr_op; k++)
    {
        slong at = (k < n) ? k : (slong) n_randint(state, n);
        int op = n_randint(state, 27);

        _slp_word_set(&cst, n_randint(state, 2) ? edges[n_randint(state, 6)] : n_randlimb(state), sz);
        s = slp_const_main(p, &cst);
        /* (all counts of a shift, and rotations by any) */
        y = slp_const_z64(p, n_randint(state, bits + 8));
        slp_fit_length(p, 28, 36, 0);
        if (n_randint(state, 3) == 0)
            y = n_randint(state, 2) ? cnt : slp_load(p, z, slp_loop_index(l), (int32_t) n_randint(state, 4));
        x = u[at];
        f = u[n_randint(state, n)];
        switch (op)
        {
            case 0: x = slp_add(p, x, f); break;
            case 1: x = slp_sub(p, f, x); break;
            case 2: x = slp_mul(p, x, f); break;
            case 3: x = slp_fma(p, x, f, u[n_randint(state, n)]); break;
            case 4: x = slp_neg(p, x); break;
            case 5: x = slp_not(p, x); break;
            case 6: x = slp_and(p, x, slp_broadcast(p, s, w)); break;
            case 7: x = slp_or(p, x, f); break;
            case 8: x = slp_xor(p, x, f); break;
            case 9: x = slp_min(p, x, f); break;
            case 10: x = slp_max(p, x, f); break;
            case 11: x = slp_rotl(p, x, y); break;
            case 12: x = slp_rotr(p, x, y); break;
            case 13: x = slp_mul_2exp(p, x, y); break;
            case 14: x = slp_div_2exp(p, x, y); break;
            case 15: x = slp_insert(p, x, n_randint(state, w), slp_extract(p, f, n_randint(state, w))); break;
            case 16: x = slp_sqr(p, x); break;
            case 26: x = _vec_perm(p, x, w, state); break;
            /* (also by one value in all lanes, and of the same) */
            case 23:
            case 24:
            case 25:
            {
                /* of two limbs, with a carry in or not; the high ones may be
                   those of a product, or of a small sum, or any */
                slp_val lo, hi, cy;
                int sub = n_randint(state, 2), j;

                cy = (op == 23) ? slp_broadcast(p, slp_const_carry(p, n_randint(state, 4) == 0), w)
                   : slp_lt(p, u[n_randint(state, n)], f);
                if (n_randint(state, 4) == 0)
                    cy = slp_not(p, cy);
                slp_mulfull(p, &lo, &hi, f, u[n_randint(state, n)]);
                y = u[n_randint(state, n)];
                j = n_randint(state, 5);
                if (j == 1) hi = slp_broadcast(p, s, w);
                if (j == 2) hi = slp_not(p, y);
                if (j == 3) hi = f;
                if (j == 4)
                {
                    /* a carry alone, into limbs that are all ones or 0 in
                       some lanes */
                    uint64_t c[2] = { 0, UINT64_MAX };

                    hi = slp_broadcast(p, slp_const_main(p, c), w);
                    y = slp_sel(p, slp_lt(p, f, u[n_randint(state, n)]), y,
                            slp_broadcast(p, slp_const_main(p, c + n_randint(state, 2)), w));
                }
                if (sub) slp_sbb(p, &lo, &cy, x, lo, cy);
                else if (n_randint(state, 2)) slp_adc(p, &lo, &cy, x, lo, cy);
                else slp_adc(p, &lo, &cy, lo, x, cy);
                if (sub) slp_sbb(p, &hi, &cy, y, hi, cy);
                else if (n_randint(state, 2)) slp_adc(p, &hi, &cy, y, hi, cy);
                else slp_adc(p, &hi, &cy, hi, y, cy);
                x = slp_xor(p, slp_rotl(p, lo, slp_const_z64(p, 7)), hi);
                x = slp_sel(p, cy, x, slp_add(p, x, slp_broadcast(p, slp_const_main(p, &cst), w)));
                break;
            }
            case 20:
            case 21:
            case 22:
                y = n_randint(state, 3) ? f : n_randint(state, 4) ? slp_broadcast(p, s, w) : x;
                if (n_randint(state, 2))
                    FLINT_SWAP(slp_val, x, y);
                if (op == 20)
                    x = slp_mulhi(p, x, y);
                else
                {
                    slp_mulfull(p, &s, &f, x, y);
                    /* (both halves, or one) */
                    x = (op == 21) ? slp_xor(p, slp_rotl(p, s, slp_const_z64(p, 7)), f) : n_randint(state, 2) ? s : f;
                }
                break;
            default:
                y = slp_broadcast(p, s, w);
                y = n_randint(state, 2) ? y : u[n_randint(state, n)];
                f = (op == 17) ? slp_lt(p, x, f) : (op == 18) ? slp_le(p, x, f)
                  : n_randint(state, 2) ? slp_eq(p, x, f) : slp_ne(p, x, f);
                if (n_randint(state, 3) == 0)
                    f = slp_not(p, f);
                if (n_randint(state, 4) == 0)
                    x = slp_broadcast(p, slp_sel(p, slp_any(p, f), slp_extract(p, x, 0), s), w);
                else
                    x = slp_sel(p, f, x, y);
        }
        u[at] = x;
    }
    slp_fit_length(p, 100, 100, 200);
    for (k = 0; k < n; k++)
        v[k] = u[(k + 1) % n];
    slp_loop_end(p, l, v, v);
    for (k = 0; k < n; k++)
        slp_store(p, a, i, (int32_t) (w * k), v[k]);

    _vec_check(c, p, args, size, 2, "limbs");
    for (k = 0; k < c->mir.nr_vreg; k++)
        nr += (c->mir.vreg[k].spill != SLP_NONE && (c->mir.vreg[k].flags & SLP_VREG_WIDE));

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
    return nr;
}

/* Random ring ops mod n of more than 32 bits, on vectors of w: with n on both sides
 * of 2^62 and of 2^63, where the sum of two values no longer fits a limb, and as great
 * as it may be, and values at both ends of what they may be. */
static void
_vec_nmod(slp_compiler_t c, int w, flint_rand_t state)
{
    static const ulong mod[14] = { (UWORD(1) << 32) + 15, (UWORD(1) << 50) - 27, (UWORD(1) << 62) - 57,
        (UWORD(1) << 62) + 135, UWORD(3) << 61, UWORD(7946033052280402337),
        (UWORD(1) << 63) - 1, (UWORD(1) << 62) + (UWORD(1) << 59) + 1, (UWORD(1) << 63) - 25, UWORD(1) << 63, (UWORD(1) << 63) + 1,
        (UWORD(1) << 63) + 29, UWORD_MAX - 58, UWORD_MAX };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, v[8], x, y;
    ulong n = n_randint(state, 4) ? mod[n_randint(state, 14)]
            : (n_randlimb(state) >> n_randint(state, 32)) | (UWORD(1) << (32 + n_randint(state, 32)));
    ulong xs[8 * 16], cst;
    void * args[1] = { xs };
    size_t size[1] = { sizeof(xs) };
    slong k, j, nr_op = 1 + n_randint(state, 12), nr_mul = 0;

    for (k = 0; k < 8 * 16; k++)
    {
        ulong e[6] = { 0, 1, n - 1, n - 2, n / 2, n / 2 + 1 };

        xs[k] = n_randint(state, 2) ? n_randlimb(state) % n : e[n_randint(state, 6)];
    }
    gr_ctx_init_nmod(ctx, n);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 8 * 16));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 80, 80, 80);
    for (k = 0; k < 8; k++)
        v[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    for (k = 0; k < nr_op; k++)
    {
        j = n_randint(state, 8);
        x = v[j];
        y = v[n_randint(state, 8)];
        cst = n_randlimb(state) % n;
        switch (n_randint(state, 8))
        {
            case 0: case 1: x = slp_add(p, x, y); break;
            case 2: case 3: x = slp_sub(p, x, y); break;
            case 4: x = slp_neg(p, x); break;
            case 5: x = slp_add(p, slp_broadcast(p, slp_const_main(p, &cst), w), y); break;
            case 6: x = slp_mul(p, x, y); nr_mul++; break;
            default: x = slp_fma(p, x, y, v[n_randint(state, 8)]); nr_mul++;
        }
        v[j] = x;
    }
    for (k = 0; k < 8; k++)
        slp_store(p, a, i, (int32_t) (w * k), v[k]);

    _vec_check(c, p, args, size, 1, "mod n");
    /* (by products of 52 bits, where the target has them and n is such: surely a
       product alone, as sums of several may be faster otherwise) */
    if (_vec_count(c, X86M_VPMADD52HUQ) != 0 && (_vec_target.arch != SLP_ARCH_X86_64
                || !(_vec_target.features & SLP_X86_AVX512IFMA) || !_slp_lower_has_ifma(n)))
        flint_throw(FLINT_ERROR, "vectors: mod n: products of 52 bits, n = %wu\n", n);
    if (_vec_count(c, X86M_VPMADD52HUQ) == 0 && nr_mul == nr_op && nr_op == 1 && w == _vec_lanes(0) && _slp_lower_has_ifma(n)
            && _vec_target.arch == SLP_ARCH_X86_64 && (_vec_target.features & SLP_X86_AVX512IFMA)
            && _vec_count(c, X86M_VPMULUDQ) != 0)
        flint_throw(FLINT_ERROR, "vectors: mod n: no products of 52 bits, n = %wu\n", n);
    /* over doubles only if they do for n, and then surely a product alone without the
       other, by one AND for its correction and no blend (as all are sums of a value and
       another or 0) */
    {
        int dbl = (_slp_ctx_float(c->work.ctx) != 0), arm = (_vec_target.arch == SLP_ARCH_ARM64);

        if (dbl && !_slp_lower_has_doubles(n))
            flint_throw(FLINT_ERROR, "vectors: mod n: over doubles, n = %wu\n", n);
        if (!dbl && nr_op == 1 && nr_mul == 1 && w == _vec_lanes(0) && _slp_lower_has_doubles(n)
                && _vec_count(c, X86M_VPMADD52HUQ) == 0)
            flint_throw(FLINT_ERROR, "vectors: mod n: not over doubles, n = %wu\n", n);
        if (dbl && w == _vec_lanes(0) && (arm ? _vec_count(c, A64M_VBSL) != 0 || _vec_count(c, A64M_VAND) == 0
                    : _vec_count(c, X86M_VBLENDV) + _vec_count(c, X86M_VBSL) != 0 || _vec_count(c, X86M_VANDPD) == 0))
        {
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "vectors: mod n: blends of doubles, n = %wu\n", n);
        }
    }
    /* (all on vectors, if there are as many lanes) */
    if ((nr_mul == 0 || _slp_backend(_vec_target.arch)->lanes(&_vec_target, 0, 64, SLP_OP_MULFULL) > 1) && w == _vec_lanes(0) && _vec_has_64())
        for (k = 0; k < c->work.nr_vals; k++)
            if (c->work.vals[k].type == SLP_MAIN && c->work.vals[k].lanes == 1 && c->work.vals[k].kind != SLP_VAL_CONST)
            {
                slp_print(&c->work);
                flint_throw(FLINT_ERROR, "vectors: mod n: a scalar, n = %wu\n", n);
            }
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Which programs mod n are lowered to products of 52 bits alone: products of whole
 * registers (w lanes) in a loop, but not with lanes put in or taken out there, on others,
 * or outside loops. */
static void
_vec_nmod_ifma_best(slp_compiler_t c)
{
    enum { PLAIN, SUM, GATHER, SCATTER, HALF, TWICE, OUTSIDE, NR };
    static const int want[NR] = { 1, 1, 0, 0, 0, 1, 0 };
    int k, w;

    (void) c;
    for (w = 4; w <= 8; w += 4)
        for (k = 0; k < NR; k++)
        {
            int m = (k == HALF) ? w / 2 : (k == TWICE) ? 2 * w : w, got;
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_loop l;
            slp_val i, x, y, s;

            gr_ctx_init_nmod(ctx, UWORD(562949953421381));
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            slp_arr_len(p, a, slp_const_z64(p, 64));
            slp_fit_length(p, 40, 40, 20);
            i = slp_const_z64(p, 0);
            y = slp_load_lanes(p, a, i, 0, m);
            s = y;
            if (k == OUTSIDE)
                s = slp_mul(p, y, y);
            l = slp_loop_begin(p, slp_const_z64(p, 10), 10, 1, 1, &s);
            x = slp_load_lanes(p, a, i, 16, m);
            if (k == GATHER)
                x = slp_insert(p, x, 1, slp_load(p, a, i, 40));
            s = slp_fma(p, x, y, slp_loop_carried(l, 0));
            if (k == SCATTER)
                slp_store(p, a, i, 41, slp_extract(p, s, 1));
            slp_loop_end(p, l, &s, &s);
            if (k == SUM)
                slp_store(p, a, i, 42, slp_extract(p, s, 1));
            slp_store(p, a, i, 0, s);
            got = _slp_ifma_best(p, w);
            if (got != want[k])
            {
                slp_print(p);
                flint_throw(FLINT_ERROR, "vectors: products of 52 bits alone: program %d, w = %d: %d\n", k, w, got);
            }
            slp_clear(p);
            gr_ctx_clear(ctx);
        }
}

/* Vectors put together from scalars by INSERTs into a BROADCAST, or a vector that is
 * loaded: at once on x86-64, if that sets all lanes or half of them, by INSERTs that
 * nothing comes between; limbs loaded only for that never being in general
 * registers.  Kinds of ring: doubles, floats, limbs of 64 bits and of 32. */
static void
_vec_gathers(slp_compiler_t c, int ring, flint_rand_t state)
{
    int single = ring % 2, w = _vec_lanes(single), x86 = (_vec_target.arch == SLP_ARCH_X86_64);
    int nr = (int) n_randint(state, w + 1), into = (int) n_randint(state, 2), plain = (int) n_randint(state, 2);
    int split = (nr > 1 && n_randint(state, 4) == 0) ? 1 + (int) n_randint(state, nr - 1) : 0;
    int k, order[16], nr128 = _vec_lanes(0) / 2;
    double z[96];
    void * args[1] = { z };
    size_t size[1] = { sizeof(z) };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, r, x;
    slp_loop l;

    if (ring < 2)
        _vec_ring(ctx, single);
    else
        gr_ctx_init_uint(ctx, single ? 32 : 64);
    _vec_rand(z, single ? 192 : 96, single, state);

    slp_init(p, ctx);
    slp_fit_length(p, 100, 100, 20);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 96));
    i = slp_const_z64(p, 0);
    for (k = 0; k < w; k++)
        order[k] = k;
    for (k = w - 1; k > 0; k--)
    {
        int j = (int) n_randint(state, k + 1);

        FLINT_SWAP(int, order[k], order[j]);
    }
    r = into ? slp_load_lanes(p, a, i, 0, w) : slp_broadcast(p, slp_load(p, a, i, 95), w);
    /* (which something else may read too) */
    if (!plain && n_randint(state, 2))
        slp_store(p, a, i, 76, r);
    for (k = 0; k < nr; k++)
    {
        /* (the others are set in a loop, that ends at once) */
        if (split != 0 && k == split)
        {
            l = slp_loop_begin(p, slp_const_z64(p, 1), 1, 1, 1, &r);
            r = slp_loop_carried(l, 0);
        }
        x = slp_load(p, a, i, 20 + 3 * k);
        if (!plain && n_randint(state, 3) == 0)
            x = slp_add(p, x, x);
        else if (!plain && n_randint(state, 4) == 0 && split == 0)
            slp_store(p, a, i, 70 + k, x);
        r = slp_insert(p, r, order[k], x);
        /* (what is there so far, for something else) */
        if (!plain && k + 1 < nr && split == 0 && n_randint(state, 6) == 0)
            slp_store(p, a, i, w, r);
    }
    if (split != 0)
        slp_loop_end(p, l, &r, &r);
    slp_store(p, a, i, 0, r);
    _vec_check(c, p, args, size, 1, "gathers");

    if (x86 && plain && split == 0 && nr != 0)
    {
        int whole = (nr == w || (!into && 2 * nr >= w));

        if (_vec_count(c, X86M_VINSERT) != (whole ? nr128 - 1 : 0)
                || _vec_count(c, X86M_VUNPCKS) + _vec_count(c, X86M_VUNPCKD) != (whole ? w - nr128 : 0)
                || _vec_count(c, X86M_VBCASTK) + _vec_count(c, X86M_VBLEND) != (whole ? 0 : nr)
                || _vec_count(c, X86M_VMOVQ_XR) != 0 || _vec_count(c, X86M_LOAD) != 0)
        {
            slp_print(p);
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "vectors: gathers: %d of %d lanes, ring %d: not as expected\n", nr, w, ring);
        }
    }
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* All lanes but the last set, and then that, where the vector before it is stored too, or
 * in a loop: the first are put together at once, before the loop, and the last is put in
 * by itself. */
static void
_vec_gathers_apart(slp_compiler_t c, int ring, int loop, flint_rand_t state)
{
    int single = ring % 2, w = _vec_lanes(single), k;
    double z[96];
    void * args[1] = { z };
    size_t size[1] = { sizeof(z) };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, r;
    slp_loop l;

    if (ring < 2)
        _vec_ring(ctx, single);
    else
        gr_ctx_init_uint(ctx, single ? 32 : 64);
    _vec_rand(z, single ? 192 : 96, single, state);

    slp_init(p, ctx);
    slp_fit_length(p, 60, 60, 20);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 96));
    i = slp_const_z64(p, 0);
    r = slp_broadcast(p, slp_load(p, a, i, 60), w);
    for (k = 1; k < w - 1; k++)
        r = slp_insert(p, r, k, slp_load(p, a, i, 60 + 2 * k));
    if (loop)
    {
        l = slp_loop_begin(p, slp_const_z64(p, 3), 3, 1, 0, NULL);
        i = l.index;
    }
    else
        slp_store(p, a, i, 16, r);
    r = slp_insert(p, r, w - 1, slp_load(p, a, i, 92));
    slp_store(p, a, i, 0, r);
    if (loop)
        slp_loop_end(p, l, NULL, NULL);
    _vec_check(c, p, args, size, 1, "gathers apart");

    if (_vec_target.arch == SLP_ARCH_X86_64 && (_vec_count(c, X86M_VINSERT) != _vec_lanes(0) / 2 - 1
                || _vec_count(c, X86M_VBCASTK) + _vec_count(c, X86M_VBLEND) != 1))
    {
        slp_print(p);
        _slp_mir_print(&c->mir);
        flint_throw(FLINT_ERROR, "vectors: gathers apart: ring %d, loop %d: not as expected\n", ring, loop);
    }
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* A product and many sums mod n stay on limbs with AVX-512, whose sums take fewer
 * instructions than those of doubles. */
static void
_vec_nmod_sums(slp_compiler_t c)
{
    int w = _vec_lanes(0), k;
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, x, y;
    ulong xs[4 * 8];
    void * args[1] = { xs };
    size_t size[1] = { sizeof(xs) };

    if (_vec_target.arch != SLP_ARCH_X86_64 || (_vec_target.features & SLP_X86_EVEX) != SLP_X86_EVEX)
        return;
    for (k = 0; k < 4 * 8; k++)
        xs[k] = (UWORD(1) << 49) + k;
    gr_ctx_init_nmod(ctx, (UWORD(1) << 50) - 27);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 4 * 8));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 80, 80, 0);
    x = slp_load_lanes(p, a, i, 0, w);
    y = slp_load_lanes(p, a, i, w, w);
    x = slp_mul(p, x, y);
    for (k = 0; k < 30; k++)
    {
        slp_val t = slp_add(p, x, y);

        y = x;
        x = t;
    }
    slp_store(p, a, i, 0, x);
    _vec_check(c, p, args, size, 1, "sums mod n");
    if (_slp_ctx_float(c->work.ctx) != 0)
        flint_throw(FLINT_ERROR, "vectors: sums mod n over doubles\n");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Integers below 2^52 in memory, made doubles and back, on w lanes: 0, the ends, and
 * others, also by loads and stores of some lanes; or n scalars of them, if w = 1. */
static void
_vec_words(slp_compiler_t c, int w, flint_rand_t state)
{
    static const uint64_t e[6] = { 0, 1, 2, (UINT64_C(1) << 51) + 1, (UINT64_C(1) << 52) - 2, (UINT64_C(1) << 52) - 1 };
    int arm = (_vec_target.arch == SLP_ARCH_ARM64), k, some = n_randint(state, 2);
    int evex = !arm && (_vec_target.features & SLP_X86_EVEX) == SLP_X86_EVEX;
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, q, x[4], top;
    uint64_t xs[4 * 16];
    double t = 4503599627370495.0;
    int64_t qs = (int64_t) n_randlimb(state);
    void * args[2] = { xs, &qs };
    size_t size[1] = { sizeof(xs) };

    for (k = 0; k < 4 * 16; k++)
        xs[k] = n_randint(state, 2) ? e[n_randint(state, 6)] : n_randlimb(state) >> (12 + n_randint(state, 52));

    _vec_ring(ctx, 0);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    q = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 4 * 16));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 60, 60, 60);
    top = slp_const_main(p, &t);
    if (w > 1)
        top = slp_broadcast(p, top, w);
    for (k = 0; k < 4; k++)
        x[k] = _slp_from_word(p, (some && w > 1 && k == 1) ? slp_load_if(p, a, i, w, slp_bits(p, q, w), w)
                : slp_load_lanes(p, a, i, (int32_t) (w * k), w));
    /* (2^52 - 1 - x, and the least and the greatest of two) */
    for (k = 0; k < 4; k++)
    {
        slp_val y = (k == 0) ? slp_sub(p, top, x[0]) : (k == 1) ? slp_min(p, x[1], x[2]) : (k == 2)
            ? slp_max(p, x[2], x[3]) : x[3];

        y = _slp_to_word(p, y);
        if (some && w > 1 && k == 2)
            slp_store_if(p, a, i, (int32_t) (w * k), slp_bits(p, q, w), y);
        else
            slp_store(p, a, i, (int32_t) (w * k), y);
    }
    _vec_check(c, p, args, size, 1, "integers as doubles");

    /* (each one instruction, but without AVX-512) */
    if (w == 1 || w == _vec_lanes(0))
    {
        slong from = _vec_count(c, arm ? (w == 1 ? A64M_UCVTF : A64M_VUCVTF) : X86M_VCVTUQQ2PD);
        slong to = _vec_count(c, arm ? (w == 1 ? A64M_FCVTZU : A64M_VFCVTZU) : X86M_VCVTTPD2UQQ);

        if ((arm || evex) ? (from != 4 || to != 4) : (from + to != 0))
        {
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "vectors: integers as doubles: %wd and %wd\n", from, to);
        }
    }
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* a, of 16 elements for each of w lanes, and 4 more -> these: sums of products of
 * vectors, of a few terms or many, added and subtracted, with squares, products by
 * constants, elements alone, and sums of sums among them. */
static void
_vec_columns_program(slp_t p, gr_ctx_t ctx, ulong n, int w, flint_rand_t state)
{
    slp_arr a;
    slp_val i, v[12], x, y;
    ulong cst;
    slong k, j, t, nr;

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 16 * w));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 40, 40);
    for (k = 0; k < 12; k++)
        v[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    for (j = 0; j < 4; j++)
    {
        x = SLP_NONE;
        /* (sometimes with what a loop leaves, that adds one or two products to it each
           time, and that is not reduced after it) */
        if (n_randint(state, 3) == 0)
        {
            slp_loop l;

            slp_fit_length(p, 20, 20, 20);
            y = v[n_randint(state, 12)];
            l = slp_loop_begin(p, slp_const_z64(p, 1 + n_randint(state, 6)), 1, 1, 1, &y);
            x = slp_loop_carried(l, 0);
            y = slp_load_lanes(p, a, l.index, (int32_t) (w * n_randint(state, 5)), w);
            if (n_randint(state, 2))
                x = slp_add(p, x, slp_fma(p, y, v[n_randint(state, 12)], slp_mul(p, y, y)));
            else
                x = slp_fma(p, y, v[n_randint(state, 12)], x);
            slp_loop_end(p, l, &x, &y);
            x = y;
        }
        nr = 1 + n_randint(state, n_randint(state, 4) ? 8 : 60);
        slp_fit_length(p, 6 * nr + 8, 6 * nr + 8, 6 * nr + 8);
        for (t = 0; t < nr; t++)
        {
            slp_val b = v[n_randint(state, 12)], c = v[n_randint(state, 12)];
            int sub = (n_randint(state, 4) == 0);

            cst = n_randint(state, 2) ? n - 1 : n_randlimb(state) % n;
            switch (n_randint(state, 8))
            {
                case 0: y = slp_sqr(p, b); break;
                case 1: y = slp_mul(p, b, slp_broadcast(p, slp_const_main(p, &cst), w)); break;
                case 2: y = b; break;
                case 3: y = slp_fma(p, b, c, slp_mul(p, c, v[n_randint(state, 12)])); break;
                case 4: y = slp_sub(p, slp_mul(p, b, c), slp_mul(p, b, v[n_randint(state, 12)])); break;
                default:
                    if (x != SLP_NONE && !sub)
                    {
                        x = slp_fma(p, b, c, x);
                        continue;
                    }
                    y = slp_mul(p, b, c);
            }
            x = (x == SLP_NONE) ? y : sub ? slp_sub(p, x, y) : n_randint(state, 2) ? slp_add(p, x, y) : slp_add(p, y, x);
        }
        slp_store(p, a, i, (int32_t) (w * (12 + j)), x);
    }
}

/* A modulus of 33 to 64 bits, mostly up to 62, and near a power of 2. */
static ulong
_vec_columns_modulus(flint_rand_t state)
{
    ulong b = n_randint(state, 8) ? 33 + n_randint(state, 30) : 64, n;

    n = (b == 64) ? UWORD_MAX : (UWORD(1) << b) - 1;
    return n_randint(state, 2) ? n - n_randint(state, 100) : n - (n_randlimb(state) & (n >> 1));
}

static void
_vec_columns(slp_compiler_t c, int w, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    ulong n = _vec_columns_modulus(state), xs[16 * 16];
    void * args[1] = { xs };
    size_t size[1] = { sizeof(xs) };
    slong k;
    int high = (int) n_randint(state, 2);

    for (k = 0; k < 16 * 16; k++)
        xs[k] = (high || n_randint(state, 3) == 0) ? n - 1 - n_randint(state, 3) : n_randlimb(state) % n;
    gr_ctx_init_nmod(ctx, n);
    _vec_columns_program(p, ctx, n, w, state);
    _vec_check(c, p, args, size, 1, "sums of products mod n");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* x < 2^63 on vectors of w limbs of 64 bits, for selects alone, which may go by the
 * top bits, and for others too, that need all of a mask. */
static void
_vec_top_bits(slp_compiler_t c, int w, flint_rand_t state)
{
    slp_t p;
    slp_arr a;
    slp_val i, x, y, z, m, e, top;
    ulong xs[6 * 16], t = UWORD(1) << 63;
    void * args[1] = { xs };
    size_t size[1] = { sizeof(xs) };
    slong k;
    int other = (int) n_randint(state, 4);

    for (k = 0; k < 6 * 16; k++)
        xs[k] = n_randint(state, 2) ? n_randlimb(state) : t - n_randint(state, 2);
    /* (or less than another constant, where they do not say) */
    if (n_randint(state, 4) == 0)
        t = n_randlimb(state);
    slp_init(p, c->limb);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, 6 * 16));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 40, 40);
    x = slp_load_lanes(p, a, i, 0, w);
    y = slp_load_lanes(p, a, i, w, w);
    z = slp_load_lanes(p, a, i, 2 * w, w);
    top = slp_broadcast(p, slp_const_main(p, &t), w);
    m = slp_lt(p, x, top);
    slp_store(p, a, i, 3 * w, slp_sel(p, m, y, z));
    if (other == 1)
        slp_store(p, a, i, 4 * w, slp_sel(p, slp_xor(p, m, slp_lt(p, y, z)), x, z));
    else if (other == 2)
        slp_store_if(p, a, i, 4 * w, m, y);
    else if (other == 3)
    {
        slp_adc(p, &e, &z, y, z, m);
        slp_store(p, a, i, 4 * w, e);
    }
    slp_store(p, a, i, 5 * w, slp_sel(p, m, slp_add(p, x, y), x));
    _vec_check(c, p, args, size, 1, "top bits");
    slp_clear(p);
}

/* Z/nZ on limbs of 64 bits, as one array has elements of these, with others whose
 * elements in memory are of bits: these are loaded and stored one by one, also under
 * a condition, for all lanes or each. */
static void
_vec_wide_narrow(slp_compiler_t c, int bits, int w, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b, d;
    slp_val i, x, y, z, m, e;
    unsigned char xs[2][64 * 4];
    ulong ds[64], n = (UWORD(1) << bits) - n_randint(state, 6);
    int64_t cs = n_randint(state, 2);
    void * args[4] = { xs[0], xs[1], ds, &cs };
    size_t size[3] = { sizeof(xs[0]), sizeof(xs[1]), sizeof(ds) };
    slong k;

    /* (often the same, for the conditions) */
    for (k = 0; k < 64; k++)
    {
        ds[k] = n_randint(state, 2) ? n_randlimb(state) % n : n - 1;
        _slp_word_set(xs[0] + bits / 8 * k, n_randint(state, 2) ? n_randlimb(state) % n : n - 1, bits / 8);
        _slp_word_set(xs[1] + bits / 8 * k, n_randlimb(state) % n, bits / 8);
    }
    gr_ctx_init_nmod(ctx, n);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    b = slp_inplace(p, SLP_MAIN);
    d = slp_inplace(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    if (slp_arr_word(p, a, bits) != SLP_SUCCESS || slp_arr_word(p, b, bits) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "vectors: narrow elements of wide limbs: %d bits\n", bits);
    slp_arr_len(p, a, slp_const_z64(p, 64));
    slp_arr_len(p, b, slp_const_z64(p, 64));
    slp_arr_len(p, d, slp_const_z64(p, 64));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 40, 80);
    m = slp_eq(p, m, i);
    x = slp_load_lanes(p, a, i, 1, w);
    z = slp_load_lanes(p, d, i, 0, w);
    e = slp_eq(p, x, z);
    y = slp_load_if(p, a, i, w + 1, m, w);
    y = slp_add(p, slp_sub(p, x, y), z);
    slp_store(p, b, i, 0, y);
    slp_store_if(p, b, i, w, e, x);
    x = slp_load_if(p, a, i, 2 * w, e, w);
    slp_store_if(p, b, i, 2 * w, m, x);
    slp_store(p, d, i, w, slp_add(p, x, y));
    _vec_check(c, p, args, size, 3, "narrow elements of wide limbs");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Products of vectors of limbs of bits in an arm that is run or not, and after it of
 * the same factors: these need what the arm may have made for its own. */
static void
_vec_arm_products(slp_compiler_t c, int bits, int run, int other, flint_rand_t state)
{
    int w = _vec_lanes(bits == 32), size = bits / 8;
    unsigned char xs[4 * 64];
    int64_t cs = run;
    void * args[2] = { xs, &cs };
    size_t len[1] = { sizeof(xs) };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, x, y, lo, hi, cond;
    slp_cond q;
    slong k;

    for (k = 0; k < (slong) sizeof(xs) / size; k++)
        _slp_word_set(xs + size * k, n_randint(state, 3) ? n_randlimb(state) : UWORD_MAX, size);
    gr_ctx_init_uint(ctx, bits);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    cond = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, sizeof(xs) / size));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 40, 40);
    x = slp_load_lanes(p, a, i, 0, w);
    y = slp_load_lanes(p, a, i, w, w);
    q = slp_if(p, slp_ne(p, cond, i), 0);
    slp_mulfull(p, &lo, &hi, x, y);
    slp_store(p, a, i, 2 * w, slp_xor(p, lo, hi));
    if (other)
    {
        slp_else(p, q, NULL);
        slp_mulfull(p, &lo, &hi, y, y);
        slp_store(p, a, i, 2 * w, slp_add(p, lo, hi));
    }
    slp_fi(p, q, NULL, NULL);
    slp_mulfull(p, &lo, &hi, y, x);
    slp_store(p, a, i, 0, slp_add(p, lo, slp_mullo(p, x, y)));
    slp_store(p, a, i, w, slp_sub(p, hi, slp_mulhi(p, x, x)));
    _vec_check(c, p, args, len, 1, "products in arms");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Vectors of w limbs of 32 bits from and to arrays with elements of 8 or 16, as
 * scalars beside them, in a loop: at pointers that step by one element or by w,
 * at the same place each time, and at an index that is no pointer; n values
 * live at once, some of an input, which may be read again.  Some are loaded and
 * stored where a condition holds, by lanes or for all, and so are the last entries,
 * and the first, by vectors that go past the ends. */
static void
_vec_narrow(slp_compiler_t c, int bits, int w, slong n, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a[2];
    slp_val m, q, i, ix[4], s, mask, v[48], x, f, len;
    slp_loop l;
    uint32_t cst = (UINT32_C(1) << bits) - 1;
    unsigned char xs[2][1024], g[4];
    int64_t ms = n_randint(state, 9), qs = (int64_t) n_randlimb(state);
    void * args[5] = { xs[0], xs[1], g, &ms, &qs };
    size_t size[2] = { 512 * (size_t) (bits / 8), 512 * (size_t) (bits / 8) };
    slong k, off = 512 - 8 * 16 - 16;
    int lanes, r;

    for (k = 0; k < 1024; k++)
    {
        xs[0][k] = n_randint(state, 4) ? (unsigned char) n_randlimb(state) : 0xff;
        xs[1][k] = n_randint(state, 4) ? (unsigned char) n_randlimb(state) : 0xff;
    }
    for (k = 0; k < 4; k++)
        g[k] = (unsigned char) n_randlimb(state);

    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a[0] = slp_input(p, SLP_MAIN);
    a[1] = slp_inplace(p, SLP_MAIN);
    s = slp_scalar(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    q = slp_scalar(p, SLP_Z64);
    for (k = 0; k < 3; k++)
        p->args[k].word = (uint8_t) bits;
    len = slp_const_z64(p, 512);
    slp_arr_len(p, a[0], len);
    slp_arr_len(p, a[1], len);
    mask = slp_const_main(p, &cst);
    ix[2] = slp_const_z64(p, n_randint(state, 8));
    ix[1] = slp_const_z64(p, w);
    ix[3] = slp_const_z64(p, 5);
    slp_fit_length(p, 30 * n + 40, 30 * n + 40, 20 * n + 40);

    l = slp_loop_begin(p, m, 0, 1, 0, NULL);
    ix[0] = slp_loop_index(l);
    ix[1] = slp_mul(p, ix[0], ix[1]);
    ix[3] = slp_and(p, ix[0], ix[3]);
    f = slp_bits(p, q, w);
    for (k = 0; k < n; k++)
    {
        slp_arr b = a[n_randint(state, 2)];
        int32_t at = (int32_t) n_randint(state, (k % 2) ? 40 : off);

        lanes = n_randint(state, 4) ? w : 1;
        i = ix[n_randint(state, 4)];
        if (k > 0 && n_randint(state, 4) == 0)
            f = n_randint(state, 3) ? slp_lt(p, v[n_randint(state, k)], v[k - 1])
              : slp_lt(p, slp_extract(p, v[k - 1], 0), slp_extract(p, v[n_randint(state, k)], w - 1));
        if (lanes == w && n_randint(state, 3) == 0)
            v[k] = slp_load_if(p, b, i, at, f, w);
        else
            v[k] = slp_load_lanes(p, b, i, at, lanes);
        if (lanes == 1)
            v[k] = slp_broadcast(p, v[k], w);
        /* (stores near, which loads may not pass) */
        if (n_randint(state, 3) == 0)
        {
            x = v[n_randint(state, k + 1)];
            if (n_randint(state, 2))
                x = slp_extract(p, x, n_randint(state, w));
            i = ix[n_randint(state, 4)];
            if (p->vals[x].lanes == w && n_randint(state, 2))
                slp_store_if(p, a[1], i, (int32_t) n_randint(state, 40), f, x);
            else
                slp_store(p, a[1], i, (int32_t) n_randint(state, 40), x);
        }
    }
    x = slp_broadcast(p, s, w);
    for (k = 0; k < n; k++)
    {
        x = slp_fma(p, x, slp_broadcast(p, slp_const_main(p, &cst), w), v[k]);
        i = ix[n_randint(state, 4)];
        slp_store(p, a[1], i, (int32_t) n_randint(state, off), slp_and(p, x, slp_broadcast(p, mask, w)));
    }
    slp_loop_end(p, l, NULL, NULL);

    r = n_randint(state, w);
    x = slp_const_z64(p, ((int64_t) 1 << r) - 1);
    i = slp_const_z64(p, (int64_t) ((UWORD(1) << w) - (UWORD(1) << r)));
    slp_fit_length(p, 10, 10, 10);
    f = slp_bits(p, slp_and(p, q, x), w);
    slp_store_if(p, a[1], len, -r, f, slp_load_if(p, a[0], len, -r, f, w));
    f = slp_bits(p, slp_and(p, q, i), w);
    slp_store_if(p, a[1], ix[2], -r, f, slp_load_if(p, a[0], ix[2], -r, f, w));

    _vec_check(c, p, args, size, 2, "narrow elements");
    if (_vec_target.arch == SLP_ARCH_ARM64)
    {
        if (w >= 4 && _vec_count(c, A64M_VXTNW) == 0)
            flint_throw(FLINT_ERROR, "vectors: narrow elements: not stored from vectors\n");
        if ((_vec_count(c, A64M_VXTNH) != 0 || _vec_count(c, A64M_VUXTLB) != 0) && bits != 8)
            flint_throw(FLINT_ERROR, "vectors: narrow elements: of the wrong size\n");
    }
    else if (w >= _vec_lanes(1))
    {
        int evex = ((_vec_target.features & SLP_X86_EVEX) == SLP_X86_EVEX);

        if ((_vec_count(c, X86M_VSTORENK) != 0) != evex || (_vec_count(c, X86M_VLOADWK) != 0) != evex)
            flint_throw(FLINT_ERROR, "vectors: narrow elements: not under masks\n");
        if (_vec_count(c, X86M_VSTOREN) + _vec_count(c, X86M_VSTORENX) == 0 ? evex : !evex)
            flint_throw(FLINT_ERROR, "vectors: narrow elements: not stored by vpmovd%c\n", (bits == 8) ? 'b' : 'w');
        if (!evex && (_vec_count(c, X86M_VSTOREL) + _vec_count(c, X86M_VSTORELX) == 0
                    || (_vec_count(c, X86M_VPACKUSWB) != 0) != (bits == 8)))
            flint_throw(FLINT_ERROR, "vectors: narrow elements: not packed\n");
    }

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Products of vectors of limbs loaded from elements of bits bits, squares, and sums
 * of products, stored in 32 bits.  If other, some of the vectors loaded are used
 * otherwise too, or multiplied by what was not loaded. */
static void
_vec_halves(slp_compiler_t c, int bits, int other, flint_rand_t state)
{
    unsigned char xs[2][256];
    uint32_t rs[256];
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a[2], r;
    slp_val i, len, v[12], x, y;
    size_t size[3] = { 256, 256, sizeof(rs) };
    void * args[3] = { xs[0], xs[1], rs };
    slong k, n = 1 + n_randint(state, 12);
    int w = _vec_lanes(1);

    for (k = 0; k < 256; k++)
    {
        xs[0][k] = n_randint(state, 4) ? (unsigned char) n_randlimb(state) : 0xff;
        xs[1][k] = n_randint(state, 4) ? (unsigned char) n_randlimb(state) : 0xff;
        rs[k] = 0;
    }

    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a[0] = slp_input(p, SLP_MAIN);
    a[1] = slp_input(p, SLP_MAIN);
    r = slp_output(p, SLP_MAIN);
    p->args[0].word = p->args[1].word = (uint8_t) bits;
    len = slp_const_z64(p, 128);
    slp_arr_len(p, a[0], len);
    slp_arr_len(p, a[1], len);
    slp_arr_len(p, r, slp_const_z64(p, 256));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 100, 100, 40);
    for (k = 0; k < n; k++)
        v[k] = slp_load_lanes(p, a[n_randint(state, 2)], i, (int32_t) n_randint(state, 128 - w + 1), w);
    x = slp_mul(p, v[0], v[n - 1]);
    for (k = 0; k < 12; k++)
    {
        y = v[n_randint(state, n)];
        switch (n_randint(state, other ? 6 : 4))
        {
            case 0: x = slp_add(p, x, slp_mul(p, y, v[n_randint(state, n)])); break;
            case 1: x = slp_add(p, x, slp_sqr(p, y)); break;
            case 2:
            case 3: x = slp_fma(p, y, v[n_randint(state, n)], x); break;
            case 4: x = slp_xor(p, x, y); break;
            default: x = n_randint(state, 2) ? slp_mul(p, x, y) : slp_fma(p, y, x, v[0]);
        }
        slp_store(p, r, i, (int32_t) (w * k), x);
    }
    _vec_check(c, p, args, size, 3, "products of halves");
    if (_vec_target.arch == SLP_ARCH_ARM64 && !other
            && (_vec_count(c, A64M_VUMULLH) + _vec_count(c, A64M_VUMLALH) == 0 || _vec_count(c, A64M_VUXTLH) != 0
                || _vec_count(c, A64M_VMUL) + _vec_count(c, A64M_VMLA) != 0))
    {
        _slp_mir_print(&c->mir);
        flint_throw(FLINT_ERROR, "vectors: products not of halves\n");
    }

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* The same at offsets around the last that a load or store of four elements
 * reaches on arm64, 4096 times its size. */
static void
_vec_narrow_far(slp_compiler_t c, int bits, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a[2];
    slp_val i, len;
    size_t size[2] = { 16400 * (size_t) (bits / 8), 16400 * (size_t) (bits / 8) };
    void * args[2];
    slong k;
    int w = _vec_lanes(1);

    for (k = 0; k < 2; k++)
        args[k] = flint_calloc(size[k], 1);
    for (k = 0; k < (slong) size[0]; k++)
        ((unsigned char *) args[0])[k] = (unsigned char) n_randlimb(state);

    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a[0] = slp_input(p, SLP_MAIN);
    a[1] = slp_output(p, SLP_MAIN);
    p->args[0].word = p->args[1].word = (uint8_t) bits;
    len = slp_const_z64(p, 16400);
    slp_arr_len(p, a[0], len);
    slp_arr_len(p, a[1], len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 40, 40, 0);
    for (k = 16336; k + w <= 16400; k += w)
        slp_store(p, a[1], i, (int32_t) k, slp_load_lanes(p, a[0], i, (int32_t) k, w));
    _vec_check(c, p, args, size, 2, "narrow elements, far");

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
    flint_free(args[0]);
    flint_free(args[1]);
}

/* The ops under a mask (vmerge) in the code of _vec_conds, and those of them that
 * _slp_cost was found to see. */
static slong _vec_nr_merged, _vec_nr_seen;

/* The SELs that _slp_cost takes to be one with an op, in a program without loops and
 * ifs: how much less it takes on a machine with masks, where SELs take 100 cycles of
 * a unit, and all else next to none. */
static slong
_vec_merged(slp_compiler_t c)
{
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_machine_struct m;
    double x[2];
    slong k;

    memset(cost, 0, sizeof(cost));
    memset(&m, 0, sizeof(m));
    m.issue = 255;
    m.nr_regs = 14;
    m.nr_fregs = 30;
    m.window = 1000000;
    m.cost = (const slp_op_cost_struct (*)[3]) cost;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = 1;
        m.rest[k].units = 0xfffffffe;
        cost[SLP_OP_SEL][k].nr = 1;
        cost[SLP_OP_SEL][k].use = 100;
        cost[SLP_OP_SEL][k].units = 1;
    }
    for (k = 0; k < 2; k++)
    {
        m.masks = (int) k;
        _slp_arena_reset(&c->arena);
        x[k] = _slp_cost(&c->work, &m, &c->arena);
    }
    return (slong) ((x[0] - x[1]) / 100 + 0.5);
}

/* MADD52LO and MADD52HI on vectors of w limbs of 64 bits, sums of them carried by a loop,
 * some under a mask: each one instruction, if the target has it and w is the lanes
 * of its registers, and otherwise by lanes; also on scalars alone (w = 1). */
static void
_vec_madds(slp_compiler_t c, int w, flint_rand_t state)
{
    int ifma = (_vec_target.arch == SLP_ARCH_X86_64 && (_vec_target.features & SLP_X86_EVEX) == SLP_X86_EVEX
            && (_vec_target.features & SLP_X86_AVX512IFMA));
    int whole = ifma && w == _vec_lanes(0), loop = n_randint(state, 2);
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, q, nt, v[4], u[4];
    slp_loop l;
    uint64_t xs[4 * 16];
    int64_t m, qs = (int64_t) n_randlimb(state);
    void * args[3] = { xs, &m, &qs };
    size_t size[1] = { sizeof(xs) };
    slong k, nr[2] = { 0, 0 }, nk[2] = { 0, 0 }, body = 1 + n_randint(state, 8);

    /* (also bits from 52 on, and what carries into them) */
    for (k = 0; k < 4 * 16; k++)
        xs[k] = n_randint(state, 2) ? n_randtest(state) : (UWORD(1) << 52) - 2 + n_randint(state, 4);

    gr_ctx_init_limb(ctx);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    nt = slp_scalar(p, SLP_Z64);
    q = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 4 * 16));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 100, 100, 100);
    for (k = 0; k < 4; k++)
        u[k] = v[k] = slp_load_lanes(p, a, i, (int32_t) (w * k), w);
    if (loop)
    {
        l = slp_loop_begin(p, nt, 0, 1, 4, v);
        for (k = 0; k < 4; k++)
            u[k] = slp_loop_carried(l, k);
    }
    for (k = 0; k < body; k++)
    {
        int hi = n_randint(state, 2), at = n_randint(state, 4), mask = (n_randint(state, 3) == 0);
        slp_val x = u[n_randint(state, 4)], y = u[n_randint(state, 4)], z = u[at];

        x = hi ? _slp_madd52hi(p, x, y, z) : _slp_madd52lo(p, x, y, z);
        /* (all used: a lane or more, as the bits are of q, which is not known) */
        if (mask)
        {
            x = slp_sel(p, slp_bits(p, q, w), x, z);
            nk[hi]++;
        }
        else
            nr[hi]++;
        /* (no two the same) */
        y = slp_const_main(p, xs + k);
        slp_fit_length(p, 100, 100, 100);
        u[at] = slp_add(p, x, (w == 1) ? y : slp_broadcast(p, y, w));
    }
    if (loop)
    {
        for (k = 0; k < 4; k++)
            v[k] = u[(k + 1) % 4];
        slp_loop_end(p, l, v, u);
    }
    for (k = 0; k < 4; k++)
        slp_store(p, a, i, (int32_t) (w * k), u[k]);

    for (m = 0; m < 4; m++)
    {
        slong got[2], merged = 0;

        _vec_check(c, p, args, size, 1, "madd52");
        got[0] = _vec_count(c, X86M_VPMADD52LUQ);
        got[1] = _vec_count(c, X86M_VPMADD52HUQ);
        for (k = 0; k < c->mir.nr_ins && _vec_target.arch == SLP_ARCH_X86_64; k++)
            if (c->mir.ins[k].op == X86M_VMERGE && c->mir.ins[k].aux != X86M_VPADDD)
            {
                got[c->mir.ins[k].aux == X86M_VPMADD52HUQ]++;
                merged++;
            }
        /* (the loop may be unrolled) */
        if (_vec_target.arch == SLP_ARCH_X86_64 && (whole
                    ? got[0] < nr[0] + nk[0] || got[1] < nr[1] + nk[1] || merged < nk[0] + nk[1]
                        || (!loop && (got[0] != nr[0] + nk[0] || got[1] != nr[1] + nk[1] || _vec_merged(c) != merged))
                    : (!ifma || w == 1) && got[0] + got[1] != 0))
        {
            slp_print(p);
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "vectors: madd52: %wd and %wd, want %wd and %wd, %wd of %wd under a mask\n",
                    got[0], got[1], nr[0] + nk[0], nr[1] + nk[1], merged, nk[0] + nk[1]);
        }
    }

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* The entries of the arrays of _vec_conds, and what is there after them, which
 * must stay as it is. */
#define CONDS_LEN 200
#define CONDS_PAST 40

/* Loads and stores of the lanes of vectors that are set in a mask, on doubles
 * (kind 0), floats (1) or limbs of 32 bits (2): made of the bits of a word, or
 * by compares, or both; in a loop, by a pointer, or its index alone (it may then
 * be unrolled), or not, or once; with other uses of the mask or not; and at the
 * ends of the arrays, where the lanes that are not set would be outside. */
static void
_vec_conds(slp_compiler_t c, int kind, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, b;
    slp_val first, len, zero, q, nt, at, v[40], f[20], e;
    slp_loop l;
    int wl = _vec_lanes(kind != 0), loop = n_randint(state, 4) != 0, s = n_randint(state, 3), other = 0;
    int known = (n_randint(state, 4) == 0), direct = loop && n_randint(state, 4) == 0;
    size_t size[2];
    void * x, * y, * args[5];
    int64_t f0 = 20 + n_randint(state, 4), m, qs = (int64_t) n_randlimb(state);
    slong k, nr = 0, nf = 0, body = 1 + n_randint(state, 12);

    if (direct)
        body = 1 + n_randint(state, 4);
    size[0] = size[1] = (CONDS_LEN + CONDS_PAST) * (kind ? 4 : 8);
    x = flint_malloc(size[0]);
    y = flint_malloc(size[1]);
    if (kind == 2)
    {
        gr_ctx_init_uint(ctx, 32);
        for (k = 0; k < CONDS_LEN + CONDS_PAST; k++)
        {
            ((uint32_t *) x)[k] = (uint32_t) n_randlimb(state);
            ((uint32_t *) y)[k] = (uint32_t) n_randlimb(state);
        }
    }
    else
    {
        _vec_ring(ctx, kind);
        _vec_rand(x, CONDS_LEN + CONDS_PAST, kind, state);
        _vec_rand(y, CONDS_LEN + CONDS_PAST, kind, state);
    }

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    b = slp_inplace(p, SLP_MAIN);
    first = slp_scalar(p, SLP_Z64);
    nt = slp_scalar(p, SLP_Z64);
    q = slp_scalar(p, SLP_Z64);
    len = slp_const_z64(p, CONDS_LEN);
    slp_arr_len(p, a, len);
    slp_arr_len(p, b, len);
    if (known)
        q = slp_const_z64(p, qs);
    zero = slp_const_z64(p, 0);
    slp_const_z64(p, 1);
    slp_fit_length(p, 200, 200, 200);
    v[nr++] = slp_load_lanes(p, a, first, 0, wl);
    v[nr++] = slp_load_lanes(p, b, first, 1, wl);
    f[nf++] = slp_bits(p, q, wl);

    if (loop)
        l = slp_loop_begin(p, nt, 0, 1, 0, NULL);
    at = first;
    if (direct)
        at = slp_loop_index(l);
    else if (loop && s != 0)
    {
        at = slp_loop_index(l);
        if (s == 2)
            at = slp_mul_2exp(p, at, slp_const_z64(p, 1));
        slp_fit_length(p, 200, 200, 200);
        at = slp_add(p, first, at);
    }
    for (k = 0; k < body; k++)
    {
        int32_t off = (int32_t) n_randint(state, 12) - (direct ? 0 : 6);
        slp_arr r = n_randint(state, 2) ? a : b;
        slp_val u = v[n_randint(state, nr)], w = v[n_randint(state, nr)], g = f[n_randint(state, nf)];

        switch (n_randint(state, 9))
        {
            /* (what is one op under a mask) */
            case 7:
            case 8:
                g = slp_bits(p, q, wl);
                e = v[n_randint(state, nr)];
                switch (n_randint(state, 5))
                {
                    case 0: e = slp_add(p, u, e); break;
                    case 1: e = slp_sub(p, u, e); break;
                    case 2: e = slp_mul(p, u, e); break;
                    case 3: e = slp_max(p, u, e); break;
                    default: e = slp_fma(p, u, e, n_randint(state, 2) ? w : v[n_randint(state, nr)]);
                }
                v[nr++] = slp_sel(p, g, e, w);
                /* (or not, if it is read again) */
                if (n_randint(state, 4) == 0)
                    v[nr++] = e;
                break;
            case 0: f[nf++] = slp_lt(p, u, w); break;
            case 1: f[nf++] = slp_not(p, g); other = 1; break;
            case 2: f[nf++] = slp_bits(p, (loop && !direct) ? slp_xor(p, q, slp_loop_index(l)) : q, wl); break;
            /* (by bits as they are, but else by a mask in a vector) */
            case 3: v[nr++] = slp_sel(p, g, u, w); other |= (p->ins[p->vals[g].aux].op != SLP_OP_BITS); break;
            case 4: slp_store_if(p, r, at, off, g, u); break;
            case 5: v[nr++] = slp_load_if(p, r, at, off, g, wl); break;
            default: v[nr++] = slp_add(p, slp_load_if(p, r, at, off, g, wl), u);
        }
    }
    slp_store_if(p, a, at, 0, f[nf - 1], v[nr - 1]);
    if (loop)
        slp_loop_end(p, l, NULL, NULL);

    /* the last r entries, and the first */
    for (k = 0; k < 2; k++)
    {
        int r = n_randint(state, wl);
        slp_val z = slp_const_z64(p, k ? (int64_t) ((UWORD(1) << wl) - (UWORD(1) << r)) : ((int64_t) 1 << r) - 1);

        slp_fit_length(p, 20, 20, 40);
        e = slp_bits(p, slp_and(p, q, z), wl);
        z = slp_load_if(p, a, k ? zero : len, -r, e, wl);
        slp_store_if(p, b, k ? zero : len, -r, e, slp_add(p, z, v[0]));
    }
    if (slp_verify(NULL, p) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "vectors: conditions: not valid\n");

    args[0] = x;
    args[1] = y;
    args[2] = &f0;
    args[3] = &m;
    args[4] = &qs;
    for (m = 0; m < 5; m++)
        _vec_check(c, p, args, size, 2, "conditions");

    /* (by mask registers with AVX-512, and never by moving the bits of a word to
       a vector and back; masks that are known may go away) */
    if (_vec_target.arch == SLP_ARCH_X86_64 && !known)
    {
        slong nk = _vec_count(c, X86M_VSTOREK) + _vec_count(c, X86M_VSTOREXK);

        if ((nk != 0) != ((_vec_target.features & SLP_X86_EVEX) != 0) || (!other && _vec_count(c, X86M_VMASKK) != 0))
        {
            slp_print(p);
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "vectors: conditions: %wd masked stores\n", nk);
        }
        nk = _vec_count(c, X86M_VMERGE);
        _vec_nr_merged += nk;

        for (m = 0; m < c->work.nr_ins && c->work.ins[m].op > SLP_OP_FI; m++) ;
        if (m == c->work.nr_ins && (_vec_target.features & SLP_X86_EVEX) != 0)
        {
            slong seen = _vec_merged(c);

            _vec_nr_seen += seen;
            if (seen != nk)
            {
                slp_print(&c->work);
                _slp_mir_print(&c->mir);
                flint_throw(FLINT_ERROR, "vectors: %wd ops under a mask, %wd by _slp_cost\n", nk, seen);
            }
        }
    }

    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
    flint_free(x);
    flint_free(y);
}

/* Carries of vectors passed around a loop of n iterations: kind 0: (s, c) = x +
 * s + c; 1: the same by SBB; 2: a sum of two limbs, s = (s0, s1) + x, by an ADC
 * of 0 and the carry; 3: a sum of two limbs of products of x and x + s1; with the lanes
 * of c stored after it.  Limbs of bits. */
static void
_vec_carry(slp_compiler_t c, int bits, int kind, int64_t n, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, count, x, zero, one, co, v[3];
    slp_loop l;
    ulong t;
    unsigned char z[80 * 8];
    int w = _vec_lanes(bits == 32), size1 = bits / 8, k;
    void * args[2] = { z, &n };
    size_t size[1] = { 80 * size1 };

    gr_ctx_init_uint(ctx, bits);
    for (k = 0; k < 80; k++)
        _slp_word_set(z + size1 * k, n_randint(state, 3) ? n_randlimb(state) : -n_randint(state, 3), size1);

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    count = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 80));
    i = slp_const_z64(p, 0);
    t = 0;
    zero = slp_const_main(p, &t);
    t = 1;
    one = slp_const_main(p, &t);
    slp_fit_length(p, 30, 30, 10);
    zero = slp_broadcast(p, zero, w);
    one = slp_broadcast(p, one, w);
    x = slp_load_lanes(p, a, i, 0, w);
    v[0] = slp_load_lanes(p, a, i, w, w);
    v[1] = slp_load_lanes(p, a, i, 2 * w, w);
    co = slp_lt(p, v[0], v[1]);
    if (kind < 2)
        v[1] = co;
    l = slp_loop_begin(p, count, 0, 1, 2, v);
    v[0] = slp_loop_carried(l, 0);
    v[1] = slp_loop_carried(l, 1);
    if (kind == 0)
        slp_adc(p, v, v + 1, x, v[0], v[1]);
    else if (kind == 1)
        slp_sbb(p, v, v + 1, x, v[0], v[1]);
    else
    {
        slp_val hi = zero;

        if (kind == 3)
            slp_mulfull(p, &x, &hi, x, slp_add(p, x, v[1]));
        slp_adc(p, v, &co, v[0], x, slp_broadcast(p, slp_const_carry(p, 0), w));
        slp_adc(p, v + 1, &co, v[1], hi, co);
    }
    slp_loop_end(p, l, v, v);
    if (kind < 2)
        v[1] = slp_sel(p, v[1], one, zero);
    slp_store(p, a, i, 0, v[0]);
    slp_store(p, a, i, w, v[1]);
    _vec_check(c, p, args, size, 1, "carries of a loop");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* Every rotation and exchange of the lanes of a register, of floats and of limbs
 * of 32 bits, is one instruction; but the rotations of 8 lanes by an odd number
 * without AVX-512, which are two. */
static void
_vec_perms(slp_compiler_t c, int evex)
{
    static const unsigned ops[] = { A64M_VREV64, A64M_VEXT },
        ops_x86[] = { X86M_VPERMPD, X86M_VPERMILPS, X86M_VPERMILPD, X86M_VALIGND, X86M_VALIGNQ, X86M_VPALIGNR };
    int arm = (_vec_target.arch == SLP_ARCH_ARM64), ring, kind, k, j;

    for (ring = 0; ring < 3; ring++)
    {
        int single = (ring != 0), w = _vec_lanes(single);

        for (kind = 0; kind < 2; kind++)
            for (k = 1; k < w; k = kind ? 2 * k : k + 1)
            {
                gr_ctx_t ctx;
                slp_t p;
                slp_arr a;
                slp_val i, x;
                uint32_t z[32];
                uint8_t ix[16];
                void * args[1] = { z };
                size_t size[1] = { sizeof(z) };
                slong nr = 0;

                if (ring == 2) gr_ctx_init_uint(ctx, 32);
                else _vec_ring(ctx, single);
                for (j = 0; j < 32; j++)
                    z[j] = 0x40000000 + (uint32_t) j;
                for (j = 0; j < w; j++)
                    ix[j] = (uint8_t) (kind ? j ^ k : (j + k) % w);

                slp_init(p, ctx);
                a = slp_inplace(p, SLP_MAIN);
                slp_arr_len(p, a, slp_const_z64(p, single ? 32 : 16));
                i = slp_const_z64(p, 0);
                slp_fit_length(p, 5, 5, 0);
                x = slp_load_lanes(p, a, i, w, w);
                slp_store(p, a, i, 0, slp_perm(p, x, ix, w));
                _vec_check(c, p, args, size, 1, "permutations");
                for (j = 0; j < (arm ? 2 : 6); j++)
                    nr += _vec_count(c, arm ? ops[j] : ops_x86[j]);
                if (nr != 1 + (!arm && !evex && !kind && w == 8 && k % 2 != 0)
                        || _vec_count(c, arm ? A64M_VINS : X86M_VBLEND) != 0)
                {
                    _slp_mir_print(&c->mir);
                    flint_throw(FLINT_ERROR, "vectors: %d lanes %s by %d\n", w, kind ? "exchanged" : "rotated", k);
                }
                slp_clear(p);
                _compile_drop(c, ctx);
                gr_ctx_clear(ctx);
            }
    }
}

/* The sum of the pairs (a0[0], a0[1]) and (b0[0], b0[1]) of limbs in r, with cy
 * lanes of no carry; now and then not quite one. */
static void
_vec_pair_sum(slp_t p, slp_val * r, const slp_val * a0, const slp_val * b0, slp_val cy, flint_rand_t state)
{
    /* (r may be a0) */
    slp_val c, d, e, a1 = a0[1], b1 = b0[1];

    if (n_randint(state, 20) == 0)
        cy = slp_lt(p, a0[0], b1);
    if (n_randint(state, 2)) slp_adc(p, &r[0], &c, a0[0], b0[0], cy);
    else slp_adc(p, &r[0], &c, b0[0], a0[0], cy);
    if (n_randint(state, 20) == 0)
        c = cy;
    /* (the low half used before the high one is made, or its carry twice) */
    e = (n_randint(state, 20) == 0) ? slp_xor(p, r[0], a1) : SLP_NONE;
    if (n_randint(state, 2)) slp_adc(p, &r[1], &d, a1, b1, c);
    else slp_adc(p, &r[1], &d, b1, a1, c);
    if (n_randint(state, 20) == 0)
        r[1] = slp_sel(p, n_randint(state, 2) ? c : d, r[0], r[1]);
    if (e != SLP_NONE)
        r[0] = e;
}

/* Random programs of what x86-64 does on products not joined into limbs (see
 * _pairs of isel_x86.c), and of what is nearly that: sums of pairs of limbs,
 * carried by a loop in a loop, their high halves less a constant where that is
 * smaller, and factors shifted out of them. */
static void
_vec_pairs(slp_compiler_t c, int w, flint_rand_t state)
{
    static const uint32_t edge[6] = { 0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0xffff0000 };
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, m, x[32], pr[16][2], v[8], u[8], cy, zero, t;
    slp_loop l, l1;
    uint32_t xs[24 * 16], cst;
    int64_t ms = n_randint(state, 5);
    void * args[2] = { xs, &ms };
    size_t size[1] = { sizeof(xs) };
    slong k, j, nx, np, n = 1 + n_randint(state, 3), nr_op;
    int nest = n_randint(state, 3) == 0, part;

    for (k = 0; k < 24 * 16; k++)
        xs[k] = n_randint(state, 3) ? (uint32_t) n_randlimb(state) : edge[n_randint(state, 6)];

    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 24 * 16));
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 100, 100, 100);
    cy = slp_broadcast(p, slp_const_carry(p, 0), w);
    cst = 0;
    zero = slp_broadcast(p, slp_const_main(p, &cst), w);
    for (nx = 0; nx < 4; nx++)
        x[nx] = slp_load_lanes(p, a, i, (int32_t) (w * nx), w);
    x[nx++] = zero;
    cst = (uint32_t) n_randlimb(state);
    x[nx++] = slp_broadcast(p, slp_const_main(p, &cst), w);
    slp_mulfull(p, &pr[0][0], &pr[0][1], x[0], x[1]);
    np = 1;

    /* n pairs carried from here: of 0, a limb, a product, or any limbs */
    for (k = 0; k < n; k++)
    {
        j = n_randint(state, 4);
        v[2 * k] = (j == 0) ? zero : (j == 1) ? pr[0][0] : x[n_randint(state, nx)];
        v[2 * k + 1] = (j == 0 || j == 2) ? zero : (j == 1) ? pr[0][1] : x[n_randint(state, nx)];
        if (n_randint(state, 4) == 0)
            FLINT_SWAP(slp_val, v[2 * k], v[2 * k + 1]);
    }
    if (nest)
    {
        l1 = slp_loop_begin(p, slp_const_z64(p, 2), 1, 1, 2 * n, v);
        for (k = 0; k < 2 * n; k++)
            v[k] = slp_loop_carried(l1, k);
    }
    l = slp_loop_begin(p, n_randint(state, 4) ? m : slp_const_z64(p, 3), 0, 1, 2 * n, v);
    for (k = 0; k < n; k++)
    {
        pr[np][0] = slp_loop_carried(l, 2 * k);
        pr[np++][1] = slp_loop_carried(l, 2 * k + 1);
    }

    /* the body, and after the loop */
    for (part = 0; part < 2; part++)
    {
        nr_op = 2 + n_randint(state, 9);
        for (k = 0; k < nr_op; k++)
        {
            slp_val r[2], q[2];

            slp_fit_length(p, 20, 20, 0);
            j = n_randint(state, np);
            r[0] = pr[j][0];
            r[1] = pr[j][1];
            switch (n_randint(state, 7))
            {
                case 0:
                case 1:
                    slp_mulfull(p, &r[0], &r[1], x[n_randint(state, nx)], x[n_randint(state, nx)]);
                    break;
                case 2:
                case 3:
                    j = n_randint(state, np);
                    q[0] = pr[j][0];
                    q[1] = pr[j][1];
                    if (n_randint(state, 3) == 0)
                    {
                        q[0] = x[n_randint(state, nx)];
                        q[1] = n_randint(state, 4) ? zero : x[n_randint(state, nx)];
                    }
                    _vec_pair_sum(p, r, r, q, cy, state);
                    break;
                case 4:
                    cst = n_randint(state, 4) ? (uint32_t) n_randlimb(state) : edge[n_randint(state, 6)];
                    t = slp_broadcast(p, slp_const_main(p, &cst), w);
                    j = n_randint(state, 10);
                    t = (j == 0) ? slp_sub(p, t, r[1]) : slp_sub(p, (j == 1) ? x[n_randint(state, nx)] : r[1], t);
                    r[1] = n_randint(state, 2) ? slp_min(p, r[1], t) : slp_min(p, t, r[1]);
                    break;
                default:
                    j = 1 + n_randint(state, 31);
                    q[0] = slp_mul_2exp(p, r[1], slp_const_z64(p, 32 - j + (n_randint(state, 20) == 0)));
                    q[1] = slp_div_2exp(p, r[0], slp_const_z64(p, j));
                    t = n_randint(state, 2) ? slp_or(p, q[0], q[1]) : slp_or(p, q[1], q[0]);
                    if (n_randint(state, 4) == 0)
                        t = r[n_randint(state, 2)];
                    if (n_randint(state, 2))
                        t = slp_mulhi(p, t, x[n_randint(state, nx)]);
                    if (nx == 32)
                        nx--;
                    x[nx++] = t;
                    continue;
            }
            j = (np < 16) ? np++ : (slong) n_randint(state, 16);
            pr[j][0] = r[0];
            pr[j][1] = r[1];
        }
        if (part == 1)
            break;

        /* (mostly pairs, the last ones made) */
        for (k = 0; k < 2; k++)
        {
            for (j = 0; j < n; j++)
            {
                slong h = n_randint(state, 3) ? np - 1 - (slong) n_randint(state, FLINT_MIN(np, 3)) : (slong) n_randint(state, np);

                v[2 * j] = pr[h][0];
                v[2 * j + 1] = pr[h][1];
                if (n_randint(state, 12) == 0)
                    v[2 * j + n_randint(state, 2)] = x[n_randint(state, nx)];
            }
            if (k == 1 && !nest)
                break;
            slp_loop_end(p, k ? l1 : l, v, u);
            /* (nothing made in the loop is there after it) */
            nx = 6;
            np = 1;
            for (j = 0; j < n; j++, np++)
            {
                pr[np][0] = u[2 * j];
                pr[np][1] = u[2 * j + 1];
            }
        }
    }

    for (k = 0; k < 2 * n; k++)
        slp_store(p, a, i, (int32_t) (w * k), u[k]);
    for ( ; k < 2 * n + 4; k++)
        slp_store(p, a, i, (int32_t) (w * k), x[nx - 1 - (k - 2 * n)]);
    for ( ; k < 2 * n + 8; k++)
        slp_store(p, a, i, (int32_t) (w * k), pr[FLINT_MAX(np - 1 - (k - 2 * n - 4) / 2, 0)][k % 2]);

    _vec_check(c, p, args, size, 1, "pairs");
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

/* The sum of m products a[i] b[i] of vectors in two limbs, the high one kept
 * below cst if fold; and the sum, or a factor of it.  The vectors begin 16 limbs
 * apart, or if near, one: such a loop may be unrolled, but not so that the sums
 * are made as limbs. */
static void
_vec_dot(slp_compiler_t c, int fold, int factor, int near, flint_rand_t state)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_val i, m, x, y, s[2], q[2], cy, zero;
    slp_loop l;
    uint32_t xs[16 * 16], cst = 0;
    int64_t ms = near ? 1 + n_randint(state, 20) : 3;
    void * args[2] = { xs, &ms };
    size_t size[1] = { sizeof(xs) };
    int w = _vec_lanes(1), evex = (_vec_target.features & SLP_X86_EVEX) != 0;
    slong k, join = !factor;

    for (k = 0; k < 16 * 16; k++)
        xs[k] = n_randint(state, 3) ? (uint32_t) n_randlimb(state) : UINT32_MAX;
    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    m = slp_scalar(p, SLP_Z64);
    slp_arr_len(p, a, slp_const_z64(p, 16 * 16));
    slp_fit_length(p, 40, 60, 20);
    i = slp_const_z64(p, 0);
    cy = slp_broadcast(p, slp_const_carry(p, 0), w);
    zero = s[0] = s[1] = slp_broadcast(p, slp_const_main(p, &cst), w);
    cst = 998244353;
    l = slp_loop_begin(p, m, 1, 1, 2, s);
    x = near ? slp_loop_index(l) : slp_mul_2exp(p, slp_loop_index(l), slp_const_z64(p, 4));
    y = slp_load_lanes(p, a, x, 0, w);
    x = slp_load_lanes(p, a, x, near ? w : 64, w);
    slp_mulfull(p, &q[0], &q[1], x, y);
    slp_adc(p, &q[0], &x, slp_loop_carried(l, 0), q[0], cy);
    if (factor) slp_adc(p, &q[1], &x, q[1], slp_loop_carried(l, 1), x);
    else slp_adc(p, &q[1], &x, slp_loop_carried(l, 1), q[1], x);
    if (fold)
        q[1] = slp_min(p, q[1], slp_sub(p, q[1], slp_broadcast(p, slp_const_main(p, &cst), w)));
    slp_loop_end(p, l, q, s);
    if (factor)
    {
        /* (one more limb added, and the bits from 28 on by a constant) */
        slp_adc(p, &q[0], &x, slp_load_lanes(p, a, i, 0, w), s[0], cy);
        slp_adc(p, &q[1], &x, s[1], zero, x);
        x = slp_or(p, slp_mul_2exp(p, q[1], slp_const_z64(p, 4)), slp_div_2exp(p, q[0], slp_const_z64(p, 28)));
        slp_store(p, a, i, 0, slp_mulhi(p, x, slp_broadcast(p, slp_const_main(p, &cst), w)));
    }
    else
    {
        slp_store(p, a, i, 0, s[0]);
        slp_store(p, a, i, w, s[1]);
    }

    _vec_check(c, p, args, size, 1, "dot");
    if (near)
        join = (_vec_target.arch == SLP_ARCH_X86_64 && (_vec_count(c, X86M_VPADDQ) < 2
                    || _vec_count(c, X86M_VPADDD) != 0 || _vec_count(c, X86M_VPSRAD) != 0));
    if (near ? join : _vec_target.arch == SLP_ARCH_X86_64
            && (_vec_count(c, X86M_VPMULUDQ) != 2 + 2 * factor || _vec_count(c, X86M_VPADDQ) != 2 + 2 * factor
                || _vec_count(c, X86M_VPSUBD) != 2 * fold || _vec_count(c, X86M_VPMINUD) != 2 * fold
                || _vec_count(c, X86M_VPADDD) != 0 || _vec_count(c, X86M_VPSRAD) != 0
                || _vec_count(c, X86M_VPSRLQ) != 3 * factor || _vec_count(c, X86M_VPSRLD) != 0
                || _vec_count(c, X86M_VMOVSLDUP) != join || _vec_count(c, X86M_VMOVSHDUP) != 3
                || _vec_count(c, evex ? X86M_VPICK : X86M_VBLEND) != 2))
    {
        _slp_mir_print(&c->mir);
        flint_throw(FLINT_ERROR, "vectors: dot: fold %d, factor %d, near %d\n", fold, factor, near);
    }
    slp_clear(p);
    _compile_drop(c, ctx);
    gr_ctx_clear(ctx);
}

TEST_FUNCTION_START(slp_compile_vectors, state)
{
    slp_compiler_t c;
    slong iter, n;
    int single, tgt;
    double mult;
    slp_target_struct host;

    slp_target_host(&host);

    slp_compiler_init(c);

    /* arm64, and x86-64 with AVX2 alone and with AVX-512, by vectors of 256 bits
       and of 512 */
    for (tgt = 0; tgt < 4; tgt++)
    {
        int arm = (tgt == 0);

        if (host.arch == (arm ? SLP_ARCH_ARM64 : SLP_ARCH_X86_64))
            _vec_target = host;
        else
        {
            _vec_target.arch = arm ? SLP_ARCH_ARM64 : SLP_ARCH_X86_64;
            _vec_target.features = arm ? 0 : _COMPILE_X86_FP | SLP_X86_EVEX | SLP_X86_AVX512IFMA;
            _vec_target.model = SLP_MODEL_GENERIC;
            _vec_target.vector_bits = 0;
        }
        if (tgt == 1)
            _vec_target.features &= ~(SLP_X86_EVEX | SLP_X86_AVX512IFMA);
        /* (only made, on x86-64 hosts without them) */
        _vec_runs = (host.arch == _vec_target.arch);
        if (!arm && ((_vec_target.features & _COMPILE_X86_FP) != _COMPILE_X86_FP
                    || (tgt >= 2 && (_vec_target.features & SLP_X86_EVEX) != SLP_X86_EVEX)))
        {
            _vec_target.features = _COMPILE_X86_FP | ((tgt >= 2) ? SLP_X86_EVEX | SLP_X86_AVX512IFMA : 0);
            _vec_runs = 0;
        }

        if (!arm)
            _vec_target.vector_bits = (tgt == 3) ? 512 : 256;

        /* (less where the code is only made) */
        mult = flint_test_multiplier() * (_vec_runs ? 1 : 0.2);
        _vec_far(c, 5000 + n_randint(state, 1000), state);
        for (single = 0; single < 2; single++)
        {
            /* (words in callee-saved registers, or not, before the slots) */
            for (n = 5; n < 60; n += 6)
                for (iter = 0; iter < 8; iter++)
                    _vec_pressure(c, single, n, 12 + iter, state);
            for (n = 1; n <= 41; n += 8)
                for (iter = 0; iter < 10; iter++)
                    _vec_stack(c, single, n, iter, state);
            for (iter = 0; iter < 200 * mult; iter++)
                _vec_overlap(c, single, 1 + n_randint(state, 40), state);
            for (iter = 0; iter < 100 * mult; iter++)
                _vec_copies(c, single, 1 + n_randint(state, (iter % 2) ? 58 : 8), state);
            for (iter = 0; iter < 500 * mult; iter++)
                _vec_sums(c, single, 1 + n_randint(state, 4), state);
            for (iter = 0; iter < 1000 * mult; iter++)
                _vec_masks(c, single, state);
            for (iter = 0; iter < 500 * mult; iter++)
                _vec_memory(c, single, state);
        }

        _vec_nr_merged = _vec_nr_seen = 0;
        for (iter = 0; iter < 1000 * mult; iter++)
            _vec_conds(c, iter % 3, state);
        if ((_vec_nr_merged != 0) != (_vec_target.arch == SLP_ARCH_X86_64
                    && (_vec_target.features & SLP_X86_EVEX) != 0))
            TEST_FUNCTION_FAIL("conditions: %wd ops under a mask, target %d\n", _vec_nr_merged, tgt);
        if (_vec_nr_merged != 0 && _vec_nr_seen == 0)
            TEST_FUNCTION_FAIL("conditions: _slp_cost saw no ops under a mask, target %d\n", tgt);

        _vec_perms(c, tgt >= 2);

        _vec_nmod_ifma_best(c);
        for (iter = 0; iter < 1000 * mult; iter++)
            _vec_gathers(c, iter % 4, state);
        for (iter = 0; iter < 8; iter++)
            _vec_gathers_apart(c, iter % 4, iter / 4, state);

        /* (with IFMA, and with AVX-512 alone) */
        for (iter = 0; iter < 600 * mult; iter++)
        {
            uint64_t had = _vec_target.features;

            if (!arm && iter % 4 == 3)
                _vec_target.features &= ~SLP_X86_AVX512IFMA;
            _vec_madds(c, (iter % 3) ? _vec_lanes(0) : 1 + (int) n_randint(state, 15), state);
            _vec_target.features = had;
        }
        for (iter = 0; iter < 200 * mult; iter++)
            _vec_words(c, (iter % 3 == 0) ? 1 : (iter % 3 == 1) ? _vec_lanes(0) : 2 + (int) n_randint(state, 15), state);
        for (iter = 0; iter < 90; iter++)
            _vec_carry(c, (iter & 1) ? 64 : 32, iter / 2 % 4, iter / 8 % 10, state);

        for (iter = 0; iter < 1000 * mult; iter++)
            _vec_narrow(c, (iter % 2) ? 8 : 16, (iter % 3) ? _vec_lanes(1) : 2 + (int) n_randint(state, 15),
                    1 + n_randint(state, (iter % 4) ? 8 : 48), state);

        for (iter = 0; iter < 60 * flint_test_multiplier(); iter++)
            _vec_halves(c, (iter % 2) ? 8 : 16, (iter / 2) % 2, state);
        _vec_narrow_far(c, 8, state);
        _vec_narrow_far(c, 16, state);

        /* limbs, in as many lanes as a register has and not */
        {
            slong nr_spill = 0;

            for (iter = 0; iter < 400 * mult; iter++)
            {
                int w = (iter % 3) ? _vec_lanes(1) : 2 + (int) n_randint(state, 15);

                /* (a loop passes on at most 255 values, which are the lanes
                   of vectors that are not as many as a register has) */
                n = 1 + n_randint(state, (iter % 4) ? 10 : (w % _vec_lanes(1)) ? FLINT_MIN(40, 250 / w) : 40);
                nr_spill += _vec_limbs(c, 32, n, w, state);
            }
            if (nr_spill == 0)
                TEST_FUNCTION_FAIL("limbs: no vector spilled\n");
            nr_spill = 0;
            for (iter = 0; iter < 400 * mult; iter++)
            {
                int w = (iter % 3) ? _vec_lanes(0) : 2 + (int) n_randint(state, 7);

                n = 1 + n_randint(state, (iter % 4) ? 10 : (w % _vec_lanes(0) || !_vec_has_64()) ? 30 : 40);
                nr_spill += _vec_limbs(c, 64, n, w, state);
            }
            if (nr_spill == 0 && _vec_has_64())
                TEST_FUNCTION_FAIL("limbs of 64 bits: no vector spilled\n");
            _vec_nmod_sums(c);
            for (iter = 0; iter < 2000 * mult; iter++)
            {
                _vec_top_bits(c, (iter % 3) ? _vec_lanes(0) : 2 + (int) n_randint(state, 15), state);
                _vec_nmod(c, (iter % 3) ? _vec_lanes(0) : 2 + (int) n_randint(state, 15), state);
            }
            for (iter = 0; iter < 500 * mult; iter++)
                _vec_columns(c, (iter % 3) ? _vec_lanes(0) : 2 + (int) n_randint(state, 15), state);
            for (iter = 0; iter < 60; iter++)
                _vec_wide_narrow(c, 8 << iter % 3, (iter % 4) ? _vec_lanes(0) : 2 + (int) n_randint(state, 15), state);
            for (iter = 0; iter < 16; iter++)
                _vec_arm_products(c, (iter & 1) ? 64 : 32, iter / 2 % 2, iter / 4 % 2, state);
            for (iter = 0; iter < 400 * mult; iter++)
                _vec_pairs(c, (iter % 4) ? _vec_lanes(1) : 2 + (int) n_randint(state, 15), state);
            for (iter = 0; iter < 40; iter++)
                _vec_dot(c, iter % 2, iter / 2 % 2, iter >= 4, state);
        }

        /* (a ^ b) rotated by 16, and by 12: rev32, and shl with sri, into the
           register of what they are of; or on x86-64 vprold, or without
           AVX-512 two shifts and an or */
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_val i, x, y, k16, k12;
            uint32_t z[32] = { 1, 2, 3, 0x80000000, 0x12345678, 6, 7, 0xffffffff };
            int w = _vec_lanes(1), evex = (tgt >= 2);
            slong k;
            void * args[1] = { z };
            size_t size[1] = { sizeof(z) };

            gr_ctx_init_uint(ctx, 32);
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            for (k = 8; k < 32; k++)
                z[k] = (uint32_t) n_randlimb(state);
            slp_arr_len(p, a, slp_const_z64(p, 32));
            i = slp_const_z64(p, 0);
            k16 = slp_const_z64(p, 16);
            k12 = slp_const_z64(p, 12);
            slp_fit_length(p, 20, 20, 0);
            x = slp_load_lanes(p, a, i, 0, w);
            y = slp_load_lanes(p, a, i, w, w);
            x = slp_rotl(p, slp_xor(p, x, y), k16);
            y = slp_rotl(p, slp_xor(p, x, y), k12);
            slp_store(p, a, i, 0, x);
            slp_store(p, a, i, w, y);
            _vec_check(c, p, args, size, 1, "rotations");
            if (!arm ? (_vec_count(c, X86M_VPROLD) != 2 * evex || _vec_count(c, X86M_VPSLLD) != 2 * !evex
                        || _vec_count(c, X86M_VPSRLD) != 2 * !evex || _vec_count(c, X86M_VORPD) != 2 * !evex
                        || _vec_count(c, X86M_VXORPD) != 2 || _vec_count(c, X86M_VMOVQ_RX) != 0
                        || _vec_count(c, SLP_MIR_COPY) != 1)
                : _vec_count(c, A64M_VREV32) != 1 || _vec_count(c, A64M_VSHL) != 1 || _vec_count(c, A64M_VSRI) != 1
                    || _vec_count(c, A64M_VEOR) != 2 || _vec_count(c, A64M_VGETX) != 0
                    /* (that of the argument) */
                    || _vec_count(c, SLP_MIR_COPY) != 1)
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("rotations\n");
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* the high half of x c, and all of x y: two products each, on x86-64 with
           the odd lanes moved but for those of c, which are all the same, and
           one mask for all with AVX-512 */
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_val i, x, y, lo, hi, s;
            uint32_t z[32], cst = 0xfffffffb;
            int w = _vec_lanes(1), evex = (tgt >= 2);
            slong k;
            void * args[1] = { z };
            size_t size[1] = { sizeof(z) };

            gr_ctx_init_uint(ctx, 32);
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            for (k = 0; k < 32; k++)
                z[k] = (k % 5) ? (uint32_t) n_randlimb(state) : UINT32_MAX;
            slp_arr_len(p, a, slp_const_z64(p, 32));
            i = slp_const_z64(p, 0);
            s = slp_const_main(p, &cst);
            slp_fit_length(p, 20, 20, 0);
            x = slp_load_lanes(p, a, i, 0, w);
            y = slp_load_lanes(p, a, i, w, w);
            x = slp_mulhi(p, slp_broadcast(p, s, w), x);
            slp_mulfull(p, &lo, &hi, x, y);
            slp_store(p, a, i, 0, lo);
            slp_store(p, a, i, w, hi);
            _vec_check(c, p, args, size, 1, "products");
            if (arm ? (_vec_count(c, A64M_VUMULL) != 2 || _vec_count(c, A64M_VUMULL2) != 2
                        || _vec_count(c, A64M_VUZP1) != 1 || _vec_count(c, A64M_VUZP2) != 2
                        || _vec_count(c, A64M_VGETX) != 0)
                : _vec_count(c, X86M_VPMULUDQ) != 4 || _vec_count(c, X86M_VMOVSHDUP) != 5
                    || _vec_count(c, X86M_VMOVSLDUP) != 1 || _vec_count(c, X86M_VPICK) != 3 * evex
                    || _vec_count(c, X86M_VBLEND) != 3 * !evex || _vec_count(c, X86M_VBCAST) != 1 + evex
                    || _vec_count(c, X86M_VMOVQ_RX) != 0)
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("products\n");
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* y[i] += a x[i] for blocks of 8 (or 16, if a register has them): vectors only, loaded and stored in
           pairs, with one copy of a in all lanes made before the loop; and
           with -a, fmls (or vfnmadd) */
        for (n = 0; n < 4; n++)
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr x, y;
            slp_val a, m, len, i, t;
            slp_loop l;
            slong nr_op;
            int w;

            single = n / 2;
            w = FLINT_MAX(8, _vec_lanes(single));
            _vec_ring(ctx, single);
            slp_init(p, ctx);
            x = slp_input(p, SLP_MAIN);
            y = slp_inplace(p, SLP_MAIN);
            a = slp_scalar(p, SLP_MAIN);
            m = slp_scalar(p, SLP_Z64);
            len = slp_const_z64(p, 4 * w);
            slp_fit_length(p, 20, 20, 20);
            slp_arr_len(p, x, len);
            slp_arr_len(p, y, len);
            l = slp_loop_begin(p, m, 0, 1, 0, NULL);
            i = slp_const_z64(p, (w == 16) ? 4 : 3);
            slp_fit_length(p, 20, 20, 20);
            i = slp_mul_2exp(p, slp_loop_index(l), i);
            t = slp_load_lanes(p, x, i, 0, w);
            if (n % 2)
                t = slp_neg(p, t);
            t = slp_fma(p, t, slp_broadcast(p, a, w), slp_load_lanes(p, y, i, 0, w));
            slp_store(p, y, i, 0, t);
            slp_loop_end(p, l, NULL, NULL);

            {
                double xs[32], ys[32];
                char as[8];
                int64_t ms = 4;
                void * args[4];
                size_t size[2] = { sizeof(xs), sizeof(ys) };

                _vec_rand(xs, single ? 64 : 32, single, state);
                _vec_rand(ys, single ? 64 : 32, single, state);
                _vec_rand(as, 1, single, state);
                args[0] = xs;
                args[1] = ys;
                args[2] = as;
                args[3] = &ms;
                _vec_check(c, p, args, size, 2, "axpy");
            }

            nr_op = _vec_count(c, arm ? ((n % 2) ? A64M_VFMLS : A64M_VFMLA)
                                      : ((n % 2) ? X86M_VFNMADD : X86M_VFMADD));
            if (nr_op != w / _vec_lanes(single) || _vec_count(c, arm ? A64M_VDUP : X86M_VBCAST) != 1
                    || _vec_count(c, arm ? A64M_VFNEG : X86M_VXORPD) != 0 || c->mir.nr_slot != 0
                    || (arm && _vec_count(c, A64M_LDR) + _vec_count(c, A64M_STR) != 0))
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("axpy: %wd fmla or fmls\n", nr_op);
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* r += a[i] b[i] (n = 0), or two such products an iteration, in 4 lanes
           of doubles (or 8, if a register has them): the sums are kept in one register each, with no copies in
           the loop */
        for (n = 0; n < 2; n++)
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_val i, len, m, s;
            slp_loop l;
            double x[144];
            int64_t ms = 8;
            void * args[2] = { x, &ms };
            size_t size[1] = { sizeof(x) };
            slong k, nr_copy = 0, nr = 0, in = 0;
            int w = FLINT_MAX(4, _vec_lanes(0));

            _vec_ring(ctx, 0);
            _vec_rand(x, 144, 0, state);
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            m = slp_scalar(p, SLP_Z64);
            len = slp_const_z64(p, 144);
            slp_arr_len(p, a, len);
            i = slp_const_z64(p, 0);
            slp_fit_length(p, 20, 20, 20);
            s = slp_load_lanes(p, a, i, 0, w);
            l = slp_loop_begin(p, m, 0, 1, 1, &s);
            i = slp_const_z64(p, (w == 8) ? 3 : 2);
            slp_fit_length(p, 20, 20, 20);
            i = slp_mul_2exp(p, slp_loop_index(l), i);
            s = slp_loop_carried(l, 0);
            for (k = 0; k <= n; k++)
                s = slp_fma(p, slp_load_lanes(p, a, i, w, w),
                            slp_load_lanes(p, a, i, 9 * w + (int32_t) k, w), s);
            slp_loop_end(p, l, &s, &s);
            i = slp_const_z64(p, 0);
            slp_fit_length(p, 1, 0, 0);
            slp_store(p, a, i, 0, s);
            _vec_check(c, p, args, size, 1, "dot product");

            for (k = 0; k < c->mir.nr_ins; k++)
            {
                unsigned op = c->mir.ins[k].op;

                /* (the loop is from a label to a branch, with none between) */
                nr = (op == SLP_MIR_LABEL) ? 0 : nr + (op == SLP_MIR_COPY);
                if (op == (arm ? A64M_CBNZ : X86M_JCC))
                {
                    nr_copy += in ? nr : 0;
                    in = 0;
                }
                in |= (op == SLP_MIR_LABEL);
            }
            if (nr_copy != 0 || _vec_count(c, arm ? A64M_VFMLA : X86M_VFMADD) != (arm ? 2 : 1) * (n + 1))
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("dot product: %wd copies in the loop\n", nr_copy);
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* 1/x and -x of scalars and of vectors in a loop: the ones in all lanes
           are made before it, and the signs of the vectors are not those of the
           scalars */
        for (n = 0; n < 4; n++)
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_val i, len, m, u, v;
            slp_loop l;
            double x[48];
            int64_t ms = 5;
            void * args[2] = { x, &ms };
            size_t size[1] = { sizeof(x) };
            slong k, nr = 0, nr_in = 0;
            int w = _vec_lanes(n & 1);

            _vec_ring(ctx, n & 1);
            _vec_rand(x, (n & 1) ? 96 : 48, n & 1, state);
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            m = slp_scalar(p, SLP_Z64);
            len = slp_const_z64(p, 48);
            slp_arr_len(p, a, len);
            slp_fit_length(p, 20, 20, 20);
            l = slp_loop_begin(p, m, 0, 1, 0, NULL);
            i = slp_loop_index(l);
            slp_fit_length(p, 20, 20, 20);
            /* (the scalar first, or the vector) */
            v = (n & 2) ? slp_load_lanes(p, a, i, 0, w) : SLP_NONE;
            if (n & 2)
                v = slp_inv(p, slp_neg(p, v));
            u = slp_inv(p, slp_neg(p, slp_load(p, a, i, 32)));
            if (!(n & 2))
                v = slp_inv(p, slp_neg(p, slp_load_lanes(p, a, i, 0, w)));
            slp_store(p, a, i, 0, v);
            slp_store(p, a, i, 40, u);
            slp_loop_end(p, l, NULL, NULL);
            _vec_check(c, p, args, size, 1, "constants of a loop");

            for (k = 0; k < c->mir.nr_ins; k++)
            {
                unsigned op = c->mir.ins[k].op;

                nr = (op == SLP_MIR_LABEL) ? 0 : nr + (op == X86M_VBCAST);
                nr_in += (op == X86M_JCC) ? nr : 0;
            }
            if (!arm && (_vec_count(c, X86M_VBCAST) == 0 || nr_in > 1))
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("constants of a loop: %wd in it\n", nr_in);
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* x != y ? x : y, and !(x < y) ? x : y: one compare and one bsl (a
           blend), with no mask negated or copied to a general register */
        for (n = 0; n < 4; n++)
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a;
            slp_val i, len, x, y, f;
            double z[24];
            slong nr = (n & 1) ? 48 : 24;
            void * args[1] = { z };
            size_t size[1] = { sizeof(z) };
            int w = _vec_lanes(n & 1);

            _vec_ring(ctx, n & 1);
            _vec_rand(z, nr, n & 1, state);
            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            len = slp_const_z64(p, nr);
            slp_arr_len(p, a, len);
            i = slp_const_z64(p, 0);
            slp_fit_length(p, 20, 20, 20);
            x = slp_load_lanes(p, a, i, 0, w);
            y = slp_load_lanes(p, a, i, w, w);
            f = (n & 2) ? slp_ne(p, x, y) : slp_not(p, slp_lt(p, x, y));
            slp_store(p, a, i, 2 * w, slp_sel(p, f, x, y));
            _vec_check(c, p, args, size, 1, "choice");
            if (arm ? (_vec_count(c, A64M_VBSL) != 1 || _vec_count(c, A64M_VNOT) != 0
                        || _vec_count(c, A64M_VGETX) != 0
                        || _vec_count(c, A64M_VFCMEQ) + _vec_count(c, A64M_VFCMGE)
                            + _vec_count(c, A64M_VFCMGT) != 1)
                    : (_vec_count(c, X86M_VBSL) + _vec_count(c, X86M_VBLENDV) != 1
                        || _vec_count(c, X86M_VXORPD) != 0 || _vec_count(c, X86M_VMOVQ_RX) != 0
                        || _vec_count(c, X86M_VCMPSD) != 1))
            {
                _slp_mir_print(&c->mir);
                TEST_FUNCTION_FAIL("choice %wd\n", n);
            }
            slp_clear(p);
            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }

        /* constants in all lanes: zeros of both signs, some of fmov, and others;
           and a load that may not move up to the one it could be paired with,
           past a pair of stores of which only the second overlaps it */
        for (single = 0; single < 2; single++)
        {
            static const double cst[6] = { 0.0, -0.0, 1.0, -0.125, 0.1, 1e30 };
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a, b;
            slp_val i, len, v, u;
            double x[48], y[48];
            void * args[2];
            size_t size[2] = { sizeof(x), sizeof(y) };
            slong k;
            int w = _vec_lanes(single);

            _vec_ring(ctx, single);
            _vec_rand(x, single ? 96 : 48, single, state);
            _vec_rand(y, single ? 96 : 48, single, state);
            args[0] = x;
            args[1] = y;

            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            b = slp_inplace(p, SLP_MAIN);
            len = slp_const_z64(p, single ? 96 : 48);
            slp_arr_len(p, a, len);
            slp_arr_len(p, b, len);
            i = slp_const_z64(p, 0);
            for (k = 0; k < 6; k++)
            {
                float f = (float) cst[k];

                v = slp_const_main(p, single ? (const void *) &f : (const void *) (cst + k));
                slp_fit_length(p, 2, 1, 0);
                slp_store(p, b, i, (int32_t) (w * k), slp_broadcast(p, v, w));
            }
            _vec_check(c, p, args, size, 2, "constants");
            slp_clear(p);

            slp_init(p, ctx);
            a = slp_inplace(p, SLP_MAIN);
            b = slp_inplace(p, SLP_MAIN);
            len = slp_const_z64(p, single ? 96 : 48);
            slp_arr_len(p, a, len);
            slp_arr_len(p, b, len);
            i = slp_const_z64(p, 0);
            slp_fit_length(p, 20, 20, 0);
            u = slp_load_lanes(p, b, i, 0, w);
            slp_store(p, a, i, 0, u);
            v = slp_load_lanes(p, a, i, 2 * w, w);
            slp_store(p, a, i, w, slp_neg(p, u));
            slp_store(p, b, i, w, slp_load_lanes(p, a, i, w, w));
            slp_store(p, b, i, 2 * w, v);
            _vec_check(c, p, args, size, 2, "a load past a pair of stores");
            slp_clear(p);

            _compile_drop(c, ctx);
            gr_ctx_clear(ctx);
        }
    }

    slp_compiler_clear(c);

    TEST_FUNCTION_END(state);
}

#undef VEC_LEN
