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
#include "gr.h"
#include "gr_vec.h"
#include "dfloat.h"
#include "slp.h"

#define MAX_LANES 8
#define NR_RINGS 8

/* (for use outside of the test function) */
#define LANES_FAIL(...) flint_throw(FLINT_ERROR, __VA_ARGS__)

static void
_lanes_ring(gr_ctx_t ctx, int k)
{
    if (k == 0) gr_ctx_init_fmpz(ctx);
    else if (k == 1) gr_ctx_init_limb(ctx);
    else if (k == 2) gr_ctx_init_uint(ctx, 8);
    else if (k == 3) gr_ctx_init_uint(ctx, 32);
    else if (k == 4) GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    else if (k == 5) gr_ctx_init_ffloat(ctx);
    else if (k == 6) gr_ctx_init_nmod(ctx, 1000003);
    else gr_ctx_init_nmod32(ctx, 1000003);
}

/* Whether x = y, or both are NaN. */
static int
_lanes_equal(gr_srcptr x, gr_srcptr y, gr_ctx_t ctx)
{
    int flt = _slp_ctx_float(ctx);

    if (flt == 64)
    {
        double a, b;
        memcpy(&a, x, 8);
        memcpy(&b, y, 8);
        return (a != a && b != b) || memcmp(x, y, 8) == 0;
    }
    if (flt == 32)
    {
        float a, b;
        memcpy(&a, x, 4);
        memcpy(&b, y, 4);
        return (a != a && b != b) || memcmp(x, y, 4) == 0;
    }
    return gr_equal(x, y, ctx) == T_TRUE;
}

/* Every op by itself ********************************************************/

/* The types of the operands and then of the outputs of op on T. */
static void
_lanes_types(uint8_t * t, slp_op_t op, slp_type_t type)
{
    slong nr_in = slp_op_info[op].nr_in, nr = nr_in + slp_op_info[op].nr_out, k;

    for (k = 0; k < nr; k++)
        t[k] = type;

    if (op == SLP_OP_SEL) t[0] = SLP_CARRY;
    if (op == SLP_OP_MUL_2EXP || op == SLP_OP_DIV_2EXP || op == SLP_OP_ROTL || op == SLP_OP_ROTR)
        t[1] = SLP_Z64;
    if (op == SLP_OP_SET_Z64 || op == SLP_OP_SET_BITS) t[0] = SLP_Z64;
    if (op == SLP_OP_GET_Z64 || op == SLP_OP_GET_BITS) t[1] = SLP_Z64;
    if (op == SLP_OP_EQ || op == SLP_OP_NE || op == SLP_OP_LT || op == SLP_OP_LE)
        t[2] = SLP_CARRY;
    if (op == SLP_OP_ADC || op == SLP_OP_SBB) t[2] = t[4] = SLP_CARRY;
}

/* The program of the arrays (operands, outputs) setting the outputs to op
 * on the operands, in w lanes; if count, operand 1 is the scalar that its
 * array begins with.  CARRY values are held as Z64, 0 or 1. */
static void
_lanes_op_program(slp_t p, slp_op_t op, const uint8_t * t, int w, int count, gr_ctx_t ctx)
{
    slong nr_in = slp_op_info[op].nr_in, nr_out = slp_op_info[op].nr_out, k;
    slp_arr arr[8];
    slp_val i, len, zero, one, v[8], r;
    slp_ins_ptr ins;

    slp_init(p, ctx);
    for (k = 0; k < nr_in + nr_out; k++)
    {
        slp_type_t type = (t[k] == SLP_MAIN) ? SLP_MAIN : SLP_Z64;
        arr[k] = (k < nr_in) ? slp_input(p, type) : slp_output(p, type);
    }
    len = slp_const_z64(p, w);
    for (k = 0; k < nr_in + nr_out; k++)
        slp_arr_len(p, arr[k], len);
    i = slp_const_z64(p, 0);
    one = slp_const_z64(p, 1);
    slp_fit_length(p, 30, 30, 0);
    zero = slp_broadcast(p, i, w);
    one = slp_broadcast(p, one, w);

    for (k = 0; k < nr_in; k++)
    {
        v[k] = slp_load_lanes(p, arr[k], i, 0, (k == 1 && count) ? 1 : w);
        if (t[k] == SLP_CARRY)
            v[k] = slp_ne(p, v[k], zero);
    }

    ins = p->ins + p->nr_ins;
    r = p->nr_vals;
    ins->op = op;
    ins->flags = 0;
    ins->nr_in = nr_in;
    ins->nr_out = nr_out;
    ins->out0 = r;
    for (k = 0; k < nr_in; k++)
        ins->in[k] = v[k];
    for (k = 0; k < nr_out; k++)
    {
        p->vals[r + k].type = t[nr_in + k];
        p->vals[r + k].kind = SLP_VAL_INS;
        p->vals[r + k].lanes = w;
        p->vals[r + k].aux = p->nr_ins;
    }
    p->nr_ins++;
    p->nr_vals += nr_out;

    for (k = 0; k < nr_out; k++)
        slp_store(p, arr[nr_in + k], i, 0,
                  (t[nr_in + k] == SLP_CARRY) ? slp_sel(p, r + k, one, zero) : r + k);
}

/* Draws operands in[k] for op, but for k = 1 if keep, and sets out[k] to its
 * outputs; returns 0 if it is undefined or fails on them. */
static int
_lanes_draw(void ** out, void ** in, int keep, slp_op_t op, const uint8_t * t, flint_rand_t state, gr_ctx_t ctx)
{
    slong nr_in = slp_op_info[op].nr_in, k;
    int edge = n_randint(state, 2) ? 500 : 0;
    slong bits = n_randint(state, 2) ? 3 : 80;      /* (small, for units of Z) */

    for (k = 0; k < nr_in; k++)
    {
        int64_t z;

        if (k == 1 && keep)
            continue;
        if (t[k] == SLP_MAIN)
        {
            _slp_randtest_main(in[k], state, ctx, 1 + n_randint(state, bits), edge);
            continue;
        }
        if (t[k] == SLP_CARRY) z = n_randint(state, 2);
        else if (k == 1 && t[0] == SLP_MAIN) z = n_randint(state, 70);
        else if (n_randint(state, 2)) z = (int64_t) n_randint(state, 100) - 50;
        else z = _slp_randtest_z64(state, INT64_MIN, INT64_MAX, edge);
        memcpy(in[k], &z, 8);
    }

    if (op == SLP_OP_DIVREM_PREINV && *(ulong *) in[1] != 0)
        *(ulong *) in[2] = n_preinvert_limb(*(ulong *) in[1]);
    if (op == SLP_OP_UDIVREM_2BY1)
    {
        ulong d = *(ulong *) in[2] | (UWORD(1) << (FLINT_BITS - 1));

        *(ulong *) in[2] = d;
        *(ulong *) in[0] %= d;
        *(ulong *) in[3] = n_preinvert_limb(d);
    }
    /* (which hardly any double is an operand of) */
    if (op == SLP_OP_FROM_WORD || op == SLP_OP_TO_WORD)
    {
        uint64_t a = n_randint(state, 4) ? n_randbits(state, 1 + n_randint(state, 52)) : (UINT64_C(1) << 52) - 1;
        double d = (double) a;

        memcpy(in[0], (op == SLP_OP_FROM_WORD) ? (void *) &a : (void *) &d, 8);
    }
    /* (unspecified) */
    if (op == SLP_OP_GET_BITS && !_lanes_equal(in[0], in[0], ctx))
        return 0;
    if (op == SLP_OP_GET_BITS && gr_is_zero(in[0], ctx) == T_UNKNOWN)
        return 0;

    return _slp_eval(out, op, t, (const void * const *) in, ctx) == GR_SUCCESS;
}

static void
_lanes_test_op(slp_op_t op, slp_type_t type, int w, int count, slp_compiler_t c, flint_rand_t state, gr_ctx_t ctx)
{
    slp_code_t f;
    int compiled;
    slong nr_in = slp_op_info[op].nr_in, nr = nr_in + slp_op_info[op].nr_out, sz = ctx->sizeof_elem;
    slong k, l, tries;
    uint8_t t[8];
    slp_t p, q;
    int64_t z[8][MAX_LANES];
    gr_ptr m[8], ref[8];
    int64_t zref[8][MAX_LANES];
    void * args[8];

    /* (Euclidean division, which gr does not have over Z/nZ) */
    if (_slp_ctx_nmod(ctx) && type == SLP_MAIN
            && (op == SLP_OP_DIV || op == SLP_OP_REM || op == SLP_OP_DIVREM))
        return;

    _lanes_types(t, op, type);
    _lanes_op_program(p, op, t, w, count, ctx);
    if (slp_verify(NULL, p) != SLP_SUCCESS)
    {
        /* not an op of this type and ring: nor is it on scalars */
        slp_clear(p);
        _lanes_op_program(p, op, t, 2, 0, ctx);
        for (k = 0; k < p->nr_vals; k++)
            p->vals[k].lanes = 1;
        /* (without the lanes, only BROADCAST is wrong) */
        for (k = 0; k < p->nr_ins; k++)
            if (p->ins[k].op == SLP_OP_BROADCAST)
                p->ins[k].op = SLP_OP_MOVE;
        if (slp_verify(NULL, p) == SLP_SUCCESS)
            LANES_FAIL("%s is valid only on scalars\n", slp_op_info[op].name);
        slp_clear(p);
        return;
    }

    for (k = 0; k < nr; k++)
    {
        m[k] = gr_heap_init_vec(MAX_LANES, ctx);
        ref[k] = gr_heap_init_vec(MAX_LANES, ctx);
        args[k] = (t[k] == SLP_MAIN) ? (void *) m[k] : (void *) z[k];
    }

    for (l = 0; l < w; l++)
    {
        void * in[8], * out[8];

        for (k = 0; k < nr_in; k++)
            in[k] = (t[k] == SLP_MAIN) ? (void *) GR_ENTRY(m[k], l, sz) : (void *) (z[k] + l);
        for (k = nr_in; k < nr; k++)
            out[k - nr_in] = (t[k] == SLP_MAIN) ? (void *) GR_ENTRY(ref[k], l, sz) : (void *) (zref[k] + l);
        if (count)
            z[1][l] = z[1][0];
        for (tries = 0; tries < 2000 && !_lanes_draw(out, in, count && l > 0, op, t, state, ctx); tries++)
            ;
        if (tries == 2000)
            LANES_FAIL("%s: no operands found\n", slp_op_info[op].name);
    }

    slp_init(q, ctx);
    slp_simplify(q, p);
    slp_dce(q, q);
    slp_code_init(f);
    compiled = (slp_compile(f, c, p, NULL) == SLP_SUCCESS);

    for (tries = 0; tries < 2 + compiled; tries++)
    {
        for (k = nr_in; k < nr; k++)
        {
            memset(z[k], 0, sizeof(z[k]));
            GR_MUST_SUCCEED(_gr_vec_zero(m[k], MAX_LANES, ctx));
        }
        if (tries == 2)
            ((_compile_boxed_fn) f->boxed)(NULL, args);
        else if (slp_run(NULL, tries ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
            LANES_FAIL("%s: status\n", slp_op_info[op].name);
        for (k = nr_in; k < nr; k++)
            for (l = 0; l < w; l++)
                if ((t[k] == SLP_MAIN) ? !_lanes_equal(GR_ENTRY(m[k], l, sz), GR_ENTRY(ref[k], l, sz), ctx)
                                       : z[k][l] != zref[k][l])
                    LANES_FAIL("%s: output %wd, lane %wd of %d, %s\n", slp_op_info[op].name,
                                       k - nr_in, l, w, (tries == 2) ? "compiled" : tries ? "simplified" : "as is");
    }

    for (k = 0; k < nr; k++)
    {
        gr_heap_clear_vec(m[k], MAX_LANES, ctx);
        gr_heap_clear_vec(ref[k], MAX_LANES, ctx);
    }
    slp_code_clear(f);
    slp_clear(p);
    slp_clear(q);
}

/* Random programs ***********************************************************/

/* A program is made twice by the same choices: with values of w lanes, and,
 * if split, with w scalars for each of them. */
typedef struct
{
    slp_val v[MAX_LANES];   /* v[0], or if split and vec, the lanes */
    int type;
    int vec;
}
_lanes_item;

typedef struct
{
    slp_ptr p;
    int w;
    int split;
    flint_rand_struct * state;
    _lanes_item pool[1000];
    slong nr;
    slp_arr arr[2];         /* of Z64 and MAIN, NR_ELEM elements */
}
_lanes_gen;

#define NR_ELEM 24
#define PER(g, x) (((g)->split && (x)->vec) ? (g)->w : 1)

static const _lanes_item *
_lanes_pick(_lanes_gen * g, int type, int vec)
{
    slong k = n_randint(g->state, g->nr), j;

    for (j = 0; j < g->nr; j++, k = (k + 1) % g->nr)
        if (g->pool[k].type == type && g->pool[k].vec == vec)
            return g->pool + k;
    LANES_FAIL("no value to pick\n");
}

static _lanes_item *
_lanes_push(_lanes_gen * g, int type, int vec)
{
    _lanes_item * x = g->pool + g->nr++;

    x->type = type;
    x->vec = vec;
    return x;
}

static void _lanes_block(_lanes_gen * g, slong nr, int depth);

/* The values of nr items, one after the other. */
static slong
_lanes_flat(slp_val * v, const _lanes_gen * g, const _lanes_item * x, slong nr)
{
    slong k, l, n = 0;

    for (k = 0; k < nr; k++)
        for (l = 0; l < PER(g, x + k); l++)
            v[n++] = x[k].v[l];
    return n;
}

/* Pushes items like x[k], whose values are v. */
static void
_lanes_unflat(_lanes_gen * g, const _lanes_item * x, slong nr, const slp_val * v)
{
    slong k, l;

    for (k = 0; k < nr; k++)
    {
        _lanes_item * y = _lanes_push(g, x[k].type, x[k].vec);

        for (l = 0; l < PER(g, y); l++)
            y->v[l] = *v++;
    }
}

/* Picks nr items like x. */
static void
_lanes_like(_lanes_gen * g, _lanes_item * y, const _lanes_item * x, slong nr)
{
    slong k;

    for (k = 0; k < nr; k++)
        y[k] = *_lanes_pick(g, x[k].type, x[k].vec);
}

/* A for loop (kind 0), a do loop (1) or an if (2), with values of any kind
 * passed on. */
static void
_lanes_nest(_lanes_gen * g, int kind, int depth)
{
    slp_ptr p = g->p;
    _lanes_item x[4], y[4];
    slp_val v[4 * MAX_LANES + 1], r[4 * MAX_LANES + 1];
    slong nr = 1 + n_randint(g->state, 4), body = 1 + n_randint(g->state, 6), n, k, mark = g->nr;

    for (k = 0; k < nr; k++)
        x[k] = *_lanes_pick(g, n_randint(g->state, 3), n_randint(g->state, 3) != 0);

    if (kind == 0)
    {
        slp_val c = slp_const_z64(p, n_randint(g->state, 4));
        slp_loop l;

        n = _lanes_flat(v, g, x, nr);
        l = slp_loop_begin(p, c, 0, 1, n, v);
        for (k = 0; k < n; k++)
            v[k] = slp_loop_carried(l, k);
        _lanes_unflat(g, x, nr, v);
        _lanes_block(g, body, depth - 1);
        _lanes_like(g, y, x, nr);
        slp_fit_length(p, 1, n, n + 3);
        _lanes_flat(v, g, y, nr);
        slp_loop_end(p, l, v, r);
    }
    else if (kind == 1)
    {
        slp_val one = slp_const_z64(p, 1), end = slp_const_z64(p, n_randint(g->state, 3)), i;
        slp_do h;

        v[0] = one;
        n = _lanes_flat(v + 1, g, x, nr);
        h = slp_do_begin(p, n + 1, v);
        i = slp_do_carried(h, 0);
        for (k = 0; k < n; k++)
            v[k] = slp_do_carried(h, k + 1);
        _lanes_unflat(g, x, nr, v);
        _lanes_block(g, body, depth - 1);
        _lanes_like(g, y, x, nr);
        slp_fit_length(p, 3, n + 3, n + 4);
        _lanes_flat(v + 1, g, y, nr);
        v[0] = slp_add(p, i, one);
        slp_do_end(p, h, slp_le(p, i, end), v, r);
        memmove(r, r + 1, n * sizeof(slp_val));
    }
    else
    {
        slp_cond h;

        n = _lanes_flat(v, g, x, nr);
        h = slp_if(p, _lanes_pick(g, SLP_CARRY, 0)->v[0], n);
        _lanes_block(g, body, depth - 1);
        _lanes_like(g, y, x, nr);
        slp_fit_length(p, 1, n, n + 3);
        _lanes_flat(v, g, y, nr);
        slp_else(p, h, v);
        g->nr = mark;
        _lanes_block(g, body, depth - 1);
        _lanes_like(g, y, x, nr);
        slp_fit_length(p, 1, n, n + 3);
        _lanes_flat(v, g, y, nr);
        slp_fi(p, h, v, r);
    }

    g->nr = mark;
    _lanes_unflat(g, x, nr, r);
}

/* Sets z to the constant 0 of a type. */
static int
_lanes_zero(slp_val * z, slp_ptr p, int type)
{
    gr_ptr x;
    int status = GR_SUCCESS;

    if (type == SLP_Z64)
    {
        *z = slp_const_z64(p, 0);
        return status;
    }
    x = gr_heap_init(p->ctx);
    status = gr_zero(x, p->ctx);
    *z = slp_const_main(p, x);
    gr_heap_clear(x, p->ctx);
    return status;
}

static void
_lanes_block(_lanes_gen * g, slong nr, int depth)
{
    slp_ptr p = g->p;
    slong l;

    for ( ; nr > 0; nr--)
    {
        int what = n_randint(g->state, 18), type = n_randint(g->state, 3), vec = n_randint(g->state, 4) != 0;
        int lane = n_randint(g->state, g->w), op = n_randint(g->state, 3);
        /* (over floats, also ops that would make large integers) */
        int fop = _slp_ctx_float(p->ctx) ? n_randint(g->state, 8) : 0;
        _lanes_item a, b, c, r;

        slp_fit_length(p, 4 * MAX_LANES, 6 * MAX_LANES, 6 * MAX_LANES);

        if (what < 2 && depth > 0)
            _lanes_nest(g, n_randint(g->state, 3), depth);
        else if (what < 6)
        {
            a = *_lanes_pick(g, type, vec);
            b = *_lanes_pick(g, type, vec);
            c = *_lanes_pick(g, type, vec);
            for (l = 0; l < PER(g, &a); l++)
            {
                slp_val u = a.v[l], v = b.v[l], x = c.v[l];

                if (type == SLP_MAIN && fop >= 3)
                    r.v[l] = (fop == 3) ? slp_mul(p, u, v) : (fop == 4) ? slp_fma(p, u, v, x)
                           : (fop == 5) ? slp_fma(p, u, slp_neg(p, v), slp_neg(p, x))
                           : (fop == 6) ? slp_min(p, u, v) : slp_div(p, u, v);
                else if (type == SLP_MAIN) r.v[l] = (op == 0) ? slp_add(p, u, v) : (op == 1) ? slp_sub(p, u, v) : slp_neg(p, u);
                else r.v[l] = (op == 0) ? slp_and(p, u, v) : (op == 1) ? slp_xor(p, u, v) : slp_or(p, u, v);
            }
            *_lanes_push(g, type, vec) = (r.type = type, r.vec = vec, r);
        }
        else if (what == 6)
        {
            /* (of floats too, and of CARRYs, for which there is no order) */
            int of = (type == SLP_MAIN && !_slp_ctx_float(p->ctx)) ? SLP_Z64 : type;
            int cmp = n_randint(g->state, (of == SLP_CARRY) ? 3 : 4);

            a = *_lanes_pick(g, of, vec);
            b = *_lanes_pick(g, of, vec);
            for (l = 0; l < PER(g, &a); l++)
                r.v[l] = (cmp == 0) ? slp_eq(p, a.v[l], b.v[l]) : (cmp == 1) ? slp_ne(p, a.v[l], b.v[l])
                       : (of == SLP_CARRY) ? slp_not(p, a.v[l])
                       : (cmp == 2) ? slp_lt(p, a.v[l], b.v[l]) : slp_le(p, a.v[l], b.v[l]);
            *_lanes_push(g, SLP_CARRY, vec) = (r.type = SLP_CARRY, r.vec = vec, r);
        }
        else if (what == 7)
        {
            c = *_lanes_pick(g, SLP_CARRY, vec);
            a = *_lanes_pick(g, type, vec);
            b = *_lanes_pick(g, type, vec);
            for (l = 0; l < PER(g, &a); l++)
                r.v[l] = slp_sel(p, c.v[l], a.v[l], b.v[l]);
            *_lanes_push(g, type, vec) = (r.type = type, r.vec = vec, r);
        }
        else if (what == 8)
        {
            a = *_lanes_pick(g, type, 0);
            for (l = 0; l < g->w; l++)
                r.v[l] = a.v[0];
            if (!g->split)
                r.v[0] = slp_broadcast(p, a.v[0], g->w);
            *_lanes_push(g, type, 1) = (r.type = type, r.vec = 1, r);
        }
        else if (what == 9)
        {
            r = *_lanes_pick(g, type, 1);
            a = *_lanes_pick(g, type, 0);
            if (g->split) r.v[lane] = a.v[0];
            else r.v[0] = slp_insert(p, r.v[0], lane, a.v[0]);
            *_lanes_push(g, type, 1) = r;
        }
        else if (what == 10)
        {
            a = *_lanes_pick(g, type, 1);
            r.v[0] = g->split ? a.v[lane] : slp_extract(p, a.v[0], lane);
            *_lanes_push(g, type, 0) = (r.type = type, r.vec = 0, r);
        }
        else if (what == 11)
        {
            a = *_lanes_pick(g, SLP_CARRY, 1);
            r.v[0] = g->split ? a.v[0] : slp_any(p, a.v[0]);
            for (l = 1; l < PER(g, &a); l++)
                r.v[0] = slp_or(p, r.v[0], a.v[l]);
            *_lanes_push(g, SLP_CARRY, 0) = (r.type = SLP_CARRY, r.vec = 0, r);
        }
        else if (what == 14)
        {
            /* PERMs, of all lanes, or to other lanes and back */
            uint8_t ix[2][MAX_LANES];
            int n1 = n_randint(g->state, 2) ? g->w : 2 + (int) n_randint(g->state, MAX_LANES - 1), kind[2];
            slp_val u;

            a = *_lanes_pick(g, type, 1);
            for (op = 0; op < 2; op++)
            {
                int from = op ? n1 : g->w, k = n_randint(g->state, from);

                kind[op] = n_randint(g->state, 3);
                for (l = 0; l < (op ? g->w : n1); l++)
                    ix[op][l] = (kind[op] == 0) ? n_randint(g->state, from)
                              : (kind[op] == 1) ? (l + k) % from : (l ^ (1 << (k % 4))) % from;
            }
            if (g->split)
                for (l = 0; l < g->w; l++)
                    r.v[l] = a.v[ix[0][ix[1][l]]];
            else
            {
                u = slp_perm(p, a.v[0], ix[0], n1);
                r.v[0] = slp_perm(p, u, ix[1], g->w);
            }
            *_lanes_push(g, type, 1) = (r.type = type, r.vec = 1, r);
        }
        else if (what == 15)
        {
            /* the bits of a value, or those of the first lanes */
            slp_val one = slp_const_z64(p, 1), zero = slp_const_z64(p, 0), n;
            slp_val m = slp_const_z64(p, (INT64_C(1) << n_randint(g->state, g->w + 1)) - 1);
            slp_val k[MAX_LANES];

            for (l = 0; l < g->w; l++)
                k[l] = slp_const_z64(p, l);
            slp_fit_length(p, 4 * MAX_LANES, 4 * MAX_LANES, 0);
            n = op ? _lanes_pick(g, SLP_Z64, 0)->v[0] : m;
            if (!g->split)
                r.v[0] = slp_bits(p, n, vec ? g->w : 1);
            for (l = 0; g->split && l < (vec ? g->w : 1); l++)
                r.v[l] = slp_ne(p, slp_and(p, slp_div_2exp(p, n, k[l]), one), zero);
            *_lanes_push(g, SLP_CARRY, vec) = (r.type = SLP_CARRY, r.vec = vec, r);
        }
        else if (what >= 16)
        {
            /* LOAD_IF or STORE_IF, by a condition for each lane or for all;
               sometimes the last lanes would be outside of the array */
            slong len = vec ? g->w : 1, past = n_randint(g->state, 3) ? 0 : n_randint(g->state, len);
            slong at = past ? NR_ELEM - len + past : (slong) n_randint(g->state, NR_ELEM - len + 1);
            slong i0 = n_randint(g->state, 2 * NR_ELEM);
            int one = !vec || n_randint(g->state, 4) == 0;
            slp_val i = slp_const_z64(p, i0), no = slp_const_carry(p, 0), z, x;
            slp_arr arr;

            type = (type == SLP_MAIN) ? SLP_MAIN : SLP_Z64;
            arr = g->arr[type == SLP_MAIN];
            GR_MUST_SUCCEED(_lanes_zero(&z, p, type));
            slp_fit_length(p, 6 * MAX_LANES, 6 * MAX_LANES, 6 * MAX_LANES);
            c = *_lanes_pick(g, SLP_CARRY, !one);
            if (one && past)
                c.v[0] = no;
            for (l = 0; !one && l < past; l++)
            {
                if (g->split) c.v[len - 1 - l] = no;
                else c.v[0] = slp_insert(p, c.v[0], len - 1 - l, no);
            }
            if (op)
                a = *_lanes_pick(g, type, vec);
            a.vec = vec;
            if (!g->split && op)
                slp_store_if(p, arr, i, (int32_t) (at - i0), c.v[0], a.v[0]);
            else if (!g->split)
                a.v[0] = slp_load_if(p, arr, i, (int32_t) (at - i0), c.v[0], len);
            for (l = 0; g->split && l < len; l++)
            {
                slp_cond h = slp_if(p, c.v[one ? 0 : l], !op);

                if (op)
                {
                    slp_store(p, arr, i, (int32_t) (at - i0 + l), a.v[l]);
                    slp_fi(p, h, NULL, NULL);
                    continue;
                }
                x = slp_load(p, arr, i, (int32_t) (at - i0 + l));
                slp_else(p, h, &x);
                slp_fi(p, h, &z, a.v + l);
            }
            if (!op)
                *_lanes_push(g, type, vec) = (a.type = type, a);
        }
        else if (what == 12)
        {
            /* MAIN by a count for each lane or for all (over Z/nZ, constant,
               as is compiled) */
            int limb = _slp_ctx_limb(p->ctx), one = n_randint(g->state, 2), cst = n_randint(g->state, 3) == 0;
            slp_val m, k0 = slp_const_z64(p, n_randint(g->state, limb ? 70 : 4));

            a = *_lanes_pick(g, SLP_MAIN, vec);
            b = *_lanes_pick(g, SLP_Z64, vec && !one);
            op = n_randint(g->state, limb ? 4 : _slp_ctx_float(p->ctx) ? 2 : 1);
            cst |= _slp_ctx_nmod(p->ctx);
            m = slp_const_z64(p, limb ? 63 : 3);
            if (b.vec && !g->split)
            {
                m = slp_broadcast(p, m, g->w);
                k0 = slp_broadcast(p, k0, g->w);
            }
            for (l = 0; l < PER(g, &a); l++)
            {
                slp_val n = cst ? k0 : slp_and(p, b.v[PER(g, &b) == 1 ? 0 : l], m);

                r.v[l] = (op == 0) ? slp_mul_2exp(p, a.v[l], n) : (op == 1) ? slp_div_2exp(p, a.v[l], n)
                       : (op == 2) ? slp_rotl(p, a.v[l], n) : slp_rotr(p, a.v[l], n);
            }
            *_lanes_push(g, SLP_MAIN, vec) = (r.type = SLP_MAIN, r.vec = vec, r);
        }
        else
        {
            slong len = vec ? g->w : 1, i0 = n_randint(g->state, 2 * NR_ELEM);
            int32_t off = (int32_t) n_randint(g->state, NR_ELEM - len + 1) - (int32_t) i0;
            slp_val i = slp_const_z64(p, i0);
            slp_arr arr;

            type = (type == SLP_MAIN) ? SLP_MAIN : SLP_Z64;
            arr = g->arr[type == SLP_MAIN];
            if (op)
                a = *_lanes_pick(g, type, vec);
            a.vec = vec;
            for (l = 0; l < PER(g, &a); l++)
            {
                if (op) slp_store(p, arr, i, off + l, a.v[l]);
                else a.v[l] = slp_load_lanes(p, arr, i, off + l, g->split ? 1 : len);
            }
            if (!op)
                *_lanes_push(g, type, vec) = (a.type = type, a);
        }
    }
}

static void
_lanes_program(slp_t p, int w, int split, ulong seed, gr_ctx_t ctx)
{
    _lanes_gen * g = flint_malloc(sizeof(_lanes_gen));
    slp_val len, i;
    slong k, l, j;

    slp_init(p, ctx);
    g->p = p;
    g->w = w;
    g->split = split;
    g->nr = 0;
    g->state = flint_malloc(sizeof(flint_rand_struct));
    flint_rand_init(g->state);
    flint_rand_set_seed(g->state, seed, seed + 1);

    g->arr[0] = slp_inplace(p, SLP_Z64);
    g->arr[1] = slp_inplace(p, SLP_MAIN);
    _lanes_push(g, SLP_Z64, 0)->v[0] = slp_scalar(p, SLP_Z64);
    _lanes_push(g, SLP_CARRY, 0)->v[0] = slp_scalar(p, SLP_CARRY);
    _lanes_push(g, SLP_MAIN, 0)->v[0] = slp_scalar(p, SLP_MAIN);
    len = slp_const_z64(p, NR_ELEM);
    slp_arr_len(p, g->arr[0], len);
    slp_arr_len(p, g->arr[1], len);

    i = slp_const_z64(p, 0);
    slp_fit_length(p, 6 * MAX_LANES, 6 * MAX_LANES, 0);
    for (k = 0; k < 4; k++)
    {
        _lanes_item * x = _lanes_push(g, (k < 2) ? SLP_Z64 : SLP_MAIN, 1);

        for (l = 0; l < PER(g, x); l++)
            x->v[l] = slp_load_lanes(p, g->arr[k / 2], i, (k % 2) * w + l, split ? 1 : w);
    }
    {
        _lanes_item * x = _lanes_push(g, SLP_CARRY, 1);

        for (l = 0; l < PER(g, x); l++)
            x->v[l] = slp_lt(p, g->pool[3].v[l], g->pool[4].v[l]);
    }

    _lanes_block(g, 1 + n_randint(g->state, 12), 3);

    /* the last vectors, so that they are of use */
    for (k = g->nr - 1, j = 0; k >= 0 && j < 4; k--)
        if (g->pool[k].vec && g->pool[k].type != SLP_CARRY)
        {
            slp_fit_length(p, MAX_LANES, 0, 0);
            for (l = 0; l < PER(g, g->pool + k); l++)
                slp_store(p, g->arr[g->pool[k].type == SLP_MAIN], i, (j % 3) * w + l, g->pool[k].v[l]);
            j++;
        }

    slp_fit_length(p, 1, 0, 0);
    slp_return2(p, _lanes_pick(g, SLP_Z64, 0)->v[0], _lanes_pick(g, SLP_CARRY, 0)->v[0]);

    flint_rand_clear(g->state);
    flint_free(g->state);
    flint_free(g);
}

static void
_lanes_test_program(int w, ulong seed, slp_compiler_t c, flint_rand_t state, gr_ctx_t ctx)
{
    slp_t p[4];
    int64_t z0[NR_ELEM], z[5][NR_ELEM], x = (int64_t) n_randint(state, 8);
    gr_ptr m0 = gr_heap_init_vec(NR_ELEM + 1, ctx), m[5];
    uint64_t ret[5][2];
    int cy = n_randint(state, 2), status;
    slp_code_t f;
    slong j, k, sz = ctx->sizeof_elem;

    _lanes_program(p[0], w, 1, seed, ctx);
    _lanes_program(p[1], w, 0, seed, ctx);
    slp_init(p[2], ctx);
    slp_simplify(p[2], p[1]);
    slp_dce(p[2], p[2]);

    /* split for registers of 1, 2, 4 or 8 lanes, that some ops are on */
    {
        slp_arena_struct a;
        uint8_t lanes[SLP_OP_COUNT];
        int v = 1 << n_randint(state, 4);

        for (k = 0; k < SLP_OP_COUNT; k++)
            lanes[k] = (k == SLP_OP_BROADCAST || n_randint(state, 4) != 0) ? v : 1;
        _slp_arena_init(&a);
        slp_init(p[3], ctx);
        if (_slp_split(p[3], p[1 + n_randint(state, 2)], lanes, &a) != SLP_SUCCESS)
            LANES_FAIL("not split\n");
        _slp_arena_clear(&a);
        if (slp_verify(NULL, p[3]) != SLP_SUCCESS)
            LANES_FAIL("split: not valid\n");
        for (k = 0; k < p[3]->nr_vals; k++)
            if (p[3]->vals[k].lanes != 1 && (p[3]->vals[k].lanes != v || p[3]->vals[k].type == SLP_Z64
                        || (p[3]->vals[k].type == SLP_CARRY && lanes[SLP_OP_SEL] != v)))
                LANES_FAIL("split for %d lanes: a value of %d\n", v, (int) p[3]->vals[k].lanes);
        for (k = 0; k < p[3]->nr_ins; k++)
        {
            slp_ins_srcptr ins = p[3]->ins + k;

            if (ins->op > SLP_OP_STORE && ins->op != SLP_OP_INSERT && ins->op != SLP_OP_EXTRACT
                    && ins->nr_out != 0 && p[3]->vals[ins->out0].lanes > lanes[ins->op])
                LANES_FAIL("split: %s on a vector\n", slp_op_info[ins->op].name);
            /* (never on scalars, which no target has) */
            if ((ins->op == SLP_OP_STORE_IF && p[3]->vals[p[3]->ext[ins->in[0]]].lanes != lanes[ins->op])
                    || ((ins->op == SLP_OP_LOAD_IF || ins->op == SLP_OP_BITS
                            || ins->op == SLP_OP_MADD52LO || ins->op == SLP_OP_MADD52HI) && p[3]->vals[ins->out0].lanes == 1))
                LANES_FAIL("split: %s left\n", slp_op_info[ins->op].name);
        }
    }

    /* and compiled, if the program on scalars is */
    slp_code_init(f);
    status = slp_compile(f, c, p[0], NULL);
    if (slp_compile(f, c, p[1], NULL) != status)
        LANES_FAIL("compiled: %d on scalars only\n", status);

    for (k = 0; k < NR_ELEM; k++)
        z0[k] = n_randint(state, 8);
    for (k = 0; k <= NR_ELEM; k++)
        GR_MUST_SUCCEED(gr_set_ui(GR_ENTRY(m0, k, sz), n_randint(state, 100), ctx));

    for (j = 0; j < 4 + (status == SLP_SUCCESS); j++)
    {
        void * args[5];
        slp_srcptr q = p[(j < 4) ? j : 1];

        m[j] = gr_heap_init_vec(NR_ELEM, ctx);
        GR_MUST_SUCCEED(_gr_vec_set(m[j], m0, NR_ELEM, ctx));
        memcpy(z[j], z0, sizeof(z0));
        args[0] = z[j];
        args[1] = m[j];
        args[2] = &x;
        args[3] = &cy;
        args[4] = GR_ENTRY(m0, NR_ELEM, sz);

        if (j == 4)
            ((_compile_boxed_fn) f->boxed)(ret[j], args);
        else if (slp_run(ret[j], p[j], args, n_randint(state, 2) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS)
            LANES_FAIL("program %wd: status\n", j);
        if (ret[j][0] != ret[0][0] || ret[j][1] != ret[0][1] || memcmp(z[j], z[0], sizeof(z0)) != 0)
        {
            slp_print(q);
            LANES_FAIL("program %wd, %d lanes, Z64 or returned\n", j, w);
        }
        for (k = 0; k < NR_ELEM; k++)
            if (!_lanes_equal(GR_ENTRY(m[j], k, sz), GR_ENTRY(m[0], k, sz), ctx))
            {
                slp_print(q);
                LANES_FAIL("program %wd, %d lanes, entry %wd\n", j, w, k);
            }
    }

    /* with all relaxations, the results may differ, but not the lanes */
    if (_slp_ctx_float(ctx))
    {
        slp_arena_struct a;
        slp_t q;

        _slp_arena_init(&a);
        slp_init(q, ctx);
        _slp_simplify(q, p[1], SLP_INS_RELAX >> 1, &a);
        if (slp_verify(NULL, q) != SLP_SUCCESS)
            LANES_FAIL("relaxed: not valid\n");
        slp_clear(q);
        _slp_arena_clear(&a);
    }

    for (j = 0; j < 4 + (status == SLP_SUCCESS); j++)
        gr_heap_clear_vec(m[j], NR_ELEM, ctx);
    for (j = 0; j < 4; j++)
        slp_clear(p[j]);
    slp_code_clear(f);
    gr_heap_clear_vec(m0, NR_ELEM + 1, ctx);
}

/* The number of shifts of vectors in p by counts of the given lanes. */
static slong
_lanes_shifts(const slp_t p, int lanes)
{
    slong k, nr = 0;

    for (k = 0; k < p->nr_ins; k++)
        nr += (slp_op_info[p->ins[k].op].flags & SLP_OP_SHIFT) && p->vals[p->ins[k].out0].lanes > 1
            && p->vals[p->ins[k].in[1]].lanes == lanes;
    return nr;
}

/* Counts for all lanes: where they may be, and which passes make them. */
static void
_lanes_counts(void)
{
    gr_ctx_t ctx;
    slp_arena_struct ar;
    int k;

    _slp_arena_init(&ar);
    gr_ctx_init_uint(ctx, 32);

    /* a scalar for all lanes, a vector for each: but not a vector for a
       scalar, nor of other lanes, nor a scalar that is not a count */
    for (k = 0; k < 6; k++)
    {
        slp_t p;
        slp_val a, b, n;

        slp_init(p, ctx);
        a = b = slp_scalar(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_fit_length(p, 10, 10, 0);
        if (k != 2) a = slp_broadcast(p, a, 4);
        if (k == 1 || k == 2) n = slp_broadcast(p, n, 4);
        if (k == 3) n = slp_broadcast(p, n, 2);
        if (k < 4) slp_rotl(p, a, n);
        else if (k == 4) slp_add(p, a, b);
        else { a = slp_mul_2exp(p, a, n); p->vals[a].lanes = 1; }
        if (slp_verify(NULL, p) != ((k < 2) ? SLP_SUCCESS : SLP_ERR_LANES))
            LANES_FAIL("counts: verify %d\n", k);
        slp_clear(p);
    }

    /* by BROADCASTs, of an argument and of a constant, and a product by 8 */
    {
        slp_t p, q;
        slp_arr r;
        slp_val x, i, n;
        uint32_t c = 8;

        slp_init(p, ctx);
        slp_init(q, ctx);
        r = slp_inplace(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, r, slp_const_z64(p, 4));
        i = slp_const_z64(p, 0);
        slp_fit_length(p, 20, 20, 0);
        x = slp_load_lanes(p, r, i, 0, 4);
        x = slp_rotl(p, x, slp_broadcast(p, n, 4));
        x = slp_div_2exp(p, x, slp_broadcast(p, slp_const_z64(p, 3), 4));
        x = slp_mul(p, x, slp_broadcast(p, slp_const_main(p, &c), 4));
        slp_store(p, r, i, 0, x);
        slp_simplify(q, p);
        slp_dce(q, q);
        if (slp_verify(NULL, q) != SLP_SUCCESS || _lanes_shifts(q, 1) != 3 || q->nr_ins != 5)
        {
            slp_print(q);
            LANES_FAIL("counts: simplify\n");
        }
        slp_clear(p);
        slp_clear(q);
    }

    /* for i < 4: r[i] = (rotl(r[i], n) >> z[i]) << i; the first count is one
       for all lanes, the others are one for each */
    {
        slp_t p, q;
        slp_arr r, z;
        slp_val x, n, len;
        slp_loop l;
        uint32_t x0[4] = { 0x80000001, 0x12345678, 0xfedcba98, 0xffffffff }, xr[2][4];
        int64_t s[4] = { 1, 0, 31, 7 }, by = 5;
        void * args[3] = { NULL, s, &by };

        slp_init(p, ctx);
        slp_init(q, ctx);
        r = slp_inplace(p, SLP_MAIN);
        z = slp_input(p, SLP_Z64);
        n = slp_scalar(p, SLP_Z64);
        len = slp_const_z64(p, 4);
        slp_arr_len(p, r, len);
        slp_arr_len(p, z, len);
        slp_fit_length(p, 20, 20, 0);
        l = slp_loop_begin(p, len, 0, 1, 0, NULL);
        p->ins[p->nr_ins - 1].flags |= SLP_INS_INDEPENDENT;
        x = slp_rotl(p, slp_load(p, r, l.index, 0), n);
        x = slp_div_2exp(p, x, slp_load(p, z, l.index, 0));
        x = slp_mul_2exp(p, x, l.index);
        slp_store(p, r, l.index, 0, x);
        slp_loop_end(p, l, NULL, NULL);
        if (_slp_widen(q, p, NULL, 1, 0, &ar) != 1 || slp_verify(NULL, q) != SLP_SUCCESS
                || _lanes_shifts(q, 1) != 1 || _lanes_shifts(q, 4) != 2)
        {
            slp_print(q);
            LANES_FAIL("counts: widen\n");
        }
        for (k = 0; k < 2; k++)
        {
            memcpy(xr[k], x0, sizeof(x0));
            args[0] = xr[k];
            if (slp_run(NULL, k ? q : p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                LANES_FAIL("counts: status\n");
        }
        if (memcmp(xr[0], xr[1], sizeof(x0)) != 0)
            LANES_FAIL("counts: widened\n");
        slp_clear(p);
        slp_clear(q);
    }

    gr_ctx_clear(ctx);
    _slp_arena_clear(&ar);
}

TEST_FUNCTION_START(slp_lanes, state)
{
    slp_compiler_t c;
    slong iter;
    int ring;

    slp_compiler_init(c);
    _lanes_counts();

    for (ring = 0; ring < NR_RINGS; ring++)
    {
        gr_ctx_t ctx;
        int op, type;

        _lanes_ring(ctx, ring);

        for (iter = 0; iter < 3 * flint_test_multiplier(); iter++)
            for (op = SLP_OP_MOVE; op < SLP_OP_BROADCAST; op++)
                for (type = 0; type < SLP_TYPE_COUNT; type++)
                    if (slp_op_info[op].types & SLP_TYPE_MASK(type))
                    {
                        int count = (slp_op_info[op].flags & SLP_OP_SHIFT) && n_randint(state, 2);

                        _lanes_test_op(op, type, 2 + n_randint(state, MAX_LANES - 1), count, c, state, ctx);
                    }

        for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
            _lanes_test_program(2 + n_randint(state, MAX_LANES - 1), n_randlimb(state), c, state, ctx);

        gr_ctx_clear(ctx);
    }

    /* what simplify merges: the same BROADCAST, INSERT or EXTRACT, but not
       of another number of lanes or another lane; and x ^ x is a BROADCAST
       of 0 */
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_arr r;
        slp_val a, v, x, i, n;
        slong k, nr[4] = { 0 };

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_init(q, ctx);
        r = slp_inplace(p, SLP_Z64);
        a = slp_scalar(p, SLP_Z64);
        n = slp_const_z64(p, 100);
        i = slp_const_z64(p, 0);
        slp_arr_len(p, r, n);
        slp_fit_length(p, 40, 40, 0);
        x = slp_load_lanes(p, r, i, 20, 4);
        for (k = 0; k < 2; k++)
        {
            v = slp_broadcast(p, a, 4);
            slp_store(p, r, i, 0, v);
            slp_store(p, r, i, 4, slp_broadcast(p, a, 2));
            slp_store(p, r, i, 6, slp_insert(p, x, 1, i));
            slp_store(p, r, i, 10, slp_insert(p, x, 2, i));
            slp_store(p, r, i, 14, slp_extract(p, x, 1));
            slp_store(p, r, i, 15, slp_extract(p, x, 2));
            slp_store(p, r, i, 16, slp_xor(p, x, x));
        }
        slp_simplify(q, p);
        for (k = 0; k < q->nr_ins; k++)
        {
            nr[0] += (q->ins[k].op == SLP_OP_BROADCAST);
            nr[1] += (q->ins[k].op == SLP_OP_INSERT);
            nr[2] += (q->ins[k].op == SLP_OP_EXTRACT);
            nr[3] += (q->ins[k].op == SLP_OP_XOR);
        }
        if (slp_verify(NULL, q) != SLP_SUCCESS || nr[0] != 3 || nr[1] != 2 || nr[2] != 2 || nr[3] != 0)
            TEST_FUNCTION_FAIL("merged: %wd, %wd, %wd, %wd\n", nr[0], nr[1], nr[2], nr[3]);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }

    /* values of 3 lanes through the SEAM of a loop of 2 copies: x = a[0..2],
       x = 2 x + b (copy 0), x = x + b (copy 1), entered at copy 1 if n is
       odd */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_arr r;
        slp_val i, n, len, v, x;
        slp_loop l;
        int64_t m, k, j;

        gr_ctx_init_fmpz(ctx);
        slp_init(p, ctx);
        r = slp_inplace(p, SLP_Z64);
        n = slp_scalar(p, SLP_Z64);
        len = slp_const_z64(p, 6);
        i = slp_const_z64(p, 0);
        slp_arr_len(p, r, len);
        slp_fit_length(p, 20, 20, 20);
        x = slp_load_lanes(p, r, i, 0, 3);
        v = slp_load_lanes(p, r, i, 3, 3);
        l = slp_loop_begin(p, n, 0, 1, 1, &x);
        x = slp_loop_carried(l, 0);
        x = slp_add(p, slp_add(p, x, x), v);
        slp_seam(p, l, &x, &x);
        x = slp_add(p, x, v);
        slp_loop_end(p, l, &x, &x);
        slp_store(p, r, i, 0, x);

        for (m = 0; m < 6; m++)
        {
            int64_t y[6] = { 1, -2, 3, 40, 50, 60 }, z[3] = { 1, -2, 3 };
            void * args[2];

            args[0] = y;
            args[1] = &m;
            for (k = m % 2; k < m + m % 2; k++)
                for (j = 0; j < 3; j++)
                    z[j] = (k % 2 == 0) ? 2 * z[j] + y[3 + j] : z[j] + y[3 + j];
            if (slp_run(NULL, p, args, SLP_RUN_DEBUG) != GR_SUCCESS || memcmp(y, z, sizeof(z)) != 0)
                TEST_FUNCTION_FAIL("seam, %d copies\n", (int) m);
        }
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);

    TEST_FUNCTION_END(state);
}

#undef MAX_LANES
#undef NR_RINGS
#undef NR_ELEM
#undef PER
#undef LANES_FAIL
