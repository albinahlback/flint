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
#include "dfloat.h"
#include "slp.h"
#include "../jit.h"

#define COST_KINDS 8

/* The program of a kind for one instance, over a ring of floats, or for
 * kind 0 of any; n is the count of its loop, if it has one. */
static void
_cost_program(slp_t p, int kind, slong n)
{
    slp_arr a, b, r;
    slp_val len, i, s, t, v[16];
    slp_loop l;
    slong j, h;

    a = slp_input(p, SLP_MAIN);
    b = slp_input(p, SLP_MAIN);
    r = slp_inplace(p, SLP_MAIN);
    len = slp_const_z64(p, FLINT_MAX(n, 16));
    slp_arr_len(p, a, len);
    slp_arr_len(p, b, len);
    slp_arr_len(p, r, len);
    i = slp_const_z64(p, 0);
    len = slp_const_z64(p, n);
    slp_fit_length(p, 200, 200, 20);

    switch (kind)
    {
        case 0:     /* a sum of products: each waits for the one before */
            s = slp_load(p, r, i, 0);
            l = slp_loop_begin(p, len, 0, 1, 1, &s);
            t = slp_mul(p, slp_load(p, a, slp_loop_index(l), 0), slp_load(p, b, slp_loop_index(l), 0));
            s = slp_add(p, slp_loop_carried(l, 0), t);
            slp_loop_end(p, l, &s, &s);
            slp_store(p, r, i, 0, s);
            break;
        case 1:     /* products, that wait for nothing */
        case 2:     /* conversions, which vectors do not have (yet) */
        case 3:     /* quotients */
        case 5:     /* one of two sums, by an if */
        case 6:     /* ... with a load in an arm that may be of an element that
                       is not there, which is widened only by masks */
        case 7:     /* a store and a load in an arm */
            l = slp_loop_begin(p, len, 0, 1, 0, NULL);
            i = slp_loop_index(l);
            s = slp_load(p, a, i, 0);
            t = slp_load(p, b, i, 0);
            if (kind == 7)
            {
                slp_cond f = slp_if(p, slp_lt(p, s, t), 0);

                slp_store(p, r, i, 0, slp_add(p, s, slp_load(p, r, i, 0)));
                slp_else(p, f, NULL);
                slp_fi(p, f, NULL, NULL);
                slp_loop_end(p, l, NULL, NULL);
                break;
            }
            if (kind >= 5)
            {
                slp_cond f = slp_if(p, slp_lt(p, s, t), 1);

                v[0] = slp_add(p, s, t);
                slp_else(p, f, v);
                v[0] = slp_sub(p, s, (kind == 6) ? slp_load(p, r, i, 1) : t);
                slp_fi(p, f, v, &s);
            }
            else
                s = (kind == 1) ? slp_mul(p, s, t) : (kind == 3) ? slp_div(p, s, t)
                : slp_add(p, slp_set_z64(p, slp_get_z64(p, s)), slp_set_z64(p, slp_get_z64(p, t)));
            slp_store(p, r, i, 0, s);
            slp_loop_end(p, l, NULL, NULL);
            break;
        default:    /* butterflies on 16 values, which 2 registers for each
                       would not hold */
            for (j = 0; j < 16; j++)
                v[j] = slp_load(p, r, i, (int32_t) j);
            for (h = 8; h > 0; h /= 2)
                for (j = 0; j < 16; j++)
                    if (!(j & h))
                    {
                        s = v[j];
                        t = v[j + h];
                        v[j] = slp_add(p, s, t);
                        v[j + h] = slp_sub(p, s, t);
                    }
            for (j = 0; j < 16; j++)
                slp_store(p, r, i, (int32_t) j, v[j]);
    }
}

/* The least time for ops that are done by any unit of the set units[k], use[k]
 * cycles of them, of a machine with n units: the most, over all groups of
 * units, of the cycles that must be done in it, shared evenly. */
static double
_cost_units(const uint32_t * units, const slong * use, slong nr, int n)
{
    double most = 0;
    uint32_t g, h;
    slong k, sum;

    for (g = 1; g < (UINT32_C(1) << n); g++)
    {
        for (sum = k = 0; k < nr; k++)
            if (!(units[k] & ~g))
                sum += use[k];
        for (k = 0, h = g; h != 0; h &= h - 1)
            k++;
        most = FLINT_MAX(most, (double) sum / k);
    }
    return most;
}

/* A straight run of nr[0] adds, nr[1] ands, nr[2] xors and nr[3]
 * products of words, none waiting for another, on a machine where units[k] do
 * those of kind k in use[k] cycles, and xors need more cycles of the units also besides,
 * if that is not 0; or if trips is not 0, a loop of so many
 * iterations with this in it, each of which takes an add more.  Products take
 * crowd times their cycles more of the units that they share, if there are
 * only adds beside them and these have more units. */
static void
_cost_shared(slp_compiler_t c, const slong * nr, const uint32_t * units, uint32_t also, int more, const int * use, int n, slong trips, int crowd)
{
    static const slp_op_t ops[4] = { SLP_OP_ADD, SLP_OP_AND, SLP_OP_XOR, SLP_OP_MUL };
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_machine_struct m;
    gr_ctx_t ctx;
    slp_t p;
    slp_val x, y;
    slp_loop l = { 0 };
    slong k, j, total[5];
    uint32_t sets[5];
    double t, expect;

    memset(cost, 0, sizeof(cost));
    memset(&m, 0, sizeof(m));
    m.issue = 255;
    m.nr_fregs = 32;
    m.nr_regs = 32;
    m.window = 1000;
    m.crowd = crowd;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = m.rest[k].latency = 1;
        m.rest[k].units = UINT32_C(1) << 31;
    }
    for (k = 0; k < 4; k++)
    {
        cost[ops[k]][0].nr = 1;
        cost[ops[k]][0].use = (uint8_t) use[k];
        cost[ops[k]][0].latency = 1;
        cost[ops[k]][0].units = units[k];
        total[k] = nr[k] * use[k];
        sets[k] = units[k];
    }
    cost[SLP_OP_XOR][0].also = sets[4] = also;
    cost[SLP_OP_XOR][0].more = (uint8_t) more;
    total[4] = (also != 0) ? nr[2] * more : 0;
    m.cost = (const slp_op_cost_struct (*)[3]) cost;

    gr_ctx_init_limb(ctx);
    slp_init(p, ctx);
    x = slp_scalar(p, SLP_Z64);
    y = slp_scalar(p, SLP_Z64);
    slp_fit_length(p, nr[0] + nr[1] + nr[2] + nr[3] + 3, nr[0] + nr[1] + nr[2] + nr[3] + 3, 8);
    if (trips != 0)
    {
        l = slp_loop_begin(p, slp_const_z64(p, trips), trips, trips, 0, NULL);
        /* (so that it is not unrolled, and has an end for each iteration) */
        slp_loop_expect(p, l, 1);
        total[0] += use[0];
    }
    for (k = 0; k < 4; k++)
        for (j = 0; j < nr[k]; j++)
        {
            if (k == 0) slp_add(p, x, y);
            else if (k == 1) slp_and(p, x, y);
            else if (k == 2) slp_xor(p, x, y);
            else slp_mul(p, x, y);
        }
    if (trips != 0)
        slp_loop_end(p, l, NULL, NULL);

    expect = _cost_units(sets, total, 4 + (also != 0), n);
    if (crowd != 0 && (units[3] & ~units[0]) == 0 && units[3] != units[0])
    {
        FLINT_ASSERT(nr[1] == 0 && nr[2] == 0);
        for (k = 0, j = 0; k < 32; k++)
            j += (units[0] >> k) & 1;
        expect = FLINT_MAX(expect, (double) (total[0] + (1 + crowd) * total[3]) / j);
    }
    expect = FLINT_MAX(expect, (double) (nr[0] + nr[1] + nr[2] + nr[3]) / m.issue);
    if (trips != 0)
        expect = (trips - 1) * expect + FLINT_MAX(expect, 1);
    else
        expect = FLINT_MAX(expect, (nr[0] + nr[1] + nr[2] + nr[3] != 0));
    _slp_arena_reset(&c->arena);
    t = _slp_cost(p, &m, &c->arena);
    if (!(t > 0.999 * expect && t < 1.001 * expect))
    {
        for (k = 0; k < 4; k++)
            flint_printf("%wd ops of %d cycles by units %wx\n", nr[k], use[k], (ulong) units[k]);
        flint_throw(FLINT_ERROR, "shared units, xors also %wx: %f, expected %f\n", (ulong) also, t, expect);
    }
    slp_clear(p);
    gr_ctx_clear(ctx);
}

/* The cost of p on a machine with so many registers of both kinds, where each
 * load takes 100 cycles of a unit, and all else next to none. */
static double
_cost_loads(slp_compiler_t c, const slp_t p, int nr_regs, int nr_fregs)
{
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_machine_struct m;
    slong k;

    memset(cost, 0, sizeof(cost));
    memset(&m, 0, sizeof(m));
    m.issue = 255;
    m.nr_regs = (uint8_t) nr_regs;
    m.nr_fregs = (uint8_t) nr_fregs;
    m.window = 1000000;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = 1;
        m.rest[k].units = 0xfffffffe;
        cost[SLP_OP_LOAD][k].nr = 1;
        cost[SLP_OP_LOAD][k].use = 100;
        cost[SLP_OP_LOAD][k].units = 1;
    }
    m.cost = (const slp_op_cost_struct (*)[3]) cost;
    _slp_arena_reset(&c->arena);
    return _slp_cost(p, &m, &c->arena);
}

/* Values of MAIN and words that are all there at once, n[0] and n[1], more
 * than registers for them or not: those of either file that are too many are
 * loaded again, and no others. */
static void
_cost_registers(slp_compiler_t c, gr_ctx_t ctx, const slong * n)
{
    int fl = (_slp_ctx_float(ctx) != 0), j;
    slp_t p;
    slp_arr a, z;
    slp_val i, len, x[2][40], s[2];
    slong k, regs[2] = { 12, 20 }, live[2], extra = 0, least = 0;
    double t;

    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    z = slp_inplace(p, SLP_Z64);
    len = slp_const_z64(p, 100);
    slp_arr_len(p, a, len);
    slp_arr_len(p, z, len);
    i = slp_const_z64(p, 0);
    slp_fit_length(p, 400, 400, 0);
    for (k = 0; k < n[0]; k++)
        x[0][k] = slp_load(p, a, i, (int32_t) k);
    for (k = 0; k < n[1]; k++)
        x[1][k] = slp_load(p, z, i, (int32_t) k);
    for (j = 0; j < 2; j++)
    {
        s[j] = slp_add(p, x[j][0], x[j][1]);
        for (k = 2; k < n[j]; k++)
            s[j] = slp_add(p, s[j], x[j][k]);
        for (k = 0; k < 3 * n[j]; k++)
            s[j] = slp_add(p, s[j], x[j][k % n[j]]);
        slp_store(p, j ? z : a, i, 50, s[j]);
    }

    /* (limbs and words are in the same registers) */
    live[0] = fl ? n[1] : n[0] + n[1];
    live[1] = fl ? n[0] : 0;
    t = _cost_loads(c, p, 64, 64) - 100 * (n[0] + n[1]);
    if (!(t >= 0 && t < 50))
        flint_throw(FLINT_ERROR, "%wd and %wd values, registers for all: %f\n", n[0], n[1], t);
    t = (_cost_loads(c, p, (int) regs[0], (int) regs[1]) - 100 * (n[0] + n[1])) / 100;
    /* (one register is for the sum, which goes over its values three times
       more: those of them that find no room even alone are loaded as often,
       but stored once; the others at least once.  Going round n values with m
       registers, n / (n - 1) times n - m are loaded each time) */
    for (j = 0; j < 2; j++)
    {
        extra += FLINT_MAX(0, live[j] + 1 - regs[j]);
        least += FLINT_MAX(0, n[j] + 1 - regs[fl && j == 0]);
    }
    least = FLINT_MAX(extra - 1, 3 * least - 3);
    if ((extra == 0 && t > 0.5) || (extra != 0 && (t < least || t > 5 * extra + 6)))
        flint_throw(FLINT_ERROR, "%wd and %wd values, ring %d: %f loads for %wd too many\n", n[0], n[1], fl, t, extra);
    slp_clear(p);
}

/* What only makes addresses, or is constant, takes no registers. */
static void
_cost_addresses(slp_compiler_t c)
{
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a, z;
    slp_val i, j, at[30], x, len;
    slp_loop l;
    slong k;
    double t, u;

    gr_ctx_init_uint(ctx, 32);
    slp_init(p, ctx);
    a = slp_inplace(p, SLP_MAIN);
    len = slp_const_z64(p, 1000);
    slp_arr_len(p, a, len);
    z = slp_input(p, SLP_Z64);
    slp_arr_len(p, z, len);
    slp_fit_length(p, 200, 200, 10);
    i = slp_const_z64(p, 0);
    for (k = 0; k < 30; k++)
        at[k] = slp_load(p, z, i, (int32_t) k);
    x = slp_load(p, a, i, 0);
    l = slp_loop_begin(p, slp_const_z64(p, 10), 10, 10, 1, &x);
    j = slp_loop_index(l);
    x = slp_loop_carried(l, 0);
    for (k = 0; k < 30; k++)
        at[k] = slp_add(p, j, at[k]);
    for (k = 0; k < 30; k++)
        x = slp_add(p, x, slp_load(p, a, at[k], 0));
    for (k = 0; k < 30; k++)
    {
        uint32_t w = (uint32_t) (12345 * k + 3);

        x = slp_xor(p, x, slp_const_main(p, &w));
    }
    slp_loop_end(p, l, &x, &x);
    slp_store(p, a, i, 0, x);
    t = _cost_loads(c, p, 64, 64);
    u = _cost_loads(c, p, 6, 6);
    if (t != u)
        flint_throw(FLINT_ERROR, "addresses: %f, with few registers %f\n", t, u);
    slp_clear(p);
    gr_ctx_clear(ctx);
}

/* An if in a loop, on what the loop loads (vary) or on what was there before
 * it, said to be taken with probability prob[k] (nothing for k = 0): what is
 * mispredicted more often takes longer, and what stays the same is not. */
static void
_cost_missed(slp_compiler_t c, const slp_machine_struct * mach)
{
    static const double prob[4] = { 0, 0.01, 0.5, 0.99 };
    double x[2][4];
    gr_ctx_t ctx;
    int vary, k;

    gr_ctx_init_ffloat(ctx);
    for (vary = 0; vary < 2; vary++)
        for (k = 0; k < 4; k++)
        {
            slp_t p;
            slp_arr a, r;
            slp_val i, len, y, z, same;
            slp_loop l;
            slp_cond h;

            slp_init(p, ctx);
            slp_fit_length(p, 20, 20, 8);
            a = slp_input(p, SLP_MAIN);
            r = slp_inplace(p, SLP_MAIN);
            len = slp_const_z64(p, 64);
            slp_arr_len(p, a, len);
            slp_arr_len(p, r, len);
            z = slp_load(p, a, slp_const_z64(p, 0), 0);
            same = slp_lt(p, z, slp_load(p, r, slp_const_z64(p, 0), 0));
            l = slp_loop_begin(p, len, 64, 64, 0, NULL);
            i = slp_loop_index(l);
            y = slp_load(p, a, i, 0);
            h = slp_if(p, vary ? slp_lt(p, y, z) : same, 0);
            if (k != 0)
                slp_if_prob(p, h, prob[k]);
            slp_store(p, r, i, 0, y);
            slp_fi(p, h, NULL, NULL);
            slp_loop_end(p, l, NULL, NULL);

            _slp_arena_reset(&c->arena);
            x[vary][k] = _slp_cost(p, mach, &c->arena);
            slp_clear(p);
        }

    /* (64 iterations, a quarter and a half of them mispredicted) */
    if (!(x[1][1] < x[1][0] && x[1][0] < x[1][2] && x[1][3] < x[1][2])
            || !(x[1][0] - x[0][0] > 63 * 0.2 * mach->miss[0])
            || !(x[1][2] - x[0][2] > 63 * 0.4 * mach->miss[0]))
        flint_throw(FLINT_TEST_FAIL, "mispredicted ifs: %f %f %f %f, constant: %f %f %f %f\n",
                x[1][0], x[1][1], x[1][2], x[1][3], x[0][0], x[0][1], x[0][2], x[0][3]);
    gr_ctx_clear(ctx);
}

/* 64 times a sum of n elements, on a machine that could do any number of
 * instructions at once: it goes back to the beginning of a loop once a cycle, for all
 * copies of a loop that is unrolled, loses some cycles for each loop in a loop,
 * and does not foresee the end of a loop of more than mach->exits iterations. */
static void
_cost_inner_loops(slp_compiler_t c, const slp_machine_struct * mach)
{
    slp_machine_struct m = *mach;
    ulong zero = 0;
    double x[4];
    gr_ctx_t ctx;
    int k, u = 0;

    gr_ctx_init_limb(ctx);
    m.issue = 255;
    m.window = 1000000;
    m.words = 0;
    m.exits = 40;
    m.enter = 0;
    for (k = 0; k < 4; k++)
    {
        slp_t p;
        slp_arr a, r;
        slp_val n, len, s;
        slp_loop l, h;

        slp_init(p, ctx);
        slp_fit_length(p, 20, 20, 16);
        a = slp_input(p, SLP_MAIN);
        r = slp_output(p, SLP_MAIN);
        n = slp_const_z64(p, 64);
        len = slp_const_z64(p, 40 + (k != 0));
        slp_arr_len(p, a, slp_const_z64(p, 128));
        slp_arr_len(p, r, n);
        h = slp_loop_begin(p, n, 1, 1, 0, NULL);
        s = slp_const_main(p, &zero);
        l = slp_loop_begin(p, len, 1, 1, 1, &s);
        s = slp_add(p, slp_loop_carried(l, 0), slp_load(p, a, slp_add(p, h.index, l.index), 0));
        slp_loop_end(p, l, &s, &s);
        slp_store(p, r, h.index, 0, s);
        slp_loop_end(p, h, NULL, NULL);

        u = _slp_unroll_copies(p, p->vals[l.index].aux);
        /* (the same again, but foreseen, and then with those cycles lost) */
        if (k == 2)
            m.exits = 41;
        if (k == 3)
            m.enter = 25;
        _slp_arena_reset(&c->arena);
        x[k] = _slp_cost(p, &m, &c->arena);
        slp_clear(p);
    }

    if (u < 2 || !(x[0] >= 64 * (40.0 / u + 1)) || !(x[0] < 64 * 40) || !(x[2] >= 64 * (41.0 / u + 1))
            || !(x[1] >= 64 * (41.0 / u + 1 + m.miss[0]) - 1) || !(x[1] > x[2])
            || !(x[2] - x[0] < 64 * 2) || !(x[3] >= 64 * (41.0 / u + 1 + 25) - 1) || !(x[3] > x[2]))
        flint_throw(FLINT_TEST_FAIL, "inner loops: %f, %f, foreseen %f, entered %f\n", x[0], x[1], x[2], x[3]);
    gr_ctx_clear(ctx);
}

/* A loop that runs as often as said costs what one of that constant count does, but for one
 * said to run a few times, which is not unrolled, and one of which nothing is said as if
 * of 64. */
static void
_cost_expect(slp_compiler_t c, const slp_machine_struct * mach)
{
    static const int count[] = { 1, 7, 64, 1024 };
    gr_ctx_t ctx;
    int i, k;

    gr_ctx_init_limb(ctx);
    for (i = 0; i < 4; i++)
    {
        double x[3];

        for (k = 0; k < 3; k++)
        {
            slp_t p;
            slp_arr a;
            slp_val n;
            slp_loop l;

            slp_init(p, ctx);
            slp_fit_length(p, 10, 10, 0);
            a = slp_inplace(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            slp_arr_len(p, a, n);
            /* (what is said of a constant count is not used) */
            l = slp_loop_begin(p, (k == 0) ? slp_const_z64(p, count[i]) : n, 1, 1, 0, NULL);
            if (k == 1 || (k == 0 && i == 0))
                slp_loop_expect(p, l, (k == 1) ? count[i] : 100);
            n = slp_load(p, a, l.index, 0);
            slp_store(p, a, l.index, 0, slp_mul(p, n, n));
            slp_loop_end(p, l, NULL, NULL);
            _slp_arena_reset(&c->arena);
            x[k] = _slp_cost(p, mach, &c->arena);
            slp_clear(p);
        }
        if ((count[i] == 7 ? x[0] > x[1] : x[0] != x[1]) || (x[2] == x[0]) != (count[i] == 64))
            flint_throw(FLINT_TEST_FAIL, "%d iterations: %f, said %f, not said %f\n", count[i], x[0], x[1], x[2]);
    }
    gr_ctx_clear(ctx);
}

/* A batch of dot products of unknown length over Z/nZ on elements of 32 bits,
 * of w instances at once on the M4: whether it is done by vectors, which 4 lanes
 * fill, or if not, on limbs of 64 bits.  For 4 lanes, short ones are done by
 * vectors, and long ones, if said to be, by scalars. */
static void
_cost_dots(slp_compiler_t c, int w, double expect)
{
    static const ulong mod[2] = { 998244353, 65521 };
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0 };
    int i;

    slp_target_host(&t);
    t.arch = SLP_ARCH_ARM64;
    t.features = 0;
    t.model = SLP_MODEL_GENERIC;
    t.vector_bits = 0;
    memset(&opts, 0, sizeof(opts));
    opts.target = &t;

    for (i = 0; i < 2; i++)
    {
        gr_ctx_t ctx;
        slp_t p, q;
        slp_arr a, b;
        slp_val n, s;
        slp_loop l;
        slp_plan_t plan;
        slp_layout_t y;
        uint32_t zero = 0;
        slong v;
        int k, vec = 0;

        GR_MUST_SUCCEED(gr_ctx_init_nmod32(ctx, mod[i]));
        slp_init(p, ctx);
        slp_fit_length(p, 16, 32, 8);
        a = slp_input(p, SLP_MAIN);
        b = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, a, n);
        slp_arr_len(p, b, n);
        s = slp_const_main(p, &zero);
        l = slp_loop_begin(p, n, 1, 1, 1, &s);
        if (expect != 0)
            slp_loop_expect(p, l, expect);
        s = slp_load(p, a, l.index, 0);
        s = slp_fma(p, s, slp_load(p, b, l.index, 0), slp_loop_carried(l, 0));
        slp_loop_end(p, l, &s, &s);
        slp_return(p, s);

        slp_plan_init(plan, p, 1);
        for (k = 0; k < 2; k++)
        {
            if (slp_layout_native(y, SLP_MAIN, ctx, w) != SLP_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "dots: no layout\n");
            slp_plan_fix(plan, k, y);
        }
        slp_init(q, ctx);
        if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || slp_batch(q, p, plan) != SLP_SUCCESS)
            flint_throw(FLINT_TEST_FAIL, "dots: no batch\n");
        slp_compiler_optimize(c, q);
        if (_slp_compiler_widen(c, &t, 0) != SLP_SUCCESS)
            flint_throw(FLINT_TEST_FAIL, "dots: not widened\n");
        for (v = 0; v < c->work.nr_vals; v++)
            vec |= (c->work.vals[v].lanes > 1);
        if (vec != (w >= 4 && expect < 1000) || _slp_ctx_limb(c->work.ctx) != (vec ? 32 : 64))
            flint_throw(FLINT_TEST_FAIL, "dots of %d lanes modulo %wu, expecting %f: vectors %d, limbs of %d bits\n",
                    w, mod[i], expect, vec, _slp_ctx_limb(c->work.ctx));

        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        slp_plan_clear(plan);
        slp_clear(p);
        slp_clear(q);
        gr_ctx_clear(ctx);
    }
}

/* Vectors of 512 bits: only with AVX-512, and where asked for or, if nothing
 * is, on Golden Cove, and on Zen 4 at
 * twice the cost, where the units are what limits a program (butterflies). */
static void
_cost_512(slp_compiler_t c)
{
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    gr_ctx_t ctx;
    slp_t p, q;
    slp_plan_t plan;
    slp_layout_t l;
    double x[2];
    int k;

    memset(&t, 0, sizeof(t));
    opts.target = &t;
    t.arch = SLP_ARCH_X86_64;
    for (k = 0; k < 24; k++)
    {
        static const slp_model_t models[] = { SLP_MODEL_GOLDEN_COVE, SLP_MODEL_ZEN4, SLP_MODEL_GENERIC, SLP_MODEL_INTEL };
        const slp_machine_struct * mach;
        int evex = k % 2;

        t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | (evex ? SLP_X86_EVEX : 0);
        t.vector_bits = 256 * (k / 2 % 3);
        t.model = models[k / 6];
        if (_slp_x86_vec(&t) != ((evex && (t.vector_bits == 512
                            || (t.vector_bits == 0 && t.model == SLP_MODEL_GOLDEN_COVE))) ? 64 : 32))
            flint_throw(FLINT_ERROR, "vectors of %d bytes, %d bits asked for (%d, model %d)\n",
                    _slp_x86_vec(&t), t.vector_bits, evex, (int) t.model);

        /* (a blend of ymm registers is one instruction on AMD, three on Intel) */
        mach = _slp_backend(t.arch)->machine(&t);
        if (!evex && mach->vcost[SLP_OP_SEL][0].nr
                != ((t.model == SLP_MODEL_GOLDEN_COVE || t.model == SLP_MODEL_INTEL) ? 3 : 1))
            flint_throw(FLINT_ERROR, "costs without AVX-512, model %d\n", (int) t.model);
        /* (by top bits where there is no least of limbs of 64 bits, and a division of
           two limbs by one is no single instruction) */
        if (mach->signs != !evex || mach->cost[SLP_OP_UDIVREM_2BY1][0].nr < 10)
            flint_throw(FLINT_ERROR, "costs of limbs of 64 bits, model %d\n", (int) t.model);
    }

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    slp_init(p, ctx);
    _cost_program(p, 4, 32);
    slp_plan_init(plan, p, 1);
    GR_MUST_SUCCEED(slp_layout_native(l, SLP_MAIN, ctx, 8));
    slp_plan_fix(plan, 0, l);
    slp_init(q, ctx);
    if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || slp_batch(q, p, plan) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "512 bits: no batch\n");
    _slp_compiler_optimize(c, q, 0);
    if (_slp_compiler_widen(c, &t, 0) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "512 bits: not widened\n");
    for (k = 0; k < 2; k++)
    {
        t.model = k ? SLP_MODEL_ZEN4 : SLP_MODEL_GENERIC;
        _slp_arena_reset(&c->arena);
        x[k] = _slp_cost(&c->work, _slp_backend(t.arch)->machine(&t), &c->arena);
    }
    if (!(x[1] > 1.5 * x[0] && x[1] < 2.01 * x[0]))
        flint_throw(FLINT_ERROR, "512 bits: costs %f and %f\n", x[0], x[1]);

    slp_clear(q);
    slp_plan_clear(plan);
    slp_clear(p);
    gr_ctx_clear(ctx);

    /* a compare with 2^63 for a select alone takes nothing, if that goes by top bits */
    {
        slp_machine_struct m = *_slp_backend(t.arch)->machine(NULL);
        ulong top = UWORD(1) << 63;
        slp_arr a;
        slp_val i, v[4];

        slp_init(p, c->limb);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 32));
        slp_fit_length(p, 40, 40, 0);
        i = slp_const_z64(p, 0);
        for (k = 0; k < 4; k++)
            v[k] = slp_load_lanes(p, a, i, 4 * k, 4);
        for (k = 0; k < 4; k++)
            slp_store(p, a, i, 4 * k, slp_sel(p, slp_lt(p, v[k], slp_broadcast(p, slp_const_main(p, &top), 4)),
                        v[(k + 1) % 4], v[k]));
        for (k = 0; k < 2; k++)
        {
            m.signs = k;
            _slp_arena_reset(&c->arena);
            x[k] = _slp_cost(p, &m, &c->arena);
        }
        if (!(x[1] < 0.8 * x[0]))
            flint_throw(FLINT_ERROR, "selects by top bits: costs %f and %f\n", x[0], x[1]);
        slp_clear(p);
    }
}

/* Loops of nr sums by MADD52LO and MADD52HI: an iteration takes the 4 cycles of one, or
 * what the units take, two of which do them; on Zen 4, those of 512 bits at half the
 * rate. */
static void
_cost_madds(slp_compiler_t c)
{
    slp_target_struct t;
    int k, nr, j;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_EVEX | SLP_X86_AVX512IFMA;
    for (k = 0; k < 4; k++)
        for (nr = 2; nr <= 16; nr += 7)
        {
            int zmm = k % 2, w = zmm ? 8 : 4;
            double x, want;
            slp_val i, a, b, v[16];
            slp_arr z;
            slp_loop l;
            slp_t p;

            t.vector_bits = zmm ? 512 : 256;
            t.model = (k / 2) ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_ZEN4;
            if (_slp_backend(t.arch)->lanes(&t, 0, 64, SLP_OP_MADD52HI) != w)
                flint_throw(FLINT_ERROR, "madd52: not on %d lanes\n", w);

            slp_init(p, c->limb);
            z = slp_inplace(p, SLP_MAIN);
            slp_arr_len(p, z, slp_const_z64(p, 18 * w));
            i = slp_const_z64(p, 0);
            a = slp_const_z64(p, 1000);
            slp_fit_length(p, 60, 80, 40);
            for (j = 0; j < nr; j++)
                v[j] = slp_load_lanes(p, z, i, j * w, w);
            l = slp_loop_begin(p, a, 1000, 1, nr, v);
            a = slp_load_lanes(p, z, i, 16 * w, w);
            b = slp_load_lanes(p, z, i, 17 * w, w);
            for (j = 0; j < nr; j++)
                v[j] = (j % 2) ? _slp_madd52hi(p, a, b, slp_loop_carried(l, j)) : _slp_madd52lo(p, a, b, slp_loop_carried(l, j));
            slp_loop_end(p, l, v, v);
            for (j = 0; j < nr; j++)
                slp_store(p, z, i, j * w, v[j]);

            _slp_arena_reset(&c->arena);
            x = _slp_cost(p, _slp_backend(t.arch)->machine(&t), &c->arena) / 1000;
            want = FLINT_MAX(4, (k == 1) ? nr : nr / 2.0);
            if (x < 0.9 * want || x > 1.1 * want)
                flint_throw(FLINT_ERROR, "madd52: %d sums of %d lanes, model %d: %f cycles, not %f\n",
                        nr, w, (int) t.model, x, want);
            slp_clear(p);
        }
}

/* A loop s = s + a on vectors of limbs of 64 bits, the carries counted, without
 * AVX-512: the sum does not wait for the carry out, that takes a compare, but if
 * that goes into the next sum, it does. */
static void
_cost_carries(slp_compiler_t c)
{
    slp_target_struct t;
    int k, in;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2;
    for (k = 0; k < 2; k++)
        for (in = 0; in < 2; in++)
        {
            const slp_machine_struct * mach;
            slp_val i, a, zero, no, v[3];
            slp_arr z;
            slp_loop l;
            slp_t p;
            double x;

            t.model = k ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_ZEN4;
            mach = _slp_backend(t.arch)->machine(&t);
            slp_init(p, c->limb);
            slp_fit_length(p, 60, 80, 40);
            z = slp_inplace(p, SLP_MAIN);
            slp_arr_len(p, z, slp_const_z64(p, 16));
            i = slp_const_z64(p, 0);
            zero = slp_broadcast(p, slp_const_main(p, (ulong []) { 0 }), 4);
            no = slp_broadcast(p, slp_const_carry(p, 0), 4);
            v[0] = slp_load_lanes(p, z, i, 0, 4);
            v[1] = zero;
            v[2] = no;
            l = slp_loop_begin(p, slp_const_z64(p, 1000), 1000, 1, 2 + in, v);
            a = slp_load_lanes(p, z, i, 4, 4);
            slp_adc(p, v, v + 2, slp_loop_carried(l, 0), a, in ? slp_loop_carried(l, 2) : no);
            slp_adc(p, v + 1, &a, slp_loop_carried(l, 1), zero, v[2]);
            slp_loop_end(p, l, v, v);
            slp_store(p, z, i, 8, v[0]);
            slp_store(p, z, i, 12, v[1]);

            _slp_arena_reset(&c->arena);
            x = _slp_cost(p, mach, &c->arena) / 1000;
            if (in ? x < mach->vcost64[SLP_OP_LT].latency : x > 3)
                flint_throw(FLINT_ERROR, "carries: model %d, carry in %d: %f cycles\n", (int) t.model, in, x);
            slp_clear(p);
        }
}

/* Vectors of the lanes of a register put together from limbs: at once, an op less than
 * there are lanes, and not a few for each; and a move more for each limb that is not
 * loaded for it alone.  And a loop with more pointers than registers takes the loads and
 * stores of those over, that one with fewer does not. */
static void
_cost_gathers(slp_compiler_t c)
{
    slp_target_struct t;
    int m, k, j, n;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2;
    for (m = 0; m < 2; m++)
    {
        slp_machine_struct mach;
        double x[3], y[2];

        t.model = m ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_ZEN4;
        for (k = 0; k < 3; k++)
        {
            slp_val i, r, s;
            slp_arr a, b;
            slp_t p;

            mach = *_slp_backend(t.arch)->machine(&t);
            if (!mach.gather)
                flint_throw(FLINT_ERROR, "gathers: model %d\n", (int) t.model);
            mach.gather = (k != 0);
            slp_init(p, c->limb);
            slp_fit_length(p, 120, 120, 20);
            a = slp_input(p, SLP_MAIN);
            b = slp_output(p, SLP_MAIN);
            slp_arr_len(p, a, slp_const_z64(p, 32));
            slp_arr_len(p, b, slp_const_z64(p, 32));
            i = slp_const_z64(p, 0);
            for (n = 0; n < 8; n++)
            {
                for (j = 0; j < 4; j++)
                {
                    s = slp_load(p, a, i, 4 * j + n);
                    /* (used as a word too) */
                    if (k == 2)
                        s = slp_add(p, s, s);
                    r = (j == 0) ? slp_broadcast(p, s, 4) : slp_insert(p, r, j, s);
                }
                slp_store(p, b, i, 4 * n, r);
            }
            _slp_arena_reset(&c->arena);
            x[k] = _slp_cost(p, &mach, &c->arena);
            slp_clear(p);
        }
        if (!(x[1] < 0.75 * x[0] && x[2] > 1.2 * x[1]))
            flint_throw(FLINT_ERROR, "gathers: model %d: %f one by one, %f at once, %f with moves\n",
                    (int) t.model, x[0], x[1], x[2]);

        /* loops of 6 or 24 loads, each at an index of its own */
        for (k = 0; k < 2; k++)
        {
            int nr = k ? 24 : 6;
            slp_val s, i, v[24];
            slp_arr a;
            slp_loop l;
            slp_t p;
            double z[2];

            for (j = 0; j < 2; j++)
            {
                mach = *_slp_backend(t.arch)->machine(&t);
                mach.gather = j;
                slp_init(p, c->limb);
                slp_fit_length(p, 200, 200, 20);
                a = slp_input(p, SLP_MAIN);
                slp_arr_len(p, a, slp_const_z64(p, 100000));
                s = slp_const_main(p, (ulong []) { 0 });
                l = slp_loop_begin(p, slp_const_z64(p, 1000), 1000, 1, 1, &s);
                for (n = 0; n < nr; n++)
                {
                    i = slp_add(p, l.index, slp_const_z64(p, 1000 * n));
                    v[n] = slp_load(p, a, i, 0);
                }
                /* (by pairs, as a chain of them would take the time) */
                for (n = 1; n < nr; n *= 2)
                    for (i = 0; (slong) i + n < nr; i += 2 * n)
                        v[i] = slp_xor(p, v[i], v[i + n]);
                s = slp_xor(p, slp_loop_carried(l, 0), v[0]);
                slp_loop_end(p, l, &s, &s);
                slp_return(p, s);
                _slp_arena_reset(&c->arena);
                z[j] = _slp_cost(p, &mach, &c->arena) / 1000;
                slp_clear(p);
            }
            y[k] = z[1] - z[0];
        }
        if (y[0] != 0 || y[1] < 1)
            flint_throw(FLINT_ERROR, "pointers: model %d: %f more for 6, %f for 24\n", (int) t.model, y[0], y[1]);
    }
}

/* What loops of words take on x86-64 besides their ops: a step of each pointer, once for
 * all copies of a body that is unrolled later; three instructions for each condition
 * that is kept as other flags are written before a SEL reads it, but not over floats; and
 * more for each instruction if there are more than the instruction cache holds.  And a
 * full product is two instructions. */
static void
_cost_steps(slp_compiler_t c)
{
    slp_target_struct t;
    slp_machine_struct mach;
    double x[4][2];
    int m, k, j, n;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2;
    for (m = 0; m < 2; m++)
    {
        t.model = m ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_ZEN4;
        if (_slp_backend(t.arch)->machine(&t)->cost[SLP_OP_MULFULL][0].nr != 2)
            flint_throw(FLINT_ERROR, "full products: model %d\n", (int) t.model);

        /* a load from each of 6 arrays, at the index of the loop, or at twice that (which
           is not unrolled); and two conditions apart, or at once */
        for (k = 0; k < 4; k++)
            for (j = 0; j < 2; j++)
            {
                slp_arr a[6];
                slp_val i, s, u[2], v[2], z[2], cy[2];
                slp_loop l;
                slp_t p;

                mach = *_slp_backend(t.arch)->machine(&t);
                /* (but for issuing them, nothing takes long) */
                mach.issue = 1;
                if (k < 2)
                    mach.pointers = j ? 2 : 0;
                else
                    mach.saved = j ? 3 : 0;
                slp_init(p, c->limb);
                slp_fit_length(p, 60, 60, 20);
                for (n = 0; n < 6; n++)
                {
                    a[n] = (n == 0) ? slp_inplace(p, SLP_MAIN) : slp_input(p, SLP_MAIN);
                    slp_arr_len(p, a[n], slp_const_z64(p, 2000));
                }
                l = slp_loop_begin(p, slp_const_z64(p, 1000), 1000, 1, 0, NULL);
                i = l.index;
                if (k < 2)
                {
                    if (k == 1)
                        i = slp_mul_2exp(p, i, slp_const_z64(p, 1));
                    s = slp_load(p, a[0], i, 0);
                    for (n = 1; n < 6; n++)
                        s = slp_load(p, a[n], i, 0);
                }
                else
                {
                    for (n = 0; n < 2; n++)
                    {
                        u[n] = slp_load(p, a[0], i, n);
                        v[n] = slp_load(p, a[1], i, n);
                    }
                    for (n = 0; n < 2; n++)
                    {
                        slp_sbb(p, &z[n], &cy[n], u[n], v[n], slp_const_carry(p, 0));
                        if (k == 2)
                            z[n] = slp_sel(p, cy[n], u[n], z[n]);
                    }
                    for (n = 0; n < 2 && k == 3; n++)
                        z[n] = slp_sel(p, cy[n], u[n], z[n]);
                    s = slp_xor(p, z[0], z[1]);
                }
                slp_store(p, a[0], i, 0, s);
                slp_loop_end(p, l, NULL, NULL);
                _slp_arena_reset(&c->arena);
                x[k][j] = _slp_cost(p, &mach, &c->arena) / 1000;
                slp_clear(p);
            }
        /* (6 pointers, of which the unrolled loop has 4 copies or 2 share a step; and the
           first of two conditions is kept) */
        if (!(fabs(x[1][1] - x[1][0] - 6) < 0.1 && x[0][1] - x[0][0] > 1.4 && x[0][1] - x[0][0] < 3.1))
            flint_throw(FLINT_ERROR, "steps: model %d: %f and %f\n", (int) t.model,
                    x[0][1] - x[0][0], x[1][1] - x[1][0]);
        if (!(x[2][1] == x[2][0] && fabs(x[3][1] - x[3][0] - 3) < 0.1))
            flint_throw(FLINT_ERROR, "conditions kept: model %d: %f and %f\n", (int) t.model,
                    x[2][1] - x[2][0], x[3][1] - x[3][0]);
    }

    /* x - y where x is still needed after it takes a copy of x, and so does 5 - y; and a
       fact takes nothing (on a machine of an instruction a cycle) */
    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.model = SLP_MODEL_GOLDEN_COVE;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2;
    for (k = 0; k < 4; k++)
    {
        slp_arr a;
        slp_val i, u, v, z, cy;
        slp_loop l;
        slp_t p;

        mach = *_slp_backend(t.arch)->machine(&t);
        mach.issue = 1;
        mach.pointers = 0;
        slp_init(p, c->limb);
        slp_fit_length(p, 30, 30, 10);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 4000));
        l = slp_loop_begin(p, slp_const_z64(p, 1000), 1000, 1, 0, NULL);
        i = slp_mul_2exp(p, l.index, slp_const_z64(p, 1));
        u = (k == 2) ? slp_const_main(p, (ulong []) { 5 }) : slp_load(p, a, i, 0);
        v = slp_load(p, a, i, 1);
        slp_sbb(p, &z, &cy, u, v, slp_const_carry(p, 0));
        if (k == 3)
            slp_assume(p, slp_not(p, cy));
        slp_store(p, a, i, 0, z);
        slp_store(p, a, i, 1, (k == 1) ? u : z);
        slp_loop_end(p, l, NULL, NULL);
        _slp_arena_reset(&c->arena);
        x[k][0] = _slp_cost(p, &mach, &c->arena) / 1000;
        slp_clear(p);
    }
    /* (5 - y has a load less) */
    if (!(fabs(x[1][0] - x[0][0] - 1) < 0.1 && fabs(x[2][0] - x[0][0]) < 0.1 && x[3][0] == x[0][0]))
        flint_throw(FLINT_ERROR, "copies and facts: %f, copied %f, of a constant %f, with a fact %f\n",
                x[0][0], x[1][0], x[2][0], x[3][0]);

    /* two conditions of doubles at once, which are masks: nothing is kept */
    for (j = 0; j < 2; j++)
    {
        gr_ctx_t ctx;
        slp_val u[3], cy[2];
        slp_arr a;
        slp_t p;

        mach = *_slp_backend(t.arch)->machine(&t);
        mach.issue = 1;
        mach.saved = j ? 3 : 0;
        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(p, ctx);
        slp_fit_length(p, 20, 20, 20);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 3));
        for (n = 0; n < 3; n++)
            u[n] = slp_load(p, a, slp_const_z64(p, 0), n);
        for (n = 0; n < 2; n++)
            cy[n] = slp_lt(p, u[n], u[n + 1]);
        for (n = 0; n < 2; n++)
            slp_store(p, a, slp_const_z64(p, 0), n, slp_sel(p, cy[n], u[n], u[n + 1]));
        _slp_arena_reset(&c->arena);
        x[0][j] = _slp_cost(p, &mach, &c->arena);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }
    if (x[0][0] != x[0][1])
        flint_throw(FLINT_ERROR, "conditions of doubles: %f, %f with flags kept\n", x[0][0], x[0][1]);

    /* a short loop in a loop, which is not long for being run often */
    t.model = SLP_MODEL_ZEN4;
    for (j = 0; j < 2; j++)
    {
        slp_val s, i;
        slp_loop l, l2;
        slp_arr a;
        slp_t p;

        mach = *_slp_backend(t.arch)->machine(&t);
        if (j == 0)
            mach.body = 0;
        else
            mach.fetch = 10;
        slp_init(p, c->limb);
        slp_fit_length(p, 30, 30, 20);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 5000));
        i = slp_const_z64(p, 0);
        l = slp_loop_begin(p, slp_const_z64(p, 100), 100, 1, 0, NULL);
        s = slp_load(p, a, l.index, 0);
        l2 = slp_loop_begin(p, slp_const_z64(p, 5000), 5000, 1, 1, &s);
        s = slp_xor(p, slp_loop_carried(l2, 0), slp_load(p, a, l2.index, 0));
        slp_loop_end(p, l2, &s, &s);
        slp_store(p, a, i, 0, s);
        slp_loop_end(p, l, NULL, NULL);
        _slp_arena_reset(&c->arena);
        x[0][j] = _slp_cost(p, &mach, &c->arena);
        slp_clear(p);
    }
    if (x[0][0] != x[0][1])
        flint_throw(FLINT_ERROR, "a loop in a loop: %f, %f as if it were long\n", x[0][0], x[0][1]);

    /* loops of 1000, 4000 and 8000 sums, on Zen 4 */
    for (k = 0; k < 3; k++)
    {
        int nr = (k == 0) ? 1000 : 4000 * k;
        slp_val v[8];
        slp_loop l;
        slp_arr a;
        slp_t p;

        mach = *_slp_backend(t.arch)->machine(&t);
        slp_init(p, c->limb);
        slp_fit_length(p, nr + 40, nr + 40, 20);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 2000));
        l = slp_loop_begin(p, slp_const_z64(p, 1000), 1000, 1, 0, NULL);
        for (n = 0; n < 8; n++)
            v[n] = slp_load(p, a, l.index, n);
        for (n = 0; n < nr; n++)
            v[n % 8] = slp_add(p, v[n % 8], v[(n + 3) % 8]);
        for (n = 0; n < 8; n++)
            slp_store(p, a, l.index, n, v[n]);
        slp_loop_end(p, l, NULL, NULL);
        _slp_arena_reset(&c->arena);
        x[0][k % 2] = _slp_cost(p, &mach, &c->arena) / 1000 / nr;
        if (k == 0)
            x[1][0] = x[0][0];
        slp_clear(p);
        if (k != 0 && (k == 1 ? !(x[0][1] < 1.1 * x[1][0]) : !(x[0][0] > 1.2 * x[1][0])))
            flint_throw(FLINT_ERROR, "a loop of %d sums: %f each, of 1000: %f\n", nr, x[0][k % 2], x[1][0]);
    }
}

/* A call takes as long as call jumps: on top of those of a loop, but not of what else
 * it does, if that is less, or if that is what takes the time.  What goes before a loop
 * counts in a call, if it is unrolled. */
static void
_cost_call(slp_compiler_t c, int trips, int call, int mul, int issue)
{
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_machine_struct m;
    gr_ctx_t ctx;
    slp_t p;
    slp_arr a;
    slp_loop l;
    slp_val x;
    double y[2], z[2][2];
    slong k;
    /* (a load, a mul, a store and the end of the loop) */
    int body = FLINT_MAX(mul, (issue == 1) ? 4 : 1);

    memset(cost, 0, sizeof(cost));
    memset(&m, 0, sizeof(m));
    m.issue = (uint8_t) issue;
    m.nr_regs = m.nr_fregs = 30;
    m.window = 1000000;
    m.call = (uint8_t) call;
    m.cost = (const slp_op_cost_struct (*)[3]) cost;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = 1;
        m.rest[k].units = 0xfffffffe;
        cost[SLP_OP_MUL][k].nr = 1;
        cost[SLP_OP_MUL][k].use = (uint8_t) mul;
        cost[SLP_OP_MUL][k].units = 1;
    }

    gr_ctx_init_limb(ctx);
    slp_init(p, ctx);
    slp_fit_length(p, 10, 10, 0);
    a = slp_inplace(p, SLP_MAIN);
    slp_arr_len(p, a, slp_const_z64(p, trips));
    l = slp_loop_begin(p, slp_const_z64(p, trips), 1, 1, 0, NULL);
    x = slp_load(p, a, l.index, 0);
    slp_store(p, a, l.index, 0, slp_mul(p, x, x));
    slp_loop_end(p, l, NULL, NULL);

    /* unrolled, and not */
    for (k = 0; k < 2; k++)
    {
        if (k == 1)
            slp_loop_expect(p, l, 1);
        m.enter = 0;
        _slp_arena_reset(&c->arena);
        z[k][0] = _slp_call_cost(p, &m, &c->arena);
        /* (more than all else takes) */
        m.enter = 1000;
        _slp_arena_reset(&c->arena);
        z[k][1] = _slp_call_cost(p, &m, &c->arena);
    }
    if (z[1][1] != z[1][0] || (trips >= 8 && !(z[0][1] > z[0][0])))
        flint_throw(FLINT_TEST_FAIL, "%d iterations: a call of %f, %f with what goes before, not unrolled %f, %f\n",
                trips, z[0][0], z[0][1], z[1][0], z[1][1]);

    _slp_arena_reset(&c->arena);
    y[0] = _slp_cost(p, &m, &c->arena);
    _slp_arena_reset(&c->arena);
    y[1] = _slp_call_cost(p, &m, &c->arena);
    if (y[0] != body * trips || y[1] != FLINT_MAX(call + trips, body * trips))
        flint_throw(FLINT_TEST_FAIL, "%d iterations of %d cycles: cost %f, and %f with a call of %d\n",
                trips, body, y[0], y[1], call);
    slp_clear(p);
    gr_ctx_clear(ctx);
}

/* MINs and MAXs of floats, scalars and vectors, with any flags, on a machine where they
 * take 100 cycles of a unit, but where no NaNs nor signs of 0 matter 10 on scalars, 20
 * on vectors, or no less (alone = 0), and all else next to none. */
static void
_cost_minmax(slp_compiler_t c, int single, int alone, flint_rand_t state)
{
    slp_op_cost_struct cost[SLP_OP_COUNT][3];
    slp_machine_struct m;
    gr_ctx_t ctx;
    slp_t p;
    slp_val x[2], y[2];
    double want = 0, got;
    slong k, n = 1 + n_randint(state, 20);

    memset(cost, 0, sizeof(cost));
    memset(&m, 0, sizeof(m));
    m.issue = 255;
    m.nr_regs = m.nr_fregs = 60;
    m.window = 1000000;
    m.cost = (const slp_op_cost_struct (*)[3]) cost;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = 1;
        m.rest[k].units = 0xfffffffe;
        cost[SLP_OP_MIN][k].nr = 3;
        cost[SLP_OP_MIN][k].use = 100;
        cost[SLP_OP_MIN][k].units = 1;
        cost[SLP_OP_MAX][k] = cost[SLP_OP_MIN][k];
    }
    for (k = 0; k < 2 && alone; k++)
    {
        m.minmax[k].nr = 1;
        m.minmax[k].use = (uint8_t) (10 * (k + 1));
        m.minmax[k].units = 1;
    }

    if (single) gr_ctx_init_ffloat(ctx);
    else GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    slp_init(p, ctx);
    slp_fit_length(p, 40, 40, 0);
    x[0] = slp_scalar(p, SLP_MAIN);
    y[0] = slp_scalar(p, SLP_MAIN);
    x[1] = slp_broadcast(p, x[0], 4);
    y[1] = slp_broadcast(p, y[0], 4);
    for (k = 0; k < n; k++)
    {
        int v = n_randint(state, 2), f = 2 * n_randint(state, 4);

        if (n_randint(state, 2)) slp_min(p, x[v], y[v]);
        else slp_max(p, x[v], y[v]);
        p->ins[p->nr_ins - 1].flags = f;
        want += (alone && f == (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS)) ? 10 * (v + 1) : 100;
    }

    _slp_arena_reset(&c->arena);
    got = _slp_cost(p, &m, &c->arena);
    if (got != want)
    {
        slp_print(p);
        flint_throw(FLINT_TEST_FAIL, "min and max: cost %f, expected %f\n", got, want);
    }
    slp_clear(p);
    gr_ctx_clear(ctx);
}

/* The arms to be run only if a lane takes them: those that are long.  One of
 * nr divisions, and an else arm of an add, in floats, for the target t. */
static void
_cost_guards(slp_compiler_t c, const slp_target_struct * t)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    uint8_t lanes[SLP_OP_COUNT], * guard;
    gr_ctx_t ctx;
    int nr, mark, last = 0, k, hint;
    /* (what is said of the if, or 0) */
    static const double prob[] = { 0, 0.01, 0.5, 0.99 };

    gr_ctx_init_ffloat(ctx);
    for (k = 0; k < SLP_OP_COUNT; k++)
        lanes[k] = (uint8_t) B->lanes(t, 32, 0, (slp_op_t) k);

    for (hint = 0; hint < 4; hint++)
    for (mark = 1; mark >= 0; mark--)
        for (nr = 0; nr <= 64; nr += 4)
        {
            slp_t p;
            slp_arr r, a;
            slp_val n, w, i, x, y, z;
            slp_loop l, m;
            slp_cond f;
            slong ix, any = 0, kept = 0;
            int then = -1, els = -1, other = 0;

            slp_init(p, ctx);
            slp_fit_length(p, 90, 90, 10);
            r = slp_output(p, SLP_MAIN);
            a = slp_input(p, SLP_MAIN);
            n = slp_scalar(p, SLP_Z64);
            w = slp_const_z64(p, 16);
            slp_arr_len(p, r, slp_const_z64(p, 1600));
            slp_arr_len(p, a, slp_const_z64(p, 1600));
            l = slp_loop_begin(p, n, 0, 1, 0, NULL);
            m = slp_loop_begin(p, w, 0, 1, 0, NULL);
            if (mark)
                slp_loop_independent(p, m);
            i = slp_add(p, slp_mul(p, slp_loop_index(l), w), slp_loop_index(m));
            x = slp_load(p, a, i, 0);
            y = slp_mul(p, x, x);
            f = slp_if(p, slp_lt(p, x, y), 1);
            if (hint != 0)
                slp_if_prob(p, f, prob[hint]);
            z = slp_mul(p, x, y);
            for (k = 0; k < nr; k++)
                z = slp_div(p, z, x);
            slp_else(p, f, &z);
            z = slp_add(p, x, y);
            slp_fi(p, f, &z, &z);
            slp_store(p, r, i, 0, z);
            slp_loop_end(p, m, NULL, NULL);
            slp_loop_end(p, l, NULL, NULL);
            if (slp_verify(NULL, p) != SLP_SUCCESS)
                flint_throw(FLINT_TEST_FAIL, "guards: not valid\n");

            _slp_arena_reset(&c->arena);
            guard = _slp_arena_alloc(&c->arena, p->nr_ins);
            _slp_guards(guard, p, B->machine(t), lanes, &c->arena);
            for (ix = 0; ix < p->nr_ins; ix++)
                if (p->ins[ix].op == SLP_OP_IF) then = guard[ix];
                else if (p->ins[ix].op == SLP_OP_ELSE) els = guard[ix];
                else other |= guard[ix];
            if (els != 0 || other != 0 || (mark ? nr > 0 && (then != 0) < (last != 0) : then != 0)
                    || (mark && nr == 0 && then != 0) || (mark && nr == 64 && (then != 0) != (hint < 2))
                    || (mark && nr == 64 && hint == 1 && (then < 256 * 0.1 || then > 256 * 0.2)))
                flint_throw(FLINT_TEST_FAIL, "guards: %d divisions: %d, %d, %d\n", nr, then, els, other);
            last = then;

            /* (an arm that half of the lanes take is nearly always run) */
            if (then && hint != 1)
            {
                double x[2];

                for (k = 0; k < 2; k++)
                {
                    slp_t q, s;

                    slp_init(q, ctx);
                    slp_init(s, ctx);
                    if (_slp_widen(q, p, k ? guard : NULL, lanes[SLP_OP_BROADCAST], 0, &c->arena) != 1
                            || _slp_split(s, q, lanes, &c->arena) != SLP_SUCCESS)
                        flint_throw(FLINT_TEST_FAIL, "guards: not widened\n");
                    x[k] = _slp_cost(s, B->machine(t), &c->arena);
                    slp_clear(q);
                    slp_clear(s);
                }
                if (x[1] < 0.9 * x[0] || x[1] > 1.2 * x[0])
                    flint_throw(FLINT_TEST_FAIL, "guards: %d divisions: %f, not %f\n", nr, x[1], x[0]);
            }

            /* and compiled so */
            if (mark)
            {
                slp_compiler_optimize(c, p);
                if (_slp_compiler_widen(c, t, 0) != SLP_SUCCESS)
                    flint_throw(FLINT_TEST_FAIL, "guards: not split\n");
                for (ix = 0; ix < c->work.nr_ins; ix++)
                {
                    any += (c->work.ins[ix].op == SLP_OP_ANY);
                    if (c->work.ins[ix].op == SLP_OP_IF)
                        kept = c->work.ins[ix].flags;
                }
                /* (the if is one by the ANY, or if not widened as it was) */
                if (kept != ((any != 0) ? then : (hint == 0 || kept == 0) ? 0 : (int) (256 * prob[hint] + 0.5)))
                    flint_throw(FLINT_TEST_FAIL, "guards: %d divisions: said %wd, not %d\n", nr, kept, then);
                if (hint == 0 && any != (then != 0))
                    flint_throw(FLINT_TEST_FAIL, "guards: %d divisions: %wd of %d\n", nr, any, then);
                _slp_reset(&c->work, c->limb);
                _slp_reset(&c->tmp, c->limb);
            }
            slp_clear(p);
        }

    gr_ctx_clear(ctx);
}

/* The size of vectors that slp_plan takes: the one it is told, or if that is
 * left open, on Zen 4, 512 bits unless their estimate is higher by a tenth;
 * with the lanes that go with it. */
static void
_cost_widths(slp_compiler_t c)
{
    static const slp_model_t models[] = { SLP_MODEL_ZEN4, SLP_MODEL_GOLDEN_COVE, SLP_MODEL_GENERIC };
    gr_ctx_t ctx;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    slong nr[2] = { 0, 0 };
    int i, kind, fix, b;

    memset(&t, 0, sizeof(t));
    opts.target = &t;
    t.arch = SLP_ARCH_X86_64;
    for (i = 0; i < 6; i++)
        for (kind = 0; kind < COST_KINDS; kind++)
            for (fix = 0; fix < 3; fix++)
            {
                slp_t p;
                slp_layout_t l;
                slp_plan_t plan;
                int lanes[3], bits[3], known = (i == 0), w = (fix == 2) ? 16 : 1;

                t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | ((i % 2 == 0) ? SLP_X86_EVEX : 0);
                t.model = models[i / 2];
                GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
                slp_init(p, ctx);
                _cost_program(p, kind, 32);
                slp_plan_init(plan, p, 1);
                if (fix != 0)
                {
                    GR_MUST_SUCCEED(slp_layout_native(l, SLP_MAIN, ctx, w));
                    slp_plan_fix(plan, 0, l);
                }
                /* (0 last, and planned again, to see that nothing is left of
                   the plans before) */
                for (b = 2; b >= 0; b--)
                {
                    t.vector_bits = 256 * b;
                    if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS)
                        flint_throw(FLINT_ERROR, "widths: no plan\n");
                    lanes[b] = plan->lanes;
                    bits[b] = plan->target.vector_bits;
                    if (t.vector_bits != 256 * b || (b != 0 && bits[b] != 256 * b) || (fix != 0 && lanes[b] != w))
                        flint_throw(FLINT_ERROR, "widths: %d lanes of %d bits, not %d\n", lanes[b], bits[b], 256 * b);
                }

                if (!known || fix == 1)
                {
                    if (bits[0] != 0)
                        flint_throw(FLINT_ERROR, "widths: %d bits chosen (%d)\n", bits[0], i);
                }
                else
                {
                    double x[2];

                    if ((bits[0] != 256 && bits[0] != 512) || lanes[0] != lanes[bits[0] / 256])
                        flint_throw(FLINT_ERROR, "widths: %d lanes of %d bits\n", lanes[0], bits[0]);
                    nr[bits[0] / 512]++;
                    for (b = 1; b <= 2; b++)
                    {
                        slp_t q;
                        slong k;

                        plan->lanes = lanes[b];
                        plan->target.vector_bits = 256 * b;
                        if (fix == 0)
                            for (k = 0; k < plan->nr_args; k++)
                                if (!plan->args[k].shared)
                                    GR_MUST_SUCCEED(slp_layout_native(plan->args + k, SLP_MAIN, ctx, lanes[b]));
                        slp_init(q, ctx);
                        if (slp_batch(q, p, plan) != SLP_SUCCESS)
                            flint_throw(FLINT_ERROR, "widths: no batch\n");
                        _slp_compiler_optimize(c, q, 0);
                        if (_slp_compiler_widen(c, &plan->target, 0) != SLP_SUCCESS)
                            flint_throw(FLINT_ERROR, "widths: not widened\n");
                        _slp_arena_reset(&c->arena);
                        x[b - 1] = _slp_cost(&c->work, _slp_backend(t.arch)->machine(&plan->target), &c->arena) / lanes[b];
                        _slp_reset(&c->work, c->limb);
                        _slp_reset(&c->tmp, c->limb);
                        slp_clear(q);
                    }
                    if ((bits[0] == 512) ? (x[1] > 1.11 * x[0]) : (x[1] < 1.09 * x[0]))
                        flint_throw(FLINT_ERROR, "widths: %d bits, for %f and %f\n", bits[0], x[0], x[1]);
                }
                slp_plan_clear(plan);
                slp_clear(p);
                gr_ctx_clear(ctx);
            }

    if (nr[0] == 0 || nr[1] == 0)
        flint_throw(FLINT_ERROR, "widths: %wd of 256 bits, %wd of 512\n", nr[0], nr[1]);
}

/* Programs on products of vectors of limbs of 32 bits, which x86-64 code keeps
 * as numbers of 64 bits where it can: the instructions counted, on a machine
 * that issues one a cycle, are those of the code, but for copies and
 * constants. */
static void
_cost_pairs(slp_compiler_t c, uint64_t features, int bits)
{
    int kind, w = bits / 32;

    for (kind = 0; kind < 12; kind++)
    {
        slp_target_struct t;
        slp_opts_struct opts = { NULL, 0 };
        slp_machine_struct mach;
        slp_code_t f;
        gr_ctx_t ctx;
        slp_t p;
        slp_arr a;
        slp_val i, x[4], q[2], r[2], s[2], cy, zero, y, y1;
        slp_loop l;
        uint32_t cst = 0;
        slong k, nr = 0, expect = 0;
        double cost;
        slp_op_cost_struct cost0[SLP_OP_COUNT][3], cost1[SLP_OP_COUNT][3];

        memset(&t, 0, sizeof(t));
        t.arch = SLP_ARCH_X86_64;
        t.features = features;
        t.vector_bits = bits;
        memset(&opts, 0, sizeof(opts));
        opts.target = &t;

        gr_ctx_init_uint(ctx, 32);
        slp_init(p, ctx);
        slp_fit_length(p, 60, 80, 20);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 100 * w));
        i = slp_const_z64(p, 0);
        cy = slp_broadcast(p, slp_const_carry(p, 0), w);
        zero = slp_broadcast(p, slp_const_main(p, &cst), w);
        cst = 998244353;
        y = slp_broadcast(p, slp_const_main(p, &cst), w);
        for (k = 0; k < 4; k++)
            x[k] = slp_load_lanes(p, a, i, (int32_t) (k * w), w);
        slp_mulfull(p, &q[0], &q[1], x[0], (kind == 1) ? y : (kind == 2) ? x[0] : x[1]);
        slp_mulfull(p, &r[0], &r[1], x[2], x[3]);

        /* 0 to 2: both halves of products; 3: the high ones; 4: a sum; 5: and
           reduced; 6: a factor of a product shifted out of it; 7: of a product
           and a limb; 8, 9: sums in a loop; 10: the low half of a sum as a
           factor; 11: as 6, of a sum reduced twice */
        s[0] = q[0];
        s[1] = q[1];
        if (kind >= 4)
        {
            if (kind == 7)
                r[0] = x[2], r[1] = zero;
            slp_adc(p, &s[0], &cy, q[0], r[0], cy);
            slp_adc(p, &s[1], &cy, q[1], r[1], cy);
            cy = slp_broadcast(p, slp_const_carry(p, 0), w);
        }
        if (kind == 5 || kind == 11)
            s[1] = slp_min(p, s[1], slp_sub(p, s[1], y));
        if (kind == 11)
        {
            cst = 7654321;
            s[1] = slp_min(p, s[1], slp_sub(p, s[1], slp_broadcast(p, slp_const_main(p, &cst), w)));
        }
        if (kind == 10)
            s[0] = slp_mulhi(p, s[0], y);
        if (kind == 6 || kind == 7 || kind == 11)
        {
            s[0] = slp_or(p, slp_mul_2exp(p, s[1], slp_const_z64(p, 4)), slp_div_2exp(p, s[0], slp_const_z64(p, 28)));
            s[1] = s[0] = slp_mulhi(p, s[0], y);
        }
        if (kind == 8 || kind == 9)
        {
            l = slp_loop_begin(p, slp_const_z64(p, 5), 5, 1, 2, s);
            y1 = slp_mul(p, slp_loop_index(l), slp_const_z64(p, w));
            slp_mulfull(p, &q[0], &q[1], slp_load_lanes(p, a, y1, 0, w), slp_load_lanes(p, a, y1, (int32_t) w, w));
            slp_adc(p, &q[0], &cy, slp_loop_carried(l, 0), q[0], cy);
            slp_adc(p, &q[1], &cy, slp_loop_carried(l, 1), q[1], cy);
            if (kind == 9)
                q[1] = slp_min(p, q[1], slp_sub(p, q[1], y));
            slp_loop_end(p, l, q, s);
        }
        if (kind != 3)
            slp_store(p, a, i, (int32_t) (4 * w), s[0]);
        slp_store(p, a, i, (int32_t) (5 * w), s[1]);
        if (kind < 4)
        {
            if (kind != 3)
                slp_store(p, a, i, (int32_t) (6 * w), r[0]);
            slp_store(p, a, i, (int32_t) (7 * w), r[1]);
        }

        slp_code_init(f);
        if (slp_compile(f, c, p, &opts) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "cost: pairs %d not compiled\n", kind);
        for (k = 0; k < c->mir.nr_ins; k++)
        {
            slp_mins_srcptr z = c->mir.ins + k;
            int in = 0;
            slong j;

            if (z->op < SLP_MIR_TARGET || z->vec == 0 || z->op == X86M_VBCAST || z->op == X86M_VZERO
                    || z->op == X86M_VONES)
                continue;
            /* (those of the loop each time) */
            for (j = k; j < c->mir.nr_ins && c->mir.ins[j].op != SLP_MIR_LABEL; j++)
                in |= (c->mir.ins[j].op == X86M_JCC);
            nr += in ? 5 : 1;
        }

        /* (in the loop an index and a branch each time, and the joins of what it leaves,
           which are not counted: four; nothing takes long but to issue; that the pointer moves
           on is not on vectors) */
        mach = *_slp_backend(SLP_ARCH_X86_64)->machine(&t);
        mach.issue = 1;
        mach.pointers = 0;
        memcpy(cost0, mach.cost, sizeof(cost0));
        memcpy(cost1, mach.vcost, sizeof(cost1));
        for (k = 0; k < SLP_OP_COUNT; k++)
            cost0[k][0].use = cost1[k][0].use = cost0[k][0].latency = cost1[k][0].latency = 0;
        mach.cost = (const slp_op_cost_struct (*)[3]) cost0;
        mach.vcost = (const slp_op_cost_struct (*)[3]) cost1;
        _slp_arena_reset(&c->arena);
        cost = _slp_cost(&c->work, &mach, &c->arena);
        for (k = 0; k < c->work.nr_ins; k++)
            expect -= 2 * (c->work.ins[k].op == SLP_OP_BROADCAST);
        expect += (slong) (cost + 0.5);
        if (kind == 8 || kind == 9)
            expect += 4 - 5 - 5;
        if (nr != expect)
        {
            slp_print(&c->work);
            _slp_mir_print(&c->mir);
            flint_throw(FLINT_ERROR, "cost: pairs %d, %d bits: %wd instructions, %wd counted\n", kind, bits, nr, expect);
        }
        slp_code_clear(f);
        slp_clear(p);
        /* (the ring is gone when c is used next) */
        _slp_reset(&c->work, c->limb);
        _slp_reset(&c->tmp, c->limb);
        gr_ctx_clear(ctx);
    }
}

/* A long chain in an arm that is said to be run seldom does not make what comes
 * after the if wait for it each time. */
static void
_cost_seldom(slp_compiler_t c, const slp_machine_struct * mach)
{
    double x[2];
    gr_ctx_t ctx;
    int often, k;

    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    for (often = 0; often < 2; often++)
    {
        slp_t p;
        slp_arr a;
        slp_val n, zero, s, t, y;
        slp_loop l;
        slp_cond f;

        slp_init(p, ctx);
        a = slp_inplace(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, a, n);
        zero = slp_const_z64(p, 0);
        slp_fit_length(p, 60, 60, 60);
        s = slp_load(p, a, zero, 0);
        l = slp_loop_begin(p, n, 1, 1, 1, &s);
        s = slp_loop_carried(l, 0);
        y = slp_load(p, a, slp_loop_index(l), 0);
        f = slp_if(p, slp_lt(p, y, s), 1);
        slp_if_prob(p, f, often ? 0.99 : 0.01);
        for (k = 0, t = s; k < 20; k++)
            t = slp_mul(p, t, y);
        slp_else(p, f, &t);
        slp_fi(p, f, &s, &t);
        slp_loop_end(p, l, &t, &t);
        slp_store(p, a, zero, 0, t);
        if (slp_verify(NULL, p) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "a chain in an arm: not valid\n");
        _slp_arena_reset(&c->arena);
        x[often] = _slp_cost(p, mach, &c->arena);
        slp_clear(p);
    }
    if (4 * x[0] > x[1])
        flint_throw(FLINT_ERROR, "a chain in an arm: %f if run seldom, %f if often\n", x[0], x[1]);
    gr_ctx_clear(ctx);
}

/* Loads and stores of vectors of limbs of 32 bits from and to elements of word bits:
 * by the table for those where it has them, else as of elements of 32. */
static void
_cost_narrow(slp_compiler_t c)
{
    static const int words[3] = { 32, 16, 8 };
    slp_op_cost_struct cost[SLP_OP_COUNT][3], narrow[4][2];
    slp_machine_struct m;
    int k, j, i, w, table;

    memset(cost, 0, sizeof(cost));
    memset(narrow, 0, sizeof(narrow));
    memset(&m, 0, sizeof(m));
    m.issue = 255;
    m.nr_regs = m.nr_fregs = 32;
    m.window = 1000000;
    m.cost = (const slp_op_cost_struct (*)[3]) cost;
    for (k = 0; k < 3; k++)
    {
        m.rest[k].nr = m.rest[k].use = 1;
        m.rest[k].units = 0xfffffffe;
    }
    /* (all others next to nothing) */
    for (k = 0; k < SLP_OP_COUNT; k++)
        if (_slp_narrow_op((slp_op_t) k) >= 0)
        {
            cost[k][0].nr = cost[k][0].units = 1;
            cost[k][0].use = 100;
            for (j = 0; j < 2; j++)
            {
                narrow[_slp_narrow_op((slp_op_t) k)][j] = cost[k][0];
                narrow[_slp_narrow_op((slp_op_t) k)][j].use = (uint8_t) (120 + 10 * j + 30 * _slp_narrow_op((slp_op_t) k));
            }
        }
    /* (a STORE_IF of bytes is not given) */
    narrow[3][1].nr = 0;

    for (table = 0; table < 2; table++)
        for (w = 0; w < 3; w++)
            for (k = 0; k < 5; k++)
            {
                gr_ctx_t ctx;
                slp_t p;
                slp_arr a;
                slp_val i0, n, f, v;
                double t, expect = 0;
                int lanes = (k == 4) ? 1 : 4, op[2];

                gr_ctx_init_uint(ctx, 32);
                slp_init(p, ctx);
                a = slp_inplace(p, SLP_MAIN);
                p->args[0].word = (uint8_t) ((w == 0) ? 0 : words[w]);
                n = slp_scalar(p, SLP_Z64);
                slp_arr_len(p, a, slp_const_z64(p, 100));
                i0 = slp_const_z64(p, 0);
                slp_fit_length(p, 10, 10, 10);
                f = slp_bits(p, n, 4);
                op[0] = (k & 1) && k < 4 ? 2 : 0;
                op[1] = (k & 2) ? 3 : 1;
                v = op[0] ? slp_load_if(p, a, i0, 0, f, lanes) : slp_load_lanes(p, a, i0, 0, lanes);
                if (op[1] == 3) slp_store_if(p, a, i0, 8, f, v);
                else slp_store(p, a, i0, 8, v);

                /* (not those of one lane) */
                for (i = 0; i < 2; i++)
                    expect += (table && w > 0 && lanes > 1 && narrow[op[i]][w - 1].nr != 0) ? narrow[op[i]][w - 1].use : 100;
                m.narrow = table ? (const slp_op_cost_struct (*)[2]) narrow : NULL;
                _slp_arena_reset(&c->arena);
                t = _slp_cost(p, &m, &c->arena);
                if (!(t > expect - 5 && t < expect + 5))
                    flint_throw(FLINT_ERROR, "elements of %d bits, %d lanes: ops %d and %d take %f, expected %f\n",
                            words[w], lanes, op[0], op[1], t, expect);
                slp_clear(p);
                gr_ctx_clear(ctx);
            }
}

/* Vectors loaded from elements of 16 bits (or 8), on the M4: as of 32 bits (or 16)
 * if only products of two of them read them. */
static void
_cost_halves(slp_compiler_t c)
{
    slp_target_struct t;
    slp_op_cost_struct narrow[4][2];
    slp_machine_struct m;
    int word, kind;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_ARM64;
    m = *_slp_backend(SLP_ARCH_ARM64)->machine(&t);
    if (!m.halves)
        flint_throw(FLINT_ERROR, "halves: not on the M4\n");
    /* (so that the cost says how many of each there are) */
    memset(narrow, 0, sizeof(narrow));
    narrow[0][0] = (slp_op_cost_struct) { 1, 50, 1, UINT32_C(1) << 30 };
    narrow[0][1] = (slp_op_cost_struct) { 1, 200, 1, UINT32_C(1) << 30 };
    m.narrow = (const slp_op_cost_struct (*)[2]) narrow;

    for (word = 8; word <= 16; word += 8)
        for (kind = 0; kind < 4; kind++)
        {
            gr_ctx_t ctx;
            slp_t p;
            slp_arr a, b;
            slp_val i0, len, x, y, z;
            /* how many of the two loads make words of their elements */
            int whole = (kind == 3) ? 2 : (kind == 2) ? 1 : 0;
            double e, u;

            gr_ctx_init_uint(ctx, 32);
            slp_init(p, ctx);
            a = slp_input(p, SLP_MAIN);
            b = slp_output(p, SLP_MAIN);
            p->args[0].word = (uint8_t) word;
            len = slp_const_z64(p, 100);
            slp_arr_len(p, a, len);
            slp_arr_len(p, b, len);
            i0 = slp_const_z64(p, 0);
            slp_fit_length(p, 20, 20, 5);
            x = slp_load_lanes(p, a, i0, 0, 4);
            y = slp_load_lanes(p, a, i0, 4, 4);
            if (kind == 0) z = slp_mul(p, x, y);
            else if (kind == 1) z = slp_fma(p, x, y, slp_sqr(p, x));
            /* (x is added as well) */
            else if (kind == 2) z = slp_fma(p, x, y, x);
            else z = slp_add(p, x, y);
            slp_store(p, b, i0, 0, z);
            e = (word == 8) ? 200 * whole + 50 * (2 - whole) : 50 * whole;
            _slp_arena_reset(&c->arena);
            u = _slp_cost(p, &m, &c->arena);
            if (!(u >= e && u <= e + 25))
                flint_throw(FLINT_ERROR, "halves: %d bits, kind %d: %f, expected %f\n", word, kind, u, e);
            slp_clear(p);
            gr_ctx_clear(ctx);
        }
}

/* A SEL of a vector or 0 takes what an AND does, less than others without AVX-512. */
static void
_cost_zero_arms(slp_compiler_t c)
{
    slp_target_struct t;
    const slp_machine_struct * mach;
    double x[2], zero = 0;
    gr_ctx_t ctx;
    int k;

    memset(&t, 0, sizeof(t));
    t.arch = SLP_ARCH_X86_64;
    t.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA;
    t.model = SLP_MODEL_INTEL;
    mach = _slp_backend(t.arch)->machine(&t);
    GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
    for (k = 0; k < 2; k++)
    {
        slp_t p;
        slp_arr a;
        slp_val i, m, u, v, z;
        slong j;

        slp_init(p, ctx);
        a = slp_inplace(p, SLP_MAIN);
        slp_arr_len(p, a, slp_const_z64(p, 100));
        i = slp_const_z64(p, 0);
        slp_fit_length(p, 60, 60, 0);
        z = slp_broadcast(p, slp_const_main(p, &zero), 4);
        u = slp_load_lanes(p, a, i, 0, 4);
        v = slp_load_lanes(p, a, i, 4, 4);
        for (j = 0; j < 20; j++)
        {
            m = slp_sel(p, slp_lt(p, u, v), v, k ? u : z);
            u = v;
            v = m;
        }
        slp_store(p, a, i, 0, v);
        _slp_arena_reset(&c->arena);
        x[k] = _slp_cost(p, mach, &c->arena);
        slp_clear(p);
    }
    if (!(x[0] < 0.8 * x[1]))
        flint_throw(FLINT_ERROR, "selects of 0: %f, of others %f\n", x[0], x[1]);
    gr_ctx_clear(ctx);
}

/* The time that memory takes goes up with the size, and with the bytes; there is
 * none for arrays that the first caches hold. */
static void
_cost_memory(void)
{
    slp_target_struct t;
    int k;

    for (k = 0; k < 3; k++)
    {
        const slp_machine_struct * mach;
        const slp_memory_struct * memory;
        double size, last = 0, x;

        memset(&t, 0, sizeof(t));
        t.arch = (k == 0) ? SLP_ARCH_ARM64 : SLP_ARCH_X86_64;
        t.features = (k == 2) ? SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_EVEX : 0;
        t.model = (k == 2) ? SLP_MODEL_GOLDEN_COVE : SLP_MODEL_GENERIC;
        mach = _slp_backend(t.arch)->machine(&t);
        memory = mach->memory;
        for (size = 1024; size < 1e12; size *= 2)
        {
            x = _slp_memory_cost(memory, size, 100, 50);
            if (x < last || (size < 5e5 && x != 0) || (size > 1e9 && x == 0)
                    || _slp_memory_cost(memory, size, 200, 100) != 2 * x
                    || (x != 0 && (_slp_memory_cost(memory, size, 100, 0) >= x || _slp_memory_cost(memory, size, 0, 50) >= x))
                    || _slp_memory_cost(memory, size, 100, 0) + _slp_memory_cost(memory, size, 0, 50) < 0.999 * x
                    || _slp_memory_cost(memory, size, 100, 0) + _slp_memory_cost(memory, size, 0, 50) > 1.001 * x)
                flint_throw(FLINT_ERROR, "memory (%d): %f bytes take %f\n", k, size, x);
            last = x;
        }
    }
}

TEST_FUNCTION_START(slp_cost, state)
{
    slp_compiler_t c;
    slp_target_struct t;
    slp_opts_struct opts = { NULL, 0, SLP_OBJECTIVE_DEFAULT };
    const slp_machine_struct * mach;
    slong iter;
    int kind;

    slp_compiler_init(c);
    _cost_memory();
    for (kind = 0; kind < 3; kind++)
        _cost_pairs(c, SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | (kind ? SLP_X86_EVEX : 0),
                (kind == 2) ? 512 : 256);
    _cost_512(c);
    _cost_madds(c);
    _cost_carries(c);
    _cost_gathers(c);
    _cost_steps(c);
    _cost_narrow(c);
    _cost_halves(c);
    _cost_zero_arms(c);
    _cost_widths(c);
    memset(&t, 0, sizeof(t));
    opts.target = &t;

    /* the lanes chosen, for doubles and floats, on arm64, and x86-64 without
       AVX-512 and with, by vectors of 256 bits and of 512, the latter also
       as Zen 4 has them, and both as Golden Cove does (any host) */
    for (iter = 0; iter < 14; iter++)
        for (kind = 0; kind < COST_KINDS; kind++)
        {
            gr_ctx_t ctx;
            slp_t p, q;
            slp_plan_t plan;
            double x1, x2;
            int x86 = (iter >= 2), ring = iter % 2, zmm = (iter >= 6 && iter < 12), w = (zmm ? 8 : x86 ? 4 : 2) << ring, lanes, ok;
            slong k, nr = 0;

            t.arch = x86 ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64;
            t.features = x86 ? SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA : 0;
            if (iter >= 4)
                t.features |= SLP_X86_BMI2 | SLP_X86_AVX512F | SLP_X86_AVX512DQ
                    | SLP_X86_AVX512BW | SLP_X86_AVX512VL;
            t.vector_bits = zmm ? 512 : x86 ? 256 : 0;
            t.model = (iter >= 10) ? SLP_MODEL_GOLDEN_COVE : (iter >= 8) ? SLP_MODEL_ZEN4 : SLP_MODEL_GENERIC;
            mach = _slp_backend(t.arch)->machine(&t);
            if (kind == 0 && ring)
            {
                _cost_guards(c, &t);
                _cost_missed(c, mach);
                _cost_inner_loops(c, mach);
                _cost_expect(c, mach);
                _cost_seldom(c, mach);
            }

            if (ring) gr_ctx_init_ffloat(ctx);
            else GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));

            slp_init(p, ctx);
            /* (short sums are in flight several at a time, and need fewer lanes) */
            _cost_program(p, kind, (kind == 0) ? 128 : 32);
            if (slp_verify(NULL, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("program %d not valid\n", kind);

            slp_plan_init(plan, p, 1);
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("no plan (%d)\n", kind);
            lanes = plan->lanes;
            /* (fewer sums at once fill units that take two cycles for each) */
            ok = (kind == 0) ? (lanes >= ((zmm && t.model == SLP_MODEL_ZEN4) ? 2 : 4) * w)
                    /* (scalars, of which a few at once share the steps of the pointers) */
                    : (kind == 2 || (kind == 6 && iter < 4)) ? (lanes <= w)
                    : (kind == 4) ? (lanes == w) : (lanes >= w);
            if (!ok || slp_layout_equal(plan->args + 2, plan->args + 0) == 0 || plan->args[2].lanes != lanes)
                TEST_FUNCTION_FAIL("%d lanes for program %d, ring %d\n", lanes, kind, ring);

            /* and the code made has them */
            {
                slp_code_t f;

                slp_code_init(f);
                if (slp_compile_plan(f, c, p, plan) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("program %d not compiled\n", kind);
                for (k = 0; k < c->work.nr_vals; k++)
                    nr += (c->work.vals[k].lanes == w);
                if ((nr != 0) != (lanes > 1))
                    TEST_FUNCTION_FAIL("%wd vectors for %d lanes, program %d\n", nr, lanes, kind);
                slp_code_clear(f);
            }

            /* lanes that do not pay are left as a loop of scalars (on Zen 4 these take as
               long as vectors) */
            if (kind == 2 && (!x86 || t.model == SLP_MODEL_GOLDEN_COVE))
            {
                slp_layout_t l;

                GR_MUST_SUCCEED(slp_layout_native(l, SLP_MAIN, ctx, w));
                slp_plan_fix(plan, 0, l);
                if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != w)
                    TEST_FUNCTION_FAIL("lanes fixed\n");
                slp_init(q, ctx);
                if (slp_batch(q, p, plan) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("no batch\n");
                _slp_compiler_optimize(c, q, 0);
                if (_slp_compiler_widen(c, &t, 0) != SLP_SUCCESS)
                    TEST_FUNCTION_FAIL("not widened or split\n");
                for (k = 0; k < c->work.nr_vals; k++)
                    if (c->work.vals[k].lanes > 1)
                        TEST_FUNCTION_FAIL("vectors that do not pay\n");
                slp_clear(q);
                slp_plan_share(plan, 0, 0);
            }

            /* one instance at a time for the least latency, and on targets
               without vectors */
            opts.objective = SLP_OBJECTIVE_LATENCY;
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != 1)
                TEST_FUNCTION_FAIL("%d lanes for latency\n", plan->lanes);
            opts.objective = SLP_OBJECTIVE_DEFAULT;
            t.arch = SLP_ARCH_X86_64;
            t.features = 0;
            if (slp_plan(plan, c, p, &opts) != SLP_SUCCESS || plan->lanes != 1)
                TEST_FUNCTION_FAIL("%d lanes without AVX2\n", plan->lanes);
            slp_plan_clear(plan);

            /* twice the iterations take about twice as long (of a sum, if it is
               long: the end of a short one is done during the next call) */
            slp_init(q, ctx);
            if (kind == 0)
            {
                slp_clear(p);
                slp_init(p, ctx);
                _cost_program(p, kind, 2048);
            }
            _cost_program(q, kind, (kind == 0) ? 4096 : 64);
            _slp_arena_reset(&c->arena);
            x1 = _slp_cost(p, mach, &c->arena);
            _slp_arena_reset(&c->arena);
            x2 = _slp_cost(q, mach, &c->arena);
            if (!(x1 > 0) || (kind != 4 && !(x2 > 1.6 * x1 && x2 < 2.1 * x1)) || (kind == 4 && x1 != x2))
                TEST_FUNCTION_FAIL("program %d: %f, then %f\n", kind, x1, x2);
            /* of a sum, about the adds one after the other, of two cycles or
               more */
            if (kind == 0 && x1 < 2048 * 2 * 0.8)
                TEST_FUNCTION_FAIL("sum: %f\n", x1);
            /* and of ifs, their branches */
            if (kind == 5 && x1 < 32 * mach->branch)
                TEST_FUNCTION_FAIL("ifs: %f\n", x1);

            _slp_reset(&c->work, c->limb);
            _slp_reset(&c->tmp, c->limb);
            slp_clear(q);
            slp_clear(p);
            gr_ctx_clear(ctx);
        }

    /* six units, all of which add, three do the ands and two others multiply:
       12 products take 6 cycles, and leave room for 12 ands and 12 adds, but
       not more; and any units */
    {
        static const uint32_t units[4] = { 0x3f, 0x07, 0x07, 0x30 };
        static const int use[4] = { 1, 1, 1, 1 };
        static const slong nr[5][4] = { { 60, 0, 0, 0 }, { 0, 60, 0, 0 }, { 0, 0, 0, 60 },
            { 12, 12, 0, 12 }, { 30, 12, 0, 12 } };

        for (iter = 0; iter < 5; iter++)
            _cost_shared(c, nr[iter], units, 0, 0, use, 6, 0, 0);
    }
    /* as the M4: four units for vectors (which the adds are here) and three to load;
       12 moves into vectors take 4 cycles alone, and 15 beside 48 additions */
    {
        static const uint32_t units[4] = { 0x0f, 0x70, 0x70, 0x0f };
        static const int use[4] = { 1, 1, 1, 1 };
        static const slong nr[3][4] = { { 0, 0, 12, 0 }, { 48, 0, 12, 0 }, { 0, 12, 12, 0 } };

        for (iter = 0; iter < 3; iter++)
            _cost_shared(c, nr[iter], units, 0x0f, 1, use, 7, 0, 0);
    }
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        uint32_t units[4];
        slong nr[4], k;
        int use[4], n = 1 + n_randint(state, 8), crowd = n_randint(state, 3);

        for (k = 0; k < 4; k++)
        {
            units[k] = 1 + n_randint(state, (UWORD(1) << n) - 1);
            nr[k] = n_randint(state, 50);
            use[k] = 1 + n_randint(state, 4);
        }
        if (crowd != 0)
        {
            nr[1] = nr[2] = 0;
            units[3] &= units[0];
            if (units[3] == 0)
                units[3] = units[0];
        }
        _cost_shared(c, nr, units, n_randint(state, 2) ? 0 : 1 + n_randint(state, (UWORD(1) << n) - 1),
                1 + n_randint(state, 4), use, n,
                n_randint(state, 2) ? 0 : 1 + n_randint(state, 100), crowd);
    }

    if (FLINT_BITS == 64)
        for (iter = 1; iter <= 8; iter *= 2)
            _cost_dots(c, (int) iter, 0);
    if (FLINT_BITS == 64)
    {
        _cost_dots(c, 4, 16);
        _cost_dots(c, 4, 48);
        _cost_dots(c, 4, 1000);
    }

    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
        _cost_minmax(c, iter % 2, iter % 4 != 0, state);
    for (iter = 0; iter < 100; iter++)
        _cost_call(c, 1 + n_randint(state, 40), n_randint(state, 20), 1 + n_randint(state, 3), (iter % 2) ? 1 : 255);

    /* two files of registers */
    _cost_addresses(c);
    for (iter = 0; iter < 200 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slong n[2];

        n[0] = 2 + n_randint(state, 29);
        n[1] = 2 + n_randint(state, 29);
        if (iter % 2) gr_ctx_init_uint(ctx, 32);
        else gr_ctx_init_ffloat(ctx);
        _cost_registers(c, ctx, n);
        _slp_reset(&c->work, c->limb);
        gr_ctx_clear(ctx);
    }

    /* any program */
    for (iter = 0; iter < 1000 * flint_test_multiplier(); iter++)
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_randtest_opts_struct o;
        slp_randtest_spec_t spec;
        double x;

        switch (n_randint(state, 3))
        {
            case 0: gr_ctx_init_limb(ctx); break;
            case 1: gr_ctx_init_ffloat(ctx); break;
            default: GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        }
        slp_init(p, ctx);
        slp_randtest_spec_init(spec);
        slp_randtest_opts_init(&o, ctx, n_randint(state, SLP_RAND_MIXED + 1));
        o.nr_ins = 1 + n_randint(state, 100);
        slp_randtest(p, spec, state, &o);

        _slp_arena_reset(&c->arena);
        x = _slp_cost(p, mach, &c->arena);
        if (!(x >= 0 && x < 1e30))
        {
            slp_print(p);
            TEST_FUNCTION_FAIL("cost %f\n", x);
        }
        slp_randtest_spec_clear(spec);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    slp_compiler_clear(c);

    TEST_FUNCTION_END(state);
}
