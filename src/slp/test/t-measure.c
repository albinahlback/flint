/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include <string.h>
#include "test_helpers.h"
#include "gr.h"
#include "slp.h"
#include "../jit.h"

/* What of c is measured, as slp_compiler_fprint_costs writes it, in s; returns
 * its length. */
static size_t
_costs_text(char * s, size_t n, const slp_compiler_t c)
{
    FILE * fp = tmpfile();
    size_t len;

    if (fp == NULL)
        flint_throw(FLINT_ERROR, "costs: no file\n");
    if (slp_compiler_fprint_costs(fp, c) != SLP_SUCCESS)
        flint_throw(FLINT_ERROR, "costs: not written\n");
    rewind(fp);
    len = fread(s, 1, n - 1, fp);
    s[len] = '\0';
    fclose(fp);
    return len;
}

/* Reads costs from the len bytes at s. */
static int
_costs_read(slp_compiler_t c, const char * s, size_t len)
{
    FILE * fp = tmpfile();
    int status;

    if (fp == NULL || fwrite(s, 1, len, fp) != len)
        flint_throw(FLINT_ERROR, "costs: no file\n");
    rewind(fp);
    status = slp_compiler_fread_costs(c, fp);
    fclose(fp);
    return status;
}

/* The costs of the host that a compiler keeps, and files of them. */
static void
_costs_files(flint_rand_t state)
{
    static char s[40000], u[40000];
    slp_compiler_t c, d;
    slp_target_struct t;
    const slp_costs_struct * old;
    size_t len, k;
    int status, iter;

    slp_compiler_init(c);
    slp_compiler_init(d);
    if (_slp_compiler_machine(c, &c->host) != _slp_backend(c->host.arch)->machine(&c->host))
        flint_throw(FLINT_ERROR, "costs: measured without being asked\n");
    status = _slp_compiler_measure(c, 0);
    if (status == SLP_SUCCESS)
    {
        /* used for the host, but for no other target */
        t = c->host;
        if (_slp_compiler_machine(c, &t)->cost != (const slp_op_cost_struct (*)[3]) c->costs->cost[_slp_backend(t.arch)->lanes(&t, 64, 0, SLP_OP_BROADCAST) == 8])
            flint_throw(FLINT_ERROR, "costs: not used for the host\n");
        for (k = 0; k < 3; k++)
            if (_slp_compiler_machine(c, &t)->vcost[SLP_OP_ADD][k].nr == 0)
                flint_throw(FLINT_ERROR, "costs: none for vectors, column %wu\n", (ulong) k);
        /* the products of scalar limbs are among them, not taken for additions */
        for (k = 0; k < 6; k++)
        {
            static const int ops[] = { SLP_OP_MULFULL, SLP_OP_MULHI, SLP_OP_MULLO, SLP_OP_FMA, SLP_OP_ADC, SLP_OP_ROTL };

            /* (mulx is two instructions for the machine) */
            if (_slp_compiler_machine(c, &t)->cost[ops[k]][0].nr < ((t.arch == SLP_ARCH_X86_64 && k < 2) ? 2 : 1))
                flint_throw(FLINT_ERROR, "costs: none for %s of scalars\n", slp_op_info[ops[k]].name);
        }
        /* those of limbs of 64 bits too, and products of halves where they are told apart */
        if (_slp_compiler_machine(c, &t)->vcost64[SLP_OP_MIN].nr == 0
                || (_slp_compiler_machine(c, &t)->half.nr != 0) != (_slp_backend(t.arch)->machine(&t)->half.nr != 0))
            flint_throw(FLINT_ERROR, "costs: none for vectors of limbs of 64 bits\n");
        t.features ^= 1;
        if (_slp_compiler_machine(c, &t) != _slp_backend(t.arch)->machine(&t))
            flint_throw(FLINT_ERROR, "costs: used for other features\n");

        /* there and back */
        len = _costs_text(s, sizeof(s), c);
        if (len + 1 >= sizeof(s) || _costs_read(d, s, len) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "costs: not read:\n%s\n", s);
        _costs_text(u, sizeof(u), d);
        if (strcmp(s, u) != 0 || d->costs->nr != c->costs->nr
                || memcmp(d->costs->cost, c->costs->cost, sizeof(c->costs->cost)) != 0
                || memcmp(d->costs->vcost, c->costs->vcost, sizeof(c->costs->vcost)) != 0
                || memcmp(d->costs->narrow, c->costs->narrow, sizeof(c->costs->narrow)) != 0
                || memcmp(d->costs->vcost64, c->costs->vcost64, sizeof(c->costs->vcost64)) != 0
                || memcmp(d->costs->half, c->costs->half, sizeof(c->costs->half)) != 0
                || memcmp(d->costs->mach[0].rest, c->costs->mach[0].rest, sizeof(c->costs->mach[0].rest)) != 0
                || d->costs->mach[0].window != c->costs->mach[0].window)
            flint_throw(FLINT_ERROR, "costs: read otherwise than written\n%s\n%s\n", s, u);

        /* a part of a file, one of another processor, or a line that is not one:
           refused, and what there was is kept */
        old = d->costs;
        for (iter = 0; iter < 200; iter++)
            if (_costs_read(d, s, n_randint(state, len)) == SLP_SUCCESS)
                flint_throw(FLINT_ERROR, "costs: read a part of a file\n");
        strcpy(u, s);
        k = strlen("slp-costs 4 ");
        u[k] = (u[k] == 'X') ? 'Y' : 'X';
        if (_costs_read(d, u, len) != SLP_ERR_UNSUPPORTED)
            flint_throw(FLINT_ERROR, "costs: read those of another processor\n");
        strcpy(u, s);
        u[k - 2] = '3';
        if (_costs_read(d, u, len) != SLP_ERR_UNSUPPORTED)
            flint_throw(FLINT_ERROR, "costs: read another version\n");
        if (_costs_read(d, s, len) != SLP_SUCCESS)
            flint_throw(FLINT_ERROR, "costs: not read again\n");
        old = d->costs;
        for (iter = 0; iter < 10; iter++)
        {
            static const char * bad[] = { "load 2 2 1 1 1 1\n", "load 4 0 1 1 1 1\n", "load 3 1 1 1 1 1\n", "mul 3 2 1 1 1 1\n", "load -1 0 1 1 1 1\n", "nothing 0 0 1 1 1 1\n", "add 2 0 1 1 1 1\n", "add 0 3 1 1 1 1\n",
                "add 0 0 256 1 1 1\n", "add 0 0 1 1 1 0\n" };

            strcpy(u, s);
            strcpy(u + len - strlen("end\n"), bad[iter]);
            strcat(u, "end\n");
            if (_costs_read(d, u, strlen(u)) != SLP_ERR_FORMAT)
                flint_throw(FLINT_ERROR, "costs: read %s\n", bad[iter]);
        }
        /* (anything else must not crash) */
        for (iter = 0; iter < 200; iter++)
        {
            strcpy(u, s);
            for (k = 0; k < 3; k++)
                u[n_randint(state, len)] = (char) n_randint(state, 256);
            if (_costs_read(d, u, len) == SLP_SUCCESS)
            {
                if (_costs_read(d, s, len) != SLP_SUCCESS)
                    flint_throw(FLINT_ERROR, "costs: not read again\n");
                old = d->costs;
            }
        }
        if (d->costs != old)
            flint_throw(FLINT_ERROR, "costs: changed by a file refused\n");
    }
    else if (status != SLP_ERR_UNSUPPORTED)
        flint_throw(FLINT_ERROR, "costs: status %d\n", status);
    slp_compiler_clear(c);
    slp_compiler_clear(d);
}

/* What slp_plan makes of measured costs, on a host with AVX-512 of no model
 * known (any host): the size of vectors that is the faster. */
static void
_costs_plan(void)
{
    static slp_op_cost_struct slow[SLP_OP_COUNT][3];
    int k, op, i;

    for (op = 0; op < SLP_OP_COUNT; op++)
        for (i = 0; i < 3; i++)
            slow[op][i] = (slp_op_cost_struct) { 1, 20, 20, 1 };

    for (k = 0; k < 3; k++)
    {
        gr_ctx_t ctx;
        slp_compiler_t c;
        slp_costs_struct * s;
        slp_plan_t plan;
        slp_t p;
        slp_arr a;
        slp_val i0, len, v;

        slp_compiler_init(c);
        memset(&c->host, 0, sizeof(c->host));
        c->host.arch = SLP_ARCH_X86_64;
        c->host.features = SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA | SLP_X86_BMI2 | SLP_X86_EVEX;
        /* (k = 2: nothing measured, 256 bits without comparing) */
        if (k < 2)
        {
            c->costs = s = flint_calloc(1, sizeof(slp_costs_struct));
            s->nr = 2;
            for (i = 0; i < 2; i++)
            {
                s->bits[i] = 256 << i;
                s->mach[i] = *_slp_backend(SLP_ARCH_X86_64)->machine(&c->host);
                if (i == k)
                    s->mach[i].vcost = (const slp_op_cost_struct (*)[3]) slow;
            }
        }

        GR_MUST_SUCCEED(gr_ctx_init_dfloat(ctx, 1, 0));
        slp_init(p, ctx);
        slp_fit_length(p, 20, 20, 5);
        a = slp_inplace(p, SLP_MAIN);
        len = slp_const_z64(p, 2);
        slp_arr_len(p, a, len);
        i0 = slp_const_z64(p, 0);
        v = slp_load(p, a, i0, 0);
        v = slp_fma(p, v, v, slp_load(p, a, i0, 1));
        slp_store(p, a, i0, 0, slp_mul(p, v, v));
        slp_plan_init(plan, p, 1);
        if (slp_plan(plan, c, p, NULL) != SLP_SUCCESS
                || plan->target.vector_bits != ((k == 0) ? 512 : (k == 1) ? 256 : 0) || plan->lanes < 4)
            flint_throw(FLINT_ERROR, "costs: %d lanes, %d bits (%d)\n", plan->lanes, plan->target.vector_bits, k);
        slp_plan_clear(plan);
        slp_clear(p);
        gr_ctx_clear(ctx);
        slp_compiler_clear(c);
    }
}

/* What the times are depends on the machine, and on what else runs, so that
 * only what must hold anywhere is tested. */
TEST_FUNCTION_START(slp_measure, state)
{
    /* those that every target with vectors of floats has */
    static const int ops[] = { SLP_OP_LOAD, SLP_OP_STORE, SLP_OP_ADD, SLP_OP_SUB,
        SLP_OP_MUL, SLP_OP_SQR, SLP_OP_DIV, SLP_OP_SQRT, SLP_OP_LT, SLP_OP_EQ };
    static slp_measure_struct m;
    slp_compiler_t c;
    slp_target_t t;
    int vectors, op, k, status;

    slp_compiler_init(c);

    /* code for another machine cannot be timed */
    slp_target_host(t);
    t->arch = (t->arch == SLP_ARCH_X86_64) ? SLP_ARCH_ARM64 : SLP_ARCH_X86_64;
    if (_slp_measure(&m, c, t, 1, 0) != SLP_ERR_UNSUPPORTED)
        TEST_FUNCTION_FAIL("measured another architecture\n");

    slp_target_host(t);
    for (vectors = 0; vectors < 2; vectors++)
    {
        status = _slp_measure(&m, c, t, vectors, 0);
        if (status == SLP_ERR_UNSUPPORTED && (_slp_backend(t->arch) == NULL || _slp_backend(t->arch)->isel == NULL
                    || _slp_backend(t->arch)->lanes(t, 64, 0, SLP_OP_BROADCAST) == 1))
            break;
        if (status != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("vectors = %d: status %d\n", vectors, status);

        if ((m.lanes > 1) != vectors || m.mach.issue == 0 || !(m.ghz > 0) || m.mach.cost != m.cost)
            TEST_FUNCTION_FAIL("lanes = %d, issue = %d, ghz = %f\n", m.lanes, m.mach.issue, m.ghz);

        for (k = 0; k < (int) (sizeof(ops) / sizeof(ops[0])); k++)
            if (m.cost[ops[k]][1].nr == 0 || m.cost[ops[k]][2].nr == 0)
                TEST_FUNCTION_FAIL("vectors = %d: no cost of %s\n", vectors, slp_op_info[ops[k]].name);

        for (op = 0; op < SLP_OP_COUNT; op++)
            for (k = 0; k < 3; k++)
            {
                const slp_op_cost_struct * e = m.cost[op] + k;

                if (e->nr != 0 && (e->use == 0 || e->latency == 0 || e->units == 0
                            || !(m.time[op][k] > 0) || !(m.latency[op][k] >= 0)))
                    TEST_FUNCTION_FAIL("vectors = %d: %s, column %d: { %d, %d, %d, %wx }, time %f, latency %f\n",
                            vectors, slp_op_info[op].name, k, e->nr, e->use, e->latency,
                            (ulong) e->units, m.time[op][k], m.latency[op][k]);
            }

        /* vectors of limbs: of each op that the target has on them */
        for (op = 0; op < SLP_OP_COUNT; op++)
        {
            const slp_op_cost_struct * e = m.limb + op;
            int has = vectors && op != SLP_OP_ANY
                && _slp_backend(t->arch)->lanes(t, 0, 32, (slp_op_t) op) > 1;

            if ((has && e->nr == 0) || (!vectors && e->nr != 0)
                    || (e->nr != 0 && (e->use == 0 || e->latency == 0 || e->units == 0
                            || !(m.time[op][3] > 0) || !(m.latency[op][3] >= 0))))
                TEST_FUNCTION_FAIL("vectors = %d: %s of limbs: { %d, %d, %d, %wx }\n", vectors,
                        slp_op_info[op].name, e->nr, e->use, e->latency, (ulong) e->units);
        }
        /* those of 64 bits, by the machine of the compiler too */
        for (op = 0; op < SLP_OP_COUNT; op++)
        {
            const slp_op_cost_struct * e = m.limb64 + op;
            int has = vectors && op != SLP_OP_ANY
                && _slp_backend(t->arch)->lanes(t, 0, 64, SLP_OP_BROADCAST) > 1
                && (op == SLP_OP_LOAD || op == SLP_OP_STORE || op == SLP_OP_EXTRACT || op == SLP_OP_INSERT
                    || op == SLP_OP_PERM || _slp_backend(t->arch)->lanes(t, 0, 64, (slp_op_t) op) > 1);

            if ((e->nr != 0) != has || (has && (e->use == 0 || e->latency == 0 || e->units == 0
                            || !(m.time[op][4] > 0) || !(m.latency[op][4] >= 0))))
                TEST_FUNCTION_FAIL("vectors = %d: %s of limbs of 64 bits: { %d, %d, %d, %wx }\n", vectors,
                        slp_op_info[op].name, e->nr, e->use, e->latency, (ulong) e->units);
        }
        if ((m.half.nr != 0) != (vectors && _slp_backend(t->arch)->machine(t)->half.nr != 0))
            TEST_FUNCTION_FAIL("vectors = %d: products of halves: %d\n", vectors, m.half.nr);
        /* and the loads and stores of narrower elements */
        for (op = 0; op < SLP_OP_COUNT; op++)
            for (k = 0; k < 2 && _slp_narrow_op((slp_op_t) op) >= 0; k++)
            {
                const slp_op_cost_struct * e = m.narrow[_slp_narrow_op((slp_op_t) op)] + k;

                if ((e->nr != 0) != (m.limb[op].nr != 0) || (e->nr != 0 && (e->use == 0 || e->latency == 0
                                || e->units == 0 || !(m.narrow_time[_slp_narrow_op((slp_op_t) op)][k] > 0))))
                    TEST_FUNCTION_FAIL("vectors = %d: %s of %d bits: { %d, %d, %d, %wx }\n", vectors,
                            slp_op_info[op].name, k ? 8 : 16, e->nr, e->use, e->latency, (ulong) e->units);
            }
    }

    slp_compiler_clear(c);

    _costs_files(state);
    _costs_plan();

    TEST_FUNCTION_END(state);
}
