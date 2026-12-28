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
#include "slp.h"
#include "jit.h"

/* The costs that a compiler has of its host, measured or read, in place of
 * those of the tables of the back ends. */

/* The bits of the vectors in code for t, or 64 if it has none. */
static int
_bits(const slp_target_struct * t)
{
    return 64 * _slp_backend(t->arch)->lanes(t, 64, 0, SLP_OP_BROADCAST);
}

/* Sets s->mach[k] by the tables, and by t what is not measured: the
 * registers, the window and what ifs cost. */
static void
_set_machine(slp_costs_struct * s, int k, const slp_target_struct * t)
{
    slp_machine_struct * m = s->mach + k;
    slp_op_cost_struct * e = &s->cost[k][SLP_OP_UDIVREM_2BY1][0];
    int i;

    *m = *_slp_backend(t->arch)->machine(t);
    m->issue = (uint8_t) s->issue[k];
    m->cost = (const slp_op_cost_struct (*)[3]) s->cost[k];
    m->vcost = (const slp_op_cost_struct (*)[3]) s->vcost[k];
    m->narrow = (const slp_op_cost_struct (*)[2]) s->narrow[k];
    m->vcost64 = s->vcost64[k];
    m->half = s->half[k];
    /* (seen in the sets of units, which are of pairs of ops timed together) */
    m->crowd = 0;
    /* (nor is this, of many instructions on words, most as additions are, and some
       products; it is not in files either) */
    *e = _slp_backend(t->arch)->machine(t)->cost[SLP_OP_UDIVREM_2BY1][0];
    e->units = s->cost[k][SLP_OP_ADD][0].units;
    if (e->also != 0)
        e->also = s->cost[k][SLP_OP_MUL][0].units;
    /* (of an op that is not there: as an addition) */
    for (i = 0; i < 3; i++)
        m->rest[i] = s->cost[k][SLP_OP_ADD][i];
    /* (vminpd is two of the three instructions of a MIN of any doubles, of which it is
       taken to have the units, as sets measured are not those of the tables) */
    for (i = 0; i < 2; i++)
        if (m->minmax[i].nr != 0)
        {
            const slp_op_cost_struct * c = i ? &s->vcost[k][SLP_OP_MIN][2] : &s->cost[k][SLP_OP_MIN][2];

            m->minmax[i].use = (uint8_t) FLINT_MAX(1, c->use / 2);
            m->minmax[i].units = c->units;
        }
}

/* The targets that are measured: the host by each size of vectors it has.
 * Returns how many there are, none if it has no vectors. */
static int
_targets(slp_target_struct * t, const slp_target_struct * host)
{
    t[0] = t[1] = *host;
    if (_slp_backend(host->arch) == NULL || _slp_backend(host->arch)->isel == NULL || _bits(host) == 64)
        return 0;
    if (host->arch != SLP_ARCH_X86_64)
        return 1;
    t[0].vector_bits = 256;
    t[1].vector_bits = 512;
    return (_bits(t + 1) == 512) ? 2 : 1;
}

/* As _slp_measure, a few times if the machine is not steady. */
static int
_measure(slp_measure_struct * m, slp_compiler_t c, const slp_target_struct * t, int vectors, int rests)
{
    int status, tries = 0;

    do
        status = _slp_measure(m, c, t, vectors, rests);
    while (status == SLP_SUCCESS && !m->steady && rests != 0 && ++tries < 4);
    return status;
}

int
_slp_compiler_measure(slp_compiler_t c, int rests)
{
    static const uint8_t masks[] = { SLP_OP_AND, SLP_OP_OR, SLP_OP_XOR, SLP_OP_NOT };
    slp_target_struct t[2];
    slp_measure_struct * m;
    slp_costs_struct * s;
    int k, j, i, op, status = SLP_SUCCESS, steady = 1, nr = _targets(t, &c->host);

    if (nr == 0)
        return SLP_ERR_UNSUPPORTED;

    m = flint_malloc(2 * sizeof(slp_measure_struct));
    s = flint_calloc(1, sizeof(slp_costs_struct));
    s->nr = nr;

    /* scalars, then vectors, with the words that go with them */
    status = _measure(m, c, t, 0, rests);
    steady = m[0].steady;
    for (k = 0; k < nr && status == SLP_SUCCESS && (steady || rests == 0); k++)
    {
        status = _measure(m + 1, c, t + k, 1, rests);
        steady &= m[1].steady;
        s->bits[k] = 64 * m[1].lanes;
        s->issue[k] = FLINT_MAX(m[0].mach.issue, m[1].mach.issue);
        for (op = 0; op < SLP_OP_COUNT; op++)
        {
            s->cost[k][op][0] = m[1].cost[op][0];
            s->vcost[k][op][0] = m[1].limb[op];
            s->vcost64[k][op] = m[1].limb64[op];
            for (i = 1; i < 3; i++)
            {
                s->cost[k][op][i] = m[0].cost[op][i];
                s->vcost[k][op][i] = m[1].cost[op][i];
            }
        }
        s->half[k] = m[1].half;
        memcpy(s->narrow[k], m[1].narrow, sizeof(m[1].narrow));
        /* (what is done on masks is not measured) */
        for (j = 0; j < (int) sizeof(masks); j++)
            for (i = 1; i < 3; i++)
                s->vcost[k][masks[j]][i] = m[1].cost[SLP_OP_SEL][i];
        _set_machine(s, k, t + k);
    }
    flint_free(m);

    if (status == SLP_SUCCESS && !steady && rests != 0)
        status = SLP_ERR_BUSY;
    if (status != SLP_SUCCESS)
    {
        flint_free(s);
        return status;
    }
    flint_free(c->costs);
    c->costs = s;
    return SLP_SUCCESS;
}

int
slp_compiler_measure(slp_compiler_t c)
{
    return _slp_compiler_measure(c, 30);
}

/* Whether t is the host, maybe with other vectors. */
static int
_is_host(const slp_compiler_t c, const slp_target_struct * t)
{
    return t->arch == c->host.arch && t->features == c->host.features && t->model == c->host.model;
}

/* What the compiler has measured of the host that t is, or NULL. */
static const slp_costs_struct *
_measured(const slp_compiler_t c, const slp_target_struct * t)
{
    return _is_host(c, t) ? c->costs : NULL;
}

void
_slp_compiler_memory(slp_memory_struct * memory, slp_compiler_t c, const slp_target_struct * t)
{
    int k, last = -1;

    memcpy(memory, _slp_compiler_machine(c, t)->memory, SLP_MEMORIES * sizeof(slp_memory_struct));
    if (!_is_host(c, t))
        return;
    if (c->caches == 0)
        c->caches = _slp_host_caches(c->cache) ? 1 : -1;
    if (c->caches < 0)
        return;

    /* (behind the last cache is the memory, and before that is the third, if there
       are two levels) */
    for (k = 0; k < SLP_MEMORIES; k++)
        if (memory[k].size != 0)
        {
            memory[k].size = c->cache[0];
            last = k;
        }
    if (last >= 0)
        memory[last].size = FLINT_MAX(c->cache[0], c->cache[1]);
}

const slp_machine_struct *
_slp_compiler_machine(const slp_compiler_t c, const slp_target_struct * t)
{
    const slp_costs_struct * s = _measured(c, t);
    int k;

    if (s != NULL)
        for (k = 0; k < s->nr; k++)
            if (s->bits[k] == _bits(t))
                return s->mach + k;
    return _slp_backend(t->arch)->machine(t);
}

int
_slp_compiler_two_widths(const slp_compiler_t c, const slp_target_struct * t)
{
    const slp_backend_struct * B = _slp_backend(t->arch);
    const slp_costs_struct * s = _measured(c, t);

    if (t->vector_bits != 0)
        return 0;
    return (s != NULL) ? s->nr == 2 : B->two_widths != NULL && B->two_widths(t);
}

/* Files *********************************************************************/

/* A line for the processor, one for each size of vectors, each followed by
 * those for its costs that are given, and a last one:
 *
 *     slp-costs 4 PROCESSOR FEATURES
 *     vectors BITS ISSUE
 *     OP VECTOR COLUMN NR USE LATENCY UNITS
 *     end
 *
 * Ops are by name, as their numbers may change.  VECTOR is 0 or 1, or 2 for the
 * loads and stores of vectors of limbs from and to elements of 16 bits (COLUMN 0)
 * or 8 (1), or 3 for ops on vectors of limbs of 64 bits (0), and products of these below
 * 2^32 (1).  (Versions before 4 did not have all of these, nor products of scalar limbs, and
 * are refused: it is better to go by the tables, or to measure again.) */

/* Where the costs of op are for VECTOR and COLUMN, or NULL if there are none such. */
static slp_op_cost_struct *
_entry(slp_costs_struct * s, int k, int op, int vector, int column)
{
    if (vector < 0 || vector > 3 || column < 0 || column > 2)
        return NULL;
    if (vector == 2)
        return (column > 1 || _slp_narrow_op((slp_op_t) op) < 0) ? NULL
            : s->narrow[k][_slp_narrow_op((slp_op_t) op)] + column;
    if (vector == 3)
        return (column == 0) ? s->vcost64[k] + op : (column == 1 && op == SLP_OP_MUL) ? s->half + k : NULL;
    return (vector ? s->vcost : s->cost)[k][op] + column;
}

int
slp_compiler_fprint_costs(FILE * fp, const slp_compiler_t c)
{
    slp_costs_struct * s = c->costs;
    char cpu[SLP_CPU_ID];
    int k, op, v, i;

    if (s == NULL || !_slp_cpu_id(cpu))
        return SLP_ERR_UNSUPPORTED;

    flint_fprintf(fp, "slp-costs 4 %s %wx\n", cpu, (ulong) c->host.features);
    for (k = 0; k < s->nr; k++)
    {
        flint_fprintf(fp, "vectors %d %d\n", s->bits[k], s->issue[k]);
        for (op = 0; op < SLP_OP_COUNT; op++)
            for (v = 0; v < 4; v++)
                for (i = 0; i < 3; i++)
                {
                    const slp_op_cost_struct * e = _entry(s, k, op, v, i);

                    if (e != NULL && e->nr != 0 && op != SLP_OP_UDIVREM_2BY1)
                        flint_fprintf(fp, "%s %d %d %d %d %d %wx\n", slp_op_info[op].name, v, i,
                                e->nr, e->use, e->latency, (ulong) e->units);
                }
    }
    flint_fprintf(fp, "end\n");
    return ferror(fp) ? SLP_ERR_FORMAT : SLP_SUCCESS;
}

/* Reads a line of fp, without its end, into s; 0 if there is none, or it is
 * not a whole one that fits. */
static int
_line(char * s, int n, FILE * fp)
{
    size_t len;

    if (fgets(s, n, fp) == NULL)
        return 0;
    len = strlen(s);
    if (len == 0 || s[len - 1] != '\n')
        return 0;
    s[len - 1] = '\0';
    if (len > 1 && s[len - 2] == '\r')
        s[len - 2] = '\0';
    return 1;
}

int
slp_compiler_fread_costs(slp_compiler_t c, FILE * fp)
{
    char line[256], name[64], cpu[SLP_CPU_ID];
    unsigned long f;
    slp_target_struct t[2];
    slp_costs_struct * s;
    int k = -1, i, end = 0, version, nr = _targets(t, &c->host);

    if (nr == 0 || !_slp_cpu_id(cpu))
        return SLP_ERR_UNSUPPORTED;
    /* (features fit in 32 bits, the least a long has) */
    if (!_line(line, sizeof(line), fp) || sscanf(line, "slp-costs %d %63s %lx", &version, name, &f) != 3)
        return SLP_ERR_FORMAT;
    if (version != 4 || strcmp(name, cpu) != 0 || f != (unsigned long) c->host.features)
        return SLP_ERR_UNSUPPORTED;

    s = flint_calloc(1, sizeof(slp_costs_struct));
    s->nr = nr;
    while (!end && _line(line, sizeof(line), fp))
    {
        unsigned long u;
        int x[6], op;

        if (strcmp(line, "end") == 0)
            end = 1;
        else if (sscanf(line, "vectors %d %d", x, x + 1) == 2)
        {
            if (++k == nr || x[0] != _bits(t + k) || x[1] < 1 || x[1] > 64)
                break;
            s->bits[k] = x[0];
            s->issue[k] = x[1];
        }
        else
        {
            slp_op_cost_struct * e;

            if (k < 0 || sscanf(line, "%63s %d %d %d %d %d %lx", name, x, x + 1, x + 2, x + 3, x + 4, &u) != 7)
                break;
            for (op = 0; op < SLP_OP_COUNT && strcmp(slp_op_info[op].name, name) != 0; op++) ;
            if (op == SLP_OP_COUNT || (e = _entry(s, k, op, x[0], x[1])) == NULL)
                break;
            for (i = 2; i < 5 && x[i] >= 1 && x[i] <= 255; i++) ;
            if (i < 5 || u == 0 || u > UINT32_MAX)
                break;
            e->nr = (uint8_t) x[2];
            e->use = (uint8_t) x[3];
            e->latency = (uint8_t) x[4];
            e->units = (uint32_t) u;
        }
    }

    /* (what _set_machine takes for all else must be there) */
    end = end && k == nr - 1;
    for (k = 0; k < nr && end; k++)
        for (i = 0; i < 3; i++)
            end = end && s->cost[k][SLP_OP_ADD][i].nr != 0;
    if (!end)
    {
        flint_free(s);
        return SLP_ERR_FORMAT;
    }
    for (k = 0; k < nr; k++)
        _set_machine(s, k, t + k);
    flint_free(c->costs);
    c->costs = s;
    return SLP_SUCCESS;
}
