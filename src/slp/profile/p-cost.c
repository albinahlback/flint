/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* The costs of ops on this machine, as _slp_measure finds them, as a table in
 * C to put into arm64.c or x86.c, with the times and latencies it was rounded
 * from.
 *
 *     p-cost [bits]
 *
 * (words, floats, doubles, and in the comment vectors of limbs of 32 and 64 bits) for
 * vectors of so many bits (0, the default, for those the target has, and
 * 1 for scalars), or if bits is avx2, for x86-64 as if it had no AVX-512; or
 *
 *     p-cost save FILE
 *
 * for what slp_compiler_measure finds, for slp_compiler_fread_costs.  It is best run a few times, on a machine doing nothing
 * else, and pinned to one core where that can be done. */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "slp.h"
#include "../jit.h"

static void
_print_cost(const slp_op_cost_struct * e)
{
    if (e->nr == 0) flint_printf("{ 0 }");
    else flint_printf("{ %d, %d, %d, 0x%04wx }", e->nr, e->use, e->latency, (ulong) e->units);
}

/* Measures the host and writes what is found to a file. */
static int
_save(const char * name)
{
    slp_compiler_t c;
    FILE * fp;
    int status;

    slp_compiler_init(c);
    status = slp_compiler_measure(c);
    if (status == SLP_SUCCESS)
    {
        fp = fopen(name, "w");
        status = (fp == NULL) ? SLP_ERR_FORMAT : slp_compiler_fprint_costs(fp, c);
        if (fp != NULL && fclose(fp) != 0)
            status = SLP_ERR_FORMAT;
    }
    if (status != SLP_SUCCESS)
        flint_printf("%s\n", (status == SLP_ERR_BUSY) ? "not steady: something else ran, or the machine slowed down"
                : (status == SLP_ERR_UNSUPPORTED) ? "not supported on this machine" : "file not written");
    slp_compiler_clear(c);
    flint_cleanup_master();
    return status != SLP_SUCCESS;
}

int
main(int argc, char ** argv)
{
    static slp_measure_struct m;
    slp_compiler_t c;
    slp_target_t t;
    const char * s;
    int bits = (argc > 1) ? atoi(argv[1]) : 0, op, k;

    if (argc == 3 && strcmp(argv[1], "save") == 0)
        return _save(argv[2]);

    slp_target_host(t);
    if (bits > 1 && t->arch == SLP_ARCH_X86_64)
        t->vector_bits = bits;
    if (argc > 1 && strcmp(argv[1], "avx2") == 0 && t->arch == SLP_ARCH_X86_64)
    {
        t->features &= ~SLP_X86_EVEX;
        t->vector_bits = 256;
    }
    slp_compiler_init(c);
    if (_slp_measure(&m, c, t, bits != 1, 30) != SLP_SUCCESS)
    {
        flint_printf("not measured\n");
        slp_compiler_clear(c);
        return 1;
    }

    flint_printf("/* ");
    slp_target_print(t);
    flint_printf(", %d bits, %.2f GHz, %d instructions a cycle */\n", 64 * m.lanes, m.ghz, m.mach.issue);
    if (!m.steady)
        flint_printf("/* NOT STEADY: something else ran, or the machine slowed down */\n");
    for (op = 0; op < SLP_OP_COUNT; op++)
    {
        if (m.cost[op][0].nr == 0 && m.cost[op][1].nr == 0 && m.cost[op][2].nr == 0)
        {
            /* (only of vectors of limbs) */
            if (m.limb[op].nr == 0 && m.limb64[op].nr == 0)
                continue;
        }
        flint_printf("    [SLP_OP_");
        for (s = slp_op_info[op].name; *s != 0; s++)
            flint_printf("%c", toupper((unsigned char) *s));
        flint_printf("] = { ");
        for (k = 0; k < 3; k++)
        {
            _print_cost(m.cost[op] + k);
            flint_printf((k < 2) ? ", " : " },  /*");
        }
        for (k = 0; k < 3; k++)
            if (m.cost[op][k].nr == 0) flint_printf(" -");
            else flint_printf(" %.2f:%.1f", m.time[op][k], m.latency[op][k]);
        if (m.limb[op].nr != 0)
        {
            flint_printf("; limbs ");
            _print_cost(m.limb + op);
            flint_printf(" %.2f:%.1f", m.time[op][3], m.latency[op][3]);
        }
        if (m.limb64[op].nr != 0)
        {
            flint_printf("; 64 ");
            _print_cost(m.limb64 + op);
            flint_printf(" %.2f:%.1f", m.time[op][4], m.latency[op][4]);
        }
        flint_printf(" */\n");
    }
    if (m.half.nr != 0)
    {
        flint_printf("    /* products of halves */ ");
        _print_cost(&m.half);
        flint_printf(",  /* %.2f:%.1f */\n", m.half_time, m.half_latency);
    }
    for (op = 0; op < 4; op++)
    {
        static const char * names[] = { "load", "store", "load_if", "store_if" };

        if (m.narrow[op][0].nr == 0)
            continue;
        flint_printf("    /* narrow, %s */ { ", names[op]);
        _print_cost(m.narrow[op]);
        flint_printf(", ");
        _print_cost(m.narrow[op] + 1);
        flint_printf(" },  /* %.2f:%.1f %.2f:%.1f */\n", m.narrow_time[op][0], m.narrow_latency[op][0],
                m.narrow_time[op][1], m.narrow_latency[op][1]);
    }

    slp_compiler_clear(c);
    flint_cleanup_master();
    return 0;
}
