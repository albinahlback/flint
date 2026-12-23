/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "slp.h"
#include "../jit.h"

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
        if (status == SLP_ERR_UNSUPPORTED)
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
    }

    slp_compiler_clear(c);

    TEST_FUNCTION_END(state);
}
