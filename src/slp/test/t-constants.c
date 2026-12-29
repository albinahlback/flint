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
#include "slp.h"
#include "../jit.h"

/* A constant of nr pieces of 16 bits, from the lowest, as isel makes it. */
static uint32_t
_constants_make(slp_mir_ptr m, const ulong * c, slong nr)
{
    uint32_t o[2];
    ulong w = 0;
    slong k;

    for (k = 0; k < nr; k++)
        w |= c[k] << (16 * k);
    o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
    if (m->arch == SLP_ARCH_X86_64)
        _slp_mir_add(m, X86M_MOVI, 1, 0, o)->imm = (int64_t) w;
    else
    {
        _slp_mir_add(m, A64M_MOVZ, 1, 0, o)->imm = (int64_t) c[0];
        for (k = 1; k < nr; k++)
        {
            o[1] = o[0];
            o[0] = _slp_mir_vreg(m, SLP_RC_GPR);
            _slp_mir_add(m, A64M_MOVK, 1, 1, o)->imm = (int64_t) (c[k] | (ulong) k << 16);
        }
    }
    return o[0];
}

static void
_constants_store(slp_mir_ptr m, uint32_t v, uint32_t b)
{
    uint32_t o[2];

    o[0] = v;
    o[1] = b;
    _slp_mir_add(m, m->arch == SLP_ARCH_X86_64 ? X86M_STORE : A64M_STR, 0, 2, o);
}

static int
_constants_tied(const slp_mir_struct * m, const slp_mins_struct * x)
{
    return m->arch != SLP_ARCH_X86_64 && x->op == A64M_MOVK;
}

/* The value that x makes, of those val before. */
static ulong
_constants_value(const slp_mir_struct * m, const slp_mins_struct * x, const ulong * val)
{
    if (_constants_tied(m, x))
        return val[m->opnd[x->opnd + 1]]
            | ((ulong) x->imm & 0xffff) << (16 * (x->imm >> 16));
    return (ulong) x->imm;
}

TEST_FUNCTION_START(slp_constants, state)
{
    static const int archs[2] = { SLP_ARCH_ARM64, SLP_ARCH_X86_64 };
    slong iter, i, k, ix;

    /* a constant used 5 times, with fillers of gap instructions between: made
       once if that is near enough, if it takes more than one instruction, and
       if neither a label nor the end of a loop is between */
    for (iter = 0; iter < 2 * 2 * 2 * 3; iter++)
    {
        slp_mir_struct m;
        slp_arena_struct a;
        ulong c[4] = { 1, 2, 3, 4 };
        slong gap = (iter & 2) ? 150 : 250, nr = (iter & 4) ? 4 : 1, made = 0, want;
        int label = (int) (iter / 8);   /* 1: labels, 2: ends of a loop */
        uint32_t b;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        m.arch = archs[iter & 1];
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[b].reg = 0;
        if (label == 2)
            _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = (uint32_t) m.nr_label++;
        for (i = 0; i < 5; i++)
        {
            if (label == 2)
                _slp_mir_add(&m, (iter & 1) ? X86M_JRCXNZ : A64M_CBNZ, 0, 1, &b)->aux = 0;
            if (label == 1)
                _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = (uint32_t) m.nr_label++;
            _constants_store(&m, _constants_make(&m, c, nr), b);
            for (k = 0; k < gap; k++)
                _constants_store(&m, b, b);
        }
        _slp_isel_constants(&m, &a);
        _slp_mir_dce(&m, &a);
        for (ix = 0; ix < m.nr_ins; ix++)
            made += (m.ins[ix].nr_def == 1);
        want = ((iter & 1) ? 1 : nr) * ((nr == 4 && gap == 150 && !label) ? 1 : 5);
        if (made != want)
            TEST_FUNCTION_FAIL("%s, %wd pieces, gap %wd, label %d: %wd made, not %wd\n",
                    (iter & 1) ? "x86-64" : "arm64", nr, gap, label, made, want);
        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    /* random code: each use of a register is replaced by the same one, of
       the same value, which is there whichever way the code got to where the
       first was made, and was used not long before */
    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        slp_mir_struct m;
        slp_arena_struct a;
        slong n = n_randint(state, 300), nr_opnd, nr_vreg;
        uint32_t b, * old, * rep;
        ulong * val;
        slong * last, * nr_use, * nr_tied;
        uint8_t * here;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        m.arch = archs[iter % 2];
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[b].reg = 0;

        for (i = 0; i < n; i++)
        {
            ulong c[4];

            switch (n_randint(state, 16))
            {
                case 0:
                    _slp_mir_add(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = (uint32_t) m.nr_label++;
                    break;
                case 1:
                    for (k = n_randint(state, 150); k > 0; k--)
                        _constants_store(&m, b, b);
                    break;
                case 2: case 3:
                    /* (one made before, but not one that a tied op writes) */
                    ix = n_randint(state, m.nr_ins + 1) - 1;
                    if (ix >= 0 && m.ins[ix].nr_def == 1 && (ix + 1 == m.nr_ins
                                || !_constants_tied(&m, m.ins + ix + 1)))
                        _constants_store(&m, m.opnd[m.ins[ix].opnd], b);
                    break;
                default:
                    for (k = 0; k < 4; k++)
                        c[k] = 1 + n_randint(state, 2);
                    k = 1 + n_randint(state, 4);
                    _constants_store(&m, _constants_make(&m, c, k), b);
            }
        }

        nr_opnd = m.nr_opnd;
        nr_vreg = m.nr_vreg;
        old = flint_malloc((nr_opnd + 1) * sizeof(uint32_t));
        for (k = 0; k < nr_opnd; k++)
            old[k] = m.opnd[k];
        val = flint_calloc(nr_vreg, sizeof(ulong));
        last = flint_calloc(nr_vreg, sizeof(slong));
        nr_use = flint_calloc(nr_vreg, sizeof(slong));
        nr_tied = flint_calloc(nr_vreg, sizeof(slong));
        here = flint_calloc(nr_vreg, 1);

        _slp_isel_constants(&m, &a);

        rep = flint_malloc(nr_vreg * sizeof(uint32_t));
        for (k = 0; k < nr_vreg; k++)
            rep[k] = (uint32_t) k;
        for (k = 0; k < nr_opnd; k++)
            if (m.opnd[k] != old[k])
                rep[old[k]] = m.opnd[k];

        for (ix = 0; ix < m.nr_ins; ix++)
        {
            const slp_mins_struct * x = m.ins + ix;
            const uint32_t * o = m.opnd + x->opnd, * q = old + x->opnd;

            if (x->op == SLP_MIR_LABEL)
                memset(here, 0, nr_vreg);
            for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            {
                if (o[k] != rep[q[k]])
                    TEST_FUNCTION_FAIL("instruction %wd uses %u for %u\n", ix, o[k], q[k]);
                here[o[k]] = 1;
                last[o[k]] = ix;
                nr_use[o[k]]++;
            }
            if (_constants_tied(&m, x))
                nr_tied[o[1]]++;
            if (x->nr_def == 1)
            {
                uint32_t u = rep[o[0]];

                val[o[0]] = _constants_value(&m, x, val);
                here[o[0]] = 1;
                /* (u is there now, so also wherever o[0] is used) */
                if (u != o[0] && (u == b || !here[u] || val[u] != val[o[0]]
                            || ix - last[u] > 200))
                    TEST_FUNCTION_FAIL("%u replaced by %u at instruction %wd\n", o[0], u, ix);
                last[o[0]] = ix;
            }
        }
        for (k = 0; k < nr_vreg; k++)
            if (nr_tied[k] != 0 && nr_use[k] != 1)
                TEST_FUNCTION_FAIL("register %wd, written by a tied op, has %wd uses\n",
                        k, nr_use[k]);

        flint_free(old);
        flint_free(rep);
        flint_free(val);
        flint_free(last);
        flint_free(nr_use);
        flint_free(nr_tied);
        flint_free(here);
        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    TEST_FUNCTION_END(state);
}
