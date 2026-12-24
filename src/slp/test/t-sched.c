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
#include "../x86.h"

/* Whether D has an edge from i to j, and whether j lists i as a
 * predecessor as often as i lists j as a successor. */
static int
_edge(const slp_dag_struct * D, slong i, slong j)
{
    slong k, ns = 0, np = 0;

    for (k = D->first[i]; k < D->first[i + 1]; k++)
        ns += (D->succ[k] == j);
    for (k = D->pfirst[j]; k < D->pfirst[j + 1]; k++)
        np += (D->pred[k] == i);
    if (ns != np)
        flint_abort();
    return ns != 0;
}

/* Edges of _slp_dag, and the order of _slp_sched, on x86-64 machine IR
 * (on any host). */
TEST_FUNCTION_START(slp_sched, state)
{
    slp_mir_struct m;
    slp_arena_struct a;
    slp_dag_struct D;
    uint32_t b0, b1, x, t0, t1, t2, y, z, r, h, l, r2, zz, w1, w2, f, f1, f2;
    slp_mins_ptr u;
    slong top, k;
    /* edges that must be there, and some that must not (-1 ends) */
    static const slong want[][2] = {
        { 0, 2 }, { 1, 4 }, { 2, 4 }, { 0, 5 }, { 1, 5 }, { 2, 5 }, { 3, 5 }, { 4, 5 },
        { 3, 6 }, { 1, 6 }, { 5, 6 }, { 0, 7 }, { 0, 8 }, { 7, 8 }, { 9, 10 }, { 10, 11 },
        { 3, 14 }, { 5, 14 }, { 14, 15 }, { 14, 16 }, { 14, 17 }, { 16, 17 },
        { -1, -1 } };
    static const slong not[][2] = {
        { 0, 1 }, { 1, 2 }, { 2, 3 }, { 0, 3 }, { 0, 4 }, { 3, 4 }, { 2, 6 }, { 0, 6 },
        { 12, 13 }, { 3, 15 }, { 15, 16 }, { 15, 17 }, { -1, -1 } };

    _slp_mir_init(&m);
    _slp_arena_init(&a);
    _slp_mir_reset(&m, SLP_ARCH_X86_64);

    b0 = _slp_mir_vreg(&m, SLP_RC_GPR);
    b1 = _slp_mir_vreg(&m, SLP_RC_GPR);
    x = _slp_mir_vreg(&m, SLP_RC_GPR);
    t0 = _slp_mir_vreg(&m, SLP_RC_GPR);
    t1 = _slp_mir_vreg(&m, SLP_RC_GPR);
    t2 = _slp_mir_vreg(&m, SLP_RC_GPR);
    y = _slp_mir_vreg(&m, SLP_RC_GPR);
    z = _slp_mir_vreg(&m, SLP_RC_GPR);
    r = _slp_mir_vreg(&m, SLP_RC_GPR);
    h = _slp_mir_vreg(&m, SLP_RC_GPR);
    l = _slp_mir_vreg(&m, SLP_RC_GPR);
    r2 = _slp_mir_vreg(&m, SLP_RC_GPR);
    zz = _slp_mir_vreg(&m, SLP_RC_GPR);
    w1 = _slp_mir_vreg(&m, SLP_RC_GPR);
    w2 = _slp_mir_vreg(&m, SLP_RC_GPR);
    f = _slp_mir_vreg(&m, SLP_RC_FPR);
    f1 = _slp_mir_vreg(&m, SLP_RC_FPR);
    f2 = _slp_mir_vreg(&m, SLP_RC_FPR);
    m.vreg[r].reg = X86_RDX;
    m.vreg[r2].reg = X86_RDX;
    m.vreg[zz].reg = X86_RBX;
    m.vreg[zz].flags |= SLP_VREG_ZERO;

    _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b0 })->imm = 0;
    _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b1 })->imm = 1;
    _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { x })->imm = 2;
    _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { f })->imm = SLP_FPR0;
    top = m.nr_ins;

    /* 0: t0 = [b0] of array 0 */
    u = _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t0, b0 });
    u->imm = 0;
    u->aux = 1;
    /* 1: [b0 + 8] = x (another word: not after 0) */
    u = _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, b0 });
    u->imm = 8;
    u->aux = 1;
    /* 2: [b0] = x (the word of 0, not of 1) */
    u = _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { x, b0 });
    u->imm = 0;
    u->aux = 1;
    /* 3: t1 = [b1] of array 1 (of another array than 0, 1, 2) */
    u = _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t1, b1 });
    u->imm = 0;
    u->aux = 2;
    /* 4: t2 = [b0 + 8 x] of array 0 (after the stores 1, 2; not the load 0) */
    u = _slp_mir_add(&m, X86M_LOADX, 1, 2, (const uint32_t []) { t2, b0, x });
    u->imm = 0;
    u->aux = 1;
    /* 5: [b1 + 8 x] = x, of an array not known: after every access */
    u = _slp_mir_add(&m, X86M_STOREX, 0, 3, (const uint32_t []) { x, b1, x });
    u->imm = 0;
    u->aux = 0;
    /* 6: y = t1 + [b0 + 8], folded: after 3 (t1), 1 (the word) and 5 */
    u = _slp_mir_add(&m, X86M_ADDM, 1, 2, (const uint32_t []) { y, t1, b0 });
    u->imm = 8;
    u->aux = 1;
    /* 7: z = t0; 8: t0 = 5 (after 0, its def, and 7, its use) */
    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { z, t0 });
    _slp_mir_add(&m, X86M_MOVI, 1, 0, (const uint32_t []) { t0 })->imm = 5;
    /* 9: rdx = x; 10: h, l = mulx rdx, x; 11: rdx = t1 (after 10) */
    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { r, x });
    _slp_mir_add(&m, X86M_MULX, 2, 2, (const uint32_t []) { h, l, r, x });
    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { r2, t1 });
    /* 12: w1 = zz; 13: w2 = zz, of the zero register: in either order */
    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { w1, zz });
    _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { w2, zz });
    /* vectors under the mask x, of array 1.  14: [b1 + 8 x + 64] = f: after
       every access of it (3), and before those that follow */
    u = _slp_mir_add(&m, X86M_VSTOREXK, 0, 4, (const uint32_t []) { f, b1, x, x });
    u->imm = 64;
    u->aux = 2;
    u->vec = 32;
    /* 15: f1 = [b1 + 256]; 16: [b1 + 1024] = f (others than 15) */
    u = _slp_mir_add(&m, X86M_VLOADK, 1, 2, (const uint32_t []) { f1, b1, x });
    u->imm = 256;
    u->aux = 2;
    u->vec = 32;
    u = _slp_mir_add(&m, X86M_VSTOREK, 0, 3, (const uint32_t []) { f, b1, x });
    u->imm = 1024;
    u->aux = 2;
    u->vec = 32;
    /* 17: f2 = [b1 + 8 x] (after the stores) */
    u = _slp_mir_add(&m, X86M_VLOADXK, 1, 3, (const uint32_t []) { f2, b1, x, x });
    u->imm = 0;
    u->aux = 2;
    u->vec = 32;

    if (!_slp_dag(&D, &m, top, m.nr_ins - top, &a) || D.nr != m.nr_ins - top)
        TEST_FUNCTION_FAIL("not a straight run\n");
    for (k = 0; want[k][0] >= 0; k++)
        if (!_edge(&D, want[k][0], want[k][1]))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("no edge %wd -> %wd\n", want[k][0], want[k][1]);
        }
    for (k = 0; not[k][0] >= 0; k++)
        if (_edge(&D, not[k][0], not[k][1]))
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("edge %wd -> %wd\n", not[k][0], not[k][1]);
        }

    /* with the arguments, not a straight run of target ops and copies */
    _slp_arena_reset(&a);
    if (_slp_dag(&D, &m, 0, m.nr_ins, &a))
        TEST_FUNCTION_FAIL("arguments taken\n");

    /* the pass: c = b (a copy in the run, as of an argument), nr loads t[i]
       = [c + 8 i], then s = t[0] + ... + t[nr - 1], stored: with 20, more
       than the 15 registers are live in that order, and each load goes just
       before its use (c, which they all read, then live longer); with 8,
       none moves */
    for (k = 0; k < 2; k++)
    {
        slong nr = (k == 0) ? 20 : 8, i, j, seen;
        uint32_t b, c, s, t[20];

        _slp_arena_reset(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        c = _slp_mir_vreg(&m, SLP_RC_GPR);
        s = _slp_mir_vreg(&m, SLP_RC_GPR);
        for (i = 0; i < nr; i++)
            t[i] = _slp_mir_vreg(&m, SLP_RC_GPR);
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        top = m.nr_ins;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { c, b });
        for (i = 0; i < nr; i++)
        {
            u = _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { t[i], c });
            u->imm = 8 * i;
            u->aux = 1;
        }
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { s, t[0] });
        for (i = 1; i < nr; i++)
            _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { s, s, t[i] });
        u = _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { s, c });
        u->imm = 8 * nr;
        u->aux = 2;

        _slp_sched(&m, &a);

        if (m.nr_ins != top + 2 * nr + 2 || m.ins[top].op != SLP_MIR_COPY)
            TEST_FUNCTION_FAIL("instructions lost\n");
        for (i = top + 1, seen = 0; i < m.nr_ins; i++)
        {
            const slp_mins_struct * x = m.ins + i;
            const uint32_t * op = m.opnd + x->opnd;

            if (k == 1 && x->op != ((i < top + 1 + nr) ? X86M_LOAD
                        : (i == top + 1 + nr) ? SLP_MIR_COPY : (i < m.nr_ins - 1) ? X86M_ADD : X86M_STORE))
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("moved with registers to spare\n");
            }
            if (x->op == X86M_LOAD)
            {
                j = x->imm / 8;
                if (seen & (WORD(1) << j))
                    TEST_FUNCTION_FAIL("load twice\n");
                seen |= WORD(1) << j;
            }
            else if (x->op != X86M_STORE)
            {
                /* its load before it, and (but for t[0], t[1]) just before */
                j = op[x->nr_def + x->nr_use - 1] - t[0];
                if (!(seen & (WORD(1) << j))
                        || (k == 0 && j >= 2 && (m.ins[i - 1].op != X86M_LOAD
                                || m.ins[i - 1].imm != 8 * j)))
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("load of t[%wd] not sunk to its use\n", j);
                }
            }
            else if (i != m.nr_ins - 1)
                TEST_FUNCTION_FAIL("store not last\n");
        }
    }

    /* stores up, where that lowers the registers live at once: c = b; w[i]
       = A[i] for i < 6; R[i] = w[i]; then A[7] = w[0] (of the array of the
       loads: after the last) and [u] = w[0], of an array not known (after
       every access before it): each R[i] goes right after w[i] is made; and
       with k = 1, then s = w[0] + ... + w[5], so that w[i] lives on anyway:
       nothing moves */
    for (k = 0; k < 2; k++)
    {
        uint32_t b, rb, ub, c, w[6], sm;
        slong pos[16], i, nr0;

        _slp_arena_reset(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        b = _slp_mir_vreg(&m, SLP_RC_GPR);
        rb = _slp_mir_vreg(&m, SLP_RC_GPR);
        ub = _slp_mir_vreg(&m, SLP_RC_GPR);
        c = _slp_mir_vreg(&m, SLP_RC_GPR);
        sm = _slp_mir_vreg(&m, SLP_RC_GPR);
        for (i = 0; i < 6; i++)
            w[i] = _slp_mir_vreg(&m, SLP_RC_GPR);
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { b })->imm = 0;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { rb })->imm = 1;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, (const uint32_t []) { ub })->imm = 2;
        top = m.nr_ins;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { c, b });
        for (i = 0; i < 6; i++)
        {
            u = _slp_mir_add(&m, X86M_LOAD, 1, 1, (const uint32_t []) { w[i], c });
            u->imm = 8 * i;
            u->aux = 1;
        }
        for (i = 0; i < 6; i++)
        {
            u = _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { w[i], rb });
            u->imm = 8 * i;
            u->aux = 2;
        }
        u = _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { w[0], c });
        u->imm = 56;
        u->aux = 1;
        _slp_mir_add(&m, X86M_STORE, 0, 2, (const uint32_t []) { w[0], ub })->aux = 0;
        if (k == 1)
        {
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { sm, w[0] });
            for (i = 1; i < 6; i++)
                _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { sm, sm, w[i] });
            _slp_mir_add(&m, SLP_MIR_RET, 0, 1, (const uint32_t []) { sm });
        }
        nr0 = m.nr_ins;

        _slp_sched(&m, &a);

        if (m.nr_ins != nr0)
            TEST_FUNCTION_FAIL("stores up: instructions lost\n");
        /* pos[i]: of the load of A[i] (i < 6), of the store of R[i - 8]
           (8 <= i < 14), of the store to A (14) and to [u] (15) */
        for (i = 0; i < 16; i++)
            pos[i] = -1;
        for (i = top; i < m.nr_ins; i++)
        {
            const slp_mins_struct * x = m.ins + i;

            if (x->op == X86M_LOAD)
                pos[x->imm / 8] = i;
            else if (x->op == X86M_STORE && x->aux == 2)
                pos[8 + x->imm / 8] = i;
            else if (x->op == X86M_STORE)
                pos[(x->aux == 1) ? 14 : 15] = i;
        }
        for (i = 0; i < 6; i++)
            if ((k == 0 && pos[8 + i] != pos[i] + 1) || (k == 1 && pos[8 + i] != top + 7 + i))
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("stores up, case %wd: R[%wd] not where it should be\n", k, i);
            }
        if (pos[14] < pos[5] || pos[15] < pos[14] || pos[15] < pos[13])
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("stores up, case %wd: stores of A or [u] moved past an access\n", k);
        }
    }

    _slp_arena_clear(&a);
    _slp_mir_clear(&m);

    TEST_FUNCTION_END(state);
}
