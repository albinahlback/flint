/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Scheduling of machine instructions.
 *
 * The dependency graph of a straight run of instructions has an edge from
 * i to j > i when j must stay after i:
 *
 *   - j reads a register that i is the last to write before it (read after
 *     write), j writes one that i reads after its last write before i
 *     (write after read), or both write it (write after write), as the
 *     machine IR is not SSA (two-address ops write the register they
 *     read).  The zero register is read only and orders nothing.
 *   - i is the last before j with an operand fixed to a register that an
 *     operand of j is fixed to as well (the ranges of such operands must
 *     not meet, see assign.c).
 *   - both access memory, one of them stores, and the words they touch may
 *     be the same: not if they are of distinct arrays (which do not
 *     overlap), nor if they have the same base and their offsets from it
 *     do not overlap.  (A base written between them orders them through
 *     its register.) */

#include "jit.h"

/* The base register of the memory access x of m, with the offset in bytes
 * from it of the first word that x touches (to *off), and the words it
 * touches (to *nr_word); SLP_NONE as the base if not known (indexed). */
static uint32_t
_addr(const slp_mir_struct * m, const slp_mins_struct * x, int64_t * off, slong * nr_word)
{
    const uint32_t * op = m->opnd + x->opnd;
    unsigned fl = _slp_mop_info(m, x->op)->flags;
    int pair = (fl & SLP_MOP_PAIR) != 0;

    *off = x->imm;
    *nr_word = 1 + pair;
    if (fl & SLP_MOP_INDEXED)
        return SLP_NONE;
    if (fl & SLP_MOP_FOLDED)
        return op[x->nr_def + 1];
    /* (post-indexed: at the base, stepped by imm after) */
    if (fl & SLP_MOP_TIED)
    {
        *off = 0;
        return op[x->nr_def];
    }
    return op[x->nr_def + ((fl & SLP_MOP_STORE) ? 1 + pair : 0)];
}

/* Whether the memory accesses x and y of m may touch a word in common. */
static int
_overlap(const slp_mir_struct * m, const slp_mins_struct * x, const slp_mins_struct * y)
{
    slong ax = _slp_mins_arr(x), ay = _slp_mins_arr(y), nx, ny;
    int64_t ox, oy;
    uint32_t bx, by;

    if (ax >= 0 && ay >= 0 && ax != ay)
        return 0;
    bx = _addr(m, x, &ox, &nx);
    by = _addr(m, y, &oy, &ny);
    if (bx == SLP_NONE || bx != by)
        return 1;
    return ox < oy + 8 * ny && oy < ox + 8 * nx;
}

int
_slp_dag(slp_dag_struct * D, const slp_mir_struct * m, slong top, slong n, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, nr_edge = 0, nr_mem = 0, nr_opnd = 0, i, j, k;
    slong * def, * head, * next, * from, * to, * mem;
    slong pin[64];              /* register -> the last instruction with an
                                   operand fixed to it, or -1 */

    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        unsigned c = x->op;

        if (c < SLP_MIR_TARGET ? (c != SLP_MIR_COPY)
                : (_slp_mop_info(m, c)->flags & (SLP_MOP_BRANCH | SLP_MOP_VARIABLE)) != 0)
            return 0;
        nr_opnd += x->nr_def + x->nr_use;
    }

    /* the last def of a register, and the uses since (a list through next) */
    def = _slp_arena_alloc(a, 2 * FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = def + nr_vreg;
    for (k = 0; k < nr_vreg; k++)
        def[k] = head[k] = -1;

    /* edges: at most a def and the uses before it, and the last instruction
       with an operand fixed to the same register, per operand, and the
       memory accesses before, per access */
    next = _slp_arena_alloc(a, 2 * (nr_opnd + 1) * sizeof(slong));
    from = _slp_arena_alloc(a, 2 * (3 * nr_opnd + n * n / 2 + 1) * sizeof(slong));
    to = from + 3 * nr_opnd + n * n / 2 + 1;
    mem = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(slong));
    for (j = 0; j < 64; j++)
        pin[j] = -1;

    for (i = 0, k = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];

            if (m->vreg[v].flags & SLP_VREG_ZERO)
                continue;
            if (def[v] >= 0)
            {
                from[nr_edge] = def[v];
                to[nr_edge++] = i;
            }
            next[k] = head[v];
            next[k + 1] = i;
            head[v] = k;
            k += 2;
        }
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = op[j];
            slong u;

            if (def[v] >= 0)
            {
                from[nr_edge] = def[v];
                to[nr_edge++] = i;
            }
            for (u = head[v]; u >= 0; u = next[u])
                if (next[u + 1] != i)
                {
                    from[nr_edge] = next[u + 1];
                    to[nr_edge++] = i;
                }
            head[v] = -1;
            def[v] = i;
        }

        for (j = 0; j < x->nr_def + x->nr_use; j++)
        {
            unsigned r = m->vreg[op[j]].reg;

            if (m->vreg[op[j]].cls != SLP_RC_GPR || r == SLP_NOREG
                    || (m->vreg[op[j]].flags & SLP_VREG_ZERO))
                continue;
            FLINT_ASSERT(r < 64);
            if (pin[r] >= 0 && pin[r] != i)
            {
                from[nr_edge] = pin[r];
                to[nr_edge++] = i;
            }
            pin[r] = i;
        }

        if (x->op >= SLP_MIR_TARGET
                && (_slp_mop_info(m, x->op)->flags & (SLP_MOP_LOAD | SLP_MOP_STORE)))
        {
            int st = (_slp_mop_info(m, x->op)->flags & SLP_MOP_STORE) != 0;

            for (j = 0; j < nr_mem; j++)
            {
                const slp_mins_struct * y = m->ins + top + mem[j];

                if ((st || (_slp_mop_info(m, y->op)->flags & SLP_MOP_STORE))
                        && _overlap(m, x, y))
                {
                    from[nr_edge] = mem[j];
                    to[nr_edge++] = i;
                }
            }
            mem[nr_mem++] = i;
        }
    }

    /* successors and predecessors, by instruction */
    D->first = _slp_arena_alloc(a, 2 * (n + 1) * sizeof(slong));
    D->pfirst = D->first + n + 1;
    D->succ = _slp_arena_alloc(a, 2 * (nr_edge + 1) * sizeof(slong));
    D->pred = D->succ + nr_edge + 1;
    for (i = 0; i <= n; i++)
        D->first[i] = D->pfirst[i] = 0;
    for (j = 0; j < nr_edge; j++)
    {
        D->first[from[j] + 1]++;
        D->pfirst[to[j] + 1]++;
    }
    for (i = 0; i < n; i++)
    {
        D->first[i + 1] += D->first[i];
        D->pfirst[i + 1] += D->pfirst[i];
    }
    for (j = 0; j < nr_edge; j++)
    {
        D->succ[D->first[from[j]]++] = to[j];
        D->pred[D->pfirst[to[j]]++] = from[j];
    }
    for (i = n; i > 0; i--)
    {
        D->first[i] = D->first[i - 1];
        D->pfirst[i] = D->pfirst[i - 1];
    }
    D->first[0] = D->pfirst[0] = 0;
    D->nr = n;

    return 1;
}
