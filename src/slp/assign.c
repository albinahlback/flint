/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdlib.h>
#include "jit.h"

/* Register assignment by linear scan over the order of the instructions:
 * each virtual register keeps one register for its live range.  At each
 * instruction, the registers whose ranges end there are freed before the
 * defs get theirs (one machine instruction reads its operands before it
 * writes), except those defined there, freed after.  The ranges are
 * intervals of one line, so this needs no more registers than are live at
 * once, which _slp_spill has seen to.
 *
 * Registers given before (pinned, by isel for operands that must be in a
 * certain register) are kept, and reserve their register on their range:
 * another value only takes a register if no pinned range of it starts in
 * its own, and that may leave none for it.  Such a value is marked
 * SLP_VREG_EVICT, to be spilled before trying again (see _slp_regalloc). */

/* The registers that may be given, in the order they are tried: those the
 * caller saves first. */
static const uint8_t _arm64_gpr[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30
};

/* (rax, rcx and rdx late, as isel pins them; rsp never) */
static const uint8_t _x86_gpr[] = {
    8, 9, 10, 11, 6, 7, 1, 2, 0,        /* r8-r11, rsi, rdi, rcx, rdx, rax */
    3, 5, 12, 13, 14, 15                /* rbx, rbp, r12-r15 */
};

slong
_slp_regs(const uint8_t ** order, slp_arch_t arch)
{
    switch (arch)
    {
        case SLP_ARCH_ARM64:
            *order = _arm64_gpr;
            return sizeof(_arm64_gpr);
        case SLP_ARCH_X86_64:
            *order = _x86_gpr;
            return sizeof(_x86_gpr);
        default:
            *order = NULL;
            return 0;
    }
}

/* Whether vreg v is a def of x. */
static int
_defines(const slp_mir_struct * m, slp_mins_srcptr x, slong v)
{
    slong k;

    for (k = 0; k < x->nr_def; k++)
        if (m->opnd[x->opnd + k] == (uint32_t) v)
            return 1;
    return 0;
}

/* The pinned ranges, by register: those of register r are pin[first[r]],
 * pin[first[r] + 1], ... (in the order of their starts) up to first[r + 1],
 * and cur[r] is the first of them not before the instruction being
 * assigned. */

/* (general registers are numbered below 32 on every target) */
#define NR_REGS 32

typedef struct
{
    slong start;
    slong vreg;
}
_pin_struct;

typedef struct
{
    slong first[NR_REGS + 1];
    slong cur[NR_REGS];
    _pin_struct * pin;
}
_fixed_struct;

static int
_pin_cmp(const void * x, const void * y)
{
    slong a = ((const _pin_struct *) x)->start, b = ((const _pin_struct *) y)->start;

    return (a > b) - (a < b);
}

static void
_fixed_init(_fixed_struct * F, const slp_mir_struct * m, const slp_live_struct * L,
        const uint8_t * pinned, slong n, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, v, r, i;
    slong * count = F->first + 1;

    for (r = 0; r <= NR_REGS; r++)
        F->first[r] = 0;
    for (r = 0; r < NR_REGS; r++)
        F->cur[r] = 0;
    if (n == 0)
        return;

    for (v = 0; v < nr_vreg; v++)
        if (pinned[v])
        {
            FLINT_ASSERT(m->vreg[v].reg < NR_REGS);
            count[m->vreg[v].reg]++;
        }
    for (r = 0; r < NR_REGS; r++)
        F->first[r + 1] += F->first[r];
    for (r = 0; r < NR_REGS; r++)
        F->cur[r] = F->first[r];

    F->pin = _slp_arena_alloc(a, n * sizeof(_pin_struct));

    /* by register, in the order of the virtual registers, which is mostly
       that of their starts already (isel and _slp_spill make them in the
       order of the code); those of a register that are not are sorted */
    for (v = 0; v < nr_vreg; v++)
        if (pinned[v])
        {
            _pin_struct * p = F->pin + F->cur[m->vreg[v].reg]++;

            p->start = L->start[v];
            p->vreg = v;
        }

    for (r = 0; r < NR_REGS; r++)
    {
        slong lo = F->first[r], hi = F->first[r + 1];

        for (i = lo + 1; i < hi && F->pin[i - 1].start <= F->pin[i].start; i++)
            ;
        if (i < hi)
            qsort(F->pin + lo, hi - lo, sizeof(_pin_struct), _pin_cmp);
        F->cur[r] = lo;
    }
}

/* Whether register r is pinned by another range than v's in [s, e], v's
 * range, where s is the instruction being assigned: one starting before e,
 * or at e if v is defined there, as then v holds r while the defs are
 * made. */
static int
_fixed_clash(_fixed_struct * F, const slp_mir_struct * m, unsigned r, slong v, slong s, slong e)
{
    slong i;

    /* (most registers are pinned nowhere ahead) */
    if (F->cur[r] == F->first[r + 1])
        return 0;

    while (F->cur[r] < F->first[r + 1] && F->pin[F->cur[r]].start < s)
        F->cur[r]++;

    for (i = F->cur[r]; i < F->first[r + 1] && F->pin[i].start <= e; i++)
        if (F->pin[i].vreg != v && (F->pin[i].start < e || e == s || _defines(m, m->ins + e, v)))
            return 1;

    return 0;
}

int
_slp_assign(slp_mir_ptr m, const slp_live_struct * L, slp_arena_ptr a)
{
    const uint8_t * order;
    slong nr_order = _slp_regs(&order, m->arch);
    slong nr_vreg = m->nr_vreg, nr_evict = 0, nr_pinned = 0, ix, k, v;
    slong * head, * next;
    uint8_t * pinned;
    _fixed_struct F;
    uint64_t busy = 0;

    if (nr_order == 0)
        return SLP_ERR_UNSUPPORTED;

    next = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1) * sizeof(slong));
    pinned = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));

    /* the registers by where their ranges end */
    for (ix = 0; ix < m->nr_ins; ix++)
        head[ix] = -1;
    for (v = 0; v < nr_vreg; v++)
    {
        pinned[v] = 0;
        if (L->start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR)
        {
            next[v] = head[L->end[v]];
            head[L->end[v]] = v;
            if (m->vreg[v].reg != SLP_NOREG && !(m->vreg[v].flags & SLP_VREG_ZERO))
            {
                pinned[v] = 1;
                nr_pinned++;
            }
        }
    }

    _fixed_init(&F, m, L, pinned, nr_pinned, a);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * def = m->opnd + x->opnd;
        const uint32_t * use = def + x->nr_def;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);

        for (v = head[ix]; v >= 0; v = next[v])
            if (!_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG)
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);

        for (k = 0; k < x->nr_def; k++)
        {
            slp_vreg_struct * r = m->vreg + def[k];
            unsigned want;
            slong j;

            /* (the flags are one register, which _slp_flags has seen to) */
            if (r->cls == SLP_RC_FLAGS)
            {
                r->reg = 0;
                continue;
            }

            /* in a slot (an operand of a copy) */
            if (r->spill != SLP_NONE)
                continue;

            if (L->start[def[k]] < ix)
            {
                /* defined again, in its register (or evicted) */
                FLINT_ASSERT(r->reg == SLP_NOREG ? (r->flags & SLP_VREG_EVICT) != 0
                                                 : ((busy >> r->reg) & 1) != 0);
                continue;
            }

            if (pinned[def[k]])
            {
                /* (pinned ranges of a register do not meet, and other
                   values keep off them) */
                FLINT_ASSERT(!((busy >> r->reg) & 1));
                if ((busy >> r->reg) & 1)
                    return SLP_ERR_UNSUPPORTED;
                busy |= UINT64_C(1) << r->reg;
                continue;
            }

            want = r->pref;
            if (k == 0 && (info->flags & SLP_MOP_TIED))
                want = m->vreg[use[0]].reg;
            else if (x->op == SLP_MIR_COPY && m->vreg[use[k]].spill == SLP_NONE)
                want = m->vreg[use[k]].reg;     /* no move, if free */

            if (want != SLP_NOREG && !((busy >> want) & 1)
                    && !_fixed_clash(&F, m, want, def[k], ix, L->end[def[k]]))
                r->reg = (uint8_t) want;
            else if (k == 0 && (info->flags & SLP_MOP_TIED))
                j = nr_order;           /* (it can have no other) */
            else
            {
                for (j = 0; j < nr_order; j++)
                    if (!((busy >> order[j]) & 1)
                            && !_fixed_clash(&F, m, order[j], def[k], ix, L->end[def[k]]))
                        break;
                if (j < nr_order)
                    r->reg = order[j];
            }

            if (r->reg == SLP_NOREG)
            {
                /* to be spilled; temporaries live around one instruction
                   and have nothing to give */
                if (r->flags & SLP_VREG_TEMP)
                    return SLP_ERR_UNSUPPORTED;
                r->flags |= SLP_VREG_EVICT;
                nr_evict++;
                continue;
            }

            busy |= UINT64_C(1) << r->reg;
        }

        /* ranges ending at a def (values never used) */
        for (v = head[ix]; v >= 0; v = next[v])
            if (_defines(m, x, v) && m->vreg[v].reg != SLP_NOREG)
                busy &= ~(UINT64_C(1) << m->vreg[v].reg);
    }

    if (nr_evict == 0)
        return SLP_SUCCESS;

    /* (to try again from the start) */
    for (v = 0; v < nr_vreg; v++)
        if (!pinned[v] && m->vreg[v].cls == SLP_RC_GPR && L->start[v] >= 0)
            m->vreg[v].reg = SLP_NOREG;

    return SLP_ASSIGN_EVICT;
}

/* Rounds of spilling and assigning before giving up. */
#define SLP_REGALLOC_ROUNDS 4

int
_slp_regalloc(slp_mir_ptr m, slp_arena_ptr a)
{
    slp_live_struct L;
    int status, round;

    _slp_live(&L, m, a);
    status = _slp_spill(m, &L, a);

    for (round = 0; status == SLP_SUCCESS; round++)
    {
        status = _slp_assign(m, &L, a);
        if (status != SLP_ASSIGN_EVICT)
            break;
        if (round + 1 == SLP_REGALLOC_ROUNDS)
            return SLP_ERR_UNSUPPORTED;
        status = _slp_spill_evicted(m, &L, a);
    }

    return status;
}
