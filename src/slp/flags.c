/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "jit.h"

/* The flags are one register: an instruction that defines flags writes
 * them, and so ends any other value they held that is still live, as does
 * one that clobbers them (SLP_MOP_CLOBBER).  Such a
 * value is moved: set to a general register (its home) after each def,
 * and made again in the flags from it before each use, which writes the
 * flags too, and so ends any other value live there.  A parallel copy
 * writes none: flags it defines are those of its source, live there (so
 * the flags live at any point are all the same flags, as all others were
 * ended).
 *
 * What is live is found backwards, on the paths of the code: at a branch,
 * what is live at its label (and, unless it is always taken, after it).
 * A branch back reads what is live at its label from the walk before,
 * starting from nothing, so the walk is repeated until that is the same;
 * as it is if values moved, as a moved value is live no more (it is in a
 * general register), but the uses of it already walked may now need it
 * made again, ending others. */

/* What the walks need of an instruction (at most one flags def and use). */
#define _LABEL  1
#define _BRANCH 2
#define _JUMP   4               /* always taken */
#define _RET    8
#define _COPY   16
#define _HOME   32              /* reads moved flags from the home: a cset */
#define _BACK   64              /* a branch back */
#define _CLOBBER 128            /* writes the flags, defining none */

typedef struct
{
    slong ix;
    uint32_t def;               /* flags defined, or SLP_NONE */
    uint32_t use;               /* flags used, or SLP_NONE */
    uint32_t label;
    uint32_t kind;
}
_flags_ins;

typedef struct
{
    uint8_t * spilled;
    uint32_t * live;            /* the flags live */
    slong * pos;                /* index of each in live, or -1 */
    slong nr_live;
    uint32_t ** in;             /* the flags live at each label */
    slong * nr_in;
    uint8_t * stamp;
    slp_arena_ptr a;
    const slp_vreg_struct * vreg;
    int more;                   /* moved one in this walk */
    int again;                  /* what is live at a label branched back to changed */
    int back;                   /* a branch back was seen */
    int fail;                   /* moved one with no condition */
}
_flags_struct;

static void
_add(_flags_struct * F, uint32_t v)
{
    if (F->pos[v] < 0)
    {
        F->pos[v] = F->nr_live;
        F->live[F->nr_live++] = v;
    }
}

static void
_remove(_flags_struct * F, uint32_t v)
{
    slong i = F->pos[v];
    uint32_t u;

    if (i < 0)
        return;
    u = F->live[--F->nr_live];
    F->live[i] = u;
    F->pos[u] = i;
    F->pos[v] = -1;
}

static void
_clear(_flags_struct * F)
{
    while (F->nr_live > 0)
        F->pos[F->live[--F->nr_live]] = -1;
}

/* Moves all live flags but keep. */
static void
_end_live(_flags_struct * F, uint32_t keep)
{
    slong i;

    for (i = 0; i < F->nr_live; )
    {
        uint32_t v = F->live[i];

        if (v == keep)
        {
            i++;
            continue;
        }

        F->spilled[v] = 1;
        F->more = 1;
        F->fail |= (F->vreg[v].cc == SLP_NOCC);
        _remove(F, v);
    }
}

static void _slp_arm64_flags_spill(slp_mir_ptr m, const uint8_t * spilled,
        const _flags_ins * E, slong nr_e, slp_arena_ptr a);

/* One instruction, backwards, from what is live after it to before it. */
static void
_walk(_flags_struct * F, const _flags_ins * e)
{
    slong k;

    if (e->kind & _LABEL)
    {
        slong l = e->label, changed = (F->nr_in[l] != F->nr_live);

        if (!changed)
        {
            for (k = 0; k < F->nr_in[l]; k++)
                F->stamp[F->in[l][k]] = 1;
            for (k = 0; k < F->nr_live; k++)
                changed |= !F->stamp[F->live[k]];
            for (k = 0; k < F->nr_in[l]; k++)
                F->stamp[F->in[l][k]] = 0;
        }
        if (changed)
        {
            F->in[l] = _slp_arena_alloc(F->a, FLINT_MAX(F->nr_live, 1) * sizeof(uint32_t));
            memcpy(F->in[l], F->live, F->nr_live * sizeof(uint32_t));
            F->nr_in[l] = F->nr_live;
            /* (seen again, if a branch back reads it) */
            F->again |= F->back;
        }
        return;
    }

    if (e->kind & (_RET | _JUMP))
        _clear(F);

    if (e->kind & _BRANCH)
    {
        slong l = e->label;

        for (k = 0; k < F->nr_in[l]; k++)
            if (!F->spilled[F->in[l][k]])
                _add(F, F->in[l][k]);
        F->back |= ((e->kind & _BACK) != 0);
    }

    if (e->def != SLP_NONE)
    {
        if (!(e->kind & _COPY))
            _end_live(F, e->def);
        _remove(F, e->def);
    }

    if (e->kind & _CLOBBER)
        _end_live(F, SLP_NONE);

    if (e->use != SLP_NONE)
    {
        if (!F->spilled[e->use])
            _add(F, e->use);
        else if (!(e->kind & _HOME) && !((e->kind & _COPY) && F->spilled[e->def]))
        {
            /* made again before it */
            _end_live(F, SLP_NONE);
        }
    }
}

int
_slp_flags(slp_mir_ptr m, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, nr_ins = m->nr_ins, nr_e = 0, ix, k, v;
    const slp_mop_info_struct * info = _slp_mop_info(m, SLP_MIR_TARGET);
    _flags_struct F;
    _flags_ins * E;
    uint8_t * seen;             /* used (in the first walk: after) */
    uint8_t * at;               /* labels passed (in the first walk) */
    int has_flags = 0;

    F.spilled = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    F.live = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(uint32_t));
    F.pos = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    F.stamp = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    F.in = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(uint32_t *));
    F.nr_in = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));
    F.a = a;
    F.vreg = m->vreg;
    F.nr_live = 0;
    F.more = F.again = F.back = F.fail = 0;
    E = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(_flags_ins));
    seen = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    at = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1));
    memset(F.spilled, 0, FLINT_MAX(nr_vreg, 1));
    memset(F.stamp, 0, FLINT_MAX(nr_vreg, 1));
    memset(seen, 0, FLINT_MAX(nr_vreg, 1));
    memset(at, 0, FLINT_MAX(m->nr_label, 1));
    for (v = 0; v < nr_vreg; v++)
        F.pos[v] = -1;
    for (k = 0; k < m->nr_label; k++)
    {
        F.nr_in[k] = 0;
        F.in[k] = NULL;
    }

    /* The first walk, over all instructions: keeps those that matter to
       the flags, and makes an instruction whose flags are never used one
       that sets none (its def is first, and only a copy uses before its
       def). */
    for (ix = nr_ins - 1; ix >= 0; ix--)
    {
        slp_mins_ptr x = m->ins + ix;
        uint32_t * o = m->opnd + x->opnd;
        _flags_ins e;

        e.ix = ix;
        e.def = e.use = SLP_NONE;
        e.kind = 0;
        e.label = x->aux;

        if (x->op == SLP_MIR_LABEL)
        {
            e.kind = _LABEL;
            at[x->aux] = 1;
        }
        else if (x->op == SLP_MIR_RET)
            e.kind = _RET;
        else if (x->op == SLP_MIR_COPY)
            e.kind = _COPY;
        else if (x->op >= SLP_MIR_TARGET)
        {
            unsigned fl = info[x->op - SLP_MIR_TARGET].flags;

            if (!(fl & (SLP_MOP_FLAGS | SLP_MOP_BRANCH | SLP_MOP_CLOBBER)))
            {
#if FLINT_WANT_ASSERT
                for (k = 0; k < x->nr_def + x->nr_use; k++)
                    FLINT_ASSERT(m->vreg[o[k]].cls != SLP_RC_FLAGS);
#endif
                continue;
            }
            if (fl & SLP_MOP_BRANCH)
                e.kind = _BRANCH | ((fl & SLP_MOP_JUMP) ? _JUMP : 0) | (at[x->aux] ? 0 : _BACK);
            if (m->arch == SLP_ARCH_ARM64 && x->op == A64M_CSET)
                e.kind |= _HOME;
        }
        else
            continue;

        for (k = 0; k < x->nr_def; k++)
            if (m->vreg[o[k]].cls == SLP_RC_FLAGS)
            {
                FLINT_ASSERT(e.def == SLP_NONE);
                e.def = o[k];
            }
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            if (m->vreg[o[k]].cls == SLP_RC_FLAGS)
            {
                FLINT_ASSERT(e.use == SLP_NONE || e.use == o[k]);
                e.use = o[k];
                seen[o[k]] = 1;
            }

        if (e.def != SLP_NONE && !seen[e.def] && !(e.kind & _COPY) && x->nr_def >= 2)
        {
            unsigned op;

            switch (m->arch)
            {
                case SLP_ARCH_ARM64: op = _slp_arm64_no_flags(x->op); break;
                case SLP_ARCH_X86_64: op = _slp_x86_no_flags(x->op); break;
                default: op = 0;
            }
            if (op != 0)
            {
                for (k = 0; o[k] != e.def; k++)
                    ;
                memmove(o + k, o + k + 1, (x->nr_def + x->nr_use - k - 1) * sizeof(uint32_t));
                x->nr_def--;
                x->op = (uint16_t) op;
                e.def = SLP_NONE;
            }
        }

        if (x->op >= SLP_MIR_TARGET && (info[x->op - SLP_MIR_TARGET].flags & SLP_MOP_CLOBBER))
            e.kind |= _CLOBBER;

        has_flags |= (e.def != SLP_NONE || e.use != SLP_NONE);
        if (e.kind != 0 || e.def != SLP_NONE || e.use != SLP_NONE)
        {
            E[nr_e++] = e;
            _walk(&F, &e);
        }
    }

    if (!has_flags)
        return SLP_SUCCESS;

    /* again, while values were moved (their uses walked may now need them
       made again) or what is live at a label branched back to changed */
    while (F.more || F.again)
    {
        F.more = F.again = 0;
        _clear(&F);
        for (k = 0; k < nr_e; k++)
            _walk(&F, E + k);
    }

    if (F.fail)
        return SLP_ERR_UNSUPPORTED;

    for (k = 0; k < nr_e; k++)
        if ((E[k].def != SLP_NONE && F.spilled[E[k].def]) || (E[k].use != SLP_NONE && F.spilled[E[k].use]))
            break;
    if (k == nr_e)
        return SLP_SUCCESS;

    switch (m->arch)
    {
        case SLP_ARCH_ARM64:
            _slp_arm64_flags_spill(m, F.spilled, E, nr_e, a);
            break;
        default:
            return SLP_ERR_UNSUPPORTED;
    }

    return SLP_SUCCESS;
}

/* arm64 *********************************************************************/

static int
_is_flags(const slp_mir_struct * m, uint32_t v)
{
    return m->vreg[v].cls == SLP_RC_FLAGS;
}

/* New flags, made from g as condition cc, before what comes next. */
static uint32_t
_a64_test(slp_mir_ptr m, uint32_t g, int cc)
{
    uint32_t f = _slp_mir_vreg(m, SLP_RC_FLAGS), o[2];
    int64_t imm;
    unsigned op = _slp_a64_test(cc, &imm);

    m->vreg[f].cc = (uint8_t) cc;
    o[0] = f;
    o[1] = g;
    _slp_mir_add(m, op, 1, 1, o)->imm = imm;
    return f;
}

/* (the instructions not changed are copied as they are, and keep their
   operands, which the new ones follow) */
static void
_slp_arm64_flags_spill(slp_mir_ptr m, const uint8_t * spilled, const _flags_ins * E, slong nr_e,
        slp_arena_ptr a)
{
    slong nr_ins = m->nr_ins, nr_vreg = m->nr_vreg, done = 0, i, k, v;
    slp_mins_struct * ins = _slp_arena_alloc(a, FLINT_MAX(nr_ins, 1) * sizeof(slp_mins_struct));
    uint32_t * home = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1) * sizeof(uint32_t));
    uint32_t ops[2 * 256], o[2 * 256];

    memcpy(ins, m->ins, nr_ins * sizeof(slp_mins_struct));
    m->nr_ins = 0;

    for (v = 0; v < nr_vreg; v++)
        home[v] = spilled[v] ? _slp_mir_vreg(m, SLP_RC_GPR) : SLP_NONE;

    for (i = nr_e - 1; i >= -1; i--)
    {
        slong ix = (i >= 0) ? E[i].ix : nr_ins;
        const slp_mins_struct * x;
        slong nd, nu;
        slp_mins_ptr y;
        int cc;

        if (i >= 0 && !((E[i].def != SLP_NONE && spilled[E[i].def])
                        || (E[i].use != SLP_NONE && spilled[E[i].use])))
            continue;

        /* those before, unchanged */
        _slp_mir_fit_ins(m, m->nr_ins + (ix - done));
        memcpy(m->ins + m->nr_ins, ins + done, (ix - done) * sizeof(slp_mins_struct));
        m->nr_ins += ix - done;
        done = ix + 1;
        if (i < 0)
            break;

        x = ins + ix;
        nd = x->nr_def;
        nu = x->nr_use;
        cc = x->cc;
        memcpy(o, m->opnd + x->opnd, (nd + nu) * sizeof(uint32_t));

        if (x->op == SLP_MIR_COPY)
        {
            slong remade = -1;

            /* The flags of d are those of s, but its condition may be the
               negation of that of s (as for a NOT, carried by a loop).
               Sets of homes first, as a test writes the flags. */
            for (k = 0; k < nd; k++)
            {
                uint32_t d = o[k], s = o[nd + k], g, q[2];

                ops[k] = d;
                ops[nd + k] = s;
                if (!_is_flags(m, d))
                    continue;
                if (spilled[d])
                {
                    ops[k] = home[d];
                    if (!spilled[s])
                    {
                        g = _slp_mir_vreg(m, SLP_RC_GPR);
                        q[0] = g;
                        q[1] = s;
                        _slp_mir_add(m, A64M_CSET, 1, 1, q)->cc = m->vreg[d].cc;
                        ops[nd + k] = g;
                    }
                    else if (m->vreg[d].cc == m->vreg[s].cc)
                        ops[nd + k] = home[s];
                    else
                    {
                        FLINT_ASSERT(m->vreg[d].cc == (uint8_t) A64_INVERT(m->vreg[s].cc));
                        g = _slp_mir_vreg(m, SLP_RC_GPR);
                        q[0] = g;
                        q[1] = home[s];
                        _slp_mir_add(m, A64M_EORI, 1, 1, q)->imm = 1;
                        ops[nd + k] = g;
                    }
                }
                else if (spilled[s])
                {
                    FLINT_ASSERT(remade < 0);
                    remade = k;
                }
            }
            if (remade >= 0)
            {
                uint32_t s = o[nd + remade];

                /* the flags of s, read as d's condition */
                ops[nd + remade] = _a64_test(m, home[s], m->vreg[s].cc);
            }

            y = _slp_mir_add(m, SLP_MIR_COPY, nd, nu, ops);
            y->aux = x->aux;
            y->imm = x->imm;
            continue;
        }

        memcpy(ops, o, (nd + nu) * sizeof(uint32_t));

        for (k = 0; k < nu; k++)
        {
            uint32_t u = o[nd + k];
            int ucc = m->vreg[u].cc;

            if (!_is_flags(m, u) || !spilled[u])
                continue;

            FLINT_ASSERT(ucc != SLP_NOCC);
            if (x->op == A64M_CSET)
            {
                /* the home, or its negation */
                FLINT_ASSERT(cc == ucc || cc == (int) A64_INVERT(ucc));
                ops[1] = home[u];
                if (cc == ucc)
                    _slp_mir_add(m, SLP_MIR_COPY, 1, 1, ops);
                else
                    _slp_mir_add(m, A64M_EORI, 1, 1, ops)->imm = 1;
                break;
            }

            if (x->op == A64M_ADC || x->op == A64M_ADCS || x->op == A64M_SBC || x->op == A64M_SBCS)
            {
                /* the same carry flag (C is the home, or its negation) */
                FLINT_ASSERT(ucc == A64_HS || ucc == A64_LO);
                ops[nd + k] = _a64_test(m, home[u], ucc);
            }
            else
            {
                /* a condition: the home is not zero */
                FLINT_ASSERT(cc == ucc || cc == (int) A64_INVERT(ucc));
                ops[nd + k] = _a64_test(m, home[u], A64_NE);
                cc = (cc == ucc) ? A64_NE : A64_EQ;
            }
        }
        if (k < nu)
            continue;

        for (k = 0; k < nd; k++)
            if (_is_flags(m, o[k]) && spilled[o[k]])
            {
                ops[k] = _slp_mir_vreg(m, SLP_RC_FLAGS);
                m->vreg[ops[k]].cc = m->vreg[o[k]].cc;
            }

        y = _slp_mir_add(m, x->op, nd, nu, ops);
        y->cc = (uint8_t) cc;
        y->aux = x->aux;
        y->imm = x->imm;

        for (k = 0; k < nd; k++)
            if (ops[k] != o[k])
            {
                uint32_t q[2];

                q[0] = home[o[k]];
                q[1] = ops[k];
                _slp_mir_add(m, A64M_CSET, 1, 1, q)->cc = m->vreg[o[k]].cc;
            }
    }
}
