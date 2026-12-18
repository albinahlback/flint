/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "jit.h"

extern const slp_mop_info_struct _slp_arm64_mop_info[];
extern const slp_mop_info_struct _slp_x86_mop_info[];

static const slp_mop_info_struct _pseudo_info[] = {
    { "arg",   0, 0, 1, 0, 0 },
    { "ret",   0, 0, 0, 0, SLP_MOP_VARIABLE },
    { "label", 0, 0, 0, 0, 0 },
    { "copy",  0, 0, 0, 0, SLP_MOP_VARIABLE },
    { "spill", 0, 0, 0, 1, 0 },
    { "reload", 0, 0, 1, 0, 0 },
};

const slp_mop_info_struct *
_slp_mop_info(const slp_mir_struct * m, unsigned op)
{
    if (op < SLP_MIR_TARGET)
        return _pseudo_info + op;

    switch (m->arch)
    {
        case SLP_ARCH_ARM64:
            FLINT_ASSERT(op < A64M_END);
            return _slp_arm64_mop_info + (op - SLP_MIR_TARGET);
        case SLP_ARCH_X86_64:
            FLINT_ASSERT(op < X86M_END);
            return _slp_x86_mop_info + (op - SLP_MIR_TARGET);
        default:
            flint_throw(FLINT_ERROR, "slp: no machine ops for arch %d\n", (int) m->arch);
    }
}

void
_slp_mir_init(slp_mir_ptr m)
{
    memset(m, 0, sizeof(slp_mir_struct));
    m->arch = SLP_ARCH_UNKNOWN;
}

void
_slp_mir_clear(slp_mir_ptr m)
{
    flint_free(m->ins);
    flint_free(m->opnd);
    flint_free(m->vreg);
    _slp_mir_init(m);
}

void
_slp_mir_reset(slp_mir_ptr m, slp_arch_t arch)
{
    m->arch = arch;
    m->nr_ins = 0;
    m->nr_opnd = 0;
    m->nr_vreg = 0;
    m->nr_label = 0;
    m->nr_slot = 0;
}

static slong
_grow(slong alloc, slong need)
{
    return FLINT_MAX(need, FLINT_MAX(16, 2 * alloc));
}

uint32_t
_slp_mir_vreg(slp_mir_ptr m, int cls)
{
    slp_vreg_struct * v;

    if (m->nr_vreg == m->alloc_vreg)
    {
        m->alloc_vreg = _grow(m->alloc_vreg, m->nr_vreg + 1);
        m->vreg = flint_realloc(m->vreg, m->alloc_vreg * sizeof(slp_vreg_struct));
    }

    v = m->vreg + m->nr_vreg;
    v->cls = cls;
    v->reg = SLP_NOREG;
    v->pref = SLP_NOREG;
    v->flags = 0;
    v->cc = SLP_NOCC;
    v->spill = SLP_NONE;
    return (uint32_t) m->nr_vreg++;
}

void
_slp_mir_fit_ins(slp_mir_ptr m, slong n)
{
    if (n > m->alloc_ins)
    {
        m->alloc_ins = _grow(m->alloc_ins, n);
        m->ins = flint_realloc(m->ins, m->alloc_ins * sizeof(slp_mins_struct));
    }
}

slp_mins_ptr
_slp_mir_add(slp_mir_ptr m, unsigned op, slong nr_def, slong nr_use, const uint32_t * opnd)
{
    slp_mins_ptr x;
    slong k, n = nr_def + nr_use;

    FLINT_ASSERT(nr_def < 256 && nr_use < 256);

    if (m->nr_ins == m->alloc_ins)
    {
        m->alloc_ins = _grow(m->alloc_ins, m->nr_ins + 1);
        m->ins = flint_realloc(m->ins, m->alloc_ins * sizeof(slp_mins_struct));
    }

    if (m->nr_opnd + n > m->alloc_opnd)
    {
        m->alloc_opnd = _grow(m->alloc_opnd, m->nr_opnd + n);
        m->opnd = flint_realloc(m->opnd, m->alloc_opnd * sizeof(uint32_t));
    }

    x = m->ins + m->nr_ins++;
    memset(x, 0, sizeof(slp_mins_struct));
    x->op = op;
    x->nr_def = nr_def;
    x->nr_use = nr_use;
    x->opnd = m->nr_opnd;

    for (k = 0; k < n; k++)
    {
        FLINT_ASSERT(opnd[k] < (uint32_t) m->nr_vreg);
        m->opnd[m->nr_opnd++] = opnd[k];
    }

    return x;
}

void
_slp_buf_grow(slp_buf_ptr b, size_t n)
{
    size_t alloc = FLINT_MAX(b->len + n, FLINT_MAX(256, 2 * b->alloc));

    b->data = flint_realloc(b->data, alloc);
    b->alloc = alloc;
}

/* Printing ******************************************************************/

static void
_print_vreg(const slp_mir_struct * m, uint32_t v)
{
    static const char * x86[] = {
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"
    };
    const slp_vreg_struct * x = m->vreg + v;

    flint_printf("%%%u", (unsigned) v);
    if (x->spill != SLP_NONE)
    {
        flint_printf("[#%u]", (unsigned) x->spill);
        return;
    }
    if (x->reg == SLP_NOREG)
        return;

    if (x->cls == SLP_RC_FLAGS)
        flint_printf("(flags)");
    else if (m->arch == SLP_ARCH_ARM64 && (x->flags & SLP_VREG_ZERO))
        flint_printf("(xzr)");
    else if (m->arch == SLP_ARCH_ARM64)
        flint_printf("(x%d)", (int) x->reg);
    else if (m->arch == SLP_ARCH_X86_64 && x->reg < 16)
        flint_printf("(%s)", x86[x->reg]);
    else
        flint_printf("(r%d)", (int) x->reg);
}

/* Prints one instruction per line: "defs = op uses", then the immediate,
 * condition code and label, if the op has them. */
void
_slp_mir_print(const slp_mir_struct * m)
{
    static const char * cond[] = { "eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc",
                                   "hi", "ls", "ge", "lt", "gt", "le", "al" };
    static const char * x86_cond[] = { "o", "no", "b", "ae", "e", "ne", "be", "a",
                                       "s", "ns", "p", "np", "l", "ge", "le", "g" };
    slong ix, k;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);
        const uint32_t * o = m->opnd + x->opnd;

        if (x->op == SLP_MIR_LABEL)
        {
            flint_printf("L%u:\n", (unsigned) x->aux);
            continue;
        }

        flint_printf("    ");
        for (k = 0; k < x->nr_def; k++)
        {
            _print_vreg(m, o[k]);
            flint_printf((k + 1 < x->nr_def) ? ", " : " = ");
        }

        flint_printf("%s", info->name);
        for (k = 0; k < x->nr_use; k++)
        {
            flint_printf((k == 0) ? " " : ", ");
            _print_vreg(m, o[x->nr_def + k]);
        }

        if (x->imm != 0 || x->op == SLP_MIR_ARG)
            flint_printf(" #%wd", (slong) x->imm);
        if (m->arch == SLP_ARCH_ARM64 && x->op >= SLP_MIR_TARGET
                && (x->op == A64M_CSEL || x->op == A64M_CSINC || x->op == A64M_CSINV
                    || x->op == A64M_CSNEG || x->op == A64M_CSET || x->op == A64M_CSETM
                    || x->op == A64M_BCOND))
            flint_printf(" %s", cond[x->cc]);
        if (m->arch == SLP_ARCH_X86_64
                && (x->op == X86M_SETCC || x->op == X86M_CMOV || x->op == X86M_JCC))
            flint_printf(" %s", x86_cond[x->cc & 15]);
        if (info->flags & SLP_MOP_BRANCH)
            flint_printf(" L%u", (unsigned) x->aux);

        flint_printf("\n");
    }
}

/* Dead code *****************************************************************/

/* Removes the parts of the parallel copy x whose defs are unused. */
static void
_trim_copy(slp_mir_ptr m, slp_mins_ptr x, slong * nr_use)
{
    uint32_t * o = m->opnd + x->opnd, src[256];
    slong n = x->nr_def, k, j = 0;

    for (k = 0; k < n; k++)
    {
        if (nr_use[o[k]] != 0)
        {
            o[j] = o[k];
            src[j++] = o[n + k];
        }
        else
            nr_use[o[n + k]]--;
    }

    for (k = 0; k < j; k++)
        o[j + k] = src[k];
    x->nr_def = j;
    x->nr_use = j;
}

void
_slp_mir_dce(slp_mir_ptr m, slp_arena_ptr a)
{
    slong * nr_use = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1) * sizeof(slong));
    uint8_t * dead = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1));
    slong ix, k, j;

    for (k = 0; k < m->nr_vreg; k++)
        nr_use[k] = 0;
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        for (k = 0; k < x->nr_use; k++)
            nr_use[m->opnd[x->opnd + x->nr_def + k]]++;
    }

    /* Backwards, so a value is seen unused once the instructions after its
       def are; those using it before (in a loop, around the branch back)
       keep it. */
    for (ix = m->nr_ins - 1; ix >= 0; ix--)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        dead[ix] = 0;

        if (x->op == SLP_MIR_RET || x->op == SLP_MIR_LABEL || x->nr_def == 0)
            continue;
        if (x->op >= SLP_MIR_TARGET
                && (_slp_mop_info(m, x->op)->flags & (SLP_MOP_STORE | SLP_MOP_BRANCH)))
            continue;

        for (k = 0; k < x->nr_def && nr_use[o[k]] == 0; k++)
            ;
        if (k < x->nr_def)
        {
            if (x->op == SLP_MIR_COPY)
                _trim_copy(m, m->ins + ix, nr_use);
            continue;
        }

        dead[ix] = 1;
        for (k = 0; k < x->nr_use; k++)
            nr_use[o[x->nr_def + k]]--;
    }

    for (ix = j = 0; ix < m->nr_ins; ix++)
        if (!dead[ix])
            m->ins[j++] = m->ins[ix];
    m->nr_ins = j;
}
