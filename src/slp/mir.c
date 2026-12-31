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

extern const slp_backend_struct _slp_arm64_backend;
extern const slp_backend_struct _slp_x86_backend;

static const slp_mop_info_struct _pseudo_info[] = {
    { "arg",   0, 0, 1, 0, 0 },
    { "ret",   0, 0, 0, 0, SLP_MOP_VARIABLE },
    { "label", 0, 0, 0, 0, 0 },
    { "copy",  0, 0, 0, 0, SLP_MOP_VARIABLE },
    { "spill", 0, 0, 0, 1, 0 },
    { "reload", 0, 0, 1, 0, 0 },
    { "call",  0, 0, 0, 0, SLP_MOP_VARIABLE },
    { "out.store", 0, 0, 0, 1, 0 },
    { "out.load", 0, 0, 1, 0, 0 },
    { "in.load", 0, 0, 1, 0, 0 },
    { "in.store", 0, 0, 0, 1, 0 },
};

const slp_backend_struct *
_slp_backend(slp_arch_t arch)
{
    switch (arch)
    {
        case SLP_ARCH_ARM64: return &_slp_arm64_backend;
        case SLP_ARCH_X86_64: return &_slp_x86_backend;
        default: return NULL;
    }
}

const slp_mop_info_struct *
_slp_mop_info(const slp_mir_struct * m, unsigned op)
{
    const slp_backend_struct * B;

    if (op < SLP_MIR_TARGET)
        return _pseudo_info + op;

    B = _slp_backend(m->arch);
    if (B == NULL)
        flint_throw(FLINT_ERROR, "slp: no machine ops for arch %d\n", (int) m->arch);
    FLINT_ASSERT(op < B->end);
    return B->mop + (op - SLP_MIR_TARGET);
}

slong
_slp_regs(const uint8_t ** order, slp_arch_t arch, uint64_t features, int cls)
{
    const slp_backend_struct * B = _slp_backend(arch);

    if (B == NULL)
    {
        *order = NULL;
        return 0;
    }
    if (cls != SLP_RC_FPR)
    {
        *order = B->regs;
        return B->nr_regs;
    }
    *order = B->fregs;
    return ((features & B->wide_fregs) == B->wide_fregs) ? B->nr_fregs : B->nr_fregs_base;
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
    m->features = 0;
    m->model = SLP_MODEL_GENERIC;
    m->nr_ins = 0;
    m->nr_opnd = 0;
    m->nr_vreg = 0;
    m->nr_label = 0;
    m->nr_slot = 0;
    m->iface = NULL;
    m->self = NULL;
    m->nr_out = 0;
    m->sp = SLP_NONE;
    m->wide = (arch == SLP_ARCH_X86_64) ? 4 : 2;    /* (x86-64: 8 with zmm, set by isel) */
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
    const slp_vreg_struct * x = m->vreg + v;
    const slp_backend_struct * B = _slp_backend(m->arch);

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
    else if ((x->flags & SLP_VREG_WIDE) && m->arch == SLP_ARCH_ARM64)
        flint_printf("(q%d)", (int) x->reg - SLP_FPR0);
    else if (x->flags & SLP_VREG_WIDE)
        flint_printf("(ymm%d)", (int) x->reg - SLP_FPR0);
    else if (B != NULL)
        flint_printf("(%s)", B->reg_name[x->reg]);
    else
        flint_printf("(r%d)", (int) x->reg);
}

/* Prints one instruction per line: "defs = op uses", then the immediate,
 * condition code and label, if the op has them. */
void
_slp_mir_print(const slp_mir_struct * m)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong ix, k;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const slp_mop_info_struct * info = _slp_mop_info(m, x->op);
        const uint32_t * o = m->opnd + x->opnd;
        size_t n;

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

        /* (a vector op is named by its form on doubles) */
        n = strlen(info->name);
        if (x->single && n > 3 && strcmp(info->name + n - 3, ".2d") == 0)
            flint_printf("%.*s.4s", (int) n - 3, info->name);
        else if (x->width == 64 && n > 3 && strcmp(info->name + n - 3, ".4s") == 0)
            flint_printf("%.*s.2d", (int) n - 3, info->name);
        else if (m->arch == SLP_ARCH_X86_64 && !x->single && x->op >= X86M_VPADDD && x->op <= X86M_VPCMPUD)
        {
            /* (named by its form on limbs of 32 bits: the q for the last d) */
            const char * d = strrchr(info->name, 'd');

            flint_printf("%.*sq%s", (int) (d - info->name), info->name, d + 1);
        }
        else
            flint_printf("%s", info->name);
        if (x->vec != 0)
            flint_printf(".%d", 8 * (int) x->vec);
        for (k = 0; k < x->nr_use; k++)
        {
            flint_printf((k == 0) ? " " : ", ");
            _print_vreg(m, o[x->nr_def + k]);
        }

        if (x->imm != 0 || x->op == SLP_MIR_ARG || (x->op >= SLP_MIR_OUT_STORE && x->op <= SLP_MIR_IN_STORE))
            flint_printf(" #%wd", (slong) x->imm);
        if (x->op == SLP_MIR_CALL)
            flint_printf(" $%u", (unsigned) x->aux);
        if (info->flags & SLP_MOP_CC)
            flint_printf(" %s", B->cond_name[x->cc]);
        if (info->flags & SLP_MOP_BRANCH)
            flint_printf(" L%u", (unsigned) x->aux);
        else if (x->op >= SLP_MIR_TARGET && x->aux != 0)
            flint_printf(" <<%u", (unsigned) x->aux);

        flint_printf("\n");
    }
}

/* Parallel copies ***********************************************************/

slong
_slp_pcopy_order(slp_move_struct * out, uint32_t * dst, uint32_t * src, slong n, uint32_t tmp, slong longest)
{
    slong i, j, k, nr = 0;

    for (i = k = 0; i < n; i++)
        if (dst[i] != src[i])
        {
            dst[k] = dst[i];
            src[k] = src[i];
            k++;
        }
    n = k;

    while (n > 0)
    {
        int moved = 0;

        for (i = 0; i < n; i++)
        {
            for (j = 0; j < n && src[j] != dst[i]; j++)
                ;
            if (j == n)
            {
                out[nr].dst = dst[i];
                out[nr].src = src[i];
                out[nr++].swap = 0;
                dst[i] = dst[n - 1];
                src[i] = src[n - 1];
                n--;
                i--;
                moved = 1;
            }
        }

        if (moved)
            continue;

        /* (the length of the cycle of dst[0], as all that is left are cycles) */
        for (i = 0, j = 1; tmp != SLP_NONE && src[i] != dst[0]; j++)
        {
            for (k = 0; dst[k] != src[i]; k++)
                ;
            i = k;
        }

        if (tmp != SLP_NONE && j > longest)
        {
            uint32_t d = dst[0];

            /* d to tmp, which those reading d then read */
            out[nr].dst = tmp;
            out[nr].src = d;
            out[nr++].swap = 0;
            for (j = 0; j < n; j++)
                if (src[j] == d)
                    src[j] = tmp;
        }
        else
        {
            /* every dst is the src of exactly one move: a permutation */
            uint32_t d = dst[0], r = src[0];

            out[nr].dst = d;
            out[nr].src = r;
            out[nr++].swap = 1;

            /* d is done, and what it held is in r; the move into r, which
               closed the cycle, is now done too if it was from d */
            dst[0] = dst[n - 1];
            src[0] = src[n - 1];
            n--;
            for (j = 0; j < n; j++)
            {
                if (src[j] == d)
                    src[j] = r;
                if (src[j] == dst[j])
                {
                    dst[j] = dst[n - 1];
                    src[j] = src[n - 1];
                    n--;
                    j--;
                }
            }
        }
    }

    return nr;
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

        if (x->op == SLP_MIR_RET || x->op == SLP_MIR_LABEL || x->op == SLP_MIR_CALL || x->nr_def == 0)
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
