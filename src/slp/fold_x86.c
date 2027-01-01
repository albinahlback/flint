/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Folding of loads and constants, on x86-64, in two passes.
 *
 * _slp_x86_fold comes right after _slp_mir_dce, before the flags are
 * placed (and before scheduling, which so sees the instructions there will
 * be, a folded load taking no register):
 *
 * A load t = [rb + imm] whose value has one use, as the last register use
 * of an op with a form reading it from memory (add, adc, adcx, mulx, cmp,
 * ...), becomes that operand: t = load rb, imm; d = adc d, t, f becomes
 * d = adcm d, rb, f (imm).  So the load needs no register of its own, and
 * the op no instruction before it.  The load moves down to the op, so
 * between them no instruction may write rb, store to a word that may be
 * the same (a store through rb to another word may be in between), or be
 * a label, a branch or a target-independent op other than a copy.  As the
 * ops with a memory form define and read the same flags as those without,
 * _slp_flags sees them as any other (the hooks no_flags and narrow know
 * both forms).
 *
 * A load of a word of an input array (SLP_VREG_REMAT, which nothing
 * writes) from a base defined once, whose uses are all such operands, or
 * copies of it alone to a register fixed to one (which become loads into
 * it), with no label or branch up to the last, becomes each of them: so
 * the limbs of the first operand of a product take no registers, each
 * mulx reading its limb from memory, as FLINT's mpn_mul_8_8 has it; and in
 * a square, where each limb is also the multiplier in rdx, rdx is loaded
 * again for each row and its square, as FLINT's mpn_sqr_4 has it, rather
 * than copied from a register holding the limb: a copy takes an issue
 * slot as a load does, and the registers holding the limbs would be saved
 * and restored (on Intel's Golden Cove, sqr 4 so issued 77 uops a call to
 * FLINT's 68, and was 12% slower, bound by the 6 it issues a cycle).
 *
 * A load whose value has one use, a copy of it alone to a register fixed
 * to one (as rdx for mulx), becomes that copy, a load into it, where the
 * copy is (moving down as above): so the limb of a row goes into rdx with
 * no copy, and the range of rdx grows by nothing.
 *
 * Of vectors (AVX-512): t = op a, b; d = the lanes of t set in the bits c, else
 * those of s (vmovk) becomes one op under a mask, d = a op b in the lanes of c, else
 * s (vmerge), if nothing else reads t, the lanes of op are those of the mask, and a
 * and b are not written in between.  The same for t = s + a b and its likes, with
 * the same s, whose copy for t goes too.  This takes a cycle less in a sum, and an
 * instruction or two.
 *
 * Last, the zeros z = movi 0 that need a register (all but those used
 * once as the last register use of an op with an immediate form, which
 * _slp_x86_peep folds, and those of a test) are made one where their block
 * has two or more: the first stays, and the uses of the others read it.
 * So the scheduler sees the register the zero holds from there on (made
 * one after it, the zeros of a block took a register it did not count:
 * mul 8 spilled once its stores moved up).  It stays where it was used
 * first rather than going to the start of the block, where no flags are
 * live and it would be made by xor: a zero made at the entry, by xor or
 * by mov, took mulhi 4 5% longer on Zen 4 and on Golden Cove.  (Where no
 * flags are live, the emitter makes it by xor r, r anyway.)
 *
 * Before all that, on Zen 4 with ADX, the adds with carry of a straight run
 * that also has a mulx are made adcx, where the flags they define are
 * only read as the carry: there adc is slower than adcx (mpn_mul_1 takes
 * 1.8 cycles a limb with adc, 1.57 with adcx, as GMP has it), while
 * without a mulx it is not (mpn_add_n), and adc is the shorter.  But in loops, an adc of a
 * constant stays one, if no adox is in the run: it takes an immediate, for which adcx
 * needs a mov (a sum of three words, that products are added to, takes 2.04 cycles a
 * product with adc r, 0, and 2.31 with adcx; not in straight code, where mul 4 took 6%
 * longer).  So
 * _slp_flags knows that they write the carry alone.
 *
 * _slp_x86_peep comes after _slp_flags, before register allocation:
 *
 * A constant t = movi imm, with imm a sign-extended 32-bit immediate,
 * whose value has one use, as the last register use of an op with an
 * immediate form: c = movi 0; d = adc d, c, f becomes d = adci d, f (0).
 * (After _slp_flags, as an adc it makes adcx has no such form, and so
 * that the constants _slp_flags makes are folded too.)
 *
 * A zero z = movi 0 used only by an OF of 0, f = test z, z, becomes z, f
 * = zero, xor z, z, which clears CF too: so a CF of 0 made by clc right
 * after, with nothing writing flags in between, is that f, and the clc
 * goes.  (After _slp_flags, which sees each instruction define one value
 * in the flags.)
 *
 * The zeros z = movi 0 left (where an immediate does not do, as where the
 * flags are live, in the top limb of a row of a product: t = 0; t = adcx
 * t, t, CF; t = adox t, hi, OF; those _slp_flags made, and those of
 * blocks with one) share the first of their block: each use
 * of a later one reads that, and copies it to where it is written.  On
 * Zen 4 the copy takes no ALU, as a mov of an immediate does: in
 * mpn_mul_8_8 the 7 of them cost about 7 cycles of 74.
 *
 * Last, on Golden Cove, an add or lea of a small constant is made one of 32
 * bits where only shifts read what it gives, and only its low 32 bits: as a
 * count, as a value shifted by 32 bits, or as one shifted up by 32 or more
 * (as (k + 1023) << 52, the double 2^k).  The two then take 2 cycles, not 3. */

#include "jit.h"
#include "x86.h"

unsigned
_slp_x86_folded(unsigned op)
{
    switch (op)
    {
        case X86M_ADD: return X86M_ADDM;
        case X86M_SUB: return X86M_SUBM;
        case X86M_AND: return X86M_ANDM;
        case X86M_OR: return X86M_ORM;
        case X86M_XOR: return X86M_XORM;
        case X86M_IMUL: return X86M_IMULM;
        case X86M_ADDS: return X86M_ADDSM;
        case X86M_SUBS: return X86M_SUBSM;
        case X86M_ADC: return X86M_ADCM;
        case X86M_SBB: return X86M_SBBM;
        case X86M_ADCS: return X86M_ADCSM;
        case X86M_SBBS: return X86M_SBBSM;
        case X86M_ADCX: return X86M_ADCXM;
        case X86M_ADOX: return X86M_ADOXM;
        case X86M_CMP: return X86M_CMPM;
        case X86M_MULX: return X86M_MULXM;
        default: return 0;
    }
}

/* The op that takes its last register use (use 1) as an immediate
 * instead, or 0. */
static unsigned
_immediate(unsigned op)
{
    switch (op)
    {
        case X86M_ADD: return X86M_ADDI;
        case X86M_SUB: return X86M_SUBI;
        case X86M_AND: return X86M_ANDI;
        case X86M_OR: return X86M_ORI;
        case X86M_XOR: return X86M_XORI;
        case X86M_ADDS: return X86M_ADDSI;
        case X86M_SUBS: return X86M_SUBSI;
        case X86M_ADC: return X86M_ADCI;
        case X86M_SBB: return X86M_SBBI;
        case X86M_ADCS: return X86M_ADCSI;
        case X86M_SBBS: return X86M_SBBSI;
        case X86M_CMP: return X86M_CMPI;
        case X86M_TEST: return X86M_TESTI;
        default: return 0;
    }
}

/* Whether the load [b + imm], of at most 8 bytes, may move down over the
 * instructions after ix up to (not including) u. */
static int
_may_move(const slp_mir_struct * m, slong ix, slong u, uint32_t b, int64_t imm)
{
    for (ix++; ix < u; ix++)
    {
        const slp_mins_struct * y = m->ins + ix;
        const uint32_t * op = m->opnd + y->opnd;
        unsigned fl;
        slong j;

        if (y->op < SLP_MIR_TARGET && y->op != SLP_MIR_COPY)
            return 0;
        for (j = 0; j < y->nr_def; j++)
            if (op[j] == b)
                return 0;
        if (y->op < SLP_MIR_TARGET)
            continue;
        fl = _slp_mop_info(m, y->op)->flags;
        if (fl & SLP_MOP_BRANCH)
            return 0;
        if ((fl & SLP_MOP_STORE) && ((fl & (SLP_MOP_INDEXED | SLP_MOP_PAIR))
                || op[y->nr_def + 1] != b || (y->imm < imm + 8 && imm < y->imm + _SLP_MINS_SIZE(y))))
            return 0;
    }
    return 1;
}

/* Whether the load at ix, of t = [b + imm], is of an input array, from a b
 * defined once, with each use of t the last register use of an op with a
 * memory form, which it then becomes, or a copy of t alone to a register
 * fixed to one, which then loads it, and no label or branch up to the
 * last (at[t]).  With nr_def the defs of each vreg. */
static int
_fold_all(slp_mir_ptr m, slong ix, const slong * nr_def, const slong * at)
{
    const slp_mins_struct * x = m->ins + ix;
    uint32_t t = m->opnd[x->opnd], b = m->opnd[x->opnd + 1];
    slong j, k;
    int pass;

    if (!(m->vreg[t].flags & SLP_VREG_REMAT) || m->vreg[t].reg != SLP_NOREG
            || nr_def[t] != 1 || nr_def[b] != 1 || at[t] <= ix)
        return 0;

    /* (checked, then made) */
    for (pass = 0; pass < 2; pass++)
        for (j = ix + 1; j <= at[t]; j++)
        {
            slp_mins_struct * y = m->ins + j;
            uint32_t * op = m->opnd + y->opnd;
            slong n = 0;

            if (y->op < SLP_MIR_TARGET ? y->op == SLP_MIR_LABEL
                    : (_slp_mop_info(m, y->op)->flags & SLP_MOP_BRANCH) != 0)
                return 0;
            for (k = 0; k < y->nr_def + y->nr_use; k++)
                n += (op[k] == t);
            if (n == 0)
                continue;
            if (y->op == SLP_MIR_COPY && y->nr_def == 1 && n == 1
                    && m->vreg[op[0]].reg != SLP_NOREG && m->vreg[op[0]].cls == SLP_RC_GPR)
            {
                if (pass == 1)
                {
                    y->op = X86M_LOAD;
                    y->imm = x->imm;
                    y->aux = x->aux;
                    y->width = x->width;
                    op[1] = b;
                }
                continue;
            }
            if (pass == 0)
            {
                if (n != 1 || y->op < SLP_MIR_TARGET || _slp_x86_folded(y->op) == 0
                        || y->nr_use < 2 || op[y->nr_def + 1] != t || y->width != x->width)
                    return 0;
                continue;
            }
            y->op = _slp_x86_folded(y->op);
            y->imm = x->imm;
            y->aux = x->aux;
            op[y->nr_def + 1] = b;
        }
    return 1;
}

int
_slp_x86_adcx_by_mulx(const slp_mir_struct * m)
{
    return (_slp_tune(m->model) & SLP_TUNE_ADCX_BY_MULX) && (m->features & SLP_X86_ADX);
}

/* The adds with carry of each straight run of m with a mulx made adcx,
 * where the flags they define are only read as the carry (see above). */
static void
_adcx(slp_mir_ptr m, slp_arena_ptr a)
{
    slong ix, top, j;
    char * cst = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));
    slong * depth = _slp_arena_alloc(a, (m->nr_ins + 1) * sizeof(slong)), * at, nr = 0;

    /* the loops that each instruction is in: from a label to a branch back to it */
    memset(depth, 0, (m->nr_ins + 1) * sizeof(slong));
    for (ix = 0; ix < m->nr_ins; ix++)
        if (m->ins[ix].op == SLP_MIR_LABEL)
            nr = FLINT_MAX(nr, (slong) m->ins[ix].aux + 1);
    at = _slp_arena_alloc(a, FLINT_MAX(nr, 1) * sizeof(slong));
    for (j = 0; j < nr; j++)
        at[j] = -1;
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (x->op == SLP_MIR_LABEL)
            at[x->aux] = ix;
        else if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH)
                && (slong) x->aux < nr && at[x->aux] >= 0)
        {
            depth[at[x->aux]]++;
            depth[ix]--;
        }
    }
    for (ix = 0; ix < m->nr_ins; ix++)
        depth[ix + 1] += depth[ix];

    /* the registers that are only a small constant */
    memset(cst, 0, FLINT_MAX(m->nr_vreg, 1));
    for (ix = 0; ix < m->nr_ins; ix++)
        for (j = 0; j < m->ins[ix].nr_def; j++)
        {
            uint32_t v = m->opnd[m->ins[ix].opnd + j];

            cst[v] = (m->ins[ix].op == X86M_MOVI && m->ins[ix].imm == (int32_t) m->ins[ix].imm && cst[v] == 0) ? 1 : 2;
        }

    for (top = 0; top < m->nr_ins; top = ix + 1)
    {
        int mulx = 0, adox = 0;

        for (ix = top; ix < m->nr_ins; ix++)
        {
            unsigned op = m->ins[ix].op;

            if (op == SLP_MIR_LABEL || (op >= SLP_MIR_TARGET
                    && (_slp_mop_info(m, op)->flags & SLP_MOP_BRANCH)))
                break;
            mulx |= (op == X86M_MULX);
            adox |= (op == X86M_ADOX);
        }
        if (!mulx)
            continue;

        for (j = top; j < ix; j++)
        {
            unsigned op = m->ins[j].op;
            const uint32_t * o = m->opnd + m->ins[j].opnd;

            if ((op == X86M_ADCS || op == X86M_ADC) && !adox && depth[j] > 0
                    && cst[o[m->ins[j].nr_def + 1]] == 1)
                continue;
            if (op == X86M_ADCS && _slp_flags_read(m, o[1]) == SLP_FLAGS_CARRY)
                m->ins[j].op = X86M_ADCX;
            else if (op == X86M_ADC)
            {
                /* adc defines no flags: adcx defines a carry that nothing
                   reads (appended, then moved to j) */
                uint32_t w[5], f = _slp_mir_vreg(m, SLP_RC_FLAGS);

                w[0] = o[0]; w[1] = f; w[2] = o[1]; w[3] = o[2]; w[4] = o[3];
                m->vreg[f].cc = X86_B;
                _slp_mir_add(m, X86M_ADCX, 2, 3, w)->width = m->ins[j].width;
                m->ins[j] = m->ins[--m->nr_ins];
            }
        }
    }
}

/* Whether instruction ix of m may write flags or move control. */
static int
_flags_barrier(const slp_mir_struct * m, slong ix)
{
    unsigned op = m->ins[ix].op;

    if (op < SLP_MIR_TARGET)
        return op != SLP_MIR_COPY;
    return (_slp_mop_info(m, op)->flags & (SLP_MOP_FLAGS | SLP_MOP_CLOBBER | SLP_MOP_BRANCH)) != 0;
}

/* The test z, z of a z = movi 0 used by it alone made zero (see above),
 * and a clc after it removed, its CF that of the zero; with nr_use and
 * nr_def the uses and defs of each vreg, def the instruction of a def.
 * Instructions removed are marked in dead. */
static int
_zero(slp_mir_ptr m, const slong * nr_use, const slong * nr_def, const slong * def, char * dead)
{
    slong ix, j, k, left;
    int any = 0;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_struct * x = m->ins + ix;
        uint32_t * op = m->opnd + x->opnd, t, f, c;

        if (x->op != X86M_TEST || op[1] != op[2])
            continue;
        f = op[0];
        t = op[1];
        if (nr_def[t] != 1 || nr_use[t] != 2 || def[t] >= ix
                || m->ins[def[t]].op != X86M_MOVI || m->ins[def[t]].imm != 0)
            continue;

        dead[def[t]] = 1;
        x->op = X86M_ZERO;
        x->nr_def = 2;
        x->nr_use = 0;
        op[0] = t;
        op[1] = f;
        any = 1;

        for (j = ix + 1; j < m->nr_ins && m->ins[j].op != X86M_CLC; j++)
            if (_flags_barrier(m, j))
                break;
        if (j == m->nr_ins || m->ins[j].op != X86M_CLC)
            continue;
        c = m->opnd[m->ins[j].opnd];
        dead[j] = 1;
        /* (until all its uses are found) */
        for (ix = j + 1, left = nr_use[c]; ix < m->nr_ins && left > 0; ix++)
        {
            x = m->ins + ix;
            op = m->opnd + x->opnd;
            for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
                if (op[k] == c)
                {
                    op[k] = f;
                    left--;
                }
        }
        ix = j;
    }
    return any;
}

/* The zeros z = movi 0 of m not in dead (and of a vreg defined only there,
 * not fixed to a register) made the first of their block (from a label):
 * the others marked in dead, and their uses reading the first.  With
 * nr_def the defs of each vreg. */
static int
_shared_zero(slp_mir_ptr m, const slong * nr_def, slp_arena_ptr a, char * dead)
{
    slong ix, j;
    uint32_t z = SLP_NONE, * ren = NULL;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t t;

        if (x->op == SLP_MIR_LABEL)
            z = SLP_NONE;
        if (dead[ix] || x->op != X86M_MOVI || x->imm != 0)
            continue;
        t = m->opnd[x->opnd];
        if (nr_def[t] != 1 || m->vreg[t].reg != SLP_NOREG)
            continue;
        if (z == SLP_NONE)
        {
            z = t;
            continue;
        }
        if (ren == NULL)
        {
            ren = _slp_arena_alloc(a, m->nr_vreg * sizeof(uint32_t));
            for (j = 0; j < m->nr_vreg; j++)
                ren[j] = (uint32_t) j;
        }
        ren[t] = z;
        dead[ix] = 1;
    }

    if (ren == NULL)
        return 0;
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            op[j] = ren[op[j]];
    }
    return 1;
}

/* The uses and defs of each vreg of m, the instruction of its last use
 * (at) and of its last def (def); dead for each instruction, all 0. */
static void
_count(const slp_mir_struct * m, slp_arena_ptr a, slong ** nr_use, slong ** at,
        slong ** nr_def, slong ** def, char ** dead)
{
    slong nv = m->nr_vreg, ix, j;

    *nr_use = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    *at = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    *nr_def = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    *def = _slp_arena_alloc(a, FLINT_MAX(nv, 1) * sizeof(slong));
    *dead = _slp_arena_alloc(a, FLINT_MAX(m->nr_ins, 1));
    memset(*nr_use, 0, nv * sizeof(slong));
    memset(*nr_def, 0, nv * sizeof(slong));
    memset(*dead, 0, m->nr_ins);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = m->opnd[x->opnd + j];

            (*nr_def)[v]++;
            (*def)[v] = ix;
        }
        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = m->opnd[x->opnd + j];

            (*nr_use)[v]++;
            (*at)[v] = ix;
        }
    }
}

/* The instructions of m marked in dead removed. */
static void
_compact(slp_mir_ptr m, const char * dead)
{
    slong ix, k;

    for (ix = k = 0; ix < m->nr_ins; ix++)
        if (!dead[ix])
            m->ins[k++] = m->ins[ix];
    m->nr_ins = k;
}

/* Whether op, of vectors, gives fa op fb (1) or fd + fa fb or the like (2) in
 * each lane, of the size of those of a mask for x->single; else 0. */
static int
_by_lanes(unsigned op)
{
    switch (op)
    {
        case X86M_VADDSD: case X86M_VSUBSD: case X86M_VMULSD: case X86M_VDIVSD:
        case X86M_VMINSD: case X86M_VMAXSD:
        case X86M_VANDPD: case X86M_VORPD: case X86M_VXORPD:
        case X86M_VPADDD: case X86M_VPSUBD: case X86M_VPMULLD:
        case X86M_VPMINUD: case X86M_VPMAXUD:
            return 1;
        case X86M_VFMADD: case X86M_VFMSUB: case X86M_VFNMADD: case X86M_VFNMSUB:
        case X86M_VPMADD52LUQ: case X86M_VPMADD52HUQ:
            return 2;
        default:
            return 0;
    }
}

/* Whether v is written by one of the instructions of m from lo to hi - 1. */
static int
_written(const slp_mir_struct * m, uint32_t v, slong lo, slong hi)
{
    slong j;

    for (; lo < hi; lo++)
        for (j = 0; j < m->ins[lo].nr_def; j++)
            if (m->opnd[m->ins[lo].opnd + j] == v)
                return 1;
    return 0;
}

/* The copy that defines v, of one register alone and in the block of ix (from
 * top), or -1. */
static slong
_copied_at(const slp_mir_struct * m, uint32_t v, const slong * nr_def, const slong * def, slong top, slong ix)
{
    slong u = def[v];

    if (nr_def[v] != 1 || u < top || u >= ix || m->ins[u].op != SLP_MIR_COPY || m->ins[u].nr_def != 1)
        return -1;
    return u;
}

/* Ops whose value only a vmovk reads made one with it (see above).  Returns
 * whether there are any; those that go are marked in dead. */
static int
_merge(slp_mir_ptr m, const slong * nr_use, const slong * nr_def, const slong * def, char * dead)
{
    slong ix, top = 0;
    int any = 0;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix, * y;
        uint32_t w[5], t;
        const uint32_t * o, * r;
        slong u, c0 = -1, c1;
        slp_mins_struct z;
        int kind;

        if (x->op == SLP_MIR_LABEL || (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH)))
            top = ix + 1;
        if (x->op != X86M_VMOVK)
            continue;

        /* o: d; s, t, c */
        o = m->opnd + x->opnd;
        t = o[2];
        u = def[t];
        if (nr_use[t] != 1 || nr_def[t] != 1 || m->vreg[t].reg != SLP_NOREG || u < top || u >= ix)
            continue;
        y = m->ins + u;
        kind = _by_lanes(y->op);
        if (kind == 0 || y->vec != x->vec || y->single != x->single)
            continue;

        /* r: t; a, b or t; s, a, b */
        r = m->opnd + y->opnd + (kind == 2);
        if (_written(m, r[1], u, ix) || _written(m, r[2], u, ix))
            continue;
        if (kind == 2)
        {
            uint32_t v;

            c0 = _copied_at(m, r[0], nr_def, def, top, u);
            if (c0 < 0 || nr_use[r[0]] != 1)
                continue;
            v = m->opnd[m->ins[c0].opnd + 1];
            /* (the other is a copy of s, or s itself, if d is s, as what a loop
               passes on) */
            c1 = (o[1] == v) ? ix : _copied_at(m, o[1], nr_def, def, top, ix);
            if (c1 < 0 || (c1 != ix && m->opnd[m->ins[c1].opnd + 1] != v)
                    || _written(m, v, FLINT_MIN(c0, c1), FLINT_MAX(c0, c1)))
                continue;
        }

        z = *x;
        z.aux = y->op;
        w[0] = o[0]; w[1] = o[1]; w[2] = r[1]; w[3] = r[2]; w[4] = o[3];
        /* (appended for its operands, then moved to ix) */
        z.opnd = _slp_mir_add(m, X86M_VMERGE, 1, 4, w)->opnd;
        m->nr_ins--;
        z.op = X86M_VMERGE;
        z.nr_use = 4;
        m->ins[ix] = z;
        dead[u] = 1;
        if (c0 >= 0)
            dead[c0] = 1;
        any = 1;
    }
    return any;
}

/* The zeros z = movi 0 of m (of a vreg defined only there, not fixed to a
 * register) that need a register, all but those used once as the last
 * register use of an op with an immediate form or used by a test, made one
 * where their block (from a label) has two or more: the first stays, the
 * others are removed and their uses read it. */
static void
_block_zero(slp_mir_ptr m, slp_arena_ptr a)
{
    slong ix, top, end, j, n = m->nr_ins, nr = 0;
    slong * nr_use, * at, * nr_def, * def;
    char * dead;
    uint32_t * ren = NULL;
    slp_mins_struct * ins = NULL;

    _count(m, a, &nr_use, &at, &nr_def, &def, &dead);

    for (top = 0; top < n; top = end)
    {
        slong first = -1, nz = 0;

        for (end = top + 1; end < n && m->ins[end].op != SLP_MIR_LABEL; end++)
            ;
        for (ix = top; ix < end; ix++)
        {
            const slp_mins_struct * x = m->ins + ix, * y;
            uint32_t t;

            if (x->op != X86M_MOVI || x->imm != 0)
                continue;
            t = m->opnd[x->opnd];
            if (nr_def[t] != 1 || nr_use[t] == 0 || m->vreg[t].reg != SLP_NOREG)
                continue;
            y = m->ins + at[t];
            if (y->op == X86M_TEST || (nr_use[t] == 1 && y->op >= SLP_MIR_TARGET
                    && _immediate(y->op) != 0 && y->nr_use >= 2
                    && m->opnd[y->opnd + y->nr_def + 1] == t))
                continue;
            dead[ix] = 1;
            if (first < 0)
                first = ix;
            nz++;
        }

        if (nz < 2)
        {
            if (first >= 0)
                dead[first] = 0;
            if (ins != NULL)
                for (ix = top; ix < end; ix++)
                    ins[nr++] = m->ins[ix];
            continue;
        }

        if (ins == NULL)
        {
            ins = _slp_arena_alloc(a, n * sizeof(slp_mins_struct));
            ren = _slp_arena_alloc(a, m->nr_vreg * sizeof(uint32_t));
            for (j = 0; j < m->nr_vreg; j++)
                ren[j] = (uint32_t) j;
            for (j = 0; j < top; j++)
                ins[nr++] = m->ins[j];
        }
        for (ix = top; ix < end; ix++)
            if (dead[ix] && ix != first)
                ren[m->opnd[m->ins[ix].opnd]] = m->opnd[m->ins[first].opnd];
        for (ix = top; ix < end; ix++)
            if (!dead[ix] || ix == first)
                ins[nr++] = m->ins[ix];
    }

    if (ins == NULL)
        return;
    for (ix = 0; ix < nr; ix++)
    {
        m->ins[ix] = ins[ix];
        for (j = m->ins[ix].nr_def; j < m->ins[ix].nr_def + m->ins[ix].nr_use; j++)
            m->opnd[m->ins[ix].opnd + j] = ren[m->opnd[m->ins[ix].opnd + j]];
    }
    m->nr_ins = nr;
}

void
_slp_x86_fold(slp_mir_ptr m, slp_arena_ptr a)
{
    slong ix;
    slong * nr_use, * at, * nr_def, * def;
    char * dead;
    int any = 0;

    if (_slp_x86_adcx_by_mulx(m))
        _adcx(m, a);

    _count(m, a, &nr_use, &at, &nr_def, &def, &dead);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        slp_mins_struct * y;
        uint32_t t, b, * op;
        unsigned f;
        slong u;

        if (x->op != X86M_LOAD)
            continue;
        t = m->opnd[x->opnd];
        b = m->opnd[x->opnd + 1];
        if (nr_use[t] > 1 && _fold_all(m, ix, nr_def, at))
        {
            dead[ix] = 1;
            any = 1;
            continue;
        }
        if (nr_use[t] != 1 || m->vreg[t].reg != SLP_NOREG || at[t] <= ix)
            continue;
        u = at[t];
        y = m->ins + u;
        if (y->op == SLP_MIR_COPY && y->nr_def == 1
                && m->vreg[m->opnd[y->opnd]].reg != SLP_NOREG
                && m->vreg[m->opnd[y->opnd]].cls == SLP_RC_GPR
                && _may_move(m, ix, u, b, x->imm))
        {
            y->op = X86M_LOAD;
            y->imm = x->imm;
            y->aux = x->aux;
            y->width = x->width;
            m->opnd[y->opnd + 1] = b;
            dead[ix] = 1;
            any = 1;
            continue;
        }
        if (y->op < SLP_MIR_TARGET || (f = _slp_x86_folded(y->op)) == 0)
            continue;
        op = m->opnd + y->opnd + y->nr_def;
        if (op[1] != t || y->width != x->width || !_may_move(m, ix, u, b, x->imm))
            continue;

        y->op = f;
        y->imm = x->imm;
        y->aux = x->aux;
        op[1] = b;
        dead[ix] = 1;
        any = 1;
    }

    any |= _merge(m, nr_use, nr_def, def, dead);

    if (any)
        _compact(m, dead);

    _block_zero(m, a);
}

/* Whether x reads only the low 32 bits of its use j, and is a shift. */
static int
_shift_low(const slp_mins_struct * x, slong j)
{
    switch (x->op)
    {
        case X86M_SHLX: case X86M_SHRX: case X86M_SARX:
        case X86M_SHL: case X86M_SHR: case X86M_SAR:
            return j == 1 || x->width == 32;
        case X86M_SHLI:
            return x->width == 32 || x->imm >= 32;
        case X86M_SHRI: case X86M_SARI:
            return x->width == 32;
        default:
            return 0;
    }
}

#define READ_LOW    1   /* by a shift, the low 32 bits */
#define READ_OTHER  2
#define READ_COPY   4

/* The adds and leas of small constants that only shifts read, and only the low
 * 32 bits of, made of 32 bits (see above), also through a copy, as there is
 * before a shift that writes the register it reads. */
static void
_shift_of_add(slp_mir_ptr m, const slong * nr_def, slp_arena_ptr a)
{
    slong ix, j;
    char * use = _slp_arena_alloc(a, FLINT_MAX(m->nr_vreg, 1));  /* READ_... of each vreg */

    memset(use, 0, m->nr_vreg);
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = 0; j < x->nr_use; j++)
            use[m->opnd[x->opnd + x->nr_def + j]] |= (x->op == SLP_MIR_COPY) ? READ_COPY
                    : _shift_low(x, j) ? READ_LOW : READ_OTHER;
    }

    /* (a copy may be of several at once; a copy of a copy is not looked through) */
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = 0; x->op == SLP_MIR_COPY && j < x->nr_def; j++)
        {
            uint32_t d = m->opnd[x->opnd + j];

            if (use[d] != READ_LOW || nr_def[d] != 1)
                use[m->opnd[x->opnd + x->nr_def + j]] |= READ_OTHER;
        }
    }

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_struct * x = m->ins + ix;
        uint32_t d;

        if ((x->op != X86M_ADDI && x->op != X86M_SUBI && x->op != X86M_LEA)
                || x->width != 0 || x->imm < -1024 || x->imm > 1023)
            continue;
        d = m->opnd[x->opnd];
        if (use[d] != 0 && !(use[d] & READ_OTHER) && nr_def[d] == 1)
            x->width = 32;
    }
}

void
_slp_x86_peep(slp_mir_ptr m, slp_arena_ptr a)
{
    slong ix, j;
    slong * nr_use, * at, * nr_def, * def;
    char * dead;
    int any;

    _count(m, a, &nr_use, &at, &nr_def, &def, &dead);

    any = _zero(m, nr_use, nr_def, def, dead);

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        slp_mins_struct * y;
        uint32_t t, * op;
        unsigned f;

        if (dead[ix] || x->op != X86M_MOVI)
            continue;
        t = m->opnd[x->opnd];
        if (nr_use[t] != 1 || m->vreg[t].reg != SLP_NOREG || at[t] <= ix)
            continue;
        y = m->ins + at[t];
        if (y->op < SLP_MIR_TARGET || (f = _immediate(y->op)) == 0)
            continue;
        /* (an op of 32 bits takes any 32-bit immediate) */
        if (y->width == 32 ? (uint64_t) x->imm > UINT32_MAX
                           : x->imm < INT32_MIN || x->imm > INT32_MAX)
            continue;
        op = m->opnd + y->opnd + y->nr_def;
        if (op[1] != t)
            continue;

        /* (the uses after it move down one) */
        for (j = 1; j + 1 < y->nr_use; j++)
            op[j] = op[j + 1];
        y->nr_use--;
        y->op = f;
        y->imm = (y->width == 32) ? (int32_t) (uint32_t) x->imm : x->imm;
        dead[ix] = 1;
        any = 1;
    }

    any |= _shared_zero(m, nr_def, a, dead);

    if (any)
        _compact(m, dead);

    if (_slp_tune(m->model) & SLP_TUNE_SHIFT_OF_ADD)
        _shift_of_add(m, nr_def, a);
}
