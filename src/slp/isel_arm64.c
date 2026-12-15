/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "gr.h"
#include "jit.h"

/* Instruction selection for arm64: one walk over the program, each
 * instruction becoming a few machine instructions.  Values of all types
 * are in general registers: Z64 and limbs as words, CARRY as 0 or 1.  A
 * constant becomes an immediate where the instruction has one, and is
 * otherwise made in a register at each use. */

typedef struct
{
    slp_mir_ptr m;
    slp_srcptr p;
    uint32_t * map;             /* value of p -> virtual register */
    uint32_t * base;            /* array of p -> virtual register of its base */
}
a64_isel_struct;

/* Helpers *******************************************************************/

static uint32_t
_gpr(a64_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_GPR);
}

static uint32_t
_flags(a64_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_FLAGS);
}

static slp_mins_ptr
_op(a64_isel_struct * o, unsigned op, slong nr_def, slong nr_use, const uint32_t * opnd)
{
    return _slp_mir_add(o->m, op, nr_def, nr_use, opnd);
}

#define OPS(...) ((const uint32_t []) { __VA_ARGS__ })

/* Whether v of p is a constant; its word is then set. */
static int
_const(const a64_isel_struct * o, slp_val v, uint64_t * w)
{
    slp_val_info_srcptr info = o->p->vals + v;

    if (info->kind != SLP_VAL_CONST)
        return 0;

    *w = (info->type == SLP_MAIN) ? ((const ulong *) o->p->cst)[info->aux]
                                  : o->p->cst64[info->aux];
    return 1;
}

/* A register made equal to w. */
static uint32_t
_make(a64_isel_struct * o, uint64_t w)
{
    uint32_t r = _gpr(o), t;
    int k, zeros = 0, ones = 0, first = -1;
    int invert;

    for (k = 0; k < 4; k++)
    {
        unsigned c = (w >> (16 * k)) & 0xffff;

        zeros += (c == 0);
        ones += (c == 0xffff);
    }

    if (a64_bitmask(w) >= 0 && zeros < 3 && ones < 3)
    {
        _op(o, A64M_MOVI, 1, 0, OPS(r))->imm = (int64_t) w;
        return r;
    }

    /* from all zeros or all ones, whichever leaves fewer chunks to set */
    invert = (ones > zeros);
    for (k = 0; k < 4; k++)
    {
        unsigned c = (w >> (16 * k)) & 0xffff;

        if (c == (invert ? 0xffff : 0))
            continue;

        if (first < 0)
        {
            first = k;
            _op(o, invert ? A64M_MOVN : A64M_MOVZ, 1, 0, OPS(r))->imm
                = (int64_t) ((invert ? (c ^ 0xffff) : c) | (unsigned) k << 16);
        }
        else
        {
            t = _gpr(o);
            _op(o, A64M_MOVK, 1, 1, OPS(t, r))->imm = (int64_t) (c | (unsigned) k << 16);
            r = t;
        }
    }

    if (first < 0)
        _op(o, invert ? A64M_MOVN : A64M_MOVZ, 1, 0, OPS(r))->imm = 0;

    return r;
}

/* The register of v of p. */
static uint32_t
_get(a64_isel_struct * o, slp_val v)
{
    uint64_t w;

    if (_const(o, v, &w))
        return _make(o, w);

    FLINT_ASSERT(o->map[v] != SLP_NONE);
    return o->map[v];
}

/* Whether 0 <= c < 4096 or -4096 < c < 0, as an add or sub immediate. */
static int
_addsub_imm(int64_t c)
{
    return c > -4096 && c < 4096;
}

/* r = a + c, for a constant c */
static uint32_t
_add_const(a64_isel_struct * o, uint32_t a, int64_t c)
{
    uint32_t r = _gpr(o);

    if (_addsub_imm(c))
        _op(o, (c >= 0) ? A64M_ADDI : A64M_SUBI, 1, 1, OPS(r, a))->imm = (c >= 0) ? c : -c;
    else
        _op(o, A64M_ADD, 1, 2, OPS(r, a, _make(o, (uint64_t) c)));
    return r;
}

/* Flags from comparing a with b of p. */
static uint32_t
_cmp(a64_isel_struct * o, slp_val a, slp_val b)
{
    uint32_t f = _flags(o);
    uint64_t w;

    if (_const(o, b, &w) && w < 4096)
        _op(o, A64M_CMPI, 1, 1, OPS(f, _get(o, a)))->imm = (int64_t) w;
    else
        _op(o, A64M_CMP, 1, 2, OPS(f, _get(o, a), _get(o, b)));
    return f;
}

/* r = a << n or a >> n (arithmetic for a signed shift down) of p, for a
 * limb (counts from 64 on give 0) or a Z64 (counts below 64). */
static uint32_t
_shift(a64_isel_struct * o, slp_val a, slp_val n, int down, int limb)
{
    uint32_t r = _gpr(o), t, f;
    uint64_t c;

    if (_const(o, n, &c))
    {
        if (c >= 64)
            return _make(o, 0);

        _op(o, !down ? A64M_LSLI : limb ? A64M_LSRI : A64M_ASRI, 1, 1, OPS(r, _get(o, a)))->imm = c;
        return r;
    }

    _op(o, !down ? A64M_LSLV : limb ? A64M_LSRV : A64M_ASRV, 1, 2, OPS(r, _get(o, a), _get(o, n)));
    if (!limb)
        return r;

    /* the machine takes the count modulo 64 */
    f = _flags(o);
    _op(o, A64M_CMPI, 1, 1, OPS(f, o->map[n]))->imm = 64;
    t = _gpr(o);
    _op(o, A64M_CSELZ, 1, 2, OPS(t, r, f))->cc = A64_LO;
    return t;
}

/* The register of arr[i + off]'s address part: the index i + off in
 * elements, or SLP_NONE with *byte set if it is a constant. */
static uint32_t
_index(a64_isel_struct * o, slp_val i, int32_t off, int64_t * byte)
{
    uint64_t c;

    if (_const(o, i, &c))
    {
        int64_t k = (int64_t) c + off;

        if (k >= -32 && k < 4096)
        {
            *byte = 8 * k;
            return SLP_NONE;
        }
        return _make(o, (uint64_t) k);
    }

    return (off == 0) ? o->map[i] : _add_const(o, o->map[i], off);
}

/* Instructions **************************************************************/

static int
_instruction(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_srcptr p = o->p;
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    int type = (ins->nr_in > 0 && s[0] != SLP_NONE) ? p->vals[s[0]].type : SLP_Z64;
    int z64 = (type == SLP_Z64), carry = (type == SLP_CARRY);
    uint32_t d, e, f, a, b;
    uint64_t w;

    switch (op)
    {
        case SLP_OP_RETURN:
        {
            uint32_t v[2];
            slong k, n = 0;

            for (k = 0; k < 2; k++)
                if (s[k] != SLP_NONE)
                {
                    v[n] = _get(o, s[k]);
                    if (o->m->vreg[v[n]].pref == SLP_NOREG && o->m->vreg[v[n]].reg == SLP_NOREG)
                        o->m->vreg[v[n]].pref = (uint8_t) n;
                    n++;
                }
            _op(o, SLP_MIR_RET, 0, n, v);
            return SLP_SUCCESS;
        }

        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        {
            int load = (op == SLP_OP_LOAD);
            slp_val i = s[load ? 0 : 1];
            uint32_t base = o->base[s[load ? 1 : 2]];
            int64_t byte = 0;
            uint32_t k = _index(o, i, (int32_t) s[load ? 2 : 3], &byte);

            if (load)
            {
                d = _gpr(o);
                if (k == SLP_NONE)
                    _op(o, A64M_LDR, 1, 1, OPS(d, base))->imm = byte;
                else
                    _op(o, A64M_LDRX, 1, 2, OPS(d, base, k));
                o->map[r] = d;
            }
            else
            {
                a = _get(o, s[0]);
                if (k == SLP_NONE)
                    _op(o, A64M_STR, 0, 2, OPS(a, base))->imm = byte;
                else
                    _op(o, A64M_STRX, 0, 3, OPS(a, base, k));
            }
            return SLP_SUCCESS;
        }

        case SLP_OP_MOVE:
            o->map[r] = _get(o, s[0]);
            return SLP_SUCCESS;

        case SLP_OP_SEL:
            f = _flags(o);
            _op(o, A64M_CMPI, 1, 1, OPS(f, _get(o, s[0])))->imm = 0;
            d = _gpr(o);
            _op(o, A64M_CSEL, 1, 3, OPS(d, _get(o, s[1]), _get(o, s[2]), f))->cc = A64_NE;
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_ADD:
        case SLP_OP_SUB:
            if (_const(o, s[1], &w) && _addsub_imm((int64_t) w))
            {
                int64_t c = (op == SLP_OP_ADD) ? (int64_t) w : -(int64_t) w;

                o->map[r] = _add_const(o, _get(o, s[0]), c);
                return SLP_SUCCESS;
            }
            d = _gpr(o);
            _op(o, (op == SLP_OP_ADD) ? A64M_ADD : A64M_SUB, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_NEG:
        case SLP_OP_NOT:
        case SLP_OP_CLZ:
            d = _gpr(o);
            if (op == SLP_OP_NOT && carry)
                _op(o, A64M_EORI, 1, 1, OPS(d, _get(o, s[0])))->imm = 1;
            else
                _op(o, (op == SLP_OP_NEG) ? A64M_NEG : (op == SLP_OP_NOT) ? A64M_MVN : A64M_CLZ,
                    1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MUL:
        case SLP_OP_MULLO:
        case SLP_OP_MULHI:
        case SLP_OP_SQR:
            d = _gpr(o);
            a = _get(o, s[0]);
            b = (op == SLP_OP_SQR) ? a : _get(o, s[1]);
            _op(o, (op == SLP_OP_MULHI) ? A64M_UMULH : A64M_MUL, 1, 2, OPS(d, a, b));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MULFULL:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            d = _gpr(o);
            e = _gpr(o);
            _op(o, A64M_MUL, 1, 2, OPS(d, a, b));
            _op(o, A64M_UMULH, 1, 2, OPS(e, a, b));
            o->map[r] = d;
            o->map[r + 1] = e;
            return SLP_SUCCESS;

        case SLP_OP_FMA:
            d = _gpr(o);
            _op(o, A64M_MADD, 1, 3, OPS(d, _get(o, s[0]), _get(o, s[1]), _get(o, s[2])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            o->map[r] = _shift(o, s[0], s[1], op == SLP_OP_DIV_2EXP, !z64);
            return SLP_SUCCESS;

        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
            d = _gpr(o);
            if (_const(o, s[1], &w) && a64_bitmask(w) >= 0)
                _op(o, (op == SLP_OP_AND) ? A64M_ANDI : (op == SLP_OP_OR) ? A64M_ORRI : A64M_EORI,
                    1, 1, OPS(d, _get(o, s[0])))->imm = (int64_t) w;
            else
                _op(o, (op == SLP_OP_AND) ? A64M_AND : (op == SLP_OP_OR) ? A64M_ORR : A64M_EOR,
                    1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MIN:
        case SLP_OP_MAX:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            f = _flags(o);
            _op(o, A64M_CMP, 1, 2, OPS(f, a, b));
            d = _gpr(o);
            _op(o, A64M_CSEL, 1, 3, OPS(d, a, b, f))->cc
                = (op == SLP_OP_MIN) ? (z64 ? A64_LT : A64_LO) : (z64 ? A64_GT : A64_HI);
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            f = _cmp(o, s[0], s[1]);
            d = _gpr(o);
            _op(o, A64M_CSET, 1, 1, OPS(d, f))->cc =
                (op == SLP_OP_EQ) ? A64_EQ : (op == SLP_OP_NE) ? A64_NE
                : (op == SLP_OP_LT) ? (z64 ? A64_LT : A64_LO) : (z64 ? A64_LE : A64_LS);
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
        {
            uint32_t f2 = _flags(o);

            /* the carry flag: c for adcs, not c (no borrow) for sbcs */
            f = _flags(o);
            if (op == SLP_OP_ADC)
                _op(o, A64M_CMPI, 1, 1, OPS(f, _get(o, s[2])))->imm = 1;
            else
                _op(o, A64M_CMPZ, 1, 1, OPS(f, _get(o, s[2])));
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            d = _gpr(o);
            _op(o, (op == SLP_OP_ADC) ? A64M_ADCS : A64M_SBCS, 2, 3, OPS(d, f2, a, b, f));
            e = _gpr(o);
            _op(o, A64M_CSET, 1, 1, OPS(e, f2))->cc = (op == SLP_OP_ADC) ? A64_HS : A64_LO;
            o->map[r] = d;
            o->map[r + 1] = e;
            return SLP_SUCCESS;
        }

        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
        case SLP_OP_DIVREM_PREINV:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            d = _gpr(o);
            _op(o, z64 ? A64M_SDIV : A64M_UDIV, 1, 2, OPS(d, a, b));
            if (op == SLP_OP_DIV)
            {
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            /* a - q b; for DIVREM_PREINV the inverse is not needed */
            e = _gpr(o);
            _op(o, A64M_MSUB, 1, 3, OPS(e, d, b, a));
            if (op == SLP_OP_REM)
                o->map[r] = e;
            else
            {
                o->map[r] = d;
                o->map[r + 1] = e;
            }
            return SLP_SUCCESS;

        default:
            /* control flow, and UDIVREM_2BY1 and INV, for now */
            return SLP_ERR_UNSUPPORTED;
    }
}

int
_slp_arm64_isel(slp_mir_ptr m, const slp_t p, slp_arena_ptr a)
{
    a64_isel_struct o;
    slong ix, k;
    int status = SLP_SUCCESS;

    /* MAIN values must be limbs */
    if (p->ctx->which_ring != GR_CTX_LIMB)
        for (k = 0; k < p->nr_vals; k++)
            if (p->vals[k].type == SLP_MAIN)
                return SLP_ERR_UNSUPPORTED;

    o.m = m;
    o.p = p;
    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.base = _slp_arena_alloc(a, FLINT_MAX(p->nr_arrs, 1) * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
        o.map[k] = SLP_NONE;

    /* the arguments, 0 to 7 in x0 to x7 */
    for (k = 0; k < p->nr_args; k++)
    {
        uint32_t v = _gpr(&o);

        if (k < 8)
            m->vreg[v].reg = (uint8_t) k;
        _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = k;

        if (p->args[k].is_array)
            o.base[p->args[k].idx] = v;
        else
            o.map[p->args[k].idx] = v;
    }

    for (ix = 0; ix < p->nr_ins && status == SLP_SUCCESS; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        status = _instruction(&o, ins, (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0]);
    }

    /* a program returning nothing may end without RETURN */
    if (status == SLP_SUCCESS && (m->nr_ins == 0 || m->ins[m->nr_ins - 1].op != SLP_MIR_RET))
        _op(&o, SLP_MIR_RET, 0, 0, NULL);

    return status;
}

#undef OPS
