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
 * otherwise made in a register at each use.
 *
 * Limbs of a width w < 64 are kept zero-extended, below 2^w: what may
 * leave that is reduced by an and with 2^w - 1 after it, but of width 32,
 * where the 32-bit forms (on w registers, which zero the upper half) do
 * it.  The ops that keep it (and, or, xor, compares, min and max,
 * divisions, shifts down) are those of words.  Loads zero-extend, and
 * arguments are reduced at the entry.
 *
 * Control flow keeps its structure.  A loop runs at least once (min >= 1),
 * so it is tested at its end:
 *
 *         copy carried, ... <- init, ...    (and index <- 0)
 *     head:
 *         body
 *         index = index + 1
 *         copy carried, ... <- next, ...
 *         cmp index, n
 *         b.lt head
 *
 * and the results are the carried registers.  But a loop may carry one
 * CARRY value in the flags, if it is the carry into an ADC or SBB (as its
 * flags, kept there by _slp_flags if it can); then the end is
 *
 *         index = index + 1
 *         copy carried, ... <- next, ...
 *         t = index - n
 *         cbnz t, head
 *
 * which leaves the flags alone (and is the same, as the loop runs at
 * least once).  The compare and branch are together, as the machine
 * fuses them.  (If a next value is the index, the index is stepped into
 * a new register, copied along.)  A next value made in a straight body
 * after the last read of its carried register is made in that register
 * instead of copied (_coalesce).  A do loop is the same, with its condition copied along (it
 * may be a carried value, read before they change) and tested by cbnz, or
 * by b.cond if it is in the flags.  An if is
 *
 *         cbz c, else
 *         then arm; copy res, ... <- yield, ...; b fi
 *     else:
 *         else arm; copy res, ... <- yield, ...
 *     fi:
 *
 * where the copies are parallel.
 *
 * A CARRY value made in the flags (by a compare, or as the carry of ADC
 * or SBB) is those flags, with the condition that is the value (or its
 * negation, for a NOT).  An IF, SEL, DO loop or the carry into ADC or SBB
 * reads them, and others get the value in a register from a cset before
 * them.  Where something writes the flags in between, _slp_flags moves the
 * value.  Other CARRY values are in registers, as 0 or 1, and are compared
 * where flags are needed.
 *
 * A CARRY value of several lanes is a mask in a vector register, with all
 * bits of a lane set where it is 1; or the negation of what is there, for
 * a NOT or NE, which a SEL takes by exchanging its operands. */

/* A loop or if being made. */
typedef struct
{
    uint32_t head;              /* label: the start of a loop, or else */
    uint32_t fi;                /* label: the end of an if */
    slp_val n;                  /* the trip count of a loop */
    uint32_t * res;             /* the result registers of an if */
    int has_else;
    int flags;                  /* a loop carries a value in the flags */
    slong top;                  /* the first instruction of a loop body */
    int ptrs;                   /* a loop reaches its arrays through pointers */
    uint32_t cnt;               /* ... and counts down in cnt */
    uint32_t exit;              /* label after a loop that may run no times */
}
a64_block_struct;

/* The register reg with the address of element i (a value of p) of array
 * arr. */
typedef struct
{
    slong arr;
    slp_val i;
    uint32_t reg;
}
a64_addr_struct;

typedef struct
{
    slp_mir_ptr m;
    slp_srcptr p;
    slp_arena_ptr a;
    uint32_t * map;             /* value of p -> virtual register */
    uint32_t * half;            /* value of p that is a vector loaded from narrower
                                   elements -> virtual register with these as
                                   halves, in its low 8 bytes; others -> SLP_NONE */
    uint32_t * base;            /* array of p -> virtual register of its base */
    a64_block_struct * block;   /* the open blocks */
    slong depth;
    uint8_t * inv;              /* value of p in flags, or a mask -> whether it is
                                   their negation */
    uint8_t * cin;              /* value of p -> whether it is the carry into ADC (1) or SBB (2) */
    uint32_t zero;              /* xzr, or SLP_NONE until used */
    slong ix;                   /* the instruction of p being selected */
    slp_ptr_struct * pt;        /* the pointers of the loop being made */
    slong nr_pt;
    slp_ptr_struct * ends;      /* pointers left by the pointer loop just
                                   made, at element addr (its trip count) */
    slong nr_ends;
    slp_ptr_scan_struct scan;   /* for finding the pointers of loops */
    slong run;                  /* where the straight run being made began */
    a64_addr_struct addr[8];    /* addresses made in it, for vectors */
    slong nr_addr;              /* (as many as have been: the last 8 are kept) */
    int fl;                     /* MAIN is floats, in FPRs */
    int single;                 /* ... of single precision (else doubles) */
    int limb;                   /* MAIN is limbs of this width, or 0 */
    uint64_t mask;              /* ... 2^limb - 1 */
    int cssc;                   /* ctz and cnt of general registers */
    uint32_t lr;                /* of a function: where it returns to */
}
a64_isel_struct;

/* Helpers *******************************************************************/

static uint32_t
_gpr(a64_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_GPR);
}

static uint32_t
_fpr(a64_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_FPR);
}

/* (of 16 bytes) */
static uint32_t
_vec(a64_isel_struct * o)
{
    uint32_t r = _fpr(o);

    o->m->vreg[r].flags = SLP_VREG_WIDE;
    return r;
}

/* Whether v of p is a float (a double, or one of single precision), or a
   vector of them. */
static int
_isf(const a64_isel_struct * o, slp_val v)
{
    return o->fl && o->p->vals[v].type == SLP_MAIN;
}

/* x if v of p, a float, is the NEG of x, with *neg flipped; else v. */
static slp_val
_unneg(const a64_isel_struct * o, slp_val v, int * neg)
{
    slp_val_info_srcptr info = o->p->vals + v;

    if (info->kind != SLP_VAL_INS || o->p->ins[info->aux].op != SLP_OP_NEG)
        return v;
    *neg ^= 1;
    return o->p->ins[info->aux].in[0];
}

/* A new register for v of p (not for flags). */
static uint32_t
_new(a64_isel_struct * o, slp_val v)
{
    if (o->p->vals[v].lanes > 1)
        return _vec(o);
    return _isf(o, v) ? _fpr(o) : _gpr(o);
}

/* New flags, that are condition cc (or SLP_NOCC). */
static uint32_t
_flags(a64_isel_struct * o, int cc)
{
    uint32_t f = _slp_mir_vreg(o->m, SLP_RC_FLAGS);

    o->m->vreg[f].cc = (uint8_t) cc;
    return f;
}

/* (an op on floats is of their precision, and one that moves lanes of limbs of 32
   bits, too; one on lanes of limbs is on lanes of their width) */
static slp_mins_ptr
_op(a64_isel_struct * o, unsigned op, slong nr_def, slong nr_use, const uint32_t * opnd)
{
    slp_mins_ptr x = _slp_mir_add(o->m, op, nr_def, nr_use, opnd);

    x->single = (o->single && op >= A64M_FADD && op <= A64M_FZERO)
        || (o->limb == 32 && (op == A64M_VDUPX || op == A64M_VGETX || op == A64M_VINSX));
    if (o->limb == 64 && op >= A64M_VADD && op <= A64M_VSRI && op != A64M_VREV64 && op != A64M_VEXT)
        x->width = 64;
    return x;
}

#define OPS(...) ((const uint32_t []) { __VA_ARGS__ })

/* Whether v of p is a constant; its word is then set. */
static int
_const(const a64_isel_struct * o, slp_val v, uint64_t * w)
{
    slp_val_info_srcptr info = o->p->vals + v;

    if (info->kind != SLP_VAL_CONST)
        return 0;

    if (info->type == SLP_MAIN)
        *w = _slp_word_get(GR_ENTRY(o->p->cst, info->aux, o->p->ctx->sizeof_elem),
                           o->p->ctx->sizeof_elem);
    else
        *w = o->p->cst64[info->aux];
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

/* The imm8 of the fmov that makes the float with bits w, or -1. */
static int
_imm8(const a64_isel_struct * o, uint64_t w)
{

    if (o->single)
    {
        uint32_t u = (uint32_t) w;
        float f;
        double d;

        memcpy(&f, &u, sizeof(f));
        d = f;
        memcpy(&w, &d, sizeof(d));
    }
    return a64_fp_imm8(w);
}

/* An FPR made equal to the float with bits w: +0 by movi, those of the
 * 8-bit form by fmov, others through a GPR. */
static uint32_t
_makef(a64_isel_struct * o, uint64_t w)
{
    uint32_t r = _fpr(o);
    int k = _imm8(o, w);

    if (w == 0)
        _op(o, A64M_FZERO, 1, 0, OPS(r));
    else if (k >= 0)
        _op(o, A64M_FMOVI, 1, 0, OPS(r))->imm = k;
    else
        _op(o, A64M_FMOVDX, 1, 1, OPS(r, _make(o, w)));
    return r;
}

/* The bits of the float 2^k, a normal number: -1022 <= k <= 1023 for a
 * double, -126 <= k <= 127 for a float. */
static uint64_t
_pow2(const a64_isel_struct * o, int k)
{
    if (o->single)
    {
        FLINT_ASSERT(k >= -126 && k <= 127);
        return (uint64_t) (127 + k) << 23;
    }
    FLINT_ASSERT(k >= -1022 && k <= 1023);
    return (uint64_t) (1023 + k) << 52;
}

/* Whether v of p is in flags. */
static int
_in_flags(const a64_isel_struct * o, slp_val v)
{
    return o->map[v] != SLP_NONE && o->m->vreg[o->map[v]].cls == SLP_RC_FLAGS;
}

/* The condition that is v of p, in flags. */
static a64_cond_t
_cc(const a64_isel_struct * o, slp_val v)
{
    a64_cond_t cc = (a64_cond_t) o->m->vreg[o->map[v]].cc;

    return o->inv[v] ? A64_INVERT(cc) : cc;
}

/* The register of v of p (made by cset, if v is in flags). */
static uint32_t
_get(a64_isel_struct * o, slp_val v)
{
    uint64_t w;

    if (_const(o, v, &w))
        return _isf(o, v) ? _makef(o, w) : _make(o, w);

    FLINT_ASSERT(o->map[v] != SLP_NONE);
    if (_in_flags(o, v))
    {
        uint32_t d = _gpr(o);

        _op(o, A64M_CSET, 1, 1, OPS(d, o->map[v]))->cc = _cc(o, v);
        return d;
    }
    if (o->inv[v])
    {
        uint32_t d = _vec(o);

        _op(o, A64M_VNOT, 1, 1, OPS(d, o->map[v]));
        return d;
    }
    return o->map[v];
}

/* xzr: for an operand where register 31 is xzr (not sp), and not of a
 * copy. */
static uint32_t
_zr(a64_isel_struct * o)
{
    if (o->zero == SLP_NONE)
    {
        o->zero = _gpr(o);
        o->m->vreg[o->zero].reg = A64_ZR;
        o->m->vreg[o->zero].flags = SLP_VREG_ZERO;
    }
    return o->zero;
}

/* The register of v of p, or xzr if v is 0 (as for _zr; not a float). */
static uint32_t
_getz(a64_isel_struct * o, slp_val v)
{
    uint64_t w;

    FLINT_ASSERT(!_isf(o, v));
    if (!_const(o, v, &w) || w != 0)
        return _get(o, v);
    return _zr(o);
}

/* A register with the word of v of p for a store: a constant (also a
 * double) in a GPR, xzr for 0. */
static uint32_t
_get_word(a64_isel_struct * o, slp_val v)
{
    uint64_t w;

    if (!_const(o, v, &w))
        return _get(o, v);
    return (w == 0) ? _zr(o) : _make(o, w);
}

/* New flags whose condition cc (A64_HS, A64_LO, A64_NE or A64_EQ) is the
 * value of g, 0 or 1. */
static uint32_t
_test(a64_isel_struct * o, uint32_t g, int cc)
{
    uint32_t f = _flags(o, cc);
    int64_t imm;
    unsigned op = _slp_a64_test(cc, &imm);

    _op(o, op, 1, 1, OPS(f, g))->imm = imm;
    return f;
}

/* Flags whose condition cc (as for _test) is the CARRY value v of p.  A
 * constant is one compare of xzr with itself: cmp xzr, xzr sets Z and C,
 * cmn xzr, xzr sets Z and clears C. */
static uint32_t
_flags_as(a64_isel_struct * o, slp_val v, int cc)
{
    uint64_t w;

    if (_in_flags(o, v) && (int) _cc(o, v) == cc)
        return o->map[v];
    if (_const(o, v, &w) && (w == (cc == A64_HS || cc == A64_EQ) || cc == A64_HS || cc == A64_LO))
    {
        uint32_t f = _flags(o, cc), z = _zr(o);
        int set = (w == (cc == A64_HS || cc == A64_EQ));

        _op(o, set ? A64M_CMPZ : A64M_CMNZ, 1, 1, OPS(f, z));
        return f;
    }
    return _test(o, _get(o, v), cc);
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

/* Flags from comparing a with b of p, as condition cc. */
static uint32_t
_cmp(a64_isel_struct * o, slp_val a, slp_val b, int cc)
{
    uint32_t f = _flags(o, cc);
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
    f = _flags(o, SLP_NOCC);
    _op(o, A64M_CMPI, 1, 1, OPS(f, o->map[n]))->imm = 64;
    t = _gpr(o);
    _op(o, A64M_CSELZ, 1, 2, OPS(t, r, f))->cc = A64_LO;
    return t;
}

/* The register of arr[i + off]'s address part: the index i + off in
 * elements, or SLP_NONE with *byte set if it is a constant (for elements
 * of sz bytes). */
static uint32_t
_index(a64_isel_struct * o, slp_val i, int32_t off, int sz, int64_t * byte)
{
    uint64_t c;

    if (_const(o, i, &c))
    {
        int64_t k = (int64_t) c + off;

        if (k >= -32 && k < 4096)
        {
            *byte = sz * k;
            return SLP_NONE;
        }
        return _make(o, (uint64_t) k);
    }

    return (off == 0) ? o->map[i] : _add_const(o, o->map[i], off);
}

/* Copies the n values src of p to the registers dst, and the register
 * src1 to dst1 if dst1 is not SLP_NONE, in parallel.  Flags in dst get
 * their condition. */
static void
_copy(a64_isel_struct * o, const uint32_t * dst, const slp_val * src, slong n,
        uint32_t dst1, uint32_t src1)
{
    slong k, j, m = n + (dst1 != SLP_NONE);
    uint32_t * opnd;

    if (m == 0)
        return;

    opnd = _slp_arena_alloc(o->a, 2 * m * sizeof(uint32_t));
    for (k = 0; k < n; k++)
    {
        opnd[k] = dst[k];
        if (o->m->vreg[dst[k]].cls != SLP_RC_FLAGS)
        {
            slong i;

            /* (a value in the flags is set in its register itself, if no
               other is copied from that) */
            for (i = 0; i < n && (i == k || o->map[src[i]] != dst[k]); i++)
                ;
            if (_in_flags(o, src[k]) && i == n && (dst1 == SLP_NONE || src1 != dst[k]))
            {
                _op(o, A64M_CSET, 1, 1, OPS(dst[k], o->map[src[k]]))->cc = _cc(o, src[k]);
                opnd[m + k] = dst[k];
            }
            else
                opnd[m + k] = _get(o, src[k]);
        }
    }
    /* (after the csets, which read flags a test would write) */
    for (k = 0; k < n; k++)
        if (o->m->vreg[dst[k]].cls == SLP_RC_FLAGS)
            opnd[m + k] = _flags_as(o, src[k], o->m->vreg[dst[k]].cc);
    if (dst1 != SLP_NONE)
    {
        opnd[n] = dst1;
        opnd[m + n] = src1;
    }

    /* (without copies to themselves) */
    for (k = j = 0; k < m; k++)
        if (opnd[k] != opnd[m + k])
        {
            opnd[j] = opnd[k];
            opnd[m + j++] = opnd[m + k];
        }
    if (j == 0)
        return;
    for (k = 0; k < j; k++)
        opnd[j + k] = opnd[m + k];

    _op(o, SLP_MIR_COPY, j, j, opnd);
}

/* Makes the next values s of p of the nr carried registers c of a loop,
 * whose body starts at MIR instruction top, in c where it can (as
 * _slp_isel_coalesce).  (A mask kept as its negation is one of v as well, as
 * its register is read after the body.) */
static void
_coalesce(a64_isel_struct * o, slong top, const uint32_t * c, const slp_val * s, slong nr)
{
    uint32_t * v = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    uint64_t w;
    slong k;

    for (k = 0; k < nr; k++)
        v[k] = _const(o, s[k], &w) ? SLP_NONE : o->map[s[k]];
    _slp_isel_coalesce(o->m, top, NULL, c, v, nr);
    for (k = 0; k < nr; k++)
        if (v[k] != SLP_NONE)
            o->map[s[k]] = v[k];
}

/* The operand slots of ins of p. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* New registers for the n values s of p */
static uint32_t *
_regs(a64_isel_struct * o, const slp_val * s, slong n)
{
    uint32_t * r = _slp_arena_alloc(o->a, FLINT_MAX(n, 1) * sizeof(uint32_t));
    slong k;

    for (k = 0; k < n; k++)
        r[k] = _new(o, s[k]);
    return r;
}

static void
_label(a64_isel_struct * o, uint32_t l)
{
    _op(o, SLP_MIR_LABEL, 0, 0, NULL)->aux = l;
}

/* Sets v of p to the register (or flags) f. */
static void
_set(a64_isel_struct * o, slp_val v, uint32_t f)
{
    o->map[v] = f;
    o->inv[v] = 0;
}

/* Flags with a condition *cc that is the CARRY value v of p. */
static uint32_t
_cond(a64_isel_struct * o, slp_val v, a64_cond_t * cc)
{
    if (_in_flags(o, v))
    {
        *cc = _cc(o, v);
        return o->map[v];
    }

    *cc = A64_NE;
    return _test(o, _get(o, v), A64_NE);
}

/* The registers of the nr carried values of the loop whose index is r of
 * p: the first value carried into ADC or SBB is in flags (and B->flags is
 * set), the others in registers. */
static uint32_t *
_carried(a64_isel_struct * o, a64_block_struct * B, slp_val r, slong nr)
{
    uint32_t * c = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    slong k;

    B->flags = 0;
    for (k = 0; k < nr; k++)
        if (!B->flags && o->cin[r + 1 + k])
        {
            c[k] = _flags(o, (o->cin[r + 1 + k] == 1) ? A64_HS : A64_LO);
            B->flags = 1;
        }
        else
            c[k] = _new(o, r + 1 + k);
    return c;
}

static int _pointers(a64_isel_struct * o, slong ix);
static void _pair(a64_isel_struct * o, slong top);
static void _step(a64_isel_struct * o, slong top);

/* Narrow limbs **************************************************************/

/* x made of the 32-bit form, if MAIN values of type are limbs of width
 * 32. */
static slp_mins_ptr
_w32(const a64_isel_struct * o, slp_mins_ptr x, int type)
{
    if (type == SLP_MAIN && o->limb == 32)
        x->width = 32;
    return x;
}

/* d, or d reduced below 2^w for limbs of width w of 8 or 16 bits. */
static uint32_t
_wrap(a64_isel_struct * o, uint32_t d)
{
    uint32_t t;

    if (o->limb != 8 && o->limb != 16)
        return d;
    t = _gpr(o);
    _op(o, A64M_ANDI, 1, 1, OPS(t, d))->imm = (int64_t) o->mask;
    return t;
}

/* The number of trailing zeros of the limb a, the width for 0: past a limb
 * of 8 or 16 bits by a one put there. */
static uint32_t
_ctz(a64_isel_struct * o, uint32_t a)
{
    uint32_t t;

    if (o->limb < 32)
    {
        t = _gpr(o);
        _op(o, A64M_ORRI, 1, 1, OPS(t, a))->imm = INT64_C(1) << o->limb;
        a = t;
    }
    if (!o->cssc)
    {
        t = _gpr(o);
        _w32(o, _op(o, A64M_RBIT, 1, 1, OPS(t, a)), SLP_MAIN);
        a = t;
    }
    t = _gpr(o);
    _w32(o, _op(o, o->cssc ? A64M_CTZ : A64M_CLZ, 1, 1, OPS(t, a)), SLP_MAIN);
    return t;
}

/* The number of ones of the limb a (of any width, zero-extended): without
 * CSSC, summed over its bytes in an FPR. */
static uint32_t
_popcnt(a64_isel_struct * o, uint32_t a)
{
    uint32_t d = _gpr(o), t, u;

    if (o->cssc)
    {
        _op(o, A64M_CNT, 1, 1, OPS(d, a));
        return d;
    }

    t = _fpr(o);
    _op(o, A64M_FMOVDX, 1, 1, OPS(t, a));
    u = _fpr(o);
    _op(o, A64M_CNTB, 1, 1, OPS(u, t));
    if (o->limb > 8)
    {
        t = u;
        u = _fpr(o);
        _op(o, A64M_ADDVB, 1, 1, OPS(u, t));
    }
    _op(o, A64M_FMOVXD, 1, 1, OPS(d, u));
    return d;
}

/* The inverse of a, odd, modulo 2^w for limbs of width w (of any): x = 3a
 * xor 2 is right modulo 2^5, and with a x = 1 - y, x (1 + y) is right to
 * twice as many bits, and leaves y^2 for y. */
static uint32_t
_inv(a64_isel_struct * o, uint32_t a)
{
    uint32_t t = _gpr(o), u = _gpr(o), x = _gpr(o), y = _gpr(o);
    int bits;

    _op(o, A64M_ADD, 1, 2, OPS(t, a, a));
    _op(o, A64M_ADD, 1, 2, OPS(u, t, a));
    _op(o, A64M_EORI, 1, 1, OPS(x, u))->imm = 2;
    _op(o, A64M_MSUB, 1, 3, OPS(y, a, x, _make(o, 1)));

    for (bits = 5; bits < o->limb; bits *= 2)
    {
        if (bits > 5)
        {
            t = _gpr(o);
            _op(o, A64M_MUL, 1, 2, OPS(t, y, y));
            y = t;
        }
        t = _gpr(o);
        _w32(o, _op(o, A64M_MADD, 1, 3, OPS(t, x, y, x)), SLP_MAIN);
        x = t;
    }
    return _wrap(o, x);
}

/* (q, r) = (hi 2^64 + lo) / d, for d normalised, hi < d and v =
 * n_preinvert_limb(d): Moller and Granlund, Improved division by invariant
 * integers, algorithm 4, with selects for its two corrections. */
static void
_udivrem_2by1(a64_isel_struct * o, uint32_t * q, uint32_t * r,
        uint32_t hi, uint32_t lo, uint32_t d, uint32_t v)
{
    uint32_t p0 = _gpr(o), p1 = _gpr(o), q0 = _gpr(o), q1 = _gpr(o), q2 = _gpr(o), q3 = _gpr(o);
    uint32_t r0 = _gpr(o), r1 = _gpr(o), r2 = _gpr(o), r3 = _gpr(o);
    uint32_t c = _flags(o, A64_HS), f = _flags(o, SLP_NOCC), g = _flags(o, SLP_NOCC);

    /* (q1, q0) = v hi + (hi, lo) */
    _op(o, A64M_MUL, 1, 2, OPS(p0, v, hi));
    _op(o, A64M_UMULH, 1, 2, OPS(p1, v, hi));
    _op(o, A64M_ADDS, 2, 2, OPS(q0, c, p0, lo));
    _op(o, A64M_ADC, 1, 3, OPS(q1, p1, hi, c));

    /* q1 + 1, unless the remainder it leaves is above q0: then q1 */
    _op(o, A64M_ADDI, 1, 1, OPS(q2, q1))->imm = 1;
    _op(o, A64M_MSUB, 1, 3, OPS(r0, q2, d, lo));
    _op(o, A64M_ADD, 1, 2, OPS(r1, r0, d));
    _op(o, A64M_CMP, 1, 2, OPS(f, r0, q0));
    _op(o, A64M_CSEL, 1, 3, OPS(q3, q1, q2, f))->cc = A64_HI;
    _op(o, A64M_CSEL, 1, 3, OPS(r2, r1, r0, f))->cc = A64_HI;

    /* and one more (rarely) if the remainder is not below d */
    _op(o, A64M_SUBS, 2, 2, OPS(r3, g, r2, d));
    *q = _gpr(o);
    *r = _gpr(o);
    _op(o, A64M_CSINC, 1, 3, OPS(*q, q3, q3, g))->cc = A64_LO;
    _op(o, A64M_CSEL, 1, 3, OPS(*r, r2, r3, g))->cc = A64_LO;
}

/* An arithmetic instruction ins of p (operands s) on limbs of width w <
 * 64 that may leave 2^w (or of which another form is better); those that
 * keep below it are as on words.  Products of limbs below 2^w are exact
 * in a word, and the high half is a shift of it.  Rotations of w = 32 are
 * those of w registers; of 8 or 16, bits of a + 2^w a (by ubfx, or a shift
 * and an and).  A carry or
 * borrow out of w = 32 is in the flags, as for words (not here); of 8 or
 * 16 it is bit w of the sum, or the sign of the difference, in a
 * register. */
static int
_narrow(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    int w = o->limb, w32 = (w == 32);
    uint32_t d, e, t, a, b, f;
    uint64_t c;
    slp_mins_ptr x;

    switch (op)
    {
        case SLP_OP_ADD:
        case SLP_OP_SUB:
            d = _gpr(o);
            if (_const(o, s[1], &c) && c < 4096)
            {
                x = _op(o, (op == SLP_OP_ADD) ? A64M_ADDI : A64M_SUBI, 1, 1, OPS(d, _get(o, s[0])));
                x->imm = (int64_t) c;
            }
            else
                x = _op(o, (op == SLP_OP_ADD) ? A64M_ADD : A64M_SUB, 1, 2,
                        OPS(d, _getz(o, s[0]), _getz(o, s[1])));
            _w32(o, x, SLP_MAIN);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_NEG:
            d = _gpr(o);
            _w32(o, _op(o, A64M_NEG, 1, 1, OPS(d, _get(o, s[0]))), SLP_MAIN);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_NOT:
            d = _gpr(o);
            _op(o, A64M_EORI, 1, 1, OPS(d, _get(o, s[0])))->imm = (int64_t) o->mask;
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_CLZ:
            d = _gpr(o);
            _w32(o, _op(o, A64M_CLZ, 1, 1, OPS(d, _get(o, s[0]))), SLP_MAIN);
            if (!w32)
            {
                t = d;
                d = _gpr(o);
                _op(o, A64M_SUBI, 1, 1, OPS(d, t))->imm = 64 - w;
            }
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MUL:
        case SLP_OP_MULLO:
        case SLP_OP_SQR:
        case SLP_OP_FMA:
            d = _gpr(o);
            a = _getz(o, s[0]);
            b = (op == SLP_OP_SQR) ? a : _getz(o, s[1]);
            if (op == SLP_OP_FMA)
                x = _op(o, A64M_MADD, 1, 3, OPS(d, a, b, _getz(o, s[2])));
            else
                x = _op(o, A64M_MUL, 1, 2, OPS(d, a, b));
            _w32(o, x, SLP_MAIN);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
            t = _gpr(o);
            a = _getz(o, s[0]);
            _op(o, A64M_MUL, 1, 2, OPS(t, a, _getz(o, s[1])));
            e = _gpr(o);
            _op(o, A64M_LSRI, 1, 1, OPS(e, t))->imm = w;
            if (op == SLP_OP_MULHI)
            {
                o->map[r] = e;
                return SLP_SUCCESS;
            }
            d = _gpr(o);
            _op(o, A64M_ANDI, 1, 1, OPS(d, t))->imm = (int64_t) o->mask;
            o->map[r] = d;
            o->map[r + 1] = e;
            return SLP_SUCCESS;

        case SLP_OP_MUL_2EXP:
            if (_const(o, s[1], &c))
            {
                if (c >= (uint64_t) w)
                {
                    o->map[r] = _make(o, 0);
                    return SLP_SUCCESS;
                }
                d = _gpr(o);
                _w32(o, _op(o, A64M_LSLI, 1, 1, OPS(d, _get(o, s[0]))), SLP_MAIN)->imm = (int64_t) c;
                o->map[r] = _wrap(o, d);
                return SLP_SUCCESS;
            }
            /* (the machine takes the count mod 32 or 64, and from w on the
               result is 0) */
            d = _gpr(o);
            _w32(o, _op(o, A64M_LSLV, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1]))), SLP_MAIN);
            d = _wrap(o, d);
            f = _flags(o, SLP_NOCC);
            _op(o, A64M_CMPI, 1, 1, OPS(f, o->map[s[1]]))->imm = w;
            t = _gpr(o);
            _op(o, A64M_CSELZ, 1, 2, OPS(t, d, f))->cc = A64_LO;
            o->map[r] = t;
            return SLP_SUCCESS;

        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            a = _get(o, s[0]);
            if (_const(o, s[1], &c))
            {
                /* by j right */
                unsigned j = (unsigned) (((op == SLP_OP_ROTR) ? c : -c) % (uint64_t) w);

                if (j == 0)
                {
                    o->map[r] = a;
                    return SLP_SUCCESS;
                }
                d = _gpr(o);
                if (w32)
                {
                    _w32(o, _op(o, A64M_EXTR, 1, 2, OPS(d, a, a)), SLP_MAIN)->imm = j;
                    o->map[r] = d;
                    return SLP_SUCCESS;
                }
                /* (bits j to j + w - 1 of a + 2^w a) */
                t = _gpr(o);
                _op(o, A64M_ORR, 1, 2, OPS(t, a, a))->imm = (A64_LSL << 8) | w;
                _op(o, A64M_UBFX, 1, 1, OPS(d, t))->imm = j | w << 8;
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            /* (rotl by k is rotr by -k) */
            b = o->map[s[1]];
            if (op == SLP_OP_ROTL)
            {
                t = _gpr(o);
                _op(o, A64M_NEG, 1, 1, OPS(t, b));
                b = t;
            }
            d = _gpr(o);
            if (w32)
            {
                _w32(o, _op(o, A64M_RORV, 1, 2, OPS(d, a, b)), SLP_MAIN);
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            t = _gpr(o);
            _op(o, A64M_ANDI, 1, 1, OPS(t, b))->imm = w - 1;
            e = _gpr(o);
            _op(o, A64M_ORR, 1, 2, OPS(e, a, a))->imm = (A64_LSL << 8) | w;
            _op(o, A64M_LSRV, 1, 2, OPS(d, e, t));
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
        {
            int sbb = (op == SLP_OP_SBB);

            FLINT_ASSERT(!w32);
            a = _getz(o, s[0]);
            b = _getz(o, s[1]);
            t = _gpr(o);
            if (_const(o, s[2], &c) && c == 0)
                _op(o, sbb ? A64M_SUB : A64M_ADD, 1, 2, OPS(t, a, b));
            else
            {
                f = _flags_as(o, s[2], sbb ? A64_LO : A64_HS);
                _op(o, sbb ? A64M_SBC : A64M_ADC, 1, 3, OPS(t, a, b, f));
            }
            d = _gpr(o);
            _op(o, A64M_ANDI, 1, 1, OPS(d, t))->imm = (int64_t) o->mask;
            e = _gpr(o);
            _op(o, A64M_LSRI, 1, 1, OPS(e, t))->imm = sbb ? 63 : w;
            o->map[r] = d;
            _set(o, r + 1, e);
            return SLP_SUCCESS;
        }

        default:
            flint_throw(FLINT_ERROR, "_narrow: op %d\n", (int) op);
    }
}

/* Floats ********************************************************************/

/* r = y 2^k or y 2^-k (for div), for a Z64 count k >= 0 of p, rounded
 * once, as musl's scalbn: y is multiplied by powers of two that are
 * normal numbers, all exactly but the last.  For doubles: up, by 2^1023 at
 * most twice and then 2^min(k, 1023) (enough as 2^2098 overflows every
 * double but 0); down, by 2^-969 at most twice, while k > 1022, and then
 * 2^-min(k, 1022).  The rounding of the last steps is the only one: an
 * earlier one rounds only a value below 2^-1022, which the steps left
 * take below 2^-1076, to 0 (as the exact result).  For floats the same
 * with 127, 102 = 126 - 24 and 126 (2^381 overflows every float but 0,
 * and below 2^-126, the steps left take a value below 2^-151).  With no
 * branches, the factors are chosen by csel and fcsel. */
static uint32_t
_scale(a64_isel_struct * o, uint32_t y, slp_val n, int div)
{
    uint32_t k, t, u, f, g, c;
    uint64_t w;
    int step;
    int up = o->single ? 127 : 1023, down = o->single ? 126 : 1022;
    int small_e = o->single ? 102 : 969, shift = o->single ? 23 : 52;

    if (_const(o, n, &w))
    {
        /* (the same steps, with constant factors) */
        int64_t e = (int64_t) FLINT_MIN(w, 2200);

        for (step = 0; step < 2; step++)
            if (div ? (e > down) : (e > up))
            {
                t = _fpr(o);
                _op(o, A64M_FMUL, 1, 2, OPS(t, y, _makef(o, _pow2(o, div ? -small_e : up))));
                y = t;
                e -= div ? small_e : up;
            }
        e = FLINT_MIN(e, div ? down : up);
        if (e == 0)
            return y;
        t = _fpr(o);
        _op(o, A64M_FMUL, 1, 2, OPS(t, y, _makef(o, _pow2(o, div ? (int) -e : (int) e))));
        return t;
    }

    k = _get(o, n);
    c = _make(o, _pow2(o, 0));

    if (!div)
    {
        uint32_t lim = _make(o, (uint64_t) up);

        for (step = 0; step < 3; step++)
        {
            /* a = min(k, up); y = y 2^a; k = k - a */
            f = _flags(o, SLP_NOCC);
            _op(o, A64M_CMPI, 1, 1, OPS(f, k))->imm = up;
            t = _gpr(o);
            _op(o, A64M_CSEL, 1, 3, OPS(t, k, lim, f))->cc = A64_LS;
            u = _gpr(o);
            _op(o, A64M_ADD, 1, 2, OPS(u, c, t))->imm = (A64_LSL << 8) | shift;
            g = _fpr(o);
            _op(o, A64M_FMOVDX, 1, 1, OPS(g, u));
            u = _fpr(o);
            _op(o, A64M_FMUL, 1, 2, OPS(u, y, g));
            y = u;
            if (step < 2)
            {
                u = _gpr(o);
                _op(o, A64M_SUB, 1, 2, OPS(u, k, t));
                k = u;
            }
        }
        return y;
    }
    else
    {
        uint32_t one = _makef(o, _pow2(o, 0)), small = _makef(o, _pow2(o, -small_e));
        uint32_t lim = _make(o, (uint64_t) down);

        for (step = 0; step < 2; step++)
        {
            /* if k > down: y = y 2^-small_e, k = k - small_e */
            f = _flags(o, SLP_NOCC);
            _op(o, A64M_CMPI, 1, 1, OPS(f, k))->imm = down;
            g = _fpr(o);
            _op(o, A64M_FCSEL, 1, 3, OPS(g, small, one, f))->cc = A64_HI;
            u = _fpr(o);
            _op(o, A64M_FMUL, 1, 2, OPS(u, y, g));
            y = u;
            t = _gpr(o);
            _op(o, A64M_SUBI, 1, 1, OPS(t, k))->imm = small_e;
            u = _gpr(o);
            _op(o, A64M_CSEL, 1, 3, OPS(u, t, k, f))->cc = A64_HI;
            k = u;
        }

        /* y 2^-min(k, down) */
        f = _flags(o, SLP_NOCC);
        _op(o, A64M_CMPI, 1, 1, OPS(f, k))->imm = down;
        t = _gpr(o);
        _op(o, A64M_CSEL, 1, 3, OPS(t, k, lim, f))->cc = A64_LS;
        u = _gpr(o);
        _op(o, A64M_SUB, 1, 2, OPS(u, c, t))->imm = (A64_LSL << 8) | shift;
        g = _fpr(o);
        _op(o, A64M_FMOVDX, 1, 1, OPS(g, u));
        u = _fpr(o);
        _op(o, A64M_FMUL, 1, 2, OPS(u, y, g));
        return u;
    }
}

/* A register with the scalar CARRY v of p as the lane of a mask. */
static uint32_t
_mask_word(a64_isel_struct * o, slp_val v)
{
    uint32_t t;
    uint64_t w;

    if (_const(o, v, &w))
        return (w == 0) ? _zr(o) : _make(o, ~UINT64_C(0));
    /* (a value in flags, by csetm) */
    t = _gpr(o);
    if (_in_flags(o, v))
        _op(o, A64M_CSETM, 1, 1, OPS(t, o->map[v]))->cc = _cc(o, v);
    else
        _op(o, A64M_NEG, 1, 1, OPS(t, _get(o, v)));
    return t;
}

/* A vector register with the scalar v of p in every lane. */
static uint32_t
_broadcast(a64_isel_struct * o, slp_val v)
{
    uint32_t d = _vec(o);
    uint64_t w;

    if (o->p->vals[v].type == SLP_CARRY)
    {
        _op(o, A64M_VDUPX, 1, 1, OPS(d, _mask_word(o, v)));
        return d;
    }

    if (_const(o, v, &w) && w == 0)
        _op(o, A64M_FZERO, 1, 0, OPS(d));
    else if (!_isf(o, v))
        _op(o, A64M_VDUPX, 1, 1, OPS(d, _get(o, v)));
    else if (_const(o, v, &w) && _imm8(o, w) >= 0)
        _op(o, A64M_VFMOVI, 1, 0, OPS(d))->imm = _imm8(o, w);
    else
        _op(o, A64M_VDUP, 1, 1, OPS(d, _get(o, v)));
    return d;
}

/* The vector a, of lanes of 32 bits if four, with those moved as the PERM ix does,
 * a rotation or an exchange of neighbours. */
static uint32_t
_perm(a64_isel_struct * o, uint32_t a, const uint8_t * ix, int w)
{
    uint32_t d = _vec(o);
    int k, kind = _slp_perm_kind(&k, ix, w);

    FLINT_ASSERT(kind == SLP_PERM_ROTATE || (kind == SLP_PERM_EXCHANGE && w == 4 && k == 1));
    if (kind == SLP_PERM_EXCHANGE)
        _op(o, A64M_VREV64, 1, 1, OPS(d, a));
    else
        _op(o, A64M_VEXT, 1, 2, OPS(d, a, a))->imm = 16 / w * k;
    return d;
}

/* An instruction ins of p (operands s) that makes a mask, or is an EXTRACT
 * from one or an ANY of one, or a SEL by one. */
static int
_mask(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d, t, a, b;
    unsigned mop;
    int inv = 0;

    switch (op)
    {
        case SLP_OP_EXTRACT:
            t = _gpr(o);
            _op(o, A64M_VGETX, 1, 1, OPS(t, o->map[s[0]]))->imm = s[1];
            d = _gpr(o);
            if (o->inv[s[0]])
            {
                a = _gpr(o);
                _op(o, A64M_MVN, 1, 1, OPS(a, t));
                t = a;
            }
            _op(o, A64M_ANDI, 1, 1, OPS(d, t))->imm = 1;
            break;

        case SLP_OP_ANY:
        {
            /* the halves of the mask, or that both of one that is negated
               are not all ones */
            int neg = o->inv[s[0]];
            slp_mins_ptr x;

            a = _gpr(o);
            b = _gpr(o);
            x = _op(o, A64M_VGETX, 1, 1, OPS(a, o->map[s[0]]));
            x->imm = 0;
            x->single = 0;
            x = _op(o, A64M_VGETX, 1, 1, OPS(b, o->map[s[0]]));
            x->imm = 1;
            x->single = 0;
            t = _gpr(o);
            _op(o, neg ? A64M_AND : A64M_ORR, 1, 2, OPS(t, a, b));
            if (neg)
            {
                a = _gpr(o);
                _op(o, A64M_MVN, 1, 1, OPS(a, t));
                t = a;
            }
            d = _flags(o, A64_NE);
            _op(o, A64M_CMPI, 1, 1, OPS(d, t))->imm = 0;
            break;
        }

        case SLP_OP_MOVE:
        case SLP_OP_NOT:
            d = o->map[s[0]];
            inv = o->inv[s[0]] ^ (op == SLP_OP_NOT);
            break;

        case SLP_OP_BROADCAST:
            d = _broadcast(o, s[0]);
            break;

        case SLP_OP_PERM:
            d = _perm(o, o->map[s[0]], o->p->perm + s[1], o->p->vals[r].lanes);
            inv = o->inv[s[0]];
            break;

        case SLP_OP_INSERT:
            a = _mask_word(o, s[1]);
            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, _get(o, s[0])));
            d = _vec(o);
            _op(o, A64M_VINSX, 1, 2, OPS(d, t, a))->imm = s[2];
            break;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_XOR:
            /* (masks are equal where they do not differ, and the negation
               of an operand is that of the result) */
            if (o->p->vals[s[0]].type == SLP_CARRY)
            {
                inv = o->inv[s[0]] ^ o->inv[s[1]] ^ (op == SLP_OP_EQ);
                d = _vec(o);
                _op(o, A64M_VEOR, 1, 2, OPS(d, o->map[s[0]], o->map[s[1]]));
                break;
            }
            /* (NE holds for unordered values, where EQ does not) */
            inv = (op == SLP_OP_NE);
            d = _vec(o);
            _op(o, o->fl ? A64M_VFCMEQ : A64M_VCMEQ, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            break;

        case SLP_OP_LT:
        case SLP_OP_LE:
            d = _vec(o);
            mop = (op == SLP_OP_LT) ? (o->fl ? A64M_VFCMGT : A64M_VCMHI) : (o->fl ? A64M_VFCMGE : A64M_VCMHS);
            _op(o, mop, 1, 2, OPS(d, _get(o, s[1]), _get(o, s[0])));
            break;

        case SLP_OP_AND:
        case SLP_OP_OR:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            d = _vec(o);
            _op(o, (op == SLP_OP_AND) ? A64M_VAND : A64M_VORR, 1, 2, OPS(d, a, b));
            break;

        case SLP_OP_SEL:
            /* (bsl is into a copy of the mask) */
            a = _get(o, s[o->inv[s[0]] ? 2 : 1]);
            if (_slp_zero_lanes(o->p, s[o->inv[s[0]] ? 1 : 2]))
            {
                d = _vec(o);
                _op(o, A64M_VAND, 1, 2, OPS(d, o->map[s[0]], a));
                break;
            }
            b = _get(o, s[o->inv[s[0]] ? 1 : 2]);
            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, o->map[s[0]]));
            d = _vec(o);
            _op(o, A64M_VBSL, 1, 3, OPS(d, t, a, b));
            break;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    o->inv[r] = inv;
    return SLP_SUCCESS;
}

/* A register with the count in g, k >= 0 (or with -k if neg), in every lane,
 * for ushl. */
static uint32_t
_vcount(a64_isel_struct * o, uint32_t g, int neg)
{
    uint32_t d = _vec(o), t = g;

    if (neg)
    {
        t = _gpr(o);
        _op(o, A64M_NEG, 1, 1, OPS(t, g));
    }
    _op(o, A64M_VDUPX, 1, 1, OPS(d, t));
    return d;
}

/* a, limbs of L = 32 or 64 bits, shifted by the scalar count n of p, or rotated.
 *
 * A rotation by a constant j to the left is shl by j and sri by L - j, which
 * puts the top j bits below, or for L / 2 one rev32 or rev64.  By another count k,
 * it is the or of ushl by j = k mod L and by j - L (which for j = 0 gives 0). */
static uint32_t
_vshift(a64_isel_struct * o, slp_op_t op, uint32_t a, slp_val n)
{
    int rot = (op == SLP_OP_ROTL || op == SLP_OP_ROTR), right = (op == SLP_OP_DIV_2EXP), L = o->limb;
    uint32_t d, e, k, t, f;
    uint64_t w;

    if (_const(o, n, &w))
    {
        if (rot)
            w = ((op == SLP_OP_ROTL) ? w : -w) % (unsigned) L;
        if (w == 0)
            return a;
        d = _vec(o);
        if (w >= (unsigned) L)
            _op(o, A64M_FZERO, 1, 0, OPS(d));
        else if (rot && w == (unsigned) L / 2)
            _op(o, (L == 32) ? A64M_VREV32 : A64M_VREV64, 1, 1, OPS(d, a));
        else
            _op(o, right ? A64M_VUSHR : A64M_VSHL, 1, 1, OPS(d, a))->imm = (int64_t) w;
        if (!rot || w == (unsigned) L / 2)
            return d;
        e = _vec(o);
        _op(o, A64M_VSRI, 1, 2, OPS(e, d, a))->imm = (int64_t) (L - w);
        return e;
    }

    k = _get(o, n);
    d = _vec(o);
    if (!rot)
    {
        /* (ushl reads 8 bits of the count, and by L or more gives 0) */
        t = _make(o, L);
        f = _flags(o, SLP_NOCC);
        _op(o, A64M_CMPI, 1, 1, OPS(f, k))->imm = L;
        e = _gpr(o);
        _op(o, A64M_CSEL, 1, 3, OPS(e, k, t, f))->cc = A64_LO;
        _op(o, A64M_VUSHL, 1, 2, OPS(d, a, _vcount(o, e, right)));
        return d;
    }

    if (op == SLP_OP_ROTR)
    {
        t = _gpr(o);
        _op(o, A64M_NEG, 1, 1, OPS(t, k));
        k = t;
    }
    t = _gpr(o);
    _op(o, A64M_ANDI, 1, 1, OPS(t, k))->imm = L - 1;
    e = _gpr(o);
    _op(o, A64M_SUBI, 1, 1, OPS(e, t))->imm = L;
    k = _vec(o);
    _op(o, A64M_VUSHL, 1, 2, OPS(k, a, _vcount(o, t, 0)));
    t = _vec(o);
    _op(o, A64M_VUSHL, 1, 2, OPS(t, a, _vcount(o, e, 0)));
    _op(o, A64M_VORR, 1, 2, OPS(d, k, t));
    return d;
}

/* An ADC or SBB ins of p (operands s) on vectors of limbs.  A carry
 * is a mask, all ones being -1.  The carry out of d = a + b is d < b, and the
 * borrow of a - b is a < b, where b may have the carry in added to it if that
 * does not wrap, or is the carry alone; else there is another for the carry
 * in. */
static void
_carries(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    int add = (ins->op == SLP_OP_ADC), kind;
    unsigned mop = add ? A64M_VADD : A64M_VSUB, back = add ? A64M_VSUB : A64M_VADD;
    uint32_t a, b, c = SLP_NOREG, d, t, e, f;
    slp_val x, y;

    kind = _slp_carry_kind(&x, &y, o->p, ins);
    a = _get(o, x);
    if (kind != SLP_CARRY_NONE)
        c = _get(o, s[2]);
    d = _vec(o);
    e = _vec(o);
    if (kind == SLP_CARRY_ZERO)
    {
        _op(o, back, 1, 2, OPS(d, a, c));
        _op(o, A64M_VCMHI, 1, 2, OPS(e, add ? a : d, add ? d : a));
    }
    else if (kind != SLP_CARRY_ANY)
    {
        b = _get(o, y);
        if (kind == SLP_CARRY_NEAR)
        {
            t = _vec(o);
            _op(o, A64M_VSUB, 1, 2, OPS(t, b, c));
            b = t;
        }
        _op(o, mop, 1, 2, OPS(d, a, b));
        _op(o, A64M_VCMHI, 1, 2, OPS(e, b, add ? d : a));
    }
    else
    {
        b = _get(o, y);
        t = _vec(o);
        _op(o, mop, 1, 2, OPS(t, a, b));
        _op(o, back, 1, 2, OPS(d, t, c));
        c = _vec(o);
        _op(o, A64M_VCMHI, 1, 2, OPS(c, b, add ? t : a));
        f = _vec(o);
        _op(o, A64M_VCMHI, 1, 2, OPS(f, add ? t : d, add ? d : t));
        _op(o, A64M_VORR, 1, 2, OPS(e, c, f));
    }

    o->map[ins->out0] = d;
    o->map[ins->out0 + 1] = e;
}

/* Whether x and y are both loaded from elements of 16 bits or less, so that their
 * product is one of halves.  (What made words of them goes away if nothing else
 * reads it.) */
static int
_halves(const a64_isel_struct * o, slp_val x, slp_val y)
{
    return o->half[x] != SLP_NONE && o->half[y] != SLP_NONE;
}

/* As _vector, for limbs of 32 or 64 bits; scalars are in general registers,
 * zero-extended.  (Of 64 bits there are no products.) */
static int
_vlimb(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d, e, t, a, b;
    unsigned mop;

    if (o->limb != 32 && (o->limb != 64 || op == SLP_OP_MUL || op == SLP_OP_MULLO || op == SLP_OP_SQR
                || op == SLP_OP_FMA || op == SLP_OP_MULHI || op == SLP_OP_MULFULL))
        return SLP_ERR_UNSUPPORTED;

    switch (op)
    {
        case SLP_OP_BROADCAST:
            d = _broadcast(o, s[0]);
            break;

        case SLP_OP_MOVE:
            d = _get(o, s[0]);
            break;

        case SLP_OP_PERM:
            d = _perm(o, _get(o, s[0]), o->p->perm + s[1], o->p->vals[r].lanes);
            break;

        case SLP_OP_EXTRACT:
            d = _gpr(o);
            _op(o, A64M_VGETX, 1, 1, OPS(d, _get(o, s[0])))->imm = s[1];
            break;

        case SLP_OP_INSERT:
            a = _get(o, s[1]);
            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, _get(o, s[0])));
            d = _vec(o);
            _op(o, A64M_VINSX, 1, 2, OPS(d, t, a))->imm = s[2];
            break;

        case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP: case SLP_OP_ROTL: case SLP_OP_ROTR:
            d = _vshift(o, op, _get(o, s[0]), s[1]);
            break;

        case SLP_OP_ADD: mop = A64M_VADD; goto rrr;
        case SLP_OP_SUB: mop = A64M_VSUB; goto rrr;
        case SLP_OP_MUL:
        case SLP_OP_MULLO:
            if (_halves(o, s[0], s[1]))
            {
                d = _vec(o);
                _op(o, A64M_VUMULLH, 1, 2, OPS(d, o->half[s[0]], o->half[s[1]]));
                break;
            }
            mop = A64M_VMUL;
            goto rrr;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            mop = (op == SLP_OP_MIN) ? A64M_VUMIN : A64M_VUMAX;
            if (o->limb == 32)
                goto rrr;
            /* (a where b > a, or a > b, else b, into the mask) */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            t = _vec(o);
            _op(o, A64M_VCMHI, 1, 2, (op == SLP_OP_MIN) ? OPS(t, b, a) : OPS(t, a, b));
            d = _vec(o);
            _op(o, A64M_VBSL, 1, 3, OPS(d, t, a, b));
            break;
        case SLP_OP_AND: mop = A64M_VAND; goto rrr;
        case SLP_OP_OR: mop = A64M_VORR; goto rrr;
        case SLP_OP_XOR: mop = A64M_VEOR; goto rrr;
        rrr:
            d = _vec(o);
            _op(o, mop, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            break;

        case SLP_OP_SQR:
            mop = _halves(o, s[0], s[0]) ? A64M_VUMULLH : A64M_VMUL;
            a = (mop == A64M_VUMULLH) ? o->half[s[0]] : _get(o, s[0]);
            d = _vec(o);
            _op(o, mop, 1, 2, OPS(d, a, a));
            break;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
            _carries(o, ins, s);
            return SLP_SUCCESS;

        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
            /* the products of 64 bits, and their halves put together */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            t = _vec(o);
            _op(o, A64M_VUMULL, 1, 2, OPS(t, a, b));
            e = _vec(o);
            _op(o, A64M_VUMULL2, 1, 2, OPS(e, a, b));
            d = _vec(o);
            _op(o, A64M_VUZP2, 1, 2, OPS(d, t, e));
            if (op == SLP_OP_MULFULL)
            {
                o->map[r + 1] = d;
                d = _vec(o);
                _op(o, A64M_VUZP1, 1, 2, OPS(d, t, e));
            }
            break;

        case SLP_OP_NEG:
        case SLP_OP_NOT:
            d = _vec(o);
            _op(o, (op == SLP_OP_NEG) ? A64M_VNEG : A64M_VNOT, 1, 1, OPS(d, _get(o, s[0])));
            break;

        case SLP_OP_FMA:
            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, _get(o, s[2])));
            d = _vec(o);
            if (_halves(o, s[0], s[1]))
                _op(o, A64M_VUMLALH, 1, 3, OPS(d, t, o->half[s[0]], o->half[s[1]]));
            else
                _op(o, A64M_VMLA, 1, 3, OPS(d, t, _get(o, s[0]), _get(o, s[1])));
            break;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    return SLP_SUCCESS;
}

/* An instruction ins of p (operands s) that makes a vector, or is an EXTRACT
 * from one, on vectors of the lanes of a register. */
static int
_vector(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d, t, a;
    unsigned mop;

    if (op == SLP_OP_SEL || o->p->vals[r].type != SLP_MAIN)
        return _mask(o, ins, s);
    if (!o->fl)
        return _vlimb(o, ins, s);

    if (op == SLP_OP_EXTRACT)
    {
        d = _fpr(o);
        /* (lane 0 is what is read of the register as a scalar) */
        if (s[1] == 0)
            _op(o, A64M_FMOV, 1, 1, OPS(d, _get(o, s[0])));
        else
            _op(o, A64M_VGET, 1, 1, OPS(d, _get(o, s[0])))->imm = s[1];
        o->map[r] = d;
        return SLP_SUCCESS;
    }
    if (op == SLP_OP_BROADCAST)
    {
        o->map[r] = _broadcast(o, s[0]);
        return SLP_SUCCESS;
    }
    if (op == SLP_OP_MOVE)
    {
        o->map[r] = _get(o, s[0]);
        return SLP_SUCCESS;
    }
    if (op == SLP_OP_PERM)
    {
        o->map[r] = _perm(o, _get(o, s[0]), o->p->perm + s[1], o->p->vals[r].lanes);
        return SLP_SUCCESS;
    }

    d = _vec(o);
    switch (op)
    {
        case SLP_OP_ADD: mop = A64M_VFADD; goto rrr;
        case SLP_OP_SUB: mop = A64M_VFSUB; goto rrr;
        case SLP_OP_MUL: mop = A64M_VFMUL; goto rrr;
        case SLP_OP_DIV: mop = A64M_VFDIV; goto rrr;
        case SLP_OP_MIN: mop = A64M_VFMIN; goto rrr;
        case SLP_OP_MAX: mop = A64M_VFMAX; goto rrr;
        rrr:
            _op(o, mop, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            break;

        case SLP_OP_SQR:
            a = _get(o, s[0]);
            _op(o, A64M_VFMUL, 1, 2, OPS(d, a, a));
            break;

        case SLP_OP_INV:
            t = _vec(o);
            _op(o, A64M_VFMOVI, 1, 0, OPS(t))->imm = _imm8(o, _pow2(o, 0));
            _op(o, A64M_VFDIV, 1, 2, OPS(d, t, _get(o, s[0])));
            break;

        case SLP_OP_NEG: mop = A64M_VFNEG; goto rr;
        case SLP_OP_ABS: mop = A64M_VFABS; goto rr;
        case SLP_OP_SQRT: mop = A64M_VFSQRT; goto rr;
        case SLP_OP_ROUND: mop = A64M_VFRINTN; goto rr;
        case SLP_OP_FLOOR: mop = A64M_VFRINTM; goto rr;
        case SLP_OP_CEIL: mop = A64M_VFRINTP; goto rr;
        case SLP_OP_FROM_WORD: mop = A64M_VUCVTF; goto rr;
        case SLP_OP_TO_WORD: mop = A64M_VFCVTZU; goto rr;
        rr:
            _op(o, mop, 1, 1, OPS(d, _get(o, s[0])));
            break;

        case SLP_OP_FMA:
        {
            /* (fmla d, n, m is d + n m, into a copy of the addend; NEGs of
               the factors make it fmls, one of the addend is made) */
            int np = 0;
            slp_val x = _unneg(o, s[0], &np), y = _unneg(o, s[1], &np);

            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, _get(o, s[2])));
            _op(o, np ? A64M_VFMLS : A64M_VFMLA, 1, 3, OPS(d, t, _get(o, x), _get(o, y)));
            break;
        }

        case SLP_OP_INSERT:
            a = _get(o, s[1]);
            t = _vec(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(t, _get(o, s[0])));
            _op(o, A64M_VINS, 1, 2, OPS(d, t, a))->imm = s[2];
            break;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    return SLP_SUCCESS;
}

/* An arithmetic instruction ins of p (operands s) on floats. */
static int
_float(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d = _fpr(o), a, b, f;
    unsigned mop;

    switch (op)
    {
        case SLP_OP_ADD: mop = A64M_FADD; goto rrr;
        case SLP_OP_SUB: mop = A64M_FSUB; goto rrr;
        case SLP_OP_MUL: mop = A64M_FMUL; goto rrr;
        case SLP_OP_DIV: mop = A64M_FDIV; goto rrr;
        case SLP_OP_MIN: mop = A64M_FMIN; goto rrr;
        case SLP_OP_MAX: mop = A64M_FMAX; goto rrr;
        rrr:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            _op(o, mop, 1, 2, OPS(d, a, b));
            break;

        case SLP_OP_SQR:
            a = _get(o, s[0]);
            _op(o, A64M_FMUL, 1, 2, OPS(d, a, a));
            break;

        case SLP_OP_INV:
            a = _get(o, s[0]);
            _op(o, A64M_FDIV, 1, 2, OPS(d, _makef(o, _pow2(o, 0)), a));
            break;

        case SLP_OP_NEG: mop = A64M_FNEG; goto rr;
        case SLP_OP_ABS: mop = A64M_FABS; goto rr;
        case SLP_OP_SQRT: mop = A64M_FSQRT; goto rr;
        case SLP_OP_ROUND: mop = A64M_FRINTN; goto rr;
        case SLP_OP_FLOOR: mop = A64M_FRINTM; goto rr;
        case SLP_OP_CEIL: mop = A64M_FRINTP; goto rr;
        case SLP_OP_FROM_WORD: mop = A64M_UCVTF; goto rr;
        case SLP_OP_TO_WORD: mop = A64M_FCVTZU; goto rr;
        rr:
            _op(o, mop, 1, 1, OPS(d, _get(o, s[0])));
            break;

        case SLP_OP_FMA:
        {
            /* (fmadd d, n, m, a is a + n m); with NEGs of the factors or
               of the addend, fmsub, fnmadd or fnmsub, which negate them as
               exactly */
            int np = 0, na = 0;
            slp_val x = _unneg(o, s[0], &np), y = _unneg(o, s[1], &np), z = _unneg(o, s[2], &na);

            a = _get(o, x);
            b = _get(o, y);
            mop = na ? (np ? A64M_FNMADD : A64M_FNMSUB) : (np ? A64M_FMSUB : A64M_FMADD);
            _op(o, mop, 1, 3, OPS(d, a, b, _get(o, z)));
            break;
        }

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            d = _scale(o, _get(o, s[0]), s[1], op == SLP_OP_DIV_2EXP);
            break;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            /* fcmp leaves NZCV 0011 for unordered, where only NE holds;
               less is N, equal Z, greater C */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            f = _flags(o, (op == SLP_OP_EQ) ? A64_EQ : (op == SLP_OP_NE) ? A64_NE
                          : (op == SLP_OP_LT) ? A64_MI : A64_LS);
            _op(o, A64M_FCMP, 1, 2, OPS(f, a, b));
            _set(o, r, f);
            return SLP_SUCCESS;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    return SLP_SUCCESS;
}

static int _reaches(unsigned op, int sz, int64_t c);

/* The register with the address of element i + *off, of sz bytes, of array
 * arr, less *byte, which is set, for a load or store of nr bytes, more than
 * sz (whose indexed forms do not count in elements).  It is the pointer of a loop,
 * or the base of the array, or made for all accesses at i in a straight
 * run. */
static uint32_t
_address(a64_isel_struct * o, slong arr, slp_val i, int32_t off, int sz, int nr, int64_t * byte)
{
    const slp_ptr_struct * e = _slp_isel_ptr_of(o->pt, o->nr_pt, arr, i);
    uint32_t b = o->base[arr], t;
    slong k;
    uint64_t c;

    *byte = sz * (int64_t) off;
    if (e != NULL)
        b = e->reg;
    else if (_const(o, i, &c))
        *byte = (int64_t) ((c + (uint64_t) (int64_t) off) * (uint64_t) sz);
    else
    {
        for (k = 0; k < FLINT_MIN(o->nr_addr, 8); k++)
            if (o->addr[k].arr == arr && o->addr[k].i == i)
                break;
        if (k == FLINT_MIN(o->nr_addr, 8))
        {
            t = _gpr(o);
            _op(o, A64M_ADD, 1, 2, OPS(t, b, _get(o, i)))->imm = _slp_elem_shift(o->p, arr);
            k = o->nr_addr++ % 8;
            o->addr[k].arr = arr;
            o->addr[k].i = i;
            o->addr[k].reg = t;
        }
        b = o->addr[k].reg;
    }

    if (!_reaches(A64M_LDR, nr, *byte))
    {
        b = _add_const(o, b, *byte);
        *byte = 0;
    }
    return b;
}

/* The four elements of sz = 1 or 2 bytes in d as words, and in *half, as halves. */
static uint32_t
_to_words(a64_isel_struct * o, uint32_t * half, uint32_t d, int sz)
{
    uint32_t t;

    if (sz == 1)
    {
        t = _vec(o);
        _op(o, A64M_VUXTLB, 1, 1, OPS(t, d));
        d = t;
    }
    *half = d;
    t = _vec(o);
    _op(o, A64M_VUXTLH, 1, 1, OPS(t, d));
    return t;
}

/* The other way, for words that fit. */
static uint32_t
_from_words(a64_isel_struct * o, uint32_t a, int sz)
{
    uint32_t t = _fpr(o);

    _op(o, A64M_VXTNW, 1, 1, OPS(t, a));
    if (sz == 1)
    {
        a = t;
        t = _fpr(o);
        _op(o, A64M_VXTNH, 1, 1, OPS(t, a));
    }
    return t;
}

/* Instructions **************************************************************/

/* Calls (see "Calls" in jit.h) *********************************************/

/* The arguments of the function o->p, and where it returns to: x30 is free for other values once
 * that is copied, but no argument may be there, as the BL writes it. */
static void
_func_args(a64_isel_struct * o)
{
    slp_srcptr p = o->p;
    uint32_t v = _gpr(o);
    slong k;

    o->m->vreg[v].reg = A64_LR;
    _op(o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = A64_LR;
    for (k = 0; k < p->nr_args; k++)
    {
        uint32_t w = _gpr(o);

        _op(o, SLP_MIR_ARG, 1, 0, OPS(w))->imm = 64 + k;
        o->map[p->args[k].idx] = w;
    }
    o->lr = _gpr(o);
    o->m->vreg[o->lr].pref = A64_LR;
    _op(o, SLP_MIR_COPY, 1, 1, OPS(o->lr, v));
}

/* The RETURN ins of a function (operands s). */
static void
_func_return(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_iface_struct * I = o->m->self;
    uint32_t use[64];
    slong k, j, n = 1;

    FLINT_ASSERT(o->depth == 0 && I->nr_out <= ins->nr_in);
    use[0] = o->lr;
    for (k = 0; k < I->nr_out; k++)
    {
        uint32_t v;

        if (I->out[k] == SLP_NONE)
            continue;
        v = _get(o, s[k]);
        if (I->out[k] >= 64)
        {
            _op(o, SLP_MIR_IN_STORE, 0, 1, &v)->imm = I->out[k] - 64;
            continue;
        }
        if (o->m->vreg[v].flags & SLP_VREG_ZERO)
        {
            v = _gpr(o);
            _op(o, A64M_MOVZ, 1, 0, &v)->imm = 0;
        }
        for (j = 1; j < n && use[j] != v; j++)
            ;
        if (j == n)
            use[n++] = v;
        I->out[k] = (uint32_t) j;
    }
    _op(o, SLP_MIR_RET, 0, n, use);
}

/* The CALL ins (operands s). */
static void
_call(a64_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    uint32_t f = s[ins->nr_in], ops[2 * 64], pin[64], v;
    const slp_iface_struct * I = o->m->iface + f;
    uint64_t left = I->clobber | (UINT64_C(1) << A64_LR);
    slong k, n = 0, nd = 0;

    /* the arguments (those in registers got first, so that nothing is
       between the copy and the call) */
    for (k = 0; k < ins->nr_in; k++)
        if (I->in[k] != SLP_NONE && I->in[k] >= 64)
        {
            v = _get(o, s[k]);
            _op(o, SLP_MIR_OUT_STORE, 0, 1, &v)->imm = I->in[k] - 64;
        }
    for (k = 0; k < ins->nr_in; k++)
        if (I->in[k] < 64)
        {
            ops[64 + n] = v = _get(o, s[k]);
            if (o->m->vreg[v].pref == SLP_NOREG && o->m->vreg[v].reg == SLP_NOREG)
                o->m->vreg[v].pref = (uint8_t) I->in[k];
            ops[n] = _gpr(o);
            o->m->vreg[ops[n++]].reg = (uint8_t) I->in[k];
        }
    if (n > 0)
    {
        memmove(ops + n, ops + 64, n * sizeof(uint32_t));
        _op(o, SLP_MIR_COPY, n, n, ops);
    }

    /* the call, defining the registers with results and the others written */
    for (k = 0; k < 64; k++)
        pin[k] = SLP_NONE;
    memmove(ops + 64, ops, n * sizeof(uint32_t));
    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] < 64)
            left |= UINT64_C(1) << I->out[k];
    for (k = 0; k < 64; k++)
        if ((left >> k) & 1)
        {
            pin[k] = (k >= SLP_FPR0) ? _fpr(o) : _gpr(o);
            o->m->vreg[pin[k]].reg = (uint8_t) k;
            ops[nd++] = pin[k];
        }
    memmove(ops + nd, ops + 64, n * sizeof(uint32_t));
    _op(o, SLP_MIR_CALL, nd, n, ops)->aux = f;
    o->m->nr_out = FLINT_MAX(o->m->nr_out, I->nr_word);

    /* the results */
    for (k = n = 0; k < I->nr_out; k++)
        if (I->out[k] < 64)
        {
            ops[n] = _gpr(o);
            ops[64 + n] = pin[I->out[k]];
            _set(o, ins->out0 + k, ops[n++]);
            if (n == 64)
            {
                _op(o, SLP_MIR_COPY, n, n, ops);
                n = 0;
            }
        }
    if (n > 0)
    {
        memmove(ops + n, ops + 64, n * sizeof(uint32_t));
        _op(o, SLP_MIR_COPY, n, n, ops);
    }
    for (k = 0; k < I->nr_out; k++)
        if (I->out[k] != SLP_NONE && I->out[k] >= 64)
        {
            v = _gpr(o);
            _op(o, SLP_MIR_OUT_LOAD, 1, 0, &v)->imm = I->out[k] - 64;
            _set(o, ins->out0 + k, v);
        }
}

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
    slp_mins_ptr x;

    /* (parallel copies hold at most 255 registers) */
    if (op <= SLP_OP_FI && ins->nr_in >= 255)
        return SLP_ERR_UNSUPPORTED;

    /* (an address that the pointers of the loop make) */
    if (o->scan.skip[o->ix])
        return SLP_SUCCESS;

    /* (the pointers left by a loop are for the loop right after it) */
    if (op <= SLP_OP_FI && op != SLP_OP_LOOP_BEGIN && op != SLP_OP_LOOP_END)
        o->nr_ends = 0;

    if (op > SLP_OP_FI && op != SLP_OP_LOAD && op != SLP_OP_STORE
            && ((r != SLP_NONE && p->vals[r].lanes > 1) || op == SLP_OP_EXTRACT || op == SLP_OP_ANY))
        return _vector(o, ins, s);

    if (type == SLP_MAIN && o->limb != 0 && o->limb < 64)
        switch (op)
        {
            case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_NEG: case SLP_OP_NOT: case SLP_OP_CLZ:
            case SLP_OP_MUL: case SLP_OP_MULLO: case SLP_OP_SQR: case SLP_OP_FMA:
            case SLP_OP_MULHI: case SLP_OP_MULFULL: case SLP_OP_MUL_2EXP:
            case SLP_OP_ROTL: case SLP_OP_ROTR:
                return _narrow(o, ins, s);
            case SLP_OP_ADC: case SLP_OP_SBB:
                if (o->limb != 32)
                    return _narrow(o, ins, s);
                break;
            default:
                break;
        }

    switch (op)
    {
        case SLP_OP_LOOP_BEGIN:
        {
            slong k, nr = ins->nr_in - 1;
            int32_t min = (int32_t) s[ins->nr_in];
            uint32_t * c, index = SLP_NONE, t;
            a64_block_struct * B = o->block + o->depth++;

            c = _carried(o, B, r, nr);
            B->n = s[0];
            B->exit = SLP_NONE;
            B->cnt = SLP_NONE;
            B->ptrs = _pointers(o, o->ix);
            o->nr_ends = 0;
            if (B->ptrs)
            {
                /* the pointers are made, and the counter counts down */
                B->cnt = _gpr(o);
                _copy(o, c, s + 1, nr, B->cnt, _get(o, s[0]));
                t = B->cnt;
            }
            else
            {
                index = _gpr(o);
                _op(o, A64M_MOVZ, 1, 0, OPS(index))->imm = 0;
                _copy(o, c, s + 1, nr, SLP_NONE, SLP_NONE);
                t = SLP_NONE;
            }

            /* a loop that may run no times is tested before it (which
               leaves the flags alone) */
            if (min < 1 && !(_const(o, s[0], &w) && w != 0))
            {
                B->exit = _slp_mir_label(o->m);
                _op(o, A64M_CBZ, 0, 1, OPS((t != SLP_NONE) ? t : _get(o, s[0])))->aux = B->exit;
            }

            B->head = _slp_mir_label(o->m);
            _label(o, B->head);
            B->top = o->m->nr_ins;

            o->map[r] = index;
            for (k = 0; k < nr; k++)
                _set(o, r + 1 + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_LOOP_END:
        {
            slong k, nr = ins->nr_in;
            slp_val index = s[nr];
            a64_block_struct * B = o->block + --o->depth;
            const uint32_t * c = o->map + index + 1;

            if (B->ptrs)
            {
                uint32_t * out = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
                uint32_t cin = SLP_NONE;

                /* the body is straight: its carry chains are scheduled,
                   its loads and stores paired, and its pointers stepped */
                for (k = 0; k < nr; k++)
                {
                    out[k] = _const(o, s[k], &w) ? SLP_NONE : o->map[s[k]];
                    if (o->m->vreg[c[k]].cls == SLP_RC_FLAGS)
                        cin = c[k];
                }
                _slp_isel_schedule(o->m, B->top, &cin, cin != SLP_NONE, out, nr, o->a);
                _pair(o, B->top);
                _step(o, B->top);
                _coalesce(o, B->top, c, s, nr);
                _copy(o, c, s, nr, SLP_NONE, SLP_NONE);
                _op(o, A64M_SUBI, 1, 1, OPS(B->cnt, B->cnt))->imm = 1;
                _op(o, A64M_CBNZ, 0, 1, OPS(B->cnt))->aux = B->head;

                /* a pointer from the element 0 by one element is left at
                   element n (also when the loop runs no times) */
                o->nr_ends = 0;
                o->ends = _slp_arena_alloc(o->a, FLINT_MAX(o->nr_pt, 1) * sizeof(slp_ptr_struct));
                for (k = 0; k < o->nr_pt; k++)
                    if (o->pt[k].x == SLP_NONE
                            && o->pt[k].step == _slp_elem_size(o->p, o->pt[k].arr))
                    {
                        o->ends[o->nr_ends] = o->pt[k];
                        o->ends[o->nr_ends++].addr = B->n;
                    }
                o->nr_pt = 0;
            }
            else
            {
                uint32_t i, i0 = o->map[index], d1 = i0;

                _coalesce(o, B->top, c, s, nr);

                /* the index stepped in its register, unless a next value is it */
                for (k = 0; k < nr && o->map[s[k]] != i0; k++)
                    ;
                if (k == nr)
                {
                    _op(o, A64M_ADDI, 1, 1, OPS(i0, i0))->imm = 1;
                    i = i0;
                    d1 = SLP_NONE;
                }
                else
                    i = _add_const(o, i0, 1);

                if (B->flags)
                {
                    /* the index reaches n */
                    uint32_t t = _gpr(o);

                    /* (the copy first, so that the sub and cbnz fuse) */
                    _copy(o, c, s, nr, d1, i);
                    if (_const(o, B->n, &w) && w < 4096)
                        _op(o, A64M_SUBI, 1, 1, OPS(t, i))->imm = (int64_t) w;
                    else
                        _op(o, A64M_SUB, 1, 2, OPS(t, i, _get(o, B->n)));
                    _op(o, A64M_CBNZ, 0, 1, OPS(t))->aux = B->head;
                }
                else
                {
                    _copy(o, c, s, nr, d1, i);
                    f = _flags(o, SLP_NOCC);
                    if (_const(o, B->n, &w) && w < 4096)
                        _op(o, A64M_CMPI, 1, 1, OPS(f, i))->imm = (int64_t) w;
                    else
                        _op(o, A64M_CMP, 1, 2, OPS(f, i, _get(o, B->n)));
                    x = _op(o, A64M_BCOND, 0, 1, OPS(f));
                    x->cc = A64_LT;
                    x->aux = B->head;
                }
            }
            if (B->exit != SLP_NONE)
                _label(o, B->exit);

            for (k = 0; k < nr; k++)
                _set(o, r + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_DO_BEGIN:
        {
            slong k, nr = ins->nr_in;
            uint32_t * c = _regs(o, s, nr);
            a64_block_struct * B = o->block + o->depth++;

            _copy(o, c, s, nr, SLP_NONE, SLP_NONE);
            B->head = _slp_mir_label(o->m);
            _label(o, B->head);

            for (k = 0; k < nr; k++)
                _set(o, r + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_DO_END:
        {
            slong k, nr = ins->nr_in - 1;
            const uint32_t * c = o->map + p->ins[s[ins->nr_in]].out0;
            a64_block_struct * B = o->block + --o->depth;
            a64_cond_t cc;

            if (_in_flags(o, s[0]))
            {
                /* the copy leaves the flags alone */
                f = _cond(o, s[0], &cc);
                _copy(o, c, s + 1, nr, SLP_NONE, SLP_NONE);
                x = _op(o, A64M_BCOND, 0, 1, OPS(f));
                x->cc = cc;
                x->aux = B->head;
            }
            else
            {
                uint32_t t = _gpr(o);

                _copy(o, c, s + 1, nr, t, _get(o, s[0]));
                _op(o, A64M_CBNZ, 0, 1, OPS(t))->aux = B->head;
            }

            for (k = 0; k < nr; k++)
                _set(o, r + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_IF:
        {
            a64_block_struct * B = o->block + o->depth++;

            B->head = _slp_mir_label(o->m);
            B->fi = _slp_mir_label(o->m);
            B->has_else = 0;
            if (_in_flags(o, s[0]))
            {
                x = _op(o, A64M_BCOND, 0, 1, OPS(o->map[s[0]]));
                x->cc = A64_INVERT(_cc(o, s[0]));
                x->aux = B->head;
            }
            else
                _op(o, A64M_CBZ, 0, 1, OPS(_get(o, s[0])))->aux = B->head;
            return SLP_SUCCESS;
        }

        case SLP_OP_ELSE:
        {
            a64_block_struct * B = o->block + o->depth - 1;

            B->res = _regs(o, s, ins->nr_in);
            B->has_else = 1;
            _copy(o, B->res, s, ins->nr_in, SLP_NONE, SLP_NONE);
            _op(o, A64M_B, 0, 0, NULL)->aux = B->fi;
            _label(o, B->head);
            return SLP_SUCCESS;
        }

        case SLP_OP_FI:
        {
            a64_block_struct * B = o->block + --o->depth;
            slong k;

            if (!B->has_else)
            {
                _label(o, B->head);
                return SLP_SUCCESS;
            }

            _copy(o, B->res, s, ins->nr_in, SLP_NONE, SLP_NONE);
            _label(o, B->fi);
            for (k = 0; k < ins->nr_in; k++)
                _set(o, r + k, B->res[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_CALL:
            _call(o, ins, s);
            return SLP_SUCCESS;

        case SLP_OP_RETURN:
        {
            if (p->func != SLP_NONE)
            {
                _func_return(o, ins, s);
                return SLP_SUCCESS;
            }

            /* in x0 and x1, or d0 and d1 if all are doubles (and doubles
               as their bits, if not) */
            uint32_t v[2];
            slong k, n = 0, nf = 0;

            for (k = 0; k < 2; k++)
                nf += (s[k] != SLP_NONE && _isf(o, s[k]));
            for (k = 0; k < 2; k++)
                if (s[k] != SLP_NONE)
                {
                    int to_f = (nf != 0 && nf == (s[1 - k] != SLP_NONE) + 1);

                    if (_isf(o, s[k]) && !to_f)
                    {
                        v[n] = _gpr(o);
                        _op(o, A64M_FMOVXD, 1, 1, OPS(v[n], _get(o, s[k])));
                    }
                    else
                        v[n] = _get(o, s[k]);
                    if (o->m->vreg[v[n]].pref == SLP_NOREG && o->m->vreg[v[n]].reg == SLP_NOREG)
                        o->m->vreg[v[n]].pref = (uint8_t) (n + (to_f ? SLP_FPR0 : 0));
                    n++;
                }
            _op(o, SLP_MIR_RET, 0, n, v);
            return SLP_SUCCESS;
        }

        /* (a fact for the passes before, with no code) */
        case SLP_OP_ASSUME:
            return SLP_SUCCESS;

        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        {
            int load = (op == SLP_OP_LOAD);
            slp_val i = s[load ? 0 : 1];
            uint32_t base = o->base[s[load ? 1 : 2]], k;
            int sz = _slp_elem_size(p, s[load ? 1 : 2]);
            int64_t byte = 0;
            const slp_ptr_struct * e = _slp_isel_ptr_of(o->pt, o->nr_pt, s[load ? 1 : 2], i);
            slp_mins_ptr x;

            if (p->vals[load ? r : s[0]].lanes > 1)
            {
                /* (four limbs of 32 bits from elements of 16 or 8, in a d or s
                   register, zero-extended after a load and cut before a store) */
                int narrow = (sz < 4);

                base = _address(o, s[load ? 1 : 2], i, (int32_t) s[load ? 2 : 3], sz, narrow ? 4 * sz : 16, &byte);
                if (load)
                {
                    d = narrow ? _fpr(o) : _vec(o);
                    x = _op(o, A64M_LDR, 1, 1, OPS(d, base));
                    if (p->arrs[s[1]].kind == SLP_ARR_INPUT)
                        o->m->vreg[d].flags |= SLP_VREG_REMAT;
                    o->map[r] = d;
                }
                else
                {
                    a = _get(o, s[0]);
                    if (narrow)
                        a = _from_words(o, a, sz);
                    x = _op(o, A64M_STR, 0, 2, OPS(a, base));
                }
                x->imm = byte;
                x->aux = 1 + s[load ? 1 : 2];
                x->width = narrow ? 0 : 128;
                x->single = (sz == 1);
                if (load && narrow)
                    o->map[r] = _to_words(o, o->half + r, d, sz);
                return SLP_SUCCESS;
            }

            if (e != NULL)
            {
                /* the element at a pointer of the loop */
                base = e->reg;
                byte = sz * (int64_t) (int32_t) s[load ? 2 : 3];
                k = SLP_NONE;
            }
            else
                k = _index(o, i, (int32_t) s[load ? 2 : 3], sz, &byte);

            if (load)
            {
                d = _new(o, r);
                if (k == SLP_NONE)
                {
                    x = _op(o, A64M_LDR, 1, 1, OPS(d, base));
                    x->imm = byte;
                    if (o->p->arrs[s[1]].kind == SLP_ARR_INPUT)
                        o->m->vreg[d].flags |= SLP_VREG_REMAT;
                }
                else
                    x = _op(o, A64M_LDRX, 1, 2, OPS(d, base, k));
                o->map[r] = d;
            }
            else
            {
                a = _get_word(o, s[0]);
                if (k == SLP_NONE)
                {
                    x = _op(o, A64M_STR, 0, 2, OPS(a, base));
                    x->imm = byte;
                }
                else
                    x = _op(o, A64M_STRX, 0, 3, OPS(a, base, k));
            }
            x->aux = 1 + s[load ? 1 : 2];
            x->single = (sz == 4 && o->fl);
            x->width = (sz < 8 && !o->fl) ? 8 * sz : 0;
            return SLP_SUCCESS;
        }

        /* of limbs: the same bits, reduced below 2^w (a limb of w < 64 bits
           is kept zero-extended) */
        case SLP_OP_SET_Z64:
            if (!o->fl)
            {
                d = _get(o, s[0]);
                if (o->limb < 64)
                {
                    uint32_t t = _gpr(o);

                    _op(o, A64M_ANDI, 1, 1, OPS(t, d))->imm = (int64_t) o->mask;
                    d = t;
                }
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            d = _fpr(o);
            _op(o, A64M_SCVTF, 1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_GET_Z64:
            if (!o->fl)
            {
                o->map[r] = _get(o, s[0]);
                return SLP_SUCCESS;
            }
            d = _gpr(o);
            _op(o, A64M_FCVTZS, 1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        /* (of floats of 32 bits: of w registers, zero-extending) */
        case SLP_OP_GET_BITS:
        case SLP_OP_SET_BITS:
            if (!o->fl)
                return SLP_ERR_UNSUPPORTED;
            d = (op == SLP_OP_GET_BITS) ? _gpr(o) : _fpr(o);
            _op(o, (op == SLP_OP_GET_BITS) ? A64M_FMOVXD : A64M_FMOVDX, 1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_CTZ:
            o->map[r] = _ctz(o, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_POPCNT:
            o->map[r] = _popcnt(o, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_MOVE:
            if (_in_flags(o, s[0]))
            {
                o->map[r] = o->map[s[0]];
                o->inv[r] = o->inv[s[0]];
            }
            else
                o->map[r] = _get(o, s[0]);
            return SLP_SUCCESS;

        case SLP_OP_SEL:
        {
            a64_cond_t cc;

            if (_isf(o, s[1]))
            {
                f = _cond(o, s[0], &cc);
                a = _get(o, s[1]);
                b = _get(o, s[2]);
                d = _fpr(o);
                _op(o, A64M_FCSEL, 1, 3, OPS(d, a, b, f))->cc = cc;
                o->map[r] = d;
                return SLP_SUCCESS;
            }

            /* (the csets and constants of a and b leave the flags alone) */
            f = _cond(o, s[0], &cc);
            a = _getz(o, s[1]);
            b = _getz(o, s[2]);
            d = _gpr(o);
            _op(o, A64M_CSEL, 1, 3, OPS(d, a, b, f))->cc = cc;
            o->map[r] = d;
            return SLP_SUCCESS;
        }

        case SLP_OP_ADD:
        case SLP_OP_SUB:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            if (_const(o, s[1], &w) && _addsub_imm((int64_t) w))
            {
                int64_t c = (op == SLP_OP_ADD) ? (int64_t) w : -(int64_t) w;

                o->map[r] = _add_const(o, _get(o, s[0]), c);
                return SLP_SUCCESS;
            }
            d = _gpr(o);
            _op(o, (op == SLP_OP_ADD) ? A64M_ADD : A64M_SUB, 1, 2, OPS(d, _getz(o, s[0]), _getz(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_NEG:
        case SLP_OP_NOT:
        case SLP_OP_CLZ:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            if (op == SLP_OP_NOT && carry && _in_flags(o, s[0]))
            {
                o->map[r] = o->map[s[0]];
                o->inv[r] = !o->inv[s[0]];
                return SLP_SUCCESS;
            }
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
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            d = _gpr(o);
            a = _getz(o, s[0]);
            b = (op == SLP_OP_SQR) ? a : _getz(o, s[1]);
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
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            d = _gpr(o);
            _op(o, A64M_MADD, 1, 3, OPS(d, _getz(o, s[0]), _getz(o, s[1]), _getz(o, s[2])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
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
                    1, 2, OPS(d, _getz(o, s[0]), _getz(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MIN:
        case SLP_OP_MAX:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            a = _getz(o, s[0]);
            b = _getz(o, s[1]);
            f = _flags(o, SLP_NOCC);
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
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            _set(o, r, _cmp(o, s[0], s[1], (op == SLP_OP_EQ) ? A64_EQ : (op == SLP_OP_NE) ? A64_NE
                : (op == SLP_OP_LT) ? (z64 ? A64_LT : A64_LO) : (z64 ? A64_LE : A64_LS)));
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
        {
            int sbb = (op == SLP_OP_SBB);
            uint32_t f2 = _flags(o, sbb ? A64_LO : A64_HS);

            a = _getz(o, s[0]);
            b = _getz(o, s[1]);
            d = _gpr(o);

            if (_const(o, s[2], &w) && w == 0)
            {
                /* no carry in: adds or subs */
                _w32(o, _op(o, sbb ? A64M_SUBS : A64M_ADDS, 2, 2, OPS(d, f2, a, b)), type);
            }
            else
            {
                if (_const(o, s[2], &w) && !sbb)
                {
                    /* a carry of 1: cmp a, #0 sets C */
                    f = _flags(o, A64_HS);
                    _op(o, A64M_CMPI, 1, 1, OPS(f, (a == o->zero) ? _get(o, s[0]) : a))->imm = 0;
                }
                else
                    f = _flags_as(o, s[2], sbb ? A64_LO : A64_HS);

                _w32(o, _op(o, sbb ? A64M_SBCS : A64M_ADCS, 2, 3, OPS(d, f2, a, b, f)), type);
            }

            o->map[r] = d;
            _set(o, r + 1, f2);
            return SLP_SUCCESS;
        }

        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            /* (by ror: extr of a with itself, or rorv by k or -k) */
            a = _get(o, s[0]);
            if (_const(o, s[1], &w))
            {
                unsigned j = (unsigned) (((op == SLP_OP_ROTR) ? w : -w) % 64);

                if (j == 0)
                    o->map[r] = a;
                else
                {
                    d = _gpr(o);
                    _op(o, A64M_EXTR, 1, 2, OPS(d, a, a))->imm = j;
                    o->map[r] = d;
                }
                return SLP_SUCCESS;
            }
            b = o->map[s[1]];
            if (op == SLP_OP_ROTL)
            {
                e = _gpr(o);
                _op(o, A64M_NEG, 1, 1, OPS(e, b));
                b = e;
            }
            d = _gpr(o);
            _op(o, A64M_RORV, 1, 2, OPS(d, a, b));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
        case SLP_OP_DIVREM_PREINV:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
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

        case SLP_OP_UDIVREM_2BY1:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            _udivrem_2by1(o, &d, &e, a, b, _get(o, s[2]), _get(o, s[3]));
            o->map[r] = d;
            o->map[r + 1] = e;
            return SLP_SUCCESS;

        case SLP_OP_INV:
        case SLP_OP_ABS:
        case SLP_OP_SQRT:
        case SLP_OP_ROUND:
        case SLP_OP_FLOOR:
        case SLP_OP_CEIL:
        case SLP_OP_FROM_WORD:
        case SLP_OP_TO_WORD:
            if (o->fl && type == SLP_MAIN)
                return _float(o, ins, s);
            if (op != SLP_OP_INV)
                return SLP_ERR_UNSUPPORTED;
            o->map[r] = _inv(o, _get(o, s[0]));
            return SLP_SUCCESS;

        default:
            return SLP_ERR_UNSUPPORTED;
    }
}

/* Pointer loops *************************************************************/

/* A copy of the pointer that the loop before left at the element x of
 * arr, or SLP_NONE. */
static uint32_t
_end_at(a64_isel_struct * o, slong arr, slp_val x)
{
    slong k;

    for (k = 0; k < o->nr_ends; k++)
        if (o->ends[k].arr == arr && o->ends[k].addr == x)
        {
            uint32_t r = _gpr(o);

            _op(o, SLP_MIR_COPY, 1, 1, OPS(r, o->ends[k].reg));
            return r;
        }
    return SLP_NONE;
}

/* Whether the loop at LOOP_BEGIN ix of p reaches its arrays through
 * pointers (as _slp_isel_pointers, at offsets of -32 to 4000, which loads
 * reach), which are then made, before it. */
static int
_pointers(a64_isel_struct * o, slong ix)
{
    slong k;
    uint64_t w;

    if (!_slp_isel_pointers(&o->pt, &o->nr_pt, &o->scan, o->p, ix, -32, 4000, o->a))
        return 0;

    for (k = 0; k < o->nr_pt; k++)
    {
        slp_ptr_struct * e = o->pt + k;
        uint32_t base = o->base[e->arr];
        slp_val xv = e->x;

        if (xv != SLP_NONE && (e->reg = _end_at(o, e->arr, xv)) != SLP_NONE)
            ;
        else if (xv != SLP_NONE && _const(o, xv, &w) && w != 0)
            e->reg = _add_const(o, base, _slp_elem_size(o->p, e->arr) * (int64_t) w);
        else if (xv != SLP_NONE && !_const(o, xv, &w))
        {
            e->reg = _gpr(o);
            _op(o, A64M_ADD, 1, 2, OPS(e->reg, base, _get(o, xv)))->imm
                = _slp_elem_shift(o->p, e->arr);
        }
        else
        {
            e->reg = _gpr(o);
            _op(o, SLP_MIR_COPY, 1, 1, OPS(e->reg, base));
        }
    }
    return 1;
}

/* Pairs loads (and stores) at neighbouring words of one base in the
 * instructions from top, a straight body, into ldp (and stp): the later
 * load moves up to the earlier, the earlier store down to the later, if
 * no access between them may touch the word it moves past (a load past a
 * store, or a store past a load or store). */
static void
_pair(a64_isel_struct * o, slong top)
{
    slp_mir_ptr m = o->m;
    slong n = m->nr_ins - top, i, j, k, l;
    slong * arr;
    char * gone;

    arr = _slp_arena_alloc(o->a, FLINT_MAX(n, 1) * sizeof(slong));
    gone = _slp_arena_alloc(o->a, FLINT_MAX(n, 1));
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        unsigned op = x->op;

        gone[i] = 0;
        arr[i] = -1;
        if (op == A64M_LDR || op == A64M_LDRX || op == A64M_STR || op == A64M_STRX)
            arr[i] = _slp_mins_arr(x);
    }

    for (i = 0; i < n; i++)
    {
        slp_mins_struct * x = m->ins + top + i;
        int load = (x->op == A64M_LDR), sz = _SLP_MINS_SIZE(x);
        uint32_t b;

        if (gone[i] || (x->op != A64M_LDR && x->op != A64M_STR))
            continue;
        b = m->opnd[x->opnd + 1];

        for (j = i + 1; j < n; j++)
        {
            slp_mins_struct * y = m->ins + top + j, x0;
            int64_t lo;
            int ok = 1;

            if (gone[j] || y->op != x->op || m->opnd[y->opnd + 1] != b || y->single != x->single
                    || y->width != x->width || sz < 4
                    || (y->imm != x->imm + sz && y->imm != x->imm - sz)
                    || m->vreg[m->opnd[x->opnd]].cls != m->vreg[m->opnd[y->opnd]].cls)
                continue;
            lo = FLINT_MIN(x->imm, y->imm);
            if (lo < -64 * sz || lo >= 64 * sz || lo % sz != 0)
                continue;

            /* what the moving access passes */
            for (k = i + 1; k < j && ok; k++)
            {
                const slp_mins_struct * z = m->ins + top + k;
                int zs = (z->op == A64M_STR || z->op == A64M_STRX || z->op == A64M_STP);
                int zl = (z->op == A64M_LDR || z->op == A64M_LDRX || z->op == A64M_LDP);

                /* (the body is straight, without branches or labels) */
                if (gone[k])
                    continue;
                if ((load ? zs : (zs || zl))
                        && _slp_isel_may_alias(m, arr[i], b, (load ? y : x)->imm, sz, z, arr[k]))
                    ok = 0;
                /* (nor may the base change) */
                for (l = 0; l < z->nr_def; l++)
                    if (m->opnd[z->opnd + l] == b)
                        ok = 0;
            }
            if (!ok)
                continue;

            /* (_op may move the instructions of m) */
            x0 = *x;
            if (load)
            {
                uint32_t d0 = m->opnd[x->opnd], d1 = m->opnd[y->opnd], aux = x->aux;
                slp_mins_struct t;

                if (y->imm < x->imm)
                    FLINT_SWAP(uint32_t, d0, d1);
                t = *_op(o, A64M_LDP, 2, 1, OPS(d0, d1, b));
                t.imm = lo;
                t.aux = aux;
                t.single = x0.single;
                t.width = x0.width;
                m->nr_ins--;
                m->ins[top + i] = t;
            }
            else
            {
                uint32_t v0 = m->opnd[x->opnd], v1 = m->opnd[y->opnd], aux = x->aux;
                slp_mins_struct t;

                if (y->imm < x->imm)
                    FLINT_SWAP(uint32_t, v0, v1);
                t = *_op(o, A64M_STP, 0, 3, OPS(v0, v1, b));
                t.imm = lo;
                t.aux = aux;
                t.single = x0.single;
                t.width = x0.width;
                m->nr_ins--;
                m->ins[top + j] = t;
            }
            gone[load ? j : i] = 1;
            break;
        }
    }

    /* (without the instructions gone) */
    for (i = j = 0; i < n; i++)
        if (!gone[i])
            m->ins[top + j++] = m->ins[top + i];
    m->nr_ins = top + j;
}

/* The operand that is the base of memory access op (an index into its
 * operands), or -1 if op is not one with an immediate offset. */
static int
_base_at(unsigned op)
{
    switch (op)
    {
        case A64M_LDR: return 1;
        case A64M_STR: return 1;
        case A64M_LDP: return 2;
        case A64M_STP: return 2;
        default: return -1;
    }
}

/* Whether memory access op, of sz bytes, reaches byte offset c from its
 * base. */
static int
_reaches(unsigned op, int sz, int64_t c)
{
    if (op == A64M_LDP || op == A64M_STP)
        return c >= -64 * sz && c < 64 * sz && c % sz == 0;
    return (c >= -256 && c < 256) || (c >= 0 && c < 4096 * sz && c % sz == 0);
}

/* Steps the pointers of the loop by their steps c, at the end of the body
 * from MIR instruction top (straight, without labels or branches): a pointer whose
 * first access in it is at offset 0 is stepped by that access, made
 * post-index ([ptr], then ptr += c), and the accesses after it are at c
 * less; one whose accesses do not allow that is stepped by an add. */
static void
_step(a64_isel_struct * o, slong top)
{
    slp_mir_ptr m = o->m;
    slong k, ix, j, end = m->nr_ins, * first;
    slong * at;
    char * ok;

    if (o->nr_pt == 0)
        return;

    /* (the pointer of each register, and in one walk, whether the pointer
       is only a base, its first access at 0, the later ones reached) */
    at = _slp_arena_alloc(o->a, m->nr_vreg * sizeof(slong));
    first = _slp_arena_alloc(o->a, o->nr_pt * sizeof(slong));
    ok = _slp_arena_alloc(o->a, o->nr_pt);
    for (k = 0; k < m->nr_vreg; k++)
        at[k] = -1;
    for (k = 0; k < o->nr_pt; k++)
    {
        int64_t c = o->pt[k].step;

        at[o->pt[k].reg] = k;
        first[k] = -1;
        ok[k] = (c >= -256 && c < 256);
    }
    for (ix = top; ix < end; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * op = m->opnd + x->opnd;
        int b = _base_at(x->op);

        for (j = 0; j < x->nr_def + x->nr_use; j++)
            if (at[op[j]] >= 0 && j != b)
                ok[at[op[j]]] = 0;
        if (b < 0 || (k = at[op[b]]) < 0 || !ok[k])
            continue;
        if (first[k] < 0)
        {
            first[k] = ix;
            /* (a pair is stepped by a multiple of its size) */
            ok[k] = (x->imm == 0 && (b != 2 || _reaches(x->op, _SLP_MINS_SIZE(x), o->pt[k].step)));
        }
        else
            ok[k] = _reaches(x->op, _SLP_MINS_SIZE(x), x->imm - o->pt[k].step);
    }

    /* the accesses after the first at c less */
    for (ix = top; ix < end; ix++)
    {
        slp_mins_struct * x = m->ins + ix;
        int b = _base_at(x->op);

        if (b >= 0 && (k = at[m->opnd[x->opnd + b]]) >= 0 && ok[k] && first[k] >= 0
                && ix > first[k])
            x->imm -= o->pt[k].step;
    }

    for (k = 0; k < o->nr_pt; k++)
    {
        uint32_t p = o->pt[k].reg;
        int64_t c = o->pt[k].step;

        if (!ok[k] || first[k] < 0)
        {
            _op(o, A64M_ADDI, 1, 1, OPS(p, p))->imm = c;
            continue;
        }
        {
            slp_mins_struct * x = m->ins + first[k];
            const uint32_t * op = m->opnd + x->opnd;
            uint32_t aux = x->aux;      /* (x may move as _op grows m) */
            uint8_t single = x->single, width = x->width;
            slp_mins_struct t;

            /* (made at the end, and moved to the place of the access) */
            switch (x->op)
            {
                case A64M_LDR: _op(o, A64M_LDRPOST, 2, 1, OPS(p, op[0], p)); break;
                case A64M_STR: _op(o, A64M_STRPOST, 1, 2, OPS(p, p, op[0])); break;
                case A64M_LDP: _op(o, A64M_LDPPOST, 3, 1, OPS(p, op[0], op[1], p)); break;
                default:       _op(o, A64M_STPPOST, 1, 3, OPS(p, p, op[0], op[1])); break;
            }
            t = m->ins[--m->nr_ins];
            t.imm = c;
            t.aux = aux;
            t.single = single;
            t.width = width;
            m->ins[first[k]] = t;
        }
    }
}

int
_slp_arm64_isel(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a)
{
    a64_isel_struct o;
    slong ix, k, loops = 0, ltop = 0, lvtop = 0;
    int status = SLP_SUCCESS;

    o.cssc = (t != NULL && (t->features & SLP_ARM64_CSSC));

    /* (so that the offsets of the arguments stay in what loads reach) */
    if (p->nr_args > SLP_A64_MAX_ARGS)
        return SLP_ERR_UNSUPPORTED;

    /* MAIN values must be limbs or floats */
    o.fl = (_slp_ctx_float(p->ctx) != 0);
    o.single = (_slp_ctx_float(p->ctx) == 32);
    o.limb = _slp_ctx_limb(p->ctx);
    o.mask = (o.limb == 64) ? UINT64_MAX : (UINT64_C(1) << o.limb) - 1;
    if (o.limb == 0 && !o.fl)
        for (k = 0; k < p->nr_vals; k++)
            if (p->vals[k].type == SLP_MAIN)
                return SLP_ERR_UNSUPPORTED;

    o.m = m;
    o.p = p;
    o.a = a;
    o.block = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(a64_block_struct));
    o.depth = 0;
    o.zero = SLP_NONE;
    o.inv = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    o.cin = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.half = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.base = _slp_arena_alloc(a, FLINT_MAX(p->nr_arrs, 1) * sizeof(uint32_t));
    o.pt = NULL;
    o.nr_pt = 0;
    o.nr_ends = 0;
    o.nr_addr = 0;
    _slp_isel_scan_init(&o.scan, p, a);
    for (k = 0; k < p->nr_vals; k++)
    {
        o.map[k] = o.half[k] = SLP_NONE;
        o.inv[k] = o.cin[k] = 0;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        /* (of vectors they are masks, in vector registers) */
        if ((ins->op == SLP_OP_ADC || ins->op == SLP_OP_SBB) && p->vals[ins->out0].lanes == 1)
            o.cin[ins->in[2]] = (ins->op == SLP_OP_ADC) ? 1 : 2;
    }

    /* the arguments, as AAPCS64 passes them: the first eight words in x0
       to x7, the first eight doubles (floats) in d0 to d7 (s0 to s7), the
       others on the stack, a word each in order (a double or float taken
       to a GPR, and moved).  Those in registers are pinned only up to a
       parallel copy out of them (which costs nothing where they can stay),
       and are taken first, before a register is given to one from the
       stack. */
    if (p->func != SLP_NONE)
        _func_args(&o);
    else
    {
        uint32_t ops[32];
        slong nr_pin = 0, nx = 0, nd = 0, nst = 0, j;
        char * st = _slp_arena_alloc(a, FLINT_MAX(p->nr_args, 1));
        int pass;

        for (pass = 0; pass < 2; pass++)
            for (k = 0; k < p->nr_args; k++)
            {
                int isf = !p->args[k].is_array && _isf(&o, p->args[k].idx);
                slong * n = isf ? &nd : &nx;
                uint32_t v, w;

                if (pass == 0)
                {
                    st[k] = (*n >= 8);
                    if (st[k])
                        continue;
                    v = isf ? _fpr(&o) : _gpr(&o);
                    m->vreg[v].reg = (uint8_t) (*n + (isf ? SLP_FPR0 : 0));
                    w = isf ? _fpr(&o) : _gpr(&o);
                    ops[nr_pin] = w;
                    ops[16 + nr_pin++] = v;
                    _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = m->vreg[v].reg;
                    (*n)++;
                }
                else
                {
                    if (!st[k])
                        continue;
                    v = w = _gpr(&o);
                    _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = 64 + nst++;
                    if (isf)
                    {
                        w = _fpr(&o);
                        _op(&o, A64M_FMOVDX, 1, 1, OPS(w, v));
                    }
                }

                if (p->args[k].is_array)
                    o.base[p->args[k].idx] = w;
                else
                    o.map[p->args[k].idx] = w;
            }

        if (nr_pin != 0)
        {
            for (j = 0; j < nr_pin; j++)
                ops[nr_pin + j] = ops[16 + j];
            _op(&o, SLP_MIR_COPY, nr_pin, nr_pin, ops);
        }

        /* (narrow limbs, which the caller may pass with any upper bits,
           reduced) */
        for (k = 0; k < p->nr_args; k++)
            if (_slp_arg_narrow(p, k) != 0)
            {
                uint32_t v = _gpr(&o);

                _op(&o, A64M_ANDI, 1, 1, OPS(v, o.map[p->args[k].idx]))->imm
                    = (INT64_C(1) << _slp_arg_narrow(p, k)) - 1;
                o.map[p->args[k].idx] = v;
            }
    }

    /* the loads and stores of each straight run between control flow are
       paired (those of the body of a pointer loop by the loop) */
    o.run = m->nr_ins;
    for (o.ix = 0; o.ix < p->nr_ins && status == SLP_SUCCESS; o.ix++)
    {
        slp_ins_srcptr ins = p->ins + o.ix;
        int cf = (ins->op <= SLP_OP_FI || ins->op == SLP_OP_CALL);

        if (cf && !(ins->op == SLP_OP_LOOP_END && o.block[o.depth - 1].ptrs))
            _pair(&o, o.run);
        if ((ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN) && loops++ == 0)
        {
            ltop = m->nr_ins;
            lvtop = m->nr_vreg;
        }
        if (cf)
            o.nr_addr = 0;
        status = _instruction(&o, ins, _slots(p, ins));
        /* (the constants of loops made before them) */
        if ((ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END) && --loops == 0
                && status == SLP_SUCCESS)
            _slp_isel_hoist(m, ltop, lvtop, o.a);
        if (cf)
            o.run = m->nr_ins;
    }

    /* a program returning nothing may end without RETURN */
    if (status == SLP_SUCCESS && (m->nr_ins == 0 || m->ins[m->nr_ins - 1].op != SLP_MIR_RET))
    {
        _pair(&o, o.run);
        _op(&o, SLP_MIR_RET, 0, 0, NULL);
    }

    return status;
}

#undef OPS
