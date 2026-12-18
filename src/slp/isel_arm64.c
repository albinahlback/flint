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
 * where flags are needed. */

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

/* A pointer of a loop: to the elements of array arr at index addr (a value
 * of p), stepped by step bytes an iteration, in register reg. */
typedef struct
{
    slp_val addr;
    slp_val x;                  /* it starts at element x, or 0 if SLP_NONE */
    slong arr;
    uint32_t reg;
    int64_t step;
}
a64_ptr_struct;

typedef struct
{
    slp_mir_ptr m;
    slp_srcptr p;
    slp_arena_ptr a;
    uint32_t * map;             /* value of p -> virtual register */
    uint32_t * base;            /* array of p -> virtual register of its base */
    a64_block_struct * block;   /* the open blocks */
    slong depth;
    uint8_t * inv;              /* value of p in flags -> whether it is their negation */
    uint8_t * cin;              /* value of p -> whether it is the carry into ADC (1) or SBB (2) */
    uint32_t zero;              /* xzr, or SLP_NONE until used */
    slong ix;                   /* the instruction of p being selected */
    a64_ptr_struct * pt;        /* the pointers of the loop being made */
    slong nr_pt;
    a64_ptr_struct * ends;      /* pointers left by the pointer loop just
                                   made, at element addr (its trip count) */
    slong nr_ends;
    uint8_t * role;             /* value of p -> its part in an address, for
                                   _pointers (0 if none) */
    slp_val * ax;               /* ... the value x added to it, or SLP_NONE */
    int64_t * astep;            /* ... its step in bytes */
    char * skip;                /* instruction of p -> made by the pointers */
    slong run;                  /* where the straight run being made began */
}
a64_isel_struct;

/* Helpers *******************************************************************/

static uint32_t
_gpr(a64_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_GPR);
}

/* New flags, that are condition cc (or SLP_NOCC). */
static uint32_t
_flags(a64_isel_struct * o, int cc)
{
    uint32_t f = _slp_mir_vreg(o->m, SLP_RC_FLAGS);

    o->m->vreg[f].cc = (uint8_t) cc;
    return f;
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
        return _make(o, w);

    FLINT_ASSERT(o->map[v] != SLP_NONE);
    if (_in_flags(o, v))
    {
        uint32_t d = _gpr(o);

        _op(o, A64M_CSET, 1, 1, OPS(d, o->map[v]))->cc = _cc(o, v);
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

/* The register of v of p, or xzr if v is 0 (as for _zr). */
static uint32_t
_getz(a64_isel_struct * o, slp_val v)
{
    uint64_t w;

    if (!_const(o, v, &w) || w != 0)
        return _get(o, v);
    return _zr(o);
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
        if (o->m->vreg[dst[k]].cls == SLP_RC_GPR)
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

/* Makes the next values of the carried registers c of a loop (nr of
 * them, the next values s of p) in c where it can, so that the copy at the
 * end of the loop has nothing to do for them.  It can if the body, from
 * MIR instruction top, has no branch or label, and the next value v is a
 * register made in it, by an instruction after which c[k] is not read; v
 * must not be the next value of another, nor c[k] the next value of any.
 * (The instruction making v may read c[k], as it reads before it writes.) */
static void
_coalesce(a64_isel_struct * o, slong top, const uint32_t * c, const slp_val * s, slong nr)
{
    slp_mir_ptr m = o->m;
    slong k, j, ix, def;
    uint64_t w;

    for (ix = top; ix < m->nr_ins; ix++)
    {
        unsigned op = m->ins[ix].op;

        if (op < SLP_MIR_TARGET ? (op != SLP_MIR_COPY)
                                : (_slp_mop_info(m, op)->flags & SLP_MOP_BRANCH) != 0)
            return;
    }

    for (k = 0; k < nr; k++)
    {
        uint32_t v = o->map[s[k]];
        int read = 0;

        if (_const(o, s[k], &w) || v == c[k] || m->vreg[c[k]].cls != SLP_RC_GPR
                || m->vreg[v].cls != SLP_RC_GPR || (m->vreg[v].flags & SLP_VREG_ZERO))
            continue;
        for (j = 0; j < nr; j++)
            if (!_const(o, s[j], &w) && ((j != k && o->map[s[j]] == v) || o->map[s[j]] == c[k]))
                break;
        if (j < nr)
            continue;

        /* back to the instruction making v, which must not be tied or a copy */
        for (def = m->nr_ins - 1; def >= top && !read; def--)
        {
            const slp_mins_struct * x = m->ins + def;
            const uint32_t * op = m->opnd + x->opnd;

            for (j = 0; j < x->nr_def && op[j] != v; j++)
                ;
            if (j < x->nr_def)
            {
                if (x->op < SLP_MIR_TARGET || (_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED))
                    read = 1;
                break;
            }
            for (j = x->nr_def; j < x->nr_def + x->nr_use && op[j] != c[k]; j++)
                ;
            read = (j < x->nr_def + x->nr_use);
        }
        if (read || def < top)
            continue;

        for (ix = def; ix < m->nr_ins; ix++)
        {
            const slp_mins_struct * x = m->ins + ix;

            for (j = 0; j < x->nr_def + x->nr_use; j++)
                if (m->opnd[x->opnd + j] == v)
                    m->opnd[x->opnd + j] = c[k];
        }
        o->map[s[k]] = c[k];
    }
}

/* The operand slots of ins of p. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* n new registers */
static uint32_t *
_gprs(a64_isel_struct * o, slong n)
{
    uint32_t * r = _slp_arena_alloc(o->a, FLINT_MAX(n, 1) * sizeof(uint32_t));
    slong k;

    for (k = 0; k < n; k++)
        r[k] = _gpr(o);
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
            c[k] = _gpr(o);
    return c;
}

static int _pointers(a64_isel_struct * o, slong ix);
static const a64_ptr_struct * _ptr_of(const a64_isel_struct * o, slong arr, slp_val addr);
static void _schedule(a64_isel_struct * o, slong top, uint32_t cin, const uint32_t * out, slong nr);
static void _pair(a64_isel_struct * o, slong top);
static void _step(a64_isel_struct * o, slong top);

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
    slp_mins_ptr x;

    /* (parallel copies hold at most 255 registers) */
    if (op <= SLP_OP_FI && ins->nr_in >= 255)
        return SLP_ERR_UNSUPPORTED;

    /* (an address that the pointers of the loop make) */
    if (o->skip[o->ix])
        return SLP_SUCCESS;

    /* (the pointers left by a loop are for the loop right after it) */
    if (op <= SLP_OP_FI && op != SLP_OP_LOOP_BEGIN && op != SLP_OP_LOOP_END)
        o->nr_ends = 0;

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
                _schedule(o, B->top, cin, out, nr);
                _pair(o, B->top);
                _step(o, B->top);
                _coalesce(o, B->top, c, s, nr);
                _copy(o, c, s, nr, SLP_NONE, SLP_NONE);
                _op(o, A64M_SUBI, 1, 1, OPS(B->cnt, B->cnt))->imm = 1;
                _op(o, A64M_CBNZ, 0, 1, OPS(B->cnt))->aux = B->head;

                /* a pointer from the element 0 by one element is left at
                   element n (also when the loop runs no times) */
                o->nr_ends = 0;
                o->ends = _slp_arena_alloc(o->a, FLINT_MAX(o->nr_pt, 1) * sizeof(a64_ptr_struct));
                for (k = 0; k < o->nr_pt; k++)
                    if (o->pt[k].x == SLP_NONE && o->pt[k].step == 8)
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
            uint32_t * c = _gprs(o, nr);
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

            B->res = _gprs(o, ins->nr_in);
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

        /* (a fact for the passes before, with no code) */
        case SLP_OP_ASSUME:
            return SLP_SUCCESS;

        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        {
            int load = (op == SLP_OP_LOAD);
            slp_val i = s[load ? 0 : 1];
            uint32_t base = o->base[s[load ? 1 : 2]], k;
            int64_t byte = 0;
            const a64_ptr_struct * e = _ptr_of(o, s[load ? 1 : 2], i);

            if (e != NULL)
            {
                /* the element at a pointer of the loop */
                base = e->reg;
                byte = 8 * (int64_t) (int32_t) s[load ? 2 : 3];
                k = SLP_NONE;
            }
            else
                k = _index(o, i, (int32_t) s[load ? 2 : 3], &byte);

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
                a = _getz(o, s[0]);
                if (k == SLP_NONE)
                    _op(o, A64M_STR, 0, 2, OPS(a, base))->imm = byte;
                else
                    _op(o, A64M_STRX, 0, 3, OPS(a, base, k));
            }
            return SLP_SUCCESS;
        }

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
            d = _gpr(o);
            _op(o, A64M_MADD, 1, 3, OPS(d, _getz(o, s[0]), _getz(o, s[1]), _getz(o, s[2])));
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
                    1, 2, OPS(d, _getz(o, s[0]), _getz(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MIN:
        case SLP_OP_MAX:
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
                _op(o, sbb ? A64M_SUBS : A64M_ADDS, 2, 2, OPS(d, f2, a, b));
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

                _op(o, sbb ? A64M_SBCS : A64M_ADCS, 2, 3, OPS(d, f2, a, b, f));
            }

            o->map[r] = d;
            _set(o, r + 1, f2);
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
            /* UDIVREM_2BY1 and INV, for now */
            return SLP_ERR_UNSUPPORTED;
    }
}

/* Pointer loops *************************************************************/

/* Whether v of p is defined before instruction ix: an argument, a
 * constant, or made by an instruction before it. */
static int
_before(slp_srcptr p, slp_val v, slong ix)
{
    return p->vals[v].kind != SLP_VAL_INS || (slong) p->vals[v].aux < ix;
}

/* The pointer of the loop being made to the elements of arr at index
 * addr, or NULL. */
static const a64_ptr_struct *
_ptr_of(const a64_isel_struct * o, slong arr, slp_val addr)
{
    slong k;

    for (k = 0; k < o->nr_pt; k++)
        if (o->pt[k].addr == addr && o->pt[k].arr == arr)
            return o->pt + k;
    return NULL;
}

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
 * pointers, which are then made (before it).  It does if its body is
 * straight (no loop or if) and its index k is only used in addresses: as
 * the index of a load or store, or in k << s (0 <= s < 8) or x + k or
 * x + (k << s) with x from before the loop, which are only used as such
 * indices, at offsets of -32 to 4000.  Then a pointer for each array and
 * address starts at the element x of the array (or 0), is stepped by
 * 2^s elements an iteration, and the instructions making the addresses
 * are left out. */
static int
_pointers(a64_isel_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_val k = p->ins[ix].out0, * touched;
    slong j, x, end, nr_t = 0;
    int ok = 1;
    uint64_t w;

    for (end = ix + 1; end < p->nr_ins && p->ins[end].op != SLP_OP_LOOP_END; end++)
        if (p->ins[end].op <= SLP_OP_FI)
            return 0;
    if (end == p->nr_ins)
        return 0;

    touched = _slp_arena_alloc(o->a, (end - ix + 1) * sizeof(slp_val));
    o->role[k] = 1;
    o->ax[k] = SLP_NONE;
    o->astep[k] = 8;
    touched[nr_t++] = k;

    for (j = ix + 1; j <= end && ok; j++)
    {
        slp_ins_srcptr ins = p->ins + j;
        const uint32_t * s = _slots(p, ins);
        unsigned op = ins->op;
        int i = (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1 : -1;

        if (op == SLP_OP_MUL_2EXP && o->role[s[0]] == 1 && _const(o, s[1], &w) && w < 8)
        {
            o->role[ins->out0] = 2;
            o->ax[ins->out0] = SLP_NONE;
            o->astep[ins->out0] = INT64_C(8) << w;
            touched[nr_t++] = ins->out0;
            continue;
        }
        if (op == SLP_OP_ADD)
        {
            int a = (o->role[s[0]] == 1 || o->role[s[0]] == 2) ? 0
                  : (o->role[s[1]] == 1 || o->role[s[1]] == 2) ? 1 : -1;

            if (a >= 0 && o->role[s[1 - a]] == 0 && _before(p, s[1 - a], ix))
            {
                o->role[ins->out0] = 3;
                o->ax[ins->out0] = s[1 - a];
                o->astep[ins->out0] = o->astep[s[a]];
                touched[nr_t++] = ins->out0;
                continue;
            }
        }

        for (x = 0; x < ins->nr_in && ok; x++)
            if (o->role[s[x]] != 0 && (x != i || (int32_t) s[i + 2] < -32
                                       || (int32_t) s[i + 2] > 4000))
                ok = 0;
    }

    if (ok)
    {
        o->pt = _slp_arena_alloc(o->a, (end - ix) * sizeof(a64_ptr_struct));
        o->nr_pt = 0;
        for (j = ix + 1; j < end; j++)
        {
            slp_ins_srcptr ins = p->ins + j;
            const uint32_t * s = _slots(p, ins);
            unsigned op = ins->op;
            int i = (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1 : -1;
            a64_ptr_struct * e;
            uint32_t base;
            slp_val xv;

            if ((op == SLP_OP_MUL_2EXP || op == SLP_OP_ADD) && o->role[ins->out0] != 0)
            {
                o->skip[j] = 1;
                continue;
            }
            if (i < 0 || o->role[s[i]] == 0 || _ptr_of(o, s[i + 1], s[i]) != NULL)
                continue;

            e = o->pt + o->nr_pt++;
            e->addr = s[i];
            e->arr = s[i + 1];
            e->step = o->astep[s[i]];
            base = o->base[e->arr];
            xv = e->x = o->ax[s[i]];
            if (xv != SLP_NONE && (e->reg = _end_at(o, e->arr, xv)) != SLP_NONE)
                ;
            else if (xv != SLP_NONE && _const(o, xv, &w) && w != 0)
                e->reg = _add_const(o, base, 8 * (int64_t) w);
            else if (xv != SLP_NONE && !_const(o, xv, &w))
            {
                e->reg = _gpr(o);
                _op(o, A64M_ADD, 1, 2, OPS(e->reg, base, _get(o, xv)))->imm = 3;
            }
            else
            {
                e->reg = _gpr(o);
                _op(o, SLP_MIR_COPY, 1, 1, OPS(e->reg, base));
            }
        }
    }

    for (j = 0; j < nr_t; j++)
        o->role[touched[j]] = 0;
    return ok;
}

/* The array of p whose base or pointer is the register v, or -1. */
static slong
_array_of(const a64_isel_struct * o, uint32_t v)
{
    slong k;

    for (k = 0; k < o->p->nr_arrs; k++)
        if (o->base[k] == v)
            return k;
    for (k = 0; k < o->nr_pt; k++)
        if (o->pt[k].reg == v)
            return o->pt[k].arr;
    return -1;
}

/* Whether the word at byte o1 from base b1 (of array a1, or -1 if not
 * known) may be among the words a memory access z, of array a2, touches.
 * Distinct arrays do not overlap. */
static int
_may_alias(const slp_mir_struct * m, slong a1, uint32_t b1, int64_t o1,
        const slp_mins_struct * z, slong a2)
{
    unsigned op = z->op;
    int pair = (op == A64M_LDP || op == A64M_STP);
    uint32_t b2 = m->opnd[z->opnd + (pair ? 2 : 1)];

    if (a1 >= 0 && a2 >= 0 && a1 != a2)
        return 0;
    if (b1 == b2 && op != A64M_LDRX && op != A64M_STRX)
        return o1 == z->imm || (pair && o1 == z->imm + 8);
    return 1;
}

/* Whether memory accesses x and y, of arrays ax and ay (or -1), may touch
 * a word in common. */
static int
_conflict(const slp_mir_struct * m, const slp_mins_struct * x, slong ax,
        const slp_mins_struct * y, slong ay)
{
    if (ax >= 0 && ay >= 0 && ax != ay)
        return 0;
    if (x->op == A64M_LDRX || x->op == A64M_STRX)
        return 1;
    return _may_alias(m, ax, m->opnd[x->opnd + 1], x->imm, y, ay);
}

/* Reorders the instructions from top, a straight body without pairs,
 * keeping what each needs before it (registers, and memory that may be
 * the same), so that one value in the flags is used up before the next
 * is made where possible: of the instructions that may go next, the first
 * that does not write the flags while those are still needed goes, or
 * else the first.  So the carry chains of the copies of an unrolled body
 * run one after the other, each through all copies, instead of trading
 * the flags at each copy.  The flags in cin (or SLP_NONE) are those at
 * top, and the nr flags or registers out are needed after the body. */
static void
_schedule(a64_isel_struct * o, slong top, uint32_t cin, const uint32_t * out, slong nr)
{
    slp_mir_ptr m = o->m;
    slong n = m->nr_ins - top, ne = 0, nm = 0, i, j, k, lo, done;
    slong * def, * head, * next, * from, * to, * first, * succ, * npred, * arr, * mem, * order, * left;
    slp_mins_struct * ins;
    uint32_t cur = cin;

    if (n < 3)
        return;

    left = _slp_arena_alloc(o->a, m->nr_vreg * sizeof(slong));
    for (k = 0; k < m->nr_vreg; k++)
        left[k] = 0;

    /* (in order already if, in order, none writes the flags while those
       are still needed: each then goes as the first that may) */
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            if (!(m->vreg[op[j]].flags & SLP_VREG_ZERO))
                left[op[j]]++;
    }
    for (k = 0; k < nr; k++)
        if (out[k] != SLP_NONE && m->vreg[out[k]].cls == SLP_RC_FLAGS)
            left[out[k]]++;
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;
        slong mine = 0;

        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            mine += (op[k] == cur);
        for (j = 0; j < x->nr_def; j++)
            if (m->vreg[op[j]].cls == SLP_RC_FLAGS)
                break;
        if (j < x->nr_def && cur != SLP_NONE && left[cur] > mine)
            break;
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            left[op[k]]--;
        for (k = 0; k < x->nr_def; k++)
            if (m->vreg[op[k]].cls == SLP_RC_FLAGS)
                cur = op[k];
    }
    if (i == n)
        return;
    cur = cin;
    for (k = 0; k < m->nr_vreg; k++)
        left[k] = 0;

    /* the last def of a register, and the uses since (a list through next) */
    def = _slp_arena_alloc(o->a, 2 * m->nr_vreg * sizeof(slong));
    head = def + m->nr_vreg;
    for (k = 0; k < m->nr_vreg; k++)
        def[k] = head[k] = -1;

    /* edges: at most a def and the uses before it, per operand, and the
     * memory accesses before, per access */
    for (i = k = 0; i < n; i++)
        k += m->ins[top + i].nr_def + m->ins[top + i].nr_use;
    next = _slp_arena_alloc(o->a, 2 * (k + 1) * sizeof(slong));
    from = _slp_arena_alloc(o->a, (2 * k + n * n / 2 + 1) * sizeof(slong));
    to = _slp_arena_alloc(o->a, (2 * k + n * n / 2 + 1) * sizeof(slong));
    arr = _slp_arena_alloc(o->a, 5 * n * sizeof(slong) + sizeof(slong));
    mem = arr + n;
    npred = mem + n;
    order = npred + n;
    first = order + n;

    for (i = 0, k = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;
        unsigned c = x->op;

        if (c < SLP_MIR_TARGET ? (c != SLP_MIR_COPY)
                : (_slp_mop_info(m, c)->flags & (SLP_MOP_BRANCH | SLP_MOP_VARIABLE)) != 0
                    || c == A64M_LDP || c == A64M_STP)
            return;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];

            if (m->vreg[v].flags & SLP_VREG_ZERO)
                continue;
            if (def[v] >= 0)
            {
                from[ne] = def[v];
                to[ne++] = i;
            }
            next[k] = head[v];
            next[k + 1] = i;
            head[v] = k;
            k += 2;
            left[v]++;
        }
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = op[j];
            slong u;

            if (def[v] >= 0)
            {
                from[ne] = def[v];
                to[ne++] = i;
            }
            for (u = head[v]; u >= 0; u = next[u])
                if (next[u + 1] != i)
                {
                    from[ne] = next[u + 1];
                    to[ne++] = i;
                }
            head[v] = -1;
            def[v] = i;
        }

        arr[i] = -1;
        if (c == A64M_LDR || c == A64M_LDRX || c == A64M_STR || c == A64M_STRX)
        {
            int st = (c == A64M_STR || c == A64M_STRX);

            arr[i] = _array_of(o, op[1]);
            for (j = 0; j < nm; j++)
            {
                const slp_mins_struct * y = m->ins + top + mem[j];
                int yst = (y->op == A64M_STR || y->op == A64M_STRX);

                if ((st || yst) && _conflict(m, x, arr[i], y, arr[mem[j]]))
                {
                    from[ne] = mem[j];
                    to[ne++] = i;
                }
            }
            mem[nm++] = i;
        }
    }

    /* successors, by source */
    succ = _slp_arena_alloc(o->a, (ne + 1) * sizeof(slong));
    for (i = 0; i <= n; i++)
        first[i] = 0;
    for (i = 0; i < n; i++)
        npred[i] = 0;
    for (j = 0; j < ne; j++)
    {
        first[from[j] + 1]++;
        npred[to[j]]++;
    }
    for (i = 0; i < n; i++)
        first[i + 1] += first[i];
    for (j = 0; j < ne; j++)
        succ[first[from[j]]++] = to[j];
    for (i = n; i > 0; i--)
        first[i] = first[i - 1];
    first[0] = 0;

    for (k = 0; k < nr; k++)
        if (out[k] != SLP_NONE && m->vreg[out[k]].cls == SLP_RC_FLAGS)
            left[out[k]]++;

    for (done = 0, lo = 0; done < n; done++)
    {
        slong pick = -1, any = -1;

        while (npred[lo] < 0)
            lo++;
        for (i = lo; i < n && pick < 0; i++)
        {
            const slp_mins_struct * x = m->ins + top + i;
            const uint32_t * op = m->opnd + x->opnd;
            int clobber = 0;

            if (npred[i] != 0)
                continue;
            if (any < 0)
                any = i;
            if (cur != SLP_NONE && left[cur] != 0)
                for (j = 0; j < x->nr_def && !clobber; j++)
                    if (m->vreg[op[j]].cls == SLP_RC_FLAGS)
                    {
                        slong mine = 0;

                        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
                            mine += (op[k] == cur);
                        clobber = (left[cur] > mine);
                    }
            if (!clobber)
                pick = i;
        }
        if (pick < 0)
            pick = any;
        FLINT_ASSERT(pick >= 0);

        {
            const slp_mins_struct * x = m->ins + top + pick;
            const uint32_t * op = m->opnd + x->opnd;

            for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
                left[op[k]]--;
            for (k = 0; k < x->nr_def; k++)
                if (m->vreg[op[k]].cls == SLP_RC_FLAGS)
                    cur = op[k];
        }
        order[done] = pick;
        npred[pick] = -1;
        for (j = first[pick]; j < first[pick + 1]; j++)
            npred[succ[j]]--;
    }

    ins = _slp_arena_alloc(o->a, n * sizeof(slp_mins_struct));
    for (i = 0; i < n; i++)
        ins[i] = m->ins[top + order[i]];
    memcpy(m->ins + top, ins, n * sizeof(slp_mins_struct));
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
            arr[i] = _array_of(o, m->opnd[x->opnd + 1]);
    }

    for (i = 0; i < n; i++)
    {
        slp_mins_struct * x = m->ins + top + i;
        int load = (x->op == A64M_LDR);
        uint32_t b;

        if (gone[i] || (x->op != A64M_LDR && x->op != A64M_STR))
            continue;
        b = m->opnd[x->opnd + 1];

        for (j = i + 1; j < n; j++)
        {
            slp_mins_struct * y = m->ins + top + j;
            int64_t lo;
            int ok = 1;

            if (gone[j] || y->op != x->op || m->opnd[y->opnd + 1] != b
                    || (y->imm != x->imm + 8 && y->imm != x->imm - 8))
                continue;
            lo = FLINT_MIN(x->imm, y->imm);
            if (lo < -512 || lo > 504 || (lo & 7) != 0)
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
                        && _may_alias(m, arr[i], b, (load ? y : x)->imm, z, arr[k]))
                    ok = 0;
                /* (nor may the base change) */
                for (l = 0; l < z->nr_def; l++)
                    if (m->opnd[z->opnd + l] == b)
                        ok = 0;
            }
            if (!ok)
                continue;

            if (load)
            {
                uint32_t d0 = m->opnd[x->opnd], d1 = m->opnd[y->opnd];
                slp_mins_struct t;

                if (y->imm < x->imm)
                    FLINT_SWAP(uint32_t, d0, d1);
                _op(o, A64M_LDP, 2, 1, OPS(d0, d1, b))->imm = lo;
                t = m->ins[--m->nr_ins];
                m->ins[top + i] = t;
            }
            else
            {
                uint32_t v0 = m->opnd[x->opnd], v1 = m->opnd[y->opnd];
                slp_mins_struct t;

                if (y->imm < x->imm)
                    FLINT_SWAP(uint32_t, v0, v1);
                _op(o, A64M_STP, 0, 3, OPS(v0, v1, b))->imm = lo;
                t = m->ins[--m->nr_ins];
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

/* Whether memory access op reaches byte offset c from its base. */
static int
_reaches(unsigned op, int64_t c)
{
    if (op == A64M_LDP || op == A64M_STP)
        return c >= -512 && c <= 504 && (c & 7) == 0;
    return (c >= -256 && c < 256) || (c >= 0 && c < 32768 && (c & 7) == 0);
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
            ok[k] = (x->imm == 0);
        }
        else
            ok[k] = _reaches(x->op, x->imm - o->pt[k].step);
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
            m->ins[first[k]] = t;
        }
    }
}

int
_slp_arm64_isel(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a)
{
    a64_isel_struct o;
    slong ix, k;
    int status = SLP_SUCCESS;

    (void) t;

    /* (so that the offsets of the arguments stay in what loads reach) */
    if (p->nr_args > SLP_A64_MAX_ARGS)
        return SLP_ERR_UNSUPPORTED;

    /* MAIN values must be limbs */
    if (p->ctx->which_ring != GR_CTX_LIMB)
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
    o.base = _slp_arena_alloc(a, FLINT_MAX(p->nr_arrs, 1) * sizeof(uint32_t));
    o.pt = NULL;
    o.nr_pt = 0;
    o.nr_ends = 0;
    o.role = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    memset(o.role, 0, FLINT_MAX(p->nr_vals, 1));
    o.ax = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.astep = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(int64_t));
    o.skip = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1));
    memset(o.skip, 0, FLINT_MAX(p->nr_ins, 1));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.map[k] = SLP_NONE;
        o.inv[k] = o.cin[k] = 0;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op == SLP_OP_ADC || ins->op == SLP_OP_SBB)
            o.cin[ins->in[2]] = (ins->op == SLP_OP_ADC) ? 1 : 2;
    }

    /* the arguments, 0 to 7 in x0 to x7, which are pinned only up to a
       parallel copy out of them (which costs nothing where they can stay) */
    {
        uint32_t ops[16];
        slong nr_pin = 0, j;

        for (k = 0; k < p->nr_args; k++)
        {
            uint32_t v = _gpr(&o), w = v;

            if (k < 8)
            {
                m->vreg[v].reg = (uint8_t) k;
                w = _gpr(&o);
                ops[nr_pin] = w;
                ops[8 + nr_pin++] = v;
            }
            _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = k;

            if (p->args[k].is_array)
                o.base[p->args[k].idx] = w;
            else
                o.map[p->args[k].idx] = w;
        }

        if (nr_pin != 0)
        {
            for (j = 0; j < nr_pin; j++)
                ops[nr_pin + j] = ops[8 + j];
            _op(&o, SLP_MIR_COPY, nr_pin, nr_pin, ops);
        }
    }

    /* the loads and stores of each straight run between control flow are
       paired (those of the body of a pointer loop by the loop) */
    o.run = m->nr_ins;
    for (o.ix = 0; o.ix < p->nr_ins && status == SLP_SUCCESS; o.ix++)
    {
        slp_ins_srcptr ins = p->ins + o.ix;
        int cf = (ins->op <= SLP_OP_FI);

        if (cf && !(ins->op == SLP_OP_LOOP_END && o.block[o.depth - 1].ptrs))
            _pair(&o, o.run);
        status = _instruction(&o, ins, _slots(p, ins));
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
