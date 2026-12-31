/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <stdlib.h>
#include "gr.h"
#include "jit.h"
#include "x86.h"

/* Instruction selection for x86-64: one walk over the program, each
 * instruction becoming a few machine instructions.  Values of all types
 * are in general registers: Z64 and limbs as words, CARRY as 0 or 1.  A
 * constant becomes an immediate where the instruction has one (a 32-bit
 * one, sign-extended), and is otherwise made in a register at each use.
 *
 * Most x86 instructions write their first operand: such an operand is a
 * copy of the value, made just before, which the register allocator puts
 * in the register of the value where that is free after (the value is not
 * read again), so that the copy costs nothing.  Adds are made by lea where
 * they can, which takes three operands and leaves the flags alone.
 * Operands in fixed registers (rax and rdx of mul and div, rdx of mulx,
 * rcx of a shift count) are copies into them just before, and results in
 * them are copied out just after, so that they are pinned briefly.
 *
 * Limbs of w < 64 bits are words zero-extended (as arguments, by movzx at
 * the entry, and as loads).  Ops that may leave them (see _narrow) are of
 * 32 bits for w = 32, which zero the bits above; for 8 or 16, of 64 bits,
 * then wrapped by movzx, which is not tied.  Rotations are of the operand
 * size w (rol and ror, or rorx), which for 8 and 16 bits leaves the bits
 * above w (0).  Other ops are those of words.
 *
 * Floats are in xmm registers.  Values of several lanes, which _slp_split
 * has made as many as a ymm register holds, are in those (vregs marked
 * SLP_VREG_WIDE), and the ops on them are those on scalars, with vec set (see
 * _vector).  With AVX-512 it may be zmm registers instead.  A CARRY of
 * several lanes is a mask in such a register, with all bits of a lane set
 * where it is 1; or the negation of what is there, for a NOT or EQ of
 * masks, which a SEL takes by exchanging its operands.
 *
 * As on arm64, a CARRY value made in the flags (by a compare, or as the
 * carry of ADC or SBB) is those flags, with the condition that is the
 * value (or its negation, for a NOT), read by a SEL or the carry into ADC
 * or SBB, and by setcc into a register for other uses.  As almost every
 * x86 instruction writes the flags, _slp_flags moves the value to a
 * register where it must.  Both the carry of ADC and the borrow of SBB are
 * CF, condition b.
 *
 * Control flow keeps its structure, as on arm64.  A loop runs at least
 * once (min >= 1), so it is tested at its end:
 *
 *         copy carried, ... <- init, ...    (and index <- 0)
 *     head:
 *         body
 *         index = index + 1                 (lea)
 *         copy carried, ... <- next, ...
 *         cmp index, n
 *         jl head
 *
 * and the results are the carried registers.  But a loop may carry one
 * CARRY value in the flags, if it is the carry into an ADC or SBB (as CF,
 * kept there by _slp_flags if it can); then it also counts down from n in
 * a register cnt, and ends by
 *
 *         dec cnt
 *         jnz head
 *
 * as dec leaves CF.  A loop whose body is straight and uses its index
 * only in addresses reaches its arrays through pointers instead (found
 * by _slp_isel_pointers), made by lea before it and stepped by lea at the
 * end of the body, which also counts down by dec, jnz; its carry chains
 * are scheduled by _slp_isel_schedule, and pointers it leaves at the end
 * of arrays start the loop after it, as on arm64.  A loop that may run no
 * times is tested before it, after the copy in (test n, n; je exit), but
 * where that test would end a carry in the flags, or a count down is
 * copied in, it is before the copy, and the loop is followed by "jmp done;
 * exit: copy carried, ... <- init, ...; done:".  A do loop is
 * the same, with its condition copied along and tested by test, jnz, or
 * by a jcc if it is in the flags.  An if is
 *
 *         test c, c; je else    (or a jcc on c's flags)
 *         then arm; copy res, ... <- yield, ...; jmp fi
 *     else:
 *         else arm; copy res, ... <- yield, ...
 *     fi:
 *
 * where the copies are parallel.
 *
 * A loop of u copies split by SEAMs (u a power of two) is entered at the
 * copy e = (-n) mod u, so that its first run makes the rest, from t = -e
 * (which the copies add to their indices, as _slp_unroll makes them):
 *
 *         (test n, n; je exit)
 *         trip = (n + u - 1) >> log2(u)
 *         s = t (-S)                    (stride: imul, S set by the emitter)
 *         copy carried, ..., cnt <- init, ..., trip
 *         a = address of stub 0 + s     (lea, lea: no flags)
 *         jmp a
 *     stub e, for e < u:
 *         p = p - 8 e, for each pointer p
 *         jmp copy e
 *     copy 0:
 *         body; copy carried', ... <- next, ...
 *     copy 1:
 *         ...
 *
 * where the emitter pads the stubs to one size S, and the pointers start
 * at their bases, so that they are not made from n, which the jump, being
 * predicted, does not wait for (a constant n jumps to its copy instead,
 * and none for e = 0, with the pointers made before).  A carried register is the same
 * at every SEAM, but for a value read after its next is made (as the high
 * word of a product, whose next is made before it is added), which takes
 * turns with a second register: carried at even SEAMs, carried' at odd
 * ones, both set before the jump.  Each copy is scheduled by itself. */

/* A loop or if being made. */
typedef struct
{
    uint32_t head;              /* label: the start of a loop, or else */
    uint32_t fi;                /* label: the end of an if */
    slp_val n;                  /* the trip count of a loop */
    const uint32_t * init;      /* ... its initial values */
    uint32_t * res;             /* the result registers of an if */
    int has_else;
    int flags;                  /* a loop carries a value in the flags */
    int over;                   /* ... and one in OF (with ADX) */
    uint32_t cnt;               /* ... and counts down in cnt */
    slong from;                 /* the MIR instruction copying into cnt */
    int ptrs;                   /* a loop reaches its arrays through pointers */
    slong top;                  /* the first instruction of a loop body */
    uint32_t exit;              /* label after a loop that may run no times */
    int late;                   /* ... copied into after its test, so that
                                   the exit copies in too */
    slong pre;                  /* where what is hoisted out of a loop goes */
    slong seg;                  /* the first instruction of the copy being
                                   made (else top) */
    slong u;                    /* the copies of a loop entered between
                                   them (else 1), whose labels follow head */
    slong seam;                 /* ... the SEAMs made so far */
    uint32_t * from2;           /* what its carried registers in pairs are
                                   copied from before it (see _pairs_in), or NULL */
    const uint32_t * carry;     /* ... its carried registers, */
    uint32_t * alt;             /* ... the second of each (or SLP_NONE), */
    uint32_t trip;              /* ... and the register of its trip count */
}
x86_block_struct;

/* A vector of limbs of 32 bits, as numbers of 64 bits in two vectors of lanes of 64,
 * of its even lanes and of its odd ones. */
typedef struct
{
    uint32_t even, odd;         /* those that it is the high half of; or SLP_NONE */
    uint32_t low[2];            /* it is their low halves (with anything above
                                   it); or SLP_NONE */
}
x86_pair_struct;

typedef struct
{
    slp_mir_ptr m;
    slp_srcptr p;
    slp_arena_ptr a;
    const slp_backend_struct * B;
    uint64_t features;
    int fl;                     /* MAIN values are floats (doubles, or ... */
    int single;                 /* ... of single precision), or limbs of 32
                                   bits, whose vectors take the same ops */
    int vlimb;                  /* there are vectors of limbs, of 32 or 64 bits */
    uint32_t odd;               /* a register with ones in the odd ones of their
                                   lanes (see _odd_ones), or SLP_NOREG */
    uint32_t low;               /* ... or for limbs of 64 bits, in their low halves
                                   (see _low_ones) */
    uint32_t * high;            /* value of p, a vector of such -> a register with
                                   its high halves, if high_at is 0 or epoch */
    slong * high_at;            /* (or -1), */
    slong epoch;                /* the number, from 1, of the stretch of code where what
                                   was made may be used again (see _new_epoch) */
    int evex;                   /* those, or floats, with AVX-512 (SLP_X86_EVEX) */
    int bytes;                  /* those of a vector: 32, or 64 (zmm) */
    int vec;                    /* the bytes of the vectors that the
                                   instruction being selected is on, or 0:
                                   then floats made are such vectors */
    int limb;                   /* MAIN values are limbs of this many bits
                                   (or this is 0) */
    uint32_t * map;             /* value of p -> virtual register */
    uint32_t * base;            /* array of p -> virtual register of its base */
    uint8_t * inv;              /* value of p in flags -> whether it is their negation */
    uint8_t * cin;              /* value of p -> whether it is the carry into
                                   ADC (1), SBB (2) or both (3) */
    x86_block_struct * block;   /* the open blocks */
    slong depth;
    slong ix;                   /* the instruction of p being selected */
    slp_ptr_scan_struct scan;   /* for finding the pointers of loops */
    slp_ptr_struct * pt;        /* the pointers of the loop being made */
    slong nr_pt;
    uint8_t * adj;              /* ... which start at the copy entered,
                                   from their base, made at the entry */
    slp_ptr_struct * ends;      /* pointers left by the pointer loop just
                                   made, at element addr (its trip count) */
    slong nr_ends;
    slp_val rdx_val;            /* the value of p in rdx_reg, pinned to rdx
                                   since it was copied there, or SLP_NONE */
    uint32_t rdx_reg;
    uint32_t * nr_mul;          /* value of p -> its uses by mulx still to come */
    uint32_t * nr_use;          /* value of p -> its uses */
    uint32_t * nr_cond;         /* ... as a condition that is taken as bits */
    uint32_t * bits;            /* value of p made by a BITS -> the register of
                                   its bits, others -> SLP_NONE */
    slp_val * twin;             /* value of p -> the other half of its
                                   product (see _twins), or SLP_NONE */
    uint8_t * start;            /* instruction of p -> how its chain of
                                   carries starts (see _starts), or 0 */
    uint32_t over0;             /* OF clear, for the chain to start in it */
    slp_pairs_struct pairs;     /* the pairs of p, if pair is not NULL, */
    x86_pair_struct * pair;     /* ... and value of p -> its numbers */
    const uint32_t * from2;     /* registers to copy into the carried ones of a
                                   loop in place of its values, for those that
                                   are not SLP_NONE; or NULL */
    uint8_t * top;          /* by instruction: whether it is an LT not made, as SELs go
                               by the top bits (see _slp_top_tests), or NULL */
    uint8_t * gather;       /* by instruction: its part in a vector put together
                               from scalars (see _slp_gathers), or NULL */
    uint8_t * lane;         /* value of p -> whether it is a limb that is loaded and
                               only goes into lanes: in an xmm register then */
    uint8_t * half;         /* the same as top, of products of halves (_slp_half_products) */
}
x86_isel_struct;

static uint32_t * _pairs_in(x86_isel_struct * o, slp_val in, const slp_val * s, slong nr);
static void _pairs_set(x86_isel_struct * o, slp_val r, slp_val in, const uint32_t * c, slong nr);

/* Helpers *******************************************************************/

static uint32_t
_gpr(x86_isel_struct * o)
{
    return _slp_mir_vreg(o->m, SLP_RC_GPR);
}

static uint32_t
_fpr(x86_isel_struct * o)
{
    uint32_t r = _slp_mir_vreg(o->m, SLP_RC_FPR);

    if (o->vec != 0)
        o->m->vreg[r].flags = SLP_VREG_WIDE;
    return r;
}

/* A new register of a vector. */
static uint32_t
_vec(x86_isel_struct * o)
{
    uint32_t r = _slp_mir_vreg(o->m, SLP_RC_FPR);

    o->m->vreg[r].flags = SLP_VREG_WIDE;
    return r;
}

/* x if v of p, a float, is the NEG of x, with *neg flipped; else v. */
static slp_val
_unneg(const x86_isel_struct * o, slp_val v, int * neg)
{
    slp_val_info_srcptr info = o->p->vals + v;

    if (info->kind != SLP_VAL_INS || o->p->ins[info->aux].op != SLP_OP_NEG)
        return v;
    *neg ^= 1;
    return o->p->ins[info->aux].in[0];
}

/* Whether v of p is a float (a double, or one of single precision), or a limb
 * that is in an xmm register as one. */
static int
_isf(const x86_isel_struct * o, slp_val v)
{
    return (o->fl && o->p->vals[v].type == SLP_MAIN) || o->lane[v];
}

/* A new register for v of p (not for flags). */
static uint32_t
_new(x86_isel_struct * o, slp_val v)
{
    int wide = (o->p->vals[v].lanes > 1);
    uint32_t r = _slp_mir_vreg(o->m, (wide || _isf(o, v)) ? SLP_RC_FPR : SLP_RC_GPR);

    if (wide)
        o->m->vreg[r].flags = SLP_VREG_WIDE;
    return r;
}

/* A new register of the class of the register g. */
static uint32_t
_like(x86_isel_struct * o, uint32_t g)
{
    uint32_t r = _slp_mir_vreg(o->m, o->m->vreg[g].cls);

    o->m->vreg[r].flags = o->m->vreg[g].flags & SLP_VREG_WIDE;
    return r;
}

/* A GPR pinned to register r. */
static uint32_t
_pin(x86_isel_struct * o, unsigned r)
{
    uint32_t v = _gpr(o);

    /* (another value in rdx ends the one there) */
    if (r == X86_RDX)
        o->rdx_val = SLP_NONE;

    o->m->vreg[v].reg = (uint8_t) r;
    return v;
}

/* New flags, that are condition cc (or SLP_NOCC). */
static uint32_t
_flags(x86_isel_struct * o, int cc)
{
    uint32_t f = _slp_mir_vreg(o->m, SLP_RC_FLAGS);

    o->m->vreg[f].cc = (uint8_t) cc;
    return f;
}

/* (an op on floats, or lanes of 32 bits, is of their precision, and on vectors
   if o->vec) */
static slp_mins_ptr
_op(x86_isel_struct * o, unsigned op, slong nr_def, slong nr_use, const uint32_t * opnd)
{
    slp_mins_ptr x = _slp_mir_add(o->m, op, nr_def, nr_use, opnd);

    x->single = (o->single && op >= X86M_VADDSD && op < X86M_END);
    x->vec = (op >= X86M_VADDSD) ? (uint8_t) o->vec : 0;
    return x;
}

#define OPS(...) ((const uint32_t []) { __VA_ARGS__ })

/* Whether v of p is a constant; its word is then set. */
static int
_const(const x86_isel_struct * o, slp_val v, uint64_t * w)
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

/* The bits of a float, all set. */
static uint64_t
_fones(const x86_isel_struct * o)
{
    return o->single ? UINT32_MAX : UINT64_MAX;
}

static int
_fits32(int64_t c)
{
    return c >= INT32_MIN && c <= INT32_MAX;
}

/* Sets the last instruction made to the operand size of 32 bits, if w is
 * 32 (the width of the limbs it is of, else 0). */
static void
_w32(x86_isel_struct * o, int w)
{
    if (w == 32)
        o->m->ins[o->m->nr_ins - 1].width = 32;
}

/* d made a limb of o->limb bits, of 8 or 16 (by movzx, which is not tied
 * and leaves the flags): for the result of an op of 64 bits that may
 * leave them; else d. */
static uint32_t
_wrap(x86_isel_struct * o, uint32_t d)
{
    uint32_t e;

    if (o->limb != 8 && o->limb != 16)
        return d;
    e = _gpr(o);
    _op(o, X86M_MOVZX, 1, 1, OPS(e, d))->width = o->limb;
    return e;
}

/* Whether v of p is a constant that is a 32-bit immediate (sign-extended);
 * it is then set. */
static int
_imm(const x86_isel_struct * o, slp_val v, int64_t * c)
{
    uint64_t w;

    if (!_const(o, v, &w) || !_fits32((int64_t) w))
        return 0;
    *c = (int64_t) w;
    return 1;
}

/* A register made equal to w. */
static uint32_t
_make(x86_isel_struct * o, uint64_t w)
{
    uint32_t r = _gpr(o);

    _op(o, X86M_MOVI, 1, 0, OPS(r))->imm = (int64_t) w;
    return r;
}

/* The bits of the sign of a float. */
static uint64_t
_fsign(const x86_isel_struct * o)
{
    return o->single ? UINT64_C(1) << 31 : UINT64_C(1) << 63;
}

/* An xmm register made equal to the float with bits w: +0, the sign bit,
 * all bits but it and all bits by ops of their own, others through a GPR.  (Of a
 * float, the bits above its 32 are not set alike, and are never read.)  With
 * o->vec, a vector of them. */
static uint32_t
_makef(x86_isel_struct * o, uint64_t w)
{
    uint32_t r = _fpr(o);

    if (w == 0)
        _op(o, X86M_VZERO, 1, 0, OPS(r));
    else if (w == _fsign(o))
        _op(o, X86M_VSIGN, 1, 0, OPS(r));
    else if (w == _fsign(o) - 1)
        _op(o, X86M_VNOSIGN, 1, 0, OPS(r));
    else if (w == _fones(o))
        _op(o, X86M_VONES, 1, 0, OPS(r));
    else
    {
        int vec = o->vec;
        uint32_t t;

        o->vec = 0;
        t = _fpr(o);
        _op(o, X86M_VMOVQ_XR, 1, 1, OPS(t, _make(o, w)));
        o->vec = vec;
        if (vec == 0)
            return t;
        _op(o, X86M_VBCAST, 1, 1, OPS(r, t));
    }
    return r;
}

/* The bits of the float 2^k, for -1022 <= k <= 1023 for a double,
 * -126 <= k <= 127 for a float. */
static uint64_t
_pow2(const x86_isel_struct * o, int k)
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
_in_flags(const x86_isel_struct * o, slp_val v)
{
    return o->map[v] != SLP_NONE && o->m->vreg[o->map[v]].cls == SLP_RC_FLAGS;
}

/* The condition that is v of p, in flags. */
static int
_cc(const x86_isel_struct * o, slp_val v)
{
    int cc = o->m->vreg[o->map[v]].cc;

    return o->inv[v] ? (cc ^ 1) : cc;
}

/* The register of v of p (made by setcc, if v is in flags). */
static uint32_t
_get(x86_isel_struct * o, slp_val v)
{
    uint64_t w;

    if (_const(o, v, &w))
        return _isf(o, v) ? _makef(o, w) : _make(o, w);

    FLINT_ASSERT(o->map[v] != SLP_NONE);
    if (_in_flags(o, v))
    {
        uint32_t d = _gpr(o);

        _op(o, X86M_SETCC, 1, 1, OPS(d, o->map[v]))->cc = _cc(o, v);
        return d;
    }
    if (o->inv[v])
    {
        /* (a mask) */
        int vec = o->vec;
        uint32_t d;

        o->vec = o->bytes;
        d = _fpr(o);
        _op(o, X86M_VXORPD, 1, 2, OPS(d, o->map[v], _makef(o, _fones(o))));
        o->vec = vec;
        return d;
    }
    return o->map[v];
}

/* A copy of g, in register r unless that is SLP_NOREG: for an operand
 * that is written, or must be in r. */
static uint32_t
_copy(x86_isel_struct * o, uint32_t g, unsigned r)
{
    uint32_t t = (r == SLP_NOREG) ? _like(o, g) : _pin(o, r);

    _op(o, SLP_MIR_COPY, 1, 1, OPS(t, g));
    return t;
}

/* Whether, for a commutative op on v and w of p, w should be the operand
 * that is copied and written: if v is a load used only there, which
 * _slp_x86_fold may then take into the op, and w is not; or, neither being
 * such a load, if w is used only there and v elsewhere too (as the zero
 * that the rows of a product share), so that the copy of w, which then
 * dies, may be the register of w itself. */
static int
_load_once(const x86_isel_struct * o, slp_val v)
{
    slp_val_info_srcptr info = o->p->vals + v;

    return info->kind == SLP_VAL_INS && o->p->ins[info->aux].op == SLP_OP_LOAD
        && o->nr_use[v] == 1;
}

static int
_swap(const x86_isel_struct * o, slp_val v, slp_val w)
{
    if (_load_once(o, v) || _load_once(o, w))
        return _load_once(o, v) && !_load_once(o, w);
    return o->nr_use[w] == 1 && o->nr_use[v] > 1;
}

/* d = op a (tied), with a copied */
static uint32_t
_unary(x86_isel_struct * o, unsigned op, uint32_t a)
{
    uint32_t t = _copy(o, a, SLP_NOREG), d = _gpr(o);

    _op(o, op, 1, 1, OPS(d, t));
    return d;
}

/* d = op a, imm (tied), with a copied */
static uint32_t
_unary_imm(x86_isel_struct * o, unsigned op, uint32_t a, int64_t imm)
{
    uint32_t t = _copy(o, a, SLP_NOREG), d = _gpr(o);

    _op(o, op, 1, 1, OPS(d, t))->imm = imm;
    return d;
}

/* d = op a, b (tied), with a copied */
static uint32_t
_binary(x86_isel_struct * o, unsigned op, uint32_t a, uint32_t b)
{
    uint32_t t = _copy(o, a, SLP_NOREG), d = _gpr(o);

    _op(o, op, 1, 2, OPS(d, t, b));
    return d;
}

/* Flags whose condition cc is the CARRY value v of p. */
static uint32_t
_flags_as(x86_isel_struct * o, slp_val v, int cc)
{
    uint64_t w;
    uint32_t f;

    if (_in_flags(o, v) && _cc(o, v) == cc)
        return o->map[v];
    if (_const(o, v, &w) && w == 0 && (cc == X86_B || cc == X86_O))
    {
        /* clc, which writes CF alone; test, which clears OF */
        f = _flags(o, cc);
        if (cc == X86_B)
            _op(o, X86M_CLC, 1, 0, OPS(f));
        else
        {
            uint32_t z = _make(o, 0);

            _op(o, X86M_TEST, 1, 2, OPS(f, z, z));
        }
        return f;
    }
    return o->B->test(o->m, _get(o, v), cc);
}

/* Flags with a condition *cc that is the CARRY value v of p. */
static uint32_t
_cond(x86_isel_struct * o, slp_val v, int * cc)
{
    if (_in_flags(o, v))
    {
        *cc = _cc(o, v);
        return o->map[v];
    }

    *cc = X86_NE;
    return o->B->test(o->m, _get(o, v), X86_NE);
}

/* Sets v of p to the register (or flags) f. */
static void
_set(x86_isel_struct * o, slp_val v, uint32_t f)
{
    o->map[v] = f;
    o->inv[v] = 0;
}

/* Flags from comparing the register ra with b of p, as condition cc. */
static uint32_t
_cmp_reg(x86_isel_struct * o, uint32_t ra, slp_val b, int cc)
{
    uint32_t f;
    int64_t c;

    if (_imm(o, b, &c))
    {
        f = _flags(o, cc);
        _op(o, X86M_CMPI, 1, 1, OPS(f, ra))->imm = c;
    }
    else
    {
        uint32_t rb = _get(o, b);

        f = _flags(o, cc);
        _op(o, X86M_CMP, 1, 2, OPS(f, ra, rb));
    }
    return f;
}

/* Flags from comparing a with b of p, as condition cc. */
static uint32_t
_cmp(x86_isel_struct * o, slp_val a, slp_val b, int cc)
{
    return _cmp_reg(o, _get(o, a), b, cc);
}

/* d = 2^s a + b (b may be SLP_NONE, for 0) by lea, which writes no flags,
 * for s < 4. */
static uint32_t
_lea_scaled(x86_isel_struct * o, uint32_t a, unsigned s, uint32_t b)
{
    uint32_t d = _gpr(o);

    if (b != SLP_NONE)
        _op(o, X86M_LEAX, 1, 2, OPS(d, b, a))->aux = s;
    else if (s == 1)
        _op(o, X86M_LEAX, 1, 2, OPS(d, a, a));
    else
        _op(o, X86M_LEAS, 1, 1, OPS(d, a))->aux = s;
    return d;
}

/* The inverse of a, odd, modulo 2^w for limbs of width w (of any): x = 3a
 * xor 2 is right modulo 2^5, and with a x = 1 - y, x (1 + y) is right to
 * twice as many bits, and leaves y^2 for y. */
static uint32_t
_inv(x86_isel_struct * o, uint32_t a)
{
    uint32_t x = _unary_imm(o, X86M_XORI, _lea_scaled(o, a, 1, a), 2), y, t;
    int bits;

    t = _unary(o, X86M_NEG, _binary(o, X86M_IMUL, x, a));
    y = _gpr(o);
    _op(o, X86M_LEA, 1, 1, OPS(y, t))->imm = 1;

    for (bits = 5; bits < o->limb; bits *= 2)
    {
        if (bits > 5)
            y = _binary(o, X86M_IMUL, y, y);
        t = _binary(o, X86M_IMUL, y, x);
        x = _lea_scaled(o, t, 0, x);
        _w32(o, o->limb);
    }
    return _wrap(o, x);
}

/* r = a << n or a >> n (arithmetic for a signed shift down) of p, for a
 * limb of w bits (counts from w on give 0) or a Z64 (w 0, counts below 64).
 * A limb of 32 bits is shifted up by ops of 32 bits, one of 8 or 16 by
 * ops of 64, then wrapped; shifts down are of 64 bits. */
static uint32_t
_shift(x86_isel_struct * o, slp_val a, slp_val n, int down, int w)
{
    unsigned op;
    uint32_t r, ra = _get(o, a), rn, f, z, t;
    uint64_t c;
    int s = down ? 0 : w;

    if (_const(o, n, &c))
    {
        if (c >= (w ? (uint64_t) w : 64))
            return _make(o, 0);
        if (c == 0)
            return ra;
        if (!down && c < 4)
            r = _lea_scaled(o, ra, c, SLP_NONE);
        else
        {
            op = !down ? X86M_SHLI : w ? X86M_SHRI : X86M_SARI;
            r = _unary_imm(o, op, ra, (int64_t) c);
        }
        _w32(o, s);
        return (s == 0) ? r : _wrap(o, r);
    }

    rn = _get(o, n);
    if (o->features & SLP_X86_BMI2)
    {
        r = _gpr(o);
        op = !down ? X86M_SHLX : w ? X86M_SHRX : X86M_SARX;
        _op(o, op, 1, 2, OPS(r, ra, rn));
    }
    else
    {
        t = _copy(o, ra, SLP_NOREG);
        r = _gpr(o);
        op = !down ? X86M_SHL : w ? X86M_SHR : X86M_SAR;
        _op(o, op, 1, 2, OPS(r, t, _copy(o, rn, X86_RCX)));
    }
    _w32(o, s);
    if (!w)
        return r;
    if (!down)
        r = _wrap(o, r);

    /* the machine takes the count modulo 32 or 64 */
    z = _make(o, 0);
    f = _flags(o, SLP_NOCC);
    _op(o, X86M_CMPI, 1, 1, OPS(f, rn))->imm = w;
    t = _copy(o, r, SLP_NOREG);
    r = _gpr(o);
    _op(o, X86M_CMOV, 1, 3, OPS(r, t, z, f))->cc = X86_AE;
    return r;
}

typedef struct
{
    slong run;
    slp_val a, b, out;
    int hi;
}
x86_half_struct;

static int
_half_cmp(const void * x, const void * y)
{
    const x86_half_struct * u = x, * v = y;

    if (u->run != v->run)
        return (u->run > v->run) - (u->run < v->run);
    if (u->a != v->a)
        return (u->a > v->a) - (u->a < v->a);
    if (u->b != v->b)
        return (u->b > v->b) - (u->b < v->b);
    return u->hi - v->hi;
}

/* Sets o->twin: of the low half (MUL, MULLO) and the high half (MULHI) of
 * the product of the same values in one straight run of p, each to the
 * other, so that both are made by one mulx (or mul), at the first, as the
 * columns pass splits products into halves in different columns (which
 * would else be made by imul, clobbering the flags, and mulx), by a small
 * constant too. */
static void
_twins(x86_isel_struct * o)
{
    slp_srcptr p = o->p;
    x86_half_struct * h;
    slong ix, k, j, n = 0, run = 0;

    o->twin = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    for (k = 0; k < p->nr_vals; k++)
        o->twin[k] = SLP_NONE;
    if (o->limb != 0 && o->limb < 64)
        return;
    h = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_ins, 1) * sizeof(x86_half_struct));
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr x = p->ins + ix;

        if (x->op <= SLP_OP_FI)
            run++;
        else if ((x->op == SLP_OP_MUL || x->op == SLP_OP_MULLO || x->op == SLP_OP_MULHI)
                 && p->vals[x->out0].lanes == 1)
        {
            h[n].run = run;
            h[n].a = FLINT_MIN(x->in[0], x->in[1]);
            h[n].b = FLINT_MAX(x->in[0], x->in[1]);
            h[n].out = x->out0;
            h[n++].hi = (x->op == SLP_OP_MULHI);
        }
    }
    qsort(h, n, sizeof(x86_half_struct), _half_cmp);
    for (k = 0; k < n; k = j)
    {
        for (j = k + 1; j < n && h[j].run == h[k].run && h[j].a == h[k].a && h[j].b == h[k].b; j++)
            ;
        if (!h[k].hi && h[j - 1].hi)
        {
            o->twin[h[k].out] = h[j - 1].out;
            o->twin[h[j - 1].out] = h[k].out;
        }
    }
}

/* Sets o->start, with ADX: of an ADC of p whose carry in is 0, that starts
 * a chain (of the ADCs each taking the carry of the one before) while the
 * carry of another, started by an ADC whose carry in is 0 too, is still to
 * be used, in one straight run, to START_OVER, as the chain is to be kept
 * in OF, by adox, and of the ADC starting the other to START_BOTH, as it
 * is to clear OF (by test) and then CF (by clc, which leaves OF), to take
 * the carry in from, and keep the carry in CF, by adcx (as columns makes
 * two chains at once for such a target). */
#define START_OVER 1
#define START_BOTH 2

static const uint32_t * _slots(slp_srcptr p, slp_ins_srcptr ins);

static void
_starts(x86_isel_struct * o)
{
    slp_srcptr p = o->p;
    slong * chain, * end, ix, k, cf = -1, of = -1;
    uint64_t w;

    o->start = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_ins, 1));
    memset(o->start, 0, p->nr_ins);
    if (!(o->features & SLP_X86_ADX) || (o->limb != 0 && o->limb < 64))
        return;
    chain = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    end = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_ins, 1) * sizeof(slong));

    /* the chain of each ADC (the instruction starting it, or -1), and
       the last instruction using the carry of each chain */
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr x = p->ins + ix;
        const uint32_t * s = _slots(p, x);

        chain[ix] = -1;
        end[ix] = ix;
        for (k = 0; k < x->nr_in && x->op > SLP_OP_FI; k++)
        {
            slp_val v = s[k];
            slong d;

            if (v == SLP_NONE || v >= (slp_val) p->nr_vals || p->vals[v].kind != SLP_VAL_INS)
                continue;
            d = p->vals[v].aux;
            if (p->ins[d].op == SLP_OP_ADC && v == p->ins[d].out0 + 1 && chain[d] >= 0)
            {
                end[chain[d]] = FLINT_MAX(end[chain[d]], ix);
                if (x->op == SLP_OP_ADC && k == 2)
                    chain[ix] = chain[d];
            }
        }
        if (x->op == SLP_OP_ADC && p->vals[x->out0].lanes == 1 && chain[ix] < 0 && _const(o, s[2], &w) && w == 0)
            chain[ix] = ix;
    }

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (p->ins[ix].op <= SLP_OP_FI)
            cf = of = -1;
        if (cf >= 0 && end[cf] <= ix)
            cf = -1;
        if (of >= 0 && end[of] <= ix)
            of = -1;
        if (chain[ix] != ix)
            continue;
        if (cf < 0)
            cf = ix;
        else if (of < 0 && o->start[cf] == 0)
        {
            o->start[cf] = START_BOTH;
            o->start[ix] = START_OVER;
            of = ix;
        }
    }
}

/* The number of products by mulx (MULFULL, MULHI) of p right after the
 * instruction being selected, up to 16 and before any control op, that
 * use v, up to the first that does not. */
static slong
_mul_run(const x86_isel_struct * o, slp_val v)
{
    slong ix, r = 0;

    for (ix = o->ix + 1; ix < o->p->nr_ins && r < 16; ix++)
    {
        slp_ins_srcptr x = o->p->ins + ix;

        if (x->op <= SLP_OP_FI)
            break;
        if ((x->op != SLP_OP_MULFULL && x->op != SLP_OP_MULHI) || o->p->vals[x->out0].lanes > 1)
            continue;
        if (x->in[0] != v && x->in[1] != v)
            break;
        r++;
    }
    return r;
}

/* The full product of a and b of p, as (lo, hi), by mulx where there is
 * BMI2, else by mul. */
static void
_mulfull(x86_isel_struct * o, uint32_t * lo, uint32_t * hi, slp_val a, slp_val b)
{
    uint32_t ra, rb;

    if (o->features & SLP_X86_BMI2)
    {
        /* one in rdx: that already there, or else that used by more of the
           mulx right after (as a row of a product: b[i] for b[i] a[j],
           b[i] a[j + 1], ..., where a[j] is in more mulx to come, of the
           rows after, but not the next), or else by more mulx to come
           (which keep it there, as nothing else is put there) */
        if (o->rdx_val != a && o->rdx_val != b)
        {
            slong ra_run = _mul_run(o, a), rb_run = _mul_run(o, b);

            if (rb_run > ra_run || (rb_run == ra_run && o->nr_mul[b] > o->nr_mul[a]))
                FLINT_SWAP(slp_val, a, b);
        }
        else if (o->rdx_val == b)
            FLINT_SWAP(slp_val, a, b);
        o->nr_mul[a]--;
        o->nr_mul[b] -= (b != a);
        if (o->rdx_val != a)
        {
            ra = _copy(o, _get(o, a), X86_RDX);
            o->rdx_val = a;
            o->rdx_reg = ra;
        }
        else
            ra = o->rdx_reg;
        rb = (b == a) ? ra : _get(o, b);

        *hi = _gpr(o);
        *lo = _gpr(o);
        _op(o, X86M_MULX, 2, 2, OPS(*hi, *lo, ra, rb));
    }
    else
    {
        uint32_t t, l, h;

        ra = _get(o, a);
        rb = (b == a) ? ra : _get(o, b);
        t = _copy(o, ra, X86_RAX);
        l = _pin(o, X86_RAX);
        h = _pin(o, X86_RDX);
        _op(o, X86M_MUL, 2, 2, OPS(l, h, t, rb));
        *lo = _copy(o, l, SLP_NOREG);
        *hi = _copy(o, h, SLP_NOREG);
    }
}

/* (q, r) = (hi 2^64 + lo) / d of p, for d normalised, hi < d and v =
 * n_preinvert_limb(d): Moller and Granlund, Improved division by invariant
 * integers, algorithm 4, with cmov and sbb for its two corrections. */
static void
_udivrem_2by1(x86_isel_struct * o, uint32_t * q, uint32_t * r,
        slp_val hi, slp_val lo, slp_val d, slp_val v)
{
    uint32_t rlo = _get(o, lo), rd = _get(o, d), rhi = _get(o, hi), ones = _make(o, UWORD_MAX);
    uint32_t p0, p1, q0 = _gpr(o), q1 = _gpr(o), q2 = _gpr(o), q3 = _gpr(o);
    uint32_t r0, r1, r2 = _gpr(o), r3 = _gpr(o);
    uint32_t c = _flags(o, X86_B), f = _flags(o, SLP_NOCC), g = _flags(o, X86_B);

    /* (q1, q0) = v hi + (hi, lo) */
    _mulfull(o, &p0, &p1, v, hi);
    _op(o, X86M_ADDS, 2, 2, OPS(q0, c, _copy(o, p0, SLP_NOREG), rlo));
    _op(o, X86M_ADC, 1, 3, OPS(q1, _copy(o, p1, SLP_NOREG), rhi, c));

    /* q1 + 1, unless the remainder it leaves is above q0: then q1 */
    _op(o, X86M_LEA, 1, 1, OPS(q2, q1))->imm = 1;
    r0 = _binary(o, X86M_SUB, rlo, _binary(o, X86M_IMUL, q2, rd));
    r1 = _lea_scaled(o, r0, 0, rd);
    _op(o, X86M_CMP, 1, 2, OPS(f, r0, q0));
    _op(o, X86M_CMOV, 1, 3, OPS(q3, _copy(o, q2, SLP_NOREG), q1, f))->cc = X86_A;
    _op(o, X86M_CMOV, 1, 3, OPS(r2, _copy(o, r0, SLP_NOREG), r1, f))->cc = X86_A;

    /* and one more (rarely) if the remainder is not below d: q3 + 1 - g */
    _op(o, X86M_SUBS, 2, 2, OPS(r3, g, _copy(o, r2, SLP_NOREG), rd));
    *q = _gpr(o);
    *r = _gpr(o);
    _op(o, X86M_SBB, 1, 3, OPS(*q, _copy(o, q3, SLP_NOREG), ones, g));
    _op(o, X86M_CMOV, 1, 3, OPS(*r, _copy(o, r3, SLP_NOREG), r2, g))->cc = X86_B;
}

/* (q, r) of a / d, unsigned or signed, by div or idiv. */
static void
_div(x86_isel_struct * o, uint32_t * q, uint32_t * r, uint32_t a, uint32_t d, int sign)
{
    uint32_t z = sign ? SLP_NONE : _make(o, 0);
    uint32_t t = _copy(o, a, X86_RAX), h, qq = _pin(o, X86_RAX), rr = _pin(o, X86_RDX);

    if (sign)
    {
        h = _pin(o, X86_RDX);
        _op(o, X86M_CQO, 1, 1, OPS(h, t));
    }
    else
        h = _copy(o, z, X86_RDX);

    _op(o, sign ? X86M_IDIV : X86M_DIV, 2, 3, OPS(qq, rr, t, h, d));
    *q = _copy(o, qq, SLP_NOREG);
    *r = _copy(o, rr, SLP_NOREG);
}

/* The operand slots of ins of p. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Flags in CF alone that are the CARRY value v of p, in the register g
 * (or SLP_NONE, if v is a constant), made writing CF alone: clc, or -1 + g
 * by adcx (with g made, if v is the constant 1, by mov, which leaves the
 * flags). */
static uint32_t
_carry_alone(x86_isel_struct * o, slp_val v, uint32_t g)
{
    uint32_t f0, f, t, d;
    uint64_t w;

    if (_const(o, v, &w) && w == 0)
        return _flags_as(o, v, X86_B);
    if (g == SLP_NONE)
        g = _get(o, v);
    t = _make(o, UWORD_MAX);
    f0 = _flags(o, X86_B);
    _op(o, X86M_CLC, 1, 0, OPS(f0));
    d = _gpr(o);
    f = _flags(o, X86_B);
    _op(o, X86M_ADCX, 2, 3, OPS(d, f, t, g, f0));
    return f;
}

/* Copies the n values src of p to the registers dst, and the register
 * src1 to dst1 if dst1 is not SLP_NONE, in parallel.  Flags in dst get
 * their condition.  With fresh, flags in dst, of which one may be in OF,
 * are made anew from registers (as into a loop carrying a value in OF,
 * where flags made before may have been moved by _slp_flags, which would
 * make them again before the copy one at a time, each ending the other):
 * the one in OF first, as what makes it writes all flags, and then the
 * one in CF, writing CF alone. */
static void
_copy_in(x86_isel_struct * o, const uint32_t * dst, const slp_val * src, slong n,
        uint32_t dst1, uint32_t src1, int fresh)
{
    slong k, j, m = n + (dst1 != SLP_NONE), flags;
    uint32_t * opnd;

    if (m == 0)
        return;

    opnd = _slp_arena_alloc(o->a, 2 * m * sizeof(uint32_t));
    for (k = 0; k < n; k++)
    {
        opnd[k] = dst[k];
        if (o->from2 != NULL && o->from2[k] != SLP_NONE)
            opnd[m + k] = o->from2[k];
        else if (o->m->vreg[dst[k]].cls == SLP_RC_FPR)
            opnd[m + k] = _get(o, src[k]);
        else if (o->m->vreg[dst[k]].cls == SLP_RC_GPR)
        {
            slong i;

            /* (a value in the flags is set in its register itself, if no
               other is copied from that) */
            for (i = 0; i < n && (i == k || o->map[src[i]] != dst[k]); i++)
                ;
            if (_in_flags(o, src[k]) && i == n && (dst1 == SLP_NONE || src1 != dst[k]))
            {
                _op(o, X86M_SETCC, 1, 1, OPS(dst[k], o->map[src[k]]))->cc = _cc(o, src[k]);
                opnd[m + k] = dst[k];
            }
            else
                opnd[m + k] = _get(o, src[k]);
        }
    }
    /* (after the setccs, which read flags a test would write) */
    if (fresh)
    {
        uint64_t w;

        for (k = 0; k < n; k++)
            if (o->m->vreg[dst[k]].cls == SLP_RC_FLAGS)
                opnd[m + k] = _const(o, src[k], &w) ? SLP_NONE : _get(o, src[k]);
        for (k = 0; k < n; k++)
            if (o->m->vreg[dst[k]].cls == SLP_RC_FLAGS && o->m->vreg[dst[k]].cc == X86_O)
                opnd[m + k] = (opnd[m + k] == SLP_NONE) ? _flags_as(o, src[k], X86_O)
                                                        : o->B->test(o->m, opnd[m + k], X86_O);
        for (k = 0; k < n; k++)
            if (o->m->vreg[dst[k]].cls == SLP_RC_FLAGS && o->m->vreg[dst[k]].cc != X86_O)
            {
                FLINT_ASSERT(o->m->vreg[dst[k]].cc == X86_B);
                opnd[m + k] = _carry_alone(o, src[k], opnd[m + k]);
            }
    }
    else
        for (k = 0; k < n; k++)
            if (o->m->vreg[dst[k]].cls == SLP_RC_FLAGS)
                opnd[m + k] = _flags_as(o, src[k], o->m->vreg[dst[k]].cc);
    if (dst1 != SLP_NONE)
    {
        opnd[n] = dst1;
        opnd[m + n] = src1;
    }

    /* (without copies to themselves, and with flags but one copied apart,
       as an instruction defines flags once) */
    for (k = j = 0, flags = 0; k < m; k++)
        if (opnd[k] != opnd[m + k])
        {
            if (o->m->vreg[opnd[k]].cls == SLP_RC_FLAGS && flags++ != 0)
            {
                _op(o, SLP_MIR_COPY, 1, 1, OPS(opnd[k], opnd[m + k]));
                continue;
            }
            opnd[j] = opnd[k];
            opnd[m + j++] = opnd[m + k];
        }
    if (j == 0)
        return;
    for (k = 0; k < j; k++)
        opnd[j + k] = opnd[m + k];

    _op(o, SLP_MIR_COPY, j, j, opnd);
}

/* New registers for the n values s of p */
static uint32_t *
_regs(x86_isel_struct * o, const slp_val * s, slong n)
{
    uint32_t * r = _slp_arena_alloc(o->a, FLINT_MAX(n, 1) * sizeof(uint32_t));
    slong k;

    for (k = 0; k < n; k++)
        r[k] = _new(o, s[k]);
    return r;
}

static void
_label(x86_isel_struct * o, uint32_t l)
{
    _op(o, SLP_MIR_LABEL, 0, 0, NULL)->aux = l;
}

static void
_jcc(x86_isel_struct * o, uint32_t f, int cc, uint32_t l)
{
    slp_mins_ptr x = _op(o, X86M_JCC, 0, 1, OPS(f));

    x->cc = cc;
    x->aux = l;
}

/* Flags whose condition E is that the register g is 0. */
static uint32_t
_zero(x86_isel_struct * o, uint32_t g)
{
    uint32_t f = _flags(o, X86_E);

    _op(o, X86M_TEST, 1, 2, OPS(f, g, g));
    return f;
}

/* The registers of the nr carried values of the loop whose index is r of
 * p: the first value carried into ADC or SBB is in flags (and B->flags is
 * set), as CF, and with ADX the next carried only into ADC in OF too (and
 * B->over is set); the others are in registers. */
static uint32_t *
_carried(x86_isel_struct * o, x86_block_struct * B, slp_val r, slong nr)
{
    uint32_t * c = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    slong k;

    B->flags = B->over = 0;
    for (k = 0; k < nr; k++)
        if (!B->flags && o->cin[r + 1 + k])
        {
            c[k] = _flags(o, X86_B);
            B->flags = 1;
        }
        else if (B->flags && !B->over && o->cin[r + 1 + k] == 1 && (o->features & SLP_X86_ADX))
        {
            c[k] = _flags(o, X86_O);
            B->over = 1;
        }
        else
            c[k] = _new(o, r + 1 + k);
    return c;
}

/* Whether no operand of the MIR instructions from ix on is pinned to r. */
static int
_free_from(const x86_isel_struct * o, slong ix, unsigned r)
{
    const slp_mir_struct * m = o->m;
    slong j;

    for ( ; ix < m->nr_ins; ix++)
        for (j = 0; j < m->ins[ix].nr_def + m->ins[ix].nr_use; j++)
            if (m->vreg[m->opnd[m->ins[ix].opnd + j]].cls == SLP_RC_GPR
                    && m->vreg[m->opnd[m->ins[ix].opnd + j]].reg == r)
                return 0;
    return 1;
}

/* Whether register g is one of the nr in x. */
static int
_among(uint32_t g, const uint32_t * x, slong nr)
{
    slong k;

    for (k = 0; k < nr; k++)
        if (x[k] == g)
            return 1;
    return 0;
}

/* If the body of the loop B, made so far, copies into rdx one value v
 * alone, for mulx, and pins nothing else to rdx, v made before the loop
 * (not defined in the body, and not one of the nr registers x that the end
 * of the loop writes), v is copied into rdx once, before the loop, and kept
 * there over it, the copies in the body then left unused. */
static void
_hoist_rdx(x86_isel_struct * o, x86_block_struct * B, const uint32_t * x, slong nr)
{
    slp_mir_ptr m = o->m;
    uint32_t v = SLP_NONE, r, * t;
    slong nt = 0, ix, j, n = m->nr_ins;
    slp_mins_struct y;

    t = _slp_arena_alloc(o->a, FLINT_MAX(n - B->top, 1) * sizeof(uint32_t));
    for (ix = B->top; ix < n; ix++)
    {
        const slp_mins_struct * z = m->ins + ix;
        const uint32_t * op = m->opnd + z->opnd;

        for (j = 0; j < z->nr_def; j++)
            if (op[j] == v)
                return;
        if (z->op == SLP_MIR_COPY && z->nr_def == 1 && m->vreg[op[0]].reg == X86_RDX)
        {
            if (v != SLP_NONE && op[1] != v)
                return;
            v = op[1];
            t[nt++] = op[0];
        }
    }
    if (v == SLP_NONE || m->vreg[v].reg != SLP_NOREG || _among(v, x, nr))
        return;
    for (ix = B->top; ix < n; ix++)
    {
        const slp_mins_struct * z = m->ins + ix;
        const uint32_t * op = m->opnd + z->opnd;

        for (j = 0; j < z->nr_def + z->nr_use; j++)
            if (op[j] == v && j < z->nr_def)
                return;
            else if (m->vreg[op[j]].cls == SLP_RC_GPR && m->vreg[op[j]].reg == X86_RDX
                     && !_among(op[j], t, nt))
                return;
    }

    /* r = copy v before the loop, at pre */
    r = _pin(o, X86_RDX);
    _op(o, SLP_MIR_COPY, 1, 1, OPS(r, v));
    y = m->ins[n];
    memmove(m->ins + B->pre + 1, m->ins + B->pre, (n - B->pre) * sizeof(slp_mins_struct));
    m->ins[B->pre] = y;
    B->top++;
    B->seg++;
    if (B->from >= B->pre)
        B->from++;

    for (ix = B->top; ix <= n; ix++)
    {
        const slp_mins_struct * z = m->ins + ix;

        for (j = z->nr_def; j < z->nr_def + z->nr_use; j++)
            if (_among(m->opnd[z->opnd + j], t, nt))
                m->opnd[z->opnd + j] = r;
    }
}

/* Whether the body of the loop B, made so far, has a mulx. */
static int
_has_mulx(const x86_isel_struct * o, const x86_block_struct * B)
{
    slong ix;

    for (ix = B->top; ix < o->m->nr_ins; ix++)
        if (o->m->ins[ix].op == X86M_MULX)
            return 1;
    return 0;
}

/* The end of a loop that counts down in cnt, to head: by dec, jnz, or with
 * a value in OF, which dec writes, by lea rcx, [cnt - 1]; jrcxz; jmp,
 * where cnt is pinned to rcx over the loop if nothing else in it is (else
 * it is copied there).  So too where its carry is made by adcx (see
 * _slp_x86_adcx_by_mulx), which writes CF alone: dec, writing the other
 * flags, would then be merged with each adcx (on Zen 4, 1.41 ticks a limb
 * for mul_1, against 1.20 with jrcxz). */
static void
_count_down(x86_isel_struct * o, x86_block_struct * B)
{
    uint32_t f, t;
    int jr = B->over || (_slp_x86_adcx_by_mulx(o->m) && _has_mulx(o, B));

    if (jr && _free_from(o, B->from, X86_RCX))
    {
        o->m->vreg[B->cnt].reg = X86_RCX;
        _op(o, X86M_LEA, 1, 1, OPS(B->cnt, B->cnt))->imm = -1;
        _op(o, X86M_JRCXNZ, 0, 1, OPS(B->cnt))->aux = B->head;
    }
    else if (jr)
    {
        t = _pin(o, X86_RCX);
        _op(o, X86M_LEA, 1, 1, OPS(t, B->cnt))->imm = -1;
        _op(o, SLP_MIR_COPY, 1, 1, OPS(B->cnt, t));
        _op(o, X86M_JRCXNZ, 0, 1, OPS(t))->aux = B->head;
    }
    else
    {
        f = _flags(o, X86_NE);
        _op(o, X86M_DECS, 2, 1, OPS(B->cnt, f, B->cnt));
        _jcc(o, f, X86_NE, B->head);
    }
}

/* Makes the next values s of p of the nr carried registers c of a loop,
 * whose body starts at MIR instruction top and reads them from in (or c,
 * if NULL), in c where it can (as _slp_isel_coalesce).  Those in from2, if it
 * is not NULL, are made from that, which is updated. */
static void
_coalesce(x86_isel_struct * o, slong top, const uint32_t * in, const uint32_t * c,
        const slp_val * s, slong nr, uint32_t * from2)
{
    uint32_t * v = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    uint64_t w;
    slong k;

    for (k = 0; k < nr; k++)
        v[k] = (from2 != NULL && from2[k] != SLP_NONE) ? from2[k]
             : _const(o, s[k], &w) ? SLP_NONE : o->map[s[k]];
    _slp_isel_coalesce(o->m, top, in, c, v, nr);
    for (k = 0; k < nr; k++)
        if (from2 != NULL && from2[k] != SLP_NONE)
            from2[k] = v[k];
        else if (v[k] != SLP_NONE)
            o->map[s[k]] = v[k];
}

/* A copy of the pointer that the loop before left at the element x of
 * arr, or SLP_NONE. */
static uint32_t
_end_at(x86_isel_struct * o, slong arr, slp_val x)
{
    slong k;

    for (k = 0; k < o->nr_ends; k++)
        if (o->ends[k].arr == arr && o->ends[k].addr == x)
            return _copy(o, o->ends[k].reg, SLP_NOREG);
    return SLP_NONE;
}

static int _is_minus_entry(const x86_isel_struct * o, slp_val v, slp_val n, slong u);

/* Whether the loop at LOOP_BEGIN ix of p, of u copies (1 if it has no
 * SEAMs), reaches its arrays through pointers (as _slp_isel_pointers, at
 * offsets whose bytes are 32-bit displacements), which are then made,
 * before it, by lea.  But a pointer of a loop entered between its copies
 * by a jump (for a trip count that is not constant) that starts where the
 * copies start, at -((-n) & (u - 1)), starts at its base, and is moved by
 * the entry (see above), so that it is made from the base alone (as is
 * set in o->adj). */
static int
_pointers(x86_isel_struct * o, slong ix, slong u)
{
    slp_val n = _slots(o->p, o->p->ins + ix)[0];
    slong k;
    uint64_t w;

    if (!_slp_isel_pointers(&o->pt, &o->nr_pt, &o->scan, o->p, ix,
                            -(INT32_C(1) << 27), (INT32_C(1) << 27) - 1, o->a))
        return 0;

    o->adj = _slp_arena_alloc(o->a, FLINT_MAX(o->nr_pt, 1));
    for (k = 0; k < o->nr_pt; k++)
    {
        slp_ptr_struct * e = o->pt + k;
        uint32_t base = o->base[e->arr];
        slp_val xv = e->x;

        o->adj[k] = (u > 1 && e->dup < 0 && xv != SLP_NONE && !_const(o, n, &w)
                     && _is_minus_entry(o, xv, n, u));
        if (e->dup >= 0)
            e->reg = o->pt[e->dup].reg;
        else if (o->adj[k])
            e->reg = _copy(o, base, SLP_NOREG);
        else if (xv != SLP_NONE && (e->reg = _end_at(o, e->arr, xv)) != SLP_NONE)
            ;
        else if (xv != SLP_NONE && _const(o, xv, &w) && w != 0)
        {
            e->reg = _gpr(o);
            if ((int64_t) w >= -(WORD(1) << 28) && (int64_t) w < (WORD(1) << 28))
                _op(o, X86M_LEA, 1, 1, OPS(e->reg, base))->imm
                    = _slp_elem_size(o->p, e->arr) * (int64_t) w;
            else
                _op(o, X86M_LEAX, 1, 2, OPS(e->reg, base,
                            _make(o, w * _slp_elem_size(o->p, e->arr))));
        }
        else if (xv != SLP_NONE && !_const(o, xv, &w))
            e->reg = _lea_scaled(o, _get(o, xv), _slp_elem_shift(o->p, e->arr), base);
        else
            e->reg = _copy(o, base, SLP_NOREG);
    }
    return 1;
}

/* The copies of the loop at LOOP_BEGIN ix of p: 1 + its SEAMs. */
static slong
_nr_copies(slp_srcptr p, slong ix)
{
    slong j, depth = 0, u = 1;

    for (j = ix + 1; j < p->nr_ins; j++)
    {
        unsigned op = p->ins[j].op;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
            depth++;
        else if (op == SLP_OP_LOOP_END || op == SLP_OP_DO_END || op == SLP_OP_FI)
        {
            if (depth-- == 0)
                break;
        }
        else if (op == SLP_OP_SEAM && depth == 0)
            u++;
    }
    return u;
}

/* Whether the carried value k of the loop at LOOP_BEGIN ix of p, which
 * has SEAMs, is read after its next value is made (by the first copy, in
 * the order of p). */
static int
_alternates(slp_srcptr p, slong ix, slong k)
{
    slp_val c = p->ins[ix].out0 + 1 + k, v;
    slong j, d, x;

    for (j = ix + 1; p->ins[j].op != SLP_OP_SEAM; j++)
        ;
    v = _slots(p, p->ins + j)[k];
    if (p->vals[v].kind != SLP_VAL_INS || (d = p->vals[v].aux) <= ix)
        return 0;
    for (x = d + 1; x <= j; x++)
    {
        slp_ins_srcptr ins = p->ins + x;
        const uint32_t * s = _slots(p, ins);
        slong i;

        for (i = 0; i < ins->nr_in; i++)
            if (s[i] == c)
                return 1;
    }
    return 0;
}

/* Whether v of p is -((-n) & (u - 1)), as _slp_unroll makes it for the
 * start of the indices of the loop, with n a value of p. */
static int
_is_minus_entry(const x86_isel_struct * o, slp_val v, slp_val n, slong u)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr x;
    const uint32_t * s;
    uint64_t w;

    if (p->vals[v].kind != SLP_VAL_INS || (x = p->ins + p->vals[v].aux)->op != SLP_OP_NEG)
        return 0;
    v = _slots(p, x)[0];
    if (p->vals[v].kind != SLP_VAL_INS || (x = p->ins + p->vals[v].aux)->op != SLP_OP_AND)
        return 0;
    s = _slots(p, x);
    if (!_const(o, s[1], &w) || w != (uint64_t) (u - 1) || p->vals[s[0]].kind != SLP_VAL_INS)
        return 0;
    x = p->ins + p->vals[s[0]].aux;
    return x->op == SLP_OP_NEG && _slots(p, x)[0] == n;
}

/* The register of -((-n) & (u - 1)) for the loop at LOOP_BEGIN ix of p,
 * of u copies, with trip count n, which the copies add to their indices:
 * made before it by _slp_unroll, or else here. */
static uint32_t
_minus_entry(x86_isel_struct * o, slong ix, slp_val n, slong u)
{
    slp_srcptr p = o->p;
    slong j;

    for (j = ix + 1; j < p->nr_ins && p->ins[j].op != SLP_OP_SEAM
                                   && p->ins[j].op != SLP_OP_LOOP_END; j++)
    {
        slp_ins_srcptr x = p->ins + j;
        const uint32_t * s = _slots(p, x);
        int k;

        if (x->op != SLP_OP_ADD)
            continue;
        for (k = 0; k < 2; k++)
            if (_is_minus_entry(o, s[k], n, u) && o->map[s[k]] != SLP_NONE
                    && !_in_flags(o, s[k]))
                return o->map[s[k]];
    }
    return _unary(o, X86M_NEG, _unary_imm(o, X86M_ANDI, _unary(o, X86M_NEG, _get(o, n)), u - 1));
}

/* Before the loop B at LOOP_BEGIN r (its index) of p, with trip count n
 * (n of p), a test of n if skip, and the nr carried registers c to be
 * set to init, which has SEAMs: its entry (see above). */
static void
_enter(x86_isel_struct * o, x86_block_struct * B, const uint32_t * c, slp_val n,
        const slp_val * init, slong nr, int skip)
{
    slp_mir_ptr m = o->m;
    slong u = B->u, sh = 0, k, nd = nr, j;
    uint32_t L, E, st = SLP_NONE, * dst;
    slp_val * src;
    slp_mins_ptr y;
    uint64_t w, e = 0;
    int cn = _const(o, n, &w);

    while ((WORD(1) << sh) < u)
        sh++;
    B->alt = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    for (k = 0; k < nr; k++)
        B->alt[k] = (m->vreg[c[k]].cls != SLP_RC_FLAGS && _alternates(o->p, o->ix, k))
                  ? _like(o, c[k]) : SLP_NONE;
    L = _slp_mir_label(m);
    for (j = 1; j < u; j++)
        _slp_mir_label(m);
    E = _slp_mir_label(m);
    for (j = 1; j < u; j++)
        _slp_mir_label(m);

    if (skip)
        _jcc(o, _zero(o, _get(o, n)), X86_E, B->exit);
    B->late = 1;

    /* the trip count, and the copy entered */
    if (cn)
    {
        B->trip = _make(o, (w + u - 1) >> sh);
        e = (-w) & (u - 1);
    }
    else
    {
        uint32_t g = _get(o, n), f;

        f = _gpr(o);
        _op(o, X86M_LEA, 1, 1, OPS(f, g))->imm = u - 1;
        B->trip = _unary_imm(o, X86M_SHRI, f, sh);
        f = _minus_entry(o, o->ix, n, u);
        st = _gpr(o);
        y = _op(o, X86M_STRIDE, 1, 1, OPS(st, f));
        y->aux = E;
        y->imm = u;
    }

    /* the copy in, to the second registers too */
    dst = _slp_arena_alloc(o->a, 2 * FLINT_MAX(nr, 1) * sizeof(uint32_t));
    src = _slp_arena_alloc(o->a, 2 * FLINT_MAX(nr, 1) * sizeof(slp_val));
    for (k = 0; k < nr; k++)
    {
        dst[k] = c[k];
        src[k] = init[k];
        if (B->alt[k] != SLP_NONE)
        {
            dst[nd] = B->alt[k];
            src[nd++] = init[k];
        }
    }
    if (B->flags || B->ptrs)
    {
        B->cnt = _gpr(o);
        B->from = m->nr_ins;
    }
    _copy_in(o, dst, src, nd, B->cnt, (B->cnt != SLP_NONE) ? B->trip : SLP_NONE, B->over);

    /* the jump, which leaves the flags */
    B->pre = m->nr_ins;
    if (!cn)
    {
        uint32_t a = _gpr(o), d = _gpr(o);

        _op(o, X86M_LEARIP, 1, 0, OPS(a))->aux = E;
        _op(o, X86M_LEAX, 1, 2, OPS(d, a, st));
        _op(o, X86M_JMPR, 0, 1, OPS(d))->aux = E;

        /* the stubs, moving the pointers that start at the copy entered */
        for (j = 0; j < u; j++)
        {
            _label(o, E + j);
            for (k = 0; k < o->nr_pt && j != 0; k++)
                if (o->adj[k])
                    _op(o, X86M_LEA, 1, 1, OPS(o->pt[k].reg, o->pt[k].reg))->imm
                        = -(int64_t) _slp_elem_size(o->p, o->pt[k].arr) * j;
            _op(o, X86M_JMP, 0, 0, NULL)->aux = L + j;
        }
    }
    else if (e != 0)
        _op(o, X86M_JMP, 0, 0, NULL)->aux = L + e;

    B->head = L;
}

/* The registers copy j of the loop B reads its nr carried values from (or
 * NULL, if B is not entered between its copies, when they are B->carry). */
static const uint32_t *
_read(x86_isel_struct * o, const x86_block_struct * B, slong j, slong nr)
{
    slong k;
    uint32_t * c;

    if (B->u == 1)
        return NULL;
    c = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    for (k = 0; k < nr; k++)
        c[k] = (B->alt[k] != SLP_NONE && j % 2 != 0) ? B->alt[k] : B->carry[k];
    return c;
}

/* Schedules the copy being made of the loop B, a pointer loop, whose next
 * values are s of p (nr of them), carried in c. */
static void
_schedule(x86_isel_struct * o, x86_block_struct * B, const uint32_t * c, const slp_val * s, slong nr)
{
    uint32_t * out = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(uint32_t));
    uint32_t cin[2];
    slong k, nr_cin = 0;
    uint64_t w;

    for (k = 0; k < nr; k++)
    {
        out[k] = (o->from2 != NULL && o->from2[k] != SLP_NONE) ? o->from2[k]
               : _const(o, s[k], &w) ? SLP_NONE : o->map[s[k]];
        if (o->m->vreg[c[k]].cls == SLP_RC_FLAGS)
            cin[nr_cin++] = c[k];
    }
    _slp_isel_schedule(o->m, B->seg, cin, nr_cin, out, nr, o->a);
}

/* Narrow limbs **************************************************************/

/* The count of leading zeros of the word in a: by lzcnt, or else 63 - bsr
 * a, or 64 if a is 0 (when bsr leaves its result undefined). */
static uint32_t
_clz(x86_isel_struct * o, uint32_t a)
{
    uint32_t d = _gpr(o), t, z, f;

    if (o->features & SLP_X86_LZCNT)
    {
        _op(o, X86M_LZCNT, 1, 1, OPS(d, a));
        return d;
    }
    t = _gpr(o);
    z = _make(o, 64);
    _op(o, X86M_BSR, 1, 1, OPS(t, a));
    t = _unary_imm(o, X86M_XORI, t, 63);
    f = _flags(o, SLP_NOCC);
    _op(o, X86M_TEST, 1, 2, OPS(f, a, a));
    _op(o, X86M_CMOV, 1, 3, OPS(d, t, z, f))->cc = X86_E;
    return d;
}

/* The count of trailing zeros of the limb in a, its width for 0: past a
 * narrow limb by a one put there; by tzcnt, or else bsf (which leaves its
 * result undefined for 0). */
static uint32_t
_ctz(x86_isel_struct * o, uint32_t a)
{
    int w = o->limb, bmi = (o->features & SLP_X86_BMI1) != 0;
    uint32_t d, t, z, f;

    if (w < 32)
        a = _unary_imm(o, X86M_ORI, a, WORD(1) << w);
    else if (w == 32 && !bmi)
        a = _binary(o, X86M_OR, _make(o, UINT64_C(1) << 32), a);

    d = _gpr(o);
    if (bmi)
    {
        _op(o, X86M_TZCNT, 1, 1, OPS(d, a));
        _w32(o, w);
        return d;
    }
    if (w < 64)
    {
        _op(o, X86M_BSF, 1, 1, OPS(d, a));
        return d;
    }
    t = _gpr(o);
    z = _make(o, 64);
    _op(o, X86M_BSF, 1, 1, OPS(t, a));
    f = _flags(o, SLP_NOCC);
    _op(o, X86M_TEST, 1, 2, OPS(f, a, a));
    _op(o, X86M_CMOV, 1, 3, OPS(d, t, z, f))->cc = X86_E;
    return d;
}

/* a & m, for a mask m in the register r, or if that is SLP_NONE, of 31
 * bits */
static uint32_t
_and_mask(x86_isel_struct * o, uint32_t a, uint64_t m, uint32_t r)
{
    return (r == SLP_NONE) ? _unary_imm(o, X86M_ANDI, a, (int64_t) m) : _binary(o, X86M_AND, a, r);
}

/* The number of ones of the limb in a (zero-extended): by popcnt, or else
 * by sums of 2, 4 and 8 bits, and by a product then of all bytes. */
static uint32_t
_popcnt(x86_isel_struct * o, uint32_t a)
{
    /* (the low 31 bits of the masks and of the factor suffice below 64) */
    int w = o->limb, nar = (w < 64);
    uint64_t all = nar ? UINT64_C(0x7fffffff) : UINT64_MAX;
    uint64_t m1 = all & UINT64_C(0x5555555555555555), m2 = all & UINT64_C(0x3333333333333333),
             m4 = all & UINT64_C(0x0f0f0f0f0f0f0f0f), ones = all & UINT64_C(0x0101010101010101);
    uint32_t d, t, r;

    if (o->features & SLP_X86_POPCNT)
    {
        d = _gpr(o);
        _op(o, X86M_POPCNT, 1, 1, OPS(d, a));
        return d;
    }

    t = _and_mask(o, _unary_imm(o, X86M_SHRI, a, 1), m1, nar ? SLP_NONE : _make(o, m1));
    a = _binary(o, X86M_SUB, a, t);
    r = nar ? SLP_NONE : _make(o, m2);
    t = _and_mask(o, _unary_imm(o, X86M_SHRI, a, 2), m2, r);
    a = _binary(o, X86M_ADD, _and_mask(o, a, m2, r), t);
    a = _binary(o, X86M_ADD, a, _unary_imm(o, X86M_SHRI, a, 4));
    a = _and_mask(o, a, m4, nar ? SLP_NONE : _make(o, m4));
    if (w == 8)
        return a;
    if (nar)
    {
        /* (modulo 2^32, zero-extended) */
        d = _gpr(o);
        _op(o, X86M_IMULI, 1, 1, OPS(d, a))->imm = (int64_t) ones;
        _w32(o, 32);
        return _unary_imm(o, X86M_SHRI, d, 24);
    }
    return _unary_imm(o, X86M_SHRI, _binary(o, X86M_IMUL, a, _make(o, ones)), 56);
}

/* a of p rotated left (or right) by n of p, a limb of o->limb bits, by n
 * mod o->limb: by rorx (with BMI2, for 32 or 64 bits), or rol or ror (by
 * an immediate or by cl), of the operand size of the limb, which for 8
 * or 16 bits leaves the bits above it (0). */
static uint32_t
_rotate(x86_isel_struct * o, slp_val a, slp_val n, int left)
{
    int w = o->limb;
    uint32_t ra = _get(o, a), d, t;
    uint64_t c;

    if (_const(o, n, &c))
    {
        unsigned j = (unsigned) (c % w);

        if (j == 0)
            return ra;
        if ((o->features & SLP_X86_BMI2) && w >= 32)
        {
            d = _gpr(o);
            _op(o, X86M_RORX, 1, 1, OPS(d, ra))->imm = left ? w - j : j;
            _w32(o, w);
            return d;
        }
        d = _unary_imm(o, left ? X86M_ROLI : X86M_RORI, ra, j);
    }
    else
    {
        t = _copy(o, ra, SLP_NOREG);
        d = _gpr(o);
        _op(o, left ? X86M_ROL : X86M_ROR, 1, 2, OPS(d, t, _copy(o, _get(o, n), X86_RCX)));
    }
    if (w < 64)
        o->m->ins[o->m->nr_ins - 1].width = (uint8_t) w;
    return d;
}

/* Instruction selection of ins of p, of limbs of w = o->limb < 64 bits,
 * if it is an op that may leave them: SLP_SUCCESS; else -1, for the op as
 * of words (on limbs zero-extended, which those leave so).  For w = 32
 * these are ops of 32 bits, which zero the bits above; for 8 or 16, ops
 * of 64 bits, then wrapped, but for the carry of ADC, bit w of the sum (by
 * bt), and the borrow of SBB, as of words.  Constants are immediates. */
static int
_narrow(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    int w = o->limb;
    uint32_t a, b, d, e, f, f2, t;
    uint64_t c;
    int64_t i;

    switch (op)
    {
        case SLP_OP_ADD:
            d = _gpr(o);
            if (_const(o, s[1], &c))
                _op(o, X86M_LEA, 1, 1, OPS(d, _get(o, s[0])))->imm = (int32_t) (uint32_t) c;
            else
                _op(o, X86M_LEAX, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            _w32(o, w);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_SUB:
            if (_const(o, s[1], &c))
            {
                d = _gpr(o);
                _op(o, X86M_LEA, 1, 1, OPS(d, _get(o, s[0])))->imm = (int32_t) (uint32_t) -c;
            }
            else
            {
                a = _get(o, s[0]);
                d = _binary(o, X86M_SUB, a, _get(o, s[1]));
            }
            _w32(o, w);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_NEG:
            d = _unary(o, X86M_NEG, _get(o, s[0]));
            _w32(o, w);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_NOT:
            if (w == 32)
            {
                o->map[r] = _unary(o, X86M_NOT, _get(o, s[0]));
                _w32(o, w);
            }
            else
                o->map[r] = _unary_imm(o, X86M_XORI, _get(o, s[0]), (WORD(1) << w) - 1);
            return SLP_SUCCESS;

        case SLP_OP_CLZ:
            a = _get(o, s[0]);
            if (w == 32 && (o->features & SLP_X86_LZCNT))
            {
                d = _gpr(o);
                _op(o, X86M_LZCNT, 1, 1, OPS(d, a));
                _w32(o, w);
            }
            else
            {
                e = _clz(o, a);
                d = _gpr(o);
                _op(o, X86M_LEA, 1, 1, OPS(d, e))->imm = w - 64;
            }
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MUL:
        case SLP_OP_MULLO:
        case SLP_OP_SQR:
            if (op != SLP_OP_SQR && _const(o, s[1], &c)
                    && (c == 2 || c == 3 || c == 4 || c == 5 || c == 8 || c == 9))
            {
                /* 2^k a, or 2^k a + a, by lea */
                a = _get(o, s[0]);
                d = _lea_scaled(o, a, (c >= 8) ? 3 : (c >= 4) ? 2 : 1, (c & 1) ? a : SLP_NONE);
            }
            else if (op != SLP_OP_SQR && _const(o, s[1], &c))
            {
                d = _gpr(o);
                _op(o, X86M_IMULI, 1, 1, OPS(d, _get(o, s[0])))->imm = (int32_t) (uint32_t) c;
            }
            else if (op == SLP_OP_SQR)
            {
                a = _get(o, s[0]);
                d = _binary(o, X86M_IMUL, a, a);
            }
            else
            {
                int k = _swap(o, s[0], s[1]);

                a = _get(o, s[k]);
                d = _binary(o, X86M_IMUL, a, _get(o, s[!k]));
            }
            _w32(o, w);
            o->map[r] = _wrap(o, d);
            return SLP_SUCCESS;

        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
            /* the product of 64 bits (less than 2^(2w)), and its halves */
            a = _get(o, s[0]);
            if (_imm(o, s[1], &i))
            {
                t = _gpr(o);
                _op(o, X86M_IMULI, 1, 1, OPS(t, a))->imm = i;
            }
            else
                t = _binary(o, X86M_IMUL, a, _get(o, s[1]));
            e = _unary_imm(o, X86M_SHRI, t, w);
            if (op == SLP_OP_MULHI)
                o->map[r] = e;
            else
            {
                d = _gpr(o);
                _op(o, X86M_MOVZX, 1, 1, OPS(d, t))->width = (uint8_t) w;
                o->map[r] = d;
                o->map[r + 1] = e;
            }
            return SLP_SUCCESS;

        case SLP_OP_FMA:
            a = _get(o, s[0]);
            d = _binary(o, X86M_IMUL, a, _get(o, s[1]));
            _w32(o, w);
            e = _gpr(o);
            _op(o, X86M_LEAX, 1, 2, OPS(e, d, _get(o, s[2])));
            _w32(o, w);
            o->map[r] = _wrap(o, e);
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
        {
            int sbb = (op == SLP_OP_SBB), k;

            if (w == 32)
                return -1;

            /* (the operands first, as making them may read other flags) */
            k = !sbb && _swap(o, s[0], s[1]);
            a = _get(o, s[k]);
            b = _get(o, s[!k]);
            t = _copy(o, a, SLP_NOREG);
            d = _gpr(o);
            if (s[0] == s[1])
                b = t;

            f2 = _flags(o, X86_B);
            if (_const(o, s[2], &c) && c == 0)
            {
                if (sbb)
                    _op(o, X86M_SUBS, 2, 2, OPS(d, f2, t, b));
                else
                    _op(o, X86M_ADD, 1, 2, OPS(d, t, b));
            }
            else
            {
                f = _flags_as(o, s[2], X86_B);
                if (sbb)
                    _op(o, X86M_SBBS, 2, 3, OPS(d, f2, t, b, f));
                else
                    _op(o, X86M_ADC, 1, 3, OPS(d, t, b, f));
            }
            if (!sbb)
                _op(o, X86M_BTI, 1, 1, OPS(f2, d))->imm = w;

            o->map[r] = _wrap(o, d);
            _set(o, r + 1, f2);
            return SLP_SUCCESS;
        }

        default:
            return -1;
    }
}

/* Floats ********************************************************************/

/* A GPR with the bits of the float v of p. */
static uint32_t
_bits(x86_isel_struct * o, slp_val v)
{
    uint64_t w;
    uint32_t r;

    if (_const(o, v, &w))
        return _make(o, w);
    r = _gpr(o);
    _op(o, X86M_VMOVQ_RX, 1, 1, OPS(r, _get(o, v)));
    return r;
}

/* d = op a, b of xmm registers */
static uint32_t
_vop(x86_isel_struct * o, unsigned op, uint32_t a, uint32_t b)
{
    uint32_t d = _fpr(o);

    _op(o, op, 1, 2, OPS(d, a, b));
    return d;
}

/* y 2^n, or y 2^-n with div, for the Z64 n >= 0 of p (taken as 2200 if
 * greater), in steps that each scale by a power of two that is a normal
 * float, as musl's scalbn: for doubles, up, by 2^min(k, 1023) three times
 * (from k = n, less what each step took); down, by 2^-969 at most twice,
 * while k > 1022, and then 2^-min(k, 1022).  The rounding of the last
 * steps is the only one: an earlier one rounds only a value below
 * 2^-1022, which the steps left take below 2^-1076, to 0 (as the exact
 * result).  For floats the same with 127, 102 = 126 - 24 and 126 (as
 * musl's scalbnf).  With no branches, the factors are chosen by cmov. */
static uint32_t
_scale(x86_isel_struct * o, uint32_t y, slp_val n, int div)
{
    uint32_t k, t, u, f, g;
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
                y = _vop(o, X86M_VMULSD, y, _makef(o, _pow2(o, div ? -small_e : up)));
                e -= div ? small_e : up;
            }
        e = FLINT_MIN(e, div ? down : up);
        if (e == 0)
            return y;
        return _vop(o, X86M_VMULSD, y, _makef(o, _pow2(o, div ? (int) -e : (int) e)));
    }

    k = _get(o, n);
    if (!div)
    {
        uint32_t lim = _make(o, (uint64_t) up);

        for (step = 0; step < 3; step++)
        {
            /* a = min(k, up); y = y 2^a (of bits (up + a) << shift, as up
               is the bias); k = k - a */
            f = _flags(o, SLP_NOCC);
            _op(o, X86M_CMPI, 1, 1, OPS(f, k))->imm = up;
            t = _gpr(o);
            _op(o, X86M_CMOV, 1, 3, OPS(t, _copy(o, k, SLP_NOREG), lim, f))->cc = X86_A;
            u = _gpr(o);
            _op(o, X86M_LEA, 1, 1, OPS(u, t))->imm = up;
            u = _unary_imm(o, X86M_SHLI, u, shift);
            _w32(o, o->single ? 32 : 0);
            g = _fpr(o);
            _op(o, X86M_VMOVQ_XR, 1, 1, OPS(g, u));
            y = _vop(o, X86M_VMULSD, y, g);
            if (step < 2)
                k = _binary(o, X86M_SUB, k, t);
        }
        return y;
    }
    else
    {
        uint32_t one = _make(o, _pow2(o, 0)), small = _make(o, _pow2(o, -small_e));
        uint32_t lim = _make(o, (uint64_t) down);

        for (step = 0; step < 2; step++)
        {
            /* if k > down: y = y 2^-small_e, k = k - small_e (lea, which
               leaves the flags) */
            f = _flags(o, SLP_NOCC);
            _op(o, X86M_CMPI, 1, 1, OPS(f, k))->imm = down;
            t = _gpr(o);
            _op(o, X86M_CMOV, 1, 3, OPS(t, _copy(o, one, SLP_NOREG), small, f))->cc = X86_A;
            u = _gpr(o);
            _op(o, X86M_LEA, 1, 1, OPS(u, k))->imm = -small_e;
            g = _gpr(o);
            _op(o, X86M_CMOV, 1, 3, OPS(g, _copy(o, k, SLP_NOREG), u, f))->cc = X86_A;
            k = g;
            g = _fpr(o);
            _op(o, X86M_VMOVQ_XR, 1, 1, OPS(g, t));
            y = _vop(o, X86M_VMULSD, y, g);
        }

        /* y 2^-min(k, down), of bits (up - min(k, down)) << shift */
        f = _flags(o, SLP_NOCC);
        _op(o, X86M_CMPI, 1, 1, OPS(f, k))->imm = down;
        t = _gpr(o);
        _op(o, X86M_CMOV, 1, 3, OPS(t, _copy(o, k, SLP_NOREG), lim, f))->cc = X86_A;
        u = _binary(o, X86M_SUB, _make(o, (uint64_t) up), t);
        u = _unary_imm(o, X86M_SHLI, u, shift);
        g = _fpr(o);
        _op(o, X86M_VMOVQ_XR, 1, 1, OPS(g, u));
        return _vop(o, X86M_VMULSD, y, g);
    }
}

/* Whether op on floats is made by _float. */
static int
_float_op(slp_op_t op)
{
    switch (op)
    {
        case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_MUL: case SLP_OP_DIV:
        case SLP_OP_MIN: case SLP_OP_MAX: case SLP_OP_SQR: case SLP_OP_INV:
        case SLP_OP_NEG: case SLP_OP_ABS: case SLP_OP_SQRT: case SLP_OP_FMA:
        case SLP_OP_ROUND: case SLP_OP_FLOOR: case SLP_OP_CEIL:
        case SLP_OP_FROM_WORD: case SLP_OP_TO_WORD:
        case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP:
        case SLP_OP_EQ: case SLP_OP_NE: case SLP_OP_LT: case SLP_OP_LE:
            return 1;
        default:
            return 0;
    }
}

/* An arithmetic instruction ins of p (operands s) on floats. */
static int
_float(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d, a, b, t, u, f;
    uint64_t w;
    unsigned mop;

    switch (op)
    {
        case SLP_OP_ADD: mop = X86M_VADDSD; goto rrr;
        case SLP_OP_SUB: mop = X86M_VSUBSD; goto rrr;
        case SLP_OP_MUL: mop = X86M_VMULSD; goto rrr;
        case SLP_OP_DIV: mop = X86M_VDIVSD; goto rrr;
        rrr:
            a = _get(o, s[0]);
            d = _vop(o, mop, a, _get(o, s[1]));
            break;

        case SLP_OP_MIN:
        case SLP_OP_MAX:
            /* (where neither is a NaN and the sign of 0 does not matter,
               vminsd alone) */
            if ((ins->flags & (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS))
                    == (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS))
            {
                a = _get(o, s[0]);
                d = _vop(o, (op == SLP_OP_MIN) ? X86M_VMINSD : X86M_VMAXSD, a, _get(o, s[1]));
                break;
            }
            /* vminsd a, b is b if they are unordered or both 0: the or of
               it and vminsd b, a is a NaN if one is, and -0 if one is; the
               and of the maxima is -0 only if both are, made a NaN (all
               ones) where they are unordered */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            mop = (op == SLP_OP_MIN) ? X86M_VMINSD : X86M_VMAXSD;
            t = _vop(o, mop, a, b);
            u = _vop(o, mop, b, a);
            if (op == SLP_OP_MIN)
                d = _vop(o, X86M_VORPD, t, u);
            else if (o->evex)
            {
                /* (with AVX-512, whose vcmpsd writes a mask: a + b, a NaN,
                   where they are unordered) */
                t = _vop(o, X86M_VANDPD, t, u);
                d = _fpr(o);
                _op(o, X86M_VNANK, 1, 3, OPS(d, t, a, b));
            }
            else
            {
                d = _vop(o, X86M_VANDPD, t, u);
                u = _fpr(o);
                _op(o, X86M_VCMPSD, 1, 2, OPS(u, a, b))->imm = X86_CMP_UNORD_Q;
                d = _vop(o, X86M_VORPD, d, u);
            }
            break;

        case SLP_OP_SQR:
            a = _get(o, s[0]);
            d = _vop(o, X86M_VMULSD, a, a);
            break;

        case SLP_OP_INV:
            a = _get(o, s[0]);
            d = _vop(o, X86M_VDIVSD, _makef(o, _pow2(o, 0)), a);
            break;

        case SLP_OP_NEG:
            a = _get(o, s[0]);
            d = _vop(o, X86M_VXORPD, a, _makef(o, _fsign(o)));
            break;

        case SLP_OP_ABS:
            a = _get(o, s[0]);
            d = _vop(o, X86M_VANDPD, a, _makef(o, _fsign(o) - 1));
            break;

        case SLP_OP_SQRT:
            d = _fpr(o);
            _op(o, X86M_VSQRTSD, 1, 1, OPS(d, _get(o, s[0])));
            break;

        case SLP_OP_ROUND:
        case SLP_OP_FLOOR:
        case SLP_OP_CEIL:
            d = _fpr(o);
            _op(o, X86M_VROUNDSD, 1, 1, OPS(d, _get(o, s[0])))->imm = (op == SLP_OP_ROUND)
                ? X86_ROUND_NEAREST : (op == SLP_OP_FLOOR) ? X86_ROUND_DOWN : X86_ROUND_UP;
            break;

        case SLP_OP_FROM_WORD:
        case SLP_OP_TO_WORD:
            a = _get(o, s[0]);
            if (o->evex)
            {
                d = _fpr(o);
                _op(o, (op == SLP_OP_FROM_WORD) ? X86M_VCVTUQQ2PD : X86M_VCVTTPD2UQQ, 1, 1, OPS(d, a));
                break;
            }
            /* (the bits of 2^52 + a, for an integer a below 2^52, are those of 2^52
               with those of a below) */
            t = _makef(o, UINT64_C(0x4330000000000000));
            d = (op == SLP_OP_FROM_WORD) ? _vop(o, X86M_VSUBSD, _vop(o, X86M_VORPD, a, t), t)
                : _vop(o, X86M_VXORPD, _vop(o, X86M_VADDSD, a, t), t);
            break;

        case SLP_OP_FMA:
        {
            /* a b + c, into a copy of c; with NEGs of the factors or of
               the addend, vfmsub, vfnmadd or vfnmsub, which negate them as
               exactly */
            int np = 0, nc = 0;
            slp_val x = _unneg(o, s[0], &np), y = _unneg(o, s[1], &np), z = _unneg(o, s[2], &nc);

            a = _get(o, x);
            b = _get(o, y);
            t = _copy(o, _get(o, z), SLP_NOREG);
            d = _fpr(o);
            mop = np ? (nc ? X86M_VFNMSUB : X86M_VFNMADD) : (nc ? X86M_VFMSUB : X86M_VFMADD);
            _op(o, mop, 1, 3, OPS(d, t, a, b));
            break;
        }

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            if (o->evex && !_const(o, s[1], &w))
            {
                /* vscalefsd by the count as a double (or its negation),
                   rounding once: a count too large for a double to hold
                   exactly scales to inf or 0 as well */
                a = _get(o, s[0]);
                u = _get(o, s[1]);
                if (op == SLP_OP_DIV_2EXP)
                    u = _unary(o, X86M_NEG, u);
                t = _fpr(o);
                _op(o, X86M_VCVTSI2SD, 1, 1, OPS(t, u));
                d = _vop(o, X86M_VSCALEFSD, a, t);
                break;
            }
            d = _scale(o, _get(o, s[0]), s[1], op == SLP_OP_DIV_2EXP);
            break;

        case SLP_OP_LT:
        case SLP_OP_LE:
            /* vucomisd b, a: b > a is a (CF = ZF = 0), b >= a ae (CF = 0),
               neither if unordered (CF = ZF = PF = 1) */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            f = _flags(o, (op == SLP_OP_LT) ? X86_A : X86_AE);
            _op(o, X86M_VUCOMISD, 1, 2, OPS(f, b, a));
            _set(o, r, f);
            return SLP_SUCCESS;

        case SLP_OP_EQ:
        case SLP_OP_NE:
            /* (no condition is equal and ordered) the low bit of the mask
               of vcmpsd, by vmovq and and; but where neither is a NaN, ZF of
               vucomisd */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            if (ins->flags & SLP_INS_FINITE)
            {
                f = _flags(o, (op == SLP_OP_EQ) ? X86_E : X86_NE);
                _op(o, X86M_VUCOMISD, 1, 2, OPS(f, a, b));
                _set(o, r, f);
                return SLP_SUCCESS;
            }
            if (o->evex)
            {
                /* (into k1, and its low bit by kmovw) */
                d = _gpr(o);
                _op(o, X86M_VCMPK, 1, 2, OPS(d, a, b))->imm
                    = (op == SLP_OP_EQ) ? X86_CMP_EQ_OQ : X86_CMP_NEQ_UQ;
                _set(o, r, d);
                return SLP_SUCCESS;
            }
            t = _fpr(o);
            _op(o, X86M_VCMPSD, 1, 2, OPS(t, a, b))->imm
                = (op == SLP_OP_EQ) ? X86_CMP_EQ_OQ : X86_CMP_NEQ_UQ;
            u = _gpr(o);
            _op(o, X86M_VMOVQ_RX, 1, 1, OPS(u, t));
            o->map[r] = _unary_imm(o, X86M_ANDI, u, 1);
            o->inv[r] = 0;
            return SLP_SUCCESS;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    return SLP_SUCCESS;
}

/* The scalar v of p in an xmm register: a float or limb, or as the lane of a
 * mask, a CARRY. */
static uint32_t
_lane(x86_isel_struct * o, slp_val v)
{
    uint32_t t, g;
    uint64_t w;
    int mask;

    if (_isf(o, v))
        return _get(o, v);
    mask = (o->p->vals[v].type == SLP_CARRY);
    if (_const(o, v, &w))
        return _makef(o, !mask ? w : (w == 0) ? 0 : _fones(o));
    t = _fpr(o);
    g = _get(o, v);
    _op(o, X86M_VMOVQ_XR, 1, 1, OPS(t, mask ? _unary(o, X86M_NEG, g) : g));
    return t;
}

/* The mask of the lanes where a and b, limbs, compare as op says, or of those where
 * they do not, with *inv set to 1. */
static uint32_t
_cmp_limbs(x86_isel_struct * o, slp_op_t op, uint32_t a, uint32_t b, int * inv)
{
    uint32_t d = _fpr(o);

    *inv = 0;
    if (o->vec == 64)
    {
        _op(o, X86M_VPCMPUD, 1, 2, OPS(d, a, b))->imm = (op == SLP_OP_EQ) ? X86_CMPU_EQ
            : (op == SLP_OP_NE) ? X86_CMPU_NE : (op == SLP_OP_LT) ? X86_CMPU_LT : X86_CMPU_LE;
        return d;
    }

    /* (AVX2 has no vpminuq: a < b by the signed compare of both with the top bit
       flipped, and a <= b where not b < a) */
    if (o->limb == 64 && !o->evex && (op == SLP_OP_LT || op == SLP_OP_LE))
    {
        uint32_t sign = _makef(o, _fsign(o));

        a = _vop(o, X86M_VXORPD, a, sign);
        b = _vop(o, X86M_VXORPD, b, sign);
        *inv = (op == SLP_OP_LE);
        if (*inv) _op(o, X86M_VPCMPGTQ, 1, 2, OPS(d, a, b));
        else _op(o, X86M_VPCMPGTQ, 1, 2, OPS(d, b, a));
        return d;
    }

    /* a <= b where min(a, b) = a, and a < b where not max(a, b) = a */
    if (op == SLP_OP_LT || op == SLP_OP_LE)
        b = _vop(o, (op == SLP_OP_LT) ? X86M_VPMAXUD : X86M_VPMINUD, a, b);
    *inv = (op == SLP_OP_NE || op == SLP_OP_LT);
    _op(o, X86M_VPCMPUD, 1, 2, OPS(d, a, b))->imm = X86_CMPU_EQ;
    return d;
}

/* An instruction ins of p (operands s) that makes a mask by lanes, or is an
 * ANY of one or a SEL by one. */
static int
_mask(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    uint32_t d, t, a, b;
    int inv = 0, x;

    switch (op)
    {
        case SLP_OP_MOVE:
        case SLP_OP_NOT:
            d = o->map[s[0]];
            inv = o->inv[s[0]] ^ (op == SLP_OP_NOT);
            break;

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_XOR:
            /* (masks are equal where they do not differ, and the negation
               of an operand is that of the result) */
            if (o->p->vals[s[0]].type == SLP_CARRY)
            {
                inv = o->inv[s[0]] ^ o->inv[s[1]] ^ (op == SLP_OP_EQ);
                d = _vop(o, X86M_VXORPD, o->map[s[0]], o->map[s[1]]);
                break;
            }
            /* fall through */
        case SLP_OP_LT:
        case SLP_OP_LE:
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            if (o->top != NULL && o->top[ins - o->p->ins])
            {
                /* (x >= 2^63 where the top bit, by which vblendvpd goes, is set) */
                d = a;
                inv = 1;
                break;
            }
            if (!o->fl)
            {
                d = _cmp_limbs(o, op, a, b, &inv);
                break;
            }
            d = _fpr(o);
            _op(o, X86M_VCMPSD, 1, 2, OPS(d, a, b))->imm = (op == SLP_OP_EQ) ? X86_CMP_EQ_OQ
                : (op == SLP_OP_NE) ? X86_CMP_NEQ_UQ : (op == SLP_OP_LT) ? X86_CMP_LT_OQ : X86_CMP_LE_OQ;
            break;

        case SLP_OP_AND:
        case SLP_OP_OR:
            a = _get(o, s[0]);
            d = _vop(o, (op == SLP_OP_AND) ? X86M_VANDPD : X86M_VORPD, a, _get(o, s[1]));
            break;

        case SLP_OP_ANY:
            /* ZF if no lane is set, or for a mask that is negated CF if all
               are (with AVX-512, ZF if none is found to be 0) */
            a = o->map[s[0]];
            if (o->evex)
            {
                d = _flags(o, X86_NE);
                _op(o, X86M_VTESTK, 1, 1, OPS(d, a))->imm = o->inv[s[0]];
            }
            else
            {
                b = o->inv[s[0]] ? _makef(o, _fones(o)) : a;
                d = _flags(o, o->inv[s[0]] ? X86_AE : X86_NE);
                _op(o, X86M_VPTEST, 1, 2, OPS(d, a, b));
            }
            break;

        case SLP_OP_SEL:
            if (o->evex && o->bits[s[0]] != SLP_NONE)
            {
                a = _get(o, s[1]);
                t = _copy(o, _get(o, s[2]), SLP_NOREG);
                d = _fpr(o);
                _op(o, X86M_VMOVK, 1, 3, OPS(d, t, a, o->bits[s[0]]));
                break;
            }
            x = o->inv[s[0]];
            a = _get(o, s[1 + x]);
            if (_slp_zero_lanes(o->p, s[2 - x]))
            {
                d = _fpr(o);
                _op(o, X86M_VANDPD, 1, 2, OPS(d, o->map[s[0]], a));
                break;
            }
            b = _get(o, s[2 - x]);
            if (o->evex)
            {
                /* (into a copy of the mask) */
                t = _copy(o, o->map[s[0]], SLP_NOREG);
                d = _fpr(o);
                _op(o, X86M_VBSL, 1, 3, OPS(d, t, a, b));
            }
            else
            {
                d = _fpr(o);
                _op(o, X86M_VBLENDV, 1, 3, OPS(d, o->map[s[0]], a, b));
            }
            break;

        case SLP_OP_BITS:
            o->bits[r] = a = _get(o, s[0]);
            /* (made a mask in a vector only where that is used) */
            if (o->nr_cond[r] != 0 && o->nr_cond[r] == o->nr_use[r])
                return SLP_SUCCESS;
            d = _fpr(o);
            _op(o, X86M_VMASKK, 1, 1, OPS(d, a));
            break;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[r] = d;
    o->inv[r] = inv;
    return SLP_SUCCESS;
}

/* A register with bit l set if lane l of the mask v of p is, for a mask
 * register (its other bits may be anything). */
static uint32_t
_mask_bits(x86_isel_struct * o, slp_val v)
{
    uint32_t d = o->bits[v];

    if (d == SLP_NONE)
    {
        d = _gpr(o);
        o->vec = o->bytes;
        _op(o, X86M_VBITSK, 1, 1, OPS(d, o->map[v]))->imm = o->inv[v];
        o->vec = 0;
    }
    return d;
}

/* a, limbs of L = 32 or 64 bits, shifted by the scalar count n of p, or rotated: by a
 * constant, or by the low 64 bits of an xmm register, which from L on give 0.
 * Without AVX-512 a rotation is the or of two shifts, by j and by L - j (which
 * for j = 0 gives 0). */
static uint32_t
_shift_limbs(x86_isel_struct * o, slp_op_t op, uint32_t a, slp_val n)
{
    int rot = (op == SLP_OP_ROTL || op == SLP_OP_ROTR), vec = o->vec, L = o->limb;
    uint32_t d, e, k, c[2];
    uint64_t w;
    int j;

    if (_const(o, n, &w))
    {
        if (rot)
            w = ((op == SLP_OP_ROTL) ? w : -w) % (unsigned) L;
        if (w == 0)
            return a;
        if (w >= (unsigned) L)
            return _makef(o, 0);
        d = _fpr(o);
        _op(o, (rot && o->evex) ? X86M_VPROLD : (op == SLP_OP_DIV_2EXP) ? X86M_VPSRLD : X86M_VPSLLD,
            1, 1, OPS(d, a))->imm = (int64_t) w;
        if (!rot || o->evex)
            return d;
        e = _fpr(o);
        _op(o, X86M_VPSRLD, 1, 1, OPS(e, a))->imm = (int64_t) (L - w);
        return _vop(o, X86M_VORPD, d, e);
    }

    k = _get(o, n);
    if (rot && o->evex)
    {
        o->vec = 0;
        e = _fpr(o);
        _op(o, X86M_VMOVQ_XR, 1, 1, OPS(e, k));
        o->vec = vec;
        d = _fpr(o);
        _op(o, X86M_VBCAST, 1, 1, OPS(d, e));
        return _vop(o, (op == SLP_OP_ROTL) ? X86M_VPROLVD : X86M_VPRORVD, a, d);
    }

    c[0] = k;
    if (rot)
    {
        c[0] = _unary_imm(o, X86M_ANDI, k, L - 1);
        c[1] = _gpr(o);
        _op(o, X86M_LEA, 1, 1, OPS(c[1], _unary(o, X86M_NEG, c[0])))->imm = L;
    }
    o->vec = 0;
    for (j = 0; j <= rot; j++)
    {
        /* (all 64 bits of the count) */
        e = _fpr(o);
        _op(o, X86M_VMOVQ_XR, 1, 1, OPS(e, c[j]))->single = 0;
        c[j] = e;
    }
    o->vec = vec;
    if (!rot)
        return _vop(o, (op == SLP_OP_MUL_2EXP) ? X86M_VPSLLDX : X86M_VPSRLDX, a, c[0]);
    j = (op == SLP_OP_ROTR);
    d = _vop(o, X86M_VPSLLDX, a, c[j]);
    return _vop(o, X86M_VORPD, d, _vop(o, X86M_VPSRLDX, a, c[1 - j]));
}

/* An ADC or SBB ins of p (operands s) on vectors of limbs.  A carry
 * is a mask, all ones being -1.
 *
 * With AVX-512 the carry out, for any carry in, is the top bit of the majority of
 * a, b and not d, where d is the sum, or of a borrow, that of not a, b and d; or
 * for b = 0 that of a and not d, or of not a and d.
 * Else it takes a compare: d < b for d = a + b, and a < b for a - b, where b may
 * have the carry in added to it if that does not wrap, or is the carry alone; or
 * another for the carry in. */
static void
_carries(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    int add = (ins->op == SLP_OP_ADC), kind, inv = 0, inv2;
    unsigned mop = add ? X86M_VPADDD : X86M_VPSUBD, back = add ? X86M_VPSUBD : X86M_VPADDD;
    uint32_t a, b = SLP_NOREG, c = SLP_NOREG, d, t, e;
    slp_val x, y;

    kind = _slp_carry_kind(&x, &y, o->p, ins);
    a = _get(o, x);
    if (kind != SLP_CARRY_ZERO)
        b = _get(o, y);
    if (kind != SLP_CARRY_NONE)
        c = _get(o, s[2]);

    if (o->evex)
    {
        d = (kind == SLP_CARRY_ZERO) ? a : _vop(o, mop, a, b);
        if (kind != SLP_CARRY_NONE)
            d = _vop(o, back, d, c);
        t = _fpr(o);
        /* (of a, a or d, d: of the first and not the last, or the reverse) */
        if (kind == SLP_CARRY_ZERO)
            _op(o, X86M_VTERNLOG, 1, 3, OPS(t, _copy(o, a, SLP_NOREG), d, d))->imm = add ? 0x10 : 0x08;
        else
            _op(o, X86M_VTERNLOG, 1, 3, OPS(t, _copy(o, a, SLP_NOREG), b, d))->imm = add ? 0xd4 : 0x8e;
        e = _fpr(o);
        _op(o, X86M_VPSRAD, 1, 1, OPS(e, t))->imm = o->limb - 1;
    }
    else if (kind == SLP_CARRY_ZERO)
    {
        d = _vop(o, back, a, c);
        e = _cmp_limbs(o, SLP_OP_LT, add ? d : a, add ? a : d, &inv);
    }
    else if (kind != SLP_CARRY_ANY)
    {
        if (kind == SLP_CARRY_NEAR)
            b = _vop(o, X86M_VPSUBD, b, c);
        d = _vop(o, mop, a, b);
        e = _cmp_limbs(o, SLP_OP_LT, add ? d : a, b, &inv);
    }
    else
    {
        t = _vop(o, mop, a, b);
        d = _vop(o, back, t, c);
        e = _cmp_limbs(o, SLP_OP_LT, add ? t : a, b, &inv);
        t = _cmp_limbs(o, SLP_OP_LT, add ? d : t, add ? t : d, &inv2);
        /* (the or, maybe of what both are negations of) */
        FLINT_ASSERT(inv == inv2);
        e = _vop(o, inv ? X86M_VANDPD : X86M_VORPD, e, t);
    }

    o->map[ins->out0] = d;
    o->map[ins->out0 + 1] = e;
    o->inv[ins->out0 + 1] = inv;
}

/* A vector register with w in all lanes of 64 bits. */
static uint32_t
_lanes_64(x86_isel_struct * o, uint64_t w)
{
    uint32_t a, d;
    int vec = o->vec;

    o->vec = 0;
    a = _fpr(o);
    _op(o, X86M_VMOVQ_XR, 1, 1, OPS(a, _make(o, w)))->single = 0;
    o->vec = vec;
    d = _fpr(o);
    _op(o, X86M_VBCAST, 1, 1, OPS(d, a))->single = 0;
    return d;
}

/* Registers made where they were first needed are not used again from here on, as
 * that code may not have been run (that in an arm), or was moved (that in a loop). */
static void
_new_epoch(x86_isel_struct * o)
{
    o->epoch++;
    o->odd = o->low = SLP_NOREG;
}

/* A register with ones in the odd lanes of 32 bits and zeros in the others. */
static uint32_t
_odd_ones(x86_isel_struct * o)
{
    if (o->odd == SLP_NOREG)
        o->odd = _lanes_64(o, UINT64_C(0xffffffff00000000));
    return o->odd;
}

/* A register with 2^32 - 1 in all lanes of 64 bits. */
static uint32_t
_low_ones(x86_isel_struct * o)
{
    if (o->low == SLP_NOREG)
        o->low = _makef(o, UINT32_MAX);
    return o->low;
}

/* The even lanes of a, and the odd ones of b. */
static uint32_t
_mix_lanes(x86_isel_struct * o, uint32_t a, uint32_t b)
{
    uint32_t d = _fpr(o);

    if (o->evex)
        _op(o, X86M_VPICK, 1, 3, OPS(d, _copy(o, b, SLP_NOREG), _odd_ones(o), a));
    else
        _op(o, X86M_VBLEND, 1, 2, OPS(d, a, b))->imm = 0xaa;
    return d;
}

static uint32_t
_vunary(x86_isel_struct * o, unsigned op, uint32_t a, int imm)
{
    uint32_t d = _fpr(o);

    _op(o, op, 1, 1, OPS(d, a))->imm = imm;
    return d;
}

/* The 8 lanes of 32 bits of a, which fit in sz = 1 or 2 bytes, in the low 8 sz bytes
 * of a register (without AVX-512, which has a store for that). */
static uint32_t
_pack(x86_isel_struct * o, uint32_t a, int sz)
{
    uint32_t t = _vec(o), d = _vec(o);

    _op(o, X86M_VHIGH, 1, 1, OPS(t, a))->imm = 1;
    o->m->ins[o->m->nr_ins - 1].vec = 32;
    _op(o, X86M_VPACKUSDW, 1, 2, OPS(d, a, t))->vec = 16;
    if (sz == 1)
    {
        t = d;
        d = _vec(o);
        _op(o, X86M_VPACKUSWB, 1, 2, OPS(d, t, t))->vec = 16;
    }
    return d;
}

/* Sets low to v of p, a vector of limbs of 32 bits, in the low halves of lanes
 * of 64: its even lanes, and its odd ones. */
static void
_low_halves(x86_isel_struct * o, uint32_t * low, slp_val v)
{
    slp_val_info_srcptr info = o->p->vals + v;
    const x86_pair_struct * x = o->pair + v;
    int factor = (o->pairs.nr_mul[v] == o->pairs.nr_use[v]);

    /* (a low half is there; others are made only for a value that is but a
       factor, and so not needed as one vector too) */
    if (x->low[0] != SLP_NONE && (factor || o->pairs.op[info->aux].kind != SLP_PAIR_SHIFT))
    {
        low[0] = x->low[0];
        low[1] = x->low[1];
    }
    else if (o->pairs.lo[v] != SLP_NONE && factor)
    {
        low[0] = _vunary(o, X86M_VMOVSHDUP, x->even, 0);
        low[1] = _vunary(o, X86M_VMOVSHDUP, x->odd, 0);
    }
    else
    {
        low[0] = low[1] = _get(o, v);
        if (info->kind != SLP_VAL_INS || o->p->ins[info->aux].op != SLP_OP_BROADCAST)
            low[1] = _vunary(o, X86M_VMOVSHDUP, low[0], 0);
    }
}

/* The high and low halves of numbers of 64 bits, those of the even lanes in e
 * and of the odd ones in f, as limbs. */
static uint32_t
_high_limbs(x86_isel_struct * o, uint32_t e, uint32_t f)
{
    return _mix_lanes(o, _vunary(o, X86M_VMOVSHDUP, e, 0), f);
}

static uint32_t
_low_limbs(x86_isel_struct * o, uint32_t e, uint32_t f)
{
    return _mix_lanes(o, e, _vunary(o, X86M_VMOVSLDUP, f, 0));
}

/* Makes the halves lo (unless SLP_NONE) and hi of p from the numbers e and f,
 * and keeps those.  What is not used of all this is left to _slp_mir_dce. */
static void
_set_pair(x86_isel_struct * o, slp_val lo, slp_val hi, uint32_t e, uint32_t f)
{
    x86_pair_struct * x = o->pair + hi;

    if (lo != SLP_NONE)
        o->map[lo] = _low_limbs(o, e, f);
    o->map[hi] = _high_limbs(o, e, f);
    if (lo == SLP_NONE)
        return;
    x->even = e;
    x->odd = f;
    o->pair[lo].low[0] = e;
    o->pair[lo].low[1] = f;
}

/* Pairs (see _slp_pairs) ****************************************************/

/* Sets r to lo and hi of p as numbers of 64 bits: of the even lanes, and of the
 * odd ones. */
static void
_get_pair(x86_isel_struct * o, uint32_t * r, slp_val lo, slp_val hi)
{
    uint32_t a;

    if (o->pairs.lo[hi] == lo)
    {
        r[0] = o->pair[hi].even;
        r[1] = o->pair[hi].odd;
        FLINT_ASSERT(r[0] != SLP_NONE && r[1] != SLP_NONE);
        return;
    }

    a = _get(o, lo);
    if (_slp_zero_lanes(o->p, lo) && _slp_zero_lanes(o->p, hi))
        r[0] = r[1] = a;
    else if (_slp_zero_lanes(o->p, hi))
    {
        r[0] = _mix_lanes(o, a, _get(o, hi));
        r[1] = _vunary(o, X86M_VPSRLQ, a, 32);
    }
    else
    {
        r[0] = _mix_lanes(o, a, _vunary(o, X86M_VMOVSLDUP, _get(o, hi), 0));
        r[1] = _mix_lanes(o, _vunary(o, X86M_VMOVSHDUP, a, 0), _get(o, hi));
    }
}

/* The registers to copy the nr values s of p from into those of the values from
 * in on, carried by a loop, for those in pairs (the numbers of the even lanes
 * into that of the low half, and of the odd ones into the other), SLP_NONE for
 * the others; or NULL if there are none. */
static uint32_t *
_pairs_in(x86_isel_struct * o, slp_val in, const slp_val * s, slong nr)
{
    uint32_t * t = NULL, r[2];
    slong k, j;

    for (k = 0; k < nr; k++)
        if (o->pairs.next[in + k] != SLP_NONE)
        {
            if (t == NULL)
            {
                t = _slp_arena_alloc(o->a, nr * sizeof(uint32_t));
                for (j = 0; j < nr; j++)
                    t[j] = SLP_NONE;
            }
            j = o->pairs.next[in + k] - in;
            o->vec = o->bytes;
            _get_pair(o, r, s[k], s[j]);
            o->vec = 0;
            t[k] = r[0];
            t[j] = r[1];
        }
    return t;
}

/* Sets the nr values from r on, in pairs as those from in on, from c. */
static void
_pairs_set(x86_isel_struct * o, slp_val r, slp_val in, const uint32_t * c, slong nr)
{
    slong k, j;

    o->vec = o->bytes;
    for (k = 0; k < nr; k++)
        if (o->pairs.next[in + k] != SLP_NONE)
        {
            j = o->pairs.next[in + k] - in;
            _set_pair(o, r + k, r + j, c[k], c[j]);
        }
    o->vec = 0;
}

/* The instruction ins of p, if it is one on pairs and is made on those alone: then
 * returns 1. */
static int
_paired(x86_isel_struct * o, slp_ins_srcptr ins)
{
    const slp_pair_op_struct * y = o->pairs.op + (ins - o->p->ins);
    slp_val r = ins->out0;
    x86_pair_struct * x = o->pair + r;
    uint32_t a[2], b[2], c;

    if (y->kind == SLP_PAIR_NONE || y->kind == SLP_PAIR_SKIP)
        return y->kind == SLP_PAIR_SKIP;

    _get_pair(o, a, y->a[0], y->a[1]);
    if (y->kind == SLP_PAIR_SUM)
    {
        _get_pair(o, b, y->b[0], y->b[1]);
        a[0] = _vop(o, X86M_VPADDQ, a[0], b[0]);
        a[1] = _vop(o, X86M_VPADDQ, a[1], b[1]);
        _set_pair(o, o->pairs.lo[r], r, a[0], a[1]);
        return 1;
    }

    /* (these as limbs too, as if no pairs) */
    if (y->kind == SLP_PAIR_MIN)
    {
        c = _lanes_64(o, y->c << 32);
        x->even = _vop(o, X86M_VPMINUD, a[0], _vop(o, X86M_VPSUBD, a[0], c));
        x->odd = _vop(o, X86M_VPMINUD, a[1], _vop(o, X86M_VPSUBD, a[1], c));
    }
    else
    {
        x->low[0] = _vunary(o, X86M_VPSRLQ, a[0], (int) y->c);
        x->low[1] = _vunary(o, X86M_VPSRLQ, a[1], (int) y->c);
    }
    return 0;
}

/* The product of x and y of p, vectors of limbs of 32 bits: its halves lo
 * (unless SLP_NONE) and hi of p. */
static void
_mul_limbs(x86_isel_struct * o, slp_val lo, slp_val hi, slp_val x, slp_val y)
{
    uint32_t a[2], b[2], e, f;

    _low_halves(o, a, x);
    if (x == y)
        b[0] = a[0], b[1] = a[1];
    else
        _low_halves(o, b, y);
    e = _vop(o, X86M_VPMULUDQ, a[0], b[0]);
    f = _vop(o, X86M_VPMULUDQ, a[1], b[1]);
    _set_pair(o, lo, hi, e, f);
}

/* The high halves of the limbs of 64 bits of v of p, in the low ones. */
static uint32_t
_high_halves(x86_isel_struct * o, slp_val v)
{
    if (o->high_at[v] != 0 && o->high_at[v] != o->epoch)
    {
        o->high[v] = _vunary(o, X86M_VPSRLD, _get(o, v), 32);
        o->high_at[v] = o->epoch;
    }
    return o->high[v];
}

/* The product of x and y of p, vectors of limbs of 64 bits: its halves lo (unless
 * SLP_NONE) and hi of p, by four products of halves of them.  With these a0 b0, a1 b0
 * and so on, none of the sums t = a1 b0 + floor(a0 b0 / 2^32), u = a0 b1 + t mod 2^32
 * and hi = a1 b1 + floor(t / 2^32) + floor(u / 2^32) wraps, and lo is
 * u 2^32 + a0 b0 mod 2^32. */
static void
_mul_wide(x86_isel_struct * o, slp_val lo, slp_val hi, slp_val x, slp_val y)
{
    uint32_t a0 = _get(o, x), b0 = _get(o, y), a1 = _high_halves(o, x), b1 = _high_halves(o, y);
    uint32_t p00, p01, p10, p11, t, u, d;

    p00 = _vop(o, X86M_VPMULUDQ, a0, b0);
    p01 = _vop(o, X86M_VPMULUDQ, a0, b1);
    p10 = (x == y) ? p01 : _vop(o, X86M_VPMULUDQ, a1, b0);
    p11 = _vop(o, X86M_VPMULUDQ, a1, b1);
    t = _vop(o, X86M_VPADDD, p10, _vunary(o, X86M_VPSRLD, p00, 32));
    u = _vop(o, X86M_VPADDD, p01, _vop(o, X86M_VANDPD, t, _low_ones(o)));
    d = _vop(o, X86M_VPADDD, p11, _vunary(o, X86M_VPSRLD, t, 32));
    o->map[hi] = _vop(o, X86M_VPADDD, d, _vunary(o, X86M_VPSRLD, u, 32));
    if (lo == SLP_NONE)
        return;

    u = _vunary(o, X86M_VPSLLD, u, 32);
    d = _fpr(o);
    if (o->evex)
        _op(o, X86M_VPICK, 1, 3, OPS(d, _copy(o, p00, SLP_NOREG), _low_ones(o), u));
    else
    {
        /* (of lanes of 32 bits) */
        slp_mins_struct * z = _op(o, X86M_VBLEND, 1, 2, OPS(d, p00, u));

        z->imm = 0xaa;
        z->single = 1;
    }
    o->map[lo] = d;
}

/* The low half of that product: by an op of its own with AVX-512, else by three
 * products of halves. */
static uint32_t
_mul_low(x86_isel_struct * o, slp_val x, slp_val y)
{
    uint32_t a = _get(o, x), b = _get(o, y), t;

    if (o->limb == 32 || o->evex)
        return _vop(o, X86M_VPMULLD, a, b);
    t = _vop(o, X86M_VPMULUDQ, a, _high_halves(o, y));
    if (x != y)
        t = _vop(o, X86M_VPADDD, t, _vop(o, X86M_VPMULUDQ, _high_halves(o, x), b));
    t = _vunary(o, X86M_VPSLLD, t, (x == y) ? 33 : 32);
    return _vop(o, X86M_VPADDD, t, _vop(o, X86M_VPMULUDQ, a, b));
}

/* An arithmetic instruction ins of p (operands s) on vectors of limbs of 32 bits, or
 * of 64. */
static int
_limbs(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    uint32_t a, b, d, t;
    unsigned mop;
    int inv;

    if (o->pair != NULL && _paired(o, ins))
        return SLP_SUCCESS;
    a = _get(o, s[0]);

    switch (op)
    {
        case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP: case SLP_OP_ROTL: case SLP_OP_ROTR:
            d = _shift_limbs(o, op, a, s[1]);
            break;

        case SLP_OP_ADD: mop = X86M_VPADDD; goto rrr;
        case SLP_OP_SUB: mop = X86M_VPSUBD; goto rrr;
        case SLP_OP_MUL:
            if (o->half != NULL && o->half[ins - o->p->ins] == 1)
            {
                /* (of the low halves) */
                a = _get(o, _slp_half_of(o->p, s[0]));
                d = _vop(o, X86M_VPMULUDQ, a, _get(o, _slp_half_of(o->p, s[1])));
                break;
            }
            /* fall through */
        case SLP_OP_MULLO: d = _mul_low(o, s[0], s[1]); break;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            mop = (op == SLP_OP_MIN) ? X86M_VPMINUD : X86M_VPMAXUD;
            if (o->limb == 32 || o->evex)
                goto rrr;
            /* (a where a < b, or b < a, else b) */
            b = _get(o, s[1]);
            d = _fpr(o);
            if (op == SLP_OP_MIN) mop = _cmp_limbs(o, SLP_OP_LT, a, b, &inv);
            else mop = _cmp_limbs(o, SLP_OP_LT, b, a, &inv);
            FLINT_ASSERT(!inv);
            _op(o, X86M_VBLENDV, 1, 3, OPS(d, mop, a, b));
            break;
        /* (the bits, as of floats) */
        case SLP_OP_AND: mop = X86M_VANDPD; goto rrr;
        case SLP_OP_OR: mop = X86M_VORPD; goto rrr;
        case SLP_OP_XOR: mop = X86M_VXORPD; goto rrr;
        rrr:
            d = _vop(o, mop, a, _get(o, s[1]));
            break;

        case SLP_OP_SQR:
            d = _mul_low(o, s[0], s[0]);
            break;

        case SLP_OP_NEG:
            d = _vop(o, X86M_VPSUBD, _makef(o, 0), a);
            break;

        case SLP_OP_NOT:
            d = _vop(o, X86M_VXORPD, a, _makef(o, _fones(o)));
            break;

        case SLP_OP_MULHI:
            if (o->limb == 64) _mul_wide(o, SLP_NONE, ins->out0, s[0], s[1]);
            else _mul_limbs(o, SLP_NONE, ins->out0, s[0], s[1]);
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
            _carries(o, ins, s);
            return SLP_SUCCESS;

        case SLP_OP_MULFULL:
            if (o->limb == 64) _mul_wide(o, ins->out0, ins->out0 + 1, s[0], s[1]);
            else _mul_limbs(o, ins->out0, ins->out0 + 1, s[0], s[1]);
            return SLP_SUCCESS;

        case SLP_OP_FMA:
            d = _mul_low(o, s[0], s[1]);
            d = _vop(o, X86M_VPADDD, d, _get(o, s[2]));
            break;

        case SLP_OP_MADD52LO:
        case SLP_OP_MADD52HI:
            b = _get(o, s[1]);
            mop = (op == SLP_OP_MADD52LO) ? X86M_VPMADD52LUQ : X86M_VPMADD52HUQ;
            t = _copy(o, _get(o, s[2]), SLP_NOREG);
            d = _fpr(o);
            _op(o, mop, 1, 3, OPS(d, t, a, b));
            break;

        default:
            return SLP_ERR_UNSUPPORTED;
    }

    o->map[ins->out0] = d;
    return SLP_SUCCESS;
}

/* The vector a with its w lanes moved as the PERM ix does, a rotation or an
 * exchange. */
static uint32_t
_perm(x86_isel_struct * o, uint32_t a, const uint8_t * ix, int w)
{
    int k, kind = _slp_perm_kind(&k, ix, w), rotate = (kind == SLP_PERM_ROTATE);
    uint32_t t;

    FLINT_ASSERT(rotate || kind == SLP_PERM_EXCHANGE);
    /* (in 128 bits, which takes less time) */
    if (!rotate && k <= (o->single ? 2 : 1))
        return !o->single ? _vunary(o, X86M_VPERMILPD, a, 0x55 & ((1 << w) - 1))
                          : _vunary(o, X86M_VPERMILPS, a, (k == 1) ? 0xb1 : 0x4e);

    if (o->single && k % 2 != 0)
    {
        if (o->evex)
        {
            t = _vop(o, X86M_VALIGND, a, a);
            o->m->ins[o->m->nr_ins - 1].imm = k;
            return t;
        }
        /* (the halves swapped, and then in each) */
        t = _vunary(o, X86M_VPERMPD, a, 0x4e);
        t = (k < 4) ? _vop(o, X86M_VPALIGNR, t, a) : _vop(o, X86M_VPALIGNR, a, t);
        o->m->ins[o->m->nr_ins - 1].imm = 4 * (k % 4);
        return t;
    }

    /* lanes of 64 bits */
    if (o->single)
    {
        k /= 2;
        w /= 2;
    }
    if (rotate && w == 8)
    {
        t = _vop(o, X86M_VALIGNQ, a, a);
        o->m->ins[o->m->nr_ins - 1].imm = k;
        return t;
    }
    /* (exchanges in 256 bits are by 2) */
    if (!rotate)
        k = 2;
    return _vunary(o, X86M_VPERMPD, a, (0xe4e4 >> (2 * k)) & 0xff);
}

/* The vector of the n scalars s of p: by pairs up to 128 bits, and then these. */
static uint32_t
_gather(x86_isel_struct * o, const slp_val * s, int n)
{
    uint32_t e[64], d;
    int l, k, q = o->single ? 4 : 2;

    FLINT_ASSERT(n == q * o->bytes / 16);
    for (l = 0; l < n; l++)
    {
        for (k = 0; k < l && s[k] != s[l]; k++) ;
        e[l] = (k < l) ? e[k] : _lane(o, s[l]);
    }
    for ( ; q > 1; q /= 2, n /= 2)
        for (l = 0; l < n; l += 2)
        {
            d = _fpr(o);
            _op(o, (q == 4) ? X86M_VUNPCKS : X86M_VUNPCKD, 1, 2, OPS(d, e[l], e[l + 1]))->single = 0;
            e[l / 2] = d;
        }
    o->vec = o->bytes;
    for (l = 1; l < n; l++)
    {
        d = _fpr(o);
        _op(o, X86M_VINSERT, 1, 2, OPS(d, e[0], e[l]))->imm = l;
        o->m->ins[o->m->nr_ins - 1].single = 0;
        e[0] = d;
    }
    o->vec = 0;
    return e[0];
}

/* An instruction ins of p (operands s) that makes a vector, or is an EXTRACT
 * from one. */
static int
_vector(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_val r = ins->out0;
    int q = o->single ? 4 : 2, st = SLP_SUCCESS;
    uint32_t a, b, d;
    uint64_t c;

    if (!o->fl && !o->vlimb)
        return SLP_ERR_UNSUPPORTED;

    if (ins->op == SLP_OP_SEL || (o->p->vals[r].type == SLP_CARRY && ins->op != SLP_OP_EXTRACT
                && ins->op != SLP_OP_BROADCAST && ins->op != SLP_OP_INSERT && ins->op != SLP_OP_PERM))
    {
        o->vec = o->bytes;
        st = _mask(o, ins, s);
        o->vec = 0;
        return st;
    }

    /* (floats made in here are vectors, and those that are not, xmm
       registers, are made with o->vec = 0, by ops marked with vec) */
    switch (ins->op)
    {
        case SLP_OP_EXTRACT:
        {
            int l = (int) s[1];

            a = _get(o, s[0]);
            FLINT_ASSERT(l < q * o->bytes / 16);
            if (l >= q)
            {
                /* (128 bits, of q lanes) */
                d = _fpr(o);
                _op(o, X86M_VHIGH, 1, 1, OPS(d, a))->imm = l / q;
                o->m->ins[o->m->nr_ins - 1].vec = o->bytes;
                a = d;
                l %= q;
            }
            else if (l == 0)
            {
                d = _fpr(o);
                _op(o, X86M_VLOW, 1, 1, OPS(d, a))->vec = o->bytes;
                a = d;
            }
            if (l != 0)
            {
                d = _fpr(o);
                _op(o, X86M_VLANE, 1, 1, OPS(d, a))->imm = l;
                o->m->ins[o->m->nr_ins - 1].vec = o->bytes;
                a = d;
            }
            if (!_isf(o, r))
            {
                /* (a limb, or a bit of the lane of a mask) */
                d = _gpr(o);
                _op(o, X86M_VMOVQ_RX, 1, 1, OPS(d, a));
                a = (o->p->vals[r].type == SLP_CARRY) ? _unary_imm(o, X86M_ANDI, d, 1) : d;
            }
            o->map[r] = a;
            return SLP_SUCCESS;
        }

        case SLP_OP_MOVE:
            o->map[r] = _get(o, s[0]);
            return SLP_SUCCESS;

        case SLP_OP_PERM:
            a = _get(o, s[0]);
            o->vec = o->bytes;
            o->map[r] = _perm(o, a, o->p->perm + s[1], o->p->vals[r].lanes);
            o->vec = 0;
            return SLP_SUCCESS;

        case SLP_OP_BROADCAST:
            if (o->gather != NULL && o->gather[o->ix] != SLP_GATHER_NONE)
                return SLP_SUCCESS;
            if (_const(o, s[0], &c))
            {
                o->vec = o->bytes;
                o->map[r] = _makef(o, (o->p->vals[r].type == SLP_MAIN) ? c : (c == 0) ? 0 : _fones(o));
                o->vec = 0;
                return SLP_SUCCESS;
            }
            a = _lane(o, s[0]);
            o->vec = o->bytes;
            d = _fpr(o);
            _op(o, X86M_VBCAST, 1, 1, OPS(d, a));
            o->map[r] = d;
            /* (its high halves here too, as often it is made before a loop with the
               products, for wherever it is used) */
            if (o->high != NULL && o->nr_mul[r] != 0)
            {
                _high_halves(o, r);
                o->high_at[r] = 0;
            }
            o->vec = 0;
            return SLP_SUCCESS;

        case SLP_OP_INSERT:
            /* the scalar in every lane, taken in the one, by an immediate, or
               with AVX-512, whose registers from 16 on that does not reach,
               under a mask; or all lanes at once */
            if (o->gather != NULL && o->gather[o->ix] != SLP_GATHER_NONE)
            {
                slp_val x[64];

                if (o->gather[o->ix] == SLP_GATHER_END)
                {
                    _slp_gather_lanes(x, o->p, o->ix);
                    o->map[r] = _gather(o, x, o->p->vals[r].lanes);
                }
                return SLP_SUCCESS;
            }
            a = _get(o, s[0]);
            b = _lane(o, s[1]);
            o->vec = o->bytes;
            if (o->evex)
            {
                a = _copy(o, a, SLP_NOREG);
                d = _fpr(o);
                _op(o, X86M_VBCASTK, 1, 3, OPS(d, a, b, _make(o, UINT64_C(1) << s[2])));
            }
            else
            {
                uint32_t t = _fpr(o);

                _op(o, X86M_VBCAST, 1, 1, OPS(t, b));
                d = _fpr(o);
                _op(o, X86M_VBLEND, 1, 2, OPS(d, a, t))->imm = 1 << s[2];
            }
            o->vec = 0;
            o->map[r] = d;
            return SLP_SUCCESS;

        default:
            if (o->fl && !_float_op((slp_op_t) ins->op))
                return SLP_ERR_UNSUPPORTED;
            o->vec = o->bytes;
            st = o->fl ? _float(o, ins, s) : _limbs(o, ins, s);
            o->vec = 0;
            return st;
    }
}

/* Instructions **************************************************************/

/* The CALL ins (operands s). */
static void
_call(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    const slp_iface_struct * I = o->m->iface + s[ins->nr_in];
    uint32_t v[UINT8_MAX];
    slong k;

    for (k = 0; k < ins->nr_in; k++)
        if (I->in[k] != SLP_NONE)
            v[k] = _get(o, s[k]);
    _slp_isel_call(o->m, s[ins->nr_in], v, v);
    for (k = 0; k < ins->nr_out; k++)
        if (I->out[k] != SLP_NONE)
            _set(o, ins->out0 + k, v[k]);
}

static int
_instruction(x86_isel_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_srcptr p = o->p;
    slp_op_t op = (slp_op_t) ins->op;
    slp_val r = ins->out0;
    int type = (ins->nr_in > 0 && s[0] != SLP_NONE) ? p->vals[s[0]].type : SLP_Z64;
    int z64 = (type == SLP_Z64), carry = (type == SLP_CARRY);
    uint32_t d, e, f, a, b;
    int64_t c;
    uint64_t w;
    int st;

    /* (parallel copies hold at most 255 registers) */
    if (op <= SLP_OP_FI && ins->nr_in >= 255)
        return SLP_ERR_UNSUPPORTED;

    /* (an address that the pointers of the loop make) */
    if (o->scan.skip[o->ix])
        return SLP_SUCCESS;

    /* (the pointers left by a loop are for the loop right after it) */
    if (op <= SLP_OP_FI && op != SLP_OP_LOOP_BEGIN && op != SLP_OP_LOOP_END)
        o->nr_ends = 0;

    /* (a value kept in rdx in a block is not kept out of it, where its
       range would go around the loop, over other uses of rdx) */
    if (op <= SLP_OP_FI || op == SLP_OP_CALL)
        o->rdx_val = SLP_NONE;
    /* (nor is what was made in an arm) */
    if (op <= SLP_OP_FI || op == SLP_OP_CALL)
        o->odd = SLP_NOREG;

    if (op > SLP_OP_FI && _slp_op_index(op) < 0
            && ((r != SLP_NONE && p->vals[r].lanes > 1) || op == SLP_OP_EXTRACT || op == SLP_OP_ANY))
        return _vector(o, ins, s);
    if (o->fl && type == SLP_MAIN && _float_op(op))
        return _float(o, ins, s);
    if (type == SLP_MAIN && o->limb != 0 && o->limb < 64 && (st = _narrow(o, ins, s)) >= 0)
        return st;

    switch (op)
    {
        case SLP_OP_LOOP_BEGIN:
        {
            slong k, nr = ins->nr_in - 1;
            int32_t min = (int32_t) s[ins->nr_in];
            uint32_t * c, index = SLP_NONE;
            x86_block_struct * B = o->block + o->depth++;
            int skip = (min < 1 && !(_const(o, s[0], &w) && w != 0));

            c = _carried(o, B, r, nr);
            B->from2 = o->pair ? _pairs_in(o, r + 1, s + 1, nr) : NULL;
            o->from2 = B->from2;
            B->n = s[0];
            B->init = s + 1;
            B->exit = skip ? _slp_mir_label(o->m) : SLP_NONE;
            B->cnt = SLP_NONE;
            B->from = -1;
            B->u = _nr_copies(p, o->ix);
            B->seam = 0;
            B->carry = c;
            B->trip = SLP_NONE;
            B->ptrs = _pointers(o, o->ix, B->u);
            o->nr_ends = 0;

            /* (u is a power of two, as _slp_unroll makes it) */
            if (B->u & (B->u - 1))
                return SLP_ERR_UNSUPPORTED;

            if (!B->ptrs)
            {
                index = _gpr(o);
                _op(o, X86M_MOVI, 1, 0, OPS(index))->imm = 0;
            }
            if (B->u > 1)
                _enter(o, B, c, s[0], s + 1, nr, skip);
            else if (B->flags || B->ptrs)
            {
                /* the test first, which would end a carry in (also when
                   there is none, as testing n may then be folded into
                   what makes it) */
                if (skip)
                    _jcc(o, _zero(o, _get(o, s[0])), X86_E, B->exit);
                B->cnt = _gpr(o);
                B->from = o->m->nr_ins;
                _copy_in(o, c, s + 1, nr, B->cnt, _get(o, s[0]), B->over);
            }
            else
            {
                _copy_in(o, c, s + 1, nr, SLP_NONE, SLP_NONE, B->over);
                if (skip)
                    _jcc(o, _zero(o, _get(o, s[0])), X86_E, B->exit);
            }

            if (B->u == 1)
            {
                B->late = (B->cnt != SLP_NONE);
                B->head = _slp_mir_label(o->m);
                B->pre = o->m->nr_ins;
            }
            _label(o, B->head);
            B->top = B->seg = o->m->nr_ins;

            o->map[r] = index;
            for (k = 0; k < nr; k++)
                _set(o, r + 1 + k, c[k]);
            o->from2 = NULL;
            if (B->from2 != NULL)
                _pairs_set(o, r + 1, r + 1, c, nr);
            return SLP_SUCCESS;
        }

        case SLP_OP_LOOP_END:
        {
            slong k, nr = ins->nr_in;
            slp_val ix = s[nr];
            x86_block_struct * B = o->block + --o->depth;
            const uint32_t * c = B->carry;
            uint32_t * from2 = (B->from2 != NULL) ? _pairs_in(o, ix + 1, s, nr) : NULL;

            o->from2 = from2;

            /* (the registers that the end of the loop writes) */
            {
                uint32_t * x = _slp_arena_alloc(o->a, (2 * nr + o->nr_pt + 2) * sizeof(uint32_t));
                slong nx = 0;

                for (k = 0; k < nr; k++)
                {
                    x[nx++] = c[k];
                    if (B->u > 1 && B->alt[k] != SLP_NONE)
                        x[nx++] = B->alt[k];
                }
                for (k = 0; k < o->nr_pt; k++)
                    x[nx++] = o->pt[k].reg;
                if (o->map[ix] != SLP_NONE)
                    x[nx++] = o->map[ix];
                if (B->cnt != SLP_NONE)
                    x[nx++] = B->cnt;
                _hoist_rdx(o, B, x, nx);
            }

            if (B->ptrs)
            {
                /* the body is straight: its carry chains are scheduled,
                   and its pointers stepped by lea, which leaves the flags */
                _schedule(o, B, c, s, nr);
                for (k = 0; k < o->nr_pt; k++)
                    if (o->pt[k].dup < 0)
                        _op(o, X86M_LEA, 1, 1, OPS(o->pt[k].reg, o->pt[k].reg))->imm = o->pt[k].step;
                _coalesce(o, B->seg, _read(o, B, B->u - 1, nr), c, s, nr, from2);
                _copy_in(o, c, s, nr, SLP_NONE, SLP_NONE, 0);
                _count_down(o, B);

                /* a pointer from the element 0 by one element is left at
                   element n (also when the loop runs no times) */
                o->nr_ends = 0;
                o->ends = _slp_arena_alloc(o->a, FLINT_MAX(o->nr_pt, 1) * sizeof(slp_ptr_struct));
                for (k = 0; k < o->nr_pt; k++)
                    if (o->pt[k].x == SLP_NONE && o->pt[k].dup < 0
                            && o->pt[k].step == _slp_elem_size(p, o->pt[k].arr))
                    {
                        o->ends[o->nr_ends] = o->pt[k];
                        o->ends[o->nr_ends++].addr = B->n;
                    }
                o->nr_pt = 0;
            }
            else
            {
                uint32_t i, i0 = o->map[ix], d1 = i0;

                _coalesce(o, B->seg, _read(o, B, B->u - 1, nr), c, s, nr, from2);

                /* the index stepped in its register, unless a next value is it */
                for (k = 0; k < nr && (_const(o, s[k], &w) || o->map[s[k]] != i0); k++)
                    ;
                if (k == nr)
                {
                    _op(o, X86M_LEA, 1, 1, OPS(i0, i0))->imm = 1;
                    i = i0;
                    d1 = SLP_NONE;
                }
                else
                {
                    i = _gpr(o);
                    _op(o, X86M_LEA, 1, 1, OPS(i, i0))->imm = 1;
                }

                _copy_in(o, c, s, nr, d1, i, 0);
                if (B->flags)
                    _count_down(o, B);
                else if (B->u > 1)
                {
                    f = _flags(o, X86_L);
                    _op(o, X86M_CMP, 1, 2, OPS(f, i, B->trip));
                    _jcc(o, f, X86_L, B->head);
                }
                else
                    _jcc(o, _cmp_reg(o, i, B->n, X86_L), X86_L, B->head);
            }

            if (B->exit != SLP_NONE && B->late)
            {
                /* (tested before the copy in) */
                uint32_t done = _slp_mir_label(o->m);

                _op(o, X86M_JMP, 0, 0, NULL)->aux = done;
                _label(o, B->exit);
                o->from2 = B->from2;
                _copy_in(o, c, B->init, nr, SLP_NONE, SLP_NONE, B->over);
                _label(o, done);
            }
            else if (B->exit != SLP_NONE)
                _label(o, B->exit);

            /* a result in the flags is a copy of them, so that _slp_flags
               moving it (if it is live where they are written) leaves the
               loop alone */
            for (k = 0; k < nr; k++)
                if (o->m->vreg[c[k]].cls == SLP_RC_FLAGS)
                {
                    f = _flags(o, o->m->vreg[c[k]].cc);
                    _op(o, SLP_MIR_COPY, 1, 1, OPS(f, c[k]));
                    _set(o, r + k, f);
                }
                else
                    _set(o, r + k, c[k]);
            o->from2 = NULL;
            if (B->from2 != NULL)
                _pairs_set(o, r, ix + 1, c, nr);
            return SLP_SUCCESS;
        }

        case SLP_OP_SEAM:
        {
            /* the next values of a copy to the registers of the next,
               which starts at the next label */
            x86_block_struct * B = o->block + o->depth - 1;
            slong k, nr = ins->nr_in, j = ++B->seam;
            const uint32_t * c = _read(o, B, j, nr);

            if (B->ptrs)
                _schedule(o, B, c, s, nr);
            _coalesce(o, B->seg, _read(o, B, j - 1, nr), c, s, nr, NULL);
            _copy_in(o, c, s, nr, SLP_NONE, SLP_NONE, 0);
            _label(o, B->head + j);
            B->seg = o->m->nr_ins;

            for (k = 0; k < nr; k++)
                _set(o, r + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_DO_BEGIN:
        {
            slong k, nr = ins->nr_in;
            uint32_t * c = _regs(o, s, nr);
            x86_block_struct * B = o->block + o->depth++;

            _copy_in(o, c, s, nr, SLP_NONE, SLP_NONE, 0);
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
            x86_block_struct * B = o->block + --o->depth;
            int cc;

            if (_in_flags(o, s[0]))
            {
                /* the copy leaves the flags alone */
                f = _cond(o, s[0], &cc);
                _copy_in(o, c, s + 1, nr, SLP_NONE, SLP_NONE, 0);
                _jcc(o, f, cc, B->head);
            }
            else
            {
                uint32_t t = _gpr(o);

                _copy_in(o, c, s + 1, nr, t, _get(o, s[0]), 0);
                _jcc(o, _zero(o, t), X86_NE, B->head);
            }

            for (k = 0; k < nr; k++)
                _set(o, r + k, c[k]);
            return SLP_SUCCESS;
        }

        case SLP_OP_IF:
        {
            x86_block_struct * B = o->block + o->depth++;

            B->head = _slp_mir_label(o->m);
            B->fi = _slp_mir_label(o->m);
            B->has_else = 0;
            if (_in_flags(o, s[0]))
                _jcc(o, o->map[s[0]], _cc(o, s[0]) ^ 1, B->head);
            else
                _jcc(o, _zero(o, _get(o, s[0])), X86_E, B->head);
            return SLP_SUCCESS;
        }

        case SLP_OP_ELSE:
        {
            x86_block_struct * B = o->block + o->depth - 1;

            B->res = _regs(o, s, ins->nr_in);
            B->has_else = 1;
            _copy_in(o, B->res, s, ins->nr_in, SLP_NONE, SLP_NONE, 0);
            _op(o, X86M_JMP, 0, 0, NULL)->aux = B->fi;
            _label(o, B->head);
            _new_epoch(o);
            return SLP_SUCCESS;
        }

        case SLP_OP_FI:
        {
            x86_block_struct * B = o->block + --o->depth;
            slong k;

            _new_epoch(o);
            if (!B->has_else)
            {
                _label(o, B->head);
                return SLP_SUCCESS;
            }

            _copy_in(o, B->res, s, ins->nr_in, SLP_NONE, SLP_NONE, 0);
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
                uint32_t u[UINT8_MAX];
                slong k;

                for (k = 0; k < o->m->self->nr_out; k++)
                    if (o->m->self->out[k] != SLP_NONE)
                        u[k] = _get(o, s[k]);
                _slp_isel_return(o->m, SLP_NONE, u, s);
                return SLP_SUCCESS;
            }
            /* (as SysV: words in rax and rdx, doubles in xmm0 and xmm1,
               each in order) */
            static const uint8_t ret[2] = { X86_RAX, X86_RDX };
            uint32_t v[2];
            slong k, n = 0, nr = 0, nf = 0;

            for (k = 0; k < 2; k++)
                if (s[k] != SLP_NONE)
                {
                    int isf = _isf(o, s[k]);

                    v[n] = _get(o, s[k]);
                    if (o->m->vreg[v[n]].pref == SLP_NOREG && o->m->vreg[v[n]].reg == SLP_NOREG)
                        o->m->vreg[v[n]].pref = isf ? SLP_FPR0 + nf : ret[nr];
                    nf += isf;
                    nr += !isf;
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
        case SLP_OP_LOAD_IF:
        case SLP_OP_STORE_IF:
        {
            int load = (ins->nr_out != 0), masked = (op == SLP_OP_LOAD_IF || op == SLP_OP_STORE_IF);
            uint32_t arr = s[ins->nr_in];
            slp_val i = s[_slp_op_index(op)];
            int64_t off = (int32_t) s[ins->nr_in + 1], disp;
            uint32_t base = o->base[arr], k = SLP_NONE, c = SLP_NONE;
            const slp_ptr_struct * e = _slp_isel_ptr_of(o->pt, o->nr_pt, arr, i);
            int sz = _slp_elem_size(p, arr);
            slp_mins_ptr x;

            /* (a vector of narrower elements) */
            int narrow = (p->vals[load ? r : s[0]].lanes > 1 && sz < 4);

            /* (_slp_split leaves only vectors under masks, with AVX-512) */
            if (masked)
            {
                if (!o->evex || p->vals[load ? r : s[0]].lanes <= 1 || p->vals[s[ins->nr_in - 1]].lanes <= 1)
                    return SLP_ERR_UNSUPPORTED;
                c = _mask_bits(o, s[ins->nr_in - 1]);
            }

            /* [ptr + disp], [base + disp], or [base + sz k + disp], of
               elements of sz bytes */
            if (e != NULL)
            {
                base = e->reg;
                disp = sz * off;
            }
            else if (_const(o, i, &w) && (int64_t) w >= -(WORD(1) << 27)
                    && (int64_t) w < (WORD(1) << 27) && off > -(WORD(1) << 27) && off < (WORD(1) << 27))
                disp = sz * ((int64_t) w + off);
            else if (_fits32(sz * off))
            {
                k = _get(o, i);
                disp = sz * off;
            }
            else
            {
                k = _gpr(o);
                _op(o, X86M_LEA, 1, 1, OPS(k, _get(o, i)))->imm = off;
                disp = 0;
            }

            /* (a float by vmovsd or vmovss, but a constant as its bits;
               those of a float by a 32-bit mov) */
            if (masked)
            {
                unsigned mop = load ? (narrow ? X86M_VLOADWK : X86M_VLOADK)
                                    : (narrow ? X86M_VSTORENK : X86M_VSTOREK);

                if (load)
                    d = _new(o, r);
                else
                    d = _get(o, s[0]);
                if (k == SLP_NONE)
                    x = _op(o, mop, load, 3 - load, OPS(d, base, c));
                else
                    x = _op(o, mop + 1, load, 4 - load, OPS(d, base, k, c));
                if (load)
                    o->map[r] = d;
            }
            else if (narrow && load)
            {
                d = _new(o, r);
                if (k == SLP_NONE)
                {
                    x = _op(o, X86M_VLOADW, 1, 1, OPS(d, base));
                    if (p->arrs[arr].kind == SLP_ARR_INPUT)
                        o->m->vreg[d].flags |= SLP_VREG_REMAT;
                }
                else
                    x = _op(o, X86M_VLOADWX, 1, 2, OPS(d, base, k));
                o->map[r] = d;
            }
            else if (narrow)
            {
                unsigned mop = o->evex ? X86M_VSTOREN : X86M_VSTOREL;

                a = _get(o, s[0]);
                if (!o->evex)
                    a = _pack(o, a, sz);
                if (k == SLP_NONE)
                    x = _op(o, mop, 0, 2, OPS(a, base));
                else
                    x = _op(o, mop + 1, 0, 3, OPS(a, base, k));
            }
            else if (load)
            {
                int isf = _isf(o, r) || p->vals[r].lanes > 1;

                d = _new(o, r);
                if (k == SLP_NONE)
                {
                    x = _op(o, isf ? X86M_VLOAD : X86M_LOAD, 1, 1, OPS(d, base));
                    if (o->p->arrs[s[1]].kind == SLP_ARR_INPUT)
                        o->m->vreg[d].flags |= SLP_VREG_REMAT;
                }
                else
                    x = _op(o, isf ? X86M_VLOADX : X86M_LOADX, 1, 2, OPS(d, base, k));
                o->map[r] = d;
            }
            else
            {
                int isf = (_isf(o, s[0]) || p->vals[s[0]].lanes > 1) && !_const(o, s[0], &w);

                a = isf ? _get(o, s[0]) : _const(o, s[0], &w) ? _make(o, w) : _get(o, s[0]);
                if (k == SLP_NONE)
                    x = _op(o, isf ? X86M_VSTORE : X86M_STORE, 0, 2, OPS(a, base));
                else
                    x = _op(o, isf ? X86M_VSTOREX : X86M_STOREX, 0, 3, OPS(a, base, k));
            }
            x->imm = disp;
            x->aux = 1 + arr;
            if (p->vals[load ? r : s[0]].lanes > 1)
                x->vec = o->bytes;
            if (narrow)
            {
                x->width = (uint8_t) (8 * sz);
                x->single = 0;
            }
            else if (o->fl || p->vals[load ? r : s[0]].lanes > 1 || (load && o->lane[r]))
                x->single = (sz == 4);
            else
                x->width = (sz < 8) ? (uint8_t) (8 * sz) : 0;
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

        /* of limbs: the same bits, reduced below 2^w (a limb of w < 64 bits
           is kept zero-extended), by movzx or mov r32 */
        case SLP_OP_SET_Z64:
            if (!o->fl)
            {
                d = _get(o, s[0]);
                if (o->limb < 64)
                {
                    uint32_t t = _gpr(o);

                    _op(o, X86M_MOVZX, 1, 1, OPS(t, d))->width = o->limb;
                    d = t;
                }
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            d = _fpr(o);
            _op(o, X86M_VCVTSI2SD, 1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_GET_Z64:
            if (!o->fl)
            {
                o->map[r] = _get(o, s[0]);
                return SLP_SUCCESS;
            }
            d = _gpr(o);
            _op(o, X86M_VCVTTSD2SI, 1, 1, OPS(d, _get(o, s[0])));
            o->map[r] = d;
            return SLP_SUCCESS;

        /* (of floats of 32 bits by vmovd, which zero-extends) */
        case SLP_OP_GET_BITS:
        case SLP_OP_SET_BITS:
            if (!o->fl)
                return SLP_ERR_UNSUPPORTED;
            if (op == SLP_OP_GET_BITS)
                d = _bits(o, s[0]);
            else
            {
                d = _fpr(o);
                _op(o, X86M_VMOVQ_XR, 1, 1, OPS(d, _get(o, s[0])));
            }
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_SEL:
        {
            int cc;

            if (_isf(o, s[1]) && o->evex)
            {
                /* by vmovsd under a mask made from the CARRY in a GPR, on
                   a copy of the value if not */
                a = _get(o, s[1]);
                b = _copy(o, _get(o, s[2]), SLP_NOREG);
                d = _fpr(o);
                _op(o, X86M_VSELK, 1, 3, OPS(d, b, a, _get(o, s[0])));
                o->map[r] = d;
                return SLP_SUCCESS;
            }
            if (_isf(o, s[1]))
            {
                /* by cmov of the bits (the moves leave the flags alone) */
                f = _cond(o, s[0], &cc);
                a = _bits(o, s[1]);
                b = _copy(o, _bits(o, s[2]), SLP_NOREG);
                e = _gpr(o);
                _op(o, X86M_CMOV, 1, 3, OPS(e, b, a, f))->cc = cc;
                d = _fpr(o);
                _op(o, X86M_VMOVQ_XR, 1, 1, OPS(d, e));
                o->map[r] = d;
                return SLP_SUCCESS;
            }

            /* (the setccs, constants and copies leave the flags alone) */
            f = _cond(o, s[0], &cc);
            a = _get(o, s[1]);
            b = _copy(o, _get(o, s[2]), SLP_NOREG);
            d = _gpr(o);
            _op(o, X86M_CMOV, 1, 3, OPS(d, b, a, f))->cc = cc;
            o->map[r] = d;
            return SLP_SUCCESS;
        }

        case SLP_OP_ADD:
            d = _gpr(o);
            if (_imm(o, s[1], &c))
                _op(o, X86M_LEA, 1, 1, OPS(d, _get(o, s[0])))->imm = c;
            else
                _op(o, X86M_LEAX, 1, 2, OPS(d, _get(o, s[0]), _get(o, s[1])));
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_SUB:
            if (_imm(o, s[1], &c) && c != INT32_MIN)
            {
                d = _gpr(o);
                _op(o, X86M_LEA, 1, 1, OPS(d, _get(o, s[0])))->imm = -c;
            }
            else
            {
                a = _get(o, s[0]);
                d = _binary(o, X86M_SUB, a, _get(o, s[1]));
            }
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_NEG:
            o->map[r] = _unary(o, X86M_NEG, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_NOT:
            if (carry && _in_flags(o, s[0]))
            {
                o->map[r] = o->map[s[0]];
                o->inv[r] = !o->inv[s[0]];
            }
            else if (carry)
                o->map[r] = _unary_imm(o, X86M_XORI, _get(o, s[0]), 1);
            else
                o->map[r] = _unary(o, X86M_NOT, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_CLZ:
            o->map[r] = _clz(o, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_CTZ:
            o->map[r] = _ctz(o, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_POPCNT:
            o->map[r] = _popcnt(o, _get(o, s[0]));
            return SLP_SUCCESS;

        case SLP_OP_MUL:
        case SLP_OP_MULLO:
        case SLP_OP_SQR:
            /* (with its high half, made already, or now) */
            if (op != SLP_OP_SQR && o->twin[r] != SLP_NONE)
            {
                if (o->map[r] == SLP_NONE)
                {
                    _mulfull(o, &d, &e, s[0], s[1]);
                    o->map[r] = d;
                    o->map[o->twin[r]] = e;
                }
                return SLP_SUCCESS;
            }
            if (op != SLP_OP_SQR && _imm(o, s[1], &c)
                    && (c == 2 || c == 3 || c == 4 || c == 5 || c == 8 || c == 9))
            {
                /* 2^k a, or 2^k a + a, by lea */
                a = _get(o, s[0]);
                d = _lea_scaled(o, a, (c >= 8) ? 3 : (c >= 4) ? 2 : 1, (c & 1) ? a : SLP_NONE);
            }
            else if (op != SLP_OP_SQR && _imm(o, s[1], &c))
            {
                d = _gpr(o);
                _op(o, X86M_IMULI, 1, 1, OPS(d, _get(o, s[0])))->imm = c;
            }
            else if (op == SLP_OP_SQR)
            {
                a = _get(o, s[0]);
                d = _binary(o, X86M_IMUL, a, a);
            }
            else
            {
                int k = _swap(o, s[0], s[1]);

                a = _get(o, s[k]);
                d = _binary(o, X86M_IMUL, a, _get(o, s[!k]));
            }
            o->map[r] = d;
            return SLP_SUCCESS;

        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
            if (op == SLP_OP_MULHI && o->map[r] != SLP_NONE)
                return SLP_SUCCESS;
            _mulfull(o, &d, &e, s[0], s[1]);
            if (op == SLP_OP_MULHI && o->twin[r] != SLP_NONE)
            {
                o->map[r] = e;
                o->map[o->twin[r]] = d;
            }
            else if (op == SLP_OP_MULHI)
                o->map[r] = e;
            else
            {
                o->map[r] = d;
                o->map[r + 1] = e;
            }
            return SLP_SUCCESS;

        case SLP_OP_FMA:
            a = _get(o, s[0]);
            d = _binary(o, X86M_IMUL, a, _get(o, s[1]));
            e = _gpr(o);
            _op(o, X86M_LEAX, 1, 2, OPS(e, d, _get(o, s[2])));
            o->map[r] = e;
            return SLP_SUCCESS;

        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            o->map[r] = _shift(o, s[0], s[1], op == SLP_OP_DIV_2EXP, z64 ? 0 : o->limb);
            return SLP_SUCCESS;

        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            o->map[r] = _rotate(o, s[0], s[1], op == SLP_OP_ROTL);
            return SLP_SUCCESS;

        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
        {
            /* (of limbs of 32 bits, by ops of 32 bits, which take any of
               them as an immediate, and loads of them in memory) */
            int w32 = (type == SLP_MAIN && o->limb == 32);

            if (_imm(o, s[1], &c) || (w32 && _const(o, s[1], &w) && (c = (int32_t) (uint32_t) w, 1)))
                d = _unary_imm(o, (op == SLP_OP_AND) ? X86M_ANDI : (op == SLP_OP_OR) ? X86M_ORI : X86M_XORI,
                        _get(o, s[0]), c);
            else
            {
                int k = _swap(o, s[0], s[1]);

                a = _get(o, s[k]);
                d = _binary(o, (op == SLP_OP_AND) ? X86M_AND : (op == SLP_OP_OR) ? X86M_OR : X86M_XOR,
                        a, _get(o, s[!k]));
            }
            _w32(o, w32 ? 32 : 0);
            o->map[r] = d;
            return SLP_SUCCESS;
        }

        case SLP_OP_MIN:
        case SLP_OP_MAX:
        {
            uint32_t t;

            /* a, or b where it is less (greater) */
            a = _get(o, s[0]);
            b = _get(o, s[1]);
            t = _copy(o, a, SLP_NOREG);
            f = _flags(o, SLP_NOCC);
            _op(o, X86M_CMP, 1, 2, OPS(f, a, b));
            d = _gpr(o);
            _op(o, X86M_CMOV, 1, 3, OPS(d, t, b, f))->cc
                = (op == SLP_OP_MIN) ? (z64 ? X86_G : X86_A) : (z64 ? X86_L : X86_B);
            o->map[r] = d;
            return SLP_SUCCESS;
        }

        case SLP_OP_EQ:
        case SLP_OP_NE:
        case SLP_OP_LT:
        case SLP_OP_LE:
            _set(o, r, _cmp(o, s[0], s[1], (op == SLP_OP_EQ) ? X86_E : (op == SLP_OP_NE) ? X86_NE
                : (op == SLP_OP_LT) ? (z64 ? X86_L : X86_B) : (z64 ? X86_LE : X86_BE)));
            return SLP_SUCCESS;

        case SLP_OP_ADC:
        case SLP_OP_SBB:
        {
            int sbb = (op == SLP_OP_SBB), k, st = o->start[o->ix];
            int ov = (!sbb && ((_in_flags(o, s[2]) && _cc(o, s[2]) == X86_O) || st == START_OVER));
            uint32_t f2 = _flags(o, ov ? X86_O : X86_B), t;

            /* (the operands first, as making them may read other flags) */
            k = !sbb && _swap(o, s[0], s[1]);
            a = _get(o, s[k]);
            b = _get(o, s[!k]);
            t = _copy(o, a, SLP_NOREG);
            d = _gpr(o);
            /* (a + a from the copy alone, which may then be a: as adc rax,
               rax, which reads both before it writes) */
            if (s[0] == s[1])
                b = t;

            if (st == START_OVER)
            {
                /* (OF cleared at the start of the chain in CF) */
                _op(o, X86M_ADOX, 2, 3, OPS(d, f2, t, b, o->over0));
            }
            else if (ov)
            {
                /* the carry in OF (and out, by adox) */
                _op(o, X86M_ADOX, 2, 3, OPS(d, f2, t, b, o->map[s[2]]));
            }
            else if (st == START_BOTH)
            {
                o->over0 = _flags_as(o, s[2], X86_O);
                f = _flags(o, X86_B);
                _op(o, X86M_CLC, 1, 0, OPS(f));
                _op(o, X86M_ADCS, 2, 3, OPS(d, f2, t, b, f));
            }
            else if (_const(o, s[2], &w) && w == 0)
                _op(o, sbb ? X86M_SUBS : X86M_ADDS, 2, 2, OPS(d, f2, t, b));
            else
            {
                f = _flags_as(o, s[2], X86_B);
                _op(o, sbb ? X86M_SBBS : X86M_ADCS, 2, 3, OPS(d, f2, t, b, f));
            }
            /* (of limbs of 32 bits, the carry out of them) */
            _w32(o, o->limb);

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
            _div(o, &d, &e, a, b, z64);
            if (op == SLP_OP_DIV)
                o->map[r] = d;
            else if (op == SLP_OP_REM)
                o->map[r] = e;
            else
            {
                o->map[r] = d;
                o->map[r + 1] = e;
            }
            return SLP_SUCCESS;

        case SLP_OP_UDIVREM_2BY1:
            _udivrem_2by1(o, &d, &e, s[0], s[1], s[2], s[3]);
            o->map[r] = d;
            o->map[r + 1] = e;
            return SLP_SUCCESS;

        case SLP_OP_INV:
            o->map[r] = _inv(o, _get(o, s[0]));
            return SLP_SUCCESS;

        default:
            return SLP_ERR_UNSUPPORTED;
    }
}

int
_slp_x86_isel(slp_mir_ptr m, const slp_t p, const slp_target_struct * t, slp_arena_ptr a)
{
    x86_isel_struct o;
    slong ix, k, loops = 0, ltop = 0, lvtop = 0;
    int status = SLP_SUCCESS;

    if (p->nr_args > SLP_X86_MAX_ARGS)
        return SLP_ERR_UNSUPPORTED;

    /* MAIN values must be limbs, or floats (doubles or floats) with AVX2
       and FMA */
    o.features = (t != NULL) ? t->features : 0;
    o.fl = (_slp_ctx_float(p->ctx) != 0)
        && (o.features & (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA))
                      == (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA);
    o.limb = _slp_ctx_limb(p->ctx);
    o.odd = o.low = SLP_NOREG;
    o.epoch = 1;
    o.high = NULL;
    o.vlimb = (o.limb == 32 || o.limb == 64) && (o.features & (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA))
                                         == (SLP_X86_AVX | SLP_X86_AVX2 | SLP_X86_FMA);
    o.evex = (o.fl || o.vlimb) && (o.features & SLP_X86_EVEX) == SLP_X86_EVEX;
    o.single = (o.vlimb && o.limb == 32) || (o.fl && _slp_ctx_float(p->ctx) == 32);
    o.vec = 0;
    o.bytes = _slp_x86_vec(t);
    m->wide = o.bytes / 8;
    if (o.limb == 0 && !o.fl)
        for (k = 0; k < p->nr_vals; k++)
            if (p->vals[k].type == SLP_MAIN)
                return SLP_ERR_UNSUPPORTED;

    o.m = m;
    o.p = p;
    o.a = a;
    o.B = _slp_backend(SLP_ARCH_X86_64);
    o.inv = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    o.cin = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    o.block = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(x86_block_struct));
    o.depth = 0;
    o.rdx_val = SLP_NONE;
    o.nr_mul = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.nr_use = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.nr_cond = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.bits = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.nr_mul[k] = o.nr_use[k] = o.nr_cond[k] = 0;
        o.bits[k] = SLP_NONE;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE && s[k] < (uint32_t) p->nr_vals)
                o.nr_use[s[k]]++;
        if (ins->op == SLP_OP_LOAD_IF || ins->op == SLP_OP_STORE_IF)
            o.nr_cond[s[ins->nr_in - 1]]++;
        /* (and of a SEL by bits, see _mask) */
        if (ins->op == SLP_OP_SEL && o.evex && p->vals[s[0]].kind == SLP_VAL_INS
                && p->ins[p->vals[s[0]].aux].op == SLP_OP_BITS)
            o.nr_cond[s[0]]++;

        if (ins->op == SLP_OP_MULFULL || ins->op == SLP_OP_MULHI)
        {
            o.nr_mul[ins->in[0]]++;
            o.nr_mul[ins->in[1]]++;
        }
        /* (by halves too, see _mul_low) */
        else if (o.vlimb && o.limb == 64 && !o.evex && (ins->op == SLP_OP_MUL || ins->op == SLP_OP_MULLO
                    || ins->op == SLP_OP_SQR || ins->op == SLP_OP_FMA) && p->vals[ins->out0].lanes > 1)
        {
            o.nr_mul[s[0]]++;
            if (ins->op != SLP_OP_SQR)
                o.nr_mul[s[1]]++;
        }
        else if (ins->op == SLP_OP_UDIVREM_2BY1)
        {
            o.nr_mul[ins->in[0]]++;
            o.nr_mul[ins->in[3]]++;
        }
    }
    o.gather = NULL;
    if ((o.fl || o.vlimb) && p->nr_ins != 0)
    {
        o.gather = _slp_arena_alloc(a, p->nr_ins);
        if (!_slp_gathers(o.gather, p, a))
            o.gather = NULL;
    }
    o.lane = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    memset(o.lane, 0, FLINT_MAX(p->nr_vals, 1));
    if (o.vlimb)
        _slp_lane_loads(o.lane, p);
    o.half = NULL;
    if (o.vlimb && o.limb == 64 && p->nr_ins != 0)
    {
        o.half = _slp_arena_alloc(a, p->nr_ins);
        _slp_half_products(o.half, p);
    }
    o.top = NULL;
    if (o.vlimb && o.limb == 64 && !o.evex && p->nr_ins != 0)
    {
        o.top = _slp_arena_alloc(a, p->nr_ins);
        _slp_top_tests(o.top, p);
    }
    _twins(&o);
    _starts(&o);
    o.pt = NULL;
    o.nr_pt = 0;
    o.nr_ends = 0;
    o.pair = NULL;
    o.from2 = NULL;
    if (o.vlimb && o.limb == 32 && _slp_pairs(&o.pairs, p, a))
    {
        o.pair = _slp_arena_alloc(a, p->nr_vals * sizeof(x86_pair_struct));
        for (k = 0; k < p->nr_vals; k++)
            o.pair[k].even = o.pair[k].odd = o.pair[k].low[0] = o.pair[k].low[1] = SLP_NONE;
    }
    if (o.vlimb && o.limb == 64)
    {
        o.high = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
        o.high_at = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slong));
        for (k = 0; k < p->nr_vals; k++)
            o.high_at[k] = -1;
    }
    _slp_isel_scan_init(&o.scan, p, a);
    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    o.base = _slp_arena_alloc(a, FLINT_MAX(p->nr_arrs, 1) * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
    {
        o.map[k] = SLP_NONE;
        o.inv[k] = o.cin[k] = 0;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        /* (of vectors they are masks, in vector registers) */
        if ((ins->op == SLP_OP_ADC || ins->op == SLP_OP_SBB) && p->vals[ins->out0].lanes == 1)
            o.cin[ins->in[2]] |= (ins->op == SLP_OP_ADC) ? 1 : 2;
    }
    /* (and what a SEAM passes on to one) */
    for (k = p->nr_ins - 1; k >= 0; k--)
        if (p->ins[k].op == SLP_OP_SEAM)
        {
            slong j;

            for (j = 0; j < p->ins[k].nr_in; j++)
                o.cin[_slots(p, p->ins + k)[j]] |= o.cin[p->ins[k].out0 + j];
        }

    /* the arguments, as SysV passes them: the first six words in rdi,
       rsi, rdx, rcx, r8 and r9 (ARG imm 0 to 5), the first eight floats
       (doubles or floats) in xmm0 to xmm7 (imm 32 to 39), the others on the stack, a word each
       in order (imm 64 on).  Those in registers are pinned only up to a
       parallel copy out of them, and are taken first, before a register
       is given to one from the stack. */
    if (p->func != SLP_NONE)
    {
        uint32_t * v = _slp_arena_alloc(a, FLINT_MAX(p->nr_args, 1) * sizeof(uint32_t));

        _slp_isel_params(m, v, p->nr_args);
        for (k = 0; k < p->nr_args; k++)
            o.map[p->args[k].idx] = v[k];
        m->sp = _gpr(&o);
        m->vreg[m->sp].reg = X86_RSP;
        m->vreg[m->sp].flags = SLP_VREG_ZERO;
    }
    else
    {
        uint32_t ops[28];
        slong nr_pin = 0, nx = 0, nd = 0, nst = 0, j;
        char * st = _slp_arena_alloc(a, FLINT_MAX(p->nr_args, 1));
        int pass;

        for (pass = 0; pass < 2; pass++)
            for (k = 0; k < p->nr_args; k++)
            {
                int isf = !p->args[k].is_array && _isf(&o, p->args[k].idx);
                uint32_t v, w;

                if (pass == 0)
                {
                    st[k] = isf ? (nd >= 8) : (nx >= 6);
                    if (st[k])
                        continue;
                    if (isf)
                    {
                        v = _fpr(&o);
                        m->vreg[v].reg = (uint8_t) (SLP_FPR0 + nd++);
                    }
                    else
                        v = _pin(&o, _slp_x86_arg_reg(nx++));
                    w = _like(&o, v);
                    ops[nr_pin] = w;
                    ops[14 + nr_pin++] = v;
                    _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm
                        = isf ? m->vreg[v].reg : nx - 1;
                }
                else
                {
                    if (!st[k])
                        continue;
                    v = w = isf ? _fpr(&o) : _gpr(&o);
                    _op(&o, SLP_MIR_ARG, 1, 0, OPS(v))->imm = 64 + nst++;
                }

                if (p->args[k].is_array)
                    o.base[p->args[k].idx] = w;
                else
                    o.map[p->args[k].idx] = w;
            }

        if (nr_pin != 0)
        {
            for (j = 0; j < nr_pin; j++)
                ops[nr_pin + j] = ops[14 + j];
            _op(&o, SLP_MIR_COPY, nr_pin, nr_pin, ops);
        }

        /* (narrow limbs passed with any bits above theirs) */
        for (k = 0; k < p->nr_args; k++)
            if (_slp_arg_narrow(p, k) != 0)
            {
                uint32_t v = _gpr(&o);

                _op(&o, X86M_MOVZX, 1, 1, OPS(v, o.map[p->args[k].idx]))->width
                    = (uint8_t) _slp_arg_narrow(p, k);
                o.map[p->args[k].idx] = v;
            }
    }

    for (o.ix = 0; o.ix < p->nr_ins && status == SLP_SUCCESS; o.ix++)
    {
        slp_ins_srcptr ins = p->ins + o.ix;

        if ((ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN) && loops++ == 0)
        {
            ltop = m->nr_ins;
            lvtop = m->nr_vreg;
        }
        status = _instruction(&o, ins, _slots(p, ins));
        /* (the constants of loops made before them) */
        if ((ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END) && --loops == 0
                && status == SLP_SUCCESS)
        {
            _slp_isel_hoist(m, ltop, lvtop, o.a);
        }
        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
            _new_epoch(&o);
    }

    /* a program returning nothing may end without RETURN */
    if (status == SLP_SUCCESS && (m->nr_ins == 0 || m->ins[m->nr_ins - 1].op != SLP_MIR_RET))
        _op(&o, SLP_MIR_RET, 0, 0, NULL);

    return status;
}

#undef OPS
