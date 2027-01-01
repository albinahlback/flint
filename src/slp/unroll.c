/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "longlong.h"
#include "gr.h"
#include "jit.h"

/* A loop whose body is straight (no loop, if or return) and short, and
 * uses its index only as the index of loads and stores, at small offsets,
 * is unrolled into u copies of its body (u = 2 or 4), unless slp_loop_expect
 * says that it runs UNROLL_FEW times or less:
 *
 *     rem = n & (u - 1)
 *     loop rem (min 0): body                  (the rest)
 *     m = n >> log2(u)
 *     loop m (min min / u, mult mult / u or 1): with i = rem + (k << log2(u)),
 *         body at i, body at i + 1, ..., body at i + u - 1
 *
 * where the rest is left out (and i = k << log2(u)) if u divides mult, or
 * n is a constant that it divides.  Or, for a target that can enter a
 * loop between its copies (budget > 0), as one loop of the copies split
 * by SEAMs (see SLP_OP_SEAM), of the same count, entered so that the
 * first run makes the rest:
 *
 *     t = -((-n) & (u - 1))
 *     loop n (min, mult): copy j (after a SEAM of the carried values, if
 *         j > 0), with i = (k << log2(u)) + t, body at i + j
 *
 * each copy making its i, as a copy sees nothing made in the one before.
 * An index may also be b + i for a b from before the loop, as the loops of a batch
 * have it: b + rem or b + t is then made before the loop, once.
 * This if nothing is merged (see below), and the registers the copies
 * need at most fit in the budget, so that they need no spilling: the
 * carried words (twice, as a word read after its next is made takes turns
 * with a second register), a pointer for each array, the values from before the
 * loop that the body reads, a counter, and the most values the body has
 * live at once.  A copy reads the next values of the
 * copy before it for the carried values, and its loads and stores are at
 * the offsets plus its number.  Everything else is copied as it is.
 *
 * A carried word h of such a loop is carried as a word x and a carry c
 * instead when its next value is the sum of an ADC x + 0 + c whose carry
 * out is 0 (x the high word of a product, or an ASSUME says so) and only
 * ASSUMEs use, and the body uses h once, in an ADC adding it with carry
 * 0: that ADC adds x with carry c, and h = x + c (an ADC) after the loop.
 * The carry then stays in the flags around the loop, as mpn_mul_1 has it,
 * instead of being added into a word at the end of each run of the copies
 * (one step more on the chain a run).  An x made by an ADC or SBB is left
 * alone: that sum is of a second chain, for _slp_columns to rechain.
 *
 * Two carries or more c_1, ..., c_k carried beside a word h are merged
 * into it, carrying h + c_1 + ... + c_k instead, when they add up with it
 * in one network N of ADCs of the body:
 *
 *   - h is used once in the body, as a word an ADC of N adds, and each
 *     c_j once, as the carry into an ADC of N;
 *   - N is the ADCs linked to that one by their sums, each sum used only
 *     by the next ADC of N, but for one (the digit), and the carry into
 *     each is a c_j or 0;
 *   - the carry out of each ADC of N is only the next value of a c_j;
 *   - the c_j start at 0;
 *   - after the loop, h and the c_j are only added up, by ADCs
 *     h + 0 + c_j and then on, whose carries out only ASSUMEs use.
 *
 * Then the words N adds, with the carries into it, sum to T = d + B s,
 * for its digit d and the sum s of its carries out, and the next h is
 * w + s, for its next value w, if that does not wrap: so it is merged if
 * B w + T < B^2 for any words N adds, the product (B - 1)^2 for a high
 * word w and its low word, and B - 1 for h with the c_j (as merged).  The
 * next h is then made by ADCs w + 0 + c_j (with ASSUMEs that they carry
 * nothing), and the sum after the loop is the merged h.  This is
 * mpn_addmul_1 with its two carry chains carried apart, which
 * _slp_columns may then rechain as one.  But carries that the target can
 * all keep in its flags around the loop (as x86-64 with ADX keeps two, in
 * CF and OF) are not merged: they are then carried as they are.
 *
 * And the other way, for such a target, a carried word h whose next value
 * is made by k >= 2 ADCs D_1, ..., D_k, D_i adding 0 and a carry c_i to
 * the sum of D_(i - 1) (D_1 to a word w), is carried as w and c_1, ...,
 * c_k instead, when the target keeps them all (with the other carries) in
 * its flags and:
 *
 *   - the sum of each D_i is used only by D_(i + 1), that of D_k only as
 *     the next h, and the carries out of the D_i only by ASSUMEs;
 *   - each c_i is the carry out of an ADC A_i with carry in 0, used only
 *     by D_i;
 *   - h is used once in the body, as a word an A_i adds, and the sums of
 *     the A_i are each used only by another A_i, as a word, but for one;
 *   - B w + T < B^2, for the words the A_i add as above.
 *
 * A_i then adds c_i as its carry in, and h = w + c_1 + ... + c_k (by ADCs)
 * after the loop.  The A_i add up to the same, so their last sum and the
 * sum of their carries out are as before, and w + c_1 + ... + c_k does not
 * wrap, by the bound.  This is mpn_addmul_1 written with one carried word
 * made as mpn_addmul_1 with two carries in CF and OF.  A short
 * loop that keeps more than one carry in the flags so is unrolled by the
 * factor the target asks for that (wide, 8 on x86-64, where such a loop
 * ends by jrcxz, which is slow on Zen 4, as GMP's mpn_addmul_1 runs it
 * once every 8 limbs).
 *
 * A sum of words s_0, ..., s_(m - 1), 2 <= m <= UNROLL_SUM, carried by a loop that
 * only adds words x_0, ..., x_(m - 1) to it, by a chain of ADCs, waits for itself in
 * each copy.  The copies then add up their words apart, in t_0, ..., t_(m - 1), and only
 * the last adds these to the sum, by as many ADCs in all:
 *
 *     copy 0: t = x;  copy j > 0: t = t + x;  after the last: s = s + t
 *
 * modulo B^m, as before.  The last words, if their x are the constant 0, have no t: the
 * carries go into s in each copy (a register less, and faster on Zen 4).  A loop entered between its copies carries t as well, from 0
 * on, for the copies that it enters at: copy 0 does not read it.
 *
 * A sum of two such words of which an ASSUME says that it carries nothing out is instead
 * added to by two chains in turns, for a target that keeps two carries in its flags and
 * gains by it (Zen 4: 1.58 cycles a product for nm_dot2, and 1.87 with t as above; on
 * Golden Cove 1.66 and 1.54, as such a loop cannot end by dec, jnz), if
 * nothing else is carried there and the loop is entered between its copies:
 *
 *     copy j: (s_0, c) = s_0 + x_0 + c_(j mod 2);  (s_1, c_(j mod 2)) = s_1 + x_1 + c
 *
 * with c_0 = c_1 = 0 carried by the loop: all that they ever are, but the target need
 * not make them 0 again (as adcx and adox on x86-64, which each leave the other's flag
 * alone, and unlike add do not run where products do). */

/* The most words of a sum added up apart in the copies. */
#define UNROLL_SUM      4

/* The most instructions of a body that is unrolled, and the most it may
 * have for 4 copies (else 2).  ASSUMEs, and NOTs only feeding ASSUMEs, are
 * not counted. */
#define UNROLL_BODY     32
#define UNROLL_BODY_4   8

/* Loops expected to run this often at most are not unrolled: the way into the
 * copies is then mispredicted about as often as the end of the loop, which costs
 * more than the copies gain. */
#define UNROLL_FEW      8

/* The farthest offset from the index of a load or store in a loop that is
 * unrolled: the copies are then in what loads and stores at a pointer
 * reach, pairs included. */
#define UNROLL_OFF      28

/* The most carries a carried word is split into. */
#define UNROLL_SPLIT    4

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_val * map;              /* value of p -> value of q */
    uint32_t * imap;            /* instruction of p -> of q, for begins */
    uint32_t * tmp;             /* room for the operands of an instruction */
    unsigned char * skip;       /* instruction of p -> not copied */

    /* the carried values of the loop being unrolled, deferred or not */
    slong nr, nd;               /* carried values of p, of them deferred */
    slong * dix, * eix;         /* carried value j -> its ADCs x + 0 + c_i
                                   (D_i) and those making c_i (A_i, with
                                   h + y + 0), at j UNROLL_SPLIT + i */
    slong * pos;                /* ... -> its carry c_i, deferred */
    slong * ndef;               /* carried value -> its carries deferred
                                   (0 if not deferred, 1, or k if split) */
    slong * slot;               /* carried value -> of q, or -1 if merged */
    slong mh;                   /* the word merged into, or -1 */
    slp_val zc, zw;             /* 0, as a carry and as a word of q */
    int carries;                /* the most carries the target keeps in
                                   its flags around a loop */
    int wide;                   /* the copies of a short body keeping more
                                   than one there */
    int budget;                 /* the registers for a loop entered between
                                   its copies, or 0 if none is */
    slong ns;                   /* the words of the sum that the copies add up
                                   apart, or 0, */
    slong nt;                   /* the first of them that have a t; */
    slong sk[UNROLL_SUM];       /* its carried values, */
    slong sa[UNROLL_SUM];       /* the ADCs that add to them, */
    slp_val sx[UNROLL_SUM];     /* and what these add, of p */
    int turns;                  /* or whether two chains add to it in turns: */
    slong tc;                   /* their carries are tc and tc + 1 of q */
    int may_turn;               /* whether they may, for the target */
    slong nr_adr;               /* the ADDs b + i that are only indices, */
    slong adr[UNROLL_BODY + 1]; /* their instructions of p, */
    slp_val adb[UNROLL_BODY + 1];   /* and what these add to k << log2(u) in q */
    slp_val k;                  /* k << log2(u) in q, if not seams */
    int seams;                  /* the loop unrolled is so entered: */
    slp_loop sl;                /* that loop of q, */
    slp_val shift, t;           /* log2(u) and t (above), of q */
}
slp_unroll_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Whether v of p is the constant 0. */
static int
_is_zero(slp_srcptr p, slp_val v)
{
    slp_val_info_srcptr info = p->vals + v;

    if (v == SLP_NONE || info->kind != SLP_VAL_CONST)
        return 0;
    if (info->type == SLP_MAIN)
        return _slp_ctx_limb(p->ctx) != 0
            && _slp_word_get(GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem) == 0;
    return p->cst64[info->aux] == 0;
}

/* If instruction x of the loop at ix of p (to end) adds its index and a value from
 * before it, only to be the index of loads and stores, the slot of that value, else -1. */
static int
_address(slp_srcptr p, slong ix, slong x, slong end)
{
    slp_ins_srcptr ins = p->ins + x;
    slp_val index = p->ins[ix].out0, b;
    slong y, k;
    int j;

    if (ins->op != SLP_OP_ADD || p->vals[ins->out0].type != SLP_Z64 || p->vals[ins->out0].lanes > 1
            || (ins->in[0] == index) == (ins->in[1] == index))
        return -1;
    j = (ins->in[0] == index);
    b = ins->in[j];
    if (p->vals[b].kind == SLP_VAL_INS && (slong) p->vals[b].aux >= ix)
        return -1;
    for (y = x + 1; y <= end; y++)
    {
        const uint32_t * s = _slots(p, p->ins + y);

        for (k = 0; k < p->ins[y].nr_in; k++)
            if (s[k] == ins->out0 && k != _slp_op_index(p->ins[y].op))
                return -1;
    }
    return j;
}

/* Whether v of p is the index of the loop at ix (to end), or such a sum. */
static int
_is_index(slp_srcptr p, slp_val v, slong ix, slong end)
{
    return v == p->ins[ix].out0 || (v != SLP_NONE && p->vals[v].kind == SLP_VAL_INS && (slong) p->vals[v].aux > ix
            && (slong) p->vals[v].aux < end && _address(p, ix, p->vals[v].aux, end) >= 0);
}

/* The value of q for v of p, making constants as needed. */
static slp_val
_map(slp_unroll_struct * o, uint32_t v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;

    if (o->map[v] != SLP_NONE)
        return o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_unroll: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* Whether v of p is index, or one of the sums of it that are only indices. */
static int
_in_copies(const slp_unroll_struct * o, slp_val v, slp_val index)
{
    slong k;

    for (k = 0; k < o->nr_adr; k++)
        if (o->p->ins[o->adr[k]].out0 == v)
            return 1;
    return v == index;
}

/* Appends to q the instruction ix of p, with its operands mapped; a load or
 * store at index then is at i instead, and delta further, as is one at a sum of it. */
static void
_copy_ins(slp_unroll_struct * o, slong ix, slp_val index, slp_val i, int32_t delta)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr_slots = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    unsigned op = ins->op;
    slp_ins_ptr out;
    uint32_t * u;

    /* constants first, as they reserve their own space; the index of a
       load or store at index is i */
    for (k = 0; k < nr_in; k++)
        o->tmp[k] = (index != SLP_NONE && s[k] == index) ? i : _map(o, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr_slots > 4) ? nr_slots : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;

    u = _slp_ins_alloc_slots(q, out, nr_slots);
    for (k = 0; k < nr_in; k++)
        u[k] = o->tmp[k];
    for (k = nr_in; k < nr_slots; k++)
        u[k] = s[k];

    /* immediates naming values or instructions */
    switch (op)
    {
        case SLP_OP_LOOP_END:
        case SLP_OP_SEAM:
            u[nr_in] = o->map[s[nr_in]];
            break;
        case SLP_OP_DO_END:
        case SLP_OP_ELSE:
        case SLP_OP_FI:
            u[nr_in] = o->imap[s[nr_in]];
            break;
        case SLP_OP_LOAD:
        case SLP_OP_STORE:
        case SLP_OP_LOAD_IF:
        case SLP_OP_STORE_IF:
            if (index != SLP_NONE && _in_copies(o, s[_slp_op_index(ins->op)], index))
                u[nr_in + 1] = (uint32_t) ((int32_t) s[nr_in + 1] + delta);
            break;
        default:
            break;
    }

    if (ins->nr_out == 0)
        out->out0 = SLP_NONE;
    else
    {
        out->out0 = (slp_val) q->nr_vals;
        for (k = 0; k < ins->nr_out; k++)
        {
            slp_val r = (slp_val) q->nr_vals++;

            q->vals[r].type = p->vals[ins->out0 + k].type;
            q->vals[r].kind = SLP_VAL_INS;
            q->vals[r].lanes = p->vals[ins->out0 + k].lanes;
            q->vals[r].aux = (uint32_t) q->nr_ins;
            o->map[ins->out0 + k] = r;
        }
    }

    o->imap[ix] = (uint32_t) q->nr_ins;
    q->nr_ins++;
}

/* Whether instruction ix of p (before end) is only a fact: an ASSUME, or
 * a NOT whose value only ASSUMEs (before end) use. */
static int
_fact(slp_srcptr p, slong ix, slong end)
{
    slong j, k;

    if (p->ins[ix].op == SLP_OP_ASSUME)
        return 1;
    if (p->ins[ix].op != SLP_OP_NOT)
        return 0;
    for (j = ix + 1; j < end; j++)
    {
        const uint32_t * s = _slots(p, p->ins + j);

        for (k = 0; k < p->ins[j].nr_in; k++)
            if (s[k] == p->ins[ix].out0 && p->ins[j].op != SLP_OP_ASSUME)
                return 0;
    }
    return 1;
}

static slong _deferral(const slp_unroll_struct * o, slong ix, slong end, slong j,
        slong kept, slong * dix, slong * eix);

/* How many copies of the body of the loop at instruction ix of p to make,
 * or 1 if it is not unrolled; *end is then set to its LOOP_END. */
static int
_factor(const slp_unroll_struct * o, slong ix, slong * end)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    slp_val index = B->out0;
    slong e, k, last, size = 0;

    if (_slp_loop_expected(B) != 0 && _slp_loop_expected(B) <= UNROLL_FEW)
        return 1;

    for (last = ix + 1; last < p->nr_ins && p->ins[last].op != SLP_OP_LOOP_END; last++)
        if (p->ins[last].op <= SLP_OP_FI || last - ix > UNROLL_BODY)
            return 1;
    for (e = ix + 1; e <= last; e++)
    {
        slp_ins_srcptr ins = p->ins + e;
        const uint32_t * s = _slots(p, ins);
        unsigned op = ins->op;
        int i = _slp_op_index(op);

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] == index && k != i && _address(p, ix, e, last) < 0)
                return 1;
        if (op == SLP_OP_LOOP_END)
        {
            slong ncy = 0, dix[UNROLL_SPLIT], eix[UNROLL_SPLIT];

            *end = e;
            for (k = ix + 1; k < e; k++)
                size += !_fact(p, k, e) && _address(p, ix, k, e) < 0;
            /* (the carries kept in the flags, deferred ones too) */
            for (k = 0; k + 1 < B->nr_in; k++)
                ncy += (p->vals[index + 1 + k].type == SLP_CARRY);
            if (ncy <= o->carries)
                for (k = 0; k + 1 < B->nr_in; k++)
                    ncy += _deferral(o, ix, e, k, ncy, dix, eix);
            if (size <= UNROLL_BODY_4 && ncy > 1 && ncy <= o->carries)
                return o->wide;
            return (size <= UNROLL_BODY_4) ? 4 : 2;
        }
        if (i >= 0 && _is_index(p, s[i], ix, last)
                && ((int32_t) s[i + 2] < -UNROLL_OFF || (int32_t) s[i + 2] > UNROLL_OFF))
            return 1;
    }
    return 1;
}

/* Whether carried value j of the loop at instruction ix of p (to end) is
 * deferred (see above); its ADCs are then written to *dix and *eix. */
static int
_defer(slp_srcptr p, slong ix, slong end, slong j, slong * dix, slong * eix)
{
    slp_ins_srcptr B = p->ins + ix;
    slp_val h = B->out0 + 1 + (slp_val) j, v = _slots(p, p->ins + end)[j], w, cy;
    slong d, e = -1, x, k, nh = 0, nf = 0;

    if (_slp_ctx_limb(p->ctx) != 64 || p->vals[v].kind != SLP_VAL_INS || p->vals[v].lanes > 1)
        return 0;
    d = p->vals[v].aux;
    if (d <= ix || d >= end || p->ins[d].op != SLP_OP_ADC || p->ins[d].out0 != v)
        return 0;
    w = _is_zero(p, p->ins[d].in[1]) ? p->ins[d].in[0]
        : _is_zero(p, p->ins[d].in[0]) ? p->ins[d].in[1] : SLP_NONE;
    if (w == SLP_NONE || w == h)
        return 0;
    cy = v + 1;

    for (x = ix + 1; x <= end; x++)
    {
        slp_ins_srcptr ins = p->ins + x;
        const uint32_t * s = _slots(p, ins);

        for (k = 0; k < ins->nr_in; k++)
        {
            if (s[k] == h)
            {
                if (x == end || x == d || ins->op != SLP_OP_ADC || k == 2
                        || s[1 - k] == h || !_is_zero(p, s[2]))
                    return 0;
                nh++;
                e = x;
            }
            if (s[k] == v && !(x == end && k == j))
                return 0;
            if (s[k] == cy)
            {
                if (ins->op != SLP_OP_NOT || !_fact(p, x, end))
                    return 0;
                nf++;
            }
        }
    }
    if (nh != 1)
        return 0;

    /* the carry out of x + 0 + c is 0 */
    if (p->vals[w].kind == SLP_VAL_INS)
    {
        slp_ins_srcptr y = p->ins + p->vals[w].aux;

        if (y->op == SLP_OP_ADC || y->op == SLP_OP_SBB)
            return 0;
        if ((y->op == SLP_OP_MULFULL && w == y->out0 + 1) || y->op == SLP_OP_MULHI)
            nf++;
    }
    if (nf == 0)
        return 0;

    *dix = d;
    *eix = e;
    return 1;
}

/* The number of uses of v in instructions from to to of p (inclusive); the
 * last is written to *at, and its slot to *k. */
static slong
_uses_of(slp_srcptr p, slp_val v, slong from, slong to, slong * at, slong * k)
{
    slong x, j, n = 0;

    for (x = from; x <= to; x++)
    {
        const uint32_t * s = _slots(p, p->ins + x);

        for (j = 0; j < p->ins[x].nr_in; j++)
            if (s[j] == v)
            {
                n++;
                *at = x;
                *k = j;
            }
    }
    return n;
}

/* The defining instruction of v of p in (ix, end), or -1. */
static slong
_def_in(slp_srcptr p, slp_val v, slong ix, slong end)
{
    slong d;

    if (v == SLP_NONE || p->vals[v].kind != SLP_VAL_INS)
        return -1;
    d = p->vals[v].aux;
    return (d > ix && d < end) ? d : -1;
}

/* acc += (hi B + lo), over three words */
static void
_acc_add(ulong * acc, ulong hi, ulong lo)
{
    add_sssaaaaaa(acc[2], acc[1], acc[0], acc[2], acc[1], acc[0], 0, hi, lo);
}

/* A bound of the word v of p. */
static ulong
_word_bound(slp_srcptr p, slp_val v)
{
    slp_val_info_srcptr info = p->vals + v;

    if (info->kind == SLP_VAL_CONST && info->type == SLP_MAIN)
        return _slp_word_get(GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem);
    return UWORD_MAX;
}

/* Whether carries of the loop at instruction ix of p (to end) are merged
 * into a carried word (see above): then mc[j] is set for each carry j
 * merged, and the word written to *kh; the ADCs adding them up after the
 * loop, and the facts on their carries, are marked in skip, and the last
 * written to *fin (or -1 if there are none). */
static int
_merge(slp_srcptr p, slong ix, slong end, unsigned char * mc, slong * kh,
        slong * fin, unsigned char * skip)
{
    slp_ins_srcptr B = p->ins + ix, E = p->ins + end;
    const uint32_t * e = _slots(p, E);
    slong nr = B->nr_in - 1, len = end - ix - 1, k;
    slp_val c0 = B->out0 + 1;
    unsigned char * in;
    int ok = 0;

    if (_slp_ctx_limb(p->ctx) != 64 || nr < 3)
        return 0;
    in = flint_malloc(len + 1);

    for (k = 0; k < nr && !ok; k++)
    {
        slp_val h = c0 + (slp_val) k, w = e[k];
        slong at = -1, at2 = -1, j, x, y, nk, nroot, nn, changed;
        ulong acc[3] = { 0, 0, 0 };
        int paired = 0;

        if (p->vals[h].type != SLP_MAIN || p->vals[h].lanes > 1
                || _uses_of(p, h, ix + 1, end, &at, &j) != 1
                || at == end || p->ins[at].op != SLP_OP_ADC || j == 2)
            continue;

        /* N: the ADCs linked to that one by sums */
        memset(in, 0, len + 1);
        in[at - ix - 1] = 1;
        do
        {
            changed = 0;
            for (x = ix + 1; x < end; x++)
            {
                const uint32_t * s = p->ins[x].in;

                if (!in[x - ix - 1] || p->ins[x].op != SLP_OP_ADC)
                    continue;
                for (j = 0; j < 2; j++)
                {
                    slong d = _def_in(p, s[j], ix, end);

                    if (d >= 0 && p->ins[d].op == SLP_OP_ADC && p->ins[d].out0 == s[j]
                            && !in[d - ix - 1])
                        in[d - ix - 1] = changed = 1;
                }
                for (y = ix + 1; y < end; y++)
                    if (!in[y - ix - 1] && p->ins[y].op == SLP_OP_ADC
                            && (p->ins[y].in[0] == p->ins[x].out0 || p->ins[y].in[1] == p->ins[x].out0))
                        in[y - ix - 1] = changed = 1;
            }
        }
        while (changed);

        /* its carries in, carries out and sums */
        memset(mc, 0, nr);
        nk = nroot = 0;
        for (x = ix + 1; x < end && nroot >= 0; x++)
        {
            slp_ins_srcptr A = p->ins + x;
            slp_val cin = A->in[2], co = A->out0 + 1;
            slong nu;

            if (!in[x - ix - 1])
                continue;
            if (cin >= c0 && cin < c0 + (slp_val) nr && p->vals[cin].type == SLP_CARRY)
            {
                j = cin - c0;
                if (mc[j] || _uses_of(p, cin, ix + 1, end, &at2, &y) != 1
                        || !_is_zero(p, _slots(p, B)[1 + j]))
                    nroot = -1;
                mc[j] = 1;
                nk++;
            }
            else if (!_is_zero(p, cin))
                nroot = -1;
            /* (the carry out is the next value of a merged carry) */
            if (_uses_of(p, co, ix + 1, end, &at2, &y) != 1 || at2 != end
                    || p->vals[c0 + y].type != SLP_CARRY)
                nroot = -1;
            nu = _uses_of(p, A->out0, ix + 1, end, &at2, &y);
            if (nu == 1 && at2 != end && in[at2 - ix - 1] && y < 2)
                ;
            else if (nroot >= 0)
                nroot++;
        }
        if (nroot != 1 || nk < 2)
            continue;
        /* (each carry out goes to a merged carry, each merged carry's next
           value is a carry out of N) */
        for (j = 0; j < nr; j++)
        {
            slong d = _def_in(p, e[j], ix, end);

            if (mc[j] && (d < 0 || !in[d - ix - 1] || e[j] != p->ins[d].out0 + 1))
                break;
            if (!mc[j] && d >= 0 && in[d - ix - 1] && e[j] == p->ins[d].out0 + 1)
                break;
        }
        if (j < nr || w == h || mc[k])
            continue;

        /* the bound: B w + T < B^2 */
        {
            slong dw = _def_in(p, w, ix, end);
            slp_val lo = (dw >= 0 && p->ins[dw].op == SLP_OP_MULFULL && w == p->ins[dw].out0 + 1)
                ? p->ins[dw].out0 : SLP_NONE;

            for (x = ix + 1; x < end; x++)
            {
                if (!in[x - ix - 1])
                    continue;
                for (j = 0; j < 2; j++)
                {
                    slp_val v = p->ins[x].in[j];
                    slong d = _def_in(p, v, ix, end);

                    if (d >= 0 && in[d - ix - 1] && p->ins[d].out0 == v)
                        continue;               /* (a sum of N) */
                    if (v == h)
                        _acc_add(acc, 0, UWORD_MAX);    /* (with the c_j) */
                    else if (v == lo && !paired)
                    {
                        _acc_add(acc, UWORD_MAX - 1, 1);    /* (B - 1)^2 */
                        paired = 1;
                    }
                    else
                        _acc_add(acc, 0, _word_bound(p, v));
                }
            }
            if (!paired)
                _acc_add(acc, _word_bound(p, w), 0);
            if (acc[2] != 0)
                continue;
        }

        /* after the loop: h + 0 + c_j, and then on, for every merged c_j */
        {
            slp_val cur = E->out0 + (slp_val) k;
            slong last = -1, nm = 0, a2, s2;
            slong marks[64], nmark = 0;

            for (j = 0; j < nr; j++)
                nm += mc[j];
            nn = 0;
            while (nn < nm)
            {
                slp_ins_srcptr A;
                slp_val cy;

                if (_uses_of(p, cur, end + 1, p->nr_ins - 1, &a2, &s2) != 1)
                    break;
                A = p->ins + a2;
                if (A->op != SLP_OP_ADC || s2 == 2 || !_is_zero(p, A->in[1 - s2]))
                    break;
                j = (slong) A->in[2] - (slong) E->out0;
                if (j < 0 || j >= nr || !mc[j]
                        || _uses_of(p, A->in[2], end + 1, p->nr_ins - 1, &at2, &y) != 1)
                    break;
                cy = A->out0 + 1;
                for (x = a2 + 1; x < p->nr_ins; x++)
                {
                    const uint32_t * s = _slots(p, p->ins + x);

                    for (y = 0; y < p->ins[x].nr_in; y++)
                        if (s[y] == cy && (p->ins[x].op != SLP_OP_NOT || !_fact(p, x, p->nr_ins)))
                            break;
                    if (y < p->ins[x].nr_in)
                        break;
                }
                if (x < p->nr_ins || nmark + 8 > 64)
                    break;
                marks[nmark++] = a2;
                for (x = a2 + 1; x < p->nr_ins; x++)
                    if (p->ins[x].op == SLP_OP_NOT && p->ins[x].in[0] == cy)
                    {
                        marks[nmark++] = x;
                        for (y = x + 1; y < p->nr_ins && nmark < 64; y++)
                            if (p->ins[y].op == SLP_OP_ASSUME && p->ins[y].in[0] == p->ins[x].out0)
                                marks[nmark++] = y;
                    }
                cur = A->out0;
                last = a2;
                nn++;
            }
            /* (or nothing used after the loop) */
            if (nn == 0)
            {
                for (j = 0; j < nr; j++)
                    if ((j == k || mc[j])
                            && _uses_of(p, E->out0 + (slp_val) j, end + 1, p->nr_ins - 1, &a2, &s2) != 0)
                        break;
                if (j < nr)
                    continue;
            }
            else if (nn < nm)
                continue;

            for (x = 0; x < nmark; x++)
                skip[marks[x]] = 1;
            *fin = last;
            *kh = k;
            ok = 1;
        }
    }

    flint_free(in);
    return ok;
}

/* Whether all uses of v of p from instruction from to end are facts. */
static int
_only_facts(slp_srcptr p, slp_val v, slong from, slong end)
{
    slong x, k;

    for (x = from; x <= end; x++)
    {
        const uint32_t * s = _slots(p, p->ins + x);

        for (k = 0; k < p->ins[x].nr_in; k++)
            if (s[k] == v && (x == end || p->ins[x].op != SLP_OP_NOT || !_fact(p, x, end)))
                return 0;
    }
    return 1;
}

/* The number k of carries that carried value j of the loop at instruction
 * ix of p (to end) is split into (see above), or 0 if it is not; D_i and
 * A_i are then written to dix[i - 1] and eix[i - 1]. */
static slong
_split(slp_srcptr p, slong ix, slong end, slong j, slong * dix, slong * eix)
{
    slp_ins_srcptr B = p->ins + ix;
    slp_val h = B->out0 + 1 + (slp_val) j, cur = _slots(p, p->ins + end)[j], lo = SLP_NONE;
    slong d[UNROLL_SPLIT], a[UNROLL_SPLIT], nk = 0, nroot = 0, i, i2, at, sl, dw;
    ulong acc[3] = { 0, 0, 0 };
    int paired = 0;

    if (_slp_ctx_limb(p->ctx) != 64 || p->vals[h].type != SLP_MAIN || p->vals[h].lanes > 1)
        return 0;

    /* D_k, ..., D_1, down to w */
    for (;;)
    {
        slong dd = _def_in(p, cur, ix, end);
        slp_ins_srcptr D;
        slp_val wi;

        if (dd < 0 || p->ins[dd].op != SLP_OP_ADC || p->ins[dd].out0 != cur)
            break;
        D = p->ins + dd;
        wi = _is_zero(p, D->in[1]) ? D->in[0] : _is_zero(p, D->in[0]) ? D->in[1] : SLP_NONE;
        if (wi == SLP_NONE)
            break;
        if (nk == UNROLL_SPLIT
                || _uses_of(p, cur, ix + 1, end, &at, &sl) != 1
                || (nk == 0 ? (at != end || sl != j) : (at != d[nk - 1] || sl == 2))
                || !_only_facts(p, D->out0 + 1, ix + 1, end))
            return 0;
        d[nk++] = dd;
        cur = wi;
    }
    if (nk < 2 || cur == h)
        return 0;
    dw = _def_in(p, cur, ix, end);
    if (dw >= 0 && (p->ins[dw].op == SLP_OP_ADC || p->ins[dw].op == SLP_OP_SBB))
        return 0;
    if (dw >= 0 && p->ins[dw].op == SLP_OP_MULFULL && cur == p->ins[dw].out0 + 1)
        lo = p->ins[dw].out0;

    /* the A_i */
    for (i = 0; i < nk; i++)
    {
        slp_val cin = p->ins[d[i]].in[2];
        slong ad = _def_in(p, cin, ix, end);

        if (ad < 0 || p->ins[ad].op != SLP_OP_ADC || p->ins[ad].out0 + 1 != cin
                || !_is_zero(p, p->ins[ad].in[2])
                || _uses_of(p, cin, ix + 1, end, &at, &sl) != 1)
            return 0;
        for (i2 = 0; i2 < i; i2++)
            if (a[i2] == ad)
                return 0;
        a[i] = ad;
    }

    /* h, once, as a word an A_i adds */
    if (_uses_of(p, h, ix + 1, end, &at, &sl) != 1 || sl == 2 || p->ins[at].in[1 - sl] == h)
        return 0;
    for (i = 0; i < nk && a[i] != at; i++)
        ;
    if (i == nk)
        return 0;

    /* the sums of the A_i: each used once by another, as a word, but for
       one; and the bound */
    for (i = 0; i < nk; i++)
    {
        slp_ins_srcptr A = p->ins + a[i];

        if (_uses_of(p, A->out0, ix + 1, end, &at, &sl) == 1 && sl < 2)
        {
            for (i2 = 0; i2 < nk && a[i2] != at; i2++)
                ;
            if (i2 == nk)
                nroot++;
        }
        else
            nroot++;

        for (sl = 0; sl < 2; sl++)
        {
            slp_val v = A->in[sl];

            for (i2 = 0; i2 < nk && p->ins[a[i2]].out0 != v; i2++)
                ;
            if (i2 < nk)
                continue;                       /* (a sum of an A_i) */
            if (v == h)
                _acc_add(acc, 0, UWORD_MAX);
            else if (v == lo && !paired)
            {
                _acc_add(acc, UWORD_MAX - 1, 1);        /* (B - 1)^2 */
                paired = 1;
            }
            else
                _acc_add(acc, 0, _word_bound(p, v));
        }
    }
    if (nroot != 1)
        return 0;
    if (!paired)
        _acc_add(acc, _word_bound(p, cur), 0);
    if (acc[2] != 0)
        return 0;

    for (i = 0; i < nk; i++)
    {
        dix[i] = d[nk - 1 - i];
        eix[i] = a[nk - 1 - i];
    }
    return nk;
}

/* The number of carries carried value j of the loop at instruction ix of
 * p (to end) is deferred as (0 if it is not), with kept carries in the
 * flags already; its ADCs are then written to dix and eix. */
static slong
_deferral(const slp_unroll_struct * o, slong ix, slong end, slong j, slong kept,
        slong * dix, slong * eix)
{
    slong n;

    /* (carries of vectors are never in the flags) */
    if (o->p->vals[o->p->ins[ix].out0 + 1 + j].lanes != 1)
        return 0;
    if (_defer(o->p, ix, end, j, dix, eix))
        return 1;
    if (o->carries < 2)
        return 0;
    n = _split(o->p, ix, end, j, dix, eix);
    return (kept + n <= o->carries) ? n : 0;
}

/* Finds a sum that the copies of the loop at instruction ix of p (to end) add up
 * apart (see above), among the carried values neither merged nor deferred.  What only
 * the first copy leaves out has skip 2: the ADCs, and facts on the last carry (which
 * hold for a part of the sum if they do for all of it). */
static void
_sum(slp_unroll_struct * o, slong ix, slong end)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    const uint32_t * e = _slots(p, p->ins + end);
    slong nr = B->nr_in - 1, first, k, m, at, sl, x, y, ncy = 0;
    int fact = 0;

    o->turns = 0;
    o->ns = o->nt = 0;
    if (_slp_ctx_limb(p->ctx) == 0)
        return;
    for (first = 0; first < nr; first++)
    {
        slp_val cy = SLP_NONE;

        for (m = 0, k = first; m < UNROLL_SUM; m++)
        {
            slp_val h = B->out0 + 1 + (slp_val) k;
            slp_ins_srcptr A;

            /* h is only read by an ADC, whose sum is only the next h */
            if (o->slot[k] < 0 || o->ndef[k] != 0 || p->vals[h].type != SLP_MAIN || p->vals[h].lanes > 1
                    || _uses_of(p, h, ix + 1, end, &at, &sl) != 1 || at == end || sl > 1)
                break;
            A = p->ins + at;
            if (A->op != SLP_OP_ADC || e[k] != A->out0 || A->in[1 - sl] == h
                    || (m == 0 ? !_is_zero(p, A->in[2]) : A->in[2] != cy)
                    || _uses_of(p, A->out0, ix + 1, end, &x, &y) != 1)
                break;
            o->sk[m] = k;
            o->sa[m] = at;
            o->sx[m] = A->in[1 - sl];
            cy = A->out0 + 1;

            /* the next: that which takes the carry */
            if (_uses_of(p, cy, ix + 1, end, &at, &sl) != 1 || at == end || sl != 2 || p->ins[at].op != SLP_OP_ADC)
            {
                m++;
                break;
            }
            for (k = 0; k < nr && e[k] != p->ins[at].out0; k++)
                ;
            if (k == nr)
            {
                m = 0;
                break;
            }
        }
        if (m >= 2 && o->sa[m - 1] >= 0 && cy == p->ins[o->sa[m - 1]].out0 + 1 && _only_facts(p, cy, ix + 1, end))
            break;
    }
    if (first == nr)
        return;

    o->ns = m;
    for (o->nt = m; o->nt > 1 && _is_zero(p, o->sx[o->nt - 1]); o->nt--)
        ;
    for (k = 0; k < m; k++)
        o->skip[o->sa[k]] = 2;
    for (x = ix + 1; x < end; x++)
        if (p->ins[x].op == SLP_OP_NOT && p->ins[x].in[0] == p->ins[o->sa[m - 1]].out0 + 1)
        {
            o->skip[x] = 2;
            for (y = x + 1; y < end; y++)
                if (p->ins[y].op == SLP_OP_ASSUME && p->ins[y].in[0] == p->ins[x].out0)
                {
                    o->skip[y] = 2;
                    fact = 1;
                }
        }
    for (k = 0; k < nr; k++)
        ncy += (p->vals[B->out0 + 1 + k].type == SLP_CARRY);
    o->turns = (o->may_turn && fact && m == 2 && o->nt == 2 && ncy + o->nd == 0 && o->carries >= 2);
}

/* Whether the loop at instruction ix of p (to end), its carried values
 * kept, deferred or split as o has it (nothing merged), may be entered
 * between its copies: whether the registers its copies need at most fit
 * in o->budget (see above). */
static int
_entered(const slp_unroll_struct * o, slong ix, slong end)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    slong nr = B->nr_in - 1, words = 0, carries = o->nd, nr_arr = 0, nr_inv = 0, most = 0;
    slong k, x, j;
    slp_val seen[2 * (UNROLL_BODY + 1) * 4];
    slong arrs[UNROLL_BODY + 1], at_arr[UNROLL_BODY + 1];

    /* (the products of vectors that a loop with SEAMs sums are not kept as
       _slp_pairs has them) */
    for (k = ix + 1; k < end && p->ins[ix].nr_out > 1; k++)
        if ((p->ins[k].op == SLP_OP_MULFULL || p->ins[k].op == SLP_OP_MULHI) && p->vals[p->ins[k].out0].lanes > 1)
            return 0;

    if (o->budget <= 0 || o->mh >= 0)
        return 0;

    for (k = 0; k < nr; k++)
    {
        if (p->vals[B->out0 + 1 + k].type == SLP_CARRY)
            carries++;
        else
            words += 2;
    }
    if (carries > o->carries)
        words += 2 * carries;
    /* (the words of a sum added up apart are never read late, and are in two registers
       each if they have a t) */
    words -= o->ns - o->nt;

    for (x = ix + 1; x < end; x++)
    {
        slp_ins_srcptr ins = p->ins + x;
        const uint32_t * s = _slots(p, ins);
        int i = (_slp_op_index(ins->op) < 0) ? -1 : ins->nr_in;

        if (o->skip[x] == 1)
            continue;

        /* (an array once for each index into it, a value from before the loop once) */
        if (i >= 0)
        {
            slong v = s[_slp_op_index(ins->op)];

            for (j = 0; j < nr_arr && !(arrs[j] == (slong) s[i] && at_arr[j] == v); j++)
                ;
            if (j == nr_arr)
            {
                arrs[nr_arr] = s[i];
                at_arr[nr_arr++] = v;
            }
        }
        for (k = 0; k < ins->nr_in; k++)
        {
            slp_val_info_srcptr v = p->vals + s[k];

            if (v->kind == SLP_VAL_CONST || (v->kind == SLP_VAL_INS && (slong) v->aux >= ix))
                continue;
            for (j = 0; j < nr_inv && seen[j] != s[k]; j++)
                ;
            if (j == nr_inv && nr_inv < (slong) (sizeof(seen) / sizeof(seen[0])))
                seen[nr_inv++] = s[k];
        }

        /* the values of the body live at x: made at or before it, and
           used at or after it (or made at it) */
        {
            slong live = 0, d;

            for (d = ix + 1; d <= x; d++)
            {
                slp_ins_srcptr di = p->ins + d;

                if (o->skip[d] == 1)
                    continue;
                for (k = 0; k < di->nr_out; k++)
                {
                    slp_val v = di->out0 + k;
                    slong at = d, sl;

                    if (_uses_of(p, v, x, end, &at, &sl) != 0 || d == x)
                        live++;
                }
            }
            most = FLINT_MAX(most, live);
        }
    }

    return words + nr_arr + nr_inv + 1 + most <= o->budget;
}

/* Copies of the body of the loop at instruction ix of p (to end) into q,
 * from carried values c of q (the deferred carries after the others), with
 * its index at i, or if o->seams, each copy making its own and the copies
 * split by SEAMs (see above); the next values of the last are written to
 * next.  With a sum added up apart (if u > 1), its words t are next after the
 * others: from c if o->seams, else only written here. */
static void
_copies(slp_unroll_struct * o, slong ix, slong end, const slp_val * c, slp_val i,
        slong u, slp_val * next)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr B = p->ins + ix;
    const uint32_t * e = _slots(p, p->ins + end);
    slong nr = o->nr, nc = 0, ns = (u > 1 && !o->turns) ? o->ns : 0, nt = (ns != 0) ? o->nt : 0, j, k, x, y;
    slp_val * t;

    for (k = 0; k < nr; k++)
        nc += (o->slot[k] >= 0);
    nc += o->nd;
    t = next + nc;
    if (o->seams)
        nc += nt + 2 * o->turns;
    for (k = 0; k < nc; k++)
        next[k] = c[k];
    for (j = 0; j < u; j++)
    {
        if (o->seams)
        {
            slp_fit_length(o->q, 3, 2 + nc, 1 + nc);
            if (j > 0)
                slp_seam(o->q, o->sl, next, next);
            o->k = slp_mul_2exp(o->q, slp_loop_index(o->sl), o->shift);
            i = slp_add(o->q, o->k, o->t);
        }
        /* (one for all copies that see it) */
        for (k = 0; k < o->nr_adr && (j == 0 || o->seams); k++)
        {
            slp_fit_length(o->q, 1, 1, 0);
            o->map[p->ins[o->adr[k]].out0] = slp_add(o->q, o->adb[k], o->k);
        }
        for (k = 0; k < nr; k++)
            o->map[B->out0 + 1 + k] = (o->slot[k] >= 0) ? next[o->slot[k]] : o->zc;
        for (k = 0; k < nt && j > 0; k++)
            o->map[B->out0 + 1 + o->sk[k]] = t[k];
        for (x = ix + 1; x < end; x++)
        {
            if (o->skip[x] == 1 || (o->skip[x] == 2 && ns != 0 && j == 0))
                continue;
            _copy_ins(o, x, B->out0, i, (int32_t) j);
            /* (h + y + 0 adds x + y + c, and A_i adds c_i) */
            for (k = 0; k < nr; k++)
                for (y = 0; y < o->ndef[k]; y++)
                    if (o->eix[UNROLL_SPLIT * k + y] == x)
                        o->q->ins[o->q->nr_ins - 1].in[2] = next[o->pos[UNROLL_SPLIT * k + y]];
            if (o->turns && x == o->sa[0])
                o->q->ins[o->q->nr_ins - 1].in[2] = next[o->tc + j % 2];
            if (o->turns && x == o->sa[1])
                next[o->tc + j % 2] = o->map[p->ins[x].out0 + 1];
        }
        for (k = 0; k < nt; k++)
            t[k] = _map(o, (j == 0) ? o->sx[k] : e[o->sk[k]]);
        for (k = nt; k < ns && j > 0; k++)
            next[o->slot[o->sk[k]]] = _map(o, e[o->sk[k]]);
        /* (all read before the carried values change) */
        for (k = 0; k < nr; k++)
        {
            if (o->slot[k] < 0)
                continue;
            for (y = 0; y < ns && o->sk[y] != k; y++)
                ;
            if (y < ns)
                continue;
            if (k == o->mh)
            {
                slp_val v = _map(o, e[k]), cy;

                /* (w + 0 + c_j, carrying nothing) */
                for (y = 0; y < nr; y++)
                    if (o->slot[y] < 0)
                    {
                        slp_fit_length(o->q, 3, 3, 0);
                        slp_adc(o->q, &v, &cy, v, o->zw, _map(o, e[y]));
                        slp_assume(o->q, slp_not(o->q, cy));
                    }
                next[o->slot[k]] = v;
            }
            else if (o->ndef[k] == 0)
                next[o->slot[k]] = _map(o, e[k]);
            else
            {
                const uint32_t * s = p->ins[o->dix[UNROLL_SPLIT * k]].in;

                next[o->slot[k]] = _map(o, _is_zero(p, s[1]) ? s[0] : s[1]);
                for (y = 0; y < o->ndef[k]; y++)
                    next[o->pos[UNROLL_SPLIT * k + y]]
                        = _map(o, p->ins[o->dix[UNROLL_SPLIT * k + y]].in[2]);
            }
        }
    }

    if (ns != 0)
    {
        slp_val cy = slp_const_carry(o->q, 0), zero = slp_const_main(o->q, (ulong []) { 0 });

        slp_fit_length(o->q, ns, 2 * ns, 0);
        for (k = 0; k < ns; k++)
            slp_adc(o->q, next + o->slot[o->sk[k]], &cy, next[o->slot[o->sk[k]]],
                    (k < nt) ? t[k] : zero, cy);
    }
}

/* Appends to q the loop at instruction ix of p (to end) unrolled into u
 * copies. */
static void
_unrolled(slp_unroll_struct * o, slong ix, slong end, slong u)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr B = p->ins + ix, E = p->ins + end;
    const uint32_t * s = _slots(p, B);
    slong nr = B->nr_in - 1, nc, nk, fin = -1, k, x, y, ncy = 0, sh = (u == 2) ? 1 : (u == 4) ? 2 : 3;
    int32_t min = (int32_t) s[nr + 1], mult = (int32_t) s[nr + 2];
    slp_val n = _map(o, s[0]), rem = SLP_NONE, m, i, * c, * next;
    slp_val_info_srcptr nv = p->vals + s[0];
    slp_loop l;
    int rest = (mult % u != 0), cn = (nv->kind == SLP_VAL_CONST);
    int64_t w = cn ? (int64_t) p->cst64[nv->aux] : 0;

    /* the carries merged into a word, if any, and the carried values of q
       for the others */
    o->nr = nr;
    o->nd = 0;
    o->mh = -1;
    o->dix = flint_malloc((3 * UNROLL_SPLIT + 3) * FLINT_MAX(nr, 1) * sizeof(slong));
    o->eix = o->dix + UNROLL_SPLIT * FLINT_MAX(nr, 1);
    o->pos = o->eix + UNROLL_SPLIT * FLINT_MAX(nr, 1);
    o->slot = o->pos + UNROLL_SPLIT * FLINT_MAX(nr, 1);
    o->ndef = o->slot + FLINT_MAX(nr, 1);
    {
        unsigned char * mc = (unsigned char *) (o->ndef + FLINT_MAX(nr, 1));

        for (k = 0; k < nr; k++)
            ncy += (p->vals[B->out0 + 1 + k].type == SLP_CARRY);
        if (ncy <= o->carries || !_merge(p, ix, end, mc, &o->mh, &fin, o->skip))
            memset(mc, 0, nr);
        for (k = nk = 0; k < nr; k++)
            o->slot[k] = mc[k] ? -1 : nk++;
    }
    if (o->mh >= 0)
    {
        o->zc = slp_const_carry(q, 0);
        o->zw = slp_const_main(q, (ulong []) { 0 });
    }

    /* the carried values deferred or split (if none are merged), and what
       is then not copied: their ADCs x + 0 + c (D_i) and the facts on
       their carries */
    for (k = 0; k < nr; k++)
    {
        slong i, d;

        o->ndef[k] = (o->mh < 0) ? _deferral(o, ix, end, k, ncy + o->nd,
                o->dix + UNROLL_SPLIT * k, o->eix + UNROLL_SPLIT * k) : 0;
        for (i = 0; i < o->ndef[k]; i++)
        {
            slp_val cy;

            d = o->dix[UNROLL_SPLIT * k + i];
            cy = p->ins[d].out0 + 1;
            o->pos[UNROLL_SPLIT * k + i] = nk + o->nd++;
            o->skip[d] = 1;
            for (x = ix + 1; x < end; x++)
                if (p->ins[x].op == SLP_OP_NOT && p->ins[x].in[0] == cy)
                {
                    o->skip[x] = 1;
                    for (y = x + 1; y < end; y++)
                        if (p->ins[y].op == SLP_OP_ASSUME && p->ins[y].in[0] == p->ins[x].out0)
                            o->skip[y] = 1;
                }
        }
    }
    nc = nk + o->nd;
    o->ns = o->nt = o->turns = 0;
    if (o->mh < 0)
        _sum(o, ix, end);

    c = flint_malloc(2 * (nc + UNROLL_SUM) * sizeof(slp_val));
    next = c + nc + UNROLL_SUM;
    for (k = 0; k < nr; k++)
        if (o->slot[k] >= 0)
            c[o->slot[k]] = _map(o, s[1 + k]);
    for (k = 0; k < nr; k++)
        for (y = 0; y < o->ndef[k]; y++)
            c[o->pos[UNROLL_SPLIT * k + y]] = slp_const_carry(q, 0);

    /* what is added to the index, for the first loop made */
    o->nr_adr = 0;
    for (x = ix + 1; x < end; x++)
    {
        int j = _address(p, ix, x, end);

        if (j >= 0)
        {
            o->skip[x] = 1;
            o->adb[o->nr_adr] = _map(o, p->ins[x].in[j]);
            o->adr[o->nr_adr++] = x;
        }
    }

    /* one loop entered between its copies (see above), or a loop for the
       rest and one of the copies */
    o->seams = _entered(o, ix, end);
    o->turns &= o->seams;
    if (o->seams)
    {
        o->tc = nc;
        for (k = 0; k < 2 && o->turns; k++)
            c[nc++] = slp_const_carry(q, 0);
        for (k = 0; k < o->nt && !o->turns; k++)
            c[nc++] = slp_const_main(q, (ulong []) { 0 });
        o->shift = slp_const_z64(q, sh);
        if (cn)
        {
            o->t = slp_const_z64(q, -(int64_t) ((-(uint64_t) w) & (u - 1)));
        }
        else
        {
            slp_val mask = slp_const_z64(q, u - 1);

            slp_fit_length(q, 3, 3, 0);
            o->t = slp_neg(q, slp_and(q, slp_neg(q, n), mask));
        }
        slp_fit_length(q, 1 + o->nr_adr, 1 + nc + o->nr_adr, 3 + nc);
        for (k = 0; k < o->nr_adr; k++)
            o->adb[k] = slp_add(q, o->adb[k], o->t);
        o->sl = slp_loop_begin(q, n, min, mult, nc, c);
        for (k = 0; k < nc; k++)
            c[k] = slp_loop_carried(o->sl, k);
        _copies(o, ix, end, c, SLP_NONE, u, next);
        slp_fit_length(q, 1, nc, 1 + nc);
        slp_loop_end(q, o->sl, next, c);
    }
    else
    {
        /* (a constant trip count is split here, as nothing simplifies the
           program after) */
        if (cn)
            rest = ((w & (u - 1)) != 0);

        /* (constants are made before the room for the instructions, as
           they take room of their own) */
        if (rest)
        {
            slp_val mask = slp_const_z64(q, cn ? (w & (u - 1)) : (u - 1));

            slp_fit_length(q, 3, 2 + nc, 3 + nc);
            rem = cn ? mask : slp_and(q, n, mask);
            l = slp_loop_begin(q, rem, cn ? (int32_t) (w & (u - 1)) : 0, 1, nc, c);
            for (k = 0; k < nc; k++)
                c[k] = slp_loop_carried(l, k);
            o->k = slp_loop_index(l);
            /* (on average, unless it is a constant) */
            slp_loop_expect(q, l, (u - 1) / 2.0);
            _copies(o, ix, end, c, o->k, 1, next);
            slp_fit_length(q, 1, nc, 1 + nc);
            slp_loop_end(q, l, next, c);
        }

        /* (no main loop for a constant trip count below u) */
        if (!cn || (w >> sh) != 0)
        {
            slp_val shift = slp_const_z64(q, sh), kw;

            m = cn ? slp_const_z64(q, w >> sh) : SLP_NONE;
            slp_fit_length(q, 4 + o->nr_adr, 4 + nc + o->nr_adr, 3 + nc);
            if (!cn)
                m = slp_div_2exp(q, n, shift);
            for (k = 0; k < o->nr_adr && rest; k++)
                o->adb[k] = slp_add(q, o->adb[k], rem);
            l = slp_loop_begin(q, m, cn ? (int32_t) (w >> sh) : (min >> sh),
                    (mult % u == 0) ? mult / (int32_t) u : 1, nc, c);
            for (k = 0; k < nc; k++)
                c[k] = slp_loop_carried(l, k);
            slp_loop_expect(q, l, _slp_loop_trips(o->p, ix) / u);
            kw = slp_mul_2exp(q, slp_loop_index(l), shift);
            o->k = kw;
            i = rest ? slp_add(q, rem, kw) : kw;
            _copies(o, ix, end, c, i, u, next);
            slp_fit_length(q, 1, nc, 1 + nc);
            slp_loop_end(q, l, next, c);
        }
    }

    /* the deferred carries are added to their word after the loop */
    for (k = 0; k < nr; k++)
    {
        if (o->slot[k] < 0)
            continue;
        if (o->ndef[k] == 0)
            o->map[E->out0 + k] = c[o->slot[k]];
        else
        {
            slp_val zero = slp_const_main(q, (ulong []) { 0 }), sum = c[o->slot[k]], cy;

            for (y = 0; y < o->ndef[k]; y++)
            {
                slp_fit_length(q, 1, 2, 0);
                slp_adc(q, &sum, &cy, sum, zero, c[o->pos[UNROLL_SPLIT * k + y]]);
            }
            o->map[E->out0 + k] = sum;
        }
    }
    /* (the merged carries added up after the loop are the merged word) */
    if (o->mh >= 0 && fin >= 0)
        o->map[p->ins[fin].out0] = c[o->slot[o->mh]];
    flint_free(o->dix);
    flint_free(c);
}

int
_slp_unroll_copies(const slp_t p, slong ix)
{
    slp_unroll_struct o;
    slong end;

    memset(&o, 0, sizeof(o));
    o.p = p;
    o.carries = -1;
    return _factor(&o, ix, &end);
}

/* The signature of p, unchanged. */
static void
_signature(slp_unroll_struct * o)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong k;

    for (k = 0; k < p->nr_args; k++)
    {
        slp_arg_srcptr g = p->args + k;

        if (g->is_array)
        {
            slp_arr_info_srcptr arr = p->arrs + g->idx;

            if (arr->kind == SLP_ARR_INPUT) slp_input(q, (slp_type_t) arr->type);
            else if (arr->kind == SLP_ARR_OUTPUT) slp_output(q, (slp_type_t) arr->type);
            else slp_inplace(q, (slp_type_t) arr->type);
        }
        else
            o->map[g->idx] = slp_scalar(q, (slp_type_t) p->vals[g->idx].type);
    }
    _slp_copy_words(q, p);
    _slp_copy_perms(q, p);

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, (slp_arr) k, _map(o, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, (slp_arr) k, _map(o, p->arrs[k].times));
    }
}

slong
_slp_unroll(slp_t q, const slp_t p, int carries, int wide, int budget, int turns, slp_arena_ptr a)
{
    slp_unroll_struct o;
    slong ix, end, u, nr = 0, width = 1;

    FLINT_ASSERT(wide == 4 || wide == 8);
    o.p = p;
    o.q = q;
    o.carries = carries;
    o.wide = wide;
    o.budget = budget;
    o.may_turn = turns;
    o.seams = 0;
    o.nr_adr = 0;

    /* (q is left empty if nothing is unrolled) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && _factor(&o, ix, &end) > 1)
            break;
    if (ix == p->nr_ins)
        return 0;

    o.map = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    memset(o.map, 0xff, FLINT_MAX(p->nr_vals, 1) * sizeof(slp_val));
    o.imap = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, p->ins[ix].nr_in);
    o.tmp = _slp_arena_alloc(a, width * sizeof(uint32_t));
    o.skip = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1));
    memset(o.skip, 0, FLINT_MAX(p->nr_ins, 1));

    _signature(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (u = _factor(&o, ix, &end)) > 1)
        {
            _unrolled(&o, ix, end, u);
            ix = end;
            nr++;
        }
        else if (!o.skip[ix])
            _copy_ins(&o, ix, SLP_NONE, SLP_NONE, 0);
    }

    return nr;
}
