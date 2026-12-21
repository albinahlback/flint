/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <math.h>
#include <string.h>
#include "longlong.h"
#include "fmpz.h"
#include "gr.h"
#include "slp.h"

/* One forward walk over p, rebuilding it into q.  Every instruction other
 * than LOAD, STORE and the control ops is, in this order:
 *
 *  - put in canonical form: the operands of a commutative op are ordered
 *    with constants second, and otherwise by value;
 *  - folded, if its operands are constants and _slp_eval succeeds;
 *  - simplified, if an identity (x + 0 = x, x - x = 0, ...) gives one of
 *    its operands or a constant, or for ADC and SBB, x + 0 + 0 = x and
 *    x - 0 - 0 = x with no carry out;
 *  - reduced, if it multiplies or divides by a power of two: to a shift,
 *    or for a remainder to a mask, where these agree for all operands;
 *  - merged with an earlier instruction with the same op and operands, if
 *    that is visible here: before the innermost loop or if around it, or in
 *    the same arm.
 *
 * An ASSUME that is not known to hold is kept, and what it says is used in
 * the rest of its block (see _learn): the values it fixes are constants
 * there.
 *
 * Instructions that _slp_licm finds invariant in a loop are rebuilt just
 * before the loop (or the if around it they leave with it) instead of in
 * place, and so are merged with what is visible there.
 *
 * Constants are merged too, except MAIN constants of rings that are not the
 * limb ring or a float ring (whose constants are merged by bits, so +0 and
 * -0 stay apart).
 *
 * Over a float ring, only identities that hold for every double, -0 and
 * NaN included, are applied: x + -0 = x, x - +0 = x, x * 1 = x, x / 1 = x,
 * x * 2^0 = x, min and max of x and x, and x < x false (but not x + 0 = x, x * 0 = 0, x - x = 0 or x <= x), and x / c is x * (1
 * / c) for c = +-2^k where 1 / c is a double (both are x / c rounded
 * once).  Loops and ifs are copied as they are, with all their carried
 * values and results; what becomes unused is left to slp_dce.
 *
 * With relaxations (fp, the SLP_FP_* of the options), each instruction on
 * doubles without SLP_INS_EXACT gets them as its flags (SLP_INS_*, see
 * _flags), and what its flags allow is done:
 *
 *  - SLP_INS_NO_SIGNED_ZEROS: x + 0 = x and x - -0 = x;
 *  - SLP_INS_FINITE: x - x = 0, x / x = 1, x == x and x <= x true and
 *    x != x false; with both, x * 0 = 0;
 *  - SLP_INS_RECIP: x / c = x * (1 / c) for every constant c, and x / y =
 *    x * (1 / y) where p has more than one division by y, or y is made
 *    before the innermost loop around the division (so that 1 / y leaves
 *    the loop in the next round);
 *  - SLP_INS_CONTRACT: a b + c, a b - k and c - a k (k a constant) as an
 *    FMA, if the product a b allows it too.
 *
 * What a relaxation of two instructions makes has the flags they both
 * have. */

/* An instruction, or a constant (op SLP_OP_COUNT, with its value in in[0]
 * and in[1]), in a hash table. */
typedef struct
{
    uint32_t next;          /* older entry with the same hash, or SLP_NONE */
    uint32_t hash;
    uint16_t op;
    uint8_t nr_in;
    uint8_t type;
    uint32_t in[4];
    slp_val val;            /* its (first) output */
}
slp_cse_entry;

typedef struct
{
    uint32_t * bucket;
    uint32_t mask;
    slp_cse_entry * entry;
    slong nr_entry;
}
slp_cse_table;

/* The handle of an open block of q, and the entries of the instruction
 * table when it was opened. */
typedef struct
{
    union
    {
        slp_loop loop;
        slp_do dos;
        slp_cond cond;
    }
    h;
    slong mark;
    slong learnt;               /* nr_learnt when it was opened */
    slp_val vals;               /* nr_vals of q when it was opened */
    int loop;                   /* a loop or a do loop */
}
slp_simplify_block;

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    gr_ctx_struct * ctx;
    int limb;
    int flt;                    /* over a float ring */
    uint32_t fp;                /* the relaxations, SLP_FP_* */
    uint32_t * nr_div;          /* value of p -> the divisions by it that
                                   may be relaxed (NULL if none) */
    int word;                   /* MAIN values are held in words: limb or flt */
    slp_val * map;              /* value of p -> value of q */
    slp_cse_table ins;          /* instructions, scoped by blocks */
    slp_cse_table cst;          /* word constants of q */
    slp_simplify_block * blk;
    slong nr_blk;
    slp_val * known;            /* value of q -> the constant it is known to
                                   be (from an ASSUME), or SLP_NONE */
    slp_val * learnt;           /* the values of q with known set, in order */
    slong nr_learnt;
    slp_licm_struct licm;       /* instructions of p to move out of loops */
}
slp_simplify_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Hash tables ***************************************************************/

static void
_table_init(slp_cse_table * t, slong n, slp_arena_ptr a)
{
    slong size = 16;

    /* at most one entry per bucket on average */
    while (size < n)
        size *= 2;

    t->bucket = _slp_arena_alloc(a, size * sizeof(uint32_t));
    t->mask = size - 1;
    t->entry = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(slp_cse_entry));
    t->nr_entry = 0;

    /* (SLP_NONE is all ones) */
    memset(t->bucket, 0xff, size * sizeof(uint32_t));
}

static uint32_t
_hash(uint16_t op, uint8_t type, slong nr_in, const uint32_t * in)
{
    uint64_t h = (uint64_t) op * 0x9e3779b97f4a7c15 + type;
    slong k;

    for (k = 0; k < nr_in; k++)
        h = (h ^ in[k]) * 0xff51afd7ed558ccd;

    return (uint32_t) (h ^ (h >> 32));
}

/* The value of the entry with this key and its hash h, or SLP_NONE. */
static slp_val
_find(const slp_cse_table * t, uint32_t h, uint16_t op, uint8_t type, slong nr_in, const uint32_t * in)
{
    uint32_t e;
    slong k;

    for (e = t->bucket[h & t->mask]; e != SLP_NONE; e = t->entry[e].next)
    {
        const slp_cse_entry * x = t->entry + e;

        if (x->hash != h || x->op != op || x->type != type || x->nr_in != nr_in)
            continue;

        for (k = 0; k < nr_in && x->in[k] == in[k]; k++)
            ;
        if (k == nr_in)
            return x->val;
    }

    return SLP_NONE;
}

static void
_insert(slp_cse_table * t, uint32_t h, uint16_t op, uint8_t type, slong nr_in, const uint32_t * in, slp_val val)
{
    slp_cse_entry * x = t->entry + t->nr_entry;
    slong k;

    x->hash = h;
    x->op = op;
    x->type = type;
    x->nr_in = nr_in;
    for (k = 0; k < nr_in; k++)
        x->in[k] = in[k];
    x->val = val;
    x->next = t->bucket[h & t->mask];
    t->bucket[h & t->mask] = t->nr_entry++;
}

/* Removes the entries added since there were mark of them; the newest entry
 * of a bucket is at its head. */
static void
_pop(slp_cse_table * t, slong mark)
{
    while (t->nr_entry > mark)
    {
        slp_cse_entry * x = t->entry + --t->nr_entry;

        t->bucket[x->hash & t->mask] = x->next;
    }
}

/* Constants *****************************************************************/

/* Whether v (of q) is a constant held in a word, which is then set. */
static int
_word_const(const slp_simplify_struct * o, slp_val v, uint64_t * w)
{
    slp_val_info_srcptr info = o->q->vals + v;

    if (info->kind != SLP_VAL_CONST)
        return 0;

    if (info->type != SLP_MAIN)
        *w = o->q->cst64[info->aux];
    else if (o->word)
        memcpy(w, GR_ENTRY(o->q->cst, info->aux, o->ctx->sizeof_elem), sizeof(uint64_t));
    else
        return 0;

    return 1;
}

/* A constant of q of a type held in a word. */
static slp_val
_const_word(slp_simplify_struct * o, uint8_t type, uint64_t w)
{
    slp_ptr q = o->q;
    uint32_t key[2] = { (uint32_t) w, (uint32_t) (w >> 32) };
    uint32_t h = _hash(SLP_OP_COUNT, type, 2, key);
    slp_val v = _find(&o->cst, h, SLP_OP_COUNT, type, 2, key);

    if (v != SLP_NONE)
        return v;

    /* (q has room, see _slp_simplify) */
    FLINT_ASSERT(q->nr_vals < q->alloc_vals);
    FLINT_ASSERT((type != SLP_MAIN) ? q->nr_cst64 < q->alloc_cst64 : q->nr_cst < q->alloc_cst);
    v = q->nr_vals++;
    q->vals[v].type = type;
    q->vals[v].kind = SLP_VAL_CONST;
    if (type != SLP_MAIN)
    {
        q->vals[v].aux = q->nr_cst64;
        q->cst64[q->nr_cst64++] = w;
    }
    else
    {
        q->vals[v].aux = q->nr_cst;
        memcpy(GR_ENTRY(q->cst, q->nr_cst, o->ctx->sizeof_elem), &w, sizeof(uint64_t));
        q->nr_cst++;
    }

    _insert(&o->cst, h, SLP_OP_COUNT, type, 2, key, v);
    return v;
}

/* The constant 0 or 1 of a type; SLP_NONE if the ring cannot make it. */
static slp_val
_const_small(slp_simplify_struct * o, uint8_t type, int one)
{
    gr_ptr x;
    slp_val v;
    int status;

    if (type == SLP_MAIN && o->flt)
        return _const_word(o, type, one ? UINT64_C(0x3ff0000000000000) : 0);

    if (type != SLP_MAIN || o->limb)
        return _const_word(o, type, one);

    GR_TMP_INIT(x, o->ctx);
    status = one ? gr_one(x, o->ctx) : gr_zero(x, o->ctx);
    v = (status == GR_SUCCESS) ? slp_const_main(o->q, x) : SLP_NONE;
    GR_TMP_CLEAR(x, o->ctx);

    return v;
}

/* Whether v (of q) is the constant c, where c is 0, 1 or -1 (all ones, for
 * words: 1 for CARRY). */
static int
_is(const slp_simplify_struct * o, slp_val v, int c)
{
    slp_val_info_srcptr info = o->q->vals + v;
    uint64_t w;

    if (_word_const(o, v, &w))
    {
        if (c == -1)
            return w == ((info->type == SLP_CARRY) ? 1 : UINT64_MAX);
        return w == (uint64_t) c;
    }

    if (info->kind != SLP_VAL_CONST || c == -1)
        return 0;

    return ((c == 0) ? gr_is_zero : gr_is_one)(GR_ENTRY(o->q->cst, info->aux,
                                       o->ctx->sizeof_elem), o->ctx) == T_TRUE;
}

/* The value of q for v of p, making constants as needed. */
static slp_val
_val(slp_simplify_struct * o, uint32_t v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;

    if (o->map[v] != SLP_NONE)
        return (o->known[o->map[v]] != SLP_NONE) ? o->known[o->map[v]] : o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_simplify: value %u used before its definition\n", (unsigned) v);

    if (info->type != SLP_MAIN)
        o->map[v] = _const_word(o, info->type, p->cst64[info->aux]);
    else if (o->word)
    {
        uint64_t w;

        memcpy(&w, GR_ENTRY(p->cst, info->aux, o->ctx->sizeof_elem), sizeof(uint64_t));
        o->map[v] = _const_word(o, SLP_MAIN, w);
    }
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, o->ctx->sizeof_elem));

    return o->map[v];
}

/* Assumptions ***************************************************************/

/* Learns that the CARRY value v of q is bit (0 or 1), where it is used
 * from here to the end of the block: and what follows, that the operand of
 * a NOT is the other, the operands of an AND that is 1 are 1, those of an
 * OR that is 0 are 0, and a word that EQ finds equal to a constant (or NE
 * not unequal) is that constant. */
static void
_learn(slp_simplify_struct * o, slp_val v, int bit)
{
    slp_ptr q = o->q;
    slp_ins_srcptr x;
    slp_val c;
    slong k;

    if (q->vals[v].kind == SLP_VAL_CONST || o->known[v] != SLP_NONE)
        return;
    c = _const_small(o, SLP_CARRY, bit);
    o->known[v] = c;
    o->learnt[o->nr_learnt++] = v;

    if (q->vals[v].kind != SLP_VAL_INS)
        return;
    x = q->ins + q->vals[v].aux;
    FLINT_ASSERT(slp_ins_nr_slots(x) <= 4);

    if (x->op == SLP_OP_NOT)
        _learn(o, x->in[0], !bit);
    else if ((x->op == SLP_OP_AND && bit) || (x->op == SLP_OP_OR && !bit))
        for (k = 0; k < 2; k++)
            _learn(o, x->in[k], bit);
    else if ((x->op == SLP_OP_EQ && bit) || (x->op == SLP_OP_NE && !bit))
    {
        slp_val a = x->in[0], b = x->in[1];
        uint64_t w;

        if (q->vals[a].kind == SLP_VAL_CONST)
            FLINT_SWAP(slp_val, a, b);
        if (q->vals[a].type == SLP_CARRY && _word_const(o, b, &w))
            _learn(o, a, (int) w);
        else if (q->vals[a].kind != SLP_VAL_CONST && o->known[a] == SLP_NONE
                && _word_const(o, b, &w) && (q->vals[a].type != SLP_MAIN || o->limb))
        {
            o->known[a] = b;
            o->learnt[o->nr_learnt++] = a;
        }
    }
}

/* Forgets what was learnt since there were mark facts. */
static void
_forget(slp_simplify_struct * o, slong mark)
{
    while (o->nr_learnt > mark)
        o->known[o->learnt[--o->nr_learnt]] = SLP_NONE;
}

/* Instructions **************************************************************/

/* Whether constants a and b of q should be swapped: words are ordered by
 * value, other MAIN constants by gr_cmp if the ring is ordered, and by
 * value number otherwise (which is not stable from one pass to the
 * next). */
static int
_const_after(const slp_simplify_struct * o, slp_val a, slp_val b)
{
    uint64_t x, y;
    slong sz = o->ctx->sizeof_elem;
    int c;

    if (_word_const(o, a, &x) && _word_const(o, b, &y))
        return x > y;

    if (gr_cmp(&c, GR_ENTRY(o->q->cst, o->q->vals[a].aux, sz),
                   GR_ENTRY(o->q->cst, o->q->vals[b].aux, sz), o->ctx) == GR_SUCCESS)
        return c > 0;

    return a > b;
}

/* (sets of ops are bit masks) */
STATIC_ASSERT(SLP_OP_COUNT <= 64);

#define BIT(op) (UINT64_C(1) << (op))

/* The ops whose first two operands commute. */
static const uint64_t _commutes = BIT(SLP_OP_ADD) | BIT(SLP_OP_MUL) | BIT(SLP_OP_MULLO)
    | BIT(SLP_OP_MULHI) | BIT(SLP_OP_MULFULL) | BIT(SLP_OP_FMA) | BIT(SLP_OP_AND)
    | BIT(SLP_OP_OR) | BIT(SLP_OP_XOR) | BIT(SLP_OP_MIN) | BIT(SLP_OP_MAX)
    | BIT(SLP_OP_EQ) | BIT(SLP_OP_NE) | BIT(SLP_OP_ADC);

/* The ops of two or more operands that _identity may simplify, which it
 * does only if the second operand is a constant or equals the first. */
static const uint64_t _binary_identities = BIT(SLP_OP_ADD) | BIT(SLP_OP_OR)
    | BIT(SLP_OP_XOR) | BIT(SLP_OP_SUB) | BIT(SLP_OP_MUL) | BIT(SLP_OP_MULLO)
    | BIT(SLP_OP_AND) | BIT(SLP_OP_MIN) | BIT(SLP_OP_MAX) | BIT(SLP_OP_EQ)
    | BIT(SLP_OP_LE) | BIT(SLP_OP_NE) | BIT(SLP_OP_LT) | BIT(SLP_OP_MUL_2EXP)
    | BIT(SLP_OP_DIV_2EXP) | BIT(SLP_OP_DIV) | BIT(SLP_OP_REM);

#undef BIT

/* Whether _identity may apply to op on operands t, of which those in the
 * mask c are constants (bit k for t[k]). */
static int
_may_simplify(slp_op_t op, const uint32_t * t, unsigned c)
{
    if (op == SLP_OP_MOVE)
        return 1;
    if (op == SLP_OP_SEL)
        return (c & 1) || t[1] == t[2];
    return ((_binary_identities >> op) & 1) && ((c & 2) || t[0] == t[1]);
}

/* Folds the instruction ins of p, as op with nr_in operands t of q, all
 * constants; returns 0 if it cannot. */
static int
_fold(slp_simplify_struct * o, slp_ins_srcptr ins, slp_op_t op, slong nr_in, const uint32_t * t)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong nr_out = ins->nr_out, k;
    slong sz = o->ctx->sizeof_elem;
    uint8_t type[8];
    const void * in[4];
    void * out[2];
    uint64_t w[2];
    gr_ptr m = NULL;
    int status;

    for (k = 0; k < nr_in; k++)
    {
        slp_val_info_srcptr info = q->vals + t[k];

        type[k] = info->type;
        if (info->type != SLP_MAIN) in[k] = q->cst64 + info->aux;
        else in[k] = GR_ENTRY(q->cst, info->aux, sz);
    }

    for (k = 0; k < nr_out; k++)
        type[nr_in + k] = p->vals[ins->out0 + k].type;

    if (!o->word)
        m = gr_heap_init_vec(2, o->ctx);

    for (k = 0; k < nr_out; k++)
        out[k] = (type[nr_in + k] != SLP_MAIN || o->word) ? (void *) (w + k) : GR_ENTRY(m, k, sz);

    status = _slp_eval(out, op, type, in, o->ctx);

    /* (making constants may move the constants of q) */
    for (k = 0; k < nr_out && status == GR_SUCCESS; k++)
    {
        if (type[nr_in + k] != SLP_MAIN || o->word)
            o->map[ins->out0 + k] = _const_word(o, type[nr_in + k], w[k]);
        else
            o->map[ins->out0 + k] = slp_const_main(q, GR_ENTRY(m, k, sz));
    }

    if (!o->word)
        gr_heap_clear_vec(m, 2, o->ctx);

    return status == GR_SUCCESS;
}

/* Whether v (of q) is the double with bits w. */
static int
_is_float(const slp_simplify_struct * o, slp_val v, uint64_t w)
{
    uint64_t x;

    return _word_const(o, v, &x) && x == w;
}

#define FLOAT_ONE       UINT64_C(0x3ff0000000000000)
#define FLOAT_NEG_ZERO  UINT64_C(0x8000000000000000)

/* _identity over a float ring (see above), for ops whose first operand is
 * MAIN, of an instruction with flags fl. */
static slp_val
_identity_float(slp_simplify_struct * o, slp_op_t op, const uint32_t * t, unsigned fl)
{
    slp_val a = t[0], b = t[1];
    int nsz = (fl & SLP_INS_NO_SIGNED_ZEROS) != 0, fin = (fl & SLP_INS_FINITE) != 0;

    switch (op)
    {
        case SLP_OP_ADD:
            return (_is_float(o, b, FLOAT_NEG_ZERO) || (nsz && _is_float(o, b, 0))) ? a : SLP_NONE;
        case SLP_OP_SUB:
            if (fin && a == b)
                return _const_word(o, SLP_MAIN, 0);
            return (_is_float(o, b, 0) || (nsz && _is_float(o, b, FLOAT_NEG_ZERO))) ? a : SLP_NONE;
        case SLP_OP_MUL:
            if (fin && nsz && (_is_float(o, b, 0) || _is_float(o, b, FLOAT_NEG_ZERO)))
                return _const_word(o, SLP_MAIN, 0);
            return _is_float(o, b, FLOAT_ONE) ? a : SLP_NONE;
        case SLP_OP_DIV:
            if (fin && a == b)
                return _const_word(o, SLP_MAIN, FLOAT_ONE);
            return _is_float(o, b, FLOAT_ONE) ? a : SLP_NONE;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            return (a == b) ? a : SLP_NONE;
        case SLP_OP_EQ:
        case SLP_OP_LE:
            return (fin && a == b) ? _const_word(o, SLP_CARRY, 1) : SLP_NONE;
        case SLP_OP_NE:
            return (fin && a == b) ? _const_word(o, SLP_CARRY, 0) : SLP_NONE;
        case SLP_OP_LT:
            return (a == b) ? _const_word(o, SLP_CARRY, 0) : SLP_NONE;
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            return _is(o, b, 0) ? a : SLP_NONE;
        default:
            return SLP_NONE;
    }
}

/* A value equal to the output of the one-output op on operands t of q,
 * with flags fl, by an identity, or SLP_NONE. */
static slp_val
_identity(slp_simplify_struct * o, slp_op_t op, uint8_t type, const uint32_t * t, unsigned fl)
{
    slp_val a = t[0], b = t[1];
    uint8_t ta = o->q->vals[a].type;

    if (o->flt && ta == SLP_MAIN && op != SLP_OP_MOVE)
        return _identity_float(o, op, t, fl);

    switch (op)
    {
        case SLP_OP_MOVE:
            return a;
        case SLP_OP_SEL:
            if (_is(o, a, 1)) return b;
            if (_is(o, a, 0)) return t[2];
            return (b == t[2]) ? b : SLP_NONE;
        case SLP_OP_ADD:
        case SLP_OP_OR:
        case SLP_OP_XOR:
            if (_is(o, b, 0)) return a;
            if (op == SLP_OP_OR && (a == b || _is(o, b, -1))) return b;
            if (op == SLP_OP_XOR && a == b) return _const_small(o, type, 0);
            return SLP_NONE;
        case SLP_OP_SUB:
            if (_is(o, b, 0)) return a;
            return (a == b) ? _const_small(o, type, 0) : SLP_NONE;
        case SLP_OP_MUL:
        case SLP_OP_MULLO:
            if (_is(o, b, 1)) return a;
            return _is(o, b, 0) ? b : SLP_NONE;
        case SLP_OP_AND:
            if (_is(o, b, 0) || a == b) return b;
            return _is(o, b, -1) ? a : SLP_NONE;
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            return (a == b) ? a : SLP_NONE;
        case SLP_OP_EQ:
        case SLP_OP_LE:
            return (a == b) ? _const_word(o, SLP_CARRY, 1) : SLP_NONE;
        case SLP_OP_NE:
        case SLP_OP_LT:
            return (a == b) ? _const_word(o, SLP_CARRY, 0) : SLP_NONE;
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            return _is(o, b, 0) ? a : SLP_NONE;
        case SLP_OP_DIV:
            return _is(o, b, 1) ? a : SLP_NONE;
        case SLP_OP_REM:
            return _is(o, b, 1) ? _const_small(o, ta, 0) : SLP_NONE;
        default:
            return SLP_NONE;
    }
}

/* If op multiplies or divides by 2^k with k > 0, rewrites op and its
 * operands t to a shift by k, or a remainder to a mask, if they agree for
 * all operands and on success; returns the new op.
 *
 * Over Z64, a product overflows exactly when the shift does, but division
 * rounds towards zero and shifting down rounds down, so only products are
 * rewritten.  Over Z, DIV_2EXP fails if the division is inexact, so again
 * only products are.  Limbs are rewritten for all three. */
static slp_op_t
_reduce(slp_simplify_struct * o, slp_op_t op, uint32_t * t)
{
    slp_ptr q = o->q;
    uint8_t type;
    slp_val_info_srcptr b;
    uint64_t w;
    slong k;

    if (op != SLP_OP_MUL && op != SLP_OP_MULLO && op != SLP_OP_DIV && op != SLP_OP_REM)
        return op;

    type = q->vals[t[0]].type;
    b = q->vals + t[1];

    if (type == SLP_Z64 || (type == SLP_MAIN && o->limb))
    {
        if (!_word_const(o, t[1], &w) || w < 2 || (w & (w - 1)) != 0
                || (type == SLP_Z64 && (op != SLP_OP_MUL || (int64_t) w < 0)))
            return op;

        k = flint_ctz(w);
        if (op == SLP_OP_REM)
        {
            t[1] = _const_word(o, SLP_MAIN, w - 1);
            return SLP_OP_AND;
        }

        t[1] = _const_word(o, SLP_Z64, k);
        return (op == SLP_OP_DIV) ? SLP_OP_DIV_2EXP : SLP_OP_MUL_2EXP;
    }

    if (type == SLP_MAIN && o->ctx->which_ring == GR_CTX_FMPZ
            && op == SLP_OP_MUL && b->kind == SLP_VAL_CONST)
    {
        const fmpz * x = GR_ENTRY(q->cst, b->aux, o->ctx->sizeof_elem);

        k = fmpz_val2(x);
        if (fmpz_sgn(x) > 0 && k > 0 && (slong) fmpz_bits(x) == k + 1)
        {
            t[1] = _const_word(o, SLP_Z64, k);
            return SLP_OP_MUL_2EXP;
        }
    }

    return op;
}

/* Appends op with flags fl and nr_in operands t of q, for ins of p (whose
 * immediates follow its operands s), and maps its outputs.  If op is not
 * that of ins, it has no immediates. */
static void
_emit(slp_simplify_struct * o, slp_op_t op, unsigned fl, slong nr_in, slp_ins_srcptr ins,
      const uint32_t * s, const uint32_t * t)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong nr_imm = slp_op_nr_imm(op), k;
    slp_ins_ptr out;
    uint32_t * u;

    FLINT_ASSERT(op == ins->op || nr_imm == 0);

    out = q->ins + q->nr_ins;
    out->op = op;
    out->flags = (op >= SLP_OP_MOVE) ? fl : 0;
    out->nr_in = nr_in;
    out->nr_out = ins->nr_out;
    out->out0 = (ins->nr_out != 0) ? q->nr_vals : SLP_NONE;

    u = _slp_ins_alloc_slots(q, out, nr_in + nr_imm);
    for (k = 0; k < nr_in; k++)
        u[k] = t[k];
    for (k = 0; k < nr_imm; k++)
        u[nr_in + k] = s[ins->nr_in + k];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val r = q->nr_vals++;

        q->vals[r].type = p->vals[ins->out0 + k].type;
        q->vals[r].kind = SLP_VAL_INS;
        q->vals[r].aux = q->nr_ins;
        o->map[ins->out0 + k] = r;
    }

    q->nr_ins++;
}

/* Relaxations **************************************************************/

/* The flags of ins of p (with operands s) in q: with the relaxations of o
 * if it is on doubles (has a MAIN operand or output) and not exact. */
static unsigned
_flags(const slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_srcptr p = o->p;
    unsigned fl = ins->flags;
    slong k;
    int dbl;

    if (o->fp == 0 || ins->op < SLP_OP_MOVE || (fl & SLP_INS_EXACT))
        return fl;

    dbl = (ins->nr_out != 0 && p->vals[ins->out0].type == SLP_MAIN);
    for (k = 0; k < ins->nr_in && !dbl; k++)
        dbl = (s[k] != SLP_NONE && p->vals[s[k]].type == SLP_MAIN);

    return dbl ? (fl | (o->fp << 1)) : fl;
}

/* Whether v (of q) is a double constant, which is then set. */
static int
_double(const slp_simplify_struct * o, slp_val v, double * d)
{
    uint64_t w;

    if (o->q->vals[v].type != SLP_MAIN || !_word_const(o, v, &w))
        return 0;
    memcpy(d, &w, sizeof(double));
    return 1;
}

static slp_val
_const_double(slp_simplify_struct * o, double d)
{
    uint64_t w;

    memcpy(&w, &d, sizeof(double));
    return _const_word(o, SLP_MAIN, w);
}

/* The MUL of q that makes v, if it may be contracted, else NULL. */
static slp_ins_srcptr
_product(const slp_simplify_struct * o, slp_val v)
{
    slp_ins_srcptr m;

    if (o->q->vals[v].kind != SLP_VAL_INS)
        return NULL;
    m = o->q->ins + o->q->vals[v].aux;
    return (m->op == SLP_OP_MUL && (m->flags & SLP_INS_CONTRACT)) ? m : NULL;
}

/* nr_vals of q when the innermost open loop was opened, or 0 if there is
 * none: values below it are made before the loop. */
static slp_val
_loop_vals(const slp_simplify_struct * o)
{
    slong k;

    for (k = o->nr_blk - 1; k >= 0; k--)
        if (o->blk[k].loop)
            return o->blk[k].vals;
    return 0;
}

/* The MAIN value of op with flags fl on the nr_in operands t of q (with no
 * immediates), merged with one visible here or made here. */
static slp_val
_make(slp_simplify_struct * o, slp_op_t op, unsigned fl, slong nr_in, const uint32_t * t)
{
    slp_ptr q = o->q;
    uint16_t key = (uint16_t) (op | (fl << 8));
    uint32_t h = _hash(key, 0, nr_in, t);
    slp_val v = _find(&o->ins, h, key, 0, nr_in, t);
    slp_ins_ptr out;
    slong k;

    if (v != SLP_NONE)
        return v;

    FLINT_ASSERT(slp_op_nr_imm(op) == 0 && nr_in <= 4);
    FLINT_ASSERT(q->nr_ins < q->alloc_ins && q->nr_vals < q->alloc_vals);

    v = q->nr_vals++;
    q->vals[v].type = SLP_MAIN;
    q->vals[v].kind = SLP_VAL_INS;
    q->vals[v].aux = q->nr_ins;

    out = q->ins + q->nr_ins++;
    out->op = op;
    out->flags = fl;
    out->nr_in = nr_in;
    out->nr_out = 1;
    out->out0 = v;
    for (k = 0; k < nr_in; k++)
        out->in[k] = t[k];

    _insert(&o->ins, h, key, 0, nr_in, t, v);
    return v;
}

#define FLOAT_SIGN UINT64_C(0x8000000000000000)

/* Rewrites op on operands t of q (from ins of p, with operands s), with
 * flags *fl, to another op if the relaxations allow it, or if it is exact
 * (x / +-2^k): sets t, *nr_in and *fl and returns the new op.  The new op
 * has no immediates. */
static slp_op_t
_rewrite(slp_simplify_struct * o, slp_op_t op, const uint32_t * s, slong * nr_in, uint32_t * t, unsigned * fl)
{
    slp_ptr q = o->q;
    double d, r;
    slong k;
    int e;

    if (!o->flt || q->vals[t[0]].type != SLP_MAIN)
        return op;

    if (op == SLP_OP_DIV)
    {
        if (_double(o, t[1], &d))
        {
            r = 1.0 / d;
            if ((*fl & SLP_INS_RECIP) || (fabs(frexp(d, &e)) == 0.5 && isfinite(r)))
            {
                t[1] = _const_double(o, r);
                return SLP_OP_MUL;
            }
        }
        else if ((*fl & SLP_INS_RECIP) && o->nr_div != NULL
                && (o->nr_div[s[1]] > 1 || t[1] < _loop_vals(o)))
        {
            t[1] = _make(o, SLP_OP_INV, *fl, 1, t + 1);
            return SLP_OP_MUL;
        }
        return op;
    }

    /* a b + c, a b - k = fma(a, b, -k) and c - a k = fma(a, -k, c) */
    if ((op == SLP_OP_ADD || op == SLP_OP_SUB) && (*fl & SLP_INS_CONTRACT))
    {
        for (k = 0; k < 2; k++)
        {
            slp_ins_srcptr m = _product(o, t[k]);
            uint32_t a, b, c = t[1 - k];
            unsigned mfl;
            uint64_t w;

            if (m == NULL)
                continue;
            a = m->in[0];
            b = m->in[1];
            mfl = m->flags;

            if (op == SLP_OP_SUB && k == 0)
            {
                if (!_word_const(o, c, &w))
                    continue;
                c = _const_word(o, SLP_MAIN, w ^ FLOAT_SIGN);
            }
            else if (op == SLP_OP_SUB)
            {
                /* (the constant of a product is second) */
                if (!_word_const(o, b, &w))
                    continue;
                b = _const_word(o, SLP_MAIN, w ^ FLOAT_SIGN);
            }

            t[0] = a;
            t[1] = b;
            t[2] = c;
            *nr_in = 3;
            *fl &= mfl;
            return SLP_OP_FMA;
        }
    }

    return op;
}

#undef FLOAT_SIGN

/* Instructions, again *******************************************************/

/* Puts the operands t of op, of which those in the mask *c are constants,
 * in canonical form (see above). */
static void
_canonical(const slp_simplify_struct * o, slp_op_t op, uint32_t * t, unsigned * c)
{
    unsigned c01 = *c & 3;

    if (!((_commutes >> op) & 1))
        return;

    if (c01 == 1 || (c01 == 0 && t[0] > t[1])
            || (c01 == 3 && _const_after(o, t[0], t[1])))
    {
        FLINT_SWAP(uint32_t, t[0], t[1]);
        *c ^= (c01 == 1 || c01 == 2) ? 3 : 0;
    }
}

/* The mask of the constants among the nr_in operands t of q. */
static unsigned
_consts(const slp_simplify_struct * o, slong nr_in, const uint32_t * t)
{
    unsigned c = 0;
    slong k;

    for (k = 0; k < nr_in; k++)
        if (t[k] != SLP_NONE && o->q->vals[t[k]].kind == SLP_VAL_CONST)
            c |= 1u << k;
    return c;
}

static void
_instruction(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_srcptr p = o->p;
    slp_op_t op = (slp_op_t) ins->op, op2;
    slong nr_in = ins->nr_in, k;
    unsigned fl = _flags(o, ins, s);
    uint32_t t[4];
    unsigned c;         /* bit k: t[k] is a constant */
    uint32_t h;
    uint16_t key;
    slp_val v;

    FLINT_ASSERT(nr_in <= 4);

    for (k = 0; k < nr_in; k++)
        t[k] = _val(o, s[k]);
    c = _consts(o, nr_in, t);

    if (op == SLP_OP_LOAD || op == SLP_OP_STORE || op == SLP_OP_RETURN)
    {
        _emit(o, op, fl, nr_in, ins, s, t);
        return;
    }

    _canonical(o, op, t, &c);

    if (c == (1u << nr_in) - 1 && _fold(o, ins, op, nr_in, t))
        return;

    /* x + 0 + 0 and x - 0 - 0: x, carrying nothing */
    if ((op == SLP_OP_ADC || op == SLP_OP_SBB) && (c & 6) == 6
            && _is(o, t[1], 0) && _is(o, t[2], 0))
    {
        o->map[ins->out0] = t[0];
        o->map[ins->out0 + 1] = _const_word(o, SLP_CARRY, 0);
        return;
    }

    if (ins->nr_out == 1 && _may_simplify(op, t, c))
    {
        v = _identity(o, op, p->vals[ins->out0].type, t, fl);
        if (v != SLP_NONE)
        {
            o->map[ins->out0] = v;
            return;
        }
    }

    /* (a rewritten op has an identity only if it is a product, which
       cannot fold: the dividend is not constant) */
    op2 = _rewrite(o, op, s, &nr_in, t, &fl);
    if (op2 != op)
    {
        op = op2;
        c = _consts(o, nr_in, t);
        _canonical(o, op, t, &c);
        if (_may_simplify(op, t, c))
        {
            v = _identity(o, op, p->vals[ins->out0].type, t, fl);
            if (v != SLP_NONE)
            {
                o->map[ins->out0] = v;
                return;
            }
        }
    }

    /* (the reduced ops have no immediates, as the originals) */
    if (c & 2)
        op = _reduce(o, op, t);

    /* the key is op and flags, so that an exact instruction and one that
       may be relaxed are not merged */
    key = (uint16_t) (op | (fl << 8));
    h = _hash(key, 0, nr_in, t);
    v = _find(&o->ins, h, key, 0, nr_in, t);
    if (v != SLP_NONE)
    {
        for (k = 0; k < ins->nr_out; k++)
            o->map[ins->out0 + k] = v + k;
        return;
    }

    _emit(o, op, fl, nr_in, ins, s, t);
    _insert(&o->ins, h, key, 0, nr_in, t, o->map[ins->out0]);
}

/* Blocks ********************************************************************/

/* Opens the block at blk[nr_blk], of q, a loop or not, whose handle is set
 * and which q had nr_vals values before. */
static void
_open(slp_simplify_struct * o, slp_val nr_vals, int loop)
{
    o->blk[o->nr_blk].vals = nr_vals;
    o->blk[o->nr_blk].loop = loop;
    o->blk[o->nr_blk].mark = o->ins.nr_entry;
    o->blk[o->nr_blk].learnt = o->nr_learnt;
    o->nr_blk++;
}

/* Rebuilds the instructions moved to just before the block that ix of p
 * begins. */
static void
_moved(slp_simplify_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    uint32_t m;

    if (o->licm.link == NULL)
        return;

    for (m = o->licm.link[ix]; m != SLP_NONE; m = o->licm.link[m])
        _instruction(o, p->ins + m, _slots(p, p->ins + m));
}

/* Maps the outputs of ins of p to r, the outputs of q. */
static void
_map_outputs(slp_simplify_struct * o, slp_val first, slong nr, const slp_val * r)
{
    slong k;

    for (k = 0; k < nr; k++)
        o->map[first + k] = r[k];
}

static void
_rebuild(slp_simplify_struct * o, slp_arena_ptr ar)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong ix, k, width = 1;
    slp_val * a, * r;
    slp_simplify_block * top;

    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, FLINT_MAX(p->ins[ix].nr_in, p->ins[ix].nr_out));

    a = _slp_arena_alloc(ar, width * sizeof(slp_val));
    r = _slp_arena_alloc(ar, width * sizeof(slp_val));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slong nr_in = ins->nr_in;
        slp_val c, v0;

        top = o->blk + o->nr_blk - 1;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
                _moved(o, ix);
                c = _val(o, s[0]);
                for (k = 1; k < nr_in; k++)
                    a[k - 1] = _val(o, s[k]);

                top = o->blk + o->nr_blk;
                v0 = q->nr_vals;
                top->h.loop = slp_loop_begin(q, c, (int32_t) s[nr_in], (int32_t) s[nr_in + 1],
                                             nr_in - 1, a);
                o->map[ins->out0] = slp_loop_index(top->h.loop);
                for (k = 1; k < nr_in; k++)
                    o->map[ins->out0 + k] = slp_loop_carried(top->h.loop, k - 1);
                _open(o, v0, 1);
                break;

            case SLP_OP_DO_BEGIN:
                _moved(o, ix);
                for (k = 0; k < nr_in; k++)
                    a[k] = _val(o, s[k]);

                top = o->blk + o->nr_blk;
                v0 = q->nr_vals;
                top->h.dos = slp_do_begin(q, nr_in, a);
                for (k = 0; k < nr_in; k++)
                    o->map[ins->out0 + k] = slp_do_carried(top->h.dos, k);
                _open(o, v0, 1);
                break;

            /* the number of results is set at the ELSE or FI, as the
               record of the IF does not hold it */
            case SLP_OP_IF:
                _moved(o, ix);
                c = _val(o, s[0]);
                top = o->blk + o->nr_blk;
                top->h.cond = slp_if(q, c, 0);
                _open(o, q->nr_vals, 0);
                break;

            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                for (k = 0; k < nr_in; k++)
                    a[k] = _val(o, s[k]);

                /* entries of the block are not visible after it, nor
                   what was learnt in it */
                _pop(&o->ins, top->mark);
                _forget(o, top->learnt);
                o->nr_blk--;
                if (ins->op == SLP_OP_FI)
                    top->h.cond.nr_res = nr_in;

                if (ins->op == SLP_OP_LOOP_END) slp_loop_end(q, top->h.loop, a, r);
                else if (ins->op == SLP_OP_DO_END) slp_do_end(q, top->h.dos, a[0], a + 1, r);
                else slp_fi(q, top->h.cond, a, r);
                _map_outputs(o, ins->out0, ins->nr_out, r);
                break;

            case SLP_OP_ELSE:
                for (k = 0; k < nr_in; k++)
                    a[k] = _val(o, s[k]);

                /* nor are those of the then arm in the else arm */
                _pop(&o->ins, top->mark);
                _forget(o, top->learnt);
                top->h.cond.nr_res = nr_in;

                slp_else(q, top->h.cond, a);
                break;

            /* kept unless it is known to hold, and its fact learnt */
            case SLP_OP_ASSUME:
                c = _val(o, s[0]);
                if (!_is(o, c, 1))
                {
                    _emit(o, SLP_OP_ASSUME, 0, 1, ins, s, &c);
                    _learn(o, c, 1);
                }
                break;

            default:
                if (o->licm.moved == NULL || !o->licm.moved[ix])
                    _instruction(o, ins, s);
        }
    }
}

/* The signature of p, unchanged. */
static void
_signature(slp_simplify_struct * o)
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

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
        slp_arr_len(q, k, _val(o, p->arrs[k].len));
}

/* Counts the divisions of p that may be relaxed by each divisor, in
 * o->nr_div; returns how many there are. */
static slong
_count_divs(slp_simplify_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong ix, n = 0;

    o->nr_div = NULL;
    if (!(o->fp & SLP_FP_RECIP))
        return 0;

    o->nr_div = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    memset(o->nr_div, 0, p->nr_vals * sizeof(uint32_t));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        if (ins->op == SLP_OP_DIV && p->vals[s[0]].type == SLP_MAIN
                && (_flags(o, ins, s) & SLP_INS_RECIP))
        {
            o->nr_div[s[1]]++;
            n++;
        }
    }

    return n;
}

void
_slp_simplify(slp_t q, const slp_t p, uint32_t fp, slp_arena_ptr a)
{
    slp_simplify_struct o;
    slong nr_div, room;

    o.p = p;
    o.q = q;
    o.ctx = p->ctx;
    o.limb = (p->ctx->which_ring == GR_CTX_LIMB);
    o.flt = (_slp_ctx_float(p->ctx) != 0);
    o.word = o.limb || o.flt;
    o.fp = o.flt ? (fp & (SLP_INS_RELAX >> 1)) : 0;
    o.map = _slp_arena_alloc(a, p->nr_vals * sizeof(slp_val));
    memset(o.map, 0xff, p->nr_vals * sizeof(slp_val));

    /* q has at most the instructions and ext slots of p, and an INV for
       each division that may be relaxed, and its values are those of p
       besides constants, and the INVs, and at most two constants per
       instruction (from a fold, an identity, a rewrite or a power of two)
       besides those of p.  With this room, nothing below needs to grow
       q. */
    nr_div = _count_divs(&o, a);
    room = p->nr_vals + 2 * p->nr_ins + nr_div;
    slp_fit_length(q, p->nr_ins + nr_div, room, p->nr_ext);
    _slp_fit_tables(q, p->nr_args, p->nr_arrs, p->nr_cst64 + 2 * p->nr_ins,
                    p->nr_cst + 2 * p->nr_ins);

    /* at most one entry per instruction, and one per constant, of which
       fold and _const_small make at most two per instruction */
    _table_init(&o.ins, p->nr_ins + nr_div, a);
    _table_init(&o.cst, p->nr_cst64 + p->nr_cst + 2 * p->nr_ins, a);

    /* a block takes at least two instructions */
    o.blk = _slp_arena_alloc(a, (p->nr_ins / 2 + 1) * sizeof(slp_simplify_block));
    o.nr_blk = 0;

    o.known = _slp_arena_alloc(a, room * sizeof(slp_val));
    memset(o.known, 0xff, room * sizeof(slp_val));
    o.learnt = _slp_arena_alloc(a, room * sizeof(slp_val));
    o.nr_learnt = 0;

    _slp_licm(&o.licm, p, a);
    _signature(&o);
    _rebuild(&o, a);
}

void
slp_simplify(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    slp_t t;

    _slp_arena_init(&a);
    slp_init(t, p->ctx);

    _slp_simplify(t, p, 0, &a);

    /* q may be p */
    _slp_arena_clear(&a);
    slp_clear(q);
    *q = *t;
}
