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
 * Values of several lanes are simplified as scalars are: a BROADCAST of a
 * constant is a constant of them, which is looked through where the above
 * asks for constants and made where it makes them (in place: one in a loop
 * leaves it in the next round).  An instruction whose operands are all
 * BROADCASTs is made on the scalars, and its outputs broadcast; and a shift
 * by a BROADCAST is one by the scalar.  What
 * EXTRACT reads is taken from the INSERT or BROADCAST that set the lane,
 * and an INSERT that changes nothing, or is of a lane set again by the
 * next, is left out.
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
 * Over a float ring, only identities that hold for every double (or
 * float), -0 and NaN included, are applied: x + -0 = x, x - +0 = x, x * 1
 * = x, x / 1 = x, x * 2^0 = x, min and max of x and x, and x < x false (but
 * not x + 0 = x, x * 0 = 0, x - x = 0 or x <= x), and x / c is x * (1 / c)
 * for c = +-2^k where 1 / c is a double (or float): both are x / c rounded
 * once.  Loops and ifs are copied as they are, with all their carried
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
 *  - SLP_INS_CONTRACT: a b + c, a b - c and c - a b as an FMA, if the
 *    product a b allows it too: the last two as fma(a, b, -c) and fma(-a,
 *    b, c), where -c and -a are constants or NEGs, which the backends make
 *    part of the FMA;
 *  - SLP_INS_REASSOC: a tree of ADDs and SUBs, or of MULs, each used once,
 *    by the next in the same block (see _find_trees), is made again from
 *    its leaves: its constants as one, and the rest paired two at a time,
 *    those of least height (the longest chain of instructions that makes
 *    them) first, so that the tree is as low as it can be.
 *
 * What a relaxation of several instructions makes has the flags they all
 * have.  A tree is made of ADDs, SUBs and MULs as they are: it is
 * contracted as it is made again. */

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
    int limb;                   /* over the limb ring, its width w, else 0 */
    uint64_t mask;              /* the MAIN words: 2^w - 1 over the limb
                                   ring, else all ones */
    int flt;                    /* over a float ring, its width (32 or
                                   64), else 0 */
    uint64_t fone, fsign;       /* the bits of 1 and of -0 there */
    uint32_t fp;                /* the relaxations, SLP_FP_* */
    uint32_t * nr_div;          /* value of p -> the divisions by it that
                                   may be relaxed (NULL if none) */
    uint32_t * height;          /* value of q -> its height (NULL if no
                                   reassociation) */
    char * interior;            /* instruction of p -> inside a tree, not
                                   its root (NULL if no reassociation) */
    char * root;                /* ... the root of a tree */
    uint32_t * stack;           /* room for walking a tree, */
    slp_val * leaf;             /* for its leaves, */
    uint32_t * leaf_height;
    int8_t * sign;              /* and their signs */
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

/* Lanes *********************************************************************/

/* The instruction of q that makes v if it is an op, else NULL. */
static slp_ins_srcptr
_made_by(const slp_simplify_struct * o, slp_val v, slp_op_t op)
{
    slp_val_info_srcptr info = o->q->vals + v;

    if (info->kind != SLP_VAL_INS || o->q->ins[info->aux].op != op)
        return NULL;
    return o->q->ins + info->aux;
}

/* The scalar v of q, or the constant it is known to be. */
static slp_val
_known(const slp_simplify_struct * o, slp_val v)
{
    return (o->known[v] != SLP_NONE) ? o->known[v] : v;
}

/* The scalar that v (of q) has in every lane: v itself if it has one lane,
 * the operand of a BROADCAST, and otherwise SLP_NONE. */
static slp_val
_scalar(const slp_simplify_struct * o, slp_val v)
{
    slp_ins_srcptr x;

    if (o->q->vals[v].lanes == 1)
        return v;
    x = _made_by(o, v, SLP_OP_BROADCAST);
    return (x != NULL) ? _known(o, x->in[0]) : SLP_NONE;
}

/* v (of q) in lanes lanes: itself if it has as many, and otherwise, for a
 * scalar, a BROADCAST of it, merged with one visible here or made here. */
static slp_val
_broadcast(slp_simplify_struct * o, slp_val v, slong lanes)
{
    slp_ptr q = o->q;
    uint32_t key[2] = { v, (uint32_t) lanes }, h;
    slp_ins_ptr out;
    slp_val r;

    if (q->vals[v].lanes == lanes)
        return v;

    h = _hash(SLP_OP_BROADCAST, 0, 2, key);
    r = _find(&o->ins, h, SLP_OP_BROADCAST, 0, 2, key);
    if (r != SLP_NONE)
        return r;

    FLINT_ASSERT(q->vals[v].lanes == 1);
    FLINT_ASSERT(q->nr_ins < q->alloc_ins && q->nr_vals < q->alloc_vals);

    r = q->nr_vals++;
    q->vals[r].type = q->vals[v].type;
    q->vals[r].kind = SLP_VAL_INS;
    q->vals[r].lanes = lanes;
    q->vals[r].aux = q->nr_ins;
    /* (as high as v, so that a constant is as low in a tree as a scalar
       one) */
    if (o->height != NULL)
        o->height[r] = o->height[v];

    out = q->ins + q->nr_ins++;
    out->op = SLP_OP_BROADCAST;
    out->flags = 0;
    out->nr_in = 1;
    out->nr_out = 1;
    out->out0 = r;
    out->in[0] = v;

    _insert(&o->ins, h, SLP_OP_BROADCAST, 0, 2, key, r);
    return r;
}

/* Constants *****************************************************************/

/* The scalar constant that v (of q) is in every lane, or NULL. */
static slp_val_info_srcptr
_const(const slp_simplify_struct * o, slp_val v)
{
    slp_val_info_srcptr info = o->q->vals + v;

    if (info->lanes != 1)
    {
        v = _scalar(o, v);
        if (v == SLP_NONE)
            return NULL;
        info = o->q->vals + v;
    }
    return (info->kind == SLP_VAL_CONST) ? info : NULL;
}

/* The word of a constant, if it is held in one, which is then set. */
static int
_const_get(const slp_simplify_struct * o, slp_val_info_srcptr info, uint64_t * w)
{
    if (info->type != SLP_MAIN)
        *w = o->q->cst64[info->aux];
    else if (o->word)
        *w = _slp_word_get(GR_ENTRY(o->q->cst, info->aux, o->ctx->sizeof_elem), o->ctx->sizeof_elem);
    else
        return 0;

    return 1;
}

/* Whether v (of q) is a constant held in a word, which is then set. */
static int
_word_const(const slp_simplify_struct * o, slp_val v, uint64_t * w)
{
    slp_val_info_srcptr info = _const(o, v);

    return info != NULL && _const_get(o, info, w);
}

/* A constant of q of a type held in a word. */
static slp_val
_const_word(slp_simplify_struct * o, uint8_t type, uint64_t w0)
{
    slp_ptr q = o->q;
    uint64_t w = (type == SLP_MAIN) ? w0 & o->mask : w0;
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
    q->vals[v].lanes = 1;
    if (type != SLP_MAIN)
    {
        q->vals[v].aux = q->nr_cst64;
        q->cst64[q->nr_cst64++] = w;
    }
    else
    {
        q->vals[v].aux = q->nr_cst;
        _slp_word_set(GR_ENTRY(q->cst, q->nr_cst, o->ctx->sizeof_elem), w, o->ctx->sizeof_elem);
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
        return _const_word(o, type, one ? o->fone : 0);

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
    slp_val_info_srcptr info = _const(o, v);
    uint64_t w;

    if (info == NULL)
        return 0;

    if (_const_get(o, info, &w))
    {
        if (c == -1)
            return w == ((info->type == SLP_CARRY) ? 1 : (info->type == SLP_MAIN) ? o->mask : UINT64_MAX);
        return w == (uint64_t) c;
    }

    if (c == -1)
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
        return _known(o, o->map[v]);

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_simplify: value %u used before its definition\n", (unsigned) v);

    if (info->type != SLP_MAIN)
        o->map[v] = _const_word(o, info->type, p->cst64[info->aux]);
    else if (o->word)
    {
        uint64_t w;

        w = _slp_word_get(GR_ENTRY(p->cst, info->aux, o->ctx->sizeof_elem), o->ctx->sizeof_elem);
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

    if (gr_cmp(&c, GR_ENTRY(o->q->cst, _const(o, a)->aux, sz),
                   GR_ENTRY(o->q->cst, _const(o, b)->aux, sz), o->ctx) == GR_SUCCESS)
        return c > 0;

    return a > b;
}

/* (sets of ops are bit masks; they are of those that act on each lane) */
STATIC_ASSERT(SLP_OP_BROADCAST <= 64);

#define BIT(op) (UINT64_C(1) << (op))

/* The ops whose first two operands commute. */
static const uint64_t _commutes = BIT(SLP_OP_ADD) | BIT(SLP_OP_MUL) | BIT(SLP_OP_MULLO)
    | BIT(SLP_OP_MULHI) | BIT(SLP_OP_MULFULL) | BIT(SLP_OP_FMA) | BIT(SLP_OP_AND)
    | BIT(SLP_OP_OR) | BIT(SLP_OP_XOR) | BIT(SLP_OP_MIN) | BIT(SLP_OP_MAX)
    | BIT(SLP_OP_EQ) | BIT(SLP_OP_NE) | BIT(SLP_OP_ADC) | BIT(SLP_OP_MADD52LO)
    | BIT(SLP_OP_MADD52HI);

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
    return op < 64 && ((_binary_identities >> op) & 1) && ((c & 2) || t[0] == t[1]);
}

/* Folds the instruction ins of p, as op with nr_in operands t of q, all
 * scalar constants; returns 0 if it cannot. */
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
    uint64_t w[2] = { 0, 0 };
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
        if (type[nr_in + k] != SLP_MAIN)
            o->map[ins->out0 + k] = _const_word(o, type[nr_in + k], w[k]);
        else if (o->word)
            /* (as an element, of sz bytes) */
            o->map[ins->out0 + k] = _const_word(o, SLP_MAIN, _slp_word_get(w + k, sz));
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
            return (_is_float(o, b, o->fsign) || (nsz && _is_float(o, b, 0))) ? a : SLP_NONE;
        case SLP_OP_SUB:
            if (fin && a == b)
                return _const_word(o, SLP_MAIN, 0);
            return (_is_float(o, b, 0) || (nsz && _is_float(o, b, o->fsign))) ? a : SLP_NONE;
        case SLP_OP_MUL:
            if (fin && nsz && (_is_float(o, b, 0) || _is_float(o, b, o->fsign)))
                return _const_word(o, SLP_MAIN, 0);
            return _is_float(o, b, o->fone) ? a : SLP_NONE;
        case SLP_OP_DIV:
            if (fin && a == b)
                return _const_word(o, SLP_MAIN, o->fone);
            return _is_float(o, b, o->fone) ? a : SLP_NONE;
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
 * with flags fl, by an identity, or SLP_NONE.  It may be a scalar, to be
 * broadcast, for operands of several lanes. */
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
    uint64_t w;
    slong k, lanes = q->vals[t[0]].lanes;

    if (op != SLP_OP_MUL && op != SLP_OP_MULLO && op != SLP_OP_DIV && op != SLP_OP_REM)
        return op;

    type = q->vals[t[0]].type;

    if (type == SLP_Z64 || (type == SLP_MAIN && o->limb))
    {
        if (!_word_const(o, t[1], &w) || w < 2 || (w & (w - 1)) != 0
                || (type == SLP_Z64 && (op != SLP_OP_MUL || (int64_t) w < 0)))
            return op;

        k = flint_ctz(w);
        if (op == SLP_OP_REM)
        {
            t[1] = _broadcast(o, _const_word(o, SLP_MAIN, w - 1), lanes);
            return SLP_OP_AND;
        }

        t[1] = _const_word(o, SLP_Z64, k);
        return (op == SLP_OP_DIV) ? SLP_OP_DIV_2EXP : SLP_OP_MUL_2EXP;
    }

    if (type == SLP_MAIN && o->ctx->which_ring == GR_CTX_FMPZ
            && op == SLP_OP_MUL && _const(o, t[1]) != NULL)
    {
        const fmpz * x = GR_ENTRY(q->cst, _const(o, t[1])->aux, o->ctx->sizeof_elem);

        k = fmpz_val2(x);
        if (fmpz_sgn(x) > 0 && k > 0 && (slong) fmpz_bits(x) == k + 1)
        {
            t[1] = _const_word(o, SLP_Z64, k);
            return SLP_OP_MUL_2EXP;
        }
    }

    return op;
}

/* The height of an instruction on the nr_in operands t of q. */
static uint32_t
_height(const slp_simplify_struct * o, slong nr_in, const uint32_t * t)
{
    uint32_t h = 0;
    slong k;

    for (k = 0; k < nr_in; k++)
        if (t[k] != SLP_NONE)
            h = FLINT_MAX(h, o->height[t[k]]);
    return h + 1;
}

/* Appends op with flags fl and nr_in operands t of q, for ins of p (whose
 * immediates follow its operands s), and maps its outputs, which get lanes
 * lanes.  If op is not
 * that of ins, it has no immediates, or the same. */
static void
_emit(slp_simplify_struct * o, slp_op_t op, unsigned fl, slong lanes, slong nr_in,
      slp_ins_srcptr ins, const uint32_t * s, const uint32_t * t)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slong nr_imm = slp_op_nr_imm(op), k;
    slp_ins_ptr out;
    uint32_t * u;

    FLINT_ASSERT(op == ins->op || nr_imm == 0 || _slp_op_index(op) >= 0);

    out = q->ins + q->nr_ins;
    out->op = op;
    out->flags = (op >= SLP_OP_MOVE || op == SLP_OP_LOAD || op == SLP_OP_STORE) ? fl : 0;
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

        if (o->height != NULL)
            o->height[r] = _height(o, nr_in, t);
        q->vals[r].type = p->vals[ins->out0 + k].type;
        q->vals[r].kind = SLP_VAL_INS;
        q->vals[r].lanes = lanes;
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

/* Whether v (of q) is a constant over the float ring, which is then set
 * to it (exactly, for a float). */
static int
_double(const slp_simplify_struct * o, slp_val v, double * d)
{
    uint64_t w;
    uint32_t u;
    float f;

    if (o->q->vals[v].type != SLP_MAIN || !_word_const(o, v, &w))
        return 0;
    if (o->flt == 32)
    {
        u = (uint32_t) w;
        memcpy(&f, &u, sizeof(float));
        *d = f;
    }
    else
        memcpy(d, &w, sizeof(double));
    return 1;
}

/* d rounded to the float ring, as a double */
static double
_round(const slp_simplify_struct * o, double d)
{
    return (o->flt == 32) ? (double) (float) d : d;
}

/* The constant d, rounded to the float ring. */
static slp_val
_const_double(slp_simplify_struct * o, double d)
{
    uint64_t w;
    uint32_t u;
    float f;

    if (o->flt == 32)
    {
        f = (float) d;
        memcpy(&u, &f, sizeof(float));
        return _const_word(o, SLP_MAIN, u);
    }
    memcpy(&w, &d, sizeof(double));
    return _const_word(o, SLP_MAIN, w);
}

/* The MUL of q that makes v, if it may be contracted, else NULL. */
static slp_ins_srcptr
_product(const slp_simplify_struct * o, slp_val v)
{
    slp_ins_srcptr m = _made_by(o, v, SLP_OP_MUL);

    return (m != NULL && (m->flags & SLP_INS_CONTRACT)) ? m : NULL;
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

/* The nr_in operands t of q as scalars, if each has the same in all lanes;
 * returns 0, and leaves them, if not. */
static int
_scalars(const slp_simplify_struct * o, slong nr_in, uint32_t * t)
{
    slong k;

    for (k = 0; k < nr_in; k++)
        if (_scalar(o, t[k]) == SLP_NONE)
            return 0;
    for (k = 0; k < nr_in; k++)
        t[k] = _scalar(o, t[k]);
    return 1;
}

/* The MAIN value of op with flags fl on the nr_in operands t of q (with no
 * immediates), of as many lanes as they have, merged with one visible here
 * or made here. */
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
    q->vals[v].lanes = q->vals[t[0]].lanes;
    q->vals[v].aux = q->nr_ins;
    if (o->height != NULL)
        o->height[v] = _height(o, nr_in, t);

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

/* _make for op of one operand v, on the scalar if v has the same in all
 * lanes. */
static slp_val
_make_unary(slp_simplify_struct * o, slp_op_t op, unsigned fl, slp_val v)
{
    uint32_t t = v;

    (void) _scalars(o, 1, &t);
    return _broadcast(o, _make(o, op, fl, 1, &t), o->q->vals[v].lanes);
}

/* -v, for v of q a double: a constant, the operand of a NEG, or a NEG
 * with flags fl. */
static slp_val
_negate(slp_simplify_struct * o, slp_val v, unsigned fl)
{
    slong lanes = o->q->vals[v].lanes;
    slp_val a = _scalar(o, v);
    slp_ins_srcptr x;
    uint64_t w;

    if (_word_const(o, v, &w))
        return _broadcast(o, _const_word(o, SLP_MAIN, w ^ o->fsign), lanes);
    x = _made_by(o, (a != SLP_NONE) ? a : v, SLP_OP_NEG);
    if (x != NULL)
        return _broadcast(o, x->in[0], lanes);
    return _make_unary(o, SLP_OP_NEG, fl, v);
}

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
            /* (1 / d rounded to a double, and then to a float, is
               rounded once, as a double has 2 * 24 + 2 bits) */
            r = _round(o, 1.0 / d);
            if ((*fl & SLP_INS_RECIP) || (fabs(frexp(d, &e)) == 0.5 && isfinite(r)))
            {
                t[1] = _broadcast(o, _const_double(o, r), q->vals[t[0]].lanes);
                return SLP_OP_MUL;
            }
        }
        else if ((*fl & SLP_INS_RECIP) && o->nr_div != NULL
                && (o->nr_div[s[1]] > 1 || t[1] < _loop_vals(o)))
        {
            t[1] = _make_unary(o, SLP_OP_INV, *fl, t[1]);
            return SLP_OP_MUL;
        }
        return op;
    }

    /* a b + c, a b - c = fma(a, b, -c) and c - a b = fma(-a, b, c) (or
       fma(a, -b, c) for a constant b, second in the product) */
    if ((op == SLP_OP_ADD || op == SLP_OP_SUB) && (*fl & SLP_INS_CONTRACT))
    {
        for (k = 0; k < 2; k++)
        {
            slp_ins_srcptr m = _product(o, t[k]);
            uint32_t a, b, c = t[1 - k];
            unsigned mfl;

            if (m == NULL)
                continue;
            a = m->in[0];
            b = m->in[1];
            mfl = m->flags;
            *fl &= mfl;

            if (op == SLP_OP_SUB && k == 0)
                c = _negate(o, c, *fl);
            else if (op == SLP_OP_SUB && _const(o, b) != NULL)
                b = _negate(o, b, *fl);
            else if (op == SLP_OP_SUB)
                a = _negate(o, a, *fl);

            t[0] = a;
            t[1] = b;
            t[2] = c;
            *nr_in = 3;
            return SLP_OP_FMA;
        }
    }

    return op;
}

/* Instructions, again *******************************************************/

/* Puts the operands t of op, of which those in the mask *c are constants,
 * in canonical form (see above). */
static void
_canonical(const slp_simplify_struct * o, slp_op_t op, uint32_t * t, unsigned * c)
{
    unsigned c01 = *c & 3;

    if (op >= 64 || !((_commutes >> op) & 1))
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
        if (t[k] != SLP_NONE && _const(o, t[k]) != NULL)
            c |= 1u << k;
    return c;
}

/* Maps the outputs of ins of p to op with flags fl on the nr_in operands t
 * of q: merged with an earlier instruction with the same nr >= nr_in words
 * t (after the operands, an immediate), or made with lanes lanes. */
static void
_merge(slp_simplify_struct * o, slp_op_t op, unsigned fl, slong lanes, slong nr_in,
       slp_ins_srcptr ins, const uint32_t * s, const uint32_t * t, slong nr)
{
    /* the key is op and flags, so that an exact instruction and one that
       may be relaxed are not merged */
    uint16_t key = (uint16_t) (op | (fl << 8));
    uint32_t h = _hash(key, 0, nr, t);
    slp_val v = _find(&o->ins, h, key, 0, nr, t);
    slong k;

    if (v != SLP_NONE)
    {
        for (k = 0; k < ins->nr_out; k++)
            o->map[ins->out0 + k] = v + k;
        return;
    }

    _emit(o, op, fl, lanes, nr_in, ins, s, t);
    _insert(&o->ins, h, key, 0, nr, t, o->map[ins->out0]);
}

/* As _instruction below, for ins an INSERT or EXTRACT of a lane; t has room
 * for one more. */
static void
_instruction_lane(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s,
                  unsigned fl, uint32_t * t)
{
    uint32_t lane = s[ins->nr_in];
    slp_ins_srcptr x;
    slp_val v;

    if (ins->op == SLP_OP_EXTRACT)
    {
        /* past PERMs, and the INSERTs of other lanes */
        for ( ; ; t[0] = x->in[0])
        {
            if ((x = _made_by(o, t[0], SLP_OP_PERM)) != NULL)
                lane = o->q->perm[x->in[1] + lane];
            else if ((x = _made_by(o, t[0], SLP_OP_INSERT)) == NULL || x->in[2] == lane)
                break;
        }

        v = (x != NULL) ? x->in[1] : _scalar(o, t[0]);
        if (v != SLP_NONE)
        {
            o->map[ins->out0] = v;
            return;
        }
    }
    else
    {
        x = _made_by(o, t[0], SLP_OP_INSERT);
        if (x != NULL && x->in[2] == lane)
            t[0] = x->in[0];

        /* the lane as it is */
        x = _made_by(o, t[1], SLP_OP_EXTRACT);
        if (_scalar(o, t[0]) == t[1] || (x != NULL && x->in[0] == t[0] && x->in[1] == lane))
        {
            o->map[ins->out0] = t[0];
            return;
        }
    }

    t[ins->nr_in] = lane;
    _merge(o, (slp_op_t) ins->op, fl, o->p->vals[ins->out0].lanes, ins->nr_in, ins, t, t, ins->nr_in + 1);
}

/* As _instruction below, for ins a PERM; t has room for two more. */
static void
_instruction_perm(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s,
                  unsigned fl, uint32_t * t)
{
    int nr = o->p->vals[ins->out0].lanes, k, l;
    uint8_t ix[64], iy[64];
    slp_ins_srcptr x;

    memcpy(ix, o->p->perm + s[1], nr);
    /* two as one, unless a target may have both but not that */
    while ((x = _made_by(o, t[0], SLP_OP_PERM)) != NULL)
    {
        const uint8_t * y = o->q->perm + x->in[1];

        for (l = 0; l < nr; l++)
            iy[l] = y[ix[l]];
        if (_slp_perm_kind(&k, iy, nr) == SLP_PERM_ANY && _slp_perm_kind(&k, ix, nr) != SLP_PERM_ANY
                && _slp_perm_kind(&k, y, o->q->vals[t[0]].lanes) != SLP_PERM_ANY)
            break;
        memcpy(ix, iy, nr);
        t[0] = x->in[0];
    }

    if (_scalar(o, t[0]) != SLP_NONE)
        o->map[ins->out0] = _broadcast(o, _scalar(o, t[0]), nr);
    else if (o->q->vals[t[0]].lanes == nr && _slp_perm_kind(&k, ix, nr) == SLP_PERM_SAME)
        o->map[ins->out0] = t[0];
    else
    {
        t[1] = _slp_perm_add(o->q, ix, nr);
        t[2] = nr;
        _merge(o, SLP_OP_PERM, fl, nr, 1, ins, t, t, 3);
    }
}

/* As _instruction below, for ins an ANY; t has room for one more. */
static void
_instruction_any(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s,
                 unsigned fl, uint32_t * t)
{
    slp_val v = _scalar(o, t[0]);

    if (v != SLP_NONE)
        o->map[ins->out0] = v;
    else
        _merge(o, SLP_OP_ANY, fl, 1, 1, ins, s, t, 1);
}

/* As _instruction below, for ins a LOAD_IF or STORE_IF. */
static void
_instruction_if(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s, uint32_t * t)
{
    slp_op_t op = (slp_op_t) ins->op;
    int load = (op == SLP_OP_LOAD_IF), k = ins->nr_in - 1;
    slong lanes = load ? o->p->vals[ins->out0].lanes : 1;
    slp_val c = _scalar(o, t[k]), v;

    /* (the same condition for all lanes is always made a scalar) */
    if (c != SLP_NONE)
        t[k] = c;

    if (c != SLP_NONE && _is(o, c, 1))
        _emit(o, load ? SLP_OP_LOAD : SLP_OP_STORE, 0, lanes, k, ins, s, t);
    else if (c != SLP_NONE && _is(o, c, 0) && !load)
        return;
    else if (c != SLP_NONE && _is(o, c, 0)
            && (v = _const_small(o, o->p->vals[ins->out0].type, 0)) != SLP_NONE)
        o->map[ins->out0] = _broadcast(o, v, lanes);
    else
        _emit(o, op, 0, lanes, k + 1, ins, s, t);
}

/* As _instruction below, for ins a BITS; t has room for one more. */
static void
_instruction_bits(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s,
                  unsigned fl, uint32_t * t)
{
    slong lanes = o->p->vals[ins->out0].lanes;
    uint64_t all = (lanes == 64) ? UINT64_MAX : (UINT64_C(1) << lanes) - 1, w;

    if (_word_const(o, t[0], &w) && ((w & all) == 0 || (w & all) == all))
    {
        o->map[ins->out0] = _broadcast(o, _const_word(o, SLP_CARRY, (w & all) != 0), lanes);
        return;
    }

    t[1] = lanes;
    _merge(o, SLP_OP_BITS, fl, lanes, 1, ins, s, t, 2);
}

/* As _instruction below, for ins with outputs, other than those that move
 * values between lanes, a LOAD or a RETURN, on operands t of q in canonical
 * form, of which those in the mask c are constants.  Its outputs are made
 * with lanes lanes, as the operands have, or are scalars. */
static void
_ordinary(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s,
          unsigned fl, slong lanes, uint32_t * t, unsigned c)
{
    slp_srcptr p = o->p;
    slp_op_t op = (slp_op_t) ins->op, op2;
    slong nr_in = ins->nr_in;
    slp_val v;

    if (lanes == 1 && c == (1u << nr_in) - 1 && _fold(o, ins, op, nr_in, t))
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

    _merge(o, op, fl, lanes, nr_in, ins, s, t, nr_in);
}

static void
_instruction(slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    slp_op_t op = (slp_op_t) ins->op;
    slong nr_in = ins->nr_in, lanes, k;
    unsigned fl;
    uint32_t t[UINT8_MAX];
    unsigned c;         /* bit k: t[k] is a constant */

    for (k = 0; k < nr_in; k++)
        t[k] = _val(o, s[k]);

    /* (of any number of operands) */
    if (op == SLP_OP_RETURN || op == SLP_OP_CALL)
    {
        _emit(o, op, 0, 1, nr_in, ins, s, t);
        return;
    }

    FLINT_ASSERT(nr_in <= 4);
    fl = _flags(o, ins, s);
    lanes = (ins->nr_out != 0) ? o->p->vals[ins->out0].lanes : 1;

    if (op == SLP_OP_LOAD || op == SLP_OP_STORE)
    {
        _emit(o, op, fl, lanes, nr_in, ins, s, t);
        return;
    }

    if (op == SLP_OP_LOAD_IF || op == SLP_OP_STORE_IF)
    {
        _instruction_if(o, ins, s, t);
        return;
    }

    if (op == SLP_OP_BITS)
    {
        _instruction_bits(o, ins, s, fl, t);
        return;
    }

    if (op == SLP_OP_BROADCAST)
    {
        o->map[ins->out0] = _broadcast(o, t[0], lanes);
        return;
    }

    if (op == SLP_OP_INSERT || op == SLP_OP_EXTRACT)
    {
        _instruction_lane(o, ins, s, fl, t);
        return;
    }

    if (op == SLP_OP_ANY)
    {
        _instruction_any(o, ins, s, fl, t);
        return;
    }

    if (op == SLP_OP_PERM)
    {
        _instruction_perm(o, ins, s, fl, t);
        return;
    }

    /* (a count that is the same in all lanes is always made a scalar) */
    if (lanes > 1 && !_scalars(o, nr_in, t) && (slp_op_info[op].flags & SLP_OP_SHIFT)
            && _scalar(o, t[1]) != SLP_NONE)
        t[1] = _scalar(o, t[1]);
    c = _consts(o, nr_in, t);
    _canonical(o, op, t, &c);
    _ordinary(o, ins, s, fl, o->q->vals[t[0]].lanes, t, c);

    if (lanes > 1)
        for (k = 0; k < ins->nr_out; k++)
            o->map[ins->out0 + k] = _broadcast(o, o->map[ins->out0 + k], lanes);
}

/* Reassociation *************************************************************/

/* The class of trees that ins of p (with operands s) may be a node of: 1
 * for ADD and SUB, 2 for MUL, on doubles that may be reassociated; else
 * 0. */
static int
_tree_class(const slp_simplify_struct * o, slp_ins_srcptr ins, const uint32_t * s)
{
    if ((ins->op != SLP_OP_ADD && ins->op != SLP_OP_SUB && ins->op != SLP_OP_MUL)
            || o->p->vals[ins->out0].type != SLP_MAIN
            || !(_flags(o, ins, s) & SLP_INS_REASSOC))
        return 0;
    return (ins->op == SLP_OP_MUL) ? 2 : 1;
}

/* Finds the trees of p.  An instruction is inside a tree if it is of a
 * class (see _tree_class), its output is used once, by an instruction of
 * the same class in the same block (or arm), and neither is moved out of a
 * loop.  A tree is rooted at an instruction with an operand inside a tree
 * that is not inside one itself. */
static void
_find_trees(slp_simplify_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong n = p->nr_ins, ix, k, depth = 0;
    uint32_t * uses, * blk, * open;
    char * cls;

    o->interior = o->root = NULL;
    if (!(o->fp & SLP_FP_REASSOC))
        return;

    uses = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    memset(uses, 0, p->nr_vals * sizeof(uint32_t));
    blk = _slp_arena_alloc(a, n * sizeof(uint32_t));
    open = _slp_arena_alloc(a, (n + 1) * sizeof(uint32_t));
    cls = _slp_arena_alloc(a, n);
    o->interior = _slp_arena_alloc(a, n);
    o->root = _slp_arena_alloc(a, n);
    memset(o->interior, 0, n);
    memset(o->root, 0, n);

    /* the block of an instruction is the instruction that opens it, or its
       arm, ELSE; n outside of any */
    open[0] = n;
    for (ix = 0; ix < n; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE)
                uses[s[k]]++;

        if (op == SLP_OP_LOOP_END || op == SLP_OP_DO_END || op == SLP_OP_FI)
            depth--;
        blk[ix] = open[depth];
        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
            open[++depth] = ix;
        else if (op == SLP_OP_ELSE)
            open[depth] = ix;

        cls[ix] = (op >= SLP_OP_MOVE && ins->nr_out == 1) ? _tree_class(o, ins, s) : 0;
    }

    for (ix = 0; ix < n; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);

        if (cls[ix] == 0 || (o->licm.moved != NULL && o->licm.moved[ix]))
            continue;

        for (k = 0; k < 2; k++)
        {
            slp_val_info_srcptr v = p->vals + s[k];

            if (v->kind == SLP_VAL_INS && cls[v->aux] == cls[ix] && uses[s[k]] == 1
                    && blk[v->aux] == blk[ix]
                    && (o->licm.moved == NULL || !o->licm.moved[v->aux]))
            {
                o->interior[v->aux] = 1;
                o->root[ix] = 1;
            }
        }
    }

    for (ix = 0; ix < n; ix++)
        o->root[ix] &= !o->interior[ix];

    o->stack = _slp_arena_alloc(a, (n + 1) * sizeof(uint32_t));
    o->leaf = _slp_arena_alloc(a, (n + 2) * sizeof(slp_val));
    o->leaf_height = _slp_arena_alloc(a, (n + 2) * sizeof(uint32_t));
    o->sign = _slp_arena_alloc(a, (n + 2) * sizeof(int8_t));
}

/* The value of op (ADD, SUB or MUL) with flags fl on a and b of q,
 * doubles, not both constants: simplified, contracted and merged as an
 * instruction would be. */
static slp_val
_node(slp_simplify_struct * o, slp_op_t op, unsigned fl, slp_val a, slp_val b)
{
    uint32_t t[4] = { a, b, SLP_NONE, SLP_NONE };
    slong nr_in = 2, lanes = o->q->vals[a].lanes;
    unsigned c;
    slp_op_t op2;
    slp_val v;

    if (lanes > 1 && _scalars(o, 2, t))
        return _broadcast(o, _node(o, op, fl, t[0], t[1]), lanes);

    c = _consts(o, 2, t);
    _canonical(o, op, t, &c);
    if (_may_simplify(op, t, c) && (v = _identity(o, op, SLP_MAIN, t, fl)) != SLP_NONE)
        return _broadcast(o, v, lanes);

    op2 = _rewrite(o, op, NULL, &nr_in, t, &fl);
    if (op2 != op)
    {
        c = _consts(o, nr_in, t);
        _canonical(o, op2, t, &c);
    }
    return _make(o, op2, fl, nr_in, t);
}

/* Swaps heap entries i and j of the leaves. */
static void
_heap_swap(slp_simplify_struct * o, slong i, slong j)
{
    FLINT_SWAP(slp_val, o->leaf[i], o->leaf[j]);
    FLINT_SWAP(uint32_t, o->leaf_height[i], o->leaf_height[j]);
    FLINT_SWAP(int8_t, o->sign[i], o->sign[j]);
}

/* Whether leaf i comes before leaf j: by height, then a constant last (so
 * that x + c - x is c, wherever c was made), then by value. */
static int
_heap_less(const slp_simplify_struct * o, slong i, slong j)
{
    int ci, cj;

    if (o->leaf_height[i] != o->leaf_height[j])
        return o->leaf_height[i] < o->leaf_height[j];

    ci = (_const(o, o->leaf[i]) != NULL);
    cj = (_const(o, o->leaf[j]) != NULL);
    return (ci != cj) ? cj : o->leaf[i] < o->leaf[j];
}

static void
_heap_down(slp_simplify_struct * o, slong i, slong n)
{
    while (2 * i + 1 < n)
    {
        slong j = 2 * i + 1;

        if (j + 1 < n && _heap_less(o, j + 1, j))
            j++;
        if (!_heap_less(o, j, i))
            break;
        _heap_swap(o, i, j);
        i = j;
    }
}

static void
_heap_up(slp_simplify_struct * o, slong i)
{
    while (i > 0 && _heap_less(o, i, (i - 1) / 2))
    {
        _heap_swap(o, i, (i - 1) / 2);
        i = (i - 1) / 2;
    }
}

/* Takes the first leaf out of the heap of n, into *v, *h and *sg. */
static void
_heap_pop(slp_simplify_struct * o, slong n, slp_val * v, uint32_t * h, int8_t * sg)
{
    *v = o->leaf[0];
    *h = o->leaf_height[0];
    *sg = o->sign[0];
    _heap_swap(o, 0, n - 1);
    _heap_down(o, 0, n - 1);
}

/* Makes the tree rooted at ix of p again, and maps its output. */
static void
_tree(slp_simplify_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    int mul = (p->ins[ix].op == SLP_OP_MUL);
    unsigned fl = ~0u;
    slong top = 0, nl = 0, nk = 0, k;
    double cst = mul ? 1.0 : 0.0, d;
    slp_val v, w;
    uint32_t hv, hw;
    int8_t sv, sw;

    /* the leaves, and their signs (in stack, the sign is the low bit) */
    o->stack[top++] = 2 * (uint32_t) ix;
    while (top > 0)
    {
        uint32_t e = o->stack[--top];
        slp_ins_srcptr ins = p->ins + (e >> 1);
        const uint32_t * s = _slots(p, ins);

        fl &= _flags(o, ins, s);
        for (k = 1; k >= 0; k--)
        {
            slp_val_info_srcptr info = p->vals + s[k];
            uint32_t neg = (e & 1) ^ (ins->op == SLP_OP_SUB && k == 1);

            if (info->kind == SLP_VAL_INS && o->interior[info->aux])
                o->stack[top++] = 2 * info->aux + neg;
            else if (_double(o, (v = _val(o, s[k])), &d))
            {
                cst = _round(o, mul ? cst * d : neg ? cst - d : cst + d);
                nk++;
            }
            else
            {
                o->leaf[nl] = v;
                o->sign[nl] = neg ? -1 : 1;
                nl++;
            }
        }
    }

    if (nk != 0)
    {
        o->leaf[nl] = _broadcast(o, _const_double(o, cst), p->vals[p->ins[ix].out0].lanes);
        o->sign[nl] = 1;
        nl++;
    }

    for (k = 0; k < nl; k++)
        o->leaf_height[k] = o->height[o->leaf[k]];
    for (k = nl / 2 - 1; k >= 0; k--)
        _heap_down(o, k, nl);

    /* pairs the two lowest; + and + make +, - and - make -, and + and -
       make + */
    while (nl > 1)
    {
        _heap_pop(o, nl--, &v, &hv, &sv);
        _heap_pop(o, nl--, &w, &hw, &sw);
        if (mul) v = _node(o, SLP_OP_MUL, fl, v, w);
        else if (sv == sw) v = _node(o, SLP_OP_ADD, fl, v, w);
        else if (sv > 0) v = _node(o, SLP_OP_SUB, fl, v, w);
        else v = _node(o, SLP_OP_SUB, fl, w, v);
        o->leaf[nl] = v;
        o->leaf_height[nl] = o->height[v];
        o->sign[nl] = (sv < 0 && sw < 0) ? -1 : 1;
        _heap_up(o, nl++);
    }

    /* (a tree has a leaf of sign +, its first, so this is not reached) */
    v = o->leaf[0];
    if (o->sign[0] < 0)
        v = _negate(o, v, fl);
    o->map[p->ins[ix].out0] = v;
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
    {
        _instruction(o, p->ins + m, _slots(p, p->ins + m));
        /* (which spoke of the loop it leaves) */
        if (p->ins[m].op == SLP_OP_LOAD)
            o->q->ins[o->q->nr_ins - 1].flags = 0;
    }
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
                q->ins[q->nr_ins - 1].flags = ins->flags;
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
                q->ins[top->h.cond.begin].flags = ins->flags;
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
                    _emit(o, SLP_OP_ASSUME, 0, 1, 1, ins, s, &c);
                    _learn(o, c, 1);
                }
                break;

            default:
                if (o->licm.moved != NULL && o->licm.moved[ix])
                    break;
                if (o->interior != NULL && o->interior[ix])
                    break;
                if (o->root != NULL && o->root[ix])
                    _tree(o, ix);
                else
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
    _slp_copy_words(q, p);
    _slp_copy_perms(q, p);

    /* arrays are declared in the order of p, so they keep their indices */
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, k, _val(o, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, k, _val(o, p->arrs[k].times));
    }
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
    slong extra, room, k;

    /* (the functions, each by itself) */
    if (p->func == SLP_NONE && p->funcs != NULL)
        for (k = 0; k < p->funcs->nr; k++)
            _slp_simplify(slp_func_body(q, slp_func_new(q)), p->funcs->body[k], fp, a);

    o.p = p;
    o.q = q;
    o.ctx = p->ctx;
    o.limb = _slp_ctx_limb(p->ctx);
    o.mask = (o.limb != 0 && o.limb < 64) ? (UWORD(1) << o.limb) - 1 : UWORD_MAX;
    o.flt = _slp_ctx_float(p->ctx);
    o.fone = (o.flt == 32) ? UINT32_C(0x3f800000) : UINT64_C(0x3ff0000000000000);
    o.fsign = (o.flt == 32) ? UINT32_C(0x80000000) : UINT64_C(0x8000000000000000);
    o.word = o.limb || o.flt;
    o.fp = o.flt ? (fp & (SLP_INS_RELAX >> 1)) : 0;
    o.map = _slp_arena_alloc(a, p->nr_vals * sizeof(slp_val));
    memset(o.map, 0xff, p->nr_vals * sizeof(slp_val));

    /* q has at most the instructions and ext slots of p, and with
       relaxations as many more and one (an INV for a division, a NEG for
       a contraction, and for trees, which make no more instructions than
       they had, a NEG for each and one more), and its values are those of
       p besides constants, the instructions added, and at most two
       constants per instruction (from a fold, an identity, a rewrite or a
       power of two) besides those of p, and with relaxations one for
       each tree.  With values of several lanes, an instruction makes at
       most three BROADCASTs: of its two outputs, or of constants and
       scalars that it takes or gives (for a tree, one for each node and
       each NEG, and one).  With this room, nothing below needs to grow q. */
    (void) _count_divs(&o, a);
    extra = (o.fp & (SLP_FP_RECIP | SLP_FP_CONTRACT | SLP_FP_REASSOC)) ? p->nr_ins + 1 : 0;
    for (k = 0; k < p->nr_vals && p->vals[k].lanes == 1; k++)
        ;
    if (k < p->nr_vals)
        extra += 3 * p->nr_ins;
    room = p->nr_vals + 2 * p->nr_ins + 2 * extra;
    slp_fit_length(q, p->nr_ins + extra, room, p->nr_ext);
    _slp_fit_tables(q, p->nr_args, p->nr_arrs, p->nr_cst64 + 2 * p->nr_ins,
                    p->nr_cst + 2 * p->nr_ins + extra);

    /* at most one entry per instruction, and one per constant, of which
       fold and _const_small make at most two per instruction */
    _table_init(&o.ins, p->nr_ins + extra, a);
    _table_init(&o.cst, p->nr_cst64 + p->nr_cst + 2 * p->nr_ins + extra, a);
    o.height = NULL;
    if (o.fp & SLP_FP_REASSOC)
    {
        o.height = _slp_arena_alloc(a, room * sizeof(uint32_t));
        memset(o.height, 0, room * sizeof(uint32_t));
    }

    /* a block takes at least two instructions */
    o.blk = _slp_arena_alloc(a, (p->nr_ins / 2 + 1) * sizeof(slp_simplify_block));
    o.nr_blk = 0;

    o.known = _slp_arena_alloc(a, room * sizeof(slp_val));
    memset(o.known, 0xff, room * sizeof(slp_val));
    o.learnt = _slp_arena_alloc(a, room * sizeof(slp_val));
    o.nr_learnt = 0;

    _slp_licm(&o.licm, p, a);
    _find_trees(&o, a);
    _signature(&o);
    _rebuild(&o, a);
}

void
slp_simplify(slp_t q, const slp_t p)
{
    slp_arena_struct a;
    slp_t t;

    if (p->func != SLP_NONE || q->func != SLP_NONE)
        flint_throw(FLINT_ERROR, "slp_simplify: the body of a function\n");

    _slp_arena_init(&a);
    slp_init(t, p->ctx);

    _slp_simplify(t, p, 0, &a);

    /* q may be p */
    _slp_arena_clear(&a);
    slp_clear(q);
    *q = *t;
}
