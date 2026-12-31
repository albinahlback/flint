/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "nmod.h"
#include "gr.h"
#include "slp.h"

/* Finds the instructions of p to move out of loops, for _slp_simplify,
 * which moves them while it rebuilds p.
 *
 * An instruction other than a control op but CALL, STORE, ASSUME or RETURN is moved
 * out of the blocks (loops and ifs) around it that its operands are defined
 * outside of, as far out as allowed, to just before the outermost of them.
 * It must leave a loop to move: out of an if alone it stays put, and it
 * moves no further out than the outermost loop it leaves.  Then its
 * outputs are defined where it is moved to, which instructions using them
 * see.  Leaving a block is allowed:
 *
 *  - for a loop that runs its body at least once (a do loop, or a loop
 *    with min >= 1 or a constant trip count >= 1), always: the instruction
 *    runs on the same operands in its first run;
 *  - for an if, or a loop that may run its body no times, only if the
 *    instruction can neither fail nor be undefined, on any operands (see
 *    _slp_safe): it may now run where it did not;
 *  - for a LOAD, also only if the block stores nothing to its array, which
 *    no other array overlaps.
 *
 * In the first case, a do loop before it in the body that never ends is
 * not counted, as for slp_dce: the instruction may then fail where p did
 * not end.  This moves what is invariant in p; what becomes invariant only
 * as _slp_simplify simplifies it (an operand from the loop turning out a
 * value from outside of it) moves in the next round.
 *
 * Two walks: a backward one finds the end of each block and, for each
 * load, the next store to its array; a forward one finds the moves (and
 * is skipped if p has no loops).  Each
 * instruction takes constant time, but for a binary search over the depth
 * for each load, so this is linear in the size of p up to that. */

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The begin of an end instruction.  LOOP_END refers to the index of its
 * loop, the others to the instruction. */
static uint32_t
_begin(slp_srcptr p, slp_ins_srcptr ins)
{
    uint32_t b = _slots(p, ins)[ins->nr_in];

    return (ins->op == SLP_OP_LOOP_END) ? p->vals[b].aux : b;
}

/* Whether v of p is a constant held in a word, in every lane, which is then
 * set. */
static int
_word_const(slp_srcptr p, slp_val v, int limb, uint64_t * w)
{
    slp_val_info_srcptr info = p->vals + v;

    if (info->kind == SLP_VAL_INS && p->ins[info->aux].op == SLP_OP_BROADCAST)
        info = p->vals + p->ins[info->aux].in[0];

    if (info->kind != SLP_VAL_CONST)
        return 0;

    if (info->type != SLP_MAIN)
        *w = p->cst64[info->aux];
    else if (limb)
        *w = _slp_word_get(GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem);
    else
        return 0;

    return 1;
}

/* Whether ins of p, with operands s, neither fails nor is undefined on
 * any operands (limb and flt being _slp_ctx_limb and _slp_ctx_float of the
 * ring, or whether they are not 0).  Over other rings gr may fail, so that only
 * MOVE and SEL are counted, but for Z/nZ, where sums, products, comparisons
 * and shifts by constants do not.  Over a float ring nothing
 * fails, and only a negative 2^k count and GET_Z64, FROM_WORD and TO_WORD out
 * of range are undefined.  A CALL counts as one that may. */
int
_slp_safe(slp_srcptr p, slp_ins_srcptr ins, const uint32_t * s, int limb, int flt)
{
    uint8_t type;
    int word;
    uint64_t w;

    /* (it may have no operands) */
    if (ins->op == SLP_OP_CALL)
        return 0;
    type = p->vals[s[0]].type;
    word = (type != SLP_MAIN || limb);

    if (flt && (ins->op == SLP_OP_SET_Z64 || ins->op == SLP_OP_SET_BITS))
        return 1;

    if (type == SLP_MAIN && flt)
    {
        if (ins->op == SLP_OP_GET_Z64 || ins->op == SLP_OP_FROM_WORD || ins->op == SLP_OP_TO_WORD)
            return 0;
        if (ins->op != SLP_OP_MUL_2EXP && ins->op != SLP_OP_DIV_2EXP)
            return 1;
        return _word_const(p, s[1], limb, &w) && (int64_t) w >= 0;
    }

    switch (ins->op)
    {
        case SLP_OP_MOVE:
        case SLP_OP_SEL:
        case SLP_OP_BROADCAST:
        case SLP_OP_INSERT:
        case SLP_OP_EXTRACT:
        case SLP_OP_ANY:
        case SLP_OP_PERM:
        case SLP_OP_BITS:
            return 1;
        case SLP_OP_ROTL:
        case SLP_OP_ROTR:
            return 1;
        /* (of limbs) */
        case SLP_OP_SET_Z64:
        case SLP_OP_GET_Z64:
            return limb;
        case SLP_OP_NOT:
        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
        case SLP_OP_MIN:
        case SLP_OP_MAX:
        case SLP_OP_CLZ:
        case SLP_OP_CTZ:
        case SLP_OP_POPCNT:
        case SLP_OP_LT:
        case SLP_OP_LE:
            return word;
        case SLP_OP_EQ:
        case SLP_OP_NE:
            return word || _slp_ctx_nmod(p->ctx) != 0;
        /* Z64 may overflow */
        case SLP_OP_ADD:
        case SLP_OP_SUB:
        case SLP_OP_NEG:
        case SLP_OP_MUL:
        case SLP_OP_FMA:
        case SLP_OP_SQR:
            return type == SLP_MAIN && (limb || _slp_ctx_nmod(p->ctx) != 0);
        case SLP_OP_MULLO:
        case SLP_OP_MULHI:
        case SLP_OP_MULFULL:
        case SLP_OP_MADD52LO:
        case SLP_OP_MADD52HI:
        case SLP_OP_ADC:
        case SLP_OP_SBB:
            return type == SLP_MAIN && limb;
        /* by a constant count k >= 0, and k < 64 for Z64 */
        case SLP_OP_MUL_2EXP:
        case SLP_OP_DIV_2EXP:
            if (!_word_const(p, s[1], limb, &w) || (int64_t) w < 0)
                return 0;
            /* (over Z/nZ, 2 is a unit if n is odd) */
            if (!word)
                return _slp_ctx_nmod(p->ctx) && (ins->op == SLP_OP_MUL_2EXP || NMOD_CTX(p->ctx).n % 2 != 0);
            return type == SLP_MAIN || (ins->op == SLP_OP_DIV_2EXP && w < 64);
        /* by a constant other than 0, and -1 for Z64 */
        case SLP_OP_DIV:
        case SLP_OP_REM:
        case SLP_OP_DIVREM:
            if (!word || !_word_const(p, s[1], limb, &w) || w == 0)
                return 0;
            return type == SLP_MAIN || w != UINT64_MAX;
        default:
            return 0;
    }
}

/* An open block, at depth d >= 1 on the stack; the entry at depth 0 stands
 * for the program. */
typedef struct
{
    uint32_t begin;         /* its LOOP_BEGIN, DO_BEGIN or IF */
    uint32_t end;           /* its LOOP_END, DO_END or FI */
    uint32_t tail;          /* the last instruction moved before it so far,
                               or SLP_NONE */
    uint32_t guard;         /* the deepest depth <= d of a block that may
                               not run what it contains (an if, or a loop
                               that may run no times), or 0 */
    uint32_t nr_loop;       /* the number of loops at depths 1, ..., d */
}
slp_licm_block;

/* The deepest depth <= d of a block containing the instruction before (or
 * SLP_NONE) and after (or SLP_NONE) some instruction inside the block at
 * depth d, or 0.  The begins grow with the depth, and the ends shrink. */
static slong
_deepest(const slp_licm_block * blk, slong d, uint32_t before, uint32_t after)
{
    slong lo = 0, hi = d, mid;

    /* the block at depth lo contains one; those deeper than hi do not */
    while (lo < hi)
    {
        mid = (lo + hi + 1) / 2;
        if ((before != SLP_NONE && blk[mid].begin < before)
                || (after != SLP_NONE && blk[mid].end > after))
            lo = mid;
        else
            hi = mid - 1;
    }

    return lo;
}

slong
_slp_licm(slp_licm_ptr h, const slp_t p, slp_arena_ptr a)
{
    int limb = (p->ctx->which_ring == GR_CTX_LIMB);
    int flt = (_slp_ctx_float(p->ctx) != 0);
    uint32_t * aux, * last, * level, * loop;
    slp_licm_block * blk;
    slong ix, k, d = 0, nr_moved = 0, nr_loop = 0;

    h->link = NULL;
    h->moved = NULL;

    /* per instruction: for a block, its end; for a load, the next store
       to its array or SLP_NONE */
    aux = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(uint32_t));
    /* per array: its last store so far, or SLP_NONE */
    last = _slp_arena_alloc(a, FLINT_MAX(p->nr_arrs, 1) * sizeof(uint32_t));
    /* per value: the depth of the block it is defined in (arguments and
       constants: 0) */
    level = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1) * sizeof(uint32_t));
    /* a block takes at least two instructions */
    blk = _slp_arena_alloc(a, (p->nr_ins / 2 + 1) * sizeof(slp_licm_block));
    /* the depths of the loops on the stack, outermost first */
    loop = _slp_arena_alloc(a, (p->nr_ins / 2 + 1) * sizeof(uint32_t));

    /* backwards: the ends of blocks, and the next stores of loads */
    memset(last, 0xff, p->nr_arrs * sizeof(uint32_t));
    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        switch (ins->op)
        {
            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
                nr_loop++;
                aux[_begin(p, ins)] = ix;
                break;
            case SLP_OP_FI:
                aux[_begin(p, ins)] = ix;
                break;
            case SLP_OP_LOAD:
            case SLP_OP_LOAD_IF:
                aux[ix] = last[s[ins->nr_in]];
                break;
            case SLP_OP_STORE:
            case SLP_OP_STORE_IF:
                last[s[ins->nr_in]] = ix;
                break;
            default:
                break;
        }
    }

    /* nothing to move out of */
    if (nr_loop == 0)
        return 0;

    h->link = _slp_arena_alloc(a, p->nr_ins * sizeof(uint32_t));
    h->moved = _slp_arena_alloc(a, p->nr_ins);
    memset(h->moved, 0, p->nr_ins);
    memset(last, 0xff, p->nr_arrs * sizeof(uint32_t));
    memset(level, 0, p->nr_vals * sizeof(uint32_t));
    blk[0].begin = SLP_NONE;
    blk[0].end = SLP_NONE;
    blk[0].guard = 0;
    blk[0].nr_loop = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slong to, t;
        slp_val n;
        uint64_t w;
        int always, is_loop;

        h->link[ix] = SLP_NONE;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                is_loop = (ins->op != SLP_OP_IF);
                always = (ins->op == SLP_OP_DO_BEGIN);
                if (ins->op == SLP_OP_LOOP_BEGIN)
                {
                    n = s[0];
                    always = ((int32_t) s[ins->nr_in] >= 1)
                        || (_word_const(p, n, limb, &w) && (int64_t) w >= 1);
                }

                d++;
                blk[d].begin = ix;
                blk[d].end = aux[ix];
                blk[d].tail = SLP_NONE;
                blk[d].guard = always ? blk[d - 1].guard : d;
                blk[d].nr_loop = blk[d - 1].nr_loop + is_loop;
                if (is_loop)
                    loop[blk[d - 1].nr_loop] = d;

                for (k = 0; k < ins->nr_out; k++)
                    level[ins->out0 + k] = d;
                break;

            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                d--;
                for (k = 0; k < ins->nr_out; k++)
                    level[ins->out0 + k] = d;
                break;

            case SLP_OP_STORE:
            case SLP_OP_STORE_IF:
                last[s[ins->nr_in]] = ix;
                break;

            case SLP_OP_ELSE:
            case SLP_OP_ASSUME:
            case SLP_OP_RETURN:
                break;

            default:
                /* the depth its operands allow */
                t = 0;
                for (k = 0; k < ins->nr_in; k++)
                    t = FLINT_MAX(t, level[s[k]]);

                to = d;
                if (t < d)
                {
                    to = t;
                    if (!_slp_safe(p, ins, s, limb, flt))
                        to = FLINT_MAX(to, blk[d].guard);
                    if (_slp_op_index((slp_op_t) ins->op) == 0)
                        to = FLINT_MAX(to, _deepest(blk, d, last[s[ins->nr_in]], aux[ix]));

                    /* just before the outermost loop it leaves, if any */
                    to = (blk[to].nr_loop < blk[d].nr_loop) ? loop[blk[to].nr_loop] - 1 : d;
                }

                if (to < d)
                {
                    slp_licm_block * b = blk + to + 1;

                    if (b->tail == SLP_NONE) h->link[b->begin] = ix;
                    else h->link[b->tail] = ix;
                    b->tail = ix;
                    h->moved[ix] = 1;
                    nr_moved++;
                }

                for (k = 0; k < ins->nr_out; k++)
                    level[ins->out0 + k] = to;
        }
    }

    return nr_moved;
}
