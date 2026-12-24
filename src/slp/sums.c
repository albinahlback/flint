/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "gr.h"
#include "slp.h"

/* Sums: a value s carried by a loop which each iteration only updates as
 * s = s op x, once or more, by an op that may be regrouped: the terms x may
 * then be added up in any order, and in several sums at once.  The ops are
 *
 *  - ADD, together with SUB of a term and FMA with s as what is added to; MUL;
 *    MIN; MAX; AND; OR; and XOR, of limbs, and the first two over Z/nZ;
 *  - ADD (SUB, FMA) and MUL of floats if each of them has SLP_INS_REASSOC, and
 *    MIN and MAX of floats in any case: which operands these leave, and in what
 *    order, makes no difference, with NaN and -0 < +0 as they have them;
 *  - AND, OR and XOR of CARRYs.
 *
 * The next value may be made in the arms of ifs, each of which updates s or
 * leaves it, and by counted loops, that carry it as such a sum too. */

typedef struct
{
    slp_srcptr p;
    uint32_t * of;      /* value of p -> k + 1 if it is one of sum k, or 0 */
    uint8_t * op;       /* the op of each sum, or 0 before the first */
    slp_val * cur;      /* the latest value of each sum */
    slong nr;
}
slp_sums_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* The op that ins regroups as, with *k set to the operand that is the sum, if
 * just one is, or 0. */
static slp_op_t
_op(const slp_sums_struct * o, slp_ins_srcptr ins, const uint32_t * s, int * k)
{
    int type = o->p->vals[ins->out0].type;

    /* (CARRYs, of an op that is none on floats, have no flags) */
    if (type == SLP_MAIN && _slp_ctx_float(o->p->ctx) && ins->op != SLP_OP_MIN && ins->op != SLP_OP_MAX
            && !(ins->flags & SLP_INS_REASSOC))
        return 0;

    *k = (ins->nr_in == 2 && o->of[s[0]] == 0);
    if (ins->nr_in == 2 && o->of[s[0]] != 0 && o->of[s[1]] != 0)
        return 0;

    switch (ins->op)
    {
        case SLP_OP_FMA:
            *k = 2;
            return (o->of[s[0]] == 0 && o->of[s[1]] == 0) ? SLP_OP_ADD : 0;
        case SLP_OP_SUB:
            return (*k == 0 && type == SLP_MAIN) ? SLP_OP_ADD : 0;
        case SLP_OP_ADD:
        case SLP_OP_MUL:
        case SLP_OP_MIN:
        case SLP_OP_MAX:
            return (type == SLP_MAIN) ? (slp_op_t) ins->op : 0;
        case SLP_OP_AND:
        case SLP_OP_OR:
        case SLP_OP_XOR:
            return (type != SLP_Z64) ? (slp_op_t) ins->op : 0;
        default:
            return 0;
    }
}

/* Makes v the latest value of sum k. */
static void
_next(slp_sums_struct * o, slong k, slp_val v)
{
    o->of[v] = k + 1;
    o->cur[k] = v;
}

/* The results of the if that ends at ins, with the sums as they were before it
 * and, if it has an ELSE els, after the then arm. */
static int
_join(slp_sums_struct * o, slp_ins_srcptr ins, slp_ins_srcptr els, const slp_val * was, const slp_val * then)
{
    const uint32_t * s = _slots(o->p, ins), * t = (els != NULL) ? _slots(o->p, els) : s;
    slong j, k;

    for (j = 0; j < ins->nr_in; j++)
    {
        k = (slong) o->of[s[j]] - 1;
        if (o->of[t[j]] != o->of[s[j]])
            return 0;
        if (k < 0)
            continue;
        /* (the latest of both arms, which it is not once passed on) */
        if (s[j] != o->cur[k] || t[j] != then[k])
            return 0;
        _next(o, k, ins->out0 + j);
    }

    /* the others are as they were */
    for (k = 0; k < o->nr; k++)
        if (o->cur[k] < ins->out0 || o->cur[k] >= ins->out0 + ins->nr_out || ins->nr_out == 0)
            if (o->cur[k] != was[k] || then[k] != was[k])
                return 0;
    return 1;
}

int
_slp_sums(uint8_t * op, const slp_t p, slong begin, slong end, slp_arena_ptr a)
{
    slp_sums_struct o;
    slp_ins_srcptr loop = p->ins + begin;
    slong nr = loop->nr_in - 1, ix, k, depth = 0;
    slp_val ** was;             /* of the ifs around: cur before, and after */
    slong * els;                /* the then arm; and their ELSE, or -1 */

    if (nr == 0)
        return 1;
    if (!_slp_ctx_limb(p->ctx) && !_slp_ctx_nmod(p->ctx) && !_slp_ctx_float(p->ctx))
        return 0;
    for (k = 0; k < nr; k++)
        if (p->vals[loop->out0 + 1 + k].type == SLP_Z64)
            return 0;

    o.p = p;
    o.nr = nr;
    o.op = op;
    memset(op, 0, nr);
    o.of = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    memset(o.of, 0, p->nr_vals * sizeof(uint32_t));
    o.cur = _slp_arena_alloc(a, nr * sizeof(slp_val));
    was = _slp_arena_alloc(a, (end - begin) * sizeof(slp_val *));
    els = _slp_arena_alloc(a, (end - begin) * sizeof(slong));
    for (k = 0; k < nr; k++)
        _next(&o, k, loop->out0 + 1 + k);

    for (ix = begin + 1; ix <= end; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slong j;
        int i;

        if (ins->op == SLP_OP_SEAM)
            return 0;

        if (ins->op == SLP_OP_LOOP_END)
        {
            slp_val c = p->ins[p->vals[s[ins->nr_in]].aux].out0 + 1;

            for (j = 0; j < ins->nr_in; j++)
            {
                if (o.of[s[j]] != o.of[c + j] || (o.of[s[j]] != 0 && o.cur[o.of[s[j]] - 1] != s[j]))
                    return 0;
                if (o.of[s[j]] != 0 && ix != end)
                    _next(&o, o.of[s[j]] - 1, ins->out0 + j);
            }
            continue;
        }

        if (ins->op == SLP_OP_FI)
        {
            slp_val * w = was[--depth];

            if (els[depth] < 0)
            {
                memcpy(w + nr, o.cur, nr * sizeof(slp_val));
                memcpy(o.cur, w, nr * sizeof(slp_val));
            }
            if (!_join(&o, ins, (els[depth] < 0) ? NULL : p->ins + els[depth], w, w + nr))
                return 0;
            continue;
        }

        if (ins->op == SLP_OP_ELSE)
        {
            /* (its operands are those of the then arm, seen at the FI) */
            els[depth - 1] = ix;
            memcpy(was[depth - 1] + nr, o.cur, nr * sizeof(slp_val));
            memcpy(o.cur, was[depth - 1], nr * sizeof(slp_val));
            continue;
        }

        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            if (o.of[s[0]] != 0)
                return 0;
            for (j = 1; j < ins->nr_in; j++)
                if (o.of[s[j]] != 0)
                {
                    if (o.cur[o.of[s[j]] - 1] != s[j])
                        return 0;
                    _next(&o, o.of[s[j]] - 1, ins->out0 + j);
                }
            continue;
        }

        for (j = 0; j < ins->nr_in; j++)
            if (s[j] != SLP_NONE && o.of[s[j]] != 0)
                break;
        if (j < ins->nr_in)
        {
            slp_op_t r = (ins->nr_out == 1) ? _op(&o, ins, s, &i) : 0;

            if (r == 0)
                return 0;
            k = (slong) o.of[s[i]] - 1;
            if (k < 0 || o.cur[k] != s[i] || (op[k] != 0 && op[k] != r))
                return 0;
            op[k] = (uint8_t) r;
            _next(&o, k, ins->out0);
        }

        if (ins->op == SLP_OP_IF)
        {
            was[depth] = _slp_arena_alloc(a, 2 * nr * sizeof(slp_val));
            memcpy(was[depth], o.cur, nr * sizeof(slp_val));
            els[depth++] = -1;
        }
    }

    /* (one never updated is left to simplify) */
    for (k = 0; k < nr; k++)
        if (op[k] == 0)
            return 0;
    return 1;
}
