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

/* Widening: a loop that runs a constant number W of times, whose iterations
 * are independent (SLP_INS_INDEPENDENT) and which carries nothing but sums (see
 * sums.c), is replaced by its body, run once with iteration l in lane l.  By the mark,
 * the loads and stores of different iterations may be done in any order.
 *
 * In iteration l, a value of the body is
 *
 *  - uniform: the same for all l, and stays a scalar;
 *  - linear: a Z64 v + k l for a constant k, as the index and what is made
 *    of it by sums and constant multiples.  It is kept as the scalar v, its
 *    value in lane 0, and made a vector only where it is needed as one;
 *  - varying: anything else, a value of W lanes.
 *
 * A value carried by a loop inside, or that is the result of an if, is
 * uniform if all it is set to is uniform, else varying, which is found by
 * going over the body until nothing changes.
 *
 * A load or store at a linear address of k = 1 is of W consecutive
 * elements.  At any other address that is not uniform, it is done lane by
 * lane.  A load at a uniform address is one of a scalar (no iteration then
 * writes the element, as all of them read it).
 *
 * An if whose condition is not uniform is taken away: all lanes run both
 * arms, and its results are SELs.  Its arms may then only have instructions
 * that can run on any operands (_slp_safe), ifs of such, and loads and
 * stores as follows, with the sums that make their indices.
 *
 *  - A load must be of an element that is there whichever arm is taken
 *    (SLP_INS_EXISTS).
 *  - If both arms store to the same element, this is one store of a SEL,
 *    done where that of the else arm is: nothing the then arm does after
 *    its store may be with that element.  If that is in no arm of a further
 *    if, all lanes store, as they did.
 *  - Any other store loads the elements, and stores a SEL of what it stores
 *    in the lanes that come there and what was there in the others.  They
 *    must be there, in an array that can be loaded from, and be distinct:
 *    else a lane could write back what was there before another stored, so
 *    the address must be linear.  Between the load and the store no lane
 *    does anything else, so what is written back is what is there.
 *  - If the target has them, a load of consecutive elements that may not be
 *    there is a LOAD_IF, and such a store is a STORE_IF, by the lanes that come
 *    there: then no element need be there for the others, nor is written back.
 *
 * An arm that takes long (see _slp_guards) is run only if any lane takes it:
 * it is put in an if, by an ANY of the lanes that come to it, which passes on
 * the results made in it, and the vectors of its stores that are merged into
 * one after it.  Where the other arm's result is known, that is already the
 * SEL, so that nothing is left to do if the arm is not run; else some value
 * takes its place then, which the SEL after does not take.  An arm with a
 * store that all lanes do is always run.
 *
 * Lanes now access elements they did not, so the loops around are no longer
 * said to have independent iterations.  Otherwise all lanes must take the same
 * way through the body: a loop is left as it is if in it a trip count or
 * the condition of a do loop is not uniform, or that of an if that cannot be
 * taken away.  An ASSUME that is not uniform, or in an arm that lanes not
 * going there run too, is dropped.
 *
 * A sum s that the loop carries is kept in W lanes, of which each adds up the
 * terms of its iterations.  Where a loop around only passes s on from one run of
 * the loop to the next, as those made by _slp_cut do, it carries the lanes, and
 * so on for the loops around that one.  Before the outermost of these, the lanes
 * are set to what changes nothing (0, -0 for floats, or 1 for a product), and
 * after it, they and what s was before it are added up; or, for MIN, MAX, AND
 * and OR, they are all set to that, which may be used more than once.  Where
 * the next such loop, of no more lanes, goes on with s (the pieces of V that
 * _slp_cut makes after those of W), the lanes are only added up to as many as
 * it has, and it goes on with these; also out of an if around the first loop,
 * which passes on empty lanes if it is not taken.
 *
 * Bit l of a word x in iteration l, as BITS of one lane of x >> l, is lane l of
 * a BITS of x; no other BITS that is not uniform is widened.
 *
 * Nothing made here is shared: the same BROADCAST may be made many times,
 * and inside of loops, for simplify to merge and move out. */

enum { UNIFORM, LINEAR, VARYING };

/* (lanes of a value are 16 bits, but no target has more than 64) */
#define MAX_WIDTH 64

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_val * map;          /* value of p -> its scalar or vector in q */
    uint32_t * imap;        /* instruction of p -> of q, for begins */
    slong * match;          /* LOOP_BEGIN -> its LOOP_END, ELSE -> its FI */
    slong * other;          /* IF -> its ELSE, or -1 */
    uint8_t * away;         /* IF -> whether SELs take its place */
    int arms;               /* the arms of such ifs around the instruction
                               being made */
    uint32_t * tmp;         /* room for the operands of an instruction */
    uint8_t * exists;       /* whether SLP_INS_EXISTS holds */
    uint8_t * use;          /* of the values of p: USE_* */
    uint8_t * skip;         /* whether an instruction, a shift, is only
                               a part of a BITS that is widened */
    int masks;              /* whether there are LOAD_IF and STORE_IF */
    int added;              /* whether lanes access what they did not */

    /* Where instructions are: 2 ix in the then arm and 2 ix + 1 in the else
     * arm of the if at ix, the innermost around them, or SLP_NONE.  For a
     * store that others are merged into, where the if that they are in the
     * arms of is. */
    uint32_t * at;
    /* the stores merged into a store, as a list, from the innermost if on:
       the first, and the next after each; and of each, its if, or SLP_NONE
       if it is not merged into any, and the vector it stores */
    uint32_t * first, * next, * by;
    slp_val * val;

    uint8_t * kind;         /* of the values of p, */
    int64_t * step;         /* and the k of linear ones */
    int w;                  /* the W of the loop last widened */

    /* the arms, by their IF or ELSE, that are to be run only if a lane takes
       them, as asked for, and as done; and their ifs in q */
    const uint8_t * want;
    uint8_t * guard;
    slp_cond * cond;
    slp_val * res;          /* result of an if of p -> its vector of the then
                               arm, passed on by such an if, or SLP_NONE */
    slp_val * yield;        /* room for what these pass on */

    uint32_t * nr_use;      /* of the values of p, how often they are used */
    slong * up;             /* LOOP_BEGIN -> that it is right in, or -1 */
    uint8_t * width;        /* LOOP_BEGIN -> the W it is widened by, or 0; */
    uint8_t * adds;         /* and what o->added is to be for it */
    uint8_t * drop;         /* LOOP_BEGIN -> whether it is no longer
                               independent */
    /* of a value carried that is a sum kept in lanes: its op, or 0, how many
       lanes, and whether this is the outermost loop that does so */
    uint8_t * sum, * sum_width, * sum_top;
    /* and of the outermost: whose lanes, once added up to fewer, it goes on
       with, and which goes on with its (or SLP_NONE); and of the result of an
       if that passes these on, the latter too */
    slp_val * sum_from, * sum_to, * sum_if;
    int reg;                /* the lanes of a register */
}
slp_widen_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Whether v of p is a Z64 constant, which is then set. */
static int
_const(slp_srcptr p, slp_val v, int64_t * c)
{
    if (p->vals[v].kind != SLP_VAL_CONST || p->vals[v].type != SLP_Z64)
        return 0;
    *c = (int64_t) p->cst64[p->vals[v].aux];
    return 1;
}

/* What is widened *************************************************************/

/* Sets the kind of v, and returns whether it was another. */
static int
_set(slp_widen_struct * o, slp_val v, int kind, int64_t step)
{
    if (o->kind[v] == kind && (kind != LINEAR || o->step[v] == step))
        return 0;
    o->kind[v] = kind;
    o->step[v] = step;
    return 1;
}

/* Of nr values from v on: makes them varying where those of s are not
 * uniform, and returns whether any was not. */
static int
_join(slp_widen_struct * o, slp_val v, const uint32_t * s, slong nr)
{
    slong k;
    int changed = 0;

    for (k = 0; k < nr; k++)
        if (o->kind[s[k]] != UNIFORM)
            changed |= _set(o, v + k, VARYING, 0);
    return changed;
}

/* The kind of the outputs of ins, not a control op or a load or store. */
static int
_op_kind(const slp_widen_struct * o, slp_ins_srcptr ins, const uint32_t * s, int64_t * step)
{
    slp_srcptr p = o->p;
    int linear = 1, uniform = 1;
    int64_t a, b = 0, c, r;
    slong k;

    for (k = 0; k < ins->nr_in; k++)
    {
        uniform &= (o->kind[s[k]] == UNIFORM);
        linear &= (o->kind[s[k]] != VARYING);
    }

    if (uniform)
        return UNIFORM;
    if (!linear)
        return VARYING;

    /* (a step too large to be of use is not kept, so these do not
       overflow) */
    a = (o->kind[s[0]] == LINEAR) ? o->step[s[0]] : 0;
    if (ins->nr_in > 1)
        b = (o->kind[s[1]] == LINEAR) ? o->step[s[1]] : 0;

    switch (ins->op)
    {
        case SLP_OP_MOVE: r = a; break;
        case SLP_OP_ADD: r = a + b; break;
        case SLP_OP_SUB: r = a - b; break;
        case SLP_OP_NEG: r = -a; break;
        case SLP_OP_MUL:
            if (_const(p, s[1], &c)) r = a;
            else if (_const(p, s[0], &c)) r = b;
            else return VARYING;
            if (c < INT32_MIN || c > INT32_MAX)
                return VARYING;
            r *= c;
            break;
        case SLP_OP_MUL_2EXP:
            if (!_const(p, s[1], &c) || c < 0 || c > 31)
                return VARYING;
            r = a * ((int64_t) 1 << c);
            break;
        default:
            return VARYING;
    }

    if (r < INT32_MIN || r > INT32_MAX)
        return VARYING;
    *step = r;
    return (r == 0) ? UNIFORM : LINEAR;
}

/* Whether something in at (see slp_widen_struct) is in an arm that lanes not
 * going there run too. */
static int
_in_arm(const slp_widen_struct * o, uint32_t at)
{
    for (; at != SLP_NONE; at = o->at[at / 2])
        if (o->away[at / 2])
            return 1;
    return 0;
}

/* Whether loads and stores at v of p may be under a mask. */
static int
_by_mask(const slp_widen_struct * o, slp_val v)
{
    return o->masks && o->kind[v] == LINEAR && o->step[v] == 1;
}

/* The shift that makes the operand of the BITS ins of one lane, if it has bit l
 * of a word in iteration l, or NULL. */
static slp_ins_srcptr
_bit_shift(const slp_widen_struct * o, slp_ins_srcptr ins)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr sh;

    if (p->vals[ins->in[0]].kind != SLP_VAL_INS)
        return NULL;
    sh = p->ins + p->vals[ins->in[0]].aux;
    return (sh->op == SLP_OP_DIV_2EXP && o->kind[sh->in[0]] == UNIFORM && o->kind[sh->in[1]] == LINEAR
            && o->step[sh->in[1]] == 1) ? sh : NULL;
}

/* More loads and stores than this in the arms of an if are not compared. */
#define MAX_ACCESSES 64

/* Finds the stores in the arms of the if to be taken away that ends at fi to
 * merge.  acc are the nr loads and stores up to there in the body. */
static void
_merge(slp_widen_struct * o, slong fi, const uint32_t * acc, slong nr)
{
    slp_srcptr p = o->p;
    slong begin = _slots(p, p->ins + fi)[p->ins[fi].nr_in];
    slong els = o->other[begin], a0, a1, i, j;

    for (a0 = nr; a0 > 0 && (slong) acc[a0 - 1] > begin; a0--) ;
    for (a1 = a0; a1 < nr && (slong) acc[a1] < els; a1++) ;
    if (nr - a0 > MAX_ACCESSES)
        return;

    for (i = a1 - 1; i >= a0; i--)
    {
        slp_ins_srcptr s = p->ins + acc[i], t;
        uint32_t last;

        if (s->op != SLP_OP_STORE || o->by[acc[i]] != SLP_NONE || o->at[acc[i]] != 2 * begin)
            continue;

        for (j = i + 1; j < a1; j++)
        {
            int k;

            t = p->ins + acc[j];
            k = (t->op == SLP_OP_STORE);
            if (t->in[k + 1] == s->in[2] && (t->in[k + 2] == s->in[3] || !_slp_same(p, t->in[k], s->in[1])))
                break;
        }
        if (j < a1)
            continue;

        for (j = a1; j < nr; j++)
        {
            t = p->ins + acc[j];
            if (t->op == SLP_OP_STORE && o->by[acc[j]] == SLP_NONE && o->at[acc[j]] == 2 * begin + 1
                    && t->in[2] == s->in[2] && t->in[3] == s->in[3] && _slp_same(p, t->in[1], s->in[1]))
                break;
        }
        if (j == nr)
            continue;

        o->by[acc[i]] = begin;
        o->next[acc[i]] = SLP_NONE;
        o->at[acc[j]] = o->at[begin];
        if (o->first[acc[j]] == SLP_NONE)
            o->first[acc[j]] = acc[i];
        else
        {
            for (last = o->first[acc[j]]; o->next[last] != SLP_NONE; last = o->next[last]) ;
            o->next[last] = acc[i];
        }
    }
}

/* How a value made in an arm is used: only to make addresses, or also
 * otherwise. */
enum { USE_NONE, USE_ADDRESS, USE_OTHER };

/* Whether the Z64 op ins gives the same address modulo 2^64, whatever sums
 * in it overflow. */
static int
_address_op(slp_srcptr p, slp_ins_srcptr ins)
{
    int64_t c;

    if (ins->nr_out != 1 || p->vals[ins->out0].type != SLP_Z64)
        return 0;
    switch (ins->op)
    {
        case SLP_OP_ADD:
        case SLP_OP_SUB:
        case SLP_OP_NEG:
        case SLP_OP_MUL:
            return 1;
        case SLP_OP_MUL_2EXP:
            return _const(p, ins->in[1], &c) && c >= 0 && c < 64;
        default:
            return 0;
    }
}

/* Whether the arms of the ifs to be taken away in the body from begin to end
 * have only what may run where it did not.  Sets what is said of stores. */
static int
_arms_safe(slp_widen_struct * o, slong begin, slong end, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    int limb = _slp_ctx_limb(p->ctx), flt = _slp_ctx_float(p->ctx), depth = 0;
    slong ix, k, nr_acc = 0;
    uint32_t * acc, at = SLP_NONE;

    o->added = 0;
    for (ix = begin + 1; ix < end && !o->away[ix]; ix++) ;
    if (ix == end)
    {
        for (ix = begin + 1; ix < end; ix++)
            o->at[ix] = o->first[ix] = o->by[ix] = SLP_NONE;
        return 1;
    }

    acc = _slp_arena_alloc(a, (end - begin) * sizeof(uint32_t));
    for (ix = begin + 1; ix < end; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_op_t op = (slp_op_t) ins->op;

        if (op == SLP_OP_FI)
        {
            slong f = _slots(p, ins)[ins->nr_in];

            at = o->at[f];
            if (o->away[f])
                _merge(o, ix, acc, nr_acc);
        }
        else if (op == SLP_OP_ELSE)
            at++;

        o->at[ix] = at;
        o->first[ix] = o->by[ix] = SLP_NONE;
        if (op == SLP_OP_IF)
            at = 2 * ix;
        else if (op == SLP_OP_LOAD || op == SLP_OP_STORE)
            acc[nr_acc++] = ix;

        for (k = 0; k < ins->nr_out; k++)
            o->use[ins->out0 + k] = USE_NONE;
    }

    /* (from the end, for the uses to come before what is used; there are no
       loops in the arms) */
    for (ix = end - 1; ix > begin; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_op_t op = (slp_op_t) ins->op;
        int addr = -1;      /* the operand that is an address, or 4 for all */

        if (op == SLP_OP_FI)
            depth += o->away[s[ins->nr_in]];
        else if (op == SLP_OP_IF)
            depth -= o->away[ix];
        else if (op == SLP_OP_LOAD)
        {
            addr = 0;
            if (depth != 0)
            {
                if (!o->exists[ix] && !_by_mask(o, s[0]))
                    return 0;
                o->added |= o->exists[ix];
            }
        }
        else if (op == SLP_OP_STORE)
        {
            addr = 1;
            if (o->by[ix] == SLP_NONE && _in_arm(o, o->at[ix]) && !_by_mask(o, s[1]))
            {
                if (!o->exists[ix] || o->kind[s[1]] != LINEAR
                        || p->arrs[s[2]].kind != SLP_ARR_INPLACE)
                    return 0;
                o->added = 1;
            }
        }
        else if (depth != 0 && op != SLP_OP_ELSE && op != SLP_OP_ASSUME)
        {
            if (op < SLP_OP_MOVE)
                return 0;
            if (!_slp_safe(p, ins, s, limb, flt))
            {
                if (!_address_op(p, ins) || o->use[ins->out0] == USE_OTHER)
                    return 0;
                addr = 4;
            }
        }

        /* (an ASSUME in an arm is dropped) */
        if (op != SLP_OP_ASSUME || depth == 0)
            for (k = 0; k < ins->nr_in; k++)
                if (s[k] != SLP_NONE)
                    o->use[s[k]] = FLINT_MAX(o->use[s[k]], (addr == 4 || k == addr) ? USE_ADDRESS : USE_OTHER);
    }

    return 1;
}

/* Whether the loop at LOOP_BEGIN begin of p can be widened; this sets the
 * kinds of the values in it. */
static int
_analyse(slp_widen_struct * o, slong begin, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr loop = p->ins + begin;
    const uint32_t * ls = _slots(p, loop);
    slong end = o->match[begin], ix, k;
    uint8_t * op = o->sum + loop->out0 + 1;
    int64_t w;
    int changed;

    if (!(loop->flags & SLP_INS_INDEPENDENT) || !_const(p, ls[0], &w) || w < 2 || w > MAX_WIDTH
            || !_slp_sums(op, p, begin, end, a))
        return 0;

    for (ix = begin; ix <= end; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        if (ins->op == SLP_OP_SEAM || ins->op == SLP_OP_LOAD_IF || ins->op == SLP_OP_STORE_IF
                || (ins->op >= SLP_OP_BROADCAST && ins->op != SLP_OP_BITS))
            return 0;
        for (k = 0; k < ins->nr_in; k++)
            if (p->vals[s[k]].lanes > 1)
                return 0;
        o->skip[ix] = 0;
        for (k = 0; k < ins->nr_out; k++)
        {
            if (p->vals[ins->out0 + k].lanes > 1)
                return 0;
            _set(o, ins->out0 + k, UNIFORM, 0);
        }
    }
    _set(o, loop->out0, LINEAR, 1);
    for (k = 1; k < loop->nr_out; k++)
        _set(o, loop->out0 + k, VARYING, 0);

    /* (a kind only changes from uniform to linear, and to varying, but for
       those that become uniform again by a difference of steps, which are
       of values that nothing in a loop changes) */
    do
    {
        changed = 0;
        for (ix = begin + 1; ix < end; ix++)
        {
            slp_ins_srcptr ins = p->ins + ix;
            const uint32_t * s = _slots(p, ins);
            slp_val r = ins->out0, c;
            slong nr = ins->nr_in;
            int64_t step = 0;
            int kind;

            switch (ins->op)
            {
                case SLP_OP_LOOP_BEGIN:
                    if (o->kind[s[0]] != UNIFORM)
                        return 0;
                    changed |= _join(o, r + 1, s + 1, nr - 1);
                    break;
                case SLP_OP_LOOP_END:
                    for (k = 0, c = s[nr] + 1; k < nr; k++)
                    {
                        changed |= _join(o, c + k, s + k, 1);
                        if (o->kind[c + k] != UNIFORM)
                            changed |= _set(o, r + k, VARYING, 0);
                    }
                    break;
                case SLP_OP_DO_BEGIN:
                    changed |= _join(o, r, s, nr);
                    break;
                case SLP_OP_DO_END:
                    if (o->kind[s[0]] != UNIFORM)
                        return 0;
                    for (k = 0, c = p->ins[s[nr]].out0; k < nr - 1; k++)
                    {
                        changed |= _join(o, c + k, s + 1 + k, 1);
                        if (o->kind[c + k] != UNIFORM)
                            changed |= _set(o, r + k, VARYING, 0);
                    }
                    break;
                case SLP_OP_IF:
                    o->away[ix] = (o->kind[s[0]] != UNIFORM);
                    break;
                case SLP_OP_ELSE:
                    changed |= _join(o, p->ins[o->match[ix]].out0, s, nr);
                    break;
                case SLP_OP_FI:
                    changed |= _join(o, r, s, nr);
                    /* (a result is uniform only if it is the same value
                       in both arms) */
                    if (o->away[s[nr]] && nr != 0)
                    {
                        const uint32_t * t = _slots(p, p->ins + o->other[s[nr]]);

                        for (k = 0; k < nr; k++)
                            if (t[k] != s[k])
                                changed |= _set(o, r + k, VARYING, 0);
                    }
                    break;
                case SLP_OP_LOAD:
                    changed |= _set(o, r, (o->kind[s[0]] == UNIFORM) ? UNIFORM : VARYING, 0);
                    break;
                case SLP_OP_STORE:
                case SLP_OP_ASSUME:
                    break;
                case SLP_OP_BITS:
                    if (o->kind[s[0]] == UNIFORM)
                        break;
                    if (_bit_shift(o, ins) == NULL)
                        return 0;
                    changed |= _set(o, r, VARYING, 0);
                    o->skip[p->vals[s[0]].aux] = (o->nr_use[s[0]] == 1);
                    break;
                default:
                    kind = _op_kind(o, ins, s, &step);
                    for (k = 0; k < ins->nr_out; k++)
                        changed |= _set(o, r + k, kind, step);
            }
        }
    }
    while (changed);

    if (!_arms_safe(o, begin, end, a))
        return 0;

    /* (all iterations store to the same element, against the mark, unless
       it is never reached) */
    for (ix = begin + 1; ix < end; ix++)
        if (p->ins[ix].op == SLP_OP_STORE && o->kind[p->ins[ix].in[1]] == UNIFORM)
            return 0;

    return (int) w;
}

/* Sets o->guard for the ifs taken away in the body from begin to end. */
static void
_guards(slp_widen_struct * o, slong begin, slong end)
{
    slong b, ix, lo, hi;
    uint32_t id, at;
    int arm;

    for (b = begin + 1; b < end; b++)
    {
        if (!o->away[b])
            continue;
        for (arm = 0; arm < 1 + (o->other[b] >= 0); arm++)
        {
            lo = arm ? o->other[b] : b;
            hi = (!arm && o->other[b] >= 0) ? o->other[b] : o->match[lo];
            id = 2 * b + arm;
            o->guard[lo] = (o->want != NULL && o->want[lo] && hi > lo + 1);

            /* (a store moved out of the arm is done by lanes not in it) */
            for (ix = lo + 1; ix < hi && o->guard[lo]; ix++)
                if (o->p->ins[ix].op == SLP_OP_STORE)
                {
                    for (at = o->at[ix]; at != SLP_NONE && at != id; at = o->at[at / 2]) ;
                    if (at == SLP_NONE)
                        o->guard[lo] = 0;
                }
        }
    }
}

/* Has the sum that value k carried by the loop at ix is, one to be widened, kept
 * in lanes by the loops around it that only pass it on. */
static void
_lift(slp_widen_struct * o, slong ix, slong k)
{
    slp_srcptr p = o->p;
    slp_val c = p->ins[ix].out0 + 1 + k;
    int w = o->width[ix];

    for ( ; ; )
    {
        slp_val v = _slots(p, p->ins + ix)[1 + k], r = p->ins[o->match[ix]].out0 + k;
        slong up = o->up[ix], j;

        o->sum_width[c] = w;
        o->sum_top[c] = 1;
        if (up < 0)
            return;
        j = (slong) v - p->ins[up].out0 - 1;
        if (j < 0 || j >= p->ins[up].nr_in - 1 || o->nr_use[v] != 1 || o->nr_use[r] != 1
                || _slots(p, p->ins + o->match[up])[j] != r)
            return;

        o->sum_top[c] = 0;
        o->sum[v] = o->sum[c];
        o->kind[v] = o->kind[r] = VARYING;
        c = v;
        k = j;
        ix = up;
    }
}

/* The new program ***********************************************************/

/* The scalar of q for v of p: of a linear value, that in lane 0. */
static slp_val
_map(slp_widen_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = p->vals + v;
    FLINT_ASSERT(info->kind == SLP_VAL_CONST);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* v of p as a vector. */
static slp_val
_vector(slp_widen_struct * o, slp_val v)
{
    slp_ptr q = o->q;
    slp_val r = _map(o, v), c, t;
    int j;

    if (o->kind[v] == VARYING)
        return r;

    slp_fit_length(q, 1, 1, 0);
    r = slp_broadcast(q, r, o->w);
    if (o->kind[v] == UNIFORM)
        return r;

    /* v + (0, k, 2 k, ...) */
    c = slp_const_z64(q, 0);
    slp_fit_length(q, 1, 1, 0);
    t = slp_broadcast(q, c, o->w);
    for (j = 1; j < o->w; j++)
    {
        c = slp_const_z64(q, o->step[v] * j);
        slp_fit_length(q, 1, 1, 0);
        t = slp_insert(q, t, j, c);
    }
    slp_fit_length(q, 1, 1, 0);
    return slp_add(q, r, t);
}

/* Lane j of v of p, as a scalar. */
static slp_val
_lane(slp_widen_struct * o, slp_val v, int j)
{
    slp_ptr q = o->q;
    slp_val r = _map(o, v), c;

    if (o->kind[v] == UNIFORM || (o->kind[v] == LINEAR && j == 0))
        return r;

    if (o->kind[v] == VARYING)
    {
        slp_fit_length(q, 1, 1, 0);
        return slp_extract(q, r, j);
    }

    c = slp_const_z64(q, o->step[v] * j);
    slp_fit_length(q, 1, 1, 0);
    return slp_add(q, r, c);
}

/* Lane j of the address v + *off: the index, and its offset in *off. */
static slp_val
_address(slp_widen_struct * o, slp_val v, int j, int32_t * off)
{
    int64_t t;

    if (o->kind[v] == LINEAR)
    {
        t = *off + o->step[v] * j;
        if (t >= INT32_MIN && t <= INT32_MAX)
        {
            *off = (int32_t) t;
            return _map(o, v);
        }
    }

    return _lane(o, v, j);
}

/* A load at the address i + off, which is not uniform, or a store there of v
 * of p, or if that is SLP_NONE, of the vector y of q.  Returns the vector
 * loaded. */
static slp_val
_access(slp_widen_struct * o, int load, slp_arr arr, slp_val i, int32_t off, slp_val v, slp_val y)
{
    slp_ptr q = o->q;
    slp_val r = SLP_NONE, a, x;
    int32_t f;
    int j;

    if (o->kind[i] == LINEAR && o->step[i] == 1)
    {
        a = _map(o, i);
        x = (load || v == SLP_NONE) ? y : _vector(o, v);
        slp_fit_length(q, 1, 1, 0);
        if (load) r = slp_load_lanes(q, arr, a, off, o->w);
        else slp_store(q, arr, a, off, x);
        return r;
    }

    for (j = 0; j < o->w; j++)
    {
        f = off;
        a = _address(o, i, j, &f);

        if (load)
        {
            slp_fit_length(q, 2, 2, 0);
            x = slp_load(q, arr, a, f);
            r = (j == 0) ? slp_broadcast(q, x, o->w) : slp_insert(q, r, j, x);
        }
        else
        {
            slp_fit_length(q, 2, 1, 0);
            x = (v == SLP_NONE) ? slp_extract(q, y, j) : _lane(o, v, j);
            slp_fit_length(q, 1, 0, 0);
            slp_store(q, arr, a, f, x);
        }
    }

    return r;
}

/* The lanes that come to what is in at, as a vector, or SLP_NONE if all
 * do. */
static slp_val
_mask(slp_widen_struct * o, uint32_t at)
{
    slp_ptr q = o->q;
    slp_val r = SLP_NONE, c;

    for (; at != SLP_NONE; at = o->at[at / 2])
    {
        if (!o->away[at / 2])
            continue;
        c = _vector(o, o->p->ins[at / 2].in[0]);
        slp_fit_length(q, 2, 2, 0);
        if (at % 2)
            c = slp_not(q, c);
        r = (r == SLP_NONE) ? c : slp_and(q, c, r);
    }
    return r;
}

/* The store ix of p at an address that is not uniform. */
static void
_store(slp_widen_struct * o, slong ix)
{
    slp_ptr q = o->q;
    const uint32_t * s = o->p->ins[ix].in;
    int32_t off = (int32_t) s[3];
    slp_val m = _mask(o, o->at[ix]), x, c, old;
    uint32_t j;

    if (m == SLP_NONE && o->first[ix] == SLP_NONE && o->by[ix] == SLP_NONE)
    {
        _access(o, 0, s[2], s[1], off, s[0], SLP_NONE);
        return;
    }

    x = _vector(o, s[0]);
    for (j = o->first[ix]; j != SLP_NONE; j = o->next[j])
    {
        c = _vector(o, o->p->ins[o->by[j]].in[0]);
        slp_fit_length(q, 1, 1, 0);
        x = slp_sel(q, c, o->val[j], x);
    }

    if (o->by[ix] != SLP_NONE)
    {
        o->val[ix] = x;
        return;
    }

    if (m != SLP_NONE && _by_mask(o, s[1]))
    {
        c = _map(o, s[1]);
        slp_fit_length(q, 1, 0, 5);
        slp_store_if(q, s[2], c, off, m, x);
        return;
    }
    if (m != SLP_NONE)
    {
        old = _access(o, 1, s[2], s[1], off, SLP_NONE, SLP_NONE);
        slp_fit_length(q, 1, 1, 0);
        x = slp_sel(q, m, x, old);
    }
    _access(o, 0, s[2], s[1], off, SLP_NONE, x);
}

/* A vector of zeros. */
static slp_val
_zeros(slp_widen_struct * o, int type)
{
    slp_ptr q = o->q;
    slp_val c;

    if (type == SLP_Z64)
        c = slp_const_z64(q, 0);
    else if (type == SLP_CARRY)
        c = slp_const_carry(q, 0);
    else
    {
        gr_ptr z = gr_heap_init(q->ctx);

        GR_MUST_SUCCEED(gr_zero(z, q->ctx));
        c = slp_const_main(q, z);
        gr_heap_clear(z, q->ctx);
    }
    slp_fit_length(q, 1, 1, 0);
    return slp_broadcast(q, c, o->w);
}

/* x op y, for the op of a sum. */
static slp_val
_regroup(slp_ptr q, int op, slp_val x, slp_val y)
{
    slp_fit_length(q, 1, 1, 0);
    switch (op)
    {
        case SLP_OP_ADD: return slp_add(q, x, y);
        case SLP_OP_MUL: return slp_mul(q, x, y);
        case SLP_OP_MIN: return slp_min(q, x, y);
        case SLP_OP_MAX: return slp_max(q, x, y);
        case SLP_OP_AND: return slp_and(q, x, y);
        case SLP_OP_OR: return slp_or(q, x, y);
        default: return slp_xor(q, x, y);
    }
}

/* Whether x op x = x. */
static int
_idempotent(int op)
{
    return op != SLP_OP_ADD && op != SLP_OP_MUL && op != SLP_OP_XOR;
}

/* What the value c that a loop of p carries is before that. */
static slp_val
_before(slp_srcptr p, slp_val c)
{
    slp_ins_srcptr ins = p->ins + p->vals[c].aux;

    return _slots(p, ins)[c - ins->out0];
}

/* Has the outermost loops that carry the lanes of a sum go on with those of the
 * one before, if that has as many or more, and its sum is of no other use.  That
 * one may be in the then arm of an if, whose result is else what the sum was before
 * it. */
static void
_chain(slp_widen_struct * o)
{
    slp_srcptr p = o->p;
    slp_val c, d, v;

    for (c = 0; c < p->nr_vals; c++)
        o->sum_from[c] = o->sum_to[c] = o->sum_if[c] = SLP_NONE;
    for (c = 0; c < p->nr_vals && o->reg > 1; c++)
    {
        slp_ins_srcptr end;
        slp_val r = SLP_NONE, other = SLP_NONE;

        if (!o->sum_top[c] || p->vals[c].type != SLP_MAIN)
            continue;
        v = _before(p, c);
        if (p->vals[v].kind != SLP_VAL_INS || o->nr_use[v] != 1)
            continue;
        end = p->ins + p->vals[v].aux;
        if (end->op == SLP_OP_FI)
        {
            slong k = v - end->out0, begin = _slots(p, end)[end->nr_in];

            if (o->away[begin] || o->other[begin] < 0)
                continue;
            r = v;
            other = _slots(p, end)[k];
            v = _slots(p, p->ins + o->other[begin])[k];
            if (p->vals[v].kind != SLP_VAL_INS || o->nr_use[v] != 1)
                continue;
            end = p->ins + p->vals[v].aux;
        }
        if (end->op != SLP_OP_LOOP_END)
            continue;
        d = _slots(p, end)[end->nr_in] + 1 + (v - end->out0);
        if (!o->sum_top[d] || o->sum[d] != o->sum[c] || o->sum_width[c] < o->reg || o->sum_width[d] < o->sum_width[c]
                || (o->sum_width[c] & (o->sum_width[c] - 1)) || (o->sum_width[d] & (o->sum_width[d] - 1)))
            continue;
        if (r != SLP_NONE && _before(p, d) != other)
            continue;
        if (r != SLP_NONE)
            o->sum_if[r] = c;
        o->sum_from[c] = d;
        o->sum_to[d] = c;
    }
}

/* Lanes of the sum that c of p carries, and is v before, with no terms yet. */
static slp_val
_sum_empty(slp_widen_struct * o, slp_val c, slp_val v)
{
    slp_ptr q = o->q;
    slp_val r;

    if (_idempotent(o->sum[c]))
        r = _map(o, v);
    else if (o->p->vals[c].type == SLP_CARRY)
        r = slp_const_carry(q, 0);
    else
    {
        gr_ptr z = gr_heap_init(q->ctx);

        GR_MUST_SUCCEED((o->sum[c] == SLP_OP_MUL) ? gr_one(z, q->ctx) : gr_zero(z, q->ctx));
        /* (-0 + x is x for all floats x, -0 included) */
        if (o->sum[c] == SLP_OP_ADD && _slp_ctx_float(q->ctx))
            GR_MUST_SUCCEED(gr_neg(z, z, q->ctx));
        r = slp_const_main(q, z);
        gr_heap_clear(z, q->ctx);
    }
    slp_fit_length(q, 1, 1, 0);
    return slp_broadcast(q, r, o->sum_width[c]);
}

/* What the lanes of the sum that c of p carries are before its loop. */
static slp_val
_sum_begin(slp_widen_struct * o, slp_val c)
{
    slp_val v = _before(o->p, c);

    return (o->sum_from[c] != SLP_NONE) ? _map(o, v) : _sum_empty(o, c, v);
}

/* That sum, of the lanes x after the loop, or as many lanes as the loop has
 * that goes on with it. */
static slp_val
_sum_end(slp_widen_struct * o, slp_val c, slp_val x)
{
    slp_ptr q = o->q;
    int op = o->sum[c], w = o->sum_width[c], j, h;
    int to = (o->sum_to[c] != SLP_NONE) ? o->sum_width[o->sum_to[c]] : o->reg;
    slp_val t[MAX_WIDTH], y;
    uint8_t ix[2][MAX_WIDTH];

    if (o->p->vals[c].type == SLP_CARRY && op != SLP_OP_XOR)
    {
        slp_fit_length(q, 3, 3, 0);
        return (op == SLP_OP_OR) ? slp_any(q, x) : slp_not(q, slp_any(q, slp_not(q, x)));
    }

    /* halves, down to a register, or to what is wanted, */
    for (; w > to && o->reg > 1 && w % 2 == 0; w /= 2)
    {
        for (j = 0; j < w / 2; j++)
        {
            ix[0][j] = (uint8_t) j;
            ix[1][j] = (uint8_t) (j + w / 2);
        }
        slp_fit_length(q, 2, 2, 0);
        y = slp_perm(q, x, ix[0], w / 2);
        x = _regroup(q, op, y, slp_perm(q, x, ix[1], w / 2));
    }

    if (o->sum_to[c] != SLP_NONE)
        return x;

    /* then in it, or lane by lane */
    if (w == o->reg && (w & (w - 1)) == 0)
    {
        for (h = w / 2; h != 0; h /= 2)
        {
            for (j = 0; j < w; j++)
                ix[0][j] = (uint8_t) (j ^ h);
            slp_fit_length(q, 1, 1, 0);
            x = _regroup(q, op, x, slp_perm(q, x, ix[0], w));
        }
        w = 1;
    }
    slp_fit_length(q, w, w, 0);
    for (j = 0; j < w; j++)
        t[j] = slp_extract(q, x, j);
    for (; w > 1; w = (w + 1) / 2)
        for (j = 0; j < w / 2; j++)
            t[j] = _regroup(q, op, t[j], t[w - 1 - j]);

    if (_idempotent(op))
        return t[0];
    while (o->sum_from[c] != SLP_NONE)
        c = o->sum_from[c];
    return _regroup(q, op, _map(o, _before(o->p, c)), t[0]);
}

/* The arm after lo, an IF or ELSE of p, that ends the if at fi. */
typedef struct
{
    slong lo, hi, begin, fi;
    const uint32_t * own, * other;  /* the results of this arm and the other */
    slp_val r;                      /* the first result of the if */
    slong nr;
}
_arm_struct;

static void
_arm_init(_arm_struct * m, const slp_widen_struct * o, slong lo)
{
    slp_srcptr p = o->p;
    slong els;

    m->lo = lo;
    m->begin = (p->ins[lo].op == SLP_OP_IF) ? lo : (slong) _slots(p, p->ins + lo)[p->ins[lo].nr_in];
    els = o->other[m->begin];
    m->fi = o->match[(els >= 0) ? els : m->begin];
    m->hi = (lo == m->begin && els >= 0) ? els : m->fi;
    m->r = p->ins[m->fi].out0;
    m->nr = p->ins[m->fi].nr_in;
    m->own = m->other = NULL;
    if (m->nr != 0)
    {
        m->own = _slots(p, p->ins + m->hi);
        m->other = _slots(p, p->ins + ((lo == m->begin) ? m->fi : els));
    }
}

/* Whether v of p is made after instruction ix (and before what is asked
 * about). */
static int
_made_after(slp_srcptr p, slp_val v, slong ix)
{
    return p->vals[v].kind == SLP_VAL_INS && (slong) p->vals[v].aux > ix;
}

/* Whether the arm m passes on result k: one that it makes. */
static int
_passes(const slp_widen_struct * o, const _arm_struct * m, slong k)
{
    return m->own[k] != m->other[k] && _made_after(o->p, m->own[k], m->lo);
}

/* The vector of the other arm for result k of m, or SLP_NONE if that arm is
 * yet to come and makes it. */
static slp_val
_of_other(slp_widen_struct * o, const _arm_struct * m, slong k)
{
    if (m->lo != m->begin)
        return (o->res[m->r + k] != SLP_NONE) ? o->res[m->r + k] : _vector(o, m->other[k]);
    return _made_after(o->p, m->other[k], m->begin) ? SLP_NONE : _vector(o, m->other[k]);
}

/* Begins the if of q around the arm after lo. */
static void
_guard_begin(slp_widen_struct * o, slong lo)
{
    slp_ptr q = o->q;
    _arm_struct m[1];
    slong k, nr = 0;
    slp_val c;
    int exact = 0;

    _arm_init(m, o, lo);
    for (k = 0; k < m->nr; k++)
        if (_passes(o, m, k))
        {
            nr++;
            exact |= (o->p->vals[m->own[k]].type == SLP_Z64);
        }
    for (k = lo + 1; k < m->hi; k++)
        nr += (o->by[k] == (uint32_t) m->begin);

    /* (an if in an arm of another also has results in the lanes that do not
       come to it: they are of no use, but if one may make an address, it is
       to be what it would be) */
    if (exact)
    {
        c = _vector(o, o->p->ins[m->begin].in[0]);
        slp_fit_length(q, 1, 1, 0);
        if (lo != m->begin)
            c = slp_not(q, c);
    }
    else
        c = _mask(o, (uint32_t) (2 * m->begin + (lo != m->begin)));

    slp_fit_length(q, 2, 1, 0);
    c = slp_any(q, c);
    o->cond[lo] = slp_if(q, c, nr);
    q->ins[o->cond[lo].begin].flags = o->want[lo];
}

/* Ends it. */
static void
_guard_end(slp_widen_struct * o, slong lo)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    _arm_struct m[1];
    slong k, n = 0;
    slp_val x, y, c;

    _arm_init(m, o, lo);
    for (k = 0; k < m->nr; k++)
    {
        if (!_passes(o, m, k))
            continue;
        x = _vector(o, m->own[k]);
        y = _of_other(o, m, k);
        if (y != SLP_NONE)
        {
            c = _vector(o, p->ins[m->begin].in[0]);
            slp_fit_length(q, 1, 1, 0);
            x = (lo == m->begin) ? slp_sel(q, c, x, y) : slp_sel(q, c, y, x);
        }
        o->yield[n++] = x;
    }
    for (k = lo + 1; k < m->hi; k++)
        if (o->by[k] == (uint32_t) m->begin)
            o->yield[n++] = o->val[k];
    slp_fit_length(q, 1, 0, n + 1);
    slp_else(q, o->cond[lo], o->yield);

    n = 0;
    for (k = 0; k < m->nr; k++)
    {
        if (!_passes(o, m, k))
            continue;
        y = _of_other(o, m, k);
        o->yield[n++] = (y != SLP_NONE) ? y : _zeros(o, p->vals[m->own[k]].type);
    }
    for (k = lo + 1; k < m->hi; k++)
        if (o->by[k] == (uint32_t) m->begin)
            o->yield[n++] = _zeros(o, p->vals[p->ins[k].in[0]].type);
    slp_fit_length(q, 1, n, n + 1);
    slp_fi(q, o->cond[lo], o->yield, o->yield);

    n = 0;
    for (k = 0; k < m->nr; k++)
    {
        if (!_passes(o, m, k))
            continue;
        if (lo != m->begin || !_made_after(p, m->other[k], m->begin))
            o->map[m->r + k] = o->yield[n++];
        else
            o->res[m->r + k] = o->yield[n++];
    }
    for (k = lo + 1; k < m->hi; k++)
        if (o->by[k] == (uint32_t) m->begin)
            o->val[k] = o->yield[n++];
}

/* The results of the FI fi of an if taken away. */
static void
_select(slp_widen_struct * o, slong fi)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + fi;
    const uint32_t * s = _slots(p, ins), * t;
    slong begin = s[ins->nr_in], k;
    slp_val x, y, c, r;

    if (ins->nr_in == 0)
        return;

    t = _slots(p, p->ins + o->other[begin]);
    for (k = 0; k < ins->nr_in; k++)
    {
        r = ins->out0 + k;
        /* (the SEL is made in an arm) */
        if (o->map[r] != SLP_NONE)
            continue;
        if (t[k] == s[k])
        {
            o->map[r] = (o->kind[r] == UNIFORM) ? _map(o, s[k]) : _vector(o, s[k]);
            continue;
        }
        c = _vector(o, p->ins[begin].in[0]);
        x = (o->res[r] != SLP_NONE) ? o->res[r] : _vector(o, t[k]);
        y = _vector(o, s[k]);
        slp_fit_length(q, 1, 1, 0);
        o->map[r] = slp_sel(q, c, x, y);
    }
}

/* Appends instruction ix of p, with vectors for its varying outputs (where
 * no loop is widened, all values are uniform). */
static void
_instruction(slp_widen_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    slp_op_t op = (slp_op_t) ins->op;
    uint32_t * t = o->tmp, * u;
    slp_ins_ptr out;
    slp_val r, c;

    if (op == SLP_OP_ASSUME && (o->arms != 0 || o->kind[s[0]] != UNIFORM))
        return;

    if (op == SLP_OP_IF && o->away[ix])
    {
        o->arms++;
        if (o->guard[ix])
            _guard_begin(o, ix);
        return;
    }
    if ((op == SLP_OP_ELSE || op == SLP_OP_FI) && o->away[s[nr_in]])
    {
        slong lo = s[nr_in];

        if (op == SLP_OP_FI && o->other[lo] >= 0)
            lo = o->other[lo];
        if (o->guard[lo])
            _guard_end(o, lo);
        if (op == SLP_OP_ELSE && o->guard[ix])
            _guard_begin(o, ix);
        if (op == SLP_OP_FI)
        {
            _select(o, ix);
            o->arms--;
        }
        return;
    }

    if (o->skip[ix])
        return;
    if (op == SLP_OP_BITS && o->kind[ins->out0] == VARYING)
    {
        slp_ins_srcptr sh = _bit_shift(o, ins);

        r = _map(o, sh->in[0]);
        c = _map(o, sh->in[1]);
        slp_fit_length(q, 2, 2, 0);
        o->map[ins->out0] = slp_bits(q, slp_div_2exp(q, r, c), o->w);
        return;
    }

    if (op == SLP_OP_LOAD && o->arms != 0 && !o->exists[ix] && _by_mask(o, s[0]))
    {
        c = _mask(o, o->at[ix]);
        r = _map(o, s[0]);
        slp_fit_length(q, 1, 1, 0);
        o->map[ins->out0] = slp_load_if(q, s[1], r, (int32_t) s[2], c, o->w);
        return;
    }
    if (op == SLP_OP_LOAD && o->kind[s[0]] != UNIFORM)
    {
        o->map[ins->out0] = _access(o, 1, s[1], s[0], (int32_t) s[2], SLP_NONE, SLP_NONE);
        return;
    }
    if (op == SLP_OP_STORE && o->kind[s[1]] != UNIFORM)
    {
        _store(o, ix);
        return;
    }

    /* the operands (making constants and vectors, which take their own
       space): those of a value to be varying are vectors, but for a count
       that is the same in all lanes */
    for (k = 0; k < nr_in; k++)
    {
        slp_val to = SLP_NONE;

        switch (op)
        {
            case SLP_OP_LOOP_BEGIN: to = (k == 0) ? SLP_NONE : ins->out0 + k; break;
            case SLP_OP_DO_END: to = (k == 0) ? SLP_NONE : ins->out0 + k - 1; break;
            case SLP_OP_LOOP_END:
            case SLP_OP_SEAM:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_FI: to = ins->out0 + k; break;
            case SLP_OP_ELSE: to = p->ins[o->match[ix]].out0 + k; break;
            default: to = (ins->nr_out != 0) ? ins->out0 : SLP_NONE;
        }

        if (k == 1 && (slp_op_info[op].flags & SLP_OP_SHIFT) && o->kind[s[1]] == UNIFORM)
            to = SLP_NONE;

        if (op == SLP_OP_LOOP_BEGIN && k != 0 && o->sum_top[to])
            t[k] = _sum_begin(o, to);
        else if (op == SLP_OP_FI && o->sum_if[to] != SLP_NONE)
            t[k] = _sum_empty(o, o->sum_if[to], s[k]);
        else
            t[k] = (to != SLP_NONE && o->kind[to] == VARYING) ? _vector(o, s[k]) : _map(o, s[k]);
    }
    for (k = nr_in; k < nr; k++)
        t[k] = s[k];

    /* immediates naming values or instructions */
    if (op == SLP_OP_LOOP_END || op == SLP_OP_SEAM)
        t[nr_in] = o->map[s[nr_in]];
    else if (op == SLP_OP_DO_END || op == SLP_OP_ELSE || op == SLP_OP_FI)
        t[nr_in] = o->imap[s[nr_in]];

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = op;
    /* (SLP_INS_EXISTS speaks of a loop that may be gone) */
    out->flags = (op == SLP_OP_LOAD || op == SLP_OP_STORE
            || (op == SLP_OP_LOOP_BEGIN && o->added)) ? 0 : ins->flags;
    if (op == SLP_OP_LOOP_BEGIN && o->drop[ix])
        out->flags &= (uint8_t) ~SLP_INS_INDEPENDENT;
    out->nr_in = nr_in;
    out->nr_out = ins->nr_out;
    out->out0 = (ins->nr_out == 0) ? SLP_NONE : (uint32_t) q->nr_vals;

    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = t[k];

    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val v = ins->out0 + k;

        r = (slp_val) q->nr_vals++;
        q->vals[r].type = p->vals[v].type;
        q->vals[r].kind = SLP_VAL_INS;
        q->vals[r].lanes = (o->kind[v] == VARYING) ? o->w : p->vals[v].lanes;
        q->vals[r].aux = (uint32_t) q->nr_ins;
        o->map[v] = r;

        /* (the lanes of a sum, of a loop around those widened) */
        c = (op == SLP_OP_LOOP_BEGIN) ? v : (op == SLP_OP_LOOP_END) ? s[nr_in] + 1 + k : SLP_NONE;
        if (c != SLP_NONE && o->sum_width[c] != 0)
            q->vals[r].lanes = o->sum_width[c];
        if (op == SLP_OP_FI && o->sum_if[v] != SLP_NONE)
            q->vals[r].lanes = o->sum_width[o->sum_if[v]];
    }

    o->imap[ix] = (uint32_t) q->nr_ins;
    q->nr_ins++;

    if (op == SLP_OP_LOOP_END)
        for (k = 0; k < nr_in; k++)
        {
            c = s[nr_in] + 1 + k;
            if (o->sum_top[c])
                o->map[ins->out0 + k] = _sum_end(o, c, o->map[ins->out0 + k]);
        }
}

/* Begins or ends the body of the loop at ix, which is widened. */
static void
_body_begin(slp_widen_struct * o, slong ix)
{
    slp_ins_srcptr ins = o->p->ins + ix;
    const uint32_t * s = _slots(o->p, ins);
    slong k;

    o->w = o->width[ix];
    o->added = o->adds[ix];
    o->map[ins->out0] = slp_const_z64(o->q, 0);
    for (k = 1; k < ins->nr_in; k++)
        o->map[ins->out0 + k] = o->sum_top[ins->out0 + k] ? _sum_begin(o, ins->out0 + k) : _map(o, s[k]);
}

static void
_body_end(slp_widen_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr begin = p->ins + ix, end = p->ins + o->match[ix];
    const uint32_t * t = _slots(p, end);
    slong k;

    for (k = 0; k < end->nr_in; k++)
    {
        slp_val c = begin->out0 + 1 + k, x = _vector(o, t[k]);

        o->map[end->out0 + k] = o->sum_top[c] ? _sum_end(o, c, x) : x;
    }
    o->added = 0;
}

/* The signature of p, unchanged. */
static void
_signature(slp_widen_struct * o)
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

/* Sets o->match, o->other, o->up and o->nr_use. */
static void
_match(slp_widen_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong * stack = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    slong ix, k, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);

        for (k = 0; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE)
                o->nr_use[s[k]]++;
        o->up[ix] = (depth != 0 && p->ins[stack[depth - 1]].op == SLP_OP_LOOP_BEGIN) ? stack[depth - 1] : -1;
        o->match[ix] = o->other[ix] = -1;

        switch (p->ins[ix].op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                stack[depth++] = ix;
                break;
            /* (the ELSE takes the place of its IF) */
            case SLP_OP_ELSE:
                o->other[stack[depth - 1]] = ix;
                stack[depth - 1] = ix;
                break;
            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                o->match[stack[--depth]] = ix;
                break;
            default:
                break;
        }
    }
}

slong
_slp_widen(slp_t q, const slp_t p, const uint8_t * guard, int reg, int masks, slp_arena_ptr a)
{
    slp_widen_struct o;
    slong ix, j, k, begin = -1, nr = 0, nr_vals = FLINT_MAX(p->nr_vals, 1), nr_ins = FLINT_MAX(p->nr_ins, 1), width = 4;

    /* (q is left empty if nothing is widened) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (p->ins[ix].flags & SLP_INS_INDEPENDENT))
            break;
    if (ix == p->nr_ins)
        return 0;

    o.p = p;
    o.q = q;
    o.w = 1;
    o.map = _slp_arena_alloc(a, nr_vals * sizeof(slp_val));
    memset(o.map, 0xff, nr_vals * sizeof(slp_val));
    o.kind = _slp_arena_alloc(a, nr_vals);
    memset(o.kind, UNIFORM, nr_vals);
    o.step = _slp_arena_alloc(a, nr_vals * sizeof(int64_t));
    o.imap = _slp_arena_alloc(a, nr_ins * sizeof(uint32_t));
    o.match = _slp_arena_alloc(a, 2 * nr_ins * sizeof(slong));
    o.other = o.match + nr_ins;
    o.away = _slp_arena_alloc(a, nr_ins);
    memset(o.away, 0, nr_ins);
    o.skip = _slp_arena_alloc(a, nr_ins);
    memset(o.skip, 0, nr_ins);
    o.masks = masks;
    o.arms = 0;
    o.added = 0;
    o.at = _slp_arena_alloc(a, 5 * nr_ins * sizeof(uint32_t));
    o.first = o.at + nr_ins;
    o.next = o.first + nr_ins;
    o.by = o.next + nr_ins;
    o.val = o.by + nr_ins;
    o.use = _slp_arena_alloc(a, nr_vals);
    o.exists = _slp_arena_alloc(a, nr_ins);
    (void) _slp_exists(o.exists, p, a);
    for (ix = 0; ix < p->nr_ins; ix++)
        if ((p->ins[ix].op == SLP_OP_LOAD || p->ins[ix].op == SLP_OP_STORE) && (p->ins[ix].flags & SLP_INS_EXISTS))
            o.exists[ix] = 1;

    o.reg = reg;
    o.nr_use = _slp_arena_alloc(a, nr_vals * sizeof(uint32_t));
    memset(o.nr_use, 0, nr_vals * sizeof(uint32_t));
    o.up = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    o.width = _slp_arena_alloc(a, 3 * nr_ins);
    memset(o.width, 0, 3 * nr_ins);
    o.adds = o.width + nr_ins;
    o.drop = o.adds + nr_ins;
    o.sum = _slp_arena_alloc(a, 3 * nr_vals);
    memset(o.sum, 0, 3 * nr_vals);
    o.sum_width = o.sum + nr_vals;
    o.sum_top = o.sum_width + nr_vals;
    o.sum_from = _slp_arena_alloc(a, 3 * nr_vals * sizeof(slp_val));
    o.sum_to = o.sum_from + nr_vals;
    o.sum_if = o.sum_to + nr_vals;
    _match(&o, a);

    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, slp_ins_nr_slots(p->ins + ix));
    o.tmp = _slp_arena_alloc(a, width * sizeof(uint32_t));

    o.want = guard;
    o.guard = _slp_arena_alloc(a, nr_ins);
    memset(o.guard, 0, nr_ins);
    o.cond = _slp_arena_alloc(a, nr_ins * sizeof(slp_cond));
    o.res = _slp_arena_alloc(a, nr_vals * sizeof(slp_val));
    memset(o.res, 0xff, nr_vals * sizeof(slp_val));
    o.yield = _slp_arena_alloc(a, (width + nr_ins) * sizeof(slp_val));

    /* the outermost loops that can be, and none inside of these */
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slong end = o.match[ix];

        if (p->ins[ix].op != SLP_OP_LOOP_BEGIN)
            continue;

        o.width[ix] = _analyse(&o, ix, a);
        if (o.width[ix] == 0)
        {
            /* (the kinds it has set are of no use) */
            for (j = ix; j <= end; j++)
            {
                o.away[j] = o.skip[j] = 0;
                for (k = 0; k < p->ins[j].nr_out; k++)
                    o.kind[p->ins[j].out0 + k] = UNIFORM;
            }
            continue;
        }

        nr++;
        _guards(&o, ix, end);
        for (k = 0; k < p->ins[ix].nr_in - 1; k++)
            _lift(&o, ix, k);
        o.adds[ix] = o.added;
        for (j = 0; j < ix && o.added; j++)
            o.drop[j] = (o.drop[j] || (p->ins[j].op == SLP_OP_LOOP_BEGIN && o.match[j] > ix));
        ix = end;
    }
    if (nr == 0)
        return 0;
    _chain(&o);

    o.added = 0;
    _signature(&o);
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (o.width[ix] != 0)
        {
            begin = ix;
            _body_begin(&o, ix);
        }
        else if (begin >= 0 && ix == o.match[begin])
        {
            _body_end(&o, begin);
            begin = -1;
        }
        else
            _instruction(&o, ix);
    }

    return nr;
}
