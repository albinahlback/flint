/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* An estimate of the cycles that a program takes, to choose between ways of
 * doing the same: it is only good for comparing programs for one machine.
 *
 * The instructions of a loop body take at least
 *
 *  - the cycles that its busiest units need for them (see below), or that it
 *    takes to issue them all, and those that it loses at ifs (a branch that
 *    is taken, or mispredicted now and then) and at the end of each loop in it,
 *    if that is of more iterations than the machine foresees;
 *  - a cycle for each iteration of the loops in it, as a machine goes back to
 *    the beginning of a loop once a cycle at most (measured on the M4, Zen 4 and
 *    Golden Cove), also where the loops of several iterations overlap;
 *  - the cycles that a value carried from one iteration to the next needs
 *    from one to the other (as a sum does, of the latency of the add);
 *  - a share of the length of the longest chain of dependent instructions in
 *    the body, as far as iterations overlap in the window of instructions that
 *    the machine looks at, or that of those on words (see _overlap);
 *
 * and an iteration is taken to need the most of these.  So is a call of the
 * whole program, as if it were called again and again: what it leaves to be done
 * at its end, as adding up the lanes of a sum, is mostly done while the machine
 * is at what comes after it.  What comes after a loop
 * does not wait for it to end, but only for its results if it needs them, and
 * till its last iteration is issued.  Loops of a count
 * not known are taken to run SLP_TRIPS times, or as often as said
 * (slp_loop_expect), and of the arms of an if, each half the time, or as often
 * as said (slp_if_prob); the branch is then taken
 * to be mispredicted whenever the arm is run that is run less often.  If
 * nothing is said, this is taken to be a quarter of the time, the average over
 * all probabilities.  What an if gives is there when the arm run gives it: on
 * average, if it is said how often each is, else when the later one does.  An if
 * whose condition stays the same throughout the innermost loop around it is taken
 * to be predicted.  Where more values are live than there are registers, vector or general ones, the
 * loads and stores of those kept in memory are counted, by going through the
 * program with a file of each (see _pressure); a value that comes back from
 * there is there later by the time of a store and a load.
 *
 * Each op is done by any of a set of units, and the sets overlap: of six
 * units, say, all may add, three of them compare, and two multiply.  Any group
 * of units takes at least the cycles of the ops that no other unit may do,
 * shared evenly; the least time in which all can be done (if they may be
 * split at will) is the most that this is, over all groups.  Only the unions
 * of sets need be looked at, and only of sets that overlap: that of two that do
 * not takes no longer than the one of them that takes longer.  An op may need units
 * of two sets, as a move from a general register into a vector does on the M4, or an op
 * that is made of products and additions: it is then counted in both.  (On the M4 products of
 * words keep other ops from their units for longer than they take these: see crowd in
 * slp_machine_struct.)
 *
 * A loop in a loop also takes some cycles for each time it is entered, and twice that one in
 * a call that is unrolled later, in which neither instructions are issued nor units for words
 * free, and what the end of a loop takes is shared by the copies of its
 * body then.  Facts, that is
 * ASSUMEs and NOTs that only these use, take nothing.  On x86-64 ops on words write over an
 * operand, and a copy of that is counted where it is still needed (see _copies).
 *
 * Not seen are dependencies through memory, caches (but see _slp_memory_cost), how well a branch is
 * predicted, and what instruction selection makes of several ops together, but for
 * products of pairs, ops under a mask, vectors put together from scalars, and conditions
 * that are kept while other flags are written (see _pairs, _masked, _gathers and _saved).
 * Of a loop the pointers to its arrays that it moves on are seen, those that there are no
 * registers for too, and whether the instruction cache holds it (Zen 4). */

#include <string.h>
#include "gr.h"
#include "jit.h"

/* Loops in more loops than this are gone over once, not twice. */
#define MAX_TWICE 4

/* The sets of units told apart, and the groups of them, at most (sets and
 * groups past these are not seen; a machine has about ten of each). */
#define MAX_SETS 16
#define MAX_GROUPS 48

/* The kinds of values, by the registers that they are in. */
enum { KIND_FLOAT, KIND_VEC, KIND_WORD, NR_KINDS };

/* What a range of instructions takes. */
typedef struct
{
    double nr;                      /* instructions */
    double words;                   /* of them on words, but loads and stores */
    double lost;                    /* cycles in which none are issued */
    double enter;                   /* cycles to enter loops (see slp_machine_struct), in
                                       which the units for words are busy too */
    double jumps;                   /* branches back to the beginning of a loop */
    double use[MAX_SETS + 1];       /* cycles of each set of units (of those
                                       not seen, the last) */
    double end;                     /* when the last result is there, */
    double front;                   /* and when what comes next is issued */
}
slp_cost_sum_struct;

typedef struct
{
    slp_srcptr p;
    const slp_machine_struct * mach;
    int fl;
    slong * match;          /* LOOP_BEGIN and DO_BEGIN -> the END; IF -> its
                               ELSE or FI, ELSE -> its FI */
    double * time;          /* value -> when it is there */
    /* what is put in memory for want of registers, NULL if nothing is: the
       loads and stores before an instruction, of each kind of value (see
       _kind; NR_KINDS loads, then as many stores), and operand -> whether it
       was loaded, those of instruction ix from at[ix] on */
    int * moved;
    uint8_t * back;
    slong * at;
    slp_op_cost_struct ** own;      /* instruction -> what it takes if that is not
                               in the table: some ADCs and SBBs on vectors, ops
                               on pairs (see _slp_pairs), and ops under a mask
                               (see _masked); or NULL */
    uint8_t * early;        /* ADC or SBB on vectors -> the cycles until its sum is
                               there, before the carry out; others -> 0; or NULL */
    slp_val * pair_lo;      /* instruction that makes a sum of pairs -> its low
                               half, others -> SLP_NONE; or NULL */
    uint8_t * copy;         /* instruction -> whether a register is copied for it, or
                               NULL if none are (see _copies) */
    char * fold;            /* value -> whether it is a NEG that is only made
                               as a part of FMAs, or NULL */
    int call;               /* whether it is a whole call that is estimated */
    slong loop;             /* the beginning of the innermost loop around what
                               is looked at, or -1 */
    /* a Z64 add, which the control of loops and ifs is made of, and the load
       and store of a register, for each kind of value */
    const slp_op_cost_struct * step, * load[NR_KINDS], * store[NR_KINDS];
    /* the sets of units that the program needs, and the groups: nr units, and
       the sets (a bit each) that lie in them */
    int nr_set, nr_group;
    uint32_t set[MAX_SETS];
    struct { uint32_t units, sets; int nr; } group[MAX_GROUPS];
}
slp_cost_struct;

/* The cost of op, on floats of fl bits, or on Z64 if fl is 0, and on several
 * lanes if vec is not 0. */
static const slp_op_cost_struct *
_op_cost(const slp_cost_struct * o, slp_op_t op, int fl, int vec)
{
    const slp_machine_struct * mach = o->mach;
    int k = (fl == 0) ? 0 : (fl == 32) ? 1 : 2;

    if (vec && fl == 0 && mach->vcost64 != NULL && mach->vcost64[op].nr != 0 && _slp_ctx_limb(o->p->ctx) == 64)
        return mach->vcost64 + op;
    if (vec && mach->vcost != NULL && mach->vcost[op][k].nr != 0)
        return mach->vcost[op] + k;
    return (mach->cost[op][k].nr != 0) ? mach->cost[op] + k : mach->rest + k;
}

/* As _op_cost, of an op with flags (SLP_INS_...) on what o is for. */
static const slp_op_cost_struct *
_flagged_cost(const slp_cost_struct * o, slp_op_t op, unsigned flags, int fl, int vec)
{
    if (fl != 0 && (op == SLP_OP_MIN || op == SLP_OP_MAX) && o->mach->minmax[vec].nr != 0
            && (flags & (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS)) == (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS))
        return o->mach->minmax + vec;
    return _op_cost(o, op, fl, vec);
}

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* As _flagged_cost, of op in place of that of ins, which loads or stores the
 * same elements if it does. */
static const slp_op_cost_struct *
_cost_as(const slp_cost_struct * o, slp_op_t op, slp_ins_srcptr ins, int fl, int vec)
{
    int k = _slp_narrow_op(op), sz;

    if (vec && fl == 0 && k >= 0 && o->mach->narrow != NULL)
    {
        sz = _slp_elem_size(o->p, _slots(o->p, ins)[ins->nr_in]);
        if (sz < 4 && o->mach->narrow[k][sz == 1].nr != 0)
            return o->mach->narrow[k] + (sz == 1);
    }
    return _flagged_cost(o, op, ins->flags, fl, vec);
}

/* Whether v of p is in a floating-point or vector register: a float, or any
 * value of several lanes. */
static int
_in_freg(slp_srcptr p, slp_val v)
{
    return (p->vals[v].type == SLP_MAIN && _slp_ctx_float(p->ctx)) || p->vals[v].lanes > 1;
}

/* The number of a set of units, MAX_SETS if it is not one of o. */
static int
_set_of(const slp_cost_struct * o, uint32_t units)
{
    int k;

    for (k = 0; k < o->nr_set; k++)
        if (o->set[k] == units)
            return k;
    return MAX_SETS;
}

/* Adds n of the ops of cost c. */
static void
_use(const slp_cost_struct * o, slp_cost_sum_struct * s, const slp_op_cost_struct * c, double n)
{
    s->use[_set_of(o, c->units)] += n * c->use;
    if (c->also != 0)
        s->use[_set_of(o, c->also)] += n * c->more;
}

/* The value that says of what ins is: an operand of a compare, an EXTRACT or
 * an ANY (CARRYs of several lanes are in the registers of MAIN), else what it
 * makes. */
static slp_val
_ins_val(const slp_cost_struct * o, slp_ins_srcptr ins)
{
    return (ins->nr_out != 0 && ins->op != SLP_OP_EXTRACT && ins->op != SLP_OP_ANY && ins->op != SLP_OP_EQ
            && ins->op != SLP_OP_NE && ins->op != SLP_OP_LT && ins->op != SLP_OP_LE) ? ins->out0 : _slots(o->p, ins)[0];
}

/* The cost of instruction ins, not a control op, of the program. */
static const slp_op_cost_struct *
_ins_cost(const slp_cost_struct * o, slp_ins_srcptr ins)
{
    slp_val v = _ins_val(o, ins);

    if (o->own != NULL && o->own[ins - o->p->ins] != NULL)
        return o->own[ins - o->p->ins];
    return _cost_as(o, (slp_op_t) ins->op, ins, _in_freg(o->p, v) ? o->fl : 0, o->p->vals[v].lanes > 1);
}

/* Whether ins computes with words, and does not load or store. */
static int
_on_words(const slp_cost_struct * o, slp_ins_srcptr ins)
{
    slp_val v = _ins_val(o, ins);

    return _slp_op_index(ins->op) < 0 && !_in_freg(o->p, v) && o->p->vals[v].lanes == 1;
}

/* Has instruction ix take nr of the c->nr instructions of the op of cost c, and
 * its result be there after latency cycles. */
static void
_set_own(slp_cost_struct * o, slong ix, const slp_op_cost_struct * c, int nr, int latency, slp_arena_ptr a)
{
    slp_op_cost_struct * r = _slp_arena_alloc(a, sizeof(slp_op_cost_struct));
    slong k;

    if (o->own == NULL)
    {
        o->own = _slp_arena_alloc(a, o->p->nr_ins * sizeof(slp_op_cost_struct *));
        for (k = 0; k < o->p->nr_ins; k++)
            o->own[k] = NULL;
    }
    if (o->early != NULL)
        o->early[ix] = 0;
    r->nr = (uint8_t) nr;
    r->use = (uint8_t) ((c->use * nr + c->nr - 1) / c->nr);
    r->latency = (uint8_t) latency;
    r->units = c->units;
    r->also = c->also;
    r->more = (uint8_t) ((c->more * nr + c->nr - 1) / c->nr);
    o->own[ix] = r;
}

/* Sets o->own for ADCs and SBBs.  The table has what an ADC takes for any operands and carry in:
 * two sums, and the carry out by two compares and an op, or as with AVX-512, by
 * two ops for any.  What is carried from one iteration of a sum to the next is often
 * the sum alone, which does not wait for the carry out. */
static void
_carries(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    char * used = NULL;
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const slp_op_cost_struct * c;
        slp_val x, y;
        int kind, out, nr, add;

        if ((ins->op != SLP_OP_ADC && ins->op != SLP_OP_SBB) || p->vals[ins->out0].lanes == 1)
            continue;

        if (used == NULL)
        {
            used = _slp_arena_alloc(a, p->nr_vals);
            memset(used, 0, p->nr_vals);
            o->early = _slp_arena_alloc(a, p->nr_ins);
            memset(o->early, 0, p->nr_ins);
            for (k = 0; k < p->nr_ins; k++)
            {
                const uint32_t * s = _slots(p, p->ins + k);
                slong j;

                for (j = 0; j < p->ins[k].nr_in; j++)
                    if (s[j] != SLP_NONE)
                        used[s[j]] = 1;
            }
        }

        c = _op_cost(o, (slp_op_t) ins->op, o->fl, 1);
        if (c->nr < 4)
            continue;
        kind = _slp_carry_kind(&x, &y, p, ins);
        out = !used[ins->out0 + 1] ? 0
            : (kind == SLP_CARRY_ANY || c->nr == 4) ? c->nr - 2 : (c->nr - 3) / 2;
        add = (kind == SLP_CARRY_NONE || kind == SLP_CARRY_ZERO) ? 1 : 2;
        nr = out + add;
        _set_own(o, ix, c, nr, FLINT_MIN(c->latency, nr), a);
        o->early[ix] = (uint8_t) FLINT_MIN(add * _op_cost(o, SLP_OP_ADD, o->fl, 1)->latency, o->own[ix]->latency);
    }
}

/* Sets o->own for compares that SELs do without. */
static void
_top_bits(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint8_t * top;
    slong ix;

    if (!o->mach->signs || p->nr_ins == 0 || _slp_ctx_limb(p->ctx) != 64)
        return;
    top = _slp_arena_alloc(a, p->nr_ins);
    if (_slp_top_tests(top, p))
        for (ix = 0; ix < p->nr_ins; ix++)
            if (top[ix])
                _set_own(o, ix, _ins_cost(o, p->ins + ix), 0, 0, a);
}

/* Sets o->own for products of halves of limbs of 64 bits, and the ANDs that these do
 * without. */
static void
_half_products(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint8_t * half;
    slong ix;

    if (o->mach->half.nr == 0 || p->nr_ins == 0 || _slp_ctx_limb(p->ctx) != 64)
        return;
    half = _slp_arena_alloc(a, p->nr_ins);
    if (_slp_half_products(half, p))
        for (ix = 0; ix < p->nr_ins; ix++)
        {
            if (half[ix] == 1)
                _set_own(o, ix, &o->mach->half, o->mach->half.nr, o->mach->half.latency, a);
            else if (half[ix] == 2)
                _set_own(o, ix, _ins_cost(o, p->ins + ix), 0, 0, a);
        }
}

/* What a value of a pair is needed as: one vector (JOINED), and as a half of
 * numbers of 64 bits in two vectors (APART). */
enum { JOINED = 1, APART = 2 };

/* Sets o->own for ops on pairs (after _carries, whose ADCs may be part of
 * them), as the x86-64 back end makes them.  Of a MULFULL as the table has it,
 * 8 instructions, two are the products, two move the odd lanes of the operands,
 * and two join either half; those not needed are not made.
 * (What joins the values that a loop carries or leaves is not counted.) */
static void
_pairs(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slp_pairs_struct x;
    uint8_t * need;
    slp_val * high;
    slong ix, k;

    if (!o->mach->pairs || _slp_ctx_limb(p->ctx) != 32 || !_slp_pairs(&x, p, a))
        return;

    o->pair_lo = _slp_arena_alloc(a, p->nr_ins * sizeof(slp_val));
    for (ix = 0; ix < p->nr_ins; ix++)
        o->pair_lo[ix] = (x.op[ix].kind == SLP_PAIR_SUM) ? x.lo[p->ins[ix].out0] : SLP_NONE;

    need = _slp_arena_alloc(a, p->nr_vals);
    memset(need, 0, p->nr_vals);
    /* (a high half to each low one) */
    high = _slp_arena_alloc(a, p->nr_vals * sizeof(slp_val));
    for (k = 0; k < p->nr_vals; k++)
        high[k] = SLP_NONE;
    for (k = 0; k < p->nr_vals; k++)
        if (x.lo[k] != SLP_NONE)
            high[x.lo[k]] = (slp_val) k;

#define NEED_PAIR(l, h) \
    do { \
        if (x.lo[h] == (l)) need[h] |= APART; \
        else need[l] |= JOINED, need[h] |= JOINED; \
    } while (0)

    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        const slp_pair_op_struct * y = x.op + ix;
        slp_val r = ins->out0;
        const slp_op_cost_struct * c;
        int vec = (ins->op > SLP_OP_FI && r != SLP_NONE && p->vals[r].lanes > 1 && p->vals[r].type == SLP_MAIN);

        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_LOOP_BEGIN)
        {
            int end = (ins->op == SLP_OP_LOOP_END);
            slp_val in = end ? s[ins->nr_in] + 1 : r + 1;
            slong nr = ins->nr_in - !end;

            if (!end)
            {
                if (s[0] != SLP_NONE)
                    need[s[0]] |= JOINED;
                s++;
            }
            for (k = 0; k < nr; k++)
                if (x.next[in + k] != SLP_NONE)
                    NEED_PAIR(s[k], s[x.next[in + k] - in]);
                else if (x.lo[in + k] == SLP_NONE)
                    need[s[k]] |= JOINED;
            continue;
        }

        if (vec && y->kind == SLP_PAIR_SKIP)
        {
            _set_own(o, ix, _op_cost(o, SLP_OP_ADD, 0, 1), 0, 0, a);
            continue;
        }
        if (vec && y->kind == SLP_PAIR_SUM)
        {
            int nr = 2, join;

            c = _op_cost(o, SLP_OP_ADD, 0, 1);
            for (k = 0; k < 2; k++)
            {
                const slp_val * v = k ? y->b : y->a;

                NEED_PAIR(v[0], v[1]);
                if (x.lo[v[1]] != v[0] && !_slp_zero_lanes(p, v[0]))
                    nr += 2;
            }
            join = (need[r] & JOINED) + (need[x.lo[r]] & JOINED);
            _set_own(o, ix, c, nr + 2 * join, c->latency * (1 + (nr > 2) + 2 * (join != 0)), a);
            continue;
        }
        if (vec && y->kind == SLP_PAIR_MIN && (need[r] & APART))
        {
            /* (that SUB twice, on numbers) */
            c = _op_cost(o, SLP_OP_MIN, 0, 1);
            _set_own(o, ix, c, 4 * c->nr + (need[r] & JOINED), 2 * c->latency, a);
            need[y->a[1]] |= APART;
            if (!(need[r] & JOINED))
                continue;
        }
        if (vec && y->kind == SLP_PAIR_SHIFT && x.nr_mul[r] == x.nr_use[r])
        {
            c = _op_cost(o, SLP_OP_DIV_2EXP, 0, 1);
            _set_own(o, ix, c, 2 * c->nr, c->latency, a);
            NEED_PAIR(y->a[0], y->a[1]);
            continue;
        }
        if (vec && need[r] == 0 && (ins->op == SLP_OP_SUB || ins->op == SLP_OP_MUL_2EXP || ins->op == SLP_OP_DIV_2EXP))
        {
            /* (a part of one of the above) */
            _set_own(o, ix, _op_cost(o, (slp_op_t) ins->op, 0, 1), 0, 0, a);
            continue;
        }
        if (vec && (ins->op == SLP_OP_MULFULL || ins->op == SLP_OP_MULHI))
        {
            slp_val hi = r + (ins->op == SLP_OP_MULFULL);
            int nr = 2, join = (need[hi] & JOINED) + (hi != r && (need[r] & JOINED)), moved = 0;

            for (k = 0; k < 1 + (s[0] != s[1]); k++)
            {
                slp_val v = s[k];
                slong by = (p->vals[v].kind == SLP_VAL_INS) ? (slong) p->vals[v].aux : -1;

                if (by >= 0 && p->ins[by].op == SLP_OP_BROADCAST)
                    need[v] |= JOINED;
                else if (high[v] != SLP_NONE)
                    need[high[v]] |= APART;
                else if (by >= 0 && x.op[by].kind == SLP_PAIR_SHIFT && x.nr_mul[v] == x.nr_use[v])
                    ;
                else if (x.lo[v] != SLP_NONE && x.nr_mul[v] == x.nr_use[v])
                {
                    need[v] |= APART;
                    moved = 1;
                    nr += 2;
                }
                else
                {
                    need[v] |= JOINED;
                    moved = 1;
                    nr++;
                }
            }
            c = _op_cost(o, SLP_OP_MULFULL, 0, 1);
            k = c->latency - (c->nr == 8 ? 2 * (join == 0) + !moved : 0);
            _set_own(o, ix, c, (c->nr == 8) ? nr + 2 * join : c->nr, (int) FLINT_MAX(k, 1), a);
            continue;
        }

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE)
                need[s[k]] |= JOINED;
    }
#undef NEED_PAIR
}

/* Whether the last instruction that ins, on vectors, is made of can be under a mask,
 * where the lanes not in it are those of old. */
static int
_maskable(const slp_cost_struct * o, slp_ins_srcptr ins, slp_val old)
{
    switch (ins->op)
    {
        case SLP_OP_ADD: case SLP_OP_SUB: case SLP_OP_MUL: case SLP_OP_SQR:
        case SLP_OP_MIN: case SLP_OP_NEG:
            return 1;
        case SLP_OP_DIV: case SLP_OP_INV: case SLP_OP_ABS:
            return o->fl != 0;
        case SLP_OP_MULLO: case SLP_OP_AND: case SLP_OP_OR: case SLP_OP_XOR: case SLP_OP_NOT:
            return o->fl == 0;
        /* (of floats that may be NaNs, last is what makes them) */
        case SLP_OP_MAX:
            return o->fl == 0 || (ins->flags & (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS))
                                        == (SLP_INS_FINITE | SLP_INS_NO_SIGNED_ZEROS);
        /* (of floats, it writes where its addend was) */
        case SLP_OP_FMA:
            return o->fl == 0 || _slots(o->p, ins)[2] == old;
        case SLP_OP_MADD52LO: case SLP_OP_MADD52HI:
            return _slots(o->p, ins)[2] == old;
        default:
            return 0;
    }
}

/* Sets o->own for an op whose value only a SEL by BITS reads, in the same block, and
 * for the SEL, where the two are one op under a mask (as _slp_x86_fold makes them):
 * the SEL is taken to do it all, as that starts when the mask and the lanes to
 * keep are there too, and the op nothing. */
static void
_masked(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint8_t * nr_use = NULL;
    slong ix, k, top = 0;

    if (!o->mach->masks)
        return;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        const slp_op_cost_struct * c;
        slong jx;

        if (ins->op <= SLP_OP_FI)
            top = ix + 1;
        if (ins->op != SLP_OP_SEL || p->vals[ins->out0].lanes == 1 || p->vals[ins->out0].type != SLP_MAIN
                || p->vals[s[0]].kind != SLP_VAL_INS || p->ins[p->vals[s[0]].aux].op != SLP_OP_BITS
                || p->vals[s[1]].kind != SLP_VAL_INS)
            continue;

        /* (up to 2) */
        if (nr_use == NULL)
        {
            nr_use = _slp_arena_alloc(a, p->nr_vals);
            memset(nr_use, 0, p->nr_vals);
            for (jx = 0; jx < p->nr_ins; jx++)
                for (k = 0; k < p->ins[jx].nr_in; k++)
                {
                    slp_val v = _slots(p, p->ins + jx)[k];

                    if (v != SLP_NONE)
                        nr_use[v] = FLINT_MIN(nr_use[v] + 1, 2);
                }
        }

        jx = p->vals[s[1]].aux;
        if (jx < top || nr_use[s[1]] != 1 || (o->own != NULL && o->own[jx] != NULL)
                || !_maskable(o, p->ins + jx, s[2]))
            continue;
        c = _ins_cost(o, p->ins + jx);
        _set_own(o, ix, c, c->nr, c->latency, a);
        _set_own(o, jx, c, 0, 0, a);
    }
}

/* Sets o->own for SELs of vectors, not by BITS, of a or 0: ANDs of a mask and a. */
static void
_zero_arms(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong ix;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const slp_op_cost_struct * c;

        if (ins->op != SLP_OP_SEL || p->vals[ins->out0].lanes == 1 || !_slp_zero_lanes(p, ins->in[2])
                || (p->vals[ins->in[0]].kind == SLP_VAL_INS && p->ins[p->vals[ins->in[0]].aux].op == SLP_OP_BITS))
            continue;
        c = _op_cost(o, SLP_OP_AND, 0, 1);
        _set_own(o, ix, c, c->nr, c->latency, a);
    }
}

/* Sets o->own for INSERTs that make a vector at once (see _slp_gathers), and where limbs are
 * loaded into lanes: there is no move from a general register then. */
static void
_gathers(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint8_t * gather, * lane;
    slong ix;

    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_INSERT; ix++) ;
    if (!o->mach->gather || ix == p->nr_ins)
        return;
    gather = _slp_arena_alloc(a, p->nr_ins);
    lane = _slp_arena_alloc(a, p->nr_vals);
    _slp_gathers(gather, p, a);
    _slp_lane_loads(lane, p);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const slp_op_cost_struct * c, * move;
        slp_val x[64];
        int k, n, nr;

        if ((ins->op != SLP_OP_INSERT && ins->op != SLP_OP_BROADCAST) || p->vals[ins->out0].type != SLP_MAIN)
            continue;
        c = _ins_cost(o, ins);
        if (gather[ix] == SLP_GATHER_PART)
            _set_own(o, ix, c, 0, 0, a);
        else if (gather[ix] == SLP_GATHER_END)
        {
            /* (a move for each limb that is not loaded) */
            n = p->vals[ins->out0].lanes;
            _slp_gather_lanes(x, p, ix);
            for (k = nr = 0; o->fl == 0 && k < n; k++)
                nr += !lane[x[k]] && p->vals[x[k]].kind != SLP_VAL_CONST;
            c = _op_cost(o, SLP_OP_PERM, o->fl, 1);
            move = _op_cost(o, SLP_OP_BROADCAST, o->fl, 1);
            _set_own(o, ix, c, (n - 1 + nr) * c->nr, c->latency + 1 + (nr != 0) * move->latency, a);
        }
        else if (lane[ins->in[ins->op == SLP_OP_INSERT]] && c->nr > 1)
            _set_own(o, ix, c, c->nr - 1, c->latency, a);
    }
}

/* Whether v is a vector that a LOAD makes of elements of 16 bits or less. */
static int
_narrow_load(slp_srcptr p, slp_val v)
{
    slp_ins_srcptr ins = p->ins + p->vals[v].aux;

    return p->vals[v].kind == SLP_VAL_INS && p->vals[v].lanes > 1 && ins->op == SLP_OP_LOAD
        && _slp_elem_size(p, _slots(p, ins)[1]) < 4;
}

/* Sets o->own for vectors loaded from elements of 16 bits or less that only
 * products of two of them read, if the machine has these: elements of 16 bits as of
 * 32, and of 8 as of 16. */
static void
_halves(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    char * other;
    slong ix, k;

    if (!o->mach->halves || o->mach->narrow == NULL || o->fl != 0)
        return;
    for (ix = 0; ix < p->nr_ins && !(p->ins[ix].op == SLP_OP_LOAD && _narrow_load(p, p->ins[ix].out0)); ix++) ;
    if (ix == p->nr_ins)
        return;

    other = _slp_arena_alloc(a, p->nr_vals);
    memset(other, 0, p->nr_vals);
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);
        slp_op_t op = (slp_op_t) p->ins[ix].op;
        int sqr = (op == SLP_OP_SQR);

        k = 0;
        if ((sqr || op == SLP_OP_MUL || op == SLP_OP_MULLO || op == SLP_OP_FMA)
                && _narrow_load(p, s[0]) && _narrow_load(p, s[!sqr]))
            k = 2 - sqr;
        for (; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE)
                other[s[k]] = 1;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOAD && _narrow_load(p, p->ins[ix].out0) && !other[p->ins[ix].out0])
        {
            const slp_op_cost_struct * c = _op_cost(o, SLP_OP_LOAD, 0, 1);

            if (_slp_elem_size(p, _slots(p, p->ins + ix)[1]) == 1 && o->mach->narrow[0][0].nr != 0)
                c = o->mach->narrow[0];
            _set_own(o, ix, c, c->nr, c->latency, a);
        }
}

/* Adds the sets of units of an op of cost c to those of o. */
static void
_add_sets(slp_cost_struct * o, const slp_op_cost_struct * c)
{
    if (o->nr_set < MAX_SETS && _set_of(o, c->units) == MAX_SETS)
        o->set[o->nr_set++] = c->units;
    if (c->also != 0 && o->nr_set < MAX_SETS && _set_of(o, c->also) == MAX_SETS)
        o->set[o->nr_set++] = c->also;
}

/* Sets the sets of units that the program needs, also if on vectors where vec
 * is not 0, and their groups. */
static void
_units(slp_cost_struct * o, int vec)
{
    slong ix;
    int i, j, k;

    o->step = _op_cost(o, SLP_OP_ADD, 0, 0);
    for (k = 0; k < NR_KINDS; k++)
    {
        o->load[k] = _op_cost(o, SLP_OP_LOAD, (k == KIND_WORD) ? 0 : o->fl, k == KIND_VEC);
        o->store[k] = _op_cost(o, SLP_OP_STORE, (k == KIND_WORD) ? 0 : o->fl, k == KIND_VEC);
    }
    o->nr_set = 0;
    _add_sets(o, o->step);
    for (k = 0; k < NR_KINDS; k++)
    {
        _add_sets(o, o->load[k]);
        _add_sets(o, o->store[k]);
    }
    for (ix = 0; ix < o->p->nr_ins; ix++)
        if (o->p->ins[ix].op > SLP_OP_FI && o->p->ins[ix].op != SLP_OP_ASSUME)
        {
            _add_sets(o, _ins_cost(o, o->p->ins + ix));
            if (vec)
                _add_sets(o, _cost_as(o, (slp_op_t) o->p->ins[ix].op, o->p->ins + ix, o->fl, 1));
            if (vec && o->p->ins[ix].op == SLP_OP_STORE)
                _add_sets(o, _cost_as(o, SLP_OP_STORE_IF, o->p->ins + ix, o->fl, 1));
            /* (and what was there) */
            if (vec && o->p->ins[ix].op == SLP_OP_STORE)
                _add_sets(o, _cost_as(o, SLP_OP_LOAD, o->p->ins + ix, o->fl, 1));
        }
    if (vec)
        _add_sets(o, _op_cost(o, SLP_OP_SEL, o->fl, 1));

    for (i = 0; i < o->nr_set; i++)
        o->group[i].units = o->set[i];
    o->nr_group = o->nr_set;
    for (i = 0; i < o->nr_group; i++)
        for (j = 0; j < o->nr_set; j++)
        {
            uint32_t u = o->group[i].units | o->set[j];

            if (!(o->group[i].units & o->set[j]))
                continue;
            for (k = 0; k < o->nr_group && o->group[k].units != u; k++)
                ;
            if (k == o->nr_group && k < MAX_GROUPS)
                o->group[o->nr_group++].units = u;
        }
    for (i = 0; i < o->nr_group; i++)
    {
        o->group[i].nr = 0;
        for (k = 0; k < 32; k++)
            o->group[i].nr += (o->group[i].units >> k) & 1;
        o->group[i].sets = 0;
        for (j = 0; j < o->nr_set; j++)
            if (!(o->set[j] & ~o->group[i].units))
                o->group[i].sets |= UINT32_C(1) << j;
    }
}

static void
_match(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong * stack = _slp_arena_alloc(a, FLINT_MAX(p->nr_ins, 1) * sizeof(slong));
    slong ix, depth = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
        switch (p->ins[ix].op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                stack[depth++] = ix;
                break;
            case SLP_OP_ELSE:
                o->match[stack[depth - 1]] = ix;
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

/* Sets o->fold. */
static void
_folded(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong ix, k;

    o->fold = _slp_arena_alloc(a, FLINT_MAX(p->nr_vals, 1));
    memset(o->fold, 0, FLINT_MAX(p->nr_vals, 1));
    if (o->fl == 0)
        return;
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_NEG && p->vals[p->ins[ix].out0].type == SLP_MAIN)
            o->fold[p->ins[ix].out0] = 1;
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op != SLP_OP_FMA)
            for (k = 0; k < p->ins[ix].nr_in; k++)
            {
                slp_val v = _slots(p, p->ins + ix)[k];

                if (v != SLP_NONE)
                    o->fold[v] = 0;
            }
}

/* The value whose register is read where v is. */
static slp_val
_reg_of(const slp_cost_struct * o, slp_val v)
{
    return o->fold[v] ? _slots(o->p, o->p->ins + o->p->vals[v].aux)[0] : v;
}

/* The kind of v of p, which is not a CARRY of one lane. */
static int
_kind(const slp_cost_struct * o, slp_val v)
{
    slp_val_info_srcptr info = o->p->vals + v;

    return (info->lanes > 1) ? KIND_VEC : (o->fl != 0 && info->type == SLP_MAIN) ? KIND_FLOAT : KIND_WORD;
}

#define MAX_REGS 64

/* The registers, vector ones (file 0) and general ones (1), as the program
 * goes on. */
typedef struct
{
    slong * start, * last;  /* from where to where a value is live */
    slong * wrap;           /* how far into the loop at whose end this is, it is
                               used first */
    slong * use, * next;    /* the instructions using value v, in order, those
                               not done yet from next[v] to end[v] */
    slong * end;
    slong * pin;            /* the last instruction that v was put in a register
                               for */
    uint8_t * file;         /* 1 + the file that v is in, or 0 if in none that
                               is looked at */
    uint8_t * in_reg;       /* k + 1 if v is in register k, or 0 */
    uint8_t * in_mem;
    struct
    {
        slp_val reg[MAX_REGS];
        slong when[MAX_REGS];   /* when it is used next (see _next_use) */
        int nr, most;           /* registers that hold a value, and in all */
    }
    of[2];
}
slp_file_struct;

/* When v is used next, after instruction ix, or -1 if it is not. */
static slong
_next_use(slp_file_struct * f, slp_val v, slong ix)
{
    while (f->next[v] < f->end[v] && f->use[f->next[v]] <= ix)
        f->next[v]++;
    if (f->next[v] < f->end[v])
        return f->use[f->next[v]];
    return (f->last[v] > ix) ? f->last[v] + 1 + f->wrap[v] : -1;
}

/* Puts v in a register for instruction ix, in place of the value that is used
 * last of those that ix has no need of. */
static void
_put(slp_cost_struct * o, slp_file_struct * f, slp_val v, slong ix)
{
    int i = f->file[v] - 1, k, best = -1;
    slp_val * reg = f->of[i].reg;
    slong * at = f->of[i].when, when = -1;

    f->pin[v] = ix;
    if (f->in_reg[v])
    {
        at[f->in_reg[v] - 1] = _next_use(f, v, ix);
        return;
    }
    if (f->of[i].nr < f->of[i].most)
        best = f->of[i].nr++;
    else
    {
        for (k = 0; k < f->of[i].nr; k++)
        {
            slong t = at[k];

            if (t >= 0 && t <= when)
                continue;
            if (f->pin[reg[k]] == ix)
                continue;
            if (t < 0 || t > when)
            {
                best = k;
                when = t;
            }
            if (t < 0)
                break;
        }
        /* (more operands than registers) */
        if (best < 0)
            return;
        f->in_reg[reg[best]] = 0;
        if (when >= 0 && !f->in_mem[reg[best]])
        {
            o->moved[2 * NR_KINDS * ix + NR_KINDS + _kind(o, reg[best])]++;
            f->in_mem[reg[best]] = 1;
        }
    }
    reg[best] = v;
    at[best] = _next_use(f, v, ix);
    f->in_reg[v] = (uint8_t) (best + 1);
}

/* Sets file[v] for each value v (see slp_file_struct).  Words are in general
 * registers, but for constants, which are mostly parts of instructions, CARRYs,
 * which are mostly flags, and what only makes addresses, which loops do by
 * pointers. */
static void
_files(const slp_cost_struct * o, uint8_t * file)
{
    slp_srcptr p = o->p;
    slong ix, k;

    for (k = 0; k < p->nr_vals; k++)
    {
        slp_val_info_srcptr v = p->vals + k;

        file[k] = (v->lanes > 1 || (o->fl != 0 && v->type == SLP_MAIN)) ? 1
            : (v->type == SLP_MAIN && v->kind != SLP_VAL_CONST) ? 2 : 0;
    }
    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int addr = _slp_op_index(ins->op);

        /* (the trip count of a loop too is counted down with the pointers) */
        if (ins->op == SLP_OP_LOOP_BEGIN)
            addr = 0;
        /* (what makes a part of an address, that is seen by now) */
        else if (ins->op > SLP_OP_FI && ins->nr_out == 1 && p->vals[ins->out0].type == SLP_Z64
                && p->vals[ins->out0].lanes <= 1 && file[ins->out0] == 0 && addr < 0)
            continue;
        for (k = 0; k < ins->nr_in; k++)
            if (k != addr && s[k] != SLP_NONE && file[s[k]] == 0 && p->vals[s[k]].type == SLP_Z64
                    && p->vals[s[k]].kind != SLP_VAL_CONST)
                file[s[k]] = 2;
    }
}

/* Sets o->moved, o->back and o->at.  A value is live from where it is made to
 * its last use, or to the end of the outermost loop with a use of it in which
 * it is not made; a constant, only in loops (elsewhere it is made where it is
 * used), and it is not stored.  A value that was in a register where a loop
 * begins, and is not at its end, is loaded there.
 *
 * Only the files are gone through that are too small. */
static void
_pressure(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong n = p->nr_ins, nv = p->nr_vals, ix, k, j, depth = 0, nr_use = 0;
    slong * loop, * diff[2];
    slp_val ** held;
    int * nr_held, i, over[2];
    slp_file_struct f;

    o->moved = NULL;
    f.start = _slp_arena_alloc(a, (6 * nv + 4 * n + 4) * sizeof(slong));
    f.last = f.start + nv;
    f.wrap = f.last + nv;
    f.next = f.wrap + nv;
    f.end = f.next + nv;
    f.pin = f.end + nv;
    loop = f.pin + nv;
    diff[0] = loop + n + 1;
    diff[1] = diff[0] + n + 1;
    o->at = diff[1] + n + 1;
    f.file = _slp_arena_alloc(a, nv + 1);
    _files(o, f.file);
    f.of[0].nr = f.of[1].nr = 0;
    f.of[0].most = FLINT_MIN(o->mach->nr_fregs, MAX_REGS);
    f.of[1].most = FLINT_MIN(o->mach->nr_regs, MAX_REGS);

    for (k = 0; k < nv; k++)
    {
        f.start[k] = (p->vals[k].kind == SLP_VAL_CONST) ? -1 : 0;
        f.last[k] = f.pin[k] = -1;
        f.wrap[k] = f.end[k] = 0;
    }
    for (ix = 0; ix <= n; ix++)
        diff[0][ix] = diff[1][ix] = 0;

    for (ix = 0; ix < n; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        o->at[ix] = nr_use;
        nr_use += ins->nr_in;
        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
            depth--;
        for (k = 0; k < ins->nr_in; k++)
        {
            slp_val v = s[k];
            slong to = ix, wrap = 0;

            if (v == SLP_NONE || f.file[v] == 0 || (ins->nr_out != 0 && o->fold[ins->out0]))
                continue;
            v = _reg_of(o, v);
            if (p->vals[v].kind == SLP_VAL_CONST)
            {
                if (depth == 0)
                    continue;
                if (f.start[v] < 0)
                    f.start[v] = loop[0];
            }
            for (j = 0; j < depth; j++)
                if (loop[j] >= f.start[v])
                {
                    to = o->match[loop[j]];
                    wrap = ix - loop[j];
                    break;
                }
            if (to > f.last[v])
            {
                f.last[v] = to;
                f.wrap[v] = wrap;
            }
            f.end[v]++;
        }
        for (k = 0; k < ins->nr_out; k++)
            f.start[ins->out0 + k] = ix + 1;
        if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
            loop[depth++] = ix;
    }

    for (k = 0; k < nv; k++)
        if (f.file[k] != 0 && f.last[k] >= 0 && f.last[k] >= f.start[k])
        {
            diff[f.file[k] - 1][f.start[k]]++;
            diff[f.file[k] - 1][f.last[k] + 1]--;
        }
    /* (live at ix: what it reads, or passes on) */
    for (i = 0; i < 2; i++)
    {
        slong live = 0, most = 0;

        for (ix = 0; ix < n; ix++)
        {
            live += diff[i][ix];
            most = FLINT_MAX(most, live);
        }
        over[i] = (most > f.of[i].most);
    }
    if (!over[0] && !over[1])
        return;
    for (k = 0; k < nv; k++)
        if (f.file[k] != 0 && !over[f.file[k] - 1])
            f.file[k] = 0;

    o->moved = _slp_arena_alloc(a, 2 * NR_KINDS * n * sizeof(int));
    memset(o->moved, 0, 2 * NR_KINDS * n * sizeof(int));
    o->back = _slp_arena_alloc(a, nr_use + 2 * nv + 1);
    memset(o->back, 0, nr_use + 2 * nv + 1);
    f.in_reg = o->back + nr_use;
    f.in_mem = f.in_reg + nv;
    f.use = _slp_arena_alloc(a, (nr_use + 1) * sizeof(slong));
    held = _slp_arena_alloc(a, (n + 1) * sizeof(slp_val *));
    nr_held = _slp_arena_alloc(a, (n + 1) * sizeof(int));

    for (k = 0, j = 0; k < nv; k++)
    {
        f.next[k] = j;
        j += f.end[k];
        f.end[k] = f.next[k];
    }
    for (ix = 0; ix < n; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE && f.file[s[k]] != 0 && !(ins->nr_out != 0 && o->fold[ins->out0]))
            {
                slp_val v = _reg_of(o, s[k]);

                if (p->vals[v].kind != SLP_VAL_CONST || f.last[v] >= ix)
                    f.use[f.end[v]++] = ix;
            }
    }

    /* the arguments, as far as there is room */
    for (k = 0; k < nv; k++)
        if (p->vals[k].kind == SLP_VAL_ARG && f.file[k] != 0 && f.last[k] >= 0)
        {
            if (f.of[f.file[k] - 1].nr < f.of[f.file[k] - 1].most)
                _put(o, &f, k, -1);
            else
                f.in_mem[k] = 1;
        }

    for (depth = 0, ix = 0; ix < n; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int * moved = o->moved + 2 * NR_KINDS * ix;
        int begin = (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN);

        if (ins->nr_out != 0 && o->fold[ins->out0])
            continue;
        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE && f.file[s[k]] != 0)
            {
                slp_val v = _reg_of(o, s[k]);
                int cst = (p->vals[v].kind == SLP_VAL_CONST);

                if (cst && (f.start[v] < 0 || ix < f.start[v] || ix > f.last[v]))
                    continue;
                if (!f.in_reg[v])
                {
                    moved[_kind(o, v)]++;
                    o->back[o->at[ix] + k] = !cst;
                }
                _put(o, &f, v, ix);
            }
        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
        {
            depth--;
            for (k = 0; k < nr_held[depth]; k++)
            {
                slp_val v = held[depth][k];

                if (f.last[v] >= ix && !f.in_reg[v])
                    moved[_kind(o, v)]++;
            }
        }
        if (begin)
        {
            /* (constants are in none but the first file) */
            if (depth == 0)
                for (k = 0; k < nv && f.of[0].nr < f.of[0].most; k++)
                    if (p->vals[k].kind == SLP_VAL_CONST && f.file[k] != 0 && f.start[k] == ix && f.last[k] >= 0)
                        _put(o, &f, k, ix);
            held[depth] = _slp_arena_alloc(a, (f.of[0].nr + f.of[1].nr + 1) * sizeof(slp_val));
            memcpy(held[depth], f.of[0].reg, f.of[0].nr * sizeof(slp_val));
            memcpy(held[depth] + f.of[0].nr, f.of[1].reg, f.of[1].nr * sizeof(slp_val));
            nr_held[depth++] = f.of[0].nr + f.of[1].nr;
        }
        /* (its results may take the registers of what it reads last) */
        for (k = 0; k < ins->nr_out; k++)
        {
            slp_val v = ins->out0 + k;

            if (f.file[v] != 0 && f.last[v] >= f.start[v])
                _put(o, &f, v, ix);
        }
    }
}

static double
_cycles(const slp_cost_struct * o, const slp_cost_sum_struct * s)
{
    double t = FLINT_MAX(s->nr / o->mach->issue, s->jumps) + s->lost + s->enter;
    uint32_t mul = o->mach->cost[SLP_OP_MUL][0].units;
    int i, k;

    for (i = 0; i < o->nr_group; i++)
    {
        double u = 0;

        for (k = 0; k < o->nr_set; k++)
            if (o->group[i].sets >> k & 1)
                u += s->use[k] * ((o->set[k] == mul && o->group[i].units != mul) ? 1 + o->mach->crowd : 1);
        u /= o->group[i].nr;
        if (!(o->step->units & ~o->group[i].units))
            u += s->enter;
        t = FLINT_MAX(t, u);
    }
    return t;
}

/* Adds c times what x takes to s, but for its end. */
static void
_add(slp_cost_sum_struct * s, const slp_cost_sum_struct * x, double c)
{
    int k;

    s->nr += c * x->nr;
    s->words += c * x->words;
    s->lost += c * x->lost;
    s->enter += c * x->enter;
    s->jumps += c * x->jumps;
    for (k = 0; k < MAX_SETS; k++)
        s->use[k] += c * x->use[k];
}

/* The share of the time B of an iteration after which the next one starts, if
 * its instructions fill the window 1 / r times.  Instructions leave the window
 * in order, so that an iteration starts when the one r iterations before its
 * beginning has got there: with c = ceil(r), when that c before it has done
 * c - r of its work, and the one before that all.  If they start s B apart,
 *
 *     c s >= c - r,  (c + 1) s >= 1.
 *
 * (The work is taken to be spread evenly over the instructions.) */
static double
_overlap(double r)
{
    double c = (double) (slong) r;

    c += (c < r);
    return FLINT_MAX((c - r) / c, 1 / (c + 1));
}

/* That share for what s is of. */
static double
_share(const slp_machine_struct * mach, const slp_cost_sum_struct * s)
{
    double t = _overlap(mach->window / FLINT_MAX(s->nr, 1));

    if (mach->words != 0)
        t = FLINT_MAX(t, _overlap(mach->words / FLINT_MAX(s->words, 1)));
    return t;
}

/* When the last of the operands s of instruction ix is there. */
static double
_latest(const slp_cost_struct * o, slong ix, const uint32_t * s, slong nr)
{
    double t = 0;
    slong k;

    for (k = 0; k < nr; k++)
        if (s[k] != SLP_NONE)
        {
            double u = o->time[s[k]];

            if (o->moved != NULL && o->back[o->at[ix] + k])
            {
                int i = _kind(o, s[k]);

                u += o->store[i]->latency + o->load[i]->latency;
            }
            t = FLINT_MAX(t, u);
        }
    return t;
}

/* Adds the loads and stores before instruction ix for want of registers. */
static void
_moves(const slp_cost_struct * o, slp_cost_sum_struct * s, slong ix)
{
    int k;

    for (k = 0; k < 2 * NR_KINDS && o->moved != NULL; k++)
    {
        int nr = o->moved[2 * NR_KINDS * ix + k];

        s->nr += nr;
        _use(o, s, (k < NR_KINDS) ? o->load[k] : o->store[k - NR_KINDS], nr);
    }
}

static void _range(slp_cost_struct * o, slong lo, slong hi, int depth, slp_cost_sum_struct * s);

/* The arrays that the loop at ix, but not a loop in it, loads from or stores to
 * at indices that change (32 at most): it has a pointer into each. */
static int
_pointers(const slp_cost_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    uint32_t arr[32];
    slong jx;
    int nr = 0, k;

    for (jx = ix + 1; jx < o->match[ix]; jx++)
    {
        slp_ins_srcptr ins = p->ins + jx;
        slp_val_info_srcptr v;
        const uint32_t * s = _slots(p, ins);
        int i = _slp_op_index(ins->op);

        if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
            jx = o->match[jx];
        if (i < 0)
            continue;
        v = p->vals + s[i];
        if (v->kind != SLP_VAL_INS || (slong) v->aux < ix)
            continue;
        for (k = 0; k < nr && arr[k] != s[ins->nr_in]; k++) ;
        if (k == nr && nr < 32)
            arr[nr++] = s[ins->nr_in];
    }
    return nr;
}

/* The pointers of the loop at ix, but not a loop in it, with one for each index that
 * changes into each array (128 at most), as where the lanes of vectors are loaded one
 * by one. */
static int
_pointers_at(const slp_cost_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    uint32_t arr[128], at[128];
    slong jx;
    int nr = 0, k;

    for (jx = ix + 1; jx < o->match[ix]; jx++)
    {
        slp_ins_srcptr ins = p->ins + jx;
        const uint32_t * s = _slots(p, ins);
        int i = _slp_op_index(ins->op);

        if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
            jx = o->match[jx];
        if (i < 0 || p->vals[s[i]].kind != SLP_VAL_INS || (slong) p->vals[s[i]].aux < ix)
            continue;
        for (k = 0; k < nr && !(arr[k] == s[ins->nr_in] && at[k] == s[i]); k++) ;
        if (k == nr && nr < 128)
        {
            arr[nr] = s[ins->nr_in];
            at[nr++] = s[i];
        }
    }
    return nr;
}

/* Whether there is a loop in the loop at ix. */
static int
_has_loop(const slp_cost_struct * o, slong ix)
{
    slong jx;

    for (jx = ix + 1; jx < o->match[ix]; jx++)
        if (o->p->ins[jx].op == SLP_OP_LOOP_BEGIN || o->p->ins[jx].op == SLP_OP_DO_BEGIN)
            return 1;
    return 0;
}

/* The loop beginning at ix, starting once all before it is done (as far as
 * iterations of a loop around it overlap, so do these). */
static void
_loop(slp_cost_struct * o, slong ix, int depth, slp_cost_sum_struct * s)
{
    slp_srcptr p = o->p;
    slp_ins_srcptr top = p->ins + ix, bot = p->ins + o->match[ix];
    int is_do = (top->op == SLP_OP_DO_BEGIN);
    const uint32_t * in = _slots(p, top), * next = _slots(p, bot) + is_do;
    slong nr = top->nr_in - !is_do, k;
    slp_val c = top->out0 + !is_do;
    slp_cost_sum_struct x[2];
    double trips = SLP_TRIPS, start = s->front, step = 1, body, prev, end, miss = 0, share;
    int pass, nr_pass = (depth < MAX_TWICE && nr != 0) ? 2 : 1;
    slong around = o->loop;

    if (!is_do && p->vals[in[0]].kind == SLP_VAL_CONST)
        trips = (double) (int64_t) p->cst64[p->vals[in[0]].aux];
    else if (!is_do && _slp_loop_expected(top) != 0)
        trips = _slp_loop_expected(top);
    if (trips <= 0)
        trips = 0;

    /* (all that is carried is taken to be there at once) */
    for (k = 0; k < top->nr_in; k++)
        if (p->vals[in[k]].kind != SLP_VAL_CONST)
            start = FLINT_MAX(start, o->time[in[k]]);
    for (k = 0; k < top->nr_out; k++)
        o->time[top->out0 + k] = start;

    o->loop = ix;
    for (pass = 0; pass < nr_pass; pass++)
    {
        memset(x + pass, 0, sizeof(slp_cost_sum_struct));
        x[pass].end = x[pass].front = start;
        _range(o, ix + 1, o->match[ix], depth + 1, x + pass);

        for (k = 0; k < nr; k++)
        {
            prev = o->time[c + k];
            if (pass == nr_pass - 1)
                step = FLINT_MAX(step, o->time[next[k]] - prev);
        }
        /* (all at once, as they may be passed around) */
        if (pass == 0 && nr_pass == 2)
        {
            double * t = o->time + bot->out0;

            for (k = 0; k < nr; k++)
                t[k] = o->time[next[k]];
            for (k = 0; k < nr; k++)
                o->time[c + k] = t[k];
        }
    }

    o->loop = around;
    if (around >= 0 && trips > o->mach->exits)
    {
        miss = o->mach->miss[0];
        s->lost += miss;
    }

    /* (the end of the loop is one instruction, a branch, for all copies of the body if it
       is unrolled later, but fewer iterations than copies are run one by one) */
    share = is_do ? 1 : _slp_unroll_copies(p, ix);
    share = (trips < share) ? 1 : 1 / share;
    /* (what goes before each run of a loop in a loop, and in a call before one that is
       unrolled, where it takes twice that, with the call) */
    if (!is_do && around >= 0)
        s->enter += o->mach->enter;
    else if (o->call && share < 1)
        s->enter += 2 * o->mach->enter;
    x[0].nr += share;
    x[0].words += share;
    x[0].jumps += share;
    _use(o, x, o->step, share);
    if (o->mach->pointers == 1)
    {
        int nr_ptr = _pointers(o, ix);

        /* (they are part of the loads and stores) */
        x[0].words += nr_ptr;
        _use(o, x, o->step, nr_ptr);
    }
    if (o->mach->pointers == 2)
    {
        double nr_ptr = is_do ? 0 : _pointers_at(o, ix) * share;

        x[0].nr += nr_ptr;
        x[0].words += nr_ptr;
        _use(o, x, o->step, nr_ptr);
    }
    if (o->mach->gather)
    {
        /* those that there are no general registers for: the count of the loop, and what a
           pointer from memory is loaded into, take two */
        int over = FLINT_MAX(_pointers_at(o, ix) + 2 - o->mach->nr_regs, 0);

        /* (each is loaded, and stored when it has moved on) */
        x[0].nr += 2 * over;
        _use(o, x, o->load[KIND_WORD], over);
        _use(o, x, o->store[KIND_WORD], over);
    }
    _moves(o, x, o->match[ix]);
    _moves(o, s, ix);
    body = x[0].end - start;
    step = FLINT_MAX(step, _cycles(o, x));
    step = FLINT_MAX(step, body * _share(o->mach, x));
    /* (x counts those of a loop in it as often as they run) */
    if (o->mach->body != 0 && x[0].nr > o->mach->body && !_has_loop(o, ix))
        step = FLINT_MAX(step, x[0].nr * o->mach->fetch);

    _add(s, x, trips);
    end = start;
    if (trips > 0)
    {
        end = start + (trips - 1) * step + FLINT_MAX(body, step);
        s->front = start + (trips - 1) * step + FLINT_MIN(step, body) + miss;
    }
    s->end = FLINT_MAX(s->end, end);
    for (k = 0; k < bot->nr_out; k++)
        o->time[bot->out0 + k] = end;
}

/* How often the then arm of an IF is run. */
static double
_prob(slp_ins_srcptr ins)
{
    return (ins->flags != 0) ? ins->flags / 256.0 : 0.5;
}

/* How often the branch of an IF is mispredicted. */
static double
_missed(const slp_cost_struct * o, slp_ins_srcptr ins)
{
    slp_val_info_srcptr c = o->p->vals + ins->in[0];

    if (o->loop >= 0 && (c->kind != SLP_VAL_INS || (slong) c->aux < o->loop))
        return 0;
    return (ins->flags != 0) ? FLINT_MIN(_prob(ins), 1 - _prob(ins)) : 0.25;
}

/* Adds to s what the instructions from lo to hi - 1 take. */
static void
_range(slp_cost_struct * o, slong lo, slong hi, int depth, slp_cost_sum_struct * s)
{
    slp_srcptr p = o->p;
    slong ix, k;

    for (ix = lo; ix < hi; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * in = _slots(p, ins);
        const slp_op_cost_struct * c;
        double t;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
            case SLP_OP_DO_BEGIN:
                _loop(o, ix, depth, s);
                ix = o->match[ix];
                continue;

            case SLP_OP_IF:
            {
                slong mid = o->match[ix], end = mid;
                slp_cost_sum_struct x;
                slp_val_info_srcptr v = p->vals + in[0];
                int any = (v->kind == SLP_VAL_INS && p->ins[v->aux].op == SLP_OP_ANY);
                double then = _prob(ins), end0 = s->end, front0 = s->front;
                int said = (ins->flags != 0);

                s->nr += 1;
                _use(o, s, o->step, 1);
                s->lost += any ? 0 : o->mach->branch;
                s->lost += _missed(o, ins) * o->mach->miss[any];

                memset(&x, 0, sizeof(x));
                x.end = s->end;
                x.front = s->front;
                _range(o, ix + 1, mid, depth, &x);
                _add(s, &x, then);
                if (p->ins[mid].op == SLP_OP_ELSE)
                {
                    slp_cost_sum_struct y = x;

                    memset(&x, 0, sizeof(x));
                    x.end = said ? end0 : y.end;
                    x.front = said ? front0 : y.front;
                    end = o->match[mid];
                    _range(o, mid + 1, end, depth, &x);
                    _add(s, &x, 1 - then);
                    if (said)
                    {
                        x.end = then * y.end + (1 - then) * x.end;
                        x.front = then * y.front + (1 - then) * x.front;
                    }
                }
                else if (said)
                {
                    x.end = then * x.end + (1 - then) * end0;
                    x.front = then * x.front + (1 - then) * front0;
                }
                s->end = x.end;
                s->front = x.front;
                for (k = 0; k < p->ins[end].nr_out; k++)
                {
                    t = o->time[_slots(p, p->ins + end)[k]];
                    if (end != mid)
                    {
                        double t0 = o->time[_slots(p, p->ins + mid)[k]];

                        t = said ? then * t0 + (1 - then) * t : FLINT_MAX(t, t0);
                    }
                    o->time[p->ins[end].out0 + k] = t;
                }
                ix = end;
                continue;
            }

            case SLP_OP_ASSUME:
            case SLP_OP_RETURN:
                continue;
            default:
                break;
        }

        if (ins->op == SLP_OP_NEG && o->fold[ins->out0])
        {
            o->time[ins->out0] = o->time[in[0]];
            continue;
        }

        c = _ins_cost(o, ins);
        s->nr += c->nr + (o->copy != NULL && o->copy[ix]);
        s->words += _on_words(o, ins) * c->nr;
        s->front += c->nr / (double) o->mach->issue;
        _use(o, s, c, 1);
        _moves(o, s, ix);
        t = _latest(o, ix, in, ins->nr_in) + c->latency;
        for (k = 0; k < ins->nr_out; k++)
            o->time[ins->out0 + k] = t;
        if (o->early != NULL && o->early[ix] != 0)
            o->time[ins->out0] = t - c->latency + o->early[ix];
        /* (a low sum made with this) */
        if (o->pair_lo != NULL && o->pair_lo[ix] != SLP_NONE)
            o->time[o->pair_lo[ix]] = t;
        s->end = FLINT_MAX(s->end, t);
    }
}

/* Whether ins writes the flags, on words (sums are by lea, and full products by
 * mulx). */
static int
_writes_flags(slp_srcptr p, slp_ins_srcptr ins)
{
    slong k;

    if (ins->nr_out == 0 || p->vals[ins->out0].lanes > 1)
        return 0;
    for (k = 0; k < ins->nr_out; k++)
        if (p->vals[ins->out0 + k].type == SLP_CARRY)
            return 1;
    return p->vals[ins->out0].type == SLP_MAIN && (ins->op == SLP_OP_SUB || ins->op == SLP_OP_MUL
            || ins->op == SLP_OP_MULLO || ins->op == SLP_OP_MIN || ins->op == SLP_OP_MAX);
}

/* Sets o->own for ops that give a condition that is to be kept, as other flags are
 * written before a SEL reads it: as where a few instances are worked on side by side by
 * scalars.  (Not over floats, whose conditions are masks, nor for carries that ADCs and SBBs read: chains of them are put one after
 * the other by instruction selection.) */
static void
_saved(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint32_t * def, * after;
    slong ix, k;

    if (o->mach->saved == 0 || o->fl != 0 || p->nr_ins == 0)
        return;

    /* by value, the instruction making it, or SLP_NONE; and by instruction, the first
       after it that writes flags, or the end of its straight run */
    def = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    after = _slp_arena_alloc(a, p->nr_ins * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
        def[k] = SLP_NONE;
    after[p->nr_ins - 1] = p->nr_ins;
    for (ix = p->nr_ins - 2; ix >= 0; ix--)
        after[ix] = _writes_flags(p, p->ins + ix + 1) ? (uint32_t) (ix + 1) : after[ix + 1];

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_val c;

        for (k = 0; k < ins->nr_out; k++)
            if (p->vals[ins->out0 + k].type == SLP_CARRY && _writes_flags(p, ins))
                def[ins->out0 + k] = ix;
        if (ins->op != SLP_OP_SEL)
            continue;
        c = _slots(p, ins)[0];
        if (def[c] != SLP_NONE && after[def[c]] < ix)
        {
            const slp_op_cost_struct * r = _ins_cost(o, p->ins + def[c]);

            if (r->nr != 0)
                _set_own(o, def[c], r, r->nr + o->mach->saved, r->latency + o->mach->saved - 1, a);
            def[c] = SLP_NONE;
        }
    }
}

/* Sets o->own for NOTs that only ASSUMEs use, which take nothing. */
static void
_facts(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint8_t * used = NULL;
    slong ix, k;

    for (ix = p->nr_ins - 1; ix >= 0; ix--)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op == SLP_OP_ASSUME && used == NULL)
        {
            /* (what comes after the last ASSUME is no use of such) */
            used = _slp_arena_alloc(a, p->nr_vals);
            memset(used, 0, p->nr_vals);
            for (k = 0; k < p->nr_ins; k++)
            {
                slp_ins_srcptr x = p->ins + k;
                const uint32_t * t = _slots(p, x);
                slong j;

                for (j = 0; j < x->nr_in; j++)
                    if (t[j] != SLP_NONE)
                        used[t[j]] |= (x->op == SLP_OP_ASSUME) ? 1 : 2;
            }
        }
        if (ins->op == SLP_OP_NOT && used != NULL && used[ins->out0] == 1)
            _set_own(o, ix, _ins_cost(o, ins), 0, 0, a);
    }
}

/* Sets o->copy: the copies of registers that ops on words need where these write over an
 * operand that is still to be read, or is a constant (sums are by lea, and products of two
 * words want one of them in rdx, where a load may put it). */
static void
_copies(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    uint32_t * last;
    slong * loop, ix, k, in = -1;

    o->copy = NULL;
    if (!o->mach->copies || p->nr_ins == 0 || p->nr_vals == 0)
        return;
    o->copy = _slp_arena_alloc(a, p->nr_ins);
    memset(o->copy, 0, p->nr_ins);
    last = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    loop = _slp_arena_alloc(a, p->nr_ins * sizeof(slong));
    memset(last, 0, p->nr_vals * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);

        for (k = 0; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE)
                last[s[k]] = (uint32_t) ix;
        /* (the innermost loop around ix begins at loop[ix]) */
        if (p->ins[ix].op == SLP_OP_LOOP_END || p->ins[ix].op == SLP_OP_DO_END)
            in = (in >= 0) ? loop[in] : -1;
        loop[ix] = in;
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN || p->ins[ix].op == SLP_OP_DO_BEGIN)
            in = ix;
    }

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int nr, any = 0, wide = 0;

        switch (ins->op)
        {
            case SLP_OP_SUB: case SLP_OP_SBB: case SLP_OP_MUL_2EXP: case SLP_OP_DIV_2EXP:
                nr = 1;
                break;
            case SLP_OP_ADC: case SLP_OP_MUL: case SLP_OP_MULLO: case SLP_OP_AND: case SLP_OP_OR: case SLP_OP_XOR:
                nr = 2;
                break;
            case SLP_OP_MULFULL: case SLP_OP_MULHI:
                nr = 2;
                wide = 1;
                break;
            default:
                continue;
        }
        if (p->vals[ins->out0].type != SLP_MAIN || _in_freg(p, ins->out0))
            continue;
        for (k = 0; k < nr; k++)
        {
            slp_val_info_srcptr v = p->vals + s[k];

            any |= (v->kind == SLP_VAL_INS && (slong) v->aux > loop[ix] && last[s[k]] == (uint32_t) ix
                    && (!wide || p->ins[v->aux].op == SLP_OP_LOAD));
        }
        o->copy[ix] = !any;
    }
}

static double
_cost(const slp_t p, const slp_machine_struct * mach, int call, slp_arena_ptr a)
{
    slp_cost_struct o;
    slp_cost_sum_struct s;
    slong k, nr_ins = FLINT_MAX(p->nr_ins, 1), nr_vals = FLINT_MAX(p->nr_vals, 1);

    o.p = p;
    o.mach = mach;
    o.fl = _slp_ctx_float(p->ctx);
    o.match = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    o.time = _slp_arena_alloc(a, nr_vals * sizeof(double));
    for (k = 0; k < p->nr_vals; k++)
        o.time[k] = 0;
    o.own = NULL;
    o.pair_lo = NULL;
    o.early = NULL;
    _carries(&o, a);
    _top_bits(&o, a);
    _half_products(&o, a);
    _pairs(&o, a);
    _masked(&o, a);
    _zero_arms(&o, a);
    _halves(&o, a);
    _gathers(&o, a);
    _saved(&o, a);
    _facts(&o, a);
    _copies(&o, a);
    o.call = call;
    _units(&o, 0);
    _match(&o, a);
    _folded(&o, a);
    _pressure(&o, a);
    o.loop = -1;

    memset(&s, 0, sizeof(s));
    _range(&o, 0, p->nr_ins, 0, &s);
    /* (the units go on with what calls before have left meanwhile) */
    s.jumps += call ? mach->call : 0;
    return FLINT_MAX(_cycles(&o, &s), s.end * _share(mach, &s));
}

/* A cache is full before arrays are as large as it is, as there is more in it. */
#define FULL 0.875

double
_slp_memory_cost(const slp_memory_struct * memory, double size, double read, double write)
{
    int k;

    for (k = SLP_MEMORIES - 1; k >= 0; k--)
        if (memory[k].size != 0 && size > FULL * memory[k].size)
            return read / memory[k].read + write / memory[k].write;
    return 0;
}

double
_slp_cost(const slp_t p, const slp_machine_struct * mach, slp_arena_ptr a)
{
    return _cost(p, mach, 0, a);
}

double
_slp_call_cost(const slp_t p, const slp_machine_struct * mach, slp_arena_ptr a)
{
    return _cost(p, mach, 1, a);
}

/* Adds to s what ins of the body of a loop, begun by instruction begin, takes
 * on w lanes. */
static void
_add_wide(slp_cost_struct * o, slp_cost_sum_struct * s, slp_ins_srcptr ins, slong begin, const uint8_t * lanes, int w)
{
    slp_op_t op = (slp_op_t) ins->op;
    const slp_op_cost_struct * c;
    int l = (op == SLP_OP_LOAD || op == SLP_OP_STORE) ? lanes[SLP_OP_BROADCAST] : lanes[op];
    double n;

    /* (consecutive elements, which most are) */
    if (op == SLP_OP_STORE && lanes[SLP_OP_STORE_IF] > 1)
        op = SLP_OP_STORE_IF;

    /* (a count made in the loop is taken to be one for each lane) */
    if (slp_op_info[op].flags & SLP_OP_SHIFT)
    {
        slp_val_info_srcptr info = o->p->vals + _slots(o->p, ins)[1];

        if (info->kind == SLP_VAL_INS && (slong) info->aux >= begin)
            l = 1;
    }
    n = (w + l - 1) / l;

    /* (what is on Z64 makes addresses, which one of serves all lanes) */
    if (o->p->vals[_ins_val(o, ins)].type == SLP_Z64)
    {
        c = _ins_cost(o, ins);
        n = 1;
    }
    else
        c = _cost_as(o, op, ins, o->fl, l > 1);
    s->nr += n * c->nr;
    _use(o, s, c, n);

    /* (what was there is loaded, for the lanes that do not store) */
    if (op == SLP_OP_STORE)
    {
        c = _cost_as(o, SLP_OP_LOAD, ins, o->fl, l > 1);
        s->nr += n * c->nr;
        _use(o, s, c, n);
        c = _op_cost(o, SLP_OP_SEL, o->fl, l > 1);
        s->nr += n * c->nr;
        _use(o, s, c, n);
    }
}

/* What is known of an arm: how often a lane takes it, or -1, and how often
 * any lane takes the innermost arm around it that is only run then (1 if there
 * is none). */
typedef struct
{
    double lane, any;
}
_arm_struct;

/* If any lane takes an arm with probability x, running it only then saves
 * 1 - x of what it takes, and costs the lesser of x and 1 - x mispredicted
 * branches at most, if there is no telling when, and a cycle or so to find
 * out.  The lanes are taken to go their ways independently of each other.
 *
 * If x is not known, an arm is to take what makes these the same on average
 * over all x, half as long as a mispredicted branch.  At worst, x = 1/2, it
 * then takes one and a half times as long as if always run (measured: up to
 * about twice), and where it is taken rarely nearly none of it.  Such an arm is
 * said to be run nearly always, as it is if half of the lanes take it. */
void
_slp_guards(uint8_t * guard, const slp_t p, const slp_machine_struct * mach,
        const uint8_t * lanes, slp_arena_ptr a)
{
    slp_cost_struct o;
    _arm_struct * arm, * top;
    slong ix, jx, end = 0, first = 0, depth = 0, nr_ins = FLINT_MAX(p->nr_ins, 1);
    slong * begin;
    uint8_t op[256];
    int w = 0;

    memset(guard, 0, nr_ins);
    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_IF; ix++) ;
    if (ix == p->nr_ins || lanes[SLP_OP_BROADCAST] == 1)
        return;

    o.p = p;
    o.mach = mach;
    o.fl = _slp_ctx_float(p->ctx);
    o.match = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    o.own = NULL;
    o.pair_lo = NULL;
    o.early = NULL;
    _units(&o, 1);
    _match(&o, a);
    /* (of the ifs in the loop around the instruction: at depth k > 0) */
    arm = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(_arm_struct));
    begin = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    arm[0].lane = arm[0].any = 1;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slp_cost_sum_struct s;
        double c, x;

        if (ix >= end && ins->op == SLP_OP_LOOP_BEGIN && (ins->flags & SLP_INS_INDEPENDENT)
                && p->vals[_slots(p, ins)[0]].kind == SLP_VAL_CONST && _slp_sums(op, p, ix, o.match[ix], a))
        {
            uint64_t n = p->cst64[p->vals[_slots(p, ins)[0]].aux];

            if (n >= 2 && n <= 64)
            {
                w = (int) n;
                end = o.match[ix];
                first = ix;
                depth = 0;
            }
        }
        if (ix < end && ins->op == SLP_OP_FI)
            depth--;
        if (ix >= end || (ins->op != SLP_OP_IF && ins->op != SLP_OP_ELSE))
            continue;

        if (ins->op == SLP_OP_IF)
            begin[++depth] = ix;
        top = arm + depth;
        *top = top[-1];
        x = p->ins[begin[depth]].flags / 256.0;
        if (x == 0 || top->lane < 0)
            top->lane = -1;
        else
            top->lane *= (ins->op == SLP_OP_IF) ? x : 1 - x;

        memset(&s, 0, sizeof(s));
        for (jx = ix + 1; jx < o.match[ix]; jx++)
            if (p->ins[jx].op > SLP_OP_FI && p->ins[jx].op != SLP_OP_ASSUME
                    && p->ins[jx].op != SLP_OP_RETURN)
                _add_wide(&o, &s, p->ins + jx, first, lanes, w);
        c = _cycles(&o, &s);

        if (top->lane < 0)
        {
            guard[ix] = (2 * c >= mach->miss[1]) ? 255 : 0;
            continue;
        }

        /* (given that the arm around it is run) */
        for (x = 1, jx = 0; jx < w; jx++)
            x *= 1 - top->lane;
        x = FLINT_MIN((1 - x) / top->any, 1);
        if ((1 - x) * c > FLINT_MIN(x, 1 - x) * mach->miss[1] + 1)
        {
            top->any *= x;
            guard[ix] = (uint8_t) FLINT_MAX(1, FLINT_MIN((int) (256 * x + 0.5), 255));
        }
    }
}
