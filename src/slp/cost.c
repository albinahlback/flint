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
 *    is taken, or mispredicted now and then);
 *  - the cycles that a value carried from one iteration to the next needs
 *    from one to the other (as a sum does, of the latency of the add);
 *  - the length of the longest chain of dependent instructions in the body,
 *    if the body fills the window of instructions that the machine looks
 *    at; of a body that fills a part of it, that part of the length, as so
 *    many iterations then overlap;
 *
 * and an iteration is taken to need the most of these.  Loops of a count
 * not known are taken to run TRIPS times, and of the arms of an if, each
 * half the time, or as often as said (slp_if_prob); the branch is then taken
 * to be mispredicted whenever the arm is run that is run less often.  If
 * nothing is said, this is taken to be a quarter of the time, the average over
 * all probabilities.  An if whose condition stays the same throughout the
 * innermost loop around it is taken to be predicted.  Where
 * more values of MAIN are live than there are registers, each one made is
 * taken to put one in memory and get it back.
 *
 * Each op is done by any of a set of units, and the sets overlap: of six
 * units, say, all may add, three of them compare, and two multiply.  Any group
 * of units takes at least the cycles of the ops that no other unit may do,
 * shared evenly; the least time in which all can be done (if they may be
 * split at will) is the most that this is, over all groups.  Only the unions
 * of sets need be looked at, and only of sets that overlap: that of two that do
 * not takes no longer than the one of them that takes longer.
 *
 * Not seen are dependencies through memory, caches, how well a branch is
 * predicted, and what instruction selection makes of several ops together. */

#include <string.h>
#include "gr.h"
#include "jit.h"

#define TRIPS 64

/* Loops in more loops than this are gone over once, not twice. */
#define MAX_TWICE 4

/* The sets of units told apart, and the groups of them, at most (sets and
 * groups past these are not seen; a machine has about ten of each). */
#define MAX_SETS 16
#define MAX_GROUPS 48

/* What a range of instructions takes. */
typedef struct
{
    double nr;                      /* instructions */
    double lost;                    /* cycles in which none are issued */
    double use[MAX_SETS + 1];       /* cycles of each set of units (of those
                                       not seen, the last) */
    double end;                     /* when the last result is there */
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
    char * full;            /* instruction -> whether the registers are */
    slong loop;             /* the beginning of the innermost loop around what
                               is looked at, or -1 */
    /* a Z64 add, which the control of loops and ifs is made of, and the load
       and store of a register for MAIN, a scalar and a vector */
    const slp_op_cost_struct * step, * load[2], * store[2];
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
_op_cost(const slp_machine_struct * mach, slp_op_t op, int fl, int vec)
{
    int k = (fl == 0) ? 0 : (fl == 32) ? 1 : 2;

    if (vec && mach->vcost != NULL && mach->vcost[op][k].nr != 0)
        return mach->vcost[op] + k;
    return (mach->cost[op][k].nr != 0) ? mach->cost[op] + k : mach->rest + k;
}

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Whether v of p is in a register for MAIN: also a CARRY of several lanes. */
static int
_in_freg(slp_srcptr p, slp_val v)
{
    return p->vals[v].type == SLP_MAIN || p->vals[v].lanes > 1;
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

    return _op_cost(o->mach, (slp_op_t) ins->op, _in_freg(o->p, v) ? o->fl : 0, o->p->vals[v].lanes > 1);
}

static void
_add_set(slp_cost_struct * o, uint32_t units)
{
    if (o->nr_set < MAX_SETS && _set_of(o, units) == MAX_SETS)
        o->set[o->nr_set++] = units;
}

/* Sets the sets of units that the program needs, also if on vectors where vec
 * is not 0, and their groups. */
static void
_units(slp_cost_struct * o, int vec)
{
    slong ix;
    int i, j, k;

    o->step = _op_cost(o->mach, SLP_OP_ADD, 0, 0);
    for (k = 0; k < 2; k++)
    {
        o->load[k] = _op_cost(o->mach, SLP_OP_LOAD, o->fl, k);
        o->store[k] = _op_cost(o->mach, SLP_OP_STORE, o->fl, k);
    }
    o->nr_set = 0;
    _add_set(o, o->step->units);
    for (k = 0; k < 2; k++)
    {
        _add_set(o, o->load[k]->units);
        _add_set(o, o->store[k]->units);
    }
    for (ix = 0; ix < o->p->nr_ins; ix++)
        if (o->p->ins[ix].op > SLP_OP_FI && o->p->ins[ix].op != SLP_OP_ASSUME)
        {
            _add_set(o, _ins_cost(o, o->p->ins + ix)->units);
            if (vec)
                _add_set(o, _op_cost(o->mach, (slp_op_t) o->p->ins[ix].op, o->fl, 1)->units);
        }
    if (vec)
        _add_set(o, _op_cost(o->mach, SLP_OP_SEL, o->fl, 1)->units);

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

/* Sets o->full.  A value is live from where it is made to its last use, or
 * to the end of the outermost loop with a use of it in which it is not made;
 * a constant, only in loops (elsewhere it is made where it is used). */
static void
_pressure(slp_cost_struct * o, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    slong n = p->nr_ins, nv = p->nr_vals, ix, k, j, depth = 0, live = 0;
    slong * start, * last, * loop, * diff;

    start = _slp_arena_alloc(a, 2 * (nv + n + 1) * sizeof(slong));
    last = start + nv;
    loop = last + nv;
    diff = loop + n + 1;

    for (k = 0; k < nv; k++)
    {
        start[k] = (p->vals[k].kind == SLP_VAL_CONST) ? -1 : 0;
        last[k] = -1;
    }
    for (ix = 0; ix <= n; ix++)
        diff[ix] = 0;

    for (ix = 0; ix < n; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);

        if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
            depth--;
        for (k = 0; k < ins->nr_in; k++)
        {
            slp_val v = s[k];
            slong to = ix;

            if (v == SLP_NONE || !_in_freg(p, v))
                continue;
            if (p->vals[v].kind == SLP_VAL_CONST)
            {
                if (depth == 0)
                    continue;
                if (start[v] < 0)
                    start[v] = loop[0];
            }
            for (j = 0; j < depth; j++)
                if (loop[j] >= start[v])
                {
                    to = o->match[loop[j]];
                    break;
                }
            last[v] = FLINT_MAX(last[v], to);
        }
        for (k = 0; k < ins->nr_out; k++)
            start[ins->out0 + k] = ix + 1;
        if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
            loop[depth++] = ix;
    }

    for (k = 0; k < nv; k++)
        if (_in_freg(p, k) && last[k] >= 0 && last[k] >= start[k])
        {
            diff[start[k]]++;
            diff[last[k] + 1]--;
        }

    /* (live at ix: what it reads, or passes on) */
    for (ix = 0; ix < n; ix++)
    {
        live += diff[ix];
        o->full[ix] = (live > o->mach->nr_fregs);
    }
}

static double
_cycles(const slp_cost_struct * o, const slp_cost_sum_struct * s)
{
    double t = s->nr / o->mach->issue + s->lost;
    int i, k;

    for (i = 0; i < o->nr_group; i++)
    {
        double u = 0;

        for (k = 0; k < o->nr_set; k++)
            if (o->group[i].sets >> k & 1)
                u += s->use[k];
        t = FLINT_MAX(t, u / o->group[i].nr);
    }
    return t;
}

/* Adds c times what x takes to s, but for its end. */
static void
_add(slp_cost_sum_struct * s, const slp_cost_sum_struct * x, double c)
{
    int k;

    s->nr += c * x->nr;
    s->lost += c * x->lost;
    for (k = 0; k < MAX_SETS; k++)
        s->use[k] += c * x->use[k];
}

static double
_latest(const slp_cost_struct * o, const uint32_t * s, slong nr)
{
    double t = 0;
    slong k;

    for (k = 0; k < nr; k++)
        if (s[k] != SLP_NONE)
            t = FLINT_MAX(t, o->time[s[k]]);
    return t;
}

static void _range(slp_cost_struct * o, slong lo, slong hi, int depth, slp_cost_sum_struct * s);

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
    double trips = TRIPS, start = s->end, step = 1, body, prev;
    int pass, nr_pass = (depth < MAX_TWICE && nr != 0) ? 2 : 1;
    slong around = o->loop;

    if (!is_do && p->vals[in[0]].kind == SLP_VAL_CONST)
        trips = (double) (int64_t) p->cst64[p->vals[in[0]].aux];
    if (trips <= 0)
        trips = 0;

    for (k = 0; k < top->nr_out; k++)
        o->time[top->out0 + k] = start;

    o->loop = ix;
    for (pass = 0; pass < nr_pass; pass++)
    {
        memset(x + pass, 0, sizeof(slp_cost_sum_struct));
        x[pass].end = start;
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

    /* (the end of the loop is one instruction, a branch) */
    x[0].nr += 1;
    _use(o, x, o->step, 1);
    body = x[0].end - start;
    step = FLINT_MAX(step, _cycles(o, x));
    step = FLINT_MAX(step, body * FLINT_MIN(1, x[0].nr / o->mach->window));

    _add(s, x, trips);
    if (trips > 0)
        s->end = start + (trips - 1) * step + FLINT_MAX(body, step);
    for (k = 0; k < bot->nr_out; k++)
        o->time[bot->out0 + k] = s->end;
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
                double then = _prob(ins);

                s->nr += 1;
                _use(o, s, o->step, 1);
                s->lost += any ? 0 : o->mach->branch;
                s->lost += _missed(o, ins) * o->mach->miss[any];

                memset(&x, 0, sizeof(x));
                x.end = s->end;
                _range(o, ix + 1, mid, depth, &x);
                _add(s, &x, then);
                if (p->ins[mid].op == SLP_OP_ELSE)
                {
                    t = x.end;
                    memset(&x, 0, sizeof(x));
                    x.end = t;
                    end = o->match[mid];
                    _range(o, mid + 1, end, depth, &x);
                    _add(s, &x, 1 - then);
                }
                s->end = x.end;
                for (k = 0; k < p->ins[end].nr_out; k++)
                {
                    t = o->time[_slots(p, p->ins + end)[k]];
                    if (end != mid)
                        t = FLINT_MAX(t, o->time[_slots(p, p->ins + mid)[k]]);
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

        c = _ins_cost(o, ins);
        s->nr += c->nr;
        _use(o, s, c, 1);
        t = _latest(o, in, ins->nr_in) + c->latency;
        for (k = 0; k < ins->nr_out; k++)
            o->time[ins->out0 + k] = t;
        s->end = FLINT_MAX(s->end, t);

        if (o->full[ix] && ins->nr_out != 0 && _in_freg(p, ins->out0))
        {
            s->nr += 2;
            _use(o, s, o->load[o->p->vals[ins->out0].lanes > 1], 1);
            _use(o, s, o->store[o->p->vals[ins->out0].lanes > 1], 1);
        }
    }
}

double
_slp_cost(const slp_t p, const slp_machine_struct * mach, slp_arena_ptr a)
{
    slp_cost_struct o;
    slp_cost_sum_struct s;
    slong k, nr_ins = FLINT_MAX(p->nr_ins, 1), nr_vals = FLINT_MAX(p->nr_vals, 1);

    o.p = p;
    o.mach = mach;
    o.fl = _slp_ctx_float(p->ctx);
    o.match = _slp_arena_alloc(a, nr_ins * sizeof(slong));
    o.time = _slp_arena_alloc(a, nr_vals * sizeof(double));
    o.full = _slp_arena_alloc(a, nr_ins);
    for (k = 0; k < p->nr_vals; k++)
        o.time[k] = 0;
    _units(&o, 0);
    _match(&o, a);
    _pressure(&o, a);
    o.loop = -1;

    memset(&s, 0, sizeof(s));
    _range(&o, 0, p->nr_ins, 0, &s);
    return FLINT_MAX(s.end, _cycles(&o, &s));
}

/* Adds to s what ins of the body of a loop takes on w lanes. */
static void
_add_wide(slp_cost_struct * o, slp_cost_sum_struct * s, slp_ins_srcptr ins, const uint8_t * lanes, int w)
{
    slp_op_t op = (slp_op_t) ins->op;
    const slp_op_cost_struct * c;
    int l = (op == SLP_OP_LOAD || op == SLP_OP_STORE) ? lanes[SLP_OP_BROADCAST] : lanes[op];
    double n = (w + l - 1) / l;

    /* (what is on Z64 makes addresses, which one of serves all lanes) */
    if (o->p->vals[_ins_val(o, ins)].type == SLP_Z64)
    {
        c = _ins_cost(o, ins);
        n = 1;
    }
    else
        c = _op_cost(o->mach, op, o->fl, l > 1);
    s->nr += n * c->nr;
    _use(o, s, c, n);

    /* (what was there is loaded, for the lanes that do not store) */
    if (op == SLP_OP_STORE)
    {
        s->nr += n * o->load[l > 1]->nr;
        _use(o, s, o->load[l > 1], n);
        c = _op_cost(o->mach, SLP_OP_SEL, o->fl, l > 1);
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
    slong ix, jx, end = 0, depth = 0, nr_ins = FLINT_MAX(p->nr_ins, 1);
    slong * begin;
    int w = 0;

    memset(guard, 0, nr_ins);
    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_IF; ix++) ;
    if (ix == p->nr_ins || lanes[SLP_OP_BROADCAST] == 1)
        return;

    o.p = p;
    o.mach = mach;
    o.fl = _slp_ctx_float(p->ctx);
    o.match = _slp_arena_alloc(a, nr_ins * sizeof(slong));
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
                && ins->nr_in == 1 && p->vals[_slots(p, ins)[0]].kind == SLP_VAL_CONST)
        {
            uint64_t n = p->cst64[p->vals[_slots(p, ins)[0]].aux];

            if (n >= 2 && n <= 64)
            {
                w = (int) n;
                end = o.match[ix];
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
                _add_wide(&o, &s, p->ins + jx, lanes, w);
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
