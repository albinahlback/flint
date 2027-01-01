/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "ulong_extras.h"
#include "gr.h"
#include "jit.h"

/* Cutting: a loop of n iterations that are independent (SLP_INS_INDEPENDENT)
 * and which carries nothing but sums (see sums.c) is cut into pieces of W = 2^k
 * of them, for _slp_widen to make vectors of, and a rest:
 *
 *     m = n >> k
 *     loop m (min min / W, mult mult / W or 1): with b = i << k,
 *         loop W: with j = b + l, body at j
 *     b = m << k
 *     loop n & (W - 1): with j = b + l, body at j
 *
 * where the rest is left out if W divides mult.  It comes last, so that the
 * pieces start where the arrays do, which may be aligned.  Where W is more than
 * the V lanes of a register, the rest is itself cut into pieces of V, fewer than
 * W / V, and a rest of less than V.  All of these are again independent, and
 * pass on what the loop carried from one to the next.  If n is a constant, so
 * are m and the other counts, and a loop that would not run is left out.  If the
 * loop carries sums, and n may be less than V, the pieces are in an if, as there
 * is more to do for these than to run the loop: setting up the lanes, and adding
 * them up.  So are those of W, in one of their own, if there may be others.
 *
 * If the target has loads and stores under masks, the rest of r < V is one more
 * piece, of which only the first r iterations do anything (see _masked):
 *
 *     c = (1 << r) - 1
 *     loop (r + V - 1) / V, which is 0 or 1:
 *         loop V: with j = b + l, if bit l of c: body at j
 *
 * and a sum has terms in its lanes whenever n > 0, so that the pieces of V are in
 * no if.  But where the lanes of a sum are dear to add up (which the caller says),
 * all that is in an if (n >= V), and its else arm is the loop as it was.
 *
 * Nor are there pieces if it is not known how often the loop runs, and it turns out
 * to be fewer than T times, for the T that the caller says vectors are worth it from:
 * that is such an if too, (n >= T), unless T <= V and the rest is done one by one anyway.
 * And for sums there are pieces of W > V only if n >= FEW_WIDE W, else more of V:
 * setting up and adding up the lanes of W takes as long as some hundred iterations gain.
 * (For dots and sums over Z/nZ by 2 or 4 registers against one, these gained from 7 to
 * 15 W on.)
 *
 * Where the loop is expected to run n times (slp_loop_expect, or else as cost.c
 * takes it), the rest is expected to run (V - 1) / 2 times, as if all rests were
 * as likely, or, if n < V, n times, and so for the pieces of V; those of W make
 * the others.
 *
 * It is done where vectors may come of it (compiler.c then takes the W that is
 * estimated to be best, or the loop as it was):
 *
 *  - not if n is a constant that _slp_widen takes as it is (from 2 to 64), or
 *    smaller;
 *  - some load or store is of consecutive elements in consecutive iterations,
 *    as others are done lane by lane;
 *  - of nested loops, the innermost that can be is cut, and none that is
 *    around, or in, a loop that _slp_widen takes as it is (as those over the
 *    lanes that slp_batch makes).
 *
 * If the lanes are to become scalars again (SLP_REST_SCALARS), then constants above W are
 * cut too, and it does not matter which elements are loaded. */

/* What a value is in iteration i: the same in all, x + i for an x that is, or
 * anything else. */
enum { SAME, STEP, OTHER };

#define FEW_WIDE 8

/* (as in widen.c) */
#define MAX_WIDTH 64

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_val * map;          /* value of p -> value of q */
    uint32_t * imap;        /* instruction of p -> of q, for begins */
    uint32_t * tmp;         /* room for the operands of an instruction */
    slong * end;            /* LOOP_BEGIN to be cut -> its LOOP_END, or 0 */
    uint8_t * kind;         /* of the values of p */
    int masks;              /* whether to make rests under masks (SLP_REST_...) */
    int few;                /* fewer iterations than this are not worth pieces, where
                               nothing is said of how many there are (0: as if
                               SLP_TRIPS were) */
    uint8_t * op;           /* room for the ops of sums, */
    slp_val * next;         /* and for what a loop carries, twice */
}
slp_cut_struct;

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

/* What is cut *****************************************************************/

/* Whether _slp_widen may make vectors of W iterations of the loop from begin
 * to end, with one that is loaded or stored as a whole.  The kinds of all
 * values from before the loop are SAME. */
static int
_consecutive(slp_cut_struct * o, slong begin, slong end)
{
    slp_srcptr p = o->p;
    uint8_t * kind = o->kind;
    slong ix, k;
    int res = 0;

    kind[p->ins[begin].out0] = STEP;
    for (k = 1; k < p->ins[begin].nr_out; k++)
        kind[p->ins[begin].out0 + k] = OTHER;

    for (ix = begin + 1; ix < end; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        int r = SAME;

        if (ins->op >= SLP_OP_BROADCAST)
            return 0;
        for (k = 0; k < ins->nr_in; k++)
        {
            if (p->vals[s[k]].lanes > 1)
                return 0;
            if (kind[s[k]] != SAME)
                r = OTHER;
        }

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
                if (kind[s[0]] != SAME)
                    return 0;
                /* (what it carries is not looked into) */
                kind[ins->out0] = SAME;
                for (k = 1; k < ins->nr_out; k++)
                    kind[ins->out0 + k] = OTHER;
                continue;
            case SLP_OP_LOOP_END:
            case SLP_OP_DO_BEGIN:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                r = OTHER;
                break;
            case SLP_OP_LOAD:
            case SLP_OP_STORE:
            case SLP_OP_LOAD_IF:
            case SLP_OP_STORE_IF:
                res |= (kind[s[_slp_op_index((slp_op_t) ins->op)]] == STEP);
                break;
            case SLP_OP_MOVE:
                r = kind[s[0]];
                break;
            case SLP_OP_ADD:
                if (kind[s[0]] + kind[s[1]] == STEP)
                    r = STEP;
                break;
            case SLP_OP_SUB:
                if (kind[s[0]] == STEP && kind[s[1]] == SAME)
                    r = STEP;
                break;
            default:
                break;
        }

        for (k = 0; k < ins->nr_out; k++)
            kind[ins->out0 + k] = (uint8_t) r;
    }

    return res;
}

/* Whether _slp_widen can make vectors of the body of the loop at ix, which is to
 * be cut, under a mask: if it has no loops, only loads and stores of consecutive
 * elements, or loads of what all iterations do, and ops that do no harm where
 * they did not run.  (compiler.c looks whether it has.) */
static int
_masked(const slp_cut_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    int limb = _slp_ctx_limb(p->ctx), flt = _slp_ctx_float(p->ctx), depth = 0;
    slong k;

    for (k = ix + 1; k < o->end[ix]; k++)
    {
        slp_ins_srcptr ins = p->ins + k;
        const uint32_t * s = _slots(p, ins);

        switch (ins->op)
        {
            case SLP_OP_IF: depth++; break;
            case SLP_OP_FI: depth--; break;
            case SLP_OP_ELSE:
            case SLP_OP_ASSUME: break;
            case SLP_OP_LOAD:
                if (o->kind[s[0]] == OTHER || (o->kind[s[0]] == SAME && depth != 0))
                    return 0;
                break;
            case SLP_OP_STORE:
                if (o->kind[s[1]] != STEP)
                    return 0;
                break;
            default:
                if (ins->op < SLP_OP_MOVE || ins->op == SLP_OP_LOAD_IF || ins->op == SLP_OP_STORE_IF)
                    return 0;
                /* (sums that make indices) */
                if (!_slp_safe(p, ins, s, limb, flt) && (ins->nr_out != 1 || o->kind[ins->out0] == OTHER))
                    return 0;
        }
    }
    return 1;
}

/* Sets o->end, and returns how many loops are to be cut. */
static slong
_find(slp_cut_struct * o, int w, slp_arena_ptr a)
{
    slp_srcptr p = o->p;
    int scalars = (o->masks == SLP_REST_SCALARS), most = scalars ? w : MAX_WIDTH;
    slong * stack = _slp_arena_alloc(a, 2 * p->nr_ins * sizeof(slong));
    slong * inner = stack + p->nr_ins;  /* whether a loop in it is widened */
    slong ix, k, depth = 0, nr = 0;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        slong begin;
        int64_t n;

        o->end[ix] = 0;
        if (ins->op == SLP_OP_SEAM)
            return 0;
        if (ins->op == SLP_OP_LOOP_BEGIN)
        {
            stack[depth] = ix;
            inner[depth++] = 0;
        }
        if (ins->op != SLP_OP_LOOP_END)
            continue;

        begin = stack[--depth];
        ins = p->ins + begin;
        if ((ins->flags & SLP_INS_INDEPENDENT) && _slp_sums(o->op, p, begin, ix, a))
        {
            if (!_const(p, _slots(p, ins)[0], &n))
                n = most + 1;

            if (n >= 2 && n <= most)
            {
                for (k = begin; k < ix; k++)
                    o->end[k] = 0;
                inner[depth] = 1;
            }
            else if (n > most && !inner[depth] && (scalars || _consecutive(o, begin, ix)))
            {
                o->end[begin] = ix;
                inner[depth] = 1;
            }
        }
        if (depth > 0)
            inner[depth - 1] |= inner[depth];
    }

    for (ix = 0; ix < p->nr_ins; ix++)
        nr += (o->end[ix] != 0);
    return nr;
}

/* The program made ************************************************************/

/* The value of q for v of p, making constants as needed. */
static slp_val
_map(slp_cut_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE || o->map[v] != SLP_NONE)
        return (v == SLP_NONE) ? SLP_NONE : o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_cut: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));

    return o->map[v];
}

/* Appends to q the instruction ix of p, with its operands mapped. */
static void
_copy(slp_cut_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = _slots(p, ins);
    slong nr = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    slp_ins_ptr out;
    uint32_t * u;

    /* (constants first, as they take their own space) */
    for (k = 0; k < nr_in; k++)
        o->tmp[k] = _map(o, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr > 4) ? nr : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;

    u = _slp_ins_alloc_slots(q, out, nr);
    for (k = 0; k < nr; k++)
        u[k] = (k < nr_in) ? o->tmp[k] : s[k];

    /* immediates naming values or instructions */
    if (ins->op == SLP_OP_LOOP_END)
        u[nr_in] = o->map[s[nr_in]];
    else if (ins->op == SLP_OP_DO_END || ins->op == SLP_OP_ELSE || ins->op == SLP_OP_FI)
        u[nr_in] = o->imap[s[nr_in]];

    out->out0 = (ins->nr_out == 0) ? SLP_NONE : (slp_val) q->nr_vals;
    for (k = 0; k < ins->nr_out; k++)
    {
        slp_val r = (slp_val) q->nr_vals++;

        q->vals[r].type = p->vals[ins->out0 + k].type;
        q->vals[r].kind = SLP_VAL_INS;
        q->vals[r].lanes = p->vals[ins->out0 + k].lanes;
        q->vals[r].aux = (uint32_t) q->nr_ins;
        o->map[ins->out0 + k] = r;
    }

    o->imap[ix] = (uint32_t) q->nr_ins;
    q->nr_ins++;
}

/* Appends a loop of n iterations of the body of the loop at ix, from its
 * iteration base on, which is expected to run x times (or 0: not said).  s are
 * the values that it carries before it, and then those after it. */
static void
_piece(slp_cut_struct * o, slong ix, slp_val base, slp_val n, int32_t min, int32_t mult, double x, slp_val * s)
{
    slp_ptr q = o->q;
    slp_ins_srcptr end = o->p->ins + o->end[ix];
    slong nr = end->nr_in, k;
    slp_loop l;

    slp_fit_length(q, 2, 2 + nr, 3 + nr);
    l = slp_loop_begin(q, n, min, mult, nr, s);
    for (k = 0; k < nr; k++)
        o->map[o->p->ins[ix].out0 + 1 + k] = slp_loop_carried(l, k);
    slp_loop_independent(q, l);
    if (x != 0)
        slp_loop_expect(q, l, x);
    o->map[o->p->ins[ix].out0] = slp_add(q, slp_loop_index(l), base);
    for (k = ix + 1; k < o->end[ix]; k++)
        _copy(o, k);
    for (k = 0; k < nr; k++)
        s[k] = _map(o, _slots(o->p, end)[k]);
    slp_fit_length(q, 1, nr, 1 + nr);
    slp_loop_end(q, l, s, s);
}

/* Appends the pieces of w iterations, m of them (c if that is a constant, else
 * c < 0), of the loop at ix, from iteration base on (or 0 if that is SLP_NONE).
 * x is how many are expected, and s as for _piece. */
static void
_pieces(slp_cut_struct * o, slong ix, slp_val base, int w, slp_val m, int64_t c, int32_t min, int32_t mult,
        double x, slp_val * s)
{
    slp_ptr q = o->q;
    slong nr = o->p->ins[ix].nr_in - 1, j;
    slp_val k = slp_const_z64(q, FLINT_BIT_COUNT((ulong) w) - 1), vw = slp_const_z64(q, w), b;
    slp_loop l;

    slp_fit_length(q, 2, 2 + nr, 3 + nr);
    l = slp_loop_begin(q, m, min, mult, nr, s);
    /* (of a count that _slp_widen takes, it would take this loop, not that of
       a piece) */
    if (c < 2 || c > MAX_WIDTH)
        slp_loop_independent(q, l);
    if (c < 0)
        slp_loop_expect(q, l, x);
    slp_fit_length(q, 2, 2, 0);
    b = slp_mul_2exp(q, slp_loop_index(l), k);
    if (base != SLP_NONE)
        b = slp_add(q, base, b);
    for (j = 0; j < nr; j++)
        s[j] = slp_loop_carried(l, j);
    _piece(o, ix, b, vw, w, w, 0, s);
    slp_fit_length(q, 1, nr, 1 + nr);
    slp_loop_end(q, l, s, s);
}

/* Appends the rest of the loop at ix, r < v iterations from base on (c if that is
 * a constant, which is not 0, else c < 0), as a piece of v under a condition.  x
 * is how often there is one, and s as for _piece. */
static void
_piece_masked(slp_cut_struct * o, slong ix, slp_val base, int v, slp_val r, int64_t c, double x, slp_val * s)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr end = p->ins + o->end[ix];
    slong nr = end->nr_in, k, first, depth = 0;
    slp_val vv = slp_const_z64(q, v), one = slp_const_z64(q, 1), most = slp_const_z64(q, v - 1), m, bits;
    slp_val sh = slp_const_z64(q, FLINT_BIT_COUNT((ulong) v) - 1);
    slp_loop l0, l;
    slp_cond h;

    if (c >= 0)
    {
        m = one;
        bits = slp_const_z64(q, ((int64_t) 1 << c) - 1);
    }
    else
    {
        slp_fit_length(q, 4, 4, 0);
        m = slp_div_2exp(q, slp_add(q, r, most), sh);
        bits = slp_sub(q, slp_mul_2exp(q, one, r), one);
    }

    slp_fit_length(q, 6, 6 + 2 * nr, 2 * (3 + nr));
    l0 = slp_loop_begin(q, m, 0, 1, nr, s);
    if (c < 0)
        slp_loop_expect(q, l0, x);
    for (k = 0; k < nr; k++)
        s[k] = slp_loop_carried(l0, k);
    l = slp_loop_begin(q, vv, v, v, nr, s);
    slp_loop_independent(q, l);
    for (k = 0; k < nr; k++)
        o->map[p->ins[ix].out0 + 1 + k] = slp_loop_carried(l, k);
    o->map[p->ins[ix].out0] = slp_add(q, slp_loop_index(l), base);
    /* (some iteration always does something, so that it is run) */
    h = slp_if(q, slp_bits(q, slp_div_2exp(q, bits, slp_loop_index(l)), 1), nr);
    slp_if_prob(q, h, 1);

    for (k = ix + 1; k < o->end[ix]; k++)
    {
        slp_ins_srcptr ins = p->ins + k;

        depth += (ins->op == SLP_OP_IF) - (ins->op == SLP_OP_FI);
        _copy(o, k);
        /* (an element is there in the iterations that there are, so if it is
           the same in all) */
        if (ins->op == SLP_OP_LOAD || ins->op == SLP_OP_STORE)
        {
            q->ins[q->nr_ins - 1].flags &= (uint8_t) ~SLP_INS_EXISTS;
            if (ins->op == SLP_OP_LOAD && depth == 0 && o->kind[ins->in[0]] == SAME)
                q->ins[q->nr_ins - 1].flags |= SLP_INS_EXISTS;
        }
    }

    for (k = 0; k < nr; k++)
        s[k] = _map(o, _slots(p, end)[k]);
    slp_fit_length(q, 4, 3 * nr, 4 * (1 + nr));
    if (nr != 0)
        slp_else(q, h, s);
    for (k = 0, first = l.index + 1; k < nr; k++)
        s[k] = (slp_val) (first + k);
    slp_fi(q, h, s, s);
    slp_loop_end(q, l, s, s);
    slp_loop_end(q, l0, s, s);
}

/* Begins an if (n >= least), taken with probability x, for nr sums, */
static slp_cond
_if_least(slp_ptr q, slp_val n, int least, double x, slong nr)
{
    slp_val c = slp_const_z64(q, (least == 1) ? 0 : least);
    slp_cond h;

    slp_fit_length(q, 2, 1, 4);
    h = slp_if(q, (least == 1) ? slp_ne(q, n, c) : slp_le(q, c, n), nr);
    slp_if_prob(q, h, x);
    return h;
}

/* and ends it: they are t if it is taken, else t0, and t is set to that. */
static void
_fi_any(slp_ptr q, slp_cond h, slp_val * t, const slp_val * t0, slong nr)
{
    slp_fit_length(q, 2, nr, 2 * (nr + 1));
    slp_else(q, h, t);
    slp_fi(q, h, t0, t);
}

/* n mod the least power of 2 that is not less than most > n, so that it is seen how
 * large n is at most. */
static slp_val
_below(slp_ptr q, slp_val n, int most)
{
    slp_val c = slp_const_z64(q, (WORD(1) << FLINT_CLOG2((ulong) most)) - 1);

    slp_fit_length(q, 1, 1, 0);
    return slp_and(q, n, c);
}

/* Appends the loop at ix, cut into pieces of w, then of v < w if v is not 0. */
static void
_cut(slp_cut_struct * o, slong ix, int w, int v)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    const uint32_t * s = _slots(p, p->ins + ix);
    slong nr = p->ins[ix].nr_in - 1, j;
    int32_t min = (int32_t) s[1 + nr], mult = (int32_t) s[2 + nr];
    int last = v ? v : w, sh = FLINT_BIT_COUNT((ulong) w) - 1, lsh = FLINT_BIT_COUNT((ulong) last) - 1;
    int cn, check, check_w = 0, masked = ((o->masks == SLP_REST_MASKED || o->masks == SLP_REST_AFTER) && mult % last != 0 && _masked(o, ix)), few;
    int least = 1, wide = 0;
    slp_val n = _map(o, s[0]), m, m2 = SLP_NONE, b2 = SLP_NONE, all = SLP_NONE, vsh, vlsh, mask;
    slp_cond h = { 0 }, h_w = { 0 };
    int64_t c = -1, c2 = -1;
    double x = _slp_loop_expected(p->ins + ix), x0, x2 = 0;
    slp_val * t = o->next, * t0 = o->next + nr;

    for (j = 0; j < nr; j++)
        t[j] = t0[j] = _map(o, s[1 + j]);
    cn = _const(p, s[0], &c);

    /* fewer iterations than least are done one by one */
    if (!cn && x == 0 && o->few != 0)
    {
        if (mult % last != 0 && o->few > min)
            least = o->few;
        if (v != 0 && nr != 0 && mult % w != 0)
            wide = FEW_WIDE * w;
        x = SLP_TRIPS_FAR;
    }

    /* how many iterations are expected in the rest, and pieces of v */
    if (x == 0)
        x = SLP_TRIPS;
    x0 = (mult % last == 0) ? 0 : (x < last) ? FLINT_MIN(x, last - 1) : (last - 1) / 2.0;
    if (v != 0)
        x2 = (x < w) ? (x - x0) / v : (w / v - 1) / 2.0;

    /* (constants take their own space) */
    vsh = slp_const_z64(q, sh);
    vlsh = slp_const_z64(q, lsh);
    slp_fit_length(q, 1, 1, 0);
    m = cn ? slp_const_z64(q, c >> sh) : slp_div_2exp(q, n, vsh);
    if (v != 0 && mult % w != 0)
    {
        if (cn)
        {
            c2 = (c & (w - 1)) >> lsh;
            m2 = slp_const_z64(q, c2);
            b2 = slp_const_z64(q, (c >> sh) << sh);
        }
        else
        {
            mask = slp_const_z64(q, w / v - 1);
            slp_fit_length(q, 3, 3, 0);
            all = slp_div_2exp(q, n, vlsh);
            m2 = slp_and(q, all, mask);
            if (wide != 0)
            {
                slp_val zero = slp_const_z64(q, 0), from = slp_const_z64(q, wide), d = slp_const_z64(q, sh - lsh);

                slp_fit_length(q, 4, 4, 0);
                m = slp_sel(q, slp_le(q, from, n), m, zero);
                m2 = _below(q, slp_sub(q, all, slp_mul_2exp(q, m, d)), wide / v);
                slp_fit_length(q, 1, 1, 0);
            }
            b2 = slp_mul_2exp(q, m, vsh);
        }
    }
    if (all == SLP_NONE)
        all = m;

    /* (without a rest a loop around may keep the lanes of sums, and there are
       pieces unless n = 0) */
    /* (a constant n is at least last) */
    if (masked && o->masks == SLP_REST_AFTER && nr != 0 && !cn && min < last)
        least = FLINT_MAX(least, last);
    few = (least > (masked ? 1 : last));
    check = few || (!cn && min < last && mult % last != 0 && nr != 0 && !masked);
    if (masked && !cn && min < FLINT_MAX(w, wide) && nr != 0 && m2 != SLP_NONE)
        check_w = 1;
    if (check)
        h = few ? _if_least(q, n, least, x >= least, nr) : _if_least(q, all, 1, x >= last, nr);
    /* (and those of w by themselves, if there are others) */
    if (check && m2 != SLP_NONE && nr != 0)
        check_w = 1;
    if (check_w)
        h_w = _if_least(q, m, 1, x >= w, nr);

    _pieces(o, ix, SLP_NONE, w, m, cn ? c >> sh : -1, (min < wide) ? 0 : min >> sh, (mult % w == 0) ? mult >> sh : 1,
            (check || check_w) ? FLINT_MAX((x - x0 - x2 * v) / w, 1) : FLINT_MAX(x - x0 - x2 * v, 0) / w, t);
    if (check_w)
        _fi_any(q, h_w, t, t0, nr);
    if (m2 != SLP_NONE && c2 != 0)
        _pieces(o, ix, b2, v, m2, c2, 0, FLINT_MIN(mult & -mult, w) > v ? (mult & -mult) / v : 1, x2, t);

    if (check && !few)
        _fi_any(q, h, t, t0, nr);

    if (mult % last != 0 && !(cn && (c & (last - 1)) == 0))
    {
        slp_val b, rest;

        if (cn)
        {
            rest = slp_const_z64(q, c & (last - 1));
            b = slp_const_z64(q, c - (c & (last - 1)));
        }
        else
        {
            slp_fit_length(q, 2, 2, 0);
            b = slp_mul_2exp(q, all, vlsh);
            rest = _below(q, n, last);
        }
        /* (what divides n and the last pieces divides the rest) */
        if (masked)
            _piece_masked(o, ix, b, last, rest, cn ? c & (last - 1) : -1, (x < last) ? 1 : (last - 1.0) / last, t);
        else
            _piece(o, ix, b, rest, 0, mult & -mult, cn ? 0 : x0, t);
    }
    if (few)
    {
        slp_val zero = slp_const_z64(q, 0);

        slp_fit_length(q, 2, nr, 2 * (nr + 1));
        slp_else(q, h, t);
        n = _below(q, n, least);
        _piece(o, ix, zero, n, min, mult, (x < last) ? x : FLINT_MAX(least / 2, 1), t0);
        slp_fit_length(q, 1, nr, nr + 1);
        slp_fi(q, h, t0, t);
    }
    for (j = 0; j < nr; j++)
        o->map[p->ins[o->end[ix]].out0 + j] = t[j];
}

/* The signature of p, unchanged. */
static void
_signature(slp_cut_struct * o)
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
_slp_cut(slp_t q, const slp_t p, int w, int v, int masks, int few, slp_arena_ptr a)
{
    slp_cut_struct o;
    slong ix, nr, nr_vals = FLINT_MAX(p->nr_vals, 1), width = 1;

    FLINT_ASSERT(w >= 2 && w <= MAX_WIDTH && (w & (w - 1)) == 0);
    FLINT_ASSERT(few >= 0);
    FLINT_ASSERT(v == 0 || (v >= 2 && v < w && (v & (v - 1)) == 0));

    /* (q is left empty if nothing is cut) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOOP_BEGIN && (p->ins[ix].flags & SLP_INS_INDEPENDENT))
            break;
    if (ix == p->nr_ins)
        return 0;

    o.p = p;
    o.q = q;
    o.masks = masks;
    o.few = few;
    o.kind = _slp_arena_alloc(a, nr_vals);
    memset(o.kind, SAME, nr_vals);
    o.end = _slp_arena_alloc(a, p->nr_ins * sizeof(slong));
    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, p->ins[ix].nr_in);
    o.op = _slp_arena_alloc(a, width);
    nr = _find(&o, w, a);
    if (nr == 0)
        return 0;

    o.map = _slp_arena_alloc(a, nr_vals * sizeof(slp_val));
    memset(o.map, 0xff, nr_vals * sizeof(slp_val));
    o.imap = _slp_arena_alloc(a, p->nr_ins * sizeof(uint32_t));
    o.tmp = _slp_arena_alloc(a, width * sizeof(uint32_t));
    o.next = _slp_arena_alloc(a, 2 * width * sizeof(slp_val));

    _signature(&o);

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        if (o.end[ix] != 0)
        {
            _cut(&o, ix, w, v);
            ix = o.end[ix];
        }
        else
            _copy(&o, ix);
    }

    return nr;
}
