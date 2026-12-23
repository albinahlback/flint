/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "slp.h"

/* Finds the loads and stores in arms of ifs that could also be done where
 * the arm is not taken (SLP_INS_EXISTS), for slp_batch and _slp_widen.  That
 * of element v + off of an array of len elements (or a constant multiple
 * of that) is one if either
 *
 *  - 0 <= v + off < len follows from the ranges of loop indices.  Both
 *    differences are written as sums of constant multiples of values.  Of an
 *    index i of a loop of n iterations, 0 <= i <= n - 1, the bound that makes
 *    the sum least is put in its place, innermost loops first, and what is
 *    then left must be known not to be negative: lengths are >= 0, and the
 *    counts of the loops around the access >= 1.  What v is computed from
 *    must also be small, for it not to overflow;
 *
 *  - or elements v + a and v + b of the array, a <= off <= b, are accessed
 *    in the body of the same innermost loop (or outside of all), outside of
 *    any if in it. */

#define NR_TERMS 6
#define NR_STEPS 48         /* instructions looked at for one sum */
#define NR_NEAR 64          /* accesses looked at for one access */
#define BIG ((int64_t) 1 << 60)
#define SMALL ((int64_t) 1 << 32)
#define UNKNOWN INT64_MIN

/* c + the sum of k[j] v[j] */
typedef struct
{
    int nr;
    int steps;
    slp_val v[NR_TERMS];
    int64_t k[NR_TERMS];
    int64_t c;
}
slp_sum;

typedef struct
{
    slp_srcptr p;
    int64_t * low;          /* a lower bound of each value, or UNKNOWN */
}
slp_exists_struct;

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

/* The instruction that v of p is from, if it is a sum, difference or
 * constant multiple of Z64, else NULL.  It is then ka in[0] + kb in[1],
 * without the second part if kb = 0. */
static slp_ins_srcptr
_linear(slp_srcptr p, slp_val v, int64_t * ka, int64_t * kb)
{
    slp_ins_srcptr ins;

    if (p->vals[v].kind != SLP_VAL_INS || p->vals[v].type != SLP_Z64 || p->vals[v].lanes != 1)
        return NULL;

    ins = p->ins + p->vals[v].aux;
    *ka = 1;
    *kb = 0;
    switch (ins->op)
    {
        case SLP_OP_MOVE: return ins;
        case SLP_OP_NEG: *ka = -1; return ins;
        case SLP_OP_ADD: *kb = 1; return ins;
        case SLP_OP_SUB: *kb = -1; return ins;
        case SLP_OP_MUL:
            if (_const(p, ins->in[1], ka))
                return ins;
            if (!_const(p, ins->in[0], kb))
                return NULL;
            *ka = 0;
            return ins;
        case SLP_OP_MUL_2EXP:
            if (!_const(p, ins->in[1], ka) || *ka < 0 || *ka > 60)
                return NULL;
            *ka = (int64_t) 1 << *ka;
            return ins;
        default:
            return NULL;
    }
}

/* r = a b, or 0 if it is too large */
static int
_mul(int64_t * r, int64_t a, int64_t b)
{
    if (a == INT64_MIN || b == INT64_MIN
            || (a != 0 && FLINT_ABS(b) > BIG / FLINT_ABS(a)))
        return 0;
    *r = a * b;
    return 1;
}

/* Adds c to e; 0 if too large. */
static int
_sum_add(slp_sum * e, int64_t c)
{
    if (c < -BIG || c > BIG)
        return 0;
    e->c += c;
    return e->c >= -BIG && e->c <= BIG;
}

/* Adds k v to e; 0 if it gets too large. */
static int
_sum_addmul(slp_srcptr p, slp_sum * e, slp_val v, int64_t k)
{
    int64_t c, ka, kb;
    slp_ins_srcptr ins;
    int j;

    if (k == 0)
        return 1;
    if (e->steps-- == 0)
        return 0;
    if (_const(p, v, &c))
        return _mul(&c, c, k) && _sum_add(e, c);

    ins = _linear(p, v, &ka, &kb);
    if (ins != NULL)
    {
        if (!_mul(&ka, ka, k) || !_mul(&kb, kb, k))
            return 0;
        return _sum_addmul(p, e, ins->in[0], ka)
            && (kb == 0 || _sum_addmul(p, e, ins->in[1], kb));
    }

    for (j = 0; j < e->nr && e->v[j] != v; j++) ;
    if (j == e->nr)
    {
        if (e->nr == NR_TERMS)
            return 0;
        e->v[j] = v;
        e->k[j] = 0;
        e->nr++;
    }
    e->k[j] += k;
    if (e->k[j] < -BIG || e->k[j] > BIG)
        return 0;
    if (e->k[j] == 0)
    {
        e->nr--;
        e->v[j] = e->v[e->nr];
        e->k[j] = e->k[e->nr];
    }
    return 1;
}

static void
_sum_init(slp_sum * e)
{
    e->nr = 0;
    e->steps = NR_STEPS;
    e->c = 0;
}

/* Whether c + a u + b v >= 0 is known, for v possibly SLP_NONE. */
static int
_nonneg(const slp_exists_struct * o, int64_t c, int64_t a, slp_val u, int64_t b, slp_val v)
{
    slp_srcptr p = o->p;
    slp_sum e;
    int j, i;

    _sum_init(&e);
    if (!_sum_add(&e, c) || !_sum_addmul(p, &e, u, a)
            || (v != SLP_NONE && !_sum_addmul(p, &e, v, b)))
        return 0;

    /* the indices, the last made first, as the count of its loop may be from
       the others */
    for (;;)
    {
        slp_ins_srcptr ins;
        int64_t k;

        for (i = -1, j = 0; j < e.nr; j++)
        {
            slp_val_info_srcptr info = p->vals + e.v[j];

            if (info->kind == SLP_VAL_INS && p->ins[info->aux].op == SLP_OP_LOOP_BEGIN
                    && p->ins[info->aux].out0 == e.v[j] && (i < 0 || e.v[j] > e.v[i]))
                i = j;
        }
        if (i < 0)
            break;

        ins = p->ins + p->vals[e.v[i]].aux;
        k = e.k[i];
        e.nr--;
        e.v[i] = e.v[e.nr];
        e.k[i] = e.k[e.nr];
        if (k < 0 && (!_sum_add(&e, -k) || !_sum_addmul(p, &e, _slots(p, ins)[0], k)))
            return 0;
    }

    for (j = 0; j < e.nr; j++)
        if (e.k[j] < 0 || o->low[e.v[j]] == UNKNOWN
                || !_mul(&c, e.k[j], o->low[e.v[j]]) || !_sum_add(&e, c))
            return 0;

    return e.c >= 0;
}

/* Whether v, for an array of times len elements, and all it is computed from are at
 * most as large as that plus 2^32, up to sign, and so do not overflow: an
 * array fits in memory. */
static int
_fits(const slp_exists_struct * o, slp_val v, slp_val len, int64_t times, int * steps)
{
    int64_t ka, kb;
    slp_ins_srcptr ins = _linear(o->p, v, &ka, &kb);

    if (ins == NULL)
        return 1;
    if ((*steps)-- == 0)
        return 0;
    return _nonneg(o, SMALL, times, len, 1, v) && _nonneg(o, SMALL, times, len, -1, v)
        && _fits(o, ins->in[0], len, times, steps)
        && (kb == 0 || _fits(o, ins->in[1], len, times, steps));
}

/* Notes that v >= c: of v = u + d, that u >= c - d.  Returns that u, whose
 * bound was *old, or SLP_NONE. */
static slp_val
_bound(slp_exists_struct * o, slp_val v, int64_t c, int64_t * old)
{
    slp_sum e;

    _sum_init(&e);
    if (!_sum_addmul(o->p, &e, v, 1) || e.nr != 1 || e.k[0] != 1)
        return SLP_NONE;
    *old = o->low[e.v[0]];
    o->low[e.v[0]] = FLINT_MAX(*old, c - e.c);
    return e.v[0];
}

static int
_same(slp_srcptr p, slp_val x, slp_val y, int depth)
{
    slp_val_info_srcptr a = p->vals + x, b = p->vals + y;
    slp_ins_srcptr s, t;
    slong k;

    if (x == y)
        return 1;
    if (a->kind != b->kind || a->type != SLP_Z64 || b->type != SLP_Z64)
        return 0;
    if (a->kind == SLP_VAL_CONST)
        return p->cst64[a->aux] == p->cst64[b->aux];
    if (a->kind != SLP_VAL_INS || depth == 0 || a->lanes != 1 || b->lanes != 1)
        return 0;

    s = p->ins + a->aux;
    t = p->ins + b->aux;
    if (s->op != t->op || s->op < SLP_OP_MOVE || s->op >= SLP_OP_BROADCAST
            || s->nr_out != 1 || s->nr_in > 4)
        return 0;
    for (k = 0; k < s->nr_in; k++)
        if (!_same(p, s->in[k], t->in[k], depth - 1))
            return 0;
    return 1;
}

int
_slp_same(slp_srcptr p, slp_val x, slp_val y)
{
    return _same(p, x, y, 6);
}

slong
_slp_exists(uint8_t * r, const slp_t p, slp_arena_ptr a)
{
    slp_exists_struct o;
    slong nr_ins = p->nr_ins, ix, k, nr = 0, nr_todo = 0, depth = 0;
    /* of the blocks open: their begins, and for a loop the value that a
       bound is known of in it, and what was known before it */
    uint32_t * stack, * todo, * home, * head, * next;
    slp_val * bound;
    int64_t * old, c;

    memset(r, 0, nr_ins);
    for (ix = 0; ix < nr_ins && p->ins[ix].op != SLP_OP_IF; ix++) ;
    if (ix == nr_ins)
        return 0;

    o.p = p;
    o.low = _slp_arena_alloc(a, p->nr_vals * sizeof(int64_t));
    for (k = 0; k < p->nr_vals; k++)
        o.low[k] = UNKNOWN;
    stack = _slp_arena_alloc(a, nr_ins * sizeof(uint32_t));
    todo = _slp_arena_alloc(a, nr_ins * sizeof(uint32_t));
    home = _slp_arena_alloc(a, nr_ins * sizeof(uint32_t));
    next = _slp_arena_alloc(a, nr_ins * sizeof(uint32_t));
    /* the accesses outside of ifs, by the loop (its begin + 1, or 0) */
    head = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(uint32_t));
    memset(head, 0xff, (nr_ins + 1) * sizeof(uint32_t));
    bound = _slp_arena_alloc(a, nr_ins * sizeof(slp_val));
    old = _slp_arena_alloc(a, nr_ins * sizeof(int64_t));

    for (k = 0; k < p->nr_arrs; k++)
        (void) _bound(&o, p->arrs[k].len, 0, &c);

    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = _slots(p, ins);
        slp_val v, len;
        slp_arr arr;
        int64_t off, times = 1;
        int steps = NR_STEPS;

        switch (ins->op)
        {
            case SLP_OP_LOOP_BEGIN:
                bound[depth] = _bound(&o, s[0], 1, old + depth);
                stack[depth++] = ix;
                continue;
            case SLP_OP_DO_BEGIN:
            case SLP_OP_IF:
                bound[depth] = SLP_NONE;
                stack[depth++] = ix;
                continue;
            case SLP_OP_LOOP_END:
            case SLP_OP_DO_END:
            case SLP_OP_FI:
                depth--;
                if (bound[depth] != SLP_NONE)
                    o.low[bound[depth]] = old[depth];
                continue;
            case SLP_OP_LOAD:
                v = s[0]; arr = s[1]; off = (int32_t) s[2];
                break;
            case SLP_OP_STORE:
                v = s[1]; arr = s[2]; off = (int32_t) s[3];
                break;
            default:
                continue;
        }

        for (k = depth; k > 0 && p->ins[stack[k - 1]].op == SLP_OP_IF; k--) ;
        home[ix] = (k == 0) ? 0 : stack[k - 1] + 1;
        if (k == depth)
        {
            next[ix] = head[home[ix]];
            head[home[ix]] = ix;
            continue;
        }

        len = p->arrs[arr].len;
        if ((p->arrs[arr].times == SLP_NONE || _const(p, p->arrs[arr].times, &times)) && _nonneg(&o, off, 1, v, 0, SLP_NONE)
                && _nonneg(&o, -1 - off, times, len, -1, v) && _fits(&o, v, len, times, &steps))
        {
            r[ix] = 1;
            nr++;
        }
        else
            todo[nr_todo++] = ix;
    }

    /* (those outside of ifs may come later) */
    for (k = 0; k < nr_todo; k++)
    {
        slp_ins_srcptr ins = p->ins + todo[k];
        int i = (ins->op == SLP_OP_STORE), below = 0, above = 0, left = NR_NEAR;
        int32_t off = (int32_t) ins->in[i + 2], off1;
        uint32_t j;

        for (j = head[home[todo[k]]]; j != SLP_NONE && !(below && above) && left-- > 0; j = next[j])
        {
            slp_ins_srcptr t = p->ins + j;
            int i1 = (t->op == SLP_OP_STORE);

            if (t->in[i1 + 1] != ins->in[i + 1] || !_slp_same(p, t->in[i1], ins->in[i]))
                continue;
            off1 = (int32_t) t->in[i1 + 2];
            below |= (off1 <= off);
            above |= (off1 >= off);
            /* (it may be of several lanes) */
            if (t->op == SLP_OP_LOAD)
                above |= (off1 + (int64_t) p->vals[t->out0].lanes - 1 >= off);
        }

        if (below && above)
        {
            r[todo[k]] = 1;
            nr++;
        }
    }

    return nr;
}
