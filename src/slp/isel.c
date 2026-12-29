/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "jit.h"

/* What instruction selection does the same way for every target: finding
 * the pointers of a loop, and on machine code, making the next values of
 * a loop in its carried registers and scheduling a straight body for its
 * flags.  Memory accesses are known by their descriptors: a load defines
 * the words it reads, a store uses them first, and the base follows (then
 * the index, for SLP_MOP_INDEXED). */

/* Whether op of m is a load or store, with any of the descriptor bits
 * fl (or fl is 0). */
#define _MEM(m, op, fl) ((op) >= SLP_MIR_TARGET \
        && (_slp_mop_info(m, op)->flags & (SLP_MOP_LOAD | SLP_MOP_STORE)) \
        && ((fl) == 0 || (_slp_mop_info(m, op)->flags & (fl))))

/* Pointers ******************************************************************/

/* The operand slots of ins of p. */
static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

/* Whether v of p is a constant; its word is then set. */
static int
_const(slp_srcptr p, slp_val v, uint64_t * w)
{
    slp_val_info_srcptr info = p->vals + v;

    if (info->kind != SLP_VAL_CONST)
        return 0;

    *w = (info->type == SLP_MAIN)
        ? _slp_word_get(GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem)
        : p->cst64[info->aux];
    return 1;
}

/* Whether v of p, a vector, is the same constant in all lanes; its word is then
 * set. */
static int
_const_lanes(slp_srcptr p, slp_val v, uint64_t * w)
{
    slp_ins_srcptr ins;

    if (p->vals[v].kind != SLP_VAL_INS)
        return 0;
    ins = p->ins + p->vals[v].aux;
    return ins->op == SLP_OP_BROADCAST && _const(p, _slots(p, ins)[0], w);
}

/* Whether v of p, a vector of limbs of 32 bits, is known to be less than
 * 2^32 - 1 in every lane, so that a carry may be added to it: the high half of
 * a product, or a constant. */
static int
_below_ones(slp_srcptr p, slp_val v)
{
    slp_ins_srcptr ins;
    uint64_t w;

    if (p->vals[v].kind != SLP_VAL_INS)
        return 0;
    ins = p->ins + p->vals[v].aux;
    return ins->op == SLP_OP_MULHI || (ins->op == SLP_OP_MULFULL && v == ins->out0 + 1)
        || (_const_lanes(p, v, &w) && w < UINT32_MAX);
}

int
_slp_carry_kind(slp_val * x, slp_val * y, const slp_t p, slp_ins_srcptr ins)
{
    uint64_t w;

    *x = ins->in[0];
    *y = ins->in[1];
    if (_const_lanes(p, ins->in[2], &w) && w == 0)
        return SLP_CARRY_NONE;
    if (ins->op == SLP_OP_ADC && !_below_ones(p, *y))
        FLINT_SWAP(slp_val, *x, *y);
    if (ins->op == SLP_OP_ADC && _const_lanes(p, *x, &w) && w == 0)
        FLINT_SWAP(slp_val, *x, *y);
    if (_const_lanes(p, *y, &w) && w == 0)
        return SLP_CARRY_ZERO;
    return _below_ones(p, *y) ? SLP_CARRY_NEAR : SLP_CARRY_ANY;
}

/* The value whose top bits LT ins of p tests by lanes, x < 2^63, or SLP_NONE. */
static slp_val
_top_test(slp_srcptr p, slp_ins_srcptr ins)
{
    uint64_t w;

    return (ins->op == SLP_OP_LT && _slp_ctx_limb(p->ctx) == 64 && p->vals[ins->in[0]].type == SLP_MAIN
            && _const_lanes(p, ins->in[1], &w) && w == UINT64_C(1) << 63) ? ins->in[0] : SLP_NONE;
}

int
_slp_top_tests(uint8_t * top, const slp_t p)
{
    slong ix, k;
    int any = 0;

    memset(top, 0, p->nr_ins);
    for (ix = 0; ix < p->nr_ins; ix++)
        if (_top_test(p, p->ins + ix) != SLP_NONE)
            top[ix] = any = 1;
    if (!any)
        return 0;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];

        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE && p->vals[s[k]].kind == SLP_VAL_INS
                    && !(k == 0 && ins->op == SLP_OP_SEL && p->vals[ins->out0].type == SLP_MAIN
                        && p->vals[ins->out0].lanes > 1))
                top[p->vals[s[k]].aux] = 0;
    }
    return 1;
}

/* v, or if that is x AND 2^32 - 1, x */
slp_val
_slp_half_of(const slp_t p, slp_val v)
{
    slp_ins_srcptr ins;
    uint64_t w;
    int k;

    if (p->vals[v].kind != SLP_VAL_INS)
        return v;
    ins = p->ins + p->vals[v].aux;
    if (ins->op == SLP_OP_AND && p->vals[v].type == SLP_MAIN)
        for (k = 0; k < 2; k++)
            if (_const_lanes(p, ins->in[k], &w) && w == UINT32_MAX)
                return ins->in[1 - k];
    return v;
}

/* Whether v of p, a vector of limbs of 64 bits, is seen to be below 2^32. */
static int
_is_half(slp_srcptr p, slp_val v)
{
    slp_ins_srcptr ins;
    uint64_t w;

    if (_const_lanes(p, v, &w))
        return w <= UINT32_MAX;
    if (p->vals[v].kind != SLP_VAL_INS)
        return 0;
    ins = p->ins + p->vals[v].aux;
    if (ins->op == SLP_OP_AND)
        return (_const_lanes(p, ins->in[0], &w) && w <= UINT32_MAX)
            || (_const_lanes(p, ins->in[1], &w) && w <= UINT32_MAX);
    return ins->op == SLP_OP_DIV_2EXP && _const(p, ins->in[1], &w) && w >= 32 && w < 64;
}

void
_slp_gather_lanes(slp_val * x, const slp_t p, slong ix)
{
    slp_ins_srcptr ins = p->ins + ix;
    int l, n = p->vals[ins->out0].lanes;

    for (l = 0; l < n; l++)
        x[l] = SLP_NONE;
    for ( ; ins->op == SLP_OP_INSERT; ins = p->ins + p->vals[ins->in[0]].aux)
    {
        if (x[ins->in[2]] == SLP_NONE)
            x[ins->in[2]] = ins->in[1];
        for (l = 0; l < n && x[l] != SLP_NONE; l++) ;
        if (l == n)
            return;
    }
    FLINT_ASSERT(ins->op == SLP_OP_BROADCAST);
    for (l = 0; l < n; l++)
        if (x[l] == SLP_NONE)
            x[l] = ins->in[0];
}

int
_slp_gathers(uint8_t * gather, const slp_t p, slp_arena_ptr a)
{
    slong ix, jx, k, top = 0;
    uint32_t * nr_use, * nr_in;
    slong * next;               /* value -> the last INSERT into it */
    int any = 0;

    memset(gather, SLP_GATHER_NONE, p->nr_ins);
    for (ix = 0; ix < p->nr_ins && p->ins[ix].op != SLP_OP_INSERT; ix++) ;
    if (ix == p->nr_ins)
        return 0;

    nr_use = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    nr_in = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    next = _slp_arena_alloc(a, p->nr_vals * sizeof(slong));
    for (k = 0; k < p->nr_vals; k++)
    {
        nr_use[k] = nr_in[k] = 0;
        next[k] = -1;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);

        for (k = 0; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE)
                nr_use[s[k]]++;
        if (p->ins[ix].op == SLP_OP_INSERT)
            next[s[0]] = ix;
    }

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix, x;
        uint64_t set = 0;
        slp_val v;
        slong nr = 0, low;
        int n, all;

        if (ins->op <= SLP_OP_FI)
        {
            top = ix + 1;
            continue;
        }
        if (ins->op != SLP_OP_INSERT || p->vals[ins->out0].type != SLP_MAIN)
            continue;
        /* (not the last; if a control op comes before the next, it is) */
        if (nr_use[ins->out0] == 1 && next[ins->out0] >= 0)
        {
            for (jx = ix + 1; jx < next[ins->out0] && p->ins[jx].op > SLP_OP_FI; jx++) ;
            if (jx == next[ins->out0])
                continue;
        }

        n = p->vals[ins->out0].lanes;
        FLINT_ASSERT(n <= 64);
        for (jx = low = ix; ; )
        {
            x = p->ins + jx;
            low = jx;
            set |= UINT64_C(1) << x->in[2];
            for (nr = 0; nr < n && ((set >> nr) & 1); nr++) ;
            all = (nr == n);
            v = x->in[0];
            if (all || p->vals[v].kind != SLP_VAL_INS)
                break;
            jx = p->vals[v].aux;
            if (p->ins[jx].op != SLP_OP_INSERT || jx < top || nr_use[v] != 1)
                break;
        }
        if (!all)
        {
            for (nr = 0, k = 0; k < n; k++)
                nr += (set >> k) & 1;
            if (2 * nr < n || p->vals[v].kind != SLP_VAL_INS || p->ins[p->vals[v].aux].op != SLP_OP_BROADCAST)
                continue;
            nr_in[v]++;
        }
        for (jx = ix; jx != low; jx = p->vals[p->ins[jx].in[0]].aux)
            gather[jx] = SLP_GATHER_PART;
        gather[low] = SLP_GATHER_PART;
        gather[ix] = SLP_GATHER_END;
        any = 1;
    }

    for (k = 0; k < p->nr_vals; k++)
        if (nr_in[k] != 0 && nr_in[k] == nr_use[k])
            gather[p->vals[k].aux] = SLP_GATHER_PART;
    return any;
}

void
_slp_lane_loads(uint8_t * lane, const slp_t p)
{
    slong ix, k;

    memset(lane, 0, p->nr_vals);
    if (_slp_ctx_limb(p->ctx) == 0)
        return;
    /* (one that nothing uses too, which takes nothing) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (p->ins[ix].op == SLP_OP_LOAD)
        {
            slp_val r = p->ins[ix].out0;

            lane[r] = (p->vals[r].type == SLP_MAIN && p->vals[r].lanes == 1
                    && 8 * _slp_elem_size(p, _slots(p, p->ins + ix)[1]) == _slp_ctx_limb(p->ctx));
        }
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = _slots(p, p->ins + ix);
        slp_op_t op = (slp_op_t) p->ins[ix].op;

        for (k = 0; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE && !(op == SLP_OP_BROADCAST || (op == SLP_OP_INSERT && k == 1)))
                lane[s[k]] = 0;
    }
}

int
_slp_half_products(uint8_t * half, const slp_t p)
{
    slong ix, k;
    int any = 0;

    memset(half, 0, p->nr_ins);
    if (_slp_ctx_limb(p->ctx) != 64)
        return 0;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op == SLP_OP_MUL && p->vals[ins->out0].type == SLP_MAIN && p->vals[ins->out0].lanes > 1
                && _is_half(p, ins->in[0]) && _is_half(p, ins->in[1]))
        {
            half[ix] = any = 1;
            for (k = 0; k < 2; k++)
                if (_slp_half_of(p, ins->in[k]) != ins->in[k])
                    half[p->vals[ins->in[k]].aux] = 2;
        }
    }
    if (!any)
        return 0;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];

        for (k = 0; k < ins->nr_in && half[ix] != 1; k++)
            if (s[k] != SLP_NONE && p->vals[s[k]].kind == SLP_VAL_INS && half[p->vals[s[k]].aux] == 2)
                half[p->vals[s[k]].aux] = 0;
    }
    return 1;
}

/* Pairs *********************************************************************/

/* (the constant shift count v of p) */
static int
_count(slp_srcptr p, slp_val v, uint64_t * w)
{
    return _const(p, v, w) || _const_lanes(p, v, w);
}

int
_slp_zero_lanes(const slp_t p, slp_val v)
{
    uint64_t w;

    return _const_lanes(p, v, &w) && w == 0;
}

/* The instruction of p that makes v, if it is an op; else -1. */
static slong
_made_by(slp_srcptr p, slp_val v, slp_op_t op)
{
    return (p->vals[v].kind == SLP_VAL_INS && p->ins[p->vals[v].aux].op == op) ? (slong) p->vals[v].aux : -1;
}

/* Whether the loop at LOOP_BEGIN ix of p has SEAMs. */
static int
_has_seams(slp_srcptr p, slong ix)
{
    slong depth = 1;

    while (depth != 0)
    {
        unsigned op = p->ins[++ix].op;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN || op == SLP_OP_IF)
            depth++;
        else if (op == SLP_OP_LOOP_END || op == SLP_OP_DO_END || op == SLP_OP_FI)
            depth--;
        else if (op == SLP_OP_SEAM && depth == 1)
            return 1;
    }
    return 0;
}

/* Whether lo and hi may be carried in a pair by a loop: they are values that
 * it carries, and in no other (nor banned from being in one). */
static int
_may_carry(const slp_pairs_struct * x, slp_srcptr p, const uint8_t * ban, slp_val lo, slp_val hi)
{
    slong ix = _made_by(p, lo, SLP_OP_LOOP_BEGIN);
    slp_val r;

    if (ix < 0 || ix != _made_by(p, hi, SLP_OP_LOOP_BEGIN) || lo == hi)
        return 0;
    r = p->ins[ix].out0;
    return lo != r && hi != r && !ban[lo] && !ban[hi] && !_has_seams(p, ix)
        && (x->next[lo] == SLP_NONE || x->next[lo] == hi) && x->next[hi] == SLP_NONE
        && x->lo[lo] == SLP_NONE && (x->lo[hi] == SLP_NONE || x->lo[hi] == lo);
}

/* What lo and hi are as a term of a sum: 2 for a pair, 1 for what can be made
 * one, else 0. */
static int
_term(const slp_pairs_struct * x, slp_srcptr p, const uint8_t * ban, slp_val lo, slp_val hi)
{
    if (x->lo[hi] == lo && _made_by(p, hi, SLP_OP_LOOP_BEGIN) < 0)
        return 2;
    return _slp_zero_lanes(p, hi) || _may_carry(x, p, ban, lo, hi);
}

/* The sum at the ADC ix, the second, if it is one. */
static void
_find_sum(slp_pairs_struct * x, slp_srcptr p, const uint8_t * ban, slong ix)
{
    slp_ins_srcptr l, h = p->ins + ix;
    const uint32_t * s, * t = _slots(p, h);
    slong j = _made_by(p, t[2], SLP_OP_ADC), i, k;
    int b, u, v;

    if (j < 0 || t[2] != p->ins[j].out0 + 1 || x->nr_use[t[2]] != 1 || x->nr_use[h->out0 + 1] != 0)
        return;
    l = p->ins + j;
    s = _slots(p, l);
    if (!_slp_zero_lanes(p, s[2]))
        return;

    /* (the low sum is made with the high one: it is not used before) */
    for (i = j + 1; i < ix; i++)
        for (k = 0; k < p->ins[i].nr_in; k++)
            if (p->ins[i].op <= SLP_OP_FI || _slots(p, p->ins + i)[k] == l->out0)
                return;

    for (b = 0; b < 2; b++)
    {
        slp_pair_op_struct * r = x->op + ix;

        u = _term(x, p, ban, s[0], t[b]);
        v = _term(x, p, ban, s[1], t[1 - b]);
        if (FLINT_MIN(u, v) < 1 || FLINT_MAX(u, v) < 2)
            continue;

        x->op[j].kind = SLP_PAIR_SKIP;
        r->kind = SLP_PAIR_SUM;
        r->a[0] = s[0];
        r->a[1] = t[b];
        r->b[0] = s[1];
        r->b[1] = t[1 - b];
        x->lo[h->out0] = l->out0;
        for (k = 0; k < 2; k++)
        {
            const slp_val * a = k ? r->b : r->a;

            if (_slp_zero_lanes(p, a[1]) || !_may_carry(x, p, ban, a[0], a[1]))
                continue;
            x->next[a[0]] = a[1];
            x->lo[a[1]] = a[0];
        }
        return;
    }
}

int
_slp_pairs(slp_pairs_struct * x, const slp_t p, slp_arena_ptr a)
{
    slong ix, k, j, i;
    uint8_t * ban;
    int again;
    uint64_t c, e;

    for (ix = 0; ix < p->nr_ins; ix++)
        if ((p->ins[ix].op == SLP_OP_MULFULL || p->ins[ix].op == SLP_OP_MULHI)
                && p->vals[p->ins[ix].out0].lanes > 1)
            break;
    if (ix == p->nr_ins)
        return 0;

    x->op = _slp_arena_alloc(a, p->nr_ins * sizeof(slp_pair_op_struct));
    x->lo = _slp_arena_alloc(a, p->nr_vals * sizeof(slp_val));
    x->next = _slp_arena_alloc(a, p->nr_vals * sizeof(slp_val));
    x->nr_use = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    x->nr_mul = _slp_arena_alloc(a, p->nr_vals * sizeof(uint32_t));
    ban = _slp_arena_alloc(a, p->nr_vals);
    for (k = 0; k < p->nr_vals; k++)
        ban[k] = 0, x->nr_use[k] = x->nr_mul[k] = 0;
    for (ix = 0; ix < p->nr_ins; ix++)
        for (k = 0; k < p->ins[ix].nr_in; k++)
        {
            slp_val v = _slots(p, p->ins + ix)[k];

            if (v == SLP_NONE)
                continue;
            x->nr_use[v]++;
            x->nr_mul[v] += (p->ins[ix].op == SLP_OP_MULFULL || p->ins[ix].op == SLP_OP_MULHI);
        }

    do
    {
        again = 0;
        for (k = 0; k < p->nr_vals; k++)
            x->lo[k] = x->next[k] = SLP_NONE;
        for (ix = 0; ix < p->nr_ins; ix++)
            x->op[ix].kind = SLP_PAIR_NONE;

        for (ix = 0; ix < p->nr_ins; ix++)
        {
            slp_ins_srcptr ins = p->ins + ix;
            const uint32_t * s = _slots(p, ins);
            slp_pair_op_struct * y = x->op + ix;
            slp_val r = ins->out0;

            if (ins->op == SLP_OP_LOOP_END)
            {
                /* a pair carried must be one again at the end */
                slp_val in = s[ins->nr_in] + 1;

                for (k = 0; k < ins->nr_in; k++)
                {
                    if (x->next[in + k] == SLP_NONE)
                        continue;
                    j = x->next[in + k] - in;
                    if (x->lo[s[j]] == s[k])
                        x->lo[r + j] = r + k;
                    else
                        again = ban[in + k] = ban[in + j] = 1;
                }
                continue;
            }
            if (ins->op <= SLP_OP_FI || r == SLP_NONE || p->vals[r].lanes == 1 || p->vals[r].type != SLP_MAIN)
                continue;

            if (ins->op == SLP_OP_MULFULL)
                x->lo[r + 1] = r;
            else if (ins->op == SLP_OP_ADC)
                _find_sum(x, p, ban, ix);
            else if (ins->op == SLP_OP_MIN || ins->op == SLP_OP_OR)
                for (k = 0; k < 2 && y->kind == SLP_PAIR_NONE; k++)
                {
                    const uint32_t * t, * u;

                    if (ins->op == SLP_OP_MIN)
                    {
                        if ((j = _made_by(p, s[1 - k], SLP_OP_SUB)) < 0 || x->lo[s[k]] == SLP_NONE)
                            continue;
                        t = _slots(p, p->ins + j);
                        if (t[0] != s[k] || !_const_lanes(p, t[1], &c))
                            continue;
                        y->kind = SLP_PAIR_MIN;
                        y->a[0] = x->lo[r] = x->lo[s[k]];
                        y->a[1] = s[k];
                    }
                    else
                    {
                        if ((i = _made_by(p, s[k], SLP_OP_MUL_2EXP)) < 0
                                || (j = _made_by(p, s[1 - k], SLP_OP_DIV_2EXP)) < 0)
                            continue;
                        t = _slots(p, p->ins + i);
                        u = _slots(p, p->ins + j);
                        if (x->lo[t[0]] != u[0] || !_count(p, t[1], &e) || !_count(p, u[1], &c)
                                || c + e != 32 || c == 0 || e == 0)
                            continue;
                        y->kind = SLP_PAIR_SHIFT;
                        y->a[0] = u[0];
                        y->a[1] = t[0];
                    }
                    y->c = c;
                }
        }
    }
    while (again);
    return 1;
}

/* Whether v of p is defined before instruction ix: an argument, a
 * constant, or made by an instruction before it. */
static int
_before(slp_srcptr p, slp_val v, slong ix)
{
    return p->vals[v].kind != SLP_VAL_INS || (slong) p->vals[v].aux < ix;
}

void
_slp_isel_scan_init(slp_ptr_scan_struct * S, const slp_t p, slp_arena_ptr a)
{
    slong nv = FLINT_MAX(p->nr_vals, 1), ni = FLINT_MAX(p->nr_ins, 1);

    S->role = _slp_arena_alloc(a, nv);
    memset(S->role, 0, nv);
    S->ax = _slp_arena_alloc(a, nv * sizeof(slp_val));
    S->astep = _slp_arena_alloc(a, nv * sizeof(int64_t));
    S->skip = _slp_arena_alloc(a, ni);
    memset(S->skip, 0, ni);
}

const slp_ptr_struct *
_slp_isel_ptr_of(const slp_ptr_struct * pt, slong nr_pt, slong arr, slp_val addr)
{
    slong k;

    for (k = 0; k < nr_pt; k++)
        if (pt[k].addr == addr && pt[k].arr == arr)
            return pt + k;
    return NULL;
}

int
_slp_isel_pointers(slp_ptr_struct ** pt, slong * nr_pt, slp_ptr_scan_struct * S,
        const slp_t p, slong ix, int32_t lo, int32_t hi, slp_arena_ptr a)
{
    slp_val k = p->ins[ix].out0, * touched;
    slong j, x, end, nr_t = 0;
    int ok = 1;
    uint64_t w;

    for (end = ix + 1; end < p->nr_ins && p->ins[end].op != SLP_OP_LOOP_END; end++)
        if (p->ins[end].op <= SLP_OP_FI && p->ins[end].op != SLP_OP_SEAM)
            return 0;
    if (end == p->nr_ins)
        return 0;

    touched = _slp_arena_alloc(a, (end - ix + 1) * sizeof(slp_val));
    S->role[k] = 1;
    S->ax[k] = SLP_NONE;
    S->astep[k] = 1;
    touched[nr_t++] = k;

    for (j = ix + 1; j <= end && ok; j++)
    {
        slp_ins_srcptr ins = p->ins + j;
        const uint32_t * s = _slots(p, ins);
        unsigned op = ins->op;
        int i = _slp_op_index(op), i2;

        /* (a multiple, as of elements of several words) */
        i2 = (op == SLP_OP_MUL && S->role[s[0]] != 1 && S->role[s[1]] == 1);
        if ((op == SLP_OP_MUL_2EXP && S->role[s[0]] == 1 && _const(p, s[1], &w) && w < 8)
                || (op == SLP_OP_MUL && S->role[s[i2]] == 1 && _const(p, s[1 - i2], &w) && w >= 1 && w <= 128))
        {
            S->role[ins->out0] = 2;
            S->ax[ins->out0] = SLP_NONE;
            S->astep[ins->out0] = (op == SLP_OP_MUL) ? (int64_t) w : INT64_C(1) << w;
            touched[nr_t++] = ins->out0;
            continue;
        }
        if (op == SLP_OP_ADD)
        {
            int b = (S->role[s[0]] == 1 || S->role[s[0]] == 2) ? 0
                  : (S->role[s[1]] == 1 || S->role[s[1]] == 2) ? 1 : -1;

            if (b >= 0 && S->role[s[1 - b]] == 0 && _before(p, s[1 - b], ix))
            {
                S->role[ins->out0] = 3;
                S->ax[ins->out0] = s[1 - b];
                S->astep[ins->out0] = S->astep[s[b]];
                touched[nr_t++] = ins->out0;
                continue;
            }
        }

        for (x = 0; x < ins->nr_in && ok; x++)
            if (S->role[s[x]] != 0 && (x != i || (int32_t) s[ins->nr_in + 1] < lo
                                       || (int32_t) s[ins->nr_in + 1] > hi))
                ok = 0;
    }

    if (ok)
    {
        *pt = _slp_arena_alloc(a, (end - ix) * sizeof(slp_ptr_struct));
        *nr_pt = 0;
        for (j = ix + 1; j < end; j++)
        {
            slp_ins_srcptr ins = p->ins + j;
            const uint32_t * s = _slots(p, ins);
            unsigned op = ins->op;
            int i = _slp_op_index(op);
            slp_ptr_struct * e;

            if ((op == SLP_OP_MUL_2EXP || op == SLP_OP_MUL || op == SLP_OP_ADD) && S->role[ins->out0] != 0)
            {
                S->skip[j] = 1;
                continue;
            }
            if (i < 0 || S->role[s[i]] == 0 || _slp_isel_ptr_of(*pt, *nr_pt, s[ins->nr_in], s[i]) != NULL)
                continue;

            e = *pt + (*nr_pt)++;
            e->addr = s[i];
            e->arr = s[ins->nr_in];
            e->step = S->astep[s[i]] * _slp_elem_size(p, e->arr);
            e->x = S->ax[s[i]];
            e->reg = SLP_NONE;
            for (e->dup = 0; e->dup < *nr_pt - 1; e->dup++)
                if ((*pt)[e->dup].arr == e->arr && (*pt)[e->dup].x == e->x
                        && (*pt)[e->dup].step == e->step && (*pt)[e->dup].dup < 0)
                    break;
            if (e->dup == *nr_pt - 1)
                e->dup = -1;
        }
    }

    for (j = 0; j < nr_t; j++)
        S->role[touched[j]] = 0;
    return ok;
}

/* Machine code **************************************************************/

int
_slp_isel_may_alias(const slp_mir_struct * m, slong a1, uint32_t b1, int64_t o1, int n,
        const slp_mins_struct * z, slong a2)
{
    unsigned fl = _slp_mop_info(m, z->op)->flags;
    int pair = (fl & SLP_MOP_PAIR) != 0;
    uint32_t b2 = m->opnd[z->opnd + z->nr_def + ((fl & SLP_MOP_STORE) ? 1 + pair : 0)];

    if (a1 >= 0 && a2 >= 0 && a1 != a2)
        return 0;
    if (b1 == b2 && !(fl & SLP_MOP_INDEXED))
        return o1 < z->imm + (1 + pair) * _SLP_MINS_SIZE(z) && z->imm < o1 + n;
    return 1;
}

/* The number of times instruction ix of m reads v, and whether it writes
 * it (to *w). */
static slong
_reads(const slp_mir_struct * m, slong ix, uint32_t v, int * w)
{
    const slp_mins_struct * x = m->ins + ix;
    const uint32_t * op = m->opnd + x->opnd;
    slong j, n = 0;

    *w = 0;
    for (j = 0; j < x->nr_def; j++)
        *w |= (op[j] == v);
    for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        n += (op[j] == v);
    return n;
}

/* An op of the body whose tied use is the copy t = copy c at MIR
 * instruction cp, of the carried register c (as x86-64 makes a
 * two-address op on a value), made in c instead, if c is not read again
 * before it is written (by the next value made in it, or else by the copy
 * at the end of the loop, which must then not read it, as a next value of
 * any of the nr in v), nor is the def of the op read after that: t = copy
 * c; d = op t, ...  becomes c = op c, ..., and d is c after.  The next
 * values v must not include d. */
static void
_coalesce_tied(slp_mir_ptr m, slong cp, uint32_t c, const uint32_t * v, slong nr)
{
    slong ix, y = -1, nd, j, n;
    uint32_t t, d;
    int w;

    t = m->opnd[m->ins[cp].opnd];
    if (m->vreg[t].reg != SLP_NOREG)
        return;

    /* read once after, as the tied use of op y, whose def d is not pinned */
    for (ix = cp + 1, n = 0; ix < m->nr_ins; ix++)
    {
        slong r = _reads(m, ix, t, &w);

        if (w)
            return;
        if (r != 0)
        {
            n += r;
            y = ix;
        }
    }
    if (n != 1)
        return;
    {
        const slp_mins_struct * x = m->ins + y;

        if (x->op < SLP_MIR_TARGET || !(_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED)
                || x->nr_def == 0 || m->opnd[x->opnd + x->nr_def] != t)
            return;
        d = m->opnd[x->opnd];
    }
    if (d == c || m->vreg[d].reg != SLP_NOREG || m->vreg[d].cls != SLP_RC_GPR)
        return;
    for (j = 0; j < nr; j++)
        if (v[j] == d)
            return;

    /* c not read after the copy up to where it is written next (at nd,
       after y, which must not read it), d not written again, nor read
       after nd */
    for (nd = cp + 1; nd < m->nr_ins; nd++)
    {
        if (_reads(m, nd, c, &w) != 0)
            return;
        if (w)
            break;
    }
    if (nd <= y)
        return;
    for (j = 0; j < nr && nd == m->nr_ins; j++)
        if (v[j] == c)
            return;
    for (ix = y + 1; ix < m->nr_ins; ix++)
    {
        n = _reads(m, ix, d, &w);
        if (w || (n != 0 && ix > nd))
            return;
    }

    m->opnd[m->ins[y].opnd + m->ins[y].nr_def] = c;
    for (ix = y; ix <= nd && ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = 0; j < x->nr_def + x->nr_use; j++)
            if (m->opnd[x->opnd + j] == d)
                m->opnd[x->opnd + j] = c;
    }
}

/* The number of times the instructions from lo to hi - 1 of m read v, or -1
 * if one writes it. */
static slong
_reads_in(const slp_mir_struct * m, slong lo, slong hi, uint32_t v)
{
    slong ix, n = 0;
    int w;

    for (ix = lo; ix < hi; ix++)
    {
        n += _reads(m, ix, v, &w);
        if (w)
            return -1;
    }
    return n;
}

/* The instruction of m from top to hi - 1 that writes v last, or -1. */
static slong
_def_before(const slp_mir_struct * m, slong top, slong hi, uint32_t v)
{
    int w;

    for (hi--; hi >= top; hi--)
    {
        (void) _reads(m, hi, v, &w);
        if (w)
            return hi;
    }
    return -1;
}

/* The next value of the carried vector c, made at MIR instruction y of a
 * body from instruction top, may be made by an op tied to a copy of c, or to
 * one of the result of another such op, and so on back to c (as c + x y is
 * by ops that add to a register).  If so, and if nothing else reads what is
 * between, nor c after its copy, these ops are done in c, the copies being
 * left unused, and 1 is returned (the def of y is left to the caller); else
 * 0.  The nr values v are the next values of the loop.
 *
 * An op that commutes may have c as its other operand instead (as the low word of a
 * product that it is added to): these are swapped then. */
static int
_coalesce_chain(slp_mir_ptr m, slong top, slong y, uint32_t c, const uint32_t * v, slong nr)
{
    slong end = m->nr_ins, z = y, cp, k;
    uint32_t t, u;

    {
        const slp_mins_struct * x = m->ins + y;
        uint32_t * op = m->opnd + x->opnd;
        int w = 0;

        t = op[x->nr_def];
        if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_COMMUTES)
                && op[x->nr_def + 1] == c && t != c)
        {
            /* (t is a copy, of what must still be there; the caller has seen that c is
               not read after y) */
            cp = _def_before(m, top, y, t);
            if (cp < 0 || m->ins[cp].op != SLP_MIR_COPY || m->ins[cp].nr_def != 1)
                return 0;
            u = m->opnd[m->ins[cp].opnd + 1];
            for (k = cp + 1; k < y && !w; k++)
                (void) _reads(m, k, u, &w);
            if (w)
                return 0;
            op[x->nr_def] = c;
            op[x->nr_def + 1] = u;
            return 1;
        }
    }

    /* from op z back to the copy t = u, and the op making u */
    while (1)
    {
        const slp_mins_struct * x = m->ins + z;

        if (x->op < SLP_MIR_TARGET || !(_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED)
                || x->nr_def == 0)
            return 0;
        t = m->opnd[x->opnd + x->nr_def];
        cp = _def_before(m, top, z, t);
        if (cp < 0 || m->ins[cp].op != SLP_MIR_COPY || m->ins[cp].nr_def != 1 || m->vreg[t].reg != SLP_NOREG
                || _reads_in(m, cp + 1, end, t) != 1)
            return 0;
        u = m->opnd[m->ins[cp].opnd + 1];
        if (u == c)
            break;
        z = _def_before(m, top, cp, u);
        if (z < 0 || _reads_in(m, z + 1, end, u) != 1 || m->vreg[u].reg != SLP_NOREG
                || m->opnd[m->ins[z].opnd] != u)
            return 0;
        for (k = 0; k < nr; k++)
            if (v[k] == u)
                return 0;
    }
    if (_reads_in(m, cp + 1, end, c) != 0)
        return 0;

    for (z = y; ; )
    {
        t = m->opnd[m->ins[z].opnd + m->ins[z].nr_def];
        cp = _def_before(m, top, z, t);
        u = m->opnd[m->ins[cp].opnd + 1];
        m->opnd[m->ins[z].opnd + m->ins[z].nr_def] = c;
        m->opnd[m->ins[cp].opnd + 1] = c;
        if (u == c)
            return 1;
        z = _def_before(m, top, cp, u);
        m->opnd[m->ins[z].opnd] = c;
    }
}

/* Makes the next values of the carried registers c of a loop (nr of
 * them, the next values in the registers v, or SLP_NONE for constants) in
 * c where it can (and sets v[k] to c[k] then), so that the copy at the
 * end of the loop has nothing to do for them.  It can if the body, from
 * MIR instruction top, has no branch or label, and v[k] is a register
 * made in it, by an instruction after which c[k] is not read; v[k] must
 * not be the next value of another, nor c[k] the next value of any.  (The
 * instruction making v[k] may read c[k], as it reads before it writes.)
 * An op tied to a copy of c[k] may make it (see _coalesce_chain).
 * Then ops tied to copies of c[k] are made in c[k], where those copies are
 * not needed (see _coalesce_tied); or of in[k], if in is not NULL, the
 * register the body reads the carried value from, if not c[k] (in a loop
 * entered between its copies, where it is written again before it is
 * read, after the body). */
void
_slp_isel_coalesce(slp_mir_ptr m, slong top, const uint32_t * in, const uint32_t * c,
        uint32_t * v, slong nr)
{
    slong k, j, ix, def;

    for (ix = top; ix < m->nr_ins; ix++)
    {
        unsigned op = m->ins[ix].op;

        if (op < SLP_MIR_TARGET ? (op != SLP_MIR_COPY)
                                : (_slp_mop_info(m, op)->flags & SLP_MOP_BRANCH) != 0)
            return;
    }

    for (k = 0; k < nr; k++)
    {
        uint32_t vk = v[k];
        int read = 0;

        if (vk == SLP_NONE || vk == c[k] || m->vreg[c[k]].cls == SLP_RC_FLAGS
                || m->vreg[vk].cls != m->vreg[c[k]].cls || (m->vreg[vk].flags & SLP_VREG_ZERO))
            continue;
        for (j = 0; j < nr; j++)
            if (v[j] != SLP_NONE && ((j != k && v[j] == vk) || v[j] == c[k]))
                break;
        if (j < nr)
            continue;

        /* back to the instruction making v[k], which must not be tied or a copy */
        for (def = m->nr_ins - 1; def >= top && !read; def--)
        {
            const slp_mins_struct * x = m->ins + def;
            const uint32_t * op = m->opnd + x->opnd;

            for (j = 0; j < x->nr_def && op[j] != vk; j++)
                ;
            if (j < x->nr_def)
            {
                if (x->op < SLP_MIR_TARGET || (_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED))
                    read = ((in != NULL && in[k] != c[k]) || j != 0 || m->vreg[vk].reg != SLP_NOREG
                            || !_coalesce_chain(m, top, def, c[k], v, nr));
                break;
            }
            for (j = x->nr_def; j < x->nr_def + x->nr_use && op[j] != c[k]; j++)
                ;
            read = (j < x->nr_def + x->nr_use);
        }
        if (read || def < top)
            continue;

        for (ix = def; ix < m->nr_ins; ix++)
        {
            const slp_mins_struct * x = m->ins + ix;

            for (j = 0; j < x->nr_def + x->nr_use; j++)
                if (m->opnd[x->opnd + j] == vk)
                    m->opnd[x->opnd + j] = c[k];
        }
        v[k] = c[k];
    }

    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (x->op != SLP_MIR_COPY || x->nr_def != 1)
            continue;
        for (k = 0; k < nr; k++)
        {
            uint32_t r = (in != NULL) ? in[k] : c[k];

            if (m->opnd[x->opnd + 1] == r && m->vreg[r].cls == SLP_RC_GPR
                    && m->vreg[r].reg == SLP_NOREG)
                _coalesce_tied(m, ix, r, v, nr);
        }
    }
}

/* Reorders the instructions from top, a straight body without pairs,
 * keeping what each needs before it (registers, and memory that may be
 * the same), so that one value in the flags is used up before the next
 * is made where possible: of the instructions that may go next, the first
 * that does not write the flags while those are still needed goes, or
 * else the first.  So the carry chains of the copies of an unrolled body
 * run one after the other, each through all copies, instead of trading
 * the flags at each copy, and so for each group of flags apart (as CF and
 * OF with ADX).  The nr_cin flags cin are those at top, and the nr flags
 * or registers out are needed after the body. */
void
_slp_isel_schedule(slp_mir_ptr m, slong top, const uint32_t * cin, slong nr_cin,
        const uint32_t * out, slong nr, slp_arena_ptr a)
{
    slong n = m->nr_ins - top, i, j, k, lo, done;
    slong * npred, * order, * left;
    slp_mins_struct * ins;
    slp_dag_struct D;
    uint32_t cur[3];

    if (n < 3)
        return;
    _slp_sched_start(m, cur, cin, nr_cin);

    left = _slp_arena_alloc(a, m->nr_vreg * sizeof(slong));
    for (k = 0; k < m->nr_vreg; k++)
        left[k] = 0;

    /* (in order already if, in order, none writes the flags while those
       are still needed: each then goes as the first that may) */
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            if (!(m->vreg[op[j]].flags & SLP_VREG_ZERO))
                left[op[j]]++;
    }
    for (k = 0; k < nr; k++)
        if (out[k] != SLP_NONE && m->vreg[out[k]].cls == SLP_RC_FLAGS)
            left[out[k]]++;
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        if (_slp_sched_clobbers(m, x, 0, cur, left))
            break;
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            left[op[k]]--;
        _slp_sched_written(m, x, 0, cur);
    }
    if (i == n)
        return;

    for (i = 0; i < n; i++)
        if (_MEM(m, m->ins[top + i].op, SLP_MOP_PAIR | SLP_MOP_TIED))
            return;
    if (!_slp_dag(&D, m, top, n, a))
        return;

    _slp_sched_start(m, cur, cin, nr_cin);
    for (k = 0; k < m->nr_vreg; k++)
        left[k] = 0;
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            if (!(m->vreg[op[j]].flags & SLP_VREG_ZERO))
                left[op[j]]++;
    }
    for (k = 0; k < nr; k++)
        if (out[k] != SLP_NONE && m->vreg[out[k]].cls == SLP_RC_FLAGS)
            left[out[k]]++;

    npred = _slp_arena_alloc(a, 2 * n * sizeof(slong));
    order = npred + n;
    for (i = 0; i < n; i++)
        npred[i] = D.pfirst[i + 1] - D.pfirst[i];

    for (done = 0, lo = 0; done < n; done++)
    {
        slong pick = -1, any = -1;

        while (npred[lo] < 0)
            lo++;
        for (i = lo; i < n && pick < 0; i++)
        {
            if (npred[i] != 0)
                continue;
            if (any < 0)
                any = i;
            if (!_slp_sched_clobbers(m, m->ins + top + i, 0, cur, left))
                pick = i;
        }
        if (pick < 0)
            pick = any;
        FLINT_ASSERT(pick >= 0);

        {
            const slp_mins_struct * x = m->ins + top + pick;
            const uint32_t * op = m->opnd + x->opnd;

            for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
                left[op[k]]--;
            _slp_sched_written(m, x, 0, cur);
        }
        order[done] = pick;
        npred[pick] = -1;
        for (j = D.first[pick]; j < D.first[pick + 1]; j++)
            npred[D.succ[j]]--;
    }

    ins = _slp_arena_alloc(a, n * sizeof(slp_mins_struct));
    for (i = 0; i < n; i++)
        ins[i] = m->ins[top + order[i]];
    memcpy(m->ins + top, ins, n * sizeof(slp_mins_struct));
}

/* Constants out of loops *****************************************************/

/* The flags of ops that do more than make their defs from their uses. */
#define _IMPURE (SLP_MOP_LOAD | SLP_MOP_STORE | SLP_MOP_BRANCH | SLP_MOP_VARIABLE \
        | SLP_MOP_JUMP | SLP_MOP_FLAGS | SLP_MOP_CLOBBER | SLP_MOP_CC | SLP_MOP_CARRY \
        | SLP_MOP_KEEPCARRY | SLP_MOP_INDEXED | SLP_MOP_PAIR | SLP_MOP_ONLYCARRY \
        | SLP_MOP_ONLYOVER | SLP_MOP_FOLDED)

/* Whether x of m is a target op whose def 0 is in the register of its use
 * 0. */
static int
_tied(const slp_mir_struct * m, const slp_mins_struct * x)
{
    return x->op >= SLP_MIR_TARGET && x->nr_def >= 1 && x->nr_use >= 1
        && (_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED);
}

/* A hash of x of m, its uses taken as rep[] of them. */
static ulong
_hash(const slp_mir_struct * m, const slp_mins_struct * x, const uint32_t * rep)
{
    const uint32_t * o = m->opnd + x->opnd;
    ulong h = x->op;
    slong k;

    h = h * 1000003 + x->cc;
    h = h * 1000003 + x->single;
    h = h * 1000003 + x->width;
    h = h * 1000003 + x->vec;
    h = h * 1000003 + x->aux;
    h = h * 1000003 + (ulong) x->imm;
    for (k = 0; k < x->nr_use; k++)
        h = h * 1000003 + rep[o[x->nr_def + k]];
    return h ^ (h >> 29);
}

static int
_same(const slp_mir_struct * m, const slp_mins_struct * x, const slp_mins_struct * y,
        const uint32_t * rep)
{
    const uint32_t * o = m->opnd + x->opnd, * q = m->opnd + y->opnd;
    slong k;

    if (x->op != y->op || x->nr_use != y->nr_use || x->cc != y->cc || x->single != y->single
            || x->width != y->width || x->vec != y->vec
            || x->aux != y->aux || x->imm != y->imm
            || ((m->vreg[o[0]].flags ^ m->vreg[q[0]].flags) & SLP_VREG_WIDE))
        return 0;
    for (k = 0; k < x->nr_use; k++)
        if (rep[o[x->nr_def + k]] != rep[q[y->nr_def + k]])
            return 0;
    return 1;
}

/* An instruction x is moved (and makes a constant) if it is a target op
 * with one def, a register made at or after top (so first defined there),
 * defined by x alone, not given its register before and with no flags,
 * and either takes no uses and is an op that the hook constant takes, or
 * is pure (writes nothing but its def, reads nothing but its uses: no
 * flags, no memory) and its uses are all made by moved instructions
 * before it and not given their registers.  Pure ops cannot fail, so
 * they may run where the loop would not have run them.  But a constant
 * is moved only if a pure op moved uses it: one made by a single
 * instruction is made again where it is used, if spilled (see spill.c),
 * so that moving it gains an instruction an iteration, which is not
 * worth a register through the loop.  They go to top, before anything
 * of the loop, which may branch past its body (to its exit) before its
 * first label.
 *
 * Of moved instructions with the same op, fields and uses (up to those
 * merged), the first is kept, and the others are removed, their defs
 * replaced by its in the code from top; but not one whose def a tied op
 * takes (and writes) with one whose def none does, nor those that a tied
 * op then could not take (see below). */
void
_slp_isel_hoist(slp_mir_ptr m, slong top, slong vtop, slp_arena_ptr a)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong n = m->nr_ins - top, ix, k, v, nr_vreg = m->nr_vreg, mask, nr_moved = 0, i;
    slong * ndef, * table, * cnt, * def;
    uint32_t * rep, * orig;
    uint8_t * moved, * gone, * taken;
    slp_mins_struct * buf;

    if (n <= 0 || B->constant == NULL)
        return;

    ndef = _slp_arena_alloc(a, FLINT_MAX(nr_vreg - vtop, 1) * sizeof(slong));
    rep = _slp_arena_alloc(a, nr_vreg * sizeof(uint32_t));
    moved = _slp_arena_alloc(a, n);
    gone = _slp_arena_alloc(a, n);
    orig = _slp_arena_alloc(a, n * sizeof(uint32_t));
    cnt = _slp_arena_alloc(a, FLINT_MAX(nr_vreg - vtop, 1) * sizeof(slong));
    def = _slp_arena_alloc(a, FLINT_MAX(nr_vreg - vtop, 1) * sizeof(slong));
    for (v = 0; v < nr_vreg - vtop; v++)
        ndef[v] = def[v] = 0;
    for (v = 0; v < nr_vreg; v++)
        rep[v] = (uint32_t) v;

    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def; k++)
            if (o[k] >= vtop)
                ndef[o[k] - vtop]++;
    }

    /* which to move */
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        int ok;

        moved[ix - top] = gone[ix - top] = 0;
        if (x->op < SLP_MIR_TARGET || x->nr_def != 1 || o[0] < vtop || ndef[o[0] - vtop] != 1
                || m->vreg[o[0]].reg != SLP_NOREG
                || (m->vreg[o[0]].flags & ~SLP_VREG_WIDE) != 0
                || m->vreg[o[0]].cls == SLP_RC_FLAGS)
            continue;

        if (x->nr_use == 0)
            ok = B->constant(x->op);
        else
        {
            ok = !(_slp_mop_info(m, x->op)->flags & _IMPURE);
            for (k = 0; k < x->nr_use && ok; k++)
            {
                uint32_t u = o[1 + k];

                /* (moved: made at or after top, by a moved instruction,
                   as the only def; marked below) */
                ok = (u >= vtop && ndef[u - vtop] == -1);
            }
        }
        if (ok)
        {
            moved[ix - top] = 1;
            ndef[o[0] - vtop] = -1;
        }
    }

    /* (the constants that no pure op moved uses left where they are) */
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (moved[ix - top] && x->nr_use == 0)
            moved[ix - top] = 2;
    }
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        if (moved[ix - top] && x->nr_use != 0)
            for (k = 0; k < x->nr_use; k++)
                def[o[1 + k] - vtop] = -2;
    }
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (moved[ix - top] == 2)
            moved[ix - top] = (def[m->opnd[x->opnd] - vtop] == -2);
        nr_moved += moved[ix - top];
    }

    if (nr_moved == 0)
        return;

    /* the defs that tied ops write (as the start of a constant that movk
       makes a longer one of): each has that use alone, so that one that
       is used otherwise cannot be merged with it, whichever is first */
    taken = _slp_arena_alloc(a, FLINT_MAX(nr_vreg - vtop, 1));
    for (v = 0; v < nr_vreg - vtop; v++)
        taken[v] = 0;
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t u;

        if (_tied(m, x) && (u = m->opnd[x->opnd + x->nr_def]) >= vtop)
            taken[u - vtop] = 1;
    }

    /* the same constants merged, by a table of the first of each */
    for (mask = 1; mask < 2 * nr_moved; mask = 2 * mask + 1)
        ;
    table = _slp_arena_alloc(a, (mask + 1) * sizeof(slong));
    for (i = 0; i <= mask; i++)
        table[i] = -1;
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        if (!moved[ix - top])
            continue;
        for (i = (slong) (_hash(m, x, rep) & (ulong) mask); table[i] >= 0; i = (i + 1) & mask)
            if (_same(m, x, m->ins + table[i], rep)
                    && taken[m->opnd[x->opnd] - vtop]
                        == taken[m->opnd[m->ins[table[i]].opnd] - vtop])
                break;
        if (table[i] >= 0)
        {
            gone[ix - top] = 1;
            rep[m->opnd[x->opnd]] = m->opnd[m->ins[table[i]].opnd];
        }
        else
            table[i] = ix;
    }

    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t * o = m->opnd + x->opnd;

        if (_tied(m, x))
            orig[ix - top] = o[x->nr_def];
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            o[k] = rep[o[k]];
    }

    /* A tied op (as movk) takes the register of its use 0, which must then
       have no other use: where merging gave it others, the op uses what it
       did, and the instruction making that is kept after all (and looked
       at in its turn, if tied), by the uses left of each register. */
    for (v = 0; v < nr_vreg - vtop; v++)
        cnt[v] = 0;
    for (ix = top; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        if (x->op >= SLP_MIR_TARGET && moved[ix - top])
            def[o[0] - vtop] = ix;
        for (k = x->nr_def; k < x->nr_def + x->nr_use && !gone[ix - top]; k++)
            if (o[k] >= vtop)
                cnt[o[k] - vtop]++;
    }
    for (ix = m->nr_ins - 1; ix >= top; ix--)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t * o = m->opnd + x->opnd, r, u;
        slong z;

        if (gone[ix - top] || !_tied(m, x))
            continue;
        r = o[x->nr_def];
        u = orig[ix - top];
        if (r == u || cnt[r - vtop] < 2)
            continue;
        o[x->nr_def] = u;
        cnt[r - vtop]--;
        cnt[u - vtop]++;
        z = def[u - vtop];
        gone[z - top] = 0;
        for (k = 0; k < m->ins[z].nr_use; k++)
        {
            uint32_t w = m->opnd[m->ins[z].opnd + 1 + k];

            if (w >= vtop)
                cnt[w - vtop]++;
        }
    }

    /* the moved first, then the others, each in their order */
    buf = _slp_arena_alloc(a, n * sizeof(slp_mins_struct));
    i = 0;
    for (ix = top; ix < m->nr_ins; ix++)
        if (moved[ix - top] && !gone[ix - top])
            buf[i++] = m->ins[ix];
    for (ix = top; ix < m->nr_ins; ix++)
        if (!moved[ix - top])
            buf[i++] = m->ins[ix];
    memcpy(m->ins + top, buf, i * sizeof(slp_mins_struct));
    m->nr_ins = top + i;
}

/* Constants of straight-line code *********************************************/

/* isel makes a constant wherever it is used.  Here a constant is a register
 * defined once and not given before, by a target op that takes no uses and
 * that the hook constant takes, or by a pure one whose uses are all
 * constants, as movk after movz.
 *
 * One made again is replaced by the last one made of the same value (by
 * the same ops) if
 *
 *   - that is made or used after the last label before, so that it is made
 *     whichever way the code got here, and after the end of the last loop,
 *     which it would otherwise take a register through;
 *   - it is made or used at most CONSTANT_REACH instructions before;
 *   - it takes two instructions or more, or an immediate of 64 bits on
 *     x86-64: others are not worth a register;
 *   - no tied op writes the register, as movk that of movz.
 *
 * What is then without a use goes with _slp_mir_dce.  Where registers are
 * too few, the spiller makes a constant of one instruction again, and gives
 * others a slot. */
#define CONSTANT_REACH 200

void
_slp_isel_constants(slp_mir_ptr m, slp_arena_ptr a)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong nr_vreg = m->nr_vreg, ix, k, i, mask, nr = 0;
    slong * table, * last;
    uint32_t * first, * now, * rep;
    uint8_t * ndef, * taken, * cost, * seen;

    if (B->constant == NULL)
        return;

    ndef = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    taken = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    cost = _slp_arena_alloc(a, FLINT_MAX(nr_vreg, 1));
    memset(ndef, 0, nr_vreg);
    memset(taken, 0, nr_vreg);
    memset(cost, 0, nr_vreg);
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def; k++)
            ndef[o[k]] = FLINT_MIN(ndef[o[k]] + 1, 2);
        if (_tied(m, x))
            taken[o[x->nr_def]] = 1;
        nr += (x->op >= SLP_MIR_TARGET && x->nr_use == 0 && x->nr_def == 1
                && B->constant(x->op));
    }
    if (nr < 2)
        return;

    /* first[v], for a constant v: the first of the same value;
       now[v], for a first one v: the last one made that is shared;
       last[v]: where v was last made or used;
       rep[v]: what v is replaced by */
    first = _slp_arena_alloc(a, nr_vreg * sizeof(uint32_t));
    now = _slp_arena_alloc(a, nr_vreg * sizeof(uint32_t));
    rep = _slp_arena_alloc(a, nr_vreg * sizeof(uint32_t));
    last = _slp_arena_alloc(a, nr_vreg * sizeof(slong));
    for (k = 0; k < nr_vreg; k++)
    {
        first[k] = rep[k] = (uint32_t) k;
        now[k] = SLP_NONE;
        last[k] = -1;
    }
    for (mask = 1; mask < 2 * m->nr_ins; mask = 2 * mask + 1)
        ;
    table = _slp_arena_alloc(a, (mask + 1) * sizeof(slong));
    for (i = 0; i <= mask; i++)
        table[i] = -1;

    seen = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1));
    memset(seen, 0, FLINT_MAX(m->nr_label, 1));

    nr = 0;                     /* (the last label or end of a loop) */
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        uint32_t * o = m->opnd + x->opnd, v, u;
        slong c = 1;
        int ok;

        if (x->op == SLP_MIR_LABEL)
        {
            nr = ix;
            seen[x->aux] = 1;
        }
        else if (x->op >= SLP_MIR_TARGET
                && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH) && seen[x->aux])
            nr = ix;

        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
        {
            o[k] = rep[o[k]];
            last[o[k]] = ix;
        }

        if (x->op < SLP_MIR_TARGET || x->nr_def != 1 || ndef[v = o[0]] != 1
                || m->vreg[v].reg != SLP_NOREG
                || (m->vreg[v].flags & ~SLP_VREG_WIDE) != 0 || m->vreg[v].cls == SLP_RC_FLAGS)
            continue;
        ok = (x->nr_use == 0) ? B->constant(x->op)
            : !(_slp_mop_info(m, x->op)->flags & _IMPURE);
        for (k = 0; k < x->nr_use && ok; k++)
        {
            ok = (cost[o[1 + k]] != 0);
            c += cost[o[1 + k]];
        }
        if (!ok)
            continue;
        cost[v] = (uint8_t) FLINT_MIN(c, 100);
        if (m->arch == SLP_ARCH_X86_64 && x->nr_use == 0
                && (x->imm < INT32_MIN || x->imm > (int64_t) UINT32_MAX))
            cost[v] = 2;

        for (i = (slong) (_hash(m, x, first) & (ulong) mask); table[i] >= 0; i = (i + 1) & mask)
            if (_same(m, x, m->ins + table[i], first))
                break;
        if (table[i] >= 0)
            first[v] = m->opnd[m->ins[table[i]].opnd];
        else
            table[i] = ix;

        if (taken[v] || cost[v] < 2)
            continue;
        u = now[first[v]];
        if (u != SLP_NONE && last[u] >= nr && last[u] >= ix - CONSTANT_REACH)
            rep[v] = u;
        else
        {
            now[first[v]] = v;
            last[v] = ix;
        }
    }
}
