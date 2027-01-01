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

/* Carry networks summed again, in chains that suit the target.
 *
 * In a straight run of instructions (no control op between), the ADCs
 * linked by their sums and carries form networks; a value used more than
 * once (as x in x + x) ends one network and is an atom of the next.  Each ADC of a network
 * has a column, its operands and sum being in it and its carry in the next
 * one, so that sum + B carry = a + b + cin (B = 2^64) at its column; summed
 * over the network, what it computes is
 *
 *     W = sum of its atoms B^(column of the use),
 *
 * the atoms being the operands that no ADC of the network makes, in the
 * form of its outputs: the values used outside it.  If these are a word in
 * each column 0, 1, ..., m (the digits), each value that the network uses
 * is only used there, once, and each carry it drops below column m is 0,
 * then the digits are those of W mod B^(m + 1), and the network may be
 * replaced by any other that finds them.  A dropped carry is 0 if an
 * ASSUME (of its NOT) says so, or if the atoms of the ADCs it depends on
 * sum to less than B^(its column) at most (a full product is at most
 * (B - 1)^2).
 *
 * A network of which an atom is made from what it computes itself is cut where that comes
 * back to it (see _levels), as no one sum gives both.
 *
 * The new network adds in rounds of carry chains: a chain starts at the
 * lowest column with two terms, and in each column adds the two of its
 * words that are ready first (the carry into it, or a carry term, coming
 * in), leaving the sum in the column, until it reaches a column with
 * nothing to add; in column m, its carry is dropped.  A value carried
 * around a loop is ready last, so it comes in through the last chain: for
 * r + a b + h over u words, that is one chain through r + lo + hi that h
 * does not wait for, and one adding h of u + 1 steps.
 *
 * That is for networks with a value carried around a loop among their
 * atoms, as it is the path of that value that the chains shorten, and with few
 * products to each column.  A
 * straight network with products (as a product of fixed size written out)
 * is summed by rows instead: the products, each a low word at a column
 * and its high word at the next (or one of them alone, as in a low or a
 * high product), are grouped by an operand they share, and each row adds
 * its low words (MUL) in one chain, then its high words (MULHI) in a
 * second, each made just before it is added, so that only the sum and the
 * operands are held, as summing by columns would hold every product of a
 * column.  Or the same words, in the same order, are added in chains
 * made greedily instead: from the lowest column left, a word of each
 * column (two in a column with none yet, if the column keeps more words
 * than the one below), until one is added to a column with none, with a
 * carry it cannot overflow (as a high word, at most B - 2), which ends the
 * chain: for a triangle of products (as those a_i a_j, i < j, of a
 * square), whose rows are short, so that rows take a chain more each and
 * a word made of a carry; of the two plans, that of fewer ADCs is taken.
 * Its other words (and the halves of a product in a row of its
 * own, as a square) are summed in rows of a word in each column, one
 * after the other: for the double of a sum and the squares added to it,
 * one chain adding the sum to itself, and one adding the squares.  A
 * carry out of a chain goes into the words above it, or starts a new
 * word, unless what has been added is below B^(that column) at most, when
 * it is 0.  The new instructions of such a network are made in that
 * order, and those of such networks one network after the other (as the
 * carry flag holds one chain at a time); but for a target that keeps two
 * carries apart, the two chains of a row of products are made at once,
 * the high word of each product after the low word of the next.  Networks whose outputs include
 * a carry (as an add of words carrying its carry around a loop) are left
 * as they are.  With values carried around a loop and many rows of products
 * (as in a sum of products of numbers of several words), the rows
 * are summed so too, and the values carried added in a chain after them. */

/* What a term of the new network is: a value of p, an output of a new ADC
 * (2 k for the sum of ADC k, 2 k + 1 for its carry, plus REF_NEW), or zero */
#define REF_NEW     (INT64_C(1) << 40)
#define REF_ZW      (INT64_C(1) << 42)
#define REF_ZC      (REF_ZW + 1)

/* The latency of a value carried around a loop, for ordering terms. */
#define LATE        1000
#define LATE_STEP   (-2)

/* A network with values carried around a loop is summed by rows too if it has so
 * many rows of products: by columns, it would have too many carries at once. */
#define LATE_ROWS   3

typedef struct
{
    int op;                     /* SLP_OP_ADC, or SLP_OP_MUL or MULHI (of a, b) */
    int64_t a, b, cin;
    int64_t rt;                 /* when its sum is ready, roughly */
}
slp_col_adc;

typedef struct
{
    slong first, nr;            /* its ADCs (in o->adcs) */
    slong nr_new, new0;         /* its new ADCs (in o->nw) */
    slong m;                    /* its top column */
    int ok;
    int ordered;                /* its new instructions are made in order */
    slong prod0, nr_prod;       /* the products it splits (in o->prods) */
    slong made;                 /* the instruction of the run after which all its new ones
                                   are made, at the latest (when it is rewritten) */
}
slp_col_net;

typedef struct
{
    slp_srcptr p;
    slp_ptr q;
    slp_arena_ptr a;

    /* the operand slots of each instruction, and the uses of each value */
    const uint32_t ** sl;
    slong * ustart;
    uint32_t * ulist;           /* instructions, once per use */
    uint32_t * def;             /* value -> its instruction, or SLP_NONE */
    int64_t * rt;               /* value -> when it is ready, roughly */

    /* networks */
    uint32_t * net;             /* instruction -> its network, or SLP_NONE */
    uint32_t * lidx;            /* instruction (an ADC) -> its place in it */
    slong * col;                /* instruction (an ADC) -> its column */
    uint32_t * adcs;            /* the ADCs of the networks, by network */
    slp_col_net * nets;
    slong nr_nets;
    char * drop;                /* instruction -> left out (a rewritten ADC,
                                   or a fact about one) */
    uint32_t * digit;           /* value -> its column, if a digit */
    char * in, * in2;           /* ADC of a network -> in a set, for
                                   _carry_zero (all 0 between calls) */
    ulong * ob;                 /* operand 3 i + k of ADC i of the network
                                   checked -> its bound, */
    int32_t * osrc;             /* the ADC of the network making it, or -1, */
    char * olo;                 /* whether a low half of a full product */
    char * dig;                 /* ADC i of the network checked -> whether
                                   its sum is a digit (used outside only) */
    int64_t * dref;             /* value -> the term it is now, if a digit */

    /* room used again for each network, as it is as long as the program */
    slong * at;                 /* (see _plan_rows) */
    slong * cnt;
    slong * trial;              /* (see _trial: of 3 alloc_trial) */
    slong alloc_trial;

    /* the new ADCs */
    slp_col_adc * nw;
    slong nr_nw, alloc_nw;
    slp_val * nsum;             /* new ADC -> its sum in q, or SLP_NONE */
    slong * loc;                /* new ADC -> its number in the walk, or -1 */
    uint32_t * prods;           /* the products split, by network */
    slong nr_prods, alloc_prods;

    /* copying */
    slp_val * map;
    uint32_t * imap;
    uint32_t * tmp;
    slp_val zw, zc;             /* zeros of q */
    int carries;                /* the carries the target keeps apart */
}
slp_col_struct;

static const uint32_t *
_slots(slp_srcptr p, slp_ins_srcptr ins)
{
    return (slp_ins_nr_slots(ins) <= 4) ? ins->in : p->ext + ins->in[0];
}

static int
_is_const(slp_srcptr p, slp_val v, uint64_t c)
{
    return p->vals[v].kind == SLP_VAL_CONST && p->vals[v].type != SLP_MAIN
        ? p->cst64[p->vals[v].aux] == c
        : p->vals[v].kind == SLP_VAL_CONST && p->vals[v].type == SLP_MAIN
          && _slp_word_get(GR_ENTRY(p->cst, p->vals[v].aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem) == c;
}

/* An ADC of p over words of the limb ring (not on vectors, whose carries are masks). */
static int
_adc(slp_srcptr p, slong ix)
{
    return p->ins[ix].op == SLP_OP_ADC && p->vals[p->ins[ix].out0].type == SLP_MAIN
        && p->vals[p->ins[ix].out0].lanes == 1 && _slp_ctx_limb(p->ctx) == 64;
}

/* Analysis *******************************************************************/

static void
_defs(slp_col_struct * o)
{
    slp_srcptr p = o->p;
    slong nv = FLINT_MAX(p->nr_vals, 1), ix, k;

    o->sl = _slp_arena_alloc(o->a, FLINT_MAX(p->nr_ins, 1) * sizeof(const uint32_t *));
    for (ix = 0; ix < p->nr_ins; ix++)
        o->sl[ix] = _slots(p, p->ins + ix);
    o->def = _slp_arena_alloc(o->a, nv * sizeof(uint32_t));
    for (k = 0; k < p->nr_vals; k++)
        o->def[k] = (p->vals[k].kind == SLP_VAL_INS) ? p->vals[k].aux : SLP_NONE;
}

static void
_uses(slp_col_struct * o)
{
    slp_srcptr p = o->p;
    slong nv = FLINT_MAX(p->nr_vals, 1), ix, k;

    o->ustart = _slp_arena_alloc(o->a, (nv + 1) * sizeof(slong));
    memset(o->ustart, 0, (nv + 1) * sizeof(slong));

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        const uint32_t * s = o->sl[ix];

        for (k = 0; k < p->ins[ix].nr_in; k++)
            if (s[k] != SLP_NONE)
                o->ustart[s[k] + 1]++;
    }
    for (k = 0; k < nv; k++)
        o->ustart[k + 1] += o->ustart[k];
    o->ulist = _slp_arena_alloc(o->a, FLINT_MAX(o->ustart[nv], 1) * sizeof(uint32_t));
    {
        slong * fill = _slp_arena_alloc(o->a, nv * sizeof(slong));

        memcpy(fill, o->ustart, nv * sizeof(slong));
        for (ix = 0; ix < p->nr_ins; ix++)
        {
            const uint32_t * s = o->sl[ix];

            for (k = 0; k < p->ins[ix].nr_in; k++)
                if (s[k] != SLP_NONE)
                    o->ulist[fill[s[k]]++] = (uint32_t) ix;
        }
    }
}

/* When each value is ready, roughly: in cycles from the start of its
 * straight run, a value carried around a loop being ready last. */
static void
_ready(slp_col_struct * o)
{
    slp_srcptr p = o->p;
    slong nv = FLINT_MAX(p->nr_vals, 1), ix, k;

    o->rt = _slp_arena_alloc(o->a, nv * sizeof(int64_t));
    memset(o->rt, 0, nv * sizeof(int64_t));
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = o->sl[ix];
        unsigned op = ins->op;
        int64_t t = 0;

        if (op == SLP_OP_LOOP_BEGIN || op == SLP_OP_DO_BEGIN)
        {
            for (k = (op == SLP_OP_LOOP_BEGIN); k < ins->nr_out; k++)
                o->rt[ins->out0 + k] = LATE;
            continue;
        }
        if (op <= SLP_OP_FI)
            continue;
        for (k = 0; k < ins->nr_in; k++)
            if (s[k] != SLP_NONE)
                t = FLINT_MAX(t, o->rt[s[k]]);
        for (k = 0; k < ins->nr_out; k++)
            o->rt[ins->out0 + k] = t + ((op == SLP_OP_LOAD || op == SLP_OP_LOAD_IF) ? 4
                : (op == SLP_OP_MULFULL) ? 3 + k
                : (op == SLP_OP_MUL || op == SLP_OP_MULLO) ? 3
                : (op == SLP_OP_MULHI) ? 4 : 1);
    }
}

static uint32_t
_find(uint32_t * up, uint32_t x)
{
    while (up[x] != x)
        x = up[x] = up[up[x]];
    return x;
}

/* Links the ADCs of the same straight run, and of the same level, by values. */
static void
_link(slp_col_struct * o, uint32_t * up, uint32_t * size, const uint32_t * run, const uint32_t * level)
{
    slp_srcptr p = o->p;
    slong ix, k;

    for (ix = 0; ix < p->nr_ins; ix++)
    {
        up[ix] = (uint32_t) ix;
        size[ix] = 1;
    }
    for (ix = 0; ix < p->nr_ins; ix++)
        if (_adc(p, ix))
            for (k = 0; k < 3; k++)
            {
                slp_val v = p->ins[ix].in[k];
                uint32_t d = o->def[v];

                /* (a value used more than once, as x in x + x, ends one
                   network and is an atom of the next) */
                if (d != SLP_NONE && _adc(p, d) && run[d] == run[ix] && level[d] == level[ix]
                        && o->ustart[v + 1] - o->ustart[v] == 1)
                {
                    /* (the smaller set under the larger) */
                    uint32_t r = _find(up, d), s = _find(up, (uint32_t) ix);

                    if (r != s)
                    {
                        if (size[r] > size[s])
                            FLINT_SWAP(uint32_t, r, s);
                        up[r] = s;
                        size[s] += size[r];
                    }
                }
            }
}

/* The most instructions looked at for levels, by those of the program. */
#define LEVEL_WORK 32

/* Whether v is a word of a product that the network of root r adds. */
static int
_adds(const slp_col_struct * o, uint32_t * up, uint32_t r, slp_val v)
{
    unsigned op = o->p->ins[o->def[v]].op;
    slong u;

    if (op != SLP_OP_MULFULL && op != SLP_OP_MUL && op != SLP_OP_MULHI)
        return 0;
    for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
        if (_adc(o->p, o->ulist[u]) && _find(up, o->ulist[u]) == r)
            return 1;
    return 0;
}

/* Where what a network makes, or a product that it adds, is used for an atom of itself (as
 * in Montgomery's reduction, whose rows are multiples u n with u made from the sum of those
 * before, or from the lowest word of the product reduced), the level of each of its ADCs: how
 * often a path to it leaves the network and comes back.  Others are 0. */
static int
_levels(uint32_t * level, slp_col_struct * o, uint32_t * up, const uint32_t * size)
{
    slp_srcptr p = o->p;
    slong ni = FLINT_MAX(p->nr_ins, 1), ix, k, y, first, work = 0;
    slong * last = _slp_arena_alloc(o->a, ni * sizeof(slong));
    uint32_t * lev = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    char * seen = _slp_arena_alloc(o->a, ni);
    int any = 0;

    memset(seen, 0, ni);
    for (ix = 0; ix < p->nr_ins; ix++)
        if (_adc(p, ix))
            last[_find(up, (uint32_t) ix)] = ix;
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        uint32_t r, most = 0;

        if (!_adc(p, ix) || size[r = _find(up, (uint32_t) ix)] < 2 || seen[r])
            continue;
        seen[r] = 1;
        work += last[r] - ix + 1;
        if (work > LEVEL_WORK * ni)
            break;
        /* (from the products just before it on) */
        for (first = ix; first > 0 && p->ins[first - 1].op > SLP_OP_FI && !_adc(p, first - 1); first--)
            ;
        work += ix - first;
        for (y = first; y <= last[r]; y++)
        {
            int in = _adc(p, y) && _find(up, (uint32_t) y) == r;

            lev[y] = 0;
            for (k = 0; k < p->ins[y].nr_in; k++)
            {
                uint32_t v = o->sl[y][k], d = (v == SLP_NONE) ? SLP_NONE : o->def[v];

                if (d != SLP_NONE && (slong) d >= first && (slong) d < y)
                    lev[y] = FLINT_MAX(lev[y], lev[d] + (!in && (_adc(p, d) ? _find(up, d) == r : _adds(o, up, r, v))));
            }
            if (in)
                most = FLINT_MAX(most, lev[y]);
        }
        for (y = ix; y <= last[r] && most != 0; y++)
            if (_adc(p, y) && _find(up, (uint32_t) y) == r)
                level[y] = lev[y];
        any |= (most != 0);
    }
    return any;
}

/* The networks: the ADCs linked by values, in straight runs, and of one level. */
static void
_networks(slp_col_struct * o)
{
    slp_srcptr p = o->p;
    slong ni = FLINT_MAX(p->nr_ins, 1), ix, k, nr = 0;
    uint32_t * up = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    uint32_t * size = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    uint32_t * run = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    uint32_t * level = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    slong * count;

    o->net = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        o->net[ix] = SLP_NONE;
        level[ix] = 0;
        /* (the straight run it is in: control ops end them) */
        run[ix] = (ix == 0) ? 0 : run[ix - 1] + (p->ins[ix].op <= SLP_OP_FI || p->ins[ix - 1].op <= SLP_OP_FI);
    }

    _link(o, up, size, run, level);
    if (_levels(level, o, up, size))
        _link(o, up, size, run, level);

    /* numbered by their first ADC */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (_adc(p, ix))
        {
            uint32_t r = _find(up, (uint32_t) ix);

            if (o->net[r] == SLP_NONE)
                o->net[r] = (uint32_t) nr++;
            o->net[ix] = o->net[r];
        }

    o->nr_nets = nr;
    o->nets = _slp_arena_alloc(o->a, FLINT_MAX(nr, 1) * sizeof(slp_col_net));
    count = _slp_arena_alloc(o->a, (nr + 1) * sizeof(slong));
    memset(count, 0, (nr + 1) * sizeof(slong));
    for (ix = 0; ix < p->nr_ins; ix++)
        if (o->net[ix] != SLP_NONE)
            count[o->net[ix] + 1]++;
    for (k = 0; k < nr; k++)
    {
        count[k + 1] += count[k];
        o->nets[k].first = count[k];
        o->nets[k].nr = count[k + 1] - count[k];
        o->nets[k].ok = 0;
        o->nets[k].ordered = 0;
        o->nets[k].prod0 = o->nets[k].nr_prod = 0;
    }
    o->adcs = _slp_arena_alloc(o->a, FLINT_MAX(count[nr], 1) * sizeof(uint32_t));
    o->lidx = _slp_arena_alloc(o->a, ni * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
        if (o->net[ix] != SLP_NONE)
        {
            o->lidx[ix] = (uint32_t) (count[o->net[ix]] - o->nets[o->net[ix]].first);
            o->adcs[count[o->net[ix]]++] = (uint32_t) ix;
        }
}

/* Whether v (a carry) is only used by NOTs that only ASSUMEs use: a carry
 * said to be 0. */
static int
_assumed_zero(const slp_col_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    slong u, w;

    if (o->ustart[v + 1] == o->ustart[v])
        return 0;
    for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
    {
        slp_ins_srcptr n = p->ins + o->ulist[u];

        if (n->op != SLP_OP_NOT)
            return 0;
        for (w = o->ustart[n->out0]; w < o->ustart[n->out0 + 1]; w++)
            if (p->ins[o->ulist[w]].op != SLP_OP_ASSUME)
                return 0;
    }
    return 1;
}

/* The uses of v by the network nt: their number, and *other set to the
 * number of other uses. */
static slong
_net_uses(const slp_col_struct * o, slp_val v, uint32_t nt, slong * other)
{
    slong u, n = 0;

    *other = 0;
    for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
    {
        if (o->net[o->ulist[u]] == nt)
            n++;
        else
            (*other)++;
    }
    return n;
}

/* w (of len limbs, for columns base, base + 1, ...) += t B^c. */
static void
_add_at(ulong * w, slong len, slong c, ulong t)
{
    for ( ; t != 0 && c < len; c++)
    {
        w[c] += t;
        t = (w[c] < t);
    }
}

/* An upper bound on operand k (0, 1: a word, 2: a carry) of ADC x, as an
 * input of a set of ADCs that does not make it. */
static ulong
_operand_bound(const slp_col_struct * o, slong x, slong k)
{
    slp_srcptr p = o->p;
    slp_val v = p->ins[x].in[k];
    uint32_t d = o->def[v];
    slp_val_info_srcptr info = p->vals + v;

    if (info->kind == SLP_VAL_CONST)
        return (k == 2) ? p->cst64[info->aux]
            : _slp_word_get(GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem), p->ctx->sizeof_elem);
    if (k == 2)
        return 1;
    if (d != SLP_NONE && o->net[d] != o->net[x]
            && ((p->ins[d].op == SLP_OP_MULFULL && v == p->ins[d].out0 + 1) || p->ins[d].op == SLP_OP_MULHI))
        return UWORD_MAX - 1;
    return UWORD_MAX;
}

/* The most ADCs (besides the one of the carry) that sets are formed of,
 * and the most of them in a set when trying subsets. */
#define NEAR        10
#define SUBSET      4

/* Whether the inputs of the set S (set[0], ..., set[nr - 1], marked in
 * in) of ADCs of N are below B^(top + 1) at most, S being within d - 1
 * columns of top. */
static int
_fits(slp_col_struct * o, const slp_col_net * N, const slong * set, slong nr,
        const char * in, slong top, slong d)
{
    slp_srcptr p = o->p;
    slp_val iv[3 * (NEAR + 1)];
    slong ic[3 * (NEAR + 1)], i, i2, k, ni = 0, base = top - d - 1, len = d + 3;
    ulong ib[3 * (NEAR + 1)], w[NEAR + 4];

    char lo[3 * (NEAR + 1)];
    int any_lo = 0;

    for (i = 0; i < nr; i++)
    {
        slong x = o->adcs[N->first + set[i]], j = 3 * set[i];

        for (k = 0; k < 3; k++)
        {
            int32_t y = o->osrc[j + k];

            if (y >= 0 && in[y])
                continue;
            iv[ni] = p->ins[x].in[k];
            ic[ni] = o->col[x] - base;
            lo[ni] = o->olo[j + k];
            any_lo |= lo[ni];
            ib[ni++] = o->ob[j + k];
        }
    }

    /* pairs of halves of a full product: (B - 1)^2 = 1 + (B - 2) B */
    for (i = 0; i < ni && any_lo; i++)
    {
        if (!lo[i] || iv[i] == SLP_NONE)
            continue;
        for (i2 = 0; i2 < ni; i2++)
            if (iv[i2] == iv[i] + 1 && ic[i2] == ic[i] + 1 && ib[i2] == UWORD_MAX - 1)
                break;
        if (i2 < ni)
        {
            ib[i] = 1;
            iv[i2] = SLP_NONE;      /* (paired) */
            iv[i] = SLP_NONE;
        }
    }

    memset(w, 0, len * sizeof(ulong));
    for (i = 0; i < ni; i++)
        _add_at(w, len, ic[i], ib[i]);
    for (i = top + 1 - base; i < len && w[i] == 0; i++)
        ;
    return i == len;
}

/* Whether the carry of near[0] is 0 by the first level near[0], ...,
 * near[n1 - 1] of _carry_zero, closed: with every ADC, within d - 1
 * columns of top, whose sum and carry are both used, by the set only,
 * again and again. */
static int
_closed_fits(slp_col_struct * o, const slp_col_net * N, const slong * near,
        slong n1, slong top, slong d)
{
    slp_srcptr p = o->p;
    char * in2 = o->in2;
    slong set[NEAR + 1], ns = n1, added = 1, m, u, i, k;
    int r;

    for (i = 0; i < n1; i++)
    {
        set[i] = near[i];
        in2[near[i]] = 1;
    }
    while (added && ns <= NEAR)
    {
        added = 0;
        for (m = 0; m < ns && ns <= NEAR; m++)
            for (k = 0; k < 3 && ns <= NEAR; k++)
            {
                slong x = o->adcs[N->first + set[m]];
                uint32_t y = o->def[p->ins[x].in[k]];
                slp_val v;
                int all = 1;

                if (y == SLP_NONE || o->net[y] != o->net[x] || in2[o->lidx[y]]
                        || o->col[y] + d < top)
                    continue;
                for (v = p->ins[y].out0; v <= p->ins[y].out0 + 1; v++)
                {
                    if (o->ustart[v] == o->ustart[v + 1])
                        all = 0;
                    for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
                        if (o->net[o->ulist[u]] != o->net[x] || !in2[o->lidx[o->ulist[u]]])
                            all = 0;
                }
                if (!all)
                    continue;
                in2[o->lidx[y]] = 1;
                set[ns++] = o->lidx[y];
                added = 1;
            }
    }
    r = _fits(o, N, set, ns, in2, top, d);
    for (i = 0; i < ns; i++)
        in2[set[i]] = 0;
    return r;
}

/* Whether the carry of ADC j of N (dropped) is 0.  For any set S of the
 * ADCs of a network, what its outputs add up to (each a column higher for
 * a carry) is what its inputs do; so the carry is 0 if the inputs of S,
 * with that ADC in it, are below B^(its column + 1) at most.  A full
 * product whose halves are both inputs (the high one a column up) is at
 * most (B - 1)^2.  S is tried as the ADC alone; as the first level of
 * those its carry depends on, with every ADC whose sum and carry are both
 * used, by S only, again and again (as an ADC adding a product's low half
 * under the one adding the high half: the most common, as in a row of a
 * product); as the ADCs it depends on through up to 1, 2 and 3 others (a
 * level may take in more, as an ADC making a larger sum of an input of S,
 * or one whose carry is dropped, which S would count no longer as 0); then
 * as the ADC with up to SUBSET of these (the nearest NEAR), fewest
 * first. */
static int
_carry_zero(slp_col_struct * o, const slp_col_net * N, slong j)
{
    slong near[NEAR + 1], set[NEAR + 1], pick[SUBSET + 1];
    slong n1 = 1;
    char * in = o->in;
    slong top = o->col[o->adcs[N->first + j]], nr = 0, done = 0, d, i, k, size;
    int r = 0;

    in[j] = 1;
    near[nr++] = j;

    for (d = 0; d <= 3; d++)
    {
        slong end = nr;

        if (_fits(o, N, near, nr, in, top, d))
        {
            r = 1;
            goto done;
        }

        /* the ADCs making inputs of S, a level further */
        for (i = done; i < end; i++)
        {
            for (k = 0; k < 3; k++)
            {
                int32_t y = o->osrc[3 * near[i] + k];

                if (y >= 0 && !in[y] && nr <= NEAR)
                {
                    in[y] = 1;
                    near[nr++] = y;
                }
            }
        }
        done = end;
        if (d == 0)
        {
            n1 = nr;
            /* (within 4 columns, the most the levels go) */
            if (n1 > 1 && _closed_fits(o, N, near, n1, top, 4))
            {
                r = 1;
                goto done;
            }
        }
        if (nr == end)
            break;
    }
    d = FLINT_MIN(d, 3) + 1;

    /* subsets of near[1], ..., near[nr - 1], with near[0] */
    for (size = 1; size <= SUBSET && size < nr; size++)
    {
        for (i = 0; i < size; i++)
            pick[i] = 1 + i;
        for (;;)
        {
            for (i = 0; i < nr; i++)
                in[near[i]] = 0;
            set[0] = near[0];
            in[near[0]] = 1;
            for (i = 0; i < size; i++)
            {
                set[1 + i] = near[pick[i]];
                in[near[pick[i]]] = 1;
            }
            if (_fits(o, N, set, size + 1, in, top, d))
            {
                r = 1;
                goto done;
            }

            /* the next choice of size from 1, ..., nr - 1 */
            for (i = size - 1; i >= 0 && pick[i] == nr - size + i; i--)
                ;
            if (i < 0)
                break;
            pick[i]++;
            for (k = i + 1; k < size; k++)
                pick[k] = pick[k - 1] + 1;
        }
    }

done:
    for (i = 0; i < nr; i++)
        in[near[i]] = 0;
    return r;
}

/* Columns of the ADCs of N, from 0: returns 0 if they disagree. */
static int
_columns(slp_col_struct * o, const slp_col_net * N)
{
    slp_srcptr p = o->p;
    char * set = _slp_arena_alloc(o->a, N->nr);
    slong * queue = _slp_arena_alloc(o->a, N->nr * sizeof(slong));
    slong nq = 0, head = 0, i, k, u, lo;

    memset(set, 0, N->nr);
    set[0] = 1;
    o->col[o->adcs[N->first]] = 0;
    queue[nq++] = 0;

    while (head < nq)
    {
        slong x = o->adcs[N->first + queue[head++]];

        /* the ADCs making its operands */
        for (k = 0; k < 3; k++)
        {
            uint32_t d = o->def[p->ins[x].in[k]];
            slong c = o->col[x] - (k == 2);     /* (a carry comes from below) */

            if (d == SLP_NONE || o->net[d] != o->net[x])
                continue;
            i = o->lidx[d];
            if (set[i] && o->col[d] != c)
                return 0;
            if (!set[i])
            {
                set[i] = 1;
                o->col[d] = c;
                queue[nq++] = i;
            }
        }
        /* the ADCs using its outputs */
        for (k = 0; k < 2; k++)
        {
            slp_val v = p->ins[x].out0 + (slp_val) k;

            for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
            {
                uint32_t y = o->ulist[u];
                slong c = o->col[x] + k;

                if (o->net[y] != o->net[x])
                    continue;
                i = o->lidx[y];
                if (set[i] && o->col[y] != c)
                    return 0;
                if (!set[i])
                {
                    set[i] = 1;
                    o->col[y] = c;
                    queue[nq++] = i;
                }
            }
        }
    }

    lo = WORD_MAX;
    for (i = 0; i < N->nr; i++)
        lo = FLINT_MIN(lo, o->col[o->adcs[N->first + i]]);
    for (i = 0; i < N->nr; i++)
        o->col[o->adcs[N->first + i]] -= lo;
    return 1;
}

/* Whether v is carried by a loop (not its index). */
static int
_is_late(const slp_col_struct * o, slp_val v)
{
    slp_srcptr p = o->p;
    uint32_t d = o->def[v];

    return d != SLP_NONE && ((p->ins[d].op == SLP_OP_LOOP_BEGIN && v != p->ins[d].out0)
                              || p->ins[d].op == SLP_OP_DO_BEGIN);
}

/* Whether a value carried around a loop is an atom of N. */
static int
_carries_late(const slp_col_struct * o, const slp_col_net * N)
{
    slp_srcptr p = o->p;
    slong i, k;

    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        for (k = 0; k < 3; k++)
            if (_is_late(o, p->ins[x].in[k]))
                return 1;
    }
    return 0;
}

/* Whether N may be summed again; its digits are then recorded. */
static int
_check(slp_col_struct * o, slp_col_net * N, uint32_t nt)
{
    slp_srcptr p = o->p;
    slong i, k, m = -1, other;
    char * seen;

    if (N->nr < 2 || !_columns(o, N))
        return 0;

    o->dig = _slp_arena_alloc(o->a, N->nr);
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        for (k = 0; k < 2; k++)
        {
            slp_val v = p->ins[x].out0 + (slp_val) k;
            slong n = _net_uses(o, v, nt, &other);

            if (k == 0)
                o->dig[i] = (n == 0);
            if (n > 1 || (n == 1 && other > 0))
                return 0;
            if (n == 1)
                continue;
            /* (a sum not used is a digit too, as the lowest of a row of Montgomery's reduction,
               which is 0) */
            if (k == 0)
                m = FLINT_MAX(m, o->col[x]);
            else if (other > 0 && !_assumed_zero(o, v))
                return 0;               /* a carry used outside */
        }
    }

    /* one digit in each column 0, ..., m, and no ADC above m */
    seen = _slp_arena_alloc(o->a, m + 2);
    memset(seen, 0, m + 2);
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        if (o->col[x] > m)
            return 0;
        if (o->dig[i])
        {
            if (seen[o->col[x]])
                return 0;
            seen[o->col[x]] = 1;
        }
    }
    for (k = 0; k <= m; k++)
        if (!seen[k])
            return 0;

    /* the carries dropped are 0, but out of the top (the digits are the sum
       of the atoms mod B^(m + 1) without them) */
    o->in = _slp_arena_alloc(o->a, 2 * N->nr);
    o->in2 = o->in + N->nr;
    memset(o->in, 0, 2 * N->nr);
    o->ob = _slp_arena_alloc(o->a, 3 * N->nr * sizeof(ulong));
    o->osrc = _slp_arena_alloc(o->a, 3 * N->nr * sizeof(int32_t));
    o->olo = _slp_arena_alloc(o->a, 3 * N->nr);
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        for (k = 0; k < 3; k++)
        {
            slp_val v = p->ins[x].in[k];
            uint32_t y = o->def[v];

            o->ob[3 * i + k] = _operand_bound(o, x, k);
            o->osrc[3 * i + k] = (y != SLP_NONE && o->net[y] == o->net[x]) ? (int32_t) o->lidx[y] : -1;
            o->olo[3 * i + k] = (y != SLP_NONE && p->ins[y].op == SLP_OP_MULFULL && v == p->ins[y].out0);
        }
    }
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];
        slp_val v = p->ins[x].out0 + 1;

        if (o->ustart[v + 1] == o->ustart[v] && o->col[x] < m && !_carry_zero(o, N, i))
            return 0;
    }

    N->m = m;
    return 1;
}

/* The new network ****************************************************/

typedef struct
{
    int64_t * w;                /* words of each column */
    slong * nw;
    int64_t * c;                /* carries of each column */
    slong * nc;
    slong cap;
}
slp_col_terms;

static int64_t
_rt(const slp_col_struct * o, int64_t r)
{
    if (r >= REF_ZW)
        return 0;
    if (r >= REF_NEW)
        return o->nw[(r - REF_NEW) / 2].rt;
    return o->rt[r];
}

/* Takes the term of list t (of n) that is ready first. */
static int64_t
_take(const slp_col_struct * o, int64_t * t, slong * n)
{
    slong i, best = 0;
    int64_t r;

    for (i = 1; i < *n; i++)
        if (_rt(o, t[i]) < _rt(o, t[best]))
            best = i;
    r = t[best];
    t[best] = t[--*n];
    return r;
}

static int64_t
_new_adc(slp_col_struct * o, int64_t a, int64_t b, int64_t cin)
{
    slp_col_adc * x;

    if (o->nr_nw == o->alloc_nw)
    {
        o->alloc_nw = FLINT_MAX(16, 2 * o->alloc_nw);
        o->nw = flint_realloc(o->nw, o->alloc_nw * sizeof(slp_col_adc));
        o->loc = flint_realloc(o->loc, o->alloc_nw * sizeof(slong));
    }
    x = o->nw + o->nr_nw;
    x->op = SLP_OP_ADC;
    x->a = a;
    x->b = b;
    x->cin = cin;
    x->rt = FLINT_MAX(FLINT_MAX(_rt(o, a), _rt(o, b)), _rt(o, cin)) + 1;
    return REF_NEW + 2 * (o->nr_nw++);
}

/* The new ADCs of N, and its digits as terms; returns 0 if it does not
 * come down to a word a column (which should not happen). */
static int
_plan(slp_col_struct * o, slp_col_net * N, uint32_t nt)
{
    slp_srcptr p = o->p;
    slong m = N->m, i, k, steps = 0, cap = 0;
    slp_col_terms T;

    for (i = 0; i < N->nr; i++)
        cap += 3;
    cap += m + 2;
    T.w = _slp_arena_alloc(o->a, (m + 1) * cap * sizeof(int64_t));
    T.c = _slp_arena_alloc(o->a, (m + 1) * cap * sizeof(int64_t));
    T.nw = _slp_arena_alloc(o->a, (m + 1) * sizeof(slong));
    T.nc = _slp_arena_alloc(o->a, (m + 1) * sizeof(slong));
    memset(T.nw, 0, (m + 1) * sizeof(slong));
    memset(T.nc, 0, (m + 1) * sizeof(slong));

    /* the atoms, by column (zeros left out) */
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i], c = o->col[x];

        for (k = 0; k < 3; k++)
        {
            slp_val v = p->ins[x].in[k];
            uint32_t d = o->def[v];

            if (d != SLP_NONE && o->net[d] == nt)
                continue;
            if (_is_const(p, v, 0))
                continue;
            if (k < 2)
                T.w[c * cap + T.nw[c]++] = v;
            else
                T.c[c * cap + T.nc[c]++] = v;
        }
    }

    N->new0 = o->nr_nw;
    for (;;)
    {
        int64_t cy = -1;

        for (k = 0; k <= m && T.nw[k] + T.nc[k] < 2; k++)
            ;
        if (k > m)
            break;

        for ( ; k <= m; k++)
        {
            int64_t * w = T.w + k * cap, * c = T.c + k * cap, a, b, cin, r;

            if (++steps > 64 * cap)
                return 0;
            if (T.nw[k] >= 2)
            {
                a = _take(o, w, T.nw + k);
                b = _take(o, w, T.nw + k);
                cin = (cy >= 0) ? cy : (T.nc[k] > 0) ? _take(o, c, T.nc + k) : REF_ZC;
            }
            else if (T.nw[k] == 1 && (cy >= 0 || T.nc[k] > 0))
            {
                a = _take(o, w, T.nw + k);
                b = REF_ZW;
                cin = (cy >= 0) ? cy : _take(o, c, T.nc + k);
            }
            else if (T.nw[k] == 0 && T.nc[k] > 0 && (cy >= 0 || T.nc[k] > 1))
            {
                /* a carry made a word, to add the other to (its own carry
                   being 0), in this column again */
                w[T.nw[k]++] = _new_adc(o, REF_ZW, REF_ZW, _take(o, c, T.nc + k));
                k--;
                continue;
            }
            else
            {
                if (cy >= 0)
                    c[T.nc[k]++] = cy;
                break;
            }
            r = _new_adc(o, a, b, cin);
            w[T.nw[k]++] = r;
            cy = (k < m) ? r + 1 : -1;
        }
    }

    /* a carry alone becomes a word */
    for (k = 0; k <= m; k++)
    {
        if (T.nw[k] == 0 && T.nc[k] == 1)
            T.w[k * cap + T.nw[k]++] = _new_adc(o, REF_ZW, REF_ZW, T.c[k * cap + --T.nc[k]]);
        else if (T.nw[k] == 0 && T.nc[k] == 0)
            T.w[k * cap + T.nw[k]++] = REF_ZW;
        if (T.nw[k] != 1 || T.nc[k] != 0)
            return 0;
    }
    N->nr_new = o->nr_nw - N->new0;

    /* the outputs are the digits */
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        if (o->dig[i])
            o->dref[p->ins[x].out0] = T.w[o->col[x] * cap];
    }
    return 1;
}

/* A new MUL or MULHI of values a and b of p. */
static int64_t
_new_mul(slp_col_struct * o, int op, slp_val a, slp_val b)
{
    int64_t r = _new_adc(o, a, b, REF_ZW);

    o->nw[o->nr_nw - 1].op = op;
    o->nw[o->nr_nw - 1].rt = FLINT_MAX(o->rt[a], o->rt[b]) + 3;
    return r;
}

/* The sum of a row plan being made: the word of each column (or -1), a
 * bound on what has been added (over len words), and the carry of the
 * chain (or -1). */
typedef struct
{
    int64_t * acc;
    ulong * bound;
    slong m, len;
    int64_t cy;
}
slp_col_rows;

/* Adds term t at column c, with the carry of the chain. */
static void
_row_step(slp_col_struct * o, slp_col_rows * R, slong c, int64_t t)
{
    int64_t r;

    if (c > R->m)
    {
        R->cy = -1;             /* (above the top: nothing) */
        return;
    }
    if (R->acc[c] < 0 && R->cy < 0)
    {
        R->acc[c] = t;
        return;
    }
    r = _new_adc(o, (R->acc[c] < 0) ? REF_ZW : R->acc[c], t, (R->cy < 0) ? REF_ZC : R->cy);
    R->acc[c] = r;
    R->cy = (c < R->m) ? r + 1 : -1;
}

/* Adds the carry of the chain from column c up. */
static void
_row_finish(slp_col_struct * o, slp_col_rows * R, slong c)
{
    slong k;

    for ( ; R->cy >= 0 && c <= R->m; c++)
    {
        if (R->acc[c] < 0)
        {
            /* (0 if what was added is below B^c) */
            for (k = c; k < R->len && R->bound[k] == 0; k++)
                ;
            if (k < R->len)
                R->acc[c] = _new_adc(o, REF_ZW, REF_ZW, R->cy);
            break;
        }
        _row_step(o, R, c, REF_ZW);
    }
    R->cy = -1;
}

/* A product in a row plan: the instruction making it (MULFULL, MUL or
 * MULHI), the column of its low half, its halves as atoms (or -1), and
 * whether it is made again (else it is kept, as a MULFULL whose low half
 * is a digit already). */
typedef struct
{
    uint32_t d;
    slong c, lo, hi;
    int split;
}
slp_col_prod;

/* Adds the low half of product x to the chain of R: B - 1 (or a carry
 * passing a product without one). */
static void
_row_lo(slp_col_struct * o, slp_col_rows * R, const slp_col_prod * x, const slp_val * av)
{
    slp_ins_srcptr y = o->p->ins + x->d;

    if (x->lo < 0)
    {
        if (R->cy >= 0)
            _row_step(o, R, x->c, REF_ZW);
        return;
    }
    _add_at(R->bound, R->len, x->c, UWORD_MAX);
    _row_step(o, R, x->c, x->split ? _new_mul(o, SLP_OP_MUL, y->in[0], y->in[1]) : av[x->lo]);
}

/* Adds the high half of product x to the chain of R: with the low, the
 * product is (B - 1)^2, so (B - 1) (B - 2) = 2 + (B - 3) B more; alone,
 * B - 2. */
static void
_row_hi(slp_col_struct * o, slp_col_rows * R, const slp_col_prod * x, const slp_val * av)
{
    slp_ins_srcptr y = o->p->ins + x->d;

    if (x->hi < 0)
    {
        if (R->cy >= 0)
            _row_step(o, R, x->c + 1, REF_ZW);
        return;
    }
    if (x->lo >= 0)
    {
        _add_at(R->bound, R->len, x->c, 2);
        _add_at(R->bound, R->len, x->c + 1, UWORD_MAX - 2);
    }
    else
        _add_at(R->bound, R->len, x->c + 1, UWORD_MAX - 1);
    _row_step(o, R, x->c + 1, x->split ? _new_mul(o, SLP_OP_MULHI, y->in[0], y->in[1]) : av[x->hi]);
}

/* Adds the products row[0], ..., row[len - 1] of a row (in columns one
 * after the other): the low halves in one chain, then the high halves; or,
 * for a target of two carries, the two chains at once, the high half of
 * each product after the low half of the next (which made the word it is
 * added to), so that the target may keep their carries apart (on x86-64,
 * by adcx and adox). */
static void
_row_products(slp_col_struct * o, slp_col_rows * R, const slp_col_prod * P,
        const slong * row, slong len, const slp_val * av)
{
    slong i, c = P[row[len - 1]].c;
    int64_t lo_cy, hi_cy;

    if (o->carries < 2 || len < 2)
    {
        for (i = 0; i < len; i++)
            _row_lo(o, R, P + row[i], av);
        _row_finish(o, R, c + 1);
        for (i = 0; i < len; i++)
            _row_hi(o, R, P + row[i], av);
        _row_finish(o, R, c + 2);
        return;
    }

    /* (R holds the carry of one chain: the other's is swapped in) */
    _row_lo(o, R, P + row[0], av);
    lo_cy = R->cy;
    hi_cy = -1;
    for (i = 1; i < len; i++)
    {
        R->cy = lo_cy;
        _row_lo(o, R, P + row[i], av);
        lo_cy = R->cy;
        R->cy = hi_cy;
        _row_hi(o, R, P + row[i - 1], av);
        hi_cy = R->cy;
    }
    R->cy = lo_cy;
    if (R->acc[c + 1] < 0 && lo_cy >= 0 && hi_cy >= 0 && P[row[len - 1]].hi >= 0 && c + 1 <= R->m)
    {
        /* the column above the row empty: the carry of the low chain goes
           into the last high half (at most B - 2, so that it carries
           nothing), then that of the high chain, as hi + 0 + CF, + 0 + OF,
           rather than into a word of its own, 0 + 0 + CF, + hi + OF */
        _row_hi(o, R, P + row[len - 1], av);
        R->cy = hi_cy;
        _row_finish(o, R, c + 1);
        return;
    }
    _row_finish(o, R, c + 1);
    R->cy = hi_cy;
    _row_hi(o, R, P + row[len - 1], av);
    _row_finish(o, R, c + 2);
}


/* A plan of a network for _plan_rows: its rows, listed in row[] from
 * rstart[r], of products (rkind 1), of words (0) or none (2), in the order
 * ord. */
typedef struct
{
    slong * row, * rstart, * ord;
    char * rkind;
    slong nrow;
}
slp_col_plan;

/* Starts the sum R of a plan with the carries. */
static void
_plan_carries(slp_col_struct * o, slp_col_rows * R, const slp_val * av,
        const slong * ac, const ulong * ab, const char * carry, slong na)
{
    slong i, k;

    for (k = 0; k <= R->m; k++)
        R->acc[k] = -1;
    memset(R->bound, 0, R->len * sizeof(ulong));
    R->cy = -1;

    for (i = 0; i < na; i++)
        if (carry[i])
        {
            _add_at(R->bound, R->len, ac[i], ab[i]);
            R->cy = av[i];
            _row_finish(o, R, ac[i]);
        }
}

/* The number of ADCs made from n0 on. */
static slong
_nr_new_adc(const slp_col_struct * o, slong n0)
{
    slong i, r = 0;

    for (i = n0; i < o->nr_nw; i++)
        r += (o->nw[i].op == SLP_OP_ADC);
    return r;
}

/* Adds atom i (a word) to the chain of R. */
static void
_row_word(slp_col_struct * o, slp_col_rows * R, slong i, const slp_val * av,
        const slong * ac, const ulong * ab)
{
    _add_at(R->bound, R->len, ac[i], ab[i]);
    _row_step(o, R, ac[i], av[i]);
}

/* Adds the words a[0], ..., a[na - 1], then b[0], ..., b[nb - 1], two
 * rows (in columns one after the other), in chains: one after the other,
 * or, for a target of two carries, at once, each word of b after a has
 * passed its column (as for the double of a sum and the squares added to
 * it). */
static void
_row_words2(slp_col_struct * o, slp_col_rows * R, const slong * a, slong na,
        const slong * b, slong nb, const slp_val * av, const slong * ac,
        const ulong * ab)
{
    slong i, j = 0, ca = ac[a[na - 1]], cb = (nb > 0) ? ac[b[nb - 1]] : 0;
    int64_t a_cy, b_cy = -1;
    int done = 0;

    if (o->carries < 2 || nb == 0)
    {
        for (i = 0; i < na; i++)
            _row_word(o, R, a[i], av, ac, ab);
        _row_finish(o, R, ca + 1);
        for (i = 0; i < nb; i++)
            _row_word(o, R, b[i], av, ac, ab);
        if (nb > 0)
            _row_finish(o, R, cb + 1);
        return;
    }

    /* (R holds the carry of one chain: the other's is swapped in) */
    a_cy = R->cy;
    for (i = 0; i < nb; i++)
    {
        slong c = ac[b[i]];

        R->cy = a_cy;
        for ( ; j < na && ac[a[j]] <= c; j++)
            _row_word(o, R, a[j], av, ac, ab);
        if (j == na && c > ca && !done)
        {
            _row_finish(o, R, ca + 1);
            done = 1;
        }
        a_cy = R->cy;
        R->cy = b_cy;
        _row_word(o, R, b[i], av, ac, ab);
        b_cy = R->cy;
    }
    R->cy = a_cy;
    for ( ; j < na; j++)
        _row_word(o, R, a[j], av, ac, ab);
    if (!done)
        _row_finish(o, R, ca + 1);
    R->cy = b_cy;
    _row_finish(o, R, cb + 1);
}

/* Whether the words a[0], ..., a[na - 1] of a row only fill columns of R
 * with none (adding nothing, so that it is no chain to make at once with
 * another). */
static int
_fills(const slp_col_rows * R, const slong * a, slong na, const slong * ac)
{
    slong i;

    if (R->cy >= 0)
        return 0;
    for (i = 0; i < na; i++)
        if (ac[a[i]] <= R->m && R->acc[ac[a[i]]] >= 0)
            return 0;
    return 1;
}

/* Makes the new instructions of plan L (after the carries) from
 * o->nr_nw on; returns the number of ADCs. */
static slong
_plan_emit(slp_col_struct * o, slp_col_rows * R, const slp_col_plan * L,
        const slp_col_prod * P, const slp_val * av, const slong * ac,
        const ulong * ab, const char * carry, slong na)
{
    slong j, n0 = o->nr_nw;

    _plan_carries(o, R, av, ac, ab, carry, na);
    for (j = 0; j < L->nrow; j++)
    {
        slong t = L->ord[j], s = L->rstart[t], len = L->rstart[t + 1] - s;

        if (L->rkind[t] == 1)
            _row_products(o, R, P, L->row + s, len, av);
        else if (L->rkind[t] == 0 && j + 1 < L->nrow && L->rkind[L->ord[j + 1]] == 0
                 && !_fills(R, L->row + s, len, ac))
        {
            slong u = L->ord[++j], s2 = L->rstart[u];

            _row_words2(o, R, L->row + s, len, L->row + s2, L->rstart[u + 1] - s2, av, ac, ab);
        }
        else if (L->rkind[t] == 0)
            _row_words2(o, R, L->row + s, len, NULL, 0, av, ac, ab);
    }
    return _nr_new_adc(o, n0);
}

/* A word of a plan by chains: atom i (kind 0), or the low (1) or high (2)
 * half of product i, at column c. */
typedef struct
{
    slong c, i;
    int kind;
}
slp_col_term;

/* The sum of a plan by chains: its words left, by column (those of column
 * c from T[cs[c]] to T[ce[c] - 1], in order), and whether the low half of
 * each product has been added. */
typedef struct
{
    slp_col_term * T;
    slong * cs, * ce;
    char * lo_in;
    slong m;
}
slp_col_chains;

static slong
_left(const slp_col_chains * H, slong c)
{
    return (c < 0 || c > H->m) ? 0 : H->ce[c] - H->cs[c];
}

/* An upper bound on word T. */
static ulong
_term_bound(const slp_col_term * T, const ulong * ab)
{
    return (T->kind == 0) ? ab[T->i] : (T->kind == 1) ? UWORD_MAX : UWORD_MAX - 1;
}

/* Takes word T[j] of column c (made, if a product made again), and adds
 * its bound to R. */
static int64_t
_take_word(slp_col_struct * o, slp_col_rows * R, slp_col_chains * H, slong c,
        slong j, const slp_col_prod * P, const slp_val * av, const ulong * ab)
{
    slp_col_term t = H->T[j];
    const slp_col_prod * x = P + t.i;
    slp_ins_srcptr y;

    /* (the rest of the column in order) */
    for ( ; j > H->cs[c]; j--)
        H->T[j] = H->T[j - 1];
    H->cs[c]++;

    if (t.kind == 0)
    {
        _add_at(R->bound, R->len, c, ab[t.i]);
        return av[t.i];
    }
    y = o->p->ins + x->d;
    if (t.kind == 1)
    {
        H->lo_in[t.i] = 1;
        _add_at(R->bound, R->len, c, UWORD_MAX);
        return x->split ? _new_mul(o, SLP_OP_MUL, y->in[0], y->in[1]) : av[x->lo];
    }
    /* (with the low half, the product is (B - 1)^2, as in _row_products;
       added before it, a high half is B - 2 at most) */
    if (H->lo_in[t.i])
    {
        _add_at(R->bound, R->len, c - 1, 2);
        _add_at(R->bound, R->len, c, UWORD_MAX - 2);
    }
    else
        _add_at(R->bound, R->len, c, UWORD_MAX - 1);
    return x->split ? _new_mul(o, SLP_OP_MULHI, y->in[0], y->in[1]) : av[x->hi];
}

/* Makes the new instructions of the words of plan L (after the carries)
 * in chains, from o->nr_nw on: each from the lowest column with a word
 * left, adding a word of each column (to the word of the column, or two
 * in a column with none, if the column keeps more words left than the
 * one below, and the next has one), until a word, at most B - 2, is
 * added with the carry to a column with none, or the carry is 0; returns
 * the number of ADCs. */
static slong
_plan_chains(slp_col_struct * o, slp_col_rows * R, const slp_col_plan * L,
        const slp_col_prod * P, slong np, const slp_val * av,
        const slong * ac, const ulong * ab, const char * carry, slong na)
{
    slong m = R->m, nt = 0, n0 = o->nr_nw, i, j, k, c, lo;
    slp_col_chains H;

    _plan_carries(o, R, av, ac, ab, carry, na);

    /* the words, in the order of L */
    for (j = 0; j < L->nrow; j++)
        nt += 2 * (L->rstart[j + 1] - L->rstart[j]);
    H.T = _slp_arena_alloc(o->a, FLINT_MAX(nt, 1) * sizeof(slp_col_term));
    H.cs = _slp_arena_alloc(o->a, (m + 2) * sizeof(slong));
    H.ce = _slp_arena_alloc(o->a, (m + 2) * sizeof(slong));
    H.lo_in = _slp_arena_alloc(o->a, FLINT_MAX(np, 1));
    H.m = m;
    memset(H.lo_in, 0, FLINT_MAX(np, 1));
    memset(H.cs, 0, (m + 2) * sizeof(slong));
    for (k = 0; k < 2; k++)
    {
        for (j = 0; j < L->nrow; j++)
        {
            slong t = L->ord[j], s = L->rstart[t], len = L->rstart[t + 1] - s, h;

            for (h = 0; h < 2; h++)
                for (i = 0; i < len; i++)
                {
                    slp_col_term w;

                    w.i = L->row[s + i];
                    if (L->rkind[t] == 0 && h == 0)
                    {
                        w.kind = 0;
                        w.c = ac[w.i];
                    }
                    else if (L->rkind[t] == 1 && P[w.i].lo >= 0 && h == 0)
                    {
                        w.kind = 1;
                        w.c = P[w.i].c;
                    }
                    else if (L->rkind[t] == 1 && P[w.i].hi >= 0 && h == 1)
                    {
                        w.kind = 2;
                        w.c = P[w.i].c + 1;
                    }
                    else
                        continue;
                    /* (counted first, then put in place) */
                    if (k == 0)
                        H.cs[w.c + 1]++;
                    else
                        H.T[H.ce[w.c]++] = w;
                }
        }
        if (k == 0)
        {
            for (c = 0; c < m + 1; c++)
                H.cs[c + 1] += H.cs[c];
            memcpy(H.ce, H.cs, (m + 2) * sizeof(slong));
        }
    }

    for (lo = 0; ; )
    {
        while (lo <= m && _left(&H, lo) == 0)
            lo++;
        if (lo > m)
            break;
        R->cy = -1;
        for (c = lo; ; c++)
        {
            if (R->cy < 0)
            {
                /* the start: two words */
                if (R->acc[c] < 0)
                {
                    R->acc[c] = _take_word(o, R, &H, c, H.cs[c], P, av, ab);
                    if (_left(&H, c) == 0)
                        break;
                }
                _row_step(o, R, c, _take_word(o, R, &H, c, H.cs[c], P, av, ab));
            }
            else if (R->acc[c] >= 0)
                _row_step(o, R, c, _left(&H, c) ? _take_word(o, R, &H, c, H.cs[c], P, av, ab) : REF_ZW);
            else if (_left(&H, c) == 0)
            {
                _row_finish(o, R, c);
                break;
            }
            else if (_left(&H, c) >= 2 && _left(&H, c) - 2 >= _left(&H, c - 1)
                    && _left(&H, c + 1) > 0)
            {
                R->acc[c] = _take_word(o, R, &H, c, H.cs[c], P, av, ab);
                _row_step(o, R, c, _take_word(o, R, &H, c, H.cs[c], P, av, ab));
            }
            else
            {
                /* the end: a word the carry cannot overflow, if any */
                for (j = H.cs[c]; j < H.ce[c] && _term_bound(H.T + j, ab) == UWORD_MAX; j++)
                    ;
                if (j == H.ce[c])
                    j = H.cs[c];
                k = (_term_bound(H.T + j, ab) < UWORD_MAX);
                _row_step(o, R, c, _take_word(o, R, &H, c, j, P, av, ab));
                if (k)
                    R->cy = -1;
            }
            if (R->cy < 0)
                break;
            /* (0 if what was added is below B^(c + 1)) */
            for (k = c + 1; k < R->len && R->bound[k] == 0; k++)
                ;
            if (k == R->len)
            {
                R->cy = -1;
                break;
            }
        }
    }
    return _nr_new_adc(o, n0);
}

/* The rows of words of a plan, appended to those of L: by column, a word
 * of each column from the lowest left, as long as columns have one. */
static void
_plan_words(slp_col_struct * o, slp_col_plan * L, slong m, const slong * ac,
        const char * used, const char * carry, slong na)
{
    slong * cs = _slp_arena_alloc(o->a, (m + 2) * sizeof(slong));
    slong * fill = _slp_arena_alloc(o->a, (m + 2) * sizeof(slong));
    slong * tmp = _slp_arena_alloc(o->a, FLINT_MAX(na, 1) * sizeof(slong));
    slong nw = 0, lo = 0, i, k;

    memset(cs, 0, (m + 2) * sizeof(slong));
    for (i = 0; i < na; i++)
        if (!used[i] && !carry[i])
        {
            cs[ac[i] + 1]++;
            nw++;
        }
    for (k = 0; k <= m; k++)
        cs[k + 1] += cs[k];
    memcpy(fill, cs, (m + 1) * sizeof(slong));
    for (i = 0; i < na; i++)
        if (!used[i] && !carry[i])
            tmp[fill[ac[i]]++] = i;
    /* (fill[c] counts down to cs[c] as words are taken) */
    while (nw > 0)
    {
        slong n0 = L->rstart[L->nrow], len = 0, c;

        while (fill[lo] == cs[lo])
            lo++;
        for (c = lo; c <= m && fill[c] > cs[c]; c++)
        {
            L->row[n0 + len++] = tmp[--fill[c]];
            nw--;
        }
        L->rkind[L->nrow] = 0;
        L->rstart[++L->nrow] = n0 + len;
    }
}

/* Term r, of a new ADC from n1 on moved down by sh / 2. */
static int64_t
_moved(int64_t r, slong n1, slong sh)
{
    return (r >= REF_NEW && r < REF_ZW && (r - REF_NEW) / 2 >= n1) ? r - sh : r;
}

/* The new instructions of a straight network N of products and words,
 * summed by rows (see above), and its digits as terms; returns 0 if N
 * has no product.
 *
 * A row is of products sharing an operand, in columns one after the
 * other: that of the first product left (in the order of the program)
 * which the next shares, at its longest run of columns.  A row of one
 * product, and the words, are summed in rows of words, a word of each
 * column one after the other.
 *
 * If late, N has values carried by a loop, and rows with them come last; and
 * it returns 0 if there are fewer than LATE_ROWS rows of products. */
static int
_plan_rows(slp_col_struct * o, slp_col_net * N, uint32_t nt, int late)
{
    slp_srcptr p = o->p;
    slong m = N->m, cap = 3 * N->nr, na = 0, np = 0, nrow = 0, i, j, k, other;
    slp_val * av = _slp_arena_alloc(o->a, cap * sizeof(slp_val));
    slong * ac = _slp_arena_alloc(o->a, cap * sizeof(slong));
    ulong * ab = _slp_arena_alloc(o->a, cap * sizeof(ulong));
    char * carry = _slp_arena_alloc(o->a, cap);
    char * used = _slp_arena_alloc(o->a, cap);
    slp_col_prod * P = _slp_arena_alloc(o->a, cap * sizeof(slp_col_prod));
    /* the rows: of products (rkind 1) or of atoms (0), listed in row[] */
    slong * row = _slp_arena_alloc(o->a, 2 * cap * sizeof(slong));
    slong * rstart = _slp_arena_alloc(o->a, (2 * cap + 1) * sizeof(slong));
    char * rkind = _slp_arena_alloc(o->a, 2 * cap);
    slong * ord, * tmp = _slp_arena_alloc(o->a, cap * sizeof(slong));
    slong na_rows;
    slp_col_plan A;
    /* value -> its atom (words), and the products left it is an operand of */
    slong * at = o->at, * cnt = o->cnt;
    char * done;
    slp_col_rows R;

    /* the atoms (zeros left out) */
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        for (k = 0; k < 3; k++)
        {
            slp_val v = p->ins[x].in[k];
            uint32_t d = o->def[v];

            if ((d != SLP_NONE && o->net[d] == nt) || _is_const(p, v, 0))
                continue;
            av[na] = v;
            ac[na] = o->col[x];
            ab[na] = o->ob[3 * i + k];
            carry[na] = (k == 2);
            used[na++] = 0;
        }
    }
    for (i = 0; i < na; i++)
        at[av[i]] = -1;
    for (i = 0; i < na; i++)
        if (!carry[i])
            at[av[i]] = i;

    /* the products, each an operand that only N uses, once: a high half of
       a MULFULL (with its low half a column down, if only N uses that,
       once; or else kept), a low half of one whose high half is unused, a
       MUL or a MULHI */
    for (i = 0; i < na; i++)
    {
        uint32_t d = o->def[av[i]];
        slp_col_prod * x = P + np;
        int op;

        if (carry[i] || used[i] || d == SLP_NONE
                || _net_uses(o, av[i], nt, &other) != 1 || other != 0)
            continue;
        op = p->ins[d].op;
        x->d = d;
        x->lo = x->hi = -1;
        x->split = 1;
        if (op == SLP_OP_MULFULL && av[i] == p->ins[d].out0 + 1)
        {
            slp_val lo = p->ins[d].out0;

            x->hi = i;
            x->c = ac[i] - 1;
            if (_net_uses(o, lo, nt, &other) == 1 && other == 0
                    && (j = at[lo]) >= 0 && !used[j] && ac[j] == ac[i] - 1)
                x->lo = j;
            else
                x->split = 0;
        }
        else if (op == SLP_OP_MULFULL && av[i] == p->ins[d].out0
                && o->ustart[av[i] + 2] == o->ustart[av[i] + 1])
        {
            x->lo = i;
            x->c = ac[i];
        }
        else if (op == SLP_OP_MUL)
        {
            x->lo = i;
            x->c = ac[i];
        }
        else if (op == SLP_OP_MULHI)
        {
            x->hi = i;
            x->c = ac[i] - 1;
        }
        else
            continue;
        if (x->lo >= 0)
            used[x->lo] = 1;
        if (x->hi >= 0)
            used[x->hi] = 1;
        np++;
    }
    if (np == 0)
        return 0;

    /* (in the order of the program) */
    for (i = 1; i < np; i++)
        for (j = i; j > 0 && P[j].d < P[j - 1].d; j--)
            FLINT_SWAP(slp_col_prod, P[j], P[j - 1]);

#define IN(t, v) (p->ins[P[t].d].in[0] == (v) || p->ins[P[t].d].in[1] == (v))
    /* the rows of products */
    done = _slp_arena_alloc(o->a, np);
    memset(done, 0, np);
    for (i = 0; i < np; i++)
        cnt[p->ins[P[i].d].in[0]] = cnt[p->ins[P[i].d].in[1]] = 0;
    for (i = 0; i < np; i++)
    {
        cnt[p->ins[P[i].d].in[0]]++;
        if (p->ins[P[i].d].in[1] != p->ins[P[i].d].in[0])
            cnt[p->ins[P[i].d].in[1]]++;
    }
    rstart[0] = 0;
    for (i = 0; i < np; )
    {
        slp_val u, w, v;
        slong nt2 = 0, best = 0, bl = 0, n0 = rstart[nrow];

        if (done[i])
        {
            i++;
            continue;
        }
        u = p->ins[P[i].d].in[0];
        w = p->ins[P[i].d].in[1];
        for (j = i + 1; j < np && done[j]; j++)
            ;
        if (j < np && IN(j, u) != IN(j, w))
            v = IN(j, u) ? u : w;
        else
            v = (cnt[w] > cnt[u]) ? w : u;

        /* its products, by column, and the longest run */
        for (j = i; j < np; j++)
            if (!done[j] && IN(j, v))
            {
                for (k = nt2++; k > 0 && P[tmp[k - 1]].c > P[j].c; k--)
                    tmp[k] = tmp[k - 1];
                tmp[k] = j;
            }
        for (j = 0, k = 0; j < nt2; j++)
        {
            if (j > 0 && P[tmp[j]].c != P[tmp[j - 1]].c + 1)
                k = j;
            if (j - k + 1 > bl)
            {
                bl = j - k + 1;
                best = k;
            }
        }
        for (j = best; j < best + bl; j++)
        {
            slp_ins_srcptr y = p->ins + P[tmp[j]].d;

            done[tmp[j]] = 1;
            row[n0 + j - best] = tmp[j];
            cnt[y->in[0]]--;
            if (y->in[1] != y->in[0])
                cnt[y->in[1]]--;
        }
        rkind[nrow] = 1;
        rstart[++nrow] = n0 + bl;
    }
#undef IN

    /* a row of one product: its halves are words, and it is kept */
    for (j = 0; j < nrow; j++)
        if (rstart[j + 1] - rstart[j] == 1)
        {
            slp_col_prod * x = P + row[rstart[j]];

            if (x->lo >= 0)
                used[x->lo] = 0;
            if (x->hi >= 0)
                used[x->hi] = 0;
            x->split = 0;
            rkind[j] = 2;           /* (none) */
        }
    if (late)
    {
        for (j = 0, k = 0; j < nrow; j++)
            k += (rkind[j] == 1);
        if (k < LATE_ROWS)
            return 0;
    }
    A.row = row;
    A.rstart = rstart;
    A.rkind = rkind;
    A.nrow = nrow;
    _plan_words(o, &A, m, ac, used, carry, na);

    /* the rows by their first column, words before products (whose two chains
       then both add to words there, so that a target of two carries makes
       them in turns: products put in empty columns add their high halves
       alone, and the words after in a chain that waits for that one), then
       by their last */
    A.ord = ord = _slp_arena_alloc(o->a, FLINT_MAX(A.nrow, 1) * sizeof(slong));
    for (i = 0; i < A.nrow; i++)
        ord[i] = i;
#define FIRST(r) (rkind[r] ? P[row[rstart[r]]].c : ac[row[rstart[r]]])
#define LAST(r) (rkind[r] ? P[row[rstart[(r) + 1] - 1]].c : ac[row[rstart[(r) + 1] - 1]])
#define WORDS(r) (rkind[r] == 0)
    for (i = 1; i < A.nrow; i++)
        for (j = i; j > 0 && (FIRST(ord[j]) < FIRST(ord[j - 1])
                || (FIRST(ord[j]) == FIRST(ord[j - 1]) && (WORDS(ord[j]) > WORDS(ord[j - 1])
                    || (WORDS(ord[j]) == WORDS(ord[j - 1]) && LAST(ord[j]) < LAST(ord[j - 1]))))); j--)
            FLINT_SWAP(slong, ord[j], ord[j - 1]);
#undef FIRST
#undef LAST
#undef WORDS
    if (late)
    {
        /* those with a value carried last, in the same order */
        slong * last = _slp_arena_alloc(o->a, FLINT_MAX(A.nrow, 1) * sizeof(slong)), nl = 0;

        for (i = 0, k = 0; i < A.nrow; i++)
        {
            slong r = ord[i];
            int any = 0;

            for (j = rstart[r]; j < rstart[r + 1] && rkind[r] == 0; j++)
                any |= _is_late(o, av[row[j]]);
            if (any)
                last[nl++] = r;
            else
                ord[k++] = r;
        }
        memcpy(ord + k, last, nl * sizeof(slong));
    }


    /* the sum: carries first, then the rows, or the same words in chains
       if they take fewer ADCs */
    R.m = m;
    R.len = m + 3;
    R.acc = _slp_arena_alloc(o->a, (m + 1) * sizeof(int64_t));
    R.bound = _slp_arena_alloc(o->a, R.len * sizeof(ulong));
    N->new0 = o->nr_nw;
    na_rows = _plan_emit(o, &R, &A, P, av, ac, ab, carry, na);
    {
        /* (the chains after the rows: kept, they are moved over them) */
        slong n1 = o->nr_nw, sh = 2 * (n1 - N->new0);
        int64_t * acc = _slp_arena_alloc(o->a, (m + 1) * sizeof(int64_t));

        memcpy(acc, R.acc, (m + 1) * sizeof(int64_t));
        if (!late && _plan_chains(o, &R, &A, P, np, av, ac, ab, carry, na) < na_rows)
        {
            for (i = n1; i < o->nr_nw; i++)
            {
                slp_col_adc * x = o->nw + N->new0 + (i - n1);

                *x = o->nw[i];
                x->a = _moved(x->a, n1, sh);
                x->b = _moved(x->b, n1, sh);
                x->cin = _moved(x->cin, n1, sh);
            }
            for (k = 0; k <= m; k++)
                R.acc[k] = _moved(R.acc[k], n1, sh);
            o->nr_nw -= n1 - N->new0;
        }
        else
        {
            o->nr_nw = n1;
            memcpy(R.acc, acc, (m + 1) * sizeof(int64_t));
        }
    }
    N->nr_new = o->nr_nw - N->new0;
    N->ordered = 1;

    /* the products made again, left out with N */
    if (o->nr_prods + np > o->alloc_prods)
    {
        o->alloc_prods = FLINT_MAX(2 * o->alloc_prods, o->nr_prods + np);
        o->prods = flint_realloc(o->prods, o->alloc_prods * sizeof(uint32_t));
    }
    N->prod0 = o->nr_prods;
    for (i = 0; i < np; i++)
        if (P[i].split)
            o->prods[o->nr_prods++] = P[i].d;
    N->nr_prod = o->nr_prods - N->prod0;

    /* the outputs are the digits */
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];

        if (o->dig[i])
            o->dref[p->ins[x].out0] = (R.acc[o->col[x]] < 0) ? REF_ZW : R.acc[o->col[x]];
    }
    return 1;
}

/* Copying ********************************************************************/

static slp_val
_map(slp_col_struct * o, uint32_t v)
{
    slp_srcptr p = o->p;
    slp_val_info_srcptr info;

    if (v == SLP_NONE)
        return SLP_NONE;
    if (o->map[v] != SLP_NONE)
        return o->map[v];

    info = p->vals + v;
    if (info->kind != SLP_VAL_CONST)
        flint_throw(FLINT_ERROR, "slp_columns: value %u used before its definition\n", (unsigned) v);

    if (info->type == SLP_Z64)
        o->map[v] = slp_const_z64(o->q, (int64_t) p->cst64[info->aux]);
    else if (info->type == SLP_CARRY)
        o->map[v] = slp_const_carry(o->q, (int) p->cst64[info->aux]);
    else
        o->map[v] = slp_const_main(o->q, GR_ENTRY(p->cst, info->aux, p->ctx->sizeof_elem));
    return o->map[v];
}

/* The value of q of term r. */
static slp_val
_term(slp_col_struct * o, int64_t r)
{
    if (r == REF_ZW)
    {
        if (o->zw == SLP_NONE)
            o->zw = slp_const_main(o->q, (ulong []) { 0 });
        return o->zw;
    }
    if (r == REF_ZC)
    {
        if (o->zc == SLP_NONE)
            o->zc = slp_const_carry(o->q, 0);
        return o->zc;
    }
    if (r >= REF_NEW)
        return o->nsum[(r - REF_NEW) / 2] + (slp_val) ((r - REF_NEW) & 1);
    return _map(o, (uint32_t) r);
}

/* Appends instruction ix of p to q, its operands mapped. */
static void
_copy_ins(slp_col_struct * o, slong ix)
{
    slp_srcptr p = o->p;
    slp_ptr q = o->q;
    slp_ins_srcptr ins = p->ins + ix;
    const uint32_t * s = o->sl[ix];
    slong nr_slots = slp_ins_nr_slots(ins), nr_in = ins->nr_in, k;
    slp_ins_ptr out;
    uint32_t * u;

    for (k = 0; k < nr_in; k++)
        o->tmp[k] = _map(o, s[k]);

    slp_fit_length(q, 1, ins->nr_out, (nr_slots > 4) ? nr_slots : 0);
    out = q->ins + q->nr_ins;
    out->op = ins->op;
    out->flags = ins->flags;
    out->nr_in = ins->nr_in;
    out->nr_out = ins->nr_out;

    u = _slp_ins_alloc_slots(q, out, nr_slots);
    for (k = 0; k < nr_in; k++)
        u[k] = o->tmp[k];
    for (k = nr_in; k < nr_slots; k++)
        u[k] = s[k];

    switch (ins->op)
    {
        case SLP_OP_LOOP_END:
        case SLP_OP_SEAM:
            u[nr_in] = o->map[s[nr_in]];
            break;
        case SLP_OP_DO_END:
        case SLP_OP_ELSE:
        case SLP_OP_FI:
            u[nr_in] = o->imap[s[nr_in]];
            break;
        default:
            break;
    }

    if (ins->nr_out == 0)
        out->out0 = SLP_NONE;
    else
    {
        out->out0 = (slp_val) q->nr_vals;
        for (k = 0; k < ins->nr_out; k++)
        {
            slp_val r = (slp_val) q->nr_vals++;

            q->vals[r].type = p->vals[ins->out0 + k].type;
            q->vals[r].kind = SLP_VAL_INS;
            q->vals[r].lanes = p->vals[ins->out0 + k].lanes;
            q->vals[r].aux = (uint32_t) q->nr_ins;
            o->map[ins->out0 + k] = r;
        }
    }

    o->imap[ix] = (uint32_t) q->nr_ins;
    q->nr_ins++;
}

/* What term r waits for in a walk of the run [r0, r1): an instruction of
 * it (its place), a new ADC of nets (len + its local number), or nothing
 * (-1). */
static slong
_key(const slp_col_struct * o, int64_t r, slong r0, slong r1, slong len)
{
    uint32_t d;

    if (r >= REF_ZW)
        return -1;
    if (r >= REF_NEW)
        return len + o->loc[(r - REF_NEW) / 2];
    d = o->def[r];
    if (d == SLP_NONE || (slong) d < r0 || (slong) d >= r1)
        return -1;
    /* (a digit of a network rewritten, whose ADC is left out, so that
       nothing waits for it: when its term is) */
    if (o->drop[d] && o->dref[r] >= 0)
        return _key(o, o->dref[r], r0, r1, len);
    return (slong) (d - r0);
}

/* Digit v is ready. */
static void
_digit(slp_col_struct * o, slp_val v)
{
    o->map[v] = _term(o, o->dref[v]);
}

/* What waits for key is told; new ADCs then ready are queued. */
static slong
_fire(slp_col_struct * o, const slong * wstart, const int64_t * wlist, slong key,
        slong * pend, slong * queue, slong tail)
{
    slong u;

    for (u = wstart[key]; u < wstart[key + 1]; u++)
    {
        int64_t w = wlist[u];

        if (w < 0)
            _digit(o, (slp_val) (-1 - w));
        else if (--pend[w] == 0)
            queue[tail++] = w;
    }
    return tail;
}

/* Copies the run [r0, r1) with the networks nets rewritten (as _trial
 * has found it works), making each new ADC as soon as its operands are.
 * What waits for what is counted: a new ADC on its operands made in the
 * run (by an instruction of it, keyed by its place, or by a new ADC, keyed
 * after them), a digit on its term. */
static void
_walk(slp_col_struct * o, slong r0, slong r1, const uint32_t * nets, slong nr)
{
    slp_srcptr p = o->p;
    slong len = r1 - r0, nn = 0, nd = 0, nk, i, j, k, ix, head = 0, tail = 0, nwait;
    slong * gl, * pend, * wstart, * fill, * queue, * prev, * key, * dkey, last;
    slp_val * dv;
    int64_t * wlist;

    for (j = 0; j < nr; j++)
    {
        nn += o->nets[nets[j]].nr_new;
        nd += o->nets[nets[j]].nr;
    }
    nk = len + nn;
    gl = _slp_arena_alloc(o->a, FLINT_MAX(nn, 1) * sizeof(slong));
    prev = _slp_arena_alloc(o->a, FLINT_MAX(nn, 1) * sizeof(slong));
    pend = _slp_arena_alloc(o->a, FLINT_MAX(nn, 1) * sizeof(slong));
    queue = _slp_arena_alloc(o->a, FLINT_MAX(nn, 1) * sizeof(slong));
    key = _slp_arena_alloc(o->a, FLINT_MAX(4 * nn, 1) * sizeof(slong));
    dkey = _slp_arena_alloc(o->a, FLINT_MAX(nd, 1) * sizeof(slong));
    dv = _slp_arena_alloc(o->a, FLINT_MAX(nd, 1) * sizeof(slp_val));
    wstart = _slp_arena_alloc(o->a, (nk + 1) * sizeof(slong));
    fill = _slp_arena_alloc(o->a, (nk + 1) * sizeof(slong));
    memset(wstart, 0, (nk + 1) * sizeof(slong));

    /* local numbers of the new ADCs: those of nets[j] follow each other;
       those of a network made in order after the one before, and after
       the last of the network made in order before (as the carry flag
       holds one chain at a time) */
    for (j = 0, i = 0, last = -1; j < nr; j++)
    {
        const slp_col_net * N = o->nets + nets[j];

        for (k = 0; k < N->nr_new; k++)
        {
            o->loc[N->new0 + k] = i;
            prev[i] = !N->ordered ? -1 : (k > 0) ? i - 1 : last;
            gl[i++] = N->new0 + k;
        }
        if (N->ordered && N->nr_new > 0)
            last = i - 1;
    }

    /* the keys, each found once: of the operands of the new ADCs (and of
       the one before, if in order), and of the terms of the digits; then
       counted, and filled */
    for (i = 0; i < nn; i++)
    {
        const slp_col_adc * x = o->nw + gl[i];

        key[4 * i] = _key(o, x->a, r0, r1, len);
        key[4 * i + 1] = _key(o, x->b, r0, r1, len);
        key[4 * i + 2] = _key(o, x->cin, r0, r1, len);
        key[4 * i + 3] = (prev[i] >= 0) ? len + prev[i] : -1;
        pend[i] = 0;
        for (k = 0; k < 4; k++)
            if (key[4 * i + k] >= 0)
            {
                wstart[key[4 * i + k] + 1]++;
                pend[i]++;
            }
    }
    for (j = 0, nd = 0; j < nr; j++)
    {
        const slp_col_net * N = o->nets + nets[j];

        for (k = 0; k < N->nr; k++)
        {
            slp_val v = p->ins[o->adcs[N->first + k]].out0;

            if (o->dref[v] < 0)
                continue;
            dv[nd] = v;
            dkey[nd] = _key(o, o->dref[v], r0, r1, len);
            if (dkey[nd] >= 0)
                wstart[dkey[nd] + 1]++;
            nd++;
        }
    }
    for (k = 0; k < nk; k++)
        wstart[k + 1] += wstart[k];
    memcpy(fill, wstart, (nk + 1) * sizeof(slong));
    nwait = wstart[nk];
    wlist = _slp_arena_alloc(o->a, FLINT_MAX(nwait, 1) * sizeof(int64_t));
    for (i = 0; i < nn; i++)
        for (k = 0; k < 4; k++)
            if (key[4 * i + k] >= 0)
                wlist[fill[key[4 * i + k]]++] = i;
    for (j = 0; j < nd; j++)
        if (dkey[j] >= 0)
            wlist[fill[dkey[j]]++] = -1 - (int64_t) dv[j];

    /* what is ready at the start */
    for (j = 0; j < nd; j++)
        if (dkey[j] < 0)
            _digit(o, dv[j]);
    for (i = 0; i < nn; i++)
        if (pend[i] == 0)
            queue[tail++] = i;

    for (ix = r0 - 1; ix < r1; ix++)
    {
        if (ix >= r0 && !o->drop[ix])
        {
            _copy_ins(o, ix);
            tail = _fire(o, wstart, wlist, ix - r0, pend, queue, tail);
        }

        /* the new ADCs now ready */
        while (head < tail)
        {
            const slp_col_adc * x;
            slp_val a, b, c, sum, cy;

            i = queue[head++];
            x = o->nw + gl[i];
            a = _term(o, x->a);
            b = _term(o, x->b);
            if (x->op == SLP_OP_ADC)
            {
                c = _term(o, x->cin);
                slp_fit_length(o->q, 1, 2, 0);
                slp_adc(o->q, &sum, &cy, a, b, c);
            }
            else
            {
                slp_fit_length(o->q, 1, 1, 0);
                sum = (x->op == SLP_OP_MUL) ? slp_mul(o->q, a, b) : slp_mulhi(o->q, a, b);
            }
            o->nsum[gl[i]] = sum;
            tail = _fire(o, wstart, wlist, len + i, pend, queue, tail);
        }
    }

    /* (every new ADC made: none waits for what never comes, as an
       instruction left out) */
    if (head < nn)
        flint_throw(FLINT_ERROR, "slp_columns: a new instruction not made\n");
}

/* Marks what the rewrite of N leaves out (or clears the marks). */
static void
_mark(slp_col_struct * o, const slp_col_net * N, char mark)
{
    slp_srcptr p = o->p;
    slong i, u, w;

    for (i = 0; i < N->nr_prod; i++)
        o->drop[o->prods[N->prod0 + i]] = mark;
    for (i = 0; i < N->nr; i++)
    {
        slong x = o->adcs[N->first + i];
        slp_val c = p->ins[x].out0 + 1;

        o->drop[x] = mark;
        if (!_assumed_zero(o, c))
            continue;
        for (u = o->ustart[c]; u < o->ustart[c + 1]; u++)
        {
            slp_val n = p->ins[o->ulist[u]].out0;

            o->drop[o->ulist[u]] = mark;
            for (w = o->ustart[n]; w < o->ustart[n + 1]; w++)
                o->drop[o->ulist[w]] = mark;
        }
    }
}

#define NEVER WORD_MAX

/* The step of the walk of [r0, r1) after which what key k waits for is
 * made: an instruction of the run (k < len), at its place, unless left
 * out; a new ADC (len + i), after the latest of what it waits for (in
 * step[], LATE until known). */
static slong
_step(const slp_col_struct * o, slong k, slong r0, slong r1, slong len,
        const slong * gl, const slong * prev, slong * step)
{
    const slp_col_adc * x;
    int64_t t[3];
    slong i, j, s = -1;

    if (k < 0)
        return -1;
    if (k < len)
        return o->drop[r0 + k] ? NEVER : k;
    i = k - len;
    if (step[i] != LATE_STEP)
        return step[i];
    step[i] = NEVER;            /* (while it is found) */
    x = o->nw + gl[i];
    t[0] = x->a;
    t[1] = x->b;
    t[2] = x->cin;
    for (j = 0; j < 4 && s != NEVER; j++)
    {
        slong kj = (j < 3) ? _key(o, t[j], r0, r1, len) : (prev[i] >= 0) ? len + prev[i] : -1;

        s = FLINT_MAX(s, _step(o, kj, r0, r1, len, gl, prev, step));
    }
    return step[i] = s;
}

/* The instruction of the run [r0, r1) after which term r is made, at the latest, or -1 if before
 * the run.  WORD_MAX if it is left out (or not known). */
static slong
_made(const slp_col_struct * o, int64_t r, slong r0, slong r1)
{
    uint32_t d = SLP_NONE;

    while (r < REF_NEW)
    {
        d = o->def[r];
        if (d == SLP_NONE || (slong) d < r0 || (slong) d >= r1)
            return -1;
        if (!o->drop[d])
            return d;
        if (o->dref[r] < 0 || o->net[d] == SLP_NONE)
            return WORD_MAX;
        r = o->dref[r];
    }
    /* (a digit, which its network makes) */
    return (r >= REF_ZW || d == SLP_NONE) ? -1 : o->nets[o->net[d]].made;
}

/* Whether _trial holds for the last of nets, as it did for those before it, seen from that
 * one alone: if all that it waits for is made before the first use of its digits, and no other network
 * rewritten uses what it leaves out, so that nothing changes for these.  If 0, this is not known. */
static int
_trial_last(slp_col_struct * o, slong r0, slong r1, const uint32_t * nets, slong nr)
{
    slp_srcptr p = o->p;
    uint32_t nt = nets[nr - 1];
    slp_col_net * N = o->nets + nt;
    slong made = -1, i, k, u;

    N->made = -1;
    for (i = nr - 2; N->ordered && i >= 0; i--)
        if (o->nets[nets[i]].ordered && o->nets[nets[i]].nr_new > 0)
        {
            made = o->nets[nets[i]].made;
            break;
        }
    for (i = N->new0; i < N->new0 + N->nr_new; i++)
    {
        const slp_col_adc * x = o->nw + i;

        if (x->a < REF_NEW)
            made = FLINT_MAX(made, _made(o, x->a, r0, r1));
        if (x->b < REF_NEW)
            made = FLINT_MAX(made, _made(o, x->b, r0, r1));
        if (x->cin < REF_NEW)
            made = FLINT_MAX(made, _made(o, x->cin, r0, r1));
    }
    for (i = 0; i < N->nr; i++)
    {
        slp_val v = p->ins[o->adcs[N->first + i]].out0;

        if (o->dref[v] >= 0 && o->dref[v] < REF_NEW)
            made = FLINT_MAX(made, _made(o, o->dref[v], r0, r1));
    }
    if (made == WORD_MAX)
        return 0;

    for (i = 0; i < N->nr; i++)
    {
        slp_val v = p->ins[o->adcs[N->first + i]].out0;

        for (u = o->ustart[v]; u < o->ustart[v + 1]; u++)
        {
            slong y = o->ulist[u];

            if (o->net[y] != nt && (o->drop[y] || o->dref[v] < 0 || y <= made))
                return 0;
        }
        if (!_assumed_zero(o, v + 1))
            for (u = o->ustart[v + 1]; u < o->ustart[v + 2]; u++)
                if (o->net[o->ulist[u]] != nt)
                    return 0;
    }
    for (i = 0; i < N->nr_prod; i++)
    {
        slp_ins_srcptr y = p->ins + o->prods[N->prod0 + i];

        for (k = 0; k < y->nr_out; k++)
            for (u = o->ustart[y->out0 + k]; u < o->ustart[y->out0 + k + 1]; u++)
                if (o->net[o->ulist[u]] != nt)
                    return 0;
    }
    N->made = made;
    return 1;
}

/* Whether the walk of [r0, r1) with nets works, that is, whether each
 * instruction kept finds its operands made: as the walk makes a new ADC
 * as soon as what it waits for is, a digit used at step q is there if
 * its term is made at a step before q, and every new ADC is made.  If so, and
 * not known, sets the made of each. */
static int
_trial_all(slp_col_struct * o, slong r0, slong r1, const uint32_t * nets, slong nr, int known)
{
    slp_srcptr p = o->p;
    slong len = r1 - r0, nn = 0, i, j, k, ix, last;
    slong * gl, * prev, * step;

    for (j = 0; j < nr; j++)
        nn += o->nets[nets[j]].nr_new;

    if (nn > o->alloc_trial)
    {
        o->alloc_trial = FLINT_MAX(nn, 2 * o->alloc_trial);
        o->trial = _slp_arena_alloc(o->a, 3 * o->alloc_trial * sizeof(slong));
    }
    gl = o->trial;
    prev = gl + o->alloc_trial;
    step = prev + o->alloc_trial;

    /* (numbered as in _walk) */
    for (j = 0, i = 0, last = -1; j < nr; j++)
    {
        const slp_col_net * N = o->nets + nets[j];

        for (k = 0; k < N->nr_new; k++)
        {
            o->loc[N->new0 + k] = i;
            prev[i] = !N->ordered ? -1 : (k > 0) ? i - 1 : last;
            step[i] = LATE_STEP;
            gl[i++] = N->new0 + k;
        }
        if (N->ordered && N->nr_new > 0)
            last = i - 1;
    }

    for (i = 0; i < nn; i++)
        if (_step(o, len + i, r0, r1, len, gl, prev, step) == NEVER)
            return 0;

    for (ix = r0; ix < r1; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;
        const uint32_t * s = o->sl[ix];

        if (o->drop[ix])
            continue;
        for (k = 0; k < ins->nr_in; k++)
        {
            uint32_t d;
            slong t;

            if (s[k] == SLP_NONE || (d = o->def[s[k]]) == SLP_NONE
                    || (slong) d < r0 || (slong) d >= r1 || !o->drop[d])
                continue;
            /* (a value of an instruction left out: a digit, made by then) */
            if (o->dref[s[k]] < 0)
                return 0;
            t = _step(o, _key(o, o->dref[s[k]], r0, r1, len), r0, r1, len, gl, prev, step);
            if (t >= ix - r0)
                return 0;
        }
    }

    for (j = 0, i = 0; j < nr; j++)
    {
        slp_col_net * N = o->nets + nets[j];
        slong made = -1;

        for (k = 0; k < N->nr_new; k++, i++)
            if (step[i] >= 0)
                made = FLINT_MAX(made, r0 + step[i]);
        if (!known)
            N->made = made;
        FLINT_ASSERT(made <= N->made);
    }
    return 1;
}

/* The same, by the last of nets alone if that is enough. */
static int
_trial(slp_col_struct * o, slong r0, slong r1, const uint32_t * nets, slong nr)
{
    if (_trial_last(o, r0, r1, nets, nr))
    {
        FLINT_ASSERT(_trial_all(o, r0, r1, nets, nr, 1));
        return 1;
    }
    return _trial_all(o, r0, r1, nets, nr, 0);
}

/* The pass *******************************************************************/

static void
_signature(slp_col_struct * o)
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
    for (k = 0; k < p->nr_arrs; k++)
    {
        slp_arr_len(q, (slp_arr) k, _map(o, p->arrs[k].len));
        if (p->arrs[k].times != SLP_NONE)
            slp_arr_times(q, (slp_arr) k, _map(o, p->arrs[k].times));
    }
}

slong
_slp_columns(slp_t q, const slp_t p, int carries, slp_arena_ptr a)
{
    slp_col_struct o;
    slong nv = FLINT_MAX(p->nr_vals, 1), ni = FLINT_MAX(p->nr_ins, 1);
    slong ix, k, j, r0, nr_ok = 0, width = 1;
    uint32_t * nets;

    /* (only an ADC with a carried value of a loop, or a half of a full
       product, as an operand leads to a network rewritten) */
    for (ix = 0; ix < p->nr_ins; ix++)
        if (_adc(p, ix))
        {
            for (k = 0; k < 3; k++)
            {
                slp_val v = p->ins[ix].in[k];
                slp_ins_srcptr d;

                if (p->vals[v].kind != SLP_VAL_INS)
                    continue;
                d = p->ins + p->vals[v].aux;
                if ((d->op == SLP_OP_LOOP_BEGIN && v != d->out0) || d->op == SLP_OP_DO_BEGIN
                        || d->op == SLP_OP_MULFULL)
                    break;
            }
            if (k < 3)
                break;
        }
    if (ix == p->nr_ins)
        return 0;

    memset(&o, 0, sizeof(o));
    o.p = p;
    o.q = q;
    o.a = a;
    o.carries = carries;
    _defs(&o);
    _uses(&o);
    _networks(&o);
    for (k = 0; k < o.nr_nets; k++)
        if (o.nets[k].nr >= 2)
            break;
    if (k == o.nr_nets)
        return 0;
    _ready(&o);

    o.col = _slp_arena_alloc(a, ni * sizeof(slong));
    o.drop = _slp_arena_alloc(a, ni);
    memset(o.drop, 0, ni);
    o.dref = _slp_arena_alloc(a, nv * sizeof(int64_t));
    o.at = _slp_arena_alloc(a, nv * sizeof(slong));
    o.cnt = _slp_arena_alloc(a, nv * sizeof(slong));
    o.trial = NULL;
    o.alloc_trial = 0;
    for (k = 0; k < nv; k++)
        o.dref[k] = -1;
    nets = _slp_arena_alloc(a, FLINT_MAX(o.nr_nets, 1) * sizeof(uint32_t));

    /* the networks to rewrite, run by run */
    for (r0 = 0; r0 < p->nr_ins; )
    {
        slong r1, nr = 0;

        if (p->ins[r0].op <= SLP_OP_FI)
        {
            r0++;
            continue;
        }
        for (r1 = r0; r1 < p->nr_ins && p->ins[r1].op > SLP_OP_FI; r1++)
            ;

        for (ix = r0; ix < r1; ix++)
        {
            uint32_t nt = o.net[ix];
            slp_col_net * N;

            if (nt == SLP_NONE || o.adcs[o.nets[nt].first] != (uint32_t) ix)
                continue;
            N = o.nets + nt;
            if (!_check(&o, N, nt))
                continue;
            if (_carries_late(&o, N) ? (!_plan_rows(&o, N, nt, 1) && !_plan(&o, N, nt)) : !_plan_rows(&o, N, nt, 0))
                continue;

            nets[nr] = nt;
            _mark(&o, N, 1);
            if (_trial(&o, r0, r1, nets, nr + 1))
            {
                N->ok = 1;
                nr++;
            }
            else
            {
                _mark(&o, N, 0);
                for (j = 0; j < N->nr; j++)
                    o.dref[p->ins[o.adcs[N->first + j]].out0] = -1;
            }
        }
        nr_ok += nr;
        r0 = r1;
    }

    if (nr_ok == 0)
    {
        flint_free(o.nw);
        flint_free(o.loc);
        flint_free(o.prods);
        return 0;
    }

    /* the copy */
    o.map = _slp_arena_alloc(a, nv * sizeof(slp_val));
    memset(o.map, 0xff, nv * sizeof(slp_val));
    o.imap = _slp_arena_alloc(a, ni * sizeof(uint32_t));
    for (ix = 0; ix < p->nr_ins; ix++)
        width = FLINT_MAX(width, p->ins[ix].nr_in);
    o.tmp = _slp_arena_alloc(a, width * sizeof(uint32_t));
    o.nsum = _slp_arena_alloc(a, FLINT_MAX(o.nr_nw, 1) * sizeof(slp_val));
    for (k = 0; k < o.nr_nw; k++)
        o.nsum[k] = SLP_NONE;
    o.zw = o.zc = SLP_NONE;

    _signature(&o);
    for (r0 = 0; r0 < p->nr_ins; )
    {
        slong r1, nr = 0;

        if (p->ins[r0].op <= SLP_OP_FI)
        {
            _copy_ins(&o, r0++);
            continue;
        }
        for (r1 = r0; r1 < p->nr_ins && p->ins[r1].op > SLP_OP_FI; r1++)
            ;
        for (ix = r0; ix < r1; ix++)
            if (o.net[ix] != SLP_NONE && o.nets[o.net[ix]].ok
                    && o.adcs[o.nets[o.net[ix]].first] == (uint32_t) ix)
                nets[nr++] = o.net[ix];
        _walk(&o, r0, r1, nets, nr);
        r0 = r1;
    }

    flint_free(o.nw);
    flint_free(o.loc);
    flint_free(o.prods);
    return nr_ok;
}
