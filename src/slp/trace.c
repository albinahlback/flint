/*
    Copyright (C) 2027 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include <string.h>
#include "jit.h"

/* An estimate of the time of machine code, to choose which functions are called and which
 * are put in place of their calls.
 *
 * _slp_cost, which goes by the program, does not tell these apart: it is what register
 * allocation stores and loads, what calls move, and how much code there is, that differ.  So
 * this counts the instructions executed, and adds for each byte of code executed that is not in
 * the caches of code what that takes, in instructions (see _slp_code_caches).  Which these are is found by
 * going through the code as it is executed, with caches of lines of 64 bytes in sets of 8 that
 * the line used last stays in the longest.  The program is taken to be called again and again.
 * Of a loop the first and the second iteration are gone through, and the second stands for the
 * others.  Both arms of an if are taken to be executed.
 *
 * Of 175 versions of 25 programs (products in towers of extensions of Z/nZ, with various
 * functions called), the one this takes to be fastest was 0.5 % slower than the fastest
 * on the M4, on average, and 1 % on Golden Cove, and those without calls 18 % on each
 * (2027-01-01). */

#define LINE 64
#define WAYS 8

/* Lines gone through at most, before it is given up. */
#define MAX_WORK 2000000

enum { CALL, LOOP, END };

int
_slp_trace(slp_trace_struct * T, const slp_mir_struct * m, const slp_t p, size_t len, slp_arena_ptr a)
{
    slong nr_ins = m->nr_ins, ix, k, nr_loop = 0, nr_back = 0, depth = 0, nr = 0, n = 0;
    slong * label = _slp_arena_alloc(a, FLINT_MAX(m->nr_label, 1) * sizeof(slong));
    slong * stack = _slp_arena_alloc(a, (p->nr_ins + 1) * sizeof(slong));
    slong * seams = _slp_arena_alloc(a, (p->nr_ins + 1) * sizeof(slong));
    double * trips = _slp_arena_alloc(a, (p->nr_ins + 1) * sizeof(double)), * w, now = 1;
    slong * tops;

    /* how often the loops of p run, in the order that they end in */
    for (ix = 0; ix < p->nr_ins; ix++)
    {
        slp_ins_srcptr ins = p->ins + ix;

        if (ins->op == SLP_OP_LOOP_BEGIN || ins->op == SLP_OP_DO_BEGIN)
        {
            seams[depth] = 1;
            stack[depth++] = ix;
        }
        else if (ins->op == SLP_OP_SEAM && depth > 0)
            seams[depth - 1]++;
        else if (ins->op == SLP_OP_LOOP_END || ins->op == SLP_OP_DO_END)
            /* (copies between SEAMs are iterations of one loop) */
            trips[nr_loop++] = _slp_loop_trips(p, stack[depth - 1]) / seams[depth - 1], depth--;
    }

    for (ix = 0; ix < nr_ins; ix++)
        if (m->ins[ix].op == SLP_MIR_LABEL)
            label[m->ins[ix].aux] = ix;
    /* by instruction: the loops beginning there, and by how much more often what follows runs */
    tops = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(slong));
    w = _slp_arena_alloc(a, (nr_ins + 1) * sizeof(double));
    for (ix = 0; ix <= nr_ins; ix++)
    {
        tops[ix] = 0;
        w[ix] = 1;
    }
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;

        nr += (x->op == SLP_MIR_CALL);
        if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH) && label[x->aux] <= ix)
        {
            if (nr_back < nr_loop)
            {
                tops[label[x->aux]]++;
                w[label[x->aux]] *= FLINT_MAX(trips[nr_back], 0.01);
            }
            nr_back++;
        }
    }
    /* (a loop that is not as it was in p) */
    if (nr_back != nr_loop)
        return 0;

    T->ev = _slp_arena_alloc(a, (nr + 2 * nr_loop + 1) * sizeof(slp_trace_event_struct));
    T->nr = T->nr_ins = 0;
    T->len = len;
    nr_back = 0;
    for (ix = 0; ix < nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        slong size = 1;

        for (k = 0; k < tops[ix]; k++)
        {
            T->ev[T->nr].kind = LOOP;
            T->ev[T->nr++].at = n;
        }
        now *= w[ix];

        if (x->op == SLP_MIR_LABEL || x->op == SLP_MIR_ARG)
            size = 0;
        else if (x->op == SLP_MIR_COPY)
            for (k = 0, size = 0; k < x->nr_def; k++)
                size += (m->vreg[o[k]].reg != m->vreg[o[x->nr_def + k]].reg);
        n += size;
        T->nr_ins += now * size;

        if (x->op == SLP_MIR_CALL)
        {
            T->ev[T->nr].kind = CALL;
            T->ev[T->nr].f = x->aux;
            T->ev[T->nr++].at = n;
        }
        else if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_BRANCH) && label[x->aux] <= ix)
        {
            T->ev[T->nr].kind = END;
            T->ev[T->nr].trips = trips[nr_back];
            T->ev[T->nr++].at = n;
            now /= FLINT_MAX(trips[nr_back], 0.01);
            nr_back++;
        }
    }
    /* (where code is, as if all instructions were of the same size) */
    for (k = 0; k < T->nr; k++)
        T->ev[k].at = (slong) ((double) T->ev[k].at * (double) len / (double) FLINT_MAX(n, 1));
    return 1;
}

/* The caches, and what was missed. */
typedef struct
{
    const slp_trace_struct * func;
    const slp_iface_struct * I;
    slong base;                 /* where the functions are */
    slong nr_sets[2];
    uint32_t * line[2];         /* by set, the lines in it, from that used last; + 1 */
    double size[2];
    double miss[2];
    double time;
    slong work;
}
_cache_struct;

/* Executes the lines of the bytes from lo to hi, w times as seen. */
static void
_fetch(_cache_struct * C, slong lo, slong hi, double w)
{
    slong l;
    int c, k;

    for (l = lo / LINE; l * LINE < hi; l++)
    {
        C->work++;
        for (c = 0; c < 2; c++)
        {
            uint32_t * s = C->line[c] + WAYS * (C->nr_sets[c] ? l % C->nr_sets[c] : 0), id = (uint32_t) l + 1;

            if (C->nr_sets[c] == 0)
                continue;
            for (k = 0; k < WAYS - 1 && s[k] != id; k++) ;
            if (s[k] != id)
                C->time += w * LINE * C->miss[c];
            for (; k > 0; k--)
                s[k] = s[k - 1];
            s[0] = id;
        }
    }
}

/* Executes T, which is at base, w times as seen, adding the instructions of the functions called: from
 * event *e, where the code is at, to the end of the loop that it is in, or of T. */
static void
_run(_cache_struct * C, const slp_trace_struct * T, slong base, slong * e, slong at, double w)
{
    for (; *e < T->nr && C->work < MAX_WORK; (*e)++)
    {
        const slp_trace_event_struct * x = T->ev + *e;

        _fetch(C, base + at, base + x->at, w);
        at = x->at;
        if (x->kind == END)
            return;
        if (x->kind == CALL)
        {
            slong e2 = 0;

            C->time += w * C->func[x->f].nr_ins;
            _run(C, C->func + x->f, C->base + C->I[x->f].at, &e2, 0, w);
        }
        else
        {
            slong top = *e + 1, k, depth = 1;
            double trips;

            for (k = top; depth != 0; k++)
                depth += (T->ev[k].kind == LOOP) - (T->ev[k].kind == END);
            trips = T->ev[k - 1].trips;
            *e = top;
            _run(C, T, base, e, at, w * FLINT_MIN(trips, 1));
            if (trips > 1)
            {
                *e = top;
                _run(C, T, base, e, at, w * (trips - 1));
            }
            /* (*e is at the END now) */
            at = T->ev[k - 1].at;
        }
    }
    _fetch(C, base + at, base + T->len, w);
}

double
_slp_trace_time(const slp_trace_struct * T, const slp_trace_struct * func, const slp_iface_struct * I,
        const slp_target_struct * t, slp_arena_ptr a)
{
    _cache_struct C;
    int c, pass;

    _slp_code_caches(C.size, C.miss, t);
    C.func = func;
    C.I = I;
    C.base = (T->len + LINE - 1) / LINE * LINE;
    C.work = 0;
    for (c = 0; c < 2; c++)
    {
        size_t size;

        C.nr_sets[c] = (slong) C.size[c] / (LINE * WAYS);
        size = FLINT_MAX(C.nr_sets[c], 1) * WAYS * sizeof(uint32_t);
        C.line[c] = _slp_arena_alloc(a, size);
        memset(C.line[c], 0, size);
    }

    /* (the second time, with the code that the first left in the caches) */
    for (pass = 0; pass < 2; pass++)
    {
        slong e = 0;

        C.time = 0;
        _run(&C, T, 0, &e, 0, 1);
    }
    return (C.work < MAX_WORK) ? T->nr_ins + C.time : -1;
}
