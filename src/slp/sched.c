/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

/* Scheduling of machine instructions.
 *
 * The dependency graph of a straight run of instructions has an edge from
 * i to j > i when j must stay after i:
 *
 *   - j reads a register that i is the last to write before it (read after
 *     write), j writes one that i reads after its last write before i
 *     (write after read), or both write it (write after write), as the
 *     machine IR is not SSA (two-address ops write the register they
 *     read).  The zero register is read only and orders nothing.
 *   - i is the last before j with an operand fixed to a register that an
 *     operand of j is fixed to as well (the ranges of such operands must
 *     not meet, see assign.c).
 *   - both access memory, one of them stores, and the words they touch may
 *     be the same: not if they are of distinct arrays (which do not
 *     overlap), nor if they have the same base and their offsets from it
 *     do not overlap.  (A base written between them orders them through
 *     its register.)
 *
 * The pre-RA scheduler, _slp_sched, is for out-of-order machines: it
 * reorders a run only for fewer registers live at once, beyond those the
 * back end has, and leaves latency to the machine.  It keeps the order but
 * for loads, constants and copies of values live at the start of the run,
 * which go just before their first use, and stores, which go just after
 * the last instruction they need; nothing that writes flags moves.  The new
 * order is taken only if it leaves fewer registers live beyond those there
 * are (summed over the run) without more flags written while still
 * needed.
 *
 * Before that, in every straight run outside loops, crowded or not, each
 * store goes up to just after the last instruction it needs (the last to
 * write a register it reads, and the last access to its array, or to one
 * not known, so that it is not reordered with another of the same array)
 * if that lowers the most registers live at once over the run: so an
 * output word is stored as soon as it is made where its register is then
 * free for another value, which saves a callee-saved register or a spill
 * (sqr 4 takes 5% (Zen 4) and 9% (Golden Cove) less latency, one push
 * fewer; mul 12 and mul 16 4-8% less time, 16 and 24 spills and reloads
 * fewer).  Where it frees nothing, the stores stay at the end: stored
 * early between the adcx and adox of a row, they took sqrhi 4 11% and
 * mulhi 8 6% longer on Zen 4.  Stores that also write a register
 * (post-indexed) stay where they are. */

#include "longlong.h"
#include "jit.h"

/* The base register of the memory access x of m, of op flags fl, with the
 * offset in bytes from it of the first byte that x touches (to *off), and
 * the bytes it touches (to *nr_byte); SLP_NONE as the base if not known
 * (indexed). */
static uint32_t
_addr(const slp_mir_struct * m, const slp_mins_struct * x, unsigned fl, int64_t * off,
        slong * nr_byte)
{
    const uint32_t * op = m->opnd + x->opnd;
    int pair = (fl & SLP_MOP_PAIR) != 0;

    *off = x->imm;
    *nr_byte = (1 + pair) * _SLP_MINS_SIZE(x);
    if (fl & SLP_MOP_INDEXED)
        return SLP_NONE;
    if (fl & SLP_MOP_FOLDED)
        return op[x->nr_def + 1];
    /* (post-indexed: at the base, stepped by imm after) */
    if (fl & SLP_MOP_TIED)
    {
        *off = 0;
        return op[x->nr_def];
    }
    return op[x->nr_def + ((fl & SLP_MOP_STORE) ? 1 + pair : 0)];
}

/* Whether the memory accesses x and y of m, of op flags fx and fy, may
 * touch a byte in common. */
static int
_overlap(const slp_mir_struct * m, const slp_mins_struct * x, unsigned fx,
        const slp_mins_struct * y, unsigned fy)
{
    slong ax = _slp_mins_arr(x), ay = _slp_mins_arr(y), nx, ny;
    int64_t ox, oy;
    uint32_t bx, by;

    if (ax >= 0 && ay >= 0 && ax != ay)
        return 0;
    bx = _addr(m, x, fx, &ox, &nx);
    by = _addr(m, y, fy, &oy, &ny);
    if (bx == SLP_NONE || bx != by)
        return 1;
    return ox < oy + ny && oy < ox + nx;
}

/* The flags x of m defines (or SLP_NONE), and the groups of flags it then
 * writes: those it defines, if _slp_flags may make it write only those;
 * or, if it clobbers the flags, defining none, those it clobbers if clob
 * (else none).  A copy writes none (its flags are those it copies). */
static uint32_t
_flags_def(const slp_mir_struct * m, const slp_mins_struct * x, int clob, unsigned * writes)
{
    const uint32_t * op = m->opnd + x->opnd;
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong k;

    *writes = 0;
    if (x->op < SLP_MIR_TARGET)
        return SLP_NONE;
    for (k = 0; k < x->nr_def; k++)
        if (m->vreg[op[k]].cls == SLP_RC_FLAGS)
        {
            *writes = (B->narrow != NULL && B->narrow(m, x->op) != 0)
                ? _slp_flags_read(m, op[k]) : _slp_flags_written(m, x->op);
            return op[k];
        }
    *writes = (clob && (_slp_mop_info(m, x->op)->flags & SLP_MOP_CLOBBER))
        ? _slp_flags_written(m, x->op) : 0;
    return SLP_NONE;
}

void
_slp_sched_start(const slp_mir_struct * m, uint32_t * cur, const uint32_t * f, slong nr)
{
    slong g, k;

    for (g = 0; g < 3; g++)
        cur[g] = SLP_NONE;
    for (k = 0; k < nr; k++)
        for (g = 0; g < 3; g++)
            if (_slp_flags_read(m, f[k]) & (1u << g))
                cur[g] = f[k];
}

/* _slp_sched_clobbers, for x writing the groups w */
static int
_clobbers(const slp_mir_struct * m, const slp_mins_struct * x, unsigned w,
        const uint32_t * cur, const slong * left)
{
    const uint32_t * op = m->opnd + x->opnd;
    slong g, k;

    for (g = 0; g < 3; g++)
    {
        slong mine = 0;

        if (!(w & (1u << g)) || cur[g] == SLP_NONE)
            continue;
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            mine += (op[k] == cur[g]);
        if (left[cur[g]] > mine)
            return 1;
    }
    return 0;
}

int
_slp_sched_clobbers(const slp_mir_struct * m, const slp_mins_struct * x, int clob,
        const uint32_t * cur, const slong * left)
{
    unsigned w;

    _flags_def(m, x, clob, &w);
    return _clobbers(m, x, w, cur, left);
}

/* _slp_sched_written, for x defining the flags d and writing the groups
 * w */
static void
_written(const slp_mir_struct * m, const slp_mins_struct * x, uint32_t d, unsigned w,
        uint32_t * cur)
{
    slong g, k;

    /* (the flags a copy makes are those it copies: they stand for them
       from there, as their uses are mostly the copy's) */
    if (x->op == SLP_MIR_COPY)
    {
        const uint32_t * op = m->opnd + x->opnd;

        for (k = 0; k < x->nr_def; k++)
            for (g = 0; g < 3; g++)
                if (cur[g] == op[x->nr_def + k] && m->vreg[op[k]].cls == SLP_RC_FLAGS)
                    cur[g] = op[k];
        return;
    }

    for (g = 0; g < 3; g++)
        if (w & (1u << g))
            cur[g] = (d != SLP_NONE && (_slp_flags_read(m, d) & (1u << g))) ? d : SLP_NONE;
}

void
_slp_sched_written(const slp_mir_struct * m, const slp_mins_struct * x, int clob, uint32_t * cur)
{
    unsigned w;
    uint32_t d = _flags_def(m, x, clob, &w);

    _written(m, x, d, w, cur);
}

int
_slp_dag(slp_dag_struct * D, const slp_mir_struct * m, slong top, slong n, slp_arena_ptr a)
{
    slong nr_vreg = m->nr_vreg, nr_edge = 0, nr_mem = 0, nr_opnd = 0, nr_aux = 1, max_edge, i, j, k;
    slong * def, * head, * next, * from, * to, * mem, * mnext, * mlast, * nr_st;
    unsigned * fl;              /* instruction -> the flags of its op (0 for a
                                   pseudo op) */
    slong pin[64];              /* register -> the last instruction with an
                                   operand fixed to it, or -1 */

    fl = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(unsigned));
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        unsigned c = x->op;

        fl[i] = (c < SLP_MIR_TARGET) ? 0 : _slp_mop_info(m, c)->flags;
        if (c < SLP_MIR_TARGET ? (c != SLP_MIR_COPY)
                : (fl[i] & (SLP_MOP_BRANCH | SLP_MOP_VARIABLE)) != 0)
            return 0;
        nr_opnd += x->nr_def + x->nr_use;
        if (fl[i] & (SLP_MOP_LOAD | SLP_MOP_STORE))
        {
            nr_mem++;
            nr_aux = FLINT_MAX(nr_aux, (slong) x->aux + 1);
        }
    }

    /* the stores of each array (aux 0: not known), and the accesses of each,
       a list from mlast[aux] back through mnext (of places in mem) */
    nr_st = _slp_arena_alloc(a, 2 * nr_aux * sizeof(slong));
    mlast = nr_st + nr_aux;
    for (j = 0; j < nr_aux; j++)
        nr_st[j] = 0, mlast[j] = -1;
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;

        if (fl[i] & SLP_MOP_STORE)
            nr_st[x->aux]++;
    }

    /* the last def of a register, and the uses since (a list through next) */
    def = _slp_arena_alloc(a, 2 * FLINT_MAX(nr_vreg, 1) * sizeof(slong));
    head = def + nr_vreg;
    /* (of those of the run alone, which may be short) */
    for (i = 0; i < n; i++)
        for (j = 0; j < m->ins[top + i].nr_def + m->ins[top + i].nr_use; j++)
        {
            k = m->opnd[m->ins[top + i].opnd + j];
            def[k] = head[k] = -1;
        }

    /* edges: at most a def and the uses before it, and the last instruction
       with an operand fixed to the same register, per operand, and the
       memory accesses before, per access */
    max_edge = 3 * nr_opnd + nr_mem * (nr_mem - 1) / 2 + 1;
    next = _slp_arena_alloc(a, 2 * (nr_opnd + 1) * sizeof(slong));
    from = _slp_arena_alloc(a, 2 * max_edge * sizeof(slong));
    to = from + max_edge;
    mem = _slp_arena_alloc(a, 2 * FLINT_MAX(nr_mem, 1) * sizeof(slong));
    mnext = mem + FLINT_MAX(nr_mem, 1);
    nr_mem = 0;
    for (j = 0; j < 64; j++)
        pin[j] = -1;

    for (i = 0, k = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];

            if (m->vreg[v].flags & SLP_VREG_ZERO)
                continue;
            if (def[v] >= 0)
            {
                from[nr_edge] = def[v];
                to[nr_edge++] = i;
            }
            next[k] = head[v];
            next[k + 1] = i;
            head[v] = k;
            k += 2;
        }
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = op[j];
            slong u;

            if (def[v] >= 0)
            {
                from[nr_edge] = def[v];
                to[nr_edge++] = i;
            }
            for (u = head[v]; u >= 0; u = next[u])
                if (next[u + 1] != i)
                {
                    from[nr_edge] = next[u + 1];
                    to[nr_edge++] = i;
                }
            head[v] = -1;
            def[v] = i;
        }

        for (j = 0; j < x->nr_def + x->nr_use; j++)
        {
            unsigned r = m->vreg[op[j]].reg;

            if (m->vreg[op[j]].cls == SLP_RC_FLAGS || r == SLP_NOREG
                    || (m->vreg[op[j]].flags & SLP_VREG_ZERO))
                continue;
            FLINT_ASSERT(r < 64);
            if (pin[r] >= 0 && pin[r] != i)
            {
                from[nr_edge] = pin[r];
                to[nr_edge++] = i;
            }
            pin[r] = i;
        }

        /* (an access of a known array needs only those of that array and
           of none known: none, if a load where neither is stored) */
        if (fl[i] & (SLP_MOP_LOAD | SLP_MOP_STORE))
        {
            int st = (fl[i] & SLP_MOP_STORE) != 0;
            slong g, l;

            if (!st && x->aux != 0 && nr_st[x->aux] == 0 && nr_st[0] == 0)
                continue;
            for (g = 0; g < 2; g++)
            {
                if (g == 1 && x->aux == 0)
                    break;
                for (l = (x->aux == 0) ? nr_mem - 1 : mlast[g == 0 ? x->aux : 0]; l >= 0;
                        l = (x->aux == 0) ? l - 1 : mnext[l])
                {
                    const slp_mins_struct * y = m->ins + top + mem[l];

                    if ((st || (fl[mem[l]] & SLP_MOP_STORE))
                            && _overlap(m, x, fl[i], y, fl[mem[l]]))
                    {
                        from[nr_edge] = mem[l];
                        to[nr_edge++] = i;
                    }
                }
            }
            mem[nr_mem] = i;
            mnext[nr_mem] = mlast[x->aux];
            mlast[x->aux] = nr_mem++;
        }
    }

    FLINT_ASSERT(nr_edge <= max_edge);

    /* successors and predecessors, by instruction */
    D->first = _slp_arena_alloc(a, 2 * (n + 1) * sizeof(slong));
    D->pfirst = D->first + n + 1;
    D->succ = _slp_arena_alloc(a, 2 * (nr_edge + 1) * sizeof(slong));
    D->pred = D->succ + nr_edge + 1;
    for (i = 0; i <= n; i++)
        D->first[i] = D->pfirst[i] = 0;
    for (j = 0; j < nr_edge; j++)
    {
        D->first[from[j] + 1]++;
        D->pfirst[to[j] + 1]++;
    }
    for (i = 0; i < n; i++)
    {
        D->first[i + 1] += D->first[i];
        D->pfirst[i + 1] += D->pfirst[i];
    }
    for (j = 0; j < nr_edge; j++)
    {
        D->succ[D->first[from[j]]++] = to[j];
        D->pred[D->pfirst[to[j]]++] = from[j];
    }
    for (i = n; i > 0; i--)
    {
        D->first[i] = D->first[i - 1];
        D->pfirst[i] = D->pfirst[i - 1];
    }
    D->first[0] = D->pfirst[0] = 0;
    D->nr = n;

    return 1;
}

/* The pre-RA scheduler ******************************************************/

#define SLP_SCHED_RUN 512

/* A run being scheduled, of n instructions of m from top.  Each operand of
 * a general register (not the zero register) is of an instance of it: the
 * value one def leaves there, or the value at top, read by the uses up to
 * the next def.  An instance is live from its def (or top) to its last use,
 * or to the end if it is still read after the run (out). */
typedef struct
{
    slp_mir_ptr m;
    slong top;
    slong n;
    slong * at;                 /* instruction -> its first operand in inst */
    slong * inst;               /* operand -> its instance, or -1 */
    slong * nr_use;             /* instance -> its uses in the run */
    char * out;                 /* instance -> whether read after the run */
    char * in;                  /* instance -> whether live at top */
    slong nr_in;                /* instances live at top */
    slong * rem;                /* instance -> uses not yet placed */
    slong * left;               /* register -> uses not yet placed, and 1
                                   if read after the run (for the flags) */
    uint32_t * fd;              /* instruction -> the flags it defines, or
                                   SLP_NONE */
    unsigned * fw;              /* instruction -> the groups of flags it
                                   writes (as _flags_def, clobbers too) */
    uint32_t cur[3];            /* the flags, as _slp_sched_start */
    slong live;                 /* general registers live */
}
slp_sched_struct;

/* Instruction i placed next: its uses read (an instance whose last use
 * it is ends, once however often it is read there), and its defs made (an
 * instance that is read starts). */
static void
_place(slp_sched_struct * S, slong i)
{
    const slp_mins_struct * x = S->m->ins + S->top + i;
    const uint32_t * op = S->m->opnd + x->opnd;
    const slong * inst = S->inst + S->at[i];
    slong j;

    for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
    {
        slong e = inst[j];

        S->left[op[j]]--;
        if (e >= 0 && --S->rem[e] == 0 && !S->out[e])
            S->live--;
    }
    for (j = 0; j < x->nr_def; j++)
    {
        slong e = inst[j];

        if (e >= 0 && (S->nr_use[e] != 0 || S->out[e]))
            S->live++;
    }
    _written(S->m, x, S->fd[i], S->fw[i], S->cur);
}

/* S set to the start of the run (no instruction placed): left from the
 * nr_vt registers vt of the run. */
static void
_restart(slp_sched_struct * S, slong nr_inst, const uint32_t * cin, slong nr_cin,
        const slong * left, const uint32_t * vt, slong nr_vt)
{
    slong k;

    memcpy(S->rem, S->nr_use, nr_inst * sizeof(slong));
    for (k = 0; k < nr_vt; k++)
        S->left[vt[k]] = left[vt[k]];
    _slp_sched_start(S->m, S->cur, cin, nr_cin);
    S->live = S->nr_in;
}

/* The ready instructions, by priority: each priority p (from 0, and few
 * more than 2 n, as _priorities makes them) has a bit in the bitmap bm,
 * with the instructions of that priority in a list from head[p] through
 * next, and no word of bm below *lo has a bit set. */
static void
_push(ulong * bm, slong * head, slong * next, slong * lo, slong i, const slong * pr)
{
    slong b = pr[i];

    next[i] = head[b];
    head[b] = i;
    bm[b / FLINT_BITS] |= UWORD(1) << (b % FLINT_BITS);
    *lo = FLINT_MIN(*lo, b / FLINT_BITS);
}

static slong
_pop(ulong * bm, slong * head, const slong * next, slong * lo)
{
    slong b, i;

    while (bm[*lo] == 0)
        (*lo)++;
    b = *lo * FLINT_BITS + flint_ctz(bm[*lo]);
    i = head[b];
    head[b] = next[i];
    if (head[b] < 0)
        bm[b / FLINT_BITS] &= ~(UWORD(1) << (b % FLINT_BITS));
    return i;
}

/* Sets the priority pr of each instruction of the run of S, with graph D
 * (see below), the least 0, and returns the greatest + 1.  lu (of the
 * instances) is scratch. */
static slong
_priorities(const slp_sched_struct * S, const slp_dag_struct * D, slong * pr, slong * lu)
{
    slong n = S->n, i, j, lo, hi;

    /* the priority of each instruction: its place, as 2 i, but for one
       that defines some values, but no flags, and reads only values that
       stay live until the first that needs it anyway (live at top, read
       after the run, or read again from there on, in this order), or that
       others read too (the base of loads, which one register keeps for
       them all: a load, a constant, a copy of an argument), just before
       that first, and for one that defines nothing (a store), just after the
       last it needs: as neither writes flags, the order keeps the flags as
       they were (and the ready instruction of least priority goes next) */
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = S->m->ins + S->top + i;

        pr[i] = 2 * i;
        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            if (S->inst[S->at[i] + j] >= 0)
                lu[S->inst[S->at[i] + j]] = i;
    }
    for (i = n - 1; i >= 0; i--)
    {
        const slp_mins_struct * x = S->m->ins + S->top + i;
        const uint32_t * op = S->m->opnd + x->opnd;
        slong first = WORD_MAX;

        slong next = WORD_MAX;

        if (x->nr_def == 0 || D->first[i] == D->first[i + 1] || S->fd[i] != SLP_NONE || S->fw[i] != 0)
            continue;
        for (j = D->first[i]; j < D->first[i + 1]; j++)
            next = FLINT_MIN(next, D->succ[j]);
        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            slong e = S->inst[S->at[i] + j];

            if (S->m->vreg[op[j]].cls != SLP_RC_GPR
                    || (e >= 0 && !S->in[e] && !S->out[e] && lu[e] < next && S->nr_use[e] < 2))
                break;
        }
        if (j < x->nr_def + x->nr_use)
            continue;
        for (j = D->first[i]; j < D->first[i + 1]; j++)
            first = FLINT_MIN(first, pr[D->succ[j]]);
        pr[i] = first - 1;
    }
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = S->m->ins + S->top + i;
        slong last = -1;

        if (x->nr_def != 0 || D->pfirst[i] == D->pfirst[i + 1] || S->fd[i] != SLP_NONE || S->fw[i] != 0)
            continue;
        for (j = D->pfirst[i]; j < D->pfirst[i + 1]; j++)
            last = FLINT_MAX(last, pr[D->pred[j]]);
        pr[i] = last + 1;
    }

    /* (chains of openers, or of stores, go below -1 or above 2 n + 1) */
    for (i = 0, lo = hi = pr[0]; i < n; i++)
    {
        lo = FLINT_MIN(lo, pr[i]);
        hi = FLINT_MAX(hi, pr[i]);
    }
    for (i = 0; i < n; i++)
        pr[i] -= lo;
    return hi - lo + 1;
}

/* Whether more than k general registers (those v with gpr[v]) are live
 * after some instruction of the run of n instructions of m from top, in
 * its order, by a backward sweep from those read after the run (last[v],
 * as below).  live (all 0, per register) and vt (of nr_opnd, the operands
 * of the run) are scratch, live left as it was. */
static int
_crowded(const slp_mir_struct * m, slong top, slong n, const slong * last, slong k,
        const char * gpr, char * live, uint32_t * vt)
{
    slong nr = 0, nr_vt = 0, i, j;
    int more = 0;

    /* live[v]: 2 if live (at first, if read after the run), 1 if not, 0 if
       not a general register of the run */
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = 0; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];

            if (live[v] == 0 && gpr[v])
            {
                live[v] = 1 + (last[v] > top + n - 1);
                nr += (live[v] == 2);
                vt[nr_vt++] = v;
            }
        }
    }

    for (i = n - 1; i >= 0 && !more; i--)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        more = (nr > k);
        for (j = 0; j < x->nr_def; j++)
            if (live[op[j]] == 2)
            {
                live[op[j]] = 1;
                nr--;
            }
        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
            if (live[op[j]] == 1)
            {
                live[op[j]] = 2;
                nr++;
            }
    }

    for (j = 0; j < nr_vt; j++)
        live[vt[j]] = 0;
    return more;
}

/* Reorders the run of n instructions of m from top, with k general
 * registers, if that leaves fewer registers live beyond k, without more
 * flags that are written while still needed.  last[v] is the last
 * instruction of m with an operand v; curi (all -1), seen (all 0) and
 * left (all 0) are scratch, per register, and are left so. */
static void
_run(slp_mir_ptr m, slong top, slong n, const slong * last, slong k, const char * gpr,
        slong * curi, char * seen, slong * left, slp_arena_ptr a)
{
    slp_sched_struct S;
    slp_dag_struct D;
    slong nr_opnd = 0, nr_inst = 0, nr_vt = 0, nr_cin = 0, nr_bm = 0, nr_pr = 0, lo = 0, i, j, e, pass;
    slong * pr, * npred, * rdy, * head = NULL, * order, excess[2] = { 0, 0 }, clob[2] = { 0, 0 };
    ulong * bm = NULL;
    uint32_t * vt, * cin;
    slp_mins_struct * ins;

    if (n < 3)
        return;
    for (i = 0; i < n; i++)
        nr_opnd += m->ins[top + i].nr_def + m->ins[top + i].nr_use;
    vt = _slp_arena_alloc(a, FLINT_MAX(nr_opnd, 1) * sizeof(uint32_t));
    if (!_crowded(m, top, n, last, k, gpr, seen, vt))
        return;
    nr_opnd = 0;

    S.m = m;
    S.top = top;
    S.n = n;
    S.at = _slp_arena_alloc(a, (n + 1) * sizeof(slong));
    for (i = 0; i < n; i++)
    {
        S.at[i] = nr_opnd;
        nr_opnd += m->ins[top + i].nr_def + m->ins[top + i].nr_use;
    }
    S.at[n] = nr_opnd;
    S.inst = _slp_arena_alloc(a, FLINT_MAX(nr_opnd, 1) * sizeof(slong));
    S.nr_use = _slp_arena_alloc(a, 2 * FLINT_MAX(nr_opnd, 1) * sizeof(slong));
    S.rem = S.nr_use + FLINT_MAX(nr_opnd, 1);
    S.out = _slp_arena_alloc(a, 2 * FLINT_MAX(nr_opnd, 1));
    S.in = S.out + FLINT_MAX(nr_opnd, 1);
    S.left = _slp_arena_alloc(a, m->nr_vreg * sizeof(slong));
    S.fd = _slp_arena_alloc(a, n * sizeof(uint32_t));
    S.fw = _slp_arena_alloc(a, n * sizeof(unsigned));
    for (i = 0; i < n; i++)
        S.fd[i] = _flags_def(m, m->ins + top + i, 1, S.fw + i);
    S.nr_in = 0;
    cin = _slp_arena_alloc(a, FLINT_MAX(nr_opnd, 1) * sizeof(uint32_t));

    /* the instances, in order */
    for (i = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];
            int gpr = (m->vreg[v].cls == SLP_RC_GPR && !(m->vreg[v].flags & SLP_VREG_ZERO));

            if (!seen[v])
            {
                seen[v] = 1;
                vt[nr_vt++] = v;
                if (gpr)
                {
                    S.nr_use[nr_inst] = 0;
                    S.out[nr_inst] = 0;
                    S.in[nr_inst] = 1;
                    curi[v] = nr_inst++;
                    S.nr_in++;
                }
                else if (m->vreg[v].cls == SLP_RC_FLAGS)
                    cin[nr_cin++] = v;
            }
            left[v]++;
            S.inst[S.at[i] + j] = gpr ? curi[v] : -1;
            if (gpr)
                S.nr_use[curi[v]]++;
        }
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = op[j];
            int gpr = (m->vreg[v].cls == SLP_RC_GPR && !(m->vreg[v].flags & SLP_VREG_ZERO));

            if (!seen[v])
            {
                seen[v] = 1;
                vt[nr_vt++] = v;
            }
            S.inst[S.at[i] + j] = -1;
            if (gpr)
            {
                S.nr_use[nr_inst] = 0;
                S.out[nr_inst] = 0;
                S.in[nr_inst] = 0;
                S.inst[S.at[i] + j] = nr_inst;
                curi[v] = nr_inst++;
            }
        }
    }
    for (j = 0; j < nr_vt; j++)
        if (last[vt[j]] >= top + n)
        {
            if (curi[vt[j]] >= 0)
                S.out[curi[vt[j]]] = 1;
            left[vt[j]]++;
        }

    order = _slp_arena_alloc(a, 4 * n * sizeof(slong));
    pr = order + n;
    npred = pr + n;
    rdy = npred + n;            /* (next, of _push) */

    /* the registers live beyond k, and the flags written while still
       needed, in order (pass 0): nothing to gain if none are, else as
       scheduled (pass 1) */
    for (pass = 0; pass < 2; pass++)
    {
        if (pass == 1)
        {
            if (excess[0] == 0 || !_slp_dag(&D, m, top, n, a))
                break;
            nr_pr = _priorities(&S, &D, pr, _slp_arena_alloc(a, FLINT_MAX(nr_inst, 1) * sizeof(slong)));
            nr_bm = (nr_pr - 1) / FLINT_BITS + 1;
            bm = _slp_arena_alloc(a, nr_bm * sizeof(ulong));
            head = _slp_arena_alloc(a, nr_pr * sizeof(slong));
        }

        _restart(&S, nr_inst, cin, nr_cin, left, vt, nr_vt);
        excess[pass] = clob[pass] = 0;
        if (pass == 1)
        {
            for (j = 0; j < nr_bm; j++)
                bm[j] = 0;
            for (j = 0; j < nr_pr; j++)
                head[j] = -1;
            lo = nr_bm - 1;
            for (i = 0; i < n; i++)
            {
                npred[i] = D.pfirst[i + 1] - D.pfirst[i];
                if (npred[i] == 0)
                    _push(bm, head, rdy, &lo, i, pr);
            }
        }

        for (e = 0; e < n; e++)
        {
            slong pick = e;

            if (pass == 1)
            {
                pick = _pop(bm, head, rdy, &lo);
                for (j = D.first[pick]; j < D.first[pick + 1]; j++)
                    if (--npred[D.succ[j]] == 0)
                        _push(bm, head, rdy, &lo, D.succ[j], pr);
            }
            clob[pass] += _clobbers(m, m->ins + top + pick, S.fw[pick], S.cur, S.left);
            _place(&S, pick);
            excess[pass] += FLINT_MAX(S.live - k, 0);
            order[e] = pick;
        }
    }

    if (pass == 2 && clob[1] <= clob[0] && excess[1] < excess[0])
    {
        ins = _slp_arena_alloc(a, n * sizeof(slp_mins_struct));
        for (i = 0; i < n; i++)
            ins[i] = m->ins[top + order[i]];
        memcpy(m->ins + top, ins, n * sizeof(slp_mins_struct));
    }

    for (j = 0; j < nr_vt; j++)
    {
        curi[vt[j]] = -1;
        seen[vt[j]] = 0;
        left[vt[j]] = 0;
    }
}

/* The most general registers live at once over the instructions x[0],
 * ..., x[n - 1] of m, a run in some order ending before end, those with a
 * last use at or after end live at its end (with live, 0 for every vreg on
 * entry and on return, and vt, scratch of the operands of the run). */
static slong
_peak(const slp_mir_struct * m, const slp_mins_struct * x, slong n, slong end,
        const slong * last, const char * gpr, char * live, uint32_t * vt)
{
    slong nr = 0, nr_vt = 0, peak, i, j;

    for (i = 0; i < n; i++)
        for (j = 0; j < x[i].nr_def + x[i].nr_use; j++)
        {
            uint32_t v = m->opnd[x[i].opnd + j];

            if (gpr[v] && !live[v])
            {
                live[v] = 1 + (last[v] >= end);
                nr += (live[v] == 2);
                vt[nr_vt++] = v;
            }
        }
    peak = nr;
    for (i = n - 1; i >= 0; i--)
    {
        const uint32_t * op = m->opnd + x[i].opnd;

        for (j = 0; j < x[i].nr_def; j++)
            if (live[op[j]] == 2)
            {
                live[op[j]] = 1;
                nr--;
            }
        for (j = x[i].nr_def; j < x[i].nr_def + x[i].nr_use; j++)
            if (live[op[j]] == 1)
            {
                live[op[j]] = 2;
                nr++;
            }
        peak = FLINT_MAX(peak, nr);
    }
    for (j = 0; j < nr_vt; j++)
        live[vt[j]] = 0;
    return peak;
}

/* Moves the stores of the straight run [top, end) of m up (see above), if
 * that lowers the most general registers live at once over it (by last,
 * the last use of each vreg, and gpr, with live and vt scratch as for
 * _peak), with ldef and lmem scratch of the vregs and arrays (-1 on entry
 * and on return: the last def of each, and the latest place an access of
 * each goes to), anchor scratch of the run (where each store goes: after
 * the instruction anchor, -2 if it stays) and tmp of the run, and then and next, both of the run and
 * one more. */
static void
_hoist_run(slp_mir_ptr m, const slp_backend_struct * B, slong top, slong end,
        slong * ldef, slong * lmem, slong * anchor, slp_mins_struct * tmp, slong * then, slong * next,
        const slong * last, const char * gpr, char * live, uint32_t * vt)
{
    slong ix, k, lunk = -1, lany = -1, nr = 0, nst = 0;

    for (ix = top; ix < end; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        const uint32_t * op = m->opnd + x->opnd;
        unsigned fl = (x->op >= SLP_MIR_TARGET) ? B->mop[x->op - SLP_MIR_TARGET].flags : 0;
        slong arr = _slp_mins_arr(x), e = top - 1;

        anchor[ix - top] = -2;
        if ((fl & SLP_MOP_STORE) && x->nr_def == 0)
        {
            /* after the defs of its operands (never stores) and where the
               accesses it may touch went (after a store moved up as after
               its anchor, which puts it behind that store) */
            for (k = 0; k < x->nr_use; k++)
                e = FLINT_MAX(e, ldef[op[k]]);
            e = FLINT_MAX(e, (arr >= 0) ? FLINT_MAX(lmem[arr], lunk) : lany);
            anchor[ix - top] = e;
            nst += (e != ix - 1);
        }
        for (k = 0; k < x->nr_def; k++)
            ldef[op[k]] = ix;
        if (fl & (SLP_MOP_LOAD | SLP_MOP_STORE))
        {
            /* (where it goes: the latest so far, as stores move up) */
            slong at = (anchor[ix - top] != -2) ? anchor[ix - top] : ix;

            lany = FLINT_MAX(lany, at);
            if (arr >= 0)
                lmem[arr] = FLINT_MAX(lmem[arr], at);
            else
                lunk = FLINT_MAX(lunk, at);
        }
    }

    if (nst != 0)
    {
        /* the run again: the stores anchored before it first, then each
           instruction staying, each followed by those anchored at it */
        for (ix = top - 1; ix < end; ix++)
            then[ix - top + 1] = -1;
        for (k = end - 1; k >= top; k--)
            if (anchor[k - top] != -2)
            {
                next[k - top] = then[anchor[k - top] - top + 1];
                then[anchor[k - top] - top + 1] = k;
            }
        for (ix = top - 1; ix < end; ix++)
        {
            if (ix >= top && anchor[ix - top] != -2)
                continue;
            if (ix >= top)
                tmp[nr++] = m->ins[ix];
            for (k = then[ix - top + 1]; k >= 0; k = next[k - top])
                tmp[nr++] = m->ins[k];
        }
        FLINT_ASSERT(nr == end - top);
        if (_peak(m, tmp, nr, end, last, gpr, live, vt)
                < _peak(m, m->ins + top, nr, end, last, gpr, live, vt))
            for (ix = top; ix < end; ix++)
                m->ins[ix] = tmp[ix - top];
    }

    for (ix = top; ix < end; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        slong arr = _slp_mins_arr(x);

        for (k = 0; k < x->nr_def; k++)
            ldef[m->opnd[x->opnd + k]] = -1;
        if (arr >= 0)
            lmem[arr] = -1;
    }
}

void
_slp_sched(slp_mir_ptr m, slp_arena_ptr a)
{
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong nv = m->nr_vreg, n = m->nr_ins, ix, top, j;
    slong * last, * curi, * left, * label, * depth;
    char * seen, * gpr, * brk;

    last = _slp_arena_alloc(a, 3 * FLINT_MAX(nv, 1) * sizeof(slong));
    curi = last + nv;
    left = curi + nv;
    seen = _slp_arena_alloc(a, 2 * FLINT_MAX(nv, 1) + n + 1);
    gpr = seen + nv;
    brk = gpr + nv;
    for (j = 0; j < nv; j++)
    {
        last[j] = -1;
        curi[j] = -1;
        left[j] = 0;
        seen[j] = 0;
        gpr[j] = (m->vreg[j].cls == SLP_RC_GPR && !(m->vreg[j].flags & SLP_VREG_ZERO));
    }
    label = _slp_arena_alloc(a, (FLINT_MAX(m->nr_label, 1) + n + 1) * sizeof(slong));
    depth = label + FLINT_MAX(m->nr_label, 1);

    /* brk[ix]: 2 if a branch, 1 if no other target op nor a copy (ending
       a run), else 0 */
    for (ix = 0; ix < n; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;
        unsigned c = x->op, fl;

        if (c < SLP_MIR_TARGET)
            brk[ix] = (c != SLP_MIR_COPY);
        else
        {
            fl = B->mop[c - SLP_MIR_TARGET].flags;
            brk[ix] = (fl & SLP_MOP_BRANCH) ? 2 : (fl & SLP_MOP_VARIABLE) ? 1 : 0;
        }
        if (c == SLP_MIR_LABEL)
            label[x->aux] = ix;
    }

    /* the instructions in loops (from a label to a branch back to it) */
    for (ix = 0; ix <= n; ix++)
        depth[ix] = 0;
    for (ix = 0; ix < n; ix++)
        if (brk[ix] == 2 && label[m->ins[ix].aux] <= ix)
        {
            depth[label[m->ins[ix].aux]]++;
            depth[ix + 1]--;
        }
    for (ix = 1; ix <= n; ix++)
        depth[ix] += depth[ix - 1];

    /* the stores up, in each straight run outside loops (nothing moves
       across the instructions ending runs, so that brk and depth stay
       right) */
    {
        slong nr_arr = 0, nr_opnd = 0, * ldef, * lmem, * anchor, * then;
        slp_mins_struct * tmp;
        uint32_t * vt;

        for (ix = 0; ix < n; ix++)
        {
            const slp_mins_struct * x = m->ins + ix;

            nr_arr = FLINT_MAX(nr_arr, _slp_mins_arr(x) + 1);
            nr_opnd += x->nr_def + x->nr_use;
            for (j = 0; j < x->nr_def + x->nr_use; j++)
                last[m->opnd[x->opnd + j]] = ix;
        }
        vt = _slp_arena_alloc(a, FLINT_MAX(nr_opnd, 1) * sizeof(uint32_t));
        ldef = _slp_arena_alloc(a, (FLINT_MAX(nv, 1) + nr_arr + 3 * (n + 1)) * sizeof(slong));
        lmem = ldef + FLINT_MAX(nv, 1);
        anchor = lmem + nr_arr;
        then = anchor + n + 1;
        tmp = _slp_arena_alloc(a, FLINT_MAX(n, 1) * sizeof(slp_mins_struct));
        for (j = 0; j < nv; j++)
            ldef[j] = -1;
        for (j = 0; j < nr_arr; j++)
            lmem[j] = -1;
        for (top = 0; top < n; top = ix + 1)
        {
            for (ix = top; ix < n && depth[ix] == 0 && brk[ix] == 0; ix++)
                ;
            if (ix - top >= 2)
                _hoist_run(m, B, top, ix, ldef, lmem, anchor, tmp, then, then + n + 1, last, gpr, seen, vt);
        }
    }

    for (ix = 0; ix < n; ix++)
    {
        const slp_mins_struct * x = m->ins + ix;

        for (j = 0; j < x->nr_def + x->nr_use; j++)
            last[m->opnd[x->opnd + j]] = ix;
    }

    /* the runs of target ops (but branches) and copies outside loops, of
       at most SLP_SCHED_RUN instructions (so that the memory accesses
       compared stay few) */
    for (top = 0; top < n; top = ix + 1)
    {
        for (ix = top; ix < n && depth[ix] == 0 && brk[ix] == 0; ix++)
            ;
        for (j = top; j < ix; j += SLP_SCHED_RUN)
        {
            slp_arena_mark_struct mark = _slp_arena_mark(a);

            _run(m, j, FLINT_MIN(ix - j, SLP_SCHED_RUN), last, B->nr_regs, gpr, curi, seen,
                    left, a);
            _slp_arena_release(a, mark);
        }
    }
}
