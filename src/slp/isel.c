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

    *w = (info->type == SLP_MAIN) ? ((const ulong *) p->cst)[info->aux]
                                  : p->cst64[info->aux];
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
    S->astep[k] = 8;
    touched[nr_t++] = k;

    for (j = ix + 1; j <= end && ok; j++)
    {
        slp_ins_srcptr ins = p->ins + j;
        const uint32_t * s = _slots(p, ins);
        unsigned op = ins->op;
        int i = (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1 : -1;

        if (op == SLP_OP_MUL_2EXP && S->role[s[0]] == 1 && _const(p, s[1], &w) && w < 8)
        {
            S->role[ins->out0] = 2;
            S->ax[ins->out0] = SLP_NONE;
            S->astep[ins->out0] = INT64_C(8) << w;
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
            if (S->role[s[x]] != 0 && (x != i || (int32_t) s[i + 2] < lo
                                       || (int32_t) s[i + 2] > hi))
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
            int i = (op == SLP_OP_LOAD) ? 0 : (op == SLP_OP_STORE) ? 1 : -1;
            slp_ptr_struct * e;

            if ((op == SLP_OP_MUL_2EXP || op == SLP_OP_ADD) && S->role[ins->out0] != 0)
            {
                S->skip[j] = 1;
                continue;
            }
            if (i < 0 || S->role[s[i]] == 0 || _slp_isel_ptr_of(*pt, *nr_pt, s[i + 1], s[i]) != NULL)
                continue;

            e = *pt + (*nr_pt)++;
            e->addr = s[i];
            e->arr = s[i + 1];
            e->step = S->astep[s[i]];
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

slong
_slp_isel_array_of(const uint32_t * base, slong nr_arrs, const slp_ptr_struct * pt,
        slong nr_pt, uint32_t v)
{
    slong k;

    for (k = 0; k < nr_arrs; k++)
        if (base[k] == v)
            return k;
    for (k = 0; k < nr_pt; k++)
        if (pt[k].reg == v)
            return pt[k].arr;
    return -1;
}

int
_slp_isel_may_alias(const slp_mir_struct * m, slong a1, uint32_t b1, int64_t o1,
        const slp_mins_struct * z, slong a2)
{
    unsigned fl = _slp_mop_info(m, z->op)->flags;
    int pair = (fl & SLP_MOP_PAIR) != 0;
    uint32_t b2 = m->opnd[z->opnd + z->nr_def + ((fl & SLP_MOP_STORE) ? 1 + pair : 0)];

    if (a1 >= 0 && a2 >= 0 && a1 != a2)
        return 0;
    if (b1 == b2 && !(fl & SLP_MOP_INDEXED))
        return o1 == z->imm || (pair && o1 == z->imm + 8);
    return 1;
}

/* Whether memory accesses x and y (not pairs), of arrays ax and ay (or
 * -1), may touch a word in common. */
static int
_conflict(const slp_mir_struct * m, const slp_mins_struct * x, slong ax,
        const slp_mins_struct * y, slong ay)
{
    if (ax >= 0 && ay >= 0 && ax != ay)
        return 0;
    if (_slp_mop_info(m, x->op)->flags & SLP_MOP_INDEXED)
        return 1;
    return _slp_isel_may_alias(m, ax, m->opnd[x->opnd + 1], x->imm, y, ay);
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
 * before it is written (by the next value made in it, or by the copy at
 * the end of the loop, if its next value vc is not c), nor is the def of
 * the op read after that: t = copy c; d = op t, ...  becomes c = op c,
 * ..., and d is c after.  The nr next values v must not include d. */
static void
_coalesce_tied(slp_mir_ptr m, slong cp, uint32_t c, uint32_t vc, const uint32_t * v, slong nr)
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
    if (nd <= y || (nd == m->nr_ins && vc == c))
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

/* Makes the next values of the carried registers c of a loop (nr of
 * them, the next values in the registers v, or SLP_NONE for constants) in
 * c where it can (and sets v[k] to c[k] then), so that the copy at the
 * end of the loop has nothing to do for them.  It can if the body, from
 * MIR instruction top, has no branch or label, and v[k] is a register
 * made in it, by an instruction after which c[k] is not read; v[k] must
 * not be the next value of another, nor c[k] the next value of any.  (The
 * instruction making v[k] may read c[k], as it reads before it writes.)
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

        if (vk == SLP_NONE || vk == c[k] || m->vreg[c[k]].cls != SLP_RC_GPR
                || m->vreg[vk].cls != SLP_RC_GPR || (m->vreg[vk].flags & SLP_VREG_ZERO))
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
                    read = 1;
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
                _coalesce_tied(m, ix, r, (r == c[k]) ? v[k] : SLP_NONE, v, nr);
        }
    }
}

/* The flags x of m defines (or SLP_NONE), and the groups of flags it then
 * writes: those it defines, if _slp_flags may make it write only those. */
static uint32_t
_flags_def(const slp_mir_struct * m, const slp_mins_struct * x, unsigned * writes)
{
    const uint32_t * op = m->opnd + x->opnd;
    const slp_backend_struct * B = _slp_backend(m->arch);
    slong k;

    for (k = 0; k < x->nr_def; k++)
        if (m->vreg[op[k]].cls == SLP_RC_FLAGS)
        {
            *writes = (B->narrow != NULL && B->narrow(m, x->op) != 0)
                ? _slp_flags_read(m, op[k]) : _slp_flags_written(m, x->op);
            return op[k];
        }
    *writes = 0;
    return SLP_NONE;
}

/* The flags in each group (cur[g] for the group 2^g) when the nr flags f
 * are live. */
static void
_start(const slp_mir_struct * m, uint32_t * cur, const uint32_t * f, slong nr)
{
    slong g, k;

    for (g = 0; g < 3; g++)
        cur[g] = SLP_NONE;
    for (k = 0; k < nr; k++)
        for (g = 0; g < 3; g++)
            if (_slp_flags_read(m, f[k]) & (1u << g))
                cur[g] = f[k];
}

/* Whether x writes flags in cur still needed after it (by left[v] uses,
 * of which x has some). */
static int
_clobbers(const slp_mir_struct * m, const slp_mins_struct * x, const uint32_t * cur, const slong * left)
{
    const uint32_t * op = m->opnd + x->opnd;
    unsigned w;
    slong g, k;

    if (_flags_def(m, x, &w) == SLP_NONE)
        return 0;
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

/* cur after x */
static void
_written(const slp_mir_struct * m, const slp_mins_struct * x, uint32_t * cur)
{
    unsigned w;
    uint32_t d = _flags_def(m, x, &w);
    slong g;

    for (g = 0; g < 3; g++)
        if (w & (1u << g))
            cur[g] = (_slp_flags_read(m, d) & (1u << g)) ? d : SLP_NONE;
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
 * or registers out are needed after the body.
 * Memory accesses of distinct arrays (of the registers base of the nr_arrs
 * arrays, or of the nr_pt pointers pt) do not overlap. */
void
_slp_isel_schedule(slp_mir_ptr m, slong top, const uint32_t * cin, slong nr_cin,
        const uint32_t * out, slong nr, const uint32_t * base, slong nr_arrs,
        const slp_ptr_struct * pt, slong nr_pt, slp_arena_ptr a)
{
    slong n = m->nr_ins - top, ne = 0, nm = 0, i, j, k, lo, done;
    slong * def, * head, * next, * from, * to, * first, * succ, * npred, * arr, * mem, * order, * left;
    slp_mins_struct * ins;
    uint32_t cur[3];
    slong pin[64];              /* register -> the last instruction with an
                                   operand pinned to it, or -1 */

    if (n < 3)
        return;
    _start(m, cur, cin, nr_cin);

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

        if (_clobbers(m, x, cur, left))
            break;
        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
            left[op[k]]--;
        _written(m, x, cur);
    }
    if (i == n)
        return;
    _start(m, cur, cin, nr_cin);
    for (k = 0; k < m->nr_vreg; k++)
        left[k] = 0;

    /* the last def of a register, and the uses since (a list through next) */
    def = _slp_arena_alloc(a, 2 * m->nr_vreg * sizeof(slong));
    head = def + m->nr_vreg;
    for (k = 0; k < m->nr_vreg; k++)
        def[k] = head[k] = -1;

    /* edges: at most a def and the uses before it, per operand, the last
     * instruction with an operand pinned to the same register, per such
     * operand, and the memory accesses before, per access */
    for (i = k = 0; i < n; i++)
        k += m->ins[top + i].nr_def + m->ins[top + i].nr_use;
    next = _slp_arena_alloc(a, 2 * (k + 1) * sizeof(slong));
    from = _slp_arena_alloc(a, (3 * k + n * n / 2 + 1) * sizeof(slong));
    to = _slp_arena_alloc(a, (3 * k + n * n / 2 + 1) * sizeof(slong));
    for (j = 0; j < 64; j++)
        pin[j] = -1;
    arr = _slp_arena_alloc(a, 5 * n * sizeof(slong) + sizeof(slong));
    mem = arr + n;
    npred = mem + n;
    order = npred + n;
    first = order + n;

    for (i = 0, k = 0; i < n; i++)
    {
        const slp_mins_struct * x = m->ins + top + i;
        const uint32_t * op = m->opnd + x->opnd;
        unsigned c = x->op;

        if (c < SLP_MIR_TARGET ? (c != SLP_MIR_COPY)
                : (_slp_mop_info(m, c)->flags & (SLP_MOP_BRANCH | SLP_MOP_VARIABLE)) != 0
                    || _MEM(m, c, SLP_MOP_PAIR | SLP_MOP_TIED))
            return;

        for (j = x->nr_def; j < x->nr_def + x->nr_use; j++)
        {
            uint32_t v = op[j];

            if (m->vreg[v].flags & SLP_VREG_ZERO)
                continue;
            if (def[v] >= 0)
            {
                from[ne] = def[v];
                to[ne++] = i;
            }
            next[k] = head[v];
            next[k + 1] = i;
            head[v] = k;
            k += 2;
            left[v]++;
        }
        for (j = 0; j < x->nr_def; j++)
        {
            uint32_t v = op[j];
            slong u;

            if (def[v] >= 0)
            {
                from[ne] = def[v];
                to[ne++] = i;
            }
            for (u = head[v]; u >= 0; u = next[u])
                if (next[u + 1] != i)
                {
                    from[ne] = next[u + 1];
                    to[ne++] = i;
                }
            head[v] = -1;
            def[v] = i;
        }

        /* (operands pinned to a register keep their order, so that their
           ranges do not meet) */
        for (j = 0; j < x->nr_def + x->nr_use; j++)
        {
            unsigned r = m->vreg[op[j]].reg;

            if (m->vreg[op[j]].cls != SLP_RC_GPR || r == SLP_NOREG)
                continue;
            FLINT_ASSERT(r < 64);
            if (pin[r] >= 0 && pin[r] != i)
            {
                from[ne] = pin[r];
                to[ne++] = i;
            }
            pin[r] = i;
        }

        arr[i] = -1;
        if (_MEM(m, c, 0))
        {
            int st = (_slp_mop_info(m, c)->flags & SLP_MOP_STORE) != 0;

            arr[i] = _slp_isel_array_of(base, nr_arrs, pt, nr_pt, op[1]);
            for (j = 0; j < nm; j++)
            {
                const slp_mins_struct * y = m->ins + top + mem[j];
                int yst = (_slp_mop_info(m, y->op)->flags & SLP_MOP_STORE) != 0;

                if ((st || yst) && _conflict(m, x, arr[i], y, arr[mem[j]]))
                {
                    from[ne] = mem[j];
                    to[ne++] = i;
                }
            }
            mem[nm++] = i;
        }
    }

    /* successors, by source */
    succ = _slp_arena_alloc(a, (ne + 1) * sizeof(slong));
    for (i = 0; i <= n; i++)
        first[i] = 0;
    for (i = 0; i < n; i++)
        npred[i] = 0;
    for (j = 0; j < ne; j++)
    {
        first[from[j] + 1]++;
        npred[to[j]]++;
    }
    for (i = 0; i < n; i++)
        first[i + 1] += first[i];
    for (j = 0; j < ne; j++)
        succ[first[from[j]]++] = to[j];
    for (i = n; i > 0; i--)
        first[i] = first[i - 1];
    first[0] = 0;

    for (k = 0; k < nr; k++)
        if (out[k] != SLP_NONE && m->vreg[out[k]].cls == SLP_RC_FLAGS)
            left[out[k]]++;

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
            if (!_clobbers(m, m->ins + top + i, cur, left))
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
            _written(m, x, cur);
        }
        order[done] = pick;
        npred[pick] = -1;
        for (j = first[pick]; j < first[pick + 1]; j++)
            npred[succ[j]]--;
    }

    ins = _slp_arena_alloc(a, n * sizeof(slp_mins_struct));
    for (i = 0; i < n; i++)
        ins[i] = m->ins[top + order[i]];
    memcpy(m->ins + top, ins, n * sizeof(slp_mins_struct));
}
