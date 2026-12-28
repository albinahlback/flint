/*
    Copyright (C) 2026 Albin Ahlbäck

    This file is part of FLINT.

    FLINT is free software: you can redistribute it and/or modify it under
    the terms of the GNU Lesser General Public License (LGPL) as published
    by the Free Software Foundation; either version 3 of the License, or
    (at your option) any later version.  See <https://www.gnu.org/licenses/>.
*/

#include "test_helpers.h"
#include "ulong_extras.h"
#include "slp.h"
#include "../jit.h"
#include "../x86.h"

/* Random arm64 code for register allocation: arguments (0 to 7 in pinned
 * registers, copied out), adds and xors of live values, loops (a label and a cbnz
 * back to it), and groups that need registers pinned in the middle of the
 * code, as x86-64 needs for mul and shifts:
 *
 *     copy t <- a;  add u <- t, b;  copy d <- u     (t, u pinned)
 *
 * with as many values live as asked for, so that values are spilled and
 * evicted.  The values live at the end are xored together and returned. */
static void
_assign_code(slp_mir_ptr m, flint_rand_t state, slong nr, slong live, uint8_t * pin)
{
    const uint8_t * order;
    slong nr_order = _slp_regs(&order, SLP_ARCH_ARM64, 0, SLP_RC_GPR);
    uint32_t pool[256], loop_label = 0, loop_cnt = 0;
    slong nr_pool = 0, k, nr_args = 1 + n_randint(state, 10);
    int in_loop = 0;

#define NEWV() _slp_mir_vreg(m, SLP_RC_GPR)
#define PICK() pool[n_randint(state, nr_pool)]

    /* arguments 0 to 7 pinned only at their defs, then copied */
    for (k = 0; k < nr_args; k++)
    {
        uint32_t v = NEWV(), w = NEWV();

        if (k < 8)
        {
            m->vreg[v].reg = (uint8_t) k;
            pin[v] = (uint8_t) k;
        }
        _slp_mir_add(m, SLP_MIR_ARG, 1, 0, &v)->imm = k;
        _slp_mir_add(m, SLP_MIR_COPY, 1, 1, ((uint32_t []) { w, v }));
        pool[nr_pool++] = w;
    }

    for (k = 0; k < nr; k++)
    {
        slong c = n_randint(state, 16);

        if (c == 0 && !in_loop)
        {
            /* a loop, counting down a value of its own */
            loop_cnt = NEWV();
            _slp_mir_add(m, A64M_ADD, 1, 2, ((uint32_t []) { loop_cnt, PICK(), PICK() }));
            loop_label = _slp_mir_label(m);
            _slp_mir_add(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = loop_label;
            in_loop = 1;
        }
        else if (c == 1 && in_loop)
        {
            uint32_t t = NEWV();

            _slp_mir_add(m, A64M_SUBI, 1, 1, ((uint32_t []) { t, loop_cnt }))->imm = 1;
            _slp_mir_add(m, SLP_MIR_COPY, 1, 1, ((uint32_t []) { loop_cnt, t }));
            _slp_mir_add(m, A64M_CBNZ, 0, 1, &loop_cnt)->aux = loop_label;
            in_loop = 0;
        }
        else if (c < 6)
        {
            /* a pinned group */
            uint32_t t = NEWV(), u = NEWV(), d = NEWV();
            uint8_t rt = order[n_randint(state, nr_order)];
            uint8_t ru = n_randint(state, 2) ? rt : order[n_randint(state, nr_order)];

            m->vreg[t].reg = rt;
            m->vreg[u].reg = ru;
            pin[t] = rt;
            pin[u] = ru;
            _slp_mir_add(m, SLP_MIR_COPY, 1, 1, ((uint32_t []) { t, PICK() }));
            _slp_mir_add(m, A64M_ADD, 1, 2, ((uint32_t []) { u, t, PICK() }));
            _slp_mir_add(m, SLP_MIR_COPY, 1, 1, ((uint32_t []) { d, u }));
            pool[nr_pool < live ? nr_pool++ : n_randint(state, nr_pool)] = d;
        }
        else
        {
            uint32_t d = NEWV();

            _slp_mir_add(m, n_randint(state, 2) ? A64M_ADD : A64M_EOR, 1, 2,
                    ((uint32_t []) { d, PICK(), PICK() }));
            /* growing the pool keeps more values live */
            pool[nr_pool < live ? nr_pool++ : n_randint(state, nr_pool)] = d;
        }
    }

    if (in_loop)
        _slp_mir_add(m, A64M_CBNZ, 0, 1, &loop_cnt)->aux = loop_label;

    /* everything in the pool, xored, is returned */
    for (k = 1; k < nr_pool; k++)
    {
        uint32_t d = NEWV();

        _slp_mir_add(m, A64M_EOR, 1, 2, ((uint32_t []) { d, pool[k - 1], pool[k] }));
        pool[k] = d;
    }
    _slp_mir_add(m, SLP_MIR_RET, 0, 1, pool + nr_pool - 1);

#undef NEWV
#undef PICK
}

/* The same for x86-64, with what isel makes there: ops whose def is tied to a use,
 * that a copy dying there gives, and rcx, rdx and rax pinned for rotations, products
 * and divisions, one group closely after another.  (The ops need not make sense, as
 * the code is not run.) */
static void
_assign_code_x86(slp_mir_ptr m, flint_rand_t state, slong nr, slong live, uint8_t * pin)
{
    static const uint8_t args[6] = { X86_RDI, X86_RSI, X86_RDX, X86_RCX, X86_R8, X86_R9 };
    uint32_t pool[256], label = 0, cnt = 0, t, u, c, d, e;
    slong nr_pool = 0, k, nr_args = 1 + n_randint(state, 10);
    int in_loop = 0;

#define NEWV() _slp_mir_vreg(m, SLP_RC_GPR)
#define PICK() pool[n_randint(state, nr_pool)]
#define PUT(v) pool[nr_pool < live ? nr_pool++ : n_randint(state, nr_pool)] = (v)
#define OP(op, nd, nu, ...) _slp_mir_add(m, op, nd, nu, ((uint32_t []) { __VA_ARGS__ }))
#define PINNED(v, r) do { v = NEWV(); m->vreg[v].reg = pin[v] = (r); } while (0)

    for (k = 0; k < nr_args; k++)
    {
        t = NEWV();
        d = NEWV();
        if (k < 6)
            m->vreg[t].reg = pin[t] = args[k];
        OP(SLP_MIR_ARG, 1, 0, t)->imm = (k < 6) ? k : 58 + k;
        OP(SLP_MIR_COPY, 1, 1, d, t);
        pool[nr_pool++] = d;
    }

    for (k = 0; k < nr; k++)
    {
        slong which = n_randint(state, 16);

        if (which == 0 && !in_loop)
        {
            cnt = NEWV();
            OP(SLP_MIR_COPY, 1, 1, cnt, PICK());
            label = _slp_mir_label(m);
            _slp_mir_add(m, SLP_MIR_LABEL, 0, 0, NULL)->aux = label;
            in_loop = 1;
        }
        else if (which == 1 && in_loop)
        {
            OP(X86M_SUBI, 1, 1, cnt, cnt)->imm = 1;
            PINNED(c, X86_RCX);
            OP(SLP_MIR_COPY, 1, 1, c, cnt);
            OP(X86M_JRCXNZ, 0, 1, c)->aux = label;
            in_loop = 0;
        }
        else if (which < 6)
        {
            /* a rotation, t copied before or after the count */
            int first = (int) n_randint(state, 2);

            t = NEWV();
            u = NEWV();
            if (first)
                OP(SLP_MIR_COPY, 1, 1, t, PICK());
            PINNED(c, X86_RCX);
            OP(SLP_MIR_COPY, 1, 1, c, PICK());
            if (!first)
                OP(SLP_MIR_COPY, 1, 1, t, PICK());
            OP(X86M_ROL, 1, 2, u, t, c);
            PUT(u);
        }
        else if (which < 8)
        {
            t = NEWV();
            u = NEWV();
            PINNED(c, X86_RDX);
            OP(SLP_MIR_COPY, 1, 1, c, PICK());
            OP(X86M_MULX, 2, 2, t, u, c, PICK());
            PUT(t);
            PUT(u);
        }
        else if (which < 10)
        {
            int div = (int) n_randint(state, 2);

            PINNED(t, X86_RAX);
            OP(SLP_MIR_COPY, 1, 1, t, PICK());
            if (div)
            {
                PINNED(u, X86_RDX);
                OP(SLP_MIR_COPY, 1, 1, u, PICK());
            }
            PINNED(d, X86_RAX);
            PINNED(e, X86_RDX);
            if (div)
                OP(X86M_DIV, 2, 3, d, e, t, u, PICK());
            else
                OP(X86M_MUL, 2, 2, d, e, t, PICK());
            t = NEWV();
            u = NEWV();
            OP(SLP_MIR_COPY, 1, 1, t, d);
            OP(SLP_MIR_COPY, 1, 1, u, e);
            PUT(t);
            PUT(u);
        }
        else
        {
            t = NEWV();
            u = NEWV();
            OP(SLP_MIR_COPY, 1, 1, t, PICK());
            OP(n_randint(state, 2) ? X86M_ADD : X86M_SHLDI, 1, 2, u, t, PICK());
            PUT(u);
        }
    }

    if (in_loop)
    {
        PINNED(c, X86_RCX);
        OP(SLP_MIR_COPY, 1, 1, c, cnt);
        OP(X86M_JRCXNZ, 0, 1, c)->aux = label;
    }
    for (k = 1; k < nr_pool; k++)
    {
        t = NEWV();
        u = NEWV();
        OP(SLP_MIR_COPY, 1, 1, t, pool[k - 1]);
        OP(X86M_XOR, 1, 2, u, t, pool[k]);
        pool[k] = u;
    }
    OP(SLP_MIR_RET, 0, 1, pool[nr_pool - 1]);

#undef NEWV
#undef PICK
#undef PUT
#undef OP
#undef PINNED
}

/* Whether the registers of m are valid for its live ranges: each value
 * with a range has a register, a register holds one value at a time (freed
 * at a last use before the defs there), uses find their values in their
 * registers, a def tied to a use has its register, and pinned registers (pin[v] != SLP_NOREG, for the values
 * there were before allocation, nr_old) are kept.  Prints why not. */
static int
_assign_valid(const slp_mir_struct * m, const uint8_t * pin, slong nr_old, slp_arena_ptr a)
{
    slp_live_struct L;
    slong ix, k, v, occ[64];

    _slp_live(&L, m, a);

    for (v = 0; v < nr_old; v++)
        if (pin[v] != SLP_NOREG && m->vreg[v].spill == SLP_NONE && m->vreg[v].reg != pin[v])
        {
            flint_printf("v%wd pinned to %d is in %d\n", v, (int) pin[v], (int) m->vreg[v].reg);
            return 0;
        }

    for (v = 0; v < m->nr_vreg; v++)
        if (L.start[v] >= 0 && m->vreg[v].cls == SLP_RC_GPR && m->vreg[v].reg >= 64)
        {
            flint_printf("v%wd has no register\n", v);
            return 0;
        }

    for (k = 0; k < 64; k++)
        occ[k] = -1;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        const uint32_t * o = m->opnd + x->opnd;
        int pass;

        for (k = x->nr_def; k < x->nr_def + x->nr_use; k++)
        {
            v = o[k];
            if (L.start[v] >= 0 && occ[m->vreg[v].reg] != v)
            {
                flint_printf("ins %wd: v%wd not in r%d\n", ix, v, (int) m->vreg[v].reg);
                return 0;
            }
        }

        if (x->op >= SLP_MIR_TARGET && (_slp_mop_info(m, x->op)->flags & SLP_MOP_TIED)
                && m->vreg[o[0]].reg != m->vreg[o[x->nr_def]].reg)
        {
            flint_printf("ins %wd: v%u not in the register of v%u\n", ix, o[0], o[x->nr_def]);
            return 0;
        }

        /* frees: those not defined here, then (pass 1) those defined here */
        for (pass = 0; pass < 3; pass++)
        {
            if (pass == 1)
            {
                for (k = 0; k < x->nr_def; k++)
                {
                    v = o[k];
                    if (L.start[v] != ix)
                        continue;
                    if (occ[m->vreg[v].reg] != -1 && occ[m->vreg[v].reg] != v)
                    {
                        flint_printf("ins %wd: v%wd takes r%d of v%wd\n", ix, v,
                                (int) m->vreg[v].reg, occ[m->vreg[v].reg]);
                        return 0;
                    }
                    occ[m->vreg[v].reg] = v;
                }
                continue;
            }

            for (v = 0; v < m->nr_vreg; v++)
            {
                int def = 0;

                if (L.start[v] < 0 || L.end[v] != ix || m->vreg[v].cls != SLP_RC_GPR)
                    continue;
                for (k = 0; k < x->nr_def; k++)
                    def |= (o[k] == (uint32_t) v);
                if (def == (pass == 2))
                    occ[m->vreg[v].reg] = -1;
            }
        }
    }

    return 1;
}

/* The loads of m from a slot k, those by copies too, such that the last store to a slot
 * k mod 128, among the 500 instructions before, was to another one. */
static slong
_assign_wrong_class(const slp_mir_struct * m)
{
    slong last[128], at[128], ix, j, nr = 0;

    for (ix = 0; ix < 128; ix++)
        last[ix] = at[ix] = -1;
    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        int copy = (x->op == SLP_MIR_COPY);

        /* what is used, then what is defined */
        for (j = copy ? x->nr_def + x->nr_use - 1 : 0; j >= 0; j--)
        {
            slong k = x->imm;
            int store = (x->op == SLP_MIR_SPILL);

            if (copy)
            {
                const slp_vreg_struct * v = m->vreg + m->opnd[x->opnd + j];

                if (v->reg != SLP_NOREG)
                    continue;
                k = v->spill;
                store = (j < x->nr_def);
            }
            else if (!store && x->op != SLP_MIR_RELOAD)
                continue;

            if (store)
            {
                last[k & 127] = k;
                at[k & 127] = ix;
            }
            else
                nr += (at[k & 127] >= 0 && last[k & 127] != k && ix - at[k & 127] <= 500);
        }
    }
    return nr;
}

/* What m returns, of movi, copies, products, sums, and stores and loads of slots, all in
 * registers and slots. */
static uint64_t
_assign_run(const slp_mir_struct * m)
{
    uint64_t reg[256], buf[2 * 256];
    uint64_t * slot = flint_calloc(FLINT_MAX(m->nr_slot, 1), sizeof(uint64_t));
    slong ix, j;

    for (ix = 0; ix < m->nr_ins; ix++)
    {
        slp_mins_srcptr x = m->ins + ix;
        slong nr = x->nr_def + x->nr_use;

        for (j = 0; j < nr; j++)
        {
            const slp_vreg_struct * v = m->vreg + m->opnd[x->opnd + j];

            if (v->reg == SLP_NOREG && x->op != SLP_MIR_COPY)
            {
                flint_printf("ins %wd: an operand in a slot\n", ix);
                flint_abort();
            }
            if (j >= x->nr_def)
                buf[j] = (v->reg == SLP_NOREG) ? slot[v->spill] : reg[v->reg];
        }
        if (x->op == X86M_MOVI)
            buf[0] = x->imm;
        else if (x->op == X86M_IMUL)
            buf[0] = buf[1] * buf[2];
        else if (x->op == X86M_ADD)
            buf[0] = buf[1] + buf[2];
        else if (x->op == SLP_MIR_RELOAD)
            buf[0] = slot[x->imm];
        else if (x->op == SLP_MIR_SPILL)
            slot[x->imm] = buf[0];
        else if (x->op == SLP_MIR_RET)
        {
            flint_free(slot);
            return buf[0];
        }
        else if (x->op == SLP_MIR_COPY)
            memmove(buf, buf + x->nr_def, x->nr_def * sizeof(uint64_t));
        else
        {
            flint_printf("ins %wd: op %d\n", ix, (int) x->op);
            flint_abort();
        }
        for (j = 0; j < x->nr_def; j++)
        {
            const slp_vreg_struct * v = m->vreg + m->opnd[x->opnd + j];

            if (v->reg == SLP_NOREG)
                slot[v->spill] = buf[j];
            else
                reg[v->reg] = buf[j];
        }
    }
    flint_printf("no ret\n");
    flint_abort();
    return 0;
}

TEST_FUNCTION_START(slp_assign, state)
{
    slong iter, nr_evicting = 0;

    for (iter = 0; iter < 4000 * flint_test_multiplier(); iter++)
    {
        slp_mir_struct m;
        slp_arena_struct a;
        uint8_t pin[4096];
        slong nr = n_randint(state, 300), live = 1 + n_randint(state, 40), nr_old, k;
        int status, x86 = iter % 2;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, x86 ? SLP_ARCH_X86_64 : SLP_ARCH_ARM64);
        if (x86 && n_randint(state, 2))
            m.model = SLP_MODEL_ZEN4;

        for (k = 0; k < 4096; k++)
            pin[k] = SLP_NOREG;
        if (x86)
            _assign_code_x86(&m, state, n_randint(state, 200), 1 + n_randint(state, 20), pin);
        else
            _assign_code(&m, state, nr, live, pin);
        nr_old = m.nr_vreg;

        /* as _slp_regalloc, counting evictions */
        {
            slp_live_struct L;
            int round;

            _slp_live(&L, &m, &a);
            status = _slp_spill(&m, &L, &a);
            for (round = 0; status == SLP_SUCCESS; round++)
            {
                status = _slp_assign(&m, &L, &a);
                if (status != SLP_ASSIGN_EVICT)
                    break;
                nr_evicting += (round == 0);
                status = _slp_spill_evicted(&m, &L, &a);
            }
        }

        if (status == SLP_SUCCESS)
        {
            _slp_arena_reset(&a);
            if (!_assign_valid(&m, pin, nr_old, &a))
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("invalid allocation\n");
            }
        }
        else
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("status %d\n", status);
        }

        for (k = 0; k < m.nr_vreg; k++)
            if (m.vreg[k].flags & SLP_VREG_EVICT)
                TEST_FUNCTION_FAIL("v%wd still marked\n", k);

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    /* (that the second round is tried at all) */
    if (nr_evicting < 10 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd evicting\n", nr_evicting);

    /* slots by class (SLP_TUNE_SLOTS_1K): 160 values live at once, replaced one after the
       other, in some order, by the product with one of the last 16 made, with 8 other
       instructions between, so that few are read soon; or with none
       (pad = 0), where no slots will do, which should not take ever more of them */
    for (iter = 0; iter < 10 * flint_test_multiplier(); iter++)
    {
        slong wrong[2], pad = (iter % 2) ? 0 : 8, k;
        uint64_t res[2];
        ulong seed = n_randlimb(state);
        int z;

        for (z = 0; z < 2; z++)
        {
            slp_mir_struct m;
            slp_arena_struct a;
            uint32_t y[160], last[16], t, c;
            slong order[160], j;
            ulong r = seed;

            _slp_mir_init(&m);
            _slp_arena_init(&a);
            _slp_mir_reset(&m, SLP_ARCH_X86_64);
            m.model = z ? SLP_MODEL_ZEN4 : SLP_MODEL_GENERIC;
            for (k = 0; k < 160; k++)
            {
                y[k] = _slp_mir_vreg(&m, SLP_RC_GPR);
                _slp_mir_add(&m, X86M_MOVI, 1, 0, y + k)->imm = 2 * k + 3;
            }
            for (k = 0; k < 160; k++)
            {
                r = r * UWORD(6364136223846793005) + 1442695040888963407;
                j = (r >> 33) % (k + 1);
                order[k] = order[j];
                order[j] = k;
            }
            for (k = 0; k < 16; k++)
                last[k] = y[order[159 - k]];
            c = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, X86M_MOVI, 1, 0, &c)->imm = 1;
            for (k = 0; k < 1600; k++)
            {
                uint32_t * u = y + order[k % 160];

                r = r * UWORD(6364136223846793005) + 1442695040888963407;
                t = _slp_mir_vreg(&m, SLP_RC_GPR);
                _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { t, *u });
                _slp_mir_add(&m, X86M_IMUL, 1, 2, (const uint32_t []) { t, t, last[(r >> 33) % 16] });
                for (j = 0; j < pad; j++)
                    _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { c, c, c });
                *u = last[k % 16] = t;
            }
            /* (the sum of all, long after the last of them is stored) */
            for (k = 0; k < 700; k++)
                _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { c, c, c });
            _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { y[0], y[0], c });
            for (k = 1; k < 160; k++)
                _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { y[0], y[0], y[k] });
            _slp_mir_add(&m, SLP_MIR_RET, 0, 1, y);
            if (_slp_regalloc(&m, &a) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("slots by class: not allocated\n");
            wrong[z] = _assign_wrong_class(&m);
            res[z] = _assign_run(&m);
            if (m.nr_slot > 160 + 2 * 128)
                TEST_FUNCTION_FAIL("slots by class: %wd slots\n", m.nr_slot);
            _slp_arena_clear(&a);
            _slp_mir_clear(&m);
        }
        if (res[0] != res[1])
            TEST_FUNCTION_FAIL("slots by class: another result\n");
        if (pad != 0 && (wrong[0] < 50 || wrong[1] > wrong[0] / 5))
            TEST_FUNCTION_FAIL("slots by class: %wd loads after a store of their class, %wd without\n", wrong[1], wrong[0]);
    }

    /* constants made again, not spilled: on x86-64, c[i] = movi i + 1 for
       20 of them, all live at once, then s = c[0] + ... + c[19], ret s:
       those spilled get no slot, each use making its constant again */
    {
        slp_mir_struct m;
        slp_arena_struct a;
        uint32_t c[20], s;
        slong k, ix, nr_movi = 0, nr_slot_ops = 0;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        for (k = 0; k < 20; k++)
        {
            c[k] = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, X86M_MOVI, 1, 0, c + k)->imm = k + 1;
        }
        s = _slp_mir_vreg(&m, SLP_RC_GPR);
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { s, c[0] });
        for (k = 1; k < 20; k++)
            _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { s, s, c[k] });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, &s);

        if (_slp_regalloc(&m, &a) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("constants: not allocated\n");
        for (ix = 0; ix < m.nr_ins; ix++)
        {
            nr_movi += (m.ins[ix].op == X86M_MOVI);
            nr_slot_ops += (m.ins[ix].op == SLP_MIR_SPILL || m.ins[ix].op == SLP_MIR_RELOAD);
        }
        if (m.nr_slot != 0 || nr_slot_ops != 0 || nr_movi < 20)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("constants: %wd slots, %wd movi\n", m.nr_slot, nr_movi);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    /* a chain kept off a register pinned ahead of it: d = arg (in rdx);
       h = copy d (d dying there); t = copy h; u = add t, 1 (tied); e = arg
       (in rdx again, as e = movi 5); ret u + e: h, free of pins over its own range, wants
       rdx, but the chain it starts would then be evicted at e */
    {
        slp_mir_struct m;
        slp_arena_struct a;
        uint32_t d, h, t, u, e, w;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        h = _slp_mir_vreg(&m, SLP_RC_GPR);
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        u = _slp_mir_vreg(&m, SLP_RC_GPR);
        e = _slp_mir_vreg(&m, SLP_RC_GPR);
        w = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[d].reg = X86_RDX;
        m.vreg[e].reg = X86_RDX;
        _slp_mir_add(&m, SLP_MIR_ARG, 1, 0, &d)->imm = 2;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { h, d });
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { t, h });
        _slp_mir_add(&m, X86M_ADDI, 1, 1, (const uint32_t []) { u, t })->imm = 1;
        _slp_mir_add(&m, X86M_MOVI, 1, 0, &e)->imm = 5;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { w, u });
        _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { w, w, e });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, &w);

        if (_slp_regalloc(&m, &a) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("chain: not allocated\n");
        if (m.nr_slot != 0 || m.vreg[h].reg == X86_RDX)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("chain: %wd slots\n", m.nr_slot);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    /* a temporary tied to a value that gets no register: with N registers,
       z and N - 2 others live, t = copy of one finds only rcx free, which c
       (= z, dying there) is pinned to before t dies in u = rol t, c, with u
       a temporary to be stored.  So t is spilled, and u waits for that.  Then the same
       with t the temporary, reloaded, and not u: one of the others is spilled for it */
    for (iter = 0; iter < 2; iter++)
    {
        slp_mir_struct m;
        slp_arena_struct a;
        const uint8_t * order;
        uint32_t o[32], z, t, c, u, s;
        slong k, n;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_X86_64);
        n = _slp_regs(&order, SLP_ARCH_X86_64, 0, SLP_RC_GPR) - 2;
        z = _slp_mir_vreg(&m, SLP_RC_GPR);
        _slp_mir_add(&m, X86M_MOVI, 1, 0, &z)->imm = 3;
        for (k = 0; k < n; k++)
        {
            o[k] = _slp_mir_vreg(&m, SLP_RC_GPR);
            _slp_mir_add(&m, X86M_MOVI, 1, 0, o + k)->imm = k + 5;
        }
        t = _slp_mir_vreg(&m, SLP_RC_GPR);
        c = _slp_mir_vreg(&m, SLP_RC_GPR);
        u = _slp_mir_vreg(&m, SLP_RC_GPR);
        s = _slp_mir_vreg(&m, SLP_RC_GPR);
        m.vreg[c].reg = X86_RCX;
        m.vreg[iter ? t : u].flags |= SLP_VREG_TEMP;
        m.nr_slot = 1;
        if (iter)
            _slp_mir_add(&m, SLP_MIR_RELOAD, 1, 0, &t)->imm = 0;
        else
            _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { t, o[0] });
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { c, z });
        _slp_mir_add(&m, X86M_ROL, 1, 2, (const uint32_t []) { u, t, c });
        _slp_mir_add(&m, SLP_MIR_SPILL, 0, 1, &u)->imm = 0;
        _slp_mir_add(&m, SLP_MIR_COPY, 1, 1, (const uint32_t []) { s, o[0] });
        for (k = 1; k < n; k++)
            _slp_mir_add(&m, X86M_ADD, 1, 2, (const uint32_t []) { s, s, o[k] });
        _slp_mir_add(&m, SLP_MIR_RET, 0, 1, &s);

        if (_slp_regalloc(&m, &a) != SLP_SUCCESS)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("tied temporary %wd: not allocated\n", iter);
        }
        if (m.nr_slot != 2)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("tied temporary %wd: %wd slots\n", iter, m.nr_slot);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    TEST_FUNCTION_END(state);
}
