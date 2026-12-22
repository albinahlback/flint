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

/* Whether the registers of m are valid for its live ranges: each value
 * with a range has a register, a register holds one value at a time (freed
 * at a last use before the defs there), uses find their values in their
 * registers, and pinned registers (pin[v] != SLP_NOREG, for the values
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

TEST_FUNCTION_START(slp_assign, state)
{
    slong iter, nr_evicting = 0, nr_unsupported = 0;

    for (iter = 0; iter < 2000 * flint_test_multiplier(); iter++)
    {
        slp_mir_struct m;
        slp_arena_struct a;
        uint8_t pin[4096];
        slong nr = n_randint(state, 300), live = 1 + n_randint(state, 40), nr_old, k;
        int status;

        _slp_mir_init(&m);
        _slp_arena_init(&a);
        _slp_mir_reset(&m, SLP_ARCH_ARM64);

        for (k = 0; k < 4096; k++)
            pin[k] = SLP_NOREG;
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
                status = (round == 3) ? SLP_ERR_UNSUPPORTED : _slp_spill_evicted(&m, &L, &a);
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
        else if (status != SLP_ERR_UNSUPPORTED)
            TEST_FUNCTION_FAIL("status %d\n", status);
        else
            nr_unsupported++;

        for (k = 0; k < m.nr_vreg; k++)
            if (m.vreg[k].flags & SLP_VREG_EVICT)
                TEST_FUNCTION_FAIL("v%wd still marked\n", k);

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    /* (it may give up, after a few rounds, but should hardly ever) */
    if (nr_unsupported > 20 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("%wd unsupported\n", nr_unsupported);

    /* (that the second round is tried at all) */
    if (nr_evicting < 10 * flint_test_multiplier())
        TEST_FUNCTION_FAIL("only %wd evicting\n", nr_evicting);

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
       a temporary to be stored.  So t is spilled, and u waits for that */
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
        m.vreg[u].flags |= SLP_VREG_TEMP;
        m.nr_slot = 1;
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
            TEST_FUNCTION_FAIL("tied temporary: not allocated\n");
        }
        if (m.nr_slot != 2)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("tied temporary: %wd slots\n", m.nr_slot);
        }

        _slp_arena_clear(&a);
        _slp_mir_clear(&m);
    }

    TEST_FUNCTION_END(state);
}
