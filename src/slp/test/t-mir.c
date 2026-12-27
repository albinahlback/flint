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
#include "gr.h"
#include "slp.h"
#include "../jit.h"

/* A virtual register already in register r. */
static uint32_t
_mir_gpr(slp_mir_ptr m, unsigned r)
{
    uint32_t v = _slp_mir_vreg(m, SLP_RC_GPR);

    m->vreg[v].reg = r;
    return v;
}

static uint32_t
_mir_flags(slp_mir_ptr m)
{
    uint32_t v = _slp_mir_vreg(m, SLP_RC_FLAGS);

    m->vreg[v].reg = 0;
    return v;
}

/* Appends op with operands o (defs, then uses). */
static slp_mins_ptr
_mir_op(slp_mir_ptr m, unsigned op, slong nr_def, slong nr_use, const uint32_t * o)
{
    return _slp_mir_add(m, op, nr_def, nr_use, o);
}

#define OPS(...) ((const uint32_t []) { __VA_ARGS__ })

#if defined(__aarch64__) || defined(_M_ARM64)

/* Emits m as the native entry, then the boxed entry for p, into f. */
static int
_mir_code(slp_code_t f, const slp_mir_struct * m, const slp_t p)
{
    slp_buf_struct b = { NULL, 0, 0 };
    slp_arena_struct a;
    size_t boxed;
    int status;

    _slp_arena_init(&a);
    _slp_arm64_emit(&b, m, &a);
    boxed = _slp_arm64_boxed(&b, p, 0);
    status = _slp_code_set(f, b.data, b.len, boxed);
    _slp_arena_clear(&a);
    flint_free(b.data);
    return status;
}

typedef void (* _mir_boxed_fn)(uint64_t *, void * const *);

#endif

TEST_FUNCTION_START(slp_mir, state)
{
    slp_mir_struct m;
    slp_arena_struct a;

    _slp_mir_init(&m);
    _slp_arena_init(&a);

    /* emission at an offset, with branches both ways, a callee-saved
       register and a copy, as words of the encoder, on any host */
    {
        slp_buf_struct b = { NULL, 0, 0 };
        uint32_t x0, x1, f, s, y, l0, l1;
        uint32_t want[12];
        slong k, n = 0;
        slp_mins_ptr x;

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        x0 = _mir_gpr(&m, 0);
        x1 = _mir_gpr(&m, 1);
        l0 = _slp_mir_label(&m);
        l1 = _slp_mir_label(&m);

        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(x0))->imm = 0;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(x1))->imm = 1;
        _mir_op(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
        f = _mir_flags(&m);
        _mir_op(&m, A64M_CMP, 1, 2, OPS(f, x0, x1));
        x = _mir_op(&m, A64M_BCOND, 0, 1, OPS(f));
        x->cc = A64_EQ;
        x->aux = l1;
        s = _mir_gpr(&m, 19);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(s, x0, x1))->imm = A64_LSL << 8 | 2;
        y = _mir_gpr(&m, 0);
        _mir_op(&m, SLP_MIR_COPY, 1, 1, OPS(y, s));
        _mir_op(&m, A64M_B, 0, 0, NULL)->aux = l0;
        _mir_op(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l1;
        _mir_op(&m, SLP_MIR_RET, 0, 1, OPS(x0));

        want[n++] = a64_addsub_imm(A64_SUBI, A64_SP, A64_SP, 16, 0);
        want[n++] = a64_ldst(A64_STR, 19, A64_SP, 0);
        want[n++] = a64_cmp(0, 1);                          /* L0 */
        want[n++] = a64_bcond(A64_EQ, 16);                  /* to L1 */
        want[n++] = a64_rrrs(A64_ADD, 19, 0, 1, A64_LSL, 2);
        want[n++] = a64_mov(0, 19);
        want[n++] = a64_b(A64_B, -16);                      /* to L0 */
        want[n++] = a64_ldst(A64_LDR, 19, A64_SP, 0);       /* L1 */
        want[n++] = a64_addsub_imm(A64_ADDI, A64_SP, A64_SP, 16, 0);
        want[n++] = a64_ret();

        _slp_buf_fit(&b, 8);
        _slp_put32(&b, A64_NOP);
        _slp_put32(&b, A64_NOP);
        _slp_arm64_emit(&b, &m, &a);

        if (b.len != 8 + 4 * (size_t) n)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("emitted %wu bytes, expected %wd\n", (ulong) b.len, 8 + 4 * n);
        }
        for (k = 0; k < n; k++)
            if (_slp_get32(&b, 8 + 4 * k) != want[k])
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("word %wd: %08x, expected %08x\n", k,
                        (unsigned) _slp_get32(&b, 8 + 4 * k), (unsigned) want[k]);
            }

        flint_free(b.data);
    }

#if defined(__aarch64__) || defined(_M_ARM64)
    /* native code through the boxed entry, against slp_run: loads and
       stores, a carry argument and carry chain, two returned words */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_val av, cv, x0v, x1v, s, co;
        slp_arr xa, ra;
        uint32_t va, vc, vx, vr, l0, l1, f1, f2, s6, c7, t8;
        slong iter;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        slp_fit_length(p, 16, 16, 0);

        av = slp_scalar(p, SLP_Z64);
        cv = slp_scalar(p, SLP_CARRY);
        xa = slp_input(p, SLP_MAIN);
        ra = slp_output(p, SLP_MAIN);
        slp_arr_len(p, xa, slp_const_z64(p, 2));
        slp_arr_len(p, ra, slp_const_z64(p, 1));
        x0v = slp_load(p, xa, slp_const_z64(p, 0), 0);
        x1v = slp_load(p, xa, slp_const_z64(p, 1), 0);
        slp_adc(p, &s, &co, x0v, x1v, cv);
        slp_store(p, ra, slp_const_z64(p, 0), 0, s);
        slp_return2(p, slp_add(p, av, av), co);

        {
            slong where;

            if (slp_verify(&where, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("invalid program\n");
        }

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        va = _mir_gpr(&m, 0);
        vc = _mir_gpr(&m, 1);
        vx = _mir_gpr(&m, 2);
        vr = _mir_gpr(&m, 3);
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(va))->imm = 0;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(vc))->imm = 1;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(vx))->imm = 2;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(vr))->imm = 3;
        l0 = _mir_gpr(&m, 4);
        l1 = _mir_gpr(&m, 5);
        _mir_op(&m, A64M_LDR, 1, 1, OPS(l0, vx))->imm = 0;
        _mir_op(&m, A64M_LDR, 1, 1, OPS(l1, vx))->imm = 8;
        f1 = _mir_flags(&m);
        _mir_op(&m, A64M_CMPI, 1, 1, OPS(f1, vc))->imm = 1;  /* C = (c >= 1) */
        f2 = _mir_flags(&m);
        s6 = _mir_gpr(&m, 6);
        _mir_op(&m, A64M_ADCS, 2, 3, OPS(s6, f2, l0, l1, f1));
        _mir_op(&m, A64M_STR, 0, 2, OPS(s6, vr))->imm = 0;
        c7 = _mir_gpr(&m, 1);
        _mir_op(&m, A64M_CSET, 1, 1, OPS(c7, f2))->cc = A64_HS;
        t8 = _mir_gpr(&m, 0);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(t8, va, va));
        _mir_op(&m, SLP_MIR_RET, 0, 2, OPS(t8, c7));

        if (_mir_code(f, &m, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("cannot set code\n");

        for (iter = 0; iter < 1000; iter++)
        {
            int64_t aa = (int64_t) n_randint(state, UWORD(1) << 62) - (WORD(1) << 61);
            /* an int, any nonzero one meaning 1 (debug mode wants 0 or 1) */
            int cc = (int) n_randint(state, 4) - 1;
            ulong x[2], r1[1] = { 0 }, r2[1] = { 1 };
            uint64_t ret1[2] = { 5, 5 }, ret2[2] = { 7, 7 };
            void * args1[4] = { &aa, &cc, x, r1 };
            void * args2[4] = { &aa, &cc, x, r2 };

            x[0] = n_randtest(state);
            x[1] = n_randtest(state);

            if (slp_run(ret1, p, args1, (cc == 0 || cc == 1) ? SLP_RUN_DEBUG : 0) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("slp_run failed\n");
            ((_mir_boxed_fn) f->boxed)(ret2, args2);

            if (ret1[0] != ret2[0] || ret1[1] != ret2[1] || r1[0] != r2[0])
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("adc: (%wu, %wu, %wu), expected (%wu, %wu, %wu)\n",
                        (ulong) ret2[0], (ulong) ret2[1], r2[0],
                        (ulong) ret1[0], (ulong) ret1[1], r1[0]);
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* a carry argument is 0 or 1 in the native entry, whatever nonzero int
       the boxed entry gets */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        uint32_t v;
        int cc;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        slp_fit_length(p, 4, 4, 0);
        slp_return2(p, slp_scalar(p, SLP_CARRY), SLP_NONE);

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        v = _mir_gpr(&m, 0);
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(v))->imm = 0;
        _mir_op(&m, SLP_MIR_RET, 0, 1, OPS(v));

        if (_mir_code(f, &m, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("cannot set code\n");

        for (cc = -2; cc <= 2; cc++)
        {
            uint64_t ret1[2], ret2[2];
            void * args[1] = { &cc };

            if (slp_run(ret1, p, args, 0) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("slp_run failed\n");
            ((_mir_boxed_fn) f->boxed)(ret2, args);
            if (ret2[0] != ret1[0] || ret2[0] != (cc != 0))
                TEST_FUNCTION_FAIL("carry %d: %wu, expected %wu\n", cc, (ulong) ret2[0], (ulong) ret1[0]);
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* dead code: a chain of unused values and unused flags go; stores,
       branches, labels, returns and a value used before its def (around a
       loop) stay */
    {
        uint32_t x0, x1, t1, t2, s, f, c, d, f2;
        static const unsigned want[] = {
            SLP_MIR_ARG, SLP_MIR_ARG, A64M_ADD, A64M_STR, A64M_MOVZ, SLP_MIR_LABEL,
            A64M_ADD, SLP_MIR_COPY, A64M_CBNZ, SLP_MIR_RET
        };
        slong k;

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        x0 = _slp_mir_vreg(&m, SLP_RC_GPR);
        x1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        t1 = _slp_mir_vreg(&m, SLP_RC_GPR);
        t2 = _slp_mir_vreg(&m, SLP_RC_GPR);
        s = _slp_mir_vreg(&m, SLP_RC_GPR);
        c = _slp_mir_vreg(&m, SLP_RC_GPR);
        d = _slp_mir_vreg(&m, SLP_RC_GPR);
        f = _slp_mir_vreg(&m, SLP_RC_FLAGS);
        f2 = _slp_mir_vreg(&m, SLP_RC_FLAGS);

        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(x0))->imm = 0;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(x1))->imm = 1;
        _mir_op(&m, A64M_ADD, 1, 2, OPS(t1, x0, x1));
        _mir_op(&m, A64M_ADD, 1, 2, OPS(t2, t1, x0));
        _mir_op(&m, A64M_ADD, 1, 2, OPS(s, x0, x1));
        _mir_op(&m, A64M_STR, 0, 2, OPS(s, x0))->imm = 0;
        _mir_op(&m, A64M_CMP, 1, 2, OPS(f, x0, x1));
        _mir_op(&m, A64M_MOVZ, 1, 0, OPS(c))->imm = 0;
        _mir_op(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = _slp_mir_label(&m);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(d, c, x0));
        _mir_op(&m, A64M_CMP, 1, 2, OPS(f2, d, x1));
        _mir_op(&m, SLP_MIR_COPY, 1, 1, OPS(c, d));
        _mir_op(&m, A64M_CBNZ, 0, 1, OPS(x1))->aux = 0;
        _mir_op(&m, SLP_MIR_RET, 0, 0, NULL);

        _slp_arena_reset(&a);
        _slp_mir_dce(&m, &a);

        for (k = 0; k < m.nr_ins && k < (slong) (sizeof(want) / sizeof(want[0])); k++)
            if (m.ins[k].op != want[k])
                break;
        if (m.nr_ins != (slong) (sizeof(want) / sizeof(want[0])) || k != m.nr_ins)
        {
            _slp_mir_print(&m);
            TEST_FUNCTION_FAIL("dce: instruction %wd\n", k);
        }
    }

    /* parallel copies: random moves of x1, ..., x7 to distinct registers of
       x1, ..., x12 (cycles, chains and one value to several), each register
       then stored */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_arr out;
        slong k, iter;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        out = slp_output(p, SLP_Z64);
        for (k = 1; k < 8; k++)
            slp_scalar(p, SLP_Z64);
        slp_arr_len(p, out, slp_scalar(p, SLP_Z64));

        for (iter = 0; iter < 1000; iter++)
        {
            uint32_t arg[8], opnd[24];
            unsigned dst[12], src[12];
            int64_t x[8], y[12];
            void * args[9];
            int64_t len = 12;
            slong n, j;

            /* n distinct destinations, by a partial shuffle of 1..12 */
            n = 1 + n_randint(state, 12);
            for (k = 0; k < 12; k++)
                dst[k] = k + 1;
            for (k = 0; k < n; k++)
            {
                unsigned t;

                j = k + n_randint(state, 12 - k);
                t = dst[k]; dst[k] = dst[j]; dst[j] = t;
                /* mostly from where some other move goes, for cycles */
                src[k] = (n_randint(state, 2) && dst[k] <= 7) ? dst[k] : 1 + n_randint(state, 7);
            }
            if (n_randint(state, 2))
            {
                /* a permutation of some of x1, ..., x7 */
                n = 1 + n_randint(state, 7);
                for (k = 0; k < 7; k++)
                    dst[k] = src[k] = k + 1;
                for (k = 0; k < 7; k++)
                {
                    unsigned t;

                    j = k + n_randint(state, 7 - k);
                    t = src[k]; src[k] = src[j]; src[j] = t;
                }
            }

            _slp_mir_reset(&m, SLP_ARCH_ARM64);
            for (k = 0; k < 8; k++)
            {
                arg[k] = _mir_gpr(&m, k);
                _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(arg[k]))->imm = k;
            }
            for (k = 0; k < n; k++)
            {
                opnd[k] = _mir_gpr(&m, dst[k]);
                opnd[n + k] = arg[src[k]];
            }
            _mir_op(&m, SLP_MIR_COPY, n, n, opnd);
            for (k = 0; k < n; k++)
                _mir_op(&m, A64M_STR, 0, 2, OPS(opnd[k], arg[0]))->imm = 8 * k;
            _mir_op(&m, SLP_MIR_RET, 0, 0, NULL);

#if defined(__aarch64__) || defined(_M_ARM64)
            if (_mir_code(f, &m, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("cannot set code\n");

            args[0] = y;
            for (k = 1; k < 8; k++)
            {
                x[k] = (int64_t) n_randtest(state);
                args[k] = x + k;
            }
            args[8] = &len;
            ((_mir_boxed_fn) f->boxed)(NULL, args);

            for (k = 0; k < n; k++)
                if (y[k] != x[src[k]])
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("copy %wd: x%u = %wd, expected x%u = %wd\n", k,
                            dst[k], (slong) y[k], src[k], (slong) x[src[k]]);
                }
#else
            {
                slp_buf_struct b = { NULL, 0, 0 };

                _slp_arena_reset(&a);
                _slp_arm64_emit(&b, &m, &a);
                flint_free(b.data);
            }
#endif
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* parallel copies over stack slots: as above, but each of the twelve
       locations is register x(l + 1) or slot l, at random; the values are
       put in the slots by spills, and read from them by reloads into x13 */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_arr out;
        slong k, iter;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        out = slp_output(p, SLP_Z64);
        for (k = 1; k < 8; k++)
            slp_scalar(p, SLP_Z64);
        slp_arr_len(p, out, slp_scalar(p, SLP_Z64));

        for (iter = 0; iter < 1000; iter++)
        {
            uint32_t arg[8], opnd[26], loc[12], r13;
            unsigned dst[12], src[12];
            int slot[12];
            int64_t x[8], y[12];
            void * args[9];
            int64_t len = 12;
            slong n, j;

            /* n distinct destinations of the 12 locations; sources of the
               first 7 */
            n = 1 + n_randint(state, 12);
            for (k = 0; k < 12; k++)
            {
                dst[k] = k;
                slot[k] = n_randint(state, 2);
            }
            for (k = 0; k < n; k++)
            {
                unsigned t;

                j = k + n_randint(state, 12 - k);
                t = dst[k]; dst[k] = dst[j]; dst[j] = t;
                src[k] = (n_randint(state, 2) && dst[k] < 7) ? dst[k] : n_randint(state, 7);
            }
            if (n_randint(state, 2))
            {
                n = 1 + n_randint(state, 7);
                for (k = 0; k < 7; k++)
                    dst[k] = src[k] = k;
                for (k = 0; k < 7; k++)
                {
                    unsigned t;

                    j = k + n_randint(state, 7 - k);
                    t = src[k]; src[k] = src[j]; src[j] = t;
                }
            }

            _slp_mir_reset(&m, SLP_ARCH_ARM64);
            m.nr_slot = 12;
            for (k = 0; k < 8; k++)
            {
                arg[k] = _mir_gpr(&m, k);
                _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(arg[k]))->imm = k;
            }
            for (k = 0; k < 12; k++)
            {
                if (slot[k])
                {
                    loc[k] = _slp_mir_vreg(&m, SLP_RC_GPR);
                    m.vreg[loc[k]].spill = k;
                    if (k < 7)
                        _mir_op(&m, SLP_MIR_SPILL, 0, 1, OPS(arg[k + 1]))->imm = k;
                }
                else
                    loc[k] = (k < 7) ? arg[k + 1] : _mir_gpr(&m, k + 1);
            }
            for (k = 0; k < n; k++)
            {
                opnd[k] = loc[dst[k]];
                opnd[n + k] = loc[src[k]];
            }
            _mir_op(&m, SLP_MIR_COPY, n, n, opnd);
            r13 = _mir_gpr(&m, 13);
            for (k = 0; k < n; k++)
            {
                uint32_t v = opnd[k];

                if (slot[dst[k]])
                {
                    _mir_op(&m, SLP_MIR_RELOAD, 1, 0, OPS(r13))->imm = dst[k];
                    v = r13;
                }
                _mir_op(&m, A64M_STR, 0, 2, OPS(v, arg[0]))->imm = 8 * k;
            }
            _mir_op(&m, SLP_MIR_RET, 0, 0, NULL);

#if defined(__aarch64__) || defined(_M_ARM64)
            if (_mir_code(f, &m, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("cannot set code\n");

            args[0] = y;
            for (k = 1; k < 8; k++)
            {
                x[k] = (int64_t) n_randtest(state);
                args[k] = x + k;
            }
            args[8] = &len;
            ((_mir_boxed_fn) f->boxed)(NULL, args);

            for (k = 0; k < n; k++)
                if (y[k] != x[src[k] + 1])
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("copy %wd: location %u = %wd, expected location %u = %wd\n",
                            k, dst[k], (slong) y[k], src[k], (slong) x[src[k] + 1]);
                }
#else
            {
                slp_buf_struct b = { NULL, 0, 0 };

                _slp_arena_reset(&a);
                _slp_arm64_emit(&b, &m, &a);
                flint_free(b.data);
            }
#endif
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* a frame of several 4096-byte segments: 3500 slots, all in reach of an
       offset, or 20000, most of them not,
       below one saved register (x19), so that the frame needs both
       immediates of its sp adjustments; values stored to slots on both
       sides of each segment boundary, rotated across segments by a copy
       from slot to slot, then loaded one after another in random order,
       so that consecutive loads go to different segments */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_arr out;
        slong k, iter;
#define NR_FAR 20

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        out = slp_output(p, SLP_Z64);
        for (k = 1; k < 8; k++)
            slp_scalar(p, SLP_Z64);
        slp_arr_len(p, out, slp_scalar(p, SLP_Z64));

        for (iter = 0; iter < 100; iter++)
        {
            uint32_t arg[8], loc[NR_FAR], opnd[2 * 3], s19, s16, s17, r;
            unsigned slot[NR_FAR], imm[NR_FAR], order[NR_FAR], cyc[3];
            int64_t x[8], y[NR_FAR + 3], want[NR_FAR];
            void * args[9];
            int64_t len = NR_FAR + 3;
            slong j, nr = 0, seg, far = iter % 2, nr_slot = far ? 20000 : 3500;

            /* the offset of slot s is 8 (s + 1), past x19 */
            slot[nr++] = 0;
            for (seg = 1; 8 * 3501 > 4096 * seg + 8; seg++)
            {
                slot[nr++] = (4096 * seg - 8) / 8 - 1;
                slot[nr++] = (4096 * seg) / 8 - 1;
                slot[nr++] = (4096 * seg + 8) / 8 - 1;
            }
            slot[nr++] = 3499;
            FLINT_ASSERT(nr == NR_FAR);
            /* (there about the ends of what is reached, and anywhere) */
            for (k = 1; k < NR_FAR && far; k++)
            {
                slot[k] = (k < 9) ? 4096 - 6 + k : n_randint(state, nr_slot);
                for (j = 0; j < k; j++)
                    if (slot[j] == slot[k])
                    {
                        k--;
                        break;
                    }
            }

            _slp_mir_reset(&m, SLP_ARCH_ARM64);
            m.nr_slot = nr_slot;
            for (k = 0; k < 8; k++)
            {
                arg[k] = _mir_gpr(&m, k);
                _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(arg[k]))->imm = k;
            }
            for (k = 1; k < 8; k++)
                x[k] = (int64_t) n_randtest(state);

            /* x19, saved and restored, holds x1 to the end */
            s19 = _mir_gpr(&m, 19);
            _mir_op(&m, SLP_MIR_COPY, 1, 1, OPS(s19, arg[1]));

            /* slot[k] = imm[k] + x(1 + k % 7), stored from x10, x16 or x17 */
            for (k = 0; k < NR_FAR; k++)
            {
                uint32_t t = _mir_gpr(&m, 9), u = _mir_gpr(&m, (k % 3 == 0) ? 10 : 15 + k % 3);

                imm[k] = n_randint(state, 65536);
                _mir_op(&m, A64M_MOVZ, 1, 0, OPS(t))->imm = imm[k];
                _mir_op(&m, A64M_ADD, 1, 2, OPS(u, t, arg[1 + k % 7]));
                _mir_op(&m, SLP_MIR_SPILL, 0, 1, OPS(u))->imm = slot[k];
                want[k] = (int64_t) ((uint64_t) imm[k] + (uint64_t) x[1 + k % 7]);

                loc[k] = _slp_mir_vreg(&m, SLP_RC_GPR);
                m.vreg[loc[k]].spill = slot[k];
            }

            /* x16 and x17 hold x2 and x3 from here */
            s16 = _mir_gpr(&m, 16);
            s17 = _mir_gpr(&m, 17);
            _mir_op(&m, SLP_MIR_COPY, 2, 2, OPS(s16, s17, arg[2], arg[3]));

            /* rotate three slots in different segments: a, b, c = b, c, a */
            cyc[0] = n_randint(state, 4);
            cyc[1] = 7 + n_randint(state, 4);
            cyc[2] = 15 + n_randint(state, 5);
            for (k = 0; k < 3; k++)
            {
                opnd[k] = loc[cyc[k]];
                opnd[3 + k] = loc[cyc[(k + 1) % 3]];
            }
            _mir_op(&m, SLP_MIR_COPY, 3, 3, opnd);
            {
                int64_t w = want[cyc[0]];

                want[cyc[0]] = want[cyc[1]];
                want[cyc[1]] = want[cyc[2]];
                want[cyc[2]] = w;
            }

            /* load them in random order, into x8, ..., x12 in turn */
            for (k = 0; k < NR_FAR; k++)
                order[k] = k;
            for (k = 0; k < NR_FAR; k++)
            {
                unsigned t;

                j = k + n_randint(state, NR_FAR - k);
                t = order[k]; order[k] = order[j]; order[j] = t;
            }
            for (k = 0; k < NR_FAR; k++)
            {
                r = _mir_gpr(&m, 8 + k % 5);
                _mir_op(&m, SLP_MIR_RELOAD, 1, 0, OPS(r))->imm = slot[order[k]];
                _mir_op(&m, A64M_STR, 0, 2, OPS(r, arg[0]))->imm = 8 * k;
            }
            _mir_op(&m, A64M_STR, 0, 2, OPS(s19, arg[0]))->imm = 8 * NR_FAR;
            _mir_op(&m, A64M_STR, 0, 2, OPS(s16, arg[0]))->imm = 8 * (NR_FAR + 1);
            _mir_op(&m, A64M_STR, 0, 2, OPS(s17, arg[0]))->imm = 8 * (NR_FAR + 2);
            _mir_op(&m, SLP_MIR_RET, 0, 0, NULL);

#if defined(__aarch64__) || defined(_M_ARM64)
            if (_mir_code(f, &m, p) != SLP_SUCCESS)
                TEST_FUNCTION_FAIL("cannot set code\n");

            args[0] = y;
            for (k = 1; k < 8; k++)
                args[k] = x + k;
            args[8] = &len;
            ((_mir_boxed_fn) f->boxed)(NULL, args);

            for (k = 0; k < NR_FAR; k++)
                if (y[k] != want[order[k]])
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("far slot %u: %wd, expected %wd\n",
                            slot[order[k]], (slong) y[k], (slong) want[order[k]]);
                }
            if (y[NR_FAR] != x[1] || y[NR_FAR + 1] != x[2] || y[NR_FAR + 2] != x[3])
                TEST_FUNCTION_FAIL("x19, x16 or x17 not kept\n");
#else
            {
                slp_buf_struct b = { NULL, 0, 0 };

                _slp_arena_reset(&a);
                _slp_arm64_emit(&b, &m, &a);
                flint_free(b.data);
            }
#endif
        }
#undef NR_FAR

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* ten arguments, two of them on the stack, kept in callee-saved x19,
       x20 and x30 */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_val v[10], t;
        uint32_t r[10], acc, u, w;
        slong k, iter;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);
        slp_fit_length(p, 16, 32, 0);

        for (k = 0; k < 10; k++)
            v[k] = slp_scalar(p, SLP_Z64);
        t = v[0];
        for (k = 1; k < 10; k++)
            t = slp_add(p, t, v[k]);
        slp_return2(p, t, SLP_NONE);

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        for (k = 0; k < 10; k++)
        {
            r[k] = _mir_gpr(&m, (k < 8) ? k : 19 + (k - 8));
            /* (from 8 on, at stack word k - 8) */
            _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(r[k]))->imm = (k < 8) ? k : 64 + (k - 8);
        }
        w = _mir_gpr(&m, 30);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(w, r[8], r[9]));
        acc = r[0];
        for (k = 1; k < 8; k++)
        {
            u = _mir_gpr(&m, 0);
            _mir_op(&m, A64M_ADD, 1, 2, OPS(u, acc, r[k]));
            acc = u;
        }
        u = _mir_gpr(&m, 0);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(u, acc, w));
        _mir_op(&m, SLP_MIR_RET, 0, 1, OPS(u));

        if (_mir_code(f, &m, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("cannot set code\n");

        for (iter = 0; iter < 100; iter++)
        {
            int64_t x[10];
            void * args[10];
            uint64_t ret1[2], ret2[2];

            for (k = 0; k < 10; k++)
            {
                x[k] = (int64_t) n_randint(state, UWORD(1) << 40) - (WORD(1) << 39);
                args[k] = x + k;
            }

            if (slp_run(ret1, p, args, SLP_RUN_DEBUG) != GR_SUCCESS)
                TEST_FUNCTION_FAIL("slp_run failed\n");
            ((_mir_boxed_fn) f->boxed)(ret2, args);
            if (ret1[0] != ret2[0])
            {
                _slp_mir_print(&m);
                TEST_FUNCTION_FAIL("ten arguments: %wd, expected %wd\n", (slong) ret2[0], (slong) ret1[0]);
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }

    /* a loop: the sum of an array of length n, for n >= 0 */
    {
        gr_ctx_t ctx;
        slp_t p;
        slp_code_t f;
        slp_val n;
        slp_arr xa;
        uint32_t vx, vn, s0, i0, s1, i1, y, fl, l0, l1;
        slp_mins_ptr x;

        gr_ctx_init_limb(ctx);
        slp_init(p, ctx);
        slp_code_init(f);

        /* (only the signature of p is used) */
        slp_fit_length(p, 4, 4, 0);
        xa = slp_input(p, SLP_MAIN);
        n = slp_scalar(p, SLP_Z64);
        slp_arr_len(p, xa, n);
        slp_return2(p, n, SLP_NONE);

        _slp_mir_reset(&m, SLP_ARCH_ARM64);
        vx = _mir_gpr(&m, 0);
        vn = _mir_gpr(&m, 1);
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(vx))->imm = 0;
        _mir_op(&m, SLP_MIR_ARG, 1, 0, OPS(vn))->imm = 1;
        l0 = _slp_mir_label(&m);
        l1 = _slp_mir_label(&m);
        s0 = _mir_gpr(&m, 2);
        i0 = _mir_gpr(&m, 3);
        _mir_op(&m, A64M_MOVZ, 1, 0, OPS(s0));
        _mir_op(&m, A64M_MOVZ, 1, 0, OPS(i0));
        _mir_op(&m, A64M_CBZ, 0, 1, OPS(vn))->aux = l1;
        _mir_op(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l0;
        y = _mir_gpr(&m, 4);
        _mir_op(&m, A64M_LDRX, 1, 2, OPS(y, vx, i0));
        s1 = _mir_gpr(&m, 2);
        _mir_op(&m, A64M_ADD, 1, 2, OPS(s1, s0, y));
        i1 = _mir_gpr(&m, 3);
        _mir_op(&m, A64M_ADDI, 1, 1, OPS(i1, i0))->imm = 1;
        fl = _mir_flags(&m);
        _mir_op(&m, A64M_CMP, 1, 2, OPS(fl, i1, vn));
        x = _mir_op(&m, A64M_BCOND, 0, 1, OPS(fl));
        x->cc = A64_NE;
        x->aux = l0;
        _mir_op(&m, SLP_MIR_LABEL, 0, 0, NULL)->aux = l1;
        y = _mir_gpr(&m, 0);
        _mir_op(&m, SLP_MIR_COPY, 1, 1, OPS(y, s0));
        _mir_op(&m, SLP_MIR_RET, 0, 1, OPS(y));

        if (_mir_code(f, &m, p) != SLP_SUCCESS)
            TEST_FUNCTION_FAIL("cannot set code\n");

        {
            ulong x[30], s = 0;
            int64_t nn;
            uint64_t ret[2];

            for (nn = 0; nn <= 30; nn++)
            {
                void * args[2] = { x, &nn };

                ((_mir_boxed_fn) f->boxed)(ret, args);
                if (ret[0] != s)
                {
                    _slp_mir_print(&m);
                    TEST_FUNCTION_FAIL("sum of %wd: %wu, expected %wu\n", (slong) nn, (ulong) ret[0], s);
                }
                if (nn < 30)
                    s += x[nn] = n_randtest(state);
            }
        }

        slp_code_clear(f);
        slp_clear(p);
        gr_ctx_clear(ctx);
    }
#endif

    _slp_arena_clear(&a);
    _slp_mir_clear(&m);

    TEST_FUNCTION_END(state);
}

#undef OPS
